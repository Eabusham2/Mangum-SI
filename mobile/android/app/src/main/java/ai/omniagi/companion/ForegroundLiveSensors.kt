package ai.omniagi.companion

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.Image
import android.media.ImageReader
import android.media.MediaRecorder
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

@SuppressLint("MissingPermission") // Activity checks the OS grant before opening a working-memory lease.
internal class LiveMicrophoneCapture(
    private val lease: MobileLiveLease,
    private val offer: (() -> ByteArray?) -> Unit,
    private val ready: () -> Unit,
    private val failed: (String) -> Unit,
) : Closeable {
    private val closed = AtomicBoolean()
    private val lock = Any()
    private var recorder: AudioRecord? = null

    init { Thread(::capture, "omni-live-microphone").start() }

    private fun capture() {
        val rate = LiveObservationSource.SAMPLE_RATE
        val channel = AudioFormat.CHANNEL_IN_MONO
        val encoding = AudioFormat.ENCODING_PCM_16BIT
        var local: AudioRecord? = null
        try {
            if (closed.get()) return
            val bytes = AudioRecord.getMinBufferSize(rate, channel, encoding)
            require(bytes > 0) { "This device does not provide a 16 kHz mono microphone input." }
            val samples = ShortArray(minOf(rate / 8, lease.maxPacketBytes / 4))
            val input = AudioRecord(MediaRecorder.AudioSource.MIC, rate, channel, encoding, maxOf(bytes, samples.size * 4))
            local = input
            check(input.state == AudioRecord.STATE_INITIALIZED) { "The live microphone could not be initialized." }
            synchronized(lock) {
                if (closed.get()) return
                recorder = input
                input.startRecording()
            }
            check(input.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "The live microphone did not start." }
            ready()
            while (!closed.get()) {
                val count = input.read(samples, 0, samples.size, AudioRecord.READ_BLOCKING)
                if (closed.get()) break
                check(count > 0) { "The live microphone stopped delivering samples." }
                offer { liveMicrophonePacket(samples, count, lease.maxPacketBytes) }
            }
        } catch (error: Exception) {
            if (!closed.get()) failed(error.message ?: "The live microphone was interrupted.")
        } finally {
            synchronized(lock) {
                recorder = null
                local?.let { input ->
                    if (input.recordingState == AudioRecord.RECORDSTATE_RECORDING) runCatching { input.stop() }
                    input.release()
                }
            }
        }
    }

    override fun close() {
        closed.set(true)
        synchronized(lock) { recorder?.let { runCatching { it.stop() } } }
    }
}

@SuppressLint("MissingPermission")
internal class LiveCameraCapture(
    context: Context,
    private val lease: MobileLiveLease,
    private val displayRotation: Int,
    private val offer: (() -> ByteArray?) -> Unit,
    private val ready: () -> Unit,
    private val failed: (String) -> Unit,
) : Closeable {
    private val manager = context.getSystemService(CameraManager::class.java)
        ?: throw IllegalStateException("The live camera service is unavailable.")
    private val thread = HandlerThread("omni-live-camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val closed = AtomicBoolean()
    // Camera resources and callbacks are confined to handler's thread.
    private var opening = false
    private var camera: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var rotation = 0
    private var lastFrame = -1_000L

    init { handler.post { open() } }

    private fun open() {
        if (closed.get()) { release(); return }
        try {
            val cameras = manager.cameraIdList.map { it to manager.getCameraCharacteristics(it) }
            val (id, traits) = cameras.firstOrNull { it.second.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK }
                ?: cameras.firstOrNull() ?: throw IllegalStateException("This device has no live camera.")
            val size = traits.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                ?.getOutputSizes(ImageFormat.YUV_420_888)?.filter { it.width <= 1_280 && it.height <= 960 }
                ?.minByOrNull { abs(it.width * it.height - 640 * 480) }
                ?: throw IllegalStateException("This device does not provide a bounded live camera format.")
            val front = traits.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_FRONT
            rotation = ((traits.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0) +
                (if (front) displayRotation else -displayRotation) + 360) % 360
            val frames = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 2)
            reader = frames
            frames.setOnImageAvailableListener({ available ->
                available.acquireLatestImage()?.use { image ->
                    val now = SystemClock.elapsedRealtime()
                    if (!closed.get() && now - lastFrame >= 1_000) offer {
                        lastFrame = now
                        liveCameraPng(image, lease, rotation)
                    }
                }
            }, handler)
            if (closed.get()) { release(); return }
            opening = true
            manager.openCamera(id, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) {
                    opening = false
                    camera = device
                    if (closed.get()) release() else configure(device, frames)
                }
                override fun onDisconnected(device: CameraDevice) {
                    device.close()
                    opening = false
                    abort("The live camera was disconnected.")
                }
                override fun onError(device: CameraDevice, error: Int) {
                    device.close()
                    opening = false
                    abort("Could not open the live camera (Android error $error).")
                }
            }, handler)
        } catch (error: Exception) {
            opening = false
            abort(error.message ?: "Could not open the live camera.")
        }
    }

    @Suppress("DEPRECATION") // API 26 still supports this Surface-based session API.
    private fun configure(device: CameraDevice, frames: ImageReader) {
        try {
            device.createCaptureSession(listOf(frames.surface), object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(created: CameraCaptureSession) {
                    if (closed.get()) { created.close(); return }
                    session = created
                    try {
                        val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                            .apply { addTarget(frames.surface) }.build()
                        created.setRepeatingRequest(request, null, handler)
                        ready()
                    } catch (error: Exception) {
                        abort(error.message ?: "Could not start live camera frames.")
                    }
                }
                override fun onConfigureFailed(created: CameraCaptureSession) {
                    created.close()
                    abort("The live camera could not be configured.")
                }
            }, handler)
        } catch (error: Exception) {
            abort(error.message ?: "Could not prepare the live camera.")
        }
    }

    private fun abort(message: String) {
        if (closed.compareAndSet(false, true)) failed(message)
        release()
    }

    private fun release() {
        runCatching { session?.close() }; session = null
        runCatching { camera?.close() }; camera = null
        runCatching { reader?.close() }; reader = null
        // A pending onOpened must still run so it can release the CameraDevice.
        if (!opening) thread.quitSafely()
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) handler.post { release() }
    }
}

private fun liveCameraPng(image: Image, lease: MobileLiveLease, rotation: Int): ByteArray? {
    val crop = image.cropRect
    val planes = image.planes.map(::YuvPlane)
    val pixels = liveCameraPixels(crop.left, crop.top, crop.width(), crop.height(), rotation, lease.width, lease.height,
        planes[0], planes[1], planes[2])
    val bitmap = Bitmap.createBitmap(pixels, lease.width, lease.height, Bitmap.Config.ARGB_8888)
    try {
        val output = ByteArrayOutputStream()
        if (!bitmap.compress(Bitmap.CompressFormat.PNG, 100, output) || output.size() > lease.maxPacketBytes) return null
        return output.toByteArray()
    } finally { bitmap.recycle() }
}

private class YuvPlane(plane: Image.Plane) : LiveSamplePlane {
    private val bytes = plane.buffer
    private val origin = bytes.position()
    private val row = plane.rowStride
    private val pixel = plane.pixelStride
    override fun at(x: Int, y: Int): Int = bytes.get(origin + y * row + x * pixel).toInt() and 0xff
}
