package ai.omniagi.companion

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

internal enum class LiveObservationSource(val wire: String, val title: String, val mimeType: String) {
    MICROPHONE("microphone", "Microphone", "audio/pcm-f32le"),
    CAMERA("camera", "Camera", "image/png"),
    SCREEN("screen", "Screen", "image/png");

    companion object {
        const val SAMPLE_RATE = 16_000
        const val WIDTH = 320
        const val HEIGHT = 180
    }
}

internal data class MobileLiveLease(
    val brainId: String,
    val sessionId: String,
    val source: LiveObservationSource,
    val maxPacketBytes: Int,
    val width: Int = 0,
    val height: Int = 0,
)

internal fun liveMicrophonePacket(samples: ShortArray, available: Int, maxPacketBytes: Int): ByteArray? {
    val count = minOf(samples.size, available, maxPacketBytes / 4, LiveObservationSource.SAMPLE_RATE / 2)
    if (count <= 0) return null
    val buffer = ByteBuffer.allocate(count * 4).order(ByteOrder.LITTLE_ENDIAN)
    for (index in 0 until count) buffer.putFloat(samples[index] / 32768f)
    return buffer.array()
}

internal fun interface LiveSamplePlane { fun at(x: Int, y: Int): Int }

/** Center-crop the oriented YUV source straight into the negotiated ARGB canvas. */
internal fun liveCameraPixels(
    left: Int, top: Int, width: Int, height: Int, rotation: Int, outputWidth: Int, outputHeight: Int,
    yPlane: LiveSamplePlane, uPlane: LiveSamplePlane, vPlane: LiveSamplePlane,
): IntArray {
    val sideways = rotation == 90 || rotation == 270
    val orientedWidth = if (sideways) height else width
    val orientedHeight = if (sideways) width else height
    val scale = maxOf(outputWidth.toDouble() / orientedWidth, outputHeight.toDouble() / orientedHeight)
    val originX = (orientedWidth - outputWidth / scale) / 2
    val originY = (orientedHeight - outputHeight / scale) / 2
    val pixels = IntArray(outputWidth * outputHeight)
    for (row in 0 until outputHeight) for (column in 0 until outputWidth) {
        val rx = (originX + (column + 0.5) / scale).toInt().coerceIn(0, orientedWidth - 1)
        val ry = (originY + (row + 0.5) / scale).toInt().coerceIn(0, orientedHeight - 1)
        val x = left + when (rotation) { 90 -> ry; 180 -> width - 1 - rx; 270 -> width - 1 - ry; else -> rx }
        val y = top + when (rotation) { 90 -> height - 1 - rx; 180 -> height - 1 - ry; 270 -> rx; else -> ry }
        val luma = 298 * maxOf(0, yPlane.at(x, y) - 16)
        val u = uPlane.at(x / 2, y / 2) - 128
        val v = vPlane.at(x / 2, y / 2) - 128
        val red = ((luma + 409 * v + 128) shr 8).coerceIn(0, 255)
        val green = ((luma - 100 * u - 208 * v + 128) shr 8).coerceIn(0, 255)
        val blue = ((luma + 516 * u + 128) shr 8).coerceIn(0, 255)
        pixels[row * outputWidth + column] = (0xff shl 24) or (red shl 16) or (green shl 8) or blue
    }
    return pixels
}

/** Drop input on contention; never retain a backlog or reopen a stopped sink. */
internal class LiveFrameGate {
    private val busy = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)
    val isClosed: Boolean get() = closed.get()

    fun claim(): Boolean = !isClosed && busy.compareAndSet(false, true) && !isClosed
    fun release() { busy.set(false) }
    fun close(): Boolean = closed.compareAndSet(false, true)
}
