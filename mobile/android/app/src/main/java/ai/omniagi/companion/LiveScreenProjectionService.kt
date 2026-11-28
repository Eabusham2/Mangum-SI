package ai.omniagi.companion

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import java.io.Closeable
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean

internal data class LiveScreenGrant(val result: Intent, val size: LiveScreenSize, val density: Int)

/** Android requires a typed foreground service, but the foreground chat remains the only owner. */
class LiveScreenProjectionService : Service() {
    private var active: Request? = null
    private var capture: LiveScreenFrames? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val id = intent?.data?.schemeSpecificPart
        if (intent?.action == STOP) {
            val owner = active
            if (owner != null && owner.id == id) owner.failed("Screen sharing stopped.")
            else if (owner == null) stopSelfResult(startId)
            return START_NOT_STICKY
        }
        if (intent?.action != START || id == null) {
            if (active == null) stopSelfResult(startId)
            return START_NOT_STICKY
        }
        val request = pending?.takeIf { it.id == id }
        if (request != null) pending = null
        if (active != null) {
            request?.failed?.invoke("Android already has a live screen session for Omni.")
            return START_NOT_STICKY
        }
        try {
            // A stop can win before service delivery. Satisfy the OS start deadline,
            // but never request a projection or use a token without its in-process owner.
            promote(id)
            if (request == null) {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelfResult(startId)
            } else {
                active = request
                request.service = this
                val grant = request.takeGrant() ?: error("Screen permission was already used.")
                val frames = LiveScreenFrames(request.lease, request.offer, request.failed)
                capture = frames
                frames.start(this, grant)
                request.ready()
            }
        } catch (_: Exception) {
            request?.failed?.invoke("Android could not start screen sharing. Choose Live observation to try again.")
            if (active === request && request != null) end(request)
            else if (active == null) {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelfResult(startId)
            }
        }
        return START_NOT_STICKY
    }

    private fun promote(id: String) {
        val notifications = getSystemService(NotificationManager::class.java)
            ?: error("Android notifications are unavailable.")
        notifications.createNotificationChannel(NotificationChannel(CHANNEL, "Live screen sharing", NotificationManager.IMPORTANCE_LOW))
        val stop = PendingIntent.getService(this, 0, command(this, STOP, id),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)
        val notice = Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_menu_view)
            .setContentTitle("Omni live screen sharing")
            .setContentText("Shares with Studio only while Omni chat is in the foreground.")
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .addAction(Notification.Action.Builder(null, "Stop sharing", stop).build())
        if (Build.VERSION.SDK_INT >= 31) notice.setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIFICATION, notice.build(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION)
        } else startForeground(NOTIFICATION, notice.build())
    }

    private fun release() {
        active?.service = null
        active = null
        capture?.close()
        capture = null
    }

    private fun end(request: Request) {
        if (active !== request) return
        release()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        val owner = active
        release()
        owner?.failed?.invoke("Android ended screen sharing.")
        super.onDestroy()
    }

    // The request slot and service lifecycle are all confined to the main thread.
    private class Request(
        private var grant: LiveScreenGrant?,
        val lease: MobileLiveLease,
        val offer: (() -> ByteArray?) -> Unit,
        val ready: () -> Unit,
        val failed: (String) -> Unit,
    ) : Closeable {
        val id = UUID.randomUUID().toString()
        var service: LiveScreenProjectionService? = null
        fun takeGrant(): LiveScreenGrant? = grant.also { grant = null }

        override fun close() {
            grant = null
            if (pending === this) pending = null
            service?.end(this)
        }
    }

    internal companion object {
        private const val START = "ai.omniagi.companion.screen.START"
        private const val STOP = "ai.omniagi.companion.screen.STOP"
        private const val CHANNEL = "omni-live-screen"
        private const val NOTIFICATION = 7111
        private var pending: Request? = null

        private fun command(context: Context, action: String, id: String): Intent =
            Intent(context, LiveScreenProjectionService::class.java).setAction(action).setData(Uri.fromParts("omni-screen", id, null))

        fun open(
            context: Context, grant: LiveScreenGrant, lease: MobileLiveLease,
            offer: (() -> ByteArray?) -> Unit, ready: () -> Unit, failed: (String) -> Unit,
        ): Closeable {
            check(pending == null) { "Wait for the previous screen sharing request to end." }
            val request = Request(grant, lease, offer, ready, failed)
            pending = request
            try {
                checkNotNull(context.startForegroundService(command(context, START, request.id))) {
                    "Android's screen sharing service is unavailable."
                }
            } catch (error: Exception) {
                request.close()
                throw error
            }
            return request
        }
    }
}

private class LiveScreenFrames(
    private val lease: MobileLiveLease,
    private val offer: (() -> ByteArray?) -> Unit,
    private val failed: (String) -> Unit,
) : Closeable {
    private val main = Handler(Looper.getMainLooper())
    private val thread = HandlerThread("omni-live-screen").apply { start() }
    private val worker = Handler(thread.looper)
    private val closed = AtomicBoolean()
    // Projection and surface changes are serialized on main; only the worker maps image bytes.
    @Volatile private var reader: ImageReader? = null
    private var projection: MediaProjection? = null
    private var display: VirtualDisplay? = null
    private var density = 0
    private var lastFrame = -1_000L
    private val callback = object : MediaProjection.Callback() {
        override fun onStop() {
            if (!closed.get()) failed("Android ended screen sharing.")
        }

        override fun onCapturedContentResize(width: Int, height: Int) {
            val surface = display ?: return
            if (closed.get()) return
            try {
                val size = boundedLiveScreenSize(width, height)
                val previous = reader ?: return
                if (previous.width == size.width && previous.height == size.height) return
                val next = openReader(size)
                reader = next
                try {
                    // The consent token creates one display. Resize that display in place.
                    surface.setSurface(null)
                    surface.resize(size.width, size.height, density)
                    surface.setSurface(next.surface)
                } finally { retire(previous) }
            } catch (_: Exception) {
                failed("Android could not update the shared screen size.")
            }
        }
    }

    fun start(context: Context, grant: LiveScreenGrant) {
        val manager = context.getSystemService(MediaProjectionManager::class.java)
            ?: error("Android MediaProjection is unavailable.")
        val approved = manager.getMediaProjection(Activity.RESULT_OK, grant.result)
            ?: error("Android did not grant screen sharing.")
        projection = approved
        approved.registerCallback(callback, main)
        density = grant.density
        val frames = openReader(grant.size)
        reader = frames
        display = checkNotNull(approved.createVirtualDisplay("Omni live screen", grant.size.width, grant.size.height,
            density, DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, frames.surface, null, null)) {
            "Android did not provide a screen display."
        }
    }

    private fun openReader(size: LiveScreenSize): ImageReader {
        val frames = ImageReader.newInstance(size.width, size.height, PixelFormat.RGBA_8888, 2)
        try {
            frames.setOnImageAvailableListener({ available ->
                if (closed.get() || reader !== available) return@setOnImageAvailableListener
                try {
                    available.acquireLatestImage()?.use { image ->
                        val now = SystemClock.elapsedRealtime()
                        if (now - lastFrame >= 1_000 && !closed.get()) offer {
                            lastFrame = now
                            val png = screenPng(image, lease)
                            png.takeIf { !closed.get() && reader === available }
                        }
                    }
                } catch (_: Exception) {
                    main.post { if (!closed.get() && reader === available) failed("Android stopped supplying screen frames.") }
                }
            }, worker)
            return frames
        } catch (error: Exception) {
            frames.close()
            throw error
        }
    }

    private fun retire(old: ImageReader) {
        runCatching { old.setOnImageAvailableListener(null, null) }
        // A worker that already acquired an image must finish before its buffer is closed.
        worker.post { runCatching { old.close() } }
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        runCatching { display?.release() }
        display = null
        projection?.let { active ->
            runCatching { active.unregisterCallback(callback) }
            runCatching { active.stop() }
        }
        projection = null
        val old = reader.also { reader = null }
        old?.let(::retire)
        thread.quitSafely()
    }
}

private fun screenPng(image: Image, lease: MobileLiveLease): ByteArray? {
    val crop = image.cropRect
    val plane = image.planes.singleOrNull() ?: return null
    val pixels = liveScreenPixels(plane.buffer, plane.rowStride, plane.pixelStride,
        crop.left, crop.top, crop.width(), crop.height(), lease.width, lease.height) ?: return null
    val bitmap = Bitmap.createBitmap(pixels, lease.width, lease.height, Bitmap.Config.ARGB_8888)
    try {
        bitmap.setHasAlpha(false)
        return liveScreenPngPacket(lease.maxPacketBytes) { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
    } finally { bitmap.recycle() }
}
