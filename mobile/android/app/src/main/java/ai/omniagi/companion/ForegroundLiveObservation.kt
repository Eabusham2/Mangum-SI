package ai.omniagi.companion

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import java.io.Closeable
import java.util.concurrent.Executors

/** The paired brain and token are fixed for the entire attempt, including a late Stop. */
internal class ForegroundLiveObservation(
    private val context: Context,
    private val gateway: OmniGatewayClient,
    private val brainId: String,
    val source: LiveObservationSource,
    private val rotation: Int,
    private var screenGrant: LiveScreenGrant? = null,
    private val state: (Stage, String) -> Unit,
) {
    enum class Stage { OPENING, ACTIVE, STOPPING, ENDED }

    init { require((source == LiveObservationSource.SCREEN) == (screenGrant != null)) }

    private val frames = LiveFrameGate()
    private val main = Handler(Looper.getMainLooper())
    private var lease: MobileLiveLease? = null
    private var sensor: Closeable? = null
    @Volatile private var lastReceipt = 0L
    private var closingNotice = "Live observation ended."
    private val watchdog = object : Runnable {
        override fun run() {
            if (frames.isClosed) return
            if (SystemClock.elapsedRealtime() - lastReceipt > 15_000) {
                stop("No live frames reached Studio. Check the sensor and connection before restarting.")
            } else main.postDelayed(this, 3_000)
        }
    }

    fun start() {
        state(Stage.OPENING, "Opening live ${source.title.lowercase()} on Studio…")
        network.execute {
            if (frames.isClosed) {
                main.post { state(Stage.ENDED, closingNotice) }
                return@execute
            }
            try {
                val receipt = gateway.openLiveObservation(brainId, source)
                main.post {
                    if (frames.isClosed) { close(receipt); return@post }
                    lease = receipt
                    lastReceipt = SystemClock.elapsedRealtime()
                    main.postDelayed(watchdog, 3_000)
                    val offer: (() -> ByteArray?) -> Unit = { make -> offer(receipt, make) }
                    val failed: (String) -> Unit = { detail ->
                        if (Looper.myLooper() == main.looper) stop(detail) else main.post { stop(detail) }
                    }
                    val ready: () -> Unit = {
                        main.post {
                            if (!frames.isClosed) state(Stage.ACTIVE, "${source.title} live · Studio working memory")
                        }
                    }
                    try {
                        sensor = when (source) {
                            LiveObservationSource.MICROPHONE -> LiveMicrophoneCapture(receipt, offer, ready, failed)
                            LiveObservationSource.CAMERA -> LiveCameraCapture(context, receipt, rotation, offer, ready, failed)
                            LiveObservationSource.SCREEN -> {
                                val grant = checkNotNull(screenGrant).also { screenGrant = null }
                                LiveScreenProjectionService.open(context, grant, receipt, offer, ready, failed)
                            }
                        }
                    } catch (error: Exception) {
                        stop(error.message ?: "This sensor could not be opened.")
                    }
                }
            } catch (error: Exception) {
                main.post {
                    val message = if (frames.isClosed) closingNotice else error.message ?: "Studio could not open this observation."
                    frames.close()
                    screenGrant = null
                    state(Stage.ENDED, message)
                }
            }
        }
    }

    fun stop(notice: String = "Live observation ended.") {
        if (!frames.close()) return
        screenGrant = null
        closingNotice = notice
        main.removeCallbacks(watchdog)
        runCatching { sensor?.close() }
        sensor = null
        state(Stage.STOPPING, "Capture stopped · closing Studio session…")
        // If the start receipt hasn't arrived, the opening path will close it using the original client.
        lease?.let { close(it) }
    }

    private fun close(receipt: MobileLiveLease) {
        lease = null
        network.execute {
            val confirmed = runCatching { gateway.closeLiveObservation(receipt) }.isSuccess
            main.post {
                state(Stage.ENDED, if (confirmed) closingNotice else
                    "Capture stopped on this device. Studio did not confirm closure; its idle timeout will end the session.")
            }
        }
    }

    private fun offer(receipt: MobileLiveLease, make: () -> ByteArray?) {
        if (!frames.claim()) return
        val packet = try { make() } catch (_: Exception) { null }
        if (packet == null || frames.isClosed) { frames.release(); return }
        network.execute {
            var failed = false
            try {
                if (frames.isClosed) return@execute
                if (gateway.pushLiveObservation(receipt, packet, frames)) lastReceipt = SystemClock.elapsedRealtime()
            } catch (error: Exception) {
                failed = true
                main.post { stop(error.message ?: "The live connection to Studio ended.") }
            } finally {
                if (!failed) frames.release()
            }
        }
    }

    private companion object {
        // Outlives a recreated Activity only to close a late or already-open lease.
        val network = Executors.newCachedThreadPool()
    }
}
