package ai.omniagi.companion

import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.speech.ModelDownloadListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import java.util.Locale

/** Main-thread observer for an explicit on-device language setup request. Never starts listening. */
internal class OnDeviceSpeechSetup(context: Context) {
    enum class Update { CHECKING, DOWNLOADING, REQUESTED, READY, FAILED }

    private class Request(val recognizer: SpeechRecognizer, var report: ((Update) -> Unit)?) {
        var downloading = false
    }

    private val app = context.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private var current: Request? = null

    val active: Boolean get() = current != null

    fun supported(): Boolean = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
        runCatching { SpeechRecognizer.isOnDeviceRecognitionAvailable(app) }.getOrDefault(false)

    /** False means no attempt was started; an accepted attempt can report failure synchronously. */
    fun start(locale: Locale, report: (Update) -> Unit): Boolean {
        if (active || Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU || !supported()) return false
        val recognizer = try {
            SpeechRecognizer.createOnDeviceSpeechRecognizer(app)
        } catch (_: RuntimeException) {
            report(Update.FAILED)
            return true
        }
        val request = Request(recognizer, report)
        current = request
        report(Update.CHECKING)
        if (current !== request) return true

        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE, locale.toLanguageTag())
            .putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                // Some services never report a terminal callback. A timeout isn't proof of readiness.
                main.postDelayed({ finish(request, Update.REQUESTED) }, request, 120_000L)
                recognizer.triggerModelDownload(intent, app.mainExecutor, object : ModelDownloadListener {
                    override fun onProgress(completedPercent: Int) {
                        if (current !== request || request.downloading) return
                        request.downloading = true
                        request.report?.invoke(Update.DOWNLOADING)
                    }

                    override fun onScheduled() = finish(request, Update.REQUESTED)
                    override fun onSuccess() = finish(request, Update.READY)
                    override fun onError(error: Int) = finish(request, Update.FAILED)
                })
            } else {
                recognizer.triggerModelDownload(intent)
                // Android 13 queues this call until the service binds. Destroying here
                // would clear the queue; allow a short handoff without claiming completion.
                main.postDelayed({ finish(request, Update.REQUESTED) }, request, 5_000L)
            }
        } catch (_: RuntimeException) {
            finish(request, Update.FAILED)
        }
        return true
    }

    fun cancel() {
        current?.let(::close)
    }

    private fun finish(request: Request, update: Update) {
        close(request)?.invoke(update)
    }

    private fun close(request: Request): ((Update) -> Unit)? {
        if (current !== request) return null
        current = null
        main.removeCallbacksAndMessages(request)
        val report = request.report
        request.report = null
        runCatching { request.recognizer.destroy() }
        return report
    }
}
