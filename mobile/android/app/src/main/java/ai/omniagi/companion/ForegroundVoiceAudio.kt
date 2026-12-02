package ai.omniagi.companion

import android.annotation.TargetApi
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale
import java.util.UUID

/** Uses only installed, on-device Android speech services. No cloud fallback. */
internal class ForegroundVoiceAudio(context: Context, private val foreground: () -> Boolean) : CompanionVoiceAudio {
    private val app = context.applicationContext
    private val main = Handler(Looper.getMainLooper())
    private val locale = Locale.getDefault()
    private var synthesizer: TextToSpeech? = null
    private var recognizer: SpeechRecognizer? = null
    private var opening: ((String?) -> Unit)? = null
    private var hearing: ((String?, String?) -> Unit)? = null
    private var speaking: ((Boolean) -> Unit)? = null
    private var echoMonitor: EchoControlledSpeechMonitor? = null
    private var playbackMonitor: CompanionVoicePlaybackMonitor? = null
    private var playbackInput: EchoSegmentedSpeech? = null
    private var monitoredReply: String? = null
    private var echoStarted = false
    private var playbackTail: Runnable? = null
    private var drain: Runnable? = null
    private var drainReceipts: CompanionPlaybackTerminalReceipts? = null
    private var lastPlaybackTerminal = 0L
    private var utterancePrefix: String? = null
    private var pendingUtterances = mutableSetOf<String>()
    private val openLimit = Runnable { finishPreparation("Android speech playback did not start.") }
    private val listenLimit = Runnable { finishListening() }
    private val recognitionLimit = Runnable { heard(null, "Speech recognition did not finish. Start voice to try again.") }

    override fun prepare(ready: (String?) -> Unit) {
        if (!isSupported(app)) { ready("This device does not have Android on-device speech recognition."); return }
        opening = ready
        try {
            synthesizer = TextToSpeech(app) { status ->
                main.post {
                    val engine = synthesizer ?: return@post
                    if (opening == null) return@post
                    val ok = status == TextToSpeech.SUCCESS && runCatching { configure(engine) }.getOrDefault(false)
                    finishPreparation(if (ok) null else "Install an offline Android text-to-speech voice for this language, then try again.")
                }
            }
            main.postDelayed(openLimit, 12_000)
        } catch (_: Exception) {
            finishPreparation("Android text-to-speech is unavailable.")
        }
    }

    private fun configure(engine: TextToSpeech): Boolean {
        val voice = engine.voices.orEmpty()
            .filter { it.locale.language == locale.language && !it.isNetworkConnectionRequired &&
                !it.features.orEmpty().contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED) }
            .maxWithOrNull(compareBy({ it.locale == locale }, { it.quality })) ?: return false
        if (engine.setVoice(voice) != TextToSpeech.SUCCESS) return false
        engine.setAudioAttributes(playbackAttributes(AudioAttributes.USAGE_ASSISTANT))
        return engine.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
            override fun onStart(utteranceId: String) { main.post { echoPlaybackStarted(utteranceId) } }
            override fun onDone(utteranceId: String) { main.post { playbackTerminal(utteranceId, true) } }
            @Suppress("OVERRIDE_DEPRECATION") // The abstract listener still requires the legacy overload.
            override fun onError(utteranceId: String) { main.post { spoken(utteranceId, false) } }
            override fun onError(utteranceId: String, errorCode: Int) { main.post { spoken(utteranceId, false) } }
            override fun onStop(utteranceId: String, interrupted: Boolean) { main.post { playbackTerminal(utteranceId, false) } }
        }) == TextToSpeech.SUCCESS
    }

    private fun finishPreparation(error: String?) {
        main.removeCallbacks(openLimit)
        val callback = opening
        opening = null
        callback?.invoke(error)
    }

    override fun listen(completion: (String?, String?) -> Unit) = listenLocally({}, completion)

    override fun listenForInterruption(began: () -> Unit, completion: (String?, String?) -> Unit) =
        listenLocally(began, completion)

    private fun listenLocally(began: () -> Unit, completion: (String?, String?) -> Unit) {
        if (!foreground() || !isSupported(app)) {
            completion(null, "On-device speech recognition is not available in foreground chat."); return
        }
        hearing = completion
        try {
            val source = Api31.create(app)
            recognizer = source
            source.setRecognitionListener(object : RecognitionListener {
                override fun onReadyForSpeech(params: Bundle?) = Unit
                override fun onBeginningOfSpeech() { if (recognizer === source && foreground()) began() }
                override fun onRmsChanged(rmsdB: Float) = Unit
                override fun onBufferReceived(buffer: ByteArray?) = Unit
                override fun onEndOfSpeech() { if (recognizer === source) waitForFinalResult() }
                override fun onError(error: Int) {
                    if (recognizer !== source) return
                    val notice = when (error) {
                        SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Allow microphone access in Android Settings to use voice."
                        SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "No speech was recognized. Start voice to try again."
                        SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE ->
                            "Install Android’s on-device speech data for this language, then try again."
                        else -> "Android on-device recognition stopped. Try again or use text chat."
                    }
                    heard(null, notice)
                }
                override fun onResults(results: Bundle?) {
                    if (recognizer !== source) return
                    heard(results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull(), null)
                }
                override fun onPartialResults(partialResults: Bundle?) = Unit
                override fun onEvent(eventType: Int, params: Bundle?) = Unit
            })
            source.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                .putExtra(RecognizerIntent.EXTRA_LANGUAGE, locale.toLanguageTag())
                .putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1))
            main.postDelayed(listenLimit, 30_000)
        } catch (_: Exception) {
            heard(null, "Could not start Android on-device speech recognition.")
        }
    }

    override fun finishListening() {
        val source = recognizer ?: return
        try { source.stopListening(); waitForFinalResult() }
        catch (_: Exception) { heard(null, "Android could not finish recognizing speech.") }
    }

    override fun finishInterruptionSoon() {
        if (recognizer == null) return
        main.removeCallbacks(listenLimit)
        main.postDelayed(listenLimit, 2_500)
    }

    private fun waitForFinalResult() {
        main.removeCallbacks(listenLimit)
        main.removeCallbacks(recognitionLimit)
        main.postDelayed(recognitionLimit, 4_000)
    }

    private fun heard(text: String?, error: String?) {
        val callback = hearing
        stopListening()
        callback?.invoke(text, error)
    }

    override fun stopListening() {
        main.removeCallbacks(listenLimit)
        main.removeCallbacks(recognitionLimit)
        hearing = null
        val source = recognizer
        recognizer = null
        runCatching { source?.cancel() }
        runCatching { source?.destroy() }
    }

    override fun speak(text: String, monitor: CompanionVoicePlaybackMonitor?, completion: (Boolean) -> Unit) {
        val engine = synthesizer
        if (!foreground() || engine == null) { completion(false); return }
        if (monitor != null) {
            val echo = EchoControlledSpeechMonitor.open(app)
            if (echo != null && setPlaybackUsage(engine, AudioAttributes.USAGE_VOICE_COMMUNICATION)) {
                echoMonitor = echo
                playbackMonitor = monitor
                monitoredReply = text
            } else {
                echo?.close()
                monitor.availability(false)
            }
        }
        if (echoMonitor == null && !setPlaybackUsage(engine, AudioAttributes.USAGE_ASSISTANT)) { completion(false); return }
        val chunks = boundedSpeechChunks(text, TextToSpeech.getMaxSpeechInputLength())
        val prefix = "${UUID.randomUUID()}:"
        utterancePrefix = prefix
        speaking = completion
        pendingUtterances = chunks.indices.mapTo(mutableSetOf()) { "$prefix$it" }
        for ((index, chunk) in chunks.withIndex()) {
            val mode = if (index == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
            val id = "$prefix$index"
            if (runCatching { engine.speak(chunk, mode, null, id) }.getOrNull() != TextToSpeech.SUCCESS) {
                spoken(id, false)
                return
            }
        }
    }

    private fun echoPlaybackStarted(id: String) {
        val prefix = utterancePrefix ?: return
        val echo = echoMonitor ?: return
        val monitor = playbackMonitor ?: return
        if (echoStarted || !id.startsWith(prefix) || id !in pendingUtterances) return
        echoStarted = true
        if (!foreground() || !echo.start(availability = { ready ->
            main.post {
                if (echoMonitor === echo) {
                    if (ready && foreground() && echo.isQualified()) {
                        monitor.availability(true)
                        if (Build.VERSION.SDK_INT >= 33) startPlaybackInput(echo, monitor)
                    } else echoUnavailable()
                }
            }
        }, activity = {
            main.post {
                if (echoMonitor === echo && foreground() && echo.isQualified()) {
                    val input = playbackInput
                    if (input == null) monitor.activity() else input.speechObserved()
                }
            }
        }, retryRecognition = {
            main.post {
                // The old segmented session and pipe are already retired.
                // An ended reply or a changed route cannot open another.
                if (Build.VERSION.SDK_INT >= 33 && echoMonitor === echo && playbackMonitor === monitor &&
                    utterancePrefix == prefix && pendingUtterances.isNotEmpty() && playbackTail == null &&
                    playbackInput == null && foreground()) startPlaybackInput(echo, monitor)
            }
        })) stopEchoMonitoring()
    }

    @TargetApi(33)
    private fun startPlaybackInput(echo: EchoControlledSpeechMonitor, monitor: CompanionVoicePlaybackMonitor) {
        val reply = monitoredReply ?: return
        if (!echo.isQualified(requireActiveEffect = true)) return
        val input = EchoSegmentedSpeech.open(app, locale, reply, main,
            currentRoute = { echoMonitor === echo && foreground() && echo.isQualified(requireActiveEffect = true) },
            completed = completed@{ source, outcome ->
                if (playbackInput !== source || echoMonitor !== echo) return@completed
                playbackInput = null
                echo.streamFrames(null)
                if (!foreground() || !echo.isQualified()) { echoUnavailable(); return@completed }
                when (outcome) {
                    is CompanionPlaybackInputReceipt.Outcome.Transcript -> {
                        if (!monitor.transcript(outcome.text)) rejectPlaybackTranscript(echo)
                    }
                    CompanionPlaybackInputReceipt.Outcome.EchoOnly -> rejectPlaybackTranscript(echo)
                    CompanionPlaybackInputReceipt.Outcome.Unavailable -> {
                        if (playbackTail != null) finishSpoken(true) else if (source.heardCue) monitor.activity()
                    }
                }
            },
        ) ?: return
        playbackInput = input
        echo.streamFrames(EchoPcmConsumer(input::frame, input::loseCapture))
    }

    private fun rejectPlaybackTranscript(echo: EchoControlledSpeechMonitor) {
        if (playbackTail != null) finishSpoken(true) else echo.rearmLevelCueAfterSilence()
    }

    private fun echoUnavailable() {
        if (playbackTail != null) finishSpoken(true) else stopEchoMonitoring()
    }

    private fun stopEchoMonitoring() {
        val echo = echoMonitor
        val monitor = playbackMonitor
        val input = playbackInput
        echoMonitor = null
        playbackMonitor = null
        playbackInput = null
        monitoredReply = null
        echoStarted = false
        echo?.streamFrames(null)
        input?.close()
        echo?.close()
        monitor?.availability(false)
    }

    private fun playbackAttributes(usage: Int): AudioAttributes = AudioAttributes.Builder().setUsage(usage)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()

    private fun setPlaybackUsage(engine: TextToSpeech, usage: Int): Boolean =
        runCatching { engine.setAudioAttributes(playbackAttributes(usage)) }.getOrNull() == TextToSpeech.SUCCESS

    private fun playbackTerminal(id: String, success: Boolean) {
        if (drainReceipts?.acknowledge(id) == true) lastPlaybackTerminal = SystemClock.elapsedRealtime()
        else spoken(id, success)
    }

    private fun spoken(id: String, success: Boolean) {
        val prefix = utterancePrefix ?: return
        if (!id.startsWith(prefix) || !pendingUtterances.remove(id)) return
        if (success && pendingUtterances.isNotEmpty()) return
        if (success && playbackInput?.heardCue == true && foreground() && echoMonitor?.isQualified() == true) {
            // Let an interruption that began during playback finish, but never
            // open a new uncorrelated mic or hold the route past this short tail.
            val tail = object : Runnable {
                override fun run() { if (playbackTail === this) finishSpoken(true) }
            }
            playbackTail = tail
            main.postDelayed(tail, 2_500)
        } else finishSpoken(success)
    }

    private fun clearPlaybackTail() {
        playbackTail?.let { main.removeCallbacks(it) }
        playbackTail = null
    }

    private fun finishSpoken(success: Boolean) {
        clearPlaybackTail()
        val callback = speaking
        speaking = null
        utterancePrefix = null
        pendingUtterances.clear()
        stopEchoMonitoring()
        callback?.invoke(success)
    }

    override fun interruptPlayback(whenQuiet: (Boolean) -> Unit) {
        val receipts = CompanionPlaybackTerminalReceipts(pendingUtterances)
        if (!stopPlayback() || !foreground()) { whenQuiet(false); return }
        drainReceipts = receipts
        lastPlaybackTerminal = SystemClock.elapsedRealtime()
        var attempts = 0
        val settle = object : Runnable {
            override fun run() {
                if (drain !== this) return
                // Wait for these exact utterances to stop or finish, not just
                // isSpeaking (which can go false before the speaker drains).
                val active = foreground()
                val quiet = active && receipts.complete && SystemClock.elapsedRealtime() - lastPlaybackTerminal >= 180 &&
                    runCatching { synthesizer?.isSpeaking == false }.getOrDefault(false)
                if (quiet || !active || ++attempts >= 4) {
                    drain = null
                    drainReceipts = null
                    whenQuiet(quiet)
                }
                else main.postDelayed(this, 280)
            }
        }
        drain = settle
        main.postDelayed(settle, 280)
    }

    private fun stopPlayback(): Boolean {
        clearPlaybackTail()
        drain?.let { main.removeCallbacks(it) }
        drain = null
        drainReceipts = null
        speaking = null
        utterancePrefix = null
        pendingUtterances.clear()
        val stopped = runCatching { synthesizer?.stop() == TextToSpeech.SUCCESS }.getOrDefault(false)
        stopEchoMonitoring()
        return stopped
    }

    override fun close() {
        main.removeCallbacks(openLimit)
        opening = null
        stopListening()
        stopPlayback()
        val engine = synthesizer
        synthesizer = null
        runCatching { engine?.shutdown() }
    }

    @TargetApi(31)
    private object Api31 {
        fun available(context: Context) = SpeechRecognizer.isOnDeviceRecognitionAvailable(context)
        fun create(context: Context) = SpeechRecognizer.createOnDeviceSpeechRecognizer(context)
    }

    companion object {
        fun isSupported(context: Context): Boolean = Build.VERSION.SDK_INT >= 31 &&
            runCatching { Api31.available(context) }.getOrDefault(false)
    }
}
