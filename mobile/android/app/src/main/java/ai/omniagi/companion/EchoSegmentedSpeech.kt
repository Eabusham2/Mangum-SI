package ai.omniagi.companion

import android.annotation.TargetApi
import android.content.Context
import android.content.Intent
import android.media.AudioFormat
import android.os.Bundle
import android.os.Handler
import android.os.ParcelFileDescriptor
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.system.Os
import android.system.OsConstants
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/** Recognizes only the local AEC recorder's PCM while the current reply owns playback. */
@TargetApi(33)
internal class EchoSegmentedSpeech private constructor(
    private val recognizer: SpeechRecognizer,
    private val pipe: PlaybackPcmPipe,
    private val main: Handler,
    private val currentRoute: () -> Boolean,
    private val completed: (EchoSegmentedSpeech, CompanionPlaybackInputReceipt.Outcome) -> Unit,
    reply: String,
) : RecognitionListener {
    private val receipt = CompanionPlaybackInputReceipt(reply)
    private val expectingSilence = AtomicBoolean()
    private val captureFailure = AtomicBoolean()
    private var quietFrames = 0 // Capture worker only.
    private var closed = false
    private var sealed = false
    var heardCue = false
        private set
    private val readerDeadline = Runnable { if (!pipe.hasReaderProgress()) unavailable() }
    private val utteranceDeadline = Runnable { unavailable() }
    private val finalDeadline = Runnable { unavailable() }

    private fun start(locale: Locale) {
        recognizer.setRecognitionListener(this)
        recognizer.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            .putExtra(RecognizerIntent.EXTRA_LANGUAGE, locale.toLanguageTag())
            .putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
            .putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE, pipe.source)
            .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_CHANNEL_COUNT, 1)
            .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
            .putExtra(RecognizerIntent.EXTRA_AUDIO_SOURCE_SAMPLING_RATE, EchoControlledSpeechMonitor.SAMPLE_RATE)
            .putExtra(RecognizerIntent.EXTRA_SEGMENTED_SESSION, RecognizerIntent.EXTRA_AUDIO_SOURCE))
        main.postDelayed(readerDeadline, 1_800)
    }

    fun frame(samples: ShortArray, rms: Double) {
        if (captureFailure.get()) return
        if (!pipe.write(samples)) {
            loseCapture()
            return
        }
        if (!expectingSilence.get()) return
        quietFrames = if (rms < 0.035) quietFrames + 1 else 0
        if (quietFrames >= 28 && expectingSilence.compareAndSet(true, false)) main.post { finishInput() }
    }

    fun loseCapture() {
        if (captureFailure.compareAndSet(false, true)) main.post { unavailable() }
    }

    fun speechObserved() {
        if (closed || heardCue) return
        heardCue = true
        if (captureFailure.get() || !currentRoute()) { unavailable(); return }
        receipt.speechObserved()
        expectingSilence.set(true)
        // Very long speech still must not hold the playback-input pipe open indefinitely.
        main.postDelayed(utteranceDeadline, 12_000)
    }

    private fun finishInput() {
        if (closed || sealed || !heardCue) return
        if (captureFailure.get() || !currentRoute() || !pipe.seal()) { unavailable(); return }
        sealed = true
        receipt.sourceSealed()
        expectingSilence.set(false)
        main.removeCallbacks(utteranceDeadline)
        main.postDelayed(finalDeadline, 1_500)
    }

    override fun onSegmentResults(segmentResults: Bundle) {
        if (closed) return
        if (captureFailure.get() || !currentRoute() || !pipe.hasReaderProgress()) { unavailable(); return }
        receipt.segment(segmentResults.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull())
    }

    override fun onEndOfSegmentedSession() {
        if (closed) return
        val counts = if (!captureFailure.get() && currentRoute()) pipe.counts() else null
        val outcome = receipt.acknowledgeEnd(counts?.first ?: 0, counts?.second ?: -1)
        finish(outcome)
    }

    // A recognizer may ignore EXTRA_AUDIO_SOURCE and start its own mic. Ordinary
    // microphone results, partial text, readiness and sound level never qualify.
    override fun onResults(results: Bundle?) = unavailable()
    override fun onPartialResults(partialResults: Bundle?) = Unit
    override fun onError(error: Int) = unavailable()
    override fun onReadyForSpeech(params: Bundle?) = Unit
    override fun onBeginningOfSpeech() = Unit
    override fun onEndOfSpeech() = Unit
    override fun onRmsChanged(rmsdB: Float) = Unit
    override fun onBufferReceived(buffer: ByteArray?) = Unit
    override fun onEvent(eventType: Int, params: Bundle?) = Unit

    private fun unavailable() = finish(CompanionPlaybackInputReceipt.Outcome.Unavailable)

    private fun finish(outcome: CompanionPlaybackInputReceipt.Outcome) {
        if (closed) return
        close()
        completed(this, outcome)
    }

    fun close() {
        if (closed) return
        closed = true
        expectingSilence.set(false)
        main.removeCallbacks(readerDeadline)
        main.removeCallbacks(utteranceDeadline)
        main.removeCallbacks(finalDeadline)
        pipe.close()
        runCatching { recognizer.cancel() }
        runCatching { recognizer.destroy() }
    }

    companion object {
        fun open(context: Context, locale: Locale, reply: String, main: Handler, currentRoute: () -> Boolean,
                 completed: (EchoSegmentedSpeech, CompanionPlaybackInputReceipt.Outcome) -> Unit): EchoSegmentedSpeech? {
            val pipe = PlaybackPcmPipe.open() ?: return null
            val recognizer = runCatching { SpeechRecognizer.createOnDeviceSpeechRecognizer(context) }.getOrNull()
            if (recognizer == null) { pipe.close(); return null }
            val input = EchoSegmentedSpeech(recognizer, pipe, main, currentRoute, completed, reply)
            return try { input.start(locale); input } catch (_: Exception) { input.close(); null }
        }
    }
}

/** The only reader of this pipe is the recognizer. Android's FileInputStream.available()
 * queries unread FIFO bytes without consuming them; successful writes alone prove nothing.
 * Keeping our read descriptor open also prevents unread PCM disappearing when the service exits.
 */
@TargetApi(33)
private class PlaybackPcmPipe(val source: ParcelFileDescriptor, private val writer: ParcelFileDescriptor) {
    private val unread = ParcelFileDescriptor.AutoCloseInputStream(source)
    private val pcm = ByteArray(EchoControlledSpeechMonitor.FRAME_SAMPLES * 2)
    private var written = 0
    private var sealed = false
    private var closed = false
    private var failed = false

    @Synchronized fun write(samples: ShortArray): Boolean {
        if (closed || sealed) return true
        if (failed || samples.size * 2 != pcm.size) return false
        for (index in samples.indices) {
            val sample = samples[index].toInt()
            pcm[index * 2] = sample.toByte()
            pcm[index * 2 + 1] = (sample shr 8).toByte()
        }
        // A missing reader must not block audio capture or leave the mic open.
        val count = runCatching { Os.write(writer.fileDescriptor, pcm, 0, pcm.size) }.getOrDefault(-1)
        failed = count != pcm.size
        if (!failed) written += count
        return !failed
    }

    @Synchronized fun hasReaderProgress(): Boolean = !failed && !closed &&
        runCatching { unread.available() < written }.getOrDefault(false)

    @Synchronized fun seal(): Boolean {
        if (failed || closed || sealed) return false
        sealed = runCatching { writer.close() }.isSuccess
        return sealed
    }

    @Synchronized fun counts(): Pair<Int, Int>? {
        if (failed || closed || !sealed) return null
        return runCatching { written to unread.available() }.getOrNull()
    }

    @Synchronized fun close() {
        if (closed) return
        closed = true
        runCatching { writer.close() }
        runCatching { unread.close() }
        pcm.fill(0)
    }

    companion object {
        fun open(): PlaybackPcmPipe? {
            val pipe = runCatching { ParcelFileDescriptor.createPipe() }.getOrNull() ?: return null
            return try {
                val fd = pipe[1].fileDescriptor
                val flags = Os.fcntlInt(fd, OsConstants.F_GETFL, 0)
                Os.fcntlInt(fd, OsConstants.F_SETFL, flags or OsConstants.O_NONBLOCK)
                PlaybackPcmPipe(pipe[0], pipe[1])
            } catch (_: Exception) {
                pipe.forEach { runCatching { it.close() } }
                null
            }
        }
    }
}
