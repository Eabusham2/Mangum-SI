package ai.omniagi.companion

import android.annotation.TargetApi
import android.content.Context
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.AudioEffect
import android.os.Build
import android.os.SystemClock
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

internal data class EchoPcmConsumer(val frame: (ShortArray, Double) -> Unit, val routeLost: () -> Unit)

/** Owns a positively enabled AEC recording session for a built-in communication route.
 * A qualified frame may also go directly to the on-device recognizer. No PCM goes to Studio.
 */
@TargetApi(31)
internal class EchoControlledSpeechMonitor private constructor(
    private val manager: AudioManager,
    private val recorder: AudioRecord,
    private val echo: AcousticEchoCanceler,
    private val previousMode: Int,
) {
    private val closed = AtomicBoolean()
    private val rearm = AtomicBoolean()
    @Volatile private var frameSink: EchoPcmConsumer? = null
    private var worker: Thread? = null

    fun streamFrames(sink: EchoPcmConsumer?) { frameSink = sink }

    fun rearmLevelCueAfterSilence() { rearm.set(true) }

    fun start(availability: (Boolean) -> Unit, activity: () -> Unit, retryRecognition: () -> Unit): Boolean {
        if (closed.get() || worker != null) return false
        try { recorder.startRecording() } catch (_: Exception) { return false }
        if (recorder.recordingState != AudioRecord.RECORDSTATE_RECORDING) return false
        worker = Thread({ measure(availability, activity, retryRecognition) }, "omni-voice-level").also { it.start() }
        return true
    }

    private fun measure(availability: (Boolean) -> Unit, activity: () -> Unit, retryRecognition: () -> Unit) {
        val samples = ShortArray(FRAME_SAMPLES)
        val gate = CompanionPlaybackCueGate()
        val started = SystemClock.elapsedRealtime()
        val routeDeadline = started + 350
        // A broken TTS engine must not keep the microphone open indefinitely.
        val monitorDeadline = started + 90_000
        var qualified = false
        var filled = 0
        try {
            while (!closed.get() && SystemClock.elapsedRealtime() < monitorDeadline) {
                val count = recorder.read(samples, filled, samples.size - filled, AudioRecord.READ_NON_BLOCKING)
                if (count < 0) break
                filled += count
                val valid = isQualified()
                if (!valid) {
                    filled = 0 // Never measure an unqualified input route.
                    if (qualified || SystemClock.elapsedRealtime() >= routeDeadline) break
                } else {
                    if (!qualified) { qualified = true; availability(true) }
                    if (filled == samples.size) {
                        var sum = 0.0
                        for (sample in samples) {
                            val normalized = sample / 32768.0
                            sum += normalized * normalized
                        }
                        filled = 0
                        val rms = sqrt(sum / samples.size)
                        if (closed.get()) break
                        frameSink?.let { sink ->
                            if (isQualified(requireActiveEffect = true)) sink.frame(samples, rms) else sink.routeLost()
                        }
                        if (rearm.getAndSet(false)) gate.rearmAfterRejectedEcho()
                        when (gate.observe(rms, samples.size.toDouble() / SAMPLE_RATE)) {
                            CompanionPlaybackCueGate.Decision.Speech -> if (isQualified()) activity()
                            CompanionPlaybackCueGate.Decision.RetryRecognition -> if (isQualified(requireActiveEffect = true)) retryRecognition()
                            CompanionPlaybackCueGate.Decision.Wait -> Unit
                        }
                    }
                }
                if (count == 0) Thread.sleep(8)
            }
        } catch (_: Exception) {
            // The built-in route can disappear during playback. Revert to manual interruption.
        } finally {
            if (!closed.get()) frameSink?.routeLost?.invoke()
            samples.fill(0)
            releaseRecording()
            if (!closed.get()) availability(false)
        }
    }

    fun isQualified(requireActiveEffect: Boolean = false): Boolean = !closed.get() && runCatching {
        val capture = recorder.activeRecordingConfiguration ?: return@runCatching false
        manager.mode == AudioManager.MODE_IN_COMMUNICATION && builtInOutput(manager) &&
            recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING &&
            recorder.routedDevice?.type == AudioDeviceInfo.TYPE_BUILTIN_MIC &&
            capture.clientAudioSessionId == recorder.audioSessionId && !capture.isClientSilenced &&
            echo.hasControl() && echo.enabled && (!requireActiveEffect ||
                capture.audioSource == MediaRecorder.AudioSource.VOICE_COMMUNICATION &&
                capture.effects.any { it.type == AudioEffect.EFFECT_TYPE_AEC })
    }.getOrDefault(false)

    fun close() {
        if (!closed.compareAndSet(false, true)) return
        frameSink = null
        // Stop the microphone now. The worker releases the recording objects after its current read returns.
        runCatching { recorder.stop() }
        if (worker == null) releaseRecording()
        runCatching { if (manager.mode == AudioManager.MODE_IN_COMMUNICATION) manager.mode = previousMode }
    }

    private fun releaseRecording() {
        runCatching { recorder.stop() }
        runCatching { echo.release() }
        runCatching { recorder.release() }
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        const val FRAME_SAMPLES = SAMPLE_RATE / 50

        fun open(context: Context): EchoControlledSpeechMonitor? {
            if (Build.VERSION.SDK_INT < 31 || !AcousticEchoCanceler.isAvailable()) return null
            val manager = context.getSystemService(AudioManager::class.java) ?: return null
            val previous = manager.mode
            if (previous != AudioManager.MODE_NORMAL) return null // Never take over another communication route.
            var recorder: AudioRecord? = null
            var echo: AcousticEchoCanceler? = null
            var keep = false
            try {
                manager.mode = AudioManager.MODE_IN_COMMUNICATION
                if (manager.mode != AudioManager.MODE_IN_COMMUNICATION || !builtInOutput(manager)) return null
                val minimum = AudioRecord.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
                if (minimum <= 0) return null
                recorder = AudioRecord.Builder().setAudioSource(MediaRecorder.AudioSource.VOICE_COMMUNICATION)
                    .setPrivacySensitive(true)
                    .setAudioFormat(AudioFormat.Builder().setSampleRate(SAMPLE_RATE).setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
                    .setBufferSizeInBytes(maxOf(minimum, SAMPLE_RATE / 5)).build()
                if (recorder.state != AudioRecord.STATE_INITIALIZED) return null
                echo = AcousticEchoCanceler.create(recorder.audioSessionId) ?: return null
                if (!echo.hasControl() || echo.setEnabled(true) != AudioEffect.SUCCESS || !echo.enabled) return null
                keep = true
                return EchoControlledSpeechMonitor(manager, recorder, echo, previous)
            } catch (_: Exception) {
                return null
            } finally {
                if (!keep) {
                    runCatching { echo?.release() }
                    runCatching { recorder?.release() }
                    runCatching { if (manager.mode == AudioManager.MODE_IN_COMMUNICATION) manager.mode = previous }
                }
            }
        }

        private fun builtInOutput(manager: AudioManager): Boolean {
            val route = manager.communicationDevice?.type
            return route == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER || route == AudioDeviceInfo.TYPE_BUILTIN_EARPIECE
        }
    }
}
