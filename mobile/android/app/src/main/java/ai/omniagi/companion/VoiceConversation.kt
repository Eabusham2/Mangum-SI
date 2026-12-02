package ai.omniagi.companion

import java.lang.Character.UnicodeScript
import java.text.Normalizer

/** The activity and Android service adapter call these only on the main thread. */
internal interface CompanionVoiceAudio {
    fun prepare(ready: (String?) -> Unit)
    fun listen(completion: (String?, String?) -> Unit)
    fun listenForInterruption(began: () -> Unit, completion: (String?, String?) -> Unit)
    fun finishListening()
    fun finishInterruptionSoon()
    fun stopListening()
    fun speak(text: String, monitor: CompanionVoicePlaybackMonitor?, completion: (Boolean) -> Unit)
    fun interruptPlayback(whenQuiet: (Boolean) -> Unit)
    fun close()
}

internal data class CompanionVoicePlaybackMonitor(
    val availability: (Boolean) -> Unit,
    val activity: () -> Unit,
    /** Accepts only a final transcript from the verified playback-input path. */
    val transcript: (String) -> Boolean,
)

internal class VoiceConversation(private val report: (Stage, String?) -> Unit) {
    enum class Stage { IDLE, OPENING, LISTENING, WAITING, SPEAKING, INTERRUPTING }

    var stage = Stage.IDLE
        private set
    val isBusy: Boolean get() = stage != Stage.IDLE
    private var ticket = 0L
    private var audio: CompanionVoiceAudio? = null
    private var send: ((String, Long) -> Boolean)? = null
    private var stopWaitingTurn: ((Long) -> Unit)? = null
    private var allowSpokenInterrupt = false
    private var monitoring = false
    private class WaitingCapture {
        var listening = true
        var began = false
        var transcript: String? = null
        var settled: SettledReply? = null
    }
    private data class SettledReply(val text: String?)
    private var waitingCapture: WaitingCapture? = null

    fun start(audio: CompanionVoiceAudio, allowSpokenInterrupt: Boolean = false,
              stopWaitingTurn: ((Long) -> Unit)? = null, send: (String, Long) -> Boolean) {
        if (isBusy) return
        this.audio = audio
        this.send = send
        this.allowSpokenInterrupt = allowSpokenInterrupt
        this.stopWaitingTurn = stopWaitingTurn
        val opening = ++ticket
        change(Stage.OPENING)
        audio.prepare { error ->
            if (ticket == opening && stage == Stage.OPENING) {
                if (error == null) listen() else stop(error)
            }
        }
    }

    fun finishListening() {
        if (stage == Stage.LISTENING) audio?.finishListening()
    }

    fun isWaiting(ticket: Long) = stage == Stage.WAITING && ticket == this.ticket

    fun hasPendingInterruption(ticket: Long) = isWaiting(ticket) && waitingCapture?.transcript != null

    fun interruptPlayback() { drainPlayback() }

    private fun drainPlayback(transcript: String? = null): Boolean {
        val source = audio ?: return false
        if (stage != Stage.SPEAKING) return false
        val draining = ++ticket
        monitoring = false
        change(Stage.INTERRUPTING)
        source.interruptPlayback { quiet ->
            if (ticket == draining && stage == Stage.INTERRUPTING) {
                if (!quiet) stop("Voice playback could not stop safely.")
                else if (transcript == null) listen() else submit(transcript, draining)
            }
        }
        return true
    }

    fun receiveReply(text: String?, ticket: Long, mayContinueInterrupted: Boolean = false) {
        if (!isWaiting(ticket)) return
        val capture = waitingCapture
        if (capture?.settled != null) return // Already bound to the only completed turn.
        val transcript = capture?.transcript
        if (transcript != null) {
            retireWaitingCapture()
            if (mayContinueInterrupted) submit(transcript, ++this.ticket)
            else stop("Studio did not confirm the interrupted turn ended safely. Check chat before speaking again.")
            return
        }
        if (capture?.listening == true && capture.began && mayContinueInterrupted) {
            capture.settled = SettledReply(text)
            report(stage, "Finishing your spoken interruption…")
            audio?.finishInterruptionSoon()
            return
        }
        retireWaitingCapture()
        playReply(text, ticket)
    }

    private fun playReply(text: String?, ticket: Long) {
        val reply = text?.trim()
        if (reply.isNullOrEmpty()) { stop("Voice stopped without a completed reply. Check chat before restarting."); return }
        change(Stage.SPEAKING)
        val echo = if (allowSpokenInterrupt) CompanionPlaybackEcho(reply) else null
        val monitor = if (echo != null) CompanionVoicePlaybackMonitor(
            availability = { ready ->
                if (this.ticket == ticket && stage == Stage.SPEAKING) {
                    monitoring = ready
                    report(stage, if (ready) "Reading reply · listening for interruption" else null)
                }
            },
            activity = { if (this.ticket == ticket && stage == Stage.SPEAKING && monitoring) interruptPlayback() },
            transcript = { value ->
                val text = value.trim()
                this.ticket == ticket && stage == Stage.SPEAKING && monitoring &&
                    !echo.matches(speechTokens(text)) && drainPlayback(text)
            },
        ) else null
        audio?.speak(reply, monitor) { completed ->
            if (this.ticket == ticket && stage == Stage.SPEAKING) {
                if (completed) listen() else stop("Voice playback stopped. Start voice to try again.")
            }
        }
    }

    fun stop(message: String? = null) {
        if (!isBusy) return
        ++ticket
        val stoppedAudio = audio
        audio = null
        send = null
        stopWaitingTurn = null
        waitingCapture = null
        allowSpokenInterrupt = false
        monitoring = false
        stage = Stage.IDLE
        stoppedAudio?.close()
        report(stage, message)
    }

    private fun listen() {
        val source = audio ?: return
        val listening = ++ticket
        monitoring = false
        change(Stage.LISTENING)
        source.listen heard@{ transcript, error ->
            if (ticket != listening || stage != Stage.LISTENING) return@heard
            val text = transcript?.trim()
            if (text.isNullOrEmpty() || error != null) {
                stop(error ?: "No speech was recognized. Start voice to try again.")
            } else {
                source.stopListening()
                submit(text, listening)
            }
        }
    }

    private fun submit(text: String, turn: Long) {
        change(Stage.WAITING)
        if (send?.invoke(text, turn) != true) {
            stop("The selected Studio brain is no longer ready for that voice turn.")
        } else if (isWaiting(turn) && allowSpokenInterrupt && stopWaitingTurn != null) {
            listenWhileWaiting(turn)
        }
    }

    private fun retireWaitingCapture() {
        val capture = waitingCapture
        waitingCapture = null
        if (capture?.listening == true) audio?.stopListening()
    }

    private fun listenWhileWaiting(turn: Long) {
        val source = audio ?: return
        val capture = WaitingCapture()
        waitingCapture = capture
        fun current() = waitingCapture === capture && capture.listening && isWaiting(turn)
        source.listenForInterruption(began = { if (current()) capture.began = true }) { final, error ->
            if (!current()) return@listenForInterruption
            capture.listening = false
            source.stopListening()
            val text = final?.trim()?.takeIf { it.isNotEmpty() && error == null }
            val ended = capture.settled
            if (ended != null) {
                retireWaitingCapture()
                if (text == null) playReply(ended.text, turn) else submit(text, ++ticket)
            } else if (text != null) {
                capture.transcript = text
                report(stage, "Waiting for Studio to end the interrupted reply…")
                stopWaitingTurn?.invoke(turn)
            }
        }
    }

    private fun change(stage: Stage) {
        this.stage = stage
        report(stage, null)
    }
}

private val speechWords = Regex("[\\p{L}\\p{N}\\p{M}]+")
private val unspacedScripts = setOf(UnicodeScript.HAN, UnicodeScript.HIRAGANA, UnicodeScript.KATAKANA,
    UnicodeScript.THAI, UnicodeScript.LAO, UnicodeScript.KHMER, UnicodeScript.MYANMAR)

private fun speechTokens(text: String): List<String> = buildList {
    for (word in speechWords.findAll(Normalizer.normalize(text, Normalizer.Form.NFKC).lowercase())) {
        val token = word.value
        var start = 0
        var offset = 0
        while (offset < token.length) {
            val point = token.codePointAt(offset)
            val end = offset + Character.charCount(point)
            if (UnicodeScript.of(point) in unspacedScripts) {
                if (offset > start) add(token.substring(start, offset))
                add(token.substring(offset, end))
                start = end
            }
            offset = end
        }
        if (start < token.length) add(token.substring(start))
    }
}

private class CompanionPlaybackEcho(playback: String) {
    private val spoken = speechTokens(playback)
    private val exact = " ${spoken.joinToString(" ")} "

    fun matches(heard: List<String>): Boolean {
        if (heard.isEmpty() || exact.contains(" ${heard.joinToString(" ")} ")) return true
        // For a reply containing only numbers there is no lexical anchor to
        // distinguish alternate spell-outs from the reply; do not auto-send.
        if (spoken.isNotEmpty() && spoken.all { word -> word.all(Char::isDigit) }) return true
        // Leave contractions, number renderings and small ASR deviations on
        // the safe side. Require at least three matching tokens for a near-echo.
        if (heard.size < 4 || spoken.size < 3) return false
        val limit = minOf(2, heard.size - 3)
        var previous = IntArray(heard.size + 1) { it }
        var current = IntArray(heard.size + 1)
        for (word in spoken) {
            for (index in 1..heard.size) {
                current[index] = minOf(previous[index] + 1, current[index - 1] + 1,
                    previous[index - 1] + if (word == heard[index - 1]) 0 else 1)
            }
            if (current[heard.size] <= limit) return true
            val reusable = previous
            previous = current
            current = reusable
        }
        return false
    }
}

/** Readiness/ordinary results are not source receipts. Require PCM drainage and
 * the segmented-end callback only after Omni seals its own input. */
internal class CompanionPlaybackInputReceipt(playback: String) {
    sealed interface Outcome {
        data class Transcript(val text: String) : Outcome
        data object EchoOnly : Outcome
        data object Unavailable : Outcome
    }

    private val playbackEcho = CompanionPlaybackEcho(playback)
    private val segments = linkedMapOf<String, String>()
    private var speech = false
    private var echo = false
    private var sealed = false
    private var retired = false

    fun speechObserved() { speech = true }

    fun segment(text: String?) {
        if (retired || !speech || text.isNullOrBlank()) return
        val words = speechTokens(text)
        if (words.isEmpty()) return
        if (playbackEcho.matches(words)) echo = true
        else segments.putIfAbsent(words.joinToString(" "), text.trim())
    }

    fun sourceSealed() { sealed = true }

    fun acknowledgeEnd(bytesWritten: Int, bytesUnread: Int): Outcome {
        if (retired) return Outcome.Unavailable
        retired = true
        if (!sealed || !speech || bytesWritten < 6_400 || bytesUnread != 0) return Outcome.Unavailable
        return if (segments.isNotEmpty()) Outcome.Transcript(segments.values.joinToString(" "))
        else if (echo) Outcome.EchoOnly else Outcome.Unavailable
    }
}

/** Only terminal callbacks for the interrupted playback can retire its queue. */
internal class CompanionPlaybackTerminalReceipts(utterances: Collection<String>) {
    private val pending = utterances.toMutableSet()
    val complete: Boolean get() = pending.isEmpty()
    fun acknowledge(utterance: String): Boolean = pending.remove(utterance)
}

/** A level cue only, operating on the positively echo-controlled capture path. */
internal class CompanionSpeechLevelGate {
    private var elapsed = 0.0
    private var voiced = 0.0
    private var fired = false

    fun observe(rms: Double, seconds: Double): Boolean {
        if (fired) return false
        if (!(seconds > 0 && seconds <= 0.15 && rms in 0.0..1.0)) { voiced = 0.0; return false }
        elapsed += seconds
        if (elapsed < 0.20) return false
        voiced = if (rms >= 0.035) voiced + seconds else 0.0
        fired = voiced >= 0.23
        return fired
    }
}

/** A playback echo consumes its old cue. Only new quiet can release one local recognizer retry. */
internal class CompanionPlaybackCueGate {
    enum class Decision { Wait, Speech, RetryRecognition }

    private var level = CompanionSpeechLevelGate()
    private var awaitingQuiet = false
    private var quietSeconds = 0.0
    private var retried = false

    fun rearmAfterRejectedEcho() {
        awaitingQuiet = true
        quietSeconds = 0.0
    }

    fun observe(rms: Double, seconds: Double): Decision {
        if (!awaitingQuiet) return if (level.observe(rms, seconds)) Decision.Speech else Decision.Wait
        quietSeconds = if (rms >= 0.0 && rms < 0.035 && seconds > 0 && seconds <= 0.15) quietSeconds + seconds else 0.0
        if (quietSeconds + 1e-9 < 0.30) return Decision.Wait
        awaitingQuiet = false
        level = CompanionSpeechLevelGate()
        if (retried) return Decision.Wait
        retried = true
        return Decision.RetryRecognition
    }
}

/** Android engines have a maximum request size measured in UTF-16 code units. */
internal fun boundedSpeechChunks(text: String, limit: Int): List<String> {
    require(limit >= 2)
    return buildList {
        var start = 0
        while (start < text.length) {
            var end = start + minOf(limit, text.length - start)
            if (end < text.length) {
                if (text[end - 1].isHighSurrogate() && text[end].isLowSurrogate()) --end
                val space = (end - 1 downTo start + 1).firstOrNull { text[it].isWhitespace() }
                if (space != null) end = space + 1
            }
            add(text.substring(start, end))
            start = end
        }
    }
}
