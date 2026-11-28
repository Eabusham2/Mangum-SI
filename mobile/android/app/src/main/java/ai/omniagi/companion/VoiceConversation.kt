package ai.omniagi.companion

/** The activity and Android service adapter call these only on the main thread. */
internal interface CompanionVoiceAudio {
    fun prepare(ready: (String?) -> Unit)
    fun listen(completion: (String?, String?) -> Unit)
    fun finishListening()
    fun stopListening()
    fun speak(text: String, monitor: CompanionVoicePlaybackMonitor?, completion: (Boolean) -> Unit)
    fun interruptPlayback(whenQuiet: (Boolean) -> Unit)
    fun close()
}

internal data class CompanionVoicePlaybackMonitor(val availability: (Boolean) -> Unit, val activity: () -> Unit)

internal class VoiceConversation(private val report: (Stage, String?) -> Unit) {
    enum class Stage { IDLE, OPENING, LISTENING, WAITING, SPEAKING, INTERRUPTING }

    var stage = Stage.IDLE
        private set
    val isBusy: Boolean get() = stage != Stage.IDLE
    private var ticket = 0L
    private var audio: CompanionVoiceAudio? = null
    private var send: ((String, Long) -> Boolean)? = null
    private var allowSpokenInterrupt = false
    private var monitoring = false

    fun start(audio: CompanionVoiceAudio, allowSpokenInterrupt: Boolean = false, send: (String, Long) -> Boolean) {
        if (isBusy) return
        this.audio = audio
        this.send = send
        this.allowSpokenInterrupt = allowSpokenInterrupt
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

    fun interruptPlayback() {
        val source = audio ?: return
        if (stage != Stage.SPEAKING) return
        val draining = ++ticket
        monitoring = false
        change(Stage.INTERRUPTING)
        source.interruptPlayback { quiet ->
            if (ticket == draining && stage == Stage.INTERRUPTING) {
                if (quiet) listen() else stop("Voice playback could not stop safely.")
            }
        }
    }

    fun receiveReply(text: String?, ticket: Long) {
        if (!isWaiting(ticket)) return
        val reply = text?.trim()
        if (reply.isNullOrEmpty()) { stop("Voice stopped without a completed reply. Check chat before restarting."); return }
        change(Stage.SPEAKING)
        val monitor = if (allowSpokenInterrupt) CompanionVoicePlaybackMonitor(availability = { ready ->
            if (this.ticket == ticket && stage == Stage.SPEAKING) {
                monitoring = ready
                report(stage, if (ready) "Reading reply · listening for interruption" else null)
            }
        }, activity = {
            if (this.ticket == ticket && stage == Stage.SPEAKING && monitoring) interruptPlayback()
        }) else null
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
                change(Stage.WAITING)
                if (send?.invoke(text, listening) != true) stop("The selected Studio brain is no longer ready for that voice turn.")
            }
        }
    }

    private fun change(stage: Stage) {
        this.stage = stage
        report(stage, null)
    }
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
