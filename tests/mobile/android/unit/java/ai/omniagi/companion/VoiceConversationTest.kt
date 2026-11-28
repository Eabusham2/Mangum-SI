package ai.omniagi.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class VoiceConversationTest {
    private class Audio : CompanionVoiceAudio {
        var prepared: ((String?) -> Unit)? = null
        var heard: ((String?, String?) -> Unit)? = null
        var finished: ((Boolean) -> Unit)? = null
        var monitor: CompanionVoicePlaybackMonitor? = null
        var quiet: ((Boolean) -> Unit)? = null
        val replies = mutableListOf<String>()
        var listens = 0
        override fun prepare(ready: (String?) -> Unit) { prepared = ready }
        override fun listen(completion: (String?, String?) -> Unit) { listens++; heard = completion }
        override fun finishListening() = Unit
        override fun stopListening() { heard = null }
        override fun speak(text: String, monitor: CompanionVoicePlaybackMonitor?, completion: (Boolean) -> Unit) {
            replies += text; finished = completion; this.monitor = monitor
        }
        override fun interruptPlayback(whenQuiet: (Boolean) -> Unit) { quiet = whenQuiet }
        override fun close() { heard = null; finished = null; quiet = null; monitor = null }
    }

    @Test fun speechAlternatesWithExactlyOneCorrelatedStudioTurn() {
        val audio = Audio()
        val turns = mutableListOf<Pair<String, Long>>()
        val voice = VoiceConversation { _, _ -> }
        voice.start(audio) { text, ticket -> turns += text to ticket; true }
        audio.prepared!!(null)
        val heard = audio.heard!!
        heard("  hello Studio  ", null)
        heard("late repeat", null)
        assertEquals(listOf("hello Studio"), turns.map { it.first })
        assertNull(audio.heard)
        voice.receiveReply("wrong reply", -1)
        assertEquals(emptyList<String>(), audio.replies)
        voice.receiveReply("real reply", turns.single().second)
        assertEquals(listOf("real reply"), audio.replies)
        assertEquals(1, audio.listens)
        assertNull(audio.monitor)
        val done = audio.finished!!
        done(true)
        done(true)
        assertEquals(VoiceConversation.Stage.LISTENING, voice.stage)
        assertEquals(2, audio.listens)
    }

    @Test fun stoppedPermissionAndLateRepliesCannotOpenOrReadAudio() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val turns = mutableListOf<Long>()
        val send: (String, Long) -> Boolean = { _, ticket -> turns.add(ticket) }
        voice.start(audio, send = send)
        val oldPermission = audio.prepared!!
        voice.stop()
        oldPermission(null)
        assertEquals(0, audio.listens)
        voice.start(audio, send = send)
        audio.prepared!!(null)
        audio.heard!!("test", null)
        voice.stop()
        voice.receiveReply("late reply", turns.single())
        assertEquals(VoiceConversation.Stage.IDLE, voice.stage)
        assertEquals(emptyList<String>(), audio.replies)
    }

    @Test fun emptyRecognitionAndUnconfirmedReplyDoNotTriggerNextTurn() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val turns = mutableListOf<Long>()
        val send: (String, Long) -> Boolean = { _, ticket -> turns.add(ticket) }
        voice.start(audio, send = send)
        audio.prepared!!(null)
        audio.heard!!("  ", null)
        assertEquals(emptyList<Long>(), turns)
        voice.start(audio, send = send)
        audio.prepared!!(null)
        audio.heard!!("will fail", null)
        voice.receiveReply(null, turns.single())
        assertEquals(VoiceConversation.Stage.IDLE, voice.stage)
        assertEquals(emptyList<String>(), audio.replies)
        assertEquals(2, audio.listens)
    }

    @Test fun chunksBoundSpeechInputWithoutSplittingUnicode() {
        assertEquals(listOf("one ", "🙂 ", "three"), boundedSpeechChunks("one 🙂 three", 5))
        assertEquals(listOf("12", "🙂3", "4"), boundedSpeechChunks("12🙂34", 3))
    }

    @Test fun interruptionsKeepRecognitionClosedUntilPlaybackIsQuiet() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val turns = mutableListOf<Long>()
        voice.start(audio, allowSpokenInterrupt = true) { _, ticket -> turns.add(ticket) }
        audio.prepared!!(null)
        val oldRecognition = audio.heard!!
        oldRecognition("first", null)
        voice.receiveReply("reply", turns.single())
        val monitor = audio.monitor!!
        val oldFinished = audio.finished!!
        monitor.activity()
        assertEquals(VoiceConversation.Stage.SPEAKING, voice.stage)
        monitor.availability(true)
        monitor.activity()
        oldFinished(true)
        oldRecognition("echo", null)
        assertEquals(VoiceConversation.Stage.INTERRUPTING, voice.stage)
        assertEquals(1, audio.listens)
        assertEquals(1, turns.size)
        audio.quiet!!(true)
        assertEquals(VoiceConversation.Stage.LISTENING, voice.stage)
        assertEquals(2, audio.listens)
        audio.heard!!("second", null)
        voice.receiveReply("reply again", turns.last())
        voice.interruptPlayback()
        val lateDrain = audio.quiet!!
        voice.stop()
        lateDrain(true)
        assertEquals(VoiceConversation.Stage.IDLE, voice.stage)
        assertEquals(2, audio.listens)
    }

    @Test fun failedPlaybackStopDoesNotOpenRecognition() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val turns = mutableListOf<Long>()
        voice.start(audio) { _, ticket -> turns.add(ticket) }
        audio.prepared!!(null)
        audio.heard!!("first", null)
        voice.receiveReply("reply", turns.single())
        voice.interruptPlayback()
        audio.quiet!!(false)
        assertEquals(VoiceConversation.Stage.IDLE, voice.stage)
        assertEquals(1, audio.listens)
    }

    @Test fun monitorRequiresSustainedSpeechLevelAndTriggersOnce() {
        val gate = CompanionSpeechLevelGate()
        repeat(8) { assertEquals(false, gate.observe(0.008, 0.05)) }
        repeat(4) { assertEquals(false, gate.observe(0.06, 0.05)) }
        assertEquals(false, gate.observe(0.009, 0.05))
        repeat(4) { assertEquals(false, gate.observe(0.06, 0.05)) }
        assertEquals(true, gate.observe(0.06, 0.05))
        assertEquals(false, gate.observe(0.06, 0.05))
    }
}
