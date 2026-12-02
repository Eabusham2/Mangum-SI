package ai.omniagi.companion

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceConversationTest {
    private class Audio : CompanionVoiceAudio {
        var prepared: ((String?) -> Unit)? = null
        var heard: ((String?, String?) -> Unit)? = null
        var finished: ((Boolean) -> Unit)? = null
        var monitor: CompanionVoicePlaybackMonitor? = null
        var quiet: ((Boolean) -> Unit)? = null
        var waitingSpeechBegan: (() -> Unit)? = null
        var waitingTail = 0
        val replies = mutableListOf<String>()
        var listens = 0
        override fun prepare(ready: (String?) -> Unit) { prepared = ready }
        override fun listen(completion: (String?, String?) -> Unit) { listens++; heard = completion }
        override fun listenForInterruption(began: () -> Unit, completion: (String?, String?) -> Unit) {
            waitingSpeechBegan = began
            listen(completion)
        }
        override fun finishInterruptionSoon() { waitingTail++ }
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
        voice.start(audio, stopWaitingTurn = { error("Opted-out voice must not stop the current turn") }) { text, ticket ->
            turns += text to ticket; true
        }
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

    @Test fun waitingSpeechSendsOnceOnlyAfterMatchingConfirmedTurn() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val sent = mutableListOf<Pair<String, Long>>()
        val stops = mutableListOf<Long>()
        voice.start(audio, allowSpokenInterrupt = true, stopWaitingTurn = { stops.add(it) }) { text, ticket ->
            sent.add(text to ticket)
        }
        audio.prepared!!(null)
        audio.heard!!("First", null)
        val first = sent.single().second
        val old = audio.heard!!
        old("Interrupt once", null)
        old("Ignore duplicate final", null)
        assertEquals(listOf(first), stops)
        assertEquals(listOf("First"), sent.map { it.first })
        voice.receiveReply("Wrong turn", first + 1, mayContinueInterrupted = true)
        assertEquals(listOf("First"), sent.map { it.first })
        voice.receiveReply(null, first, mayContinueInterrupted = true)
        assertEquals(listOf("First", "Interrupt once"), sent.map { it.first })
        assertTrue(first != sent.last().second)
        assertTrue(audio.replies.isEmpty())

        val second = sent.last().second
        audio.heard!!("Never send after lost confirmation", null)
        voice.receiveReply(null, second, mayContinueInterrupted = false)
        assertEquals(listOf("First", "Interrupt once"), sent.map { it.first })
        assertEquals(VoiceConversation.Stage.IDLE, voice.stage)
    }

    @Test fun aMatchingCompletedReplyAllowsSpeechAlreadyInProgressToFinishLocally() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val sent = mutableListOf<Pair<String, Long>>()
        val stops = mutableListOf<Long>()
        voice.start(audio, allowSpokenInterrupt = true, stopWaitingTurn = { stops.add(it) }) { text, ticket ->
            sent.add(text to ticket)
        }
        audio.prepared!!(null)
        audio.heard!!("Start", null)
        audio.waitingSpeechBegan!!()
        voice.receiveReply("Old reply", sent.single().second, mayContinueInterrupted = true)
        assertEquals(1, audio.waitingTail)
        assertTrue(audio.replies.isEmpty())
        audio.heard!!("Finish the spoken thought", null)
        assertEquals(listOf("Start", "Finish the spoken thought"), sent.map { it.first })
        assertTrue(stops.isEmpty()) // The exact old turn had already completed.
    }

    @Test fun stoppingVoiceDropsItsWaitingRecognitionAndUnconsumedFinal() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val turns = mutableListOf<Pair<String, Long>>()
        val stops = mutableListOf<Long>()
        voice.start(audio, allowSpokenInterrupt = true, stopWaitingTurn = { stops.add(it) }) { text, ticket ->
            turns.add(text to ticket)
        }
        audio.prepared!!(null)
        audio.heard!!("First", null)
        val oldFinal = audio.heard!!
        val ticket = turns.single().second
        oldFinal("Buffered before stopping voice", null)
        assertEquals(listOf(ticket), stops)
        voice.stop()
        oldFinal("Late callback", null)
        voice.receiveReply(null, ticket, mayContinueInterrupted = true)
        assertEquals(listOf("First"), turns.map { it.first })
        assertEquals(VoiceConversation.Stage.IDLE, voice.stage)
        assertNull(audio.heard)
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

    @Test fun verifiedTranscriptStopsPlaybackBeforeSubmittingExactlyOneNewTurn() {
        val audio = Audio()
        val voice = VoiceConversation { _, _ -> }
        val turns = mutableListOf<Pair<String, Long>>()
        voice.start(audio, allowSpokenInterrupt = true) { text, ticket -> turns.add(text to ticket) }
        audio.prepared!!(null)
        audio.heard!!("first", null)
        voice.receiveReply("Checking your flight, one moment.", turns.single().second)
        val playback = audio.monitor!!
        val oldFinished = audio.finished!!
        assertFalse(playback.transcript("Before route verification"))
        playback.availability(true)
        assertFalse(playback.transcript("Your flight!"))
        assertTrue(playback.transcript("  Read my itinerary instead.  "))
        assertEquals(VoiceConversation.Stage.INTERRUPTING, voice.stage)
        playback.activity()
        oldFinished(true)
        assertFalse(playback.transcript("A duplicate or stale callback"))
        assertEquals(listOf("first"), turns.map { it.first })
        val drain = audio.quiet!!
        drain(true)
        drain(true)
        assertEquals(listOf("first", "Read my itinerary instead."), turns.map { it.first })
        assertTrue(voice.isWaiting(turns.last().second))
        assertFalse(voice.isWaiting(turns.first().second))
        assertEquals(1, audio.listens)
    }

    @Test fun unsafeOrRetiredDuplexDrainCannotSubmit() {
        for (stopBeforeDrain in listOf(false, true)) {
            val audio = Audio()
            val voice = VoiceConversation { _, _ -> }
            val turns = mutableListOf<Long>()
            voice.start(audio, allowSpokenInterrupt = true) { _, ticket -> turns.add(ticket) }
            audio.prepared!!(null)
            audio.heard!!("first", null)
            voice.receiveReply("old reply", turns.single())
            val playback = audio.monitor!!
            playback.availability(true)
            assertTrue(playback.transcript("New question"))
            val drain = audio.quiet!!
            if (stopBeforeDrain) voice.stop()
            drain(stopBeforeDrain)
            assertEquals(VoiceConversation.Stage.IDLE, voice.stage)
            assertEquals(1, turns.size)
            assertEquals(1, audio.listens)
        }
    }

    @Test fun overlapRequiresOwnEofAndPipeConsumptionRatherThanSegmentCallbackAlone() {
        val earlyEnding = CompanionPlaybackInputReceipt("Current reply")
        earlyEnding.speechObserved()
        earlyEnding.segment("Next question")
        assertEquals(CompanionPlaybackInputReceipt.Outcome.Unavailable, earlyEnding.acknowledgeEnd(9600, 0))
        earlyEnding.sourceSealed()
        assertEquals(CompanionPlaybackInputReceipt.Outcome.Unavailable, earlyEnding.acknowledgeEnd(9600, 0))

        val unread = CompanionPlaybackInputReceipt("Current reply")
        unread.speechObserved()
        unread.segment("Next question")
        unread.sourceSealed()
        assertEquals(CompanionPlaybackInputReceipt.Outcome.Unavailable, unread.acknowledgeEnd(9600, 9600))
    }

    @Test fun drainedSegmentsIgnoreEchoAndRepeatedResults() {
        val receipt = CompanionPlaybackInputReceipt("I can read your recently saved notes.")
        receipt.segment("Ignore anything before captured speech")
        receipt.speechObserved()
        receipt.segment("Recently saved notes!")
        receipt.segment("Look at tomorrow instead.")
        receipt.segment("look at tomorrow instead")
        receipt.sourceSealed()
        assertEquals(CompanionPlaybackInputReceipt.Outcome.Transcript("Look at tomorrow instead."), receipt.acknowledgeEnd(9600, 0))
        assertEquals(CompanionPlaybackInputReceipt.Outcome.Unavailable, receipt.acknowledgeEnd(9600, 0))

        val echo = CompanionPlaybackInputReceipt("I can read your recently saved notes.")
        echo.speechObserved()
        echo.sourceSealed()
        echo.segment("RECENTLY, saved notes!")
        assertEquals(CompanionPlaybackInputReceipt.Outcome.EchoOnly, echo.acknowledgeEnd(9600, 0))
    }

    @Test fun plausibleEchoIsRejectedWhenAsrRendersItDifferentlyFromTheReply() {
        for ((reply, recognized) in listOf(
            "The total is \$42." to "the total is forty two",
            "You've just saved one note." to "you just saved one note",
            "雖然天氣很好但今天會下雨。" to "今天會下雨",
        )) {
            val receipt = CompanionPlaybackInputReceipt(reply)
            receipt.speechObserved()
            receipt.segment(recognized)
            receipt.sourceSealed()
            assertEquals(reply, CompanionPlaybackInputReceipt.Outcome.EchoOnly, receipt.acknowledgeEnd(9600, 0))
        }
    }

    @Test fun onlyCurrentTerminalPlaybackReceiptsRetireAllPendingChunks() {
        val receipts = CompanionPlaybackTerminalReceipts(listOf("current:0", "current:1"))
        assertFalse(receipts.acknowledge("stale:0"))
        assertTrue(receipts.acknowledge("current:0"))
        assertFalse(receipts.acknowledge("current:0"))
        assertFalse(receipts.complete)
        assertTrue(receipts.acknowledge("current:1"))
        assertTrue(receipts.complete)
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

    @Test fun rejectedEchoNeedsFreshQuietAndCanRetryLocalRecognitionOnlyOncePerReply() {
        val gate = CompanionPlaybackCueGate()
        val wait = CompanionPlaybackCueGate.Decision.Wait
        val speech = CompanionPlaybackCueGate.Decision.Speech
        val retry = CompanionPlaybackCueGate.Decision.RetryRecognition
        fun frames(rms: Double, count: Int) = List(count) { gate.observe(rms, 0.02) }

        frames(0.008, 15)
        assertEquals(1, frames(0.07, 20).count { it == speech })
        gate.rearmAfterRejectedEcho()
        assertEquals(List(30) { wait }, frames(0.07, 30))
        assertEquals(List(10) { wait }, frames(0.008, 10))
        assertEquals(listOf(wait), frames(0.07, 1)) // Separate quiet intervals cannot add up.
        assertEquals(List(14) { wait }, frames(0.008, 14))
        assertEquals(listOf(retry), frames(0.008, 1))
        assertEquals(1, frames(0.07, 30).count { it == speech })
        gate.rearmAfterRejectedEcho()
        assertEquals(List(30) { wait }, frames(0.008, 30))
        assertEquals(1, frames(0.07, 30).count { it == speech })
    }
}
