// Compile with OmniCompanion/VoiceConversation.swift using the macOS Swift SDK.
import Foundation

@MainActor
private final class TestAudio: CompanionVoiceAudio {
    var heard: ((Result<String, Error>) -> Void)?
    var finished: ((Bool) -> Void)?
    var spoken = [String]()
    var listenCount = 0
    var pausePermission: CheckedContinuation<Void, Error>?
    var holdPermission = false
    var monitor: CompanionVoicePlaybackMonitor?
    var quiet: ((Bool) -> Void)?

    func authorize() async throws {
        if holdPermission { try await withCheckedThrowingContinuation { pausePermission = $0 } }
    }
    func listen(_ completion: @escaping (Result<String, Error>) -> Void) throws {
        listenCount += 1
        heard = completion
    }
    func listenForInterruption(began: @escaping () -> Void, completion: @escaping (Result<String, Error>) -> Void) throws {
        try listen(completion)
    }
    func finishListening() {}
    func finishInterruptionSoon() {}
    func speak(_ text: String, monitor: CompanionVoicePlaybackMonitor?, completion: @escaping (Bool) -> Void) throws {
        spoken.append(text)
        self.monitor = monitor
        finished = completion
    }
    func interruptPlayback(whenQuiet: @escaping (Bool) -> Void) { quiet = whenQuiet }
    func stop() { heard = nil; finished = nil; monitor = nil; quiet = nil }
}

@main
private enum CompanionVoiceChecks {
    @MainActor static func main() async {
        let audio = TestAudio()
        let voice = CompanionVoiceConversation()
        var turns: [(String, UUID)] = []
        let send: (String, UUID) -> Bool = { text, ticket in turns.append((text, ticket)); return true }

        voice.start(audio: audio, send: send)
        await Task.yield()
        precondition(voice.state == .listening && audio.listenCount == 1, "Start must open exactly one mic turn")
        let firstMic = audio.heard
        firstMic?(.success("  hello Studio  "))
        firstMic?(.success("duplicate callback"))
        precondition(voice.state == .waiting && audio.heard == nil && turns.map(\.0) == ["hello Studio"],
                     "Only one trimmed transcript can enter chat; release the microphone first")
        voice.receiveReply("wrong turn", ticket: UUID())
        precondition(audio.spoken.isEmpty, "Unrelated chat replies must not be read aloud")
        voice.receiveReply("  reply one  ", ticket: turns[0].1)
        let firstSpeech = audio.finished
        precondition(voice.state == .speaking && audio.spoken == ["reply one"] && audio.listenCount == 1,
                     "Speak only the owned reply and never listen over it")
        precondition(audio.monitor == nil, "Default voice may not open a playback microphone")
        firstSpeech?(true)
        precondition(voice.state == .listening && audio.listenCount == 2, "Resume only after speech playback finishes")
        firstSpeech?(true)
        firstMic?(.success("old mic"))
        precondition(voice.state == .listening && turns.count == 1 && audio.listenCount == 2,
                     "Older callbacks must not affect a later microphone turn")
        audio.heard?(.success("second turn"))
        voice.foregroundChanged(active: false)
        voice.receiveReply("late reply", ticket: turns[1].1)
        voice.foregroundChanged(active: true)
        precondition(voice.state == .idle && audio.spoken == ["reply one"] && audio.listenCount == 2,
                     "Background stops audio and does not resume without consent")

        audio.holdPermission = true
        voice.start(audio: audio, send: send)
        await Task.yield()
        precondition(voice.state == .permission && audio.pausePermission != nil)
        voice.foregroundChanged(active: false, background: true)
        audio.pausePermission?.resume()
        await Task.yield()
        voice.foregroundChanged(active: true)
        precondition(voice.state == .idle && audio.listenCount == 2, "Late permission must not open the mic after leaving")
        audio.holdPermission = false

        voice.start(audio: audio, send: send)
        await Task.yield()
        audio.heard?(.success(" \n "))
        precondition(voice.state == .idle && turns.count == 2, "Empty recognition must not send a chat turn")

        voice.start(audio: audio, send: send)
        await Task.yield()
        audio.heard?(.success("will fail"))
        voice.receiveReply(nil, ticket: turns[2].1)
        precondition(voice.state == .idle && audio.spoken == ["reply one"], "Failed or unconfirmed replies are never spoken")

        voice.start(audio: audio, allowSpokenInterrupt: true, send: send)
        await Task.yield()
        let oldRecognition = audio.heard
        oldRecognition?(.success("turn to interrupt"))
        voice.receiveReply("voice reply", ticket: turns.last!.1)
        let monitor = audio.monitor!
        let staleSpeechEnd = audio.finished
        let listenCount = audio.listenCount
        monitor.activity()
        precondition(voice.state == .speaking, "Unqualified microphone activity cannot interrupt playback")
        monitor.availability(true)
        monitor.activity()
        staleSpeechEnd?(true)
        oldRecognition?(.success("reply echo"))
        precondition(voice.state == .interrupting && audio.listenCount == listenCount && turns.count == 4,
                     "Interrupt must keep recognition and its outbound messages closed until playback is quiet")
        audio.quiet?(true)
        precondition(voice.state == .listening && audio.listenCount == listenCount + 1)
        audio.heard?(.success("next turn"))
        voice.receiveReply("manually interrupted reply", ticket: turns.last!.1)
        voice.interruptPlayback()
        precondition(voice.state == .interrupting)
        let lateQuiet = audio.quiet
        voice.foregroundChanged(active: false)
        lateQuiet?(true)
        precondition(voice.state == .idle && audio.listenCount == listenCount + 1, "Late playback drain cannot reopen a stopped mic")
        voice.foregroundChanged(active: true)
        voice.start(audio: audio, send: send)
        await Task.yield()
        audio.heard?(.success("one last turn"))
        voice.receiveReply("manually stopped reply", ticket: turns.last!.1)
        voice.interruptPlayback()
        audio.quiet?(false)
        precondition(voice.state == .idle && audio.listenCount == listenCount + 2, "A failed speaker stop must never open recognition")

        voice.start(audio: audio, allowSpokenInterrupt: true, send: send)
        await Task.yield()
        audio.heard?(.success("test duplex"))
        voice.receiveReply("The weather report is sunny today", ticket: turns.last!.1)
        let duplex = audio.monitor!, latePlayback = audio.finished
        let beforeDuplex = turns.count
        duplex.availability(true)
        precondition(!duplex.transcript("weather report"), "Audio loopback must not become a new turn")
        precondition(voice.state == .speaking && turns.count == beforeDuplex)
        precondition(duplex.transcript("Could you check tomorrow instead"))
        latePlayback?(true)
        precondition(!duplex.transcript("duplicate microphone callback"))
        precondition(voice.state == .waiting && turns.count == beforeDuplex + 1 &&
                     turns.last?.0 == "Could you check tomorrow instead",
                     "A final duplex transcript must submit once without waiting for a second utterance")
        voice.stop()

        var gate = CompanionSpeechLevelGate()
        for _ in 0..<8 { precondition(!gate.observe(rms: 0.008, seconds: 0.05)) }
        for _ in 0..<4 { precondition(!gate.observe(rms: 0.06, seconds: 0.05)) }
        precondition(!gate.observe(rms: 0.009, seconds: 0.05), "A brief neighboring sound must not interrupt")
        for _ in 0..<4 { precondition(!gate.observe(rms: 0.06, seconds: 0.05)) }
        precondition(gate.observe(rms: 0.06, seconds: 0.05))
        precondition(!gate.observe(rms: 0.06, seconds: 0.05), "A monitor may fire only once per playback")
        print("PASS: native iOS voice ownership, duplex, fallback, foreground, and interruption")
    }
}
