import AVFoundation
import Speech
import UIKit

private struct VoiceAudioError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// A rejected final consumes its level cue. Retry at most once per reply and
/// only after a new quiet interval; subsequent fresh cues may stop and listen.
struct CompanionPlaybackCueState {
    enum Decision { case wait, retryRecognition, interrupt }
    private enum Rearm { case armed, awaitingQuiet(Double), retryReady }
    private var gate = CompanionSpeechLevelGate()
    private var rearm = Rearm.armed
    private var retried = false
    private(set) var detected = false

    mutating func observe(rms: Double, seconds: Double) {
        switch rearm {
        case .armed:
            if !detected { detected = gate.observe(rms: rms, seconds: seconds) }
        case .awaitingQuiet(let elapsed):
            let quiet = (0..<0.035).contains(rms) && seconds > 0 && seconds <= 0.15 ? elapsed + seconds : 0
            if quiet >= 0.30 {
                gate = CompanionSpeechLevelGate()
                rearm = retried ? .armed : .retryReady
            } else {
                rearm = .awaitingQuiet(quiet)
            }
        case .retryReady: break
        }
    }

    mutating func rejectDetectedTranscript() {
        guard detected else { return }
        detected = false
        rearm = .awaitingQuiet(0)
    }

    mutating func poll(recognizing: Bool) -> Decision {
        if case .retryReady = rearm, !recognizing {
            rearm = .armed
            retried = true
            return .retryRecognition
        }
        return detected && !recognizing ? .interrupt : .wait
    }
}

/// The audio callback retains only a one-bit cue. With explicit voice opt-in,
/// it also streams echo-controlled PCM directly to the on-device recognizer.
private final class VoicePlaybackLevelTap: @unchecked Sendable {
    private let lock = NSLock()
    private var cue = CompanionPlaybackCueState()
    private var samples = 0
    private var squares = 0.0
    private var speechInput: SFSpeechAudioBufferRecognitionRequest?

    func setSpeechInput(_ request: SFSpeechAudioBufferRecognitionRequest?) {
        lock.lock(); defer { lock.unlock() }
        speechInput = request
    }

    func measure(_ buffer: AVAudioPCMBuffer) {
        guard let channel = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return }
        let rate = buffer.format.sampleRate
        guard (8_000...192_000).contains(rate) else { return }
        let window = Int(rate / 50)
        guard lock.try() else { return }
        defer { lock.unlock() }
        speechInput?.append(buffer)
        guard !cue.detected else { return }
        for i in 0..<Int(buffer.frameLength) {
            let sample = Double(channel[i])
            squares += sample * sample
            samples += 1
            if samples >= window {
                cue.observe(rms: sqrt(squares / Double(samples)), seconds: Double(samples) / rate)
                squares = 0
                samples = 0
                if cue.detected { break }
            }
        }
    }

    var detected: Bool { lock.lock(); defer { lock.unlock() }; return cue.detected }

    func rejectDetectedTranscript() {
        lock.lock(); defer { lock.unlock() }
        cue.rejectDetectedTranscript()
        samples = 0
        squares = 0
    }

    func poll(recognizing: Bool) -> CompanionPlaybackCueState.Decision {
        lock.lock(); defer { lock.unlock() }
        return cue.poll(recognizing: recognizing)
    }
}

@MainActor
private final class EchoControlledPlayback {
    let id = UUID()
    let engine = AVAudioEngine()
    let player = AVAudioPlayerNode()
    let levelTap = VoicePlaybackLevelTap()
    let text: String
    let monitor: CompanionVoicePlaybackMonitor
    let completed: (Bool) -> Void
    var converter: AVAudioConverter?
    var started = false
    var tapInstalled = false
    var queued = 0
    var synthesisComplete = false
    var recognition: SFSpeechRecognitionTask?
    var recognitionID: UUID?
    var speechInput: SFSpeechAudioBufferRecognitionRequest?
    var recognitionSilence: Task<Void, Never>?
    var lastTranscript = ""
    var waitingForFinalTranscript = false
    var lastProgress = ProcessInfo.processInfo.systemUptime

    init(text: String, monitor: CompanionVoicePlaybackMonitor, completed: @escaping (Bool) -> Void) {
        self.text = text; self.monitor = monitor; self.completed = completed
    }
}

@MainActor
final class ForegroundVoiceAudio: NSObject, CompanionVoiceAudio, AVSpeechSynthesizerDelegate {
    private let recognizer = SFSpeechRecognizer()
    private let synthesizer = AVSpeechSynthesizer()
    private var engine: AVAudioEngine?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var recognition: SFSpeechRecognitionTask?
    private var audioSessionActive = false
    private var latest = ""
    private var epoch = UUID()
    private var hearing: ((Result<String, Error>) -> Void)?
    private var hearingBegan: (() -> Void)?
    private var speech: (ObjectIdentifier, (Bool) -> Void)?
    private var echoPlayback: EchoControlledPlayback?
    private var watchPlayback: Task<Void, Never>?
    private var drainPlayback: Task<Void, Never>?
    private var limit: Task<Void, Never>?
    private var silence: Task<Void, Never>?

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    func authorize() async throws {
        guard recognizer?.supportsOnDeviceRecognition == true else {
            throw VoiceAudioError("On-device speech recognition is unavailable for this language or device.")
        }
        try Task.checkCancellation()
        let allowed = await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
        }
        try Task.checkCancellation()
        guard allowed else { throw VoiceAudioError("Allow Speech Recognition in Settings to use voice conversation.") }
        let microphone: Bool
        if #available(iOS 17.0, *) {
            microphone = await AVAudioApplication.requestRecordPermission()
        } else {
            microphone = await withCheckedContinuation { continuation in
                AVAudioSession.sharedInstance().requestRecordPermission { continuation.resume(returning: $0) }
            }
        }
        try Task.checkCancellation()
        guard microphone else { throw VoiceAudioError("Allow microphone access in Settings to use voice conversation.") }
    }

    func listen(_ completion: @escaping (Result<String, Error>) -> Void) throws {
        try listenLocally(began: nil, completion: completion)
    }

    func listenForInterruption(began: @escaping () -> Void, completion: @escaping (Result<String, Error>) -> Void) throws {
        try listenLocally(began: began, completion: completion)
    }

    private func listenLocally(began: (() -> Void)?, completion: @escaping (Result<String, Error>) -> Void) throws {
        guard UIApplication.shared.applicationState == .active,
              let recognizer, recognizer.isAvailable, recognizer.supportsOnDeviceRecognition,
              SFSpeechRecognizer.authorizationStatus() == .authorized else {
            throw VoiceAudioError("On-device speech recognition is not available now.")
        }
        try activateAudio(category: .record, mode: .measurement)
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw VoiceAudioError("The microphone is not available now.")
        }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.taskHint = .dictation
        self.request = request
        self.hearing = completion
        self.hearingBegan = began
        latest = ""
        let current = epoch
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buffer, _ in request.append(buffer) }
        self.engine = engine
        recognition = recognizer.recognitionTask(with: request) { [weak self] result, error in
            let text = result?.bestTranscription.formattedString
            let final = result?.isFinal == true
            Task { @MainActor in self?.recognitionResult(text, final: final, failed: error != nil, epoch: current) }
        }
        engine.prepare()
        try engine.start()
        scheduleListenLimit(nanoseconds: 30_000_000_000)
    }

    func finishInterruptionSoon() {
        guard engine != nil, hearing != nil else { return }
        scheduleListenLimit(nanoseconds: 2_500_000_000)
    }

    private func scheduleListenLimit(nanoseconds: UInt64) {
        let current = epoch
        limit?.cancel()
        limit = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: nanoseconds) } catch { return }
            if self?.epoch == current { self?.finishListening() }
        }
    }

    func finishListening() {
        guard let request, engine != nil else { return }
        endInput()
        request.endAudio()
        recognition?.finish()
        limit?.cancel()
        silence?.cancel()
        let current = epoch
        limit = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 4_000_000_000) } catch { return }
            guard let self, self.epoch == current else { return }
            self.deliver(.failure(VoiceAudioError("Speech recognition did not finish. Start voice to try again.")))
        }
    }

    func speak(_ text: String, monitor: CompanionVoicePlaybackMonitor?, completion: @escaping (Bool) -> Void) throws {
        guard UIApplication.shared.applicationState == .active else {
            throw VoiceAudioError("Voice playback requires the companion in the foreground.")
        }
        if let monitor {
            let playback = EchoControlledPlayback(text: text, monitor: monitor, completed: completion)
            do {
                try activateAudio(category: .playAndRecord, mode: .voiceChat, options: .defaultToSpeaker)
                guard Self.isQualifiedRoute else { throw VoiceAudioError("No built-in echo-controlled audio route.") }
                try playback.engine.inputNode.setVoiceProcessingEnabled(true)
                guard playback.engine.inputNode.isVoiceProcessingEnabled,
                      playback.engine.outputNode.isVoiceProcessingEnabled else {
                    throw VoiceAudioError("Echo control is unavailable on this audio route.")
                }
                startEchoPlayback(playback)
                return
            } catch {
                releaseAudio()
                monitor.availability(false)
            }
        }
        try speakNormally(text, completion: completion)
    }

    private func speakNormally(_ text: String, completion: @escaping (Bool) -> Void) throws {
        guard UIApplication.shared.applicationState == .active else {
            throw VoiceAudioError("Voice playback requires the companion in the foreground.")
        }
        try activateAudio(category: .playback, mode: .spokenAudio)
        let utterance = AVSpeechUtterance(string: text)
        speech = (ObjectIdentifier(utterance), completion)
        synthesizer.speak(utterance)
    }

    private func startEchoPlayback(_ playback: EchoControlledPlayback) {
        echoPlayback = playback
        let id = playback.id
        synthesizer.write(AVSpeechUtterance(string: playback.text)) { [weak self] buffer in
            // The system synthesizer emits PCM only; this is reply audio, not capture.
            DispatchQueue.main.async { self?.renderReplyBuffer(buffer as? AVAudioPCMBuffer, id: id) }
        }
        watchPlayback = Task { [weak self] in
            // Some platform voices cannot render buffers. Fall back before playing anything.
            do { try await Task.sleep(nanoseconds: 8_000_000_000) } catch { return }
            if self?.echoPlayback?.id == id, self?.echoPlayback?.started == false { self?.failEchoPlayback(id) }
        }
    }

    private func renderReplyBuffer(_ buffer: AVAudioPCMBuffer?, id: UUID) {
        guard let playback = echoPlayback, playback.id == id else { return }
        guard UIApplication.shared.applicationState == .active else { failEchoPlayback(id); return }
        guard let buffer else { failEchoPlayback(id); return }
        if buffer.frameLength == 0 {
            playback.synthesisComplete = true
            if !playback.started { failEchoPlayback(id) }
            else { finishEchoPlaybackIfReady(playback) }
            return
        }
        if !playback.started {
            guard Self.isQualifiedRoute,
                  let format = AVAudioFormat(standardFormatWithSampleRate: buffer.format.sampleRate,
                                             channels: buffer.format.channelCount), (1...2).contains(format.channelCount),
                  let convert = AVAudioConverter(from: buffer.format, to: format) else { failEchoPlayback(id); return }
            let input = playback.engine.inputNode
            let microphone = input.outputFormat(forBus: 0)
            guard microphone.sampleRate > 0, microphone.channelCount > 0, !microphone.isInterleaved,
                  microphone.commonFormat == .pcmFormatFloat32 else { failEchoPlayback(id); return }
            playback.converter = convert
            playback.engine.attach(playback.player)
            playback.engine.connect(playback.player, to: playback.engine.mainMixerNode, format: format)
            let meter = playback.levelTap
            startPlaybackRecognition(playback)
            input.installTap(onBus: 0, bufferSize: 1024, format: microphone) { buffer, _ in meter.measure(buffer) }
            playback.tapInstalled = true
            do { try playback.engine.start() } catch { failEchoPlayback(id); return }
        }
        guard let converter = playback.converter, converter.inputFormat == buffer.format,
              let audio = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: buffer.frameLength) else {
            failEchoPlayback(id); return
        }
        do { try converter.convert(to: audio, from: buffer) } catch { failEchoPlayback(id); return }
        playback.queued += 1
        playback.lastProgress = ProcessInfo.processInfo.systemUptime
        playback.player.scheduleBuffer(audio, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            Task { @MainActor in self?.playedEchoBuffer(id) }
        }
        if !playback.started {
            playback.started = true
            playback.player.play()
            playback.monitor.availability(true)
            startLevelCheck(id)
        }
    }

    private static var isQualifiedRoute: Bool {
        let route = AVAudioSession.sharedInstance().currentRoute
        return route.inputs.count == 1 && route.inputs.first?.portType == .builtInMic && route.outputs.count == 1 &&
            [.builtInReceiver, .builtInSpeaker].contains(route.outputs[0].portType)
    }

    private func startPlaybackRecognition(_ playback: EchoControlledPlayback) {
        guard playback.recognitionID == nil, let recognizer, recognizer.isAvailable, recognizer.supportsOnDeviceRecognition,
              SFSpeechRecognizer.authorizationStatus() == .authorized else { return }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        request.shouldReportPartialResults = true
        request.taskHint = .dictation
        playback.speechInput = request
        playback.levelTap.setSpeechInput(request)
        let id = playback.id, attempt = UUID()
        playback.recognitionID = attempt
        playback.recognition = recognizer.recognitionTask(with: request) { [weak self] result, error in
            let text = result?.bestTranscription.formattedString
            let final = result?.isFinal == true
            Task { @MainActor in
                self?.playbackRecognitionResult(id, attempt: attempt, text: text, final: final, failed: error != nil)
            }
        }
    }

    private func playbackRecognitionResult(_ id: UUID, attempt: UUID, text: String?, final: Bool, failed: Bool) {
        guard let playback = echoPlayback, playback.id == id, playback.recognitionID == attempt, playback.recognition != nil else { return }
        guard UIApplication.shared.applicationState == .active, Self.isQualifiedRoute, playback.engine.isRunning,
              playback.engine.inputNode.isVoiceProcessingEnabled, playback.engine.outputNode.isVoiceProcessingEnabled else {
            failEchoPlayback(id); return
        }
        if final || failed {
            clearPlaybackRecognition(playback)
            if final, let text, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, playback.levelTap.detected {
                if playback.monitor.transcript(text) { return }
                playback.levelTap.rejectDetectedTranscript()
            }
            if playback.waitingForFinalTranscript { completeEchoPlayback(playback) }
            return
        }
        guard let text, !text.isEmpty, text != playback.lastTranscript, playback.levelTap.detected else { return }
        playback.lastTranscript = text
        playback.recognitionSilence?.cancel()
        playback.recognitionSilence = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 1_350_000_000) } catch { return }
            guard let current = self?.echoPlayback, current.id == id, current.recognitionID == attempt,
                  let request = current.speechInput else { return }
            current.levelTap.setSpeechInput(nil)
            current.speechInput = nil
            request.endAudio()
            current.recognition?.finish()
        }
    }

    private func clearPlaybackRecognition(_ playback: EchoControlledPlayback) {
        playback.recognitionSilence?.cancel()
        playback.recognitionSilence = nil
        playback.levelTap.setSpeechInput(nil)
        playback.speechInput = nil
        let task = playback.recognition
        playback.recognition = nil
        playback.recognitionID = nil
        playback.lastTranscript = ""
        task?.cancel()
    }

    private func startLevelCheck(_ id: UUID) {
        watchPlayback?.cancel()
        watchPlayback = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 35_000_000) } catch { return }
                guard let self, let playback = self.echoPlayback, playback.id == id else { return }
                guard UIApplication.shared.applicationState == .active, Self.isQualifiedRoute,
                      playback.engine.isRunning, playback.engine.inputNode.isVoiceProcessingEnabled,
                      playback.engine.outputNode.isVoiceProcessingEnabled else { self.failEchoPlayback(id); return }
                let idle = ProcessInfo.processInfo.systemUptime - playback.lastProgress
                if idle > (playback.queued == 0 ? 1.5 : 8) { self.failEchoPlayback(id); return }
                switch playback.levelTap.poll(recognizing: playback.recognition != nil) {
                case .retryRecognition: self.startPlaybackRecognition(playback)
                case .interrupt: playback.monitor.activity(); return
                case .wait: break
                }
            }
        }
    }

    private func playedEchoBuffer(_ id: UUID) {
        guard let playback = echoPlayback, playback.id == id else { return }
        playback.queued -= 1
        playback.lastProgress = ProcessInfo.processInfo.systemUptime
        finishEchoPlaybackIfReady(playback)
    }

    private func finishEchoPlaybackIfReady(_ playback: EchoControlledPlayback) {
        guard playback.synthesisComplete, playback.queued == 0 else { return }
        if playback.recognition != nil && playback.levelTap.detected {
            guard !playback.waitingForFinalTranscript else { return }
            playback.waitingForFinalTranscript = true
            watchPlayback?.cancel()
            let id = playback.id
            watchPlayback = Task { [weak self] in
                do { try await Task.sleep(nanoseconds: 3_000_000_000) } catch { return }
                guard let self, let current = self.echoPlayback, current.id == id else { return }
                self.completeEchoPlayback(current)
            }
            return
        }
        completeEchoPlayback(playback)
    }

    private func completeEchoPlayback(_ playback: EchoControlledPlayback) {
        clearEchoPlayback()
        releaseAudio()
        playback.completed(true)
    }

    private func failEchoPlayback(_ id: UUID) {
        guard let playback = echoPlayback, playback.id == id else { return }
        stopPlayback()
        if playback.started { playback.completed(false) }
        else {
            do { try speakNormally(playback.text, completion: playback.completed) }
            catch { playback.completed(false) }
        }
    }

    private func clearEchoPlayback() {
        guard let playback = echoPlayback else { return }
        echoPlayback = nil
        clearPlaybackRecognition(playback)
        watchPlayback?.cancel(); watchPlayback = nil
        if playback.tapInstalled { playback.player.stop() }
        playback.engine.stop()
        if playback.tapInstalled { playback.engine.inputNode.removeTap(onBus: 0) }
        playback.monitor.availability(false)
    }

    func interruptPlayback(whenQuiet: @escaping (Bool) -> Void) {
        stopPlayback()
        drainPlayback = Task { [weak self] in
            for _ in 0..<4 {
                // Let the last output already in the hardware pipeline decay.
                do { try await Task.sleep(nanoseconds: 280_000_000) } catch { return }
                guard let self else { return }
                if !self.synthesizer.isSpeaking { whenQuiet(true); return }
            }
            whenQuiet(false)
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let id = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in self?.completeSpeech(id, completed: true) }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        let id = ObjectIdentifier(utterance)
        Task { @MainActor [weak self] in self?.completeSpeech(id, completed: false) }
    }

    func stop() {
        clearRecognition()
        stopPlayback()
    }

    private func stopPlayback() {
        drainPlayback?.cancel(); drainPlayback = nil
        clearEchoPlayback()
        speech = nil
        if synthesizer.isSpeaking { synthesizer.stopSpeaking(at: .immediate) }
        releaseAudio()
    }

    private func recognitionResult(_ text: String?, final: Bool, failed: Bool, epoch: UUID) {
        guard self.epoch == epoch, hearing != nil else { return }
        if final, let text { deliver(.success(text)); return }
        if failed {
            deliver(.failure(VoiceAudioError("On-device speech recognition ended. Check permissions or try again.")))
            return
        }
        guard engine != nil, let text, !text.isEmpty, latest != text else { return }
        latest = text
        if let began = hearingBegan, !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            hearingBegan = nil
            began()
        }
        silence?.cancel()
        silence = Task { [weak self] in
            do { try await Task.sleep(nanoseconds: 1_500_000_000) } catch { return }
            if self?.epoch == epoch { self?.finishListening() }
        }
    }

    private func deliver(_ result: Result<String, Error>) {
        let callback = hearing
        clearRecognition()
        releaseAudio()
        callback?(result)
    }

    private func endInput() {
        guard let engine else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        self.engine = nil
    }

    private func clearRecognition() {
        epoch = UUID()
        hearing = nil
        hearingBegan = nil
        limit?.cancel(); limit = nil
        silence?.cancel(); silence = nil
        endInput()
        recognition?.cancel(); recognition = nil
        request = nil
    }

    private func activateAudio(category: AVAudioSession.Category, mode: AVAudioSession.Mode,
                               options: AVAudioSession.CategoryOptions = []) throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(category, mode: mode, options: options)
        try session.setActive(true)
        audioSessionActive = true
    }

    private func releaseAudio() {
        guard audioSessionActive else { return }
        audioSessionActive = false
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func completeSpeech(_ id: ObjectIdentifier, completed: Bool) {
        guard let (current, callback) = speech, current == id else { return }
        speech = nil
        releaseAudio()
        callback(completed)
    }
}
