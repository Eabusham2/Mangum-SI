import Combine
import Foundation

@MainActor
protocol CompanionVoiceAudio: AnyObject {
    func authorize() async throws
    func listen(_ completion: @escaping (Result<String, Error>) -> Void) throws
    func listenForInterruption(began: @escaping () -> Void, completion: @escaping (Result<String, Error>) -> Void) throws
    func finishListening()
    func finishInterruptionSoon()
    func speak(_ text: String, monitor: CompanionVoicePlaybackMonitor?, completion: @escaping (Bool) -> Void) throws
    func interruptPlayback(whenQuiet: @escaping (Bool) -> Void)
    func stop()
}

struct CompanionVoicePlaybackMonitor {
    let availability: (Bool) -> Void
    let activity: () -> Void
    /// Return true only when this playback still owns an accepted next turn.
    let transcript: (String) -> Bool
}

/// Opt-in interruption uses on-device recognition while Studio works, and
/// the qualified echo-controlled path during playback. Each turn owns a ticket.
@MainActor
final class CompanionVoiceConversation: ObservableObject {
    enum State { case idle, permission, listening, waiting, speaking, interrupting }

    @Published private(set) var state = State.idle
    @Published private(set) var notice: String?
    @Published private(set) var isWaitingMonitored = false
    @Published private(set) var isPlaybackMonitored = false
    var isBusy: Bool { state != .idle }

    private var ticket = UUID()
    private var session = UUID()
    private var active = true
    private var permissionReady = false
    private var allowSpokenInterrupt = false
    private var permissionTask: Task<Void, Never>?
    private var pairingTask: Task<Void, Never>?
    private var audio: (any CompanionVoiceAudio)?
    private var send: ((String, UUID) -> Bool)?
    private var requestSpokenStop: ((UUID) -> Bool)?
    private struct SettledWaitingReply { let text: String? }
    private final class WaitingCapture {
        var listening = false
        var began = false
        var generationEnded = false
        var transcript: String?
        var settled: SettledWaitingReply?
    }
    private var waitingCapture: WaitingCapture?

    func start(audio: any CompanionVoiceAudio, allowSpokenInterrupt: Bool = false, checkPairing: (() async throws -> Void)? = nil,
               accessLost: ((Error) -> Void)? = nil, requestSpokenStop: ((UUID) -> Bool)? = nil,
               send: @escaping (String, UUID) -> Bool) {
        guard !isBusy, active else { return }
        self.audio = audio
        self.send = send
        self.requestSpokenStop = requestSpokenStop
        self.allowSpokenInterrupt = allowSpokenInterrupt
        notice = nil
        state = .permission
        let requested = session
        permissionTask = Task { [weak self] in
            guard self?.session == requested else { return }
            do {
                try await audio.authorize()
            } catch {
                guard let self, self.session == requested else { return }
                self.stop(error.localizedDescription)
                return
            }
            guard let self, self.session == requested else { return }
            if let checkPairing {
                do { try await checkPairing() } catch {
                    self.losePairing(requested, error: error, handler: accessLost)
                    return
                }
                guard self.session == requested else { return }
                self.watchPairing(requested, check: checkPairing, accessLost: accessLost)
            }
            self.permissionTask = nil
            self.permissionReady = true
            if self.active { self.listen() }
        }
    }

    func foregroundChanged(active: Bool, background: Bool = false) {
        self.active = active
        if active {
            if state == .permission && permissionReady { listen() }
        } else if background || state != .permission {
            stop("Voice stopped when chat left the foreground.")
        }
    }

    func finishListening() {
        if state == .listening { audio?.finishListening() }
    }

    func isWaiting(ticket: UUID) -> Bool { state == .waiting && ticket == self.ticket }

    func endWaitingGeneration(ticket: UUID, mayFinishSpeech: Bool) {
        guard isWaiting(ticket: ticket), let capture = waitingCapture else { return }
        guard mayFinishSpeech else { retireWaitingCapture(); return }
        guard !capture.generationEnded else { return }
        capture.generationEnded = true
        // Give only an utterance that already began a short tail. In particular,
        // a pending playback-drain callback may not start a mic after this point.
        if capture.listening, capture.began { audio?.finishInterruptionSoon() }
        else if capture.transcript == nil { retireWaitingCapture() }
    }

    private func retireWaitingCapture() {
        guard waitingCapture != nil else { return }
        waitingCapture = nil
        isWaitingMonitored = false
        audio?.stop()
    }

    func interruptPlayback() {
        guard state == .speaking, let audio else { return }
        let draining = UUID()
        ticket = draining
        state = .interrupting
        isPlaybackMonitored = false
        audio.interruptPlayback { [weak self] quiet in
            guard let self, self.ticket == draining, self.state == .interrupting else { return }
            if quiet { self.listen() } else { self.stop("Voice playback could not stop safely.") }
        }
    }

    func receiveReply(_ text: String?, ticket: UUID, mayContinue: Bool = false) {
        guard isWaiting(ticket: ticket), waitingCapture?.settled == nil else { return }
        if let interruption = waitingCapture?.transcript {
            retireWaitingCapture()
            guard mayContinue else { stop("Studio did not confirm that turn ended safely. Check the conversation before restarting."); return }
            submitWaitingInterruption(interruption)
            return
        }
        if let capture = waitingCapture, capture.listening, capture.began, mayContinue {
            capture.settled = SettledWaitingReply(text: text)
            endWaitingGeneration(ticket: ticket, mayFinishSpeech: true)
            return
        }
        retireWaitingCapture()
        playReply(text, ticket: ticket)
    }

    private func playReply(_ text: String?, ticket: UUID) {
        guard isWaiting(ticket: ticket), let audio else { return }
        guard let reply = text?.trimmingCharacters(in: .whitespacesAndNewlines), !reply.isEmpty else {
            stop("Voice stopped without a completed reply. Check the conversation before restarting.")
            return
        }
        state = .speaking
        let monitor = allowSpokenInterrupt ? CompanionVoicePlaybackMonitor(availability: { [weak self] ready in
            guard let self, self.ticket == ticket, self.state == .speaking else { return }
            self.isPlaybackMonitored = ready
        }, activity: { [weak self] in
            guard let self, self.ticket == ticket, self.isPlaybackMonitored else { return }
            self.interruptPlayback()
        }, transcript: { [weak self] value in
            guard let self, self.ticket == ticket, self.state == .speaking, self.isPlaybackMonitored else { return false }
            let text = value.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty, !Self.matchesPlayback(text, reply: reply) else { return false }
            let next = UUID()
            self.ticket = next
            self.isPlaybackMonitored = false
            self.submit(text, ticket: next, fromPlayback: true)
            return true
        }) : nil
        do {
            try audio.speak(reply, monitor: monitor) { [weak self] completed in
                guard let self, self.ticket == ticket, self.state == .speaking else { return }
                if completed { self.listen() }
                else { self.stop("Voice playback stopped. Start voice to try again.") }
            }
        } catch { stop(error.localizedDescription) }
    }

    private static func matchesPlayback(_ transcript: String, reply: String) -> Bool {
        func words(_ source: String) -> [String] {
            source.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init)
        }
        let heard = words(transcript), spoken = words(reply)
        guard !heard.isEmpty else { return true }
        guard heard.count <= spoken.count else { return false }
        return (0...(spoken.count - heard.count)).contains { offset in
            spoken[offset..<(offset + heard.count)].elementsEqual(heard)
        }
    }

    func stop(_ message: String? = nil) {
        guard isBusy else { return }
        ticket = UUID()
        session = UUID()
        state = .idle
        isWaitingMonitored = false
        isPlaybackMonitored = false
        allowSpokenInterrupt = false
        permissionReady = false
        permissionTask?.cancel()
        permissionTask = nil
        pairingTask?.cancel()
        pairingTask = nil
        send = nil
        requestSpokenStop = nil
        waitingCapture = nil
        let stoppedAudio = audio
        audio = nil
        stoppedAudio?.stop()
        notice = message
    }

    private func watchPairing(_ session: UUID, check: @escaping () async throws -> Void, accessLost: ((Error) -> Void)?) {
        pairingTask = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 4_000_000_000) } catch { return }
                guard self?.session == session else { return }
                do { try await check() } catch {
                    self?.losePairing(session, error: error, handler: accessLost)
                    return
                }
            }
        }
    }

    private func losePairing(_ session: UUID, error: Error, handler: ((Error) -> Void)?) {
        guard self.session == session else { return }
        stop("Voice stopped because the paired Studio connection could not be confirmed.")
        handler?(error)
    }

    private func listen() {
        guard active, let audio else { stop(); return }
        isPlaybackMonitored = false
        ticket = UUID()
        let listening = ticket
        state = .listening
        do {
            try audio.listen { [weak self] result in
                guard let self, self.ticket == listening, self.state == .listening else { return }
                switch result {
                case .success(let transcript):
                    let text = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !text.isEmpty else { self.stop("No speech was recognized. Start voice to try again."); return }
                    self.submit(text, ticket: listening)
                case .failure(let error): self.stop(error.localizedDescription)
                }
            }
        } catch { stop(error.localizedDescription) }
    }

    private func submit(_ text: String, ticket: UUID, fromPlayback: Bool = false) {
        guard active, self.ticket == ticket, let audio else { stop(); return }
        state = .waiting
        audio.stop()
        guard send?(text, ticket) == true else {
            stop("The selected Studio brain is no longer ready for that voice turn.")
            return
        }
        guard allowSpokenInterrupt, requestSpokenStop != nil, isWaiting(ticket: ticket) else { return }
        let capture = WaitingCapture()
        waitingCapture = capture
        if fromPlayback {
            // Never feed the previous reply's speaker tail into the new
            // waiting transcript. An early completion retires this ticket.
            audio.interruptPlayback { [weak self] quiet in
                guard let self, self.isWaiting(ticket: ticket), self.waitingCapture === capture else { return }
                if quiet { self.listenWhileWaiting(ticket, capture: capture) }
                else { self.retireWaitingCapture() }
            }
        } else { listenWhileWaiting(ticket, capture: capture) }
    }

    private func submitWaitingInterruption(_ text: String) {
        let next = UUID()
        ticket = next
        submit(text, ticket: next)
    }

    private func listenWhileWaiting(_ ticket: UUID, capture: WaitingCapture) {
        guard active, isWaiting(ticket: ticket), waitingCapture === capture,
              !capture.generationEnded, !capture.listening, let audio else { return }
        capture.listening = true
        isWaitingMonitored = true
        do {
            try audio.listenForInterruption(began: { [weak self] in
                guard let self, self.waitingCapture === capture, capture.listening, !capture.generationEnded else { return }
                capture.began = true
            }) { [weak self] result in
                guard let self, self.active, self.isWaiting(ticket: ticket),
                      self.waitingCapture === capture, capture.listening else { return }
                capture.listening = false
                self.isWaitingMonitored = false
                self.audio?.stop()
                let text = (try? result.get().trimmingCharacters(in: .whitespacesAndNewlines)) ?? ""
                if let settled = capture.settled {
                    self.retireWaitingCapture()
                    if text.isEmpty { self.playReply(settled.text, ticket: ticket) }
                    else { self.submitWaitingInterruption(text) }
                } else if !text.isEmpty, capture.generationEnded || self.requestSpokenStop?(ticket) == true {
                    // Hold exactly one final until this Studio stream settles.
                    // If generation already ended, no Stop may be sent.
                    capture.transcript = text
                } else { self.retireWaitingCapture() }
            }
        } catch { retireWaitingCapture() }
    }
}

/// A short warmup and sustained voiced-level threshold over already echo-controlled audio.
/// This is a local cue only, not recognition or speaker identification.
struct CompanionSpeechLevelGate {
    private var elapsed = 0.0
    private var voiced = 0.0
    private var fired = false

    mutating func observe(rms: Double, seconds: Double) -> Bool {
        guard !fired else { return false }
        guard seconds > 0, seconds <= 0.15, rms >= 0, rms <= 1 else { voiced = 0; return false }
        elapsed += seconds
        guard elapsed >= 0.20 else { return false }
        voiced = rms >= 0.035 ? voiced + seconds : 0
        fired = voiced >= 0.23
        return fired
    }
}
