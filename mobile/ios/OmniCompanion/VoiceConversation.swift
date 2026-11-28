import Combine
import Foundation

@MainActor
protocol CompanionVoiceAudio: AnyObject {
    func authorize() async throws
    func listen(_ completion: @escaping (Result<String, Error>) -> Void) throws
    func finishListening()
    func speak(_ text: String, monitor: CompanionVoicePlaybackMonitor?, completion: @escaping (Bool) -> Void) throws
    func interruptPlayback(whenQuiet: @escaping (Bool) -> Void)
    func stop()
}

struct CompanionVoicePlaybackMonitor {
    let availability: (Bool) -> Void
    let activity: () -> Void
}

/// Playback can have a level-only microphone. Recognition and its chat ingress
/// own a separate ticket and never run while the reply is playing or draining.
@MainActor
final class CompanionVoiceConversation: ObservableObject {
    enum State { case idle, permission, listening, waiting, speaking, interrupting }

    @Published private(set) var state = State.idle
    @Published private(set) var notice: String?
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

    func start(audio: any CompanionVoiceAudio, allowSpokenInterrupt: Bool = false, checkPairing: (() async throws -> Void)? = nil,
               accessLost: ((Error) -> Void)? = nil, send: @escaping (String, UUID) -> Bool) {
        guard !isBusy, active else { return }
        self.audio = audio
        self.send = send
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

    func receiveReply(_ text: String?, ticket: UUID) {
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
        }) : nil
        do {
            try audio.speak(reply, monitor: monitor) { [weak self] completed in
                guard let self, self.ticket == ticket, self.state == .speaking else { return }
                if completed { self.listen() }
                else { self.stop("Voice playback stopped. Start voice to try again.") }
            }
        } catch { stop(error.localizedDescription) }
    }

    func stop(_ message: String? = nil) {
        guard isBusy else { return }
        ticket = UUID()
        session = UUID()
        state = .idle
        isPlaybackMonitored = false
        allowSpokenInterrupt = false
        permissionReady = false
        permissionTask?.cancel()
        permissionTask = nil
        pairingTask?.cancel()
        pairingTask = nil
        send = nil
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
                    self.state = .waiting
                    self.audio?.stop()
                    if self.send?(text, listening) != true {
                        self.stop("The selected Studio brain is no longer ready for that voice turn.")
                    }
                case .failure(let error): self.stop(error.localizedDescription)
                }
            }
        } catch { stop(error.localizedDescription) }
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
