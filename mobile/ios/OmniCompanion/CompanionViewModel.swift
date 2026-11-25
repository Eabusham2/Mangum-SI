import Foundation
import Combine
#if canImport(UIKit)
import UIKit
#endif
import UniformTypeIdentifiers

@MainActor
final class CompanionViewModel: ObservableObject {
    @Published var endpointText = "http://127.0.0.1:41837"
    @Published var pairingCode = ""
    @Published private(set) var isPaired = false
    @Published private(set) var isConnecting = false
    @Published private(set) var brains: [BrainSummary] = []
    @Published var selectedBrainID = "" {
        didSet {
            guard !restoringBrainSelection else { return }
            guard selectedBrainID != oldValue else { return }
            if isChatting || isLearning || !queuedMessages.isEmpty {
                restoringBrainSelection = true
                selectedBrainID = oldValue
                restoringBrainSelection = false
                return
            }
            historyRequestID = UUID()
            guard !selectedBrainID.isEmpty else { return }
            defaults.set(selectedBrainID, forKey: Keys.brainID)
            Task { await loadHistory() }
        }
    }
    @Published private(set) var messages: [DisplayMessage] = []
    @Published var draft = ""
    @Published private(set) var status = "Pair this device to the same persistent brain in Studio."
    @Published private(set) var isChatting = false
    @Published private(set) var isStopping = false
    @Published private(set) var queuedMessages: [QueuedMessage] = []
    var queuedCount: Int { queuedMessages.count }
    @Published private(set) var isLearning = false
    @Published private(set) var learningProgress: Double?
    @Published private(set) var hasOlderMessages = false
    @Published private(set) var isLoadingHistory = false

    private enum Keys {
        static let endpoint = "omni.companion.endpoint"
        static let brainID = "omni.companion.brain-id"
        static let deviceID = "omni.companion.device-id"
        static let token = "mobile-gateway-token"
    }

    private let defaults: UserDefaults
    private let usesPersistentPairing: Bool
    private var client: (any CompanionGateway)?
    private var sessionRevision = UUID()
    private var restoringBrainSelection = false
    private var historyRequestID = UUID()
    private var nextBeforeSequence: Int?
    private var activeTurnID: String?
    private var activeTurnBrainID: String?
    private var activeBrainMessageID: String?
    private var activeChatTask: Task<Void, Never>?
    private var activeLearningTask: Task<Void, Never>?
    private var turnFailure: String?
    private var turnStatus: String?
    private var stopRequested = false

    init(defaults: UserDefaults = .standard, gateway: (any CompanionGateway)? = nil, autoRestore: Bool = true) {
        self.defaults = defaults
        self.usesPersistentPairing = gateway == nil
        self.client = gateway
        self.isPaired = gateway != nil
        let arguments = ProcessInfo.processInfo.arguments
        if usesPersistentPairing && arguments.contains("--reset-pairing") {
            KeychainStore.delete(account: Keys.token)
            defaults.removeObject(forKey: Keys.endpoint)
            defaults.removeObject(forKey: Keys.brainID)
            defaults.removeObject(forKey: Keys.deviceID)
        }
        endpointText = Self.argument(after: "--gateway-endpoint", in: arguments)
            ?? defaults.string(forKey: Keys.endpoint)
            ?? endpointText
        pairingCode = Self.argument(after: "--pair-code", in: arguments) ?? ""
        if autoRestore { Task { await restoreSession() } }
    }

    var selectedBrain: BrainSummary? {
        brains.first(where: { $0.id == selectedBrainID })
    }

    var selectedBrainName: String {
        selectedBrain?.name ?? "Persistent brain"
    }

    func pair() {
        guard !isConnecting else { return }
        isConnecting = true
        status = "Contacting Studio…"
        let revision = sessionRevision
        Task {
            defer { if sessionRevision == revision { isConnecting = false } }
            do {
                let pairingClient = try GatewayClient(endpoint: endpointText)
                #if canImport(UIKit)
                let deviceName = UIDevice.current.name
                #else
                let deviceName = "Swift companion contract host"
                #endif
                let session = try await pairingClient.pair(code: pairingCode, deviceName: deviceName)
                guard sessionRevision == revision else { return }
                try KeychainStore.save(session.token, account: Keys.token)
                defaults.set(session.endpoint.absoluteString, forKey: Keys.endpoint)
                defaults.set(session.deviceID, forKey: Keys.deviceID)
                endpointText = session.endpoint.absoluteString
                pairingCode = ""
                client = try GatewayClient(endpoint: endpointText, token: session.token)
                isPaired = true
                try await loadBrains()
            } catch {
                if sessionRevision == revision { status = Self.friendly(error) }
            }
        }
    }

    func disconnect() {
        sessionRevision = UUID()
        historyRequestID = UUID()
        activeChatTask?.cancel()
        activeChatTask = nil
        activeLearningTask?.cancel()
        activeLearningTask = nil
        if usesPersistentPairing { KeychainStore.delete(account: Keys.token) }
        defaults.removeObject(forKey: Keys.brainID)
        defaults.removeObject(forKey: Keys.deviceID)
        client = nil
        brains = []
        messages = []
        isChatting = false
        isStopping = false
        isLearning = false
        isConnecting = false
        learningProgress = nil
        selectedBrainID = ""
        queuedMessages = []
        activeTurnID = nil
        activeTurnBrainID = nil
        activeBrainMessageID = nil
        isLoadingHistory = false
        hasOlderMessages = false
        nextBeforeSequence = nil
        isPaired = false
        status = "Disconnected locally. Revoke the device in Studio to invalidate it everywhere."
    }

    func refreshBrains() {
        guard !isChatting, !isLearning, queuedMessages.isEmpty else { return }
        let revision = sessionRevision
        Task {
            do { try await loadBrains() }
            catch { if revision == sessionRevision { handle(error) } }
        }
    }

    func sendOrQueue() {
        let input = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty, !isStopping else { return }
        guard client != nil, selectedBrain?.readiness == "ready" else {
            status = "Choose a ready brain before sending. Your draft is kept."
            return
        }
        draft = ""
        if isChatting {
            queuedMessages.append(QueuedMessage(input: input))
            status = "Queued \(queuedCount) message\(queuedCount == 1 ? "" : "s"); the current turn continues."
            return
        }
        startChat(input)
    }

    func stopTurn() {
        guard !isStopping, let client, let brainID = activeTurnBrainID, let turnID = activeTurnID else { return }
        let revision = sessionRevision
        isStopping = true
        stopRequested = true
        status = "Stopping this turn…"
        Task {
            do {
                let requested = try await client.cancel(brainID: brainID, turnID: turnID)
                guard revision == sessionRevision, activeTurnID == turnID else { return }
                // Acceptance is not worker acknowledgement. Keep receiving the
                // exact turn until Studio sends its terminal disposition.
                status = requested > 0 ? "Stop requested; waiting for Studio…" : "Waiting for Studio to confirm how this turn finished…"
            } catch {
                guard revision == sessionRevision, activeTurnID == turnID else { return }
                isStopping = false
                if (error as? GatewayError)?.status == 401 { handle(error) }
                else { status = "Stop is not confirmed: \(Self.friendly(error))" }
            }
        }
    }

    func removeQueued(_ id: UUID) { queuedMessages.removeAll { $0.id == id } }

    func reportImportError(_ error: Error) { status = Self.friendly(error) }

    func sendNextQueued() {
        guard !isChatting, !queuedMessages.isEmpty, selectedBrain?.readiness == "ready", client != nil else { return }
        startChat(queuedMessages.removeFirst().input)
    }

    func loadEarlier() {
        guard hasOlderMessages, !isLoadingHistory, !isChatting, nextBeforeSequence != nil else { return }
        Task { await loadHistory(earlier: true) }
    }

    func learn(files: [URL]) {
        guard !isLearning, !files.isEmpty, let client, let brain = selectedBrain, brain.readiness == "ready" else { return }
        let revision = sessionRevision
        isLearning = true
        learningProgress = 0
        status = "Opening \(files.count) experience\(files.count == 1 ? "" : "s")…"
        activeLearningTask = Task {
            defer {
                if revision == sessionRevision {
                    isLearning = false
                    learningProgress = nil
                    activeLearningTask = nil
                }
            }
            var completed = 0
            var warnings: [String] = []
            for fileURL in files {
                let scoped = fileURL.startAccessingSecurityScopedResource()
                defer { if scoped { fileURL.stopAccessingSecurityScopedResource() } }
                do {
                    try Task.checkCancellation()
                    let values = try fileURL.resourceValues(forKeys: [.nameKey, .fileSizeKey, .contentTypeKey])
                    let name = values.name ?? fileURL.lastPathComponent
                    let total = Int64(values.fileSize ?? 0)
                    status = "Learning from \(name)…"
                    let completedBeforeUpload = completed
                    let receipt = try await client.uploadExperience(
                        brainID: brain.id,
                        fileURL: fileURL,
                        fileName: name,
                        mimeType: values.contentType?.preferredMIMEType ?? "application/octet-stream"
                    ) { [weak self] sent, expected in
                        Task { @MainActor in
                            guard let self, revision == self.sessionRevision, self.isLearning else { return }
                            let denominator = expected > 0 ? expected : total
                            let withinFile = denominator > 0 ? min(1, Double(sent) / Double(denominator)) : 0
                            self.learningProgress = (Double(completedBeforeUpload) + withinFile) / Double(max(files.count, 1))
                        }
                    }
                    guard revision == sessionRevision else { return }
                    warnings.append(contentsOf: receipt.warnings)
                    completed += 1
                    learningProgress = Double(completed) / Double(max(files.count, 1))
                } catch {
                    guard revision == sessionRevision else { return }
                    status = "Learning paused at \(fileURL.lastPathComponent): \(Self.friendly(error))"
                    return
                }
            }
            status = warnings.isEmpty
                ? "Sent all \(completed) selected file\(completed == 1 ? "" : "s") through Learn."
                : "Upload processed with \(warnings.count) learning notice\(warnings.count == 1 ? "" : "s"). Review the sources in Studio."
        }
    }

    private func restoreSession() async {
        guard let endpoint = defaults.string(forKey: Keys.endpoint),
              let token = KeychainStore.read(account: Keys.token) else { return }
        let revision = sessionRevision
        do {
            client = try GatewayClient(endpoint: endpoint, token: token)
            endpointText = endpoint
            isPaired = true
            status = "Reconnecting to the same brain…"
            try await loadBrains()
        } catch {
            if revision == sessionRevision { handle(error) }
        }
    }

    private func loadBrains() async throws {
        guard let client else { return }
        let revision = sessionRevision
        let available = try await client.listBrains()
        guard revision == sessionRevision, !isChatting, !isLearning else { return }
        brains = available
        guard !available.isEmpty else {
            selectedBrainID = ""
            messages = []
            status = "No brain exists in Studio yet. Create and train one on the desktop."
            return
        }
        let previous = selectedBrainID
        let saved = defaults.string(forKey: Keys.brainID)
        selectedBrainID = available.contains(where: { $0.id == saved }) ? saved! : available[0].id
        if selectedBrainID == previous { await loadHistory() }
    }

    private func loadHistory(earlier: Bool = false) async {
        guard let client, !selectedBrainID.isEmpty, !isChatting else { return }
        let requestedID = selectedBrainID
        let revision = sessionRevision
        let requestID = UUID()
        historyRequestID = requestID
        isLoadingHistory = true
        defer { if requestID == historyRequestID { isLoadingHistory = false } }
        let cursor = earlier ? nextBeforeSequence : nil
        status = "Loading this brain’s continuous conversation…"
        do {
            let page = try await client.listMessagePage(brainID: requestedID, beforeSequence: cursor)
            guard revision == sessionRevision, requestID == historyRequestID, requestedID == selectedBrainID, !isChatting else { return }
            let history = page.messages.map { DisplayMessage(id: $0.id, role: $0.role, content: $0.content, pending: false) }
            if earlier {
                let known = Set(messages.map(\.id))
                messages = history.filter { !known.contains($0.id) } + messages
            } else { messages = history }
            hasOlderMessages = page.hasOlder
            nextBeforeSequence = page.nextBeforeSequence
            status = "Ready."
        } catch {
            if revision == sessionRevision, requestID == historyRequestID, requestedID == selectedBrainID { handle(error) }
        }
    }

    private func startChat(_ input: String) {
        guard let client, let brain = selectedBrain else {
            status = "Choose a ready brain first."
            return
        }
        guard brain.readiness == "ready" else {
            status = "This brain is still completing its initial learning."
            return
        }
        let turnID = UUID().uuidString
        let revision = sessionRevision
        let replyID = "pending-\(turnID)"
        activeTurnID = turnID
        activeTurnBrainID = brain.id
        activeBrainMessageID = replyID
        isChatting = true
        isStopping = false
        stopRequested = false
        turnFailure = nil
        turnStatus = nil
        historyRequestID = UUID()
        isLoadingHistory = false
        messages.append(DisplayMessage(id: "local-human-\(turnID)", role: "human", content: input, pending: false))
        messages.append(DisplayMessage(id: replyID, role: "brain", content: "", pending: true))
        status = "Neural turn started…"
        activeChatTask = Task { [weak self] in
            guard let self else { return }
            var caught: Error?
            do {
                try await client.streamChat(brainID: brain.id, input: input, turnID: turnID) { [weak self] frame in
                    await self?.consume(frame, replyID: replyID, turnID: turnID, revision: revision)
                }
            } catch {
                caught = error
            }
            self.finishTurn(error: caught, replyID: replyID, turnID: turnID, revision: revision)
        }
    }

    private func consume(_ frame: ChatFrame, replyID: String, turnID: String, revision: UUID) {
        guard revision == sessionRevision, activeTurnID == turnID else { return }
        guard let index = messages.firstIndex(where: { $0.id == replyID }) else { return }
        switch frame {
        case .token(let delta):
            messages[index].content += delta
        case .state(let state, let detail):
            status = detail ?? Self.stateLabel(state)
            if ["failed", "cancelled", "stopped", "suspended", "detached", "steered", "no-reply"].contains(state) {
                turnStatus = status
                if state == "failed" { turnFailure = status }
            }
        case .action(let label):
            status = "Brain action: \(label)"
        case .preview(let label, let progress):
            let suffix = progress.map { " · \(Int($0 * 100))%" } ?? ""
            status = label + suffix
        case .result(let content):
            if !content.isEmpty { messages[index].content = content }
            messages[index].pending = false
        case .replyCommitted(let content):
            messages[index].content = content
            messages[index].pending = false
        case .phase:
            messages[index].pending = false
            status = "Reply finished; Studio is saving and learning…"
        case .activity(let label):
            status = label
            if ["Approval needed in Studio", "Answer needed in Studio"].contains(label) { turnStatus = label }
        case .failure(let message, let cancelled):
            turnFailure = message
            if turnStatus == nil { turnStatus = cancelled ? "Stopped. Queued messages are kept." : message }
            status = turnStatus ?? message
            if messages[index].content.isEmpty { messages[index].content = cancelled ? "Stopped." : message }
        }
    }

    private func finishTurn(error: Error?, replyID: String, turnID: String, revision: UUID) {
        guard revision == sessionRevision, activeTurnID == turnID else { return }
        if let index = messages.firstIndex(where: { $0.id == replyID }) {
            messages[index].pending = false
            if messages[index].content.isEmpty {
                messages[index].content = error is CancellationError ? "Stopped." : (error.map(Self.friendly) ?? "No reply was produced.")
            }
        }
        isChatting = false
        isStopping = false
        activeTurnID = nil
        activeTurnBrainID = nil
        activeBrainMessageID = nil
        activeChatTask = nil
        if let error {
            if stopRequested && (error as? GatewayError)?.status != 401 {
                status = "Stop was requested, but the connection ended before confirmation. Check Studio. Queued messages are kept."
            } else { handle(error) }
        } else { status = turnStatus ?? turnFailure ?? (stopRequested ? "Turn finished. Queued messages are kept." : "Ready.") }
        if !queuedMessages.isEmpty, error == nil, turnFailure == nil, turnStatus == nil, !stopRequested {
            startChat(queuedMessages.removeFirst().input)
        }
    }

    private func handle(_ error: Error) {
        status = Self.friendly(error)
        if (error as? GatewayError)?.status == 401 {
            disconnect()
            status = "This device pairing was revoked. Pair it again in Studio."
        }
    }

    private static func friendly(_ error: Error) -> String {
        if let gateway = error as? GatewayError { return gateway.message }
        if error is CancellationError { return "Stopped."
        }
        let network = error as NSError
        if network.domain == NSURLErrorDomain {
            return "Could not reach Studio. Confirm the desktop gateway is running and both devices use the same network."
        }
        return error.localizedDescription
    }

    private static func stateLabel(_ state: String) -> String {
        switch state {
        case "started": return "Neural activity settling…"
        case "complete": return "Turn committed to the same brain."
        case "cancelled", "stopped": return "Turn stopped."
        case "suspended": return "Turn paused in Studio."
        case "detached": return "Turn continues in Studio."
        case "queued": return "Queued in Studio…"
        default: return state.replacingOccurrences(of: "-", with: " ").capitalized
        }
    }

    private static func argument(after flag: String, in arguments: [String]) -> String? {
        guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }
}
