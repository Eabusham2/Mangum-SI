// Native Swift contract checks over production client/view-model code.
// Inert gateway only: no network, Keychain mutation, model, or iOS UI runtime.
import Foundation

private struct CheckFailure: Error { let message: String }

private func check(_ condition: @autoclosure () throws -> Bool, _ message: String) throws {
    if !(try condition()) { throw CheckFailure(message: message) }
}

private func rejects(_ operation: () throws -> Void) throws {
    do { try operation() } catch { return }
    throw CheckFailure(message: "Expected a rejected contract")
}

private final class MemoryDefaults: UserDefaults, @unchecked Sendable {
    private var values: [String: Any] = [:]
    override func string(forKey key: String) -> String? { values[key] as? String }
    override func set(_ value: Any?, forKey key: String) { values[key] = value }
    override func removeObject(forKey key: String) { values[key] = nil }
}

@MainActor
private final class VoiceContractAudio: CompanionVoiceAudio {
    var transcription: ((Result<String, Error>) -> Void)?
    var played = [String]()
    func authorize() async throws {}
    func listen(_ completion: @escaping (Result<String, Error>) -> Void) throws { transcription = completion }
    func finishListening() {}
    func speak(_ text: String, monitor: CompanionVoicePlaybackMonitor?, completion: @escaping (Bool) -> Void) throws { played.append(text) }
    func interruptPlayback(whenQuiet: @escaping (Bool) -> Void) { whenQuiet(true) }
    func stop() { transcription = nil }
}

private actor FakeGateway: CompanionGateway {
    struct Attachment: Equatable {
        let brainID: String
        let mimeType: String
        let bytes: Data
    }
    var attachments: [Attachment] = []
    var pages: [Int: MessagePage] = [:]
    var requests: [(String, Int?)] = []
    var turns: [String] = []
    var sentText: [(String, String)] = []
    var callbacks: [String: @Sendable (ChatFrame) async -> Void] = [:]
    var completions: [String: CheckedContinuation<Void, Error>] = [:]
    var cancellations: [(String, String)] = []
    var cancelCount = 1
    var deferredHistory: CheckedContinuation<MessagePage, Error>?
    var holdHistory = false
    var retainedBuildMaterials: [MobileBuildMaterial] = []

    private func unexpected(_ route: String = #function) -> CheckFailure {
        CheckFailure(message: "Inert fixture must not call \(route)")
    }

    func listBrains() -> [BrainSummary] {
        [BrainSummary(id: "brain-1", name: "One", readiness: "ready"),
         BrainSummary(id: "brain-2", name: "Two", readiness: "ready")]
    }
    func listMessagePage(brainID: String, beforeSequence: Int?) async throws -> MessagePage {
        requests.append((brainID, beforeSequence))
        if holdHistory { return try await withCheckedThrowingContinuation { deferredHistory = $0 } }
        return pages[beforeSequence ?? 0] ?? MessagePage(messages: [], hasOlder: false, nextBeforeSequence: nil)
    }
    func streamChat(brainID: String, input: String, turnID: String, attachmentIDs: [String], replacesTurnID: String?,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws {
        guard attachmentIDs.isEmpty, replacesTurnID == nil else { throw unexpected() }
        turns.append(turnID)
        sentText.append((brainID, input))
        callbacks[turnID] = onFrame
        try await withCheckedThrowingContinuation { completions[turnID] = $0 }
    }
    func savedTurn(brainID: String) throws -> SavedTurnResume? { throw unexpected() }
    func resumeTurn(brainID: String, saved: SavedTurnResume,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) throws { throw unexpected() }
    func steerBestWork(brainID: String, turnID: String, episodeID: String, branchIndex: Int?, text: String) throws { throw unexpected() }
    func toolReview(brainID: String, turnID: String, actionID: String) throws -> MobileToolReview { throw unexpected() }
    func outstandingToolReviews(brainID: String) throws -> [MobileToolReviewReference] { throw unexpected() }
    func resolveToolReview(brainID: String, turnID: String, review: MobileToolReview, approve: Bool) throws -> String { throw unexpected() }
    func listQuestions(brainID: String) throws -> [MobileQuestion] { throw unexpected() }
    func answerQuestion(brainID: String, question: MobileQuestion, optionIDs: [String], text: String?) throws { throw unexpected() }
    func instanceState(brainID: String, operation: String?, revision: Int?) throws -> MobileInstanceState { throw unexpected() }
    func resourceSettings(brainID: String, reviewed: MobileResourceSettings?, mode: String?, percent: Int?, context: Int?) throws -> MobileResourceSettings { throw unexpected() }
    func acceleratorSettings(brainID: String, reviewed: MobileAcceleratorSettings?, allocation: MobileAcceleratorAllocation?) throws -> MobileAcceleratorSettings { throw unexpected() }
    func brainSettings(brainID: String, reviewed: MobileBrainSettings?, change: MobileBrainSettingChange?) throws -> MobileBrainSettings { throw unexpected() }
    func generatedMedia(brainID: String, cursor: String?) throws -> MobileGeneratedMediaPage { throw unexpected() }
    func downloadGeneratedMedia(brainID: String, artifact: MobileGeneratedArtifact) throws -> MobileGeneratedMediaFile { throw unexpected() }
    func brainMap(brainID: String, regionID: String?, cursor: String?) throws -> MobileBrainMapPage { throw unexpected() }
    func recoveryPoints(brainID: String) throws -> MobileRecoveryPoints { throw unexpected() }
    func createRecoveryPoint(brainID: String, label: String) throws { throw unexpected() }
    func restoreRecoveryPoint(brainID: String, point: MobileRecoveryPoint, revision: Int) throws { throw unexpected() }
    func evolutionRuns(brainID: String) throws -> [MobileEvolutionRun] { throw unexpected() }
    func evolveOnHost(brainID: String, intent: MobileEvolutionIntent) throws -> String { throw unexpected() }
    func agentStatus(brainID: String) throws -> MobileAgentStatus { throw unexpected() }
    func reviewAgentMerge(brainID: String, childID: String) throws -> MobileNativeMergeReview { throw unexpected() }
    func controlAgent(brainID: String, intent: MobileAgentIntent) throws -> String { throw unexpected() }
    func cancel(brainID: String, turnID: String) -> Int {
        cancellations.append((brainID, turnID)); return cancelCount
    }
    func pause(brainID: String, turnID: String) throws -> Bool { throw unexpected() }
    func uploadExperience(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) throws -> UploadReceipt {
        throw unexpected()
    }
    func uploadTaskFile(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) throws -> MobileTaskFile {
        let bytes = try Data(contentsOf: fileURL)
        attachments.append(Attachment(brainID: brainID, mimeType: mimeType, bytes: bytes))
        return MobileTaskFile(id: "staged-\(attachments.count)", displayName: fileName, bytes: bytes.count, sha256: "")
    }
    func removeTaskFile(brainID: String, fileID: String) throws { throw unexpected() }
    func exportBackup(brainID: String, mode: MobileBackupMode) throws -> MobileBackupArtifact { throw unexpected() }
    func importBackup(fileURL: URL) throws -> String { throw unexpected() }
    func buildOnHost(name: String, architecture: String, miniBpw: String?, personalized: Bool, selectionIDs: [String]) throws -> String { throw unexpected() }
    func stageBuildMaterial(fileURL: URL) throws -> MobileBuildMaterial { throw unexpected() }
    func listBuildMaterials() -> [MobileBuildMaterial] { retainedBuildMaterials }
    func removeBuildMaterial(id: String) throws { throw unexpected() }
    func mergeOnHost(name: String, parentIDs: [String]) throws -> MobileMergeResult { throw unexpected() }
    func mergeOperations() throws -> [MobileMergeOperation] { throw unexpected() }
    func controlMerge(id: String, command: String) throws -> MobileMergeOperation { throw unexpected() }
    func emit(_ frame: ChatFrame, turnID: String) async { await callbacks[turnID]?(frame) }
    func finish(_ turnID: String) { completions.removeValue(forKey: turnID)?.resume(); callbacks[turnID] = nil }
    func configurePages(_ values: [Int: MessagePage]) { pages = values }
    func configureBuildMaterials(_ values: [MobileBuildMaterial]) { retainedBuildMaterials = values }
    func configureCancel(_ count: Int) { cancelCount = count }
    func deferHistory() { holdHistory = true }
    func releaseHistory(_ page: MessagePage) { deferredHistory?.resume(returning: page); deferredHistory = nil }
}

@main
@MainActor
struct CompanionContractChecks {
    static var passed = 0

    static func wait(_ condition: @escaping @MainActor () async -> Bool) async throws {
        for _ in 0..<300 {
            if await condition() { return }
            try await Task.sleep(nanoseconds: 1_000_000)
        }
        throw CheckFailure(message: "Inert callback did not reach its expected boundary")
    }

    private static func model(_ gateway: FakeGateway) -> CompanionViewModel {
        // No defaults/Keychain writes belong to the real application account.
        let defaults = MemoryDefaults(suiteName: "inert-not-persisted")!
        return CompanionViewModel(defaults: defaults, gateway: gateway, autoRestore: false)
    }

    static func ready(_ model: CompanionViewModel) async throws {
        model.refreshBrains()
        try await wait { model.selectedBrainID == "brain-1" && !model.isLoadingHistory && model.status == "Ready." }
    }

    static func mark(_ name: String) { passed += 1; print("PASS \(name)") }

    static func main() async throws {
        let voiceGateway = FakeGateway()
        let voiceModel = model(voiceGateway)
        let voiceAudio = VoiceContractAudio()
        try await ready(voiceModel)
        voiceModel.draft = "do not send this draft"
        guard let voiceTarget = voiceModel.voiceTarget else { throw CheckFailure(message: "Ready voice target missing") }
        voiceModel.startVoice(audio: voiceAudio, target: voiceTarget)
        try await wait { voiceModel.voiceConversation.state == .listening }
        voiceAudio.transcription?(.success("spoken message"))
        try await wait { await voiceGateway.turns.count == 1 }
        let voiceTurn = await voiceGateway.turns[0]
        let sent = await voiceGateway.sentText.first
        try check(sent?.0 == "brain-1" && sent?.1 == "spoken message", "Voice used the wrong brain, input, or route")
        try check(voiceModel.draft == "do not send this draft", "Voice changed the ordinary composer")
        await voiceGateway.emit(.token("provisional"), turnID: voiceTurn)
        await voiceGateway.emit(.replyCommitted("early reply"), turnID: voiceTurn)
        try check(voiceAudio.played.isEmpty, "Voice played an incomplete stream")
        await voiceGateway.emit(.result("final reply"), turnID: voiceTurn)
        await voiceGateway.finish(voiceTurn)
        try await wait { voiceAudio.played == ["final reply"] }
        voiceModel.disconnect()
        try check(voiceModel.voiceConversation.state == .idle, "Disconnect did not stop voice")
        mark("Voice uses the ready brain's terminal reply without consuming the draft")

        let fields: [String: Any] = ["schemaVersion": 1, "protocolVersion": 2,
            "token": String(repeating: "A", count: 43), "device": ["id": "device-1"]]
        try check(try GatewayClient.validatedPairingFields(fields).1 == "device-1", "Pairing fields changed")
        for key in ["schemaVersion", "protocolVersion", "token", "device"] {
            var bad = fields; bad[key] = key == "token" ? "short" : NSNull()
            try rejects { _ = try GatewayClient.validatedPairingFields(bad) }
        }
        try rejects { try GatewayClient.validateProtocolVersion(true) }
        try rejects { _ = try GatewayClient.normalizedEndpoint("http://127.not-loopback.0.0.1:41837") }
        mark("protocol 2, schema 1 and bounded credentials")

        try check(GatewayClient.experienceMimeType(fileName: "native.SKILL", suggested: "") == "application/zip", "Skill archive MIME")
        try check(GatewayClient.experienceMimeType(fileName: "native.zip", suggested: "x-custom") == "application/zip", "ZIP MIME")
        try check(GatewayClient.encodedFileName("100%20 日本.skill").removingPercentEncoding == "100%20 日本.skill", "Filename changed")
        mark("Learn archives and exact filename encoding")

        var sequence: Int?
        let unknown = Data(#"{"type":"stream","event":{"type":"future","brainId":"b","turnId":"t","sequence":0}}"#.utf8)
        try check(try GatewayClient.correlatedChatFrame(unknown, brainID: "b", turnID: "t", lastSequence: &sequence) == nil, "Unknown event should be ignored")
        try rejects { _ = try GatewayClient.correlatedChatFrame(unknown, brainID: "b", turnID: "t", lastSequence: &sequence) }
        let wrong = Data(#"{"type":"result","turnId":"wrong","brainMessage":{"content":"wrong"}}"#.utf8)
        try rejects { _ = try GatewayClient.correlatedChatFrame(wrong, brainID: "b", turnID: "t", lastSequence: &sequence) }
        let committed = Data(#"{"type":"stream","event":{"type":"chat-reply-committed","brainMessage":{"content":"kept"}}}"#.utf8)
        try check(GatewayClient.parseChatFrame(committed) == .replyCommitted("kept"), "Committed reply missing")
        try check(GatewayClient.parseChatFrame(committed)?.isTerminal == false, "Committed is not terminal")
        let studioReview = Data(#"{"type":"stream","event":{"type":"chat-action","mobileReviewAvailable":false,"actionEvent":{"id":"studio-ask","state":"approval-required","action":{"kind":"tool"}}}}"#.utf8)
        try check(GatewayClient.parseChatFrame(studioReview) == .toolReview("studio-ask", pending: false, label: "Approval needed in Studio"),
            "A separate Studio review must not become a phone approval button")
        let stopped = Data(#"{"type":"error","error":"stopped","cancelled":true}"#.utf8)
        try check(GatewayClient.parseChatFrame(stopped) == .failure("stopped", true) &&
            GatewayClient.parseChatFrame(stopped)?.isTerminal == true, "Terminal error lost its cancellation disposition")
        try rejects { try GatewayClient.requireTerminalFrame(false) }
        try GatewayClient.requireTerminalFrame(true)
        mark("correlated ordered stream, unknown events and terminal EOF")

        let page = try GatewayClient.validatedMessagePage(["messages": [], "hasOlder": true, "nextBeforeSequence": 20], beforeSequence: 40)
        try check(page.hasOlder && page.messages.isEmpty && page.nextBeforeSequence == 20, "Empty ledger page must keep its cursor")
        for cursor in [40, 0, 9_007_199_254_740_992] {
            try rejects { _ = try GatewayClient.validatedMessagePage(["messages": [], "hasOlder": true, "nextBeforeSequence": cursor], beforeSequence: 40) }
        }
        mark("decreasing safe history cursors, including action-only pages")

        let receipt = try GatewayClient.validatedUploadReceipt(["schemaVersion": 1, "fileName": "x.skill", "bytes": 10,
            "results": [["warnings": ["partial"], "coverage": ["complete": false]]]])
        try check(receipt.warnings.count == 2, "Warnings or incomplete coverage silently lost")
        try rejects { _ = try GatewayClient.validatedUploadReceipt(["fileName": "x.skill"]) }
        mark("truthful learning receipts and warnings")

        let observedDeviceID = "gpu:inert"
        let allocationHash = String(repeating: "b", count: 64)
        let observed: [String: Any] = ["schemaVersion": 1, "configSha256": allocationHash, "allowAutomaticIncrease": true, "devices": [[
            "id": observedDeviceID, "label": "Inert GPU", "kind": "gpu", "backend": "mps", "unifiedMemory": true,
            "totalBytes": 8192, "availableBytes": NSNull(),
            "allocation": ["deviceId": observedDeviceID, "enabled": true, "mode": "auto", "percent": 90,
                           "autoIncrease": false]
        ]]]
        let acceleratorReview = try GatewayClient.validatedAcceleratorSettings(observed)
        let requestedAllocation = MobileAcceleratorAllocation(deviceId: observedDeviceID, enabled: true,
            mode: "manual", percent: 42, autoIncrease: true)
        let update = try GatewayClient.confirmedAcceleratorUpdate(acceleratorReview, allocation: requestedAllocation)
        let wire = update["allocation"] as? [String: Any]
        try check(Set(update.keys) == ["configSha256", "confirmed", "allocation"] &&
            update["configSha256"] as? String == allocationHash && update["confirmed"] as? Bool == true &&
            wire?["deviceId"] as? String == "gpu:inert" && wire?["mode"] as? String == "manual" &&
            wire?["percent"] as? Int == 42 && wire?["enabled"] as? Bool == true && wire?["autoIncrease"] as? Bool == true,
            "Confirmed accelerator request did not preserve the exact reviewed device and share")
        try rejects {
            _ = try GatewayClient.confirmedAcceleratorUpdate(acceleratorReview,
                allocation: .init(deviceId: "gpu:unreviewed", enabled: true, mode: "manual", percent: 42, autoIncrease: false))
        }
        try rejects {
            _ = try GatewayClient.confirmedAcceleratorUpdate(acceleratorReview,
                allocation: .init(deviceId: observedDeviceID, enabled: true, mode: "manual", percent: 101, autoIncrease: false))
        }
        var fixedCapReview = observed
        fixedCapReview["allowAutomaticIncrease"] = false
        let fixedCap = try GatewayClient.validatedAcceleratorSettings(fixedCapReview)
        try rejects { _ = try GatewayClient.confirmedAcceleratorUpdate(fixedCap, allocation: requestedAllocation) }
        var fixedAllocation = requestedAllocation
        fixedAllocation.autoIncrease = false
        _ = try GatewayClient.confirmedAcceleratorUpdate(fixedCap, allocation: fixedAllocation)
        mark("confirmed accelerator allocation uses an observed device and exact reviewed hash")

        let brainSettingsWire: [String: Any] = ["schemaVersion": 1, "brainId": "brain-fixture", "configSha256": allocationHash,
            "onlineLearning": true, "activeMode": false, "bestWorkEnabled": false, "bestWorkExplorationBranches": 16,
            "autoLoad": false, "autoLoadRevision": 4]
        let reviewedSettings = try GatewayClient.validatedBrainSettings(brainSettingsWire, brainID: "brain-fixture")
        let settingsUpdate = try GatewayClient.confirmedBrainSettingChange(brainID: "brain-fixture", reviewed: reviewedSettings, change: .toggle(.autoLoad, true))
        try check(Set(settingsUpdate.keys) == ["brainId", "configSha256", "confirmed", "setting", "value", "autoLoadRevision"] &&
            settingsUpdate["autoLoadRevision"] as? Int == 4 && settingsUpdate["setting"] as? String == "autoLoad" &&
            settingsUpdate["value"] as? Bool == true && settingsUpdate["confirmed"] as? Bool == true,
            "The confirmed Auto-load update must retain both exact revisions and the selected brain")
        try rejects { _ = try GatewayClient.validatedBrainSettings(brainSettingsWire, brainID: "foreign-brain") }
        try rejects { _ = try GatewayClient.confirmedBrainSettingChange(brainID: "brain-fixture", reviewed: reviewedSettings, change: .candidates(17)) }
        mark("confirmed brain settings bind the exact owner and Auto-load revision")

        let galleryWire: [String: Any] = ["schemaVersion": 1, "brainId": "brain-fixture", "nextCursor": "exact-cursor",
            "artifacts": [["id": "native-picture", "modality": "image", "mimeType": "image/png", "bytes": 128,
                "createdAt": "2026-11-27T00:00:00Z", "available": true, "playbackId": "local-lease"]]]
        let gallery = try GatewayClient.validatedGeneratedMedia(galleryWire, brainID: "brain-fixture", cursor: nil)
        try check(gallery.artifacts.first?.canDownload == true && gallery.nextCursor == "exact-cursor", "A valid scoped artifact was lost")
        try rejects { _ = try GatewayClient.validatedGeneratedMedia(galleryWire, brainID: "foreign-brain", cursor: nil) }
        try rejects { _ = try GatewayClient.validatedGeneratedMedia(galleryWire, brainID: "brain-fixture", cursor: "exact-cursor") }
        try check(MobileGeneratedArtifact.matchesType(Data([137, 80, 78, 71, 13, 10, 26, 10]), mimeType: "image/png") &&
            !MobileGeneratedArtifact.matchesType(Data("<svg/>".utf8), mimeType: "image/png"), "Gallery accepted a mislabeled file")
        mark("generated media requires exact owner, advancing cursor and verified file signature")

        let agents: [String: Any] = [
            "schemaVersion": 1, "brainId": "brain-1", "canMessage": true, "helpers": [],
            "forkReview": ["id": "fork-review", "expiresAt": "2026-11-27T00:02:00Z"],
            "native": [["id": "fork-1", "name": "Native fixture", "state": "idle"]],
            "jobs": [["id": "job-1", "childId": "fork-1", "kind": "merge", "state": "queued",
                      "updatedAt": "2026-11-27T00:00:00Z", "canStop": false]]
        ]
        let agentStatus = try GatewayClient.validatedAgentStatus(agents, brainID: "brain-1")
        try check(agentStatus.native.first?.id == "fork-1" && agentStatus.jobs.first?.canStop == false, "Wrong native fork or merge stop authority")
        try check(agentStatus.forkReview?.id == "fork-review", "Scoped fork review was lost")
        try rejects { _ = try GatewayClient.validatedAgentStatus(agents, brainID: "brain-2") }
        let agentRequest = try GatewayClient.confirmedAgentRequest(.message(childID: "fork-1", requestID: "actual-message", text: "Hello"))
        try check(Set(agentRequest.keys) == ["command", "confirmed", "childId", "requestId", "text"] &&
            agentRequest["command"] as? String == "message-native" && agentRequest["confirmed"] as? Bool == true &&
            agentRequest["childId"] as? String == "fork-1" && agentRequest["requestId"] as? String == "actual-message",
            "Native message lost its exact reviewed target or request ID")
        try rejects { _ = try GatewayClient.confirmedAgentRequest(.message(childID: "fork-1", requestID: "id", text: String(repeating: "é", count: 2049))) }
        let createFork = try GatewayClient.confirmedAgentRequest(.createFork(reviewID: "fork-review", name: "Reviewed name"))
        try check(Set(createFork.keys) == ["command", "confirmed", "reviewId", "name"] &&
            createFork["command"] as? String == "create-native-fork" && createFork["confirmed"] as? Bool == true &&
            createFork["reviewId"] as? String == "fork-review" && createFork["name"] as? String == "Reviewed name",
            "Fork creation lost its exact review, name, or confirmation")
        try rejects { _ = try GatewayClient.confirmedAgentRequest(.createFork(reviewID: "fork-review", name: "unsafe\nname")) }
        let applyMerge = try GatewayClient.confirmedAgentRequest(.confirmMerge(reviewID: "merge-review", childID: "fork-1"))
        try check(Set(applyMerge.keys) == ["command", "confirmed", "reviewId", "childId"] &&
            applyMerge["command"] as? String == "confirm-native-merge" && applyMerge["confirmed"] as? Bool == true &&
            applyMerge["reviewId"] as? String == "merge-review" && applyMerge["childId"] as? String == "fork-1",
            "Merge confirmation lost its reviewed fork or review ID")
        mark("agent list and confirmed native control contracts")

        let captureGateway = FakeGateway()
        let captureModel = model(captureGateway)
        try await ready(captureModel)
        captureModel.draft = "Keep this draft, including its spacing. "
        let captureTarget = try captureModel.captureTarget ?? { throw CheckFailure(message: "Ready chat has no capture target") }()
        let originalPhoto = Data([0xff, 0xd8, 0x00, 0xab, 0xff, 0xd9])
        let originalAudio = Data([0, 0, 0, 24, 0x66, 0x74, 0x79, 0x70, 0xff])
        for (kind, bytes, mime) in [(CapturedTaskMediaKind.photo, originalPhoto, "image/jpeg"),
            (.microphone, originalAudio, "audio/mp4")] {
            let path = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: path) }
            try bytes.write(to: path)
            captureModel.attachCapturedTaskMedia(path, kind: kind, target: captureTarget)
            try await wait { !captureModel.isAttaching }
            let attachment = await captureGateway.attachments.last
            try check(attachment == .init(brainID: "brain-1", mimeType: mime, bytes: bytes), "Capture was not staged as the original task file")
            try check(!FileManager.default.fileExists(atPath: path.path), "Capture's private staging was not retired")
        }
        let captureTurns = await captureGateway.turns
        try check(captureModel.draftTaskFiles.map(\.id) == ["staged-1", "staged-2"] &&
            captureModel.draft == "Keep this draft, including its spacing. " && captureTurns.isEmpty,
            "Attaching capture modified/submitted draft instead of adding pending attachments")
        mark("phone camera and microphone stage original bytes as task attachments without sending the draft")

        let emptyCapture = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: emptyCapture) }
        try Data().write(to: emptyCapture)
        captureModel.attachCapturedTaskMedia(emptyCapture, kind: .microphone, target: captureTarget)
        try await wait { !captureModel.isAttaching }
        let countAfterEmpty = await captureGateway.attachments.count
        try check(countAfterEmpty == 2 && !FileManager.default.fileExists(atPath: emptyCapture.path),
            "Empty microphone media was uploaded or retained")
        mark("empty phone capture cannot reach the gateway")

        let staleCapture = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: staleCapture) }
        try originalPhoto.write(to: staleCapture)
        captureModel.disconnect()
        captureModel.attachCapturedTaskMedia(staleCapture, kind: .photo, target: captureTarget)
        let countAfterDisconnect = await captureGateway.attachments.count
        try check(countAfterDisconnect == 2 && !FileManager.default.fileExists(atPath: staleCapture.path),
            "Capture escaped disconnected session or left a private file")
        mark("stale capture cannot upload to a disconnected session")

        let history = FakeGateway()
        let existing = GatewayMessage(id: "m1", role: "brain", content: "newer", createdAt: "now")
        let old = GatewayMessage(id: "m0", role: "human", content: "older", createdAt: "before")
        await history.configurePages([0: MessagePage(messages: [existing], hasOlder: true, nextBeforeSequence: 100),
            100: MessagePage(messages: [], hasOlder: true, nextBeforeSequence: 50),
            50: MessagePage(messages: [old, existing], hasOlder: false, nextBeforeSequence: nil)])
        let paging = model(history); try await ready(paging)
        paging.loadEarlier(); try await wait { await history.requests.count == 2 && !paging.isLoadingHistory }
        try check(paging.hasOlderMessages && paging.messages.count == 1, "Empty history page stopped pagination")
        paging.loadEarlier(); try await wait { await history.requests.count == 3 && !paging.isLoadingHistory }
        try check(paging.messages.map(\.id) == ["m0", "m1"] && !paging.hasOlderMessages, "History duplicated or misordered")
        mark("actual view-model Load earlier, empty pages and deduplication")

        let gateway = FakeGateway(); let chat = model(gateway); try await ready(chat)
        chat.draft = "first"; chat.sendOrQueue()
        try await wait { await gateway.turns.count == 1 }
        let turn = await gateway.turns[0]
        chat.draft = "queued"; chat.sendOrQueue()
        try check(chat.queuedCount == 1, "Queue missing")
        chat.selectedBrainID = "brain-2"
        try check(chat.selectedBrainID == "brain-1", "Active turn changed brain")
        chat.stopTurn(); try await wait { await gateway.cancellations.count == 1 }
        try check(chat.isChatting && chat.isStopping && chat.queuedCount == 1, "Cancel request falsely acknowledged or erased queue")
        await gateway.emit(.state("stopped", nil), turnID: turn)
        await gateway.emit(.failure("stopped", true), turnID: turn)
        await gateway.finish(turn)
        try await wait { !chat.isChatting }
        chat.selectedBrainID = "brain-2"
        try check(chat.selectedBrainID == "brain-1", "Retained queue can cross brains")
        try check(chat.queuedCount == 1, "Stopped queue was drained")
        mark("Stop awaits acknowledgement, keeps queue and brain ownership")

        chat.sendNextQueued(); try await wait { await gateway.turns.count == 2 }
        let second = await gateway.turns[1]
        await gateway.emit(.replyCommitted("persisted"), turnID: second)
        try check(chat.messages.last?.pending == false && chat.isChatting, "Committed visible reply keeps spinner or ends turn early")
        await gateway.emit(.state("suspended", nil), turnID: second)
        await gateway.emit(.failure("generic exact pause receipt", false), turnID: second)
        await gateway.finish(second); try await wait { !chat.isChatting }
        try check(chat.status == "Turn paused in Studio.", "Typed pause overwritten by generic error/Ready")
        mark("reply-complete presentation and typed suspension disposition")

        await gateway.configureCancel(0)
        chat.draft = "third"; chat.sendOrQueue(); try await wait { await gateway.turns.count == 3 }
        let third = await gateway.turns[2]
        chat.stopTurn(); try await wait { await gateway.cancellations.count == 2 }
        try check(chat.isChatting && !chat.status.hasPrefix("Stopped"), "Zero cancel count pretended stop")
        await gateway.emit(.result("finished naturally"), turnID: third)
        await gateway.finish(third); try await wait { !chat.isChatting }
        try check(chat.status == "Turn finished. Queued messages are kept.", "Natural finish mislabeled stopped")
        mark("zero cancel count never claims an acknowledged stop")

        chat.draft = "late"; chat.sendOrQueue(); try await wait { await gateway.turns.count == 4 }
        let late = await gateway.turns[3]
        chat.disconnect()
        await gateway.emit(.token("must not appear"), turnID: late)
        await gateway.finish(late)
        for _ in 0..<5 { await Task.yield() }
        try check(!chat.isPaired && chat.messages.isEmpty && chat.status.hasPrefix("Disconnected"), "Late chat changed disconnected state")
        mark("late stream completion cannot mutate a disconnected session")

        let slowHistory = FakeGateway(); await slowHistory.deferHistory()
        let disconnected = model(slowHistory); disconnected.refreshBrains()
        try await wait { await slowHistory.deferredHistory != nil }
        disconnected.disconnect()
        await slowHistory.releaseHistory(MessagePage(messages: [existing], hasOlder: true, nextBeforeSequence: 100))
        for _ in 0..<5 { await Task.yield() }
        try check(disconnected.messages.isEmpty && !disconnected.hasOlderMessages, "Late history resurrected old connection")
        mark("late history cannot resurrect disconnected state")

        let buildGateway = FakeGateway()
        let selection = MobileBuildMaterial(id: "original-claim", name: "notes.txt", bytes: 12)
        await buildGateway.configureBuildMaterials([selection])
        let build = model(buildGateway)
        build.refreshBuildMaterials()
        try await wait { !build.isPreparingBuildFiles }
        try check(build.buildMaterials == [selection] && build.buildError == nil, "Reopening Build lost the host's saved selection")
        build.disconnect()
        try check(build.buildMaterials.isEmpty, "Disconnected phone still shows saved Build selections")
        mark("Build lists the paired host's retained selections")

        let unready = model(FakeGateway()); unready.draft = "keep this draft"; unready.sendOrQueue()
        try check(unready.draft == "keep this draft" && !unready.isChatting, "Rejected send erased draft")
        mark("unready send preserves the user's draft")
        print("\(passed) native Swift inert contract groups passed. No iOS UI runtime or model was used.")
    }
}
