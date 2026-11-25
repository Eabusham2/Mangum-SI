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

private actor FakeGateway: CompanionGateway {
    var pages: [Int: MessagePage] = [:]
    var requests: [(String, Int?)] = []
    var turns: [String] = []
    var callbacks: [String: @Sendable (ChatFrame) async -> Void] = [:]
    var completions: [String: CheckedContinuation<Void, Error>] = [:]
    var cancellations: [(String, String)] = []
    var cancelCount = 1
    var deferredHistory: CheckedContinuation<MessagePage, Error>?
    var holdHistory = false

    func listBrains() -> [BrainSummary] {
        [BrainSummary(id: "brain-1", name: "One", readiness: "ready"),
         BrainSummary(id: "brain-2", name: "Two", readiness: "ready")]
    }
    func listMessagePage(brainID: String, beforeSequence: Int?) async throws -> MessagePage {
        requests.append((brainID, beforeSequence))
        if holdHistory { return try await withCheckedThrowingContinuation { deferredHistory = $0 } }
        return pages[beforeSequence ?? 0] ?? MessagePage(messages: [], hasOlder: false, nextBeforeSequence: nil)
    }
    func streamChat(brainID: String, input: String, turnID: String,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws {
        turns.append(turnID)
        callbacks[turnID] = onFrame
        try await withCheckedThrowingContinuation { completions[turnID] = $0 }
    }
    func cancel(brainID: String, turnID: String) -> Int {
        cancellations.append((brainID, turnID)); return cancelCount
    }
    func uploadExperience(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) throws -> UploadReceipt {
        throw CheckFailure(message: "This lifecycle fixture must not upload or learn")
    }
    func emit(_ frame: ChatFrame, turnID: String) async { await callbacks[turnID]?(frame) }
    func finish(_ turnID: String) { completions.removeValue(forKey: turnID)?.resume(); callbacks[turnID] = nil }
    func configurePages(_ values: [Int: MessagePage]) { pages = values }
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

        let unready = model(FakeGateway()); unready.draft = "keep this draft"; unready.sendOrQueue()
        try check(unready.draft == "keep this draft" && !unready.isChatting, "Rejected send erased draft")
        mark("unready send preserves the user's draft")
        print("\(passed) native Swift inert contract groups passed. No iOS UI runtime or model was used.")
    }
}
