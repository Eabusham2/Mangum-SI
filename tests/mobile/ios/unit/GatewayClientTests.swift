import XCTest
@testable import OmniCompanion

final class GatewayClientTests: XCTestCase {
    private actor FrameCollector {
        var values: [ChatFrame] = []
        func append(_ value: ChatFrame) { values.append(value) }
    }

    private final class ProgressCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: Int64 = 0
        func set(_ value: Int64) { lock.lock(); stored = value; lock.unlock() }
        func get() -> Int64 { lock.lock(); defer { lock.unlock() }; return stored }
    }

    func testEndpointAllowsOnlyLoopbackHTTPAndRequiresPinnedLANHTTPS() throws {
        let pin = String(repeating: "ab", count: 32)
        XCTAssertEqual(try GatewayClient.normalizedEndpoint("http://127.0.0.1:41837/").absoluteString, "http://127.0.0.1:41837")
        XCTAssertEqual(
            try GatewayClient.normalizedEndpoint("https://192.168.1.20:41837/#sha256=\(pin.uppercased())").absoluteString,
            "https://192.168.1.20:41837/#sha256=\(pin)"
        )
        XCTAssertThrowsError(try GatewayClient.normalizedEndpoint("http://example.com:41837"))
        XCTAssertThrowsError(try GatewayClient.normalizedEndpoint("http://192.168.1.20:41837"))
        XCTAssertThrowsError(try GatewayClient.normalizedEndpoint("https://192.168.1.20:41837"))
        XCTAssertThrowsError(try GatewayClient.normalizedEndpoint("http://user@127.0.0.1:41837"))
        XCTAssertThrowsError(try GatewayClient.normalizedEndpoint("http://127.0.0.1:41837/hidden"))
        XCTAssertThrowsError(try GatewayClient.normalizedEndpoint("http://127.not-loopback.0.0.1:41837"))
    }

    func testParsesStreamFramesWithoutBehavioralPromptText() throws {
        let token = Data(#"{"type":"stream","event":{"type":"chat-token","delta":"hello"}}"#.utf8)
        let action = Data(#"{"type":"stream","event":{"type":"chat-action","actionEvent":{"action":{"kind":"imagine"}}}}"#.utf8)
        let result = Data(#"{"type":"result","brainMessage":{"content":"whole reply"}}"#.utf8)
        XCTAssertEqual(GatewayClient.parseChatFrame(token), .token("hello"))
        XCTAssertEqual(GatewayClient.parseChatFrame(action), .action("imagine"))
        XCTAssertEqual(GatewayClient.parseChatFrame(result), .result("whole reply"))
    }

    func testCurrentStreamPhasesDoNotPretendToBeTerminal() throws {
        let committed = Data(#"{"type":"stream","event":{"type":"chat-reply-committed","brainMessage":{"content":"durable reply"}}}"#.utf8)
        let phase = Data(#"{"type":"stream","event":{"type":"chat-phase","phase":"reply-complete-learning"}}"#.utf8)
        XCTAssertEqual(GatewayClient.parseChatFrame(committed), .replyCommitted("durable reply"))
        XCTAssertEqual(GatewayClient.parseChatFrame(phase), .phase("reply-complete-learning"))
        XCTAssertFalse(try XCTUnwrap(GatewayClient.parseChatFrame(committed)).isTerminal)
        XCTAssertThrowsError(try GatewayClient.requireTerminalFrame(false))
        XCTAssertNoThrow(try GatewayClient.requireTerminalFrame(true))
    }

    func testExactTurnCorrelationAndUnknownFutureEvents() throws {
        var sequence: Int?
        let unknown = Data(#"{"type":"stream","event":{"type":"future-event","brainId":"b","turnId":"t","sequence":0}}"#.utf8)
        XCTAssertNil(try GatewayClient.correlatedChatFrame(unknown, brainID: "b", turnID: "t", lastSequence: &sequence))
        XCTAssertEqual(sequence, 0)
        XCTAssertThrowsError(try GatewayClient.correlatedChatFrame(unknown, brainID: "b", turnID: "t", lastSequence: &sequence))
        let wrong = Data(#"{"type":"result","turnId":"other","brainMessage":{"content":"wrong"}}"#.utf8)
        XCTAssertThrowsError(try GatewayClient.correlatedChatFrame(wrong, brainID: "b", turnID: "t", lastSequence: &sequence))
    }

    func testProtocolPairingAndSkillArchiveContracts() throws {
        let fields: [String: Any] = ["schemaVersion": 1, "protocolVersion": 2,
            "token": String(repeating: "A", count: 43), "device": ["id": "device-1"]]
        XCTAssertEqual(try GatewayClient.validatedPairingFields(fields).1, "device-1")
        XCTAssertThrowsError(try GatewayClient.validateProtocolVersion(1))
        XCTAssertThrowsError(try GatewayClient.validatedPairingFields(fields.merging(["schemaVersion": true]) { _, next in next }))
        XCTAssertThrowsError(try GatewayClient.validatedPairingFields(fields.merging(["token": "short"]) { _, next in next }))
        XCTAssertEqual(GatewayClient.experienceMimeType(fileName: "Example.SKILL", suggested: ""), "application/zip")
        XCTAssertEqual(GatewayClient.encodedFileName("100%20.skill").removingPercentEncoding, "100%20.skill")
    }

    func testHistoryCursorAdvancesEvenForAnEmptyActionOnlyPage() throws {
        let page = try GatewayClient.validatedMessagePage(["messages": [], "hasOlder": true, "nextBeforeSequence": 20], beforeSequence: 40)
        XCTAssertTrue(page.messages.isEmpty)
        XCTAssertTrue(page.hasOlder)
        XCTAssertEqual(page.nextBeforeSequence, 20)
        XCTAssertThrowsError(try GatewayClient.validatedMessagePage(["messages": [], "hasOlder": true, "nextBeforeSequence": 40], beforeSequence: 40))
        XCTAssertThrowsError(try GatewayClient.validatedMessagePage(["messages": [], "hasOlder": true, "nextBeforeSequence": 9_007_199_254_740_992], beforeSequence: nil))
    }

    func testHostGatewayRoundTripWhenProvided() async throws {
        guard let endpoint = ProcessInfo.processInfo.environment["OMNI_GATEWAY_ENDPOINT"],
              !endpoint.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw XCTSkip("The host fake gateway is only present in simulator CI.")
        }
        let paired = try await GatewayClient(endpoint: endpoint).pair(code: "123456", deviceName: "iOS unit test")
        let client = try GatewayClient(endpoint: paired.endpoint.absoluteString, token: paired.token)
        let listedBrains = try await client.listBrains()
        let brain = try XCTUnwrap(listedBrains.first)
        XCTAssertEqual(brain.id, "brain-1")
        let history = try await client.listMessages(brainID: brain.id)
        XCTAssertEqual(history.first?.content, "Existing persisted conversation")

        let frames = FrameCollector()
        try await client.streamChat(brainID: brain.id, input: "Hello", turnID: UUID().uuidString,
                                    attachmentIDs: [], replacesTurnID: nil) { frame in
            await frames.append(frame)
        }
        let receivedFrames = await frames.values
        XCTAssertTrue(receivedFrames.contains(.token("Same-brain emulator reply")))
        XCTAssertTrue(receivedFrames.contains(.result("Same-brain emulator reply")))

        let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("omni-ios-upload-\(UUID().uuidString).raw")
        defer { try? FileManager.default.removeItem(at: temporary) }
        try Data(repeating: 0x5a, count: 2 * 1024 * 1024).write(to: temporary, options: .atomic)
        let progress = ProgressCollector()
        let receipt = try await client.uploadExperience(
            brainID: brain.id,
            fileURL: temporary,
            fileName: "simulator-audio.raw",
            mimeType: "audio/x-raw"
        ) { sent, _ in progress.set(sent) }
        XCTAssertEqual(receipt.bytes, 2 * 1024 * 1024)
        XCTAssertEqual(receipt.sourceCount, 1)
        XCTAssertEqual(progress.get(), 2 * 1024 * 1024)
    }
}
