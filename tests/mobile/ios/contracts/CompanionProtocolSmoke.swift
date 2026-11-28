import Foundation

private actor FrameCollector {
    var frames: [ChatFrame] = []
    func append(_ frame: ChatFrame) { frames.append(frame) }
}

private final class ProgressCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Int64 = 0
    func update(_ next: Int64) { lock.lock(); value = next; lock.unlock() }
    func read() -> Int64 { lock.lock(); defer { lock.unlock() }; return value }
}

@main
struct CompanionProtocolSmoke {
    static func main() async throws {
        let endpoint = CommandLine.arguments.dropFirst().first ?? "http://127.0.0.1:41837"
        let paired = try await GatewayClient(endpoint: endpoint).pair(code: "123456", deviceName: "Swift protocol smoke")
        let client = try GatewayClient(endpoint: paired.endpoint.absoluteString, token: paired.token)
        let brains = try await client.listBrains()
        guard let brain = brains.first, brain.id == "brain-1" else {
            throw GatewayError(status: nil, message: "The same-brain listing was not returned.")
        }
        let history = try await client.listMessages(brainID: brain.id)
        guard history.first?.content == "Existing persisted conversation" else {
            throw GatewayError(status: nil, message: "Continuous history was not returned.")
        }
        let earlier = try await client.listMessagePage(brainID: brain.id, beforeSequence: 3)
        guard earlier.messages.isEmpty, !earlier.hasOlder else {
            throw GatewayError(status: nil, message: "The synthetic action-only history page was not preserved.")
        }

        let frames = FrameCollector()
        try await client.streamChat(brainID: brain.id, input: "Hello from Swift", turnID: UUID().uuidString,
                                    attachmentIDs: [], replacesTurnID: nil) { frame in
            await frames.append(frame)
        }
        let received = await frames.frames
        guard received.contains(.token("Same-brain emulator reply")),
              received.contains(.result("Same-brain emulator reply")) else {
            throw GatewayError(status: nil, message: "The streamed neural reply was incomplete.")
        }

        let upload = FileManager.default.temporaryDirectory.appendingPathComponent("omni-ios-smoke-\(UUID().uuidString).raw")
        defer { try? FileManager.default.removeItem(at: upload) }
        try Data(repeating: 0x5a, count: 2 * 1024 * 1024).write(to: upload, options: .atomic)
        let progress = ProgressCollector()
        let receipt = try await client.uploadExperience(
            brainID: brain.id,
            fileURL: upload,
            fileName: "swift skill 100%.skill",
            mimeType: "application/octet-stream"
        ) { sent, _ in progress.update(sent) }
        guard receipt.bytes == 2 * 1024 * 1024,
              receipt.sourceCount == 1,
              receipt.fileName == "swift skill 100%.skill",
              progress.read() == 2 * 1024 * 1024 else {
            throw GatewayError(status: nil, message: "Unexpected fixture receipt: bytes=\(receipt.bytes), sources=\(receipt.sourceCount), name=\(receipt.fileName), progress=\(progress.read()).")
        }
        let requested = try await client.cancel(brainID: brain.id, turnID: "synthetic-ended-turn")
        guard requested == 1 else { throw GatewayError(status: nil, message: "Cancel request receipt missing.") }
        let microphone = try await client.openLiveObservation(brainID: brain.id, source: .microphone)
        let pcm = Data([0, 0, 0, 63])
        guard try await client.pushLiveObservation(microphone, packet: pcm) else {
            throw GatewayError(status: nil, message: "The fixture did not receive the exact PCM frame.")
        }
        try await client.closeLiveObservation(microphone)
        do {
            _ = try await client.pushLiveObservation(microphone, packet: pcm)
            throw GatewayError(status: nil, message: "A frame reached an ended working-memory session.")
        } catch let error as GatewayError where error.status == 404 {}
        let camera = try await client.openLiveObservation(brainID: brain.id, source: .camera)
        let png = Data(base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a5bQAAAAASUVORK5CYII=")!
        guard camera.width == 1, camera.height == 1, try await client.pushLiveObservation(camera, packet: png) else {
            throw GatewayError(status: nil, message: "The fixture did not receive the negotiated PNG frame.")
        }
        try await client.closeLiveObservation(camera)
        print("Swift protocol-2 fake-gateway smoke passed: pairing, history, NDJSON, cancel, file upload, and bounded live PCM/PNG with Stop. Synthetic transport only; no model or sensors ran.")
    }
}
