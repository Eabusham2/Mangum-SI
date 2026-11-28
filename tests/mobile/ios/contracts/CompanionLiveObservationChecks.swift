// Focused working-observation checks with an inert sensor and gateway.
// swiftc mobile/ios/OmniCompanion/LiveObservation.swift tests/mobile/ios/contracts/CompanionLiveObservationChecks.swift -o "$CHECK_PATH"
import CoreGraphics
import Foundation

private actor StubLiveGateway: MobileLiveObservationGateway {
    var opening: CheckedContinuation<MobileLiveLease, Error>?
    var uploading: CheckedContinuation<Void, Error>?
    var uploads: [Data] = []
    var closed: [String] = []

    func openLiveObservation(brainID: String, source: MobileLiveSource) async throws -> MobileLiveLease {
        try await withCheckedThrowingContinuation { opening = $0 }
    }
    func pushLiveObservation(_ lease: MobileLiveLease, packet: Data) async throws -> Bool {
        uploads.append(packet)
        try await withCheckedThrowingContinuation { uploading = $0 }
        return true
    }
    func closeLiveObservation(_ lease: MobileLiveLease) { closed.append(lease.sessionId) }
    func deliver(_ lease: MobileLiveLease) {
        opening?.resume(returning: lease); opening = nil
    }
    func finishUpload() {
        uploading?.resume(); uploading = nil
    }
}

@MainActor
private final class StubSensor: MobileLiveSensor {
    var sink: MobileLiveFrameSink?
    var stops = 0
    func start(_ lease: MobileLiveLease, sink: MobileLiveFrameSink,
               failed: @escaping @Sendable (String) -> Void, ready: @escaping @Sendable () -> Void) throws {
        self.sink = sink
        ready()
    }
    func stop() { stops += 1 }
}

@main
@MainActor
private enum CompanionLiveObservationChecks {
    static func wait(for predicate: () async -> Bool) async {
        for _ in 0..<100 {
            if await predicate() { return }
            try? await Task.sleep(nanoseconds: 2_000_000)
        }
        fatalError("Timed out waiting for the fixture boundary")
    }

    static func main() async throws {
        let source = MobileLiveSource.microphone
        let bytes = Data(#"{"schemaVersion":1,"brainId":"brain-1","sessionId":"session-1","source":"microphone","retention":"working","maxPacketBytes":32000,"sampleRate":16000}"#.utf8)
        let lease = try MobileLiveLease.decode(bytes, brainID: "brain-1", source: source)
        precondition((try? MobileLiveLease.decode(bytes, brainID: "brain-2", source: source)) == nil)
        let wrong = Data(String(decoding: bytes, as: UTF8.self).replacingOccurrences(of: "working", with: "durable").utf8)
        precondition((try? MobileLiveLease.decode(wrong, brainID: "brain-1", source: source)) == nil)
        let rate = Data(String(decoding: bytes, as: UTF8.self).replacingOccurrences(of: "16000", with: "44100").utf8)
        precondition((try? MobileLiveLease.decode(rate, brainID: "brain-1", source: source)) == nil)
        let camera = Data(#"{"schemaVersion":1,"brainId":"brain-1","sessionId":"camera-1","source":"camera","retention":"working","maxPacketBytes":100000,"width":160,"height":90,"fps":1}"#.utf8)
        let visual = try MobileLiveLease.decode(camera, brainID: "brain-1", source: .camera)
        precondition(visual.width == 160 && visual.height == 90)
        let oversized = Data(String(decoding: camera, as: UTF8.self).replacingOccurrences(of: "160", with: "321").utf8)
        precondition((try? MobileLiveLease.decode(oversized, brainID: "brain-1", source: .camera)) == nil)
        let screen = Data(#"{"schemaVersion":1,"brainId":"brain-1","sessionId":"screen-1","source":"screen","retention":"working","maxPacketBytes":250000,"width":320,"height":180,"fps":1}"#.utf8)
        let screenLease = try MobileLiveLease.decode(screen, brainID: "brain-1", source: .screen)
        precondition((try? MobileLiveLease.decode(camera, brainID: "brain-1", source: .screen)) == nil)
        precondition(MobileLiveSource.screen.requestBody["source"] as? String == "screen" && MobileLiveSource.screen.mimeType == "image/png")
        let fitted = NativeLiveFrame.screenRect(source: CGSize(width: 100, height: 200), destination: CGSize(width: 320, height: 180))
        precondition(fitted == CGRect(x: 115, y: 0, width: 90, height: 180), "Portrait screen edges must not be cropped.")
        precondition(NativeLiveFrame.screenRect(source: .zero, destination: CGSize(width: 320, height: 180)) == nil)
        let pcm = [-2, 0.5, 2, Float.nan].withUnsafeBufferPointer { NativeLiveFrame.pcm($0, limit: 16) }
        precondition(pcm == Data([0, 0, 128, 191, 0, 0, 0, 63, 0, 0, 128, 63, 0, 0, 0, 0]))

        let gateway = StubLiveGateway(), live = MobileLiveObservationController(), firstSensor = StubSensor()
        live.start(brainID: "brain-1", source: source, gateway: gateway, sensor: firstSensor)
        await wait { await gateway.opening != nil }
        live.stop()
        await gateway.deliver(lease)
        await wait { await gateway.closed == ["session-1"] }
        precondition(firstSensor.sink == nil, "A late lease started the sensor after Stop.")

        let sensor = StubSensor()
        await wait { !live.isBusy }
        live.start(brainID: "brain-1", source: source, gateway: gateway, sensor: sensor)
        await wait { await gateway.opening != nil }
        await gateway.deliver(lease)
        await wait { sensor.sink != nil }
        let sink = sensor.sink!
        sink.offer { Data([0, 0, 0, 0]) }
        await wait { await gateway.uploads.count == 1 }
        sink.offer { fatalError("A second frame was built during an in-flight upload.") }
        live.stop()
        precondition(sensor.stops == 1, "Stop must release the capture synchronously.")
        sink.offer { fatalError("A retired lease accepted another frame.") }
        await gateway.finishUpload()
        await wait { await gateway.closed == ["session-1", "session-1"] }
        let uploaded = await gateway.uploads
        precondition(uploaded == [Data([0, 0, 0, 0])])
        await wait { !live.isBusy }
        let screenSensor = StubSensor()
        live.start(brainID: "brain-1", source: .screen, gateway: gateway, sensor: screenSensor)
        await wait { await gateway.opening != nil }
        await gateway.deliver(screenLease)
        await wait { live.state == .observing(.screen) }
        live.stop()
        await wait { await gateway.closed.last == "screen-1" }
        precondition(screenSensor.stops == 1)
        print("native live observation: negotiated receipts, PCM, late Stop, and backpressure passed")
    }
}
