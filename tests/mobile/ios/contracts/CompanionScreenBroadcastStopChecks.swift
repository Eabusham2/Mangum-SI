// Host-only SampleHandler callbacks. Substitute only the shared store and
// transport; no App Group, network, ReplayKit session, or captured frames.
// swiftc mobile/ios/OmniCompanion/LiveObservation.swift mobile/ios/OmniScreenBroadcast/SampleHandler.swift tests/mobile/ios/contracts/CompanionScreenBroadcastStopChecks.swift -o "$CHECK_PATH"
import Foundation

private enum Fixture {
    enum Event: Equatable { case claim(String), frame(String), stop(String), ended, drain }

    static let launch = String(repeating: "L", count: 43)
    static let transport = String(repeating: "T", count: 43)
    static let lease = try! MobileLiveLease.decode(Data("""
        {"schemaVersion":1,"brainId":"brain","sessionId":"screen","source":"screen","retention":"working",
        "maxPacketBytes":4096,"width":320,"height":180,"fps":1,
        "broadcastLaunchToken":"\(launch)","broadcastLaunchTtlSeconds":20}
        """.utf8), brainID: "brain", source: .deviceScreen)
    static let receipt = Data("""
        {"schemaVersion":1,"brainId":"brain","sessionId":"screen","broadcastToken":"\(transport)","broadcastTtlSeconds":900}
        """.utf8)
    static let session = URLSession(configuration: .ephemeral)
    // The handler dispatches onto its serial lane. The test drives one
    // handler at a time and joins that lane via broadcastFinished().
    static var events: [Event] = []
    static var pending: (task: URLSessionDataTask, reply: @Sendable (Data?) -> Void)?

    static func expect(_ condition: @autoclosure () -> Bool, _ failure: String) {
        if !condition() {
            FileHandle.standardError.write(Data((failure + "\n").utf8))
            exit(1)
        }
    }
}

@main
private enum CompanionScreenBroadcastStopChecks {
    static func main() {
        let pending = SampleHandler()
        pending.broadcastStarted(withSetupInfo: nil)
        let claim = Fixture.pending!
        pending.broadcastFinished()
        claim.reply(Fixture.receipt)
        pending.broadcastFinished()
        Fixture.expect(Fixture.events == [.claim(Fixture.launch), .ended, .stop(Fixture.launch), .drain],
                       "System Stop before the claim acknowledgement must send one launch-ticket DELETE before draining.")
        Fixture.expect(claim.task.state != .suspended, "Stopping must cancel the outstanding claim.")

        Fixture.events = []
        Fixture.pending = nil
        let claimed = SampleHandler()
        claimed.broadcastStarted(withSetupInfo: nil)
        Fixture.pending!.reply(Fixture.receipt)
        claimed.broadcastFinished()
        Fixture.expect(Fixture.events == [.claim(Fixture.launch), .ended, .stop(Fixture.transport), .drain],
                       "System Stop after the claim acknowledgement must use only the transport token.")
        print("ReplayKit stop before and after the claim acknowledgement passed (inert macOS fixture)")
    }
}

struct SystemScreenBroadcastStore {
    enum Stage { case starting, live, ended }
    struct Status { let stage: Stage }
    struct Launch {
        let id = UUID()
        let address = "https://unused.invalid"
        let lease = Fixture.lease
        let expiresAt: TimeInterval
    }

    static func configured() -> Self? { Self() }
    func take(now: TimeInterval) throws -> Launch? { Launch(expiresAt: now + 20) }
    func status(_ id: UUID) -> Status? { Status(stage: .starting) }
    func mark(_ id: UUID, stage: Stage, at uptime: TimeInterval) {
        if stage == .ended { Fixture.events.append(.ended) }
    }
}

final class SystemScreenBroadcastTransport {
    enum Operation { case claim, frame(Data), stop }
    struct Claim: Decodable {
        let schemaVersion: Int
        let brainId: String
        let sessionId: String
        let broadcastToken: String
        let broadcastTtlSeconds: Int
    }
    struct FrameReceipt: Decodable { let schemaVersion: Int; let accepted: Bool }

    init(address: String, lease: MobileLiveLease) throws {}

    func submit(_ operation: Operation, credential: String,
                completion: @escaping @Sendable (Data?) -> Void) -> URLSessionDataTask {
        // Deliberately leave every task suspended; only the fixture completes a claim.
        let task = Fixture.session.dataTask(with: URL(fileURLWithPath: "/dev/null"))
        switch operation {
        case .claim:
            Fixture.events.append(.claim(credential))
            Fixture.pending = (task, completion)
        case .frame: Fixture.events.append(.frame(credential))
        case .stop: Fixture.events.append(.stop(credential))
        }
        return task
    }

    func validateClaim(_ data: Data?) -> Claim? {
        guard data == Fixture.receipt else { return nil }
        return try? JSONDecoder().decode(Claim.self, from: Fixture.receipt)
    }

    func finishRequests() { Fixture.events.append(.drain) }
}
