// Host contract. Uses only temporary control files and request construction, no media or network.
import Foundation

@main
private enum CompanionScreenBroadcastChecks {
    static func main() throws {
        let ticket = String(repeating: "V", count: 43)
        let pin = String(repeating: "a", count: 64)
        let data = Data("""
          {"schemaVersion":1,"brainId":"target","sessionId":"lease","source":"screen","retention":"working",
           "maxPacketBytes":4096,"width":320,"height":180,"fps":1,
           "broadcastLaunchToken":"\(ticket)","broadcastLaunchTtlSeconds":20}
          """.utf8)
        let lease = try MobileLiveLease.decode(data, brainID: "target", source: .deviceScreen)
        precondition(lease.source == .screen)
        precondition((try? MobileLiveLease.decode(data, brainID: "wrong", source: .deviceScreen)) == nil)
        precondition((try? MobileLiveLease.decode(data, brainID: "target", source: .screen)) == nil)
        let address = "https://192.168.1.1:7515/#sha256=\(pin)"
        let start = SystemScreenBroadcastLaunch(id: UUID(), address: address, lease: lease, expiresAt: 120)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("omni-broadcast-\(UUID())")
        defer { try? FileManager.default.removeItem(at: folder) }
        let host = SystemScreenBroadcastStore(directory: folder)
        let extensionProcess = SystemScreenBroadcastStore(directory: folder)
        try host.arm(start, now: 100)
        precondition(host.status(start.id)?.stage == .armed)
        let claimed = try extensionProcess.take(now: 102)
        precondition(claimed?.id == start.id)
        let replay = try extensionProcess.take(now: 103)
        precondition(replay == nil)
        precondition(host.status(start.id)?.stage == .starting)
        let stored = try Data(contentsOf: folder.appendingPathComponent("control.json"))
        precondition(!String(decoding: stored, as: UTF8.self).contains(ticket), "The claim ticket survived its only read.")
        extensionProcess.mark(start.id, stage: .live, at: 104)
        precondition(host.status(start.id)?.stage == .live)
        precondition(host.status(start.id)?.updatedAt == 104)
        host.revoke(UUID())
        precondition(extensionProcess.status(start.id)?.stage == .live, "One lease may not cancel another.")
        host.revoke(start.id)
        precondition(extensionProcess.status(start.id) == nil)
        extensionProcess.mark(start.id, stage: .live, at: 106)
        precondition(host.status(start.id) == nil, "A late frame acknowledgement reactivated a revoked transfer.")
        try host.arm(start, now: 100)
        let expired = try extensionProcess.take(now: 121)
        precondition(expired == nil)

        let transport = try SystemScreenBroadcastTransport(address: address, lease: lease)
        let request = transport.request(.claim, credential: ticket)
        precondition(request.url?.absoluteString == "https://192.168.1.1:7515/v1/brains/target/live-observation/broadcast/lease/claim")
        precondition(request.httpMethod == "POST" && request.httpBody == nil)
        precondition(request.value(forHTTPHeaderField: "Authorization") == "OmniScreenBroadcast \(ticket)")
        let frame = transport.request(.frame(Data([1, 2, 3])), credential: ticket)
        precondition(frame.value(forHTTPHeaderField: "Content-Type") == "image/png" && frame.value(forHTTPHeaderField: "Content-Length") == "3")
        precondition(frame.httpBody == Data([1, 2, 3]))
        precondition(transport.request(.stop, credential: ticket).httpMethod == "DELETE")
        precondition((try? SystemScreenBroadcastTransport(address: "https://192.168.1.1:7515", lease: lease)) == nil)
        precondition((try? SystemScreenBroadcastTransport(address: "http://192.168.1.1:7515", lease: lease)) == nil)
        print("iOS screen broadcast: exact lease, one-use local handoff, revocation, expiry and scoped requests passed")
    }
}
