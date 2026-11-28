import Darwin
import Foundation

struct SystemScreenBroadcastLaunch: Codable, Sendable {
    let id: UUID
    let address: String
    let lease: MobileLiveLease
    let expiresAt: TimeInterval

    func isValid(at now: TimeInterval) -> Bool {
        let remaining = expiresAt - now
        return remaining > 0 && remaining <= 20 && MobileLiveLease.isRouteID(lease.brainId) &&
            lease.matches(brainID: lease.brainId, source: .deviceScreen)
    }
}

/// Protected local control record. Only the pending one-use ticket is shared;
/// screen frames, the paired bearer and the claimed transport token are not.
struct SystemScreenBroadcastStore: Sendable {
    enum Stage: String, Codable, Sendable { case armed, starting, live, ended }

    struct Status: Codable, Sendable {
        let id: UUID
        let stage: Stage
        let updatedAt: TimeInterval
        fileprivate let launch: SystemScreenBroadcastLaunch?
    }

    let directory: URL
    private var control: URL { directory.appendingPathComponent("control.json") }

    static func configured() -> Self? {
        guard let group = Bundle.main.object(forInfoDictionaryKey: "OmniBroadcastAppGroup") as? String,
              group.hasPrefix("group."),
              let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: group) else { return nil }
        return Self(directory: container.appendingPathComponent("Library/Caches/OmniScreenBroadcast", isDirectory: true))
    }

    func arm(_ launch: SystemScreenBroadcastLaunch, now: TimeInterval) throws {
        try locked {
            guard launch.isValid(at: now) else {
                throw MobileLiveObservationError(message: "The Studio screen sharing ticket expired. Try again.")
            }
            if let other = read(), other.stage != .ended, now - other.updatedAt >= 0, now - other.updatedAt < 22 {
                throw MobileLiveObservationError(message: "Another iOS screen share is already prepared or active.")
            }
            try write(Status(id: launch.id, stage: .armed, updatedAt: now, launch: launch))
        }
    }

    func take(now: TimeInterval) throws -> SystemScreenBroadcastLaunch? {
        try locked {
            guard let current = read(), current.stage == .armed, let launch = current.launch else { return nil }
            let valid = current.id == launch.id && current.updatedAt <= now && launch.isValid(at: now)
            // Atomic replacement under the interprocess lock consumes the only copy.
            try write(Status(id: current.id, stage: valid ? .starting : .ended, updatedAt: now, launch: nil))
            return valid ? launch : nil
        }
    }

    func status(_ id: UUID) -> Status? { try? locked { read().flatMap { $0.id == id ? $0 : nil } } }

    func mark(_ id: UUID, stage: Stage, at uptime: TimeInterval) {
        try? locked {
            guard let current = read(), current.id == id,
                  current.stage == .starting || current.stage == .live,
                  stage == .live || stage == .ended else { return }
            try write(Status(id: id, stage: stage, updatedAt: uptime, launch: nil))
        }
    }

    func revoke(_ id: UUID? = nil) {
        try? locked {
            if id == nil || read()?.id == id { try FileManager.default.removeItem(at: control) }
        }
    }

    private func read() -> Status? {
        guard let data = try? Data(contentsOf: control), data.count <= 4096 else { return nil }
        return try? JSONDecoder().decode(Status.self, from: data)
    }

    private func write(_ status: Status) throws {
        try JSONEncoder().encode(status).write(to: control, options: [.atomic, .completeFileProtection])
    }

    private func locked<T>(_ operation: () throws -> T) throws -> T {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let fd = Darwin.open(directory.appendingPathComponent("ownership.lock").path,
                             O_CREAT | O_RDWR | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard fd >= 0 else { throw CocoaError(.fileWriteNoPermission) }
        defer { Darwin.close(fd) }
        guard flock(fd, LOCK_EX) == 0 else { throw CocoaError(.fileWriteNoPermission) }
        defer { flock(fd, LOCK_UN) }
        return try operation()
    }
}

final class SystemScreenBroadcastTransport: @unchecked Sendable {
    enum Operation { case claim, frame(Data), stop }

    struct Claim: Decodable {
        let schemaVersion: Int
        let brainId: String
        let sessionId: String
        let broadcastToken: String
        let broadcastTtlSeconds: Int
    }

    struct FrameReceipt: Decodable { let schemaVersion: Int; let accepted: Bool }

    private let route: URL
    private let lease: MobileLiveLease
    private let session: URLSession

    init(address: String, lease: MobileLiveLease) throws {
        guard MobileLiveLease.isRouteID(lease.brainId), lease.matches(brainID: lease.brainId, source: .deviceScreen) else {
            throw MobileLiveObservationError(message: "Studio did not authorize the exact screen share.")
        }
        let identity = try CompanionEndpointIdentity(address)
        route = ["v1", "brains", lease.brainId, "live-observation", "broadcast", lease.sessionId]
            .reduce(identity.endpoint) { $0.appendingPathComponent($1) }
        self.lease = lease
        let configuration = URLSessionConfiguration.ephemeral
        configuration.urlCache = nil
        configuration.httpShouldSetCookies = false
        configuration.urlCredentialStorage = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.timeoutIntervalForRequest = 8
        configuration.timeoutIntervalForResource = 10
        session = URLSession(configuration: configuration,
            delegate: CertificatePinningDelegate(fingerprint: identity.certificateSha256), delegateQueue: nil)
    }

    func request(_ operation: Operation, credential: String) -> URLRequest {
        var request: URLRequest
        switch operation {
        case .claim:
            request = URLRequest(url: route.appendingPathComponent("claim"))
            request.httpMethod = "POST"
        case .frame(let png):
            request = URLRequest(url: route.appendingPathComponent("frames"))
            request.httpMethod = "POST"
            request.setValue("image/png", forHTTPHeaderField: "Content-Type")
            request.setValue(String(png.count), forHTTPHeaderField: "Content-Length")
            request.httpBody = png
        case .stop:
            request = URLRequest(url: route)
            request.httpMethod = "DELETE"
        }
        request.timeoutInterval = 8
        request.setValue("OmniScreenBroadcast \(credential)", forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        return request
    }

    func submit(_ operation: Operation, credential: String,
                completion: @escaping @Sendable (Data?) -> Void) -> URLSessionDataTask {
        let task = session.dataTask(with: request(operation, credential: credential)) { data, response, error in
            guard error == nil, let status = (response as? HTTPURLResponse)?.statusCode,
                  (200...299).contains(status), let data, data.count <= 4096 else { completion(nil); return }
            completion(data)
        }
        task.resume()
        return task
    }

    func validateClaim(_ data: Data?) -> Claim? {
        guard let data, let claim = try? JSONDecoder().decode(Claim.self, from: data),
              claim.schemaVersion == 1, claim.brainId == lease.brainId, claim.sessionId == lease.sessionId,
              MobileLiveLease.isBroadcastCredential(claim.broadcastToken),
              claim.broadcastToken != lease.broadcastLaunchToken,
              (1...900).contains(claim.broadcastTtlSeconds) else { return nil }
        return claim
    }

    func finishRequests() { session.finishTasksAndInvalidate() }
}
