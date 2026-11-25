import Foundation
import CryptoKit
import Security

final class GatewayClient: CompanionGateway, @unchecked Sendable {
    let endpoint: URL
    private let pairingEndpoint: URL
    private let token: String?
    private let session: URLSession
    private let pinningDelegate: CertificatePinningDelegate?
    private let certificateSha256: String?

    init(endpoint: String, token: String? = nil) throws {
        let identity = try Self.endpointIdentity(endpoint)
        self.endpoint = identity.endpoint
        self.pairingEndpoint = identity.pairingEndpoint
        self.token = token
        self.certificateSha256 = identity.certificateSha256
        let delegate = CertificatePinningDelegate(fingerprint: identity.certificateSha256)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        self.pinningDelegate = delegate
        self.session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
    }

    static func normalizedEndpoint(_ value: String) throws -> URL {
        try endpointIdentity(value).pairingEndpoint
    }

    private struct EndpointIdentity {
        let endpoint: URL
        let pairingEndpoint: URL
        let certificateSha256: String?
    }

    private static func endpointIdentity(_ value: String) throws -> EndpointIdentity {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var parts = URLComponents(string: trimmed),
              let scheme = parts.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              parts.user == nil,
              parts.password == nil,
              let host = parts.host,
              !host.isEmpty,
              parts.query == nil,
              parts.path.isEmpty || parts.path == "/" else {
            throw GatewayError(status: nil, message: "Enter only the full companion address shown by Studio.")
        }
        let fingerprint: String? = {
            guard let fragment = parts.fragment,
                  let match = fragment.range(of: #"^sha256=[a-fA-F0-9]{64}$"#, options: .regularExpression) else {
                return nil
            }
            return String(fragment[match]).dropFirst("sha256=".count).lowercased()
        }()
        if scheme == "http" && (parts.fragment != nil || !isLoopback(host)) {
            throw GatewayError(status: nil, message: "HTTP companion access is limited to loopback. Use Studio's pinned HTTPS address for LAN.")
        }
        if scheme == "https" && fingerprint == nil {
            throw GatewayError(status: nil, message: "The HTTPS companion address must include Studio's SHA-256 certificate pin.")
        }
        parts.path = ""
        parts.fragment = nil
        guard let endpoint = parts.url else {
            throw GatewayError(status: nil, message: "The companion address is invalid.")
        }
        var pairingParts = parts
        pairingParts.path = fingerprint == nil ? "" : "/"
        pairingParts.fragment = fingerprint.map { "sha256=\($0)" }
        guard let pairingEndpoint = pairingParts.url else {
            throw GatewayError(status: nil, message: "The companion pairing identity is invalid.")
        }
        return EndpointIdentity(
            endpoint: endpoint,
            pairingEndpoint: pairingEndpoint,
            certificateSha256: fingerprint
        )
    }

    private static func isLoopback(_ host: String) -> Bool {
        let value = host.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        if value == "localhost" || value == "::1" { return true }
        let parts = value.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4, parts.allSatisfy({ !$0.isEmpty && $0.allSatisfy { "0"..."9" ~= $0 } }) else { return false }
        let octets = parts.compactMap { Int($0) }
        guard octets.count == 4, octets.allSatisfy({ 0...255 ~= $0 }) else { return false }
        return octets[0] == 127
    }

    func pair(code: String, deviceName: String) async throws -> PairedSession {
        guard code.range(of: #"^\d{6}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "Enter the six-digit pairing code.")
        }
        let value = try await requestJSON(
            path: "/v1/pair",
            method: "POST",
            body: ["code": code, "deviceName": deviceName],
            authorized: false
        )
        let (token, deviceID) = try Self.validatedPairingFields(value)
        let responseFingerprint = (value["certificateSha256"] as? String)?.lowercased()
        if let certificateSha256, responseFingerprint != certificateSha256 {
            throw GatewayError(status: 495, message: "Studio's pairing identity did not match the pinned TLS certificate.")
        }
        return PairedSession(
            endpoint: pairingEndpoint,
            token: token,
            deviceID: deviceID,
            certificateSha256: responseFingerprint
        )
    }

    func listBrains() async throws -> [BrainSummary] {
        let value = try await requestJSON(path: "/v1/brains", method: "GET", authorized: true)
        guard let raw = value["brains"] else { return [] }
        let data = try JSONSerialization.data(withJSONObject: raw)
        return try JSONDecoder().decode([BrainSummary].self, from: data)
    }

    func listMessages(brainID: String) async throws -> [GatewayMessage] {
        try await listMessagePage(brainID: brainID, beforeSequence: nil).messages
    }

    func listMessagePage(brainID: String, beforeSequence: Int? = nil) async throws -> MessagePage {
        if let beforeSequence, !(1...9_007_199_254_740_991).contains(beforeSequence) {
            throw GatewayError(status: nil, message: "The history cursor is invalid.")
        }
        let query = beforeSequence.map { "?beforeSequence=\($0)&limit=200" } ?? ""
        let value = try await requestJSON(
            path: "/v1/brains/\(Self.path(brainID))/messages\(query)",
            method: "GET",
            authorized: true
        )
        return try Self.validatedMessagePage(value, beforeSequence: beforeSequence)
    }

    static func validatedMessagePage(_ value: [String: Any], beforeSequence: Int?) throws -> MessagePage {
        guard let raw = value["messages"] else {
            throw GatewayError(status: nil, message: "Studio returned an incomplete history page.")
        }
        let data = try JSONSerialization.data(withJSONObject: raw)
        let messages = try JSONDecoder().decode([GatewayMessage].self, from: data)
        let hasOlder = value["hasOlder"] as? Bool ?? false
        let cursor = Self.safeInteger(value["nextBeforeSequence"])
        if hasOlder && (cursor == nil || cursor! < 1 || (beforeSequence != nil && cursor! >= beforeSequence!)) {
            throw GatewayError(status: nil, message: "Studio returned a non-advancing history cursor.")
        }
        return MessagePage(messages: messages, hasOlder: hasOlder, nextBeforeSequence: hasOlder ? cursor : nil)
    }

    func streamChat(
        brainID: String,
        input: String,
        turnID: String,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void
    ) async throws {
        var request = try makeRequest(
            path: "/v1/brains/\(Self.path(brainID))/chat",
            method: "POST",
            authorized: true
        )
        request.setValue("application/json; charset=utf-8", forHTTPHeaderField: "content-type")
        request.setValue("application/x-ndjson", forHTTPHeaderField: "accept")
        request.httpBody = try JSONSerialization.data(withJSONObject: ["input": input, "turnId": turnID])
        let (bytes, response) = try await session.bytes(for: request)
        try Self.ensureSuccess(response: response, data: nil)
        var receivedTerminal = false
        var lastSequence: Int?
        for try await line in bytes.lines {
            try Task.checkCancellation()
            guard !line.isEmpty, let data = line.data(using: .utf8) else { continue }
            guard let frame = try Self.correlatedChatFrame(data, brainID: brainID,
                turnID: turnID, lastSequence: &lastSequence) else { continue }
            await onFrame(frame)
            if frame.isTerminal { receivedTerminal = true }
        }
        try Self.requireTerminalFrame(receivedTerminal)
    }

    func cancel(brainID: String, turnID: String) async throws -> Int {
        let value = try await requestJSON(
            path: "/v1/brains/\(Self.path(brainID))/chat/\(Self.path(turnID))/cancel",
            method: "POST",
            body: [:],
            authorized: true
        )
        return value["cancelled"] as? Int ?? 0
    }

    func uploadExperience(
        brainID: String,
        fileURL: URL,
        fileName: String,
        mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) async throws -> UploadReceipt {
        var request = try makeRequest(
            path: "/v1/brains/\(Self.path(brainID))/experience",
            method: "POST",
            authorized: true
        )
        request.setValue(Self.experienceMimeType(fileName: fileName, suggested: mimeType), forHTTPHeaderField: "content-type")
        request.setValue(Self.encodedFileName(fileName), forHTTPHeaderField: "x-omni-filename")
        request.setValue("application/json", forHTTPHeaderField: "accept")
        let bridge = UploadBridge(
            certificateSha256: certificateSha256,
            onProgress: onProgress
        )
        let (data, response) = try await bridge.upload(request: request, fileURL: fileURL)
        try Self.ensureSuccess(response: response, data: data)
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw GatewayError(status: nil, message: "Studio returned an invalid learning receipt.")
        }
        return try Self.validatedUploadReceipt(value)
    }

    private func requestJSON(
        path: String,
        method: String,
        body: [String: Any]? = nil,
        authorized: Bool
    ) async throws -> [String: Any] {
        var request = try makeRequest(path: path, method: method, authorized: authorized)
        request.setValue("application/json", forHTTPHeaderField: "accept")
        if let body {
            request.setValue("application/json; charset=utf-8", forHTTPHeaderField: "content-type")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, response) = try await session.data(for: request)
        try Self.ensureSuccess(response: response, data: data)
        if data.isEmpty { return [:] }
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw GatewayError(status: nil, message: "Studio returned an invalid response.")
        }
        return value
    }

    private func makeRequest(path: String, method: String, authorized: Bool) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: endpoint)?.absoluteURL else {
            throw GatewayError(status: nil, message: "The companion request address is invalid.")
        }
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 300)
        request.httpMethod = method
        let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "development"
        request.setValue("OmniAGI-iOS/\(version) protocol/2", forHTTPHeaderField: "user-agent")
        if authorized {
            guard let token, !token.isEmpty else {
                throw GatewayError(status: nil, message: "This device is not paired.")
            }
            request.setValue("Bearer \(token)", forHTTPHeaderField: "authorization")
        }
        return request
    }

    static func parseChatFrame(_ data: Data) -> ChatFrame? {
        guard let value = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = value["type"] as? String else { return nil }
        if type == "result" {
            let message = value["brainMessage"] as? [String: Any]
            guard let content = message?["content"] as? String else { return nil }
            return .result(content)
        }
        if type == "error" {
            return .failure(value["error"] as? String ?? "The neural turn failed.", value["cancelled"] as? Bool ?? false)
        }
        guard type == "stream", let event = value["event"] as? [String: Any],
              let eventType = event["type"] as? String else { return nil }
        switch eventType {
        case "chat-token": return .token(event["delta"] as? String ?? "")
        case "chat-state": return .state(event["state"] as? String ?? "working", event["error"] as? String)
        case "chat-action":
            let actionEvent = event["actionEvent"] as? [String: Any]
            let action = actionEvent?["action"] as? [String: Any]
            if actionEvent?["state"] as? String == "approval-required" {
                return .activity("Approval needed in Studio")
            }
            let execution = actionEvent?["execution"] as? [String: Any]
            let output = execution?["output"] as? [String: Any]
            if output?["format"] as? String == "omni-user-question", output?["status"] as? String == "pending" {
                return .activity("Answer needed in Studio")
            }
            return .action(action?["kind"] as? String ?? "action")
        case "chat-reply-committed":
            guard let message = event["brainMessage"] as? [String: Any],
                  let content = message["content"] as? String else { return nil }
            return .replyCommitted(content)
        case "chat-phase":
            guard let phase = event["phase"] as? String,
                  ["reply-complete-learning", "action-result-learning"].contains(phase) else { return nil }
            return .phase(phase)
        case "chat-cognition":
            guard let progress = event["progress"] as? [String: Any], progress["active"] as? Bool != false,
                  let phase = progress["phase"] as? String, ["ponder", "best-work"].contains(phase) else { return nil }
            return .activity(phase == "ponder" ? "Pondering…" : "Comparing approaches…")
        case "modality-preview":
            let preview = event["preview"] as? [String: Any]
            let progress = (preview?["progress"] as? NSNumber)?.doubleValue
            return .preview(preview?["statusLabel"] as? String ?? "Imagination forming",
                progress.flatMap { $0.isFinite ? min(1, max(0, $0)) : nil })
        default: return nil
        }
    }

    static func correlatedChatFrame(_ data: Data, brainID: String, turnID: String,
        lastSequence: inout Int?) throws -> ChatFrame? {
        guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = value["type"] as? String else {
            throw GatewayError(status: nil, message: "Studio returned an invalid chat frame.")
        }
        if type == "stream" {
            guard let event = value["event"] as? [String: Any], event["brainId"] as? String == brainID,
                  event["turnId"] as? String == turnID, let sequence = safeInteger(event["sequence"]), sequence >= 0,
                  lastSequence == nil || sequence > lastSequence! else {
                throw GatewayError(status: nil, message: "Studio returned a chat frame for another turn or out of order.")
            }
            lastSequence = sequence
        } else if type == "result" || type == "error" {
            guard value["turnId"] as? String == turnID else {
                throw GatewayError(status: nil, message: "Studio returned a completion for another turn.")
            }
            guard let frame = parseChatFrame(data) else {
                throw GatewayError(status: nil, message: "Studio returned an incomplete turn result.")
            }
            return frame
        }
        // New, correctly scoped event kinds remain forward compatible.
        return parseChatFrame(data)
    }

    static func validateProtocolVersion(_ value: Any?) throws {
        guard Self.safeInteger(value) == 2 else {
            throw GatewayError(status: nil, message: "Studio and this companion need matching protocol 2 versions. Update the older app before pairing.")
        }
    }

    static func validatedPairingFields(_ value: [String: Any]) throws -> (String, String) {
        try validateProtocolVersion(value["protocolVersion"])
        guard Self.safeInteger(value["schemaVersion"]) == 1,
              let token = value["token"] as? String,
              token.range(of: #"^[A-Za-z0-9_-]{40,100}$"#, options: .regularExpression) != nil,
              let device = value["device"] as? [String: Any], let id = device["id"] as? String,
              id.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"#, options: .regularExpression) != nil else {
            throw GatewayError(status: nil, message: "Studio returned an unsupported schema or invalid pairing credential. Update Studio and pair again.")
        }
        return (token, id)
    }

    private static func safeInteger(_ value: Any?) -> Int? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
              number.doubleValue.isFinite, abs(number.doubleValue) <= 9_007_199_254_740_991,
              number.doubleValue.rounded() == number.doubleValue else { return nil }
        return number.intValue
    }

    static func requireTerminalFrame(_ received: Bool) throws {
        guard received else {
            throw GatewayError(status: nil, message: "The connection ended before Studio confirmed the turn. The visible reply is kept; reconnect to check its saved state.")
        }
    }

    static func experienceMimeType(fileName: String, suggested: String) -> String {
        let suffix = (fileName as NSString).pathExtension.lowercased()
        if suffix == "skill" || suffix == "zip" { return "application/zip" }
        return suggested.isEmpty ? "application/octet-stream" : suggested
    }

    static func validatedUploadReceipt(_ value: [String: Any]) throws -> UploadReceipt {
        guard safeInteger(value["schemaVersion"]) == 1,
              let name = value["fileName"] as? String, !name.isEmpty,
              let bytes = safeInteger(value["bytes"]), bytes > 0,
              let results = value["results"] as? [[String: Any]] else {
            throw GatewayError(status: nil, message: "Studio returned an incomplete learning receipt. Check the source in Studio before retrying.")
        }
        var warnings = results.flatMap { $0["warnings"] as? [String] ?? [] }
        for result in results {
            if let coverage = result["coverage"] as? [String: Any],
               coverage["complete"] as? Bool == false ||
                (safeInteger(coverage["rejectedRecords"]) ?? 0) > 0 ||
                (safeInteger(coverage["rejectedFiles"]) ?? 0) > 0 ||
                (safeInteger(coverage["errorCount"]) ?? 0) > 0 {
                warnings.append("Learning coverage needs review in Studio.")
            }
        }
        if results.isEmpty { warnings.append("No learning source was returned; review this upload in Studio.") }
        return UploadReceipt(fileName: name, bytes: Int64(bytes), sourceCount: results.count, warnings: warnings)
    }

    static func encodedFileName(_ name: String) -> String {
        name.addingPercentEncoding(withAllowedCharacters: .alphanumerics.union(CharacterSet(charactersIn: "-._~"))) ?? "experience.bin"
    }

    private static func ensureSuccess(response: URLResponse, data: Data?) throws {
        guard let http = response as? HTTPURLResponse else {
            throw GatewayError(status: nil, message: "Studio returned a non-HTTP response.")
        }
        guard 200...299 ~= http.statusCode else {
            let value = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            let message = value?["error"] as? String ?? "Gateway request failed (\(http.statusCode))."
            throw GatewayError(status: http.statusCode, message: message)
        }
    }

    private static func path(_ value: String) -> String {
        value.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed.subtracting(CharacterSet(charactersIn: "/"))) ?? value
    }
}

private func certificateSha256(_ trust: SecTrust) -> String? {
    guard let chain = SecTrustCopyCertificateChain(trust) as? [SecCertificate],
          let certificate = chain.first else { return nil }
    let digest = SHA256.hash(data: SecCertificateCopyData(certificate) as Data)
    return digest.map { String(format: "%02x", $0) }.joined()
}

private func answerPinnedChallenge(
    _ challenge: URLAuthenticationChallenge,
    fingerprint: String?,
    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
) {
    guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
          let fingerprint,
          let trust = challenge.protectionSpace.serverTrust else {
        completionHandler(.performDefaultHandling, nil)
        return
    }
    guard certificateSha256(trust) == fingerprint else {
        completionHandler(.cancelAuthenticationChallenge, nil)
        return
    }
    completionHandler(.useCredential, URLCredential(trust: trust))
}

private final class CertificatePinningDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let fingerprint: String?

    init(fingerprint: String?) {
        self.fingerprint = fingerprint
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        answerPinnedChallenge(
            challenge,
            fingerprint: fingerprint,
            completionHandler: completionHandler
        )
    }
}

private final class UploadBridge: NSObject, URLSessionTaskDelegate, URLSessionDataDelegate, @unchecked Sendable {
    private let certificateSha256: String?
    private let onProgress: @Sendable (Int64, Int64) -> Void
    private var data = Data()
    private var response: URLResponse?
    private var completion: CheckedContinuation<(Data, URLResponse), Error>?
    private var session: URLSession?
    private let lifecycleLock = NSLock()
    private var uploadTask: URLSessionUploadTask?
    private var cancelled = false

    init(
        certificateSha256: String?,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void
    ) {
        self.certificateSha256 = certificateSha256
        self.onProgress = onProgress
    }

    func urlSession(
        _ session: URLSession,
        didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
    ) {
        answerPinnedChallenge(
            challenge,
            fingerprint: certificateSha256,
            completionHandler: completionHandler
        )
    }

    func upload(request: URLRequest, fileURL: URL) async throws -> (Data, URLResponse) {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await withCheckedThrowingContinuation { continuation in
                let configuration = URLSessionConfiguration.ephemeral
                configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
                let session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
                let task = session.uploadTask(with: request, fromFile: fileURL)
                lifecycleLock.lock()
                completion = continuation
                self.session = session
                uploadTask = task
                let shouldCancel = cancelled
                lifecycleLock.unlock()
                if shouldCancel { task.cancel() }
                task.resume()
            }
        } onCancel: {
            self.lifecycleLock.lock()
            self.cancelled = true
            let task = self.uploadTask
            self.lifecycleLock.unlock()
            task?.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        self.response = response
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        self.data.append(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didSendBodyData bytesSent: Int64, totalBytesSent: Int64, totalBytesExpectedToSend: Int64) {
        onProgress(totalBytesSent, max(totalBytesExpectedToSend, 0))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lifecycleLock.lock()
        let completion = self.completion
        self.completion = nil
        uploadTask = nil
        self.session = nil
        lifecycleLock.unlock()
        defer { session.finishTasksAndInvalidate() }
        if let error {
            completion?.resume(throwing: error)
        } else if let response {
            completion?.resume(returning: (data, response))
        } else {
            completion?.resume(throwing: GatewayError(status: nil, message: "The learning upload ended without a response."))
        }
    }
}
