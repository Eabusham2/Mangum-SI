import CryptoKit
import Foundation
import Security

/// One address policy for the companion and its isolated broadcast process.
struct CompanionEndpointIdentity {
    let endpoint: URL
    let pairingEndpoint: URL
    let certificateSha256: String?

    private struct Invalid: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    init(_ value: String) throws {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var parts = URLComponents(string: trimmed),
              let scheme = parts.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              parts.user == nil, parts.password == nil,
              let host = parts.host, !host.isEmpty,
              parts.query == nil, parts.path.isEmpty || parts.path == "/" else {
            throw Invalid(message: "Enter only the full companion address shown by Studio.")
        }
        let fingerprint: String? = {
            guard let fragment = parts.fragment,
                  let match = fragment.range(of: #"\Asha256=[a-fA-F0-9]{64}\z"#, options: .regularExpression) else { return nil }
            return String(fragment[match]).dropFirst("sha256=".count).lowercased()
        }()
        if scheme == "http" && (parts.fragment != nil || !Self.isLoopback(host)) {
            throw Invalid(message: "HTTP companion access is limited to loopback. Use Studio's pinned HTTPS address for LAN.")
        }
        if scheme == "https" && fingerprint == nil {
            throw Invalid(message: "The HTTPS companion address must include Studio's SHA-256 certificate pin.")
        }
        parts.path = ""
        parts.fragment = nil
        guard let endpoint = parts.url else { throw Invalid(message: "The companion address is invalid.") }
        parts.path = fingerprint == nil ? "" : "/"
        parts.fragment = fingerprint.map { "sha256=\($0)" }
        guard let pairingEndpoint = parts.url else { throw Invalid(message: "The companion pairing identity is invalid.") }
        self.endpoint = endpoint
        self.pairingEndpoint = pairingEndpoint
        self.certificateSha256 = fingerprint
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
}

private func certificateSha256(_ trust: SecTrust) -> String? {
    guard let chain = SecTrustCopyCertificateChain(trust) as? [SecCertificate],
          let certificate = chain.first else { return nil }
    let digest = SHA256.hash(data: SecCertificateCopyData(certificate) as Data)
    return digest.map { String(format: "%02x", $0) }.joined()
}

func answerPinnedChallenge(_ challenge: URLAuthenticationChallenge, fingerprint: String?,
    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
    guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
          let fingerprint, let trust = challenge.protectionSpace.serverTrust else {
        completionHandler(.performDefaultHandling, nil)
        return
    }
    guard certificateSha256(trust) == fingerprint else {
        completionHandler(.cancelAuthenticationChallenge, nil)
        return
    }
    completionHandler(.useCredential, URLCredential(trust: trust))
}

final class CertificatePinningDelegate: NSObject, URLSessionTaskDelegate, @unchecked Sendable {
    private let fingerprint: String?

    init(fingerprint: String?) { self.fingerprint = fingerprint }

    func urlSession(_ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }

    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
        completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        answerPinnedChallenge(challenge, fingerprint: fingerprint, completionHandler: completionHandler)
    }
}
