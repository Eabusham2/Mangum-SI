import Foundation

struct PairedSession: Sendable {
    let endpoint: URL
    let token: String
    let deviceID: String
    let certificateSha256: String?
}

struct BrainSummary: Codable, Hashable, Identifiable, Sendable {
    let id: String
    let name: String
    let readiness: String
}

struct GatewayMessage: Codable, Hashable, Identifiable, Sendable {
    let id: String
    let role: String
    let content: String
    let createdAt: String
}

struct DisplayMessage: Identifiable, Equatable, Sendable {
    let id: String
    let role: String
    var content: String
    var pending: Bool
}

struct MessagePage: Sendable {
    let messages: [GatewayMessage]
    let hasOlder: Bool
    let nextBeforeSequence: Int?
}

struct QueuedMessage: Identifiable, Equatable, Sendable {
    let id = UUID()
    let input: String
}

enum ChatFrame: Equatable, Sendable {
    case token(String)
    case state(String, String?)
    case action(String)
    case preview(String, Double?)
    case replyCommitted(String)
    case phase(String)
    case activity(String)
    case result(String)
    case failure(String, Bool)

    var isTerminal: Bool {
        switch self {
        case .result, .failure: return true
        default: return false
        }
    }
}

struct UploadReceipt: Sendable {
    let fileName: String
    let bytes: Int64
    let sourceCount: Int
    var warnings: [String] = []
}

struct GatewayError: LocalizedError, Sendable {
    let status: Int?
    let message: String

    var errorDescription: String? { message }
}

/// The same protocol-2 routes used by the native client; injectable for inert tests.
protocol CompanionGateway: Sendable {
    func listBrains() async throws -> [BrainSummary]
    func listMessagePage(brainID: String, beforeSequence: Int?) async throws -> MessagePage
    func streamChat(brainID: String, input: String, turnID: String,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws
    func cancel(brainID: String, turnID: String) async throws -> Int
    func uploadExperience(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> UploadReceipt
}
