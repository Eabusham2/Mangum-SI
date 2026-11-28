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
    var architectureLabel: String? = nil
    var architectureChoice: String? = nil

    var displayName: String {
        [name, architectureLabel].compactMap { $0 }.joined(separator: " · ")
    }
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

struct MobileTaskFile: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let displayName: String
    let bytes: Int
    let sha256: String
}

enum CapturedTaskMediaKind: Sendable {
    case photo, microphone

    var pathExtension: String { self == .photo ? "jpg" : "m4a" }
    var mimeType: String { self == .photo ? "image/jpeg" : "audio/mp4" }
    var displayName: String { self == .photo ? "Camera photo.jpg" : "Microphone clip.m4a" }
}

struct CompanionCaptureTarget: Equatable {
    let brainID: String
    let sessionRevision: UUID
}

struct MobileBuildMaterial: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let name: String
    let bytes: Int
}

struct SavedTurnResume: Codable, Sendable {
    let turnId: String
    let checkpointId: String
    var executionId: String? = nil
}

struct BestWorkBranch: Equatable, Sendable, Identifiable {
    let index: Int
    let state: String
    let text: String?
    var id: Int { index }
}

struct BestWorkProgress: Equatable, Sendable {
    let episodeId: String
    let active: Bool
    let completed: Int
    let total: Int
    let branches: [BestWorkBranch]?
}

struct MobileResourceSettings: Codable, Sendable {
    let schemaVersion: Int
    let configSha256: String
    let mode: String
    let percent: Int
    let contextTokens: Int
    let minimumContextTokens: Int
}

struct MobileBrainSettings: Decodable, Equatable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let configSha256: String
    let onlineLearning: Bool
    let activeMode: Bool
    let bestWorkEnabled: Bool
    let bestWorkExplorationBranches: Int
    let autoLoad: Bool
    let autoLoadRevision: Int
}

enum MobileBrainToggle: String, CaseIterable, Sendable {
    case onlineLearning, activeMode, bestWorkEnabled, autoLoad

    var label: String {
        switch self {
        case .onlineLearning: "Background learning"
        case .activeMode: "Active mode"
        case .bestWorkEnabled: "Best Work"
        case .autoLoad: "Auto-load"
        }
    }

    func read(_ settings: MobileBrainSettings) -> Bool {
        switch self {
        case .onlineLearning: settings.onlineLearning
        case .activeMode: settings.activeMode
        case .bestWorkEnabled: settings.bestWorkEnabled
        case .autoLoad: settings.autoLoad
        }
    }
}

enum MobileBrainSettingChange: Sendable {
    case toggle(MobileBrainToggle, Bool)
    case candidates(Int)

    var reviewLabel: String {
        switch self {
        case .toggle(let option, let enabled): "\(enabled ? "Enable" : "Disable") \(option.label)"
        case .candidates(let count): "Set extra Best Work candidates to \(count)"
        }
    }
}

struct MobileGeneratedArtifact: Decodable, Identifiable, Sendable {
    let id: String
    let modality: String
    let mimeType: String
    let bytes: Int64
    let createdAt: String
    let available: Bool
    let playbackId: String?

    static let maxBytes: Int64 = 1_073_741_824
    static let suffixes = ["image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif",
        "audio/wav": "wav", "audio/wave": "wav", "audio/x-wav": "wav", "audio/mpeg": "mp3", "audio/mp4": "m4a",
        "audio/ogg": "ogg", "audio/opus": "opus", "audio/flac": "flac", "audio/webm": "webm", "audio/aac": "aac",
        "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov", "video/x-matroska": "mkv"]

    var canDownload: Bool {
        available && playbackId != nil && (1...Self.maxBytes).contains(bytes) &&
            mimeType.hasPrefix(modality + "/") && Self.suffixes[mimeType] != nil
    }

    static func matchesType(_ header: Data, mimeType: String) -> Bool {
        let bytes = [UInt8](header.prefix(256))
        func text(_ expected: String, at offset: Int = 0) -> Bool {
            bytes.dropFirst(offset).starts(with: expected.utf8)
        }
        let ebml = bytes.starts(with: [0x1A, 0x45, 0xDF, 0xA3])
        switch mimeType {
        case "image/png": return bytes.starts(with: [137, 80, 78, 71, 13, 10, 26, 10])
        case "image/jpeg": return bytes.starts(with: [0xff, 0xd8, 0xff])
        case "image/gif": return text("GIF87a") || text("GIF89a")
        case "image/webp": return text("RIFF") && text("WEBP", at: 8)
        case "audio/wav", "audio/wave", "audio/x-wav": return (text("RIFF") || text("RF64")) && text("WAVE", at: 8)
        case "audio/ogg", "audio/opus": return text("OggS")
        case "audio/flac": return text("fLaC")
        case "audio/mpeg": return text("ID3") || bytes.count >= 2 && bytes[0] == 0xff && bytes[1] & 0xe0 == 0xe0 && bytes[1] & 0x06 != 0
        case "audio/aac": return bytes.count >= 2 && bytes[0] == 0xff && bytes[1] & 0xf6 == 0xf0
        case "audio/mp4", "video/mp4", "video/quicktime": return text("ftyp", at: 4)
        case "audio/webm", "video/webm": return ebml && header.range(of: Data("webm".utf8)) != nil
        case "video/x-matroska": return ebml && header.range(of: Data("matroska".utf8)) != nil
        default: return false
        }
    }
}

struct MobileGeneratedMediaPage: Decodable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let artifacts: [MobileGeneratedArtifact]
    let nextCursor: String?
}

final class MobileGeneratedMediaFile: Sendable {
    let brainID: String
    let artifact: MobileGeneratedArtifact
    let fileURL: URL
    private let directory: URL

    init(download: URL, brainID: String, artifact: MobileGeneratedArtifact) throws {
        guard let suffix = MobileGeneratedArtifact.suffixes[artifact.mimeType] else {
            throw GatewayError(status: nil, message: "Studio returned an unsupported file type.")
        }
        let files = FileManager.default
        let area = files.temporaryDirectory.appendingPathComponent("omni-gallery-\(UUID().uuidString)", isDirectory: true)
        let target = area.appendingPathComponent("Generated-\(artifact.modality).\(suffix)")
        try files.createDirectory(at: area, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do { try files.moveItem(at: download, to: target) }
        catch { try? files.removeItem(at: area); throw error }
        self.brainID = brainID
        self.artifact = artifact
        fileURL = target
        directory = area
    }

    deinit { try? FileManager.default.removeItem(at: directory) }
}

struct MobileAcceleratorSettings: Decodable, Sendable {
    let schemaVersion: Int
    let configSha256: String
    let allowAutomaticIncrease: Bool?
    let devices: [MobileAcceleratorDevice]
}

struct MobileAcceleratorDevice: Decodable, Identifiable, Sendable {
    let id: String
    let label: String
    let kind: String
    let backend: String
    let totalBytes: Int64?
    let availableBytes: Int64?
    let unifiedMemory: Bool?
    let unavailableReason: String?
    let allocation: MobileAcceleratorAllocation
}

struct MobileAcceleratorAllocation: Codable, Equatable, Sendable {
    let deviceId: String
    var enabled: Bool
    var mode: String
    var percent: Double
    var autoIncrease: Bool
}

struct MobileMergeResult: Codable, Sendable {
    let schemaVersion: Int
    let operationId: String
    let brainId: String
    let state: String
    let error: String?
}

struct MobileMergeOperation: Codable, Identifiable, Sendable {
    let operationId: String
    let state: String
    let name: String
    let filesCopied: Int
    let filesDiscovered: Int
    let error: String?
    var id: String { operationId }
    var running: Bool { ["preparing", "copying", "assembling", "verifying"].contains(state) }
}

enum MobileEvolutionMode: String, CaseIterable, Identifiable, Sendable {
    case nap, train, replay
    var id: String { rawValue }
    var label: String {
        switch self { case .nap: "Nap"; case .train: "Train from text"; case .replay: "Learn from retained replay" }
    }
}

enum MobileEvolutionAction: String, Codable, Sendable {
    case stop, install, rollback
    var label: String {
        switch self { case .stop: "Stop run"; case .install: "Review & install"; case .rollback: "Roll back exact installation" }
    }
}

struct MobileEvolutionRun: Decodable, Identifiable, Sendable {
    let runId: String
    let candidateId: String
    let activity: String
    let state: String
    let createdAt: String
    let updatedAt: String
    let evaluationPassed: Bool?
    let actions: [MobileEvolutionAction]
    let revision: String
    var id: String { candidateId }
    var title: String { activity == "nap" ? "Nap" : "Evolution" }
    var stateLabel: String { Self.label(for: state) }
    static func label(for state: String) -> String {
        switch state {
        case "awaiting-review": "Awaiting review"
        case "promoted": "Installed"
        case "rolled-back": "Rolled back"
        default: state.capitalized
        }
    }
}

enum MobileEvolutionIntent: Sendable {
    case start(MobileEvolutionMode, objective: String, text: String)
    case control(MobileEvolutionAction, MobileEvolutionRun)
}

struct MobileNativeFork: Decodable, Identifiable, Sendable {
    let id: String
    let name: String
    let state: String
}

struct MobileNativeJob: Decodable, Identifiable, Sendable {
    let id: String
    let childId: String
    let kind: String
    let state: String
    let updatedAt: String
    let canStop: Bool
    var label: String { kind == "merge" ? "Learned-state merge" : "Fork task" }
}

struct MobileExternalHelper: Decodable, Identifiable, Sendable {
    let id: String
    let channel: String
    let state: String
    let updatedAt: String
    let canStop: Bool
    var label: String { "\(channel.capitalized) helper \(id.hasPrefix("external-") ? id.dropFirst(9).prefix(8) : id.prefix(8))" }
}

struct MobileAgentStatus: Decodable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let canMessage: Bool
    let canReviewMerge: Bool?
    let native: [MobileNativeFork]
    let jobs: [MobileNativeJob]
    let helpers: [MobileExternalHelper]
    let forkReview: MobileNativeForkReview?
}

struct MobileNativeForkReview: Decodable, Sendable {
    let id: String
    let expiresAt: String
}
struct MobileNativeMergeReview: Decodable, Sendable {
    let id: String
    let parentId: String
    let childId: String
    let sourceName: String
    let targetName: String
    let expiresAt: String
    let newConcepts: Int
    let newIdeas: Int
    let newSynapses: Int
    let newEvidence: Int
    let newFiles: Int
    let fileBytes: Int
    let retainedContextAdded: Int
    let conflicts: Int
    let learnedMiniRoles: Int?
    let canApply: Bool
    let sourceRetained: Bool
    let weightsAveraged: Bool
    var scope: String {
        if let learnedMiniRoles { return "\(learnedMiniRoles) learned Mini roles." }
        return "\(newConcepts) concepts, \(newIdeas) ideas, \(newSynapses) synapses, \(newEvidence) evidence records, \(newFiles) files and \(retainedContextAdded) retained context tokens."
    }
}

enum MobileAgentIntent: Sendable {
    case createFork(reviewID: String, name: String)
    case message(childID: String, requestID: String, text: String)
    case stopMessage(jobID: String)
    case confirmMerge(reviewID: String, childID: String)
    case stopMerge(jobID: String)
    case stopHelper(helperID: String)
}

struct MobileRecoveryPoint: Codable, Identifiable, Equatable, Sendable {
    let id: String
    let label: String
    let createdAt: String
    let checksum: String
}

struct MobileRecoveryPoints: Codable, Sendable {
    let schemaVersion: Int
    let revision: Int
    let points: [MobileRecoveryPoint]
}

struct MobileBrainMapPage: Codable, Sendable {
    struct Record: Codable, Identifiable, Sendable {
        let id: String
        let kind: String
        let label: String
        let detail: String
    }
    let schemaVersion: Int
    let regionId: String
    let available: Bool
    let reason: String
    let records: [Record]
    let nextCursor: String?
}

struct MobileInstanceState: Codable, Sendable {
    struct Reconnect: Codable, Sendable { let label: String; let reason: String }
    let schemaVersion: Int
    let phase: String
    let revision: Int
    let learnedRuntimeResident: Bool
    let minimumContextTokens: Int?
    let canResume: Bool
    let status: String?
    let reconnect: [Reconnect]

    var operation: String? {
        if !learnedRuntimeResident && ["unloaded", "suspended", "error"].contains(phase) { return "load" }
        return learnedRuntimeResident && phase == "loaded" ? "unload" : nil
    }
}

struct MobileQuestion: Codable, Identifiable, Equatable, Sendable {
    struct Option: Codable, Identifiable, Equatable, Sendable {
        let id: String
        let label: String
        let description: String?
    }
    let id: String
    let requestSha256: String
    let prompt: String
    let detail: String?
    let mode: String
    let options: [Option]
    let minSelections: Int
    let maxSelections: Int
    let allowOther: Bool
}

struct MobileToolReview: Codable, Identifiable, Equatable, Sendable {
    let actionEventId: String
    let reviewId: String
    let toolId: String
    let action: String
    let argumentDetails: String
    let advisory: String?
    let expiresAt: String
    var id: String { reviewId }
}

struct MobileToolReviewReference: Codable, Sendable {
    let actionEventId: String
    let turnId: String
}

enum ChatFrame: Equatable, Sendable {
    case token(String)
    case inputAccepted
    case attachmentsBound([String])
    case resumedPrefix(String, reset: Bool)
    case state(String, String?)
    case action(String)
    case preview(String, Double?)
    case replyCommitted(String)
    case phase(String)
    case activity(String)
    case bestWork(BestWorkProgress)
    case toolReview(String, pending: Bool, label: String)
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

enum MobileAccessLevel: String, Decodable, CaseIterable, Sendable {
    case off, ask, auto, full
}

struct MobileAccessTool: Decodable, Identifiable, Sendable {
    let toolId: String
    let label: String
    let level: MobileAccessLevel
    var id: String { toolId }
}

struct MobileAccessPlugin: Decodable, Identifiable, Sendable {
    let pluginId: String
    let label: String
    let version: String
    let contentSha256: String
    let enabled: Bool
    let revision: Int
    var id: String { pluginId }
    var valid: Bool { revision > 0 && Self.validHash(contentSha256) &&
        pluginId.range(of: #"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"#, options: .regularExpression) != nil }
    static func validHash(_ value: String) -> Bool {
        value.count == 64 && value.allSatisfy { "0123456789abcdef".contains($0) }
    }
}

struct MobileAccessSnapshot: Decodable, Sendable {
    let schemaVersion: Int
    let brainId: String
    let policyRevision: Int
    let permissions: [MobileAccessTool]
    let plugins: [MobileAccessPlugin]
    static let invalid = GatewayError(status: nil, message: "Studio returned incompatible access settings.")
}

struct MobilePluginAccess: Decodable, Sendable {
    struct Version: Decodable, Identifiable, Sendable {
        let version: String
        let contentSha256: String
        var id: String { contentSha256 }
    }
    struct Capability: Decodable, Identifiable, Sendable {
        let toolId: String
        let actions: [String]
        let enabled: Bool
        var id: String { toolId }
    }
    let schemaVersion: Int
    let brainId: String
    let plugin: MobileAccessPlugin
    let policyRevision: Int
    let instanceRevision: Int?
    let instanceEnabled: Bool
    let canEnableGlobally: Bool
    let versions: [Version]
    let capabilities: [Capability]
    let tools: [MobileAccessTool]
}

enum MobileAccessChange: Sendable {
    case permission(toolID: String, level: MobileAccessLevel, revision: Int)
    case global(MobileAccessPlugin, Bool)
    case version(MobileAccessPlugin, MobilePluginAccess.Version)
    case instance(MobilePluginAccess, enabled: Bool, capabilities: [String: Bool], tools: [String: MobileAccessLevel])

    var body: [String: Any] {
        func plugin(_ kind: String, _ row: MobileAccessPlugin, _ hash: String? = nil) -> [String: Any] {
            ["kind": kind, "pluginId": row.pluginId, "contentSha256": hash ?? row.contentSha256, "catalogRevision": row.revision]
        }
        switch self {
        case let .permission(toolID, level, revision):
            return ["kind": "permission", "toolId": toolID, "level": level.rawValue, "policyRevision": revision]
        case let .global(row, enabled):
            var value = plugin("plugin-enabled", row); value["enabled"] = enabled
            return value
        case let .version(row, selection):
            return plugin("plugin-version", row, selection.contentSha256)
        case let .instance(reviewed, enabled, capabilities, tools):
            var value = plugin("plugin-instance", reviewed.plugin)
            value["instanceRevision"] = reviewed.instanceRevision.map { $0 as Any } ?? NSNull()
            value["enabled"] = enabled; value["policyRevision"] = reviewed.policyRevision
            value["capabilities"] = reviewed.capabilities.map { ["toolId": $0.toolId, "enabled": capabilities[$0.toolId] ?? false] }
            value["tools"] = reviewed.tools.map { ["toolId": $0.toolId, "level": (tools[$0.toolId] ?? .off).rawValue] }
            return value
        }
    }
}

protocol MobileAccessGateway: Sendable {
    func inspectAccess(brainID: String) async throws -> MobileAccessSnapshot
    func inspectPluginAccess(brainID: String, pluginID: String) async throws -> MobilePluginAccess
    func requestAccessChange(brainID: String, change: MobileAccessChange) async throws -> Bool
}

/// The same protocol-2 routes used by the native client; injectable for inert tests.
enum MobileBackupMode: String, Sendable {
    case current
    case origin
    case privateArchive = "private-archive"
}

/// Owns only the companion's private temporary copy, never a saved user document.
final class MobileBackupArtifact: Sendable {
    let brainID: String
    let mode: MobileBackupMode
    let fileURL: URL
    private let directory: URL

    init(download: URL, suggestedFilename: String?, brainID: String, mode: MobileBackupMode) throws {
        let files = FileManager.default
        let area = files.temporaryDirectory.appendingPathComponent("omni-backup-\(UUID().uuidString)", isDirectory: true)
        let suggested = URL(fileURLWithPath: suggestedFilename ?? "Backup.omni").lastPathComponent
        let target = area.appendingPathComponent(suggested.lowercased().hasSuffix(".omni") ? suggested : "Backup.omni")
        try files.createDirectory(at: area, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        do { try files.moveItem(at: download, to: target) }
        catch { try? files.removeItem(at: area); throw error }
        self.brainID = brainID
        self.mode = mode
        fileURL = target
        directory = area
    }

    deinit { try? FileManager.default.removeItem(at: directory) }
}

protocol CompanionGateway: Sendable {
    func listBrains() async throws -> [BrainSummary]
    func listMessagePage(brainID: String, beforeSequence: Int?) async throws -> MessagePage
    func streamChat(brainID: String, input: String, turnID: String, attachmentIDs: [String], replacesTurnID: String?,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws
    func savedTurn(brainID: String) async throws -> SavedTurnResume?
    func resumeTurn(brainID: String, saved: SavedTurnResume,
        onFrame: @escaping @Sendable (ChatFrame) async -> Void) async throws
    func steerBestWork(brainID: String, turnID: String, episodeID: String, branchIndex: Int?, text: String) async throws
    func toolReview(brainID: String, turnID: String, actionID: String) async throws -> MobileToolReview
    func outstandingToolReviews(brainID: String) async throws -> [MobileToolReviewReference]
    func resolveToolReview(brainID: String, turnID: String, review: MobileToolReview, approve: Bool) async throws -> String
    func listQuestions(brainID: String) async throws -> [MobileQuestion]
    func answerQuestion(brainID: String, question: MobileQuestion, optionIDs: [String], text: String?) async throws
    func instanceState(brainID: String, operation: String?, revision: Int?) async throws -> MobileInstanceState
    func resourceSettings(brainID: String, reviewed: MobileResourceSettings?, mode: String?, percent: Int?, context: Int?) async throws -> MobileResourceSettings
    func acceleratorSettings(brainID: String, reviewed: MobileAcceleratorSettings?, allocation: MobileAcceleratorAllocation?) async throws -> MobileAcceleratorSettings
    func brainSettings(brainID: String, reviewed: MobileBrainSettings?, change: MobileBrainSettingChange?) async throws -> MobileBrainSettings
    func generatedMedia(brainID: String, cursor: String?) async throws -> MobileGeneratedMediaPage
    func downloadGeneratedMedia(brainID: String, artifact: MobileGeneratedArtifact) async throws -> MobileGeneratedMediaFile
    func brainMap(brainID: String, regionID: String?, cursor: String?) async throws -> MobileBrainMapPage
    func recoveryPoints(brainID: String) async throws -> MobileRecoveryPoints
    func createRecoveryPoint(brainID: String, label: String) async throws
    func restoreRecoveryPoint(brainID: String, point: MobileRecoveryPoint, revision: Int) async throws
    func evolutionRuns(brainID: String) async throws -> [MobileEvolutionRun]
    func evolveOnHost(brainID: String, intent: MobileEvolutionIntent) async throws -> String
    func agentStatus(brainID: String) async throws -> MobileAgentStatus
    func reviewAgentMerge(brainID: String, childID: String) async throws -> MobileNativeMergeReview
    func controlAgent(brainID: String, intent: MobileAgentIntent) async throws -> String
    func cancel(brainID: String, turnID: String) async throws -> Int
    func pause(brainID: String, turnID: String) async throws -> Bool
    func uploadExperience(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> UploadReceipt
    func uploadTaskFile(brainID: String, fileURL: URL, fileName: String, mimeType: String,
        onProgress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> MobileTaskFile
    func removeTaskFile(brainID: String, fileID: String) async throws
    func exportBackup(brainID: String, mode: MobileBackupMode) async throws -> MobileBackupArtifact
    func importBackup(fileURL: URL) async throws -> String
    func buildOnHost(name: String, architecture: String, miniBpw: String?, personalized: Bool, selectionIDs: [String]) async throws -> String
    func stageBuildMaterial(fileURL: URL) async throws -> MobileBuildMaterial
    func listBuildMaterials() async throws -> [MobileBuildMaterial]
    func removeBuildMaterial(id: String) async throws
    func mergeOnHost(name: String, parentIDs: [String]) async throws -> MobileMergeResult
    func mergeOperations() async throws -> [MobileMergeOperation]
    func controlMerge(id: String, command: String) async throws -> MobileMergeOperation
}
