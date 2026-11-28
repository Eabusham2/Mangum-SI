import Combine
import CoreGraphics
import Foundation

enum MobileLiveSource: String, CaseIterable, Codable, Sendable {
    case microphone, camera, screen, deviceScreen

    static let sampleRate = 16_000
    static let width = 320
    static let height = 180
    var title: String {
        switch self {
        case .microphone: "Microphone"
        case .camera: "Camera"
        case .screen: "App screen"
        case .deviceScreen: "Full device screen"
        }
    }
    var icon: String { self == .microphone ? "mic" : self == .camera ? "camera" : "rectangle.on.rectangle" }
    var mimeType: String { self == .microphone ? "audio/pcm-f32le" : "image/png" }
    var wireSource: Self { self == .deviceScreen ? .screen : self }
    var requestBody: [String: Any] {
        switch self {
        case .microphone: ["source": rawValue, "confirmed": true, "sampleRate": Self.sampleRate]
        case .camera, .screen, .deviceScreen: ["source": wireSource.rawValue, "confirmed": true, "width": Self.width, "height": Self.height, "fps": 1]
        }
    }
}

struct MobileLiveObservationError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

struct MobileLiveLease: Codable, Sendable {
    private let schemaVersion: Int
    let brainId: String
    let sessionId: String
    let source: MobileLiveSource
    private let retention: String
    let maxPacketBytes: Int
    let sampleRate: Int?
    let width: Int?
    let height: Int?
    private let fps: Int?
    let broadcastLaunchToken: String?
    let broadcastLaunchTtlSeconds: Int?

    static func decode(_ data: Data, brainID: String, source: MobileLiveSource) throws -> Self {
        let value = try JSONDecoder().decode(Self.self, from: data)
        guard value.matches(brainID: brainID, source: source) else {
            throw MobileLiveObservationError(message: "Studio did not confirm the requested working-memory observation.")
        }
        return value
    }

    func matches(brainID: String, source: MobileLiveSource) -> Bool {
        let goodGeometry = source == .microphone
            ? sampleRate == MobileLiveSource.sampleRate && maxPacketBytes >= 4
            : width.map { (1...MobileLiveSource.width).contains($0) } == true
                && height.map { (1...MobileLiveSource.height).contains($0) } == true
                && fps == 1 && maxPacketBytes >= 24
        let broadcastOK = source == .deviceScreen
            ? Self.isBroadcastCredential(broadcastLaunchToken) && broadcastLaunchTtlSeconds.map { (1...20).contains($0) } == true
            : broadcastLaunchToken == nil && broadcastLaunchTtlSeconds == nil
        return schemaVersion == 1 && brainId == brainID && self.source == source.wireSource &&
            retention == "working" && Self.isRouteID(sessionId) && maxPacketBytes <= 9_007_199_254_740_991 && goodGeometry && broadcastOK
    }

    static func isRouteID(_ value: String) -> Bool {
        value.range(of: #"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\z"#, options: .regularExpression) != nil
    }

    static func isBroadcastCredential(_ value: String?) -> Bool {
        value?.range(of: #"\A[A-Za-z0-9_-]{43}\z"#, options: .regularExpression) != nil
    }
}

enum NativeLiveFrame {
    static func screenRect(source: CGSize, destination: CGSize) -> CGRect? {
        guard [source.width, source.height, destination.width, destination.height].allSatisfy({ $0.isFinite && $0 > 0 }) else { return nil }
        let scale = min(destination.width / source.width, destination.height / source.height)
        let width: CGFloat = source.width * scale
        let height: CGFloat = source.height * scale
        let x: CGFloat = (destination.width - width) / 2.0
        let y: CGFloat = (destination.height - height) / 2.0
        return CGRect(x: x, y: y, width: width, height: height)
    }

    static func pcm(_ samples: UnsafeBufferPointer<Float>, limit: Int) -> Data? {
        let count = min(samples.count, limit / 4, MobileLiveSource.sampleRate / 2)
        guard count > 0 else { return nil }
        var packet = Data(capacity: count * 4)
        for sample in samples.prefix(count) {
            var bits = (sample.isFinite ? min(1, max(-1, sample)) : 0).bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { packet.append(contentsOf: $0) }
        }
        return packet
    }
}

protocol MobileLiveObservationGateway: Sendable {
    func openLiveObservation(brainID: String, source: MobileLiveSource) async throws -> MobileLiveLease
    func pushLiveObservation(_ lease: MobileLiveLease, packet: Data) async throws -> Bool
    func closeLiveObservation(_ lease: MobileLiveLease) async throws
}

@MainActor
protocol MobileLiveSensor: AnyObject {
    func start(_ lease: MobileLiveLease, sink: MobileLiveFrameSink, failed: @escaping @Sendable (String) -> Void,
               ready: @escaping @Sendable () -> Void) throws
    func stop()
}

/// At most one packet exists between the capture callback and Studio's acknowledgement.
final class MobileLiveFrameSink: @unchecked Sendable {
    private let lock = NSLock()
    private var closed = false
    private var busy = false
    private let deliver: @Sendable (Data) -> Void

    init(deliver: @escaping @Sendable (Data) -> Void) { self.deliver = deliver }

    var isClosed: Bool {
        lock.lock(); defer { lock.unlock() }
        return closed
    }

    func offer(_ makePacket: () -> Data?) {
        guard lock.try() else { return }
        guard !closed, !busy else { lock.unlock(); return }
        busy = true
        lock.unlock()
        if let packet = makePacket(), !packet.isEmpty { deliver(packet) }
        else { release() }
    }

    func release() {
        lock.lock(); busy = false; lock.unlock()
    }

    func close() {
        lock.lock(); closed = true; lock.unlock()
    }
}

@MainActor
final class MobileLiveObservationController: ObservableObject {
    enum State: Equatable {
        case idle, connecting(MobileLiveSource), observing(MobileLiveSource), stopping
    }

    @Published private(set) var state = State.idle
    @Published private(set) var notice: String?
    @Published private(set) var showBroadcastPicker = false
    var isBusy: Bool { state != .idle }
    var allowsBackground: Bool { broadcastArmed && (state == .connecting(.deviceScreen) || state == .observing(.deviceScreen)) }

    private var attempt: UUID?
    private var lease: MobileLiveLease?
    private var gateway: (any MobileLiveObservationGateway)?
    private var sensor: (any MobileLiveSensor)?
    private var sink: MobileLiveFrameSink?
    private var closingNotice: String?
    private var upload: Task<Void, Never>?
    private var health: Task<Void, Never>?
    private var lastReceipt = 0.0
    private var broadcastArmed = false

    func explain(_ text: String) { if !isBusy { notice = text } }

    func updateBroadcastPicker(_ visible: Bool) {
        guard state == .connecting(.deviceScreen) else { return }
        if visible { broadcastArmed = true }
        showBroadcastPicker = visible
    }

    func start(brainID: String, source: MobileLiveSource, gateway: any MobileLiveObservationGateway,
               sensor: any MobileLiveSensor) {
        guard !isBusy else { return }
        let id = UUID()
        attempt = id
        self.gateway = gateway
        notice = nil
        state = .connecting(source)
        // Keep the start request alive across Stop: if Studio admits it late we still DELETE its receipt.
        Task { [weak self] in
            guard self?.accepting(id) == true else { self?.reset(id, nil); return }
            do {
                let lease = try await gateway.openLiveObservation(brainID: brainID, source: source)
                guard let self, self.accepting(id) else {
                    let error = await Self.finish(lease, gateway)
                    self?.reset(id, error)
                    return
                }
                self.lease = lease
                self.sensor = sensor
                let sink = MobileLiveFrameSink { [weak self] packet in
                    Task { @MainActor in self?.send(packet, id) }
                }
                self.sink = sink
                // The independent extension monitors Studio receipts while the app is suspended.
                if source != .deviceScreen { self.watch(id) }
                try sensor.start(lease, sink: sink, failed: { [weak self] message in
                    Task { @MainActor in if self?.accepting(id) == true { self?.stop(message) } }
                }, ready: { [weak self] in
                    Task { @MainActor in
                        if let self, self.accepting(id) {
                            self.showBroadcastPicker = false
                            self.state = .observing(source)
                        }
                    }
                })
            } catch {
                guard let self, self.attempt == id else { return }
                if self.lease != nil { self.stop(error.localizedDescription) }
                else { self.reset(id, self.state == .stopping ? nil : error.localizedDescription) }
            }
        }
    }

    func stop(_ message: String? = nil) {
        guard let id = attempt, state != .stopping else { return }
        state = .stopping
        closingNotice = message
        showBroadcastPicker = false
        broadcastArmed = false
        sink?.close()
        sensor?.stop()
        sensor = nil
        upload?.cancel()
        health?.cancel()
        if let lease, let gateway {
            Task { [weak self] in
                let error = await Self.finish(lease, gateway)
                self?.reset(id, error)
            }
        }
    }

    private func accepting(_ id: UUID) -> Bool { attempt == id && state != .stopping }

    private func send(_ packet: Data, _ id: UUID) {
        guard accepting(id), let lease, let gateway, let sink else { return }
        upload = Task { [weak self] in
            defer { sink.release() }
            guard !Task.isCancelled else { return }
            do {
                let accepted = try await gateway.pushLiveObservation(lease, packet: packet)
                if accepted, self?.accepting(id) == true { self?.lastReceipt = ProcessInfo.processInfo.systemUptime }
            } catch {
                if !Task.isCancelled, self?.accepting(id) == true { self?.stop(error.localizedDescription) }
            }
        }
    }

    private func watch(_ id: UUID) {
        lastReceipt = ProcessInfo.processInfo.systemUptime
        health = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 3_000_000_000) } catch { return }
                guard let self, self.accepting(id) else { return }
                if ProcessInfo.processInfo.systemUptime - self.lastReceipt > 15 {
                    self.stop("No live frames reached Studio. Check the sensor and connection before restarting.")
                    return
                }
            }
        }
    }

    private static func finish(_ lease: MobileLiveLease, _ gateway: any MobileLiveObservationGateway) async -> String? {
        do { try await gateway.closeLiveObservation(lease); return nil }
        catch { return "Capture stopped on this device. Studio did not confirm closure; its idle timeout will end the session." }
    }

    private func reset(_ id: UUID, _ error: String?) {
        guard attempt == id else { return }
        attempt = nil; lease = nil; gateway = nil; sensor = nil; upload = nil; sink = nil; health = nil
        notice = error ?? closingNotice ?? (state == .stopping ? "Live observation ended." : nil)
        closingNotice = nil
        showBroadcastPicker = false
        broadcastArmed = false
        state = .idle
    }
}
