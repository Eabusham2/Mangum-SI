import ReplayKit
import SwiftUI

@MainActor
final class SystemScreenBroadcastSensor: MobileLiveSensor {
    let address: String
    let store: SystemScreenBroadcastStore
    let updatePicker: (Bool) -> Void
    private var localID: UUID?
    private var watch: Task<Void, Never>?

    static var extensionID: String? {
        #if targetEnvironment(simulator) || targetEnvironment(macCatalyst)
        return nil
        #else
        guard let base = Bundle.main.bundleIdentifier,
              let url = Bundle.main.builtInPlugInsURL?.appendingPathComponent("OmniScreenBroadcast.appex"),
              let extensionID = Bundle(url: url)?.bundleIdentifier,
              extensionID == base + ".screenbroadcast" else { return nil }
        return extensionID
        #endif
    }

    init?(address: String, updatePicker: @escaping (Bool) -> Void) {
        guard Self.extensionID != nil, let store = SystemScreenBroadcastStore.configured() else { return nil }
        self.address = address
        self.store = store
        self.updatePicker = updatePicker
    }

    func start(_ lease: MobileLiveLease, sink: MobileLiveFrameSink, failed: @escaping @Sendable (String) -> Void,
               ready: @escaping @Sendable () -> Void) throws {
        guard UIApplication.shared.applicationState == .active, let ttl = lease.broadcastLaunchTtlSeconds else {
            throw MobileLiveObservationError(message: "Return to the paired chat and start a new screen share.")
        }
        let id = UUID(), now = ProcessInfo.processInfo.systemUptime, expiresAt = now + Double(ttl)
        let launch = SystemScreenBroadcastLaunch(id: id, address: address, lease: lease, expiresAt: expiresAt)
        try store.arm(launch, now: now)
        localID = id
        updatePicker(true)
        watch = Task { [store, updatePicker] in
            var started = false
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 400_000_000) } catch { return }
                let now = ProcessInfo.processInfo.systemUptime
                guard let status = store.status(id) else { failed("The iOS screen broadcast ended."); return }
                switch status.stage {
                case .armed:
                    if now >= expiresAt {
                        failed("No iOS broadcast was started. Choose Full device screen to try again.")
                        return
                    }
                case .starting:
                    updatePicker(false)
                    if now - status.updatedAt >= 17 {
                        failed("The iOS screen broadcast did not reach Studio.")
                        return
                    }
                case .live:
                    if now - status.updatedAt >= 17 {
                        failed("The iOS screen broadcast stopped reaching Studio.")
                        return
                    }
                    if !started { started = true; ready() }
                case .ended:
                    failed("The iOS screen broadcast ended.")
                    return
                }
            }
        }
    }

    func stop() {
        watch?.cancel()
        watch = nil
        if let localID { store.revoke(localID) }
        localID = nil
        updatePicker(false)
    }
}

struct SystemScreenBroadcastPicker: UIViewRepresentable {
    func makeUIView(context: Context) -> RPSystemBroadcastPickerView {
        let view = RPSystemBroadcastPickerView(frame: CGRect(x: 0, y: 0, width: 44, height: 44))
        view.preferredExtension = SystemScreenBroadcastSensor.extensionID
        view.showsMicrophoneButton = false
        return view
    }

    func updateUIView(_ uiView: RPSystemBroadcastPickerView, context: Context) {}
}
