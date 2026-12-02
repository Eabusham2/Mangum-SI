import CoreImage
import ImageIO
import ReplayKit

/// ReplayKit owns this process while the user is sharing through the system UI.
/// It holds no paired account or chat client, and accepts only video buffers.
final class SampleHandler: RPBroadcastSampleHandler, @unchecked Sendable {
    private let lane = DispatchQueue(label: "ai.omniagi.screen-broadcast")
    private var store: SystemScreenBroadcastStore?
    private var localID: UUID?
    private var transport: SystemScreenBroadcastTransport?
    private var credential: String?
    private var launchStopTicket: String?
    private var request: URLSessionDataTask?
    private var health: DispatchSourceTimer?
    private var frameSize = CGSize.zero
    private var maxBytes = 0
    private var deadline = 0.0
    private var lastFrame = -Double.infinity
    private var lastReceipt = 0.0
    private var ended = false
    private lazy var imageContext = CIContext(options: [.cacheIntermediates: false])
    private var now: TimeInterval { ProcessInfo.processInfo.systemUptime }

    override func broadcastStarted(withSetupInfo setupInfo: [String: NSObject]?) {
        lane.sync {
            guard !ended else { return }
            do {
                guard let store = SystemScreenBroadcastStore.configured(), let launch = try store.take(now: now),
                      let ticket = launch.lease.broadcastLaunchToken, let width = launch.lease.width, let height = launch.lease.height else {
                    finish("Open the paired Omni chat and choose Full device screen before starting a broadcast.")
                    return
                }
                self.store = store
                localID = launch.id
                let transport = try SystemScreenBroadcastTransport(address: launch.address, lease: launch.lease)
                self.transport = transport
                frameSize = CGSize(width: width, height: height)
                maxBytes = launch.lease.maxPacketBytes
                deadline = launch.expiresAt
                lastReceipt = now
                let timer = DispatchSource.makeTimerSource(queue: lane)
                timer.schedule(deadline: .now() + 1, repeating: 1, leeway: .milliseconds(100))
                timer.setEventHandler { [weak self] in _ = self?.checkLifetime() }
                health = timer
                timer.resume()
                // System Stop can arrive before Studio's claim acknowledgement.
                launchStopTicket = ticket
                request = transport.submit(.claim, credential: ticket) { [weak self] response in
                    self?.lane.async { [weak self] in self?.claimed(response) }
                }
            } catch {
                finish("iOS or Studio could not start this exact screen share.")
            }
        }
    }

    override func processSampleBuffer(_ sampleBuffer: CMSampleBuffer, with sampleBufferType: RPSampleBufferType) {
        // Ignore app audio and mic before buffering or starting any request.
        guard sampleBufferType == .video else { return }
        lane.sync {
            guard let transport, let credential, request == nil, now - lastFrame >= 1, checkLifetime() else { return }
            lastFrame = now
            guard let png = autoreleasepool(invoking: { encode(sampleBuffer) }), checkLifetime() else { return }
            request = transport.submit(.frame(png), credential: credential) { [weak self] response in
                self?.lane.async { [weak self] in self?.receivedFrame(response) }
            }
        }
    }

    override func broadcastPaused() { lane.sync { finish("iOS paused the screen broadcast. Start a new share when ready.") } }
    override func broadcastFinished() { lane.sync { finish(nil) } }

    private func claimed(_ data: Data?) {
        request = nil
        guard !ended else { return }
        guard let claim = transport?.validateClaim(data) else {
            finish("Studio did not authorize this screen broadcast.")
            return
        }
        // Save the confirmed stop authority even if local Stop raced this receipt.
        credential = claim.broadcastToken
        launchStopTicket = nil
        guard checkLifetime() else { return }
        deadline = now + Double(claim.broadcastTtlSeconds)
        lastReceipt = now
    }

    private func receivedFrame(_ data: Data?) {
        request = nil
        guard checkLifetime() else { return }
        guard let data, let receipt = try? JSONDecoder().decode(SystemScreenBroadcastTransport.FrameReceipt.self, from: data),
              receipt.schemaVersion == 1 else {
            finish("Studio is no longer accepting this screen share.")
            return
        }
        if receipt.accepted, let localID {
            lastReceipt = now
            store?.mark(localID, stage: .live, at: lastReceipt)
        }
    }

    private func checkLifetime() -> Bool {
        guard !ended else { return false }
        guard let localID, let status = store?.status(localID), status.stage == .starting || status.stage == .live else {
            finish("Omni closed this screen share.")
            return false
        }
        guard now < deadline, now - lastReceipt < 15 else {
            finish("The screen share expired or stopped reaching Studio.")
            return false
        }
        return true
    }

    private func finish(_ reason: String?) {
        guard !ended else { return }
        ended = true
        request?.cancel()
        request = nil
        health?.cancel()
        health = nil
        if let localID { store?.mark(localID, stage: .ended, at: now) }
        if let transport {
            // Studio decides whether this unacknowledged claim can still be stopped.
            if let stopTicket = credential ?? launchStopTicket {
                _ = transport.submit(.stop, credential: stopTicket) { _ in }
            }
            // If ReplayKit kills the extension before DELETE completes, the
            // existing Studio idle timer retires the same working lease.
            transport.finishRequests()
        }
        credential = nil
        launchStopTicket = nil
        transport = nil
        if let reason {
            // Avoid calling ReplayKit while holding the internal serial lane.
            DispatchQueue.main.async { [weak self] in
                self?.finishBroadcastWithError(NSError(domain: "ai.omniagi.screen-broadcast", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: reason]))
            }
        }
    }

    private func encode(_ sample: CMSampleBuffer) -> Data? {
        guard let buffer = CMSampleBufferGetImageBuffer(sample) else { return nil }
        var image = CIImage(cvPixelBuffer: buffer)
        if let value = CMGetAttachment(sample, key: RPVideoSampleOrientationKey as CFString, attachmentModeOut: nil) as? NSNumber,
           let orientation = CGImagePropertyOrientation(rawValue: value.uint32Value) {
            image = image.oriented(orientation)
        }
        guard let fit = NativeLiveFrame.screenRect(source: image.extent.size, destination: frameSize) else { return nil }
        let fitted = image.transformed(by: CGAffineTransform(translationX: -image.extent.minX, y: -image.extent.minY))
            .transformed(by: CGAffineTransform(scaleX: fit.width / image.extent.width, y: fit.height / image.extent.height))
            .transformed(by: CGAffineTransform(translationX: fit.minX, y: fit.minY))
        let bounds = CGRect(origin: .zero, size: frameSize)
        let padded = fitted.composited(over: CIImage(color: .black).cropped(to: bounds)).cropped(to: bounds)
        guard let data = imageContext.pngRepresentation(of: padded, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()),
              data.count <= maxBytes else { return nil }
        return data
    }
}
