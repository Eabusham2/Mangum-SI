import AVFoundation
import CoreImage
import ReplayKit
import UIKit

@MainActor
final class ForegroundLiveSensors: MobileLiveSensor {
    private var engine: AVAudioEngine?
    private var audioSessionActive = false
    private var camera: LiveCamera?
    private var screen: LiveAppScreen?
    private var interruptions: [NSObjectProtocol] = []

    static func permission(_ source: MobileLiveSource) -> AVAuthorizationStatus {
        if source == .camera { return AVCaptureDevice.authorizationStatus(for: .video) }
        if source == .screen { return RPScreenRecorder.shared().isAvailable ? .authorized : .restricted }
        if source == .deviceScreen { return .restricted }
        if #available(iOS 17.0, *) {
            switch AVAudioApplication.shared.recordPermission {
            case .granted: return .authorized
            case .denied: return .denied
            case .undetermined: return .notDetermined
            @unknown default: return .restricted
            }
        }
        switch AVAudioSession.sharedInstance().recordPermission {
        case .granted: return .authorized
        case .denied: return .denied
        case .undetermined: return .notDetermined
        @unknown default: return .restricted
        }
    }

    static func requestPermission(_ source: MobileLiveSource, completion: @escaping @Sendable (Bool) -> Void) {
        switch source {
        case .camera: AVCaptureDevice.requestAccess(for: .video, completionHandler: completion)
        case .screen: completion(RPScreenRecorder.shared().isAvailable)
        case .deviceScreen: completion(false)
        case .microphone:
            if #available(iOS 17.0, *) { AVAudioApplication.requestRecordPermission(completionHandler: completion) }
            else { AVAudioSession.sharedInstance().requestRecordPermission(completion) }
        }
    }

    func start(_ lease: MobileLiveLease, sink: MobileLiveFrameSink, failed: @escaping @Sendable (String) -> Void,
               ready: @escaping @Sendable () -> Void) throws {
        switch lease.source {
        case .microphone:
            let audio = AVAudioSession.sharedInstance()
            try audio.setCategory(.record, mode: .measurement)
            try audio.setActive(true)
            audioSessionActive = true
            let engine = AVAudioEngine()
            let input = engine.inputNode
            let format = input.outputFormat(forBus: 0)
            guard format.channelCount > 0, format.sampleRate.isFinite, (8_000...192_000).contains(format.sampleRate),
                  let encoder = LiveMicrophoneEncoder(format: format, maxPacketBytes: lease.maxPacketBytes) else {
                throw MobileLiveObservationError(message: "This device has no supported live microphone input.")
            }
            input.installTap(onBus: 0, bufferSize: AVAudioFrameCount(format.sampleRate / 10), format: format) { buffer, _ in
                sink.offer { encoder.packet(buffer) }
            }
            self.engine = engine
            watch(AVAudioSession.interruptionNotification, object: audio) { note in
                if note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt == AVAudioSession.InterruptionType.began.rawValue {
                    failed("The live microphone was interrupted. Start a new observation when ready.")
                }
            }
            watch(AVAudioSession.mediaServicesWereResetNotification, object: audio) { _ in failed("The live microphone was disconnected.") }
            engine.prepare()
            try engine.start()
            ready()
        case .camera:
            guard let width = lease.width, let height = lease.height else {
                throw MobileLiveObservationError(message: "Studio did not select a live camera size.")
            }
            let camera = LiveCamera(width: width, height: height, maxPacketBytes: lease.maxPacketBytes, sink: sink)
            self.camera = camera
            watch(AVCaptureSession.wasInterruptedNotification, object: camera.session) { _ in
                failed("The live camera was interrupted. Start a new observation when ready.")
            }
            watch(AVCaptureSession.runtimeErrorNotification, object: camera.session) { _ in failed("The live camera was disconnected.") }
            let orientation = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
                .first { $0.activationState == .foregroundActive }?.interfaceOrientation ?? .portrait
            camera.start(orientation: orientation, ready: ready, failed: failed)
        case .screen:
            guard let width = lease.width, let height = lease.height else {
                throw MobileLiveObservationError(message: "Studio did not select an app screen size.")
            }
            let screen = LiveAppScreen(width: width, height: height, maxPacketBytes: lease.maxPacketBytes, sink: sink)
            self.screen = screen
            watch(UIApplication.willResignActiveNotification, object: UIApplication.shared) { _ in
                Task { @MainActor in screen.updateForeground(false) }
            }
            watch(UIApplication.didBecomeActiveNotification, object: UIApplication.shared) { _ in
                Task { @MainActor in screen.updateForeground(true) }
            }
            try screen.start(ready: ready, failed: failed)
        case .deviceScreen:
            throw MobileLiveObservationError(message: "Use the system broadcast picker for full device screen sharing.")
        }
    }

    func stop() {
        interruptions.forEach { NotificationCenter.default.removeObserver($0) }
        interruptions.removeAll()
        if let engine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
        }
        engine = nil
        if audioSessionActive {
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            audioSessionActive = false
        }
        camera?.stop()
        camera = nil
        screen?.stop()
        screen = nil
    }

    private func watch(_ name: Notification.Name, object: AnyObject, _ event: @escaping @Sendable (Notification) -> Void) {
        interruptions.append(NotificationCenter.default.addObserver(forName: name, object: object, queue: nil, using: event))
    }
}

// ReplayKit's foreground recorder captures this app only. We do not start a
// broadcast extension, save a recording, or attach any system/mic audio output.
@MainActor
private final class LiveAppScreen {
    private static var owner: UUID?
    private let identity = UUID()
    private let frames: LiveAppScreenFrames
    private var started = false
    private var stopped = false
    private var ending = false

    init(width: Int, height: Int, maxPacketBytes: Int, sink: MobileLiveFrameSink) {
        frames = LiveAppScreenFrames(size: CGSize(width: width, height: height), maxBytes: maxPacketBytes, sink: sink)
    }

    func start(ready: @escaping @Sendable () -> Void, failed: @escaping @Sendable (String) -> Void) throws {
        let recorder = RPScreenRecorder.shared()
        guard Self.owner == nil, recorder.isAvailable, !recorder.isRecording else {
            throw MobileLiveObservationError(message: "The iPhone or iPad app screen is not available to share right now.")
        }
        Self.owner = identity
        recorder.isMicrophoneEnabled = false
        let frames = self.frames
        recorder.startCapture(handler: { sample, type, error in
            if error != nil { failed("iOS stopped the app screen capture."); return }
            if type == .video { frames.offer(sample) }
        }, completionHandler: { error in
            Task { @MainActor in
                guard Self.owner == self.identity else { return }
                if error != nil {
                    Self.owner = nil
                    if !self.stopped { failed("iOS did not start app screen sharing.") }
                    return
                }
                self.started = true
                // The system consent can outlive Stop. Never transmit that
                // late session, and close the recorder as soon as it starts.
                if self.stopped || UIApplication.shared.applicationState == .background {
                    self.stop()
                    failed("App screen sharing stopped when this device left the foreground.")
                } else {
                    self.updateForeground(UIApplication.shared.applicationState == .active)
                    ready()
                }
            }
        })
    }

    func updateForeground(_ active: Bool) {
        if active && started && !stopped { frames.enable() }
        else { frames.disable() }
    }

    func stop() {
        stopped = true
        frames.disable()
        guard started, !ending, Self.owner == identity else { return }
        ending = true
        RPScreenRecorder.shared().stopCapture { _ in
            Task { @MainActor in
                guard Self.owner == self.identity else { return }
                // The recorder also has its own isRecording fence against
                // taking ownership of an unrelated or still-closing session.
                Self.owner = nil
            }
        }
    }
}

private final class LiveAppScreenFrames: @unchecked Sendable {
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let lock = NSLock(), size: CGSize, maxBytes: Int, sink: MobileLiveFrameSink
    private var enabled = false
    private var lastFrame = -Double.infinity

    init(size: CGSize, maxBytes: Int, sink: MobileLiveFrameSink) {
        self.size = size; self.maxBytes = maxBytes; self.sink = sink
    }

    func enable() { lock.lock(); enabled = true; lock.unlock() }
    func disable() { lock.lock(); enabled = false; lock.unlock() }

    func offer(_ buffer: CMSampleBuffer) {
        let now = ProcessInfo.processInfo.systemUptime
        guard lock.try() else { return }
        guard enabled, now - lastFrame >= 1 else { lock.unlock(); return }
        lastFrame = now; lock.unlock()
        guard let pixels = CMSampleBufferGetImageBuffer(buffer) else { return }
        sink.offer {
            let frame = CIImage(cvPixelBuffer: pixels)
            guard let rect = NativeLiveFrame.screenRect(source: frame.extent.size, destination: size) else { return nil }
            let fitted = frame.transformed(by: CGAffineTransform(translationX: -frame.extent.minX, y: -frame.extent.minY))
                .transformed(by: CGAffineTransform(scaleX: rect.width / frame.extent.width, y: rect.height / frame.extent.height))
                .transformed(by: CGAffineTransform(translationX: rect.minX, y: rect.minY))
            let bounds = CGRect(origin: .zero, size: size)
            let image = fitted.composited(over: CIImage(color: .black).cropped(to: bounds)).cropped(to: bounds)
            guard let png = context.pngRepresentation(of: image, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()),
                  png.count <= maxBytes else { return nil }
            return png
        }
    }
}

private final class LiveMicrophoneEncoder: @unchecked Sendable {
    // The audio tap owns the converter; it never crosses into the network task.
    private let converter: AVAudioConverter
    private let output: AVAudioFormat
    private let maxPacketBytes: Int
    private let ratio: Double

    init?(format: AVAudioFormat, maxPacketBytes: Int) {
        guard let output = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                  sampleRate: Double(MobileLiveSource.sampleRate), channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: format, to: output) else { return nil }
        self.converter = converter
        self.output = output
        self.maxPacketBytes = maxPacketBytes
        self.ratio = output.sampleRate / format.sampleRate
    }

    func packet(_ buffer: AVAudioPCMBuffer) -> Data? {
        let expected = min(MobileLiveSource.sampleRate / 2, Int(ceil(Double(buffer.frameLength) * ratio)) + 64)
        guard let converted = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: AVAudioFrameCount(expected)) else { return nil }
        let input = TapBuffer(buffer)
        var error: NSError?
        let status = converter.convert(to: converted, error: &error) { _, next in input.read(next) }
        guard status != .error, let samples = converted.floatChannelData?.pointee else { return nil }
        return NativeLiveFrame.pcm(UnsafeBufferPointer(start: samples, count: Int(converted.frameLength)), limit: maxPacketBytes)
    }

    private final class TapBuffer: @unchecked Sendable {
        private var buffer: AVAudioPCMBuffer?
        init(_ buffer: AVAudioPCMBuffer) { self.buffer = buffer }
        func read(_ status: UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? {
            let result = buffer
            buffer = nil
            status.pointee = result == nil ? .noDataNow : .haveData
            return result
        }
    }
}

private final class LiveCamera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let queue = DispatchQueue(label: "ai.omniagi.companion.live-camera")
    private let imageContext = CIContext(options: [.cacheIntermediates: false])
    private let outputSize: CGSize
    private let maxPacketBytes: Int
    private let sink: MobileLiveFrameSink
    private var lastFrame = -Double.infinity

    init(width: Int, height: Int, maxPacketBytes: Int, sink: MobileLiveFrameSink) {
        outputSize = CGSize(width: width, height: height)
        self.maxPacketBytes = maxPacketBytes
        self.sink = sink
    }

    func start(orientation: UIInterfaceOrientation, ready: @escaping @Sendable () -> Void,
               failed: @escaping @Sendable (String) -> Void) {
        queue.async {
            guard !self.sink.isClosed else { return }
            guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
                    ?? AVCaptureDevice.default(for: .video),
                  let input = try? AVCaptureDeviceInput(device: device),
                  self.session.canAddInput(input), self.session.canAddOutput(self.output) else {
                failed("This device has no supported live camera input.")
                return
            }
            self.session.beginConfiguration()
            if self.session.canSetSessionPreset(.vga640x480) { self.session.sessionPreset = .vga640x480 }
            self.session.addInput(input)
            self.output.alwaysDiscardsLateVideoFrames = true
            self.session.addOutput(self.output)
            applyCaptureOrientation(orientation, to: self.output.connection(with: .video))
            self.output.setSampleBufferDelegate(self, queue: self.queue)
            self.session.commitConfiguration()
            guard !self.sink.isClosed else { return }
            self.session.startRunning()
            guard self.session.isRunning else { failed("Could not start the live camera."); return }
            ready()
        }
    }

    func stop() {
        queue.async {
            self.output.setSampleBufferDelegate(nil, queue: nil)
            if self.session.isRunning { self.session.stopRunning() }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let now = ProcessInfo.processInfo.systemUptime
        guard now - lastFrame >= 1, let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        sink.offer {
            lastFrame = now
            let frame = CIImage(cvPixelBuffer: pixels)
            let scale = max(outputSize.width / frame.extent.width, outputSize.height / frame.extent.height)
            let scaled = frame.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            let crop = CGRect(x: scaled.extent.midX - outputSize.width / 2, y: scaled.extent.midY - outputSize.height / 2,
                              width: outputSize.width, height: outputSize.height)
            let sized = scaled.transformed(by: CGAffineTransform(translationX: -crop.minX, y: -crop.minY))
                .cropped(to: CGRect(origin: .zero, size: outputSize))
            guard let data = imageContext.pngRepresentation(of: sized, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()),
                  data.count <= maxPacketBytes else { return nil }
            return data
        }
    }
}
