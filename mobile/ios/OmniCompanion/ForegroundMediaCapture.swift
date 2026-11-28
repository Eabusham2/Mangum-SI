import AVFoundation
import Combine
import SwiftUI
import UIKit

struct ForegroundMediaCaptureView: View {
    let kind: CapturedTaskMediaKind
    let attach: (URL) -> Void
    @StateObject private var capture = ForegroundMediaCapture()
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            VStack(spacing: 18) {
                if capture.phase == .previewing || capture.phase == .takingPhoto {
                    CapturePreview(session: capture.camera.session)
                        .frame(maxHeight: 480)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                        .accessibilityLabel("Camera preview")
                } else if kind == .photo, let file = capture.file,
                          let image = UIImage(contentsOfFile: file.path) {
                    Image(uiImage: image).resizable().scaledToFit().frame(maxHeight: 480)
                        .clipShape(RoundedRectangle(cornerRadius: 16))
                        .accessibilityLabel("Captured photo")
                }
                if capture.phase == .recording {
                    Label("Recording · up to 60 seconds", systemImage: "record.circle.fill")
                        .font(.headline).foregroundStyle(.red)
                        .accessibilityIdentifier("companionMicRecording")
                }
                Text(capture.status).multilineTextAlignment(.center).foregroundStyle(.secondary)
                controls
            }
            .padding()
            .navigationTitle(kind == .photo ? "Camera photo" : "Microphone clip")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel", role: .cancel) { capture.discard(); dismiss() }
                }
            }
        }
        .onChange(of: scenePhase) { phase in
            if phase == .background || (phase != .active && capture.isCapturing) {
                capture.interrupt()
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)
            .receive(on: DispatchQueue.main)) { _ in
            if capture.phase == .recording { capture.interrupt() }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.wasInterruptedNotification,
            object: capture.camera.session).receive(on: DispatchQueue.main)) { _ in
            if capture.isCapturing { capture.interrupt() }
        }
        .onReceive(NotificationCenter.default.publisher(for: AVCaptureSession.runtimeErrorNotification,
            object: capture.camera.session).receive(on: DispatchQueue.main)) { _ in
            if capture.isCapturing { capture.interrupt() }
        }
        .onDisappear { capture.discard() }
    }

    @ViewBuilder private var controls: some View {
        switch capture.phase {
        case .idle:
            Button(kind == .photo ? "Start camera" : "Start recording") { capture.start(kind) }
                .buttonStyle(.borderedProminent).disabled(scenePhase != .active)
        case .previewing:
            Button("Take photo") { capture.takePhoto() }
                .buttonStyle(.borderedProminent).disabled(scenePhase != .active)
        case .recording:
            Button("Stop recording") { capture.stopMicrophone() }
                .buttonStyle(.borderedProminent).tint(.red)
        case .ready:
            Button(kind == .photo ? "Attach photo" : "Attach clip") {
                guard scenePhase == .active, let file = capture.takeFile() else { return }
                attach(file)
                dismiss()
            }
            .buttonStyle(.borderedProminent).disabled(scenePhase != .active)
            Button("Discard", role: .destructive) { capture.discard() }
        case .permission, .openingCamera, .takingPhoto:
            ProgressView()
        }
    }
}

@MainActor
private final class ForegroundMediaCapture: NSObject, ObservableObject, AVAudioRecorderDelegate {
    enum Phase { case idle, permission, openingCamera, previewing, takingPhoto, recording, ready }

    @Published private(set) var phase = Phase.idle
    @Published private(set) var status = "Captured media is only added to this task if you choose Attach."
    @Published private(set) var file: URL?
    let camera = ForegroundCamera()
    private var recorder: AVAudioRecorder?
    private var generation = UUID()

    var isCapturing: Bool {
        phase == .openingCamera || phase == .previewing || phase == .takingPhoto || phase == .recording
    }

    func start(_ kind: CapturedTaskMediaKind) {
        guard phase == .idle, UIApplication.shared.applicationState == .active else { return }
        switch kind {
        case .photo:
            switch AVCaptureDevice.authorizationStatus(for: .video) {
            case .authorized: startCamera()
            case .notDetermined:
                requestPermission(for: kind) { AVCaptureDevice.requestAccess(for: .video, completionHandler: $0) }
            default: status = "Camera access is off. Allow it in Settings to take a photo."
            }
        case .microphone:
            if #available(iOS 17.0, *) {
                switch AVAudioApplication.shared.recordPermission {
                case .granted: startMicrophone()
                case .undetermined: requestPermission(for: kind) { AVAudioApplication.requestRecordPermission(completionHandler: $0) }
                default: status = "Microphone access is off. Allow it in Settings to record."
                }
            } else {
                switch AVAudioSession.sharedInstance().recordPermission {
                case .granted: startMicrophone()
                case .undetermined:
                    requestPermission(for: kind) { AVAudioSession.sharedInstance().requestRecordPermission($0) }
                default: status = "Microphone access is off. Allow it in Settings to record."
                }
            }
        }
    }

    private func requestPermission(for kind: CapturedTaskMediaKind, _ request: (@escaping @Sendable (Bool) -> Void) -> Void) {
        phase = .permission
        status = "Waiting for device permission…"
        let requestedGeneration = generation
        request { [weak self] granted in
            Task { @MainActor in
                guard let self, self.generation == requestedGeneration else { return }
                self.phase = .idle
                if granted {
                    self.status = kind == .photo ? "Camera allowed. Tap Start camera." : "Microphone allowed. Tap Start recording."
                } else {
                    self.status = "Permission wasn’t granted. You can change it in Settings."
                }
            }
        }
    }

    private func startCamera() {
        phase = .openingCamera
        status = "Opening camera…"
        let requestedGeneration = generation
        camera.start { [weak self] started in
            Task { @MainActor in
                guard let self, self.generation == requestedGeneration else { return }
                self.phase = started ? .previewing : .idle
                self.status = started ? "Frame your photo, then tap Take photo." : "Couldn’t open a camera on this device."
            }
        }
    }

    func takePhoto() {
        guard phase == .previewing, UIApplication.shared.applicationState == .active else { return }
        phase = .takingPhoto
        status = "Taking photo…"
        let requestedGeneration = generation
        let orientation = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
            .first { $0.activationState == .foregroundActive }?.interfaceOrientation ?? .portrait
        camera.takePhoto(orientation: orientation) { [weak self] data in
            Task { @MainActor in
                guard let self, self.generation == requestedGeneration else { return }
                self.camera.stop()
                do {
                    guard let data, !data.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
                    let file = Self.temporaryFile(for: .photo)
                    try data.write(to: file, options: .atomic)
                    self.makeReady(file, message: "Photo ready. Attach it to this task or discard it.")
                } catch {
                    self.phase = .idle
                    self.status = "The camera didn’t return a photo. Try again."
                }
            }
        }
    }

    private func startMicrophone() {
        let session = AVAudioSession.sharedInstance()
        let file = Self.temporaryFile(for: .microphone)
        do {
            try session.setCategory(.record, mode: .default)
            try session.setActive(true)
            let recorder = try AVAudioRecorder(url: file, settings: [
                AVFormatIDKey: Int(kAudioFormatMPEG4AAC), AVSampleRateKey: 44_100,
                AVNumberOfChannelsKey: 1, AVEncoderBitRateKey: 96_000,
            ])
            recorder.delegate = self
            guard recorder.record(forDuration: 60) else { throw CocoaError(.fileWriteUnknown) }
            self.recorder = recorder
            phase = .recording
            status = "Stop when you’re done. Nothing is sent while recording."
        } catch {
            try? session.setActive(false, options: .notifyOthersOnDeactivation)
            try? FileManager.default.removeItem(at: file)
            status = "Couldn’t start the microphone. Try again."
        }
    }

    func stopMicrophone() {
        guard let recorder, phase == .recording else { return }
        let succeeded = recorder.isRecording && recorder.currentTime >= 0.1
        recorder.stop()
        finishMicrophone(recorder.url, succeeded: succeeded)
    }

    nonisolated func audioRecorderDidFinishRecording(_ recorder: AVAudioRecorder, successfully flag: Bool) {
        let file = recorder.url
        Task { @MainActor [weak self] in self?.finishMicrophone(file, succeeded: flag) }
    }

    nonisolated func audioRecorderEncodeErrorDidOccur(_ recorder: AVAudioRecorder, error: Error?) {
        let file = recorder.url
        Task { @MainActor [weak self] in self?.finishMicrophone(file, succeeded: false) }
    }

    private func finishMicrophone(_ file: URL, succeeded: Bool) {
        guard phase == .recording, let recorder, recorder.url == file else { return }
        if recorder.isRecording { recorder.stop() }
        self.recorder = nil
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        if succeeded {
            makeReady(file, message: "Recording stopped. Attach the clip to this task or discard it.")
        } else {
            try? FileManager.default.removeItem(at: file)
            phase = .idle
            status = "No microphone clip was recorded. Try again."
        }
    }

    private func makeReady(_ file: URL, message: String) {
        self.file = file
        phase = .ready
        status = message
    }

    func takeFile() -> URL? {
        let result = file
        file = nil
        phase = .idle
        return result
    }

    func interrupt() {
        guard isCapturing || phase == .permission else { return }
        discard()
        status = "Capture interrupted. Nothing was attached."
    }

    func discard() {
        generation = UUID()
        camera.stop()
        if let recorder {
            self.recorder = nil
            recorder.stop()
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            try? FileManager.default.removeItem(at: recorder.url)
        }
        if let file { try? FileManager.default.removeItem(at: file) }
        file = nil
        phase = .idle
        status = "Captured media is only added to this task if you choose Attach."
    }

    private static func temporaryFile(for kind: CapturedTaskMediaKind) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("omni-capture-\(UUID())")
            .appendingPathExtension(kind.pathExtension)
    }
}

/// Session operations are serialized off the UI thread. Only the preview
/// layer gets to read the session on the main thread.
private final class ForegroundCamera: @unchecked Sendable {
    let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "ai.omniagi.companion.camera")
    private let output = AVCapturePhotoOutput()
    private var photoDelegate: PhotoDelegate?

    func start(_ complete: @escaping @Sendable (Bool) -> Void) {
        queue.async {
            if self.session.inputs.isEmpty, !self.configure() { complete(false); return }
            self.session.startRunning()
            complete(self.session.isRunning)
        }
    }

    private func configure() -> Bool {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
                ?? AVCaptureDevice.default(for: .video),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input), session.canAddOutput(output) else { return false }
        session.beginConfiguration()
        session.sessionPreset = .photo
        session.addInput(input)
        session.addOutput(output)
        session.commitConfiguration()
        return true
    }

    func stop() {
        queue.async { if self.session.isRunning { self.session.stopRunning() } }
    }

    func takePhoto(orientation: UIInterfaceOrientation, complete: @escaping @Sendable (Data?) -> Void) {
        queue.async {
            guard self.session.isRunning, self.output.availablePhotoCodecTypes.contains(.jpeg) else {
                complete(nil); return
            }
            applyCaptureOrientation(orientation, to: self.output.connection(with: .video))
            let settings = AVCapturePhotoSettings(format: [AVVideoCodecKey: AVVideoCodecType.jpeg])
            let handler = PhotoDelegate { [weak self] bytes in
                complete(bytes)
                self?.queue.async { [weak self] in self?.photoDelegate = nil }
            }
            self.photoDelegate = handler
            self.output.capturePhoto(with: settings, delegate: handler)
        }
    }

    private final class PhotoDelegate: NSObject, AVCapturePhotoCaptureDelegate {
        var data: Data?
        let complete: (Data?) -> Void
        init(_ complete: @escaping (Data?) -> Void) { self.complete = complete }

        func photoOutput(_ output: AVCapturePhotoOutput, didFinishProcessingPhoto photo: AVCapturePhoto, error: Error?) {
            if error == nil { data = photo.fileDataRepresentation() }
        }

        func photoOutput(_ output: AVCapturePhotoOutput, didFinishCaptureFor resolvedSettings: AVCaptureResolvedPhotoSettings,
                         error: Error?) {
            complete(error == nil ? data : nil)
        }
    }
}

private struct CapturePreview: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> Preview {
        let view = Preview()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: Preview, context: Context) {}

    final class Preview: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }

        override func layoutSubviews() {
            super.layoutSubviews()
            applyCaptureOrientation(window?.windowScene?.interfaceOrientation ?? .portrait, to: previewLayer.connection)
        }
    }
}

func applyCaptureOrientation(_ orientation: UIInterfaceOrientation, to connection: AVCaptureConnection?) {
    guard let connection else { return }
    if #available(iOS 17.0, *) {
        let angle: CGFloat
        switch orientation {
        case .portraitUpsideDown: angle = 270
        case .landscapeLeft: angle = 180
        case .landscapeRight: angle = 0
        default: angle = 90
        }
        if connection.isVideoRotationAngleSupported(angle) { connection.videoRotationAngle = angle }
    } else if connection.isVideoOrientationSupported {
        connection.videoOrientation = AVCaptureVideoOrientation(rawValue: orientation.rawValue) ?? .portrait
    }
}
