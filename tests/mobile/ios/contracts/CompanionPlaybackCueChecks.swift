// From the repository root, exercise the production value types without Audio/Speech constructors:
// { sed -n '/^struct CompanionSpeechLevelGate {/,/^}/p' mobile/ios/OmniCompanion/VoiceConversation.swift; sed -n '/^struct CompanionPlaybackCueState {/,/^}/p' mobile/ios/OmniCompanion/ForegroundVoiceAudio.swift; sed -n '1,$p' tests/mobile/ios/contracts/CompanionPlaybackCueChecks.swift; } | xcrun swift -
import Foundation

func requireCue(_ condition: Bool, _ message: String) {
    guard condition else { print("FAIL: \(message)"); exit(1) }
}

func measureCue(_ cue: inout CompanionPlaybackCueState, _ rms: Double, frames: Int) {
    for _ in 0..<frames { cue.observe(rms: rms, seconds: 0.05) }
}

var cue = CompanionPlaybackCueState()
measureCue(&cue, 0.006, frames: 6)
measureCue(&cue, 0.065, frames: 6)
requireCue(cue.detected && cue.poll(recognizing: true) == .wait, "A live recognizer owns its detected speech.")
cue.rejectDetectedTranscript()
requireCue(!cue.detected && cue.poll(recognizing: false) == .wait, "The echo's latched cue must not stop playback.")
measureCue(&cue, 0.065, frames: 10)
requireCue(cue.poll(recognizing: false) == .wait, "Continuous rejected audio is not fresh speech.")
measureCue(&cue, 0.006, frames: 4)
measureCue(&cue, 0.065, frames: 1)
measureCue(&cue, 0.006, frames: 4)
requireCue(cue.poll(recognizing: false) == .wait, "Separate short quiet stretches do not rearm the recognizer.")
measureCue(&cue, 0.006, frames: 4)
requireCue(cue.poll(recognizing: false) == .retryRecognition, "Fresh uninterrupted silence permits one recognizer retry.")
requireCue(cue.poll(recognizing: false) == .wait, "The prior cue cannot interrupt while the new recognizer starts.")
measureCue(&cue, 0.065, frames: 9)
requireCue(cue.detected && cue.poll(recognizing: true) == .wait, "Fresh speech can be recognized while playback continues.")
cue.rejectDetectedTranscript()
measureCue(&cue, 0.006, frames: 8)
requireCue(cue.poll(recognizing: false) == .wait, "A second rejected final must not start another recognizer.")
measureCue(&cue, 0.065, frames: 9)
requireCue(cue.poll(recognizing: false) == .interrupt, "A fresh cue can still use the local stop-and-listen fallback.")

var unavailable = CompanionPlaybackCueState()
measureCue(&unavailable, 0.065, frames: 9)
requireCue(unavailable.poll(recognizing: false) == .interrupt, "An unavailable recognizer retains the ordinary local cue.")
print("PASS: rejected iOS playback cue, bounded recognizer rearm, and fresh fallback")
