# Omni AGI Companion for iPhone and iPad

Use your Studio brain from a native SwiftUI app. The companion supports streamed chat, earlier history, message queues, Stop requests, and file learning.

Follow the [companion guide](../../docs/v2/mobile-companions.md) to pair a device, use the controls, and troubleshoot a connection.

## Development requirements

Use macOS with a full Xcode installation and the required iOS SDK. Command Line Tools alone cannot build or run the iOS app.

Select Xcode and accept its license if your installation requires it:

```bash
sudo xcodebuild -license accept
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
```

From the repository root:

```bash
npm run test:ios
npm run package:ios:simulator
```

Artifacts are written beneath `release/mobile/`.

## Install on a physical device

A physical iPhone or iPad requires Apple signing and provisioning. An unsigned IPA can be inspected or signed later but cannot be installed directly.

Provision the main App ID and its `.screenbroadcast` extension App ID in the same developer team. Enable App Groups for both with `group.<main-bundle-id>.screenbroadcast`. The default main App ID is `ai.omniagi.companion`; set `OMNI_IOS_BUNDLE_ID` for your own identifier. The extension ID and App Group derive from that setting.

The IPA package check verifies that it embeds the ReplayKit extension and that both bundle declarations use the same App Group. The signed package command also checks the staged signatures and compares the actual entitlements for both bundles. These checks do not replace an installed signed-device test.

For automatic signing with your developer team:

```bash
OMNI_IOS_TEAM_ID=YOURTEAMID \
OMNI_IOS_BUNDLE_ID=your.unique.bundle.id \
OMNI_IOS_ALLOW_PROVISIONING_UPDATES=1 \
npm run package:ios:signed
```

For manual signing:

```bash
OMNI_IOS_TEAM_ID=YOURTEAMID \
OMNI_IOS_BUNDLE_ID=your.unique.bundle.id \
OMNI_IOS_SIGNING_IDENTITY="Apple Distribution: Your Name (YOURTEAMID)" \
OMNI_IOS_PROVISIONING_PROFILE="Your Companion Ad Hoc Profile" \
OMNI_IOS_BROADCAST_PROVISIONING_PROFILE="Your Broadcast Ad Hoc Profile" \
npm run package:ios:signed
```

Use a certificate, App ID, and provisioning profile appropriate to your distribution method and devices. Keep signing credentials and profiles outside the repository.

## Connection and client behavior

Open **Settings → Phone companion** in Studio, allow phones on the trusted local network, and enter the complete displayed address and one-time code in the app. The pairing token is stored in Keychain. LAN requests use HTTPS pinned to the certificate carried in the address; HTTP is limited to loopback.

The client uses response schema 1 and protocol 2. It checks each chat event against the active brain, turn, and sequence. A stream interrupted before its terminal receipt remains unconfirmed. Queued messages remain available after Stop or an interruption.

**Learn** uploads source material, including ZIP and `.skill` bundles, to Studio. Tool approvals, structured questions, Steer, and suspended-turn Resume are handled in Studio. Back or swipe-back returns to the connection overview with the shared session retained.

Use the composer’s paperclip to take a photo or record a microphone clip up to 60 seconds. iOS asks for access before capture; an active capture stops if the app leaves the foreground. Review and attach the original to the current task, or discard it. Attach uploads to Studio without using Learn, editing the draft, or sending the chat turn.

**Live observation** is separate from Attach. Select **Microphone** or **Camera** and confirm working-memory sharing to the selected Studio brain. If iOS asks for a camera or microphone permission, grant it and choose the live source again. **App screen** uses the system recorder on supported devices to share only this companion app's picture, not other apps or audio. Use **Stop live**, or leave the chat or foreground to stop. Live observation does not send a message, attach a file, or start Learn.

**Full device screen** is separate: confirm the display scope, tap the iOS broadcast button, then choose **Start Broadcast**. It can share other apps and visible notifications after you leave the companion foreground. Stop from the iOS sharing indicator or **Stop live**. Leaving chat, changing brains, or disconnecting ends it; a stale or interrupted broadcast must be started again. This mode sends at most one small still image per second for up to 15 minutes; it shares no microphone or app audio and does not save a recording. It requires the device's provisioned broadcast extension and is unavailable in the simulator.

## Test fixtures

The retained suites live under [`tests/mobile/ios/`](../../tests/mobile/ios/):

- `contracts/CompanionContractChecks.swift` exercises the client and view model with an inert gateway and in-memory preferences. It can run with the macOS Swift SDK without writing Keychain credentials.
- `contracts/CompanionLiveObservationChecks.swift` uses synthetic frames to check a working-memory receipt, PCM encoding, one-frame backpressure, and late-start cleanup. It does not invoke the phone's sensors.
- `contracts/CompanionScreenBroadcastChecks.swift` checks the local one-use handoff, exact scoped HTTP requests, and revocation with no screen or network access. Studio's loopback tests also cover Stop before the claim receipt arrives. A signed iPhone or iPad test is still needed to verify Apple's picker, background delivery, and system stop.
- `contracts/CompanionProtocolSmoke.swift` exercises URLSession against the local deterministic gateway.
- `unit/` and `ui/` contain the Xcode project's unit and UI tests, which require the iOS SDK and simulator. The existing scheme still includes both test targets.

Host Swift and fixture checks cover client contracts. They do not build an iOS package or demonstrate model learning.
