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

For automatic signing with your developer team:

```bash
OMNI_IOS_TEAM_ID=YOURTEAMID \
OMNI_IOS_ALLOW_PROVISIONING_UPDATES=1 \
npm run package:ios:signed
```

For manual signing:

```bash
OMNI_IOS_TEAM_ID=YOURTEAMID \
OMNI_IOS_BUNDLE_ID=your.unique.bundle.id \
OMNI_IOS_SIGNING_IDENTITY="Apple Distribution: Your Name (YOURTEAMID)" \
OMNI_IOS_PROVISIONING_PROFILE="Your Ad Hoc Profile" \
npm run package:ios:signed
```

Use a certificate, App ID, and provisioning profile appropriate to your distribution method and devices. Keep signing credentials and profiles outside the repository.

## Connection and client behavior

Open **Settings → Phone companion** in Studio, allow phones on the trusted local network, and enter the complete displayed address and one-time code in the app. The pairing token is stored in Keychain. LAN requests use HTTPS pinned to the certificate carried in the address; HTTP is limited to loopback.

The client uses response schema 1 and protocol 2. It checks each chat event against the active brain, turn, and sequence. A stream interrupted before its terminal receipt remains unconfirmed. Queued messages remain available after Stop or an interruption.

**Learn** uploads source material, including ZIP and `.skill` bundles, to Studio. Tool approvals, structured questions, Steer, and suspended-turn Resume are handled in Studio. Back or swipe-back returns to the connection overview with the shared session retained.

## Test fixtures

The retained suites live under [`tests/mobile/ios/`](../../tests/mobile/ios/):

- `contracts/CompanionContractChecks.swift` exercises the client and view model with an inert gateway and in-memory preferences. It can run with the macOS Swift SDK without writing Keychain credentials.
- `contracts/CompanionProtocolSmoke.swift` exercises URLSession against the local deterministic gateway.
- `unit/` and `ui/` contain the Xcode project's unit and UI tests, which require the iOS SDK and simulator. The existing scheme still includes both test targets.

Host Swift and fixture checks cover client contracts. They do not build an iOS package or demonstrate model learning.
