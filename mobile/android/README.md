# Omni AGI Android companion

Chat with your Studio brain from an Android device. The companion supports streamed replies, earlier history, queued messages, Stop, and file learning.

For everyday setup, follow the [pairing and companion guide](../../docs/v2/mobile-companions.md).

## Build from source

Install JDK 17 and Android SDK 35. From this directory:

```sh
./gradlew :app:testDebugUnitTest :app:assembleDebug
```

The debug-signed APK is written to `app/build/outputs/apk/debug/app-debug.apk`.

From the repository root, the equivalent commands are:

```sh
npm run test:android
npm run package:android:debug
```

## Connect during development

In Studio, open **Settings → Phone companion** and choose **Pair a phone**.

- An Android emulator reaches the host through `10.0.2.2`; use the displayed emulator address.
- A physical phone needs **Allow phones on this trusted local network** enabled. Copy the complete HTTPS address, including its certificate pin after `#`.
- Enter the one-time code before it expires.

The app stores its pairing token in Android private preferences. Studio retains a digest of the token. Revocation is available in Studio's **Paired devices** list.

## Protocol

The client uses response schema 1 and companion protocol 2. Chat frames must match the active brain and turn and carry increasing sequence numbers. A terminal receipt completes the stream; a connection loss without one leaves the turn unconfirmed.

History uses the returned `beforeSequence` cursor. Empty pages can still have an older cursor because the host ledger also contains actions.

Queue entries belong to their original brain. Stop requests wait for the host's outcome; interrupted or suspended work retains queued text. Back returns to the connection overview with the session retained.

**Learn** uploads selected material through the host learning pipeline. It accepts documents, media, ZIP and `.skill` files and displays warnings returned by Studio. **Attach → Take photo** opens the phone camera; **Attach → Record microphone** records a foreground clip up to 60 seconds with Android permission. Review and attach the original to the current task, or discard it. Attach uploads to Studio without using Learn, changing draft text, or sending the chat turn.

**Live observation** is separate from Attach. Select **Microphone** or **Camera** and confirm working-memory sharing to the selected Studio brain. If Android asks for camera or microphone permission, grant it and choose the live source again. **Screen** uses Android's system picker for each session and shares picture only. Use **Stop live observation**, or leave the foreground chat to stop. Live observation does not send a message, attach a file, or start Learn. Desktop-only actions are listed in the [companion guide](../../docs/v2/mobile-companions.md#actions-to-complete-in-studio).

## Test fixtures

The retained suites live under [`tests/mobile/android/`](../../tests/mobile/android/): JVM tests in `unit/`, emulator/device tests in `instrumented/`, and the gateway contract suite in `ci/`. Gradle uses these source directories for its existing test tasks.

`CompanionProtocolTest` and `CompanionSmokeTest` require the Android SDK and an emulator or device. The local fixture gateway in `../../tests/mobile/android/ci/fake_gateway.py` supplies deterministic protocol responses without running a brain. Its tests cover transport and client behavior; model learning and real-device acceptance are separate checks.

Run the pure gateway contract suite from the repository root:

```sh
python3 -m unittest discover -s tests/mobile/android/ci -p 'test_*.py'
```
