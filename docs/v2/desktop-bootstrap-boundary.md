# Desktop preload and renderer startup boundary

The sandboxed preload uses browser `globalThis.crypto.randomUUID` instead of
`node:crypto`; sandboxing and `nodeIntegration: false` remain in place. Missing
desktop IPC must show a startup error rather than synthetic preview identities.
Normal shutdown must not access a destroyed window's `webContents`.

## Complete preload-entry contract

`tests/preloadSandboxEntry.test.ts` bundles the full `src/preload/index.ts`
entry with the installed esbuild in browser/CJS mode. Electron is its only
external import and its only permitted runtime `require`. The entire bundle
executes in a small VM with browser WebCrypto and Electron's main-frame flag,
without Node filesystem, Buffer, crypto imports, or a Node-polyfill fallback.
The host test's WebCrypto object is supplied by its test runtime, not bundled
into the shipped preload.

The cases require main-frame `omni` exposure, typed platform/brain IPC, no eager
work, no raw IPC/process/require exposure, browser UUID generation, listener-
before-subscribe ordering, exact subscription/brain identity, buffered initial
events, revision filtering, cleanup, fresh subsequent identities, and no API
exposure to a subframe. The Electron module and IPC responses are inert test
adapters: this is complete-entry source execution, not a claim that real
Electron context-bridge cloning or the application backend ran in that VM.

## Renderer behavior

The existing desktop `main.tsx` now wraps `App` with `RendererStartupGate`.
Normal startup requires the exposed desktop bridge with callable platform and
brain-list endpoints. A missing or malformed bridge renders a truthful desktop-
connection error and Reload window control. It does not render the synthetic
App branch, create a replacement bridge, or attempt an external service.

A no-bridge design fixture may opt in using the single exact query
`?omni-preview=1`. A working bridge still takes precedence; a malformed partial
bridge cannot use the flag to hide its failure. Duplicate or different values
are refused. This is an explicit no-authority presentation choice, not a
permission, credentials, IPC access, or alternate trusted Studio origin.

Only the existing no-preload `tests/e2e/responsive-main.cjs` helper needed that
query when loading the compiled renderer. The real main-process URL, navigation,
sender/frame checks and media/IPC authority are unchanged. Direct `App` fixtures
remain explicitly isolated no-engine fixtures by construction.

Android uses native Activity/XML and iOS uses native SwiftUI entry points;
their current packaging does not reuse this renderer or asynchronously install
`window.omni`. No companion bootstrap was changed.

## Verification limits

Preload and renderer gate tests use inert IPC adapters. A separate local macOS
run of the compiled source shell with a fresh profile and no preview query
showed the empty real Brain Library, opened the real Identity form, and exited
normally without a destroyed-window alert or surviving app/worker process. No
brain was created or loaded. The unlocked Python environment reported a missing
`jsonschema` dependency, so this verifies shell behavior, not worker health,
neural inference or packaged-platform startup.
