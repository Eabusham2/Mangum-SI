# Call: camera and screen

## User contract

Camera/screen sharing sits inside the top-level
Call beside the conversation; it is not a separate exposed Live Perception
mode. Voice controls and audio routing remain separately owned.

- Opening Call, expanding Advanced, loading an instance, or switching an
  instance does not request a source. Start is explicit and requires Load.
- Camera and Screen are separate choices. Stream sends admitted continuous
  frames; Snapshots keeps the source and local preview but starts no continuous
  packet timer. In Snapshots, only audited user/brain snapshot requests submit
  visual frames. It is not a second neural model or a prompt injection path.
- The muted preview borrows the capture handle's **existing** MediaStream. It
  never calls getUserMedia/getDisplayMedia itself or stops tracks when merely
  hidden. Collapsing Call preserves the mounted controller and session.
- Native/current/custom snapshot sizes, burst count and interval remain
  available in Advanced. The displayed still is the latest **actually
  accepted** frame, not a fabricated placeholder, extra capture, entire retained
  burst, or claim that native learning succeeded. Its object URL is revoked on
  replacement, Stop/Unload, identity change and view disposal.
- Stop ends source ownership, not learned state. Cancelling a pending permission
  request invalidates its result; a late granted stream is immediately closed
  and cannot open a neural session. A host close failure releases the local
  device and shows an error; a second explicit Stop retries host closure before
  another source can start. No successful closure is invented.
- Host session closure, external track end, Unload and panel/identity disposal
  release the owner, listeners, local preview and latest still. Returning from
  Unload requires another explicit source Start. Preview detachment alone does
  not stop a still-owned capture.

## Device-derived planning, not a product resolution ceiling

`planLivePerception` still uses the actual hardware profile, available measured
token/copy/transport rates and source-native capabilities. Auto/Motion/Balanced/
Detail have different resource allocation; explicit dimensions/FPS retain
native/resource validation. Native snapshots retain native dimensions by
spacing frames farther apart when necessary; custom requests report their
actual resource/source-bounded dimensions. The driver may negotiate less than
its advertised maxima; the UI displays actual settings, not the requested ideal.

Measured inputs survive source negotiation, and the actual negotiated plan
reaches the controller and UI. Motion/Detail changes replan from the same
native and measured resource envelope. Explicit dimensions and frame-rate
requests are validated against that envelope.

There is no fixed 720p/10-FPS or 320p product maximum. The 320×180/1-FPS branch
is a resource fallback. Tier defaults apply before source and measurement
evidence is available; they are not a measured performance guarantee.

## Implementation

- `LivePerceptionPanel.tsx`: keyed per-instance owner, explicit runtime gate,
  Camera/Screen and Stream/Snapshots choices, visible Stop, compact Advanced.
- `LiveCapturePreview.tsx` / `capturePreviewOwnership.ts`: borrowed video view,
  accepted still URL lifetime, stale play-error suppression and no track-stop
  authority in the view. Primitive effect dependencies avoid reacquiring a
  source for an unrelated brain document update.
- `livePerceptionController.ts`: pending-permission fencing, idempotent owner
  close, track-ended subscription, accepted-only still publication, host-close
  cleanup, original measurement preservation and actual negotiated plan.
- `cameraScreenPanel.css`: narrow reflow, focus indicators, source/quality
  states, readable light warning text and a non-disappearing primary hover.

## Preview and capture limits

- A custom capture adapter that cannot expose its existing MediaStream reports
  preview unavailable. Still preview supports accepted JPEG/PNG/WebP only.
- Local autoplay or decoder setup can fail; the error remains visible while
  Stop closes the source.
- Planning uses reported profile measurements and per-packet host resource
  admission. It does not promise an optimal frame rate under every external
  workload or continuous thermal sensing on every device.
- Capture availability and permission behavior depend on the operating system,
  source device and installed app.
