# Ordinary App sensory learning and current-ACK audit

This extends the text admission boundary in `native-app-observation.md`.
The source uses the same brain; no foreign model, generated caption, textual
base64 representation, hidden persona, selector optimizer or corpus training
is introduced. Broad trained capability remains a separate acceptance task.

## Actual path

Every reviewed block retains its original position and full record/data hash.
Text and inline text resources use the existing VSA activity path. Supported
inline image/audio bodies—including typed resource blobs—use the bounded
decoders in `mcp_sampling_media.py`, actual
`modalities.perception_embedding`, and the brain's ternary sensory lift. GIF
frames and complete audio samples traverse admitted windows; there is no
ten-second audio truncation. MIME/container/signature, decoded pixel/forward
scratch, RAM-first/spill/codec and cancellation checks remain in force.

Ordered windows enter one compensated, position-bound VSA accumulator. After
all sources complete, one real `_admit_sensory_embedding` applies packed
neural assembly/contact learning, STDP, working activity, automatic settling
and replay. Connected regional observation and root publication share a
`ConnectedExperienceTransaction`, releasing derived-store locks with
`prepare_publication` before the same atomic root save. Root/regional failure
fences the warm owner; it cannot resume from partially admitted activity.

Resource links encode only their literal reviewed reference metadata and are
marked `fetched=false`. No linked contents are implicitly fetched. Unsupported
binary bodies reject explicitly instead of being dropped or called learned.
Mixed/media-only App chat follow-ups remain explicitly unsupported: an already
applied observation/audit must stay visible even if no follow-up can run.

## Durable custody and cancellation

The native head has an optional constant-size `content.summary` and
`content.audit` descriptor. Pure text head hashes stay unchanged. Detailed
ordered receipts stream to one content-addressed JSONL ACK file, with source
SHA/byte/window/sample coverage, never raw media or captions. The file is
finalized before mutation and referenced by the same atomic head publication.

Main verifies/copies that raw audit into its immutable store before host ACK.
Every next claim, including a new stream or superseded record, must provide
the exact `previousAuditArchivedSha256`. Missing/mismatched archival proof
backpressures before decoding, learning or cleanup. An exact duplicate returns
the existing audit without decoder or learning execution. Only after the next
root commit may the exact verified previous file be removed.

Native snapshot sizing/copy and cold Load preserve/verify the active audit;
main owns corresponding fork/export/import/recovery/full-merge closure hooks.
Original source ownership is not rewritten on copies. Missing or corrupt
current files fail integrity, not as permission to relearn an applied record.

Reading is cooperatively cancellable through the exact active request and
temporary activity pager. Pre-mutation cancellation returns `-32800` with
`learningApplied=false` and leaves the owner resident. Once mutation starts,
atomic publication settles before its receipt is returned. Unknown publication
returns `committed=null`, not a claim that nothing happened; its possible ACK
file is retained. Confirmed publication with a missing audit reports applied
state requiring audit repair. Both fence/release the warm owner; no implicit
Load or automatic replay follows.

## Loaded-owner integration

- `Worker._get` defaults to `allow_load=False`; the App bridge does not opt into
  Load. A fenced or missing owner cannot be recreated by an observation.
- `EngineSupervisor.loadedAppObservationRequest` uses the existing serial loaded
  child, validates it again after queue admission, and does not start a worker.
- `McpAppObservationDelivery` archives and validates the current detailed audit
  before host ACK. A successful late published receipt is retained even when
  its warm native owner must be released. Release results and correlated
  `-32031` errors invalidate that owner's host admission and suspend its MCP
  handles. No automatic relearning or follow-up uses the released owner.

These source contracts do not establish trained sensory understanding or
interoperability with every external App.
