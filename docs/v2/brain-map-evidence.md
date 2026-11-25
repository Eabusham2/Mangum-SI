# Brain Map: exact weighted records and observed activity

## Confirmed source defects corrected

- Cortical request results and selected-module metadata are now keyed to the
  brain, document revision and complete query. A rejected/new request cannot
  retain the prior brain's selection or trits. Cursor recovery stays paged.
- The DOM scroll position resets with a new viewport, not just the virtual-row
  index. Role, bias, strength, resistance, contribution and repeated ordinals
  remain visible in labels/hover evidence.
- A repeated-contact page is storage, not an independently firing projection.
  Its exact forward owner is supplied by the inspection inventory. The actual
  loaded projection describes its output axis and dimension. Embedding,
  projection and convolution viewports are not inferred from filename regexes.
  Unknown/storage-only owners report unavailable instead of available-but-empty.
- Read-only activity captures use independent IDs. Cleanup of an old capture
  cannot disable the newer capture or an unrelated owner. Polls are serialized
  and stale responses are not displayed. Only actual existing forward hooks
  supply values; inspection never creates a neural model.
- Weight coordinates are described as tensor columns/rows. A stored embedding
  or flattened convolution matrix does not justify a generic causal
  input-neuron→output-neuron explanation. Bias links correctly represent a
  constant-one contribution to the indexed output. Selected link codes now
  truthfully report validation, just like selected element codes.
- Known base parameter slots remain visible when repeated contacts exist.
  Allocated repeated-page slots and page counts are reported separately; no
  whole-payload scan is performed to invent a total of live repeated contacts.
  The complete-logical-inventory flag stays false when that total is unknown.
- Malformed selected token boundaries fail explicitly rather than returning an
  empty page with the same continuation offset. Declared idea/token owner
  relationships now list only owners actually present in the inventory.

## Sparse 2D/3D graph seam

`BrainMapSubstrateGraph` reuses the existing graph theme/layout conventions and
accepts only the current real paged node/contact records. It retains every
passed node; page size is an IO/render envelope, not a total model limit.
Independent repeated contacts and self-contact records receive separate curves.
Original neuronal endpoints remain beside assembly/cluster layout aliases.
Aggregate sign counts are shown as aggregates, not as one learned ternary sign.
Hover/focus evidence includes exact reported strength, contribution, plasticity,
stability, eligibility and repeated-contact identity. Missing fields remain
unreported. Off-page endpoints are not connected to made-up nodes.

The 3D placement is a deterministic visualization layout, not anatomical
location, semantic depth or learned importance. Rotation supports pointer drag,
arrow keys and buttons. Geometry does not use activity to invent firing.
Measured activation requires its explicit observed flag. A scalar activation is
not classified as a spike. Recorded spike-event highlighting requires a genuine
event source; current missing synapse events remain unobserved.

The root integration lane mounts this component in `App.tsx`, preserves the
existing paging/filter/zoom controls, and supplies actual native metadata.
Multiple activation-band clusters in one region are not collapsed last-wins or
connected by invented band-to-band pathways.

## New scoped verification only

- `tests/brainMapEvidencePresentation.test.tsx`: **7 cases / 84 ms**
  (793 ms runner). Server-rendered 2D/3D data includes all 173 provided nodes,
  separate repeated/self contacts, exact weighted metadata, stable/orbiting
  geometry, aggregate aliases, no guessed firing, exact descriptor-driven
  cortical ranges, separated repeated capacity and result-key invalidation.
- `tests.engine.test_cortical_viewer_evidence`: **5 cases / 25 ms**. Tiny
  safe-tensor files and non-neural fake owners establish bias endpoint identity,
  link validation, known-base/repeated capacity reporting, invalid-token paging
  rejection and capture-ID/actual-axis behavior.
- The new component/helpers/test and both affected viewer components passed
  scoped TypeScript compilation. A temporary config explicitly supplied this
  repository's Node type roots after the first temporary-config invocation
  could not resolve `node:crypto`; that was not a product source failure.
  Python compilation of the affected inspection/descriptor/pager/worker files
  also passed.

No model constructor, neural forward, initial training, user corpus, device
capture, closed suite, load benchmark, CI or release ran in this slice. These
checks establish source/render-data contracts, not real trained activity,
whole-model latency, screenshot acceptance or all-platform operation.
