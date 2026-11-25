# Hardware memory and storage planner

Omni sizes a fresh brain from the selected total-device RAM
envelope, with room for runtime, activity and bounded training work. Auto aims
to keep its normal baseline in RAM when competing applications are closed. It
does not choose the largest model merely because some bytes can fit on disk.
Existing learned geometry is never silently resized by runtime settings.

## What the planned native-core count means

This is the number of parameter positions in the proposed initial architecture,
not how much knowledge it has learned. Auto chooses dimensions such as width,
depth, regional connections and memory tables within your selected budget, then
counts the resulting weight and learned-control arrays. It is not a fixed
billion-parameter target, a count of facts, or a one-to-one neuron count.

That initial scaffold is initialized when you create the brain. Training changes
its values, and supported growth can add capacity later. Ultra also checks a
manually bounded storage pool when choosing its initial shape. A displayed
proposal still needs to fit the complete plan; its parameter count alone is not
an admission or a guarantee of capability.

## Auto and manual capacity

Architecture selection and resource configuration are distinct. Auto sizes
within the selected architecture; it does not change Basic, Standard or Ultra
to make a configuration fit. New Builder sessions start with Ultra selected;
you can choose Basic or Standard instead. Saved brains retain their own
architecture. All three are normal choices, without an
experimental opt-in. A selected configuration must still pass its actual
format, ownership, supported-device and resource checks; availability does
not certify unrun full-brain integration or physical-device behavior.

Fresh native width/depth, workspace and context are jointly admitted against
packed weights, actual nonweight state, attention, indexes and working
reserves. These are shape inventories and conservative allocation estimates,
not measured intelligence or a guarantee of neural tokens per second.
Optional small-kernel profiling does not gate Build or set a hidden TPS ceiling.

The recommendation comes from total RAM and measured memory/storage properties,
not transient free RAM while another application is busy. Current pressure can
produce a close-other-programs warning or a recoverable pause; it does not shrink
the chosen baseline or its learned parameter tables.

Auto recommends a relatively larger share of safely available RAM on smaller
devices and a smaller share on larger devices, leaving useful speed headroom.
The current capacity curve ranges from about 75% at 8 GiB or less to about 30%
at 64 GiB or more; measured slow storage can adjust the intermediate choices.
These percentages apply after the device-aware OS reserve, not to all physical
RAM. Manual allocation remains available from 30% to 100% of that safe pool.
Unknown device capacity is not guessed from a tier name.

New Auto and Extended plans require a selected working window of at least
2,048 tokens, not merely a theoretical maximum above that floor. Auto
calculates a suitable larger target when resources allow, rather than imposing
different minimums for hardware labels. If the selected window cannot fit,
the plan must be reviewed instead of silently increasing its allocation.
An authenticated older saved brain can retain its existing smaller window
during recovery; this does not authorize shrinking retained in-use context or
silently changing learned geometry.

Auto selects the resident working region. Extended and manual settings can use
the designated pool with a visible slowdown estimate. Manual context maximum
comes from physical RAM, indexes and reserved storage rather than a fixed
32,768 or 4-million ceiling. Cold attention really can page: exact tiled causal
computation preserves the logical window instead of calling truncated history
extended context. Resident token/metadata and live execution minima still have
to fit. Bigger context is not automatically better or faster.

Packed signs are not the entire connection-state inventory. The new Standard
runtime accounts for its native16 per-connection strength/plasticity fields;
Ultra accounts for its 26-level strengths, resistance and other owned state.
Older saved descriptors retain their recorded encoding. Activations, controls,
timing, eligibility and update scratch are accounted separately. Two-bit sign
packing is not a claim that the entire model or process is physically 1.58-bit.
Basic uses bit-contiguous 203-bit groups of 128 ternary values with shared
positive FP16 scales; padding, scales and other state are additional storage.
It has no per-connection strength or resistance stream. No full floating
cortical master or packed-weight Adam mirror is budgeted for the new native
paths. See the [model card](MODEL_CARD.md#weight-representation-and-storage)
for complete encoding overhead and verification boundaries.

## RAM usage ceiling

The chosen RAM share is a ceiling, not a promise to fill that amount and not
physical page pinning. OS compression and cold drive spill remain permitted.
OS swap does not enlarge the selected allocation or remove live-state minima.
Auto no longer raises its allowance simply because a new allocation asks for
more memory. Runtime resource updates preserve learned shapes and refresh the
real core/activity pager policy.

Saved brains and same-architecture merges are sized from their actual retained
owners and current layout, not from a fresh preset. Runtime RAM, context and
spill changes must preserve that learned state and the context still in use.

The trusted launcher supplies the app-family owner. Admission uses measured
managed-family RSS, a current-worker footprint floor and projected next
allocation bytes. Desktop/renderer/GPU helpers, neural/inspection workers and
managed codec descendants are included; unrelated user applications are not.
Shared pages may be conservatively counted more than once. Family reads are
bounded and cached for at most one second; sampling age and duration remain
visible. Unknown usage is not treated as zero. Warm operations reclaim and
recheck, or pause when unavoidable live state still cannot fit.

This is sampled cooperative admission, not hard OS RSS isolation or an atomic
cross-process allocation reservation. Native allocators and concurrent activity
can change residency between samples. Standalone CLI covers itself and children;
cross-rank CLI accounting needs a trusted common owner supplied by its launcher,
not an inferred terminal/SSH ancestor.

## Designated storage and reserves

The **Brain storage budget** is entered and displayed in decimal GB
(1 GB = 1,000,000,000 bytes). Fractional values are supported. Its slider reaches
the exact measured available capacity, including a partial final GB; opening an
existing budget does not round its byte limit upward. Required files, scratch,
and checkpoints still have to fit inside the chosen budget.

The budget number follows the slider live, with GB beside the value. Its new
plan is checked when you release the slider (or release a slider key), not on
every movement. Previous statistics remain visible and are marked as previous
while updates run. Create and Apply stay blocked while a slider draft or a
new check is pending. Typing a budget retains the normal input preflight.

Context sliders retain their editing range while a same-resource request is
recalculated, rather than snapping back to a one-token range. That range is
only a display aid: Create and Apply still require the fresh matching plan.
Choosing a manual context first checks the normal resident-core placement;
paging is considered only when needed. A context-only edit does not implicitly
change the learned workspace size.

Every identity shares the largest required pool reservation; quotas are not
summed as separate empty allocations. There is no fixed leftover-disk floor;
an explicitly selected reserve is separate from actual write requirements and
from the adaptive OS RAM reserve. Model/current/origin/candidate copies, growth,
training scratch and the selected cold backing all participate in preflight.

Selected source files already occupying disk are reported, not subtracted from
free space twice. An Auto pool grows to the admitted obligation; a too-small
manual pool reports its actual blocker instead of selecting a tiny model to
conceal it. Free space is rechecked before durable publication and during long
work. A pool is not a guarantee against unrelated future disk consumption.

## Training and hot state

Resource-derived physical microbatches and accumulation preserve requested
logical work and actual labelled targets. Committed source/window cursors are
bound to source identity and policy. Failed windows remain uncommitted; decoder
or allocation failure never means complete traversal or a silently skipped row.

The configured logical optimizer target is
`train_batch_size * gradient_accumulation`. For an explicitly selected four-row
physical start, `4 → 2 → 1` is one possible safe retry order, not an Auto parallel
ceiling. Dataset ingestion retains its default cadence of 512 committed source records
and the final partial group; publication binds actual committed coverage/state.
Physical batching and checkpoint cadence do not shorten the requested dataset.

Packed core owners and activity pages keep hot state in admitted RAM and use
private cold storage when necessary. Sparse recall/frontier, idle queries and
inspection use bounded pages rather than full entity lists. Exact whole-memory
scoring can still require exhaustive work, and weak filesystem identities still
require cryptographic reads. Dirty checkpoints reuse unchanged verified groups.
Rollback journals first-original learned bytes rather than writing an entire
core before every small change; nonweight/resistance baselines remain exact.

## Verification boundary

Arithmetic, injected resource/process, file/storage, typed controller and paging
fixtures verify these mechanisms. Package CI runs health/UI contracts without
creating a brain. Full native training, actual large-device performance,
parameter-only recall, intelligible speech and beneficial recursive improvements
remain separate qualification. See the current
[device resource reference](v2/device-resources.md).
