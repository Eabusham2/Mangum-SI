# Exact prefix and pure-feature reuse

Basic, Standard and Ultra can share compatible prompts' pure workspace and
decoder-block work between fresh Best Work candidates and later requests.
Each candidate keeps its own append cursor and recurrent working statistics.
Expert routing, normalization, language readout, sampling, actions and learning
still execute normally. A checkpoint contains pre-expert activity and exact KV
pages, never a chosen token, generated answer or alternate model.

This is automatic within supported work. It adds no UI switch, changes no
semantic context limit and changes no ternary representation or strengths.
Supported original requests can restore an admitted disk checkpoint when the
existing disk-offload/spill permissions allow it. Unsupported controls and
routes retain their original computation and callback schedule.

## Current supported path

The current factories retain the original `OmniDecoder` shell and their actual
native learned owners. A real Best Work wave with fresh cached-mode requests
can reuse work between candidates, or restore existing disk work for a single
original request. `native_prefix_wave` permits reuse only on the original
serialized CPU owner. The exact original forward-request and invocation
identities are required; cloned calibration requests and concurrent workers
cannot consume the bank. The scope spans the current `chat` or `resume_chat`
call and closes on return or exception. A separately admitted per-brain disk
bank may retain compatible pure checkpoints across requests. There is no
global or cross-brain prompt/answer cache.

The ordinary generator additionally has its own live forward capability,
issued only inside the canonical loop's actual `ordinary_cached` closure for
the fresh initial prefix. It is not a manufactured `NativeForwardRequest`.
Basic's genuine no-frame loop is bound directly; Standard/Ultra retain their
existing actual invocation frames and typed trials. The capability ends
before sampling, activity/publication callbacks and generator yields. Resume,
shifted/exact-memory windows, private trials and incremental caches keep their
original paths. Whole-prefix roots retain the 32-token eligibility floor;
connected leaf stages use their existing measured complete-cost guards.

This ordinary subset accepts only native default-no-cancellation or exact
`threading.Event.is_set` reads, including the pager's inherited callback.
Opaque/effectful control callbacks and requested native output observations
force original computation. In particular, the current Worker's main chat
supplies `chat_control_tick`; `brain.chat` wraps that in `checked_cancel` to
service controls and pressure. That main-chat path remains original rather
than skipping or replaying those calls. Existing staged Best Work support
remains available, and Auto consumers that bypass `ordinary_cached` are
unchanged. No learning/save policy is altered to manufacture cache matches.

Basic reuses its pre-expert last feature and running sufficient statistics in
`_generation_step_bounded`. Standard's existing regional `generation_step`
and Ultra's existing bounded loop use a paged bank of every original chunk's
post-block hidden values, plus Standard context or Ultra feedback. On a hit,
the original chunk cuts and ordered partial sums are retained, causal experts
run again, and the CURRENT actual regional/cortical trial consumes the exact
feature inputs. Its history, branch compartments, source chronology and
once-only selected-result commit are not copied from another candidate.

Unmerged Basic/Standard/Ultra CPU roots use whole-prefix banks. Connected
flat or nested CPU roots additionally use per-leaf pure-stage banks, with the
same original-request and per-brain persistent ownership requirements.
Unknown plugin prefix operators, unsupported accelerator/manual placement
and layer-loop state keep ordinary execution.
No cached/uncached arithmetic is
exchanged. A changed cue, position, source proof or partial tail requires
normal recomputation. Broader accelerator prefix reuse remains separate work. Typed
regional/cortical transitions are never skipped.

### Original staged MPS subset

Unmerged Standard/Ultra additionally have a request-local MPS bank. Original
GPU arithmetic and every current expert/regional/cortical/readout/sampling
operation remain on their existing paths. Host-paged data is exact cache-byte
transport, not CPU neural arithmetic. Standard uses its actual prepaid native
source reader/fences and physical RCC admission; Ultra requires its actual
owned activity/allocator/device tensor family. Storage/view lifetimes retain
their current RAM/device custody. No MPS response or context cap is introduced.

Automatic timing election requires the actual original serial stdio Worker
dispatch, exact loaded brain/request/thread and canonical control/worker code.
The worker must have no unaccountable third-party native activation, inline
jobs or unknown Python submitters; its actual reader/reporter are checked.
Domain/source read fences alone are not treated as exclusive GPU-queue proof.
Direct-library calls or unknown/custom execution retain ordinary math. Native
packed/Metal kernel compilation does not count as third-party activation.

Native Event timings use the qualified Torch build's own completed elapsed
operation, fresh pairs and no double consumption through an extra Event
synchronize. Known empty cue setup is never recorded as GPU compute. Event,
source/queue checking, readback, snapshot, restore and retirement costs enter
the existing conservative benefit gate; lost release ACKs retain the actual
marker lease for retry. Unknown timing builds/protocols keep original work.
Basic GPU, ordinary-generator MPS, connected MPS, signed GPU disk/radix state,
CUDA/HIP and other accelerators are not covered by this subset.

The disk bank uses the existing authenticated safe Store, page codecs and RCC
RAM/storage leases, only when existing disk-offload/spill permissions allow it.
Its bounded radix index chooses the longest compatible completed chunk cut.
Signed leaves can carry up to sixteen digest-only links to earlier cuts.
An authenticated reopen hydrates these links in the current live bank;
matching requests walk the compressed branches, while unindexed or legacy
longer cuts retain exact filename lookup. A link never grants read access to
another leaf: each selected Store still needs its own current signed proof.
An intermediate logarithmic checkpoint ladder uses already computed complete
cuts, without another forward. A formerly partial last chunk is never stretched
into a different arithmetic cut: a compatible earlier full cut is used and the
new tail is computed normally. Standard/Ultra replay each stored pure chunk
through the CURRENT trial, then compute the original tail chunks; current
causal experts, history transitions and once-only commit still run.

Cross-process disk adoption additionally requires an opaque checkpoint anchor
issued only by the complete verified save/load path AND a Main-launched
worker's installation-private signer. The exact source generation, full exact
runtime implementation seal, numerical controls, cue, positions/cuts, token
identity and immutable Store pointer are authenticated. Matching cache JSON,
CURRENT, imported archives or a speed-profile hint cannot issue authority.
Learning invalidates the clean anchor; it is never frozen to preserve a cache.
The versioned persistent full-prefix codec stores authenticated input/cue
digests, not reconstructible token-ID or cue-value proof copies. Request-local
RAM comparisons still use exact bytes. Derived features/KV remain private
numerical data and are never an input to automatic learning or history replay.

Connected banks store only a leaf workspace or one decoder block's pure
input-to-output/KV transition. Every actual temporal/recall `condition`,
workspace and cortical exchange, nested-child generation, expert call and
current typed regional/cortical trial still runs. In particular, a nested
child's already corticalized output is not cached as a parent result. Each
downstream pure block compares its actual intermediate input and complete
before-KV bytes with the natural reference, including current root route,
original request/frame, source/cue, numerical controls and learned identity.
The existing Standard cohort `push`, `finish` and atomic selected-result
publication are untouched. There is no copying of pending trial authority or
temporal state.

## Match and ownership rules

A hit requires exact token IDs for the entire prefix, the existing generation
signature, cue storage/version, original owner and RAM policy, cache/pager
identity, positions and geometry, tile size, callable identities, current
thread/precision controls and fresh-attention boundary. Hooks, instance
overrides, unknown operators, training, inference tensors without mutation
identity, experimental extra-expert sampling and active unlearning fences
retain ordinary execution. Known native operator controls such as epsilon,
workspace iterations, RoPE settings and Nap's active receiving paths are
bound too. A matching suffix alone is not eligible. Input/cue versions and
the learned-state signature are checked again after optional callbacks. Cue
proofs compare actual bytes, including signed zero, not only float equality.

Canonical pure operator callables and code identities are recorded at source
definition boundaries, not learned from first use. Unknown operators, class
method replacement, in-place `__code__` changes, active backend-extension or
Torch dispatch/function/autocast scopes and global/module hooks keep ordinary
execution. Requested default observations are permitted only under the actual
private wrapper's observation suppression; custom output observers are not
assumed to honor it. Collecting Basic learning Steps retain their original role
callbacks and are not cached.

Native definition-time records also bind transitive global helpers, autograd
functions, original aliases, defaults and closure identities before backend
activation. Changing a native helper before the first prefix capture is not
accepted as a new pure implementation. Missing module records and opaque
default/cell values retain original work. This proof uses weak callable and
class identities plus original-code/literal tokens, not retained input,
default-value or changed-code objects. Metadata inspection refuses opaque
containers and avoids their getters, truthiness, equality and iteration.

Python profile/trace callbacks and PEP669 monitoring also keep original work.
The official read-only queries check every global mask and every LOCAL mask
on the actual skipped methods, helper/nested code and original caller code,
across all six tool slots. A freed tool ID is not assumed clear. Distinct code
objects are checked separately even when their bytecode compares equal; the
clear result is never cached. MPS timing additionally checks its Event/marker
and pinned stdio/reader/reporter code and future-thread profile/trace hooks.
The actual pager, admission policy and device-manager helper code is checked
too, without invoking custom owner dictionary getters. Unknown interpreter
queries, retired helper closures or code inventory retain ordinary execution.

The code inventory contains only immutable code and weak lookup witnesses,
not prompt/neural values. Up to four distinct connected-leaf code graphs are
separately admitted through the current request's RAM policy, in pages no
larger than 1 MiB. An inventory starts with 2 MiB and can grow to 4 MiB only
after admitting each additional page; the entire owner stays within 8 MiB.
This accommodates Standard after Basic helper definitions have also loaded.
Changed existing
helpers are not re-blessed as pure. Refusal and pressure retire this optional
metadata; only a successfully audited code-only inventory can survive normal
request completion as described below. Failed release ACKs retain custody.
Its admission/proof and final release costs enter the complete-overhead gate.

Successful, audited code-only inventories can remain admitted on the SAME
real ResourcePolicy between requests. Exclusive checkout binds the original
weak Thread object and ident; it does not retain the request, decoder, inputs,
cue, default values or learned owners. Fresh callbacks, numerical controls
and original code/source witnesses are still checked. Unsafe, incomplete or
refused inventories close normally instead of being parked. An original
source mismatch is not cleared and re-blessed on the next request.
Parked code entries, function-state code slots and audit memo use weak code
identities: even a transitive helper patched before first capture cannot keep
its personal-text constants alive through this catalog after restoration.
Dead or replaced code declines reuse instead of being reconstituted. Weak
conversion scratch is charged inside the existing admitted graph envelope;
refusal retires the same transient owner.
Non-weak values use a tagged weak-type/value-id witness, preserving the same
exact resolved type identity and value id without retaining a custom class.
Dead/unknown types decline; no referent equality or broad type whitelist is
used. Additional weak-type metadata is admitted within the same graph bound.

This reuses the same original RAM leases and the existing 8 MiB owner bound,
not another allocator or a disk cache. Idle pressure, forget, unload and old
policy replacement retire that custody; an active code-only proof can mark
retirement pending without blocking RCC changes. Failed release ACKs remain
held for retry, and eventual catalog retirement belongs in cost measurements.

Packaged catalogs qualify PyInstaller's relative code filenames through the
actual target module/spec/loader/TOC entry in the same observed executable PYZ
archive, not by appending a filename to a trusted directory or trusting a
source sidecar. This is origin metadata, not a claim that every transitive
helper matches PYZ bytecode or that arbitrary pre-import patches are trusted.
Unknown loaders/layouts remain transient. Ordinary absolute source paths
are compared canonically; explicit `..` traversal is not origin proof.

Original data-only components can retain a `PrefixCodeMetadataOwner` and
activate its same code inventory outside a Brain prefix request. The actual
target pager's policy and original thread must match. It issues no neural,
input, request, cursor or trial authority; callback queries remain fresh.
The same pressure hook retires it, and a failed release remains in that real
policy's cleanup custody. It is not a way to manufacture a prefix request.

The closed Torch wrapper/C-bridge identities are pinned at native source
definition, before the normal Worker's request-time backend activation.
Worker imports `omni_core`, then its brain/model definitions, before entering
serialized dispatch or `run_trusted_backend_request`. This is not an
authentication claim for arbitrary SDK monkeypatches installed before Omni
was imported, or for unknown custom startup/preload environments.
The native macOS memory sampler's changing three-value OS observation is
not mathematical prefix identity. Its original sampler/helpers/code/default
identities remain pinned, and every real RAM admission still refreshes and
checks memory normally. Custom samplers, code/default changes and opaque
sample records keep ordinary execution.

Workspace and KV pages use the existing immutable-page copy-on-write forks.
Raw sufficient statistics and the retained input proof are independent,
resource-admitted copies. Native-storage witnesses retain their promises
until surviving tensor views die. Page-byte proofs verify actual hot bytes or
descriptor-anchored cold files; a corrupted checkpoint is retired and the
original prefix is recomputed. It does not certify modified learned weights.

The Standard/Ultra bank uses immutable saved-activation pages. All fallible
feature restores and independent byte-checked CPU copies complete BEFORE the
new typed trial consumes them. This can need extra RAM; the complete window
is admitted first, and refusal preserves ordinary prefix processing. A
materialized tensor's native-storage witness can outlive the temporary bank
when a legitimate regional contribution retains a view. No full contiguous
context-hidden master or floating learned-weight mirror is introduced.

Optional metadata is bounded; input larger than that optional envelope is
still processed normally in full. Admission refusal drops reuse rather than
introducing another resource pause. The existing allocator-pressure reclaim
and recent-dialogue clear also retire optional prefix checkpoints. A failed
retirement remains charged for cleanup retry and is never eligible for reuse.
No import/export, source search or learning path consumes retired checkpoints.

If a normal RAM admission would pause, the current request may retire only
its optional snapshots, then attempt one fresh pre-allocation admission. The
owner/policy/thread must still match, no ledger write transaction is held,
and no model/world operation is replayed. Snapshot reads/clones instead
refuse, unwind and retire before ordinary work continues. Private features
already borrowed by a current typed trial and surviving native tensor views
retain their normal custody; retirement cannot pretend that memory is free.
An absent cache or a genuine remaining ceiling refusal keeps normal behavior.

Explicit context clear/forget rotates the private persistent-cache epoch and
retires live old-feature handles. Authenticated DELETE-only journals can remove
old source/epoch entries without granting any read/restore authority. Changed
or unknown files preserve evidence and quota custody for safe retry. Ordinary
unload/request completion/pressure closes live handles without revoking durable
entries. Native tensor views remain charged until their actual storage dies.

## Verification scope

Reuse also measures cost; the token-count eligibility floor is not a claim
that copying a tiny prefix is faster. The first natural miss measures only
the pure prefix computation which a hit could actually save. Setup records
source-key checks, admitted copies and page proofs. A real restore records
validation, proof, COW and transfer cleanup, without another model forward.
Capture or capture-plus-restore must beat that observed computation by 3%;
ties, invalid clocks and losing observations decline reuse for the same
source/input-storage/runtime identity for the remainder of this request.
Final checkpoint cleanup is measured too and can retire an apparent win.
Connected pure-stage entries also include replacement and final template
cleanup in their complete-overhead decision; refused stages retire unused
snapshots immediately rather than retaining them until the wave ends.
For Standard/Ultra, timing surrounds only the pure chunk work actually
skipped, not causal experts, partial-sum reductions or regional/cortical steps
which still run. Their source-digest refusal hint also matches equivalent
copies of the same exact typed prefix, without retaining input values.

The refusal hint is one hash/identity tuple and the latest bounded timing
record, not input values, a saved performance profile or execution authority.
Changed source or runtime identity can qualify anew. If the first measured
restore loses, its already completed exact feature result is consumed once
and subsequent matching work uses the ordinary path; the model is not run
again solely to benchmark or discard that correct result. A first probe can
therefore cost time. These observations select execution only, never tokens,
context length, weights, learning or permissions, and one natural observation
does not establish universal fastest performance or statistical confidence.

`tests/engine/test_exact_prefix_reuse.py` uses the actual bounded decoder-loop
body, cache containers, pager and storage-custody components with tiny raw
tensor operators and inert owner/policy metadata. No Brain, decoder neural
constructor, Basic domain, learned projection, training, provider or saved
instance is created or run.

The cases compare exact logits, final neural values, sampler probabilities,
entropy and RNG, verify that expert/readout calls still happen, and show that
matching prefix block work is skipped. They cover independent continuation,
token/cue/learned/thread invalidation, private-state and cold-file tampering,
admission refusal, owner gates, pressure retirement and storage lifetime.
These are tiny-component/source proofs, not trained-brain or sustained
throughput measurements.

`tests/engine/test_prefix_feature_bank.py` additionally uses constructor-free
decoder shells, tiny dense test operators and the existing small native16
regional and packed26 six-role cortical components. It compares ordinary and
reused paths through real history/trial/commit implementations, including
branch identities, all cortical state families and sampler RNG/metrics. It
traces that no Standard activity authority is forked for the bank, and Ultra
performs only the original one trial fork per request. Failure/cancellation
checks retain the original accepted frontier. These tests create no Brain or
full decoder and perform no training, provider call or saved-instance change.

`tests/engine/test_connected_prefix_bank.py` exercises the actual flat and
nested joined generation loops, real `NativeRegion.condition` temporal
triples and `RegionExchange` operations around tiny pure tensor operators and
the existing typed six-role cortical histories. It verifies exact logits,
every cortical state family, source frontier, sampler metrics/RNG, original
call counts, live-condition invalidation, observed-cost refusal and exactly
once fallback. Standard's cohort seam is additionally source-checked without
constructing a Brain or fabricating its registered selection authority; this
is not an execution proof of the full connected-Standard application lifecycle.
The RAM-hook cases use inert admission/ledger controls plus actual storage-view
custody. Synthetic clocks select test paths, not measured device speed claims.

`tests/engine/test_persistent_prefix_reuse.py` covers real Store/page codecs,
cross-request longest-prefix selection, intermediate full cuts, original tail
arithmetic, source changes/corruption/refusal and actual typed Standard/Ultra
trials. Signed tests reopen Store/worker/anchor lifetimes with real private-pipe
authentication, including a new raw decoder and equal new cue storage. The
connected signed tests retain every condition/exchange/cortical call. These
are constructor-free tiny component/authority proofs, not a full Brain save/load,
trained-model benchmark or real accelerator lifecycle test.

`tests/engine/test_ordinary_prefix_invocation.py` exercises the actual ordinary
generator/control/publication bodies with raw inert operators and the same
constructor-free typed regional/cortical components. Original default/Event
loops populate and restore real Store values; a connected ordinary loop keeps
all joined/condition/exchange/cortical calls while restoring pure leaf stages.
It compares exact output tokens, entropies, hidden/history/state values and
checks cleanup before callbacks and yields. Opaque/inherited controls retain
their original poll counts; imported helpers, replaced methods, unrelated
frames, unknown kwargs and direct implementation-only calls cannot issue a
capability. A real Event set during admitted feature materialization stops
before regional trial/history creation or commit and releases that optional
materialization lease. Native forward-request construction is forbidden during these
ordinary checks. These are component/source proofs, not a full Worker/Brain
chat run or a whole-model speed claim.

`tests/engine/test_mps_prefix_feature_bank.py` uses real tiny MPS data,
resource/pager custody, typed Standard/Ultra components and exact source-byte
checks, with CPU native projection forbidden. Positive semantic-path tests
isolate timing election only; they do not fabricate neural/input/Store/RCC
authority or establish a full normal Worker run. Metadata checks cover
third-party/pristine-worker exclusion and lost/interrupted marker cleanup.

`tests/engine/benchmark_mps_prefix_feature_bank.py` measures actual native16
Workspace/DecoderBlock components, not a Brain or full Decoder. A/B/A with
unchanged 512-token cuts at 1024 tokens ×128 width restored identical bytes.
Across two isolated paired cases, the minimum avoided-pure/full-bank-cost
ratio was 2.158×; actual two-component-wave baseline versus first original
forward plus cache/proof/restore/final cleanup improved at least 1.283×.
Smaller tested shapes correctly declined the existing 3% margin. These are
component results, not Worker, typed-cortex or whole-app throughput claims;
those unchanged downstream costs are not silently credited as saved work.
These isolated transport measurements do not include the normal Worker queue
gate or the interpreter/SDK code-inventory guard. The live election charges
those costs; the figures alone do not establish a full guarded-helper speedup.

A later bounded guarded component cut at the same 1024×128 geometry and
512-token cuts included six actual code/observer checks, real metadata RAM
admission, source/read fences, transfers, proof, restore and final metadata
cleanup. CPU copying/reuse lost: its two-component wave took 416.699 ms versus
336.309 ms ordinary (0.807×), and the measured gate declined. The MPS cut kept
identical bytes and passed its complete-cost gate: 914.392 ms ordinary versus
785.843 ms cached (1.164×). The guarded MPS setup included 83.961 ms of cold
metadata/guard work. These are one isolated A/B/A component observations on
the tested Torch2.10/M1 runtime, not confidence bounds, universal winners,
normal Worker provenance, typed-cortex throughput or whole-application speed.
That cut predates the policy-owned weak code catalog and the stricter native
helper-definition checks. It is historical evidence, not a measurement of
those newer guards.

With the newer guards and policy-owned catalog, the fixed 1024×128 CPU case
preserved identical bytes and the same metadata owner across cold and warm
waves. Including final catalog retirement, ordinary work took 638.179 ms
versus 2260.649 ms for the measured cache path (0.282×, a loss). The warm wave
alone also lost: 320.072 ms ordinary versus 346.837 ms cached (0.923×). Cold
capture cost was retained, not relabeled as warmup. The existing cost gate
declined; this is not a CPU speedup.

The matching newer MPS cut preserved identical bytes and the same policy
catalog across cold and warm waves. Including its 1.366 ms final retirement,
ordinary work took 1808.456 ms versus 1583.041 ms cached (1.142×). The warm wave
alone took 904.152 ms ordinary versus 727.407 ms cached (1.243×). Real original
Metal helpers and their source/device fences were used, with no CPU-library
mock. Neural sources, inputs, contexts and results remained on MPS. Only
canonical empty-contact page-ID counters remained on CPU; their identity,
version, bytes and read fences were still checked. The catalog preflight
admitted three MiB within the existing bounds and settled original custody.
Earlier missing-helper/device-assertion refusals were preserved, not treated
as measurements. This is one fixed-geometry isolated component observation,
not a normal Worker, typed-cortex, full-Brain or universal performance claim.

`tests/engine/test_execution_instrumentation.py` uses only official interpreter
metadata, including callbacks that still fire after a tool is freed.
`tests/engine/test_prefix_code_closure.py` checks actual native component code
reachability without constructing any model, external-wrapper hotpatches,
weak ownership, bounded admission and failed-ACK/Stop cleanup. The original
raw-loop checks also prove that profile/trace and local method/helper/caller
callbacks retain original computation with identical outputs. Connected
positive fixtures count only still-live mandatory transitions, without
installing a profiling hook that would correctly forbid reuse.

The exact-input/state boundary is informed by [TensorFold's prefix cache](https://github.com/ashhart/TensorFold/blob/main/zig/src/core/prompt_cache.zig).
Omni's implementation is original and reuses its own page/custody machinery;
no TensorFold source, checkpoint, sampler or inference engine is copied.
