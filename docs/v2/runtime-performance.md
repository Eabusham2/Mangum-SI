# Native runtime sequencing and resource sampling

## Observed bottleneck

On the development Mac, profiling two tiny native chat fixtures took 177.8
seconds. `ResourcePolicy.status` was called 6,091 times and consumed 161.6
seconds cumulatively. System-memory sampling launched 18,273 commands and
consumed 106.9 seconds; fresh managed-process sampling launched 2,377 process
inventories and consumed 47.5 seconds. These cumulative categories overlap;
they must not be summed as independent elapsed times.

The fixtures used a tiny random native decoder, not the user's training corpus
or a saved trained instance. They test transport and state transitions, not
answer quality.

## Changes and exact boundaries

- Normal talk now streams its first decode. It does not privately finish a
  reply, rescore it, and regenerate it before publishing text. Selected Ponder
  search remains separate.
- Token events carry actual native output-token counts and monotonic measured
  speed, including nonprinting boundary tokens. The renderer does not turn
  output characters into a purported native-token count. It batches metric
  updates with text frames, with a clock update for nonprinting events.
- The direct Darwin sampler calls `host_statistics64` and `sysctlbyname`.
  Available memory is read each time; only API handles, host port and page size
  are cached. The existing available-memory calculation and RAM ceiling remain
  unchanged. Unsupported interfaces retain the old measured fallback.
- An empty repeated-contact range returns without allocating or reserving page
  cursors. Nonempty ranges still use the admitted streaming cursor path.
- Auto selects a backend with available native packed support. Generic Torch
  CUDA/DirectML discovery alone no longer opts every projection into CPU round
  trips. Explicit backend choices retain admitted raw-packed CPU-tile fallback.

Darwin ABI references: [XNU VM statistics declarations](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/vm_statistics.h),
[host statistics revisions](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/mach/host_info.h),
and [read-only memory-status interface](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/kern/kern_memorystatus.c).
The FFI adapter is an original implementation against those interfaces.

## Verification

Four sampler cases passed, including direct real-Mac sampling while subprocess
launches were patched to fail. Two real tiny-model reply fixtures passed:
first-pass streaming/counts and steering after a published prefix without a
second generation. Their combined run with the sampler cases took 57.7 seconds.
This is not a controlled speedup ratio: the earlier measurement included
profiling overhead and the steering fixture was corrected to leave a generation
step after its first complete UTF-8 character.

Eleven packed-runtime/accounting checks passed, including retained floating
weight-mirror detection; two host token-measurement validation cases and the
renderer typecheck passed. A separate empty-contact no-probe case passed.

Fresh managed-family enumeration now uses Darwin `libproc` rather than launching
`ps`. Each sample observes the owned descendant tree twice, verifies parent and
process-start identities, and takes the larger observed RSS per process. Changed
membership, an unreadable process, truncated output, or an observation beyond
one second invalidates the sample; admission pauses. Only the API handle is
cached. Allocation checks still force a fresh sample. Numeric ABI offsets were
checked against the installed Apple SDK `sys/proc_info.h`; no process names,
command lines, or credentials are decoded.

Fourteen native sampler checks and twelve existing managed-RAM-ceiling checks
passed. The real-Mac fixture samples a child and grandchild with subprocess
launching patched to fail, confirms their membership, and excludes the caller.
A current-process-only comparison measured a 0.026 ms median for 30 fresh native
samples and a 16.698 ms median for five old `ps` samples. This is a sampler
comparison, not a claimed full-model speedup or atomic OS snapshot.

Full-size load, generation TPS, peak RAM, long-run latency and packaged
cross-platform performance remain unqualified.

## Verification-cache I/O window, October 7

An actual connected-load stack showed repeated proof-cache transaction closes
inside `_verified_forward_from_staging`. Each last SQLite close checkpoints
the WAL. A bounded `proof_io_window` now keeps one idle handle alive for that
verification operation, while individual proof writes still commit. The handle
holds no read snapshot and closes before staging publication/retargeting, on
failure as well as success. Missing headroom falls back to the original path.
Source hashes, file identities, HMAC authentication and cold-process rehashing
are unchanged. It does not certify unverified source content.

Four new cases pass for committed rows, changed identities, tampered proofs,
exception cleanup/publication and optional headroom refusal. Thirteen affected
cache-rebuild/tamper/new-session cases pass in 24.092 seconds. The first cleanup
fixture caught a read-only last handle leaving WAL data; the keeper now opens
the existing writable cache (`mode=rw`, which cannot create a missing DB),
issues read queries only, and performs SQLite's normal final-close checkpoint.

`tests/engine/tools/benchmark_proof_io_window.py` measured three paired runs of 250
authenticated writes/lookups with final close included. Baseline durations
were 555.540, 365.701 and 403.287 ms; the window durations were 178.269,
170.197 and 174.650 ms. Medians were 403.287 and 174.650 ms. The measured
source SHA-256 was `675605fafcf9dc52a7afeca8f3660cf0fc64790eadbcafebf3aaeebafd45aee1`.
These are bounded database-operation timings under concurrent local activity,
not a full-load/TPS benchmark. No model or user dataset was built for them.

## Baseline-bracketed native calibration

The existing exact perception, retained-cache, full-prefix, full-forward and
prepared-learner consumers use excluded warmup followed by A/B/A controls:
current path, alternative path, current path. Adjacent alternatives may share
a control, and their order rotates each round. The schedule streams admitted
candidate pools instead of retaining another list of mixed-region plans.
Additional control metadata is admitted through the existing RCC policy.

The source-authenticated observation includes its round and position. Selection
rejects missing, reordered, incomplete, pressured or output-incompatible
controls. A candidate must still have exactly matching operation results and
nonoverlapping observed latency ranges. It must additionally beat a 3% latency
margin and twice the baseline's observed latency spread. Integer nanosecond
comparisons do not lose precision at long uptime. These controls reject weak
evidence consistent with noise or thermal drift; they do not claim to measure
temperature or establish statistical confidence.

This independently implements the baseline-bracketing and rotated-order
method used by [Smart AI Studio's tuning source](https://github.com/Eabusham2/smart-ai-studio/blob/master/core/speed_tuning.py)
inside Omni's existing exact receipt/selection path. It does not import that
project's model, sampler, inference engine or settings controller. Existing
unannotated diagnostic/legacy receipt selectors retain their previous behavior;
this does not upgrade a tolerance-based legacy path to bitwise equivalence.

Historical calibration fixtures exercised synthetic schedules and clocks,
exact receipt custody, fastest-candidate selection, extra-control admission
bounds and ordinary fallback. No brain or provider was run for this change,
so representative neural/hardware speed benefit remains unverified. This is
not CPU-thread autotuning. Persistent ordering-hint restoration is described
below and does not weaken the fresh qualification contract.

## Persistent calibration ordering hints

Compatible Auto consumers can retain their measured preferred candidate in
`engine/state/native-speed-profiles.sqlite3`. It is a small, resource-admitted,
bounded derived cache, not learned brain state or a saved execution capability.
The cache holds only SHA-256 identities, measured sample totals and update
times. It holds no prompt, tensor value, answer, observation, random state,
receipt authority or executable route descriptor.

Profiles bind the model's source-generation reference, structural module/buffer
geometry and serialized learning count, the operation's structural geometry,
the current policy/budgets/topology, the actual admitted candidate pool, and
runtime/build/thread/kernel-source fingerprints. Process-local object IDs and
owner-session IDs are not performance identities, so a compatible new owner can
reuse the hint. These bindings are performance metadata, not a replacement for
the exact current learned-state and ownership fences.

Restoration only moves the matched **current admitted** alternative earlier in
warmup/calibration order. It never installs a stored route, drops another
candidate, authorizes an accelerator, changes the sampler or skips any fresh
exact A/B/A trial. The current baseline still runs first, all controls and
resource checks remain mandatory, and inconclusive/denied winners discard the
hint. Unknown, corrupt, busy, mismatched or inadmissible profile storage is
ignored; the actual computation continues through ordinary qualification.

The storage and live-consumer tests use tiny temporary SQLite files, inert
owners/shape metadata and synthetic timing. They verify save/reopen,
cross-owner structural identity, invalidation, resource admission, full trial
retention and no input-content reads. No brain/provider/hardware speed claim is
made. This is safe ordering-hint restoration, not immediate restoration of a
previously measured route as authority, and not CPU-thread autotuning.

## Device-private authentication for persistent derived caches

Cross-restart derived-cache proofs use an installation-private, per-brain HMAC
key and a separate random revocation epoch under `.host-policy`. Neither is
stored in a brain, checkpoint, cache index or export. Trusted Main sends an
opaque owner-bound bootstrap over a separate child pipe; no inherited key,
request field or imported JSON selects that authority. The pipe is captured
and closed before SDK/neural imports. Missing signing keys retain only the
trusted revocation path, not permission to adopt cached bytes.

Every proof additionally requires the current process's issued, verified
checkpoint anchor. Its closed digest-only payload binds the source, runtime
and numerical controls, coordinates, prefix tokens/cut, cue bits, exact state
pointer and cache metadata. No prompt, chosen answer, tensor pointer or model
RNG state is signed or persisted as authority. Corrupt, stale, mismatched or
unavailable proofs are ordinary misses. Existing session-only paged-cache
authentication remains unchanged; a signed record is not a substitute for
the actual pointer/manifest/blob and current-execution checks.

Explicit context clear, forgetting and identity deletion rotate the private
epoch even when model weights do not change. Normal unload, request close and
memory-pressure eviction do not revoke durable proofs. Missing/corrupt keys
cannot undo a completed epoch rotation after recovery. Configured but failed
bootstrap transport cannot announce successful forgetting: its failure witness
requires the trusted owner to recover before clearing. Host deletion waits for
durable revocation before moving/removing its exact validated directory.
Key/epoch state uses bounded private files and existing catalog admission;
worker proof work uses the original policy's RAM reservations. OS crypto
randomness never consumes the model's random-number stream.

The metadata-only checks cover actual Main-to-private-pipe bootstrap, proof
verification across cold Python processes, missing-key recovery, tampering,
live checkpoint/owner/policy checks, durable revocation failure and the three
host removal paths. They import no neural model or provider. Frozen worker
builders include the bootstrap and signer sources as data for exact source
fingerprints; no private key is part of a package.

Signed prefix indexes use a fixed per-brain cache namespace and an exact
immutable Store pointer, never `CURRENT` or a matching imported record as
authority. Cold adoption verifies the installation proof, current checkpoint
and numerical/input bindings, signed file journal and current quota custody.
Existing files reattach with zero-byte spill promises; physical inodes remain
charged once. A private live association revalidates the exact held pointer,
current epoch/anchor and quota objects before reuse, without re-admitting every
file on each hit. Store loading still verifies manifest and blob bytes.

Cleanup uses a different, closed DELETE-only MAC domain. An authenticated old
source/epoch journal can authorize removing its exact app-created cache files,
but cannot authorize reading or restoring neural data. Root-relative names,
directory identities, file device/inode/size/times/birth evidence and complete
namespace closure are checked. An additional refusal-only guard rechecks opened
descriptors and paths immediately before unlink, retaining the Store's original inode checks;
unknown, replaced, linked or modified files remain as evidence. Partial cleanup
keeps its owner and can retry missing already-deleted files. No new spill room
is required solely to delete old charged files; accounting reconciles observed
missing files only after known deletion. Stop remains Stop, not a cache-miss
signal that starts ordinary model fallback.
