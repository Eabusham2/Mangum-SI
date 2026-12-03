# Neural substrate persistence and incremental checkpoints

The growable substrate has one authoritative learned state. Its working
representation may be resident or disk-paged, but committed persistence uses
checksummed packed v3 generations outside the monolithic
`plasticity.safetensors` checkpoint. SQLite is a derived working cache, never
an independent neural-state or recovery authority.

## Layout

```text
engine/substrate/
  manifest.json
  generations/<content-sha256>/manifest.json
  forward-index/generations/<content-sha256>.json
  blobs/<sha256>.json
  blobs/<sha256>.safetensors
```

`manifest.json` is an atomically written convenience pointer. The substrate
generation embedded in `engine/brain.json` is the complete-brain commit record:
load, copy, and export follow that embedded generation even if an interrupted
save left a newer orphan root pointer. A generation manifest is immutable and
declares every bounded record and tensor shard by relative path, kind, hash
bucket, part, record count, byte count, and SHA-256. JSON shards hold neuron,
assembly, and synapse structure. New v3 safe-tensor neuron shards hold
canonical two-bit packed ternary vectors; assembly records reference the same
neuron rows instead of duplicating a learned float vector. Sparse synapses
also persist only exact ternary learned weights; eligibility and timing remain
separate activity state. Old float-vector v1/v2 neural loads fail explicitly.

## Incremental paged writer

`install_generation_journal(sqlite_path, store_root, committed_pointer)` binds
one shared neuron/vector/assembly SQLite cache to the committed v3 generation.
It installs source triggers and imports checked ID-to-bucket/part membership in
windows of at most 512 IDs. Interruption or reserve refusal leaves it `building`;
triggers preserve subsequent mutations and retry resumes the import. Missing,
old, building, separate or unbound journals retain the exact full-scan fallback.

Source transactions record dirty IDs and mutation revisions atomically;
rollback rolls both back. Global decay marks every neuron logically dirty
without materializing every ID. `DirtyShardPlan` stages membership deltas and
complete changed groups. Existing IDs keep their bucket/part; new IDs append to
the last bounded part, allocating another when full. Deletions rewrite their
old complete group without moving later records. The 512-record window is an
I/O bound, not a learned-neuron, recall or shard-count ceiling.

The paged `NeuralSubstrate.save_sharded` route selects
`write_paged_substrate_generation` to read changed complete groups from a ready
journal and reuse untouched descriptors. Transaction-maintained row and
linked-vector counters avoid corpus-wide `COUNT(*)` status queries. A SHA-256
Patricia-Merkle assembly ID-set root updates from membership deltas with at most
256 path nodes per changed ID, independent of cardinality. Committed-cache
rebuild and deferred cold-load completion install the verified ready binding
so the next small update does not repeat full membership import.

`paged_synapse_endpoints.py` indexes complete source/target membership,
including zero-weight cold edges. Group authentication and a generation-bound
Patricia-Merkle map prove complete lookups and absence; a missing row/leaf is
not accepted as no incident edge. Hot membership changes reread only incident
old groups; new endpoints read no unrelated old groups. Unchanged descriptors
and compact forward entries are reused. Cold reconstruction compares every
compact entry with checked packed shards. Missing, malformed, incomplete or
self-consistent but forged derived indexes rebuild from those shards.

Derived forward-cache version 4 holds exact packed signs and hot locators in
immutable bounded per-group blobs. The manifest carries descriptors, not every
tuple in memory. Large old inline caches rebuild from checked source instead
of allocating a whole JSON tree; v1/v2/v3 inline indexes are checked at migration.
Canonical neural generations remain v3 with unchanged authoritative hashes.
Existing checkpoint GC reclaims old derived blobs and obsolete inspection-query
generations. Explicit/background `scrub_persisted_shards()` still performs
uncapped source verification and source/index parity checks.

## Commit, recovery and immutable reuse

Immediately after the atomic `brain.json` write, `AdaptiveBrain.save` calls
`commit_paged_substrate_generation`. It rereads that file, verifies the pending
pointer and source revisions, rebases membership and changed endpoint groups,
clears dirty IDs, and advances all three cache bindings in one SQLite
transaction. Revision, identity, decay epoch, plan nonce or concurrent pointer
drift fails closed. Synapse metadata persistence revisions are separate from
forward-graph revisions; neither may change after publication while the cache
is marked clean.

The first/full commit initializes the journal from committed shards. A reserve
pause leaves missing/building/stale journals safe for full fallback without
erasing later mutations. Post-commit rebase failure is optional cache-maintenance
failure, not loss of the already committed checkpoint. Recovery rebuilds from
`brain.json`, never a pending plan, dirty cache or ahead convenience pointer.
Reserve checks precede new blobs and generation promotion, leaving the prior
commit loadable if publication pauses.

Unchanged blob bodies avoid repeat hashes only through process-HMAC-authenticated
checked identity proofs on recognized local APFS strong-change-time filesystems.
Proofs bind device/inode/size/mtime/change-time and reject tamper followed by
restored mtime. Windows birth time is not a protected change cookie; Linux
without a verified cookie and coarse-time/network/unknown filesystems require
actual cryptographic reads. No key persists across processes, so cold recovery
primes new proofs from checked reads. Proof rows live in SQLite with a
resource-sized page window, not a fixed Python LRU. Optional proof-write refusal
falls back to cryptographic reads; GC removes proof rows only for deleted blobs.

Snapshots, immutable origins, forks, neural-evolution rollback points, and
`.omni` archives copy a synthesized pointer for the committed generation, its
generation manifest, and only the blobs declared by that generation. Every path
and checksum is verified before the destination pointer or `brain.json` is
promoted. `.omni` export and import stream these shards through ZIP/ZIP64 and
have no product-defined archive byte or entry-count ceiling; the disk reserve
and platform filesystem limits still apply.

## Live activation precision

Sparse recurrent activation uses the effective ternary value directly:

```text
edge contribution = source activation * {-1, +1}
settled target = seed + 0.52 * mean(incoming edge contributions)
```

The exact ternary edge is the learned weight; short-lived eligibility and
timing state can influence when it changes but are not a second stored weight.
Negative edges and negative recurrent signals enter the
same settled state as competing inhibition. Fan-in normalization makes the
recurrent operator contractive, so it settles without a fixed hop limit.
Operational traces report ternary coverage, inhibitory signals, suppressed
assemblies, convergence delta, and settling rounds.

## Whole-memory readout and inspection

Exact assembly scoring/novelty scans packed assembly rows in bounded paired
index/vector pages without decoding every assembly's metadata or treating
ordinary neurons as assemblies. Exhaustive exact work remains visible, not an
approximate nearest-neighbor or count-truncated result. Recurrent recall uses
an indexed disk graph and active frontier; every eligible signed contribution
participates until the existing contraction settles, with no hop, active-node
or top-k ceiling. Authenticated dirty sets update changed/incident rows;
missed revisions require checked rebuild. Readout remains the continuous
activity-weighted mean.

Idle workspace selection uses exact scheduling components, safe group upper
bounds and authenticated dirty IDs. Optional-cache pauses cannot reject valid
learning. Changed groups rebuild from actual records, and global
activation/uncertainty decay preserves original anchors. Hardware workspace
limits current attention, not learned capacity.

Sparse detail inspection builds a checked immutable per-generation SQLite
query index once. A process-HMAC descriptor authenticates provenance; a forged
public checksum is insufficient. Warm pages decode requested records only;
new-process or tampered caches rebuild. Assembly confidence remains separate
from saved activation and observation state.

Recall/action ID inputs are lazy sequences. Reports carry byte-budgeted pages,
exact totals and continuations, not a page mislabeled as the full active set.
Large media arguments use an immutable structural ID view with complete
count/byte/hash and brain/turn ownership. The main/tool/worker path resolves
every ID and streams unique vector sums; diagnostic page IDs cannot replace
complete neural input. Views contain no text, answers, weights or behavioral
context and select no recovery state. Snapshots/copies/archives preserve them.
Historical read-only queries retain original brain/turn provenance; inspecting
an ancestral copy grants no permission to replay it as a new current action.

Sparse dynamic packing and module export/verification stream bounded exact
trit pages, preserving zero edges, canonical order, global encoding, padding
and packed/logical checksums. Production load verification retains no full
decoded tensor; explicit legacy callers may separately request decoded values.

## Costs and evidence boundary

Global decay rewrites every affected group or pauses at the reserve; no neuron
silently retains an old logical epoch. A first migration, stale/unauthenticated
index or committed cold recovery verifies the source before reuse. The v3
manifest still requires O(number of shards) descriptor work, and hot buckets
may rewrite multiple bounded parts. Paging is not a claim of unlimited low-RAM
growth or fast multi-gigabyte training. Early monolithic/beta neural checkpoints
remain incompatible, without rewriting or relabeling user files.

Constructor-free SQLite/filesystem fixtures cover journal, membership,
complete-group replacement, decay, revision/rollback, endpoint authentication,
cache reconstruction, reserve and tamper boundaries. They do not construct,
train, run or validate a brain/app, establish natural recall or learning
quality, or qualify a release or actual hardware throughput.
