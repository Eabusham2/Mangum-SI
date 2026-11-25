# Multi-brain RAM accounting: implementation boundary

Engineering review, 2026-10-20. This describes cooperative allocation admission,
not OS-enforced resident-memory isolation or proof from running learned brains.

## Two simultaneous limits

A pool-owned worker measures its original worker process and descendants,
plus main-attributed sibling plugin/teacher/clipboard/process-memory helpers
and their descendants, for the saved brain's allowance. It separately measures
the trusted main process's whole app family for the application allowance.
Both measurements use one bounded numeric birth/RSS inventory; per-owner PIDs
are deduplicated, and deferred native RSS reads are memoized per PID.
Unrelated processes are not included. Shared resident pages may be conservatively
counted more than once. A worker's measured footprint floors its RSS contribution
once in each scope, without adding its descendants twice.

An allocation is allowed only when both are true, in one SQLite transaction:

```
own family residency + own outstanding escrow + new bytes <= own admitted cap
global family residency + all outstanding escrow + new bytes <= global app cap
```

The own cap is the smaller of the native policy's selected capacity and the
main-issued `owners.ram` value. The global cap comes from main's `policy.ram`;
a worker cannot replace it with its own selected percentage. Missing owner
grants, global grants, timestamps or verified accounting pause admission rather
than becoming zero usage. Manual capacity settings are not resized by this
Python policy. Main's Auto partitioning/admission decides how multiple default
Auto owners share the available physical pool; this review does not establish
that behavior merely from successful Python accounting tests.

## Trusted launch and helper custody

The pool launcher supplies these fields, not model parameters, imported brain
metadata or arbitrary tool arguments:

- `OMNI_MEMORY_OWNER_PID`: the desktop main PID, for global sampling.
- `OMNI_MEMORY_OWNER_SCOPE=brain-worker-family`: explicit separate accounting.
- `OMNI_MEMORY_BRAIN_OWNER_ID`: the saved brain that owns this worker's allocation
  budget. The native policy validates this identifier.
- `OMNI_MEMORY_OWNER_SESSION`: the main registry's current inventory session,
  stripped from inherited environments and supplied explicitly to owned workers.

The first pooled transport policy stamps `OMNI_MEMORY_BRAIN_WORKER_PID` to its
own PID. Fresh launch environments must remove inherited copies; descendants
inherit the new value. A helper therefore charges the original worker family,
not only its own smaller subtree. The sampler verifies both ancestor chains
and rejects an unrelated, invalid or main-as-brain root.

Stdio request parsing happens before a brain is constructed. It and approved
source/target overlay operations charge the same immutable allocation actor.
That does not rename neural owners, merge identities or authorize a foreign
request. Worker registration retains main's RAM and storage grants; omitted RAM
values and an overlay's different storage config cannot erase or expand them.
Standalone and existing app-family scope retain their original behavior.

The pooled sampler reads only main's `managed_process_*` SQLite metadata in its
current launcher session. The native process verifies main's OS birth, each live
helper's OS birth and actual family membership against the same fresh OS frame
used for RSS. It rejects cross-owner descendant overlap. An explicit empty
prepared actor can bind its newly launched worker, but neither that row nor the
inventory reader creates a saved identity, RAM grant, native Load or permission.
Real stdio allocation still requires its independently issued own/global caps.
Changing the published custody sequence invalidates the sample cache; a change
across the OS observation pauses admission rather than crediting an old frame.

Historical helper rows may outlive a short-lived process. The numeric adapter
reads full PID presence independently in both bounded passes. A helper absent
from both is safely excluded and reported as retired, without waiting for an
unrelated Node action. Presence in either pass, an inaccessible/malformed
inventory, an outside-family live PID or a changed birth is not zero usage:
admission pauses for a current ownership review. Actual main/worker roots are
always required. These are cooperative observations, not protection against a
noncooperating process allocating between samples.

## Escrow and planning

Pending reservations count immediately across processes. Allocated bytes stay
escrowed until a later verified sample actually includes their allocation PID.
A local owner sample cannot retire a sibling's escrow. Global retirement needs
its exact sampled PID inventory and a sample-start timestamp after the commit;
a sample that began before the allocation cannot acknowledge it. Proven process
exit remains a separate reconciliation path.

Stdio parsing, exhaustive training-window planning, packed-core hot residency
planning and shared CPU/MPS device planning use remaining owner/global headroom.
This changes hot allocation choices, not learned dimensions, saved context
capacity, weights or source coverage. Already charged core bytes are not
mistakenly recharged as new allocations. Actual allocation still requires its
own fresh atomic reservation; a planning estimate is not a resource grant.

Storage keeps its prior largest-configured-pool, physical backing and hardlink
deduplication rules. RAM owner ceilings are not summed into a new disk quota.

## Main-owned admission and independent lifecycles

`EngineSupervisorPool` retains one serial supervisor per saved brain identity.
Different identities have independent dispatch queues/process families; opening
the same identity reuses its owner. Cold committed-state inspection remains on
the dedicated metadata path. Cancellation, foreground claims, streamed events,
observation leases and exact-memory context delivery use the explicit owner,
not a last-selected brain or the metadata process. Tracked request identity is
retained through terminal activity until the actual response promise settles.
An old retired supervisor cannot deliver activity into its replacement.
Retained fork-overlay preview/application requires an explicitly loaded target
and its reviewed budget; source reads remain within that target's accounted
operation. This is not an ownerless metadata exemption. The new full-parent
merge path keeps its separate cold-parent, unpublished-destination workflow.

Before an owned model request, main samples one current managed-process
inventory. Brain worker PID sets must be disjoint and unchanged across the
measurement. The app family minus those active owners supplies shared host
overhead, counted once. Auto partitions the physically safe pool above each
brain's measured footprint and minimum saved-shape/context demand, weighted by
its planned full runtime/context demand and bounded by its reviewed maximum.
Manual ceilings remain the user's exact selections. If actual minimum demands,
manual reservations and shared overhead cannot fit together, admission pauses;
it does not change a learned model, shrink saved context or inflate physical RAM.
The published global ceiling is the assigned owner ceilings plus host overhead.

Ordinary pending replay/action-evidence learning stays eligible independently
for opened owners and remains serial within each brain. Active-mode eligibility
is now independent too; its loaded-owner cycles use the same shared admission,
not separate copies of physical RAM. Hiding or closing a
view is not Stop or Unload and must not withdraw its worker's budget. Explicit
Unload preserves the native supported frontier before stopping that exact empty
worker and releasing its declaration. Worker exits are brain/PID/epoch fenced;
an old exit cannot revoke a newer admission. Bootstrap retires prior-session
RAM declarations only after trusted single-instance startup, not disk ownership,
allocation leases, retained files or saved neural state.

The rich collector uses a bounded stdlib-only numeric adapter shared with native
accounting. Its two-pass frame contains PID, parent PID, RSS and canonical OS
birth identity, not process names, command lines or target-memory contents.
Main attributes actual worker descendants, extension renderers and main-spawned
teacher/clipboard/process-memory helpers to their brain, with the remaining
shared host footprint counted once. Live helper handles remain in the main
ownership registry until close, not merely until an early effect receipt.
Close/reuse and renderer-incarnation revisions fence the awaited observation.

Main publishes disjoint PID/birth groups with its own root birth, session and
a collection sequence assigned before the OS await. An older late response
cannot overwrite a newer custody frame. An empty prepared owner is not a RAM
grant or loaded model. The same parser/registry birth validation rejects coarse,
aliased or malformed creation values. Active limits are reread after the OS
observation; executable extensions still require their actual admitted runtime,
while explicitly authorized saved-copy transfers and independent compiled host
routines retain their separate no-implicit-Load resource paths.

## Evidence

Focused local evidence: 55 distinct inert tests, comprising
`test_multibrain_ram_scopes.py` (20), `test_managed_ram_ceiling.py` (12),
`test_shared_resource_ledger.py` (10), `test_worker_stdio_policy.py` (3), and
`test_device_resources.py` (10). The new tests include a real two-process SQLite
reservation race; the payload is quota bookkeeping, not neural work. Injected
process tables/readings and AST-extracted transport methods cover the remaining
paths. One initial device-test launch lacked its import root and ran no tests;
the corrected invocation from `engine/` passed all ten.

The combined-host follow-up adds `test_owner_process_inventory.py` (17 pure
stdlib/SQLite cases) and one new production sampler-to-policy cap regression in
`test_multibrain_ram_scopes.py` (now 21). Those cover common-frame birth/RSS,
exact native actor union, per-owner helper charging, closed versus reused PIDs,
empty prepared/cold-start ownership, missing workers, ownership/cache races and
the read-only session-bound metadata consumer. Three additional
`ownerProcessInventoryPublication.test.ts` cases publish real temporary Node
SQLite rows and read them with the actual stdlib Python consumer; that handoff
confirms no Torch import and no implicit RAM grant. Current registry (22),
launcher (2) and pool (8) regressions and Node typechecking passed. These overlap
prior evidence and are not a new summed end-to-end runtime claim.

The scoped main-process contracts have 42 passing non-neural tests:
`engineSupervisorPool.test.ts` (8), `managedWorkerMemory.test.ts` (2),
`sharedResourceRegistry.test.ts` (22), `independentBrainOwnership.test.ts` (8),
and `buildProgressEvents.test.ts` (2). They use deferred in-memory supervisors,
injected byte/PID observations, temporary quota databases and UI correlation
projections. They do not construct or load a neural brain. A Node typecheck also
passed. Renderer tab/split integration and any later host-helper checks have
their own evidence; these 42 tests do not by themselves establish those paths.

The numeric-custody follow-up passed 45 focused main tests across
`managedMemoryInventory.test.ts` (4), `ownedHostProcesses.test.ts` (2),
`runtimeResidencyCollector.test.ts` (11), `managedWorkerMemory.test.ts` (2),
`pluginRuntimeResources.test.ts` (4), and `sharedResourceRegistry.test.ts` (22).
These overlap the earlier scope and must not be added as distinct totals.
Twenty-three affected plugin/clipboard/process-memory/mock-spawn regressions
also passed, with overlap separately identified in the test files. Node
typechecking passed after composition. Two AST-only entrypoint checks verify
the packaged helper branch exits before Torch imports and the numeric helper
imports only its declared standard-library dependencies.

One explicitly approved real macOS census queried only its own short-lived
test-runner family: two numeric process rows, valid birth and RSS shapes, 268ms
for the observation test. It was not repeated. This proves that development
adapter's numeric OS observation, not a neural runtime, actual DMA access,
Windows/Linux execution, a packaged binary, learned capability or UI behavior.

No brain creation, loading, training, quiz, hosted CI, release, package build,
push, provider request or account action was performed. This is not a live
multi-brain memory benchmark. Samples, reservations and pressure handling are
cooperative, so they are not advertised as hard RSS limits, physical page
pinning or protection against arbitrary noncooperating native allocations.
