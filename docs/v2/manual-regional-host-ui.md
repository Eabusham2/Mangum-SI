# Manual regional execution — host and UI contract

This describes the host, preload and UI boundaries. The native consumer is
documented separately in [manual regional execution](manual-regional-execution.md).

## Main-owned contract

`RegionalExecutionService` exposes Prepare, Status, Activate and Deactivate.
The renderer supplies only the instance/page, an opaque review token, or an
existing epoch. It cannot authorize a topology, policy hash, registry hash,
filesystem path, worker Start or neural Load.

Main observes topology through `DeviceResourceService.topologyForLoadedOwner`
and `requestLoadedRegionalExecution`. Discovery and native review use the same
already-loaded worker and ordinary serialized boundary, not general discovery
that may start another worker. The shared serial helper preserves the existing
native-candidate semantics. Exact owner/config/origin/path and the process-local
generation are rechecked after acquiring the slot. Current native policy,
registry/object geometry and physical topology bind the actual activation.

Review custody is process-local and one-use. A lost activation ACK is inspected
with Status rather than automatically dispatched again. Suspend, recovery and
worker close retire main review tokens. Saved/copy/import route preferences
never arm a live lease. Backend cache/pin/transaction quiescence remains required
for changes and does not clear active context to force a fit.

The advanced control is mounted in the existing Device & runtime workspace.
Route drafts go through its ordinary settings Apply control. Batch edits retain
descriptor inspection while invalidating activation authority; Apply alone does
not restore that authority. New RAM-route allocation is normalized to the
separately chosen global RAM mode/ceiling rather than silently raising it.
CUDA allocation controls become editable only for a matching acknowledged
CPU-tile route; unsupported native CUDA remains visibly unsupported.

## UI behavior

- Prepare is explicit; opening the collapsed control does not activate a route.
- Applying a draft invalidates its activation review. Activate requires a fresh
  one-use review for the current owner, page and topology.
- The target selector prefers the current draft, then the saved target, then
  the first eligible target. Existing fallback acknowledgement is retained.
- Busy work disables Prepare and Deactivate while Status remains available.
- Owner retirement clears operational authority without deleting saved
  preferences. An invalid armed lease is not presented as an active lease.

Transfer-rate readings belong to the same physical interface and route and do
not overwrite fresher observations. A displayed reading does not establish
hardware throughput. Contact-state accounting and native consumption are
described in [device resources](device-resources.md) and
[manual regional execution](manual-regional-execution.md).

## Verification boundary

Synthetic UI and injected-host checks establish presentation and ownership
rules, not actual worker/neural execution, GPU-backed context, regional
training, multi-GPU performance or packaged-platform qualification.
