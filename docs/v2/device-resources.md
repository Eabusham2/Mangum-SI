# Device resource planning and admission

## Implemented contract

The desktop requests topology from the neural worker's actual OS/Torch APIs.
Renderer input contains selections, never hardware capacities. Discovery does
not construct a model or allocate benchmark tensors. Explicit measurements use
at most 4 MiB per tensor/file payload, within an admitted probe budget. Auto
calibrates selected mixed memory/storage pools once, with at most 64 KiB per
payload and a 512-KiB host copy window. It does not benchmark again on every
slider edit. Measurements record copy/transfer/write/read service and sample
scope; these measurements are not neural throughput claims. File reads may
include the OS page cache; no global cache flush or raw-drive claim is made.

The topology includes system RAM, enumerated CUDA devices and peer links, Metal,
registered XPU/NPU/TPU/LPU backends, and explicitly selected drive directories. A backend
without a native packed implementation or measured capacity is labeled
unavailable for native compute rather than silently treated as supported.

### GPU/TPU/LPU/NPU memory

Build and Device & runtime use the same accelerator cards. Each eligible device
has its own enablement, Auto/manual percentage and automatic-budget-increase
controls. A registered tensor runtime can supply retained working-memory storage
without supplying a native packed brain kernel. These are separate capabilities:
enabling accelerator memory does not convert the brain, replace its model, or
claim that its learned arithmetic runs on that hardware.

| Runtime | Local memory interface |
| --- | --- |
| CUDA / Metal | Existing supported GPU paths are retained. |
| [Ascend Torch NPU](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/memory.py) | Registered `torch.npu` capacity, allocator and synchronization APIs. |
| [Google TorchTPU](https://github.com/google-pytorch/torch_tpu/blob/main/docs/public_apis.md) | The current process-assigned TPU through public `torch.accelerator` APIs; visible chip counts are not summed as independent pools. |
| Intel Torch XPU | Registered Torch tensor interface with measured capacity and memory-sharing information. |
| Local LPU | Requires a vendor-registered Torch tensor allocator with real capacity/counters and synchronization; a hosted API is not such an allocator. |

[Built-in CPU NPUs and APU graphics](integrated-accelerators.md) add compatible
co-processor and shared-memory paths through these same cards. A graph NPU is
not mutable tensor memory or a whole-brain execution device.

Normal Torch backend autoload is preserved. Recognized Linux hardware can start
isolated public SDK dependency preparation in the background. A new worker on
an unambiguous NPU-only/TPU-only host may select the compatible environment;
explicit Python/backend choices and mixed GPU hosts keep their existing
runtime. No running brain is restarted. `OMNI_TORCH_ACCELERATOR_BACKEND=npu`
or `tpu` remains an explicit launch choice and activates the selected installed
package before neural imports. Incompatible PrivateUse1 runtimes are never
combined. Vendor CANN licensing and driver requirements remain
separate; see [accelerator SDK setup](accelerator-sdk-setup.md).

Optional native compute is qualified per packed format, not by a vendor flag:
Basic radix3 projection/adjoint offload retains its canonical CPU owners;
Standard16 and Ultra26 must pass their own real device arithmetic, dtype,
synchronization and operation requirements. Training also requires its exact
RNG replay protocol. A storage-only SDK or a passed projection test is not
full-brain/training proof. `xpu` uses Torch's registered XPU support; `lpu` never
guesses a vendor module. Graph-only OpenVINO/Core ML/QNN/Coral interfaces do not
automatically qualify as mutable tensor memory. Generic LPU arithmetic must
pass the same actual-device, per-format checks; SDK presence and synthetic
tests alone do not qualify native arithmetic.

Actual device identity, fresh free/allocated/reserved counters and existing
Main-issued grants still control allocations. Where the SDK has no allocator
fraction setter, the card reports cooperative allocation monitoring rather than
an invented hard cap. Optional SDK counters are explicitly process-allocator
observations; they are not relabeled as whole-device driver accounting. Typed
storage owners retain real view/allocation lifetimes until release. Paused output
keeps its data and charged readback allowance, not a device-wide allocation
lock; other brains can use remaining verified headroom and checkpoint reads can
reuse the same allowance. Missing reports remain unknown. Integrated or
unverified shared memory is never counted as extra physical RAM.

Groq online is available in Execution host through the existing optional
assistant/reviewer controls. Its API key and explicit hosted model do not grant
local memory or run/export Omni's own brain on GroqCloud. See
[external advice](external-advice.md) and [remote hosting](remote-hosting.md).

Apple Silicon CPU/Metal share one physical memory group. Selected APFS volumes
are resolved to their container. If any selected macOS storage identity cannot
be verified, all selected storage is conservatively counted once; a failed
identity query cannot invent extra free capacity. Multiple directories in one
verified group do not multiply that group's budget.

Validated per-device settings persist in the instance config. RAM keeps the
existing adaptive reserve and process-family ceiling. GPU ceilings use the
selected share after their reserve and are further bounded by current free
memory. Metal also subtracts the entire managed app family's residency from
the host envelope. New accelerator allocations force a fresh allocator
reading. A failed reading pauses admission instead of reusing a cached success.
Supported Torch process-allocation fractions are reapplied at allocation
boundaries because another instance can have changed that process-global
setting. These are allocator/cooperative limits, not OS physical-page locks.

Native core paging consumes the selected execution-device budget. Training
planning uses its actual remaining bytes to reduce physical windows/batches or
pause while preserving the full source traversal schedule. Without the explicit
automatic-increase choice, it does not raise the configured ceiling. Stored pool quotas do not shrink merely because other
programs temporarily occupy the drive; every real write still checks free
space. Automatic quota increases require the corresponding memory/storage
choice rather than being silently enabled.

### Opt-in demand increases and the 90% lock

Connected Mini keeps one shared allocation while sizing each retained region's
weights and resident context from that region's actual shape. Uneven merges
do not need a largest-region-sized allowance for every region. With approved
spill drives, each region also keeps its own disk-backed K/V allowance.
These live resource settings do not resize the brain or change its learned
state. Saved selections that cannot fit remain intact until you adjust RCC.

With **Allow storage spill**, Mini can also page cold learned streams and
private training state. RCC accounts separately for the largest active owner,
the current operator, resident controls, mapped parameters and gradients,
rollback copies, and saved activations. A new Build and a saved or merged Mini
use the same managed storage allocations; the saved checkpoint stays in its
original brain folder. Context paging remains a separate working-memory choice.
The complete learning calculation and publication boundary are retained. When
the complete RAM path fits, it stays available without storage-backed training.

Automatic increases retain the saved starting percentage and increase only the
effective operating budget. Main measures the safe maximum, issues a real
shared owner/device grant, and the runtime may increase only within that current
grant. A manual starting percentage with increases enabled participates in fair
shared allocation; it does not reserve the entire machine against other brains.
Known manual-context demands are rechecked against the same selected model and
workspace, without rerunning a width/depth search. This recheck never re-enters
Basic's material-derived plain-ternary birth geometry. The developmental 90% lock
continues to target Standard and Ultra.

RAM uses verified owner/family usage plus the next allocation. Each supported
GPU is checked independently against its own Main-issued grant; unified memory
is an additional constraint on the same physical RAM, not extra capacity.
Standard supports both a verified single-process allocator and complete
multi-process driver-accounting receipts. Each live Main-owned PID needs its
own fresh, matching process-birth/device/grant reading. The family sum retains
sibling usage while incorporating any newer reading for the current process.
Ultra can also use its actual owned native storage-lifetime ledger.

Reporting starts automatically in the existing neural and inspection workers,
before loading a brain; there is no experimental opt-in. Main's published
session/process inventory and current device grant bind the sensor records.
Numeric RSS republication does not relabel old samples as fresh. GPU metadata
is separate from allocation grants and retained native storage leases.
Metal uses its process-wide driver counter. NVIDIA uses the installed NVML
driver's compute and graphics process tables, matched to the selected physical
GPU UUID, without creating a CUDA context or repeatedly spawning a monitor.
Unsupported driver measurements, uninstrumented helper processes, PID reuse,
changed ownership or stale/missing samples pause admission rather than being
treated as zero. This is cooperative accounting, not OS-enforced VRAM isolation.

Standard/Ultra pause when projected work reaches 90% of a selected allocation.
Stopping/reducing agents **or** increasing the relevant RCC allocation can
unlock work, but only after fresh verified usage plus the retained pending
operation fits strictly below 90%. Pending work is never discarded to make an
idle reading appear to fit. Earlier lock snapshots without a separable pending
delta retain their original projected requirement until it can be verified.

Per-drive demand increases require both the drive's increase choice and the
global storage-increase choice. Actual charged bytes, queued work, selected
paths, physical free space, per-volume limits and the existing shared storage
grant still constrain reserve/extend operations. Demand does not grant access
to a new drive or enlarge the global pool by itself.

Runtime context settings use the native retained-context minimum. They do not
silently clamp an authored draft: a too-small draft remains visible and invalid.
Unknown occupancy blocks saving until the actual minimum is available.

### Compatible measured whole-brain placement

For `device=auto`, enabled and Main-admitted CPU/MPS targets are compared using
local copy speed and both RAM/device transfer directions. The real constructor
consumes that candidate; Standard can also reconsider it at the existing
quiescent boundary. Ultra keeps its Fresh/Complete ownership paths and defers a
live target change until Unload/Load instead of moving typed owners with a
generic `.to`. The saved Auto preference, learned state and neural geometry are
unchanged. Explicit devices and manual regional routes win. Basic retains
canonical CPU owners while its separate packed projection/adjoint coprocessor
may use a genuinely qualified selected accelerator.

One bounded measurement attempt per resource policy uses a 64-KiB payload and
a 512-KiB copy window. Optional accelerator allocator growth uses a real
Main device promise; unified MPS growth also retains host RAM escrow. Failed cleanup retains its actual
owner; cancellation is not swallowed. Missing grants, model minimums or speed
evidence retain the current valid target. This is a memory/transfer-bandwidth
proxy, not measured neural throughput or a universal multi-GPU allocator.
Unsupported CUDA/NPU arithmetic does not become supported by a high copy rate.

### Automatic memory and storage tiers

The existing Auto and per-device controls also manage tier placement. There is
no separate mode to enable, new reserve, smaller allocation or changed context
limit. Explicit device choices, enabled pools, manual percentages and overflow
permissions retain their meaning. If calibration cannot run, existing
placement remains available; an unknown rate is not an allocation failure.

Within those limits, retained working pages use measured service costs relative
to their compute device, including both directions of the actual CPU-staged
transfer path. Frequently reused pages stay in fast resident tiers; colder
pages can move to another admitted memory tier before disk. Existing native
weight/control caches remain exact and retain their current lifetime rules.
CUDA memory can store retained bytes without being mislabeled a supported
native arithmetic backend. Unified CPU/GPU memory contributes capacity once.
Runtime probes use the current owner's existing admissions; a calibration
cannot grant another device or enlarge a budget.

Selected drives use measured read/write service rather than write bandwidth
alone when both observations exist. Refreshed measurements update existing
local drive grants without creating new ones or moving checkpoints. New
backings try faster eligible drives first and continue to another selected
drive when a quota or current free space prevents the first placement. Legacy
write-only observations remain a labeled proxy, not invented read bandwidth.

This follows the tiered-cache approach described in
[Strata's architecture](https://github.com/Niko1221/Strata/blob/146df3c468739147f520ac3816de806f71232571/docs/HOW_IT_WORKS.md)
and [cache sizing](https://github.com/Niko1221/Strata/blob/146df3c468739147f520ac3816de806f71232571/include/strata/core/auto_cache.hpp).
Omni retains its own brain architecture and pagers; it does not import Strata's
Qwen model or assume that using more GPUs must be faster. These are placement
optimizations, not a guarantee of higher tokens/s on every device.

The host keeps its **projected** multi-device total separate from admission.
Admitted context uses the real host RAM/index/workspace envelope plus locally
authorized selected-drive quotas consumed by the pagers. It respects both the
largest shared pool across instances and deduplicated per-volume quotas.
Temporary drive occupancy, pending writes and sparse promises are reported
separately: they pause admission instead of shrinking a saved window. A sum of
GPU capacities is still not credited without an actual multi-GPU consumer.

## Focused verification

### Build and runtime controls

`DeviceAllocationSelector.tsx` is mounted in Build and Device & runtime. It
shows observed RAM, GPU/VRAM, unavailable accelerators, drive identities and
shared physical groups without adding device capacities into a fit claim.
Refresh performs discovery; Measure requests bounded transfer/copy/write
observations. Missing rates/capacity remain unknown, and unsupported devices
cannot be enabled.

Eligible allocations have enabled, Auto/manual percentage and automatic-budget
increase controls. RAM is synchronized with the existing RAM selector in both
directions, so a saved per-device override cannot silently defeat that control.
The primary checkpoint/spill volume is read-only observation until its folder is
explicitly selected; only selected directories have the per-drive placement
consumer. The global overflow and storage-increase choices remain separate.
Selected drive cards show the host's applied shared-volume ceiling by physical
group, not the diagnostic free-space projection. Missing applied quotas stay
unreported. Charged bytes, pending writes and unmaterialized sparse promises
are available in the card details.

New Build keeps the native-picker receipt transient and passes it to both
preflight and creation. Runtime selection supplies the current brain identity
to the picker, then saves only the reviewed `deviceResources` settings. Imported
strings never create drive grants. Existing controls and the Best Work/Active
Mode ordering remain intact. Only the runtime-admitted context maximum is shown;
the projected GPU/device sum is not promoted to an admitted capacity.

Five focused selector/wiring cases cover shared groups, unknown/unsupported
devices, the unselected-primary boundary, RAM synchronization and transient
proof forwarding, including applied-versus-projected quota separation. A real
rendered Electron fixture with synthetic observations
checks CPU/GPU percentage controls, bidirectional RAM edits, Build versus runtime
picker ownership, measurement requests and narrow/light overflow safety.
Screenshots were inspected. These UI fixtures never construct or train a brain
and do not prove native multi-GPU execution.

### Native and host contracts

- 9 runtime tests: strict settings/config round trip, shared RAM/Metal accounting, fresh GPU
  admission and failed reads, disabled allocators, process-global limit
  reassertion, storage-quota increase choices, and training-window consumption.
- 6 topology tests: no allocations on discovery, multiple GPUs/peer links,
  unsupported NPU reporting, fresh free-memory reads per GPU probe, bounded
  payloads, cancellation cleanup, and retained disk reserve.
- 10 host tests: exact arithmetic, zero-context model fit, deduplicated physical
  pools, measured placement order, invalid/missing identities, independent
  measurement requests, APFS failure behavior, and fresh capacity with retained
  rate measurements.
- 2 host wiring tests: persisted per-device selections and the current pager's
  admission ceiling despite larger projected multi-GPU capacity.

All fixtures are numeric or tiny copy/file fixtures. They do not create a user
brain, train a corpus, or prove multi-GPU neural throughput.

The Node typecheck and changed Python modules compile successfully. A separate
real-Mac fixture applied the selected Metal allocator fraction through
`ResourcePolicy.require_device`, allocated exactly 8 KiB of floating activity
(not learned weights), synchronized it, and verified its sum. Its admission
reported measured capacity and shared RAM correctly; the isolated process then
released the tensor and exited. This validates that API path, not a trained
model's performance or a universal physical-RAM lock.

## Still required for the full v2 requirement

- Broaden the applied-drive-quota snapshot and reviewed limits into actual
  placement and live allocation-change diagnostics. Build/runtime selectors and
  explicit Refresh/Measure are connected with the scoped UI checks above.
- Implement and verify multi-GPU regional placement and cross-device execution.
  The present runtime admission protects the current operation's device; it
  does not aggregate several GPUs into an already working shared tensor pool.
- Native-core, router/control, attention and saved-activation ephemeral pages now have actual
  selected-drive placement, per-volume/shared quotas, native-picker authority,
  and cleanup tests: see [multi-drive-spill.md](multi-drive-spill.md). Persistent
  checkpoint relocation remains separate. Checkpoints/training/recovery/growth
  space is still reserved on the primary volume; only supported ephemeral
  placement adds external-drive capacity to admitted context.
- Per-drive automatic quota increases now reach the ephemeral placement
  consumer. Finish broader automatic placement/expansion and expose
  applied-versus-requested changes in the UI.
- Validate CUDA, NPU, multiple physical GPUs/drives, and packaged Windows/Linux
  behavior on available hardware. Copy-rate evidence alone is insufficient to
  select a faster neural backend.

## Reviewed RAM selection without a hypothetical model

`ResourcePlanner.reviewedRamEnvelope(config, hardwareTier?)` selects the exact
reviewed family ceiling before connected-merge worker admission. It honors the
RAM-device override or manual percentage; Auto matches the native worker's
physical-RAM-capacity and measured-drive-speed rule, not a tier-indexed share.
Capacity uses physical RAM after
the OS reserve, while current available RAM is reported separately. It neither
constructs a model nor substitutes a summed-width plain-stack estimate for a
connected architecture. `modelFitEvaluated` is explicitly false. Three focused
fixtures cover manual/Auto/override behavior and unchanged capacity under
temporary memory pressure. This budget-only helper is not itself connected
geometry preflight; the saved-region reader below supplies that geometry.

## Saved connected-region capacity

Saved root safetensor headers are read once for actual packed/strength/control
bytes, metadata overhead and largest packed update scratch. Connected regions
use current `connected_layout` depth/expert declarations and actual current
leaf attention and workspace tensor shapes. Nested regions are traversed;
parent aliases do not multiply physical state. K/V bytes sum each leaf's own
width times its current depth, never composite width times summed depth.
Workspace tables and connected recurrent/exchange activity are budgeted too.

Descriptor and original metadata hashes, regular-file paths, owner coverage,
grown layers/experts and nested counts are checked. Missing or inconsistent
data fails closed rather than falling back to an ordinary decoder estimate.
This planning path does not reread every parent weight payload; full payload
integrity remains the loader/importer's responsibility. Runtime/control and
update scratch allowances are conservative estimates, not exact OS RSS.

Five tiny metadata/header fixtures cover grown/nested heterogeneous regions,
alias deduplication, invalid/missing owners and provenance, preserved Python
numeric hash lexemes, and the saved-instance preflight. Seven arithmetic cases
cover actual drive/global capacity, primary reserve separation, pressure,
unchanged RAM-first Auto and disabled spill. No neural training is involved.
Unconditional model-fit percentage escalation remains removed. The explicit
demand-increase option instead binds any raised operating budget to Main's
actual measured authorization and the worker's current shared grant. Without
that option, larger workloads require supported spill or an explicit new cap.
