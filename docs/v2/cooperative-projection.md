# Measured CPU, GPU and AI-accelerator routing

Omni compares the original operation, individual accelerators and compatible
mixed-device plans. This applies to Basic, Standard and Ultra packed
projections and input adjoints, including media suboperations using those
operators and Standard's floating recurrent projections. Standard can compare
these routes whether the operation starts on CPU or an accelerator.

Independent samples or output coordinates can run concurrently. Exact integer
projections may also split byte-aligned input columns and rejoin through
integer addition, without re-quantizing inputs. Floating reductions retain
their original order and precision instead of summing independently rounded
partial reductions. Outputs retain the caller's dtype and original home.

This is one brain. Basic's grouped ternary bytes, Standard's sign/strength
bytes and Ultra's packed26 state keep their existing owners and formats.
There is no second learned model or floating-point master-weight shadow.

Only the sealed built-in side-effect-free integer operator is automatically
sampled/offloaded. A plugin's wrapped, replaced or code-modified operator keeps
its own implementation and executes once; optimization must not bypass or
duplicate custom inference behavior.

## Participating hardware

- CPU uses the existing packed native operator.
- GPU uses the existing packed Metal kernel or a separately qualified exact
  CUDA/ROCm operator under its real Main-issued device grant. Verified shared
  CUDA/ROCm/APU memory is counted inside system RAM, not as extra VRAM.
- Integrated NPU uses the current owner's qualified stateless OpenVINO,
  VitisAI or QNN session. Its cache and scratch remain inside shared RAM/RCC.
- Registered Torch XPU, NPU, TPU and vendor-neutral LPU interfaces can also
  qualify a compatible packed operation. Registration, measured capacity,
  actual device dispatch and exact readback are required; storage support
  alone is not arithmetic qualification. Optional runtimes without a hard
  allocator-limit API use measured cooperative admission, not a claimed hard
  cap. Shared memory remains the same RAM pool, never extra VRAM.

Each operation must preserve its existing arithmetic law. For example, a
CPU operation using ordered FP64 accumulation cannot quietly become FP32 on
Metal or an NPU. Hardware lacking that law is reported as unsuitable for that
operation; it can still qualify for other operations. Native qualification
rejects silent CPU arithmetic hidden inside a device SDK.

An operator receipt is not a declaration that the entire brain, learner or
every operation is native on that device. A vendor name is never sufficient.

Existing controls, allocations, the 90% lock and context settings remain
authoritative. Auto considers verified transports by default, consistently in
the existing cards, Main planning and runtime selection. Explicit disabled
devices and manual percentages stay as selected. Enabling a transport grants
only its reviewed staging envelope, not unqualified arithmetic or additional
context capacity. Basic retains canonical CPU ownership; Ultra's CUDA staging
grant does not provide retained-context credit.

Explicit device/manual regional choices are not overridden. Private trials
and custom backend code keep their declared execution semantics. Active
manual routes outrank cached CPU hints, and unload/resource replacement
retires those hints and all outstanding resource owners.

## Measuring useful cooperation

The dispatcher compares matched actual operations: CPU-only, eligible
single-device routes and compatible split plans. Timings include admission,
upload, kernel, readback and coordinator/join work. Results must match the
original incumbent's numerical contract before their timings can be used. Independent shards use
separate threads and the existing resource ownership boundaries.

Every eligible device is considered alone, not just the CPU. Mixed calibration
considers the whole pool early, then resumes bounded batches covering every
multi-device subset, including accelerator-only groups and CPU plus any
accelerator combination. Large inventories do not build an exponential list
or block on an exhaustive startup sweep. Status distinguishes best measured
so far from a completed subset sweep; geometry or available capacity can rule
out a split. Device-subset coverage and ratio coverage are tracked separately;
finishing one bounded visit does not mean every ratio has been measured.

After equal and measured-rate partitions, search refines allocations at
several scales and incrementally considers every positive integer partition
of the admitted work units. It does not permanently restrict ratios to those
first two guesses. Search cursors survive interruption, and completed sweeps
can restart to reconsider previously slower devices as performance changes.
Calibration work and metadata are resource-admitted and bounded per visit;
this is not a model, response-token or context-size cap. If optional calibration
cannot fit, the original operation remains available.

The fastest **tested valid plan** wins. CPU-only, one GPU or one AI accelerator
can be faster than using all devices, so participation is not forced. Small projections, compiler
startup and NPU digit decomposition can make offload slower.

Decisions are scoped to the current owner, geometry, settings, hardware and
Main-grant identity. A CPU winner gets a cheap direct path; current source
values and online learning are never replaced by cached answers. Rechecks are
bounded/backed off instead of benchmarking every token update. Cancelled work,
resource loss or source mutation during a trial cannot publish a partial result
as successful calibration.

## Boundaries

Routing happens at compatible pure projection/adjoint boundaries, not by
replaying mutable parameter updates or moving an entire live brain for every
operator. Learning state, embeddings, cortical controls, calendars, file I/O
and other owners keep their established semantics and lifetimes. Training
and media benefit where their computations use the routed operators. Manual
regional execution and whole-operation profiling remain complementary.

Closed operator checks are not trained-brain throughput evidence. Actual reply
speed depends on shapes, model state, other work and physical hardware. A
finite set of trials cannot establish a universally fastest schedule: measure
the actual workload before making performance claims.

Only actually available, compatible runtimes can participate together. Some
vendor SDKs compete for Torch's same private-device registration slot; naming
both devices does not make those SDKs coexist in one worker. Hosted services
such as Groq are separate from this local co-processor pool.

See [built-in accelerators](integrated-accelerators.md),
[device resources](device-resources.md) and
[Google Cloud TPU hosting](google-cloud-tpu.md).
