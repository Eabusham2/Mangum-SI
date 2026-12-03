# Direct packed native kernels

Status: native projection/convolution dispatch and pooled-contact integration
are implemented and component-tested. This is not whole-model performance or
release acceptance.

## Contract

- `packed_native_kernel.py` accepts contiguous integer activations, packed native
  ternary signs, and optional independent uint8 strength/plasticity bytes.
- CPU C++ reads each packed sign into registers and accumulates weighted products
  exactly in int64. It does not expand a learned weight matrix or use a floating
  master. Input gradients use floating activity with the same discrete weights.
- Metal reads the same packed representation. A 128-thread group reduces each
  dot product as two uint32 limbs, retaining exact signed int64 accumulation on
  GPUs without native int64 arithmetic. Input-gradient activity is float32.
- An unavailable native backend is not labeled a working fused backend.
  Unsupported accelerator calls use admitted raw-packed CPU tiles; they do not
  restore decoded floating learned weight matrices.
- Runtime verification rejects floating learned parameters even if their
  gradients are disabled. A frozen custom projection cannot bypass the native
  representation check by avoiding standard Linear/Conv/Embedding classes.
- The package builder compiles the small CPU library ahead of packaging and
  includes its integrity manifest and shader sources. Loading a brain does not
  invoke a C++ compiler or download binaries.

## Evidence, 2026-10-02

- CPU native library built on macOS ARM64 using the installed C++ compiler.
- Five CPU primitive tests passed: exact odd-width/strength arithmetic,
  unit-strength equivalence, input gradient, invalid buffer/code rejection,
  empty batch.
- Two real Metal primitive tests passed: exact positive/negative results plus
  gradients; a 1,100,000-input contraction exceeding signed int32 range.
- The first sequential Metal implementation was subsequently replaced with a
  parallel integer reduction. An isolated 64×4096 weighted contraction matched
  CPU exactly. Its median local call time fell from 1.609ms to 0.317ms across
  ten groups of ten calls. CPU median was 0.221ms. These are one primitive's
  local timings, excluding neural decoding, data transfers, and model load.
- The changed parallel Metal unittest rerun initially encountered a temporary
  import error while the pooled-contact rewrite was changing `model.py`. After
  that import stabilized, all seven CPU/Metal primitive tests passed again in
  0.806 seconds. Integrated projection tests remain separate.
- Neural worker health now requires the bundled CPU packed library and reports
  actual CPU/Metal backend availability; it does not claim a CUDA kernel exists.
- Native linear and convolution dispatch now consumes these kernels, including
  weighted repeated contacts. The weighted-substrate lane's 96 affected tests
  include forward/backward with expanded-weight helpers patched to fail.
- A small real native chat fixture passed: normal talk streams during its first
  decode, calls generation once, and does not privately rescore/redecode. This
  establishes sequencing, not fluency or large-model speed.

## Remaining

An October 7 audit found two auxiliary readers bypassing the weighted native
path. Sensory assembly admission now uses the direct tied transpose operation,
including strengths and repeated contacts, with a measured regression. Media
codebook table/scoring correction now has eighteen affected cases, including
actual Metal and a tiny image/audio/video forward/backward/generate/reload
integration; see [weighted modalities](weighted-modalities.md). Three CPU
sensory cases passed in 0.037 seconds; one actual native Metal case passed in
0.396 seconds. Stored weights stayed unchanged during perception. Core
projection tests alone did not cover these manual readers.

- Check sustained throughput and memory across representative batch/row sizes;
  primitive correctness and the isolated timings do not establish this.
- Extend native accelerator coverage where supported, retain accurate backend
  reporting and measured CPU/accelerator placement decisions.
- Verify packaged binaries on Windows x64/x64-worker ARM64, both macOS
  architectures, and Linux architectures. Windows compiler environment setup
  still requires CI verification.
- Prove all snapshot/export/pager/rollback/collective paths preserve native
  weighted state; the primitive tests alone do not prove that contract.

## Ultra CPU four-sample reuse

The ABI2 Ultra I8 forward groups four independent prompt samples so one
register-local sign2/strength5 decode serves four exact signed64 sums. It
allocates no decoded learned matrix, heap buffer or worker thread. Single
sample decoding, floating forward/adjoint routines, codec/padding validation,
overflow checks, strengths and resistance semantics stay unchanged. Unsafe or
unproved writable/readable overlap keeps the original sample-major loop.
Invalid learned bytes still fail before any output is touched.

On this M1, interleaved A/B/A measurements against the previous vectorized
single-sample loop at 128 rows × 4096 columns measured 1.745× for four samples,
1.973× for eight, 1.814× for nine and 2.170× for sixteen. One sample measured
1.002×. Outputs were byte-identical. Compiler: Apple Clang 21, `-O3 -std=c++17`.
These are arithmetic primitive timings, not whole-brain throughput. Focused
checks include batch/tail boundaries, portable scalar fallback, aliased buffers,
late corruption with untouched outputs, zero geometry and production ABI2
source/manifest loading.

## Ordinary CPU checkpoint-copy dispatch

`BoundedTensorFile.copy_into` retains its existing safetensors header
validation, bounded scratch reads and immutable source-file access. For ordinary
CPU destinations, selected multi-thread execution and 64 KiB–1 MiB transfer
chunks, it can copy the already-validated bytes directly into the same
destination and increment its shared Tensor version exactly once. This removes
temporary Tensor/view/copy dispatch overhead, not source validation, data or
the transfer-memory allowance. No writable checkpoint mapping or learned-weight
mirror is introduced.

Every chunk still checks cancellation before reading, rejects a short read
before touching that destination chunk, and performs native-pager release,
router-pager release and caller callbacks in the same order. Unknown/custom
SDK methods or modes, special/functional Tensor dispatch keys, inference/AD,
lazy-negative views and BOOL canonicalization retain ordinary Torch copying.
Single-thread and larger-chunk cases were not profitable and keep the original
loop rather than changing a user's thread count or allocation. Chunk eligibility
is not a tensor/file/context limit; all larger tensors remain supported.

Eleven focused CPU cases cover every existing wire dtype's exact bits and
conversion behavior, versions, short reads, partial/cancelled prefixes, custom
dispatch/callbacks, private mapped destinations, immutable source bytes and
live pin invalidation/retirement. The existing 23-case pager-storage suite also
passes. Seven-round A/B/A on an 8 MiB synthetic warm checkpoint, including
read/copy/version and lazy pager-release lookup costs, measured 1.464×/1.290×/
1.183× at four selected threads for 64 KiB/256 KiB/1 MiB chunks. Two-thread
gains were 1.201×/1.168×/1.084×. These are loader primitives, not cold-drive,
whole-brain load or release-package performance evidence. The implementation
uses PyTorch's documented [version-counter update](https://docs.pytorch.org/docs/2.10/generated/torch.autograd.graph.increment_version.html)
for externally written Tensor bytes.

## Ordered CPU video preprocessing

`video_frame_preparation.py` accelerates the existing Pillow animated-video
ingestion seam. Stateful seek/compositing and RGB conversion remain sequential;
two CPU workers resize independent RGB snapshots and copy the original NumPy
float32 pixels. No sampling, timestamp, preprocessing filter, normalization,
randomness or learning update changes. Workers join before the current complete
or tail temporal window reaches the unchanged consumer; no next-window source
read runs ahead of learning.

The first window stays serial. Only nontrivial, supported work can use the
optional path. It respects the current configured Torch thread ceiling, OS
CPU affinity/count and existing nested-wave guard, including rechecks before
new fan-out. A one-worker ceiling or unknown metadata keeps serial execution.
The existing RCC RAM lease covers Pillow's four-byte internal RGB pixels,
resample workspace, NumPy arrays and worker overhead. Denied extra capacity,
small sources, custom normalization/plugins and unsupported sources preserve
the original route; no resource setting/controller is added. Frame geometry is
re-read at existing window boundaries rather than freezing later configuration.

Sixteen synthetic-media checks cover APNG blending, GIF disposal, WebP, exact
pixel bytes, original decode indices/durations, complete/tail window order,
custom/pressure/one-worker fallbacks, Stop/error cleanup, lowered/restored CPU
limits and the real ingestion method extracted without a brain constructor.
Pillow callable/code/default signatures are captured only after native code
name/qualname and relative wheel/frozen provenance checks; replacements and
in-place code hot edits are rechecked between windows and before worker launch.
Five-round A/B/A on 24 synthetic 1920×1080 APNG frames resized to 256×256 with
four-frame windows measured 759.219/676.611/759.134 ms: a 1.122× pipeline gain
including source decoding. Full pixel hashes agreed. The benchmark used an
explicit test-budget fixture, not a live-app/global-workload claim. FFmpeg
decoding and its process/thread settings are unchanged; this does not claim
parallel independent decoding of every video codec.

## Optional fixed-scratch CUDA/HIP integer kernel

`kernels/packed_device_integer.cu` and its shared integer header implement an
ahead-of-time Standard-I8 candidate for the existing cooperative projection
owner. The POSIX and Windows worker builders invoke
`scripts/build-packed-device-kernels.py --if-available`; an absent `nvcc`/`hipcc`
reports no native artifact and leaves the existing same-device Torch integer
path unchanged. Runtime never downloads/invokes `nvcc` or `hipcc`; normal
vendor driver/module initialization and PTX JIT can still occur.

The candidate consumes authoritative packed signs/state bytes, caller-owned
I64 output/status and the caller's current stream. A CUDA launch groups up to
32 samples, while HIP keeps eight; both stay within the same 64-row/256-column
tile and original Stop/status boundaries. For full 32-sample/256-column
strength-bearing CUDA tiles, four sample warps share one 128-byte-aligned,
256-byte coefficient stage per block. Other CUDA tiles and HIP use the
original 16-byte shared reduction. Neither path performs `cudaMalloc`,
`hipMalloc` or BLAS workspace allocation. It stays inside the existing Main-issued device window;
it does not expand the configured RCC allocation or enable a new device.
First use additionally needs temporary 64 MiB device and 64 MiB host-RAM
initialization envelopes within the already configured allocations. If those
envelopes or eligible telemetry do not fit, the old GPU implementation stays
available. Device residency reconciles through driver receipts; mapping/JIT
RAM is absorbed only by a genuinely newer verified Main RSS sample. Neither
is kept as a mandatory user reserve. The existing numerical qualification and whole-operation
measured selection still apply. A newly available native binary gets its own
exact numerical check; a rejected candidate returns to the old GPU operation.
This does not add whole-brain CUDA/HIP, floating/gradient, Basic or Ultra
accelerator qualification.

The existing worker metadata daemon provides actual NVML/AMD SMI process
driver observations bound to Main's PID/birth and physical device identity.
It captures the native caching allocator's cumulative physical-reservation
counter before the vendor query. Projection callers read only a bounded,
fresh read-only ledger receipt plus local allocator counters; they never run
NVML/AMD SMI in a projection or inside a ledger write transaction. Subsequent
physical reservations are conservatively added to the daemon's measured
driver bytes, without counting opaque module/code bytes as reusable allocator
cache. Unsupported allocator/SDK telemetry leaves the optional path unused.

Only first module warmup waits for a post-sync daemon report, with a bounded
0.6-second cancellable wait. Timeout/unknown cleanup retains the real promise;
it does not claim that a blocked vendor call was killed. Warm projections do
not wait for a new vendor query. Persistent module/code residency remains
charged to the actual process after a brain/runner closes and reconciles on
later genuine daemon observations or actual process death. Unloaded code is
never inferred from a user setting or a Python wrapper being discarded.

The integer reduction/decoder/geometry header and Python dispatch, custody,
fallback, cancellation and error-retirement paths have host component tests.
Those tests explicitly use a CPU-compiled reduction harness and inert device
identities, not a CUDA/HIP compiler or GPU. Normal nvcc/hipcc AOT compilation,
real device equality, driver/module residency and speed remain unverified on this
Mac. A matching source/binary manifest and genuine live module-residency scope
are required before runtime loads a native candidate. Runtime hashes use
16 KiB streaming chunks and a 4 KiB bounded manifest, not a materialized
multi-megabyte fatbinary. A missing runtime dependency falls back to the
established same-device implementation, while an invalid manifest is rejected.

PyTorch's integer BLAS alternative was deliberately not substituted: its
CUDA/ROCm handle pools may retain large active workspaces beyond the current
operation. The fixed-scratch kernel avoids silently adding that persistent
ownership or tightening lower-memory execution. Relevant primary references:
[PyTorch integer GEMM](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/cuda/CUDABlas.cpp),
[workspace ownership](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/cuda/CublasHandlePool.cpp),
and [TensorFold packed CUDA execution](https://github.com/ashhart/TensorFold/blob/main/zig/kernels/cuda/qmm_group.cu).
This is original code; no upstream kernel was copied.

The CUDA builder uses the shared CUDA runtime; it does not embed the SDK's
static runtime into the new library or copy vendor runtime binaries. CUDA/HIP
driver/runtime dependencies must be supplied by the compatible installed
execution environment and retain their own terms. CPU-only worker builds do
not become CUDA-enabled merely because a candidate source file is present.

Device-only compilation has also been checked on this Mac without a VM or
GPU: Homebrew Clang22 emitted PTX8.7 for sm52/sm80/sm90 from the unchanged
CUDA source using official CUDA12.8 headers. Existing Clang18 emitted AMDGPU
assembly for gfx906/gfx1100 and a relocatable gfx90a device object using
official HIP6.4.3 headers. Host-side syntax passed for both. This is not a
normal nvcc/hipcc AOT-library build, resolved HIP device link, runtime ABI
load, real-device numerical check or CUDA/HIP performance evidence.

## Optional selected-Metal Vulkan integer projection

`vulkan_packed_integer.py` and `kernels/packed_vulkan_integer.*` add an original
CPU-input/CPU-I64 Standard projection candidate. They do not register a Torch
Vulkan device, change model precision/architecture, add an RCC card or create
another physical pool. MoltenVK's exported MTLDevice registry ID must match
the one actual Metal GPU represented by the existing selected MPS interface.
Ambiguous multi-GPU mappings remain unavailable. Linux/Vulkan-only device
discovery is not implemented by this selected-Metal adapter.

The shader reads the original sign2/state8 bytes directly. Fixed tiles cover
eight samples,256 rows and4096 columns inside a2 MiB storage buffer. Bounded
signed32 partials join exact paired-uint32 signed64 totals, without requiring
shaderInt64 or changing gains. Reserved sign codes, padding and overflow
geometry keep their existing semantics. Host-coherent mapped writes, compute
barriers and the actual Vulkan fence establish readback/completion. Unknown
submission/fence completion retains its real session and allocation promises;
Torch MPS synchronization is never substituted for a Vulkan fence.

The existing Main-issued MPS grant and unified-RAM escrow own the session.
Temporary64 MiB device/host initialization envelopes must fit the current
allocation; they do not change a setting or create a mandatory reserve.
Metal's current process-wide driver counter includes Vulkan's buffers and
pipeline residency. It is not called reusable Torch cache. Live session/code
residency stays charged after an operation, and the native session is destroyed
only after verified fence completion. Genuine later process-driver reports
or process death reconcile remaining mapped/runtime residency.

The ordinary cooperative selector first checks exact numerical equality, then
measures CPU, original Metal and Vulkan implementations with uploads/readback,
ownership and coordination included. Diagnostic implementation names say
`vulkan`, while the physical device remains `mps`. Slower or unsupported Vulkan
does not displace the existing route. This is not a whole-brain Vulkan claim.

The normal worker builders call `build-packed-vulkan-kernels.py --if-available`.
An installed MoltenVK SDK and glslang compiler build the shim/shader offline;
runtime does not invoke/download either tool. Ordinary driver pipeline
compilation still occurs under the admitted initialization envelope. The architecture's official
runtime slice and upstream Apache license accompany the artifacts. Source,
shader, runtime and shim hashes are checked before mapping. Mac package
finalization permits signing/own-ID/rpath transformations only when the
compiler-issued machine payloads remain unchanged; runtime still checks the
complete final file hashes.

Eleven small M1 checks cover real packed arithmetic, gain bits, tile boundaries,
signed64 carries beyond unsigned32, Stop/reserved codes, physical registry binding,
owned dispatch, current driver residency and the actual Auto comparison.
Ownership selection metadata is an explicit temporary Main fixture; these
checks do not run a saved brain or establish live-app/global-workload/package
release performance. Related sources: [MoltenVK](https://github.com/KhronosGroup/MoltenVK),
[Metal allocation counter](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize),
and [TensorFold's Vulkan ownership patterns](https://github.com/ashhart/TensorFold/tree/e7e24243d63e232b05d4892df4fa01c9a2d6c70b/zig/src/vulkan).
No upstream runtime/kernel source was copied into the new implementation.

## Standard single-token Metal launch metadata

On qualified M1/Torch 2.10 SwiGLU shapes, Standard passes the packed row's
small shape descriptor as Metal launch constants instead of uploading a
device tensor for every row block. The original launch count, weight/contact
reads, Stop boundaries, integer arithmetic and floating epilogue are unchanged.
The current dispatcher and factory definitions are checked before every
affected block; overrides use the literal path. With the final guard in place,
paired timings for the tested complete SwiGLU component showed 1.50–1.97× across
widths 256, 672 and 1,024. These are not whole-decoder or tokens-per-second results.

## Exact Metal SIMD-group integer matrix candidate

The Standard packed-I8 entry can select `packed_i8_matrix.metal` through
`metal_packed_i8_matrix.py`. This accelerates an existing integer operation; it
does not change ternary weights, strengths, input quantization, the sampler or
the brain architecture. The shader decodes only fixed threadgroup operand
tiles, never a persistent expanded/floating learned matrix.

The shader uses `simdgroup_float8x8`, not lower-precision half arithmetic.
Every I8 activity and decoded integer coefficient is exactly representable.
Even validation-skipped streams have coefficient magnitude at most 64
(raw sign code 3 gives 2, raw strength5 code 31 gives 32). Every intermediate
absolute sum inside a 1,024-column chunk is bounded by
`128 * 64 * 1024 = 2^23`, below FP32's exact-integer limit. Products, arbitrary
partial-sum order and FP32 matrix accumulation are therefore exact integers.
Each chunk converts exactly to signed32 and joins an unsigned two-limb signed64
accumulator. Large positive carries and negative borrows preserve the original
result beyond both signed32 and unsigned32 ranges.

The 8-sample tile uses 4,352 bytes of threadgroup SRAM. A 32-sample tile uses
11,264 bytes and shares one decoded weight tile across four SIMD groups. Host
dispatch checks actual pipeline execution width, maximum threads and static
threadgroup memory against the conservative minimum capacity of the Metal
devices reported by `MTLCopyAllDevices`. The retained device array is released.
The existing 32-bit indexing limits, contiguous geometry and separate output
ownership are checked. Missing/unsupported matrix execution uses the original
scalar kernel. A mismatched source pin or unexpected compile/driver failure is
not disguised as supported execution.

An eligible first operation can compare the ordinary kernel and every
supported tile for its shape in two bounded rounds, bracketed by the ordinary
kernel, on the **same already-admitted output buffer**. Warmup is not scored.
The second round reverses the candidate order. No second large output or
parameter copy is allocated.
Input identities, versions, dtype/layout and storage frontiers are checked
around trials; unversioned inference tensors keep ordinary execution when a
new preference would need qualification. Only a repeatable gain greater than
3% and twice observed baseline spread selects the matrix candidate. Stop and
memory-pressure checks read trusted native flags/driver metadata, not model
or world callbacks. Real ordinary/cleanup failures propagate.

Calibration has a 250 ms soft elapsed budget checked at kernel boundaries,
a finite work/shape eligibility guard and at most eleven kernel calls on a
successful comparison. A
running GPU command is never killed to meet that deadline. Falling outside
eligibility retains the original operation; it does not reduce context or
limit the brain. A bounded, five-minute cache stores only shape/device/codec,
compiled-source identities and the preferred tile (or ordinary), never operands/results,
permissions or route authority. Existing RCC control payload accounting
includes the small inline arguments.

On the local M1/Torch 2.10.0, the reproducible
`tests/engine/tools/benchmark_metal_packed_i8_matrix.py` measured Standard primitive
median old/new times of 141.9/81.9 microseconds at `[32,64,64]`,
1,262.1/477.6 at `[32,256,4096]`, 4,036.5/1,715.1 at `[64,512,4096]`,
and 15,607.4/6,947.2 at `[64,1024,8192]` (samples, outputs, width).
The minimum paired A/B/A ratios were 1.37, 1.80, 2.09 and 2.16 respectively.
These include host dispatch/completion, not full-brain TPS, and do not prove
all shapes or hardware faster. Small/underfilled shapes can lose, which is
why the ordinary kernel remains a measured candidate.

The codec-general matrix primitive also passes Ultra26 arithmetic tests, but
the current Ultra production projection consumes floating activity and uses
its existing floating accumulation law. It is deliberately not replaced by
integer input conversion. Ultra codec primitive support is not a claim of
Ultra whole-brain acceleration.

Thirteen dedicated cases include all 256 I8 values against every raw sign and
strength, both matrix tiles, ragged/chunk boundaries, real signed64 carries,
missing/tampered source behavior, pipeline limits, live Standard cache
consumption and unversioned fallback. No model/brain was created or run.
The existing POSIX/Windows worker builders already bundle the entire shader
directory; the new shader is covered by that actual data rule.

Primary references: [Apple MSL specification, section 6.8.2](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf),
[Apple's SIMD-group matrix example](https://developer.apple.com/videos/play/tech-talks/10858/),
and [TensorFold's tiled SIMD-group projection](https://github.com/ashhart/TensorFold/blob/main/zig/kernels/metal/core/simd_qmm.metal).
This is original bounded-integer code using those execution techniques, not a
port of a foreign model or quantization method.

## Standard single-launch Metal decode

The actual Standard packed forward can issue one integer projection launch
for the warmed, bias-free, contact-free 672→2,016 single-token QKV shape on
the pinned M1 / macOS 26.3 / CPython 3.11.9 / Torch 2.10 runtime. It requires
Acceleration on, the original resident packed owner/kernel/dispatcher, and
the pinned runtime. Studio's serial Chat and Resume dispatcher may use the
launch alongside its own stdio control and device-reporting threads. Those
threads still deliver Stop and Steer; this path does not pause them, disable GC
or change signal delivery. A changed callback, audit observer, native add-on,
unrecognized Python thread, or competing placement policy keeps stock rows.
Other dimensions, learning, and Acceleration Off keep their existing paths.

A real exclusive M1 projection fixture checked matching output, weights and
RNG on both routes, including stock fallback for a peer thread and late Python
and native audit hooks. Five warmed synchronized pairs on that fixture favored
the single launch (4.02× median, 3.64× minimum). This is not a desktop decode or
whole-brain throughput measurement. Focused host/transport fixtures cover the
live admission and control paths without running a brain; desktop throughput
on the new live route has not been measured.

## Best Work on an explicit CUDA home

An eligible Best Work wave on an already selected `cuda:N` NVIDIA CUDA or AMD
ROCm device admits as many concurrent branch forwards as its available
allocation allows, up to the existing branch limit. An explicit non-default
owner stream keeps the existing shared-queue path. On the default stream, the
private queues wait for its input work; the default stream is never used as a
worker-thread launch queue. ROCm pins each private stream to one worker thread
and budgets both BLAS workspace pools for that pair. The branch queues drain before
private resources are released or results are delivered. This does not create
a new placement, change the packed backend, or grant CPU-tile fallback rights.
Automatic placement, ambiguous stream sentinels, graph capture, shared or
unverified CUDA memory, missing physical grants, typed source fences, and
unverified observers keep the serial path. If the reviewed grant changes
while the wave reserves resources, Omni releases that bid before starting
any branch on a private CUDA queue. The same-device serial reference
must match the complete result, cache, invocation and RNG state, and the joined
forwards must win the complete synchronized timing comparison. The offline
checks verify scheduling and resource lifetimes, not physical CUDA kernel
overlap or throughput.

For admitted CPU forwards and private CUDA lanes, a completed forward frees
its slot for the next ready forward while slower peers continue. The same
resource reservation bounds the number of live forwards; sampling and action
handling still consume results in owner order. Shared device queues still
finish their fixed group before starting another.

Basic can try overlapping CPU branches when Acceleration is on, including
full uncached forwards, cached decoding, and ordinary grown experts. Cached
prefill that would publish rotary controls stays serial; ordinary uncached
local phase calculations need no new control publication. The original owner
thread still performs every packed read and rotary
control check. Branches overlap only their private tensor and cache work, with
separate invocation and fast-weight state. Connected Basic uses the same
broker for each original region's condition and recall; those reads remain
on the issuing host, while the source graph and regional activity are checked
before delivery. The whole-wave gate compares their
outputs, retained activity, and RNG to serial execution and selects overlap
only after a complete timing win. It never changes the selected device or
grants access to another brain.

Cached prefill needing new rotary controls, active learning, optional
accelerator placement, and unsupported controls retain the original serial
path. That path can still reuse an already-measured CPU projection worker plan.
The source wiring is not a measured claim of Basic whole-branch speedup.

## Ultra typed Best Work waves

Solo and connected Ultra CPU branches, and eligible native MPS branches, can
enter the same whole-wave comparison gate. The
proof includes all portable cortical activity and the uncommitted result
candidate, not only output tensors. Source identities, retained pages,
invocation state, sampling RNG, and complete round costs remain part of the
comparison. Connected recall uses independently owned disposable readouts of
the same original sources. Held working context is frozen through a read-only
capsule for each private frame and result, never handed over as publication
authority. A rejected or slower candidate retains serial execution.

MPS uses fixed RCC-admitted cohorts: native scopes enter in order, every lane
drains before any scope can leave, and scopes exit in reverse order. Stop
releases waiting lanes; uncertain entry, drain, or retirement retains the
native cleanup owner instead of retrying decoding or restoring misleading
mode flags. Owned readback and real allocator/transfer observations remain
required. App/world callback escapes are not allowed inside a cohort.

This does not enable native whole-brain CUDA placement where Ultra's runtime
does not support it. Unsupported configurations retain their original
scheduling and eligible projection kernels on the selected device; nothing
moves a brain to CPU or changes learning. No hardware or whole-brain speed
result is claimed by the source wiring.

## Ultra floating-rate grouped decoding

The actual `ultra_device_projection.project` forward consumer can select
`ultra26_forward_f32_grouped`. This is not the unused integer entry: the
existing caller still gathers its original rate activity into FP32, projects
inside its original 32-row/256-column/128-sample tiles, applies independent
contacts, scale/store and bias exactly as before. Adjoint execution is
unchanged. No activation quantization, float matrix reduction or model
replacement is introduced.

Only integer coefficient decoding changes. Four adjacent contacts share one
sign byte and three strength bytes in registers. The outer `column=0..width-1`
loop and the single `sum += activity * float(coefficient)` operation remain in
their original ascending order; tails use the original decoder. Every decoded
coefficient equals the old sign2/strength5 value, including raw reserved codes
in primitive tests. The original scalar FP32 entry remains unchanged as the
bitwise oracle and ordinary fallback. No decoded weight matrix or second
output buffer is retained or allocated by selection.

The worker's metadata-only `metal_compile_mode` recorder observes the first
actual public shader compilation. It neither compiles at startup nor changes
environment/math flags. Optimized floating execution requires a successfully
witnessed Safe compiler, unchanged current flags and unchanged public/original
compiler code identities. Unknown, failed, Fast, replaced and unrecorded
contexts remain ordinary. Recorder state is attached to the process's actual
compile entry, shared across module aliases and never restored from a brain
export. The original compile API's signature, result and failures are retained.

The new forward variant additionally requires known shader source, existing
contiguous FP32 operands and either no instrumentation or the exact accounted
Ultra device mode/owner. Unsupported functionalization/tracing, unversioned
activity, changed input frontiers and non-beneficial/inconclusive timing retain
the ordinary path. The shared pure-kernel A/B/A selector overwrites the same
already-admitted result, stores only bounded source/shape preferences and keeps
Stop/pressure boundaries and real failures intact. Existing RCC allocations,
read pins, snapshots, post-projection learning and independent-contact handling
are not bypassed.

Strict tests compare **int32 storage bits**, not a tolerance, against the
unchanged old Metal entry. Cases cover every raw code/strength position,
cancellation, signed zero, subnormals, mixed exponents, ragged packed tails and
real production tile shapes. A real tiny `UltraTorchMatrixOwner` component
under Main-granted MPS ownership and `UltraDeviceActivity` consumes the selected
kernel and preserves scale/bias/repeated-contact epilogue bits. No brain or
full model was created or run.

`tests/engine/tools/benchmark_ultra_float_grouped_kernel.py` measures actual M1 kernel
controls only, excluding Python packing/gather/epilogue and whole-brain TPS.
At `[128,32,256]`, old/new medians were 306.6/201.3 microseconds with a minimum
paired ratio of 1.48; `[8,32,256]` measured 150.1/129.5 with ratio 1.13, and
`[128,32,252]` measured 220.2/162.2 with ratio 1.24. Some small/tail shapes lost,
so no universal speed improvement is claimed or forced.

The Safe-mode condition follows [PyTorch 2.10's actual Metal compile options](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/mps/OperationUtils.mm).
The packed-word reuse is original code using the same lossless decoding
principle as the existing integer kernels; it does not copy foreign weights.

## Ultra packed-byte tile staging

The actual Ultra projection's host-side `_base` stages the immutable sign2,
strength5 and resistance4 streams directly instead of constructing three
complete sequences of Python contact objects. Aligned columns copy bounded
row byte ranges; unaligned columns shift only the requested packed row bits.
Each destination row restores the existing canonical padding. No floating
weight matrix, changed codec, persistent decoded copy or extra model is used.
The existing byte-to-device transfer uses an owned bytearray/frombuffer view,
not a list of Python integers.

Resident matrices use their immutable byte streams. Paged matrices continue
through the existing `_Stream.read`/`UltraPagePool.borrow` and verified blob
path under live source read pins. Closure, generation ownership, digest
failures and RAM/disk leases remain authoritative. Public paged resident tiles
keep their original scratch admission and independent parallel-contact append;
device projection uses its existing larger admitted transfer scratch without
a duplicate reservation. Custom contact/codec/reader implementations and opaque
subclasses keep their original per-contact path rather than being silently
bypassed. Definition-time callable/code identities guard this fallback.

Packed validation also avoids decoding every coefficient when the ordinary
reader is unchanged: a two-bit reserved-code mask and an eight-lane strength5
predicate check packed words, while resistance4 needs only the original row
padding check. A custom reader retains the original validation loop and error
behavior. Tests compare all strength codes, random invalid streams and original
exception messages.

Thirteen pure staging cases cover every small row/column offset and tail,
wide byte boundaries, empty shapes, exact bytes/padding, forward/adjoint
equivalence, live paged pins, closed readers, changed generations, integrity
errors, and custom backend overrides. Profiling the real functions establishes
that the normal reachable path performs no per-contact decode/repack. An
actual tiny owned MPS projection at `[129,35,259]` crosses the production
128-sample/32-row/256-column boundaries with parallel contacts and is bitwise
equal to the old staging path. No brain or full model is created or run.

`tests/engine/tools/benchmark_ultra_packed_slices.py` uses byte-verified A/B/A controls
against the old contact-repacking path, with both sides already using the
current validator. On the local M1, three resident 32x256 slices measured
old/new medians of 44.67/0.483, 44.39/0.515 and 44.68/0.519 milliseconds;
minimum paired ratios were 90.49, 85.31 and 85.70. A verified paged 5x49 slice
measured 4.85/0.071 milliseconds with minimum paired ratio 56.76. These are
bounded **Python staging** measurements, not GPU arithmetic, learning speed or
whole-brain throughput. They must not be multiplied by the GPU kernel ratios.

## Reusing current Ultra packed tiles on MPS

Repeated real Ultra projections can retain their already-allocated sign2 and
strength5 byte tensors in the original device owner. They remain uint8 packed
streams, not floating learned weights, activations or another model. A miss
performs the original packing/transfers once; retention itself allocates no
device Tensor. Its small bounded metadata allowance uses the same RAM ledger,
and refusal leaves the original operation unchanged. At most 256 tiles per
owner are retained; larger projections keep a warm subset and compute every
other tile normally without cycling through and evicting that whole subset.

Eligibility binds the actual owner, source authority strong reference,
epoch/revision, snapshot issuer, allocator/policy, current Main grant,
geometry, original codec/transfer methods and Tensor/storage versions. Paged
snapshots may have distinct reader objects but must name the same current
canonical authority. Old snapshots, opaque/custom readers, unknown dispatch
modes, changed derived tensors and unsupported devices take the original
path. Nothing is serialized or restored as cache/route authority.

Learning/direct edits, restoration, resource rebinding and unload immediately
unlink the cache from the old source. Borrowed operands retain actual native
storage/RAM leases and cooperative read fences until use ends; no logical
invalidation credits live memory as free. Device admission, context reclaim
and close evict unborrowed optional tiles. Host RAM pressure composes packed
retirement with the existing prefix reclaimer under its single original retry.
Retired driver bytes remain tracked through synchronization, empty-cache and
fresh allocator observation. Genuine refusal, native failure and failed
cleanup still propagate under the original selected ceilings.

Sixteen dedicated tiny MPS cases cover the reachable projection's byte and
bitwise output identity, repeated fresh paged snapshots, actual owned device
mode, source/restore/rebind/close retirement, old graph behavior, changed
derived Tensor versions, cross-owner rejection, borrowed fences/real lease
lifetimes, bounded retention, Main selection changes and RAM/device pressure.
They do not create, train, load or run a brain/full model/provider.

`tests/engine/tools/benchmark_ultra_packed_tile_cache.py` measures repeated tiny
owned projections, including the original RAM/device admission, snapshot,
gather, unchanged scalar GPU math and epilogue; cache fill is excluded from
the repeated-use measurement. An isolated M1/Torch 2.10 run measured median
old/new 236.98/159.15 ms at `[3,35,259]` and 417.88/317.45 ms at
`[8,64,1024]`, with minimum paired A/B/A ratios 1.26 and 1.13. Earlier isolated
controls had minimum ratios as low as 1.01 at the smaller shape, illustrating
host/admission noise. These are not cold-start, all-shape, all-device or
whole-brain throughput guarantees, nor a reason to change RCC controls.

## Direct reads of owned contiguous Ultra activity

The real MPS projection can read its caller-owned contiguous activity directly
instead of constructing Python per-sample address lists, uploading address and
gather geometry buffers, allocating an FP32 copy and dispatching a gather.
The existing generated typed shaders carry the full input-row stride and
storage offset in their small admitted projection descriptor. Forward,
adjoint and independent-contact projections keep the original ascending
scalar product/add order. FP16/BF16 loads use exactly the old gather's FP32
conversion, and the existing scale/store/bias epilogue is unchanged. No learned
weight format or arithmetic precision changes.

This path requires the actual `UltraDeviceActivity` owner/factory boundary,
current allocator-owned storage, contiguous layout with unit last stride,
finite bounded address arithmetic and a witnessed unchanged Safe compiler.
Source storage offsets, flattened batch prefixes and the complete last read
are checked against actual storage bytes and uint32 addressing. Original
address/storage/source-factory method identities and the actual compiled
shader/common/generated-source provenance must remain canonical. A live
cooperative source read fence and version frontier cover every consuming
kernel. These are ownership checks, not new allocation controls or OS page
locks. Unsupported layouts, instrumentation, devices, compiler provenance or
custom methods retain the original gather path.

Direct kernels retain nonfinite-input rejection even for zero-sign contacts;
they do not silently skip the old validation by avoiding a copy. Strict tiny
component cases compare raw storage bits to the unchanged old-gather Metal
path for FP32/FP16/BF16, signed zero, subnormals, cancellation, mixed exponents,
nonzero storage offsets and `[129,35,259]` batch/row/column boundaries. Forward,
adjoint, bias and independent contacts are covered, alongside rejected writes
to fenced inputs, bad address geometry and custom-source fallback. No brain,
full model, training run or provider is used.

`tests/engine/tools/benchmark_ultra_direct_activity.py` uses complete owned MPS
projection A/B/A controls, with packed-byte residency warm for both sides and
the original scalar math/epilogue. Local M1/Torch 2.10 medians old/direct were
258.37/184.61 ms at `[3,35,259]`, 454.10/312.10 ms at `[129,35,259]`, and
467.01/326.20 ms at `[8,64,1024]`. Minimum paired ratios were 1.27, 1.43 and
1.39. These include real admission and source-addressing costs, not only a
toy kernel. They are not whole-brain/cold-start/all-device guarantees, and
must not be multiplied with timings from different ownership contexts.
