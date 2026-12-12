# Local accelerator dependencies

Omni uses its own saved brain and packed connection formats on every supported
runtime. Installing an SDK does not download a replacement model or qualify an
accelerator's arithmetic.

Your existing CPU, CUDA or Metal runtime stays unchanged. A selected local
accelerator runtime is prepared in a separate app-owned cache and selected only
on a new, unloaded worker launch. Recognized Linux accelerator hardware starts
an owner review for public dependency preparation in the background; declining
keeps the existing runtime and performs no download. On a known
NPU-only or TPU-only host, the first new worker can select that runtime
automatically. An explicit Python/backend choice, known CUDA/AMD/Intel GPU, or
ambiguous mixed-vendor host preserves the existing runtime and requires an
explicit unloaded choice. Storage-only accelerator allocations do not change
the compute backend. A running brain is never switched or restarted by SDK
discovery.

## Public packages and vendor runtimes

| Selected runtime | Owner-reviewed public dependencies | Separate requirements |
| --- | --- | --- |
| Ascend NPU, Linux x64/arm64 | Python 3.11, CPU Torch 2.14.0, TorchNPU 2.14.0 and Omni's engine dependencies | A matching Ascend driver and CANN 9.2.x |
| Google TPU, Linux x64 | Python 3.11, CPU Torch 2.14.0, TorchTPU 0.2.0, libtpu 0.0.52 and Omni's engine dependencies | An assigned compatible TPU and host driver; libtpu has Google Cloud Platform terms |

The NPU/TPU environments use the vendor-tested CPU Torch dependency because
vendor backends cannot be assumed to coexist with a CUDA accelerator in one
PyTorch runtime. This does not alter your original CUDA environment or translate
the brain to floating-point master weights. Available devices are rediscovered
inside the selected runtime; unavailable devices are not advertised as working.

Generic local LPU support uses a vendor-registered Torch tensor runtime with
real device capacity, synchronization and packed-operation qualification. This
NPU/TPU installer does not assign an LPU vendor or replace that runtime. Online
assistant providers are separate from local device execution.

For a compatible vendor environment you already installed, launch Studio with
`OMNI_PYTHON` pointing to that environment's Python executable and
`OMNI_TORCH_ACCELERATOR_BACKEND` set to `rocm`, `xpu`, `lpu`, or `graphnpu`.
For example, use AMD's ROCm Torch on a supported Radeon/Instinct machine, Intel's
XPU Torch for a compatible Intel GPU, or a supported OpenVINO/Vitis AI/QNN
environment for a graph NPU. The environment needs Omni's engine dependencies
with the vendor build of Torch in place of CPU Torch. Newly started workers
prefer that environment; an existing running worker is not replaced. The
standard packaged worker remains the fallback if startup fails, and only rows
with a measured compatible native route can accelerate Mini. No SDK or driver
is assumed to work on a platform the vendor does not support.

The public dependencies install only into Omni's own cache. No existing Python,
site-packages, model files or saved brains are modified. If a suitable Python is
unavailable, Omni downloads a size- and SHA-256-pinned
[python-build-standalone](https://github.com/astral-sh/python-build-standalone)
release from its upstream GitHub release hosts. It does not use a frozen
PyInstaller worker as `python -m venv` or inject SDK packages with `PYTHONPATH`.

The accelerator wheels are version-pinned but are not yet independently
SHA-256-locked as a complete target-specific dependency closure. Before the
first network install, Studio lists the recipe, top-level packages, indexes and
this executable supply-chain risk in a fail-closed owner dialog. Only a receipt
created after that review is reusable; older cache receipts are ignored. A
declined or unavailable review leaves existing, bundled and user-managed
runtimes available without contacting a package index.

Missing vendor runtimes produce their official setup link. Omni does not bypass
customer access, invoke a guessed installer or claim that public wrappers alone
are a working native backend. Huawei's CANN license restricts standalone
redistribution. See
[Ascend's compatibility table](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md),
[CANN's license](https://www.hiascend.com/en/legal/cannua-download) and
[TorchTPU setup](https://github.com/google-pytorch/torch_tpu/blob/main/README.md).

## Portable packaging

The app packages the setup helper and reviewed dependency manifest with its
existing `engine/` resources, so first-run SDK setup does not need a separate
source checkout. Public Python/SDK payloads can also be prepared on a matching
Linux packaging host:

```sh
node scripts/bundle-accelerator-sdk.mjs npu --review-network-install
```

The required flag is the packaging owner's explicit acknowledgement of the same
unhashed executable-wheel risk printed by the command.

This optional command creates a relocatable public dependency environment under
`engine/accelerator-sdks/`, already included by the existing engine resource rule.
It preserves package license files and install receipts. The packaging host
needs the matching external vendor runtime to verify imports, but that runtime
is not copied into the app. TPU's complete environment is not automatically
bundled because it includes vendor-licensed libtpu; it stays a device-side
download until redistribution has been separately reviewed.

Developer launch selection uses the trusted `acceleratorSdkBackend` supervisor
option or `OMNI_ACCELERATOR_SDK_BACKEND=npu|tpu`. These are trusted launch
settings, not renderer/model-supplied executable paths. Source SDK launches are not a
substitute for `OMNI_PACKAGED_ENGINE_REQUIRED=1` packaged-worker verification.

NPU workers default `TORCH_NPU_FALLBACK_CPU_DISABLE=1` before Python starts. An
explicit `0` remains respected, but cannot qualify hidden CPU work as native
NPU arithmetic. Imports and dependency checks are only setup checks; real
packed-operation qualification, live hardware performance, and full-brain
integration require their own evidence.
