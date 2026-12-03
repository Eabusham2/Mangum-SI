# Windows ARM64 native builds and reviewed artifact intake

Normal Windows-on-Arm packages pair the native Electron shell with a native
ARM64 worker. `package:win:arm64` and the Windows release workflows prepare
the pinned native dependencies, worker, and available native sidecars from
the same source. This is the default build route; it does not need a
pre-existing promotion bundle or physical-device performance receipt.
See [release packaging](../RELEASE.md) for the normal commands.

The steps below also support manually preparing native inputs and reviewing
prebuilt signed packages. Reviewed-artifact intake is an optional alternative
to the normal source build, not a feature-enabling switch.

## Prepare the exact inputs

- Windows 11 ARM64 and [native CPython 3.11.9](https://www.python.org/downloads/release/python-3119/),
  not the x64 Python installer. Run from the Visual Studio ARM64 native-tools
  environment with both host and target set to ARM64. Record the approved
  `VCToolsVersion` and `WindowsSDKVersion` (drop the trailing backslash).
- [Apache Arrow 26.0.1 source](https://arrow.apache.org/release/26.0.1.html)
  `apache-arrow-26.0.1.tar.gz` with the ASF-published SHA-512 pinned in the
  script. This uses the [tag's native MSVC setup](https://github.com/apache/arrow/blob/apache-arrow-26.0.1/.github/workflows/cpp_windows.yml)
  and keeps the security fixes in the 26.0.1 release. Do not supply anyone
  else's PyArrow wheel.
- [PyYAML 6.0.4 source](https://pypi.org/project/PyYAML/6.0.4/#files)
  `pyyaml-6.0.4.tar.gz` with the PyPI-published SHA-256. It has no matching
  CPython 3.11 Windows ARM64 wheel. The builder creates it as pure Python for
  Arrow's build-time `libcst` only; neither is a worker dependency.
- A local wheelhouse with the native upstream and build-tools locks, both
  downloaded using the native Python. These exact dependencies include the
  official ARM64 PyTorch, NumPy, ijson, imageio-ffmpeg, and SoundFile wheels.

From the repository root, replace the paths and version labels below with your
prepared inputs. Use short staging paths to avoid Windows compiler path limits.

```powershell
$reviewedMsvc = 'REPLACE_WITH_REVIEWED_MSVC_VERSION'
$reviewedSdk = 'REPLACE_WITH_REVIEWED_SDK_VERSION'
python -I -m pip --isolated download --no-deps --require-hashes --only-binary=:all: `
  -r engine/locks/windows-arm64-candidate-upstream.lock `
  -r engine/locks/windows-arm64-candidate-arrow-tools.lock -d C:\owoa\wheels

python -I scripts/build-windows-arm64-dependency-candidate.py `
  --arrow-source C:\owoa\apache-arrow-26.0.1.tar.gz `
  --pyyaml-source C:\owoa\pyyaml-6.0.4.tar.gz `
  --wheelhouse C:\owoa\wheels --output-directory C:\owoa\candidate `
  --msvc-toolset $reviewedMsvc --windows-sdk $reviewedSdk
```

The output directory must not exist. Python installs are wheel-only and offline
after the wheelhouse is prepared. Arrow CMake may fetch its own checksummed
bundled C++ dependencies. The script refuses any unverified source, missing
wheel hash, architecture mismatch, or failed build/probe. It leaves partial
work in the new staging directory for inspection without a success receipt.

## Read the evidence

The builder compiles and repairs `pyarrow-26.0.1-cp311-cp311-win_arm64.whl`,
verifies actual ARM64 PE modules and bundled Arrow/Parquet DLLs, then adds its
digest to `windows-arm64-candidate-resolved.lock`. A fresh runtime venv must
pass `pip check`, compressed Parquet and Arrow IPC roundtrips, and bounded
fixtures for Torch/NumPy, safetensors, JSON, PDF, images, libsndfile and Win32
encoded audio. These are local dependency fixtures; no brain is loaded.

`dependency-qualification.json` is written only after those checks. It records
the interpreter/toolchain, exact source and wheel hashes, and the dependency
results. It does **not** qualify a frozen worker by itself.

## Freeze a worker separately

On the same native ARM64 host, with the same native MSVC/SDK environment,
PowerShell 7, Git, Node.js, and the project's exact JavaScript dependencies
already installed, use the private interpreter from the dependency stage:

```powershell
& C:\owoa\candidate\runtime-python\Scripts\python.exe -I `
  scripts/build-windows-arm64-frozen-candidate.py `
  --dependency-receipt C:\owoa\candidate\dependency-qualification.json `
  --output-directory C:\owoa\freeze
```

The wrapper makes a source inventory and a disposable, separate build tree.
It stages the same pinned Vulkan build inputs as Windows CI, invokes the
existing kernel/PyInstaller build there, checks that the worker, bundled
Python, Arrow/Parquet, and libsndfile are actual ARM64 PE binaries, and runs the existing worker health
smoke without making or loading a brain. The checkout's `engine-dist` is not
touched. The v2 `worker-qualification.json` binds the full desktop engine and
frozen-worker file inventories, the original source inventory, and a byte-for-byte
copy of the dependency receipt to the health result. Record the SHA-256 printed
by the trusted freeze run; the package step needs that digest. An older receipt
that hashes only the EXE and Python DLL cannot be used here.

## Package and smoke the exact worker on Windows ARM64

Use native ARM64 Node.js and the same source checkout as the freeze. Use a
disposable test environment without an installed Studio release for the NSIS
smoke: the normal installer identity is preserved. Supply the original receipt
and the digest recorded from the freeze (not a digest taken from an untrusted
replacement):

```powershell
$env:OMNI_NATIVE_ARM64_WORKER_RECEIPT = 'C:\owoa\freeze\worker-qualification.json'
$env:OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256 = 'REPLACE_WITH_ORIGINAL_LOWERCASE_SHA256'
npm run package:win:arm64
if ($LASTEXITCODE -ne 0) { throw 'Native ARM64 package qualification failed.' }
pwsh -NoProfile -File scripts/checks/smoke-windows-package.ps1 -Arch arm64 -ExpectedWorkerArch arm64
```

With both inputs set, the normal Windows wrapper builds the desktop but does
not rebuild the worker. It packages the sealed source-engine and frozen trees,
rechecks the copied files and native Mini Vulkan sidecar, and emits an NSIS
installer and ZIP named `*-Windows-arm64-native-candidate.*` under the freeze
stage's `desktop-native-arm64-candidate` directory. That output directory must
not already exist. Invalid evidence is rejected; when neither input is supplied,
the wrapper takes the normal worker path, which needs x64 Python. The candidate
path rejects stable release, signing, and the normal x64 CUDA stage.

To prepare a separate RTX Spark sidecar for this **unsigned** candidate, use
native Windows ARM64 Python and the native Visual Studio ARM64 build tools.
The profile downloads only the hash-pinned Windows ARM64 components from
[NVIDIA's CUDA 13.4.3 manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.3.json):

```powershell
python -I scripts/stage-mini-cuda-sidecar.py --profile windows-arm64-native-spark --output-directory 'C:\owoa\cuda-arm64'
if ($LASTEXITCODE -ne 0) { throw 'Native ARM64 CUDA sidecar staging failed.' }
$env:OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE = 'C:\owoa\cuda-arm64'
```

Set that optional stage before packaging and keep it set during smoke. The
packager and smoke verify the DLL, worker, source and two packaged copies
against the original stage without adding it to the sealed CPU worker.
Clear all three candidate variables when returning to normal packaging.

The smoke command verifies the exact sealed payload and Vulkan files in both
the expanded ZIP and silent NSIS install, runs worker health without a brain,
and checks the installed desktop shell. Its separate
`windows-native-arm64-candidate-smoke.json` is not a release receipt. Stable
promotion still requires reviewed dependency redistribution, signed installed-app
and production codec evidence, and hardware qualification of the exact native
RTX Spark CUDA bytes in the final pair. A successful candidate smoke does not establish
neural acceptance, GPU correctness, or GPU speed.

## Stable verifier handoff (offline, no publication)

### Prepare the signed package pair locally

Use the same frozen native worker and native CUDA stage above from a clean
checkout of the exact release commit. In the local Windows ARM64 packaging
shell, supply your normal Windows signing credentials, then opt in:

```powershell
$env:OMNI_NATIVE_ARM64_SIGNED_COMMIT = 'REPLACE_WITH_VERIFIED_40_HEX_COMMIT'
$env:OMNI_EXPECT_SIGNED = '1'
npm run package:win:arm64
if ($LASTEXITCODE -ne 0) { throw 'Signed native ARM64 qualification packaging failed.' }
pwsh -NoProfile -File scripts/checks/smoke-windows-package.ps1 -Arch arm64 -ExpectedWorkerArch arm64
```

This leaves the unsigned candidate directory untouched. It puts canonical
package names and the commit-bound smoke receipt under
`desktop-native-arm64-signed-qualification`. Signing covers the installer and
desktop shell without changing the sealed worker files. Smoke checks both
layouts and requires the same timestamped signer on all three signed files.
The signed smoke receipt is still not promotion approval. To collect the codec evidence needed for promotion,
set `OMNI_NATIVE_ARM64_CODEC_BUNDLE` before smoke to the full path of the
already provisioned, reviewed native codec cache directory (the folder with
`receipt.json`, matching sources and notices, and `ffmpeg.exe`). The installed
worker checks every pinned file, then uses its production codec paths to
round-trip four synthetic H.264 frames and decode synthetic AAC across the
Win32 audio pipe. The probe neither provisions a codec nor loads a brain.
An unpinned system FFmpeg is not a substitute.

On physical RTX Spark hardware, also set `OMNI_NATIVE_ARM64_CUDA_PROBE=1`
before signed smoke. The installed worker uses the matching SM 12.1 WDDM
adapter, the graphics-driver identity reported by [NVIDIA NVML](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlSystemQueries.html),
and the original packaged CUDA DLL. It compares a bounded synthetic tile with
the native packed CPU implementation, including host transfers and GPU
synchronization, then closes the private context. It writes a receipt only
when the outputs match bit for bit, CUDA wins the paired median, and retirement
is acknowledged. This is tile evidence, not a speed measurement for a whole
chat or proof of compatibility with unrelated NVIDIA devices.

Local signed smoke needs **both** installed probe records for promotion.
Clear the signed-mode and probe variables along with the candidate variables
before normal packaging.

### Optional hosted handoff

Before review, read the local outputs without building, installing, or copying
them. Run from the repository checkout, using the commit tested by the signed
smoke:

```sh
node scripts/checks/verify-native-windows-arm64-release-intake.mjs --draft \
  /path/to/signed-packages /path/to/dependency-evidence "$VERIFIED_RELEASE_COMMIT"
```

This prints a hash-bound review draft only when both package files and the
recorded native evidence agree. The draft marks redistribution as unreviewed,
and stable intake rejects its format even if its hash is pinned. An independent
reviewer must author the final receipt and provide its SHA-256 separately.

Without a prebuilt approval for the exact tagged source, stable releases build
the native ARM64 worker from that source. To use the stricter reviewed-prebuilt
route instead, once its signed package and physical-device evidence have
been independently reviewed, stage these six
files in the review run's same-repository Actions artifact named
**omni-native-windows-arm64-promotion**:

- In **release/**: the final stable-named Windows ARM64 NSIS installer and ZIP,
  and **windows-package-smoke-arm64.json**.
- In **review/**: **windows-arm64-release-promotion.json**,
  **dependency-qualification.json**, and **windows-arm64-candidate-resolved.lock**.

To make the reviewed bundle the automatic choice for that tag, a release
maintainer records it in the repository's Actions configuration variable
**OMNI_WINDOWS_ARM64_RELEASE_REGISTRATION** as one line:

`TAG:SOURCE_COMMIT:ARTIFACT_RUN_ID:APPROVED_RECEIPT_SHA256`.

Use the producing run's numeric ID and the receipt digest obtained separately
from the trusted release reviewer, not from the downloaded archive. A
registration for another tag is ignored; a registered tag with a different
source commit stops. A maintainer can override the registration by manually
dispatching **Stable release** with both **arm64_native_run_id** and
**arm64_native_approval_sha256**. An incomplete override is refused.

The intake job checks the data without running it; the normal publish job
checks it again alongside the other platforms. A mismatched or incomplete
bundle stops the release instead of falling back to the emulated ARM64 package.
Both checks require the signed native smoke with its installed codec and CUDA
probes. A generic Windows smoke is not enough even with a pinned review receipt.
The **review/** files are not published.

### Verify the reviewed promotion bundle

Once independent native Windows testing and release review are complete, stage
the **final signed** ARM64 ZIP, NSIS installer, and
`windows-package-smoke-arm64.json` in a fresh full release artifact set, using
the normal stable names. The unsigned `*-native-candidate` artifacts and smoke
are not valid inputs. Keep the reviewed promotion receipt, untouched
`dependency-qualification.json`, and `windows-arm64-candidate-resolved.lock`
together **outside** the release artifact directory. Pass the promotion receipt
SHA-256 from the trusted release reviewer independently of the artifact bundle:

```sh
node scripts/checks/verify-release-artifacts.mjs --directory /path/to/assembled-release \
  --source-commit "$VERIFIED_RELEASE_COMMIT" \
  --windows-arm64-native-promotion /path/to/review/windows-arm64-release-promotion.json \
  --windows-arm64-native-promotion-sha256 "$REVIEWED_PROMOTION_SHA256"
```

The v1 `omni-windows-arm64-release-promotion` receipt binds `appVersion`,
`sourceCommit`, `packageSmokeSha256`, and the Windows `signerThumbprint` to the
reviewed evidence below. Every SHA-256 is lowercase. The original final smoke
must record successful silent NSIS installation, native shell launch, valid
timestamped signatures on both desktop executables and the installer, and the
normal package/worker health, portability, legal and Mini CUDA custody evidence.
Both `zip.nativeWorker` and `nsis.nativeWorker` record `workerPeMachine`,
`pythonPeMachine`, `nativeFormatLibrariesPeVerified`, and the same
`workerExecutableSha256`, `pythonDllSha256`, and `payloadInventorySha256`.

- `dependencies` records those same three payload hashes plus
  `runtimeWheelLockSha256`, `dependencyReceiptSha256`,
  `redistributionReviewed: true` and the `reviewReference`. The verifier reads
  both companion files and expects the tagged source's native wheel closure
  with its single source-built ARM64 Arrow wheel pin.
- `codecs` records `hostArchitecture: "arm64"`, `workerExecutableSha256`,
  `installedApplicationTested: true`, `win32EncodedAudioRoundtrip: true`,
  `h264Mp4Roundtrip: true`, and the tested FFmpeg `runtimeId` and
  `binarySha256` from the pinned external Windows ARM64 runtime. An APNG or WAV
  fallback is not that evidence.
- `cuda` records `hostArchitecture: "arm64"`, `workerExecutableSha256`,
  `device: "rtx-spark"`, `physicalDeviceTested: true`, `driverVersion`,
  `computeCapability: "12.1"`, `binaryPeMachine: "arm64"`, and the sealed
  `binarySha256` and `sourceSha256` from both installed package layouts.
  For `operation: "mini-littlebit-ordered-f64"`, record equal
  `cpuOutputSha256` and `cudaOutputSha256`, `fallbackObserved: false`, at least
  three measured `samples`, and positive `cpuMedianMs`/`cudaMedianMs` showing
  faster CUDA execution with the actual packed path and its transfers.

The verifier checks the records against the actual artifact hashes and the
locally available verified Git commit; it does not perform Authenticode,
codec, or GPU testing itself. No qualifying prebuilt bundle is checked in.
With no promotion input, release verification instead checks the native
source-package receipt, resolved dependency lock, source commit, actual ARM64
payloads, and same-stage sidecar integrity. The receipt scope is
`native-windows-arm64-source-package-smoke`; it does not assert physical
codec or GPU performance. An explicit but invalid reviewed promotion is
rejected rather than silently substituted.
