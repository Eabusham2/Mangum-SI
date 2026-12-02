# Stable releases

Omni AGI Studio releases are built from an immutable `vMAJOR.MINOR.PATCH` tag
whose value exactly matches `package.json`. The tagged commit must be contained
in `main`; release jobs deliberately reject tags cut from another branch.

## Required native artifacts

| Platform | Architectures | Formats | Worker |
| --- | --- | --- | --- |
| Windows | x64, ARM64 shell | NSIS, ZIP | x64 on x64; x64-emulated on ARM64 |
| macOS | Intel x64, Apple Silicon ARM64 | DMG, ZIP | native |
| Linux | x64, ARM64 | AppImage, DEB, tar.gz | native |
| Android | API 26+ | debug-signed APK, release unsigned APK | same desktop brain over the paired gateway |
| iOS/iPadOS | current Xcode device target | unsigned IPA | same desktop brain over the paired gateway |

Mobile marketing versions exactly match `package.json`. Android `versionCode`
and iOS `CURRENT_PROJECT_VERSION` share the stable numeric mapping
`MAJOR * 10000 + MINOR * 100 + PATCH`; release `2.0.0` uses build number
`20000` on both platforms.

Electron Builder uses target-native x64 suffixes on Linux: `x86_64` for
AppImage, `amd64` for DEB, and `x64` for tar.gz. The package smoke, upload
patterns, and release verifier share one naming helper so these are not
mistaken for missing artifacts.

The final publish gate replaces spaces in package filenames with periods before
writing release metadata or uploading assets. This matches GitHub's public
asset-name rules, so every entry in `SHA256SUMS.txt` and
`RELEASE-MANIFEST.json` is the exact downloadable filename.

Each native-host job checks Python syntax and focused Node/UI contract suites,
builds the Electron application and PyInstaller brain worker, verifies their
machine architectures, checks packaged-worker health without creating a brain,
and opens the packaged desktop shell without training. Neural learning,
retention, generated media, and installed-app restart remain separate live
acceptance gates; CI packaging success does not prove them. The macOS job
validates the DMG and extracts the ZIP. The Linux job independently extracts
the AppImage, DEB, and tarball and checks their desktop and worker machine
types. The Windows job expands the ZIP and silently installs NSIS before
checking both layouts. A workflow file or locally produced archive is not
release evidence by itself.

The full Node suite, Python neural suite, and 10k-row stress fixtures
remain available for manual or dedicated acceptance runs, but are not hosted
package-CI prerequisites. Package CI runs an explicit fast code, security,
release-integrity, and UI-contract selection on each desktop platform. This
is a documented coverage boundary, not a claim that large-scale training,
retention, or every application feature has passed live acceptance.

The Android release job runs unit tests and a host-backed API 35 emulator test
that pairs, streams a visible chat turn, and streams a 2 MiB attachment. It
publishes the verified installable debug-signed APK and a separately named
unsigned release APK for custom signing. The iOS release job runs its native
unit/UI suite against the same gateway protocol and publishes an unsigned IPA
for inspection or later custom signing. The unsigned mobile packages are never
described as directly installable or signed. Both mobile jobs bind their
package hashes, variant, emulator evidence, and observed signing state into
records consumed by the final release verifier.

The six desktop labels are listed in GitHub's current
[hosted-runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).
Each job records its actual platform and architecture in its package evidence.
Windows ARM64 uses a native Electron shell and the explicitly labeled x64
worker through Windows 11 emulation. The pinned CPython 3.11.9, PyTorch, and
PyInstaller all have official ARM64 builds; the **exact current lock** does not
have a self-contained ARM64 equivalent. The November 27, 2026 index check found
no compatible wheel for `pyarrow==22.0.0`, `numpy==2.2.6`,
`ijson==3.4.0.post0`, or `imageio-ffmpeg==0.6.0`. The universal
`soundfile==0.13.1` wheel does not bundle the required ARM64 libsndfile DLL.

Newer official builds list ARM64 wheels for [NumPy 2.4.6](https://pypi.org/project/numpy/2.4.6/#files),
[ijson 3.6.0](https://pypi.org/project/ijson/3.6.0/#files),
[imageio-ffmpeg 0.8.2](https://pypi.org/project/imageio-ffmpeg/0.8.2/#files),
and [SoundFile 0.14.0](https://pypi.org/project/soundfile/0.14.0/#files).
These are candidates, not reviewed Omni pins. [PyArrow 26.0.1](https://pypi.org/project/pyarrow/26.0.1/#files)
does not list a Windows ARM64 wheel either; the [upstream support issue](https://github.com/apache/arrow/issues/47195)
tracks the gap. Wheel availability does not change the policy of excluding the
FFmpeg executable shipped in the imageio-ffmpeg wheel.

To repeat the metadata check, run this with Python and the existing `packaging`
library (it can run from any OS):

```sh
python -B scripts/qualify-windows-worker-dependencies.py
```

It reads the default Windows lock and queries official PyPI/PyTorch metadata
for that exact CPython version. It does not download or install wheels, change
the lock, inspect binaries, or qualify a worker. Zero exit means the metadata
queries succeeded, not that ARM64 is supported. To change the release target,
review the full hash-locked ARM64 dependency closure, then build and smoke-test
the installed native worker, including Arrow/Parquet and audio/video paths.
The x64 Windows-on-Arm CUDA sidecar cannot be carried into an ARM64 worker;
the native rollout would also have to qualify an equivalent acceleration route.

The local [Windows ARM64 native qualification](v2/windows-arm64-native-qualification.md)
lane can feed a sealed, health-checked native worker through the usual NSIS/ZIP
packager, optionally with a separately staged native ARM64 RTX Spark sidecar.
Its unsigned artifacts and smoke receipt are explicitly candidate-only;
tags without a native approval still use the x64 worker and same-run x64 CUDA sidecar.
An explicit local signing mode can prepare the canonical native package pair
and commit-bound smoke receipt without altering the sealed worker.
The final release verifier can also [verify a reviewed native ARM64 promotion offline](v2/windows-arm64-native-qualification.md#stable-verifier-handoff-offline-no-publication).
It requires independently pinned evidence for the exact signed package pair,
installed native codec path, and physical RTX Spark CUDA results. The stable
workflow prefers an [independently reviewed bundle](v2/windows-arm64-native-qualification.md#optional-hosted-handoff)
when it is registered for that exact tag and commit. A manual override
requires its own explicit run ID and reviewed receipt digest.

The Intel macOS runtime remains on PyTorch 2.2.2, the last native Intel wheel.
Transformers, Accelerate, Tokenizers, and the retired external-foundation loader
are not worker dependencies. Every desktop job runs `pip check`, imports the
native OmniCortex runtime against its pinned PyTorch/NumPy/safetensors stack,
and checks the packaged worker's health response without neural training.

Desktop worker packages use a reviewed CPython 3.11 patch and one target lock
from `engine/locks`. Linux x64/ARM64 uses 3.11.16; macOS Intel/Apple Silicon
and the Windows x64 worker (also used by the Windows ARM64 shell) use 3.11.9,
the final macOS/Windows 3.11 binary published in setup-python's manifest. The
installer rejects a different patch release so the interpreter cannot drift.
Every runtime dependency, applicable transitive dependency, platform helper,
and PyInstaller is an exact version bound to the SHA-256 of one reviewed binary
wheel; source distributions are disabled. `scripts/install-engine-lock.py`
validates each target-specific closure, selects the lock from the interpreter's
actual OS and architecture, force-reinstalls only those hashed wheels, checks
the installed versions, and runs `pip check`. Both engine build scripts call
that installer before PyInstaller. `OMNI_SKIP_BUILD_DEPENDENCY_INSTALL=1` is
safe only after the same lock was provisioned: skip mode still rejects Python
versions or installed distributions that differ from it.

macOS Intel additionally pins NumPy 1.26.4 and PyArrow 17.0.0 because newer
reviewed releases no longer publish the required Intel CPython 3.11 wheel.
The default Linux and Windows locks select `2.10.0+cpu` from PyTorch's CPU
index; macOS locks select their native Torch wheels from PyPI. Hash checking
applies to both indexes.

The packed CPU library is compiled for the selected Python process. On Windows,
the builder discovers Visual Studio's C++ tools and initializes the matching
target, including the x64 worker used by an ARM64 shell. A separate stdlib-only
process loads the built library, verifies its ABI and required exports, and exits
before the library is adopted. The worker health check also verifies its packed
library. These checks do not create a brain or run neural training.

### Windows encoded microphone checks

Windows CI and stable-release jobs require
`python -I scripts/run-windows-live-audio-tests.py` after installing the CPU
worker lock. The synthetic WebM/Opus clip goes through a real fixture FFmpeg
and Win32 subprocess pipes; the test checks the full decoded PCM and tail,
exact codec reuse, deadline retirement, and refusal of incomplete input. A
skipped case fails the gate. The ARM64 job uses its x64 Python worker under
Windows emulation. This check uses no brain, renderer, or microphone and does
not validate the packaged app or the provisioned production FFmpeg download.

Optional physical acceptance, on a Windows machine with an existing
audio-capable, disposable Connected Mini test instance and a consenting
operator. Neural capture updates the test instance.

1. In **Camera & screen**, choose **Microphone → Neural → Stream**, then press
   **Start** and grant access. Use a short, non-sensitive sound. If prompted,
   approve the app-managed verified codec; a PATH FFmpeg alone does not
   qualify this session. Wait for **Accepted** under **Quality, snapshots &
   activity** to increase while Chat is idle.
2. Without restarting capture, send an ordinary chat message and check that
   a complete clip pauses the active reply. Select **Resume** and verify that
   the same reply continues. A reply that finishes before a clip arrives is
   inconclusive.
3. Press **Stop** and confirm that the capture status turns off and Windows's
   microphone-use indicator clears. Record the app version, OS and worker
   architecture, and outcomes; do not retain or share audio.

### Mini CUDA in standard Windows and Linux desktop packages

The normal Windows x64 and Linux x64/ARM64 CI and stable-release jobs build a
small direct Mini CUDA library from the checked-in kernel using the [pinned
NVIDIA CUDA 12.8 Update 1 compiler and runtime archives](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json).
On Linux ARM64, the native Ubuntu runner uses NVIDIA's `linux-sbsa` archives.
For Windows ARM64, a Windows x64 build job compiles the RTX Spark sidecar
with NVIDIA CUDA 13.4.3. The ARM64 shell uses the existing emulated x64 worker,
so the sidecar is also x64. RTX Spark needs a compatible NVIDIA Windows driver.
The CUDA Runtime is linked into that library. The installer keeps the original
CPU Torch worker; it does not bundle CUDA Torch, the toolkit, or a GPU driver.
The package carries the same sealed library and manifest in the frozen and
source worker trees, plus the supplied NVIDIA license. The Windows ZIP and
NSIS install, and the Linux AppImage, DEB, and tarball, must all verify these
bytes before an official release can publish. macOS is unchanged.

End users do not build the kernel or install the CUDA Toolkit. This path is
only for Mini Chat projections: it runs beside CPU Torch, identifies the
NVIDIA device by CUDA UUID, and uses NVIDIA's driver-supplied NVML to measure
dedicated capacity. On Linux, explicitly driver-identified integrated devices
such as [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) use
measured host availability and a lease in the existing system RAM pool. On
[RTX Spark](https://docs.nvidia.com/rtx-spark/rtx-spark-porting-guide/latest/uma/umacuda.html),
Mini also checks the live WDDM local budget of the exact CUDA adapter and
charges it to the same host RAM pool. GPU execution needs a compatible driver,
admitted memory, and successful exactness and timing checks; otherwise Mini
keeps CPU execution. The CUDA 12.8 builds cover Pascal through Blackwell and
include a PTX fallback. The separate RTX Spark sidecar targets SM 12.1.
These are build targets, not physically validated devices:
artifact checks and worker-health smoke do not establish GPU correctness or speed.

### Mini Vulkan in standard Windows and Linux packages

Packaging installs build-time shader inputs and compiles the Mini Vulkan
bridge for the actual worker architecture. Smoke checks verify the exact
compiled bridge and shader in both the packaged source and frozen worker.
The Vulkan loader and GPU driver come from the host, not the installer.
Windows ARM64 uses its x64 worker and requires a driver that can load Vulkan
for that worker. A Vulkan implementation without a compatible compute queue
and measurable physical memory remains CPU-only for Mini.

### Optional developer CUDA-Torch worker

The standalone worker builders still default to CPU Torch. For a source build on
native Linux x86_64 or Windows x64, set `OMNI_ENGINE_BUILD_PROFILE=cuda128`
before invoking the existing worker builder. Use the same platform-specific
CPython patch as above, a separate Python environment, a CUDA 12.8 Toolkit
with `nvcc` and its host compiler, and the toolkit's normal build-time library
search path. The worker builders replace their repository-local `engine-dist`
and `.engine-build` directories as usual.

```sh
OMNI_ENGINE_BUILD_PROFILE=cuda128 OMNI_BUILD_PYTHON=python3.11 bash scripts/build-engine-posix.sh linux
```

```powershell
$env:OMNI_ENGINE_BUILD_PROFILE = "cuda128"
.\scripts\build-engine.ps1 -Python python
```

This selects the [official PyTorch CUDA 12.8 wheels](https://download.pytorch.org/whl/cu128/torch/)
for `torch==2.10.0+cu128`, with a separate hashed Windows lock and a hashed Linux
lock that also pins the NVIDIA/CUDA and Triton dependencies. A CUDA build needs
the real Mini kernel compiler output, the unchanged frozen artifact receipt,
and the CUDA Torch libraries; it cannot quietly produce a CPU worker. The same
profile must be used for any preprovisioned environment in dependency-skip mode
(`scripts/install-engine-lock.py --profile cuda128`). This multi-gigabyte profile
is distinct from the small direct sidecar staged into official desktop packages.

A built CUDA worker still needs a compatible NVIDIA driver/device and the
engine's normal live allocation, exactness, and timing checks. The developer
profile is not a redistribution review or hardware-validation result.

## Publication gate

Run `npm run verify:release` before creating a new tag, then
`npm run verify:release -- --tag v2.0.0` once that exact tag exists. Pushing
that tag starts `.github/workflows/release.yml`; it rebuilds every required
artifact rather than reusing an unverified local package. Publication stops if
one expected artifact is missing, duplicated, empty, has a hash that disagrees
with its smoke record, lacks passing smoke evidence, or if any unexpected file
is present. Each individual GitHub release asset must be under 2 GiB.
Publication waits for all six desktop architecture jobs plus the
Android and iOS emulator/package gates. Official GitHub actions are pinned to
reviewed commit SHAs and only the final publish job receives `contents: write`.

The publish job writes:

- `SHA256SUMS.txt`, covering every package and smoke record.
- `RELEASE-MANIFEST.json`, recording the product, version, tag, artifact count,
  names, byte sizes, SHA-256 values, native worker architectures, and observed
  signing/notarization state, including explicit mobile debug-signed and
  unsigned-signed-ready labels.

Version-specific public notes in `docs/releases/<tag>.md` accompany generated
GitHub notes. They describe source/package evidence separately from deferred
trained-native behavior. Private transcripts and local audit materials are not
release source or package assets.

Windows signing uses `WINDOWS_CSC_LINK` and
`WINDOWS_CSC_KEY_PASSWORD` when configured (forwarded to electron-builder as
`WIN_CSC_LINK` and `WIN_CSC_KEY_PASSWORD`). macOS signing uses
`MACOS_CSC_LINK` and `MACOS_CSC_KEY_PASSWORD`; electron-builder notarizes when
either `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, and `APPLE_TEAM_ID` or the
three App Store Connect API-key secrets are also configured. The
`APPLE_API_KEY` GitHub secret contains the raw or base64-encoded `.p8` private
key, not a runner-local path; the release job writes it to a mode-`0600`
temporary file, gives electron-builder that path, and removes the file when
packaging exits. Partial credential sets fail before packaging. Configured
signing is forced rather than silently falling back, and the smoke gate independently inspects
Authenticode signatures, macOS certificate authorities, and stapled
notarization tickets. Without those secrets, keychain discovery is disabled
and the same gates produce artifacts explicitly recorded as
`unsigned-signed-ready`; they must not be described as signed.

Windows ZIP and installed NSIS layouts also contain a portable-runtime receipt.
The release gate verifies the actual packaged ASAR hash, application version,
desktop/worker architectures and source commit. The source commit must match
the verified release commit in both layouts. These receipts describe the
packaged launcher; selected-instance transfer, destination reservation and
neural acceptance remain separate checks.

Commit verified release work to `main` and tag that exact commit before
publication. After the release is green and published, remove obsolete
branches and verify the final branch state. Branch deletion is a separate
repository-maintenance action and is never performed by a package job.
