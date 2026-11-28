# Windows ARM64 native dependency qualification

The normal Windows-on-Arm release still pairs a native Electron shell with an
emulated x64 worker. The opt-in builder below prepares a separate **native**
dependency candidate. It never changes a release target, installs into the
current Python environment, freezes a worker, or publishes an artifact.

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
touched. `worker-qualification.json` records the worker and Python binary
hashes, source and dependency receipt bindings, and the health result.

A frozen-worker receipt is still not an installed Electron package, production
codec provisioning, or an ARM64 CUDA device qualification. Native release
work also needs installed-app smoke on Windows ARM64, licensing review of the
selected dependency versions, and a separate native CUDA build and hardware
qualification for RTX Spark. Other platforms and the normal Windows release
path remain unchanged.
