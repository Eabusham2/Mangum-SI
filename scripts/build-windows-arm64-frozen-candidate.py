#!/usr/bin/env python3
"""Freeze and health-check an opt-in ARM64 worker in an isolated source snapshot."""

import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEPENDENCY_SCRIPT = ROOT / "scripts" / "build-windows-arm64-dependency-candidate.py"
DEPENDENCY = runpy.run_path(str(DEPENDENCY_SCRIPT))
SOURCE = runpy.run_path(str(ROOT / "scripts" / "engine-source-contract.py"))
digest = DEPENDENCY["file_digest"]
SCRATCH_MARKER = ".omni-arm64-freeze-input.json"
SCRATCH_FORMAT = "omni-windows-arm64-freeze-scratch"
SOURCE_ROOTS = ("engine", "scripts", "tests/checks", "licenses", "LICENSE.md", "COMMERCIAL_LICENSE.md",
                "THIRD_PARTY_NOTICES.md", "package.json", "package-lock.json")
WORKER_ROOT = "source/engine-dist/omni-engine"
WORKER_RECEIPT = "worker-qualification.json"
SOURCE_INVENTORY = "worker-source-inventory.json"
PAYLOAD_INVENTORY = "desktop-payload-inventory.json"
DEPENDENCY_RECEIPT = "dependency-qualification.json"
CANDIDATE_OUTPUT = "desktop-native-arm64-candidate"
ENGINE_CACHE_DIRECTORIES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


def verify_runtime(receipt_path):
    DEPENDENCY["require_native_host"]()
    stage = receipt_path.parent
    expected_python = stage / "runtime-python" / "Scripts" / "python.exe"
    if Path(sys.executable).resolve() != expected_python.resolve() or Path(sys.prefix).resolve() != expected_python.parents[1].resolve():
        raise ValueError("Run the freeze stage with the private runtime Python from the dependency receipt.")
    if receipt_path.name != "dependency-qualification.json" or receipt_path.is_symlink():
        raise ValueError("Expected the native dependency stage's unmodified qualification receipt.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (receipt["scope"] != "native-windows-arm64-dependency-candidate" or receipt["python"] != "3.11.9" or
            receipt["dependencyRoundtripsPassed"] is not True or receipt["encodedWin32AudioFixturePassed"] is not True or
            receipt["releaseQualified"] is not False or receipt["builderSourceSha256"] != digest(DEPENDENCY_SCRIPT) or
            receipt["buildWheelLockSha256"] != digest(DEPENDENCY["BUILD_LOCK"])):
        raise ValueError("Dependency receipt did not qualify these candidate inputs.")
    wheel = stage / "repaired-wheel" / DEPENDENCY["ARROW_WHEEL"]
    arrow_sha = DEPENDENCY["verify_arrow_wheel"](wheel)
    if receipt["pyarrow"] != {
        "version": DEPENDENCY["ARROW_VERSION"], "apacheSourceSha512": DEPENDENCY["ARROW_SHA512"],
        "file": wheel.relative_to(stage).as_posix(), "sha256": arrow_sha,
    }:
        raise ValueError("The repaired native Arrow wheel does not match the dependency receipt.")
    runtime, _ = DEPENDENCY["candidate_pins"]()
    runtime["pyarrow"] = (DEPENDENCY["ARROW_VERSION"], arrow_sha)
    lock = stage / "windows-arm64-candidate-resolved.lock"
    options = DEPENDENCY["PIP_OPTIONS"] | {"--extra-index-url https://download.pytorch.org/whl/cpu"}
    if (digest(lock) != receipt["runtimeWheelLockSha256"] or receipt["runtimeWheelCount"] != len(runtime) or
            DEPENDENCY["read_pins"](lock, options) != runtime):
        raise ValueError("Native runtime wheel lock differs from the exact candidate closure.")
    expected = {name: version for name, (version, _) in runtime.items()}
    installed = {re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower(): distribution.version
                 for distribution in importlib.metadata.distributions()}
    installed.pop("pip", None)
    if installed != expected:
        different = sorted(name for name in expected.keys() | installed.keys() if expected.get(name) != installed.get(name))
        raise ValueError("Qualified runtime has changed: " + ", ".join(different))
    DEPENDENCY["native_toolchain"](DEPENDENCY["clean_environment"](), receipt["msvcToolset"], receipt["windowsSdk"])
    return receipt


def verify_scratch(root, receipt_sha):
    if (root / ".git").exists() or (root / ".git").is_symlink():
        raise ValueError("Native freeze writes only into a separate scratch snapshot, not a Git checkout.")
    marker = root / SCRATCH_MARKER
    if marker.is_symlink() or not marker.is_file():
        raise ValueError("Native freeze requires the scratch marker produced by the opt-in wrapper.")
    expected = {"format": SCRATCH_FORMAT, "dependencyReceiptSha256": receipt_sha}
    if json.loads(marker.read_text(encoding="utf-8")) != expected:
        raise ValueError("Scratch marker does not match the selected dependency receipt.")
    if any((root / name).exists() or (root / name).is_symlink() for name in ("engine-dist", ".engine-build")):
        raise ValueError("Native freeze requires a fresh scratch build tree; existing outputs are not reused.")


def source_inventory(root, environment, destination=None):
    git = shutil.which("git", path=environment["PATH"])
    if not git:
        raise ValueError("Git is required to inventory the candidate source checkout.")
    root = SOURCE["_root"](root)
    listing = subprocess.check_output([git, "-C", root, "ls-files", "--cached", "--others", "--exclude-standard",
                                       "-z", "--", *SOURCE_ROOTS], env=environment, timeout=30)
    paths = set(listing.decode("utf-8").split("\0")) - {""}
    npm_package = "node_modules/fflate"
    lock = json.loads(SOURCE["_read"](SOURCE["_file"](root, "package-lock.json")))
    try:
        installed = json.loads(SOURCE["_read"](SOURCE["_file"](root, npm_package + "/package.json")))
    except OSError as error:
        raise ValueError("Install the project's pinned JavaScript dependencies first; the compliance check needs fflate.") from error
    if installed.get("name") != "fflate" or installed.get("version") != lock["packages"][npm_package]["version"]:
        raise ValueError("Installed fflate does not match the project's package lock.")
    for directory, _, filenames in os.walk(root / npm_package, followlinks=False):
        paths.update((Path(directory) / filename).relative_to(root).as_posix() for filename in filenames)
    if destination is not None:
        destination.mkdir()
    inventory = {}
    deleted_scripts = None
    for relative in sorted(paths):
        if not (relative in SOURCE_ROOTS or relative.startswith(("engine/", "scripts/", "tests/checks/", "licenses/", npm_package + "/"))):
            raise ValueError("Git returned a path outside the native worker source scope.")
        if relative.startswith(("engine/omni_core/native/", "engine/tests/")):
            continue
        if relative.startswith("engine/") and (ENGINE_CACHE_DIRECTORIES.intersection(PurePosixPath(relative).parts)
                                               or PurePosixPath(relative).suffix in {".pyc", ".pyo"}):
            continue
        try:
            source = SOURCE["_file"](root, relative)
        except FileNotFoundError:
            # Local source builds snapshot working bytes. Cached Git entries
            # still name unstaged script moves/deletions even when absent.
            if not relative.startswith("scripts/"):
                raise
            if deleted_scripts is None:
                deleted = subprocess.check_output([git, "-C", root, "ls-files", "--deleted", "-z", "--", "scripts"],
                                                  env=environment, timeout=30)
                deleted_scripts = set(deleted.decode("utf-8").split("\0")) - {""}
            if relative not in deleted_scripts:
                raise
            continue
        data = SOURCE["_read"](source)
        if destination is not None:
            copied = destination.joinpath(*PurePosixPath(relative).parts)
            copied.parent.mkdir(parents=True, exist_ok=True)
            with copied.open("xb") as stream:
                stream.write(data)
        inventory[relative] = sha256(data).hexdigest()
    if not {"engine/worker.py", "scripts/build-engine.ps1", "LICENSE.md", "COMMERCIAL_LICENSE.md",
            "THIRD_PARTY_NOTICES.md", npm_package + "/package.json"} <= inventory.keys():
        raise ValueError("Candidate checkout is missing the existing worker build inputs.")
    return inventory


def verify_frozen_binaries(worker):
    worker = SOURCE["_root"](worker)
    for relative in ("omni-engine.exe", "_internal/python311.dll",
                     "_internal/pyarrow/lib.cp311-win_arm64.pyd", "_internal/pyarrow/_parquet.cp311-win_arm64.pyd",
                     "_internal/pyarrow/arrow.dll", "_internal/pyarrow/parquet.dll",
                     "_internal/_soundfile_data/libsndfile_arm64.dll"):
        try:
            path = SOURCE["_file"](worker, relative)
        except FileNotFoundError as error:
            raise ValueError(f"Missing required frozen worker binary: {relative}") from error
        with path.open("rb") as stream:
            machine = DEPENDENCY["pe_machine"](stream, path.stat().st_size)
        if machine != DEPENDENCY["ARM64"]:
            raise ValueError(f"{path.name} is not an ARM64 PE.")


def payload_directory(root, relative):
    for part in PurePosixPath(relative).parts:
        root = root / part
        if not SOURCE["_ordinary"](root.lstat(), directory=True):
            raise ValueError("A candidate payload cannot contain linked directories.")
    return root


def raise_walk_error(error):
    raise error


def payload_tree(directory, *, filter_engine=False):
    """Hash regular files without loading or following a packaged executable."""
    root = SOURCE["_root"](directory)
    inventory = {}
    for current, dirs, names in os.walk(root, followlinks=False, onerror=raise_walk_error):
        current = Path(current)
        if filter_engine:
            dirs[:] = [name for name in dirs if name not in ENGINE_CACHE_DIRECTORIES and (current != root or name != "tests")]
        for name in dirs:
            if not SOURCE["_ordinary"]((current / name).lstat(), directory=True):
                raise ValueError("A candidate payload cannot contain linked directories.")
        for name in names:
            path = current / name
            if filter_engine and (path.suffix in {".pyc", ".pyo"} or current == root and name == "tests"):
                continue
            relative = path.relative_to(root).as_posix()
            path = SOURCE["_file"](root, relative)
            before = SOURCE["_stamp"](path.lstat())
            with path.open("rb") as stream:
                opened = SOURCE["_stamp"](os.fstat(stream.fileno()))
                path_view = opened
                if (opened != before and sys.platform == "win32" and
                        path.suffix.lower() in {".exe", ".bat", ".cmd", ".com"}):
                    # CPython 3.11 path stat adds filename-derived execute bits;
                    # fstat has no filename. Adjust only this cross-view check.
                    path_view = opened[:2] + (opened[2] | 0o111,) + opened[3:]
                if path_view != before:
                    raise ValueError(f"Candidate payload changed before verification: {relative}")
                inventory[relative] = DEPENDENCY["stream_digest"](stream, "sha256")
                if SOURCE["_stamp"](os.fstat(stream.fileno())) != opened or SOURCE["_stamp"](path.lstat()) != before:
                    raise ValueError(f"Candidate payload changed during verification: {relative}")
    return inventory


def payload_inventory(engine, worker, *, staged, native_cuda=None):
    verify_frozen_binaries(worker)
    inventory = {"engine": payload_tree(engine, filter_engine=staged), "engine-runtime": payload_tree(worker)}
    if native_cuda is not None:
        # Only the exact, separately verified compiler output can be detached
        # from the original frozen payload comparison. No directory is exempt.
        files = {"omni_mini_littlebit_cuda_f64.dll": native_cuda["manifest"]["sha256"],
                 "mini-cuda-f64-manifest.json": native_cuda["manifestSha256"]}
        for tree, prefix in (("engine", "omni_core/native/"), ("engine-runtime", "_internal/omni_core/native/")):
            for name, digest in files.items():
                if inventory[tree].pop(prefix + name, None) != digest:
                    raise ValueError("The native ARM64 CUDA sidecar changed while verifying the sealed payload.")
    forbidden = {"mini-cuda-f64-manifest.json", "omni_mini_littlebit_cuda_f64.dll", "omni_mini_littlebit_cuda_f64.so",
                 "cuda-integer-manifest.json", "hip-integer-manifest.json", "omni_cuda_packed_integer.dll",
                 "omni_hip_packed_integer.dll", "torch_cuda.dll"}
    for role, tree in inventory.items():
        for name in tree:
            filename = PurePosixPath(name).name.lower()
            # CPU Torch includes a cudart.py mock and can carry CUDA headers.
            # These remain fully hashed; only native/runtime artifacts are banned.
            inert_source = PurePosixPath(filename).suffix in {".py", ".pyi", ".h", ".hpp"}
            if filename in forbidden or filename.startswith("cudart") and not inert_source:
                raise ValueError(f"The native ARM64 candidate cannot contain unqualified CUDA/HIP artifacts: {role}/{name}")
    return inventory


def sealed_json(directory, name, expected_sha, label):
    data = SOURCE["_read"](SOURCE["_file"](directory, name))
    if not isinstance(expected_sha, str) or sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"The native ARM64 {label} SHA-256 differs from its selected evidence.")
    result = json.loads(data)
    if type(result) is not dict:
        raise ValueError(f"Invalid native ARM64 {label}.")
    return result


def verify_package_candidate(receipt, receipt_sha, *, resources=None, native_cuda_stage=None, source_root=ROOT):
    """Resolve an exact health-only candidate, or verify its copied package payload."""
    checkout = SOURCE["_root"](source_root)
    stage = SOURCE["_root"](receipt.parent)
    if receipt.name != WORKER_RECEIPT or stage == checkout or stage.is_relative_to(checkout):
        raise ValueError("Select the original worker qualification receipt from a stage outside the checkout.")
    row = sealed_json(stage, WORKER_RECEIPT, receipt_sha, "worker qualification receipt")
    if (row.get("version") != 2 or row.get("scope") != "native-windows-arm64-frozen-worker-candidate"
            or row.get("workerArchitecture") != "arm64" or row.get("worker") != WORKER_ROOT + "/omni-engine.exe"
            or any(row.get(key) is not True for key in ("nativeWorkerHealthOnlyPassed", "vulkanSidecarBuilt", "nativeFormatLibrariesPeVerified"))
            or any(row.get(key) is not False for key in ("cudaDeviceTested", "installedApplicationTested", "releaseQualified"))):
        raise ValueError("Expected exact v2 native ARM64 frozen worker qualification, not a release receipt.")
    dependency = sealed_json(stage, DEPENDENCY_RECEIPT, row.get("dependencyReceiptSha256"), "dependency receipt")
    if (dependency.get("scope") != "native-windows-arm64-dependency-candidate" or dependency.get("python") != "3.11.9"
            or dependency.get("dependencyRoundtripsPassed") is not True or dependency.get("encodedWin32AudioFixturePassed") is not True
            or dependency.get("releaseQualified") is not False):
        raise ValueError("Expected the native Windows ARM64 dependency roundtrip evidence.")
    source = sealed_json(stage, SOURCE_INVENTORY, row.get("sourceInventorySha256"), "source inventory")
    expected = sealed_json(stage, PAYLOAD_INVENTORY, row.get("desktopPayloadInventorySha256"), "desktop payload inventory")
    native_cuda = None
    if resources is None:
        if native_cuda_stage is not None:
            raise ValueError("A native CUDA stage applies only to the packaged desktop, not the frozen candidate.")
        environment = {key: value for key, value in DEPENDENCY["clean_environment"]().items() if not key.startswith("GIT_")}
        if source_inventory(checkout, environment) != source:
            raise ValueError("The checkout source inventory differs from the frozen native ARM64 candidate.")
        engine = payload_directory(stage, "source/engine")
        worker = payload_directory(stage, WORKER_ROOT)
    else:
        resources = SOURCE["_root"](resources)
        engine = payload_directory(resources, "engine")
        worker = payload_directory(resources, "engine-runtime")
        if native_cuda_stage is not None:
            native_cuda_stage = SOURCE["_root"](native_cuda_stage)
            if native_cuda_stage.is_relative_to(resources):
                raise ValueError("Select the original native CUDA stage outside the packaged resources.")
            cuda = runpy.run_path(str(ROOT / "scripts/build-mini-cuda-kernel.py"))
            native_cuda = cuda["verify_desktop_package"](resources, native_cuda_stage, desktop_arch="arm64")
            if native_cuda["workerArchitecture"] != "arm64":
                raise ValueError("The native CUDA candidate must use an exact ARM64 worker and DLL.")
    actual = payload_inventory(engine, worker, staged=resources is None, native_cuda=native_cuda)
    if (actual != expected or actual["engine-runtime"]["omni-engine.exe"] != row.get("workerExecutableSha256")
            or actual["engine-runtime"]["_internal/python311.dll"] != row.get("pythonDllSha256")
            or {path: value for path, value in actual["engine"].items() if not path.startswith("omni_core/native/")}
                != {path.removeprefix("engine/"): value for path, value in source.items() if path.startswith("engine/")}):
        raise ValueError("The native ARM64 desktop payload differs from its sealed worker/source bytes.")
    return {"engine": str(engine), "engine-runtime": str(worker), "output": str(stage / CANDIDATE_OUTPUT),
            "workerArchitecture": "arm64", "receiptSha256": receipt_sha,
            "desktopPayloadInventorySha256": row["desktopPayloadInventorySha256"], "releaseQualified": False,
            "workerPeMachine": "arm64", "pythonPeMachine": "arm64", "nativeFormatLibrariesPeVerified": True,
            "workerExecutableSha256": actual["engine-runtime"]["omni-engine.exe"],
            "pythonDllSha256": actual["engine-runtime"]["_internal/python311.dll"],
            **({"nativeCudaSidecar": native_cuda} if native_cuda is not None else {})}


def write_json(path, body):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(body, stream, sort_keys=True, indent=2)
        stream.write("\n")


def freeze(receipt, receipt_sha, output):
    environment = {key: value for key, value in DEPENDENCY["clean_environment"]().items()
                   if not key.startswith(("OMNI_", "GIT_"))}
    pwsh = shutil.which("pwsh.exe", path=environment["PATH"])
    if not pwsh or not shutil.which("node.exe", path=environment["PATH"]):
        raise ValueError("Native freeze requires PowerShell 7 and Node.js on PATH.")
    if (output.exists() or output.is_symlink() or not output.parent.is_dir()
            or ROOT in output.parent.resolve().parents or output.parent.resolve() == ROOT):
        raise ValueError("Choose a new staging directory outside the source checkout; no output is overwritten.")
    output.mkdir()
    scratch = output / "source"
    source_manifest = output / SOURCE_INVENTORY
    print("Snapshotting the worker build sources in a separate scratch directory.", flush=True)
    write_json(source_manifest, source_inventory(ROOT, environment, scratch))
    write_json(scratch / SCRATCH_MARKER, {"format": SCRATCH_FORMAT, "dependencyReceiptSha256": receipt_sha})
    stage_vulkan = runpy.run_path(str(scratch / "scripts" / "stage-mini-vulkan-sdk.py"))["stage"]
    sdk, glslang = stage_vulkan(output / "vulkan-build-sdk")
    environment.update({"OMNI_VULKAN_SDK": str(sdk), "OMNI_GLSLANG": str(glslang)})
    run = DEPENDENCY["run"]
    print("Building and freezing a native ARM64 worker in the scratch copy.", flush=True)
    run([pwsh, "-NoProfile", "-NonInteractive", "-File", scratch / "scripts" / "build-engine.ps1",
         "-Python", sys.executable, "-NativeArm64DependencyReceipt", receipt], environment, scratch, timeout=3600)
    worker = scratch / "engine-dist" / "omni-engine"
    payload = payload_inventory(scratch / "engine", worker, staged=True)
    exe = worker / "omni-engine.exe"
    run([pwsh, "-NoProfile", "-NonInteractive", "-File", scratch / "tests" / "checks" / "smoke-engine.ps1",
         "-Executable", exe, "-HealthOnly"], environment, scratch, timeout=300)
    if payload_inventory(scratch / "engine", worker, staged=True) != payload:
        raise ValueError("Native worker health evidence is invalid because the payload changed.")
    dependency_body = SOURCE["_read"](receipt)
    if sha256(dependency_body).hexdigest() != receipt_sha:
        raise ValueError("Dependency qualification bytes changed during the native freeze.")
    with (output / DEPENDENCY_RECEIPT).open("xb") as stream:
        stream.write(dependency_body)
    payload_manifest = output / PAYLOAD_INVENTORY
    write_json(payload_manifest, payload)
    result = output / WORKER_RECEIPT
    write_json(result, {
        "version": 2, "scope": "native-windows-arm64-frozen-worker-candidate",
        "workerArchitecture": "arm64", "worker": exe.relative_to(output).as_posix(),
        "workerExecutableSha256": payload["engine-runtime"]["omni-engine.exe"],
        "pythonDllSha256": payload["engine-runtime"]["_internal/python311.dll"],
        "sourceInventorySha256": digest(source_manifest), "dependencyReceiptSha256": receipt_sha,
        "desktopPayloadInventorySha256": digest(payload_manifest),
        "nativeWorkerHealthOnlyPassed": True, "vulkanSidecarBuilt": True, "nativeFormatLibrariesPeVerified": True,
        "cudaDeviceTested": False, "installedApplicationTested": False, "releaseQualified": False,
    })
    print(f"Native frozen-worker candidate evidence: {result}", flush=True)
    print(f"Worker qualification receipt SHA-256: {digest(result)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependency-receipt", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-directory", type=Path)
    action.add_argument("--verify-scratch", action="store_true")
    action.add_argument("--verify-package-candidate", type=Path)
    parser.add_argument("--receipt-sha256")
    parser.add_argument("--resources", type=Path)
    parser.add_argument("--native-cuda-stage", type=Path)
    args = parser.parse_args()
    if args.verify_package_candidate is not None:
        if args.dependency_receipt is not None or not args.receipt_sha256:
            parser.error("Package verification needs the exact --receipt-sha256, not a dependency receipt path.")
        print(json.dumps(verify_package_candidate(args.verify_package_candidate, args.receipt_sha256,
            resources=args.resources, native_cuda_stage=args.native_cuda_stage), sort_keys=True))
        return
    if args.dependency_receipt is None or args.receipt_sha256 is not None or args.resources is not None or args.native_cuda_stage is not None:
        parser.error("Native freeze requires --dependency-receipt and no package verification options.")
    receipt = args.dependency_receipt.absolute()
    verify_runtime(receipt)
    receipt_sha = digest(receipt)
    if args.verify_scratch:
        verify_scratch(ROOT, receipt_sha)
    else:
        freeze(receipt, receipt_sha, args.output_directory.absolute())


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, RuntimeError, ValueError, subprocess.SubprocessError, tarfile.TarError, zipfile.BadZipFile) as error:
        print(f"Windows ARM64 frozen worker candidate refused: {error}", file=sys.stderr)
        raise SystemExit(1) from None
