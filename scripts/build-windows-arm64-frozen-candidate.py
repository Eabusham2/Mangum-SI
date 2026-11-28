#!/usr/bin/env python3
"""Freeze and health-check an opt-in ARM64 worker in an isolated source snapshot."""

import argparse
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
digest = DEPENDENCY["file_digest"]
SCRATCH_MARKER = ".omni-arm64-freeze-input.json"
SCRATCH_FORMAT = "omni-windows-arm64-freeze-scratch"
SOURCE_ROOTS = ("engine", "scripts", "licenses", "LICENSE.md", "COMMERCIAL_LICENSE.md",
                "THIRD_PARTY_NOTICES.md", "package-lock.json")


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


def snapshot_sources(destination, environment):
    source = runpy.run_path(str(ROOT / "scripts" / "engine-source-contract.py"))
    git = shutil.which("git", path=environment["PATH"])
    if not git:
        raise ValueError("Git is required to inventory the candidate source checkout.")
    listing = subprocess.check_output([git, "-C", ROOT, "ls-files", "--cached", "--others", "--exclude-standard",
                                       "-z", "--", *SOURCE_ROOTS], env=environment, timeout=30)
    paths = set(listing.decode("utf-8").split("\0")) - {""}
    root = source["_root"](ROOT)
    npm_package = "node_modules/fflate"
    lock = json.loads(source["_read"](source["_file"](root, "package-lock.json")))
    try:
        installed = json.loads(source["_read"](source["_file"](root, npm_package + "/package.json")))
    except OSError as error:
        raise ValueError("Install the project's pinned JavaScript dependencies first; the compliance check needs fflate.") from error
    if installed.get("name") != "fflate" or installed.get("version") != lock["packages"][npm_package]["version"]:
        raise ValueError("Installed fflate does not match the project's package lock.")
    for directory, _, filenames in os.walk(root / npm_package, followlinks=False):
        paths.update((Path(directory) / filename).relative_to(root).as_posix() for filename in filenames)
    destination.mkdir()
    inventory = {}
    for relative in sorted(paths):
        if not (relative in SOURCE_ROOTS or relative.startswith(("engine/", "scripts/", "licenses/", npm_package + "/"))):
            raise ValueError("Git returned a path outside the native worker source scope.")
        if relative.startswith(("engine/omni_core/native/", "engine/tests/")):
            continue
        data = source["_read"](source["_file"](root, relative))
        copied = destination.joinpath(*PurePosixPath(relative).parts)
        copied.parent.mkdir(parents=True, exist_ok=True)
        with copied.open("xb") as stream:
            stream.write(data)
        inventory[relative] = digest(copied)
    if not {"engine/worker.py", "scripts/build-engine.ps1", "LICENSE.md", "COMMERCIAL_LICENSE.md",
            "THIRD_PARTY_NOTICES.md", npm_package + "/package.json"} <= inventory.keys():
        raise ValueError("Candidate checkout is missing the existing worker build inputs.")
    return inventory


def verify_frozen_binaries(worker):
    for relative in ("omni-engine.exe", "_internal/python311.dll",
                     "_internal/pyarrow/lib.cp311-win_arm64.pyd", "_internal/pyarrow/_parquet.cp311-win_arm64.pyd",
                     "_internal/pyarrow/arrow.dll", "_internal/pyarrow/parquet.dll",
                     "_internal/_soundfile_data/libsndfile_arm64.dll"):
        path = worker / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing required frozen worker binary: {relative}")
        with path.open("rb") as stream:
            machine = DEPENDENCY["pe_machine"](stream, path.stat().st_size)
        if machine != DEPENDENCY["ARM64"]:
            raise ValueError(f"{path.name} is not an ARM64 PE.")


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
    source_manifest = output / "worker-source-inventory.json"
    print("Snapshotting the worker build sources in a separate scratch directory.", flush=True)
    write_json(source_manifest, snapshot_sources(scratch, environment))
    write_json(scratch / SCRATCH_MARKER, {"format": SCRATCH_FORMAT, "dependencyReceiptSha256": receipt_sha})
    stage_vulkan = runpy.run_path(str(scratch / "scripts" / "stage-mini-vulkan-sdk.py"))["stage"]
    sdk, glslang = stage_vulkan(output / "vulkan-build-sdk")
    environment.update({"OMNI_VULKAN_SDK": str(sdk), "OMNI_GLSLANG": str(glslang)})
    run = DEPENDENCY["run"]
    print("Building and freezing a native ARM64 worker in the scratch copy.", flush=True)
    run([pwsh, "-NoProfile", "-NonInteractive", "-File", scratch / "scripts" / "build-engine.ps1",
         "-Python", sys.executable, "-NativeArm64DependencyReceipt", receipt], environment, scratch, timeout=3600)
    worker = scratch / "engine-dist" / "omni-engine"
    verify_frozen_binaries(worker)
    exe = worker / "omni-engine.exe"
    run([pwsh, "-NoProfile", "-NonInteractive", "-File", scratch / "scripts" / "smoke-engine.ps1",
         "-Executable", exe, "-HealthOnly"], environment, scratch, timeout=300)
    result = output / "worker-qualification.json"
    write_json(result, {
        "scope": "native-windows-arm64-frozen-worker-candidate",
        "workerArchitecture": "arm64", "worker": exe.relative_to(output).as_posix(),
        "workerExecutableSha256": digest(exe), "pythonDllSha256": digest(worker / "_internal" / "python311.dll"),
        "sourceInventorySha256": digest(source_manifest), "dependencyReceiptSha256": receipt_sha,
        "nativeWorkerHealthOnlyPassed": True, "vulkanSidecarBuilt": True, "nativeFormatLibrariesPeVerified": True,
        "cudaDeviceTested": False, "installedApplicationTested": False, "releaseQualified": False,
    })
    print(f"Native frozen-worker candidate evidence: {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dependency-receipt", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-directory", type=Path)
    action.add_argument("--verify-scratch", action="store_true")
    args = parser.parse_args()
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
