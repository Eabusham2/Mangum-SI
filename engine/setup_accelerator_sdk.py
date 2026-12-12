"""Install reviewed public accelerator dependencies into an app-owned, isolated runtime.

This provisions SDK dependencies, not a model or a native-math qualification.
Vendor drivers/CANN are never downloaded, installed or relicensed here.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import uuid
import venv


MANIFEST_PATH = Path(__file__).with_name("accelerator-sdk-manifest.json")
RECEIPT_NAME = "omni-sdk-ready.json"


def load_recipe(backend: str) -> tuple[dict, str]:
    raw = MANIFEST_PATH.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("schemaVersion") != 1 or backend not in manifest["recipes"]:
        raise ValueError("Unknown accelerator SDK recipe")
    return manifest["recipes"][backend], hashlib.sha256(raw).hexdigest()


def clean_environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("PIP_") and key not in {
               "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"}}
    env.update({"PYTHONNOUSERSITE": "1", "PIP_CONFIG_FILE": os.devnull,
                "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1"})
    env.setdefault("TORCH_NPU_FALLBACK_CPU_DISABLE", "1")
    return env


def engine_requirements(engine_root: Path) -> list[str]:
    """Keep the existing engine pins, replacing only this SDK's Torch build."""
    lines = (engine_root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()
            and not line.lstrip().startswith("#")
            and not line.lstrip().lower().startswith("torch==")]


def probe_environment(backend: str, recipe: dict) -> dict:
    if f"{sys.version_info.major}.{sys.version_info.minor}" != recipe["pythonMinor"]:
        raise RuntimeError(f"This SDK requires Python {recipe['pythonMinor']}")
    expected = recipe["version"]
    actual = importlib.metadata.version(recipe["distribution"])
    if actual != expected:
        raise RuntimeError(f"Expected {recipe['distribution']} {expected}, found {actual}")
    torch_version = importlib.metadata.version("torch").split("+", 1)[0]
    if torch_version != recipe["torchVersion"]:
        raise RuntimeError(f"Expected Torch {recipe['torchVersion']}, found {torch_version}")
    # Imports establish loadable dependencies only. No tensors, devices, brains
    # or hardware arithmetic are run, and no native-support flag is produced.
    with contextlib.redirect_stdout(sys.stderr):
        importlib.import_module("torch")
        importlib.import_module(recipe["module"])
        for module in ("safetensors", "numpy", "PIL", "pypdf", "imageio",
                       "soundfile", "pyarrow", "ijson", "psutil", "jsonschema"):
            importlib.import_module(module)
    return {"backend": backend, "pythonCommand": sys.executable,
            "role": recipe["role"], "sdkVersion": actual,
            "torchVersion": torch_version, "dependencyImportsChecked": True}


def check_target(recipe: dict) -> str:
    machine = platform.machine().lower()
    architecture = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64"}.get(machine, machine)
    target = f"{sys.platform}-{architecture}"
    if target not in recipe["targets"]:
        raise RuntimeError(f"SDK target {target} is unsupported; supported targets: {', '.join(recipe['targets'])}")
    return target


def run(command: list[str], env: dict[str, str]) -> None:
    # stdout is reserved for the final JSON result. pip diagnostics remain
    # bounded by the parent supervisor, not mixed into the worker protocol.
    completed = subprocess.run(command, env=env, stdout=sys.stderr, stderr=sys.stderr, check=False)
    if completed.returncode:
        raise RuntimeError(f"Accelerator dependency command exited with code {completed.returncode}")


def strip_separately_licensed_media_executable(runtime_root: Path) -> None:
    """Match normal packaging: wrapper stays, wheel FFmpeg is not conveyed."""
    for directory in runtime_root.glob("lib/python*/site-packages/imageio_ffmpeg/binaries"):
        for path in directory.glob("ffmpeg*"):
            if path.is_file() and path.suffix.lower() not in {".py", ".pyc", ".pyo", ".md", ".txt"}:
                path.unlink()


def prepare(backend: str, cache_root: Path, engine_root: Path,
            portable_base: Path | None = None,
            network_install_reviewed: bool = False) -> dict:
    recipe, digest = load_recipe(backend)
    target = check_target(recipe)
    if not network_install_reviewed:
        raise RuntimeError("Executable SDK package downloads require an explicit owner review")
    if portable_base is not None and not recipe["publicEnvironmentRedistributable"]:
        raise RuntimeError("This complete SDK environment includes vendor-licensed components; "
                           "Omni cannot bundle it without a separate redistribution review. "
                           + recipe["vendorLicenseUrl"])
    cache_root.mkdir(parents=True, exist_ok=True)
    if cache_root.is_symlink():
        raise RuntimeError("Accelerator SDK cache must not be a symlink")
    # Each install owns one new directory. Failed setup never changes an
    # existing runtime, the user's Python, site-packages or another install.
    install_root = cache_root / f"{backend}-{digest[:16]}-{uuid.uuid4().hex}"
    install_root.mkdir(mode=0o700)
    env = clean_environment()
    try:
        if portable_base is None:
            runtime_root = install_root / "venv"
            venv.EnvBuilder(with_pip=True, symlinks=False).create(runtime_root)
        else:
            # python-build-standalone's install_only tree is relocatable; a
            # copied venv is not. Copy only the verified standalone base.
            portable_base = portable_base.resolve(strict=True)
            if not (portable_base / "PYTHON.json").is_file() and not (portable_base / "bin/python3").is_file():
                raise RuntimeError("Portable base is not a standalone Python installation")
            runtime_root = install_root / "python"
            shutil.copytree(portable_base, runtime_root, symlinks=True)
        python = runtime_root / "bin/python3"
        # CPU wheels are the upstream-tested vendor-backend dependency. This
        # isolated selected runtime does not replace the normal CUDA runtime.
        run([str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check",
             "--no-input", "--only-binary=:all:", "--index-url", "https://download.pytorch.org/whl/cpu",
             f"torch=={recipe['torchVersion']}"], env)
        packages = list(recipe["packages"])
        packages.extend(engine_requirements(engine_root))
        run([str(python), "-I", "-m", "pip", "install", "--disable-pip-version-check",
             "--no-input", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
             "--report", str(install_root / "pip-install-report.json"), *packages], env)
        run([str(python), "-I", "-m", "pip", "check"], env)
        if portable_base is not None:
            strip_separately_licensed_media_executable(runtime_root)
        checked = subprocess.run([str(python), "-I", str(Path(__file__).resolve()), "--probe", backend],
                                 env=env, capture_output=True, text=True, check=False)
        if checked.returncode:
            raise RuntimeError("Installed SDK dependencies cannot be imported: " + checked.stderr[-4000:])
        result = json.loads(checked.stdout)
        receipt = {"schemaVersion": 2, "backend": backend, "recipeDigest": digest,
                   "target": target, "role": recipe["role"],
                   "pythonRelativePath": str(python.relative_to(cache_root)),
                   "dependencyImportsChecked": True,
                   "portable": portable_base is not None,
                   "networkInstallReview": {
                       "version": 1,
                       "approvedBeforeDownload": True,
                   },
                   "nativeArithmeticQualified": False,
                   "externalRuntime": recipe["externalRuntime"]}
        # Keep the receipt adjacent to the environment for offline bundling.
        (install_root / RECEIPT_NAME).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        result.update({"receiptPath": str(install_root / RECEIPT_NAME), "recipeDigest": digest,
                       "target": target, "portable": portable_base is not None})
        return result
    except BaseException:
        shutil.rmtree(install_root)
        raise


def main() -> int:
    def cancelled(_signal, _frame):
        raise InterruptedError("Accelerator SDK setup was cancelled")
    signal.signal(signal.SIGTERM, cancelled)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", choices=("npu", "tpu"))
    mode.add_argument("--plan", choices=("npu", "tpu"))
    mode.add_argument("--prepare", choices=("npu", "tpu"))
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--engine-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--portable-base", type=Path)
    parser.add_argument("--network-install-reviewed", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        backend = args.probe or args.plan or args.prepare
        recipe, digest = load_recipe(backend)
        if args.plan:
            result = {"backend": backend, "recipeDigest": digest, **recipe}
        elif args.probe:
            result = probe_environment(backend, recipe)
        else:
            if args.cache_root is None:
                raise ValueError("--cache-root is required for isolated setup")
            result = prepare(backend, args.cache_root.resolve(), args.engine_root.resolve(), args.portable_base,
                             args.network_install_reviewed)
        print(json.dumps(result))
        return 0
    except Exception as error:
        print(f"Accelerator SDK setup: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
