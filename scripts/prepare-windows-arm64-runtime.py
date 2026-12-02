#!/usr/bin/env python3
"""Build the normal Windows ARM64 worker and CUDA sidecar from pinned sources."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from urllib.parse import urlparse
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def download(url, destination, algorithm, expected):
    digest = hashlib.new(algorithm)
    with urlopen(url, timeout=60) as response, destination.open("xb") as output:
        if urlparse(response.url).scheme != "https":
            raise ValueError("Native runtime source downloads require HTTPS.")
        for chunk in iter(lambda: response.read(1 << 20), b""):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Native runtime source archive differs from its checked-in digest.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--environment-file", type=Path)
    args = parser.parse_args()
    dependency = runpy.run_path(str(ROOT / "scripts/build-windows-arm64-dependency-candidate.py"))
    dependency["require_native_host"]()
    compiler = runpy.run_path(str(ROOT / "scripts/build-native-kernels.py"))
    environment = compiler["windows_msvc_environment"]("arm64", host="arm64")
    toolset = environment["VCTOOLSVERSION"].rstrip("\\/")
    sdk = environment["WINDOWSSDKVERSION"].rstrip("\\/")
    dependency["native_toolchain"](environment, toolset, sdk)
    output = args.output_directory.absolute()
    if output.exists() or output.is_symlink() or not output.parent.is_dir() or output.is_relative_to(ROOT):
        raise ValueError("Choose a fresh native runtime stage outside the source checkout.")
    output.mkdir()
    wheelhouse = output / "wheels"
    wheelhouse.mkdir()
    arrow = output / (dependency["ARROW_SOURCE"] + ".tar.gz")
    download(f"https://archive.apache.org/dist/arrow/arrow-{dependency['ARROW_VERSION']}/{arrow.name}",
             arrow, "sha512", dependency["ARROW_SHA512"])
    # PyPI supplies only the location; the source digest remains pinned in Git.
    with urlopen(f"https://pypi.org/pypi/PyYAML/{dependency['YAML_VERSION']}/json", timeout=30) as response:
        metadata = json.load(response)
    filename = dependency["YAML_SOURCE"] + ".tar.gz"
    archives = [row for row in metadata["urls"] if row.get("filename") == filename and
                row.get("packagetype") == "sdist" and row.get("digests", {}).get("sha256") == dependency["YAML_SHA256"]]
    if len(archives) != 1 or urlparse(archives[0]["url"]).scheme != "https" or urlparse(archives[0]["url"]).hostname != "files.pythonhosted.org":
        raise ValueError("PyPI did not provide the exact pinned PyYAML source archive.")
    yaml = output / filename
    download(archives[0]["url"], yaml, "sha256", dependency["YAML_SHA256"])
    run = dependency["run"]
    run([sys.executable, "-I", "-m", "pip", "--isolated", "download", "--no-deps", "--require-hashes", "--only-binary=:all:",
         "-r", dependency["UPSTREAM_LOCK"], "-r", dependency["BUILD_LOCK"], "-d", wheelhouse], environment, ROOT)
    stage = output / "dependencies"
    run([sys.executable, "-I", ROOT / "scripts/build-windows-arm64-dependency-candidate.py", "--arrow-source", arrow,
         "--pyyaml-source", yaml, "--wheelhouse", wheelhouse, "--output-directory", stage,
         "--msvc-toolset", toolset, "--windows-sdk", sdk], environment, ROOT, timeout=7200)
    python = stage / "runtime-python/Scripts/python.exe"
    frozen = output / "freeze"
    run([python, "-I", ROOT / "scripts/build-windows-arm64-frozen-candidate.py", "--dependency-receipt",
         stage / "dependency-qualification.json", "--output-directory", frozen], environment, ROOT, timeout=7200)
    cuda = output / "cuda"
    run([python, "-I", ROOT / "scripts/stage-mini-cuda-sidecar.py", "--profile", "windows-arm64-native-spark",
         "--output-directory", cuda], environment, ROOT, timeout=1800)
    receipt = frozen / "worker-qualification.json"
    commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--verify", "HEAD^{commit}"],
                                     env=environment, text=True, timeout=30).strip()
    values = {"OMNI_WINDOWS_ARM64_SOURCE_BUILD": "1", "OMNI_NATIVE_ARM64_SOURCE_COMMIT": commit,
              "OMNI_NATIVE_ARM64_WORKER_RECEIPT": str(receipt),
              "OMNI_NATIVE_ARM64_WORKER_RECEIPT_SHA256": dependency["file_digest"](receipt),
              "OMNI_NATIVE_ARM64_DEPENDENCY_LOCK": str(stage / "windows-arm64-candidate-resolved.lock"),
              "OMNI_NATIVE_ARM64_CUDA_SIDECAR_STAGE": str(cuda), "OMNI_BUILD_PYTHON": str(python)}
    if args.environment_file:
        with args.environment_file.open("x", encoding="utf-8") as stream:
            json.dump(values, stream)
    if os.environ.get("GITHUB_ENV"):
        with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8") as stream:
            for name, value in values.items():
                if "\n" in value or "\r" in value:
                    raise ValueError("Native runtime environment paths must be single-line.")
                stream.write(f"{name}={value}\n")
        with Path(os.environ["GITHUB_PATH"]).open("a", encoding="utf-8") as stream:
            stream.write(str(python.parent) + "\n")
    print("Prepared the native Windows ARM64 worker and matching CUDA sidecar.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"Windows ARM64 runtime preparation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
