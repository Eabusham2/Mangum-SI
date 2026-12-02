"""Compile the desktop source sidecar with pinned, build-only NVIDIA tools."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import platform
import shutil
import sys
import sysconfig
import tarfile
import tempfile
from urllib.request import urlopen
import zipfile


# NVIDIA's CUDA 12.8 Update 1 redistrib_12.8.1.json. The host compiler is
# supplied by the native CI runner. The toolkit, including cudart, is not
# copied into the desktop package by this script.
BASE_URL = "https://developer.download.nvidia.com/compute/cuda/redist/"
ARTIFACTS = {
    "linux-x86_64": (
        ("cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz", 79015464,
         "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"),
        ("cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz", 1354240,
         "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"),
    ),
    # NVIDIA uses linux-sbsa for native ARM64 server/desktop Linux. Its
    # distinct linux-aarch64 package targets the Jetson stack.
    "linux-sbsa": (
        ("cuda_nvcc-linux-sbsa-12.8.93-archive.tar.xz", 70623544,
         "dc0b713ce69fd921aa53ac68610717d126fc273a3c554b0465cf44d7e379f467"),
        ("cuda_cudart-linux-sbsa-12.8.90-archive.tar.xz", 1353824,
         "9e54c6686b193efa9642e7f6609ce78b064c5d576946478bcff4c024e1acdea7"),
    ),
    "windows-x86_64": (
        ("cuda_nvcc-windows-x86_64-12.8.93-archive.zip", 120912792,
         "9fdc70b4271ed9aad4d64cd7076a7d96ec36512d074b9995fe638de669197391"),
        ("cuda_cudart-windows-x86_64-12.8.90-archive.zip", 3037735,
         "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b"),
    ),
}
# CUDA 13.4.3, pinned to NVIDIA's Windows x64 redistrib closure. Unlike 12.8,
# NVCC's CRT headers and NVVM device compiler are separate components.
WINDOWS_ARM64_SPARK_ARTIFACTS = (
    ("cuda_nvcc-windows-x86_64-13.4.92-archive.zip", 32991192,
     "23950047aa5405993129a982a99924b4e6d5eb9bc312300030f3afd9b3b49ea4"),
    ("cuda_crt-windows-x86_64-13.4.92-archive.zip", 166601,
     "a38e3aa75e259128a1c7fb46e706182e4babca407cd3f3c447d21ab7fb14c7fd"),
    ("libnvvm-windows-x86_64-13.4.92-archive.zip", 60031433,
     "64fa39ad6332d6c40a02115d64827272f6befbc86e50568254f44d37d924e10b"),
    ("cccl-windows-x86_64-13.3.4.3.1-archive.zip", 4034377,
     "17d0ca1592c0dfc974a5fc39f470a6b7bae40da239e3e19bd0752017735acbca"),
    ("cuda_cudart-windows-x86_64-13.4.92-archive.zip", 2737397,
     "621a70c4778287b1abf8c27c61b841d797fda2aeff01033374dd19624bcfa249"),
)
# NVIDIA's CUDA 13.4.3 native Windows ARM64 redistributable metadata.
# These are build-only inputs, separate from the existing emulated x64 path.
WINDOWS_ARM64_NATIVE_SPARK_ARTIFACTS = (
    ("cuda_nvcc-windows-arm64-13.4.92-archive.zip", 30382921,
     "8ca6e46052dba9e1a3e72d071ce83079e7edf70020f94eac54de55689b0d2141"),
    ("cuda_crt-windows-arm64-13.4.92-archive.zip", 167814,
     "3fa09349f4af5a39ffb806ce48db9c406f81fcd3366e066fdca6eba97927764a"),
    ("libnvvm-windows-arm64-13.4.92-archive.zip", 55595465,
     "3bd0c42bca5f16a6055b32a10535e48c23e8701eb9c9fbb7e6eff655841cfe9d"),
    ("cccl-windows-arm64-13.3.4.3.1-archive.zip", 3970221,
     "e298fc4546a889a4d8329657eac567d93a082c0480d7c9b23690d28d8753d21d"),
    ("cuda_cudart-windows-arm64-13.4.92-archive.zip", 2772086,
     "d3cec2717ba3c2c714c5869a5374365d087c698d87c0ddd3bd41715447112891"),
)


def _download(target, artifact, directory):
    name, expected_size, expected_digest = artifact
    component = name.split("-", 1)[0]
    destination = directory / name
    digest = hashlib.sha256()
    size = 0
    with urlopen(f"{BASE_URL}{component}/{target}/{name}", timeout=30) as response, destination.open("xb") as output:
        for part in iter(lambda: response.read(1 << 20), b""):
            size += len(part)
            if size > expected_size:
                raise ValueError(f"NVIDIA archive {name} exceeds its pinned size")
            digest.update(part)
            output.write(part)
    if size != expected_size or digest.hexdigest() != expected_digest:
        raise ValueError(f"NVIDIA archive {name} does not match its pinned size and SHA-256")
    return destination


def _stage_toolkit(target, directory, *, spark=False):
    toolkit = directory / "toolkit"
    if spark:
        closure = {"windows-x86_64": WINDOWS_ARM64_SPARK_ARTIFACTS,
                   "windows-arm64": WINDOWS_ARM64_NATIVE_SPARK_ARTIFACTS}.get(target)
        if closure is None:
            raise ValueError("RTX Spark requires its exact Windows toolchain architecture")
    else:
        closure = ARTIFACTS[target]
    for artifact in closure:
        path = _download(target, artifact, directory)
        extracted = directory / "extracted"
        extracted.mkdir()
        if path.suffix == ".zip":
            # Only the exact pinned NVIDIA bytes are extracted.
            with zipfile.ZipFile(path) as archive:
                archive.extractall(extracted)
            component = extracted / path.stem
        else:
            with tarfile.open(path, "r:xz") as archive:
                archive.extractall(extracted, filter="data")
            component = extracted / path.name.removesuffix(".tar.xz")
        shutil.copytree(component, toolkit, symlinks=True, dirs_exist_ok=True)
        shutil.rmtree(extracted)
        path.unlink()
    compiler = toolkit / "bin" / ("nvcc.exe" if target.startswith("windows-") else "nvcc")
    if not compiler.is_file():
        raise ValueError("Pinned NVIDIA toolkit archives did not produce the expected nvcc executable")
    return compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--profile", choices=("standard", "windows-arm64-spark", "windows-arm64-native-spark"), default="standard")
    args = parser.parse_args()
    machine = platform.machine().lower()
    target = None
    if args.profile == "windows-arm64-native-spark":
        if sys.platform != "win32" or sysconfig.get_platform().lower() != "win-arm64":
            parser.error("The native RTX Spark sidecar requires native Windows ARM64 Python.")
        target = "windows-arm64"
    elif machine in {"x86_64", "amd64"}:
        target = {"linux": "linux-x86_64", "win32": "windows-x86_64"}.get(sys.platform)
    elif sys.platform == "linux" and machine in {"aarch64", "arm64"}:
        target = "linux-sbsa"
    if target is None:
        parser.error("The standard Mini CUDA sidecar builds only on native Linux x64/ARM64 or Windows x64")
    spark = args.profile != "standard"
    if args.profile == "windows-arm64-spark" and target != "windows-x86_64":
        parser.error("The RTX Spark package's x64 worker sidecar must be built on native Windows x64")
    output = args.output_directory.absolute()
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        parser.error("Choose a new sidecar output directory within an existing staging parent")
    source = Path(__file__).with_name("build-mini-cuda-kernel.py")
    spec = importlib.util.spec_from_file_location("omni_mini_cuda_sidecar_builder", source)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    with tempfile.TemporaryDirectory(prefix="omni-mini-cuda-toolkit-", dir=output.parent) as temporary:
        work = Path(temporary)
        compiler = _stage_toolkit(target, work, spark=spark)
        artifact = work / "artifact"
        builder.build(str(compiler), artifact, "121" if spark else None,
                      required_toolkit="13.4" if spark else "12.8", direct=True)
        # cuda_cudart is extracted last; retain its original NVIDIA license
        # beside the executable bits, not the toolkit or driver payloads.
        license_name = builder.NVIDIA_SPARK_LICENSE if spark else builder.NVIDIA_LICENSE
        shutil.copyfile(compiler.parent.parent / "LICENSE", artifact / license_name)
        artifact.rename(output)


if __name__ == "__main__":
    main()
