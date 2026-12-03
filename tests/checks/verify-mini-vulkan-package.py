"""Verify both extracted Mini Vulkan sidecars without loading a GPU driver."""
import argparse
import json
from pathlib import Path
import runpy


def verify(resources, host, worker_arch):
    source = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "build-packed-vulkan-kernels.py"))
    artifacts = source["_LINUX_ARTIFACTS"]
    if host == "windows":
        check, architecture = artifacts.verify_windows_bundle, {"x64": "amd64", "arm64": "arm64"}[worker_arch]
    else:
        check, architecture = artifacts.verify_linux_bundle, {"x64": "x86_64", "arm64": "aarch64"}[worker_arch]
    copies = (resources / "engine/omni_core", resources / "engine-runtime/_internal/omni_core")
    receipts = tuple(check(root.absolute(), architecture, source_identity=source["source_identity"], require_loader=False)
                     for root in copies)
    first, second = (value.fingerprint[:3] for value in receipts)
    if first != second:
        raise ValueError("Source and frozen Mini Vulkan package receipts differ")
    return {"architecture": architecture, "sourceSha256": first[0], "binarySha256": first[1], "shaderSha256": first[2]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resources", type=Path, required=True)
    parser.add_argument("--platform", choices=("windows", "linux"), required=True)
    parser.add_argument("--worker-arch", choices=("x64", "arm64"), required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.resources, args.platform, args.worker_arch), sort_keys=True))
