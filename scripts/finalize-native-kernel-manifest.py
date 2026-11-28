"""Seal final packaged macOS bytes after a checked build transformation."""
import argparse
import json
from pathlib import Path
import sys

import importlib.util
_SPEC = importlib.util.spec_from_file_location("omni_build_native_integrity", Path(__file__).with_name("native_kernel_integrity.py"))
_INTEGRITY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_INTEGRITY)
_VULKAN_SPEC = importlib.util.spec_from_file_location("omni_vulkan_package_integrity", Path(__file__).with_name("packed_vulkan_integrity.py"))
_VULKAN = importlib.util.module_from_spec(_VULKAN_SPEC)
_VULKAN_SPEC.loader.exec_module(_VULKAN)


def finalize_vision(compiled_root, modules, root, architecture):
    # The verified stock ABI6 build identifies the target. The signer/packager
    # itself can run on another host architecture.
    expected = architecture == "arm64"
    if _INTEGRITY.vision_pair_present(compiled_root / "native") != expected:
        raise ValueError("Basic vision forward compiler pair does not match the target ABI6 architecture")
    if any(_INTEGRITY.vision_pair_present(module / "native") != expected for module in modules):
        raise ValueError("Basic vision forward package copies do not match the compiler pair")
    if not expected:
        return {"available": False, "copies": []}
    compiled = _INTEGRITY.checked_compiled_manifest(compiled_root, abi=6, vision=True)
    return {"available": True, "copies": [_INTEGRITY.finalize_manifest(module, root,
        compiled_manifest=compiled, abi=6, vision=True) for module in modules]}


def finalize_swiglu(compiled_root, modules, root, architecture):
    present = _INTEGRITY.swiglu_pair_present(compiled_root / "native")
    if present and architecture != "arm64":
        raise ValueError("Standard CPU SwiGLU compiler pair has the wrong target architecture")
    if any(_INTEGRITY.swiglu_pair_present(module / "native") != present for module in modules):
        raise ValueError("Standard CPU SwiGLU package copies do not match the compiler pair")
    if not present:
        return {"available": False, "copies": []}
    compiled = _INTEGRITY.checked_compiled_manifest(compiled_root, swiglu=True)
    return {"available": True, "copies": [_INTEGRITY.finalize_manifest(module, root,
        compiled_manifest=compiled, swiglu=True) for module in modules]}


def finalize_basic_cpu_workers(compiled_root, modules, root, architecture):
    # Use the checked stock ABI3 target, never the architecture of the signer.
    expected = architecture == "arm64"
    if _INTEGRITY.basic_cpu_worker_pair_present(compiled_root / "native") != expected:
        raise ValueError("Basic CPU worker compiler pair does not match the target ABI3 architecture")
    if any(_INTEGRITY.basic_cpu_worker_pair_present(module / "native") != expected for module in modules):
        raise ValueError("Basic CPU worker package copies do not match the compiler pair")
    if not expected:
        return {"available": False, "copies": []}
    compiled = _INTEGRITY.checked_compiled_manifest(compiled_root, basic_cpu_workers=True)
    # A malformed second copy must not reseal the first one.
    for module in modules:
        _INTEGRITY.finalize_manifest(module, root, compiled_manifest=compiled, basic_cpu_workers=True, check_only=True)
    return {"available": True, "copies": [_INTEGRITY.finalize_manifest(module, root,
        compiled_manifest=compiled, basic_cpu_workers=True) for module in modules]}


def finalize_mini_littlebit(compiled_root, modules, root, architecture):
    compiled = _INTEGRITY.checked_compiled_manifest(compiled_root, mini_littlebit=True)
    if compiled["architecture"] != architecture:
        raise ValueError("Mini LittleBit compiler pair has the wrong worker architecture")
    # Validate all copies before resealing the first manifest.
    for module in modules:
        _INTEGRITY.finalize_manifest(module, root, compiled_manifest=compiled, mini_littlebit=True, check_only=True)
    return [_INTEGRITY.finalize_manifest(module, root, compiled_manifest=compiled, mini_littlebit=True)
        for module in modules]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-root", type=Path)
    parser.add_argument("--app-root", type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin" or bool(args.worker_root) == bool(args.app_root):
        raise ValueError("select exactly one actual macOS worker or app root")
    if args.worker_root:
        root = args.worker_root.resolve()
        modules = [root / "_internal/omni_core"]
    else:
        root = args.app_root.resolve()
        if root.suffix != ".app":
            raise ValueError("native kernel finalization requires its exact app bundle")
        resources = root / "Contents/Resources"
        modules = [resources / "engine/omni_core", resources / "engine-runtime/_internal/omni_core"]
    compiled_root = Path(__file__).resolve().parents[1] / "engine/omni_core"
    compiled = _INTEGRITY.checked_compiled_manifest(compiled_root)
    ultra = _INTEGRITY.checked_compiled_manifest(compiled_root, abi=2)
    basic = {abi: _INTEGRITY.checked_compiled_manifest(compiled_root, abi=abi) for abi in (3, 4, 5, 6)}
    vulkan = _VULKAN.checked_compiled_manifest(compiled_root)
    vision = finalize_vision(compiled_root, modules, root, basic[6]["architecture"])
    swiglu = finalize_swiglu(compiled_root, modules, root, compiled["architecture"])
    basic_cpu_workers = finalize_basic_cpu_workers(compiled_root, modules, root, basic[3]["architecture"])
    mini_littlebit = finalize_mini_littlebit(compiled_root, modules, root, compiled["architecture"])
    for module in modules:
        _INTEGRITY.finalize_zig_pcm24(module, root)
    print(json.dumps({"nativeKernels": [_INTEGRITY.finalize_manifest(module, root, compiled_manifest=compiled) for module in modules],
        "ultraNativeKernels": [_INTEGRITY.finalize_manifest(module, root, compiled_manifest=ultra, abi=2) for module in modules],
        "basicNativeKernels": [{"abi": abi, "copies": [_INTEGRITY.finalize_manifest(module, root,
            compiled_manifest=manifest, abi=abi) for module in modules]} for abi, manifest in basic.items()],
        "basicVisionForward": vision,
        "basicCpuWorkers": basic_cpu_workers,
        "miniLittleBitKernels": mini_littlebit,
        "standardCpuSwiGLU": swiglu,
        "vulkanNativeKernels": [_VULKAN.finalize_manifest(module, root, compiled_manifest=vulkan) for module in modules]}))


if __name__ == "__main__": main()
