"""Build-only source/payload custody for the optional selected-Metal adapter."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("omni_vulkan_macho_integrity", Path(__file__).with_name("native_kernel_integrity.py"))
_MACHO = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MACHO)
SOURCES = ("packed_vulkan_integer.h", "packed_vulkan_integer.comp", "packed_vulkan_integer.cpp")
POINTER = "vulkan-integer-manifest.json"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16384), b""): value.update(block)
    return value.hexdigest()


def source_identity(directory):
    value = hashlib.sha256()
    for name in SOURCES:
        value.update(name.encode("ascii") + b"\0")
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(16384), b""): value.update(block)
    return value.hexdigest()


def payload_fields(library, runtime):
    own = _MACHO.macho_payload(library, library_name=library.name)
    driver = _MACHO.macho_payload(runtime, library_name=runtime.name)
    if own["architecture"] != driver["architecture"]:
        raise ValueError("Vulkan shim/runtime machine architectures differ")
    return {"machoPayloadVersion": 1, "machoPayloadSha256": own["sha256"],
        "runtimeMachOPayloadSha256": driver["sha256"]}


def checked_compiled_manifest(module_root):
    root = Path(module_root)
    pointer = root / "native" / POINTER
    if not pointer.is_file(): return None
    manifest = json.loads(pointer.read_text(encoding="utf-8"))
    if (manifest.get("format") != "omni-vulkan-packed-integer" or manifest.get("platform") != "darwin"
            or type(manifest.get("abi")) is not int or manifest["abi"] != 1
            or manifest.get("file") != "omni_vulkan_packed_integer.dylib"
            or manifest.get("runtime") != "libMoltenVK.dylib"
            or manifest.get("shader") != "packed_vulkan_integer.spv"
            or manifest.get("license") != "MoltenVK-LICENSE.txt"
            or manifest.get("sourceSha256") != source_identity(root / "kernels")):
        raise ValueError("Vulkan compiler manifest/source custody is invalid")
    fields = payload_fields(root / "native" / manifest["file"], root / "native" / manifest["runtime"])
    if any(type(manifest.get(key)) is not type(value) or manifest.get(key) != value for key, value in fields.items()):
        raise ValueError("Vulkan compiler machine-payload custody changed")
    for file_key, hash_key in (("file", "sha256"), ("runtime", "runtimeSha256"),
            ("shader", "shaderSha256"), ("license", "licenseSha256")):
        if digest(root / "native" / manifest[file_key]) != manifest[hash_key]:
            raise ValueError("Vulkan compiler artifact bytes changed")
    return manifest


def finalize_manifest(module_root, package_root, *, compiled_manifest):
    root, package = Path(module_root).resolve(), Path(package_root).resolve()
    root.relative_to(package)
    pointer = root / "native" / POINTER
    if compiled_manifest is None:
        if pointer.exists(): raise ValueError("Vulkan package has no current compiler-issued custody")
        return {"available": False}
    manifest = json.loads(pointer.read_text(encoding="utf-8"))
    if (set(manifest) != set(compiled_manifest) or any(type(manifest[key]) is not type(value) or manifest[key] != value
            for key, value in compiled_manifest.items() if key not in {"sha256", "runtimeSha256"})):
        raise ValueError("Vulkan package differs from its exact compiler-issued manifest")
    files = [pointer, *(root / "kernels" / name for name in SOURCES),
        *(root / "native" / manifest[key] for key in ("file", "runtime", "shader", "license"))]
    for path in files:
        path.resolve(strict=True).relative_to(package)
        if path.is_symlink() or not path.is_file(): raise ValueError("Vulkan packaging needs regular contained source/artifact files")
    if source_identity(root / "kernels") != manifest["sourceSha256"]:
        raise ValueError("Vulkan packaged source changed")
    native = root / "native"
    fields = payload_fields(native / manifest["file"], native / manifest["runtime"])
    if any(manifest[key] != value for key, value in fields.items()):
        raise ValueError("Vulkan packaging replaced compiled machine payload")
    for file_key, hash_key in (("shader", "shaderSha256"), ("license", "licenseSha256")):
        if digest(native / manifest[file_key]) != manifest[hash_key]: raise ValueError("Vulkan non-signable artifact changed")
    updated = {**manifest, "sha256": digest(native / manifest["file"]), "runtimeSha256": digest(native / manifest["runtime"])}
    if (payload_fields(native / manifest["file"], native / manifest["runtime"]) != fields
            or digest(native / manifest["file"]) != updated["sha256"]
            or digest(native / manifest["runtime"]) != updated["runtimeSha256"]):
        raise ValueError("Vulkan payload changed while final bytes were checked")
    if updated != manifest:
        staging = pointer.with_suffix(".json.next")
        with staging.open("x", encoding="utf-8") as stream:
            json.dump(updated, stream, sort_keys=True); stream.write("\n")
        staging.replace(pointer)
    return {"available": True, "compiledPayloadUnchanged": True, "sha256": updated["sha256"],
        "runtimeSha256": updated["runtimeSha256"], "sourceSha256": updated["sourceSha256"]}
