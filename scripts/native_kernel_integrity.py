"""Build-only Mach-O custody across relocation and code signing; stdlib only.

Runtime verification still hashes the entire final file. This fingerprint is
only a build proof that re-signing/rebasing the dylib's own ID and loader rpath
did not replace its machine payload, dependencies or functional load commands.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import stat
import struct


VISION_LIBRARY = "omni_basic_radix3_convolution_vision_kernel.dylib"
VISION_MANIFEST = "basic-convolution-vision-manifest.json"
VISION_SOURCE = "basic_convolution_vision.cpp"
VISION_FORMAT = "omni-basic-convolution-vision-native-kernel"
SWIGLU_LIBRARY = "omni_standard_cpu_swiglu.dylib"
SWIGLU_MANIFEST = "standard-cpu-swiglu-manifest.json"
SWIGLU_SOURCE = "standard_cpu_swiglu.cpp"
SWIGLU_FORMAT = "omni-standard-cpu-swiglu-native-kernel"
BASIC_CPU_WORKER_LIBRARY = "omni_basic_radix3_workers_kernel.dylib"
BASIC_CPU_WORKER_MANIFEST = "basic-cpu-workers-manifest.json"
BASIC_CPU_WORKER_SOURCE = "basic_radix3_workers.cpp"
BASIC_CPU_WORKER_STOCK_SOURCE = "basic_radix3.cpp"
BASIC_CPU_WORKER_FORMAT = "omni-basic-abi3-cpu-workers"
MINI_LITTLEBIT_STEM = "omni_mini_littlebit_kernel"
MINI_LITTLEBIT_LIBRARY = MINI_LITTLEBIT_STEM + ".dylib"
MINI_LITTLEBIT_MANIFEST = "mini-littlebit-manifest.json"
MINI_LITTLEBIT_SOURCE = "mini_littlebit.cpp"
MINI_LITTLEBIT_METAL_SOURCES = ("mini_littlebit_metal_host.mm", "mini_littlebit_metal_fp64.metal")
MINI_LITTLEBIT_FORMAT = "omni-mini-littlebit-native-kernel"
ZIG_PCM24_LIBRARY = "_native_zig_pcm24.so"
ZIG_PCM24_RECEIPT = "_native_zig_pcm24.json"
_CPU_WORKER_FIELDS = frozenset({"format", "version", "abi", "stockAbi", "platform", "architecture",
    "file", "sha256", "sourceSha256", "stockSourceSha256", "machoPayloadVersion", "machoPayloadSha256"})
_MINI_LITTLEBIT_FIELDS = frozenset({"format", "version", "abi", "platform", "architecture",
    "file", "sha256", "sourceSha256", "machoPayloadVersion", "machoPayloadSha256"})


def vision_pair_present(directory):
    """Optional means both regular files or neither, never a partial pair."""
    return _optional_pair_present(directory, VISION_LIBRARY, VISION_MANIFEST, "Basic vision forward")


def swiglu_pair_present(directory):
    return _optional_pair_present(directory, SWIGLU_LIBRARY, SWIGLU_MANIFEST, "Standard CPU SwiGLU")


def basic_cpu_worker_pair_present(directory):
    return _optional_pair_present(directory, BASIC_CPU_WORKER_LIBRARY, BASIC_CPU_WORKER_MANIFEST, "Basic CPU worker")


def _optional_pair_present(directory, library, manifest, name):
    directory = Path(directory)
    found = 0
    for filename in (library, manifest):
        try:
            item = (directory / filename).lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(item.st_mode):
            raise ValueError(f"{name} artifact pair must contain plain files")
        found += 1
    if found == 1:
        raise ValueError(f"{name} compiler or package pair is incomplete")
    return found == 2


def macho_payload(path, *, raw=None, library_name="omni_packed_kernel.dylib"):
    if library_name not in {"omni_packed_kernel.dylib", "omni_ultra_packed_kernel.dylib", "omni_basic_radix3_kernel.dylib", "omni_basic_radix3_tables_kernel.dylib",
            "omni_basic_radix3_gains_kernel.dylib", "omni_basic_radix3_convolution_kernel.dylib",
            "omni_vulkan_packed_integer.dylib", "libMoltenVK.dylib", VISION_LIBRARY, SWIGLU_LIBRARY,
            BASIC_CPU_WORKER_LIBRARY, MINI_LITTLEBIT_LIBRARY, ZIG_PCM24_LIBRARY}:
        raise ValueError("native kernel Mach-O profile is not recognized")
    raw = Path(path).read_bytes() if raw is None else raw
    if len(raw) < 32:
        raise ValueError("native kernel Mach-O header is truncated")
    magic, cpu, subtype, filetype, commands, command_bytes, flags, reserved = struct.unpack_from("<IiiIIIII", raw)
    expected_type = 8 if library_name == ZIG_PCM24_LIBRARY else 6
    if magic != 0xFEEDFACF or cpu not in (0x1000007, 0x100000C) or filetype != expected_type:
        raise ValueError("native kernel must be a thin supported 64-bit Mach-O image of its declared type")
    end, offset, records, data_offsets, signature, rpaths = 32 + command_bytes, 32, [], [], None, []
    if not commands or commands > command_bytes // 8 or end > len(raw):
        raise ValueError("native kernel Mach-O commands are invalid")
    def text(command, start):
        if not 0 <= start < len(command) or b"\0" not in command[start:]:
            raise ValueError("native kernel Mach-O string is invalid")
        return command[start:].split(b"\0", 1)[0].decode("utf-8")
    for _ in range(commands):
        if offset + 8 > end:
            raise ValueError("native kernel Mach-O command is truncated")
        kind, size = struct.unpack_from("<II", raw, offset)
        if size < 8 or size % 8 or offset + size > end:
            raise ValueError("native kernel Mach-O command size is invalid")
        command = bytearray(raw[offset:offset + size]); offset += size
        if kind == 0x1D:  # LC_CODE_SIGNATURE: external cryptographic envelope.
            if signature is not None or size != 16:
                raise ValueError("native kernel Mach-O signature command is invalid")
            signature = struct.unpack_from("<II", command, 8)
        elif kind == 0x8000001C:  # LC_RPATH; only the known PyInstaller relative path.
            if size < 16:
                raise ValueError("native kernel Mach-O rpath is invalid")
            value = text(command, struct.unpack_from("<I", command, 8)[0])
            if value != "@loader_path/../.." or value in rpaths:
                raise ValueError("native kernel Mach-O contains an unexpected rpath")
            rpaths.append(value)
        elif kind == 0xD:  # LC_ID_DYLIB: normalize only this library's own path.
            if size < 24:
                raise ValueError("native kernel Mach-O ID is invalid")
            name = text(command, struct.unpack_from("<I", command, 8)[0])
            if Path(name).name != library_name:
                raise ValueError("native kernel Mach-O ID names a foreign library")
            records.append([kind, command[12:24].hex(), library_name])
        else:
            if kind == 0x19:  # LC_SEGMENT_64.
                if size < 72:
                    raise ValueError("native kernel Mach-O segment is truncated")
                segment = bytes(command[8:24]).split(b"\0", 1)[0]
                sections = struct.unpack_from("<I", command, 64)[0]
                if 72 + sections * 80 != size:
                    raise ValueError("native kernel Mach-O section table is invalid")
                if segment == b"__LINKEDIT":
                    # Only these two sizes include a changing signature blob.
                    command[32:40] = b"\0" * 8
                    command[48:56] = b"\0" * 8
                for index in range(sections):
                    section = 72 + index * 80
                    position = struct.unpack_from("<I", command, section + 48)[0]
                    section_flags = struct.unpack_from("<I", command, section + 64)[0]
                    section_size = struct.unpack_from("<Q", command, section + 40)[0]
                    if section_flags & 0xFF not in (1, 0xC, 0x12) and section_size:
                        if position < end or position + section_size > len(raw):
                            raise ValueError("native kernel Mach-O section is out of bounds")
                        data_offsets.append(position)
            records.append([kind, command.hex()])
    if offset != end or not data_offsets:
        raise ValueError("native kernel Mach-O has no closed machine payload")
    payload_start = min(data_offsets)
    payload_end = len(raw) if signature is None else signature[0]
    if payload_start >= payload_end or signature is not None and (
            signature[1] <= 0 or signature[0] + signature[1] != len(raw)):
        raise ValueError("native kernel Mach-O signature/payload bounds are invalid")
    header = [magic, cpu, subtype, filetype, flags, reserved]
    hasher = hashlib.sha256(json.dumps([header, records], separators=(",", ":")).encode())
    hasher.update(raw[payload_start:payload_end])
    return {"version": 1, "architecture": "arm64" if cpu == 0x100000C else "x86_64",
        "sha256": hasher.hexdigest(), "rpaths": rpaths}


def finalize_zig_pcm24(module, package_root):
    """Re-sign only the complete optional worker pair with unchanged payload."""
    if not _optional_pair_present(module, ZIG_PCM24_LIBRARY, ZIG_PCM24_RECEIPT, "Zig PCM24"):
        return
    module.resolve().relative_to(package_root.resolve())
    image, receipt = module / ZIG_PCM24_LIBRARY, module / ZIG_PCM24_RECEIPT
    if not 0 < image.stat().st_size <= 2 * 1024 * 1024 or not 0 < receipt.stat().st_size <= 4096:
        raise ValueError("Zig PCM24 compiler pair exceeds its bounded artifact size")
    expected, raw = json.loads(receipt.read_bytes()), image.read_bytes()
    payload = macho_payload(image, raw=raw, library_name=ZIG_PCM24_LIBRARY)
    if (type(expected) is not dict or expected.keys() != {"abi", "file", "sha256", "machoPayloadSha256"}
            or type(expected["abi"]) is not int or expected["abi"] != 1 or expected["file"] != ZIG_PCM24_LIBRARY
            or payload["architecture"] != "arm64" or expected["machoPayloadSha256"] != payload["sha256"]):
        raise ValueError("Zig PCM24 package does not match its compiled machine payload")
    expected["sha256"] = hashlib.sha256(raw).hexdigest()
    replacement = receipt.with_suffix(".next")
    with replacement.open("x", encoding="utf-8") as f:
        json.dump(expected, f, sort_keys=True)
    replacement.replace(receipt)


def _profile(abi, *, vision=False, swiglu=False, basic_cpu_workers=False, mini_littlebit=False):
    profiles = {
        1: ("manifest.json", "omni_packed_kernel.dylib", "weighted_ternary.cpp"),
        2: ("ultra-manifest.json", "omni_ultra_packed_kernel.dylib", "ultra_weighted_ternary.cpp"),
        3: ("basic-manifest.json", "omni_basic_radix3_kernel.dylib", "basic_radix3.cpp"),
        4: ("basic-tables-manifest.json", "omni_basic_radix3_tables_kernel.dylib", "basic_tables.cpp"),
        5: ("basic-gains-manifest.json", "omni_basic_radix3_gains_kernel.dylib", "basic_gains.cpp"),
        6: ("basic-convolution-manifest.json", "omni_basic_radix3_convolution_kernel.dylib", "basic_convolution.cpp"),
    }
    if type(abi) is not int or abi not in profiles:
        raise ValueError("native kernel ABI profile is not recognized")
    if mini_littlebit:
        if abi != 1 or vision or swiglu or basic_cpu_workers:
            raise ValueError("Mini LittleBit requires its separate ABI1 profile")
        return MINI_LITTLEBIT_MANIFEST, MINI_LITTLEBIT_LIBRARY, MINI_LITTLEBIT_SOURCE
    if basic_cpu_workers:
        if abi != 1 or vision or swiglu:
            raise ValueError("Basic CPU workers require their separate ABI1 companion profile")
        return BASIC_CPU_WORKER_MANIFEST, BASIC_CPU_WORKER_LIBRARY, BASIC_CPU_WORKER_SOURCE
    if swiglu:
        if abi != 1 or vision:
            raise ValueError("Standard CPU SwiGLU requires its separate ABI1 profile")
        return SWIGLU_MANIFEST, SWIGLU_LIBRARY, SWIGLU_SOURCE
    if vision:
        if abi != 6:
            raise ValueError("Basic vision forward requires its stock ABI6 format")
        return VISION_MANIFEST, VISION_LIBRARY, VISION_SOURCE
    return profiles[abi]


def _vision_source_agrees(manifest, stock):
    return (manifest.get("format") == VISION_FORMAT and manifest.get("architecture") == "arm64"
        and stock.is_file() and not stock.is_symlink()
        and manifest.get("stockSourceSha256") == hashlib.sha256(stock.read_bytes()).hexdigest())


def _swiglu_source_agrees(manifest, stock):
    return (manifest.get("format") == SWIGLU_FORMAT and manifest.get("architecture") == "arm64"
        and stock.is_file() and not stock.is_symlink()
        and manifest.get("stockSourceSha256") == hashlib.sha256(stock.read_bytes()).hexdigest())


def _basic_cpu_worker_source_agrees(manifest, stock):
    return (manifest.keys() == _CPU_WORKER_FIELDS and manifest.get("format") == BASIC_CPU_WORKER_FORMAT
        and manifest.get("architecture") == "arm64"
        and all(type(manifest.get(name)) is int and manifest[name] == value
            for name, value in (("version", 1), ("stockAbi", 3), ("machoPayloadVersion", 1)))
        and stock.is_file() and not stock.is_symlink()
        and manifest.get("stockSourceSha256") == hashlib.sha256(stock.read_bytes()).hexdigest())


def _mini_littlebit_manifest_agrees(manifest, source):
    fields = _MINI_LITTLEBIT_FIELDS
    if "metalSourceSha256" in manifest:
        paths = tuple(source.with_name(name) for name in MINI_LITTLEBIT_METAL_SOURCES)
        if (manifest.get("architecture") != "x86_64" or any(
                path.resolve() != path or not path.is_file() or not 0 < path.stat().st_size <= 65536 for path in paths)
                or manifest["metalSourceSha256"] != mini_metal_source_sha256(path.read_bytes() for path in paths)):
            return False
        fields = fields | {"metalSourceSha256"}
    return (manifest.keys() == fields and manifest.get("format") == MINI_LITTLEBIT_FORMAT
        and all(type(manifest.get(key)) is int and manifest[key] == 1
            for key in ("version", "machoPayloadVersion"))
        and isinstance(manifest.get("sha256"), str) and re.fullmatch("[a-f0-9]{64}", manifest["sha256"])
        and not source.is_symlink())


def mini_metal_source_sha256(bodies):
    return hashlib.sha256(b"".join(len(item).to_bytes(8, "big") + item for item in bodies)).hexdigest()


def finalize_manifest(module_root, package_root, *, compiled_manifest, abi=1, vision=False, swiglu=False,
                      basic_cpu_workers=False, mini_littlebit=False, check_only=False):
    if mini_littlebit and Path(module_root).absolute() != Path(module_root).resolve(strict=True):
        raise ValueError("Mini LittleBit package module root cannot be redirected")
    module_root, package_root = Path(module_root).resolve(), Path(package_root).resolve()
    module_root.relative_to(package_root)
    native = module_root / "native"
    manifest_name, library_name, source_name = _profile(abi, vision=vision, swiglu=swiglu,
        basic_cpu_workers=basic_cpu_workers, mini_littlebit=mini_littlebit)
    if vision and not vision_pair_present(native):
        raise ValueError("Basic vision forward package has no compiler pair")
    if swiglu and not swiglu_pair_present(native):
        raise ValueError("Standard CPU SwiGLU package has no compiler pair")
    if basic_cpu_workers and not basic_cpu_worker_pair_present(native):
        raise ValueError("Basic CPU worker package has no compiler pair")
    if mini_littlebit and not _optional_pair_present(native, library_name, manifest_name, "Mini LittleBit"):
        raise ValueError("Mini LittleBit package has no compiler pair")
    manifest_path = native / manifest_name
    library = native / library_name
    source = module_root / "kernels" / source_name
    stock = module_root / "kernels" / (BASIC_CPU_WORKER_STOCK_SOURCE if basic_cpu_workers else
        "weighted_ternary.cpp" if swiglu else "basic_convolution.cpp")
    paths = (manifest_path, library, source, stock) if vision or swiglu or basic_cpu_workers else (manifest_path, library, source)
    for path in paths:
        path.resolve(strict=True).relative_to(package_root)
        if (not path.is_file() or path == manifest_path and path.is_symlink()
                or mini_littlebit and path.resolve() != path):
            raise ValueError("native kernel package custody requires regular contained files")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (type(manifest) is not dict or type(manifest.get("abi")) is not int or manifest["abi"] != abi or manifest.get("platform") != "darwin"
            or manifest.get("file") != library.name or manifest.get("machoPayloadVersion") != 1
            or manifest.get("sourceSha256") != hashlib.sha256(source.read_bytes()).hexdigest()
            or vision and (source.is_symlink() or not _vision_source_agrees(manifest, stock))
            or swiglu and (source.is_symlink() or not _swiglu_source_agrees(manifest, stock))
            or basic_cpu_workers and (source.is_symlink() or not _basic_cpu_worker_source_agrees(manifest, stock))
            or mini_littlebit and not _mini_littlebit_manifest_agrees(manifest, source)):
        raise ValueError("native kernel manifest ABI/source/payload custody is invalid")
    if (set(manifest) != set(compiled_manifest) or any(type(manifest[key]) is not type(value) or manifest[key] != value
            for key, value in compiled_manifest.items() if key != "sha256")):
        raise ValueError("native kernel package differs from its exact compiler-issued manifest")
    raw = library.read_bytes()
    payload = macho_payload(library, raw=raw, library_name=library_name)
    if (manifest.get("architecture") != payload["architecture"]
            or manifest.get("machoPayloadSha256") != payload["sha256"]):
        raise ValueError("native kernel machine payload or architecture differs from its compiled source custody")
    digest = hashlib.sha256(raw).hexdigest()
    updated = {**manifest, "sha256": digest}
    if library.read_bytes() != raw:
        raise ValueError("native kernel changed during final payload verification")
    if not check_only and updated != manifest:
        temporary = manifest_path.with_name(manifest_name + ".next")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(updated, stream, indent=2); stream.write("\n")
        temporary.replace(manifest_path)
    report = {"architecture": payload["architecture"], "sha256": digest,
        "sourceSha256": manifest["sourceSha256"], "compiledPayloadUnchanged": True}
    if basic_cpu_workers:
        report["stockSourceSha256"] = manifest["stockSourceSha256"]
    return report


def checked_compiled_manifest(module_root, *, abi=1, vision=False, swiglu=False,
                             basic_cpu_workers=False, mini_littlebit=False, directory=None):
    module_root = Path(module_root)
    directory = module_root / "native" if directory is None else Path(directory)
    manifest_name, library_name, source_name = _profile(abi, vision=vision, swiglu=swiglu,
        basic_cpu_workers=basic_cpu_workers, mini_littlebit=mini_littlebit)
    if vision and not vision_pair_present(directory):
        raise ValueError("Basic vision forward has no compiler pair")
    if swiglu and not swiglu_pair_present(directory):
        raise ValueError("Standard CPU SwiGLU has no compiler pair")
    if basic_cpu_workers and not basic_cpu_worker_pair_present(directory):
        raise ValueError("Basic CPU worker has no compiler pair")
    if mini_littlebit and not _optional_pair_present(directory, library_name, manifest_name, "Mini LittleBit"):
        raise ValueError("Mini LittleBit compiler pair is missing")
    library = directory / library_name
    source = module_root / "kernels" / source_name
    manifest = json.loads((directory / manifest_name).read_text(encoding="utf-8"))
    raw = library.read_bytes()
    payload = macho_payload(library, raw=raw, library_name=library_name)
    if (type(manifest) is not dict or type(manifest.get("abi")) is not int or manifest["abi"] != abi or manifest.get("platform") != "darwin"
            or manifest.get("file") != library.name or manifest.get("machoPayloadVersion") != 1
            or manifest.get("architecture") != payload["architecture"]
            or manifest.get("machoPayloadSha256") != payload["sha256"]
            or manifest.get("sourceSha256") != hashlib.sha256(source.read_bytes()).hexdigest()
            or vision and (source.is_symlink() or not _vision_source_agrees(manifest, module_root / "kernels/basic_convolution.cpp"))
            or swiglu and (source.is_symlink() or not _swiglu_source_agrees(manifest, module_root / "kernels/weighted_ternary.cpp"))
            or basic_cpu_workers and (source.is_symlink() or not _basic_cpu_worker_source_agrees(
                manifest, module_root / "kernels" / BASIC_CPU_WORKER_STOCK_SOURCE))
            or mini_littlebit and not _mini_littlebit_manifest_agrees(manifest, source)
            or manifest.get("sha256") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("compiler-issued native kernel source/payload/full-file custody is invalid")
    return manifest
