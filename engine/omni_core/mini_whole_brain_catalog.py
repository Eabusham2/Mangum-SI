"""Mini's own catalog, backed by the issued host and its unified native MSS."""
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import struct

from .mini_application_checkpoint import _FORMAT
from .whole_brain_catalog import SHARD_BYTES, _sha, check_cancel, digest, read_owned_json


_POINTER_FIELDS = {"format", "formatVersion", "activeGeneration", "contentSha256",
                   "generationManifest", "generationManifestSha256", "replayCount"}
_ENCODINGS = {"_mini_packed_weights": "littlebit-binary-f16", "_mini_packed_bias": "f16le",
              "_mini_fp16_values": "f16le", "_mini_fp32_masters": "f32le-training-master"}
_ISSUER = object()


def validate_mini_catalog_binding(receipt):
    fields = {"format", "coreSha256", "generationSha256", "nativeArchitectureSha256"}
    if (type(receipt) is not dict or set(receipt) != fields or receipt["format"] != _FORMAT
            or not all(_sha(receipt[name]) for name in fields - {"format"})):
        raise ValueError("Mini catalog needs its exact native checkpoint receipt")
    return dict(receipt)


def mini_catalog_source_binding(metadata):
    """Saved DATA, never authority to construct a host or read legacy tensors."""
    from .mini_native_architecture import is_mini_descriptor, validate_mini_native_architecture

    config = metadata.get("config")
    raw = config.get("native_architecture") if isinstance(config, Mapping) else None
    if "mini_application_checkpoint" not in metadata and not is_mini_descriptor(raw):
        return None
    if (metadata.get("format") != "omni-cortex-engine" or metadata.get("release_format") != "stable-1.0"
            or type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 1
            or any(metadata.get(name) is not None for name in (
                "connected_regions", "connected_layout", "connected_graph_states", "basicNativeDomain",
                "ultra_state", "nap_memory", "packed_ternary_manifest"))
            or (metadata.get("substrate") or {}).get("persistence") is not None):
        raise ValueError("Mini catalog requires its original solo native checkpoint")
    descriptor = validate_mini_native_architecture(raw)
    receipt = validate_mini_catalog_binding(metadata.get("mini_application_checkpoint"))
    pointer, files = metadata.get("mutable_state"), metadata.get("files")
    generation = receipt["generationSha256"]
    core = "state/blobs/%s.safetensors" % receipt["coreSha256"]
    if (type(pointer) is not dict or set(pointer) != _POINTER_FIELDS
            or pointer["format"] != "omni-mutable-state" or type(pointer["formatVersion"]) is not int
            or pointer["formatVersion"] != 1 or pointer["activeGeneration"] != generation
            or pointer["contentSha256"] != generation
            or pointer["generationManifest"] != "generations/%s/manifest.json" % generation
            or not _sha(pointer["generationManifestSha256"])
            or type(pointer["replayCount"]) is not int or pointer["replayCount"] < 0
            or receipt["nativeArchitectureSha256"] != descriptor["sha256"]
            or type(files) is not dict or files.get("core") != core or files.get("substrate") != core):
        raise ValueError("Mini catalog does not select its original unified MSS roles")
    return receipt


def _generation_roles(metadata, generation, receipt):
    from .mini_application_checkpoint import require_mini_generation_context
    from .config import OmniConfig

    pointer, raw = metadata["mutable_state"], metadata["config"]
    descriptor = raw["native_architecture"]
    native, roles, replay = (generation.get(key) for key in ("metadata", "roles", "replay"))
    if (generation.get("format") != "omni-mutable-state" or type(generation.get("formatVersion")) is not int
            or generation["formatVersion"] != 1 or generation.get("safeTensorOnly") is not True
            or generation.get("transactional") is not True or generation.get("brainId") != metadata["brain_id"]
            or generation.get("contentSha256") != receipt["generationSha256"]
            or type(native) is not dict or native.get("miniApplicationFormat") != _FORMAT
            or native.get("nativeArchitectureSha256") != receipt["nativeArchitectureSha256"]
            or not _sha(native.get("parameterChecksum"))
            or type(native.get("trainingSteps")) is not int or native["trainingSteps"] < 0
            or native["trainingSteps"] != (metadata.get("counters") or {}).get("training_steps")
            or type(replay) is not dict or replay.get("count") != pointer["replayCount"]
            or type(roles) is not dict or set(roles) != {"core", "plasticity", "optimizer"}):
        raise ValueError("Mini catalog generation differs from its selected native checkpoint")
    for spec in roles.values():
        if (type(spec) is not dict or set(spec) != {"path", "sha256", "bytes", "tensorCount"}
                or not _sha(spec["sha256"]) or spec["path"] != "blobs/%s.safetensors" % spec["sha256"]
                or type(spec["bytes"]) is not int or spec["bytes"] < 10
                or type(spec["tensorCount"]) is not int or spec["tensorCount"] < 0):
            raise ValueError("Mini catalog requires exact content-addressed MSS role descriptors")
    if (roles["core"]["sha256"] != receipt["coreSha256"]
            or metadata["files"].get("plasticity") != "state/" + roles["plasticity"]["path"]):
        raise ValueError("Mini catalog source differs from its selected MSS files")
    require_mini_generation_context(OmniConfig(**raw), descriptor, native, metadata)
    return roles


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def verify_mini_catalog_checkpoint(engine, metadata, receipt, *, admit, cancelled=None):
    """Read current source without mkdir, mapping tensors, or a neural Load."""
    from .mini_creation_origin import _owned_file
    from .mini_native_host_checkpoint import _FORMAT as HOST_FORMAT

    engine = Path(engine)
    pointer = metadata["mutable_state"]
    relative = "state/" + pointer["generationManifest"]
    manifest = _owned_file(engine, relative)
    proofs = {relative: _stamp(manifest.lstat())}
    generation, _ = read_owned_json(engine, relative, admit=admit, cancelled=cancelled,
                                    expected_sha=pointer["generationManifestSha256"])
    if digest({key: value for key, value in generation.items() if key != "contentSha256"}) != receipt["generationSha256"]:
        raise ValueError("Mini catalog content-addressed generation checksum differs")
    roles = _generation_roles(metadata, generation, receipt)
    admit(4 * SHARD_BYTES, "Mini catalog role checksum window")
    for name, spec in sorted(roles.items()):
        relative = "state/" + spec["path"]
        path = _owned_file(engine, relative)
        proofs[relative] = stamp = _stamp(path.lstat())
        checksum = hashlib.sha256()
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "rb") as stream:
            if _stamp(os.fstat(stream.fileno())) != stamp or stamp[3] != spec["bytes"]:
                raise ValueError("Mini catalog selected role changed before reading")
            remaining = spec["bytes"]
            if name == "core":
                prefix = stream.read(8)
                amount = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
                if not 0 < amount <= min(spec["bytes"] - 8, 100_000_000):
                    raise ValueError("Mini catalog core has no bounded native header")
                admit(8 * amount + 4 * SHARD_BYTES, "Mini catalog native source header")
                header_bytes = stream.read(amount)
                checksum.update(prefix)
                checksum.update(header_bytes)
                try:
                    header = json.loads(header_bytes)
                    host = header["__metadata__"]
                    valid = (set(host) == {"format", "plan", "owners", "controls"} and host["format"] == HOST_FORMAT
                        and host["plan"] == digest(metadata["config"]["native_architecture"]["constructorPlan"])
                        and len(header) == spec["tensorCount"] + 1 and header.get("memory_topology", {}).get("dtype") == "U8")
                except (KeyError, TypeError, AttributeError, ValueError):
                    valid = False
                if not valid:
                    raise ValueError("Mini catalog core is not its native host checkpoint")
                remaining -= 8 + amount
            while remaining:
                check_cancel(cancelled)
                chunk = stream.read(min(remaining, SHARD_BYTES))
                if not chunk:
                    raise ValueError("Mini catalog selected role ended before its checksum extent")
                remaining -= len(chunk)
                checksum.update(chunk)
            if stream.read(1) or checksum.hexdigest() != spec["sha256"] or _stamp(os.fstat(stream.fileno())) != stamp:
                raise ValueError("Mini catalog selected %s role checksum differs" % name)

    def require_current():
        check_cancel(cancelled)
        if any(_stamp(_owned_file(engine, name).lstat()) != stamp for name, stamp in proofs.items()):
            raise ValueError("Mini catalog source changed during the selected read")

    require_current()
    return require_current


class _MiniCatalogRead:
    def __init__(self, key, brain, host, metadata, roots, owners, source):
        if key is not _ISSUER:
            raise TypeError("Mini catalog scope requires actual saved host custody")
        self.brain, self.host, self.metadata, self.roots = brain, host, metadata, roots
        self.owners, self.source = owners, source
        self.names, self.streams = set(source.owners), set()

    def owner_data(self, alias, module):
        from .mini_paged_owner import MiniPagedProjection
        from .mini_paged_vector import MiniPagedVector
        import torch

        if module not in self.owners:
            if type(module) in (MiniPagedProjection, MiniPagedVector):
                raise ValueError("Mini catalog encountered an unrelated factor owner")
            return {}
        if type(module) not in (MiniPagedProjection, MiniPagedVector) or module._pager is not self.brain.core_pager:
            raise ValueError("Mini catalog factor lost its actual pager")
        name, seal = module._name, module._publication
        if name not in self.names or self.source.owners[name] != [seal.revision, list(seal.digests)]:
            raise ValueError("Mini catalog factor differs from its actual saved owner revision")
        self.names.remove(name)
        base = alias if alias.startswith("memory.") else "forest." + alias
        streams = []
        for (field, size), sha in zip(module._sizes.items(), seal.digests, strict=True):
            tensor_key = base + "." + field
            spec = self.source.reader.specs.get(tensor_key)
            if (field not in _ENCODINGS or spec is None or tensor_key in self.source.controls or tensor_key in self.streams
                    or spec.dtype is not torch.uint8 or spec.shape != (size,) or spec.byte_count != size):
                raise ValueError("Mini catalog factor differs from its saved stream geometry")
            self.streams.add(tensor_key)
            streams.append({"field": field, "tensorKey": tensor_key, "byteLength": size,
                            "sha256": sha, "encoding": _ENCODINGS[field]})
        return {"sourceKind": "mini-unified-mss", "sourceGeneration": self.metadata["mutable_state"]["activeGeneration"],
                "nativeOwnerId": name, "miniStreams": streams}

    def finish_inventory(self):
        if self.names or self.streams.intersection(self.source.controls) or (
                len(self.streams) + len(self.source.controls) != len(self.source.reader.specs)
                or any(name not in self.source.reader.specs for name in self.source.controls)):
            raise ValueError("Mini catalog did not register the original host's entire factor census")


def require_mini_catalog_read(scope, brain, metadata):
    if (type(scope) is not _MiniCatalogRead or scope.brain is not brain or scope.metadata is not metadata
            or scope.host is not brain._mini_native_host):
        raise TypeError("Mini catalog needs its exact staged native host scope")


def publish_mini_whole_brain_catalog(brain, metadata, engine_path, generation, *, admit, reserve_disk):
    """Join original module registrations to the selected host header, not a tensor map."""
    from .basic_brain_factory import BASIC_ROOT_NAMES
    from .mini_adaptive_application import mini_born_plan
    from .mini_creation_origin import _actual, _owned_file
    from .mini_decoder_checkpoint import _CHECKPOINT_KEY, _ModuleCheckpointSource, _checkpoint_reader
    from .mini_native_host_checkpoint import _FORMAT as HOST_FORMAT
    from .whole_brain_catalog import publish_whole_brain_catalog

    receipt = mini_catalog_source_binding(metadata)
    if receipt is None or Path(engine_path) != brain.engine_path or metadata["mutable_state"] != brain.mutable_state_manifest:
        raise ValueError("Mini catalog requires the actual staged checkpoint")
    roles = _generation_roles(metadata, generation, receipt)
    admit(512 * 1024 + roles["core"]["tensorCount"] * 1024, "Mini catalog admitted owner registry")
    host = _actual(brain)
    roots = {**{role: getattr(host.forest, role) for role in BASIC_ROOT_NAMES}, "memory": host.memory.module_root}
    plan = mini_born_plan(brain.config)
    path = _owned_file(engine_path, metadata["files"]["core"])
    with _checkpoint_reader(plan, brain.core_pager, path, sparse=True) as reader:
        source = _ModuleCheckpointSource(_CHECKPOINT_KEY, plan, brain.core_pager, reader, format_name=HOST_FORMAT)
        owners = frozenset(host.owners())
        if len(reader.specs) != roles["core"]["tensorCount"] or len(owners) != len(source.owners):
            raise ValueError("Mini catalog staged factor inventory differs from the issued host")
        scope = _MiniCatalogRead(_ISSUER, brain, host, metadata, roots, owners, source)
        return publish_whole_brain_catalog(brain, metadata, engine_path, admit=admit,
                                          reserve_disk=reserve_disk, _mini_scope=scope)
