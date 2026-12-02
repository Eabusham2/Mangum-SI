"""Read the original local format-8 resident bank without restoring a brain."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct

import torch

from .activity_clock import ActivityClock
from .bounded_tensor_io import BoundedTensorFile
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .mini_connected_link_checkpoint import _digest
from .mini_connected_sources import _check, _record
from .mini_creation_origin import _owned_file
from .offload import ResourcePolicy, _canonical_sha
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import read_source_fence


_WINDOW = 65536
_SAFE = (1 << 53) - 1
_NAME = "state.working_memory"
_MSS = "omni-mutable-state"
_APPLICATION = "omni-mini-application-checkpoint-1"


@dataclass(slots=True)
class MiniSoloResidentWorking:
    vectors: list[torch.Tensor]
    metadata: list[dict]
    activity_clock: dict
    region: tuple[str, str, int]  # Sole original region: owner, selected generation, local width.
    capacity: int
    attention_epoch: int
    sensory_slots: int  # Saved controller diagnostic, never attributed to individual rows.

    @property
    def region_width(self):
        return self.region[2]


def _count(value, minimum=0):
    return type(value) is int and minimum <= value <= _SAFE


def _quiet_source(engine, root, policy):
    from .mini_connected_merge_replay import checked_solo_pending_replay

    execution = root.get("native_execution")
    if (execution is not None and (type(execution) is not dict or execution.get("status") not in ("completed", "cancelled"))
            or os.path.lexists(engine / ".execution" / "active.json") or any(root.get(key) is not None for key in (
                "connected_regions", "connectedExecution", "idle_speech", "ultra_idle_speech", "nap_memory"))):
        raise ValueError("Mixed Mini resident work cannot transfer a live or paused execution owner")
    if root.get("ingestion_checkpoints") != {}:
        raise ValueError("Mixed Mini resident work cannot transfer pending solo ingestion")
    checked_solo_pending_replay(root)
    accepted, completed = root.get("accepted_chat_inputs"), root.get("completed_chat_turns")
    if type(accepted) is not list or type(completed) is not list or any(type(row) is not dict for row in (*accepted, *completed)):
        raise ValueError("Mixed Mini resident work needs its exact solo Chat ownership")

    def identity(row):
        fields = tuple(row.get(key) for key in ("turnId", "inputSha256", "humanMessageId"))
        return fields if all(type(key) is str and key for key in fields) else None

    known = {key for row in completed if (key := identity(row)) is not None}
    if any(identity(row) not in known for row in accepted):
        raise ValueError("Mixed Mini resident work cannot transfer an unfinished accepted solo turn")
    if read_source_fence(root["brain_id"], marker=root.get("unlearningSourceFence"), policy=policy) is not None:
        raise ValueError("Mixed Mini resident work cannot transfer a source with unlearning exclusions")


def _coordinates(root):
    from .mini_connected_merge_working import _audit_time

    config = root.get("config")
    native = config.get("native_architecture") if type(config) is dict else None
    if (type(native) is not dict or type(native.get("formatVersion")) is not int or native["formatVersion"] != 8
            or native.get("architectureChoice") != "mini" or config.get("origin_kind") != "ground-up"
            or not is_mini_connected_digest(native.get("sha256"))):
        raise ValueError("Mixed Mini resident work needs the original format-8 native Root")
    width, slots, resident = (config.get(key) for key in ("d_model", "working_memory_slots", "memory_resident_items"))
    if (not _count(width, 1) or not _count(config.get("idea_dim"), 1) or config["idea_dim"] != width
            or not _count(slots, 1) or not _count(resident)):
        raise ValueError("Mixed Mini resident work needs the exact original local feature width and capacity")
    boundary = root.get("fresh_attention_boundary")
    epoch = 0
    if boundary is not None:
        if (type(boundary) is not dict or boundary.get("format") != "omni-fresh-attention-boundary"
                or type(boundary.get("formatVersion")) is not int or boundary["formatVersion"] != 1
                or not _count(boundary.get("epoch"), 1)):
            raise ValueError("Mixed Mini resident work lost its original attention epoch")
        epoch = boundary["epoch"]
    context = root.get("current_context")
    sensory = context.get("sensorySlots") if type(context) is dict else None
    if (not _count(sensory) or sensory > slots or not _audit_time(context.get("updatedAt"))
            or "freshAttentionEpoch" in context and (not _count(context["freshAttentionEpoch"]) or context["freshAttentionEpoch"] != epoch)):
        raise ValueError("Mixed Mini resident work lost its exact saved sensory context")
    return width, max(1, min(slots, resident)), epoch, sensory


@contextmanager
def _selected_role(engine, root, role, policy):
    pointer, application, files = (root.get(key) for key in ("mutable_state", "mini_application_checkpoint", "files"))
    generation = pointer.get("activeGeneration") if type(pointer) is dict else None
    seal = role.get("sha256") if type(role) is dict else None
    native = root["config"]["native_architecture"]["sha256"]
    if (not is_mini_connected_digest(generation) or pointer.get("contentSha256") != generation
            or pointer.get("format") != _MSS or type(pointer.get("formatVersion")) is not int or pointer["formatVersion"] != 1
            or not is_mini_connected_digest(pointer.get("generationManifestSha256"))
            or not is_mini_connected_digest(seal) or set(role) != {"path", "sha256", "bytes", "tensorCount"}
            or role["path"] != f"blobs/{seal}.safetensors" or not _count(role["bytes"], 9) or not _count(role["tensorCount"])
            or type(files) is not dict or files.get("plasticity") != "state/" + role["path"]
            or type(application) is not dict or application.get("format") != _APPLICATION
            or application.get("generationSha256") != generation or application.get("nativeArchitectureSha256") != native
            or not is_mini_connected_digest(application.get("coreSha256"))):
        raise ValueError("Mixed Mini resident work needs its Root-selected plasticity receipt")
    manifest_path = f"generations/{generation}/manifest.json"
    if pointer.get("generationManifest") != manifest_path:
        raise ValueError("Mixed Mini resident work needs its exact selected generation path")
    with _record(engine, "state/" + manifest_path, policy) as (manifest, stamp):
        roles, origin, activation = (manifest.get(key) for key in ("roles", "metadata", "activationState"))
        if (stamp != pointer["generationManifestSha256"] or manifest.get("contentSha256") != generation
                or manifest.get("format") != _MSS or type(manifest.get("formatVersion")) is not int or manifest["formatVersion"] != 1
                or manifest.get("brainId") != root["brain_id"] or manifest.get("safeTensorOnly") is not True
                or manifest.get("transactional") is not True or type(roles) is not dict or set(roles) != {"core", "plasticity", "optimizer"}
                or roles["plasticity"] != role or type(roles["core"]) is not dict
                or roles["core"].get("sha256") != application["coreSha256"] or type(origin) is not dict
                or origin.get("miniApplicationFormat") != _APPLICATION or origin.get("nativeArchitectureSha256") != native
                or type(activation) is not list or any(type(name) is not str for name in activation)
                or len(set(activation)) != len(activation)
                or _canonical_sha({key: value for key, value in manifest.items() if key != "contentSha256"}) != generation):
            raise ValueError("Mixed Mini resident work lost the original selected plasticity generation")
        yield generation, _NAME in activation


def _stock_items(items):
    from .mini_connected_merge_working import _metadata, _STOCK_KEYS

    exact, seen = [], set()
    for item in items:
        if type(item) is not dict or set(item) != _STOCK_KEYS or type(item["assemblyId"]) is not str:
            raise ValueError("Mixed Mini resident work needs exact stock solo workspace metadata")
        wire = json.dumps(item, allow_nan=False, sort_keys=True, separators=(",", ":"))
        checked, _ = _metadata(wire, item["assemblyId"], 1, solo=True)
        if len(wire) > 4096 or checked["id"] in seen:
            raise ValueError("Mixed Mini resident work has duplicate or oversized workspace metadata")
        exact.append(checked)
        seen.add(checked["id"])
    return exact


@contextmanager
def read_mini_solo_resident_working(engine, root, role, *, policy, cancelled=None, expected_root_sha256=None):
    """Hold the exact F8 Root, MSS selection and local F32 workspace during use.

    The caller still owns whole-source/SQLite and global exclusion checks. No
    live capture, session lease or per-row sensory identity is recoverable from
    the current-context diagnostic. A nonzero diagnostic needs real rows.
    """
    engine = Path(engine)
    if (type(policy) is not ResourcePolicy or engine.name != "engine" or engine.resolve(strict=True) != engine
            or type(root) is not dict):
        raise ValueError("Mixed Mini resident work needs its original frozen engine owner")
    owner = root.get("brain_id")
    if (not is_mini_connected_id(owner) or (engine.parent.name != owner and
            not is_mini_connected_digest(expected_root_sha256))):
        raise ValueError("Mixed Mini resident work needs its original frozen engine owner")
    _check(cancelled)
    with _record(engine, "brain.json", policy) as (selected, stamp):
        if (selected != root or expected_root_sha256 is not None and stamp != expected_root_sha256
                or selected.get("brain_id") != owner or selected.get("format") != "omni-cortex-engine"
                or selected.get("release_format") != "stable-1.0"):
            raise ValueError("Mixed Mini resident work lost its exact selected solo Root")
        _quiet_source(engine, selected, policy)
        width, capacity, epoch, sensory = _coordinates(selected)
        items = selected.get("workspace_items")
        if type(items) is not list or len(items) > capacity:
            raise ValueError("Mixed Mini resident workspace metadata differs from its original capacity")
        with _selected_role(engine, selected, role, policy) as (generation, has_rows):
            relative = "state/" + role["path"]
            path = _owned_file(engine, relative)
            with _owned_fd(engine, relative, role["bytes"]) as fd, os.fdopen(os.dup(fd), "rb") as stream:
                prefix = stream.read(8)
                size = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
                if not 0 < size <= min(100_000_000, role["bytes"] - 8):
                    raise ValueError("Mixed Mini resident work needs the bounded original plasticity header")
                with policy.reserve_ram(3 * _WINDOW + 8 * size, "Mixed Mini solo resident tensor header"):
                    if _digest(stream, cancelled) != role["sha256"]:
                        raise ValueError("Mixed Mini resident plasticity checksum differs")
                    reader = BoundedTensorFile(path, chunk_bytes=_WINDOW)
                    if (reader._identity != reader._source_identity(os.fstat(fd)) or len(reader.specs) != role["tensorCount"]
                            or reader.metadata != {"format": _MSS + "-blob", "role": "plasticity", "brain_id": owner}):
                        raise ValueError("Mixed Mini resident work lost its original typed plasticity file")
                    spec = reader.specs.get(_NAME)
                    if not items and spec is None and not has_rows:
                        if sensory:
                            raise ValueError("Mixed Mini resident sensory diagnostic has no selected native F32 rows")
                        yield None
                    else:
                        if not items or not has_rows or spec is None or spec.dtype is not torch.float32 or spec.shape != (len(items), width):
                            raise ValueError("Mixed Mini resident work needs exact positional metadata and native F32 rows")
                        clock = selected.get("activity_clock")
                        if clock is None:
                            raise ValueError("Mixed Mini resident work is missing its original activity clock")
                        ActivityClock.from_state(clock, clock=lambda: 0.0)
                        with policy.reserve_ram(_WINDOW + spec.byte_count + 12 * width + 8192 * len(items),
                                                "Mixed Mini selected local resident working rows"):
                            metadata, vectors = _stock_items(items), []
                            stream.seek(spec.offset)
                            for _ in items:
                                _check(cancelled)
                                data = bytearray(width * 4)
                                if stream.readinto(data) != len(data):
                                    raise ValueError("Mixed Mini resident native F32 row is truncated")
                                vector = torch.frombuffer(data, dtype=torch.float32)
                                if not bool(torch.isfinite(vector).all()):
                                    raise ValueError("Mixed Mini resident row has nonfinite native F32 activity")
                                vectors.append(vector)
                            reader._require_source(stream)
                            yield MiniSoloResidentWorking(vectors, metadata, dict(clock), (owner, generation, width), capacity, epoch, sensory)
                    reader._require_source(stream)
        _check(cancelled)
        _quiet_source(engine, selected, policy)
