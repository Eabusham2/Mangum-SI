"""Read the current, exact standalone Mini lifecycle without mounting a model."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
from types import SimpleNamespace

import torch

from .activity_clock import ActivityClock
from .bounded_tensor_io import BoundedTensorFile
from .config import OmniConfig
from .conversation_ledger import NeuralConversationLedger
from .memory_lifecycle import OrganicMemoryLifecycle
from .mini_adaptive_application import mini_born_plan
from .mini_connected_application import _regional_file
from .mini_connected_controller_state import _validate_state
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id
from .mini_connected_link_checkpoint import _digest
from .mini_connected_merge_dialogue import _controller_image, _has_exclusion
from .mini_connected_solo_resident import _coordinates, _quiet_source, _selected_role
from .mini_connected_sources import _check, _record, _unique_json
from .mini_creation_origin import _owned_file
from .mini_native_host_checkpoint import _FORMAT as _HOST_FORMAT, _TOPOLOGY
from .mini_substrate_checkpoint import _FORMAT as _MEMORY_FORMAT
from .offload import ResourcePolicy
from .side_chat import rebind_mini_retained_side_spans
from .tokenizer import ByteTokenizer
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import require_snapshot_source_fence


_WINDOW = 65536
_ASSEMBLY = re.compile(r"[a-f0-9]{24}\Z")
_AFTERIMAGE = ("memory_lifecycle.afterimage_vectors", "memory_lifecycle.scratch_vectors")


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _stamp(value):
    if type(value) is str and 0 < len(value) <= 64:
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if stamp.tzinfo is not None:
                return stamp
        except ValueError:
            pass
    raise ValueError("Connected Mini lifecycle needs its exact original audit timestamp")


def _clock_and_ring(root, config, epoch, lifecycle, cancelled):
    live = lifecycle["afterimageItems"] or lifecycle["activeFocus"]
    moment = _stamp(root.get("updated_at"))
    if live:
        source_clock = root.get("activity_clock")
        if source_clock is None:
            raise ValueError("Connected Mini lifecycle has no exact selected source activity clock")
        ActivityClock.from_state(source_clock, clock=lambda: 0.0)
    last = lifecycle["lastSettledAt"]
    if live or last:
        settled = _stamp(last)
        attention = root.get("fresh_attention_boundary")
        if settled > moment or live and attention is not None and settled < _stamp(attention.get("createdAt")):
            raise ValueError("Connected Mini lifecycle timestamp lies outside its exact selected attention interval")
    tokens, raw = root.get("recent_token_context"), root.get("recent_token_activity")
    counters = root.get("counters")
    stock = SimpleNamespace(config=config, tokenizer=ByteTokenizer, _attention_epoch=lambda: epoch)
    activity = _validate_state(stock, tokens, raw, root.get("current_context"),
        counters.get("inference_count") if type(counters) is dict else None)
    selected_ids = {item["id"] for item in lifecycle["afterimageItems"]}
    offset = 0
    for span in activity.spans:
        _check(cancelled)
        if "lifecycleScope" in span:
            raise ValueError("Connected Mini standalone lifecycle source cannot borrow a different scope")
        identifier, end = span["afterimageId"], offset + span["tokenCount"]
        if identifier:
            if identifier.startswith("side:"):
                rebind_mini_retained_side_spans(ByteTokenizer, tokens[offset:end], (span,), config.max_seq_len,
                    allow_connected_ids=False)
            elif identifier not in selected_ids or span.get("retainUntilCapacity") is True:
                raise ValueError("Connected Mini source dialogue refers to an unproved or retired lifecycle afterimage")
        offset = end


@contextmanager
def _typed_blob(engine, role, policy, cancelled):
    checksum = role.get("sha256") if type(role) is dict else None
    if (not is_mini_connected_digest(checksum) or set(role) != {"path", "sha256", "bytes", "tensorCount"}
            or role["path"] != f"blobs/{checksum}.safetensors" or type(role["bytes"]) is not int or role["bytes"] < 9
            or type(role["tensorCount"]) is not int or role["tensorCount"] < 1):
        raise ValueError("Connected Mini lifecycle lost its exact typed blob receipt")
    relative = "state/" + role["path"]
    path = _owned_file(engine, relative)
    with _owned_fd(engine, relative, role["bytes"]) as fd, os.fdopen(os.dup(fd), "rb") as stream:
        prefix = stream.read(8)
        size = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 0 < size <= min(100_000_000, role["bytes"] - 8):
            raise ValueError("Connected Mini lifecycle has an invalid bounded tensor header")
        with policy.reserve_ram(3 * _WINDOW + 8 * size, "Connected Mini original lifecycle tensor header"):
            if _digest(stream, cancelled) != checksum:
                raise ValueError("Connected Mini lifecycle selected blob checksum differs")
            reader = BoundedTensorFile(path, chunk_bytes=_WINDOW)
            if reader._identity != reader._source_identity(os.fstat(fd)) or len(reader.specs) != role["tensorCount"]:
                raise ValueError("Connected Mini lifecycle lost its original typed blob")
            yield reader
            reader._require_source(stream)


def _require_assemblies(engine, role, config, expected, policy, cancelled):
    if not expected:
        return
    with _typed_blob(engine, role, policy, cancelled) as reader:
        meta = reader.metadata
        spec = reader.specs.get(_TOPOLOGY)
        if (set(meta) != {"format", "plan", "owners", "controls"} or meta["format"] != _HOST_FORMAT
                or meta["plan"] != mini_born_plan(config).record_sha256 or spec is None or spec.dtype is not torch.uint8
                or spec.shape != (spec.byte_count,) or spec.byte_count < 1):
            raise ValueError("Connected Mini lifecycle has no exact native assembly topology")
        controls = json.loads(meta["controls"], object_pairs_hook=_unique_json)
        if type(controls) is not dict or not is_mini_connected_digest(controls.get(_TOPOLOGY)):
            raise ValueError("Connected Mini lifecycle lost its native assembly topology receipt")
        with policy.reserve_ram(_WINDOW + 16 * spec.byte_count, "Connected Mini selected lifecycle assembly references"):
            payload = reader.tensor(_TOPOLOGY).numpy().tobytes()
            if sha256(payload).hexdigest() != controls[_TOPOLOGY]:
                raise ValueError("Connected Mini lifecycle assembly topology checksum differs")
            topology = json.loads(payload, object_pairs_hook=_unique_json)
            if (type(topology) is not dict or topology.get("format") != _MEMORY_FORMAT or topology.get("dimensions") != config.vsa_dim
                    or any(type(topology.get(key)) is not list for key in ("assemblies", "neurons", "assemblyAliases"))):
                raise ValueError("Connected Mini lifecycle lost its exact native assembly geometry")
            assemblies, neurons = set(), set()
            for record in topology["assemblies"]:
                _check(cancelled)
                identifier = record.get("id") if type(record) is dict else None
                if (type(identifier) is not str or not _ASSEMBLY.fullmatch(identifier) or identifier in assemblies
                        or record.get("assembly_neuron_id") != identifier):
                    raise ValueError("Connected Mini lifecycle lost exact native assembly references")
                assemblies.add(identifier)
            for record in topology["neurons"]:
                _check(cancelled)
                if type(record) is not dict:
                    raise ValueError("Connected Mini lifecycle lost its selected assembly neurons")
                identifier = record.get("id")
                if isinstance(identifier, str) and identifier in expected:
                    if record.get("neuron_id") != identifier or record.get("region") != "assembly" or identifier in neurons:
                        raise ValueError("Connected Mini lifecycle source assembly neuron is ambiguous")
                    neurons.add(identifier)
            if (any(type(item) is not str for item in topology["assemblyAliases"]) or set(topology["assemblyAliases"]) != assemblies
                    or len(topology["assemblyAliases"]) != len(assemblies) or not expected <= assemblies or neurons != expected):
                raise ValueError("Connected Mini lifecycle points to a missing original assembly")


@contextmanager
def read_mini_connected_lifecycle_source(engine, source_id, root_sha256, width, *, policy, cancelled=None):
    """Yield the actual stock lifecycle from one held exact F8 selection.

    The caller can stage the private result, but this function grants no live
    region/mutation authority. Only currently selected trace IDs may be linked;
    neither conversation history nor a retained older generation repairs gaps.
    """
    from .mini_connected_lifecycle_store import validate_lifecycle_metadata

    engine = Path(engine)
    if (type(policy) is not ResourcePolicy or not is_mini_connected_id(source_id) or not is_mini_connected_digest(root_sha256)
            or type(width) is not int or width < 1 or engine.name != "engine" or engine.resolve(strict=True) != engine):
        raise ValueError("Connected Mini lifecycle needs its exact frozen source owner, Root and width")
    _check(cancelled)
    with _record(engine, "brain.json", policy) as (root, stamp):
        if (stamp != root_sha256 or root.get("brain_id") != source_id or root.get("format") != "omni-cortex-engine"
                or root.get("release_format") != "stable-1.0"):
            raise ValueError("Connected Mini lifecycle source changed its exact original format-8 Root")
        _quiet_source(engine, root, policy)
        require_snapshot_source_fence(source_id, root, engine, policy=policy)
        actual_width, _, epoch, _ = _coordinates(root)
        if actual_width != width:
            raise ValueError("Connected Mini lifecycle source changed its exact original regional width")
        config = OmniConfig(**root["config"])
        # Only plan data is evaluated; there is no native host allocator here.
        mini_born_plan(config)
        lifecycle = root.get("memory_lifecycle")
        validate_lifecycle_metadata(lifecycle, cancelled=cancelled)
        _clock_and_ring(root, config, epoch, lifecycle, cancelled)
        pointer = root.get("mutable_state")
        generation = pointer.get("activeGeneration") if type(pointer) is dict else None
        if not is_mini_connected_digest(generation):
            raise ValueError("Connected Mini lifecycle needs its exact selected MSS generation")
        with (_record(engine, "state/manifest.json", policy) as (active, _),
              _record(engine, f"state/generations/{generation}/manifest.json", policy) as (manifest, _)):
            roles = manifest.get("roles")
            if active != pointer or type(roles) is not dict or "plasticity" not in roles:
                raise ValueError("Connected Mini lifecycle lost its original frozen selected roles")
            role = roles["plasticity"]
            with _selected_role(engine, root, role, policy):
                if root["files"].get("core") != "state/" + roles["core"]["path"] or root["files"].get("substrate") != root["files"]["core"]:
                    raise ValueError("Connected Mini lifecycle lost its exact original native core selection")
                receipt = _regional_file(engine, "conversation.sqlite3", policy, cancelled)
                with _controller_image(engine, source_id, receipt, policy, cancelled) as db:
                    ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
                    ledger.brain_id, ledger.connection = source_id, db
                    if ledger.summary() != root.get("conversation") or _has_exclusion(db):
                        raise ValueError("Connected Mini lifecycle source conversation differs or has source exclusions")
                    expected = {item["assemblyId"] for kind in ("afterimageItems", "activeFocus") for item in lifecycle[kind]}
                    _require_assemblies(engine, roles["core"], config, expected, policy, cancelled)
                    with _typed_blob(engine, role, policy, cancelled) as reader:
                        if reader.metadata != {"format": "omni-mutable-state-blob", "role": "plasticity", "brain_id": source_id}:
                            raise ValueError("Connected Mini lifecycle cannot borrow a foreign plasticity owner")
                        rows = len(lifecycle["afterimageItems"])
                        names = [name for name in _AFTERIMAGE if name in reader.specs]
                        spec = reader.specs[names[0]] if len(names) == 1 else None
                        if (rows and (spec is None or spec.dtype is not torch.float32 or spec.shape != (rows, width))
                                or not rows and names):
                            raise ValueError("Connected Mini lifecycle needs exact positional metadata and native F32 vector rows")
                        with policy.reserve_ram(_WINDOW + rows * (8 * width + 4096), "Connected Mini selected lifecycle rows"):
                            _check(cancelled)
                            tensors = {} if not rows else {names[0]: reader.tensor(names[0])}
                            if rows and not bool(torch.isfinite(tensors[names[0]]).all()):
                                raise ValueError("Connected Mini lifecycle has nonfinite original F32 activity")
                            selected = OrganicMemoryLifecycle.from_state(deepcopy(lifecycle), tensors)
                            if _canonical(selected.metadata()) != _canonical(lifecycle):
                                raise ValueError("Connected Mini lifecycle would need normalization to restore its exact original metadata")
                            yield selected
                            _check(cancelled)
                            _quiet_source(engine, root, policy)
