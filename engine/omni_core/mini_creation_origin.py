"""Mini creation DATA backed by a separately owned, immutable native journal.

Checkpoint integrity and startup readiness are deliberately separate: a saved
host is not evidence that the real engine curriculum or its holdouts passed.
No legacy ternary/core materialization is used here.
"""
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing
import uuid
import weakref

import torch


_KEY = object()
_READINESS = weakref.WeakKeyDictionary()
INITIALIZATION = "mini-littlebit-dual-svid-f16-v1"


def _actual(brain):
    from .brain import AdaptiveBrain
    from .mini_native_host import MiniNativeHost
    from .basic_brain_factory import BASIC_ROOT_NAMES
    host = getattr(brain, "_mini_native_host", None)
    if (type(brain) is not AdaptiveBrain or type(host) is not MiniNativeHost
            or host.memory is not brain.memory or host.memory.pager is not brain.core_pager
            or host.memory.policy is not brain.resource_policy
            or any(getattr(brain, name) is not getattr(host.forest, name) for name in BASIC_ROOT_NAMES)):
        raise TypeError("Mini origin needs its actual original application/native host")
    host.owners()
    return host


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _owned_file(root, relative):
    path = Path(root)
    if path.is_symlink():
        raise ValueError("Mini origin directory cannot be linked")
    parts = Path(relative).parts
    if not parts or Path(relative).is_absolute() or any(part in ("..", ".") for part in parts):
        raise ValueError("Mini origin file path escapes its owned journal")
    for part in parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Mini origin cannot borrow a linked journal file")
    if not path.is_file():
        raise ValueError("Mini origin is missing its selected journal file")
    return path


def _host_checksum(brain, path, config):
    """Scan exact persisted owner/control streams without a second host."""
    from .mini_adaptive_application import mini_born_plan
    from .mini_decoder_checkpoint import _checkpoint_reader, _ModuleCheckpointSource, _CHECKPOINT_KEY
    from .mini_forest_checkpoint import _forest_tile_keys
    from .mini_native_host_checkpoint import require_mini_host_factor_extents
    from .mini_paged_owner import _bytes_view

    plan = mini_born_plan(config)
    digest = hashlib.sha256(b"omni-mini-application-learned-factors-1\0")
    with _checkpoint_reader(plan, brain.core_pager, path, sparse=True) as reader:
        source = _ModuleCheckpointSource(_CHECKPOINT_KEY, plan, brain.core_pager, reader,
                                         format_name="omni-mini-native-host-1")
        cohorts = require_mini_host_factor_extents(reader, plan, config.native_architecture["runtimeProfile"])
        _forest_tile_keys(plan, frozenset(name for name in source.owners if not name.startswith("memory.")),
                          expert_cohorts=cohorts)
        covered = set()
        if "memory_topology" not in source.controls:
            raise ValueError("Mini origin lost its exact memory topology")
        for name, (_revision, digests) in sorted(source.owners.items()):
            base = name if name.startswith("memory.") else "forest." + name
            if base.endswith(".bias_values.owner"):
                base = base[:-len(".bias_values.owner")] + ".bias_owner"
            prefixes = [prefix for prefix in (base + ".", base + ".owner.")
                        if any(prefix + key in reader.specs for key in ("_mini_packed_weights", "_mini_fp16_values"))]
            if len(prefixes) != 1:
                raise ValueError("Mini origin has another native owner stream census")
            prefix = prefixes[0]
            first = "_mini_packed_weights" if prefix + "_mini_packed_weights" in reader.specs else "_mini_fp16_values"
            keys = [first, "_mini_fp32_masters"]
            if prefix + "_mini_packed_bias" in reader.specs:
                keys.append("_mini_packed_bias")
            if len(keys) != len(digests):
                raise ValueError("Mini origin owner stream coverage changed")
            for key, expected in zip(keys, digests, strict=True):
                stream_name = prefix + key
                observed = hashlib.sha256()
                for chunk in reader.chunks(stream_name):
                    # Hash the original contiguous byte windows, never a dense matrix.
                    observed.update(_bytes_view(chunk.reshape(-1).view(torch.uint8)))
                if observed.hexdigest() != expected or stream_name in covered:
                    raise ValueError("Mini origin learned stream checksum mismatch")
                covered.add(stream_name)
            digest.update(json.dumps([name, digests], separators=(",", ":")).encode("utf-8"))
        for name, expected in source.controls.items():
            observed = hashlib.sha256()
            for chunk in reader.chunks(name):
                observed.update(_bytes_view(chunk.reshape(-1).view(torch.uint8)))
            if observed.hexdigest() != expected or name in covered:
                raise ValueError("Mini origin control checksum mismatch")
            covered.add(name)
        if covered != set(reader.specs) or not source.owners:
            raise ValueError("Mini origin lost exact native checkpoint coverage")
    return digest.hexdigest()


def _origin_catalog_files(brain, origin, metadata):
    # The origin proof already checked the selected native MSS. Verify the
    # pointer against that metadata and follow only its own immutable shards.
    from .whole_brain_catalog import (InspectionScratch, _iter_pointer_files,
                                      iter_catalog_lineage_files, validate_catalog_pointer)

    pointer = metadata.get("whole_brain_catalog")
    with InspectionScratch(brain.resource_policy.reserve_ram) as scratch:
        if pointer is not None:
            yield from _iter_pointer_files(origin, validate_catalog_pointer(pointer, metadata), admit=scratch.admit)
        yield from iter_catalog_lineage_files(origin, metadata, admit=scratch.admit)


def mini_origin_checkpoint_proof(brain, origin):
    """Authenticate one saved Mini journal; this does NOT issue readiness."""
    _actual(brain)
    from .config import OmniConfig
    from .mini_application_checkpoint import _FORMAT, require_mini_generation_context
    from .mini_native_architecture import validate_mini_native_architecture
    from .offload import MutableStateStore, DurableReplayBuffer
    from .persistence import read_json

    origin = Path(origin)
    root = _owned_file(origin, "brain.json")
    root_sha = _sha(root)
    metadata = read_json(root)
    raw, pointer, receipt = (metadata[key] for key in ("config", "mutable_state", "mini_application_checkpoint"))
    config = OmniConfig(**raw)
    descriptor = validate_mini_native_architecture(config.native_architecture)
    if (metadata["brain_id"] != brain.brain_id or config.seed != brain.config.seed
            or descriptor != brain.config.native_architecture or config.origin_kind != "ground-up"
            or metadata.get("connected_regions") is not None
            or type(receipt) is not dict or set(receipt) != {"format", "coreSha256", "generationSha256", "nativeArchitectureSha256"}
            or receipt["format"] != _FORMAT):
        raise ValueError("Mini origin has another born application identity/geometry")
    _owned_file(origin, "state/" + pointer["generationManifest"])
    store = MutableStateStore(origin / "state", brain.brain_id, None)
    # Refuse linked blobs before the existing authoritative generation verifier.
    generation_raw = read_json(origin / "state" / pointer["generationManifest"])
    for spec in generation_raw["roles"].values():
        _owned_file(origin, "state/" + spec["path"])
    generation = store._generation(pointer)
    core = generation["roles"]["core"]
    native = generation["metadata"]
    require_mini_generation_context(config, descriptor, native, metadata)
    if (generation["brainId"] != brain.brain_id or native.get("miniApplicationFormat") != _FORMAT
            or native.get("nativeArchitectureSha256") != descriptor["sha256"]
            or native.get("trainingSteps") != metadata["counters"]["training_steps"]
            or receipt["nativeArchitectureSha256"] != descriptor["sha256"]
            or receipt["generationSha256"] != pointer["activeGeneration"]
            or receipt["coreSha256"] != core["sha256"]
            or metadata["files"]["core"] != "state/" + core["path"]
            or metadata["files"]["substrate"] != "state/" + core["path"]
            or metadata["files"]["plasticity"] != "state/" + generation["roles"]["plasticity"]["path"]):
        raise ValueError("Mini origin does not select its original native generation")
    core_path = origin / "state" / core["path"]
    checksum = _host_checksum(brain, core_path, config)
    if checksum != native.get("parameterChecksum") or _sha(core_path) != core["sha256"]:
        raise ValueError("Mini origin learned parameter checksum mismatch")
    replay = _owned_file(origin, "state/replay.sqlite3")
    DurableReplayBuffer(replay, brain.resource_policy, read_only=True).verify_checkpoint(generation["replay"])
    for _ in _origin_catalog_files(brain, origin, metadata):
        pass
    if _sha(root) != root_sha:
        raise ValueError("Mini origin root changed during checkpoint verification")
    return {"format": "omni-mini-native-origin", "version": 1, "parameterChecksum": checksum,
            "stateGeneration": pointer["activeGeneration"], "coreSha256": core["sha256"],
            "nativeArchitectureSha256": descriptor["sha256"], "rootSha256": root_sha}


def copy_mini_application_origin(brain, destination):
    """Copy a current true host checkpoint independently of live-store GC."""
    _actual(brain)
    from .mini_application_checkpoint import mini_application_checksum
    from .offload import copy_mutable_state_snapshot
    from .persistence import read_json

    source, destination = brain.engine_path, Path(destination)
    facts = mini_origin_checkpoint_proof(brain, source)
    if facts["parameterChecksum"] != mini_application_checksum(brain):
        raise ValueError("Mini current learned state differs from its selected checkpoint")
    metadata = read_json(source / "brain.json")
    generation = brain.state_store._generation(metadata["mutable_state"])
    needed = sum(spec["bytes"] for spec in generation["roles"].values())
    needed += (source / "state/replay.sqlite3").stat().st_size + (source / "brain.json").stat().st_size
    conversation = source / "conversation.sqlite3"
    if conversation.exists():
        needed += _owned_file(source, "conversation.sqlite3").stat().st_size
    brain.resource_policy.require_disk(needed + 65536, "verified Mini immutable native origin")
    destination.mkdir(parents=False, exist_ok=False)
    try:
        shutil.copy2(source / "brain.json", destination / "brain.json")
        copy_mutable_state_snapshot(source, destination, metadata=metadata)
        for relative, size, sha in _origin_catalog_files(brain, source, metadata):
            brain.resource_policy.require_disk(size + 65536, "verified Mini immutable origin catalog closure")
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_owned_file(source, relative), target)
            if target.stat().st_size != size or _sha(target) != sha:
                raise ValueError("Mini immutable origin catalog changed during copy")
        if conversation.exists():
            _owned_file(source, "conversation.sqlite3")
            with closing(sqlite3.connect(conversation.resolve().as_uri() + "?mode=ro", uri=True)) as reader, \
                    closing(sqlite3.connect(destination / "conversation.sqlite3")) as writer:
                reader.backup(writer, pages=128)
        copied = mini_origin_checkpoint_proof(brain, destination)
        if copied != facts or _sha(source / "brain.json") != facts["rootSha256"]:
            raise ValueError("Mini current checkpoint changed across origin copy")
        return copied
    except BaseException:
        shutil.rmtree(destination)
        raise


def mini_origin_proof(brain, origin):
    """Bind saved native bytes to the actual sealed startup curriculum DATA."""
    from .ground_up import (validate_ground_up_v3_training_manifest, validate_ground_up_v3_training_receipt,
                            resolve_ground_up_curriculum_manifest)
    from .persistence import read_json

    facts = mini_origin_checkpoint_proof(brain, origin)
    metadata = read_json(Path(origin) / "brain.json")
    if _sha(Path(origin) / "brain.json") != facts["rootSha256"]:
        raise ValueError("Mini origin root changed across startup receipt verification")
    manifest = validate_ground_up_v3_training_manifest(metadata.get("ground_up_training_manifest"))
    receipt = validate_ground_up_v3_training_receipt(manifest.get("trainingReceipt"))
    curriculum = resolve_ground_up_curriculum_manifest(manifest)
    initial, architecture = manifest.get("randomInitialization"), manifest.get("architectureScale")
    config = metadata["config"]
    shape = {"hardwareTier": config["hardware_tier"], "dimensions": config["d_model"],
             "layers": config["n_layers"], "feedForward": config["d_ff"],
             "vsaDimensions": config["vsa_dim"], "routerNeurons": config["router_neurons"],
             "growthCardinalityLimit": None, "growthBoundary": "live-resource-watermark",
             "diskStateOffload": bool(config["disk_state_offload"])}
    if (type(initial) is not dict or initial.get("algorithm") != INITIALIZATION
            or config["max_seq_len"] != config["native_architecture"]["shape"]["maxSequenceLength"]
            or initial.get("seed") != config["seed"]
            or initial.get("exactParameterCount") != config["native_architecture"]["sizing"]["logicalWeightCount"]
            or initial.get("parameterChecksum") != receipt.get("parameterChecksumBefore")
            or type(architecture) is not dict or architecture.get("nativeArchitectureSha256") != facts["nativeArchitectureSha256"]
            or any(architecture.get(key) != value for key, value in shape.items())
            or architecture.get("denseParameterCount") != initial.get("exactParameterCount")
            or receipt.get("parameterChecksumAfter") != facts["parameterChecksum"]
            or curriculum is None or not brain._public_capability_origin_receipt_valid(manifest.get("publicCapabilityReadiness"), curriculum)):
        raise ValueError("Mini origin has no matching actual native startup curriculum receipt")
    return {**facts, "trainingManifestSha256": manifest["contentSha256"],
            "trainingReceiptSha256": receipt["contentSha256"]}


def mini_origin_complete(brain, origin):
    try:
        return mini_origin_proof(brain, origin) is not None
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return False


def materialize_mini_ground_up_origin(brain):
    _actual(brain)
    origin = brain.engine_path / "origin"
    if mini_origin_complete(brain, origin):
        return origin
    if brain.messages or int(brain.counters.get("inference_count", 0)):
        raise RuntimeError("an incomplete verified Mini origin cannot be rebuilt after inference")
    brain._validate_ground_up_training_manifest()
    temporary = brain.engine_path / (".mini-origin-" + uuid.uuid4().hex + ".next")
    previous = brain.engine_path / (".mini-origin-" + uuid.uuid4().hex + ".previous")
    moved = published = False
    try:
        copy_mini_application_origin(brain, temporary)
        mini_origin_proof(brain, temporary)
        if origin.exists():
            if origin.is_symlink() or not origin.is_dir():
                raise ValueError("Mini origin replacement is not an owned directory")
            os.replace(origin, previous)
            moved = True
        os.replace(temporary, origin)
        published = True
        # Validate before retiring the old recovery directory.
        mini_origin_proof(brain, origin)
    except BaseException:
        if published and origin.exists():
            shutil.rmtree(origin)
        if moved:
            os.replace(previous, origin)
            moved = False
        raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
        if moved:
            shutil.rmtree(previous)
    return origin


class _MiniCreationData(Mapping):
    __hash__ = object.__hash__
    __eq__ = object.__eq__

    def __init__(self, key, brain, facts):
        if key is not _KEY:
            raise TypeError("Mini readiness DATA has no caller-issued receipt")
        self.data = {"manifest": facts, "summary": {"format": "omni-mini-native-mss",
            "encoding": "littlebit-dual-svid-f16", "parameterChecksum": facts["parameterChecksum"],
            "stateGeneration": facts["stateGeneration"], "derivedTwoBitWeights": False}}
        _READINESS[self] = weakref.ref(brain), dict(facts)

    def __getitem__(self, name): return self.data[name]
    def __iter__(self): return iter(self.data)
    def __len__(self): return len(self.data)


def mini_creation_data(brain, origin):
    return _MiniCreationData(_KEY, brain, mini_origin_proof(brain, origin))


def mini_creation_readiness(brain, value, origin):
    issued = _READINESS.get(value) if type(value) is _MiniCreationData else None
    facts = mini_origin_proof(brain, origin)
    if issued is None or issued[0]() is not brain or issued[1] != facts or value.data.get("manifest") != facts:
        raise TypeError("Mini native readiness requires its actual verified creation DATA")
    manifest = brain._validate_ground_up_training_manifest()
    if manifest["contentSha256"] != facts["trainingManifestSha256"] or brain.parameter_checksum() != facts["parameterChecksum"]:
        raise ValueError("Mini current creation state differs from its verified startup origin")
    return {"nativeCoreInitialized": True, "capabilityCurriculum": True, "toolTrainingRecorded": True,
            "modalitiesInitialized": True, "exactMiniForward": True, "packedProvenance": True,
            "immutableRecoveryOrigin": True}


def finalize_mini_ground_up_creation(brain, progress=None):
    brain._validate_ground_up_training_manifest()
    if progress is not None:
        progress("packing", .90, "Verifying exact native Mini factor checkpoint", brain._build_progress_metrics())
    origin = materialize_mini_ground_up_origin(brain)
    value = mini_creation_data(brain, origin)
    readiness = mini_creation_readiness(brain, value, origin)
    if progress is not None:
        metrics = {**brain._build_progress_metrics(), "readinessChecks": readiness}
        progress("readiness", .98, "Verifying native Mini checkpoint integrity before chat", metrics)
        progress("complete", 1., "OmniCortex core initialized; language fluency is not yet verified", metrics)
    return value, readiness


def verify_mini_ground_up_action_origin(brain):
    return brain.config.origin_kind == "ground-up" and mini_origin_complete(brain, brain.engine_path / "origin")


__all__ = ["INITIALIZATION", "mini_origin_checkpoint_proof", "copy_mini_application_origin",
    "mini_origin_proof", "mini_origin_complete", "materialize_mini_ground_up_origin", "mini_creation_data",
    "mini_creation_readiness", "finalize_mini_ground_up_creation", "verify_mini_ground_up_action_origin"]
