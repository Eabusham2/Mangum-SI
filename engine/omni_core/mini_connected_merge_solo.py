"""Admit a quiet format-8 leaf as its original frozen bytes, never a synthetic Root."""
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import struct

from .bounded_tensor_io import BoundedTensorFile
from .conversation_ledger import NeuralConversationLedger
from .mini_connected_application import _regional_file
from .mini_connected_application_rebind import _held_image, _role, _stream
from .mini_connected_pair_rebind import _copy_member
from .mini_connected_sources import _check, _origin_sha, _record, _retained_region, _tree_seal
from .mini_creation_origin import _owned_file
from .mini_snapshot_transport import _selection
from .offload import ResourcePolicy
from .recent_token_activity import RecentTokenActivity, token_hash
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import require_snapshot_source_fence


_PATHS = {"conversation": "conversation.sqlite3", "replay": "state/replay.sqlite3", "working": "state/working-memory.sqlite3"}
_SIDECARS = ("-wal", "-shm", "-journal")
_UNJOINABLE_TENSORS = ("state.working_memory", "memory_lifecycle.afterimage_vectors", "memory_lifecycle.scratch_vectors")
_EMPTY = sha256().hexdigest()
_SAFE = (1 << 53) - 1
_WINDOW = 65536


def _count(value):
    return type(value) is int and 0 <= value <= _SAFE


def _timestamp(stamp):
    try:
        return type(stamp) is str and 0 < len(stamp) <= 64 and datetime.fromisoformat(stamp.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def _require_empty_controller(engine, root):
    owner = engine.parent.name
    if (type(root) is not dict or root.get("brain_id") != owner or root.get("format") != "omni-cortex-engine"
            or root.get("release_format") != "stable-1.0"):
        raise ValueError("Mixed Mini Merge needs the exact original format-8 Root owner")
    execution = root.get("native_execution")
    if (execution is not None and (type(execution) is not dict or execution.get("status") not in ("completed", "cancelled"))
            or os.path.lexists(engine / ".execution" / "active.json") or root.get("connectedExecution") is not None
            or root.get("idle_speech") is not None or root.get("ultra_idle_speech") is not None):
        raise ValueError("Mixed Mini Merge cannot transfer a solo execution or pending output frontier")
    if root.get("app_observation_frontier") is not None:
        raise ValueError("Mixed Mini Merge cannot transfer a solo App observation frontier")
    if root.get("pending_chat_slow_learning") != [] or root.get("ingestion_checkpoints") != {}:
        raise ValueError("Mixed Mini Merge cannot transfer pending solo replay or dataset work")
    accepted, completed = root.get("accepted_chat_inputs"), root.get("completed_chat_turns")
    if (type(accepted) is not list or type(completed) is not list or any(type(item) is not dict for item in (*accepted, *completed))
            or any(not any(all(receipt.get(key) == item.get(key) and type(item.get(key)) is str and item[key]
                           for key in ("turnId", "inputSha256", "humanMessageId")) for receipt in completed) for item in accepted)):
        raise ValueError("Mixed Mini Merge cannot transfer an unfinished accepted solo turn")
    context, recent = root.get("current_context"), root.get("recent_token_context")
    prompt = {"tokenCount", "tokenHash", "sensorySlots", "updatedAt"}
    if (recent != [] or root.get("recent_token_activity") != RecentTokenActivity().metadata([]) or type(context) is not dict
            or not prompt <= set(context) <= prompt | {"recentTokenCount", "recentTokenHash", "freshAttentionEpoch"}
            or not _timestamp(context.get("updatedAt"))
            or any(type(value) is not int or value != 0 for value in (context.get("tokenCount"), context.get("sensorySlots"), context.get("recentTokenCount", 0)))
            or context.get("tokenHash") != "" or context.get("recentTokenHash", token_hash([])) != token_hash([])):
        raise ValueError("Mixed Mini Merge needs no active solo prompt, live dialogue or sensory slots")
    lifecycle = root.get("memory_lifecycle")
    if (root.get("workspace_items") != [] or type(lifecycle) is not dict
            or any(lifecycle.get(key) != [] for key in ("afterimageItems", "scratchItems", "activeFocus"))):
        raise ValueError("Mixed Mini Merge cannot transfer solo working activity or afterimages")
    counters = root.get("counters")
    if (type(counters) is not dict or not all(_count(counters.get(key)) for key in ("training_steps", "inference_count"))
            or not _timestamp(root.get("updated_at"))):
        raise ValueError("Mixed Mini Merge needs its exact solo controller counts and audit date")


def _empty_pages(value):
    return (type(value) is dict and all(type(value.get(key)) is int and value[key] == 0 for key in ("count", "highWaterId"))
            and value.get("contentSha256") == _EMPTY)


def read_quiet_solo_application(engine, root, replay, *, policy, cancelled=None):
    """The quiet gate checks actual SQLite roles even if Root claims zero."""
    engine = Path(engine)
    _require_empty_controller(engine, root)
    if (type(replay) is not dict or replay.get("format") != "omni-replay-sqlite" or type(replay.get("formatVersion")) is not int
            or replay["formatVersion"] != 1 or not _empty_pages(replay)):
        raise ValueError("Mixed Mini Merge cannot transfer selected solo latent replay")
    working = root.get("paged_working_memory")
    if (not _empty_pages(working) or working.get("format") != "omni-working-memory-pages"
            or type(working.get("formatVersion")) is not int or working["formatVersion"] != 1 or working.get("temporary") is not True):
        raise ValueError("Mixed Mini Merge cannot transfer selected solo working pages")
    owner, receipts = root["brain_id"], {}
    for role, relative in _PATHS.items():
        _check(cancelled)
        path = _owned_file(engine, relative)
        if any(os.path.lexists(str(path) + suffix) for suffix in _SIDECARS):
            raise ValueError("Mixed Mini Merge requires standalone sealed solo SQLite roles")
        receipt = _regional_file(engine, relative, policy, cancelled)
        with _held_image(engine, receipt) as image:
            _stream(image, policy, cancelled)
            _role(image, role, owner, policy, cancelled)
            with policy.reserve_ram(2 * 1024 * 1024, "Mixed Mini standalone solo SQLite reader"), \
                    closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
                if role == "conversation":
                    ledger = NeuralConversationLedger.__new__(NeuralConversationLedger)
                    ledger.path, ledger.brain_id, ledger.connection = path, owner, db
                    if ledger.summary() != root.get("conversation"):
                        raise ValueError("Mixed Mini Merge solo conversation differs from its exact committed head")
                    if (db.execute("SELECT 1 FROM sqlite_schema WHERE substr(lower(name),1,15)='mini_connected_' LIMIT 1").fetchone() or any(
                            db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() for table in (
                                "unlearning_redactions", "unlearning_learning_exclusions", "unlearning_selections"))):
                        raise ValueError("Mixed Mini Merge cannot reinterpret solo application extensions or source exclusions")
                elif db.execute(f"SELECT 1 FROM {'replay' if role == 'replay' else 'working_pages'} LIMIT 1").fetchone():
                    raise ValueError(f"Mixed Mini Merge cannot transfer unrepresented solo {role} rows")
        receipts[role] = receipt
    return receipts


def _require_quiet_plasticity(source, role, policy):
    relative = "state/" + role["path"]
    path = _owned_file(source, relative)
    with _owned_fd(source, relative, role["bytes"]) as stream:
        raw = os.read(stream, 8)
        size = struct.unpack("<Q", raw)[0] if len(raw) == 8 else 0
        if not 0 < size <= min(100_000_000, role["bytes"] - 8):
            raise ValueError("Mixed Mini Merge cannot read the solo owner's typed activity header")
        with policy.reserve_ram(_WINDOW + 8 * size, "Mixed Mini selected solo activity header"):
            reader = BoundedTensorFile(path)
            if (reader._identity != BoundedTensorFile._source_identity(os.fstat(stream)) or len(reader.specs) != role["tensorCount"]
                    or any(name in reader.specs and reader.specs[name].byte_count for name in _UNJOINABLE_TENSORS)):
                raise ValueError("Mixed Mini Merge cannot drop unrepresented solo workspace or afterimage tensors")


def verify_frozen_solo_mini_application(source, metadata, *, policy, cancelled=None):
    source = Path(source)
    _, generation = _selection(source, metadata)
    require_snapshot_source_fence(metadata["brain_id"], metadata, source, policy=policy)
    images = read_quiet_solo_application(source, metadata, generation["replay"], policy=policy, cancelled=cancelled)
    _require_quiet_plasticity(source, generation["roles"]["plasticity"], policy)
    return generation, images


def copy_frozen_mini_solo_state(source, target, metadata, *, policy, cancelled=None):
    """Only exact selected MSS files and already-sealed images; no SQLite backup or new checkpoint."""
    if type(policy) is not ResourcePolicy:
        raise ValueError("Mixed Mini Merge exact source copy needs its private resource policy")
    source, target = Path(source), Path(target)
    generation, images = verify_frozen_solo_mini_application(source, metadata, policy=policy, cancelled=cancelled)
    pointer = metadata["mutable_state"]
    with _record(source, "state/manifest.json", policy) as (current, digest):
        if current != pointer:
            raise ValueError("Mixed Mini Merge original state manifest differs from its selected solo Root")
        receipt = {"path": "state/manifest.json", "bytes": _owned_file(source, "state/manifest.json").stat().st_size, "sha256": digest}
        _copy_member(source, target, receipt, policy, cancelled)
    relative = "state/" + pointer["generationManifest"]
    receipt = {"path": relative, "bytes": _owned_file(source, relative).stat().st_size, "sha256": pointer["generationManifestSha256"]}
    _copy_member(source, target, receipt, policy, cancelled)
    seen = set()
    for original in generation["roles"].values():
        relative = "state/" + original["path"]
        if relative not in seen:
            _copy_member(source, target, {**original, "path": relative}, policy, cancelled)
            seen.add(relative)
    for image in images.values():
        _copy_member(source, target, image, policy, cancelled)
    if read_quiet_solo_application(target, metadata, generation["replay"], policy=policy, cancelled=cancelled) != images:
        raise ValueError("Mixed Mini Merge changed its exact frozen solo application images")


def stage_frozen_solo_mini_leaf(source, target, owner, expected_sha256, *, policy, cancelled=None):
    from .mini_connected_identity_rebind import _directory
    from .mini_connected_merge_sources import MiniConnectedSoloLift
    from .persistence import snapshot_files

    source, target = Path(source), Path(target)
    if (source.parent.name != owner or source.name != "engine" or target.name != "engine" or target.parent.name != owner
            or target.is_relative_to(source.parent) or source.is_relative_to(target.parent)):
        raise ValueError("Mixed Mini Merge requires its disjoint frozen solo leaf and private copy")
    _directory(source)
    with _record(source, "brain.json", policy) as (root, digest):
        if digest != expected_sha256 or root.get("brain_id") != owner:
            raise ValueError("Mixed Mini Merge lost the original frozen solo Root")
        config = root.get("config")
        native = config.get("native_architecture") if type(config) is dict else None
        if type(native) is not dict or native.get("formatVersion") != 8:
            raise ValueError("Mixed Mini Merge needs the original standalone format-8 leaf")
        snapshot_files(source, target, resource_policy=policy, _frozen_solo_mini=True, cancelled=cancelled)
        origin = _origin_sha(source, owner, native["sha256"], policy)
        if origin is not None:
            _tree_seal(source / "origin", policy, cancelled, destination=target / "origin")
        saved = _retained_region(target, 0, owner, expected_sha256, policy, cancelled)
        if saved["originRootSha256"] != origin:
            raise ValueError("Mixed Mini Merge changed its solo immutable origin")
        _, images = verify_frozen_solo_mini_application(target, root, policy=policy, cancelled=cancelled)
        return MiniConnectedSoloLift(saved, images)
