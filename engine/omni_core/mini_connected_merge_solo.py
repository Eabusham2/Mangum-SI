"""Admit an idle format-8 leaf as its original frozen bytes, never a synthetic Root."""
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from .app_observation import validate_frontier_head
from .conversation_ledger import NeuralConversationLedger
from .mini_connected_application import _regional_file
from .mini_connected_application_rebind import _held_image, _role, _stream
from .mini_connected_controller_state import _validate_state
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_merge_afterimages import checked_solo_afterimage_metadata, require_frozen_solo_afterimage_bank
from .mini_connected_pair_rebind import _copy_member
from .mini_connected_sources import _check, _origin_sha, _record, _retained_region, _tree_seal
from .mini_creation_origin import _owned_file
from .mini_snapshot_transport import _selection
from .offload import ResourcePolicy
from .recent_token_activity import RecentTokenActivity, token_hash
from .tokenizer import ByteTokenizer
from .unlearning_fence import require_snapshot_source_fence


_PATHS = {"conversation": "conversation.sqlite3", "replay": "state/replay.sqlite3", "working": "state/working-memory.sqlite3"}
_SIDECARS = ("-wal", "-shm", "-journal")
_SAFE = (1 << 53) - 1


def _count(value):
    return type(value) is int and 0 <= value <= _SAFE


def _timestamp(stamp):
    try:
        return type(stamp) is str and 0 < len(stamp) <= 64 and datetime.fromisoformat(stamp.replace("Z", "+00:00")).tzinfo is not None
    except ValueError:
        return False


def check_solo_mini_app_observation(value, owner):
    if (type(value) is not dict or set(value) != {"version", "head", "experienceCount"}
            or type(value["version"]) is not int or value["version"] != 1):
        raise ValueError("Mixed Mini Merge needs the exact historical solo App observation")
    head = validate_frontier_head(value["head"])
    count = value["experienceCount"]
    if not _count(count) or head is None or head["learning"] is not None and head["learning"]["experienceCountAfter"] > count:
        raise ValueError("Mixed Mini Merge solo App observation differs from its selected experience count")
    if "content" in head and head["content"]["audit"]["sourceBrainId"] != owner:
        raise ValueError("Mixed Mini Merge solo App audit belongs to a different owner")


def selected_solo_mini_app_observation(root):
    head = root.get("app_observation_frontier")
    if head is None:
        return None
    counters = root.get("counters")
    value = {"version": 1, "head": head, "experienceCount": counters.get("experiences") if type(counters) is dict else None}
    check_solo_mini_app_observation(value, root["brain_id"])
    return value


def selected_solo_mini_dialogue(root, *, expected_capacity=None, proved_resident_slots=0, lifecycle_bindings=None):
    """Check the exact saved text ring, including proved detached side returns."""
    from .mini_connected_merge_lifecycles import scoped_mini_dialogue_spans

    context, recent = root.get("current_context"), root.get("recent_token_context")
    metadata = root.get("recent_token_activity")
    if type(recent) is list and recent:
        config = root.get("config")
        limit = config.get("max_seq_len") if type(config) is dict else None
        boundary = root.get("fresh_attention_boundary")
        epoch = 0 if boundary is None else boundary.get("epoch") if type(boundary) is dict else None
        if (not _count(limit) or limit < 8 or expected_capacity is not None and limit != expected_capacity
                or not _count(epoch)):
            raise ValueError("Mixed Mini Merge needs the original saved solo dialogue capacity and epoch")
        if (type(context) is not dict or type(context.get("sensorySlots")) is not int
                or context["sensorySlots"] != proved_resident_slots):
            raise ValueError("Mixed Mini Merge cannot adopt solo sensory controller slots")
        stock = SimpleNamespace(config=SimpleNamespace(max_seq_len=limit, vocab_size=ByteTokenizer.vocab_size, working_memory_slots=proved_resident_slots),
            tokenizer=ByteTokenizer, _attention_epoch=lambda: epoch)
        counters = root.get("counters")
        count = counters.get("inference_count") if type(counters) is dict else None
        activity = _validate_state(stock, recent, metadata, context, count)
        spans = scoped_mini_dialogue_spans(recent, activity.spans, limit, bindings=lifecycle_bindings, solo=True)
        return recent, spans, context["updatedAt"]
    prompt = {"tokenCount", "tokenHash", "sensorySlots", "updatedAt"}
    if (recent != [] or metadata != RecentTokenActivity().metadata([]) or type(context) is not dict
            or not prompt <= set(context) <= prompt | {"recentTokenCount", "recentTokenHash", "freshAttentionEpoch"}
            or not _timestamp(context.get("updatedAt"))
            or any(type(value) is not int or value != 0 for value in (context.get("tokenCount"), context.get("recentTokenCount", 0)))
            or type(context.get("sensorySlots")) is not int or context["sensorySlots"] != proved_resident_slots
            or context.get("tokenHash") != "" or context.get("recentTokenHash", token_hash([])) != token_hash([])):
        raise ValueError("Mixed Mini Merge cannot adopt unproved solo prompt, dialogue or sensory slots")
    return [], [], root["updated_at"]


def _require_quiet_controller(engine, root, *, policy=None, cancelled=None, proved_resident_slots=None, lifecycle_bindings=None):
    from .mini_connected_merge_lifecycles import verified_solo_mini_lifecycle_links
    from .mini_connected_merge_replay import checked_solo_pending_replay

    owner = engine.parent.name
    if (type(root) is not dict or root.get("brain_id") != owner or root.get("format") != "omni-cortex-engine"
            or root.get("release_format") != "stable-1.0"):
        raise ValueError("Mixed Mini Merge needs the exact original format-8 Root owner")
    execution = root.get("native_execution")
    if (execution is not None and (type(execution) is not dict or execution.get("status") not in ("completed", "cancelled"))
            or os.path.lexists(engine / ".execution" / "active.json") or root.get("connectedExecution") is not None
            or root.get("idle_speech") is not None or root.get("ultra_idle_speech") is not None):
        raise ValueError("Mixed Mini Merge cannot transfer a solo execution or pending output frontier")
    historical_app = selected_solo_mini_app_observation(root)  # Never reissue its active frontier.
    if root.get("ingestion_checkpoints") != {}:
        raise ValueError("Mixed Mini Merge cannot transfer pending solo dataset work")
    checked_solo_pending_replay(root)
    accepted, completed = root.get("accepted_chat_inputs"), root.get("completed_chat_turns")
    if (type(accepted) is not list or type(completed) is not list or any(type(item) is not dict for item in (*accepted, *completed))
            or any(not any(all(receipt.get(key) == item.get(key) and type(item.get(key)) is str and item[key]
                           for key in ("turnId", "inputSha256", "humanMessageId")) for receipt in completed) for item in accepted)):
        raise ValueError("Mixed Mini Merge cannot transfer an unfinished accepted solo turn")
    if proved_resident_slots is None:
        proved_resident_slots = verified_solo_resident_slots(engine, root, policy=policy, cancelled=cancelled)
    if lifecycle_bindings is None:
        lifecycle_bindings = verified_solo_mini_lifecycle_links(engine, root, policy=policy, cancelled=cancelled)
    if not lifecycle_bindings:
        checked_solo_afterimage_metadata(root)
    counters = root.get("counters")
    if (type(counters) is not dict or not all(_count(counters.get(key)) for key in ("training_steps", "inference_count"))
            or not _timestamp(root.get("updated_at"))):
        raise ValueError("Mixed Mini Merge needs its exact solo controller counts and audit date")
    selected_solo_mini_dialogue(root, proved_resident_slots=proved_resident_slots, lifecycle_bindings=lifecycle_bindings)
    return historical_app


def verified_solo_resident_slots(engine, root, *, policy, cancelled=None):
    context = root.get("current_context")
    if root.get("workspace_items") == []:
        if type(context) is dict and context.get("sensorySlots") == 0:
            return 0
        raise ValueError("Mixed Mini Merge cannot transfer solo sensory slots without selected resident rows")
    if policy is None:
        raise ValueError("Mixed Mini Merge cannot transfer unproved solo working activity or sensory slots")
    from .mini_connected_solo_resident import read_mini_solo_resident_working

    _, generation = _selection(Path(engine), root)
    with read_mini_solo_resident_working(engine, root, generation["roles"]["plasticity"],
            policy=policy, cancelled=cancelled) as state:
        if state is None:
            raise ValueError("Mixed Mini Merge cannot transfer unproved solo working activity or sensory slots")
        return state.sensory_slots


def _checkpoint(value, role):
    return (type(value) is dict and all(_count(value.get(key)) for key in ("count", "highWaterId"))
            and (value["count"] == 0) == (value["highWaterId"] == 0) and value["count"] <= value["highWaterId"]
            and is_mini_connected_digest(value.get("contentSha256")) and type(value.get("formatVersion")) is int
            and value["formatVersion"] == 1 and value.get("format") == {"replay": "omni-replay-sqlite",
                "working": "omni-working-memory-pages"}[role])


def _require_selected_rows(db, root, saved, role, policy, cancelled):
    from .mini_connected_merge_replay import _replay_rows
    from .mini_connected_merge_working import _checked_pages

    table = {"replay": "replay", "working": "working_pages"}[role]
    count, sequence, digest = 0, 0, sha256()
    if saved["count"] or db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
        config = root.get("config", {})
        width = config.get("d_model")
        if type(width) is not int or width < 1 or config.get("idea_dim") != width:
            raise ValueError(f"Mixed Mini Merge {role} checkpoint needs the original solo feature width")
        if role == "replay":
            for sequence, _created, checksum, _payload in _replay_rows(db, width, policy, cancelled):
                count += 1
                digest.update(f"{sequence}\0{checksum}\n".encode("ascii"))
        else:
            for sequence, page, _updated, _payload, checksum, *_details in _checked_pages(db, width, 1, policy, cancelled, solo_root=root):
                count += 1
                digest.update(f"{sequence}\0{page}\0{checksum}\n".encode("ascii"))
    if (count, sequence, digest.hexdigest()) != (saved["count"], saved["highWaterId"], saved["contentSha256"]):
        raise ValueError(f"Mixed Mini Merge {role} SQLite rows differ from their exact selected checkpoint")


def read_quiet_solo_application(engine, root, replay, *, policy, cancelled=None, proved_resident_slots=None, lifecycle_bindings=None):
    """The quiet gate checks actual SQLite roles even if Root claims zero."""
    engine = Path(engine)
    _require_quiet_controller(engine, root, policy=policy, cancelled=cancelled, proved_resident_slots=proved_resident_slots,
        lifecycle_bindings=lifecycle_bindings)
    return _read_solo_sqlite_roles(engine, root, replay, policy=policy, cancelled=cancelled)


def _read_solo_sqlite_roles(engine, root, replay, *, policy, cancelled=None, initial=False):
    if not _checkpoint(replay, "replay"):
        raise ValueError("Mixed Mini Merge needs the selected solo latent replay checkpoint")
    working = root.get("paged_working_memory")
    if not _checkpoint(working, "working") or working.get("temporary") is not True:
        raise ValueError("Mixed Mini Merge needs the selected solo working pages checkpoint")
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
                    if (db.execute("SELECT 1 FROM sqlite_schema WHERE substr(lower(name),1,15)='mini_connected_' LIMIT 1").fetchone() or not initial and any(
                            db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() for table in (
                                "unlearning_redactions", "unlearning_learning_exclusions", "unlearning_selections"))):
                        raise ValueError("Mixed Mini Merge cannot reinterpret solo application extensions or source exclusions")
                else:
                    _require_selected_rows(db, root, replay if role == "replay" else working, role, policy, cancelled)
        receipts[role] = receipt
    return receipts


def stage_initial_mini_cold_state(stores, descriptor, parents, *, policy, cancelled=None):
    """Project first-birth cold stores without importing live turns or changing graph type."""
    from contextlib import ExitStack

    from .mini_connected_application_state import _ApplicationStores
    from .mini_connected_layout import validate_mini_connected_architecture
    from .mini_connected_merge_dialogue import adopt_nested_mini_dialogue, nested_mini_dialogue_capacities
    from .mini_connected_merge_lifecycles import stage_mini_merge_lifecycles
    from .mini_connected_merge_replay import (adopt_nested_mini_latent_replay, require_nested_mini_latent_replay_inputs,
        stage_nested_mini_replay_queue)
    from .mini_connected_merge_resident import (nested_mini_active_resident_count, nested_mini_resident_archive_proof,
        stage_nested_mini_active_residents, stage_nested_mini_resident_archive)
    from .mini_connected_merge_sources import MiniConnectedFlattenedParent, MiniConnectedFlattenedPlan, MiniConnectedFlattenedRegion, MiniConnectedSoloLift
    from .mini_connected_merge_working import adopt_nested_mini_cold_working, require_nested_mini_working_inputs

    descriptor = validate_mini_connected_architecture(descriptor)
    if (type(stores) is not _ApplicationStores or not stores.genesis or stores.policy is not policy
            or descriptor["graphId"] != stores.engine.parent.name or descriptor.get("inheritedModalitySelectors")
            or type(parents) is not dict or set(parents) != {entry["sourceId"] for entry in descriptor["regions"]}):
        raise ValueError("Initial Mini cold state needs its exact unpublished application and approved parents")
    groups, regions, slots = [], [], 0
    with ExitStack() as held:
        for index, region in enumerate(descriptor["regions"]):
            _check(cancelled)
            owner = region["sourceId"]
            source = parents[owner]
            if source != stores.engine.parent / "merge" / "parents" / owner / "engine" or source.resolve(strict=True) != source:
                raise ValueError("Initial Mini cold state needs the exact private frozen parent")
            root, stamp = held.enter_context(_record(source, "brain.json", policy))
            if (stamp != region["rootSha256"] or root.get("brain_id") != owner or root.get("format") != "omni-cortex-engine"
                    or root.get("release_format") != "stable-1.0"):
                raise ValueError("Initial Mini cold state changed its exact standalone Root")
            _config, generation = _selection(source, root)
            require_snapshot_source_fence(owner, root, source, policy=policy)
            images = _read_solo_sqlite_roles(source, root, generation["replay"], policy=policy, cancelled=cancelled, initial=True)
            capacity = root.get("config", {}).get("working_memory_slots")
            if type(capacity) is not int or capacity < 1 or root["config"].get("d_model") != region["dModel"]:
                raise ValueError("Initial Mini cold state lost its original feature width or working capacity")
            slots += capacity
            groups.append(MiniConnectedFlattenedParent(owner, stamp, index, 1, region["nativeArchitectureSha256"],
                None, root, False, MiniConnectedSoloLift(region, images)))
            regions.append(MiniConnectedFlattenedRegion(owner, 0, index, region, None))
        if not 0 < slots < (1 << 53):
            raise ValueError("Initial Mini cold state exceeds its exact joined workspace extent")
        plan = MiniConnectedFlattenedPlan(descriptor, tuple(groups), tuple(regions))
        life_proof = stage_mini_merge_lifecycles(stores.paged_working_memory, plan, parents, policy=policy, cancelled=cancelled)
        has_life = bool(life_proof["content"]["owners"])
        needs_pin_dialogue = any(type(parent.selected_root.get("pending_chat_slow_learning")) is list and any(
            type(job) is dict and bool(job.get("afterimageId")) for job in parent.selected_root["pending_chat_slow_learning"])
            for parent in plan.parents)
        resident = None
        resident_sources = {}
        if any(parent.selected_root.get("workspace_items") or
                (parent.selected_root.get("current_context") or {}).get("sensorySlots") for parent in plan.parents):
            for parent in plan.parents:
                _require_quiet_controller(parents[parent.brain_id], parent.selected_root, policy=policy, cancelled=cancelled)
            archive, resident_sources = nested_mini_resident_archive_proof(plan, parents, policy=policy, cancelled=cancelled)
            if not resident_sources or stage_nested_mini_resident_archive(stores.paged_working_memory, plan, parents,
                    policy=policy, cancelled=cancelled) != (archive, resident_sources):
                raise ValueError("Initial Mini resident activity lost its exact original selected payload")
            stage_nested_mini_active_residents(stores.paged_working_memory, plan, parents, resident_sources,
                policy=policy, cancelled=cancelled)
            caps = nested_mini_dialogue_capacities(plan, parents, policy=policy, cancelled=cancelled)
            dialogue = adopt_nested_mini_dialogue(stores.conversation_ledger, plan, parents, caps, policy=policy,
                cancelled=cancelled, resident_sources=resident_sources, activate_residents=True, lifecycle_proof=life_proof)
            resident = {"archive": archive, "sources": resident_sources, "dialogue": dialogue, "caps": caps, "plan": plan}
        elif has_life or needs_pin_dialogue:
            caps = nested_mini_dialogue_capacities(plan, parents, policy=policy, cancelled=cancelled)
            dialogue = adopt_nested_mini_dialogue(stores.conversation_ledger, plan, parents, caps, policy=policy,
                cancelled=cancelled, lifecycle_proof=life_proof)
        lifecycle = {"proof": life_proof, "plan": plan, "dialogue": dialogue, "caps": caps} if has_life or needs_pin_dialogue else None
        cold_slots = slots - nested_mini_active_resident_count(plan, resident_sources)
        require_nested_mini_latent_replay_inputs(plan, parents, policy=policy, cancelled=cancelled)
        require_nested_mini_working_inputs(plan, parents, cold_slots, policy=policy, cancelled=cancelled,
            resident_sources=resident_sources)
        replay = adopt_nested_mini_latent_replay(stores.replay, plan, parents, policy=policy, cancelled=cancelled)
        working = adopt_nested_mini_cold_working(stores.paged_working_memory, plan, parents, cold_slots, policy=policy,
            cancelled=cancelled, resident_sources=resident_sources)
        queue = None
        if any(parent.selected_root.get("pending_chat_slow_learning") for parent in plan.parents):
            for parent in plan.parents:
                _require_quiet_controller(parents[parent.brain_id], parent.selected_root, policy=policy, cancelled=cancelled)
            training_steps = sum(parent.selected_root["counters"]["training_steps"] for parent in plan.parents)
            queue = stage_nested_mini_replay_queue(stores.conversation_ledger, plan, parents, training_steps,
                policy=policy, cancelled=cancelled, lifecycle_episodes=life_proof["content"]["episodes"])
        return {"replay": replay, "working": working, **({"queue": queue} if queue is not None else {}),
            **({"resident": resident} if resident is not None else {}),
            **({"lifecycle": lifecycle} if lifecycle is not None else {})}


def verify_frozen_solo_mini_application(source, metadata, *, policy, cancelled=None):
    from .app_observation_audit import app_observation_audit_snapshot_files
    from .mini_connected_merge_lifecycles import verified_solo_mini_lifecycle_links

    source = Path(source)
    _, generation = _selection(source, metadata)
    require_snapshot_source_fence(metadata["brain_id"], metadata, source, policy=policy)
    bindings = verified_solo_mini_lifecycle_links(source, metadata, policy=policy, cancelled=cancelled)
    images = read_quiet_solo_application(source, metadata, generation["replay"], policy=policy, cancelled=cancelled,
        lifecycle_bindings=bindings)
    app_observation_audit_snapshot_files(source, metadata, policy=policy)
    if not bindings:
        require_frozen_solo_afterimage_bank(source, metadata, generation["roles"]["plasticity"], policy=policy, cancelled=cancelled)
    return generation, images


def copy_frozen_mini_solo_state(source, target, metadata, *, policy, cancelled=None):
    """Only exact selected MSS files and already-sealed images; no SQLite backup or new checkpoint."""
    from .mini_connected_merge_lifecycles import verified_solo_mini_lifecycle_links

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
    # The approved source Root and every selected blob have just been copied
    # byte-for-byte; the target Root is written by snapshot_files afterward.
    bindings = verified_solo_mini_lifecycle_links(source, metadata, policy=policy, cancelled=cancelled)
    if read_quiet_solo_application(target, metadata, generation["replay"], policy=policy, cancelled=cancelled,
            proved_resident_slots=metadata["current_context"]["sensorySlots"], lifecycle_bindings=bindings) != images:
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
