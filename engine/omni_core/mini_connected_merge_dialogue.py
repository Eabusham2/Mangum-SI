"""Keep bounded, already-live Mini text tokens without reading chat history."""
from contextlib import closing, contextmanager
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import struct
from types import SimpleNamespace

from .conversation_ledger import NeuralConversationLedger
from .mini_connected_application_rebind import _held_image, _role, _stream
from .mini_connected_controller_state import _DDL, _SAFE, _json, _schema, _validate_state, capture_mini_connected_controller_state
from .mini_connected_merge_replay import _allow_live_payload
from .mini_connected_merge_sources import MiniConnectedFlattenedPlan, nested_original_region_engine
from .mini_connected_sources import _check, _record, _unique_json
from .offload import ResourcePolicy
from .recent_token_activity import RecentTokenActivity, token_hash
from .tokenizer import ByteTokenizer
from .unlearning_fence import require_snapshot_source_fence


def nested_mini_dialogue_capacities(plan, parents, *, policy, cancelled=None):
    """Read the exact same original context limits as the joined native decoder."""
    regional = []
    for entry in plan.regions:
        _check(cancelled)
        source = nested_original_region_engine(plan, parents, entry)
        with _record(source, "brain.json", policy) as (root, sha):
            config = root.get("config")
            limit = config.get("max_seq_len") if type(config) is dict else None
            if (sha != entry.ancestor["rootSha256"] or root.get("brain_id") != entry.ancestor["sourceId"]
                    or type(limit) is not int or not 8 <= limit <= _SAFE):
                raise ValueError("Connected Mini nested dialogue needs each retained original context window")
            regional.append(limit)
    return tuple((group.brain_id, min(regional[group.first_region:group.first_region + group.region_count])) for group in plan.parents)


def _image_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _controller_image(engine, owner, receipt, policy, cancelled):
    with _held_image(engine, receipt) as image:
        identity = _image_stamp(os.fstat(image.fd))

        def require_same_bytes():
            if _image_stamp(image.path.lstat()) != identity or _image_stamp(os.fstat(image.fd)) != identity:
                raise ValueError("Connected Mini nested dialogue lost its exact selected conversation image")

        _stream(image, policy, cancelled)
        _role(image, "conversation", owner, policy, cancelled)
        with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini nested dialogue SQLite reader"), \
                closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
            require_same_bytes()
            yield db
            require_same_bytes()


def _has_exclusion(db):
    return any(db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None for table in (
        "unlearning_redactions", "unlearning_selections", "unlearning_learning_exclusions"))


def _read_ring(db, owner, extent, capacity, epoch, policy, *, proved_sensory_slots=0, lifecycle_bindings=None):
    from .mini_connected_merge_lifecycles import scoped_mini_dialogue_spans

    recorded = capture_mini_connected_controller_state(db, owner, policy, extent)
    if recorded is None:
        return None
    owner, actual, count, data, spans, current = recorded.row
    if actual != capacity:
        raise ValueError("Connected Mini nested dialogue parent window differs from its retained native capacity")
    with policy.reserve_ram(65536 + 12 * (len(data) + len(spans) + len(current)), "Connected Mini exact selected dialogue row"):
        activity, context = json.loads(spans, object_pairs_hook=_unique_json), json.loads(current, object_pairs_hook=_unique_json)
        if _json(activity) != spans or _json(context) != current:
            raise ValueError("Connected Mini nested dialogue needs canonical native controller metadata")
        if type(context) is not dict or type(context.get("sensorySlots")) is not int or context["sensorySlots"] != proved_sensory_slots:
            raise ValueError("Connected Mini nested Merge cannot adopt live sensory controller slots without an exact dormant resident archive")
        tokens = list(struct.unpack(f"<{len(data)//2}H", data))
        stock = SimpleNamespace(config=SimpleNamespace(max_seq_len=capacity, vocab_size=ByteTokenizer.vocab_size,
            working_memory_slots=proved_sensory_slots),
            tokenizer=ByteTokenizer, _attention_epoch=lambda: epoch)
        fitted = _validate_state(stock, tokens, activity, context, count)
        rebound = scoped_mini_dialogue_spans(tokens, fitted.spans, capacity, bindings=lifecycle_bindings)
        return tokens, rebound, context["updatedAt"], count, recorded.row


def _proof(row):
    if row is None:
        return {"tokens": 0, "inferenceCount": 0, "sha256": sha256().hexdigest()}
    owner, capacity, count, data, spans, context = row
    digest = sha256(_json([owner, capacity, count, len(data), spans, context]).encode("utf-8"))
    digest.update(data)
    return {"tokens": len(data) // 2, "inferenceCount": count, "sha256": digest.hexdigest()}


@contextmanager
def _joined_ring(plan, parents, capacities, policy, cancelled, *, destination=None, resident_sources=None,
                 activate_residents=False, lifecycle_proof=None):
    from .mini_connected_merge_lifecycles import lifecycle_bindings
    from .mini_connected_merge_resident import nested_mini_active_resident_sensory_slots, proved_mini_resident_slots
    from .mini_connected_merge_solo import selected_solo_mini_dialogue

    if (type(plan) is not MiniConnectedFlattenedPlan or type(policy) is not ResourcePolicy or type(parents) is not dict
            or set(parents) != {group.brain_id for group in plan.parents} or type(capacities) is not tuple
            or len(capacities) != len(plan.parents) or any(type(item) is not tuple or len(item) != 2 or item[0] != group.brain_id
                or type(item[1]) is not int or not 8 <= item[1] <= _SAFE for group, item in zip(plan.parents, capacities, strict=True))):
        raise ValueError("Connected Mini nested dialogue needs the original selected parent windows")
    capacity = min(item[1] for item in capacities)
    owner = plan.architecture["graphId"]
    allowed = _allow_live_payload(plan, policy)
    with policy.reserve_ram(65536 + 1024 * capacity, "Connected Mini combined bounded text windows"):
        total = count = 0
        windows, excluded, side_ids = [], False, set()

        def keep_side_ids(spans):
            incoming = {(None if span["afterimageId"].startswith("side:") else span.get("lifecycleScope"), span["afterimageId"])
                for span in spans if span["afterimageId"]}
            if side_ids & incoming:
                raise ValueError("Connected Mini nested Merge found ambiguous retained side-context identities")
            side_ids.update(incoming)

        for parent, (_, parent_capacity) in zip(plan.parents, capacities, strict=True):
            _check(cancelled)
            engine = Path(parents[parent.brain_id])
            if (engine.resolve(strict=True) != engine or engine.name != "engine" or engine.parent.name != parent.brain_id
                    or destination is not None and destination.is_relative_to(engine.parent)):
                raise ValueError("Connected Mini nested dialogue source is not its exact frozen parent")
            receipt = parent.application_state["conversation"]
            with _record(engine, "brain.json", policy) as (root, digest):
                if digest != parent.root_sha256 or root != parent.selected_root or "connectedExecution" in root:
                    raise ValueError("Connected Mini nested dialogue source changed its quiet selected Root")
                require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
                if parent.solo is not None:
                    # Only the already saved ring is admissible, never a reconstructed prompt.
                    recent = root.get("recent_token_context")
                    if type(recent) is list and recent:
                        if len(recent) + total > capacity:
                            raise ValueError("Connected Mini merged live text tokens exceed the original shared context window; no tokens were dropped")
                        with _controller_image(engine, parent.brain_id, receipt, policy, cancelled) as db:
                            excluded |= _has_exclusion(db)
                        if excluded or not allowed:
                            raise ValueError("Connected Mini nested Merge requires grouped dialogue exclusions before adopting live text")
                    proved = proved_mini_resident_slots(parent, resident_sources)
                    tokens, spans, stamp = selected_solo_mini_dialogue(root, expected_capacity=parent_capacity,
                        proved_resident_slots=0 if proved is None else proved,
                        lifecycle_bindings=lifecycle_bindings(lifecycle_proof, parent.brain_id))
                    keep_side_ids(spans)
                    total += len(tokens)
                    count += root["counters"]["inference_count"]
                    if count > _SAFE:
                        raise ValueError("Connected Mini merged inference count exceeds the exact native range")
                    windows.append((datetime.fromisoformat(stamp.replace("Z", "+00:00")), parent.brain_id, stamp, tokens, spans))
                    require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
                    continue
                epoch = (root.get("fresh_attention_boundary") or {}).get("epoch", 0)
                with _controller_image(engine, parent.brain_id, receipt, policy, cancelled) as db:
                    excluded |= _has_exclusion(db)
                    if _schema(db) and (excluded or not allowed) and db.execute(
                            "SELECT 1 FROM mini_connected_controller_state WHERE length(tokens)>0 LIMIT 1").fetchone():
                        raise ValueError("Connected Mini nested Merge requires grouped dialogue exclusions before adopting live text")
                    sensory = proved_mini_resident_slots(parent, resident_sources)
                    ring = _read_ring(db, parent.brain_id, receipt["bytes"], parent_capacity, epoch, policy,
                        proved_sensory_slots=0 if sensory is None else sensory,
                        lifecycle_bindings=lifecycle_bindings(lifecycle_proof, parent.brain_id))
                    if ring is None:
                        continue
                    tokens, spans, stamp, inference, _ = ring
                    keep_side_ids(spans)
                    total += len(tokens)
                    count += inference
                    if total > capacity:
                        raise ValueError("Connected Mini merged live text tokens exceed the original shared context window; no tokens were dropped")
                    if count > _SAFE:
                        raise ValueError("Connected Mini merged inference count exceeds the exact native range")
                    windows.append((datetime.fromisoformat(stamp.replace("Z", "+00:00")), parent.brain_id, stamp, tokens, spans))
                require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
        _check(cancelled)
        if total and (excluded or not _allow_live_payload(plan, policy)):
            raise ValueError("Connected Mini nested Merge requires grouped dialogue exclusions before adopting live text")
        if not windows:
            yield None
            return
        # Match the original Full Merge order using real audit timestamps;
        # there is no history lookup, text reconstruction, or replay here.
        windows.sort(key=lambda item: item[:2])
        tokens = [token for _, _, _, window, _ in windows for token in window]
        activity = RecentTokenActivity([span for _, _, _, _, group in windows for span in group])
        digest = token_hash(tokens)
        sensory_slots = nested_mini_active_resident_sensory_slots(plan, resident_sources) if activate_residents else 0
        current = {"tokenCount": total, "tokenHash": digest if total else "", "sensorySlots": sensory_slots, "updatedAt": windows[-1][2],
            "recentTokenCount": total, "recentTokenHash": digest}
        yield (owner, capacity, count, struct.pack(f"<{total}H", *tokens), _json(activity.metadata(tokens)), _json(current))


def nested_mini_dialogue_proof(plan, parents, capacities, *, policy, cancelled=None, resident_sources=None,
                              activate_residents=False, lifecycle_proof=None):
    with _joined_ring(plan, parents, capacities, policy, cancelled, resident_sources=resident_sources,
            activate_residents=activate_residents, lifecycle_proof=lifecycle_proof) as row:
        return _proof(row)


def adopt_nested_mini_dialogue(destination, plan, parents, capacities, *, policy, cancelled=None, resident_sources=None,
                               activate_residents=False, lifecycle_proof=None):
    if type(destination) is not NeuralConversationLedger or destination.brain_id != plan.architecture["graphId"]:
        raise ValueError("Connected Mini nested dialogue needs its original private destination ledger")
    path = destination.path.resolve(strict=True)
    db = destination.connection
    bound = db.execute("PRAGMA database_list").fetchone()[2]
    if Path(bound).resolve() != path or destination.path.is_symlink() or db.in_transaction or _schema(db) or _has_exclusion(db):
        raise ValueError("Connected Mini nested dialogue requires a fresh owned destination ring")
    with _joined_ring(plan, parents, capacities, policy, cancelled, destination=path, resident_sources=resident_sources,
            activate_residents=activate_residents, lifecycle_proof=lifecycle_proof) as row:
        if row is not None:
            policy.require_disk(65536 + 3 * sum(len(value) for value in row[3:]), "Connected Mini combined dialogue SQLite publication")
            _check(cancelled)
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(_DDL)
                db.execute("INSERT INTO mini_connected_controller_state VALUES (1,1,?,?,?,?,?,?)", row)
        return _proof(row)


def verify_nested_mini_dialogue(engine, owner, receipt, capacity, expected, *, policy, cancelled=None, sensory_slots=0,
                                lifecycle_proof=None):
    from .mini_connected_merge_lifecycles import lifecycle_bindings

    with _controller_image(engine, owner, receipt, policy, cancelled) as db:
        selected = _read_ring(db, owner, receipt["bytes"], capacity, 0, policy, proved_sensory_slots=sensory_slots,
            lifecycle_bindings=lifecycle_bindings(lifecycle_proof))
        if _proof(None if selected is None else selected[-1]) != expected:
            raise ValueError("Connected Mini selected application changed its exact nested dialogue window")
