"""Atomic Mini Merge transfer of selected, active regional lifecycles."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

from .mini_connected_lifecycle_runtime import lifecycle_scope_id
from .mini_connected_lifecycle_source import read_mini_connected_lifecycle_source
from .mini_connected_lifecycle_store import LifecycleScope, _schema, read_regional_lifecycles, write_regional_lifecycles
from .mini_connected_merge_replay import _allow_live_payload, nested_mini_opaque_payload_guard
from .mini_connected_merge_sources import MiniConnectedFlattenedPlan
from .mini_connected_merge_working import _working_image
from .mini_connected_sources import _check, _record
from .offload import PagedWorkingMemory, ResourcePolicy, _tensor_bytes
from .side_chat import rebind_mini_retained_side_spans
from .tokenizer import ByteTokenizer
from .unlearning_fence import require_snapshot_source_fence


def _scopes(regions):
    return tuple(LifecycleScope(row["sourceId"], row["rootSha256"], row["dModel"]) for row in regions)


def _id(scope):
    return lifecycle_scope_id(scope.source_id, scope.root_sha256)


def needs_solo_mini_lifecycle(root):
    life, tokens = root.get("memory_lifecycle"), root.get("recent_token_activity")
    items = life.get("afterimageItems") if type(life) is dict else None
    spans = tokens.get("spans") if type(tokens) is dict else None
    pending = root.get("pending_chat_slow_learning")
    own_episodes = {job["afterimageId"] for job in pending if type(job) is dict
                    and job.get("evidenceRole") == "brain" and type(job.get("afterimageId")) is str
                    and job["afterimageId"]} if type(pending) is list else set()
    return bool(type(life) is dict and life.get("activeFocus") or type(items) is list and any(
        type(item) is dict and (item.get("unfinished") is True or
            type(item.get("id")) is str and item["id"] in own_episodes) for item in items) or type(spans) is list and any(
        type(span) is dict and type(span.get("afterimageId")) is str and span["afterimageId"]
        and not span["afterimageId"].startswith("side:") for span in spans))


def verified_solo_mini_lifecycle_links(engine, root, *, policy, cancelled=None):
    if not needs_solo_mini_lifecycle(root) or policy is None:
        return {}
    try:
        with _record(engine, "brain.json", policy) as (saved, stamp):
            if saved != root:
                raise ValueError("lifecycle Root is not the current original source")
            owner = root["brain_id"]
            with read_mini_connected_lifecycle_source(engine, owner, stamp, root["config"]["d_model"],
                    policy=policy, cancelled=cancelled) as lifecycle:
                return {lifecycle_scope_id(owner, stamp): frozenset(item["id"] for item in lifecycle.afterimage_items)}
    except (KeyError, ValueError) as error:
        raise ValueError(f"Mixed Mini afterimage lifecycle source is unproved: {error}") from error


def scoped_mini_dialogue_spans(tokens, spans, capacity, *, bindings=None, solo=False):
    scopes = {} if bindings is None else bindings
    sole = next(iter(scopes)) if solo and len(scopes) == 1 else None
    result, offset, side_ids = [], 0, set()
    for span in spans:
        end, identity = offset + span["tokenCount"], span["afterimageId"]
        original_scope = span.get("lifecycleScope")
        scope = sole if solo else original_scope
        if solo and original_scope is not None or scope is not None and scope not in scopes:
            raise ValueError("Connected Mini dialogue cannot adopt an unproved source lifecycle scope")
        if identity.startswith("side:"):
            side, = rebind_mini_retained_side_spans(ByteTokenizer, tokens[offset:end], (span,), capacity,
                allow_connected_ids=not solo)
            if side["afterimageId"] in side_ids:
                raise ValueError("Connected Mini nested Merge found ambiguous retained side-context identities")
            side_ids.add(side["afterimageId"])
            span = side
        elif identity and (span.get("retainUntilCapacity") is True or identity not in scopes.get(scope, ())):
            raise ValueError("Connected Mini dialogue cannot adopt an unproved or retired afterimage lifecycle link")
        # Even an unlinked newest turn matters to the original source's
        # position-based protection; do not promote an older linked span.
        result.append(span if scope is None else {**span, "lifecycleScope": scope})
        offset = end
    return result


@contextmanager
def _incoming(plan, parents, policy, cancelled):
    if (type(plan) is not MiniConnectedFlattenedPlan or type(policy) is not ResourcePolicy or type(parents) is not dict
            or set(parents) != {parent.brain_id for parent in plan.parents}):
        raise ValueError("Connected Mini lifecycle transfer needs its original frozen parents")
    states, memberships = {}, {}
    allowed = nested_mini_opaque_payload_guard(plan, parents, policy, cancelled)
    with ExitStack() as holds:
        for parent in plan.parents:
            _check(cancelled)
            engine = Path(parents[parent.brain_id])
            if engine.resolve(strict=True) != engine or engine.name != "engine" or engine.parent.name != parent.brain_id:
                raise ValueError("Connected Mini lifecycle transfer needs its exact owned parent path")
            scopes = _scopes(plan.architecture["regions"][parent.first_region:parent.first_region + parent.region_count])
            if parent.solo is not None and not needs_solo_mini_lifecycle(parent.selected_root):
                continue  # In particular, never activate the dormant archive.
            root, stamp = holds.enter_context(_record(engine, "brain.json", policy))
            if root != parent.selected_root or stamp != parent.root_sha256 or "connectedExecution" in root:
                raise ValueError("Connected Mini lifecycle lost its exact quiet selected parent Root")
            require_snapshot_source_fence(parent.brain_id, root, engine, policy=policy)
            if parent.solo is not None:
                if not allowed():
                    raise ValueError("Connected Mini lifecycle transfer requires grouped source exclusions")
                scope, = scopes
                lifecycle = holds.enter_context(read_mini_connected_lifecycle_source(engine, scope.source_id, scope.root_sha256,
                    scope.width, policy=policy, cancelled=cancelled))
                incoming = {scope: lifecycle}
            else:
                receipt = parent.application_state["working"]
                with _working_image(engine, parent.brain_id, receipt, policy, cancelled) as db:
                    if not _schema(db):
                        continue
                    if not allowed():
                        raise ValueError("Connected Mini lifecycle transfer requires grouped source exclusions")
                    # Admit only actual selected lifecycle rows, not historical leaf snapshots.
                    size, = db.execute("SELECT COALESCE(SUM(length(payload) + 16 * length(CAST(metadata_json AS BLOB)) + 1024),0) "
                        "FROM mini_connected_regional_lifecycle").fetchone()
                    if type(size) is not int or not 0 < size <= 32 * receipt["bytes"]:
                        raise ValueError("Connected Mini lifecycle transfer has no bounded selected row inventory")
                    holds.enter_context(policy.reserve_ram(size, "Connected Mini exact transfer of retained lifecycle scopes"))
                    incoming = read_regional_lifecycles(db, scopes, policy=policy, extent=receipt["bytes"], cancelled=cancelled)
            if states.keys() & incoming.keys():
                raise ValueError("Connected Mini lifecycle transfer repeats an original source owner")
            states.update(incoming)
            memberships[parent.brain_id] = tuple(sorted(_id(scope) for scope in incoming))
        if states and not _allow_live_payload(plan, policy):
            raise ValueError("Connected Mini lifecycle source exclusions changed before staging")
        yield states, memberships
        if states and not _allow_live_payload(plan, policy):
            raise ValueError("Connected Mini lifecycle source exclusions changed during staging")


def _content_proof(states, policy, cancelled):
    digest = sha256(b"omni-mini-merge-selected-lifecycle-v1\0")
    episodes = {}
    for scope, state in sorted(states.items(), key=lambda pair: pair[0].source_id):
        _check(cancelled)
        identifier = _id(scope)
        if identifier in episodes:
            raise ValueError("Connected Mini lifecycle scope identity is ambiguous")
        episodes[identifier] = frozenset(row["id"] for row in state.afterimage_items)
        # Each known-shape F32 row enters the digest unchanged, in native order.
        with policy.reserve_ram(65536 + 12 * scope.width + 8192 * (len(state.afterimage_items) + len(state.active_focus)),
                "Connected Mini exact merge lifecycle proof"):
            digest.update(json.dumps([identifier, scope.width, state.metadata()], sort_keys=True, allow_nan=False,
                separators=(",", ":")).encode() + b"\0")
            for vector in state.afterimage_vectors:
                _check(cancelled)
                digest.update(_tensor_bytes(vector))
    return {"owners": len(states), "episodes": episodes, "sha256": digest.hexdigest()}


def lifecycle_bindings(proof, owner=None):
    if proof is None:
        return {}
    all_episodes = proof["content"]["episodes"]
    return all_episodes if owner is None else {scope: all_episodes[scope] for scope in proof["memberships"].get(owner, ())}


def mini_merge_lifecycle_proof(plan, parents, *, policy, cancelled=None):
    with _incoming(plan, parents, policy, cancelled) as (states, memberships):
        return {"content": _content_proof(states, policy, cancelled), "memberships": memberships}


def stage_mini_merge_lifecycles(store, plan, parents, *, policy, cancelled=None):
    if type(store) is not PagedWorkingMemory or store.policy is not policy or type(plan) is not MiniConnectedFlattenedPlan:
        raise ValueError("Connected Mini lifecycle output needs its original unpublished working store")
    path = store.path
    if (path.resolve(strict=True) != path or len(path.parents) < 4 or path.name != "working.sqlite3"
            or path.parents[2].name != "engine" or path.parents[3].name != plan.architecture["graphId"]
            or not path.parents[1].name.startswith(".mini-assembly-") or os.path.lexists(path.parents[2] / "brain.json")):
        raise ValueError("Connected Mini lifecycle output may only enter its original unpublished Root")
    with _incoming(plan, parents, policy, cancelled) as (states, memberships):
        if states:
            write_regional_lifecycles(store, states, cancelled=cancelled)
        return {"content": _content_proof(states, policy, cancelled), "memberships": memberships}


def verify_mini_merge_lifecycles(engine, descriptor, receipt, proof, *, policy, cancelled=None):
    with _working_image(engine, descriptor["graphId"], receipt, policy, cancelled) as db:
        states = read_regional_lifecycles(db, _scopes(descriptor["regions"]), policy=policy, extent=receipt["bytes"], cancelled=cancelled)
        if _content_proof(states, policy, cancelled) != proof["content"]:
            raise ValueError("Connected Mini selected Root changed its exact regional lifecycle bytes")
