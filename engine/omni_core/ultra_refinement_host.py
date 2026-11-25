"""Recoverable connectivity refinement at a committed Ultra source boundary.

Conversation text is evaluated through the real native decoder. Completed
dataset bodies intentionally are not retained: their exact completion/hash
receipts are protected by current-function algebraic equivalence, not falsely
reported as empirical tests. No context, pending input, or source is deleted.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import copy
import hashlib
import json
from pathlib import Path
import sys
import uuid

import torch

from .ultra_native_factory import UltraRegistryDomain, REGISTRY_DOMAIN
from .ultra_torch_cortex import UltraTorchCorticalRegion
from .ultra_cortex import CORTICAL_ROLES
from .ultra_state_store import StatePointer, UltraStateStore, UltraStateCommitUncertain, _Directory
from .ultra_refinement import stage_ultra_refinement
from .ultra_native_refinement import (UltraNativeRetentionSource, UltraNativeRefinementError,
    UltraNativeRefinementCleanupError, discover_redundant_contacts, captured_region, state_sha256,
    integrity_signature, _Retirements, _SnapshotReaders)
from . import ultra_native_neural_state as neural
from . import ultra_native_checkpoint as projection
from .ultra_slow_host import _guard, _pause


FORMAT = "omni-ultra-native-refinement-head"
VERSION = 1
_FIELDS = {"format", "version", "brainId", "regionId", "ownerScope", "operationId", "status",
    "before", "after", "evidence", "beforeSha256", "afterSha256", "receipt"}
_DIRECTORY = "ultra-refinement"
_RECEIPT_FIELDS = {"format", "version", "regionId", "reason", "currentProjectionAlgebraicallyEquivalent",
    "bitwiseRoundoffEquivalentForAllInputsProven", "empiricallyProbed", "algebraicallyProtected", "removedContacts",
    "removedLogicalContacts", "physicalDiskSpaceReclaimed", "allPossibleKnowledgeProven", "futureLearningEquivalent",
    "ageOrUseFrequencyEvidence", "allSixRolesChecked", "recoveryStateRetained"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(value): return hashlib.sha256(_canonical(value)).hexdigest()


def _metadata_bytes(value, depth=0):
    """Estimate a complete known JSON copy before allocating that copy."""
    if depth > 64: raise UltraNativeRefinementError("refinement source metadata exceeds the safe JSON depth")
    if type(value) in (str, int, float, bool) or value is None: return sys.getsizeof(value) * 12 + 64
    if type(value) in (list, tuple): return 256 + sum(_metadata_bytes(item, depth + 1) for item in value)
    if type(value) is dict:
        if any(type(key) is not str for key in value): raise UltraNativeRefinementError("refinement metadata needs exact string keys")
        return 256 + sum(_metadata_bytes(key, depth + 1) + _metadata_bytes(item, depth + 1) for key, item in value.items())
    raise UltraNativeRefinementError("refinement cannot retain an arbitrary executable metadata object")


def _digest(value):
    return type(value) is str and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def validate_refinement_region_address(value, *, region_id=None):
    """An actual qualified region path plus its unchanged cortical owner ID."""
    if (type(value) is not list or len(value) != 2 or any(type(part) is not str or not part
            or "\0" in part or len(part.encode("utf-8")) > 4096 for part in value)
            or region_id is not None and value[1] != region_id):
        raise ValueError("qualified refinement lost its exact original cortical region address")
    return list(value)


def refinement_store_path(value):
    """Derive the recovery namespace; callers cannot supply a filesystem path."""
    if type(value) is dict:
        head = validate_refinement_head(value)
        if head["version"] == 1: return _DIRECTORY
        address = head["regionAddress"]
    else:
        address = validate_refinement_region_address(value)
    encoded = json.dumps(address, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _DIRECTORY + "/" + hashlib.sha256(encoded).hexdigest()


def validate_refinement_head(value, *, brain_id=None):
    if value is None: return None
    fields = _FIELDS | ({"regionAddress"} if type(value) is dict and value.get("version") == 2 else set())
    if (type(value) is not dict or set(value) != fields or value["format"] != FORMAT
            or type(value["version"]) is not int or value["version"] not in (VERSION, 2)
            or value["status"] not in ("promoted", "reverted") or type(value["receipt"]) is not dict):
        raise ValueError("Ultra refinement head has an unsupported closed schema")
    for name in ("brainId", "regionId", "ownerScope", "operationId"):
        if type(value[name]) is not str or not value[name] or len(value[name].encode()) > 4096 or "\0" in value[name]:
            raise ValueError("Ultra refinement head has an invalid stable identity")
    if brain_id is not None and value["brainId"] != brain_id:
        raise ValueError("Ultra refinement recovery belongs to another brain")
    if value["version"] == 2:
        validate_refinement_region_address(value["regionAddress"], region_id=value["regionId"])
    uuid.UUID(value["operationId"])
    pointers = tuple(StatePointer.from_record(value[name]) for name in ("evidence", "before", "after"))
    if any(pointer.owner_scope != value["ownerScope"] for pointer in pointers) or not (pointers[0].revision < pointers[1].revision < pointers[2].revision):
        raise ValueError("Ultra refinement recovery pointer scope/order is invalid")
    if not _digest(value["beforeSha256"]) or not _digest(value["afterSha256"]):
        raise ValueError("Ultra refinement recovery lacks exact state hashes")
    _validate_receipt(value["receipt"], value["regionId"])
    # This is plain JSON only. No reader/callback/Tensor can enter brain.json.
    _canonical(value)
    return copy.deepcopy(value)


def _validate_receipt(receipt, region_id):
    if (set(receipt) != _RECEIPT_FIELDS or receipt["format"] != "omni-ultra-native-connectivity-refinement"
            or type(receipt["version"]) is not int or receipt["version"] != 1 or receipt["regionId"] != region_id
            or receipt["reason"] != "redundancy" or receipt["currentProjectionAlgebraicallyEquivalent"] is not True
            or receipt["recoveryStateRetained"] is not True):
        raise ValueError("Ultra refinement receipt does not seal the exact current-function operation")
    if any(receipt[name] is not False for name in ("bitwiseRoundoffEquivalentForAllInputsProven", "physicalDiskSpaceReclaimed",
            "allPossibleKnowledgeProven", "futureLearningEquivalent", "ageOrUseFrequencyEvidence")):
        raise ValueError("Ultra refinement receipt makes an unverified knowledge or storage claim")
    removals = receipt["removedContacts"]
    if (type(removals) is not list or not removals or type(receipt["removedLogicalContacts"]) is not int
            or receipt["removedLogicalContacts"] != len(removals)):
        raise ValueError("Ultra refinement receipt has an incomplete contact closure")
    seen = set()
    for removal in removals:
        if (type(removal) is not list or len(removal) != 3 or removal[0] not in CORTICAL_ROLES or removal[1] not in CORTICAL_ROLES
                or type(removal[2]) is not int or not 0 <= removal[2] < 1 << 64 or tuple(removal) in seen):
            raise ValueError("Ultra refinement receipt has invalid stable contact identities")
        seen.add(tuple(removal))
    empirical, algebraic = receipt["empiricallyProbed"], receipt["algebraicallyProtected"]
    if type(empirical) is not list or type(algebraic) is not list or receipt["allSixRolesChecked"] is not bool(empirical):
        raise ValueError("Ultra refinement empirical/algebraic coverage is ambiguous")
    for item in empirical:
        if (type(item) is not dict or set(item) != {"sourceId", "sha256", "windows", "tokens"}
                or type(item["sourceId"]) is not str or not item["sourceId"] or not _digest(item["sha256"])
                or any(type(item[name]) is not int or item[name] < 1 for name in ("windows", "tokens"))):
            raise ValueError("Ultra refinement empirical receipt lacks its exact source/window coverage")
    for item in algebraic:
        if (type(item) is not dict or set(item) != {"sourceId", "sha256", "coverageSha256"}
                or type(item["sourceId"]) is not str or not item["sourceId"]
                or not _digest(item["sha256"]) or not _digest(item["coverageSha256"])):
            raise ValueError("Ultra refinement algebraic receipt lacks its retained source coverage digest")


def _native(brain):
    decoder = brain.decoder
    from .ultra_connected_ownership import composite_domain
    scope = composite_domain(decoder)
    if scope is not None:
        if scope.root.decoder is not decoder:
            raise UltraNativeRefinementError("refinement must address the actual complete connected decoder")
        scope._current()
        return scope, None
    domain = decoder.__dict__.get(REGISTRY_DOMAIN)
    region = getattr(decoder, "_ultra_cortical_region", None)
    if type(domain) is not UltraRegistryDomain or type(region) is not UltraTorchCorticalRegion:
        raise UltraNativeRefinementError("refinement requires the actual explicitly constructed Ultra native brain")
    if region.__dict__.get(REGISTRY_DOMAIN) is not domain:
        raise UltraNativeRefinementError("refinement region is outside the brain's exact owned registry domain")
    return domain, region


def qualified_refinement_owner_scope(brain, head):
    """Resolve a v2 head against its unchanged actual cortical owner/pool."""
    from .ultra_connected_ownership import composite_domain
    scope = composite_domain(brain.decoder)
    if scope is None or scope.root.decoder is not brain.decoder:
        raise UltraNativeRefinementError("qualified refinement head has no actual connected native forest")
    scope._current()
    address = validate_refinement_region_address(head.get("regionAddress"), region_id=head.get("regionId"))
    for component in scope.components:
        for region in component.result.cortical_regions:
            if json.loads(scope.region_address(region)) != address: continue
            if type(region) is not UltraTorchCorticalRegion or region.owner_id != head["regionId"]:
                raise UltraNativeRefinementError("qualified refinement changed its original cortical owner")
            owners = region.projection_owners
            paged = owners[0]._paged_activity_state
            if any(owner._paged_activity_state != paged for owner in owners):
                raise UltraNativeRefinementError("qualified refinement has a partially replaced allocation family")
            if not paged: return head["brainId"]
            pool = owners[0].paged_state_pool
            if any(owner.paged_state_pool is not pool for owner in owners):
                raise UltraNativeRefinementError("qualified refinement has foreign projection page custody")
            return pool.owner_scope
    raise UltraNativeRefinementError("qualified refinement head addresses an absent original cortical region")


@contextmanager
def _refinement_entry(brain):
    """One genuine all-domain slow boundary, with admitted qualified targets."""
    authority, region = _native(brain)
    if region is not None:
        with authority.slow_transaction():
            yield authority, ((authority, region, None),)
        return
    cleanup = _Retirements()
    with ExitStack() as execution:
        for domain in authority.domains: execution.enter_context(domain.slow_transaction())
        try:
            # The registry already owns these literal addresses. Admit the
            # complete parsed target list before making another retained copy.
            size = 8192 + sum(1024 + len(authority.region_address(value).encode("utf-8")) * 12
                for component in authority.components for value in component.result.cortical_regions)
            cleanup.add(authority.resources.acquire(size, "Ultra complete qualified refinement target selection"), release=True)
            authority._current()
            targets, seen = [], set()
            for component in authority.components:
                for value in component.result.cortical_regions:
                    domain = value.__dict__.get(REGISTRY_DOMAIN)
                    address = validate_refinement_region_address(json.loads(authority.region_address(value)), region_id=value.owner_id)
                    if (type(value) is not UltraTorchCorticalRegion or type(domain) is not UltraRegistryDomain
                            or domain not in authority.domains or id(value) in seen):
                        raise UltraNativeRefinementError("qualified refinement target is not its actual original native owner")
                    seen.add(id(value)); targets.append((domain, value, address))
            if set(authority._regions) != seen:
                raise UltraNativeRefinementError("qualified refinement omitted an actual preserved cortical region")
            yield authority, tuple(targets)
        finally: cleanup.close()


def _dependencies(brain):
    """Unfinished sealed records are dependencies, not discarded inactivity."""
    _guard(brain)
    for owner in (brain, getattr(brain, "trainer", None), getattr(brain, "_distributed_trainer", None)):
        if owner is not None and any(getattr(owner, name, None) is not None for name in
                ("_active_distributed_record_window", "_distributed_record_window_cursor")):
            raise _pause("connectivity refinement waits for the current distributed source record", "ultra-refinement-dependency")
    if getattr(brain, "ingestion_checkpoints", {}):
        raise _pause("connectivity refinement retains the unfinished checksum-sealed source record for retry", "ultra-refinement-dependency")
    seal = getattr(brain, "distributed_training_seal", None)
    if seal is not None:
        from .distributed_seal import validate_distributed_training_seal
        seal = validate_distributed_training_seal(seal)
        if any("recordWindow" in cursor or cursor["epoch"] < seal["epochsRequested"] for cursor in seal["rankCursors"]):
            raise _pause("connectivity refinement waits for retained distributed coverage", "ultra-refinement-dependency")


def _frontier(brain):
    return {"conversation": brain.conversation.summary(),
        "sources": [{name: value.get(name) for name in ("id", "content_hash", "source_identity", "transaction_id",
            "coverage", "completionReceipt", "raw_text_retained")} for value in getattr(brain, "training_sources", ())],
        "pendingChatJobs": copy.deepcopy(getattr(brain, "pending_chat_slow_learning", [])),
        "completedChatJobs": list(getattr(brain, "completed_chat_slow_learning", [])),
        "ingestion": copy.deepcopy(getattr(brain, "ingestion_checkpoints", {})),
        "distributed": copy.deepcopy(getattr(brain, "distributed_training_seal", None)),
        "connectedExecutions": copy.deepcopy(getattr(brain, "connected_executions", None)),
        "connectedPendingIngestions": copy.deepcopy(getattr(brain, "connected_pending_ingestions", None)),
        "context": copy.deepcopy(getattr(brain, "current_context", None)),
        "recentTokenContextSha256": _sha(getattr(brain, "recent_token_context", [])),
        "exactActivityRetained": True, "inactiveGenerationRebind": "monotonic-domain-and-learned-epoch"}


@contextmanager
def _message_entry(brain, domain, sequence):
    ledger = brain.conversation
    row = ledger.connection.execute("SELECT length(payload_json) FROM entries WHERE sequence=? AND kind='message'", (sequence,)).fetchone()
    if row is None: raise UltraNativeRefinementError("retained conversation source disappeared")
    lease = domain.resources.acquire(8192 + int(row[0]) * 12, "Ultra bounded retained conversation source materialization")
    cleanup = _Retirements(); cleanup.add(lease, release=True)
    try:
        entries = ledger.page(before_sequence=sequence + 1, limit=1, kinds=("message",))
        if len(entries) != 1 or entries[0]["sequence"] != sequence:
            raise UltraNativeRefinementError("retained message changed at its exact source sequence")
        yield entries[0]
    finally: cleanup.close()


def _sources(brain, domain):
    sources, details = [], []
    before = None
    while True:
        query = "SELECT sequence FROM entries WHERE kind='message'" + (" AND sequence<?" if before is not None else "") + " ORDER BY sequence DESC LIMIT 1"
        row = brain.conversation.connection.execute(query, () if before is None else (before,)).fetchone()
        if row is None: break
        before = int(row[0])
        with _message_entry(brain, domain, before) as entry:
            payload = entry["payload"]
            identifier, text = str(payload.get("id", "")), str(payload.get("content", ""))
            if not identifier: raise UltraNativeRefinementError("retained message lacks its authoritative identity")
            reference = brain.conversation.entry_reference("message", identifier)
            if (reference is None or reference["sequence"] != before or reference["sourceDigest"] != entry["payloadSha256"]
                    or reference["rowDigest"] != entry["rowSha256"]):
                raise UltraNativeRefinementError("retained source row is not authenticated by its ledger reference")
            digest = hashlib.sha256(text.encode()).hexdigest()
            detail = {"sourceId": "message:" + identifier, "sequence": before, "messageId": identifier,
                "sha256": digest, "payloadSha256": entry["payloadSha256"], "rowSha256": entry["rowSha256"],
                "sourceReference": reference,
                "mode": "empirical" if text else "algebraic-current-function"}
            sources.append(UltraNativeRetentionSource(detail["sourceId"], digest, detail["mode"], _sha(detail)))
            details.append(detail)
    for source in getattr(brain, "training_sources", ()):
        receipt = source.get("completionReceipt")
        digest, identity = source.get("content_hash"), source.get("id")
        coverage = source.get("coverage")
        if (type(receipt) is not dict or receipt.get("format") != "omni-completed-ingestion"
                or receipt.get("formatVersion") != 1 or receipt.get("sourceId") != identity
                or receipt.get("contentHash") != digest or not _digest(digest)
                or type(coverage) is not dict or coverage.get("complete") is not True
                or receipt.get("coverage") != coverage or source.get("raw_text_retained") is not False):
            raise UltraNativeRefinementError("completed source lacks exact hash and complete retained coverage evidence")
        detail = {"sourceId": "ingestion:" + str(identity), "sha256": digest,
            "mode": "algebraic-current-function", "completionReceipt": copy.deepcopy(receipt),
            "rawSourceEmpiricallyReplayed": False}
        sources.append(UltraNativeRetentionSource(detail["sourceId"], digest, detail["mode"], _sha(detail)))
        details.append(detail)
    if len({source.source_id for source in sources}) != len(sources):
        raise UltraNativeRefinementError("retained source identities collide")
    return tuple(sources), details


def _evaluate(brain, domain, details):
    lookup = {detail["sourceId"]: detail for detail in details}
    def evaluate(source):
        detail = lookup[source.source_id]
        with _message_entry(brain, domain, detail["sequence"]) as entry:
            text = str(entry["payload"].get("content", ""))
            if (entry["payloadSha256"] != detail["payloadSha256"] or entry["rowSha256"] != detail["rowSha256"]
                    or hashlib.sha256(text.encode()).hexdigest() != source.source_sha256):
                raise UltraNativeRefinementError("native retention source bytes changed")
            modes = tuple((module, module.training) for root in (brain.decoder, brain.memory_bridge, brain.idea_adapter, brain.liquid)
                for module in root.modules())
            try:
                # This is the existing actual source evaluator, including its
                # memory cue, blocks/workspace/expert path and native cortex.
                with torch.no_grad(): brain._evaluate_experience(text, brain.memory.vector_for_text(text))
            finally:
                for module, mode in modes: module.training = mode
    return evaluate


def _store(brain, domain, region, *, region_address=None):
    scope = region.projection_owners[0].paged_state_pool.owner_scope if region.projection_owners[0]._paged_activity_state else str(brain.brain_id)
    relative = _DIRECTORY if region_address is None else refinement_store_path(region_address)
    if region_address is not None:
        # Store creates its leaf namespace; the fixed intermediate container
        # needs descriptor-anchored creation and must never follow a link.
        with _Directory.root(Path(brain.engine_path)) as engine:
            try: container = engine.child(_DIRECTORY, create=True)
            except FileExistsError: container = engine.child(_DIRECTORY)
            container.close()
    return UltraStateStore(Path(brain.engine_path) / relative, scope,
        reserve=lambda size, purpose: _store_reservation(domain, size, purpose),
        reserve_spill=brain.resource_policy.reserve_spill)


@contextmanager
def _store_reservation(domain, size, purpose):
    cleanup = _Retirements()
    cleanup.add(domain.resources.acquire(size, purpose), release=True)
    try: yield
    finally: cleanup.close()


def _next(store):
    pointer = store.current_pointer()
    return 0 if pointer is None else pointer.revision + 1


def _save_region(region, store):
    with captured_region(region, store.owner_scope, _next(store)) as (state, digest):
        try: pointer = store.save(neural._stream_paged_leaves(state, store.chunk_bytes), state["revision"])
        except UltraStateCommitUncertain as error: pointer = error.pointer
        return pointer, digest


def _publish(brain, domain, region, store, pointer, *, expected_sha, target_sha, new_head, evidence_check,
        advance_retirement=None, recover_advance=None):
    """Stage all typed owners, then publish neural/head/domain fields together."""
    closure = neural._inspect(region)
    cleanup, staged, recurrences, controls, partial = _Retirements(), [], [], [], []
    committed, failure, issued_advance = False, None, None
    try:
        from .ultra_connected_ownership import composite_domain
        if composite_domain(brain.decoder) is None:
            qualified = nullcontext(None)
        else:
            from .ultra_qualified_refinement import qualified_refinement_revision
            if type(advance_retirement) is not _Retirements:
                raise UltraNativeRefinementError("qualified refinement needs its actual operation retirement owner")
            qualified = qualified_refinement_revision(brain.decoder, domain, region,
                advance=recover_advance, expected_sha=expected_sha, target_sha=target_sha)
        with qualified as revisions, neural._execution(closure, "restore"), neural._locked(closure):
            before, identity, old_head = integrity_signature(closure), closure.identity(), copy.deepcopy(brain.__dict__.get("ultra_refinement_head"))
            with neural._fenced(closure) as capabilities:
                size = neural.UltraNativeNeuralState._size(closure) * 8 + store.metadata_budget_bytes * 32 + store.chunk_bytes * 4
                cleanup.add(domain.resources.acquire(size, "Ultra complete recoverable refinement publication staging"), release=True)
                current = neural._capture(closure, store.owner_scope, 0, capabilities, partial)
                if state_sha256(current) != expected_sha: raise UltraNativeRefinementError("refinement would overwrite newer neural work")
                state = store.load(pointer, lazy=True)
                neural._validate_snapshot(state, closure, store.owner_scope, pointer.revision)
                projection._byte_inventory(state, store, pointer)
                if state_sha256(state) != target_sha: raise UltraNativeRefinementError("refinement recovery state differs from its sealed head")
                activity = neural._prepare(closure, state, staged, recurrences, controls)
                if (integrity_signature(closure) != before or neural._inspect(region).identity() != identity
                        or brain.__dict__.get("ultra_refinement_head") != old_head or evidence_check() is not True):
                    raise UltraNativeRefinementError("refinement source/dependency/canonical state changed before promotion")
                plan = neural._publication_plan(closure, staged, recurrences, activity, controls)
                epoch = domain._mutation_revision
                if epoch >= (1 << 63) - 1: raise UltraNativeRefinementError("refinement topology epoch exhausted")
                if revisions is not None: revisions.validate()
                try:
                    plan.apply()
                    domain.__dict__["_mutation_revision"] = epoch + 1
                    if revisions is not None: revisions.apply()
                    brain.__dict__["ultra_refinement_head"] = new_head
                    if revisions is not None and recover_advance is None:
                        issued_advance = revisions.advance_receipt(before_sha256=expected_sha, after_sha256=target_sha)
                        # Retain before any staged-owner cleanup/ACK can fail;
                        # an unreturned local receipt must never lose its charge.
                        advance_retirement.add(issued_advance)
                except BaseException:
                    plan.rollback(); domain.__dict__["_mutation_revision"] = epoch
                    if revisions is not None: revisions.rollback()
                    brain.__dict__["ultra_refinement_head"] = old_head
                    raise
                committed = True
    except BaseException as error:
        failure = error
        raise
    finally:
        # The staged objects now own either unpublished candidates or exactly
        # the old published states. Never undo a committed swap on cleanup.
        cleanup.add(_SnapshotReaders(partial))
        for owner in (*staged, *recurrences, *controls): cleanup.add(owner)
        cleanup.close(committed=committed, operation_error=failure)
    return issued_advance


def _committed_head(brain, head):
    try:
        path = Path(brain.engine_path) / "brain.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        return value.get("ultra_refinement_head") == head
    except (OSError, ValueError, TypeError): return False


def _refine(brain, *, cancel_check=None):
    _dependencies(brain)
    cleanup, candidate, store = _Retirements(), None, None
    try:
        with _refinement_entry(brain) as (_authority, targets):
            _dependencies(brain)
            removals, region_address = (), None
            for domain, region, region_address in targets:
                removals = discover_redundant_contacts(region)
                if removals: break
            if not removals: return {"refined": False, "reason": "no-credit-free-exact-redundancy", "agePruning": False}
            summary = brain.conversation.summary()
            count = int(summary["messageCount"]) + len(getattr(brain, "training_sources", ()))
            metadata = sum(_metadata_bytes(getattr(brain, name, None)) for name in ("training_sources",
                "pending_chat_slow_learning", "completed_chat_slow_learning", "current_context", "recent_token_context"))
            cleanup.add(domain.resources.acquire(65536 + count * 16384 + metadata,
                "Ultra complete retained source coverage and dependency metadata"), release=True)
            frontier = _frontier(brain); frontier_sha = _sha(frontier)
            sources, details = _sources(brain, domain)
            by_id = {detail["sourceId"]: detail for detail in details}
            def source_check(source):
                detail = by_id.get(source.source_id)
                if detail is None or _sha(detail) != source.evidence_sha256: return False
                if "messageId" in detail:
                    return brain.conversation.entry_reference("message", detail["messageId"]) == detail["sourceReference"]
                current = next((value for value in getattr(brain, "training_sources", ())
                    if "ingestion:" + str(value.get("id")) == source.source_id), None)
                return current is not None and current.get("completionReceipt") == detail["completionReceipt"]
            def check():
                _dependencies(brain)
                return _sha(_frontier(brain)) == frontier_sha
            candidate = stage_ultra_refinement(region, removals, reason="redundancy", probes=sources,
                source_check=source_check, closure_check=lambda _contact: check(),
                coverage_check=lambda _contacts, observed: check() and tuple(observed) == sources,
                cancelled=cancel_check, native_evaluator=_evaluate(brain, domain, details),
                native_scope=None if region_address is None else _authority)
            cleanup.add(candidate)
            candidate.check()
            store = _store(brain, domain, region, region_address=region_address); cleanup.add(store)
            evidence = {"format": "omni-ultra-native-refinement-evidence", "version": 1, "brainId": brain.brain_id,
                "regionId": region.owner_id, "frontier": frontier, "frontierSha256": frontier_sha,
                "retainedSources": details, "receipt": candidate.receipt()}
            if region_address is not None: evidence["regionAddress"] = region_address
            evidence_pointer = store.save(evidence, _next(store))
            before, before_sha = _save_region(region, store)
            after, after_sha = _save_region(candidate.changed, store)
            head = validate_refinement_head({"format": FORMAT, "version": 1 if region_address is None else 2, "brainId": brain.brain_id,
                "regionId": region.owner_id, "ownerScope": store.owner_scope, "operationId": str(uuid.uuid4()),
                "status": "promoted", "before": before.record(), "after": after.record(),
                "evidence": evidence_pointer.record(), "beforeSha256": before_sha, "afterSha256": after_sha,
                "receipt": candidate.receipt(), **({} if region_address is None else {"regionAddress": region_address})}, brain_id=brain.brain_id)
            old_head = copy.deepcopy(brain.__dict__.get("ultra_refinement_head"))
            candidate.check()
            advance = _publish(brain, domain, region, store, after, expected_sha=before_sha, target_sha=after_sha,
                new_head=head, evidence_check=check, advance_retirement=cleanup)
            try: brain.save()
            except BaseException as error:
                if _committed_head(brain, head):
                    return {"refined": True, "head": head, "postCommitFinalizationError": str(error)[:512]}
                _publish(brain, domain, region, store, before, expected_sha=after_sha, target_sha=before_sha,
                    new_head=old_head, evidence_check=check, advance_retirement=cleanup, recover_advance=advance)
                raise
            return {"refined": True, "head": head}
    finally: cleanup.close()


def _undo(brain):
    authority, _region = _native(brain)
    _dependencies(brain)
    cleanup = _Retirements()
    try:
        raw_head = brain.__dict__.get("ultra_refinement_head")
        cleanup.add(authority.resources.acquire(8192 + _metadata_bytes(raw_head),
            "Ultra complete recovery head validation metadata"), release=True)
        from .ultra_private_restore import refinement_head_for_brain
        head = refinement_head_for_brain(brain, raw_head)
        if head is None or head["status"] != "promoted":
            raise UltraNativeRefinementError("brain has no matching promoted recoverable refinement")
        with _refinement_entry(brain) as (_authority, targets):
            selected = next((value for value in targets if value[1].owner_id == head["regionId"] and
                (head["version"] == 1 and value[2] is None or head["version"] == 2 and value[2] == head["regionAddress"])), None)
            if selected is None:
                raise UltraNativeRefinementError("brain refinement head has another exact qualified native region")
            domain, region, region_address = selected
            _dependencies(brain)
            frontier = _sha(_frontier(brain))
            def check(): _dependencies(brain); return _sha(_frontier(brain)) == frontier
            store = _store(brain, domain, region, region_address=region_address); cleanup.add(store)
            if store.owner_scope != head["ownerScope"]: raise UltraNativeRefinementError("refinement undo belongs to another allocation")
            evidence = store.load(StatePointer.from_record(head["evidence"]))
            if evidence.get("brainId") != head["brainId"] or evidence.get("regionId") != region.owner_id:
                raise UltraNativeRefinementError("refinement evidence belongs to another learned owner")
            reverted = {**head, "status": "reverted"}
            before, after = StatePointer.from_record(head["before"]), StatePointer.from_record(head["after"])
            advance = _publish(brain, domain, region, store, before, expected_sha=head["afterSha256"], target_sha=head["beforeSha256"],
                new_head=reverted, evidence_check=check, advance_retirement=cleanup)
            try: brain.save()
            except BaseException as error:
                if _committed_head(brain, reverted):
                    return {"reverted": True, "head": reverted, "postCommitFinalizationError": str(error)[:512]}
                _publish(brain, domain, region, store, after, expected_sha=head["beforeSha256"], target_sha=head["afterSha256"],
                    new_head=head, evidence_check=check, advance_retirement=cleanup, recover_advance=advance)
                raise
            return {"reverted": True, "head": reverted}
    finally: cleanup.close()


def _drain_cleanup(brain, *, publish=True):
    """Held retirees survive failed callbacks; close may call with publish=False."""
    pending = brain.__dict__.get("_ultra_refinement_cleanup", [])
    while pending:
        owner = pending[0]
        owner.retry_cleanup() if callable(getattr(owner, "retry_cleanup", None)) else owner.close()
        pending.pop(0)
    head = brain.__dict__.get("ultra_refinement_head")
    if publish and head is not None and not _committed_head(brain, head):
        # A neural publication can commit before releasing its old-state
        # leases. After retry, finish that same head, not another refinement.
        brain.save()
    return {"pendingRetirements": len(pending)}


def _retaining(brain, operation):
    if brain.__dict__.get("_ultra_refinement_active", False):
        raise UltraNativeRefinementError("refinement cannot recursively reenter its source/recovery boundary")
    brain.__dict__["_ultra_refinement_active"] = True
    try:
        _drain_cleanup(brain)
        return operation()
    except UltraNativeRefinementCleanupError as error:
        pending = brain.__dict__.setdefault("_ultra_refinement_cleanup", [])
        if not any(owner is error.retirement_owner for owner in pending): pending.append(error.retirement_owner)
        raise
    finally: brain.__dict__["_ultra_refinement_active"] = False


def refine(brain, *, cancel_check=None):
    _native(brain)
    return _retaining(brain, lambda: _refine(brain, cancel_check=cancel_check))


def undo(brain):
    _native(brain)
    return _retaining(brain, lambda: _undo(brain))


def retry_cleanup(brain, *, publish=True):
    if brain.__dict__.get("_ultra_refinement_active", False):
        raise UltraNativeRefinementError("cannot recursively retry an active refinement boundary")
    brain.__dict__["_ultra_refinement_active"] = True
    try: return _drain_cleanup(brain, publish=publish)
    finally: brain.__dict__["_ultra_refinement_active"] = False


__all__ = ["refine", "undo", "retry_cleanup", "validate_refinement_head",
    "validate_refinement_region_address", "refinement_store_path"]
