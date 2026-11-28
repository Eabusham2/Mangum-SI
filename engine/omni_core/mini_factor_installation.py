"""Cold, same-owner installation of an independently evaluated Mini edit.

The Root alone selects the new immutable MSS/catalog. The live SQL owners
are never copied, exchanged or deleted. This module does not construct a
brain, and the generic warm promotion/rollback RPC remains disabled.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import tempfile

import torch

from .basic_evolution_checkpoint import _copy_immutable
from .bounded_tensor_io import BoundedTensorFile
from .brain_lease import BrainOwnerLease
from .evolution import EVALUATOR_VERSION, _architecture_signature, _benchmark_payload, _geometry_holdout_checks, _json_sha256
from .execution_checkpoint import ExecutionCheckpointStore
from .joint_generation import _fsync_directory
from .mini_evolution_checkpoint import is_mini_evolution_checkpoint, selected_mini_evolution_state
from .mini_factor_candidate import JOURNAL, NATIVE_FORMAT, _hash, validate_mini_factor_patch
from .mini_snapshot_transport import _check_sqlite_selection
from .offload import DurableReplayBuffer, ResourcePolicy
from .paired_geometry_statistics import paired_improvement_statistics
from .persistence import _file_sha256, atomic_write_json, read_json
from .registered_geometry_holdouts import load_registered_geometry_holdouts
from .unlearning_fence import require_snapshot_source_fence


_OPERATION = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_CANDIDATE = re.compile(r"[a-f0-9]{32}\Z")
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_SELECTION = "omni-mini-factor-install-selection"
_ATTEMPT = "omni-mini-factor-install-attempt"
_RESULT = "omni-mini-factor-installation"
_CHECKS = {"integrity", "architectureCompatible", "resources", "miniPackedIntegrity", "objectiveNonRegression",
    "capabilityRetention", "neuralRetention", "changed", "directPatchCompleted", "heldOutToken", "heldOutModality",
    "heldOutTool", "heldOutResources", "statisticallySupportedImprovement"}
_DATABASES = ("conversation.sqlite3", "state/replay.sqlite3", "state/working-memory.sqlite3")
_STREAMS = ("_mini_packed_weights", "_mini_fp32_masters", "_mini_packed_bias")


class MiniFactorInstallationUncertain(RuntimeError):
    """A possibly selected Root must be reconciled with its original operation."""


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini factor installation stopped before Root publication")


def _valid(pattern, value):
    return type(value) is str and pattern.fullmatch(value) is not None


def _directory(path):
    path = Path(path)
    if not path.is_dir() or path.is_symlink() or path.resolve(strict=True) != path:
        raise ValueError("Mini factor installation requires an unlinked owned directory")
    return path


def _file(base, relative):
    from .mini_creation_origin import _owned_file

    return _owned_file(_directory(base), relative)


def _document(base, relative, policy, *, expected=None, limit=16 * 1024 * 1024):
    path = _file(base, relative)
    before = path.stat(follow_symlinks=False)
    if not 0 < before.st_size <= limit:
        raise ValueError("Mini factor installation metadata is outside its admitted extent")
    with policy.reserve_ram(65536 + 10 * before.st_size, "Mini factor installation metadata"):
        with path.open("rb") as handle:
            raw = handle.read(before.st_size + 1)
        stamp = sha256(raw).hexdigest()
        identity = lambda info: (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        if len(raw) != before.st_size or identity(path.lstat()) != identity(before) or expected is not None and stamp != expected:
            raise ValueError("Mini factor installation metadata source changed")
        def pairs(items):
            mapping = dict(items)
            if len(mapping) != len(items):
                raise ValueError("Mini factor installation metadata has duplicate fields")
            return mapping
        body = json.loads(raw.decode("utf-8", errors="strict"), object_pairs_hook=pairs)
        if type(body) is not dict:
            raise ValueError("Mini factor installation metadata is not an object")
    return body, stamp


def _scope(storage, brain_id, candidate_id, operation_id, operation, policy):
    storage = _directory(storage)
    if (type(policy) is not ResourcePolicy or not _valid(_ID, brain_id) or storage.name != brain_id
            or not _valid(_CANDIDATE, candidate_id) or not _valid(_OPERATION, operation_id) or operation not in ("promote", "rollback")):
        raise ValueError("Invalid exact Mini factor installation scope")
    engine = _directory(storage / "engine")
    directory = _directory(engine / "candidates" / candidate_id)
    return engine, directory


def _no_execution(engine, brain_id, metadata, policy):
    selected = ExecutionCheckpointStore(engine, brain_id, policy=policy).current()
    if (selected is not None and selected.get("status") == "suspended" or metadata.get("connectedExecution") is not None
            or metadata.get("connected_regions") is not None or metadata.get("nap_memory") is not None
            or metadata.get("idle_speech") is not None or metadata.get("ultra_idle_speech") is not None
            or metadata.get("ingestion_checkpoints") or os.path.lexists(engine / "state" / "scratch.json")):
        raise ValueError("Finish or Stop the original retained work before replacing Mini factors")


def _actual_state(engine, brain_id, policy):
    metadata, raw_sha = _document(engine, "brain.json", policy)
    if metadata.get("brain_id") != brain_id or not is_mini_evolution_checkpoint(engine):
        raise ValueError("Mini factor installation requires the same solo native format-8 owner")
    from .mini_primary_kv_load_authority import requests_primary_kv
    if requests_primary_kv(None, metadata["config"]):
        raise ValueError("Mini factor installation does not substitute a disk-backed primary KV owner")
    require_snapshot_source_fence(brain_id, metadata, engine)
    _no_execution(engine, brain_id, metadata, policy)
    roles, state, parameter = selected_mini_evolution_state(engine)
    generation, _ = _document(engine, "state/" + metadata["mutable_state"]["generationManifest"], policy,
                              expected=metadata["mutable_state"]["generationManifestSha256"])
    if _file_sha256(_file(engine, "brain.json")) != raw_sha or not all(_valid(_DIGEST, value) for value in (state, parameter)):
        raise ValueError("Mini exact selected installation state changed")
    return {"metadata": metadata, "rootSha256": raw_sha, "stateChecksum": state, "parameterChecksum": parameter,
        "roles": dict((role[:-1], path) for path, role in roles), "generation": generation}


def _header(path, policy):
    with path.open("rb") as data:
        prefix = data.read(8)
    if len(prefix) != 8:
        raise ValueError("Mini factor installation lost its native tensor index")
    size, = struct.unpack("<Q", prefix)
    if not 0 < size <= min(100_000_000, path.stat().st_size - 8):
        raise ValueError("Mini factor installation tensor index is invalid")
    return policy.reserve_ram(8 * size + 4 * 65536, "Mini factor installation native tensor indexes")


def _native_core(path, target, policy, cancelled):
    learned = sha256(b"omni-mini-application-learned-factors-1\0")
    non_target = sha256(b"omni-mini-untouched-owners-v1\0")
    target_stamps = None
    with _header(path, policy):
        reader = BoundedTensorFile(path, chunk_bytes=65536)
        header = reader.metadata
        if set(header) != {"format", "plan", "owners", "controls"} or header["format"] != "omni-mini-native-host-1" or not _valid(_DIGEST, header["plan"]):
            raise ValueError("Mini factor installation requires the actual native host index")
        owners, controls = json.loads(header["owners"]), json.loads(header["controls"])
        if type(owners) is not dict or type(controls) is not dict or not owners or "memory_topology" not in controls:
            raise ValueError("Mini factor installation lost its native learned or control inventory")
        covered = set()

        def verify(name, expected):
            _check(cancelled)
            if name in covered or name not in reader.specs or not _valid(_DIGEST, expected):
                raise ValueError("Mini factor installation tensor stream is not uniquely owned")
            digest = sha256()
            for block in reader.chunks(name):
                _check(cancelled)
                digest.update(block.reshape(-1).view(torch.uint8).numpy().tobytes())
            if digest.hexdigest() != expected:
                raise ValueError("Mini factor installation tensor does not match its sealed bytes")
            covered.add(name)

        for name, owner in sorted(owners.items()):
            if (type(owner) is not list or len(owner) != 2 or type(owner[0]) is not int or not 0 <= owner[0] < 1 << 63
                    or type(owner[1]) is not list):
                raise ValueError("Mini factor installation owner revision or stream census is invalid")
            base = name if name.startswith("memory.") else "forest." + name
            if base.endswith(".bias_values.owner"):
                base = base[:-len(".bias_values.owner")] + ".bias_owner"
            prefixes = [prefix for prefix in (base + ".", base + ".owner.") if any(
                prefix + field in reader.specs for field in ("_mini_packed_weights", "_mini_fp16_values"))]
            if len(prefixes) != 1:
                raise ValueError("Mini factor installation cannot locate its original owner streams")
            prefix = prefixes[0]
            packed = prefix + _STREAMS[0] in reader.specs
            keys = (_STREAMS if prefix + _STREAMS[2] in reader.specs else _STREAMS[:2]) if packed else ("_mini_fp16_values", _STREAMS[1])
            if len(keys) != len(owner[1]):
                raise ValueError("Mini factor installation owner seal has another extent")
            stamps = list(zip(keys, owner[1], strict=True))
            for key, expected in stamps:
                verify(prefix + key, expected)
            learned.update(json.dumps([name, owner[1]], separators=(",", ":")).encode("utf-8"))
            if "mini." + name == target and packed:
                target_stamps = {"revision": owner[0], "streams": dict(stamps)}
            else:
                non_target.update(_hash([name, owner[0], stamps]).encode("ascii"))
        for name, expected in controls.items():
            verify(name, expected)
        if covered != set(reader.specs) or target_stamps is None:
            raise ValueError("Mini factor installation cannot omit/substitute a learned stream")
    return learned.hexdigest(), non_target.hexdigest(), target_stamps, (header["plan"], controls)


def _proof(engine, directory, brain_id, candidate_id, policy, cancelled):
    record, record_sha = _document(directory, "candidate.json", policy)
    if (record.get("id") != candidate_id or record.get("kind") != "neural-evolution" or record.get("nativeFormat") != NATIVE_FORMAT
            or record.get("candidateType") != "weights" or record.get("promotionAvailable") is not False
            or record.get("directPatchCompleted") is not True
            or any(not _valid(_DIGEST, record.get(name)) for name in ("baselineManifestSha256", "evaluationFileSha256", "benchmarkSha256"))):
        raise ValueError("Mini installation requires one genuine completed isolated factor edit")
    baselines = _directory(engine / "evolution-baselines")
    baseline, baseline_sha = _document(baselines, candidate_id + ".json", policy, expected=record["baselineManifestSha256"])
    evaluation, evaluation_sha = _document(baselines, candidate_id + ".evaluation.json", policy, expected=record["evaluationFileSha256"])
    checks = evaluation.get("checks")
    if (baseline.get("format") != "omni-neural-evolution-baseline" or baseline.get("version") != 1
            or baseline.get("brainId") != brain_id or baseline.get("candidateId") != candidate_id
            or baseline.get("architectureMutation") is not None or baseline.get("benchmarkSha256") != record["benchmarkSha256"]
            or _json_sha256(_benchmark_payload(baseline)) != baseline["benchmarkSha256"] or baseline.get("evaluator") != EVALUATOR_VERSION
            or _file_sha256(_file(baselines, candidate_id + ".safetensors")) != baseline.get("anchorTensorSha256")
            or evaluation != record.get("evaluation") or evaluation.get("evaluator") != EVALUATOR_VERSION
            or evaluation.get("benchmarkSha256") != baseline["benchmarkSha256"] or evaluation.get("passed") is not True
            or evaluation.get("promotionAvailable") is not False or type(checks) is not dict or not _CHECKS <= checks.keys()
            or any(value is not True for value in checks.values())
            or _json_sha256({key: value for key, value in evaluation.items() if key != "evaluationSha256"}) != evaluation.get("evaluationSha256")):
        raise ValueError("Mini installation lost its immutable passing paired evaluation")
    parent_engine, candidate_engine = _directory(directory / "stable"), _directory(directory / "model" / "engine")
    parent, candidate = (_actual_state(path, brain_id, policy) for path in (parent_engine, candidate_engine))
    for side, name in ((parent, "parent"), (candidate, "candidate")):
        for key, suffix in (("rootSha256", "MetadataSha256"), ("stateChecksum", "StateChecksum"), ("parameterChecksum", "ParameterChecksum")):
            if record.get(name + suffix) != side[key] or (baseline if name == "parent" else evaluation).get(name + suffix, record.get(name + suffix)) != side[key]:
                raise ValueError("Mini factor installation differs from the measured parent/candidate state")
    if (parent["metadata"]["config"] != candidate["metadata"]["config"] or parent["parameterChecksum"] == candidate["parameterChecksum"]
            or parent["generation"]["replay"] != candidate["generation"]["replay"]
            or baseline.get("architecture") != evaluation.get("architecture")
            or _architecture_signature(parent_engine) != baseline["architecture"]
            or _architecture_signature(candidate_engine) != evaluation["architecture"]):
        raise ValueError("Mini installation would alter its exact existing architecture or replay")
    registered = load_registered_geometry_holdouts(candidate_engine, cancelled=cancelled)
    if registered["benchmarkSha256"] != baseline["geometryHoldouts"]["benchmarkSha256"]:
        raise ValueError("Mini installation's protected saved holdouts changed")
    observed = paired_improvement_statistics(_file(baselines, candidate_id + ".paired-baseline.jsonl"),
        _file(baselines, candidate_id + ".paired-candidate.jsonl"), baseline["geometryHoldouts"]["pairedScores"],
        evaluation["geometryHoldouts"]["pairedScores"], objectives=baseline["objectives"])
    if (observed != evaluation.get("pairedStatistics") or observed["passed"] is not True
            or not all(_geometry_holdout_checks(baseline["geometryHoldouts"], evaluation["geometryHoldouts"], statistics=observed).values())):
        raise ValueError("Mini installation lacks actual paired benefit/retention")
    patch = validate_mini_factor_patch(baseline.get("weightPatch"), brain_id)
    receipt = record.get("weightPatchReceipt", {})
    journal, journal_sha = _document(directory, JOURNAL, policy, expected=receipt.get("journalSha256"), limit=65536)
    admission = baseline.get("weightPatchAdmission", {})
    packed_audit = evaluation.get("miniPackedAudit", {})
    if (patch["baseParameterChecksum"] != parent["parameterChecksum"] or _hash(patch) != baseline.get("weightPatchSha256")
            or admission.get("patchSha256") != _hash(patch) or admission.get("parentRootSha256") != parent["rootSha256"]
            or receipt != {"format": "omni-mini-factor-edit-receipt", "version": 1, "completed": True,
                           "changedFactors": len(patch["edits"]), "journalSha256": journal_sha,
                           "candidateParameterChecksum": candidate["parameterChecksum"], "promotionAvailable": False}
            or packed_audit.get("journalSha256") != journal_sha or packed_audit.get("originalMastersMatchPacked") is not True
            or packed_audit.get("format") != "omni-mini-packed-factor-audit" or packed_audit.get("coverage") != 1 or packed_audit.get("violations") != []):
        raise ValueError("Mini factor installation lost the verified isolated edit receipt")
    before, before_else, before_target, before_controls = _native_core(parent["roles"]["core"], patch["target"], policy, cancelled)
    after, after_else, after_target, after_controls = _native_core(candidate["roles"]["core"], patch["target"], policy, cancelled)
    expected_journal = {"format": "omni-mini-factor-edit-journal", "version": 1, "candidateId": candidate_id, "brainId": brain_id,
        "patchSha256": _hash(patch), "baseParameterChecksum": before, "candidateParameterChecksum": after,
        "parentRootSha256": parent["rootSha256"], "target": patch["target"], "edits": patch["edits"],
        "ownerBefore": before_target, "ownerAfter": after_target, "nonTargetSha256": before_else}
    if (journal != expected_journal or before != parent["parameterChecksum"] or after != candidate["parameterChecksum"]
            or before_else != after_else or before_else != admission.get("nonTargetSha256") or before_controls != after_controls
            or before_target != admission.get("ownerBefore") or after_target["revision"] != before_target["revision"] + 1
            or all(before_target["streams"].get(key) == after_target["streams"].get(key) for key in (_STREAMS[0], _STREAMS[2]))):
        raise ValueError("Mini installation found changed unrelated encoded data or no real changed packed factor")
    return {"record": record, "recordSha256": record_sha, "baselineSha256": baseline_sha, "evaluationFileSha256": evaluation_sha,
        "evaluationSha256": evaluation["evaluationSha256"], "factorJournalSha256": journal_sha, "parent": parent, "candidate": candidate,
        "parentEngine": parent_engine, "candidateEngine": candidate_engine}


def _lineage(state):
    return {key: state[key] for key in ("rootSha256", "stateChecksum", "parameterChecksum")}


def _selection(brain_id, candidate_id, operation_id, operation, proof):
    before, after = (proof["parent"], proof["candidate"]) if operation == "promote" else (proof["candidate"], proof["parent"])
    body = {"format": _SELECTION, "version": 1, "brainId": brain_id, "candidateId": candidate_id, "operationId": operation_id,
        "operation": operation, "before": _lineage(before), "after": _lineage(after),
        **{name: proof[name] for name in ("recordSha256", "baselineSha256", "evaluationFileSha256", "evaluationSha256", "factorJournalSha256")}}
    return {**body, "selectionSha256": _hash(body)}


def _checked_selection(value):
    if type(value) is not dict:
        raise ValueError("Mini installation selection must be the exact native selection receipt")
    fields = {"format", "version", "brainId", "candidateId", "operationId", "operation", "before", "after", "recordSha256",
              "baselineSha256", "evaluationFileSha256", "evaluationSha256", "factorJournalSha256", "selectionSha256"}
    if (value.keys() != fields or value["format"] != _SELECTION or type(value["version"]) is not int or value["version"] != 1
            or any(not _valid(_DIGEST, value[key]) for key in fields if key.endswith("Sha256"))
            or _hash({key: item for key, item in value.items() if key != "selectionSha256"}) != value["selectionSha256"]):
        raise ValueError("Mini installation selection lost its exact immutable identity")
    for key in ("before", "after"):
        side = value[key]
        if (type(side) is not dict or side.keys() != {"rootSha256", "stateChecksum", "parameterChecksum"}
                or any(not _valid(_DIGEST, item) for item in side.values())):
            raise ValueError("Mini installation selection has another exact Root lineage")
    return value


def _record_required(engine, directory, proof, selection, policy):
    record = proof["record"]
    if selection["operation"] == "promote":
        if record.get("status") != "evaluated":
            raise ValueError("Mini factor promotion requires the passing candidate in its exact evaluated state")
    else:
        installed = record.get("miniFactorPromotion")
        if (record.get("status") != "promoted" or type(installed) is not dict
                or installed.get("format") != _RESULT or installed.get("version") != 1 or installed.get("operation") != "promote"
                or installed.get("brainId") != selection["brainId"] or installed.get("candidateId") != selection["candidateId"]
                or installed.get("evaluationSha256") != selection["evaluationSha256"] or installed.get("committed") is not True
                or installed.get("before") != selection["after"] or installed.get("after") != selection["before"]
                or record.get("promotedStateChecksum") != selection["before"]["stateChecksum"]
                or record.get("promotedMetadataSha256") != selection["before"]["rootSha256"]
                or not _valid(_OPERATION, installed.get("operationId")) or not _valid(_DIGEST, installed.get("intentSha256"))
                or _hash({key: value for key, value in installed.items() if key != "receiptSha256"}) != installed.get("receiptSha256")):
            raise ValueError("Mini rollback requires the exact acknowledged installed factor candidate")
        attempt, _ = _document(directory, "mini-factor-install-" + installed["operationId"] + ".json", policy, limit=65536)
        original = _checked_selection(attempt.get("selection"))
        if (attempt != {"format": _ATTEMPT, "version": 1, "intentSha256": installed["intentSha256"], "selection": original}
                or _receipt(original, installed["intentSha256"]) != installed):
            raise ValueError("Mini rollback lost its original cold promotion custody")
        _original_intent(engine, original, installed["intentSha256"], policy)


def _databases(engine, before, after, policy):
    from .mini_snapshot_transport import _database

    # Revalidate retained SQL data against BOTH the old and prospective Roots;
    # keep every original database inode. Do not let the next stock Load
    # implicitly truncate an uncommitted replay suffix on this operation's behalf.
    for relative in _DATABASES:
        _database(engine, relative)
    for state in (before, after):
        _check_sqlite_selection(engine, state["metadata"])
    if before["generation"]["replay"] != after["generation"]["replay"]:
        raise ValueError("Mini factor install cannot replace the original replay frontier")
    replay = DurableReplayBuffer(_file(engine, "state/replay.sqlite3"), policy, read_only=True).verify_checkpoint(before["generation"]["replay"])
    if replay["pendingExamples"]:
        raise ValueError("Mini factor installation waits for the exact pending replay suffix")


def _unchanged_shell(parent, candidate):
    left, right = parent["metadata"], candidate["metadata"]
    protected = ("created_at", "config", "counters", "expert_count", "substrate", "attention_overlay",
        "conversation", "recent_token_context", "recent_token_activity", "current_context", "fresh_attention_boundary",
        "training_sources", "accepted_chat_inputs", "completed_chat_turns", "completed_chat_slow_learning", "pending_chat_slow_learning",
        "ingestion_checkpoints", "ingestion_joint_generation", "completed_ingestions", "distributed_training_seal",
        "teach_fact_receipts", "app_observation_frontier", "sparse_transfer_head", "ground_up_training_manifest",
        "geometry_holdout_registration", "unlearningSourceFence", "whole_brain_catalog_lineage")
    if (any(left.get(key) != right.get(key) for key in protected)
            or any(parent["generation"]["roles"][role] != candidate["generation"]["roles"][role] for role in ("plasticity", "optimizer"))):
        raise ValueError("Mini factor candidate changed unrelated persisted state")


def prepare_mini_factor_selection(storage, brain_id, candidate_id, operation_id, operation, *, policy, cancelled=None):
    """Pure saved-state preparation; this issues DATA, never permission."""
    engine, directory = _scope(storage, brain_id, candidate_id, operation_id, operation, policy)
    proof = _proof(engine, directory, brain_id, candidate_id, policy, cancelled)
    selected = _selection(brain_id, candidate_id, operation_id, operation, proof)
    _record_required(engine, directory, proof, selected, policy)
    _unchanged_shell(proof["parent"], proof["candidate"])
    current = _actual_state(engine, brain_id, policy)
    if _lineage(current) != selected["before"]:
        raise ValueError("Mini factor installation is stale; the original selected Root is no longer current")
    after = proof["candidate"] if operation == "promote" else proof["parent"]
    _databases(engine, current, after, policy)
    _check(cancelled)
    return selected


def _live_tensor_role(path, values, policy, cancelled):
    from .chat_finalization import _ReadOnlyOriginals
    from .mini_decoder_checkpoint import _digest

    with _header(path, policy), _ReadOnlyOriginals(values.values()):
        reader = BoundedTensorFile(path, chunk_bytes=65536)
        if set(values) != set(reader.specs):
            raise ValueError("Loaded Mini has unsaved tensor activity or optimizer state")
        for name, value in values.items():
            _check(cancelled)
            spec = reader.specs[name]
            if value.device.type != "cpu" or value.dtype != spec.dtype or tuple(value.shape) != tuple(spec.shape) or not value.is_contiguous():
                raise ValueError("Loaded Mini tensor state differs from its original selected geometry")
            digest = sha256()
            for block in reader.chunks(name):
                _check(cancelled)
                digest.update(block.reshape(-1).view(torch.uint8).numpy().tobytes())
            if digest.hexdigest() != _digest(value):
                raise ValueError("Loaded Mini has unsaved tensor activity or optimizer values")


def require_mini_factor_release(brain, lease, raw_selection, *, cancelled=None):
    """Prove no-save closure from real live/saved state, not a clean flag."""
    from .chat_finalization import _ReadOnlyOriginals
    from .mini_decoder_checkpoint import _controls, _digest, _owner_prefixes
    from .mini_factor_candidate import _solo
    from .mini_native_host_checkpoint import _image
    from .mini_substrate_checkpoint import encode_mini_memory_topology
    from .offload import _encode_safe_tree
    from .root_metadata_publication import _PENDING

    selected = _checked_selection(raw_selection)
    host = _solo(brain)
    if (type(lease) is not BrainOwnerLease or lease.storage_path != brain.storage_path or selected["brainId"] != brain.brain_id
            or brain.__dict__.get(_PENDING) or brain.__dict__.get("_native_execution_restore_required")
            or brain.__dict__.get("_fresh_attention_paged_clear_pending") or brain.__dict__.get("_best_work_retirements")
            or brain.working_attention_pager.status()["livePages"]):
        raise ValueError("Mini factor Unload requires its exact quiescent loaded CPU owner without pending native work")
    lease.assert_exclusive()
    policy = brain.resource_policy
    planned = prepare_mini_factor_selection(brain.storage_path, brain.brain_id, selected["candidateId"],
        selected["operationId"], selected["operation"], policy=policy, cancelled=cancelled)
    if planned != selected:
        raise ValueError("Mini factor Unload no longer owns the exact approved saved selection")
    current = _actual_state(brain.engine_path, brain.brain_id, policy)
    saved = current["metadata"]
    if (brain.mutable_state_manifest != saved["mutable_state"] or brain.parameter_checksum() != selected["before"]["parameterChecksum"]
            or _lineage(current) != selected["before"]):
        raise ValueError("Loaded Mini learned state differs from the exact durable factor baseline; save and repropose")
    if not brain.memory._operation.acquire(blocking=False):
        raise ValueError("Mini factor Unload cannot release an active associative-memory owner")
    try:
        with brain.core_pager._lock:
            if brain.memory._pending is not None:
                raise ValueError("Mini factor Unload cannot discard tentative associative learning")
            core = current["roles"]["core"]
            with _header(core, policy):
                expected = json.loads(BoundedTensorFile(core, chunk_bytes=65536).metadata["controls"])
            topology = encode_mini_memory_topology(brain.memory)
            with policy.reserve_ram(131072 + 4 * len(topology) + 2048 * len(expected), "Mini no-save original native controls"):
                # Same state-only view as the real writer; only its small
                # wrapper/metadata is constructed, never any learned owner.
                image = _image(host, torch.frombuffer(bytearray(topology), dtype=torch.uint8))
                live_controls = _controls(image.state_dict(keep_vars=True), _owner_prefixes(image, host.owners()))
                if set(live_controls) != set(expected):
                    raise ValueError("Mini factor Unload found changed native control or memory topology geometry")
                with _ReadOnlyOriginals(live_controls.values()):
                    for name, value in live_controls.items():
                        _check(cancelled)
                        if _digest(value) != expected[name]:
                            raise ValueError("Mini factor Unload would discard unsaved native controls or associative topology")
            if brain.slow_anchors or brain.slow_importance:
                raise ValueError("Mini factor Unload cannot discard a legacy slow-anchor owner")
            rows = list(brain.working_memory) + list(brain.memory_lifecycle.afterimage_vectors)
            with policy.reserve_ram(131072 + 8 * sum(value.numel() for value in rows), "Mini no-save original bounded working state"):
                plasticity = {"state.liquid": brain.liquid_state.detach()}
                if brain.working_memory:
                    plasticity["state.working_memory"] = torch.stack(brain.working_memory)
                plasticity.update(brain.memory_lifecycle.state_tensors())
                for attr, key in (("_starter_action_language_cache", "state.starter_action_language_features"),
                    ("_starter_action_internal_cache", "state.starter_action_internal_features"),
                    ("_starter_action_target_cache", "state.starter_action_targets")):
                    value = getattr(brain, attr, None)
                    if value is not None:
                        plasticity[key] = value
                _live_tensor_role(current["roles"]["plasticity"], plasticity, policy, cancelled)
            optimizer_values = {}
            definition = _encode_safe_tree(brain._optimizer.state_dict(), optimizer_values)
            if definition != current["generation"]["optimizerStructure"]:
                raise ValueError("Mini factor Unload would discard unsaved native optimizer structure")
            _live_tensor_role(current["roles"]["optimizer"], optimizer_values, policy, cancelled)
            live = brain._metadata(runtime_card_override=saved.get("runtime_card", {}))
            # Only naturally running time/diagnostics and the reader-proved
            # saved pointers are outside this logical controller comparison.
            excluded = {"activity_clock", "runtime_card", "packed_inference_sidecar", "native_execution", "files",
                        "whole_brain_catalog", "mini_application_checkpoint"}
            if (_json_sha256({key: value for key, value in live.items() if key not in excluded}) !=
                    _json_sha256({key: value for key, value in saved.items() if key not in excluded})):
                raise ValueError("Mini factor Unload would discard unsaved context or learning metadata; save and repropose")
            if (brain.parameter_checksum() != selected["before"]["parameterChecksum"]
                    or _file_sha256(_file(brain.engine_path, "brain.json")) != selected["before"]["rootSha256"]):
                raise ValueError("Mini factor Unload lost its original durable baseline")
    finally:
        brain.memory._operation.release()
    lease.assert_exclusive()
    _check(cancelled)
    return selected


def _original_intent(engine, selection, expected, policy):
    if not _valid(_DIGEST, expected):
        raise PermissionError("Mini factor installation needs the actual original Main approval intent digest")
    intent, _ = _document(engine, "operational-tool-intents/" + selection["operationId"] + ".json", policy, expected=expected, limit=65536)
    arguments = {"candidateId": selection["candidateId"], "selectionSha256": selection["selectionSha256"]}
    # The Main issuer uses this exact insertion order and the existing
    # persistAuthorizedToolIntent, after actual stock approval/revision checks.
    argument_digest = sha256(json.dumps(arguments, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
    fields = {"format", "formatVersion", "state", "id", "brainId", "requestId", "toolId", "action", "startedAt",
              "permission", "permissionRevision", "argumentKeys", "argumentSha256", "rawArgumentValuesRetained"}
    if (intent.keys() != fields or intent["format"] != "omni-authorized-tool-intent" or type(intent["formatVersion"]) is not int
            or intent["formatVersion"] != 1 or intent["state"] != "authorized-before-side-effects"
            or intent["id"] != selection["operationId"] or intent["requestId"] != selection["operationId"]
            or intent["brainId"] != selection["brainId"] or intent["toolId"] != "brain.weights" or intent["action"] != selection["operation"]
            or intent["permission"] not in ("ask", "auto", "full") or type(intent["permissionRevision"]) is not str
            or not intent["permissionRevision"] or intent["argumentKeys"] != sorted(arguments)
            or intent["argumentSha256"] != argument_digest or intent["rawArgumentValuesRetained"] is not False):
        raise PermissionError("Mini factor installation approval belongs to another exact operation or patch")


def _copy_generation(engine, source_engine, after, policy, cancelled):
    pointer, generation = after["metadata"]["mutable_state"], after["generation"]
    roles = generation["roles"]
    locations = [("state/" + pointer["generationManifest"], pointer["generationManifestSha256"]),
                 *(("state/" + item["path"], item["sha256"]) for item in roles.values())]
    policy.require_disk(sum(_file(source_engine, relative).stat().st_size for relative, _ in locations) + 65536,
                        "verified immutable Mini factor install")
    directories = {engine}

    def append(relative, stamp):
        _check(cancelled)
        source = _file(source_engine, relative)
        destination = engine / relative
        parent = engine
        for part in Path(relative).parts[:-1]:
            parent = parent / part
            if parent.is_symlink() or parent.exists() and not parent.is_dir():
                raise ValueError("Mini factor installation generation path crosses an unowned directory")
            parent.mkdir(exist_ok=True)
            directories.add(parent)
        if destination.is_symlink():
            raise ValueError("Mini factor installation cannot replace a linked immutable generation")
        _copy_immutable(source, destination, stamp)

    for relative, stamp in locations:
        append(relative, stamp)
    # Real native catalogs are owned by the exact frozen source. Stage them
    # by independent immutable copy: do not hardlink the candidate's files
    # into the live Root or change the source checkpoint directory.
    from .whole_brain_catalog import InspectionScratch, iter_catalog_files, iter_catalog_lineage_files
    with InspectionScratch(policy.reserve_ram) as scratch:
        for iterator in (iter_catalog_files, iter_catalog_lineage_files):
            for relative, size, stamp in iterator(source_engine, after["metadata"], admit=scratch.admit, cancelled=cancelled):
                _check(cancelled)
                policy.require_disk(size + 65536, "Mini factor candidate catalog copy")
                append(relative, stamp)
    for path in sorted(directories, key=lambda value: (-len(value.parts), str(value))):
        _fsync_directory(path)


def _receipt(selection, intent_sha):
    value = {"format": _RESULT, "version": 1, "brainId": selection["brainId"], "candidateId": selection["candidateId"],
        "operationId": selection["operationId"], "operation": selection["operation"], "selectionSha256": selection["selectionSha256"],
        "evaluationSha256": selection["evaluationSha256"], "intentSha256": intent_sha, "committed": True,
        "before": selection["before"], "after": selection["after"]}
    return {**value, "receiptSha256": _hash(value)}


def _record_actual(directory, record, record_sha, selection, result, policy):
    promote = selection["operation"] == "promote"
    field = "miniFactorPromotion" if promote else "miniFactorRollback"
    status = "promoted" if promote else "rolled-back"
    if record.get(field) == result and record.get("status") == status:
        return
    if record_sha != selection["recordSha256"]:
        raise MiniFactorInstallationUncertain("Mini Root selected the requested bytes but its exact candidate journal changed")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    updates = ({"promotedAt": now, "promotedStateChecksum": selection["after"]["stateChecksum"],
                "promotedMetadataSha256": selection["after"]["rootSha256"], "rollbackAvailable": True} if promote else
               {"rolledBackAt": now, "rollbackForced": False, "restoredStateChecksum": selection["after"]["stateChecksum"],
                "rollbackAvailable": False})
    candidate_file = _file(directory, "candidate.json")
    if _file_sha256(candidate_file) != record_sha:
        raise MiniFactorInstallationUncertain("Mini Root selected the requested bytes but its exact candidate record changed")
    atomic_write_json(candidate_file, {**record, **updates, "status": status, field: result})
    saved, _ = _document(directory, "candidate.json", policy)
    if saved.get(field) != result or saved.get("status") != status:
        raise MiniFactorInstallationUncertain("Mini publication lost its actual candidate receipt")
    _fsync_directory(directory)


def install_mini_factor_selection(lease, storage, selection, intent_sha, *, policy, cancelled=None):
    """Caller is the exclusive cold worker; never use a warm model fallback."""
    selected = _checked_selection(selection)
    brain_id, candidate_id, operation_id, operation = (selected[key] for key in ("brainId", "candidateId", "operationId", "operation"))
    engine, directory = _scope(storage, brain_id, candidate_id, operation_id, operation, policy)
    if type(lease) is not BrainOwnerLease or lease.storage_path != Path(storage):
        raise PermissionError("Mini factor install requires its actual exclusive cold brain lease")
    lease.assert_exclusive()
    _original_intent(engine, selected, intent_sha, policy)
    attempt_name = "mini-factor-install-" + operation_id + ".json"
    attempt_path = directory / attempt_name
    attempt = {"format": _ATTEMPT, "version": 1, "intentSha256": intent_sha, "selection": selected}
    held = attempt_path.exists() or attempt_path.is_symlink()
    if held and _document(directory, attempt_name, policy, limit=65536)[0] != attempt:
        raise ValueError("Mini factor installation cannot borrow another operation's custody")
    result = _receipt(selected, intent_sha)
    try:
        current = _actual_state(engine, brain_id, policy)
    except Exception as error:
        if held:
            raise MiniFactorInstallationUncertain("Mini factor installation cannot yet reconcile its original selected Root") from error
        raise
    if held and _lineage(current) == selected["after"]:
        # Lost ACK / after-CAS failure: acknowledge the existing exact Root;
        # do not run the tool, evaluator or file mutation again.
        try:
            _fsync_directory(engine)
            record, record_sha = _document(directory, "candidate.json", policy)
            _record_actual(directory, record, record_sha, selected, result, policy)
            return _ack(result, duplicate=True)
        except Exception as error:
            raise MiniFactorInstallationUncertain("Mini factor Root selected the exact install; candidate receipt reconciliation is pending") from error
    if _lineage(current) != selected["before"]:
        raise ValueError("Mini factor installation is stale; no live checkpoint was replaced")
    proof = _proof(engine, directory, brain_id, candidate_id, policy, cancelled)
    if _selection(brain_id, candidate_id, operation_id, operation, proof) != selected:
        raise ValueError("Mini factor installation no longer matches its prepared evaluation/baseline")
    _record_required(engine, directory, proof, selected, policy)
    _unchanged_shell(proof["parent"], proof["candidate"])
    after, source_engine = ((proof["candidate"], proof["candidateEngine"]) if operation == "promote" else (proof["parent"], proof["parentEngine"]))
    _databases(engine, current, after, policy)
    if not held:
        _check(cancelled)
        atomic_write_json(attempt_path, attempt)
        _fsync_directory(directory)
    _copy_generation(engine, source_engine, after, policy, cancelled)
    # The Root prepared below is byte-identical to the actual evaluated/raw
    # selected state. Nothing in the existing live SQL stores is exchanged.
    live_root, source_root = _file(engine, "brain.json"), _file(source_engine, "brain.json")
    renamed = False
    try:
        with tempfile.TemporaryDirectory(prefix=".mini-factor-root-", dir=engine) as temp:
            staged = Path(temp) / "brain.json"
            _copy_immutable(source_root, staged, selected["after"]["rootSha256"])
            _databases(engine, current, after, policy)
            _original_intent(engine, selected, intent_sha, policy)
            if (_file_sha256(live_root) != selected["before"]["rootSha256"] or _file_sha256(source_root) != selected["after"]["rootSha256"]
                    or _file_sha256(_file(directory, "candidate.json")) != selected["recordSha256"]):
                raise ValueError("Mini factor installation lost its exact Root/candidate CAS operands")
            lease.assert_exclusive()
            _check(cancelled)
            os.replace(staged, live_root)
            renamed = True
            _fsync_directory(engine)
        # Reopen the actual cold selected Root and its immutable generation.
        observed = _actual_state(engine, brain_id, policy)
        if _lineage(observed) != selected["after"]:
            raise MiniFactorInstallationUncertain("Mini installed Root did not verify its exact native selection")
        _record_actual(directory, proof["record"], proof["recordSha256"], selected, result, policy)
        return _ack(result, duplicate=False)
    except BaseException as error:
        if renamed:
            raise MiniFactorInstallationUncertain("Mini factor Root may already be selected; recover the same exact operation") from error
        try:
            observed_sha = _file_sha256(live_root)
        except OSError as unknown:
            raise MiniFactorInstallationUncertain("Mini factor Root fate is unknown; recover the same exact operation") from unknown
        if observed_sha != selected["before"]["rootSha256"]:
            raise MiniFactorInstallationUncertain("Mini factor Root changed while publishing; recover the same exact operation") from error
        raise


def _ack(receipt, *, duplicate):
    promote = receipt["operation"] == "promote"
    return {"brainId": receipt["brainId"], "candidateId": receipt["candidateId"], "operationId": receipt["operationId"],
        "promoted" if promote else "rolledBack": True, "candidateType": "weights", "installed": True,
        "rollbackAvailable": promote, "reloadRequired": True, "duplicate": duplicate,
        "parameterChecksumBefore": receipt["before"]["parameterChecksum"], "stateChecksumBefore": receipt["before"]["stateChecksum"],
        "stateChecksumAfter": receipt["after"]["stateChecksum"], "nativeInstallation": receipt}


def reconcile_mini_factor_selection(lease, storage, selection, intent_sha, *, policy, cancelled=None):
    """Finish only receipt bookkeeping for the previous operation, never install or roll back factors."""
    selected = _checked_selection(selection)
    brain_id, candidate_id, operation_id, operation = (selected[key] for key in ("brainId", "candidateId", "operationId", "operation"))
    engine, directory = _scope(storage, brain_id, candidate_id, operation_id, operation, policy)
    if type(lease) is not BrainOwnerLease or lease.storage_path != Path(storage):
        raise PermissionError("Mini factor receipt recovery requires its exclusive cold owner")
    lease.assert_exclusive()
    _original_intent(engine, selected, intent_sha, policy)
    _check(cancelled)
    current = _actual_state(engine, brain_id, policy)
    record, record_sha = _document(directory, "candidate.json", policy)
    identity = {"format": "omni-mini-factor-install-recovery", "version": 1, "brainId": brain_id,
                "candidateId": candidate_id, "operationId": operation_id, "selectionSha256": selected["selectionSha256"]}
    attempt_name = "mini-factor-install-" + operation_id + ".json"
    attempt_present = os.path.lexists(directory / attempt_name)
    if attempt_present:
        attempt, _ = _document(directory, attempt_name, policy, limit=65536)
        if attempt != {"format": _ATTEMPT, "version": 1, "intentSha256": intent_sha, "selection": selected}:
            raise MiniFactorInstallationUncertain("Mini receipt recovery lost its original installation attempt")
    if _lineage(current) == selected["before"] and record_sha == selected["recordSha256"]:
        return {**identity, "status": "uncommitted"}
    if _lineage(current) != selected["after"] or not attempt_present:
        raise MiniFactorInstallationUncertain("Mini receipt recovery cannot prove the exact previous Root fate; nothing was installed")
    _check(cancelled)
    lease.assert_exclusive()
    if _file_sha256(_file(engine, "brain.json")) != selected["after"]["rootSha256"]:
        raise MiniFactorInstallationUncertain("Mini Root changed before its receipt was recovered")
    result = _receipt(selected, intent_sha)
    _fsync_directory(engine)
    _record_actual(directory, record, record_sha, selected, result, policy)
    return {**identity, "status": "committed", "result": _ack(result, duplicate=True)}
