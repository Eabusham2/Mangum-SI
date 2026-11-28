"""Candidate-only Mini factor edits over the original immutable owner streams."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct

import torch

from .chat_finalization import _ReadOnlyOriginals
from .mini_littlebit import _sign
from .mini_native_host import MiniNativeHost
from .mini_paged_owner import MiniPagedProjection, _BIAS, _MASTERS, _WEIGHTS, _bytes_view, _verify_pair, mini_group_update
from .mini_weight_inspection import _fields
from .persistence import _file_sha256, atomic_write_json, read_json


FORMAT = "omni-mini-factor-patch"
NATIVE_FORMAT = "mini-littlebit"
JOURNAL = "mini-factor-edit.json"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_CANDIDATE = re.compile(r"[a-f0-9]{32}\Z")
_TARGET = re.compile(r"mini\.decoder\.[A-Za-z0-9_][A-Za-z0-9_.]{0,243}\Z")
_DIGEST = re.compile(r"[a-f0-9]{64}\Z")
_FIELDS = {"rowScale", "columnScale", "latentScale", "leftSign", "rightSign", "bias"}
_SIGNS = {"leftSign", "rightSign"}


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def is_mini_factor_patch(value):
    return isinstance(value, dict) and value.get("format") == FORMAT


def validate_mini_factor_patch(value, brain_id):
    if (type(value) is not dict or set(value) != {"format", "version", "brainId", "baseParameterChecksum", "target", "edits"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != 1
            or type(brain_id) is not str or _ID.fullmatch(brain_id) is None or value["brainId"] != brain_id
            or type(value["baseParameterChecksum"]) is not str or _DIGEST.fullmatch(value["baseParameterChecksum"]) is None
            or type(value["target"]) is not str or _TARGET.fullmatch(value["target"]) is None or ".." in value["target"]
            or type(value["edits"]) is not list or not 1 <= len(value["edits"]) <= 64):
        raise ValueError("Mini candidate needs one cortical projection and 1–64 exact factor edits against its current checksum")
    seen, edits = set(), []
    for edit in value["edits"]:
        if (type(edit) is not dict or set(edit) != {"factorPath", "factor", "factorIndex", "expectedValue", "value"}
                or type(edit["factor"]) is not str or edit["factor"] not in _FIELDS
                or type(edit["factorIndex"]) is not int or not 0 <= edit["factorIndex"] < (1 << 53)
                or (edit["factorPath"] is not None if edit["factor"] == "bias" else
                    type(edit["factorPath"]) is not int or edit["factorPath"] not in (0, 1))):
            raise ValueError("Mini factor edit needs an exact path, factor and flat factor index")
        address = (edit["factorPath"], edit["factor"], edit["factorIndex"])
        if address in seen:
            raise ValueError("Mini factor edit repeats a selected coefficient")
        seen.add(address)
        for item in (edit["expectedValue"], edit["value"]):
            if edit["factor"] in _SIGNS:
                if type(item) is not int or item not in (-1, 1):
                    raise ValueError("Mini binary factor signs are exactly -1 or +1")
            elif (type(item) not in (int, float) or abs(item) > 65504 or not math.isfinite(item)
                    or struct.unpack("<e", struct.pack("<e", item))[0] != item):
                raise ValueError("Mini scale and bias values must be exactly representable finite binary16")
        if edit["expectedValue"] == edit["value"]:
            raise ValueError("Each Mini factor edit must replace a measured value")
        edits.append(dict(edit))
    return {**value, "edits": edits}


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini factor candidate stopped before publication")


def _solo(brain):
    from .mini_native_architecture import FRESH_VERSION, is_mini_descriptor
    from .mini_primary_kv_load_authority import requests_primary_kv

    host = getattr(brain, "_mini_native_host", None)
    if (type(host) is not MiniNativeHost or getattr(brain, "_mini_connected_mount", None) is not None
            or getattr(brain, "_mini_primary_kv_owner", None) is not None or host.forest.decoder is not brain.decoder
            or host.memory is not brain.memory or host.memory.pager is not brain.core_pager or brain.device.type != "cpu"
            or not is_mini_descriptor(brain.config.native_architecture)
            or brain.config.native_architecture["formatVersion"] != FRESH_VERSION
            or requests_primary_kv(None, {"working_attention_scratch_budget_bytes": brain.config.working_attention_scratch_budget_bytes,
                                        "memory_offload_bytes": brain.config.memory_offload_bytes})):
        raise ValueError("Mini factor candidates currently require the original solo format-8 resident CPU owner")
    return host


def _target(brain, name):
    host = _solo(brain)
    selected = [owner for owner in host.forest.owners() if "mini." + owner._name == name]
    if (len(selected) != 1 or type(selected[0]) is not MiniPagedProjection or selected[0]._pager is not brain.core_pager
            or not selected[0]._name.startswith("decoder.")):
        raise ValueError("Mini factor candidate target is not an original cortical LittleBit projection")
    return selected[0]


def _cohort(brain, target_name, cancelled, *, audit=False):
    host, pager = _solo(brain), brain.core_pager
    others, selected, verified = sha256(b"omni-mini-untouched-owners-v1\0"), None, 0
    with pager._lock, brain.resource_policy.reserve_ram(262144, "Mini factor paired stream inspection"):
        for owner in sorted(host.owners(), key=lambda item: item._name):
            _check(cancelled)
            with owner._exclusive(pager), owner._pin(pager) as pin, _ReadOnlyOriginals(pin.buffers.values()):
                publication = owner._publication
                owner._verify_digests(dict(pin.buffers), publication)
                mini = type(owner) is MiniPagedProjection
                if mini and (audit or "mini." + owner._name == target_name):
                    _verify_pair(owner.layout, {name: _bytes_view(value) for name, value in pin.buffers.items()})
                    verified += 1
                pin.require()
                stamp = [owner._name, publication.revision, list(zip(owner._sizes, publication.digests, strict=True))]
            if "mini." + owner._name == target_name:
                selected = {"revision": stamp[1], "streams": dict(stamp[2])}
            else:
                others.update(_hash(stamp).encode("ascii"))
    if not selected or verified < 1:
        raise ValueError("Mini factor candidate lost its selected owner")
    return selected, others.hexdigest(), verified


def _addresses(owner, edits):
    fields, offset = {}, 0
    for index, (path, name, shape, begin, signs) in enumerate(_fields(owner.layout)):
        count = math.prod(shape)
        extent = {"rowScale": owner.layout.rows, "columnScale": owner.layout.cols}.get(name)
        group = owner.layout.scale_group if extent is not None else 1
        extent = count if extent is None else extent
        fields[path, name] = (index, count, begin, signs, offset, group, extent)
        offset += extent * 4
    if owner._has_bias:
        fields[None, "bias"] = (len(fields), owner.layout.rows, 0, False, offset, 1, owner.layout.rows)
    for edit in edits:
        row = fields.get((edit["factorPath"], edit["factor"]))
        if row is None or edit["factorIndex"] >= row[1]:
            raise ValueError("Mini factor edit exceeds its exact original path geometry")
        parameter, _, begin, signs, master, group, extent = row
        index = edit["factorIndex"]
        first = index * group
        yield (edit, parameter, begin, signs, master + first * 4, first, min(group, extent - first),
               _BIAS if edit["factor"] == "bias" else _WEIGHTS)


def _read_value(payload, begin, signs, index):
    return _sign(payload, begin, index) if signs else struct.unpack_from("<e", payload, begin + index * 2)[0]


def _verify_values(owner, edits, value_key):
    with owner._scope(owner._pager) as pin, _ReadOnlyOriginals(pin.buffers.values()):
        publication = owner._publication
        owner._verify_digests(dict(pin.buffers), publication)
        for edit, _, begin, signs, _, _, _, stream in _addresses(owner, edits):
            if _read_value(_bytes_view(pin.buffers[stream]), begin, signs, edit["factorIndex"]) != edit[value_key]:
                raise ValueError("Mini factor value differs from the exact inspected/candidate coefficient")
        pin.require()


def _rewrite_exact_factor_streams(layout_owner, edits, streams, *, cancelled=None, assign=None):
    """Rewrite only the selected binary16/sign and corresponding master bytes."""
    for edit, param, begin, signs, master, first, count, stream in _addresses(layout_owner, edits):
        _check(cancelled)
        index, after = edit["factorIndex"], edit["value"]
        if _read_value(streams[stream], begin, signs, index) != edit["expectedValue"]:
            raise ValueError("Mini factor changed before private edit")
        if signs:
            old_master = struct.unpack_from("<f", streams[_MASTERS], master)[0]
            if old_master == 0.0:
                raise ValueError("Cannot flip a zero Mini sign master without inventing a magnitude")
            master_value = math.copysign(abs(old_master), after)
            byte, mask = begin + index // 8, 1 << (index % 8)
            streams[stream][byte] = (streams[stream][byte] | mask) if after == 1 else (streams[stream][byte] & ~mask)
        else:
            master_value = after
            struct.pack_into("<e", streams[stream], begin + 2 * index, after)
        for follower in range(count):
            struct.pack_into("<f", streams[_MASTERS], master + 4 * follower, master_value)
            if assign is not None:
                assign(param, first + follower, master_value)


def admit_mini_factor_patch(brain, raw, *, cancelled=None):
    from .execution_checkpoint import ExecutionCheckpointStore

    patch = validate_mini_factor_patch(raw, brain.brain_id)
    native = _target(brain, patch["target"])
    _check(cancelled)
    root = brain.engine_path / "brain.json"
    if root.is_symlink() or not root.is_file():
        raise ValueError("Mini factor patch needs its original committed Root")
    root_sha = _file_sha256(root)
    execution = ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=brain.resource_policy).current()
    if execution is not None and execution["status"] == "suspended":
        raise ValueError("Finish or stop the original saved Mini turn before proposing a factor edit")
    parameter = brain.parameter_checksum()
    if patch["baseParameterChecksum"] != parameter:
        raise ValueError("Mini factor patch is stale; reread the original packed factors")
    selected, non_targets, _ = _cohort(brain, patch["target"], cancelled)
    _verify_values(native, patch["edits"], "expectedValue")
    if _file_sha256(root) != root_sha or brain.parameter_checksum() != parameter:
        raise ValueError("Mini parent changed during exact factor admission")
    return patch, {"format": "omni-mini-factor-admission", "version": 1, "parentRootSha256": root_sha,
        "parameterChecksum": parameter, "patchSha256": _hash(patch), "ownerBefore": selected, "nonTargetSha256": non_targets}


def _isolated(parent, candidate, directory, candidate_id):
    if type(candidate_id) is not str or _CANDIDATE.fullmatch(candidate_id) is None:
        raise ValueError("Mini factor edit requires an issued private candidate ID")
    expected = parent.engine_path / "candidates" / candidate_id
    if (Path(directory) != expected or expected.resolve(strict=True) != expected or candidate is parent
            or candidate.brain_id != parent.brain_id or candidate.engine_path != expected / "model" / "engine"
            or candidate.engine_path.resolve(strict=True) != candidate.engine_path or candidate.core_pager is parent.core_pager
            or _solo(candidate) is _solo(parent)):
        raise ValueError("Mini factor edit must own only the actual isolated native candidate")
    return expected


def _apply_private_factor_values(owner, edits, policy, *, cancelled=None):
    """The caller must already prove this is its detached private owner."""
    pager = owner._pager
    if type(owner) is not MiniPagedProjection or pager.shared_resource_policy is not policy:
        raise ValueError("Mini factor edit needs its actual private projection payer")
    _verify_values(owner, edits, "expectedValue")
    with (policy.reserve_ram(262144 + 3 * sum(owner._sizes.values()), "Mini exact edited-stream proof"),
          torch.inference_mode(False), torch.no_grad(),
          mini_group_update(pager, ((owner, owner.revision),)) as (update,)):
        original = update._before
        streams = {_WEIGHTS: bytearray(original.packed_weights), _MASTERS: bytearray(original.masters)}
        if owner._has_bias:
            streams[_BIAS] = bytearray(original.packed_bias)
        parameters = tuple(update.training_state.parameters())
        def assign(param, index, master_value):
            parameters[param].reshape(-1)[index] = master_value
        _rewrite_exact_factor_streams(owner, edits, streams, cancelled=cancelled, assign=assign)
        update.publish()
        staged = update._candidate
        if (staged.packed_weights != streams[_WEIGHTS] or staged.masters != streams[_MASTERS]
                or staged.packed_bias != streams.get(_BIAS)):
            raise ValueError("Mini factor edit changed bytes outside its exact requested factors")
        _check(cancelled)
        return {key: sha256(value).hexdigest() for key, value in streams.items()}


def apply_mini_factor_patch(parent, candidate, directory, candidate_id, patch, admission, *, cancelled=None):
    directory = _isolated(parent, candidate, directory, candidate_id)
    patch = validate_mini_factor_patch(patch, parent.brain_id)
    parent_root, private_root = parent.engine_path / "brain.json", candidate.engine_path / "brain.json"
    selected, non_targets, _ = _cohort(candidate, patch["target"], cancelled)
    before = candidate.parameter_checksum()
    expected = {"format": "omni-mini-factor-admission", "version": 1, "parentRootSha256": _file_sha256(parent_root),
        "parameterChecksum": before, "patchSha256": _hash(patch), "ownerBefore": selected, "nonTargetSha256": non_targets}
    if (admission != expected or before != patch["baseParameterChecksum"] or before != parent.parameter_checksum()
            or _file_sha256(private_root) != admission["parentRootSha256"] or _file_sha256(directory / "stable" / "brain.json") != admission["parentRootSha256"]):
        raise ValueError("Mini factor candidate baseline is not the exact originally inspected Root")
    owner = _target(candidate, patch["target"])
    streams = _apply_private_factor_values(owner, patch["edits"], candidate.resource_policy, cancelled=cancelled)
    target_after, others_after, _ = _cohort(candidate, patch["target"], cancelled)
    actual = candidate.parameter_checksum()
    _verify_values(owner, patch["edits"], "value")
    if (target_after["revision"] != selected["revision"] + 1 or others_after != non_targets or actual == before
            or target_after["streams"] != streams
            or (target_after["streams"][_WEIGHTS] == selected["streams"][_WEIGHTS]
                and target_after["streams"].get(_BIAS) == selected["streams"].get(_BIAS))
            or _file_sha256(parent_root) != admission["parentRootSha256"] or parent.parameter_checksum() != before):
        raise ValueError("Mini candidate did not isolate its real packed and master publication")
    journal = {"format": "omni-mini-factor-edit-journal", "version": 1, "candidateId": candidate_id, "brainId": candidate.brain_id,
        "patchSha256": admission["patchSha256"], "baseParameterChecksum": before, "candidateParameterChecksum": actual,
        "parentRootSha256": admission["parentRootSha256"], "target": patch["target"], "edits": patch["edits"],
        "ownerBefore": selected, "ownerAfter": target_after, "nonTargetSha256": non_targets}
    path = directory / JOURNAL
    if path.exists() or path.is_symlink():
        raise ValueError("Mini factor edit journal already exists")
    _check(cancelled)
    atomic_write_json(path, journal)
    return {"format": "omni-mini-factor-edit-receipt", "version": 1, "completed": True, "changedFactors": len(patch["edits"]),
        "journalSha256": _file_sha256(path), "candidateParameterChecksum": actual, "promotionAvailable": False}


def verify_mini_factor_candidate(parent, candidate, directory, candidate_id, record, baseline, *, cancelled=None):
    from .mini_evolution_checkpoint import selected_mini_evolution_state

    directory = _isolated(parent, candidate, directory, candidate_id)
    patch = validate_mini_factor_patch(baseline.get("weightPatch"), parent.brain_id)
    admission, receipt = baseline.get("weightPatchAdmission"), record.get("weightPatchReceipt")
    path = directory / JOURNAL
    if (type(admission) is not dict or type(receipt) is not dict or path.is_symlink() or not path.is_file()
            or record.get("nativeFormat") != NATIVE_FORMAT or record.get("promotionAvailable") is not False
            or _file_sha256(path) != receipt.get("journalSha256") or _hash(patch) != baseline.get("weightPatchSha256")
            or _hash(patch) != admission.get("patchSha256") or admission["parentRootSha256"] != baseline["parentMetadataSha256"]):
        raise ValueError("Mini evaluator lost the original private factor-edit evidence")
    actual = candidate.parameter_checksum()
    _files, _state, persisted_parameter = selected_mini_evolution_state(candidate.engine_path)
    selected, others, verified = _cohort(candidate, patch["target"], cancelled, audit=True)
    _verify_values(_target(candidate, patch["target"]), patch["edits"], "value")
    expected_journal = {"format": "omni-mini-factor-edit-journal", "version": 1, "candidateId": candidate_id, "brainId": candidate.brain_id,
        "patchSha256": admission["patchSha256"], "baseParameterChecksum": baseline["parentParameterChecksum"],
        "candidateParameterChecksum": actual, "parentRootSha256": admission["parentRootSha256"], "target": patch["target"],
        "edits": patch["edits"], "ownerBefore": admission["ownerBefore"], "ownerAfter": selected, "nonTargetSha256": others}
    if (read_json(path) != expected_journal or actual != persisted_parameter or actual != receipt.get("candidateParameterChecksum")
            or actual != record.get("candidateParameterChecksum")
            or actual == baseline["parentParameterChecksum"] or others != admission["nonTargetSha256"]
            or selected["revision"] != admission["ownerBefore"]["revision"] + 1
            or receipt != {"format": "omni-mini-factor-edit-receipt", "version": 1, "completed": True, "changedFactors": len(patch["edits"]),
                           "journalSha256": _file_sha256(path), "candidateParameterChecksum": actual, "promotionAvailable": False}):
        raise ValueError("Mini evaluator could not reopen its actual isolated packed factor publication")
    return {"format": "omni-mini-packed-factor-audit", "version": 1, "coverage": 1.0, "verifiedProjectionOwners": verified,
        "violations": [], "originalMastersMatchPacked": True, "journalSha256": receipt["journalSha256"]}
