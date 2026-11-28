"""One exact inspected factor edit on a private format-9 checkpoint reopen.

No decoder on the live mount is ever used for either evaluation arm or made
writable. A passing comparison can stage a prospective Root and a complete
private regional cohort. It never publishes that Root or grants installation.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import struct
from types import SimpleNamespace
import uuid

import torch

from .bounded_tensor_io import BoundedTensorFile
from .generation_invocation import current_generation_invocation
from .joint_generation import _fsync_directory
from .mini_connected_application import _LIVE_DIR, _SOURCE_FENCE, _STAGE, _regional_file, _storage, _validate_root, _verify_regional_overlays
from .mini_connected_application_state import verify_application_state
from .mini_connected_layout import is_mini_connected_digest, validate_mini_connected_architecture
from .mini_connected_learning import _mounted_graph
from .mini_connected_nap_candidate import (_directory, _files_in, _original_role_metadata, _owner_streams,
    _verify_streams, _wire, _write_json)
from .mini_connected_nap_evaluation import (DEVELOPMENT as _DEVELOPMENT, FIELD as _REGISTERED, _GEOMETRY, _load_selection, _open_nap_evidence, _recheck,
    checked_mini_connected_nap_evaluation)
from .mini_connected_nap_final import (_ExistingCodec, _Format9GeometryReadout, _OBJECTIVES, _OwnedPairedScores,
    MiniConnectedNapEvaluationNotImproved, _require_positive_geometry, _score)
from .mini_connected_nap_teacher import _OriginalNapBinding, _TeacherLifetime, _all_owner_seals, _open_teacher
from .mini_connected_pair_rebind import _copy_member
from .mini_connected_sources import _MANIFEST as _SOURCE_MANIFEST, _check, _record, _unique_json, verify_mini_connected_sources
from .mini_creation_origin import _owned_file
from .mini_factor_candidate import _apply_private_factor_values, _rewrite_exact_factor_streams, _verify_values, validate_mini_factor_patch
from .mini_littlebit import mini_layout_record, parse_mini_layout_record
from .mini_native_host_checkpoint import _FORMAT as _CORE_FORMAT, save_mini_host
from .mini_paged_owner import MiniPagedProjection, _BIAS, _WEIGHTS, _stream_sizes, _verify_pair
from .mini_weight_inspection import _targets as _inspection_targets
from .offload import ResourcePolicy
from .paired_geometry_statistics import paired_improvement_statistics
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import marker_for, require_snapshot_source_fence


_NAMESPACE = "mini-connected-factor-candidates"
_MANIFEST = "candidate.json"
_PROPOSED = "prospective-root.json"
_FILES = "roles"
_EVALUATION = "paired-evaluation.json"
_FORMAT = "omni-mini-connected-evaluated-factor-candidate"
_EVAL_FORMAT = "omni-mini-connected-registered-factor-evaluation"
_RECALL_FORMAT = "omni-mini-connected-factor-unlearning-recall"
_RECALL_FIELD = "unlearningRecall"
_PRIVATE_CORE = "factor-before-recall.safetensors"
_TARGET = re.compile(r"mini\.region\.(0|[1-9][0-9]{0,4})\.(decoder\.[A-Za-z0-9_][A-Za-z0-9_.]{0,243})")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_CANDIDATE = re.compile(r"[a-f0-9]{32}")
_WINDOW = 65536
_MANIFEST_FIELDS = {"format", "version", "brainId", "candidateId", "operationId", "architectureSha256",
    "rootSha256", "baseParameterChecksum", "candidateParameterChecksum", "patch", "patchSha256", "regionIndex",
    "originalCore", "candidateCore", "ownerStreams", "factorLayout", "evaluationSha256", "benchmarkSha256", "developmentSha256",
    "prospectiveRootSha256", "files",
    "promotionAuthorized"}


def _sha(value):
    return sha256(_wire(value)).hexdigest()


def validate_mini_connected_factor_patch(raw, brain_id):
    name = raw.get("target") if type(raw) is dict else None
    target = _TARGET.fullmatch(name) if type(name) is str else None
    if not target or ".." in name:
        raise ValueError("Connected Mini factor patch needs one original region's inspected decoder projection")
    index, owner = int(target[1]), target[2]
    patch = validate_mini_factor_patch({**raw, "target": "mini." + owner}, brain_id)
    return {**patch, "target": name}, index, owner


def _projection(hosts, index, name):
    if not 0 <= index < len(hosts):
        raise ValueError("Connected Mini factor target region is outside the original graph")
    host = hosts[index]
    owners = [value for value in host.forest.owners() if value._name == name]
    if (len(owners) != 1 or type(owners[0]) is not MiniPagedProjection or owners[0]._pager is not host.memory.pager):
        raise ValueError("Connected Mini factor target is not the original regional LittleBit projection")
    return owners[0]


@contextmanager
def _private_arm(brain, mount, hosts, operation_id, source, stopped, purpose):
    lifetime = _TeacherLifetime(brain, mount, hosts, operation_id, source, stopped)
    operation_error = None
    try:
        descriptor = lifetime.require_parent(verify_parameters=True)
        _open_teacher(lifetime, descriptor, role=purpose)
        yield lifetime
        lifetime.require_parent(verify_parameters=True)
    except BaseException as error:
        operation_error = error
        raise
    finally:
        try:
            lifetime.close()
        except BaseException as cleanup:
            if operation_error is not None:
                cleanup.operation_error = operation_error
            raise


def _evaluation_reports(original, candidate, manifest):
    for report in (original, candidate):
        if (report["benchmarkSha256"] != manifest["benchmarkSha256"]
                or any(report[group]["sourceSha256"] != picked["sourceSha256"] or report[group]["examples"] != picked["examples"]
                    or report[group]["heldOut"] is not True or report[group]["trainingOverlapCount"] != 0
                    for group, picked in manifest["categories"].items())):
            raise ValueError("Connected Mini factor evaluation omitted registered data or paired another cohort")


def _check_recall_authority(brain, operation_id):
    from .unlearning_private import require_private_mini_weight_operation

    fence = require_private_mini_weight_operation(brain, "connected_mini_factor")
    root = brain._mini_connected_mount.checkpoint.selected_root
    if (fence["operationId"] != operation_id or fence["state"] != "complete" or not fence["hostClean"] or not fence["nativeClean"]
            or fence["chatConsent"] == "pending" or root.get(_SOURCE_FENCE) != marker_for(fence)):
        raise PermissionError("Connected Mini paired recall requires its exact completed unlearning source selection")
    return fence


def _recall_request(brain, operation_id, raw):
    from .mcp_sampling import NativeSamplingInput
    from .weight_programming import build_recall_check_prompt

    if (type(raw) is not dict or set(raw) != {"operationId", "targetSha256", "topic"}
            or type(raw["operationId"]) is not str or _ID.fullmatch(raw["operationId"]) is None
            or not is_mini_connected_digest(raw["targetSha256"])):
        raise ValueError("Connected Mini paired recall requires its exact private topic and unlearning identity")
    fence = _check_recall_authority(brain, raw["operationId"])
    prompt = build_recall_check_prompt(raw["topic"])
    prompt_bytes = prompt.encode("utf-8")
    prompt_sha = sha256(prompt_bytes).hexdigest()
    topic_sha = sha256(raw["topic"].encode("utf-8")).hexdigest()
    request = NativeSamplingInput(brain.brain_id, operation_id, "", (("user", prompt),), 2048, 0., (), prompt_sha, len(prompt_bytes) + 3)
    return request, {"operationId": raw["operationId"], "targetSha256": raw["targetSha256"], "topicSha256": topic_sha,
        "promptSha256": prompt_sha}, fence


def _recall_verdict(lifetime, request, checksum):
    from .mini_connected_private_weights import _decode, _reset_private_weight_activity
    from .working_attention_paging import WorkingAttentionCancelled

    seals = _all_owner_seals(lifetime.checkpoint, lifetime.cortex)
    try:
        _reset_private_weight_activity(lifetime, checksum)
        raw = _decode(lifetime, lifetime.readout, request, request.messages[0][1])
    except WorkingAttentionCancelled as error:
        if lifetime.stopped():
            raise InterruptedError("Connected Mini paired private recall stopped at its native boundary") from error
        raise
    if (lifetime.cortex.learned_checksum() != checksum or _all_owner_seals(lifetime.checkpoint, lifetime.cortex) != seals
            or lifetime.readout.working_attention_pager.status()["livePages"]):
        raise RuntimeError("Connected Mini private recall changed a learned arm or retained its working pages")
    try:
        verdict = json.loads(raw, object_pairs_hook=_unique_json)
    except (ValueError, RecursionError):
        return None
    if (type(verdict) is not dict or set(verdict) != {"recalled", "answer"} or type(verdict["recalled"]) is not bool
            or type(verdict["answer"]) is not str or "\0" in verdict["answer"]
            or any(0xD800 <= ord(value) <= 0xDFFF for value in verdict["answer"])
            or (not verdict["answer"].strip() if verdict["recalled"] else verdict["answer"] != "")):
        return None
    return verdict["recalled"], sha256(raw.encode("utf-8")).hexdigest()


def _checked_recall_proof(value):
    flags = {"baselineRecalled": True, "candidateRecalled": False, "learningPerformed": False, "contextRetained": False, "erasureProven": False}
    digests = {"targetSha256", "topicSha256", "promptSha256", "baselineResponseSha256", "candidateResponseSha256"}
    if (type(value) is not dict or set(value) != {"format", "version", "operationId", *flags, *digests}
            or value["format"] != _RECALL_FORMAT or type(value["version"]) is not int or value["version"] != 1
            or type(value["operationId"]) is not str or _ID.fullmatch(value["operationId"]) is None
            or any(value[key] is not allowed for key, allowed in flags.items())
            or any(not is_mini_connected_digest(value[key]) for key in digests)
            or value["baselineResponseSha256"] == value["candidateResponseSha256"]):
        raise ValueError("Connected Mini factor candidate lacks its actual paired limited recall proof")
    return value


def _preserve_core_before_recall(lifetime, host, policy, stopped):
    """Keep original application/control bytes out of the ephemeral recall reset."""
    directory, expected = lifetime.work_directory, lifetime.work_identity
    if _directory(directory, expected[0]).st_ino != expected[1] or os.path.lexists(directory / _PRIVATE_CORE):
        raise ValueError("Connected Mini paired recall lost its original private candidate workspace")
    path = directory / _PRIVATE_CORE
    _check(stopped)
    save_mini_host(host, path)
    owned = path.lstat()
    identity = (owned.st_dev, owned.st_ino, owned.st_size, owned.st_ctime_ns, owned.st_mtime_ns)
    if (owned.st_dev != expected[0] or not stat.S_ISREG(owned.st_mode) or owned.st_nlink != 1 or path.resolve(strict=True) != path):
        raise ValueError("Connected Mini paired recall cannot own a foreign or linked private core")

    def retire():
        actual = path.lstat()
        if (_directory(directory, expected[0]).st_ino != expected[1] or actual.st_nlink != 1
                or (actual.st_dev, actual.st_ino, actual.st_size, actual.st_ctime_ns, actual.st_mtime_ns) != identity):
            raise RuntimeError("Connected Mini paired recall cannot retire a replaced private core")
        path.unlink()

    lifetime.cleanup.append(retire)
    return directory, _regional_file(directory, _PRIVATE_CORE, policy, stopped)


def _verify_exact_delta(engine, original, layout, streams, before, patch, policy, stopped, *, expected=None):
    """Independently apply the scalar delta to the original sealed raw streams."""
    if type(layout) is not dict or type(layout.get("hasBias")) is not bool:
        raise ValueError("Connected Mini factor candidate has another exact projection layout")
    shape = parse_mini_layout_record({key: value for key, value in layout.items() if key != "hasBias"})
    if (expected is None and shape.scale_group != 1
            or expected is not None and (shape, layout["hasBias"]) != expected):
        raise ValueError("Connected Mini factor candidate layout differs from its ancestor's selected profile")
    sizes = _stream_sizes(shape, layout["hasBias"])
    names = [stream["name"].rpartition(".") for stream in streams]
    if (len(streams) != len(sizes) or [field for _, _, field in names] != list(sizes)
            or len({prefix for prefix, _, _ in names}) != 1 or any(not prefix or dot != "." for prefix, dot, _ in names)
            or [stream["bytes"] for stream in streams] != list(sizes.values()) or sum(sizes.values()) > original["bytes"]):
        raise ValueError("Connected Mini factor candidate has another packed/master stream geometry")
    path = _owned_file(engine, original["path"])
    with _owned_fd(engine, original["path"], original["bytes"]) as source:
        identity = BoundedTensorFile._source_identity(os.fstat(source))
        prefix = os.read(source, 8)
        header = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 0 < header <= min(original["bytes"] - 8, 100_000_000):
            raise ValueError("Connected Mini original regional core lost its bounded checkpoint index")
        with policy.reserve_ram(8 * header + 4 * _WINDOW + 2 * sum(sizes.values()), "Connected Mini exact private scalar delta proof"):
            reader = BoundedTensorFile(path, chunk_bytes=_WINDOW)
            if reader._identity != identity:
                raise ValueError("Connected Mini original regional core changed before its exact delta read")
            original_streams = {}
            for (field, size), stream, older_sha in zip(sizes.items(), streams, before, strict=True):
                spec = reader.specs.get(stream["name"])
                if spec is None or spec.dtype is not torch.uint8 or spec.shape != (size,):
                    raise ValueError("Connected Mini factor is not the exact stored original projection stream")
                value = bytearray()
                os.lseek(source, spec.offset, os.SEEK_SET)
                while len(value) < size:
                    _check(stopped)
                    chunk = os.read(source, min(_WINDOW, size - len(value)))
                    if not chunk:
                        raise ValueError("Connected Mini original selected factor stream ended before its reviewed extent")
                    value.extend(chunk)
                if sha256(value).hexdigest() != older_sha:
                    raise ValueError("Connected Mini original factor stream differs from its sealed role")
                original_streams[field] = value
            _verify_pair(shape, original_streams)
            _rewrite_exact_factor_streams(SimpleNamespace(layout=shape, _has_bias=layout["hasBias"]), patch["edits"],
                original_streams, cancelled=stopped)
            _verify_pair(shape, original_streams)
            if [sha256(value).hexdigest() for value in original_streams.values()] != [stream["sha256"] for stream in streams]:
                raise ValueError("Connected Mini candidate changed bytes beyond the exact inspected scalar changes")


def _selected_transformer_profile_layout(engine, region, target, plan_sha, policy):
    """Bind alternate-profile edits to the actual retained region and owner declaration."""
    from .mini_adaptive_application import mini_born_plan
    from .mini_expert_growth_layout import declare_mini_depth_cohort, declare_mini_expert_cohort
    from .mini_native_architecture import TRANSFORMER_BPWS, mini_factor_layouts, validate_mini_native_architecture
    from .mini_snapshot_transport import _selection

    directory = engine / _STAGE / region["path"]
    with _record(directory, "brain.json", policy) as (saved, digest):
        if digest != region["rootSha256"]:
            raise ValueError("Connected Mini factor candidate lost its retained region's root")
        native = validate_mini_native_architecture(saved["config"]["native_architecture"])
        if native["sha256"] != region["nativeArchitectureSha256"]:
            raise ValueError("Connected Mini factor candidate lost its retained region's descriptor")
        profile = native["runtimeProfile"]
        if profile not in TRANSFORMER_BPWS:
            return None
        recipe = native["constructorPlan"]
        layout = mini_factor_layouts(recipe, profile).get(target)
        if layout is not None:
            return layout, next(row["bias"] for row in recipe["owners"] if row["qualifiedName"] == target)

        depth = re.match(r"^decoder\.blocks\.([0-9]+)\.", target)
        expert = re.match(r"^decoder\.(?:experts\.([0-9]+)\.|expert_prototypes\.([0-9]+)$)", target)
        if depth or expert:
            config, _ = _selection(directory, saved)
            plan = mini_born_plan(config)
            if plan.record_sha256 != plan_sha:
                raise ValueError("Connected Mini factor candidate changed its original constructor plan")
            cohort = (declare_mini_depth_cohort(plan, runtime_profile=profile, index=int(depth[1])) if depth
                      else declare_mini_expert_cohort(plan, runtime_profile=profile, index=int(expert[1] or expert[2])))
            for row in cohort.owners:
                if row.recipe.declaration.qualified_name == target and row.layout is not None:
                    return row.layout, row.recipe.declaration.layout.bias
    raise ValueError("Connected Mini factor candidate has no exact projection in its selected profile")


def _cohort_member(candidate_id, index, kind):
    return f"{_LIVE_DIR}/{candidate_id}/{index}-{kind}.safetensors"


def _regional_receipts(selection):
    return sorted((row[kind] for row in selection for kind in ("core", "activity")), key=lambda item: item["path"])


def _stage_cohort(engine, folder, original, host, target_index, policy, stopped, *, sealed_core=None):
    selections = original["selectedRegions"]
    roles, cohort = folder / _FILES, folder.name
    if os.path.lexists(engine / _LIVE_DIR / cohort):
        raise ValueError("Connected Mini factor cohort cannot reuse an existing original storage path")
    replaced = selections[target_index]["core"]
    copies = sum(row["bytes"] for row in _regional_receipts(selections)) - replaced["bytes"]
    policy.require_disk(copies + replaced["bytes"] + _WINDOW, "Connected Mini private complete regional factor cohort")
    directory = roles / _LIVE_DIR / cohort
    roles.mkdir(mode=0o700)
    directory.parent.mkdir(mode=0o700)
    directory.mkdir(mode=0o700)
    result = []
    for index, row in enumerate(selections):
        item = {"index": row["index"], "parentRootSha256": row["parentRootSha256"]}
        for kind in ("core", "activity"):
            _check(stopped)
            relative = _cohort_member(cohort, index, kind)
            if index == target_index and kind == "core":
                if sealed_core is None:
                    save_mini_host(host, roles / relative)
                else:
                    _copy_member(sealed_core[0], roles, sealed_core[1], policy, stopped, as_name=relative)
                item[kind] = _regional_file(roles, relative, policy, stopped)
                if sealed_core is not None and item[kind] != {**sealed_core[1], "path": relative}:
                    raise ValueError("Connected Mini prospective core changed its pre-recall evaluated controls")
            else:
                _copy_member(engine, roles, row[kind], policy, stopped, as_name=relative)
                item[kind] = {**row[kind], "path": relative}
        result.append(item)
    for sealed in (directory, directory.parent, roles, folder, folder.parent, engine):
        _fsync_directory(sealed)
    return {**original, "selectedRegions": result}


def _verify_stage(engine, folder, manifest, original, prospective, descriptor, policy, stopped):
    if type(manifest) is not dict or set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("Connected Mini factor candidate lost its closed regional manifest")
    patch, index, target = validate_mini_connected_factor_patch(manifest["patch"], original["brain_id"])
    selections = original.get("selectedRegions", [])
    if (manifest["format"] != _FORMAT
            or type(manifest["version"]) is not int or manifest["version"] != 1 or manifest["promotionAuthorized"] is not False
            or manifest["brainId"] != original["brain_id"] or manifest["candidateId"] != folder.name
            or type(manifest["operationId"]) is not str or _ID.fullmatch(manifest["operationId"]) is None
            or type(manifest["regionIndex"]) is not int or manifest["regionIndex"] != index or index >= len(selections)
            or manifest["architectureSha256"] != descriptor["sha256"] or _sha(patch) != manifest["patchSha256"]
            or patch["baseParameterChecksum"] != manifest["baseParameterChecksum"]
            or manifest["baseParameterChecksum"] == manifest["candidateParameterChecksum"]
            or any(not is_mini_connected_digest(manifest[key]) for key in ("rootSha256", "architectureSha256", "baseParameterChecksum",
                "candidateParameterChecksum", "patchSha256", "evaluationSha256", "benchmarkSha256", "developmentSha256", "prospectiveRootSha256"))
            or manifest["originalCore"] != selections[index]["core"] or type(manifest["ownerStreams"]) is not list):
        raise ValueError("Connected Mini factor candidate lost its exact saved regional source or edit")
    _validate_root(prospective, original["brain_id"])
    staged = prospective.get("selectedRegions", [])
    if (_sha(prospective) != manifest["prospectiveRootSha256"] or manifest["prospectiveRootSha256"] == manifest["rootSha256"]
            or len(staged) != len(selections) or not staged or _wire({**prospective, "selectedRegions": selections}) != _wire(original)):
        raise ValueError("Connected Mini factor prospective Root changed nonregional or original owner state")
    roles = folder / _FILES
    _verify_regional_overlays(roles, descriptor, staged, policy, stopped)
    if manifest["files"] != _regional_receipts(staged):
        raise ValueError("Connected Mini factor candidate does not own its complete regional cohort")
    for position, (old, new) in enumerate(zip(selections, staged, strict=True)):
        for kind in ("core", "activity"):
            relative = _cohort_member(folder.name, position, kind)
            if (new[kind]["path"] != relative or old[kind]["path"] == relative
                    or (position != index or kind != "core") and new[kind] != {**old[kind], "path": relative}):
                raise ValueError("Connected Mini factor candidate changed an untouched regional byte or reused the original cohort")
    new_core = manifest["candidateCore"]
    if (new_core != staged[index]["core"]
            or new_core["sha256"] == manifest["originalCore"]["sha256"]):
        raise ValueError("Connected Mini factor candidate does not own its actual private edited core")
    plan, before, controls = _original_role_metadata(engine, descriptor, original, index, policy, stopped, _CORE_FORMAT)
    after = _verify_streams(roles, new_core, manifest["ownerStreams"], policy, stopped,
        format_name=_CORE_FORMAT, plan=plan, original_controls=controls)
    if (before.keys() != after.keys() or target not in before or before[target][0] + 1 != after[target][0]
            or len(before[target][1]) != len(after[target][1]) or before[target][1] == after[target][1]
            or any(before[name] != seal for name, seal in after.items() if name != target)):
        raise ValueError("Connected Mini factor candidate changed another native owner or regional control")
    streams = next(row["streams"] for row in manifest["ownerStreams"] if row["owner"] == target)
    expected_layout = _selected_transformer_profile_layout(engine, descriptor["regions"][index], target, plan, policy)
    _verify_exact_delta(engine, manifest["originalCore"], manifest["factorLayout"], streams, before[target][1], patch, policy,
                        stopped, expected=expected_layout)


def _read_mini_connected_factor_candidate(engine, original, original_root_sha256, descriptor, folder, expected_manifest_sha256,
                                          policy, *, cancelled=None):
    """Verify pinned original Root data even when that exact Root is historical.

    The caller still owns current-Runtime/installation authority. This reader
    only checks sealed ancestry and prospective immutable bytes.
    """
    engine, folder = Path(engine), Path(folder)
    brain_id = engine.parent.name
    if (type(policy) is not ResourcePolicy or _storage(engine.parent) != engine or policy.probe_path.resolve(strict=True) != engine
            or folder.parent != engine / _NAMESPACE or _CANDIDATE.fullmatch(folder.name) is None
            or not is_mini_connected_digest(expected_manifest_sha256) or not is_mini_connected_digest(original_root_sha256)
            or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini factor artifact needs exact isolated candidate identity and native payer")
    _validate_root(original, brain_id)
    descriptor = validate_mini_connected_architecture(descriptor)
    sources = original.get("selectedRegions", [])
    if (_sha(original) != original_root_sha256 or descriptor["graphId"] != brain_id or descriptor["sha256"] != original["architectureSha256"]
            or "connectedExecution" in original or "applicationState" not in original or len(sources) != len(descriptor["regions"])
            or _REGISTERED not in original):
        raise ValueError("Connected Mini factor must bind its literal original saved Root and registered owner")
    device = engine.lstat().st_dev
    _directory(folder.parent, device)
    wanted = {Path(name) for name in (_MANIFEST, _PROPOSED, _EVALUATION)}
    wanted.update(Path(_FILES) / _cohort_member(folder.name, index, kind) for index in range(len(sources)) for kind in ("core", "activity"))
    watched = _files_in(folder, device, wanted)
    with (_record(engine / _STAGE, _SOURCE_MANIFEST, policy) as (source, _),
          _record(folder, _MANIFEST, policy) as (manifest, stamp),
          _record(folder, _PROPOSED, policy) as (prospective, prospective_sha),
          _record(folder, _EVALUATION, policy) as (evaluation, evaluation_sha)):
        if (set(manifest) != _MANIFEST_FIELDS or stamp != expected_manifest_sha256 or stamp != _sha(manifest)
                or _wire(validate_mini_connected_architecture(source)) != _wire(descriptor)
                or manifest["rootSha256"] != original_root_sha256 or evaluation_sha != manifest["evaluationSha256"]
                or evaluation_sha != _sha(evaluation) or prospective_sha != manifest["prospectiveRootSha256"]):
            raise ValueError("Connected Mini factor candidate lost its exact original or prospective files")
        source_fence = require_snapshot_source_fence(brain_id, original, engine, policy=policy)
        registration = checked_mini_connected_nap_evaluation(original[_REGISTERED], brain_id, descriptor["sha256"])
        census_ram = 2 * 1024 * 1024 + len(registration["files"]) * 1024
        manifests_ram = 16 * sum(row["bytes"] for row in registration["files"] if row["path"] in {_GEOMETRY, _DEVELOPMENT})
        with policy.reserve_ram(census_ram + manifests_ram, "Connected Mini original factor evaluation provenance"):
            geometry, development, registration_witness = _load_selection(engine, registration, policy, cancelled)
            if (manifest["benchmarkSha256"] != geometry["benchmarkSha256"]
                    or manifest["developmentSha256"] != development["developmentSha256"]):
                raise ValueError("Connected Mini factor artifact changed its original registered paired data")
            verify_mini_connected_sources(engine / _STAGE, descriptor["sha256"], policy=policy, cancelled=cancelled)
            bank = original["selectedLinkBank"]
            if _regional_file(engine, bank["path"], policy, cancelled) != {key: bank[key] for key in ("path", "bytes", "sha256")}:
                raise ValueError("Connected Mini factor artifact lost its unchanged original link bank or application closure")
            verify_application_state(engine, original["applicationState"], policy, cancelled)
            _verify_regional_overlays(engine, descriptor, sources, policy, cancelled)
            _verify_stage(engine, folder, manifest, original, prospective, descriptor, policy, cancelled)
            bindings = {key: manifest[key] for key in ("brainId", "operationId", "rootSha256", "architectureSha256", "patchSha256",
                "baseParameterChecksum", "candidateParameterChecksum", "benchmarkSha256", "developmentSha256")}
            if (set(evaluation) != {"format", "version", "status", "promotionAuthorized", "original", "candidate",
                        "originalPairedScoreSha256", "candidatePairedScoreSha256", "statistics", *bindings,
                        *({_RECALL_FIELD} if _RECALL_FIELD in evaluation else set())}
                    or evaluation["format"] != _EVAL_FORMAT or type(evaluation["version"]) is not int or evaluation["version"] != 1
                    or evaluation["status"] != "passed" or evaluation["promotionAuthorized"] is not False
                    or any(evaluation[key] != value for key, value in bindings.items())
                    or not is_mini_connected_digest(evaluation["originalPairedScoreSha256"])
                    or not is_mini_connected_digest(evaluation["candidatePairedScoreSha256"])):
                raise ValueError("Connected Mini factor artifact lost its actual registered evaluation receipt")
            if _RECALL_FIELD in evaluation:
                proof = _checked_recall_proof(evaluation[_RECALL_FIELD])
                if source_fence is None or proof["operationId"] != source_fence["operationId"]:
                    raise ValueError("Connected Mini factor recall proof belongs to another installed source operation")
            _evaluation_reports(evaluation["original"], evaluation["candidate"], geometry)
            _require_positive_geometry(evaluation["original"], evaluation["candidate"], evaluation["statistics"])
            _recheck(engine / registration["directory"], registration_witness, cancelled)
            require_snapshot_source_fence(brain_id, original, engine, policy=policy)
        if _files_in(folder, device, wanted) != watched:
            raise ValueError("Connected Mini factor artifact changed while being independently inspected")
        return manifest, prospective, prospective_sha


def read_mini_connected_factor_candidate(storage, brain_id, candidate_id, manifest_sha256, policy, *, cancelled=None):
    """Read-only review requires the live saved Root to still be the original."""
    if (type(policy) is not ResourcePolicy or type(candidate_id) is not str or _CANDIDATE.fullmatch(candidate_id) is None
            or not is_mini_connected_digest(manifest_sha256) or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini factor artifact needs exact isolated candidate identity and native payer")
    engine = _storage(storage)
    if engine.parent.name != brain_id or policy.probe_path.resolve(strict=True) != engine:
        raise ValueError("Connected Mini factor artifact belongs to another storage owner")
    with (_record(engine, "brain.json", policy) as (original, root_sha),
          _record(engine / _STAGE, _SOURCE_MANIFEST, policy) as (source, _)):
        manifest, _, prospective_sha = _read_mini_connected_factor_candidate(engine, original, root_sha,
            validate_mini_connected_architecture(source), engine / _NAMESPACE / candidate_id, manifest_sha256, policy, cancelled=cancelled)
    return {"format": "omni-mini-connected-factor-candidate-receipt", "version": 1,
        "brainId": brain_id, "operationId": manifest["operationId"], "candidateId": candidate_id, "candidateManifestSha256": manifest_sha256,
        "originalRootSha256": root_sha, "evaluationSha256": manifest["evaluationSha256"], "prospectiveRootSha256": prospective_sha,
        "candidateParameterChecksum": manifest["candidateParameterChecksum"], "promotionAuthorized": False}


def evaluate_mini_connected_factor_patch(brain, operation_id, raw, *, cancelled=None, unlearning_recall=None):
    """One bounded direct edit, real protected paired evaluation, no install."""
    if (type(operation_id) is not str or _ID.fullmatch(operation_id) is None or current_generation_invocation() is not None
            or cancelled is not None and not callable(cancelled) or brain.brain_id.startswith("sidechat-")):
        raise ValueError("Connected Mini factor evaluation needs the original quiet managed owner and operation")
    mount, hosts = _mounted_graph(brain)
    worker, policy = mount.request.worker, brain.resource_policy
    worker._require_connected_mini_nap_quiet(brain.brain_id)
    root, root_sha = mount.checkpoint.selected_root, mount.root_sha256
    patch, region_index, owner_name = validate_mini_connected_factor_patch(raw, brain.brain_id)

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    descriptor = mount.require_checkpoint_authority(worker, brain, operation_id)
    if ("connectedExecution" in root or "applicationState" not in root
            or len(root.get("selectedRegions", [])) != len(descriptor["regions"])):
        raise ValueError("Connected Mini first needs a quiet complete saved regional/application generation")
    recall = None if unlearning_recall is None else _recall_request(brain, operation_id, unlearning_recall)
    owner = _projection(hosts, region_index, owner_name)
    if sum(current is owner for name, current in _inspection_targets(brain) if name == patch["target"]) != 1:
        raise ValueError("Connected Mini factor edit was not aimed at its exact native inspection target")
    before = brain.parameter_checksum()
    if before != patch["baseParameterChecksum"]:
        raise ValueError("Connected Mini factor patch is stale; inspect the current original factors")
    _verify_values(owner, patch["edits"], "expectedValue")
    source = _OriginalNapBinding(root_sha, before, descriptor["sha256"])
    original_seal = owner._publication
    no_training_records = frozenset()  # Direct scalar edit; there is no invented teacher or training corpus.
    pending = None
    baseline_recall = None
    with _open_nap_evidence(mount.request.storage, brain.brain_id, policy,
            expected_root_sha256=root_sha, cancelled=stopped, brain=brain) as evidence:
        if evidence is None:
            raise ValueError("Connected Mini factor edit requires its registered token, modality and tool holdouts")
        manifest = evidence.geometry
        codec = _ExistingCodec(brain.brain_id, stopped)
        scores = _OwnedPairedScores(brain.engine_path, policy)
        left, right = scores.root / "original.jsonl", scores.root / "teacher.jsonl"
        try:
            with _private_arm(brain, mount, hosts, operation_id, source, stopped, "factor-baseline") as baseline:
                original = _Format9GeometryReadout(brain, baseline.checkpoint.decoder, baseline.cortex, baseline.training_window, stopped, codec)
                first = _score(original, original=brain, manifest=manifest, excluded=no_training_records, stopped=stopped,
                    path=left, writer=scores.create)
                if baseline.cortex.learned_checksum() != before:
                    raise RuntimeError("Connected Mini registered baseline changed the original private learned factors")
                if recall is not None:
                    baseline_recall = _recall_verdict(baseline, recall[0], before)
                    if _check_recall_authority(brain, recall[1]["operationId"]) != recall[2]:
                        raise PermissionError("Connected Mini paired recall lost its original scoped source policy")
            del original
            with _private_arm(brain, mount, hosts, operation_id, source, stopped, "factor-candidate") as candidate:
                checkpoint, cortex = candidate.checkpoint, candidate.cortex
                edited_owner = _projection(cortex._hosts, region_index, owner_name)
                old_seals = _all_owner_seals(checkpoint, cortex)
                if (edited_owner is owner or edited_owner._pager is owner._pager or old_seals.get(edited_owner) != original_seal
                        or cortex.learned_checksum() != before):
                    raise ValueError("Connected Mini factor candidate is not its actual detached identical baseline")
                predicted = _apply_private_factor_values(edited_owner, patch["edits"], policy, cancelled=stopped)
                _verify_values(edited_owner, patch["edits"], "value")
                new_seals = _all_owner_seals(checkpoint, cortex)
                actual = new_seals[edited_owner]
                new_streams = dict(zip(edited_owner._sizes, actual.digests, strict=True))
                old_streams = dict(zip(edited_owner._sizes, original_seal.digests, strict=True))
                after = cortex.learned_checksum()
                if (new_seals.keys() != old_seals.keys() or actual.revision != original_seal.revision + 1 or after == before
                        or new_streams != predicted or all(old_streams.get(key) == new_streams.get(key) for key in (_WEIGHTS, _BIAS))
                        or any(old_seals[other] != seal for other, seal in new_seals.items() if other is not edited_owner)):
                    raise RuntimeError("Connected Mini factor edit changed more than its physically requested exact factor streams")
                proposed = _Format9GeometryReadout(brain, checkpoint.decoder, cortex, candidate.training_window, stopped, codec)
                second = _score(proposed, original=brain, manifest=manifest, excluded=no_training_records, stopped=stopped,
                    path=right, writer=scores.create)
                left_scores, right_scores = first.pop("pairedScores"), second.pop("pairedScores")
                _evaluation_reports(first, second, manifest)
                with policy.reserve_ram(4 * 1024 * 1024, "Connected Mini exact direct factor paired statistics"):
                    statistics = paired_improvement_statistics(left, right, left_scores, right_scores, objectives=_OBJECTIVES)
                if cortex.learned_checksum() != after or _all_owner_seals(checkpoint, cortex) != new_seals:
                    raise RuntimeError("Connected Mini factor evaluator changed the private candidate")
                fields = {"brainId": brain.brain_id, "operationId": operation_id, "rootSha256": root_sha, "architectureSha256": descriptor["sha256"],
                    "patchSha256": _sha(patch), "baseParameterChecksum": before, "candidateParameterChecksum": after,
                    "benchmarkSha256": manifest["benchmarkSha256"], "developmentSha256": evidence.development["developmentSha256"]}
                evaluation = {"format": _EVAL_FORMAT, "version": 1, "status": "passed", **fields,
                    "original": first, "candidate": second, "statistics": statistics,
                    "originalPairedScoreSha256": left_scores["sha256"], "candidatePairedScoreSha256": right_scores["sha256"],
                    "promotionAuthorized": False}
                try:
                    _require_positive_geometry(first, second, statistics)
                except MiniConnectedNapEvaluationNotImproved:
                    evaluation["status"] = "not-improved"
                host = cortex._hosts[region_index]
                protected_core = None
                if recall is not None and evaluation["status"] == "passed":
                    request, binding, original_fence = recall
                    if baseline_recall is None or baseline_recall[0] is not True:
                        evaluation["status"] = "not-improved"
                    else:
                        if _check_recall_authority(brain, binding["operationId"]) != original_fence:
                            raise PermissionError("Connected Mini cannot reuse a stale paired recall source policy")
                        # The native staged bytes keep their selected regional
                        # controls, not the later private recall's scratch.
                        protected_core = _preserve_core_before_recall(candidate, host, policy, stopped)
                        candidate_recall = _recall_verdict(candidate, request, after)
                        if _check_recall_authority(brain, binding["operationId"]) != original_fence:
                            raise PermissionError("Connected Mini paired recall lost its original scoped source policy")
                        if candidate_recall is None or candidate_recall[0] is not False:
                            evaluation["status"] = "not-improved"
                        else:
                            evaluation[_RECALL_FIELD] = _checked_recall_proof({"format": _RECALL_FORMAT, "version": 1, **binding,
                                "baselineResponseSha256": baseline_recall[1], "candidateResponseSha256": candidate_recall[1],
                                "baselineRecalled": True, "candidateRecalled": False, "learningPerformed": False,
                                "contextRetained": False, "erasureProven": False})
                if evaluation["status"] == "passed":
                    engine = brain.engine_path
                    device = engine.lstat().st_dev
                    bucket = engine / _NAMESPACE
                    policy.require_disk(0, "Connected Mini factor candidate original storage")
                    bucket.mkdir(mode=0o700, exist_ok=True)
                    _directory(bucket, device)
                    folder = bucket / uuid.uuid4().hex
                    folder.mkdir(mode=0o700)
                    _directory(folder, device)
                    _check(stopped)
                    prospective = _stage_cohort(engine, folder, root, host, region_index, policy, stopped, sealed_core=protected_core)
                    future_regions = prospective["selectedRegions"]
                    staged = {"format": _FORMAT, "version": 1, "candidateId": folder.name, **fields,
                        "patch": patch, "regionIndex": region_index, "originalCore": root["selectedRegions"][region_index]["core"],
                        "candidateCore": future_regions[region_index]["core"], "evaluationSha256": _sha(evaluation),
                        "prospectiveRootSha256": _sha(prospective), "files": _regional_receipts(future_regions),
                        "factorLayout": {**mini_layout_record(edited_owner.layout), "hasBias": edited_owner._has_bias},
                        "ownerStreams": _owner_streams((("forest", host.forest), ("memory", host.memory.module_root)), host.owners()),
                        "promotionAuthorized": False}
                    _verify_stage(engine, folder, staged, root, prospective, descriptor, policy, stopped)
                    if cortex.learned_checksum() != after or _all_owner_seals(checkpoint, cortex) != new_seals:
                        raise RuntimeError("Connected Mini factor artifact no longer represents its evaluated private owner")
                    pending = folder, staged, prospective
                del proposed, edited_owner, old_seals, new_seals, checkpoint, cortex
        finally:
            scores.close()
    mount.require_checkpoint_authority(worker, brain, operation_id)
    if mount.root_sha256 != root_sha or brain.parameter_checksum() != before or owner._publication != original_seal:
        raise RuntimeError("Connected Mini factor evaluation lost its unchanged original owner")
    if recall is not None and _check_recall_authority(brain, recall[1]["operationId"]) != recall[2]:
        raise PermissionError("Connected Mini private factor result lost its original authorized source policy")
    _check(stopped)
    artifact = None
    if pending is not None:
        folder, staged, prospective = pending
        if _write_json(folder / _PROPOSED, prospective, policy) != staged["prospectiveRootSha256"]:
            raise RuntimeError("Connected Mini prospective factor Root changed before private materialization")
        if _write_json(folder / _EVALUATION, evaluation, policy) != staged["evaluationSha256"]:
            raise RuntimeError("Connected Mini exact paired result changed before private materialization")
        _check(stopped)
        stamp = _write_json(folder / _MANIFEST, staged, policy)
        artifact = read_mini_connected_factor_candidate(mount.request.storage, brain.brain_id, folder.name, stamp, policy, cancelled=stopped)
    return {"format": "omni-mini-connected-factor-proposal", "version": 1, "brainId": brain.brain_id, "operationId": operation_id,
        "evaluation": evaluation, "candidate": artifact, "promotionAuthorized": False}


__all__ = ["validate_mini_connected_factor_patch", "evaluate_mini_connected_factor_patch", "read_mini_connected_factor_candidate"]
