"""Independent evidence boundary for autonomous whole-task practice.

This is not a learning issuer or a quality guarantee. It binds the original
native decision-head inventory, an isolated candidate's real selected-byte
update, and independently replayed host-file tasks. The existing evolution
baseline/evaluation must retain the proof-file hash independently: a JSON
self-hash alone does not authorize promotion. No Nap completion protocol is
accepted here.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
import re


METHOD = "autonomous-whole-task-practice-v1"
BASELINE_FORMAT = "omni-autonomous-practice-baseline"
PROOF_FORMAT = "omni-autonomous-practice-proof"
VERSION = 1
_ROOT_NAMES = ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SAFE = (1 << 53) - 1


def _hash(value, description):
    if type(value) is not str or _HEX.fullmatch(value) is None:
        raise ValueError("Practice proof requires an exact " + description + " SHA256")
    return value


def _int(value, description, minimum=0):
    if type(value) is not int or not minimum <= value <= _SAFE:
        raise ValueError("Practice proof requires an exact " + description)
    return value


def _finite(value, description):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Practice proof requires a finite " + description)
    return value


def _json_parts(value):
    active = set()
    def validate(item, depth):
        if depth > 128:
            raise ValueError("Practice proof DATA nesting is excessive")
        if type(item) in (dict, list, tuple):
            if id(item) in active:
                raise ValueError("Practice proof DATA cannot contain a cycle")
            active.add(id(item))
            if type(item) is dict:
                if any(type(key) is not str for key in item):
                    raise ValueError("Practice proof object keys must be strings")
                children = item.values()
            else:
                children = item
            # Traverse with O(depth) auxiliary state instead of materializing
            # another list of every public token and structural mask entry.
            for child in children:
                validate(child, depth + 1)
            active.remove(id(item))
        elif type(item) is int:
            if not -_SAFE <= item <= _SAFE:
                raise ValueError("Practice proof integer exceeds exact JSON range")
        elif type(item) is float:
            _finite(item, "DATA number")
        elif item is not None and type(item) not in (str, bool):
            raise ValueError("Practice proof accepts JSON DATA, not live authority")
    validate(value, 0)
    return json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).iterencode(value)


def proof_sha256(value):
    result = hashlib.sha256()
    for part in _json_parts(value):
        result.update(part.encode("utf-8"))
    return result.hexdigest()


def _copy(value, policy=None):
    size = sum(len(part.encode("utf-8")) for part in _json_parts(value))
    with policy.reserve_ram(65536 + size * 8, "Autonomous practice immutable proof DATA") if policy else nullcontext():
        return json.loads("".join(_json_parts(value)))


def _seal(body, policy=None):
    value = _copy(body, policy)
    return {**value, "sha256": proof_sha256(value)}


def _sealed(value, kind, fields):
    if (type(value) is not dict or set(value) != fields | {"format", "version", "sha256"}
            or value["format"] != kind or type(value["version"]) is not int or value["version"] != VERSION):
        raise ValueError("Practice proof has another closed schema or version")
    _hash(value["sha256"], "seal")
    if value["sha256"] != proof_sha256({key: item for key, item in value.items() if key != "sha256"}):
        raise ValueError("Practice proof differs from its independently retained DATA seal")
    return value


def _tensor(value):
    return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}


def _owner(value):
    from .ultra_torch import UltraPackedLinear, UltraPackedEmbedding
    return value.owner if type(value) in (UltraPackedLinear, UltraPackedEmbedding) else value


def _protected_subtrees(roots, selected):
    """Actual maximal learned subtrees, never a fabricated native registry."""
    from .basic_packed_owner import BasicPackedOwner
    selected_ids = {id(owner) for owner in selected}
    information, visiting = {}, set()

    def inspect(node):
        identity = id(node)
        if identity in visiting:
            raise ValueError("Practice original model contains a module cycle")
        if identity in information:
            return information[identity]
        visiting.add(identity)
        children = [inspect(child) for child in node._modules.values() if child is not None]
        learned = (type(node) is BasicPackedOwner or any(value is not None for value in node._parameters.values())
            or callable(getattr(node, "authoritative_packed_tensors", None)))
        result = (identity in selected_ids or any(row[0] for row in children), learned or any(row[1] for row in children))
        information[identity] = result
        visiting.remove(identity)
        return result

    for root in roots:
        inspect(root)
    output, seen = [], set()

    def choose(node):
        identity = id(node)
        if identity in seen or identity in selected_ids:
            return
        seen.add(identity)
        includes_selected, learned = information[identity]
        if learned and not includes_selected:
            output.append(node)
        else:
            for child in node._modules.values():
                if child is not None:
                    choose(child)

    for root in roots:
        choose(root)
    return tuple(output)


def _protected_checksum(brain, roots, selected, family):
    """Retain learned source bytes; exclude incidental activity/RNG epochs."""
    if family == "mini":
        from .mini_practice_credit import mini_practice_stream_sha256
        # The six module roots omit the separately owned associative memory.
        # Use the issued host's complete census, including that substrate.
        return mini_practice_stream_sha256(brain, tuple(owner for owner in brain._mini_native_host.owners()
            if owner not in selected), include_revisions=True)
    reserve = getattr(brain, "_reserve_core_diagnostic_state", None)
    if family == "ultra":
        from .ultra_evolution_random import actual_native_host
        from .ultra_native_fingerprint import ultra_native_checksum_except_projections
        host = actual_native_host(brain)
        if host is None:
            raise ValueError("Practice needs its actual registered Ultra host")
        return ultra_native_checksum_except_projections((*roots, *host.result.substrate_owners), selected, reserve=reserve)
    protected = _protected_subtrees(roots, selected)
    if family == "basic":
        from .basic_parameter_accounting import basic_parameter_checksum
        if not protected:
            raise ValueError("Practice cannot omit the protected Basic feature core")
        result = basic_parameter_checksum(protected, include_memory=True, reserve=reserve)
        if result is None:
            raise ValueError("Practice lost its real Basic native source closure")
        return result
    from .brain import AdaptiveBrain
    return AdaptiveBrain._module_parameter_checksum(brain, protected, reserve=reserve)


def _selected_page_layouts(path, projection):
    """Only exact native16 contact pages may grow inside a selected owner."""
    from torch import nn
    from .packed_connections import PackedContactPage, PooledParallelConnections
    projection.parallel_connections.validate_bounded_state_load()
    result = {}
    for suffix, node in projection.named_modules():
        if suffix and type(node) not in (PooledParallelConnections, PackedContactPage, nn.ModuleDict):
            raise ValueError("Practice selected projection has an undeclared neural child")
        expected = ({"_packed_forward_weight", "_packed_forward_bias", "_packed_forward_scale", "_online_learning_rate",
            "_autograd_trigger", "_connection_state", "_bias_connection_state", "_row_stability", "_bias_row_stability"}
            if not suffix else {"_next_page"} if type(node) is PooledParallelConnections else
            {"_packed_sign", "_connection_state", "_record_meta", "_sort_order"} if type(node) is PackedContactPage else set())
        if set(node._buffers) != expected or any(value is not None for value in node._parameters.values()):
            raise ValueError("Practice selected projection changed its native representation")
        if type(node) is not PackedContactPage:
            continue
        pager = getattr(node, "_native_core_pager", None)
        cold = {} if pager is None or node not in pager._owners else pager._owners[node].cold
        for name, value in node._buffers.items():
            if name in node._non_persistent_buffers_set:
                continue
            value = value if value is not None else cold.get(name)
            if value is not None:
                result["core:" + path + "." + suffix + "." + name] = _tensor(value)
    return result


def audit_mini_practice_packed_owners(brain):
    """Validate actual changed representation, not a ternary/substrate proxy."""
    from .chat_finalization import _ReadOnlyOriginals
    from .mini_paged_owner import _bytes_view, _verify_pair
    from .mini_practice_credit import mini_practice_inventory

    inventory = mini_practice_inventory(brain)
    pager = brain.core_pager
    with pager._lock, brain.resource_policy.reserve_ram(262144, "Mini practice decision packed/master audit"):
        for _path, _view, owner in inventory:
            with owner._scope(pager) as pin:
                buffers = dict(pin.buffers)
                with _ReadOnlyOriginals(buffers.values()):
                    owner._verify_digests(buffers, owner._publication)
                    _verify_pair(owner.layout, {name: _bytes_view(value) for name, value in buffers.items()})
                    pin.require()
    return {"format": "omni-mini-packed-practice-audit", "coverage": 1.0, "violations": [],
        "ownerPaths": [path for path, _view, _owner in inventory], "originalMastersMatchPacked": True}


def _live_state(brain):
    """Derive decision owners and protected geometry from the actual brain."""
    from .autonomous_practice_policy import select_practice_targets, practice_target_geometry
    from .nap_gradients import _inventory, _selected_sha256
    from .basic_packed_owner import BasicPackedOwner
    from .model import PackedAdaptiveBitLinear
    from .packed_connections import PooledParallelConnections
    roots = tuple(brain._trainable_modules())
    if len(roots) != len(_ROOT_NAMES) or any(root is not getattr(brain, name) for name, root in zip(_ROOT_NAMES, roots)):
        raise ValueError("Practice proof requires the original complete six-root brain")
    targets = select_practice_targets(brain)
    count = sum(1 for root in roots for _ in root.modules())
    with brain.resource_policy.reserve_ram(65536 + count * 8192, "Practice native ownership and geometry proof"):
        if brain.__dict__.get("_mini_native_host") is not None:
            from .mini_practice_credit import (mini_practice_inventory, mini_practice_owner_descriptors,
                mini_practice_stream_sha256)
            family = "mini"
            inventory = mini_practice_inventory(brain)
            if targets != tuple((path, view) for path, view, _owner in inventory):
                raise ValueError("Practice Mini native owners differ from the actual policy heads")
            selected = tuple(owner for _name, _view, owner in inventory)
            selected_digest = mini_practice_stream_sha256(brain, selected)
            owners = list(mini_practice_owner_descriptors(inventory))
        else:
            _, _, family, entries, _, _ = _inventory(brain, tuple(module for _, module in targets))
            selected = tuple(owner for _name, owner, *_ in entries)
            # The common native byte encoding binds the actual issued update,
            # without accepting any Nap method receipt or model operation.
            selected_digest = _selected_sha256(brain, family, entries, None)
            owners = sorted(({"name": name, "shape": [rows, columns], "bias": bias, "family": family}
                for name, _owner, rows, columns, bias in entries), key=lambda row: row["name"])
        pool_ids = {id(owner.parallel_connections.pages) for owner in selected if family == "standard"}
        mutable_prefixes, paths, graph, tensors, pages = set(), {}, [], {}, {}
        for root_name, root in zip(_ROOT_NAMES, roots):
            for relative, node in root.named_modules(remove_duplicate=False):
                path = root_name + ("." + relative if relative else "")
                paths.setdefault(id(node), []).append(path)
                if id(node) in pool_ids:
                    mutable_prefixes.add(path + ".")
                if any(path.startswith(prefix) for prefix in mutable_prefixes):
                    continue
                dimensions = {}
                for field in ("in_features", "out_features", "dimensions", "embedding_dim", "num_embeddings", "n_heads",
                        "head_dim", "width", "rank", "input_size", "hidden_size", "neurons", "idea_dim", "weight_shape", "bias_columns"):
                    value = vars(node).get(field)
                    if type(value) in (int, str, bool, tuple, list):
                        dimensions[field] = value
                graph.append({"path": path, "class": type(node).__module__ + "." + type(node).__qualname__,
                    "children": [] if id(node) in pool_ids else list(node._modules), "dimensions": dimensions})
                pager = getattr(node, "_native_core_pager", None)
                cold = {} if pager is None or node not in pager._owners else pager._owners[node].cold
                for key, value in (*node._parameters.items(), *node._buffers.items()):
                    if key in node._non_persistent_buffers_set:
                        continue
                    value = value if value is not None else cold.get(key)
                    if value is not None:
                        tensors["core:" + path + "." + key] = _tensor(value)
                if type(node) is PooledParallelConnections and id(node.pages) not in pool_ids:
                    node.validate_bounded_state_load()
        native, growth = [], None
        if family == "basic":
            from .basic_learning import basic_domain_for_brain
            from .basic_brain_growth import basic_brain_growth_record
            domain = basic_domain_for_brain(brain)
            if domain is None:
                raise ValueError("Practice has no original Basic ownership domain")
            growth = basic_brain_growth_record(domain)
            for name, owner in domain._inventory():
                if type(owner) is not BasicPackedOwner:
                    raise ValueError("Practice Basic domain contains a foreign owner")
                native.append({"name": name, "paths": sorted(paths.get(id(owner), [name])),
                    "shape": [owner.layout.rows, owner.layout.columns], "bias": owner.layout.bias, "format": "plain-ternary"})
        elif family == "ultra":
            from .ultra_evolution_random import actual_native_host
            from .ultra_connected_ownership import encoded_identity, scope_for_roots
            from .ultra_native_factory import REGISTRY_DOMAIN
            from .ultra_native_growth_journal import encode_record
            host, scope = actual_native_host(brain), scope_for_roots(roots)
            if host is None:
                raise ValueError("Practice has no original Ultra host")
            domains = {id(node.__dict__[REGISTRY_DOMAIN]): node.__dict__[REGISTRY_DOMAIN]
                for root in roots for node in root.modules() if REGISTRY_DOMAIN in node.__dict__}
            growth = {}
            for domain in domains.values():
                domain._current()
                growth[str(domain.lifetime._receipt["owner"])] = [encode_record(record) for record in domain._growth_history]
            for owner in host.result.owners:
                native.append({"name": encoded_identity(scope, owner), "paths": sorted(paths.get(id(owner), [])),
                    "shape": list(owner.matrix.shape), "biasShape": None if owner.bias_matrix is None else list(owner.bias_matrix.shape),
                    "format": owner.activity_state_format})
        elif family == "mini":
            for owner in brain._mini_native_host.owners():
                native.append({"name": owner._name, "paths": sorted(paths.get(id(owner), [])),
                    "class": type(owner).__module__ + "." + type(owner).__qualname__,
                    "streamBytes": dict(owner._sizes)})
        else:
            seen = set()
            for root in roots:
                for node in root.modules():
                    if type(node) is PackedAdaptiveBitLinear and id(node) not in seen:
                        seen.add(id(node))
                        native.append({"name": paths[id(node)][0], "paths": sorted(paths[id(node)]),
                            "shape": [node.out_features, node.in_features], "bias": node.has_bias, "format": "native16"})
            for owner in selected:
                for path in paths[id(owner)]:
                    pages.update(_selected_page_layouts(path, owner))
        # Preserve any earlier saved additional memory exactly; practice does
        # not install, remove, reset, schedule or train those contacts.
        from .nap_state import capture_nap_state
        return _copy({"family": family, "targets": list(practice_target_geometry(brain)), "selectedOwners": owners,
            "targetAliases": sorted({path for _name, projection in targets for path in paths[id(projection)]}),
            "selectedParameterSha256": selected_digest, "protectedParameterSha256": _protected_checksum(brain, roots, selected, family),
            "modelGraph": graph, "nativeOwners": sorted(native, key=lambda row: row["name"]), "tensorLayout": tensors,
            "selectedContactPages": pages, "growth": growth, "retainedAdditionalMemory": capture_nap_state(brain)}, brain.resource_policy)


_STATE_FIELDS = {"family", "targets", "selectedOwners", "targetAliases", "selectedParameterSha256", "protectedParameterSha256", "modelGraph",
    "nativeOwners", "tensorLayout", "selectedContactPages", "growth", "retainedAdditionalMemory"}


def _state(value):
    if type(value) is not dict or set(value) != _STATE_FIELDS or value["family"] not in ("basic", "standard", "ultra", "mini"):
        raise ValueError("Practice native state has another closed schema")
    for key in ("selectedParameterSha256", "protectedParameterSha256"):
        _hash(value[key], key)
    targets, paths = value["targets"], []
    if type(targets) is not list or not targets:
        raise ValueError("Practice omitted the actual existing decision targets")
    for target in targets:
        if (type(target) is not dict or set(target) != {"path", "family", "rows", "columns", "bias"}
                or type(target["path"]) is not str or not target["path"].startswith("decoder.")
                or ".nap_levels" in target["path"] or target["family"] != value["family"] or type(target["bias"]) is not bool):
            raise ValueError("Practice target is not an original native decision projection")
        _int(target["rows"], "target rows", 1); _int(target["columns"], "target columns", 1)
        paths.append(target["path"])
    if paths != sorted(set(paths)):
        raise ValueError("Practice target paths must be canonical and unique")
    aliases = value["targetAliases"]
    if (type(aliases) is not list or any(type(path) is not str or not path for path in aliases)
            or aliases != sorted(set(aliases)) or not set(paths) <= set(aliases)):
        raise ValueError("Practice targets lost their actual shared-owner aliases")
    owners = value["selectedOwners"]
    if type(owners) is not list or len(owners) != len(targets):
        raise ValueError("Practice target geometry lost actual owner coverage")
    names = []
    for owner in owners:
        if (type(owner) is not dict or set(owner) != {"name", "shape", "bias", "family"}
                or type(owner["name"]) is not str or not owner["name"] or type(owner["shape"]) is not list
                or len(owner["shape"]) != 2 or type(owner["bias"]) is not bool or owner["family"] != value["family"]):
            raise ValueError("Practice selected native owner descriptor is foreign")
        for size in owner["shape"]:
            _int(size, "owner shape", 1)
        names.append(owner["name"])
    if names != sorted(set(names)):
        raise ValueError("Practice selected owner identities are not unique and canonical")
    if value["family"] == "mini":
        from .mini_practice_credit import MINI_PRACTICE_TARGET_PATHS
        if (tuple(paths) != MINI_PRACTICE_TARGET_PATHS or names != paths or aliases != paths
                or any(owner["shape"] != [target["rows"], target["columns"]] or owner["bias"] is not target["bias"]
                       for owner, target in zip(owners, targets))):
            raise ValueError("Practice Mini requires the exact original standalone decision-head owners")
    if any(type(value[key]) is not list for key in ("modelGraph", "nativeOwners")) or any(
            type(value[key]) is not dict for key in ("tensorLayout", "selectedContactPages")):
        raise ValueError("Practice omitted original model closure")
    if value["family"] != "standard" and value["selectedContactPages"]:
        raise ValueError("Practice cannot add tensor pages to this native representation")
    from .packed_connections import PooledParallelConnections, CONTACT_PAGE_CAPACITY
    allowed = {"_packed_sign": [1, CONTACT_PAGE_CAPACITY // 4], "_connection_state": [1, CONTACT_PAGE_CAPACITY],
        "_record_meta": [CONTACT_PAGE_CAPACITY, 10]}
    for path, spec in value["selectedContactPages"].items():
        match = re.fullmatch(r"core:(.+)\.parallel_connections\.pages\.([^.]+)\.([^.]*)", path)
        if (match is None or match.group(1) not in aliases or match.group(3) not in allowed or type(spec) is not dict
                or set(spec) != {"shape", "dtype"} or spec["shape"] != allowed[match.group(3)] or spec["dtype"] != "uint8"):
            raise ValueError("Practice may grow only genuine native contacts inside selected existing projections")
        PooledParallelConnections.parse_page_key(match.group(2))
    return value


def _spec_equal(left, right):
    return (type(left) is dict and type(right) is dict and set(left) == set(right) == {"shape", "dtype"}
        and list(left["shape"]) == list(right["shape"])
        and str(left["dtype"]).removeprefix("torch.") == str(right["dtype"]).removeprefix("torch."))


def _unchanged_model(before, after, signature_before, signature_after):
    _state(before); _state(after)
    for key in _STATE_FIELDS - {"selectedParameterSha256", "selectedContactPages"}:
        if before[key] != after[key]:
            raise ValueError("Practice changed original geometry, protected learned state, or retained memory")
    if type(signature_before) is not dict or type(signature_after) is not dict or set(signature_before) != set(signature_after):
        raise ValueError("Practice changed its complete saved architecture signature")
    for key, previous in signature_before.items():
        current = signature_after[key]
        if before["family"] != "standard" or key not in ("fixedTensors", "tensorInventory"):
            if previous != current:
                raise ValueError("Practice changed original dimensions, owners or protected architecture")
            continue
        if type(previous) is not dict or type(current) is not dict:
            raise ValueError("Practice requires the saved original tensor inventory")
        for name, spec in previous.items():
            if name in before["selectedContactPages"]:
                if name in current and (name not in after["selectedContactPages"] or not _spec_equal(current[name], after["selectedContactPages"][name])):
                    raise ValueError("Practice changed native selected contact representation")
            elif name not in current or not _spec_equal(spec, current[name]):
                raise ValueError("Practice changed or removed an original saved tensor")
        if any(name not in after["selectedContactPages"] or not _spec_equal(spec, after["selectedContactPages"][name])
                for name, spec in current.items() if name not in previous):
            raise ValueError("Practice added a neural module rather than native plastic contacts")
    return True


_BASE_FIELDS = {"brainId", "parentParameterSha256", "policySourceSha256", "prepared", "signature", "nativeState"}
_PROOF_FIELDS = {"candidateId", "baselineSha256", "trainingSha256", "manifestSha256", "parentParameterSha256",
    "candidateParameterSha256", "candidateStateSha256", "candidateMetadataSha256", "signature", "nativeState",
    "taskEvidenceSha256", "learningUpdates", "verifiedDiscoverySuccesses", "verifiedReplaySuccesses", "independentEvaluationRequired"}


def _baseline(value):
    from .autonomous_practice import validate_prepared
    _sealed(value, BASELINE_FORMAT, _BASE_FIELDS)
    if type(value["brainId"]) is not str or not value["brainId"]:
        raise ValueError("Practice baseline omitted its actual parent identity")
    _hash(value["parentParameterSha256"], "original parameter")
    _hash(value["policySourceSha256"], "original policy source")
    validate_prepared(value["prepared"])
    if type(value["signature"]) is not dict:
        raise ValueError("Practice baseline omitted its original saved signature")
    _state(value["nativeState"])
    return value


def capture_practice_baseline(brain, signature, prepared):
    from .autonomous_practice import validate_prepared
    from .nap_sampling import policy_source_identity
    validate_prepared(prepared)
    before = _hash(brain.parameter_checksum(), "original parameters")
    native = _live_state(brain)
    policy_source = _hash(policy_source_identity(brain), "original policy source")
    if brain.parameter_checksum() != before:
        raise ValueError("Practice original source changed during proof capture")
    result = _seal({"format": BASELINE_FORMAT, "version": VERSION, "brainId": brain.brain_id,
        "parentParameterSha256": before, "policySourceSha256": policy_source, "prepared": prepared,
        "signature": signature, "nativeState": native}, brain.resource_policy)
    return _baseline(result)


def _episode(row, task, purpose, baseline, evidence_directory, resource_policy, cancelled=None):
    from .autonomous_practice_tasks import verify_persisted_practice_attempt
    if type(row) is not dict or not {"task", "samplingSeed", "attemptPath"} <= set(row) or row["task"] != task:
        raise ValueError("Practice episode is not the exact frozen training task")
    expected_seed = int(proof_sha256([task["contractSha256"], purpose])[:13], 16)
    if _int(row["samplingSeed"], "episode sampling seed") != expected_seed:
        raise ValueError("Practice changed its fixed task sampling seed")
    path = row["attemptPath"]
    if type(path) is not str or not re.fullmatch(r"practice/" + purpose + r"-[0-9a-f]{32}", path):
        raise ValueError("Practice episode is outside its actual candidate evidence namespace")
    receipt = {key: value for key, value in row.items() if key not in {"task", "samplingSeed", "attemptPath"}}
    verified = verify_persisted_practice_attempt(evidence_directory, path, task, receipt, resource_policy=resource_policy, cancelled=cancelled)
    if (verified != receipt or receipt.get("policyBound") is not True or receipt.get("policySha256") != baseline["policySourceSha256"]
            or type(receipt.get("strictSuccess")) is not bool):
        raise ValueError("Practice task evidence is not bound to the actual untouched original policy")
    return receipt


def verify_practice_evaluation_files(prepared, evaluation, *, evidence_directory, resource_policy, cancelled=None):
    """Replay every final held-out file job without loading or running a model."""
    from .autonomous_practice import validate_prepared
    validate_prepared(prepared)
    if (type(evaluation) is not dict or set(evaluation) != {"manifestSha256", "policySha256", "episodes", "strictSuccesses", "complete", "parametersUnchanged"}
            or evaluation["manifestSha256"] != prepared["manifestSha256"] or evaluation["complete"] is not True
            or evaluation["parametersUnchanged"] is not True or type(evaluation["episodes"]) is not list
            or len(evaluation["episodes"]) != len(prepared["holdoutTasks"])):
        raise ValueError("Practice evaluation omitted exact independent whole-task coverage")
    source = _hash(evaluation["policySha256"], "evaluation policy source")
    identities, paths, successes = set(), set(), 0
    for task, row in zip(prepared["holdoutTasks"], evaluation["episodes"]):
        receipt = _episode(row, task, "holdout", {"policySourceSha256": source}, evidence_directory, resource_policy, cancelled)
        if receipt["attemptId"] in identities or row["attemptPath"] in paths:
            raise ValueError("Practice evaluation reused an independent held-out attempt")
        identities.add(receipt["attemptId"]); paths.add(row["attemptPath"])
        successes += int(receipt["strictSuccess"])
    if _int(evaluation["strictSuccesses"], "verified evaluation successes") != successes:
        raise ValueError("Practice evaluation success count differs from actual host-file verification")
    return True


def _decision_terms(record, ordinal, receipt, task, mode, reward, recipe, *, joined=False):
    """Bind exact native sampled support to the real executed file action."""
    from .autonomous_practice_policy import _ArgumentGrammar
    from .autonomous_practice_tasks import practice_contract_for_task, practice_routes
    fields = {"format", "turnId", "ordinal", "publicTokens", "guideSha256", "guideTokenCount", "actualPrefixSha256",
        "featureSha256", "publicFeatureSha256", "schemaFeatureSha256", "routeIndex", "routeMask", "routeLogProbability",
        "argumentTokens", "argumentMasks", "argumentLogProbabilities", "temperature", "action", "valid", "reason", "routesSha256",
        "policySha256", "decisionSha256"}
    if joined:
        fields.add("connectedActivitySha256")
    if (type(record) is not dict or set(record) != fields or record["format"] != "omni-native-practice-decision-v1"
            or record["turnId"] != str(ordinal) or type(record["ordinal"]) is not int or record["ordinal"] != ordinal
            or record["policySha256"] != receipt["policySha256"] or record["temperature"] != recipe["temperature"]
            or type(record["valid"]) is not bool or type(record["reason"]) is not str):
        raise ValueError("Practice credit lost its actual native sampled decision identity")
    if joined:
        _hash(record["connectedActivitySha256"], "sampled joined regional activity")
    digest = proof_sha256({key: value for key, value in record.items() if key not in {"policySha256", "decisionSha256"}})
    if record["decisionSha256"] != digest or receipt["decisionSha256s"][ordinal] != digest:
        raise ValueError("Practice credited decision differs from the exact host-executed policy chain")
    raw_action = json.dumps(record["action"], sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")
    if hashlib.sha256(raw_action).hexdigest() != receipt["steps"][ordinal]["actionSha256"]:
        raise ValueError("Practice credited a different action than the one really executed")
    for key in ("guideSha256", "actualPrefixSha256", "featureSha256", "publicFeatureSha256", "routesSha256"):
        _hash(record[key], key)
    if (type(record["publicTokens"]) is not list or not record["publicTokens"]
            or any(type(token) is not int or not 0 <= token <= _SAFE for token in record["publicTokens"])):
        raise ValueError("Practice decision omitted its actual public conditioning")
    guide_count = _int(record["guideTokenCount"], "separate private guide extent")
    if mode == "reinforce" and guide_count != 0:
        raise ValueError("Practice discovery cannot train private rewrite guidance")
    if guide_count == 0 and (record["guideSha256"] != proof_sha256([])
            or record["actualPrefixSha256"] != proof_sha256(record["publicTokens"])
            or record["featureSha256"] != record["publicFeatureSha256"]):
        raise ValueError("Practice unassisted decision changed its public-only feature source")
    routes = practice_routes(practice_contract_for_task(task))
    if record["routesSha256"] != proof_sha256(routes) or record["routeMask"] != list(range(len(routes) + 1)):
        raise ValueError("Practice sampled routes differ from the independently fixed task capabilities")
    route = _int(record["routeIndex"], "sampled route")
    if route > len(routes) or _finite(record["routeLogProbability"], "sampled route log probability") > 1e-6:
        raise ValueError("Practice sampled route or probability is outside its actual support")
    tokens, masks, probabilities = record["argumentTokens"], record["argumentMasks"], record["argumentLogProbabilities"]
    if (type(tokens) is not list or type(masks) is not list or type(probabilities) is not list
            or len(tokens) != len(masks) or len(tokens) != len(probabilities) or len(tokens) > recipe["maxArgumentBytes"] + 1):
        raise ValueError("Practice sampled argument evidence has another native extent")
    if route == 0:
        if (tokens or record["schemaFeatureSha256"] is not None or record["action"] != {"action": "finish"}
                or record["valid"] is not True or record["reason"] != "sampled-finish"):
            raise ValueError("Practice finish decision acquired invented argument credit")
    else:
        _hash(record["schemaFeatureSha256"], "sampled schema features")
        if not tokens:
            raise ValueError("Practice selected action omitted its sampled argument sequence")
        grammar = _ArgumentGrammar(routes[route - 1]["inputSchema"])
        ended = False
        for index, (token, mask, probability) in enumerate(zip(tokens, masks, probabilities)):
            if (ended or type(token) is not int or type(mask) is not list or mask != list(grammar.allowed())
                    or token not in mask or _finite(probability, "sampled argument log probability") > 1e-6):
                raise ValueError("Practice sampled argument changed its exact structural support")
            grammar.accept(token)
            ended = token == 256
            if index + 1 == recipe["maxArgumentBytes"] and not grammar.complete and index + 1 < len(tokens):
                raise ValueError("Practice continued beyond its real incomplete argument budget")
        if record["valid"]:
            if not ended or record["reason"] != "sampled-typed-arguments":
                raise ValueError("Practice valid arguments lack their actual EOS boundary")
            try:
                arguments = json.loads(bytes(tokens[:-1]).decode("utf-8"))
            except (ValueError, UnicodeError) as error:
                raise ValueError("Practice valid action does not decode from its exact sampled bytes") from error
            if record["action"] != {"action": routes[route - 1]["action"], **arguments}:
                raise ValueError("Practice action differs from its native sampled argument bytes")
        elif (record["action"] != {"action": "invalid", "reason": record["reason"]}
                or record["reason"] not in {"argument-budget", "invalid-argument-json"}):
            raise ValueError("Practice failed arguments changed their actual rejected-action boundary")
    active = mode == "verified-replay" or reward != 0.0
    return (1 + int(route != 0) if active else 0), 1 + len(tokens)


def _training(training, baseline, evidence_directory, resource_policy):
    if (type(training) is not dict or set(training) != {"mode", "steps", "promoted", "allRequestedWindowsCompleted", "practice"}
            or training["mode"] != METHOD or training["promoted"] is not True or training["allRequestedWindowsCompleted"] is not True
            or type(training["steps"]) is not int or training["steps"] != 1):
        raise ValueError("Practice completion needs its one real native candidate update, not a no-op or helper update")
    value = training["practice"]
    fields = {"method", "completed", "sameBrain", "noCritic", "architectureChanged", "manifestSha256", "targetPaths",
        "sourceParameterSha256", "finalParameterSha256", "discovery", "rewrites", "nativeUpdate", "creditProof", "creditMethod",
        "ordinaryLearningChanged", "privateGuidanceExcludedFromTraining", "originalBrainPublished", "improvementEstablished"}
    if (type(value) is not dict or set(value) != fields or value["method"] != METHOD
            or any(value[key] is not True for key in ("completed", "sameBrain", "noCritic", "privateGuidanceExcludedFromTraining"))
            or any(value[key] is not False for key in ("architectureChanged", "ordinaryLearningChanged", "originalBrainPublished", "improvementEstablished"))
            or value["creditMethod"] != "turn-boundary-monte-carlo-reinforce"):
        raise ValueError("Practice completion changed its no-critic, existing-head-only contract")
    prepared, state = baseline["prepared"], baseline["nativeState"]
    paths = [row["path"] for row in state["targets"]]
    if (value["manifestSha256"] != prepared["manifestSha256"] or value["targetPaths"] != paths
            or value["sourceParameterSha256"] != baseline["parentParameterSha256"]):
        raise ValueError("Practice changed the immutable task, owner or parent source binding")
    final = _hash(value["finalParameterSha256"], "candidate parameters")
    if final == baseline["parentParameterSha256"]:
        raise ValueError("Practice did not actually update existing decision parameters")
    update = value["nativeUpdate"]
    fields = {"applied", "sourceSha256", "beforeSelectedSha256", "afterSelectedSha256", "changed", "selectedOwners", "ownerDescriptors", "terms", "loss"}
    if (type(update) is not dict or set(update) != fields or update["applied"] is not True or update["changed"] is not True
            or update["sourceSha256"] != baseline["policySourceSha256"]
            or update["beforeSelectedSha256"] != state["selectedParameterSha256"]):
        raise ValueError("Practice native update is not issued from the real original selected source")
    after = _hash(update["afterSelectedSha256"], "updated selected parameters")
    if after == update["beforeSelectedSha256"]:
        raise ValueError("Practice native update changed no selected learned bytes")
    for key in ("selectedOwners", "ownerDescriptors"):
        rows = _copy(update[key])
        if type(rows) is not list or sorted(rows, key=lambda row: row.get("name", "")) != state["selectedOwners"]:
            raise ValueError("Practice native update wrote outside its original decision owners")
    _int(update["terms"], "native objective terms", 1)
    if _finite(update["loss"], "Monte Carlo objective loss") < 0:
        raise ValueError("Practice fixed nonnegative returns cannot give a negative log-loss")
    credit = value["creditProof"]
    if (type(credit) is not dict or set(credit) != {"format", "method", "critic", "ordinaryPolicyChanged", "newNeuralModules",
            "featureCoreFrozen", "targetPaths", "geometryBefore", "geometryAfter", "episodes", "completed", "nativeUpdate"}
            or credit["format"] != "omni-native-whole-task-practice-credit-v1"
            or credit["method"] != "turn-boundary-monte-carlo-and-verified-public-imitation"
            or credit["critic"] is not False or credit["ordinaryPolicyChanged"] is not False or credit["featureCoreFrozen"] is not True
            or type(credit["newNeuralModules"]) is not int or credit["newNeuralModules"] != 0 or credit["completed"] is not True
            or credit["targetPaths"] != paths or credit["geometryBefore"] != state["targets"] or credit["geometryAfter"] != state["targets"]
            or _copy(credit["nativeUpdate"]) != _copy(update)):
        raise ValueError("Practice credit is not the actual frozen-feature native-head learner")
    discovery, rewrites = value["discovery"], value["rewrites"]
    if type(discovery) is not list or len(discovery) != len(prepared["trainingTasks"]) or type(rewrites) is not list:
        raise ValueError("Practice omitted its independently frozen training-task coverage")
    expected, receipts, attempts, paths_seen, rewrite_index, successes, replays = [], [], set(), set(), 0, 0, 0

    def retain(receipt, row, mode):
        if receipt["attemptId"] in attempts or row["attemptPath"] in paths_seen:
            raise ValueError("Practice reused another episode's supposedly fresh file attempt")
        attempts.add(receipt["attemptId"]); paths_seen.add(row["attemptPath"])
        receipts.append({"attemptPath": row["attemptPath"], "receipt": receipt})
        expected.append((mode, receipt, row["task"]))

    for task, row in zip(prepared["trainingTasks"], discovery):
        receipt = _episode(row, task, "discovery", baseline, evidence_directory, resource_policy)
        retain(receipt, row, "reinforce")
        if not receipt["strictSuccess"]:
            continue
        successes += 1
        if rewrite_index >= len(rewrites):
            raise ValueError("Practice omitted the review of an actually successful discovery")
        rewrite = rewrites[rewrite_index]; rewrite_index += 1
        fields = {"reviewAccepted", "runbookSha256", "reviewSha256", "publicReplay", "privateGuidanceExcludedFromTraining"}
        if (type(rewrite) is not dict or type(rewrite.get("reviewAccepted")) is not bool
                or set(rewrite) != fields | ({"freshExecution"} if rewrite.get("reviewAccepted") is True else set())
                or rewrite["publicReplay"] is not True or rewrite["privateGuidanceExcludedFromTraining"] is not True):
            raise ValueError("Practice rewrite lost its review or public-only fresh-execution contract")
        _hash(rewrite["runbookSha256"], "runbook"); _hash(rewrite["reviewSha256"], "runbook review")
        if rewrite["reviewAccepted"]:
            fresh = rewrite["freshExecution"]
            fresh_receipt = _episode(fresh, task, "rewrite", baseline, evidence_directory, resource_policy)
            if fresh_receipt["attemptId"] in attempts or fresh["attemptPath"] in paths_seen:
                raise ValueError("Practice replay must execute in a genuinely fresh attempt")
            attempts.add(fresh_receipt["attemptId"]); paths_seen.add(fresh["attemptPath"])
            receipts.append({"attemptPath": fresh["attemptPath"], "receipt": fresh_receipt})
            if fresh_receipt["strictSuccess"]:
                expected.append(("verified-replay", fresh_receipt, task)); replays += 1
    if rewrite_index != len(rewrites):
        raise ValueError("Practice supplied an unrelated or failed-discovery rewrite")
    episodes = credit["episodes"]
    if type(episodes) is not list or len(episodes) != len(expected):
        raise ValueError("Practice credit omitted or added an unverified episode")
    terms = 0
    for episode, (mode, receipt, task) in zip(episodes, expected):
        if (type(episode) is not dict or set(episode) != {"mode", "verification", "turnReturns", "turnTermCounts", "turnSampledDecisionCounts", "decisionEvidence", "publicOnlyReplay"}
                or episode["mode"] != mode or episode["verification"] != receipt or episode["publicOnlyReplay"] is not (mode == "verified-replay")):
            raise ValueError("Practice credit does not match the actual ordered native decision/verifier chain")
        count = _int(receipt["turns"], "actual sampled turns", 1)
        reward = 1.0 if receipt["strictSuccess"] else 0.0
        expected_returns = [reward * prepared["recipe"]["gammaTurn"] ** (count - index - 1) for index in range(count)]
        if type(episode["turnReturns"]) is not list or len(episode["turnReturns"]) != count:
            raise ValueError("Practice omitted actual turn-boundary Monte Carlo returns")
        for observed, wanted in zip(episode["turnReturns"], expected_returns):
            if _finite(observed, "turn return") != wanted:
                raise ValueError("Practice reward was not issued by whole-task verification")
        counts, sampled_counts, decisions = episode["turnTermCounts"], episode["turnSampledDecisionCounts"], episode["decisionEvidence"]
        if any(type(rows) is not list or len(rows) != count for rows in (counts, sampled_counts, decisions)):
            raise ValueError("Practice native term accounting lost an actual decision")
        for index, (number, sampled, decision) in enumerate(zip(counts, sampled_counts, decisions)):
            expected_terms, expected_decisions = _decision_terms(decision, index, receipt, task, mode, expected_returns[index],
                prepared["recipe"], joined=state["family"] == "mini-connected")
            if (_int(number, "actual decision objective terms") != expected_terms
                    or _int(sampled, "actual sampled decision count", 1) != expected_decisions):
                raise ValueError("Practice objective term counts differ from its actual sampled native decisions")
            terms += number
    if not successes or terms != update["terms"]:
        raise ValueError("Practice completion lacks verified successful task credit or exact native term coverage")
    return {"taskEvidenceSha256": proof_sha256(receipts), "verifiedDiscoverySuccesses": successes,
        "verifiedReplaySuccesses": replays, "learningUpdates": 1}


def seal_practice_training(candidate, signature, training, baseline_proof, *, candidate_id, state_checksum,
        metadata_sha256, evidence_directory):
    baseline = _baseline(baseline_proof)
    result = _training(training, baseline, evidence_directory, candidate.resource_policy)
    state = _live_state(candidate)
    _unchanged_model(baseline["nativeState"], state, baseline["signature"], signature)
    actual = _hash(candidate.parameter_checksum(), "candidate parameters")
    if (actual != training["practice"]["finalParameterSha256"]
            or state["selectedParameterSha256"] != training["practice"]["nativeUpdate"]["afterSelectedSha256"]):
        raise ValueError("Practice completion does not describe the real candidate learned bytes")
    if type(candidate_id) is not str or _ID.fullmatch(candidate_id) is None:
        raise ValueError("Practice candidate identity is malformed")
    return _seal({"format": PROOF_FORMAT, "version": VERSION, "candidateId": candidate_id,
        "baselineSha256": baseline["sha256"], "trainingSha256": proof_sha256(training),
        "manifestSha256": baseline["prepared"]["manifestSha256"], "parentParameterSha256": baseline["parentParameterSha256"],
        "candidateParameterSha256": actual, "candidateStateSha256": _hash(state_checksum, "saved candidate"),
        "candidateMetadataSha256": _hash(metadata_sha256, "saved metadata"), "signature": signature, "nativeState": state,
        **result, "independentEvaluationRequired": True}, candidate.resource_policy)


def verify_practice_proof_bindings(training, baseline_proof, proof, *, candidate_id, state_checksum,
        metadata_sha256, evidence_directory, resource_policy):
    baseline = _baseline(baseline_proof)
    _sealed(proof, PROOF_FORMAT, _PROOF_FIELDS)
    result = _training(training, baseline, evidence_directory, resource_policy)
    expected = {"candidateId": candidate_id, "baselineSha256": baseline["sha256"], "trainingSha256": proof_sha256(training),
        "manifestSha256": baseline["prepared"]["manifestSha256"], "parentParameterSha256": baseline["parentParameterSha256"],
        "candidateParameterSha256": training["practice"]["finalParameterSha256"],
        "candidateStateSha256": _hash(state_checksum, "saved candidate"), "candidateMetadataSha256": _hash(metadata_sha256, "saved metadata"),
        **result, "independentEvaluationRequired": True}
    if any(proof[key] != value for key, value in expected.items()):
        raise ValueError("Practice independent candidate/evidence/evaluation binding changed")
    _unchanged_model(baseline["nativeState"], proof["nativeState"], baseline["signature"], proof["signature"])
    if proof["nativeState"]["selectedParameterSha256"] != training["practice"]["nativeUpdate"]["afterSelectedSha256"]:
        raise ValueError("Practice proof lost its actual native selected-byte result")
    return True


def verify_practice_training(candidate, signature, training, baseline_proof, proof, *, candidate_id,
        state_checksum, metadata_sha256, evidence_directory):
    verify_practice_proof_bindings(training, baseline_proof, proof, candidate_id=candidate_id,
        state_checksum=state_checksum, metadata_sha256=metadata_sha256, evidence_directory=evidence_directory,
        resource_policy=candidate.resource_policy)
    state = _live_state(candidate)
    if state != proof["nativeState"] or _copy(signature) != proof["signature"] or candidate.parameter_checksum() != proof["candidateParameterSha256"]:
        raise ValueError("Practice reloaded candidate differs from its independently sealed native result")
    return True


__all__ = ["capture_practice_baseline", "seal_practice_training", "verify_practice_training",
    "verify_practice_proof_bindings", "verify_practice_evaluation_files", "proof_sha256"]
