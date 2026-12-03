"""File-only custody of native26 inherited cursors and completion results.

Only an issued immutable complete-parent capability can supply source trees.
The existing native checkpoint reader verifies closed payload/diagnostic byte
files; no legacy core16 runtime inventory, neural load or RNG is consulted.
"""
from __future__ import annotations

import re
from pathlib import Path


def validate_native_resume(value, parent_id):
    fields = {"format", "version", "currentParent", "currentMetadataSha256", "bindingId"}
    version = value.get("version") if type(value) is dict else None
    if (type(value) is not dict or type(version) is not int or version not in (1, 2, 3, 4)
            or set(value) != fields | ({"actionAliases"} if version >= 2 else set())
                | ({"effectOutbox", "streamSequenceFloor"} if version >= 3 else set())
                | ({"imaginationChoices", "imaginationIntents"} if version == 4 else set())
            or value["format"] != "omni-ultra-connected-resume-source" or type(value["version"]) is not int
            or any(type(value[key]) is not str or re.fullmatch(r"[a-f0-9]{64}", value[key]) is None
                for key in ("currentMetadataSha256", "bindingId"))):
        raise ValueError("native26 resumed execution needs its exact closed current-parent source proof")
    from .ultra_connected_complete_header import _parent
    _parent(value["currentParent"], parent_id)
    if version >= 2:
        from .connected_execution import inherited_action_id
        aliases = value["actionAliases"]
        if type(aliases) is not list: raise ValueError("native inherited action aliases must be an exact bounded receipt list")
        source_ids, root_ids = set(), set()
        for alias in aliases:
            if (type(alias) is not dict or set(alias) != {"sourceActionId", "rootActionId", "rootBrainId", "rootTurnId", "rootExecutionId"}
                    or any(type(alias[key]) is not str or re.fullmatch(r"[a-f0-9]{32}", alias[key]) is None for key in ("sourceActionId", "rootActionId"))
                    or any(type(alias[key]) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", alias[key]) is None for key in ("rootBrainId", "rootTurnId"))
                    or type(alias["rootExecutionId"]) is not str or re.fullmatch(r"[a-f0-9]{64}", alias["rootExecutionId"]) is None
                    or alias["sourceActionId"] in source_ids or alias["rootActionId"] in root_ids
                    or alias["rootActionId"] != inherited_action_id(alias["rootBrainId"], alias["rootExecutionId"], alias["sourceActionId"])):
                raise ValueError("native inherited action aliases have duplicated or changed original effect identity")
            source_ids.add(alias["sourceActionId"]); root_ids.add(alias["rootActionId"])
    if version >= 3:
        floor, outbox = value["streamSequenceFloor"], value["effectOutbox"]
        if type(floor) is not int or not 0 <= floor <= (1 << 53) - 1 or type(outbox) is not list:
            raise ValueError("native effect outbox needs its exact issued stream frontier")
        seen, previous = set(), -1
        for row in outbox:
            if (type(row) is not dict or set(row) != {"sourceActionId", "streamSequence"}
                    or type(row["sourceActionId"]) is not str or row["sourceActionId"] not in source_ids
                    or row["sourceActionId"] in seen or type(row["streamSequence"]) is not int
                    or not previous < row["streamSequence"] <= floor):
                raise ValueError("native effect outbox duplicated or changed its sealed action/stream identity")
            seen.add(row["sourceActionId"]); previous = row["streamSequence"]
    if version == 4:
        from .ultra_inherited_imagination_files import validate_choice_pointer, validate_intent_pointer
        choices, intents = value["imaginationChoices"], value["imaginationIntents"]
        if type(choices) is not list or type(intents) is not list:
            raise ValueError("native imagination recovery needs exact declared source pointer lists")
        fingerprints, identifiers = set(), set()
        for row in choices:
            validate_choice_pointer(row)
            if row["fingerprint"] in fingerprints: raise ValueError("duplicated original imagination choice")
            fingerprints.add(row["fingerprint"])
        for row in intents:
            validate_intent_pointer(row)
            if row.get("participant") is not None and row["participant"]["sourceBrainId"] != parent_id:
                raise ValueError("native selected participant changed its original private child author")
            if row["sourceActionId"] in identifiers:
                raise ValueError("native imagination intent duplicated its actual selected source identity")
            identifiers.add(row["sourceActionId"])
    return value


def _encoded_map(value):
    if type(value) is not dict or value.get("kind") != "map" or type(value.get("entries")) not in (tuple, list): return None
    result = {}
    for row in value["entries"]:
        if type(row) not in (tuple, list) or len(row) != 2 or type(row[0]) is not str or row[0] in result:
            raise ValueError("native inherited encoded metadata map is not closed")
        result[row[0]] = row[1]
    return result


def _selected_operands(marked, protocol, arguments):
    if marked == "deferred" and protocol == ("agent.fork", "start"):
        return tuple(arguments.get(key) for key in ("objective", "workers", "bestWorkEnabled"))
    if marked == "inline" and protocol == ("source.self-modify", "propose"):
        from .best_work_boundary import best_work_queued_neural_recipe
        return best_work_queued_neural_recipe(arguments)
    return None


def capsule_action_receipts(manifest, *, inline_protocols=None):
    """Read action identity fields from CLOSED encoded ledgers, no tensors."""
    import hashlib
    turn = manifest["frontier"]["turnId"]
    result = {}
    def visit(value, depth=0):
        if depth > 128: raise ValueError("inherited action metadata exceeds its closed nesting contract")
        if type(value) is not dict: return
        members = _encoded_map(value)
        if members is not None:
            if members.get("turnId") == turn and "actions" in members:
                actions = _encoded_map(members["actions"])
                if actions is not None:
                    for fingerprint, raw in actions.items():
                        action = _encoded_map(raw)
                        if action is None or re.fullmatch(r"[a-f0-9]{64}", fingerprint) is None:
                            raise ValueError("inherited encoded action ledger has another identity schema")
                        expected = hashlib.sha256((turn + ":" + fingerprint).encode()).hexdigest()[:32]
                        if action.get("actionId") != expected: raise ValueError("inherited encoded action ledger changed its original effect ID")
                        fields = tuple(action.get(key) for key in ("kind", "toolId", "action"))
                        if any(item is not None and type(item) is not str for item in fields): raise ValueError("inherited action route is not literal structural metadata")
                        if expected in result and result[expected] != fields: raise ValueError("one inherited source effect has conflicting action routes")
                        result[expected] = fields
                        if inline_protocols is not None and (action.get("bestWorkInlineResult") is True or action.get("bestWorkDeferredResult") is True):
                            from .chat_tool_observation import live_observation_protocol
                            arguments = _encoded_map(action.get("arguments")) or {}
                            protocol = live_observation_protocol({**action, "arguments": arguments})
                            marked = "deferred" if action.get("bestWorkDeferredResult") is True else "inline"
                            row = (marked, protocol, _selected_operands(marked, protocol, arguments))
                            if (protocol is None or (marked == "deferred" and action.get("bestWorkInlineResult") is True)
                                    or inline_protocols.setdefault(expected, row) != row):
                                raise ValueError("invalid encoded inherited Best Work return route")
            for item in members.values(): visit(item, depth + 1)
        elif value.get("kind") in ("list", "tuple"):
            items = value.get("items")
            if type(items) not in (tuple, list): raise ValueError("inherited encoded sequence has no closed items")
            for item in items: visit(item, depth + 1)
    visit(manifest["payload"])
    return result


def validate_alias_receipts(proof, manifest, original_manifest, *, executing=False):
    validate_native_resume(proof, manifest["brainId"])
    if proof["version"] == 1:
        if executing and manifest["worker"]["actions"]:
            raise ValueError("actionful native26 resume requires original effect alias receipts, not a v1 archive")
        return
    from .chat_tool_observation import live_observation_protocol
    inline_protocols = {}
    receipts, known = capsule_action_receipts(manifest, inline_protocols=inline_protocols), {}
    encoded_ids = set(receipts)
    for action in manifest["worker"]["actions"]:
        identifier = action.get("actionId", action.get("id")) if type(action) is dict else None
        fields = tuple(action.get(key) for key in ("kind", "toolId", "action")) if type(action) is dict else None
        if (identifier in known or identifier not in receipts or fields != receipts[identifier]):
            raise ValueError("native current worker action is not its original encoded source ledger receipt")
        inline = action.get("bestWorkInlineResult") is True
        deferred = action.get("bestWorkDeferredResult") is True
        marked = "deferred" if deferred else "inline" if inline else None
        if (inline and deferred or (marked is not None) != (identifier in inline_protocols) or (
                identifier in inline_protocols and (marked, live_observation_protocol(action)) != inline_protocols[identifier][:2])):
            raise ValueError("native current worker action changed its original encoded Best Work return route")
        if identifier in inline_protocols:
            saved_marker, protocol, operands = inline_protocols[identifier]
            if _selected_operands(saved_marker, protocol, action.get("arguments", {})) != operands:
                detail = "selected candidate recipe" if protocol == ("source.self-modify", "propose") else "selected Start operands"
                raise ValueError("native current worker action changed its " + detail)
        known[identifier] = action
    original = {action.get("actionId", action.get("id")) for action in original_manifest["worker"]["actions"]}
    aliases = {row["sourceActionId"]: row for row in proof["actionAliases"]}
    if not set(aliases) <= set(known) or not set(known) - original <= set(aliases):
        raise ValueError("native effect aliases omit a published source action or invent a new one")
    if proof["version"] < 4 and any(inline_protocols.get(identifier, (None,))[0] == "deferred" for identifier in aliases):
        raise ValueError("native Best Work deferred return routes require their sealed v4 outbox")
    inbox = manifest["worker"].get("inbox")
    receipts = {} if inbox is None else inbox.get("receipts") if type(inbox) is dict else None
    if type(receipts) is not dict:
        raise ValueError("native effect provenance needs its exact saved inbox receipts")
    observed = {row.get("neuralActionId") for row in receipts.values() if type(row) is dict}
    if type(inbox) is dict and type(inbox.get("expected")) is dict and type(inbox.get("awaiting")) is list:
        observed.update(identifier for identifier, route in inbox["expected"].items() if identifier in known
            and identifier not in inbox["awaiting"] and type(route) is list
            and live_observation_protocol(known[identifier], imagination=True) == tuple(route))
    unresolved = {identifier for identifier in aliases if identifier not in observed and (
        live_observation_protocol(known[identifier], imagination=True) is not None if proof["version"] >= 4
        else known[identifier].get("kind") == "tool")}
    if proof["version"] >= 3 and unresolved and inbox is None:
        raise ValueError("native unresolved tool outbox needs its exact saved inbox owner")
    if proof["version"] == 2:
        if executing and unresolved:
            raise ValueError("unresolved native tool delivery requires a sealed v3 outbox, not historical v2 aliases")
    elif ({row["sourceActionId"] for row in proof["effectOutbox"]} != unresolved
            or proof["streamSequenceFloor"] < manifest["worker"]["lastStreamSequence"]):
        raise ValueError("native effect outbox omits an unresolved tool or reuses its issued stream frontier")
    if proof["version"] >= 4:
        imagined = {identifier for identifier in aliases if known[identifier].get("kind") == "imagine"}
        intents = {row["sourceActionId"] for row in proof["imaginationIntents"]}
        if not imagined <= intents or not intents <= encoded_ids:
            raise ValueError("native imagination intents are not their exact selected source ledgers/aliases")


def _sources(source):
    from .ultra_private_parent import UltraPrivateParentSource
    if (type(source) is not UltraPrivateParentSource or source.source_engine != source.engine
            or not source._read_only_original):
        raise ValueError("native26 file-only execution custody needs its exact immutable complete source")
    result, stack = {}, [source]
    while stack:
        current = stack.pop()
        current.validate()
        if current.engine in result:
            if result[current.engine] is not current: raise ValueError("native execution source tree has duplicate custody")
            continue
        result[current.engine] = current
        stack.extend(current._nested_copies)
    return result


def _logical_engine_path(engine, relative):
    """Protocol ``engine/`` addresses survive an exported root's basename."""
    from .connected_execution import _inside
    path = Path(relative) if type(relative) is str else Path("/")
    if (path.is_absolute() or not path.parts or path.parts[0] != "engine" or path.as_posix() != relative
            or "\\" in relative or "\0" in relative):
        raise ValueError("native execution source must use its closed logical engine address")
    return Path(engine) if len(path.parts) == 1 else _inside(engine, Path(*path.parts[1:]))


def _selected(source, entry, records, *, resumed=False):
    from .connected_execution import _inside
    from .ultra_state_store import _safe_ancestors
    key = "resumeEnginePath" if resumed else "sourceEnginePath"
    path = _safe_ancestors(_logical_engine_path(source.engine, entry[key]))
    current = records.get(path)
    if current is None or current is source or current.parent_id != entry["parentId"]:
        raise ValueError("native inherited execution is outside the exact declared ORIGINAL/CURRENT source forest")
    if resumed:
        proof = validate_native_resume(entry.get("ultraNativeResume"), entry["parentId"])
        if current.metadata_sha256 != proof["currentMetadataSha256"] or current.metadata["ultra_state"] != proof["currentParent"]:
            raise ValueError("native resumed cursor names a different selected complete CURRENT parent")
    return current


def _completion_source(source, entry, records, *, depth=0):
    """Exact new-root result or unchanged issued historical child receipt."""
    from .connected_execution import _inside, validated_connected_executions
    if depth > 64:
        raise ValueError("native completion ancestry exceeds its closed source forest")
    completion = entry["completion"]
    actual = _logical_engine_path(source.engine, completion["resultPath"])
    canonical = source.engine / "connected-executions" / entry["id"] / "result.json"
    if actual == canonical:
        return actual
    lineage = entry["lineage"]
    header = source.metadata.get("ultra_connected")
    if not lineage or type(header) is not dict:
        raise ValueError("native completion is neither its canonical root result nor an issued historical receipt")
    rows = [row for row in header["parents"] if row["regionId"] == entry["regionPath"][0]]
    if len(rows) != 1:
        raise ValueError("historical completion lost its immediate original parent source")
    parent = records.get(_inside(source.engine, rows[0]["sourceEnginePath"]))
    last = lineage[-1]
    if parent is None or parent is source or last.get("parentId") != parent.parent_id:
        raise ValueError("historical completion ancestry has no issued immediate original parent")
    prior = [row for row in validated_connected_executions(parent.metadata.get("connected_executions"))["entries"]
        if row["id"] == last.get("executionId")]
    if (len(prior) != 1 or prior[0]["status"] not in ("complete", "stopped") or prior[0].get("completion") is None
            or prior[0]["lineage"] != lineage[:-1]
            or any(prior[0]["completion"][key] != completion[key] for key in ("sha256", "turnId"))
            or prior[0]["parentId"] != entry["parentId"]
            or prior[0]["originalTurnId"] != entry["originalTurnId"]):
        raise ValueError("historical completion differs from its exact issued child queue receipt")
    inherited = _completion_source(parent, prior[0], records, depth=depth + 1)
    if actual != inherited:
        raise ValueError("historical completion result path was not preserved by ancestry adoption")
    return actual


def _entries_for(source, records, global_engine, *, historical_only=False):
    from .connected_execution import (validated_connected_executions, execution_checkpoint_snapshot_entries,
        _inside, _digest, _verify_files)
    from .execution_checkpoint import ExecutionCheckpointStore
    from .execution_state_codec import file_digest
    from .ultra_parent_rebind import _file
    from .ultra_state_store import _safe_ancestors
    queue = validated_connected_executions(source.metadata.get("connected_executions"))
    if source.metadata.get("ultra_connected") is None and queue["entries"]:
        raise ValueError("native inherited queue has no actual connected complete source forest")
    for entry in queue["entries"]:
        if historical_only and entry["status"] in {"queued", "suspended"}:
            continue
        if "runtimeFiles" in entry:
            raise ValueError("native26 inherited cursor cannot use a native16 runtime-file inventory")
        original_manifest = None
        for resumed in (False, True) if "resumeEnginePath" in entry else (False,):
            current = _selected(source, entry, records, resumed=resumed)
            checkpoint = entry["resumeCheckpointId" if resumed else "sourceCheckpointId"]
            expected = entry["resumeManifestSha256" if resumed else "sourceManifestSha256"]
            manifest = ExecutionCheckpointStore(current.engine, entry["parentId"], policy=source.policy).current(checkpoint)
            binding = entry["ultraNativeResume"]["bindingId"] if resumed else entry["sourceBindingId"]
            if (manifest.get("version") != 3 or _digest(manifest) != expected or manifest["bindingId"] != binding
                    or manifest["frontier"]["turnId"] != entry["originalTurnId"]):
                raise ValueError("native inherited payload/owner/frontier differs from its immutable source proof")
            _verify_files(current.engine, manifest, require_supported=False)
            if resumed: validate_alias_receipts(entry["ultraNativeResume"], manifest, original_manifest)
            else: original_manifest = manifest
            # Verifies the selected current capsule and all its native Store
            # diagnostic leaves; it never opens core.safetensors/plasticity.
            for _checked in execution_checkpoint_snapshot_entries(current.engine, expected_id=checkpoint,
                    expected_sha256=expected, brain_id=entry["parentId"]): pass
            for name, physical, size, digest in current.snapshot_files():
                prefix = current.engine.relative_to(global_engine).as_posix()
                relative = (prefix + "/" if prefix != "." else "") + name
                if physical != global_engine / relative:
                    from .ultra_inherited_imagination_files import pending_imagination_file_census
                    if pending_imagination_file_census(current, physical) is None:
                        raise ValueError("native inherited closure cannot invent an external/relocated DATA source")
                yield relative, physical, size, digest
        completion = entry.get("completion")
        proof = entry.get("ultraNativeResume")
        if proof is not None and proof["version"] >= 4:
            from .ultra_inherited_imagination_files import validate_artifact, checked_data_file, pending_imagination_snapshot_entries
            for row in proof["imaginationIntents"]:
                artifact = row["artifact"]
                if artifact is None:
                    if row.get("attempt") is not None:
                        for name, path, size, checksum in pending_imagination_snapshot_entries(source, row["attempt"]):
                            prefix = source.engine.relative_to(global_engine).as_posix()
                            yield (prefix + "/" if prefix != "." else "") + name, path, size, checksum
                    continue
                validate_artifact(artifact)
                path = _safe_ancestors(_inside(source.engine, artifact["path"]))
                before, digest = checked_data_file(path, size=artifact["bytes"], sha256=artifact["sha256"], policy=source.policy)
                if before[2] != artifact["bytes"]:
                    raise ValueError("native imagination artifact changed its exact declared byte extent")
                yield path.relative_to(global_engine).as_posix(), path, before[2], digest
                result_path = _safe_ancestors(_inside(source.engine, artifact["resultPath"]))
                result_before, result_sha = checked_data_file(result_path, size=artifact["resultBytes"], sha256=artifact["resultSha256"], policy=source.policy)
                if result_before[2] != artifact["resultBytes"]:
                    raise ValueError("native imagination canonical result changed its exact file extent")
                yield result_path.relative_to(global_engine).as_posix(), result_path, result_before[2], result_sha
        if completion is not None:
            path = _completion_source(source, entry, records)
            _safe_ancestors(path.parent)
            try: relative = path.relative_to(global_engine).as_posix()
            except ValueError as error: raise ValueError("native completion receipt escapes its selected complete source") from error
            before, digest = _file(path, expected=completion["sha256"])
            if path.suffix != ".json": raise ValueError("native inherited completion must be its closed root JSON receipt")
            with source.policy.reserve_ram(before[2] * 12 + 65536, "native inherited completion receipt read"):
                from .persistence import read_json
                value = read_json(path)
                if type(value) is not dict or value.get("turnId") != completion["turnId"]:
                    raise ValueError("native inherited completion receipt has another original turn author")
            if _file(path, expected=digest)[0] != before or file_digest(path) != digest:
                raise ValueError("native completion bytes changed during custody admission")
            yield relative, path, before[2], digest
    source.validate()


def native_connected_execution_snapshot_entries(source, *, historical_root_only=False):
    """Yield (engine-relative name, physical file, size, SHA), without models.

    Keep ``source`` alive and call its validator again at the destination CAS.
    The destination's existing checked-copy journal must also retain every
    yielded file identity/hash through publication. Child original/current
    trees are not renamed or re-authored; historical authors remain exact.
    Every retained recursive SOURCE and CURRENT queue is closed, not merely
    the outer queue. Native publishers own results below their engine root;
    an arbitrary storage-sibling result is deliberately not a portable source.
    """
    records = _sources(source)
    for current in records.values():
        yield from _entries_for(current, records, source.engine, historical_only=historical_root_only and current is source)
    source.validate()


def require_inherited_agent_fork_source(source, boundary):
    """Original/current checkpoint proofs still belong to the live root."""
    from .best_work_boundary import pending_best_work_deferred_action
    from .connected_execution import validated_connected_executions, _digest, _verify_files, inherited_action_id
    from .execution_checkpoint import ExecutionCheckpointStore
    checkpoint, root_turn, root_action, execution_id = boundary
    records = _sources(source)
    entries = validated_connected_executions(source.metadata.get("connected_executions"))["entries"]
    entry = next((row for row in entries if row["id"] == execution_id), None)
    if (entry is None or entry["status"] != "suspended" or entry["rootTurnId"] != root_turn
            or entry.get("resumeCheckpointId") != checkpoint):
        raise ValueError("native agent fork no longer owns the selected inherited Spawn frontier")
    proof = validate_native_resume(entry.get("ultraNativeResume"), entry["parentId"])
    if proof["version"] != 4:
        raise ValueError("inherited native Spawn needs its sealed effect outbox")

    def read(resumed):
        current = _selected(source, entry, records, resumed=resumed)
        field = "resume" if resumed else "source"
        manifest = ExecutionCheckpointStore(current.engine, entry["parentId"], policy=source.policy).current(entry[field + "CheckpointId"])
        binding = proof["bindingId"] if resumed else entry["sourceBindingId"]
        if (manifest is None or _digest(manifest) != entry[field + "ManifestSha256"] or manifest["bindingId"] != binding
                or manifest["frontier"]["turnId"] != entry["originalTurnId"] or manifest["status"] != "suspended"):
            raise ValueError("inherited native Spawn lost its exact selected capsule")
        _verify_files(current.engine, manifest, require_supported=False)
        return manifest

    original, current = read(False), read(True)
    validate_alias_receipts(proof, current, original, executing=True)
    identifier = pending_best_work_deferred_action(current["worker"])
    root_id = source.metadata["brain_id"]
    if (identifier is None or current["phase"] not in {"selected-replay", "single-pass"}
            or any(action.get("actionId", action.get("id")) == identifier for action in original["worker"]["actions"])
            or root_action != inherited_action_id(root_id, execution_id, identifier)
            or not any(row["sourceActionId"] == identifier for row in proof["effectOutbox"])
            or not any(row == {"sourceActionId": identifier, "rootActionId": root_action, "rootBrainId": root_id,
                               "rootTurnId": root_turn, "rootExecutionId": execution_id} for row in proof["actionAliases"])):
        raise ValueError("inherited native Spawn lost its exact root/action ownership")
    source.validate()
    return dict(source.metadata["connected_executions"],
                entries=[row for row in entries if row["status"] in {"complete", "stopped"}])


__all__ = ["native_connected_execution_snapshot_entries", "validate_native_resume", "validate_alias_receipts", "capsule_action_receipts"]
