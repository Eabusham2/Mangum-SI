"""Authenticate CURRENT inherited plain memories, never historical sources."""
from __future__ import annotations

import hashlib
import json

from .ultra_state_store import StatePointer
from .ultra_connected_complete_header import validate_connected_complete_header
from .ultra_native_identity import validate_native_identity, native_namespace
from .whole_brain_catalog import canonical, digest, read_owned_json, check_cancel


def qualified_scope(path):
    if not path: return None
    value = path[-1]
    for parent in reversed(path[:-1]): value = json.dumps((parent, value), separators=(",", ":"))
    return value


def memory_component_key(scope): return "memory:" + digest(scope)


def _committed_child(metadata, record):
    parent = metadata.get("ultra_state")
    if (type(metadata) is not dict or metadata.get("brain_id") != record["currentBrainId"]
            or parent != record["currentParent"]):
        raise ValueError("inherited CURRENT memory belongs to another complete parent")
    if hashlib.sha256(canonical({key: value for key, value in metadata.items() if key != "ultra_state"})).hexdigest() != parent["metadataSha256"]:
        raise ValueError("inherited CURRENT complete metadata differs from its authoritative parent")
    identity = validate_native_identity(metadata.get("nativeIdentity"))
    neural = metadata.get("mutable_state")
    memory = (metadata.get("substrate") or {}).get("persistence")
    if (type(neural) is not dict or set(neural) != {"format", "version", "pointer"}
            or neural.get("format") != "omni-ultra-native-neural-component" or neural.get("version") != 1
            or StatePointer.from_record(neural["pointer"]).owner_scope != native_namespace(identity)
            or type(memory) is not dict or set(memory) != {"format", "version", "pointer", "counts"}
            or memory.get("format") != "omni-ultra-native-memory-component" or memory.get("version") != 1):
        raise ValueError("inherited CURRENT plain memory lacks its actual native components")
    StatePointer.from_record(memory["pointer"])
    counts = memory["counts"]
    if type(counts) is not dict or set(counts) != {"neurons", "assemblies", "synapses"} or any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError("inherited CURRENT memory counts differ")


def current_memory_bindings(engine, metadata, admit, cancelled=None, *, source_guard=None):
    """Ordered flat CURRENT sources, each authenticated by its containing header.

    Parent complete metadata is bounded JSON. All byte leaves remain in their
    individual real memory2 Store; this creates no aggregate model/Store.
    The own bridge pointer is already carried by the normal native binding.
    """
    header = metadata.get("ultra_connected")
    if header is None: return None, []
    validate_connected_complete_header(header, metadata=metadata)
    sources, scopes, engines = [], set(), set()
    retained = [0]
    def walk(body, prefix, path, depth):
        if depth > 128: raise ValueError("inherited CURRENT memory tree exceeds its explicit metadata depth")
        check_cancel(cancelled)
        connected = body.get("ultra_connected")
        if connected is None: return
        validate_connected_complete_header(connected, metadata=body)
        for parent in connected["parents"]:
            selected = (prefix + "/" if prefix else "") + parent["currentEnginePath"]
            relative = selected + "/brain.json"
            if selected in engines: raise ValueError("inherited CURRENT engine is duplicated")
            engines.add(selected)
            if source_guard is not None: source_guard.prepare(relative)
            child, checksum = read_owned_json(engine, relative,
                admit=lambda size, purpose: admit(size + retained[0], purpose), cancelled=cancelled,
                expected_sha=parent["currentMetadataSha256"], _verified_source=source_guard)
            if checksum != parent["currentMetadataSha256"]: raise ValueError("inherited CURRENT metadata SHA differs")
            _committed_child(child, parent)
            child_path = (*path, parent["regionId"])
            nested = child.get("ultra_connected")
            scope = qualified_scope((*child_path, nested["ownership"]["bridgeRegionId"])) if nested is not None else qualified_scope(child_path)
            if scope in scopes: raise ValueError("inherited CURRENT memory scope is duplicated")
            scopes.add(scope)
            value = {"regionId": scope, "enginePath": selected, "brainId": child["brain_id"],
                "metadataSha256": checksum, "parent": child["ultra_state"],
                "memory": child["substrate"]["persistence"]["pointer"]}
            retained[0] += len(canonical(value)) * 12 + 4096
            admit(retained[0] + len(canonical(child)) * 12 + 65536, "Ultra inherited CURRENT source descriptors")
            sources.append(value)
            walk(child, selected, child_path, depth + 1)
    walk(metadata, "", (), 0)
    return header["ownership"]["bridgeRegionId"], sources


__all__ = ["current_memory_bindings", "qualified_scope", "memory_component_key"]
