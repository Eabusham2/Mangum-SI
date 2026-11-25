"""Actual Basic saved-state identity for the existing continuation store.

The sampler already belongs to its typed generation cursor; learning RNG is
in the same native MSS checkpoint. Neither uses a process-global RNG restore.
These closed descriptors describe owners, never grant execution by themselves.
"""
from __future__ import annotations

from .basic_whole_brain_catalog import basic_catalog_data_digest


def basic_projection_runtime_binding(policy):
    """Read-only closure for Basic's optional FP32 projection numerical law.

    CPU canonical ownership is not the compute identity of an active
    coprocessor. Capture requires an existing sealed receipt; it never probes,
    qualifies, allocates, or silently selects a replacement backend.
    """
    if getattr(policy, "_cooperative_basic_projection_auto", False) is True:
        from .basic_measured_projection import basic_measured_runtime_binding
        measured = basic_measured_runtime_binding(policy)
        if measured is not None:
            return measured
    from .basic_optional_execution import basic_projection_device
    target = basic_projection_device(policy)
    if target == "cpu":
        return None  # Preserve the established CPU binding without new fields.
    from .optional_packed_kernels import native_packed_capability
    manager = policy.device_resources
    observed = manager.topology(fresh=True)
    row = next((item for item in observed["devices"] if item.get("executionDevice") == target), None)
    receipt = None if row is None else native_packed_capability(target, architecture="basic3", device_snapshot=row)
    operations = {"basic_f32", "basic_input_gradient_f32"}
    if (receipt is None or receipt.cpu_fallback_disabled is not True
            or not operations.issubset(receipt.operations)):
        raise ValueError("Basic exact continuation requires its actual qualified projection runtime")
    from pathlib import Path
    from .execution_compatibility import _digest
    directory = Path(__file__).parent
    sources = ("basic_execution_state.py", "basic_optional_execution.py", "basic_optional_kernels.py",
        "optional_packed_kernels.py", "optional_projection_library.py", "optional_native_execution.py",
        "accelerator_storage.py", "native_auto_placement.py")
    result = {"format": "omni-basic-packed-projection-runtime", "version": 1,
        "targetDevice": target, "canonicalActivityBackend": "cpu", "architecture": "basic3",
        "numerics": "native-f32-accumulate-f32", "cpuFallbackDisabled": True,
        "runtimeIdentity": list(receipt.identity), "operations": sorted(operations),
        "sourceHashes": {name: _digest(directory / name) for name in sources}}
    if (basic_projection_device(policy) != target
            or native_packed_capability(target, architecture="basic3", device_snapshot=row) is not receipt):
        raise ValueError("Basic projection runtime changed while sealing its exact continuation")
    return result


def basic_execution_binding(brain, turn_id):
    from .basic_learning import basic_domain_for_brain
    domain = basic_domain_for_brain(brain)
    if domain is None:
        return None
    from .basic_ingestion_checkpoint import _current_source
    pointer = dict(brain.mutable_state_manifest)
    record, checksum = _current_source(brain, pointer)
    body = {"brainId": brain.brain_id, "turnId": turn_id, "mutable": pointer,
        "basicSource": {"format": "omni-basic-native-mss-execution-binding", "version": 1,
            "stateGeneration": pointer["activeGeneration"], "domainSha256": basic_catalog_data_digest(record)},
        "coreSha256": checksum, "attentionEpoch": brain._attention_epoch()}
    projection = basic_projection_runtime_binding(brain.resource_policy)
    if projection is not None:
        body["packedProjectionRuntime"] = projection
    from .trusted_backend_extensions import current_backend_fingerprint
    backend = current_backend_fingerprint()
    if backend is not None: body["trustedBackendExtensionsSha256"] = backend
    return body


def basic_private_rng_marker(brain):
    binding = basic_execution_binding(brain, "")
    if binding is None:
        raise ValueError("Basic continuation RNG needs its actual native owner")
    generation = brain.state_store._generation(binding["mutable"])
    head = generation["metadata"]["basicNativeDomain"]["learningHead"]
    return {"format": "omni-basic-private-execution-rng", "version": 1, "brainId": brain.brain_id,
        "stateGeneration": binding["basicSource"]["stateGeneration"], "rngSha256": head["rngSha256"],
        "sampler": "typed-native-cursor", "host": "basic-native-domain"}


def require_basic_private_rng(value, brain):
    expected = basic_private_rng_marker(brain)
    if (type(value) is not dict or set(value) != set(expected)
            or any(type(value[key]) is not type(expected[key]) or value[key] != expected[key] for key in expected)):
        raise ValueError("Basic continuation lost its actual private sampler/learning RNG owners")


def validate_basic_cursor_identity(value, metadata):
    """Association DATA only; actual binding/runtime/typed restore still gate execution."""
    import hashlib
    import json
    import re
    association = value.get("basicIdentityAssociation")
    if association is None: return
    if (type(association) is not dict or set(association) != {"format", "version", "links"}
            or association["format"] != "omni-basic-cursor-identity-association"
            or type(association["version"]) is not int or association["version"] != 1
            or type(association["links"]) is not list or not association["links"]
            or value.get("version") != 2 or value.get("frontier", {}).get("phase") != "native-text-token-boundary"):
        raise ValueError("Basic cursor identity has another exact pre-final association")
    ancestry = metadata.get("basicBirthIdentity", {}).get("links")
    if type(ancestry) is not list: raise ValueError("Basic cursor association lacks its actual Root/MSS ancestry")
    previous, frontier = None, -1
    fields = {"sourceId", "targetId", "sourceManifestSha256", "sourceBindingId", "targetBindingId",
        "sourceStateGeneration", "targetStateGeneration", "transportSha256"}
    for item in association["links"]:
        if (type(item) is not dict or set(item) != fields or any(type(item[key]) is not str for key in fields)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", item["sourceId"])
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", item["targetId"])
                or previous is not None and item["sourceId"] != previous
                or any(not re.fullmatch(r"[a-f0-9]{64}", item[key]) for key in fields - {"sourceId", "targetId"})):
            raise ValueError("Basic cursor changed its original request/binding ancestry DATA")
        matched = None
        for index in range(frontier + 1, len(ancestry)):
            entry = ancestry[index]
            if (entry["sourceId"] == item["sourceId"] and entry["targetId"] == item["targetId"]
                    and entry["sourceState"]["activeGeneration"] == item["sourceStateGeneration"]
                    and entry["targetState"]["activeGeneration"] == item["targetStateGeneration"]):
                encoded = json.dumps({"format": "omni-basic-native-identity-transport", "version": 1, "link": entry},
                    sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
                if hashlib.sha256(encoded).hexdigest() == item["transportSha256"]:
                    matched = index; break
        if matched is None: raise ValueError("Basic cursor has no actual source-to-target MSS transport")
        previous, frontier = item["targetId"], matched
    last = association["links"][-1]
    if (last["targetId"] != value["brainId"] or last["targetBindingId"] != value["bindingId"]
            or last["targetStateGeneration"] != value["binding"]["basicSource"]["stateGeneration"]):
        raise ValueError("Basic cursor association does not end at its original selected binding")


__all__ = ["basic_execution_binding", "basic_projection_runtime_binding", "basic_private_rng_marker",
    "require_basic_private_rng", "validate_basic_cursor_identity"]
