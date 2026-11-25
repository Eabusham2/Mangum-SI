"""Actual descriptor4 assembly and complete2 restart verification dispatch.

This never exports or interprets legacy16 tensor shards. The origin is an
independently selected immutable complete-state copy, not a claimed synthetic
curriculum or an unhashed marker standing in for real learned bytes.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path

from .persistence import atomic_write_json, read_json
from .ultra_connected_birth import selected_connected_birth_plan, _canonical
from .ultra_connected_architecture import validate_connected_native_architecture


ORIGIN_FORMAT = "omni-ultra-connected-origin"


def _require_selected_parent_metadata(root, brain_id, declarations, descriptor, *, cancelled=None, metadata_scope=None):
    """Read the selected immutable sources before any native construction.

    This classification/proof check is not Source ownership. The existing
    constructor plan still stages and verifies each real selected parent.
    """
    from .full_merge import require_full_merge_architecture, _inside, _file_hash, _full_merge_metadata
    from .ultra_connected_architecture import require_connected_parent_geometry
    root = Path(root).resolve()
    require_full_merge_architecture(root, declarations,
        {"native_architecture": descriptor, "hardware_tier": "ultra-workstation"},
        brain_id=brain_id, cancelled=cancelled, metadata_scope=metadata_scope)
    by_id = {row["brainId"]: row for row in declarations}
    expected = {alias for parent in descriptor["connected"]["parents"] for alias in parent["parentIds"]}
    if set(by_id) != expected:
        raise ValueError("native selected descriptor and original complete source declarations differ")
    for parent in descriptor["connected"]["parents"]:
        if cancelled is not None and cancelled():
            raise InterruptedError("native merge stopped before selected parent metadata validation")
        path = _inside(root, by_id[parent["sourceBrainId"]]["enginePath"]) / "brain.json"
        with _full_merge_metadata(path, metadata_scope=metadata_scope, cancelled=cancelled,
                                  expected_sha=parent["sourceMetadataSha256"]) as record:
            metadata = record[0]
            try:
                if (metadata.get("brain_id") != parent["sourceBrainId"]
                        or metadata.get("config", {}).get("native_architecture") != parent["architecture"]
                        or metadata.get("ultra_state") != parent["sourceComplete"]
                        or (metadata.get("whole_brain_catalog") or {}).get("bindingSha256") != parent["sourceCatalogSha256"]):
                    raise ValueError("native merge selected architecture, complete state or catalog differs from its actual parent")
                require_connected_parent_geometry(parent, metadata)
            finally:
                metadata = record = None
        for alias in parent["parentIds"]:
            if alias != parent["sourceBrainId"] and _file_hash(
                    _inside(root, by_id[alias]["enginePath"]) / "brain.json", cancelled=cancelled) != parent["sourceMetadataSha256"]:
                raise ValueError("native merge aliases are not identical actual complete source bytes")


def settings_from_external(raw, *, root, brain_id, declarations, cancelled=None, metadata_scope=None):
    """Private merge-only descriptor4 ingress; ordinary Build remains closed."""
    from .config import OmniConfig
    from .ultra_readiness import require_ultra_workstation_ready
    if (type(raw) is not dict or raw.get("hardwareTier") != "ultra-workstation"
            or any(key in raw for key in ("native_architecture", "nativeArchitectureSha256",
                                         "foundationModelId", "foundation_model_id"))):
        raise ValueError("native connected merge requires its reviewed Ultra settings and one descriptor4")
    descriptor = validate_connected_native_architecture(raw.get("nativeArchitecture"))
    _require_selected_parent_metadata(root, brain_id, declarations, descriptor,
        cancelled=cancelled, metadata_scope=metadata_scope)
    require_ultra_workstation_ready()
    config = OmniConfig._from_external_selected_profile(raw, tier="ultra-workstation", descriptor=descriptor)
    if config.native_architecture != descriptor or config.hardware_tier != "ultra-workstation":
        raise ValueError("native connected settings changed the selected preserved architecture")
    return config


def connected_config(settings):
    if settings.hardware_tier != "ultra-workstation":
        raise ValueError("native connected merge cannot convert another reviewed hardware tier to Ultra")
    descriptor = validate_connected_native_architecture(settings.native_architecture)
    shape = descriptor["shape"]
    return replace(settings, native_architecture=descriptor, hardware_tier="ultra-workstation",
        d_model=shape["dModel"], idea_dim=shape["dModel"], d_ff=shape["feedForward"], n_heads=shape["nHeads"],
        n_layers=shape["layers"], vsa_dim=shape["vsaDimensions"], router_neurons=shape["routerNeurons"],
        modality_channels=shape["modalityChannels"], image_size=shape["imageSize"], audio_samples=shape["audioSamples"],
        video_frames=shape["videoFrames"], working_memory_slots=shape["workingMemoryItems"],
        vocab_size=shape["vocabSize"], liquid_mode=shape["liquidMode"])


def _origin(brain, descriptor_sha, checksum):
    from .ultra_private_parent import stage_private_parent_source
    selected = stage_private_parent_source(brain.engine_path, brain.storage_path / "ultra-origin", "birth-origin",
        policy=brain.resource_policy)
    try:
        selected.validate()
        body = {"format": ORIGIN_FORMAT, "formatVersion": 1, "brainId": brain.brain_id,
            "descriptorSha256": descriptor_sha, "parameterChecksum": checksum,
            "enginePath": "ultra-origin/engine", "sourceMetadataSha256": selected.metadata_sha256,
            "completeParent": selected.metadata["ultra_state"], "initialCurriculumRerun": False,
            "nativeFormat": "ultra26"}
        result = {**body, "sha256": hashlib.sha256(_canonical(body)).hexdigest()}
        atomic_write_json(brain.engine_path / "ultra-connected-origin.json", result)
        selected.validate()
        return result
    finally: selected.close()


def verify_native_connected_origin(storage_path, value, *, brain_id, descriptor_sha256, checksum=None):
    from .full_merge import _inside, _file_hash
    from .ultra_complete_state import validate_parent
    fields = {"format", "formatVersion", "brainId", "descriptorSha256", "parameterChecksum", "enginePath",
        "sourceMetadataSha256", "completeParent", "initialCurriculumRerun", "nativeFormat", "sha256"}
    if (type(value) is not dict or set(value) != fields or value["format"] != ORIGIN_FORMAT or value["formatVersion"] != 1
            or value["brainId"] != brain_id or value["descriptorSha256"] != descriptor_sha256
            or value["initialCurriculumRerun"] is not False or value["nativeFormat"] != "ultra26"
            or value["enginePath"] != "ultra-origin/engine"):
        raise ValueError("native connected origin has another closed actual birth identity")
    body = {key: item for key, item in value.items() if key != "sha256"}
    if hashlib.sha256(_canonical(body)).hexdigest() != value["sha256"]:
        raise ValueError("native connected origin marker checksum differs")
    engine = _inside(Path(storage_path), value["enginePath"])
    if _file_hash(engine / "brain.json") != value["sourceMetadataSha256"]:
        raise ValueError("native connected immutable birth metadata changed")
    metadata = read_json(engine / "brain.json")
    validate_parent(metadata)
    if metadata["brain_id"] != brain_id or metadata["ultra_state"] != value["completeParent"]:
        raise ValueError("native connected origin no longer names its selected complete parent")
    if checksum is not None and value["parameterChecksum"] != checksum:
        raise ValueError("native connected restarted learned bytes differ from their actual assembled origin")
    return value


def assemble_native_connected(root, brain_id, declarations, settings, *, cancelled=None, progress=None, metadata_scope=None):
    root = Path(root).resolve()
    config = connected_config(settings)
    _require_selected_parent_metadata(root, brain_id, declarations, config.native_architecture,
        cancelled=cancelled, metadata_scope=metadata_scope)
    from .brain import AdaptiveBrain
    from .connected_runtime import validate_runtime_adoption
    if (root / "engine" / "brain.json").exists():
        # A completed assembly is re-verified, not implicitly resumed through
        # a new fresh constructor or re-adopted over already accepted sources.
        receipt = read_json(root / "engine" / "connected-assembly.json")
        verify_native_connected(root, brain_id, cancelled=cancelled)
        return receipt
    plan = selected_connected_birth_plan(brain_id, root, config, declarations, cancelled=cancelled)
    brain = AdaptiveBrain.__new__(AdaptiveBrain)
    try:
        brain.__init__(brain_id, root, config, _ultra_connected_plan=plan)
        if progress is not None: progress("adopting", {"regions": len(plan.sources), "parents": len(declarations), "nativeFormat": "ultra26"})
        adoption = validate_runtime_adoption(plan.adopt_runtime())
        brain.save()
        checksum = brain.parameter_checksum()
        descriptor_sha = brain._connected_regions.descriptor["sha256"]
        receipt = {"format": "omni-full-native-assembly", "formatVersion": 1, "nativeFormat": "ultra26",
            "brainId": brain_id, "descriptorSha256": descriptor_sha, "nativeArchitecture": config.native_architecture,
            "runtimeAdoption": adoption, "regionalState": brain.decoder.layout(),
            "parameterAccounting": brain.parameter_accounting(), "packedRuntime": brain.require_complete_packed_runtime(),
            "origin": _origin(brain, descriptor_sha, checksum)}
        atomic_write_json(root / "engine" / "connected-assembly.json", receipt)
        if progress is not None: progress("assembled", {"regions": len(plan.sources), "parents": len(declarations), "counts": adoption["counts"], "nativeFormat": "ultra26"})
        return receipt
    finally:
        try:
            brain.close()
            if not plan._finished: plan.close()
        except BaseException as error:
            error.retirement_owner = plan
            raise


def verify_native_connected(root, brain_id, *, cancelled=None):
    from .brain import AdaptiveBrain
    from .connected_runtime import validate_runtime_adoption, validate_pending_ingestions
    root = Path(root).resolve()
    receipt = read_json(root / "engine" / "connected-assembly.json")
    if receipt.get("nativeFormat") != "ultra26" or receipt.get("brainId") != brain_id:
        raise ValueError("native26 merged assembly is missing its explicit complete2 receipt")
    if cancelled is not None and cancelled(): raise InterruptedError("native merge stopped before verified complete2 load")
    brain = AdaptiveBrain.load(root, expected_brain_id=brain_id)
    try:
        if brain._connected_regions is None or brain._connected_regions.descriptor["sha256"] != receipt["descriptorSha256"]:
            raise ValueError("native merge loaded another source/component descriptor")
        adoption = validate_runtime_adoption(brain.connected_runtime_adoption)
        if adoption != receipt["runtimeAdoption"] or brain.decoder.layout() != receipt["regionalState"]:
            raise ValueError("native merge restarted with different accepted source activity or topology")
        validate_pending_ingestions(brain.connected_pending_ingestions)
        integrity = brain.conversation.integrity()
        if integrity["totalEntries"] != adoption["counts"]["historyEntries"]:
            raise ValueError("native merge restart omitted original committed conversation history")
        origin = verify_native_connected_origin(root, receipt["origin"], brain_id=brain_id,
            descriptor_sha256=receipt["descriptorSha256"], checksum=brain.parameter_checksum())
        return {"brainId": brain_id, "verified": True, "nativeFormat": "ultra26", "descriptorSha256": receipt["descriptorSha256"],
            "regionalState": brain.decoder.layout(), "conversation": integrity, "replay": brain.replay.checkpoint(),
            "runtimeAdoption": adoption, "origin": origin, "packedRuntime": brain.require_complete_packed_runtime(),
            "pendingIngestions": brain.connected_pending_ingestions}
    finally: brain.close()


__all__ = ["assemble_native_connected", "verify_native_connected", "verify_native_connected_origin", "connected_config",
           "settings_from_external"]
