"""Actual Basic7 assembly and immutable MSS origin, never a native16 export.

These callers consume the real typed constructor/FILE sources. Metadata and
receipts alone cannot create a brain or substitute for loaded owner RETURN.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from functools import wraps
import threading
import uuid
import weakref

from .basic_connected_layout import validate_basic_connected_architecture
from .basic_whole_brain_catalog import basic_catalog_data_digest


ORIGIN_FORMAT = "omni-basic-connected-native-origin"
_CLEANUP = {}
_RETIREMENTS = weakref.WeakKeyDictionary()
_RETIRING = weakref.WeakSet()
_ACTIVE = set()
_LOCK = threading.RLock()


def _merge_call(method):
    @wraps(method)
    def run(root, brain_id, *args, **kwargs):
        key = str(Path(root).resolve()), brain_id
        with _LOCK:
            if key in _ACTIVE:
                raise RuntimeError("Basic merge cannot reenter its actual original operation")
            _ACTIVE.add(key)
        try:
            return method(root, brain_id, *args, **kwargs)
        finally:
            with _LOCK:
                _ACTIVE.remove(key)
    return run


class _Retirement:
    """Retry only the actual prior close actors, never construction/adoption."""
    __slots__ = ("__weakref__",)

    def __init__(self, key, brain, plan):
        _RETIREMENTS[self] = (key, threading.get_ident(), [brain, plan])

    def retry_cleanup(self):
        original = _RETIREMENTS.get(self)
        if original is None or original[1] != threading.get_ident() or self in _RETIRING:
            raise RuntimeError("Basic original merge retirement cannot substitute/reenter its close owner")
        _RETIRING.add(self)
        try:
            while original[2]:
                owner = original[2][0]
                if owner is not None:
                    owner.close()
                if _RETIREMENTS.get(self) is not original:
                    raise RuntimeError("Basic original close acknowledgement changed its retained actor")
                original[2].pop(0)
        finally:
            _RETIRING.remove(self)


def _retry_original_cleanup(root, brain_id):
    key = str(Path(root).resolve()), brain_id
    owner = _CLEANUP.get(key)
    if owner is not None:
        if type(owner) is not _Retirement or _RETIREMENTS.get(owner, (None,))[0] != key:
            raise RuntimeError("Basic merge cannot retire a foreign operation's original actors")
        owner.retry_cleanup()
        if _CLEANUP.get(key) is not owner:
            raise RuntimeError("Basic merge cleanup actor changed during its original close acknowledgement")
        del _CLEANUP[key]


def _retire(root, brain_id, brain, plan):
    key = str(Path(root).resolve()), brain_id
    if key in _CLEANUP:
        raise RuntimeError("Basic merge retains an earlier original cleanup actor")
    owner = _Retirement(key, brain, plan)
    _CLEANUP[key] = owner
    try:
        _retry_original_cleanup(root, brain_id)
    except BaseException as error:
        error.retirement_owner = owner
        raise


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _basic_binding(parent):
    pointer = parent.metadata["mutable_state"]
    return {"format": "omni-basic-neural-checkpoint-binding", "version": 1,
        "stateGeneration": pointer["activeGeneration"],
        "generationManifestSha256": pointer["generationManifestSha256"],
        "domainSha256": basic_catalog_data_digest(parent.record),
        "birthSha256": basic_catalog_data_digest(parent.metadata["basicBirth"])}


def _origin_fields(parent):
    from .connected_runtime import validate_runtime_adoption
    metadata = parent.metadata
    descriptor = validate_basic_connected_architecture(metadata["config"]["native_architecture"])
    adoption = validate_runtime_adoption(metadata["connected_runtime_adoption"])
    return {"format": ORIGIN_FORMAT, "version": 1, "brainId": parent.parent_id,
        "descriptorSha256": metadata["connected_regions"]["sha256"],
        "architectureSha256": descriptor["sha256"], "runtimeAdoptionSha256": adoption["sha256"],
        "parameterChecksum": parent.generation["metadata"]["parameterChecksum"],
        "metadataSha256": parent.handles[0][3], "basicState": _basic_binding(parent),
        "roles": {role: {key: parent.generation["roles"][role][key] for key in ("sha256", "bytes")}
            for role in ("core", "plasticity", "optimizer")},
        "initialCurriculumRerun": False, "source": "complete-native-parent-state-and-new-connection-owners"}


def verify_basic_connected_origin(origin, *, brain_id, descriptor_sha256, policy,
        allow_ancestor_owner=False, metadata_scope=None, cancelled=None):
    """Authenticate the actual original MSS/ancestry, not invented sidecars."""
    from .full_merge import _full_merge_metadata
    from .basic_connected_source import open_basic_connected_parent
    origin = Path(origin)
    with _full_merge_metadata(origin / "connected-origin.json", metadata_scope=metadata_scope,
            cancelled=cancelled) as record:
        marker = record[0]
        if type(marker) is not dict:
            raise ValueError("Basic connected origin has no actual closed receipt")
        body = {key: value for key, value in marker.items() if key != "sha256"}
        if (body.get("format") != ORIGIN_FORMAT or type(body.get("version")) is not int or body["version"] != 1
                or not allow_ancestor_owner and body.get("brainId") != brain_id
                or body.get("descriptorSha256") != descriptor_sha256 or _sha(body) != marker.get("sha256")):
            raise ValueError("Basic connected origin receipt differs from its original identity/source")
        parent = open_basic_connected_parent(origin, parent_id=body["brainId"],
            metadata_sha256=body.get("metadataSha256"), policy=policy,
            metadata_scope=metadata_scope, cancelled=cancelled)
        try:
            if body != _origin_fields(parent):
                raise ValueError("Basic connected immutable origin lost actual MSS, bank, birth or runtime provenance")
            return dict(marker)
        finally:
            parent.close()


def _make_origin(brain, receipt, *, metadata_scope=None, cancelled=None):
    from .full_merge import _file_hash
    from .persistence import snapshot_files, atomic_write_json
    from .basic_connected_source import open_basic_connected_parent
    origin = brain.engine_path / "origin"
    if origin.exists():
        return verify_basic_connected_origin(origin, brain_id=brain.brain_id,
            descriptor_sha256=receipt["descriptorSha256"], policy=brain.resource_policy,
            metadata_scope=metadata_scope, cancelled=cancelled)
    # A failed unpublished attempt is retained, never mistaken for a committed
    # origin or used to overwrite one. The owning merge stage handles disposal.
    temporary = brain.engine_path / (".connected-basic-origin-" + uuid.uuid4().hex)
    snapshot_files(brain.engine_path, temporary, resource_policy=brain.resource_policy)
    parent = open_basic_connected_parent(temporary, parent_id=brain.brain_id,
        metadata_sha256=_file_hash(temporary / "brain.json", cancelled=cancelled),
        policy=brain.resource_policy, metadata_scope=metadata_scope, cancelled=cancelled)
    try:
        body = _origin_fields(parent)
        if body["parameterChecksum"] != brain.parameter_checksum():
            raise ValueError("Basic connected origin is not the actual assembled canonical state")
        marker = {**body, "sha256": _sha(body)}
    finally:
        parent.close()
    atomic_write_json(temporary / "connected-origin.json", marker)
    if origin.exists():
        raise RuntimeError("Basic immutable origin appeared during publication; original attempt retained")
    os.replace(temporary, origin)
    return marker


def _inventory(brain):
    from .basic_learning import basic_domain_for_brain
    from .basic_native_state import basic_domain_state_record
    domain = basic_domain_for_brain(brain)
    if domain is None:
        raise TypeError("Basic connected receipt needs the actual loaded original domain")
    state = basic_domain_state_record(domain)
    return {"format": "omni-basic-connected-current-inventory", "version": 1,
        "domainSha256": basic_catalog_data_digest(state),
        "owners": len(state["ownerLayouts"]), "regions": len(state["constructor"]["regions"]),
        "rngStreams": len(state["rngBank"]["streams"]), "memories": 1 + len(state["regionalMemories"])}


@_merge_call
def assemble_basic_connected(root, brain_id, declarations, settings, *, cancelled=None, progress=None, metadata_scope=None):
    from .brain import AdaptiveBrain
    from .persistence import atomic_write_json
    from .full_merge import _full_merge_metadata
    from .basic_connected_brain import prepare_fresh_basic_connected_brain
    from .connected_runtime import adopt_connected_runtime, validate_runtime_adoption
    root = Path(root).resolve()
    _retry_original_cleanup(root, brain_id)
    metadata_path = root / "engine" / "brain.json"
    plan = None
    brain = None
    try:
        if metadata_path.exists():
            with _full_merge_metadata(metadata_path, metadata_scope=metadata_scope, cancelled=cancelled) as record:
                saved = record[0]
                descriptor = validate_basic_connected_architecture(saved["config"]["native_architecture"])
                expected = {row["brainId"]: row["generationSha256"] for row in declarations}
                if (saved.get("brain_id") != brain_id or len(expected) != len(declarations)
                        or {row["parentId"]: row["generationSha256"] for row in descriptor["parents"]} != expected
                        or descriptor["sizing"].get("reviewedSettingsSha256") != _sha(settings.to_dict())):
                    raise ValueError("Basic merge restart changed its actual original parents or reviewed settings")
                saved = descriptor = record = None
            brain = AdaptiveBrain.load(root, expected_brain_id=brain_id)
            adoption = validate_runtime_adoption(brain.connected_runtime_adoption)
        else:
            plan = prepare_fresh_basic_connected_brain(root, brain_id, declarations, settings,
                cancelled=cancelled, metadata_scope=metadata_scope, sizing={"planKind": "preserved-native-parent-files",
                    "reviewedSettingsSha256": _sha(settings.to_dict()), "deviceFitVerified": False,
                    "fullIntegrationVerified": False})
            # Track the actual target before __init__, so a later original
            # FD/domain failure retains this object, not a replacement model.
            brain = AdaptiveBrain.__new__(AdaptiveBrain)
            brain.__init__(brain_id, root, plan.config, _basic_connected_plan=plan,
                _connected_cancelled=cancelled)
            if progress is not None:
                progress("adopting", {"regions": len(plan.source.descriptor["regions"]), "parents": len(declarations)})
            adoption = adopt_connected_runtime(brain, plan.snapshots, cancelled=cancelled, _basic_sources=plan)
            plan.complete_merge(brain)
            brain.save()
        if cancelled is not None and cancelled():
            raise InterruptedError("Basic merge stopped after its original committed assembly")
        descriptor = validate_basic_connected_architecture(brain.config.native_architecture)
        receipt = {"format": "omni-full-native-assembly", "formatVersion": 1,
            "nativeFormat": "basic-radix3", "brainId": brain_id,
            "descriptorSha256": descriptor["connectedDescriptorSha256"], "nativeArchitecture": descriptor,
            "runtimeAdoption": adoption, "regionalState": _inventory(brain),
            "parameterAccounting": brain.parameter_accounting(), "parameterChecksum": brain.parameter_checksum()}
        receipt["origin"] = _make_origin(brain, receipt, metadata_scope=metadata_scope, cancelled=cancelled)
        atomic_write_json(root / "engine" / "connected-assembly.json", receipt)
        if progress is not None:
            progress("assembled", {"regions": len(descriptor["regions"]), "parents": len(declarations), "counts": adoption["counts"]})
        return receipt
    finally:
        _retire(root, brain_id, brain, plan)


@_merge_call
def verify_basic_connected_merge(root, brain_id, *, cancelled=None, metadata_scope=None):
    from .brain import AdaptiveBrain
    from .full_merge import _full_merge_metadata
    from .connected_runtime import validate_runtime_adoption, validate_pending_ingestions
    root = Path(root).resolve()
    _retry_original_cleanup(root, brain_id)
    # The complete receipt includes proportional constructor DATA. Keep its
    # original admitted scope until verification and cleanup have returned.
    from contextlib import ExitStack
    scopes = ExitStack()
    receipt = None
    brain = None
    try:
        receipt = scopes.enter_context(_full_merge_metadata(root / "engine" / "connected-assembly.json",
            metadata_scope=metadata_scope, cancelled=cancelled))[0]
        if (receipt.get("format") != "omni-full-native-assembly" or receipt.get("formatVersion") != 1
                or receipt.get("brainId") != brain_id or receipt.get("nativeFormat") != "basic-radix3"):
            raise ValueError("Basic connected restart has another original assembly receipt")
        if cancelled is not None and cancelled():
            raise InterruptedError("Basic merge stopped before original-source verification")
        brain = AdaptiveBrain.load(root, expected_brain_id=brain_id)
        descriptor = validate_basic_connected_architecture(brain.config.native_architecture)
        adoption = validate_runtime_adoption(brain.connected_runtime_adoption)
        inventory = _inventory(brain)
        if (descriptor != receipt.get("nativeArchitecture") or descriptor["connectedDescriptorSha256"] != receipt.get("descriptorSha256")
                or adoption != receipt.get("runtimeAdoption") or inventory != receipt.get("regionalState")
                or brain.parameter_checksum() != receipt.get("parameterChecksum")):
            raise ValueError("Basic connected restart changed its actual original graph/bank/runtime state")
        pending = validate_pending_ingestions(brain.connected_pending_ingestions)
        origin = verify_basic_connected_origin(brain.engine_path / "origin", brain_id=brain_id,
            descriptor_sha256=descriptor["connectedDescriptorSha256"], policy=brain.resource_policy,
            metadata_scope=metadata_scope, cancelled=cancelled)
        if origin != receipt.get("origin"):
            raise ValueError("Basic connected origin changed after its original assembly")
        return {"brainId": brain_id, "verified": True, "nativeFormat": "basic-radix3",
            "descriptorSha256": descriptor["connectedDescriptorSha256"], "regionalState": inventory,
            "runtimeAdoption": adoption, "origin": origin, "conversation": brain.conversation.integrity(),
            "replay": brain.replay.checkpoint(), "pendingIngestions": pending,
            "parameterAccounting": brain.parameter_accounting()}
    finally:
        try:
            _retire(root, brain_id, brain, None)
        finally:
            receipt = None
            scopes.close()
