"""Explicit prompt-free speech frontier after an already-completed idle pass.

The selected immutable capsule is authorized only by brain.json. It is not a
human chat, a side CURRENT pointer, or permission to rerun idle learning.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import codecs
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import threading
import time
import uuid
import weakref

import torch

from .execution_checkpoint import canonical
from .execution_state_codec import ExecutionStateReader, ExecutionStateWriter
from .generation_cursor import NativeGenerationCursor
from .persistence import atomic_write_bytes


FORMAT = "omni-native-idle-speech-checkpoint"
VERSION = 1
ULTRA_FIELD, STANDARD_FIELD = "ultra_idle_speech", "idle_speech"
ULTRA_SLOT, STANDARD_SLOT = "_ultra_pending_idle_speech_publication", "_pending_idle_speech_publication"
COMPLETION_SLOT = "_idle_speech_completion"
LIVE_SLOT = "_idle_speech_session"
_SESSIONS = weakref.WeakSet()
_PRESENTATIONS = weakref.WeakSet()
_PRESENTATION_KEY = object()
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_ID = re.compile(r"[a-f0-9]{32}\Z")
_FILE = re.compile(r"t-[0-9]+\.safetensors\Z")
_SOURCE_FIELDS = {"idleCycleIndex", "attentionEpoch", "traceId", "parameterChecksumBefore", "parameterChecksumAfter"}


def _text(value, maximum=4096):
    if (type(value) is not str or not value or "\0" in value
            or len(value.encode("utf8")) > maximum):
        raise ValueError("idle speech identity is invalid")
    return value


def _count(value):
    if type(value) is not int or not 0 <= value <= (1 << 53) - 1:
        raise ValueError("idle speech count is not an exact nonnegative integer")
    return value


def _source(value):
    if type(value) is not dict or set(value) != _SOURCE_FIELDS:
        raise ValueError("idle speech lost its original completed-cognition source")
    for key in ("idleCycleIndex", "attentionEpoch"): _count(value[key])
    if not isinstance(value["traceId"], str) or not _ID.fullmatch(value["traceId"]):
        raise ValueError("idle speech has no original trace identity")
    for key in ("parameterChecksumBefore", "parameterChecksumAfter"):
        if not isinstance(value[key], str) or not _SHA.fullmatch(value[key]):
            raise ValueError("idle speech source checksum is invalid")


def validate_idle_speech_continuation(value, *, brain_id=None):
    fields = {"format", "version", "brainId", "jobId", "promptFree", "promptTokenCount", "source",
        "completion", "sampling", "boundaryTokenIds"}
    version = value.get("version") if type(value) is dict else None
    extras = {"presentation"} | ({"workingSource"} if "workingSource" in value else set()) if type(value) is dict and version == 2 else set()
    if (type(value) is not dict or set(value) != fields | extras or value["format"] != "omni-idle-speech-continuation"
            or type(version) is not int or version not in (1, 2)
            or value["promptFree"] is not True or type(value["promptTokenCount"]) is not int or value["promptTokenCount"] != 0):
        raise ValueError("idle speech requires its explicit prompt-free continuation")
    _text(value["brainId"])
    if brain_id is not None and value["brainId"] != brain_id:
        raise ValueError("idle speech belongs to another brain")
    if not isinstance(value["jobId"], str) or not _ID.fullmatch(value["jobId"]):
        raise ValueError("idle speech job identity is invalid")
    _source(value["source"])
    sampling = value["sampling"]
    if (type(sampling) is not dict or set(sampling) != {"temperature", "topK", "noise", "seed"}
            or type(sampling["seed"]) is not int or type(sampling["topK"]) is not int or sampling["topK"] < 0
            or any(type(sampling[key]) not in (int, float) or not math.isfinite(sampling[key])
                for key in ("temperature", "noise")) or sampling["temperature"] <= 0 or sampling["noise"] < 0):
        raise ValueError("idle speech sampling policy changed")
    if (type(value["boundaryTokenIds"]) is not list or len(value["boundaryTokenIds"]) != 2
            or any(type(item) is not int or item < 0 for item in value["boundaryTokenIds"])):
        raise ValueError("idle speech lost its two structural decoder boundary symbols")
    completion = value["completion"]
    if type(completion) is not dict or set(completion) != {"trace", "clockValue", "previous", "plasticityEvents", "confidence", "activeAssemblyIds", "afterimageId"}:
        raise ValueError("idle speech lost its pending completed-pass boundary")
    if (type(completion["trace"]) is not dict or completion["trace"].get("id") != value["source"]["traceId"]
            or completion["trace"].get("promptTokenCount") != 0 or completion["trace"].get("hiddenBehavioralPrompt") is not False):
        raise ValueError("idle speech completion trace has a different source")
    previous = completion["previous"]
    if type(previous) is not dict or set(previous) != {"idleCycles", "lastIdleCycleAt", "lastActivityDecay", "lastVisibleActionAt"}:
        raise ValueError("idle speech counter/clock boundary is invalid")
    if _count(previous["idleCycles"]) != value["source"]["idleCycleIndex"]:
        raise ValueError("idle speech would repeat or skip a completed cognition pass")
    _count(completion["plasticityEvents"])
    for number in (completion["clockValue"], completion["confidence"], previous["lastIdleCycleAt"], previous["lastActivityDecay"], previous["lastVisibleActionAt"]):
        if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
            raise ValueError("idle speech clock or confidence is invalid")
    if completion["confidence"] > 1 or type(completion["activeAssemblyIds"]) is not list:
        raise ValueError("idle speech source activity is invalid")
    for identifier in completion["activeAssemblyIds"]: _text(identifier)
    if type(completion["afterimageId"]) is not str:
        raise ValueError("idle speech afterimage identity is invalid")
    if version == 2:
        presentation = value["presentation"]
        if (type(presentation) is not dict or set(presentation) != {"sequence", "utf8Bytes", "outputTokens", "sha256"}
                or not _SHA.fullmatch(str(presentation["sha256"]))):
            raise ValueError("idle speech lost its actual published prefix boundary")
        for name in ("sequence", "utf8Bytes", "outputTokens"): _count(presentation[name])
        if "workingSource" in value:
            source = value["workingSource"]
            if (type(source) is not dict or set(source) != {"format", "version", "ownerId", "revision", "epoch", "namespace", "prefix", "promptSha256"}
                    or source["format"] != "omni-ultra-working-source" or type(source["version"]) is not int or source["version"] != 1
                    or source["namespace"] != "idle:" + value["jobId"] or type(source["prefix"]) not in (tuple, list)
                    or len(source["prefix"]) != 2 or not _SHA.fullmatch(str(source["promptSha256"]))):
                raise ValueError("idle speech lost its actual native working source")
            _text(source["ownerId"]); _count(source["revision"]); _count(source["epoch"])
            for pair, token in zip(source["prefix"], value["boundaryTokenIds"]):
                if type(pair) not in (tuple, list) or len(pair) != 2 or pair[0] != token or not _SHA.fullmatch(str(pair[1])):
                    raise ValueError("idle working source differs from its original structural symbols")
    return value


def _binding_id(record):
    return hashlib.sha256(canonical({"brainId": record["brainId"], "jobId": record["jobId"],
        "kind": record["kind"], "binding": record["binding"]})).hexdigest()


def validate_idle_speech_record(record, *, brain_id=None):
    fields = {"format", "version", "kind", "brainId", "jobId", "checkpointId", "status", "phase",
        "promptFree", "promptTokenCount", "backend", "source", "binding", "bindingId", "minimumContextTokens", "files", "payload"}
    if type(record) is not dict: raise ValueError("idle speech checkpoint is not a closed record")
    kind = record.get("kind")
    compatibility = "ultraRuntimeCompatibility" if kind == "ultra" else "runtimeCompatibility"
    if (set(record) != fields | {compatibility} or record["format"] != FORMAT
            or type(record["version"]) is not int or record["version"] != VERSION
            or kind not in ("standard", "ultra") or record["status"] != "suspended" or record["phase"] != "idle-speech"
            or record["promptFree"] is not True or type(record["promptTokenCount"]) is not int or record["promptTokenCount"] != 0):
        raise ValueError("idle speech checkpoint has unknown/missing source fields")
    _text(record["brainId"])
    if brain_id is not None and record["brainId"] != brain_id: raise ValueError("idle speech checkpoint belongs to another brain")
    if any(not isinstance(record[key], str) or not _ID.fullmatch(record[key]) for key in ("jobId", "checkpointId")):
        raise ValueError("idle speech checkpoint/job identity is invalid")
    _source(record["source"])
    if not _count(record["minimumContextTokens"]): raise ValueError("idle speech has no retained context minimum")
    _text(record["backend"], 128)
    binding = record["binding"]
    names = {"neural", "memory", "parameterChecksum", "attentionEpoch"} if kind == "ultra" else {"mutableState", "substrate", "parameterChecksum", "attentionEpoch"}
    optional_backend = {"trustedBackendExtensionsSha256"} if type(binding) is dict and "trustedBackendExtensionsSha256" in binding else set()
    if (type(binding) is not dict or set(binding) != names | optional_backend
            or not isinstance(binding["parameterChecksum"], str) or not _SHA.fullmatch(binding["parameterChecksum"])
            or binding["attentionEpoch"] != record["source"]["attentionEpoch"]):
        raise ValueError("idle speech checkpoint has a different learned source binding")
    _count(binding["attentionEpoch"])
    if optional_backend and (not isinstance(binding["trustedBackendExtensionsSha256"], str)
            or not _SHA.fullmatch(binding["trustedBackendExtensionsSha256"])):
        raise ValueError("idle speech trusted backend binding is invalid")
    if kind == "ultra":
        from .ultra_complete_state import component_pointer, NEURAL_COMPONENT, MEMORY_COMPONENT
        component_pointer(binding["neural"], NEURAL_COMPONENT)
        component_pointer(binding["memory"], MEMORY_COMPONENT)
    else:
        for name in ("mutableState", "substrate"):
            pointer = binding[name]
            if (type(pointer) is not dict or not isinstance(pointer.get("activeGeneration"), str)
                    or not _SHA.fullmatch(pointer["activeGeneration"]) or not isinstance(pointer.get("contentSha256"), str)
                    or not _SHA.fullmatch(pointer["contentSha256"])):
                raise ValueError("idle speech lost its actual legacy generation pointer")
    if record["bindingId"] != _binding_id(record): raise ValueError("idle speech learned binding checksum differs")
    if type(record["files"]) is not dict or type(record[compatibility]) is not dict:
        raise ValueError("idle speech lost its exact activity files/runtime seal")
    for name, descriptor in record["files"].items():
        if (type(name) is not str or not _FILE.fullmatch(name) or type(descriptor) is not dict
                or set(descriptor) != {"sha256", "bytes", "device", "shape", "dtype"}
                or not isinstance(descriptor["sha256"], str) or not _SHA.fullmatch(descriptor["sha256"])
                or not _count(descriptor["bytes"]) or type(descriptor["shape"]) is not list):
            raise ValueError("idle speech activity file inventory is invalid")
        for dimension in descriptor["shape"]: _count(dimension)
        _text(descriptor["device"], 128); _text(descriptor["dtype"], 64)
    payload = record["payload"]
    if type(payload) is not dict or set(payload) != {"kind", "entries"} or payload["kind"] != "map" or type(payload["entries"]) is not list:
        raise ValueError("idle speech has no closed native cursor payload")
    expected = {"cursor", "continuation", "activityClock", "privateRngOwner"} if kind == "ultra" else {"cursor", "continuation", "activityClock", "globalRng"}
    if (len(payload["entries"]) != len(expected) or any(type(row) is not list or len(row) != 2 or type(row[0]) is not str for row in payload["entries"])
            or {row[0] for row in payload["entries"]} != expected):
        raise ValueError("idle speech payload dropped or duplicated its exact owners")
    return record


def idle_speech_directory(engine, record):
    validate_idle_speech_record(record)
    return Path(engine) / "idle-speech" / record["jobId"] / record["checkpointId"]


def idle_speech_files(engine, record):
    """Exact selected relative closure, never a recursive directory glob."""
    directory = idle_speech_directory(engine, record)
    prefix = directory.relative_to(Path(engine)).as_posix()
    yield prefix + "/m-" + hashlib.sha256(canonical(record)).hexdigest() + ".json"
    for name in record["files"]: yield prefix + "/" + name


def _signature(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def idle_speech_snapshot_entries(engine, metadata):
    """Authenticated selected files, not orphan/failed-attempt directory scans."""
    fields = [name for name in (ULTRA_FIELD, STANDARD_FIELD) if metadata.get(name) is not None]
    if len(fields) > 1: raise ValueError("saved parent has ambiguous idle speech sources")
    if not fields: return
    field = fields[0]
    record = validate_idle_speech_record(metadata[field], brain_id=metadata["brain_id"])
    native = record["kind"] == "ultra"
    if (field == ULTRA_FIELD) != native: raise ValueError("saved idle speech source architecture changed")
    binding = record["binding"]
    if (binding["neural" if native else "mutableState"] != metadata.get("mutable_state")
            or binding["memory" if native else "substrate"] != (metadata.get("substrate") or {}).get("persistence")):
        raise ValueError("saved idle speech belongs to different selected learned components")
    root, encoded = Path(engine), canonical(record)
    for path in (root, root / "idle-speech", root / "idle-speech" / record["jobId"], idle_speech_directory(root, record)):
        if not stat.S_ISDIR(path.stat(follow_symlinks=False).st_mode):
            raise ValueError("saved idle speech source directory is unsafe")
    for relative in idle_speech_files(root, record):
        path = root / relative
        name = path.name
        expected, size = ((hashlib.sha256(encoded).hexdigest(), len(encoded)) if name.startswith("m-")
            else (record["files"][name]["sha256"], record["files"][name]["bytes"]))
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        try:
            before, digest = os.fstat(descriptor), hashlib.sha256()
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size != size:
                raise ValueError("saved idle speech selected file is unsafe or has another size")
            while True:
                part = os.read(descriptor, 65536)
                if not part: break
                digest.update(part)
            if (_signature(before) != _signature(os.fstat(descriptor))
                    or _signature(before) != _signature(path.stat(follow_symlinks=False)) or digest.hexdigest() != expected):
                raise ValueError("saved idle speech exact source file changed")
        finally: os.close(descriptor)
        yield relative, path, expected


class _IdleSpeechPublication:
    def __init__(self, brain, cursor, continuation, *, kind):
        if type(cursor) is not NativeGenerationCursor:
            raise ValueError("idle speech requires its actual native text cursor")
        if (brain.config.hardware_tier == "ultra-workstation") != (kind == "ultra"):
            raise ValueError("idle speech cannot substitute another architecture owner")
        validate_idle_speech_continuation(continuation, brain_id=brain.brain_id)
        if cursor.input_length != 2 or cursor.token_budget is not None:
            raise ValueError("autonomous speech has no implicit length limit or invented prompt")
        cursor.validate(cursor.generated[:, :cursor.input_length], cursor.options)
        if cursor.generated[0, :2].detach().cpu().tolist() != continuation["boundaryTokenIds"]:
            raise ValueError("idle speech cursor differs from its original structural boundary")
        self.brain, self.cursor, self.continuation, self.kind = brain, cursor, continuation, kind
        self._cursor_identity = id(cursor)
        self.job_id, self.identifier = continuation["jobId"], uuid.uuid4().hex
        self.active, self.record, self._global_committed = True, None, False
        self._source_family = self._standard_device_source = self._source_writer = self._validation_lease = None
        self._source_phase, self._file_ids, self._record_file = "prepare", {}, None
        self._closed_sources = False
        self.directory = Path(brain.engine_path) / "idle-speech" / self.job_id / self.identifier
        for directory in (Path(brain.engine_path) / "idle-speech", self.directory.parent):
            if directory.is_symlink(): raise ValueError("idle speech state cannot follow a symbolic link")
            directory.mkdir(mode=0o700, exist_ok=True)
        self.directory.mkdir(mode=0o700)
        try:
            from .ultra_execution_sources import fingerprint
            before = fingerprint(self._source_tree(), gpu_metadata_only=True)
            gpu = tuple((path, value) for path, value in self.tensor_leaves() if value.device.type != "cpu")
            if gpu:
                if kind != "ultra":
                    from .idle_device_source import StandardIdleDeviceSource
                    self._standard_device_source = StandardIdleDeviceSource(brain.resource_policy, gpu, brain.device)
                else:
                    from .ultra_native_brain_host import UltraNativeBrainHost
                    from .ultra_device_tensor_state import UltraDeviceTensorFamily
                    from .ultra_app_activity import native_module_activity_scope
                    host = brain.__dict__.get("_ultra_native_host")
                    if type(host) is not UltraNativeBrainHost or host.result.module.decoder is not brain.decoder:
                        raise ValueError("idle GPU source needs its actual same-brain host")
                    with native_module_activity_scope(brain.decoder):
                        self._source_family = UltraDeviceTensorFamily(host.resources.hooks(), gpu)
                        self._source_family.__enter__()
            self._validation_lease = brain.resource_policy.reserve_ram(131072, "idle speech exact source/file validation")
            if before != fingerprint(self._source_tree(), gpu_metadata_only=True):
                raise ValueError("idle speech source changed during read admission")
            with self.read_scope(): self.source = self._source_fingerprint()
            if kind == "ultra":
                from .ultra_execution_compatibility import capture_ultra_execution_compatibility
                self.compatibility = capture_ultra_execution_compatibility(brain.decoder, brain.device)
                from .ultra_execution_checkpoint import private_rng_marker
                owner = {"privateRngOwner": private_rng_marker(brain.brain_id)}
            else:
                from .execution_compatibility import capture_execution_compatibility
                from .execution_rng import capture_execution_rng
                self.compatibility = capture_execution_compatibility(brain.device)
                owner = {"globalRng": capture_execution_rng(brain.device)}
            writer = ExecutionStateWriter(self.directory, policy=brain.resource_policy)
            if self._source_family is not None:
                from .ultra_execution_tensor_writer import UltraExecutionStateWriter
                writer = UltraExecutionStateWriter(self.directory, policy=brain.resource_policy,
                    resources=host.resources.hooks(), family=self._source_family)
                self._source_writer = writer
            from .ultra_app_activity import native_module_activity_scope
            native_scope = nullcontext() if self._source_family is None else native_module_activity_scope(brain.decoder)
            with native_scope:
                self.payload = writer.encode({"cursor": cursor, "continuation": continuation,
                    "activityClock": brain._owned_activity_clock().snapshot(), **owner})
                self.files = writer.files
                self._file_signature = hashlib.sha256(canonical(self.files)).hexdigest()
                # Portable activity may create actual admitted GPU readout
                # clones. The source family/fences stay held, but a final-CAS
                # command window cannot also be an allocation window.
                with self.read_scope(): self.validate()
        except BaseException:
            self.active = False
            self._source_phase = None
            self.close_sources()
            raise
        finally: self._source_phase = None

    def _source_tree(self):
        return {"cursor": self.cursor, "continuation": self.continuation}

    def tensor_leaves(self):
        from .ultra_execution_sources import tensor_leaves
        return tuple(tensor_leaves(self._source_tree()))

    def _source_fingerprint(self):
        from .ultra_execution_sources import fingerprint
        reader = self._source_family or self._standard_device_source
        if reader is not None:
            reader.assert_closure(tuple((path, value) for path, value in self.tensor_leaves() if value.device.type != "cpu"))
        return fingerprint(self._source_tree(), device_read=reader)

    def read_scope(self):
        if self._standard_device_source is not None: return self._standard_device_source.read_scope()
        return nullcontext() if self._source_family is None else self._source_family.validation_window()

    def validation_window(self):
        if self._standard_device_source is not None: return self._standard_device_source.read_scope()
        return nullcontext() if self._source_family is None else self._source_family.hold_validation_window()

    def owned_activity_ids(self):
        from .ultra_native_cortical_runtime import UltraGenerationActivity
        activity = getattr(self.cursor, "ultra_activity", None)
        return set() if type(activity) is not UltraGenerationActivity else {id(activity)}

    def validate(self):
        if not self.active or self.source != self._source_fingerprint():
            raise ValueError("idle speech source changed before its complete publication")
        if self._file_signature != hashlib.sha256(canonical(self.files)).hexdigest():
            raise ValueError("idle speech activity inventory changed")
        targets = [(name, value["sha256"], value["bytes"]) for name, value in self.files.items()]
        if self._record_file is not None: targets.append(self._record_file)
        for name, expected, size in targets:
            path = self.directory / name
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size != size:
                    raise ValueError("idle speech source file ownership changed")
                digest = hashlib.sha256()
                while True:
                    part = os.read(descriptor, 65536)
                    if not part: break
                    digest.update(part)
                after, current = os.fstat(descriptor), path.stat(follow_symlinks=False)
                identity = _signature(before)
                if (identity != _signature(after) or identity != _signature(current) or digest.hexdigest() != expected
                        or name in self._file_ids and self._file_ids[name] != identity):
                    raise ValueError("idle speech exact file changed")
                self._file_ids[name] = identity
            finally: os.close(descriptor)
        if self.record is not None and hashlib.sha256(canonical(self.record)).hexdigest() != self._record_file[1]:
            raise ValueError("idle speech descriptor changed before publication")

    def bound_record(self, brain, binding):
        if brain is not self.brain or self.record is not None:
            raise ValueError("idle speech publication belongs to one exact complete parent")
        with self.read_scope(): self.validate()
        if self.kind == "ultra":
            selected = {name: binding[name] for name in ("neural", "memory", "parameterChecksum")}
        else:
            selected = {name: binding[name] for name in ("mutableState", "substrate", "parameterChecksum")}
        selected["attentionEpoch"] = brain._attention_epoch()
        from .trusted_backend_extensions import current_backend_fingerprint
        backend = current_backend_fingerprint()
        if backend is not None: selected["trustedBackendExtensionsSha256"] = backend
        record = {"format": FORMAT, "version": VERSION, "kind": self.kind, "brainId": brain.brain_id,
            "jobId": self.job_id, "checkpointId": self.identifier, "status": "suspended", "phase": "idle-speech",
            "promptFree": True, "promptTokenCount": 0, "backend": str(brain.device),
            "source": self.continuation["source"], "binding": selected, "minimumContextTokens": self.cursor.minimum_context_tokens(),
            "files": self.files, "payload": self.payload,
            "ultraRuntimeCompatibility" if self.kind == "ultra" else "runtimeCompatibility": self.compatibility}
        record["bindingId"] = _binding_id(record)
        validate_idle_speech_record(record, brain_id=brain.brain_id)
        encoded = canonical(record)
        digest = hashlib.sha256(encoded).hexdigest()
        brain.resource_policy.require_disk(len(encoded) + 65536, "idle speech immutable descriptor")
        name = "m-" + digest + ".json"
        atomic_write_bytes(self.directory / name, encoded)
        self.record, self._record_file = record, (name, digest, len(encoded))
        with self.read_scope(): self.validate()
        return record

    def close_sources(self):
        if self.active or self._source_phase is not None:
            raise RuntimeError("idle speech sources cannot retire during publication")
        if self._closed_sources: return
        try:
            from .ultra_app_activity import native_module_activity_scope
            scope = nullcontext() if self._source_family is None else native_module_activity_scope(self.brain.decoder)
            with scope:
                if self._source_writer is not None:
                    self._source_writer.close(); self._source_writer = None
                if self._source_family is not None:
                    self._source_family.retry_cleanup(); self._source_family = None
            if self._standard_device_source is not None:
                self._standard_device_source.close(); self._standard_device_source = None
            if self._validation_lease is not None:
                self._validation_lease.release(); self._validation_lease = None
            self.cursor = self.continuation = None
            self._closed_sources = True
        except BaseException as error:
            error.retirement_owner, error.committed = self, self._global_committed
            raise

    retry_cleanup = close_sources


class UltraIdleSpeechPublication(_IdleSpeechPublication):
    def __init__(self, brain, cursor, continuation):
        super().__init__(brain, cursor, continuation, kind="ultra")


class StandardIdleSpeechPublication(_IdleSpeechPublication):
    def __init__(self, brain, cursor, continuation):
        super().__init__(brain, cursor, continuation, kind="standard")


def _manifest(brain):
    field = "_ultra_idle_speech_manifest" if brain.config.hardware_tier == "ultra-workstation" else "_idle_speech_manifest"
    return brain.__dict__.get(field)


def validate_completed_idle_speech(value, *, brain_id):
    if type(value) is not list: raise ValueError("completed idle speech receipts must be ordered")
    seen = set()
    for row in value:
        version = row.get("version") if type(row) is dict else None
        fields = {"format", "version", "brainId", "jobId", "checkpointId", "bindingId", "traceId", "status", "generatedTokens"}
        if (type(row) is not dict or set(row) != fields | ({"handoff"} if version == 2 else set())
                or row["format"] != "omni-idle-speech-completion" or type(version) is not int or version not in (1, 2)
                or row["brainId"] != brain_id or row["status"] not in (("steered",) if version == 2 else ("completed", "cancelled"))
                or any(not isinstance(row[key], str) or not _ID.fullmatch(row[key]) for key in ("jobId", "traceId"))
                or row["jobId"] in seen
                or row["checkpointId"] is not None and (not isinstance(row["checkpointId"], str) or not _ID.fullmatch(row["checkpointId"]))
                or row["bindingId"] is not None and (not isinstance(row["bindingId"], str) or not _SHA.fullmatch(row["bindingId"]))):
            raise ValueError("completed idle speech receipt is invalid")
        _count(row["generatedTokens"]); seen.add(row["jobId"])
        if version == 2:
            from .idle_steering import validate_idle_steer
            handoff = row["handoff"]
            if (type(handoff) is not dict or set(handoff) != {"format", "version", "control", "publishedUtf8Bytes", "prefixSha256"}
                    or handoff["format"] != "omni-idle-handoff-completion" or type(handoff["version"]) is not int or handoff["version"] != 1
                    or not _SHA.fullmatch(str(handoff["prefixSha256"]))):
                raise ValueError("completed idle handoff lost its exact selected prefix")
            _count(handoff["publishedUtf8Bytes"])
            control = validate_idle_steer(handoff["control"], brain_id=brain_id)
            target = control["target"]
            if target["kind"] == "paused-job" and (target["jobId"] != row["jobId"] or target["traceId"] != row["traceId"]
                    or target["checkpointId"] != row["checkpointId"] or target["bindingId"] != row["bindingId"]):
                raise ValueError("completed idle handoff differs from its original paused source")
    return value


def idle_speech_metadata(brain):
    from .idle_steering import idle_cognition_metadata
    result = idle_cognition_metadata(brain)
    saved = _manifest(brain)
    completing = brain.__dict__.get(COMPLETION_SLOT)
    if saved is not None and completing is None:
        validate_idle_speech_record(saved, brain_id=brain.brain_id)
        result[ULTRA_FIELD if brain.config.hardware_tier == "ultra-workstation" else STANDARD_FIELD] = saved
    receipts = brain.__dict__.get("_completed_idle_speech", [])
    if receipts:
        result["completed_idle_speech"] = validate_completed_idle_speech(receipts, brain_id=brain.brain_id)
    return result


def adopt_idle_speech_metadata(brain, metadata):
    from .idle_steering import adopt_idle_cognition_metadata
    adopt_idle_cognition_metadata(brain, metadata)
    native = brain.config.hardware_tier == "ultra-workstation"
    field, other = (ULTRA_FIELD, STANDARD_FIELD) if native else (STANDARD_FIELD, ULTRA_FIELD)
    if metadata.get(other) is not None: raise ValueError("idle speech has another architecture source")
    record = metadata.get(field)
    if record is not None:
        validate_idle_speech_record(record, brain_id=brain.brain_id)
        if (record["kind"] == "ultra") != native: raise ValueError("idle speech source kind changed")
    brain.__dict__["_ultra_idle_speech_manifest" if native else "_idle_speech_manifest"] = record
    receipts = validate_completed_idle_speech(metadata.get("completed_idle_speech", []), brain_id=brain.brain_id)
    if receipts: brain.__dict__["_completed_idle_speech"] = receipts
    else: brain.__dict__.pop("_completed_idle_speech", None)


class IdleSpeechConflictError(ValueError):
    """An exact paused invocation, not insufficient RAM or permission to drop it."""
    def __init__(self, brain, operation, job_id):
        super().__init__("idle speech is preserved at its exact source boundary; resume/steer that job before " + str(operation))
        self.data = {"paused": True, "recoverable": True, "idleSpeechPending": True,
            "brainId": brain.brain_id, "idleJobId": job_id, "operation": str(operation),
            "discarded": False, "cognitionRepeated": False, "resourceShortage": False}


def require_idle_mutation_allowed(brain, *, operation):
    if brain.__dict__.get("_idle_output_delivery") is not None:
        from .idle_output_custody import require_no_pending_idle_output
        require_no_pending_idle_output(brain)
    if brain.__dict__.get("_standard_idle_checkpoint_fate") is not None:
        from .standard_idle_checkpoint_fate import standard_idle_fate_requires_retention
        if standard_idle_fate_requires_retention(brain):
            fate = brain.__dict__["_standard_idle_checkpoint_fate"]
            error = IdleSpeechConflictError(brain, operation, fate.job_id)
            error.data.update(idleCommitUncertain=True, committed=None)
            raise error
    if brain.__dict__.get("_idle_cognition_handoff_completion") is not None:
        from .idle_steering import require_idle_cognition_mutation_allowed
        require_idle_cognition_mutation_allowed(brain, operation=operation)
    saved, session = _manifest(brain), brain.__dict__.get(LIVE_SLOT)
    if saved is None and session is None: return
    if operation == "checkpoint-publication":
        native = brain.config.hardware_tier == "ultra-workstation"
        pending = brain.__dict__.get(ULTRA_SLOT if native else STANDARD_SLOT)
        if pending is not None or brain.__dict__.get(COMPLETION_SLOT) is not None:
            return guard_complete_idle_speech(brain, pending=pending)
    if session is not None:
        if type(session) is not IdleSpeechSession or session.brain is not brain or session not in _SESSIONS:
            raise ValueError("idle mutation guard has another live source owner")
        job_id = session.continuation["jobId"]
    else:
        validate_idle_speech_record(saved, brain_id=brain.brain_id)
        job_id = saved["jobId"]
    raise IdleSpeechConflictError(brain, operation, job_id)


def guard_complete_idle_speech(brain, pending=None):
    """Read-only pause guard; no serialized bool may authorize replacement."""
    saved = _manifest(brain)
    if saved is not None: validate_idle_speech_record(saved, brain_id=brain.brain_id)
    expected = UltraIdleSpeechPublication if brain.config.hardware_tier == "ultra-workstation" else StandardIdleSpeechPublication
    if pending is not None:
        if type(pending) is not expected or pending.brain is not brain or not pending.active:
            raise ValueError("idle speech save needs its exact current publication")
        if saved is not None and saved["jobId"] != pending.job_id:
            raise ValueError("idle speech cannot replace a different paused job")
        return saved
    completion = brain.__dict__.get(COMPLETION_SLOT)
    if saved is not None and not (type(completion) is IdleSpeechCompletion and completion.brain is brain
            and completion.active and completion.job_id == saved["jobId"]):
        raise ValueError("paused idle speech requires exact resume/steer before another save")
    if completion is not None: completion.validate()
    return saved


class IdleSpeechCompletion:
    """Live fate owner, not a receipt supplied by imported JSON."""
    def __init__(self, session):
        if (type(session) is not IdleSpeechSession or session not in _SESSIONS
                or session.brain.__dict__.get(LIVE_SLOT) is not session or session.phase != "finishing"
                or session.result is None):
            raise ValueError("idle completion requires its actual finished source session")
        brain, record, continuation = session.brain, session.record, session.continuation
        self.brain, self.job_id, self.active = brain, continuation["jobId"], True
        self._session, self._global_committed = session, False
        self.receipt = {"format": "omni-idle-speech-completion", "version": 1, "brainId": brain.brain_id,
            "jobId": self.job_id, "checkpointId": None if record is None else record["checkpointId"],
            "bindingId": None if record is None else record["bindingId"],
            "traceId": continuation["source"]["traceId"], "status": "completed",
            "generatedTokens": int(session.result[0].shape[1]) - 2}
        if session.steering is not None:
            if session.handoff is None: raise ValueError("idle handoff has no actual current request owner")
            session.handoff.require_session(session)
            from .idle_steering import validate_idle_steer
            control = validate_idle_steer(session.steering, brain_id=brain.brain_id)
            text = session._message.encode("utf8")
            self.receipt.update(version=2, status="steered", handoff={"format": "omni-idle-handoff-completion", "version": 1,
                "control": control, "publishedUtf8Bytes": len(text), "prefixSha256": hashlib.sha256(text).hexdigest()})
        self._receipt_hash = hashlib.sha256(canonical(self.receipt)).hexdigest()

    def validate(self):
        if (not self.active or self._session not in _SESSIONS or self.brain.__dict__.get(LIVE_SLOT) is not self._session
                or self._session.phase != "finishing" or hashlib.sha256(canonical(self.receipt)).hexdigest() != self._receipt_hash):
            raise ValueError("idle speech completion receipt changed before commit")


def acknowledge_idle_completion(brain, metadata):
    completion = brain.__dict__.get(COMPLETION_SLOT)
    if completion is None: return
    if type(completion) is not IdleSpeechCompletion or completion.brain is not brain:
        raise ValueError("idle completion acknowledgement has another live owner")
    completion.validate()
    if completion.receipt not in metadata.get("completed_idle_speech", []) or metadata.get(ULTRA_FIELD) is not None:
        raise ValueError("idle completion is not present in its actual committed parent")
    from .ultra_complete_state import UltraCompleteState
    from .ultra_connected_complete import UltraConnectedCompleteState
    owner = getattr(completion, "_root_commit_owner", None)
    if (type(owner) not in (UltraCompleteState, UltraConnectedCompleteState) or owner.brain is not brain
            or brain.__dict__.get("_ultra_complete_state_owner") is not owner or not owner._committed):
        raise ValueError("idle completion has no actual complete-parent replacement")
    completion._global_committed = True


class IdleSpeechRestoreSource:
    """Issued by an actual selected parent/file read, never imported JSON alone."""
    def __init__(self, brain, record):
        validate_idle_speech_record(record, brain_id=brain.brain_id)
        self.brain, self.record, self.active, self.thread = brain, record, True, threading.get_ident()
        self.directory = idle_speech_directory(brain.engine_path, record)
        self._lease, self._reader, self._file_ids = None, None, {}
        self._record_digest = hashlib.sha256(canonical(record)).hexdigest()
        metadata_path = Path(brain.engine_path) / "brain.json"
        before = metadata_path.stat(follow_symlinks=False)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("idle speech parent is not an owned regular file")
        try:
            self._lease = brain.resource_policy.reserve_ram(before.st_size * 12 + 131072,
                "idle speech authoritative parent and source metadata")
            if _signature(before) != _signature(metadata_path.stat(follow_symlinks=False)):
                raise ValueError("idle speech parent changed during metadata admission")
            raw = metadata_path.read_bytes()
            metadata = json.loads(raw)
            field = ULTRA_FIELD if record["kind"] == "ultra" else STANDARD_FIELD
            if (metadata.get("brain_id") != brain.brain_id
                    or canonical(metadata.get(field)) != canonical(record)):
                raise ValueError("idle speech is not the authoritative parent's selected job")
            self._parent_id, self._parent_sha = _signature(before), hashlib.sha256(raw).hexdigest()
            binding = record["binding"]
            if record["kind"] == "ultra":
                if binding["neural"] != metadata.get("mutable_state") or binding["memory"] != (metadata.get("substrate") or {}).get("persistence"):
                    raise ValueError("idle speech differs from its selected native components")
                from .ultra_execution_compatibility import require_ultra_execution_compatibility
                require_ultra_execution_compatibility(record["ultraRuntimeCompatibility"].get("sha256"), brain.decoder, brain.device)
            else:
                if binding["mutableState"] != metadata.get("mutable_state") or binding["substrate"] != (metadata.get("substrate") or {}).get("persistence"):
                    raise ValueError("idle speech differs from its selected learned generations")
                from .execution_compatibility import require_execution_compatibility
                require_execution_compatibility(record["runtimeCompatibility"], brain.device)
            from .trusted_backend_extensions import current_backend_fingerprint
            if current_backend_fingerprint() != binding.get("trustedBackendExtensionsSha256"):
                raise ValueError("idle speech trusted backend addons changed")
            if (str(brain.device) != record["backend"] or brain._attention_epoch() != binding["attentionEpoch"]
                    or brain.parameter_checksum() != binding["parameterChecksum"]):
                raise ValueError("idle speech no longer matches its actual learned source")
            self._directories = {}
            for path in (Path(brain.engine_path), Path(brain.engine_path) / "idle-speech", self.directory.parent, self.directory):
                info = path.stat(follow_symlinks=False)
                if not stat.S_ISDIR(info.st_mode): raise ValueError("idle speech directory ownership changed")
                self._directories[path] = (info.st_dev, info.st_ino)
            for relative in idle_speech_files(brain.engine_path, record):
                path = Path(brain.engine_path) / relative
                name = path.name
                expected = self._record_digest if name.startswith("m-") else record["files"][name]["sha256"]
                size = len(canonical(record)) if name.startswith("m-") else record["files"][name]["bytes"]
                descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
                try:
                    original, digest = os.fstat(descriptor), hashlib.sha256()
                    if not stat.S_ISREG(original.st_mode) or original.st_nlink != 1 or original.st_size != size:
                        raise ValueError("idle speech selected file is not its exact owned source")
                    while True:
                        chunk = os.read(descriptor, 65536)
                        if not chunk: break
                        digest.update(chunk)
                    if (_signature(original) != _signature(os.fstat(descriptor))
                            or _signature(original) != _signature(path.stat(follow_symlinks=False)) or digest.hexdigest() != expected):
                        raise ValueError("idle speech source checksum or identity changed")
                    self._file_ids[path] = _signature(original)
                finally: os.close(descriptor)
            self.require_reader(brain, self.directory, record["files"])
        except BaseException:
            self.close()
            raise

    def require_reader(self, brain, directory, files):
        # No resource callback, hash pass, import or decoder operation here.
        if (not self.active or self.thread != threading.get_ident() or brain is not self.brain
                or Path(directory) != self.directory or files is not self.record["files"]):
            raise ValueError("idle reader lost its exact held source capability")
        for path, identity in self._directories.items():
            info = path.stat(follow_symlinks=False)
            if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != identity:
                raise ValueError("idle reader ancestor source changed")
        if _signature((Path(brain.engine_path) / "brain.json").stat(follow_symlinks=False)) != self._parent_id:
            raise ValueError("idle reader authoritative parent changed")
        for path, identity in self._file_ids.items():
            if _signature(path.stat(follow_symlinks=False)) != identity:
                raise ValueError("idle reader selected file changed")

    def decode(self):
        self.require_reader(self.brain, self.directory, self.record["files"])
        brain, record = self.brain, self.record
        if record["kind"] == "ultra" and str(brain.device).startswith("mps"):
            from .ultra_execution_tensor_reader import UltraExecutionStateReader
            reader = UltraExecutionStateReader(self.directory, record["files"], brain=brain,
                pager=brain.working_attention_pager, device=brain.device, policy=brain.resource_policy,
                _idle_speech_source=self)
        else:
            from .idle_device_source import canonical_execution_device
            reader = ExecutionStateReader(self.directory, record["files"], pager=brain.working_attention_pager,
                device=canonical_execution_device(brain.device), policy=brain.resource_policy)
        self._reader = reader
        try:
            value = reader.decode(record["payload"])
            cursor, continuation = value["cursor"], value["continuation"]
            validate_idle_speech_continuation(continuation, brain_id=brain.brain_id)
            if (type(cursor) is not NativeGenerationCursor or cursor.token_budget is not None
                    or continuation["jobId"] != record["jobId"] or continuation["source"] != record["source"]
                    or value["activityClock"] != brain._owned_activity_clock().snapshot()
                    or not brain._owned_activity_clock().paused):
                raise ValueError("idle speech payload differs from its exact paused source")
            if record["kind"] == "ultra":
                from .ultra_execution_checkpoint import require_private_rng
                require_private_rng(value["privateRngOwner"], brain.brain_id)
            else:
                from .execution_rng import restore_execution_rng
                restore_execution_rng(value["globalRng"], brain.device)
            cursor.validate(cursor.generated[:, :cursor.input_length], cursor.options)
            if hashlib.sha256(canonical(record)).hexdigest() != self._record_digest:
                raise ValueError("idle reader source descriptor changed")
            self.require_reader(brain, self.directory, record["files"])
            cursor.bind_verified_cache(brain.decoder)
            return cursor, continuation
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self.active: return
        if self._reader is not None:
            self._reader.close(); self._reader = None
        if self._lease is not None:
            self._lease.release(); self._lease = None
        self.active = False


def make_idle_speech_continuation(brain, *, trace, clock_value, confidence, active_ids, afterimage_id, seed, noise):
    value = {"format": "omni-idle-speech-continuation", "version": 1, "brainId": brain.brain_id,
        "jobId": uuid.uuid4().hex, "promptFree": True, "promptTokenCount": 0,
        "source": {"idleCycleIndex": int(brain.counters["idle_cognition_cycles"]),
            "attentionEpoch": brain._attention_epoch(), "traceId": trace["id"],
            "parameterChecksumBefore": trace["parameterChecksumBefore"], "parameterChecksumAfter": trace["parameterChecksumAfter"]},
        "completion": {"trace": trace, "clockValue": float(clock_value),
            "previous": {"idleCycles": int(brain.counters["idle_cognition_cycles"]),
                "lastIdleCycleAt": float(brain.last_idle_cycle_at), "lastActivityDecay": float(brain.last_activity_decay),
                "lastVisibleActionAt": float(brain.last_idle_visible_action_at)},
            "plasticityEvents": int(brain.router.synapses.plasticity_events.item()), "confidence": float(confidence),
            "activeAssemblyIds": list(active_ids), "afterimageId": str(afterimage_id)},
        "sampling": {"temperature": float(brain.config.temperature), "topK": int(brain.config.top_k),
            "noise": float(noise), "seed": int(seed)},
        "boundaryTokenIds": [int(brain.tokenizer.bos_id), int(brain.tokenizer.brain_id)]}
    return validate_idle_speech_continuation(value, brain_id=brain.brain_id)


def idle_cognition_trace(brain, values):
    """The existing measured idle trace, captured before optional speech."""
    from datetime import datetime, timezone
    from .parameter_diagnostics import ParameterDeltaJournal
    organic = values["organic"]
    mode = "ponder" if organic["tension"] >= max(.5, organic["curiosity"]) else "imagine" if organic["curiosity"] >= .62 else "rehearse"
    return {"id": uuid.uuid4().hex, "createdAt": datetime.now(timezone.utc).isoformat(),
        "attentionEpoch": brain._attention_epoch(), "mode": mode, "seed": values["seed"],
        "promptTokenCount": 0, "hiddenBehavioralPrompt": False,
        "activeAssemblyIds": [str(assembly["id"]) for assembly in values["active"]],
        "organicState": values["action_state"],
        "liquidControls": {key: float(value.detach().mean().item()) for key, value in values["controls"].items()},
        "stdpUpdate": float(values["spike_metrics"]["stdp_update"]), "spikeRate": float(values["spike_metrics"]["spike_rate"]),
        "rehearsal": values["rehearsal"], "memorySettling": values["memory_settling"],
        "parameterChecksumBefore": values["parameter_before"], "parameterChecksumAfter": values["parameter_after"],
        "parameterDeltaNorm": values["parameter_delta"], "coreParameterDeltaNorm": values["parameter_delta"],
        "parameterDeltaScope": dict(ParameterDeltaJournal.scope), "substrateParameterDeltaNorm": None,
        "substrateParameterDeltaMeasured": False,
        "parameterChecksumScope": "module-registered learned tensors; excludes VSA vectors and sparse substrate edges",
        "actionPolicyFeatureChannel": "assembly-model", "actionPolicyScores": values["action_scores"],
        "proposedActionKinds": [str(action.get("kind", "")) for action in values["actions"]],
        "internallySettledActionKinds": [str(action.get("kind", "")) for action in values["internally_settled_actions"]],
        "note": "Measured prompt-free recurrent activity; not a hidden chain-of-thought transcript."}


def _append_idle_event_once(brain, trace, job_id):
    # Exact event_id lookup uses the existing UNIQUE index. A retry cannot
    # append another event or scan an unbounded operational history.
    encoded, identifier = canonical(trace).decode("utf8"), trace["id"]
    digest = hashlib.sha256(encoded.encode("utf8")).hexdigest()
    connection = brain.events.connection
    old = connection.execute("SELECT kind,brain_id,job_id,payload_sha256 FROM events WHERE event_id=?", (identifier,)).fetchone()
    expected = ("idle-cognition", brain.brain_id, job_id, digest)
    if old is not None:
        if tuple(old) != expected: raise ValueError("idle event identity has a different completed result")
        return
    connection.execute("INSERT INTO events(event_id,created_at,kind,brain_id,job_id,payload_json,payload_sha256) VALUES(?,?,?,?,?,?,?)",
        (identifier, time.time(), "idle-cognition", brain.brain_id, job_id, encoded, digest))


class IdlePresentationOwner:
    """Actual sampler scope; borrowed frontiers never outlive one boundary."""
    def __init__(self, key, session, decoder):
        if key is not _PRESENTATION_KEY or type(session) is not IdleSpeechSession:
            raise ValueError("idle presentation needs its exact sampler-issued owner")
        self.session, self.decoder, self.thread = session, decoder, threading.get_ident()
        self.active, self.busy = True, False
        _PRESENTATIONS.add(self)
        self.require(decoder)

    def require(self, decoder):
        session = self.session
        if (self not in _PRESENTATIONS or not self.active or self.thread != threading.get_ident()
                or decoder is not self.decoder or session.brain.decoder is not decoder
                or session not in _SESSIONS or session.brain.__dict__.get(LIVE_SLOT) is not session
                or session.phase != "running" or session.handoff is None):
            raise ValueError("idle presentation lost its actual decoder/invocation scope")
        session.handoff.require_session(session)

    def boundary(self, decoder, generated, emission_start, last_text_boundary):
        self.require(decoder)
        if self.busy: raise ValueError("idle presentation cannot reenter a borrowed frontier")
        session = self.session
        if not session.handoff.take_presentation(session): return
        self.busy = True
        clock, paused_before = session.brain._owned_activity_clock(), session.brain._owned_activity_clock().paused
        clock.pause()
        try:
            evidence = dict(session.continuation["presentation"])
            if (type(emission_start) is not int or type(last_text_boundary) is not int
                    or not 2 <= 2 + evidence["outputTokens"] <= emission_start <= last_text_boundary <= int(generated.shape[1])
                    or session._presentation_hash.hexdigest() != evidence["sha256"]):
                raise ValueError("idle presentation has another actual published frontier")
            session.handoff.emit("idle-speech-start", {"jobId": session.continuation["jobId"],
                "traceId": session.continuation["source"]["traceId"], "promptFree": True, "presentation": evidence})
            if evidence["utf8Bytes"]:
                session._emit_prefix_from_source(evidence, None, generated=generated, emission_start=emission_start)
            self.require(decoder)
        except Exception as error:
            # The existing real pre-forward suspension captures all private
            # state. A display/RCC refusal must not drop sampled work.
            session._stream_error = type(error).__name__ + ": " + str(error)[:512]
        finally:
            self.busy = False
            if not paused_before and session._stream_error is None: clock.resume()

    def close(self):
        if self.busy: raise ValueError("idle presentation cannot retire a borrowed frontier during use")
        self.active = False
        self.session = self.decoder = None


class IdleSpeechSession:
    """One actual same-brain idle invocation; preemption suspends, never drops."""
    def __init__(self, brain, continuation, *, bias=None, cursor=None, source=None, handoff=None):
        validate_idle_speech_continuation(continuation, brain_id=brain.brain_id)
        if brain.__dict__.get(LIVE_SLOT) is not None: raise ValueError("another idle speech session is live")
        if handoff is not None:
            from .idle_steering import IdleSpeechRequest
            if type(handoff) is not IdleSpeechRequest or handoff.brain is not brain:
                raise ValueError("idle speech has another handoff owner")
            handoff._current(neural=True)
        if source is not None and (type(source) is not IdleSpeechRestoreSource or source.brain is not brain or not source.active):
            raise ValueError("idle speech restore needs its exact held source")
        self.brain, self.continuation, self.bias, self.cursor, self.source = brain, dict(continuation), bias, cursor, source
        self.handoff, self.steering, self.working_source = handoff, None, None
        self._stream_error = None
        self._presentation_hash, self._presentation_ready, self._stream_started = hashlib.sha256(), False, False
        if continuation["version"] == 1:
            self.continuation.update(version=2, presentation={"sequence": 0, "utf8Bytes": 0, "outputTokens": 0,
                "sha256": hashlib.sha256(b"").hexdigest()})
        else: self.continuation["presentation"] = dict(continuation["presentation"])
        self.record, self.result, self.completion = _manifest(brain), None, None
        self.phase, self.durable, self.applied, self.closed = "paused" if cursor is not None else "ready", cursor is not None and source is not None, False, False
        self.retirements, self.actions, self.trace = [], [], None
        self._prepared = self._recent_applied = self._message_applied = self._state_applied = self._event_applied = False
        self._completion_lease = self._message = None
        self._output_materialization_lease = None
        self._output_materialization_source = None
        self._output_materialization_policy = None
        self._output_materialization_allocated = False
        self._delivery_result = self._delivery_custodian = None
        self._pause_fate_publication = None
        self.learned_checksum = brain.parameter_checksum()
        _SESSIONS.add(self)
        brain.__dict__[LIVE_SLOT] = self
        if handoff is not None:
            try: handoff.bind_session(self)
            except BaseException:
                brain.__dict__.pop(LIVE_SLOT)
                _SESSIONS.discard(self)
                raise

    def advance(self, preempted=None):
        if self.closed or self.brain.__dict__.get(LIVE_SLOT) is not self:
            raise ValueError("idle speech session is not the current owner")
        if self.brain.config.hardware_tier != "ultra-workstation":
            from .standard_idle_checkpoint_fate import resolve_standard_idle_fate
            outcome = resolve_standard_idle_fate(self.brain)
            retained = self._pause_fate_publication
            committed_pause = outcome is not None and outcome["committed"] or retained is not None and retained._global_committed
            if committed_pause and self.phase == "paused":
                selected = _manifest(self.brain)
                if (selected is None or selected["jobId"] != self.continuation["jobId"]
                        or retained is not None and canonical(selected) != canonical(retained.record)):
                    raise ValueError("resolved idle publication selected another source job")
                self.record, self.durable = selected, True
            if self.brain.__dict__.get("_standard_idle_checkpoint_fate") is None:
                self._pause_fate_publication = None
        self.retry_cleanup()
        if self.phase == "finishing": return self._finish()
        if self.phase in ("failed", "completion-uncertain"):
            error = RuntimeError("idle speech retains an uncertain frontier; automatic generation/application replay is refused")
            error.retirement_owner = self
            raise error
        if self.durable and preempted is not None and preempted():
            return self._paused_result()
        brain, sampling = self.brain, self.continuation["sampling"]
        if brain.parameter_checksum() != self.learned_checksum:
            raise ValueError("paused idle speech learned source changed; its exact job is retained")
        previous = self.cursor
        prompt = (previous.generated[:, :2] if previous is not None else
            torch.tensor([self.continuation["boundaryTokenIds"]], dtype=torch.long, device=brain.device))
        self._prepare_working_source(prompt)
        self._prepare_presentation()
        if self.handoff is not None and not self._stream_started:
            self.handoff.emit("idle-speech-start", {"jobId": self.continuation["jobId"],
                "traceId": self.continuation["source"]["traceId"], "promptFree": True,
                "presentation": dict(self.continuation["presentation"])})
            self._stream_started = True
            self._emit_published_prefix()
        brain._owned_activity_clock().resume()
        self.phase, self.durable = "running", False
        try:
            self.result = brain.decoder.generate(prompt, memory_bias=previous.memory_bias if previous is not None else self.bias,
                max_new_tokens=None, temperature=sampling["temperature"], top_k=sampling["topK"], noise=sampling["noise"],
                seed=sampling["seed"], printable_only=True, resume_cursor=previous,
                suspension_check=lambda: bool(self._stream_error or preempted is not None and preempted())
                    and not (self.handoff is not None and self.handoff.requested()),
                steer_check=None if self.handoff is None else self.handoff.requested,
                token_callback=self._publish_tokens,
                **({"_idle_presentation_owner": self} if self.handoff is not None else {}),
                **({"_ultra_working_source": self.working_source} if self.working_source is not None else {}))
        except BaseException as error:
            from .generation_cursor import NativeGenerationSuspended
            if not isinstance(error, NativeGenerationSuspended):
                self.phase = "failed"
                error.retirement_owner = self
                raise
            self.cursor, self.phase = error.cursor, "paused"
            if previous is not None and previous is not self.cursor: previous.close()
            return self._persist_pause(error)
        self.phase = "finishing"
        if self.handoff is not None: self.steering = self.handoff.seal_session(self)
        if previous is not None: previous.close()
        return self._finish()

    def _prepare_working_source(self, prompt):
        if self.brain.config.hardware_tier != "ultra-workstation" or self.working_source is not None: return
        from .ultra_working_continuation import working_owner, source_token_id, resolve_working_source
        if "workingSource" in self.continuation:
            self.working_source = resolve_working_source(self.brain, self.continuation["workingSource"], prompt)
            return
        if self.cursor is not None:
            raise ValueError("saved native idle activity predates its exact working-source identity; source is retained")
        owner, namespace = working_owner(self.brain), "idle:" + self.continuation["jobId"]
        prefix = tuple((token, source_token_id(namespace, "structural-boundary", index, token))
            for index, token in enumerate(self.continuation["boundaryTokenIds"]))
        source = owner.source(prompt, prefix, namespace=namespace)
        with owner._lock: owner._requests.append(source)
        self.working_source = source
        self.continuation["workingSource"] = source.record()

    def _prepare_presentation(self):
        if self._presentation_ready: return
        presentation = self.continuation["presentation"]
        actual_bytes, digest = 0, hashlib.sha256()
        if self.cursor is not None:
            with self.brain.resource_policy.reserve_ram(262144, "idle exact published-prefix transfer"):
                end = 2 + presentation["outputTokens"]
                if not 2 <= end <= self.cursor.emission_start <= int(self.cursor.generated.shape[1]):
                    raise ValueError("idle published prefix has another frontier")
                for start in range(2, end, 4096):
                    tokens = self.cursor.generated[0, start:min(end, start + 4096)].detach().cpu().tolist()
                    raw = bytes(token - 3 for token in tokens if 3 <= token < 259)
                    actual_bytes += len(raw)
                    digest.update(raw)
        if actual_bytes != presentation["utf8Bytes"] or digest.hexdigest() != presentation["sha256"]:
            raise ValueError("idle saved published-prefix checksum differs from its actual source")
        self._presentation_hash = digest
        self._presentation_ready = True

    @contextmanager
    def presentation_scope(self, decoder):
        owner = IdlePresentationOwner(_PRESENTATION_KEY, self, decoder)
        try: yield owner
        finally: owner.close()

    def _publish_tokens(self, tokens, step, _entropy):
        if self.handoff is None: return  # No consumer means no claimed live publication.
        values = tokens.reshape(-1).tolist()
        data = bytes(token - 3 for token in values if 3 <= token < 259)
        if not data: return
        delta = data.decode("utf8", errors="strict")
        presentation = self.continuation["presentation"]
        offset = presentation["utf8Bytes"]
        self._presentation_hash.update(data)
        presentation.update(sequence=presentation["sequence"] + 1, utf8Bytes=offset + len(data), outputTokens=int(step) + 1,
            sha256=self._presentation_hash.hexdigest())
        if self.handoff is not None:
            try:
                self.handoff.emit("idle-speech-token", {"jobId": self.continuation["jobId"],
                    "traceId": self.continuation["source"]["traceId"], "sequence": presentation["sequence"],
                    "utf8Offset": offset, "delta": delta, "outputTokens": int(step) + 1})
            except Exception as error:
                # The next real pre-forward boundary captures the cursor.
                # Never throw out an already sampled/emitted token frontier
                # merely because its transport acknowledgement was lost.
                self._stream_error = type(error).__name__ + ": " + str(error)[:512]

    def _emit_published_prefix(self):
        """Reconstruct display bytes, never replay a token or neural step."""
        evidence = dict(self.continuation["presentation"])
        if not evidence["utf8Bytes"]: return
        if self.cursor is None or self.handoff is None:
            raise ValueError("idle published prefix lacks its exact retained cursor/request")
        source = self.source
        if source is not None and self.record is not None and canonical(source.record) != canonical(self.record):
            # A genuine resumed pass may have published a newer paused parent.
            # The old reader still owns decoded storage lifetimes, but cannot
            # authorize bytes against its superseded parent. Acquire a fresh
            # file-only selected-source guard, without decoding another cursor.
            current = IdleSpeechRestoreSource(self.brain, self.record)
            try: return self._emit_prefix_from_source(evidence, current)
            finally:
                try: current.close()
                except BaseException as error:
                    self.retirements.append(current)
                    error.retirement_owner = current
                    raise
        return self._emit_prefix_from_source(evidence, source)

    def _emit_prefix_from_source(self, evidence, source, *, generated=None, emission_start=None):
        if generated is None:
            if self.cursor is None: raise ValueError("idle prefix requires its exact held cursor")
            generated, emission_start = self.cursor.generated, self.cursor.emission_start
        if source is not None: source.require_reader(self.brain, source.directory, source.record["files"])
        with self.brain.resource_policy.reserve_ram(262144, "idle bounded published-prefix reconstruction"):
            if source is not None: source.require_reader(self.brain, source.directory, source.record["files"])
            if evidence != self.continuation["presentation"]:
                raise ValueError("idle prefix frontier changed during reconstruction admission")
            decoder, digest, offset = codecs.getincrementaldecoder("utf8")("strict"), hashlib.sha256(), 0
            end = 2 + evidence["outputTokens"]
            if not 2 <= end <= emission_start <= int(generated.shape[1]):
                raise ValueError("idle reconstruction exceeds its actual published frontier")
            # At most three UTF8 bytes can be held by the incremental decoder
            # across transfers; reserve that room inside the 4096-byte delta.
            for start in range(2, end, 4093):
                if source is not None: source.require_reader(self.brain, source.directory, source.record["files"])
                tokens = generated[0, start:min(end, start + 4093)].detach().cpu().tolist()
                raw = bytes(token - 3 for token in tokens if 3 <= token < 259)
                digest.update(raw)
                delta = decoder.decode(raw)
                if delta:
                    self.handoff.emit("idle-speech-prefix", {"jobId": self.continuation["jobId"],
                        "traceId": self.continuation["source"]["traceId"], "sequence": evidence["sequence"],
                        "utf8Offset": offset, "delta": delta, "publishedUtf8Bytes": evidence["utf8Bytes"],
                        "prefixSha256": evidence["sha256"], "complete": False})
                    offset += len(delta.encode("utf8"))
            if (decoder.decode(b"", final=True) or offset != evidence["utf8Bytes"]
                    or digest.hexdigest() != evidence["sha256"] or evidence != self.continuation["presentation"]):
                raise ValueError("idle reconstruction differs from its exact published prefix")
            if source is not None: source.require_reader(self.brain, source.directory, source.record["files"])
            self.handoff.emit("idle-speech-prefix", {"jobId": self.continuation["jobId"],
                "traceId": self.continuation["source"]["traceId"], "sequence": evidence["sequence"],
                "utf8Offset": offset, "delta": "", "publishedUtf8Bytes": evidence["utf8Bytes"],
                "prefixSha256": evidence["sha256"], "complete": True})

    def _persist_pause(self, cause):
        try:
            self._presentation_ready = False
            self._prepare_presentation()
            self.record = save_idle_speech(self.brain, self.cursor, self.continuation)
            self.durable = True
        except BaseException as error:
            from .offload import NeuralStateResourcePause
            owner = getattr(error, "retirement_owner", None)
            if owner is not None and owner is not self and all(owner is not item for item in self.retirements):
                self.retirements.append(owner)
            if self.brain.config.hardware_tier != "ultra-workstation":
                from .standard_idle_checkpoint_fate import StandardIdleCheckpointFate
                fate = self.brain.__dict__.get("_standard_idle_checkpoint_fate")
                if type(fate) is StandardIdleCheckpointFate:
                    publication = fate.owner
                    if (type(publication) is StandardIdleSpeechPublication and publication.brain is self.brain
                            and publication._cursor_identity == id(self.cursor)
                            and publication.job_id == self.continuation["jobId"]): self._pause_fate_publication = publication
            current = _manifest(self.brain)
            if getattr(error, "committed", False) and current is not None and current["jobId"] == self.continuation["jobId"]:
                self.record, self.durable = current, True
            if not isinstance(error, NeuralStateResourcePause):
                error.retirement_owner = getattr(error, "retirement_owner", self)
                raise
            self.brain.resource_pause = dict(error.status)
            return self._paused_result()
        return self._paused_result()

    def _paused_result(self):
        return {"brainId": self.brain.brain_id, "ran": False, "reason": "idle-speech-paused", "actions": [],
            "idleSpeech": {"jobId": self.continuation["jobId"], "durable": self.durable,
                "promptFree": True, "cognitionRepeated": False, "discarded": False}}

    def _admit_completion_output(self):
        generated = self.result[0]
        signature = (id(generated), tuple(generated.shape), str(generated.dtype), str(generated.device),
            int(generated._version))
        if (len(signature[1]) != 2 or signature[1][0] != 1 or signature[1][1] < 2):
            raise ValueError("idle completion has another actual token geometry")
        if self._output_materialization_source is None:
            self._output_materialization_source = signature
            self._output_materialization_policy = self.brain.resource_policy
        if (self._output_materialization_source != signature
                or self.brain.resource_policy is not self._output_materialization_policy):
            raise ValueError("idle output materialization changed its actual token/policy owner")
        if self._output_materialization_lease is None:
            # The full message, tokenizer byte-list, immutable delivery body
            # and completion staging are sized from the actual retained output,
            # not from the text-context window or a response-token ceiling.
            amount = 262144 + (int(generated.shape[1]) - 2) * 96
            self._output_materialization_lease = self._output_materialization_policy.reserve_ram(amount,
                "idle full-output materialization and committed delivery body")
            self._output_materialization_bytes = amount
            if (self.brain.resource_policy is not self._output_materialization_policy
                    or self._output_materialization_source != (id(generated), tuple(generated.shape),
                        str(generated.dtype), str(generated.device), int(generated._version))):
                raise ValueError("idle output changed during its actual memory admission")
        return generated

    def _completion_token_ids(self, generated):
        # Preserve the tokenizer's Iterable contract and exact UTF8 behavior,
        # without first materializing one unbounded CPU tensor/Python int list.
        for start in range(2, int(generated.shape[1]), 4096):
            if self.brain.resource_policy is not self._output_materialization_policy:
                raise ValueError("idle output lost its admitted materialization policy")
            yield from generated[0, start:min(start + 4096, int(generated.shape[1]))].detach().cpu().tolist()

    def _acknowledge_output_materialization(self):
        if self._output_materialization_allocated: return
        if self._output_materialization_lease is None or self._delivery_result is None:
            raise ValueError("idle output has no actual admitted completed result")
        self._output_materialization_lease.mark_allocated(self._output_materialization_bytes)
        # Allocated RAM escrow is retired only by a later verified family RSS
        # sample. Session.close must not release still-live message/result bytes.
        self._output_materialization_allocated = True

    def _finish(self):
        try: return self._finish_output()
        except BaseException as error:
            self.brain._owned_activity_clock().pause()
            error.retirement_owner = getattr(error, "retirement_owner", self)
            if self._delivery_custodian is not None:
                from .idle_output_custody import IdleOutputDeliveryPending
                if not isinstance(error, IdleOutputDeliveryPending):
                    raise self._delivery_custodian.pending(error) from error
            raise

    def _finish_output(self):
        brain, continuation = self.brain, self.continuation
        if not self.applied:
            completed = continuation["completion"]
            if int(brain.counters["idle_cognition_cycles"]) != completed["previous"]["idleCycles"]:
                raise ValueError("idle completion would repeat its already-completed cognition boundary")
            if brain.parameter_checksum() != self.learned_checksum:
                raise ValueError("idle speech source changed before completion")
            if brain.decoder.last_generation_stop_reason not in ("learned-boundary", "native-action-stop", "steered"):
                raise ValueError("idle speech cannot silently discard an interrupted private frontier")
            if brain.decoder.last_generation_stop_reason == "steered" and self.steering is None:
                raise ValueError("idle steering requires its exact actual successor direction")
            if not self._prepared:
                generated = self._admit_completion_output()
                # The live presentation already published these exact UTF8
                # bytes. Natural completion must not trim or rewrite them.
                message = brain.tokenizer.decode(self._completion_token_ids(generated))
                trace = dict(completed["trace"])
                trace["idleSpeech"] = {"jobId": continuation["jobId"], "promptFree": True, "cognitionRepeated": False,
                    "generatedTokens": int(generated.shape[1]) - 2, "stopReason": brain.decoder.last_generation_stop_reason}
                actions = [] if not message else [{"kind": "talk", "arguments": {"message": message,
                    "assemblyIds": completed["activeAssemblyIds"], "organic": True, "promptTokenCount": 0,
                    "idleJobId": continuation["jobId"]}, "confidence": completed["confidence"]}]
                trace["proposedActionKinds"] = [action["kind"] for action in actions]
                self._message, self.trace, self.actions = message, trace, actions
                completion = IdleSpeechCompletion(self)
                if any(row["jobId"] == continuation["jobId"] for row in brain.__dict__.get("_completed_idle_speech", [])):
                    raise ValueError("idle speech job already has a completion receipt")
                self._message, self.trace, self.actions, self.completion = message, trace, actions, completion
                self._prepared = True
            if self._message and not self._recent_applied:
                self._append_recent_once(completed)
            if self._message and not self._message_applied:
                row = {"id": continuation["jobId"], "role": "brain", "content": self._message,
                    "created_at": self.trace["createdAt"], "organic": True, "attention_epoch": brain._attention_epoch(),
                    "idle_job_id": continuation["jobId"], "trace_id": self.trace["id"]}
                existing = [value for value in brain.messages if value.get("idle_job_id") == continuation["jobId"]]
                if existing and existing != [row]: raise ValueError("idle job has a different delivered speech row")
                if not existing: brain.messages.append(row)
                self._message_applied = True
            if not self._event_applied:
                _append_idle_event_once(brain, self.trace, continuation["jobId"])
                self._event_applied = True
            if not self._state_applied:
                receipts = [*brain.__dict__.get("_completed_idle_speech", []), self.completion.receipt]
                # No callback or source operation follows these scalar/reference
                # assignments before the local once-only boundary is recorded.
                if self._message: brain.last_idle_visible_action_at = completed["clockValue"]
                brain.last_idle_cycle_at = brain.last_activity_decay = completed["clockValue"]
                brain.counters["idle_cognition_cycles"] = completed["previous"]["idleCycles"] + 1
                brain.counters["plasticity_events"] = completed["plasticityEvents"]
                brain.__dict__["_completed_idle_speech"] = receipts
                self._state_applied = True
            self.applied = True
        if brain.__dict__.get(COMPLETION_SLOT) not in (None, self.completion):
            raise ValueError("another idle completion is active")
        brain.__dict__[COMPLETION_SLOT] = self.completion
        if brain.config.hardware_tier == "ultra-workstation":
            from .ultra_complete_state import owned_complete_state
            self.completion._root_commit_owner = owned_complete_state(brain)
        try:
            if not self.completion._global_committed:
                if brain.parameter_checksum() != self.learned_checksum:
                    raise ValueError("idle speech learned source changed before its final parent publication")
                brain.save()
            if not self.completion._global_committed:
                raise RuntimeError("idle completion has no actual parent commit acknowledgement")
        except BaseException as error:
            error.retirement_owner = getattr(error, "retirement_owner", self)
            if brain.config.hardware_tier != "ultra-workstation":
                from .standard_idle_checkpoint_fate import standard_idle_fate_requires_retention
                if standard_idle_fate_requires_retention(brain): error.committed = None
                else: error.committed = self.completion._global_committed
            else: error.committed = self.completion._global_committed
            raise
        finally:
            if brain.__dict__.get(COMPLETION_SLOT) is self.completion: brain.__dict__.pop(COMPLETION_SLOT)
        try:
            if self._delivery_result is None:
                result = {"brainId": brain.brain_id, "ran": True, "trace": self.trace, "actions": self.actions,
                    "metrics": brain.metrics(), "runtimeCard": brain.runtime_card()}
                if self.completion.receipt["version"] == 2:
                    result["idleHandoff"] = speech_handoff_receipt(brain, self.completion)
                self._delivery_result = result
            result = self._delivery_result
            if self.handoff is not None and self.handoff.method == "idle_cycle" and self._delivery_custodian is None:
                from .idle_output_custody import issue_idle_output
                self._delivery_custodian = issue_idle_output(self, result)
            self._acknowledge_output_materialization()
            self.close(committed=True)
            return result
        except BaseException as error:
            error.retirement_owner = getattr(error, "retirement_owner", self)
            error.committed = True
            raise

    def _append_recent_once(self, completed):
        brain = self.brain
        if brain.config.hardware_tier == "ultra-workstation":
            try:
                brain._append_recent_dialogue("", self._message, afterimage_id=completed["afterimageId"])
            except BaseException as error:
                # The genuine accepted-working owner publishes atomically and
                # explicitly distinguishes a failed retirement after commit.
                if getattr(error, "committed", False):
                    self._recent_applied = True
                    owner = getattr(error, "retirement_owner", None)
                    if owner is not None: self.retirements.append(owner)
                error.retirement_owner = getattr(error, "retirement_owner", self)
                raise
            self._recent_applied = True
            return
        size = 131072 + 512 * (len(brain.recent_token_context) + len(brain.counters))
        self._completion_lease = brain.resource_policy.reserve_ram(size, "idle completion bounded recent-context rollback")
        try:
            snapshot, counters = brain._recent_dialogue_snapshot(), dict(brain.counters)
            try:
                brain._append_recent_dialogue("", self._message, afterimage_id=completed["afterimageId"])
            except BaseException as error:
                try:
                    brain._restore_recent_dialogue_snapshot(snapshot)
                    brain.counters.clear(); brain.counters.update(counters)
                except BaseException as rollback_error:
                    self.phase = "completion-uncertain"
                    error.rollback_error = rollback_error
                error.retirement_owner = self
                raise
            self._recent_applied = True
        finally:
            lease = self._completion_lease
            try: lease.release()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self._completion_lease = None

    def retry_cleanup(self):
        if self._completion_lease is not None:
            self._completion_lease.release(); self._completion_lease = None
        while self.retirements:
            owner = self.retirements[0]
            cleanup = getattr(owner, "retry_cleanup", None) or getattr(owner, "close_sources", None) or getattr(owner, "close", None)
            if not callable(cleanup):
                error = RuntimeError("idle source retains an exact retirement owner without a cleanup acknowledgement")
                error.retirement_owner = owner
                raise error
            cleanup(); self.retirements.pop(0)

    def close(self, *, committed=False):
        if self.closed: return
        if not committed and not self.durable:
            raise ValueError("live idle speech must persist its exact frontier before unloading")
        self.retry_cleanup()
        if self.cursor is not None:
            self.cursor.close(); self.cursor = None
        if self.source is not None:
            self.source.close(); self.source = None
        if self.working_source is not None:
            owner = self.working_source.owner
            self.working_source.close()
            with owner._lock:
                owner._requests = [value for value in owner._requests if value is not self.working_source]
            self.working_source = None
        self.result = self.bias = None
        if self.completion is not None: self.completion.active = False
        if self.brain.__dict__.get(LIVE_SLOT) is self: self.brain.__dict__.pop(LIVE_SLOT)
        self.closed = True


def begin_idle_speech(brain, continuation, bias, *, preempted=None, handoff=None):
    return IdleSpeechSession(brain, continuation, bias=bias, handoff=handoff).advance(preempted)


def resume_idle_speech(brain, *, preempted=None, handoff=None):
    session = brain.__dict__.get(LIVE_SLOT)
    if session is not None:
        if type(session) is not IdleSpeechSession or session.brain is not brain:
            raise ValueError("idle speech has another live session owner")
        if handoff is not None:
            if session.handoff is not handoff:
                session._stream_started, session._stream_error = False, None
            session.handoff = handoff
            handoff.bind_session(session)
        return session.advance(preempted)
    record = _manifest(brain)
    if record is None: return None
    if preempted is not None and preempted():
        return {"brainId": brain.brain_id, "ran": False, "reason": "idle-speech-paused", "actions": []}
    source = IdleSpeechRestoreSource(brain, record)
    try:
        cursor, continuation = source.decode()
        session = IdleSpeechSession(brain, continuation, cursor=cursor, source=source, handoff=handoff)
    except BaseException:
        source.close()
        raise
    return session.advance(preempted)


def close_idle_speech(brain):
    if brain.__dict__.get("_idle_saved_presentation_retirements"):
        from .idle_saved_presentation import retry_saved_presentation_cleanup
        retry_saved_presentation_cleanup(brain)
    session = brain.__dict__.get(LIVE_SLOT)
    if session is not None:
        if type(session) is not IdleSpeechSession or session.brain is not brain:
            raise ValueError("idle speech close has another session owner")
        session.close()


def speech_handoff_receipt(brain, completion):
    """Format only an actual acknowledged completion, never imported JSON."""
    if (type(completion) is not IdleSpeechCompletion or completion.brain is not brain
            or not completion._global_committed or completion.receipt["version"] != 2):
        raise ValueError("idle handoff has no actual committed speech completion")
    completion.validate()
    row = validate_completed_idle_speech([completion.receipt], brain_id=brain.brain_id)[0]
    from .idle_steering import parent_metadata_sha256
    evidence, control = row["handoff"], row["handoff"]["control"]
    with brain.resource_policy.reserve_ram(131072, "idle committed handoff parent receipt"):
        digest = parent_metadata_sha256(brain)
    return {"format": "omni-idle-speech-handoff", "version": 1, "brainId": brain.brain_id,
        "controlId": control["controlId"], "successorTurnId": control["successorTurnId"], "inputSha256": control["inputSha256"],
        "jobId": row["jobId"], "traceId": row["traceId"], "status": "steered", "committed": True,
        "promptFree": True, "cognitionRepeated": False, "prefixMessageId": row["jobId"] if evidence["publishedUtf8Bytes"] else None,
        "generatedTokens": row["generatedTokens"], "publishedUtf8Bytes": evidence["publishedUtf8Bytes"],
        "prefixSha256": evidence["prefixSha256"], "parentMetadataSha256": digest}


@contextmanager
def pending_idle_speech(brain, cursor, continuation):
    native = brain.config.hardware_tier == "ultra-workstation"
    slot = ULTRA_SLOT if native else STANDARD_SLOT
    if brain.__dict__.get(slot) is not None: raise ValueError("another idle speech publication is active")
    clock, publication = brain._owned_activity_clock(), None
    paused_before = clock.paused
    clock.pause()
    try:
        publication = (UltraIdleSpeechPublication if native else StandardIdleSpeechPublication)(brain, cursor, continuation)
        brain.__dict__[slot] = publication
        if native:
            from .ultra_complete_state import owned_complete_state
            publication._root_commit_owner = owned_complete_state(brain)
        yield publication
    finally:
        if brain.__dict__.get(slot) is publication: brain.__dict__.pop(slot, None)
        if publication is not None:
            publication.active = False
            try: publication.close_sources()
            except BaseException as error:
                from .standard_idle_checkpoint_fate import standard_idle_fate_requires_retention
                error.committed = (None if not native and standard_idle_fate_requires_retention(brain, publication)
                    else publication._global_committed)
                if getattr(error, "retirement_owner", None) is None: error.retirement_owner = publication
                raise
        retained = False
        if not native:
            from .standard_idle_checkpoint_fate import standard_idle_fate_requires_retention
            retained = standard_idle_fate_requires_retention(brain, publication)
        if not retained and (publication is None or not publication._global_committed) and not paused_before: clock.resume()


def save_idle_speech(brain, cursor, continuation):
    with pending_idle_speech(brain, cursor, continuation) as publication:
        brain.save()
        if not publication._global_committed:
            raise RuntimeError("idle speech has no actual authoritative parent commit acknowledgement")
        return publication.record


__all__ = ["UltraIdleSpeechPublication", "StandardIdleSpeechPublication", "IdleSpeechCompletion",
    "validate_idle_speech_record", "validate_idle_speech_continuation", "guard_complete_idle_speech",
    "idle_speech_directory", "idle_speech_files", "idle_speech_metadata", "adopt_idle_speech_metadata",
    "validate_completed_idle_speech", "pending_idle_speech", "save_idle_speech", "IdleSpeechRestoreSource",
    "make_idle_speech_continuation", "begin_idle_speech", "resume_idle_speech", "close_idle_speech",
    "acknowledge_idle_completion", "idle_cognition_trace", "idle_speech_snapshot_entries",
    "require_idle_mutation_allowed", "IdleSpeechConflictError"]
