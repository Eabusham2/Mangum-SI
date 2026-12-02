"""Real generated-artifact perception under its original source/session.

The small wire pointer is only DATA. A privately issued, committed file holder
and its actual original execution/action/turn are required before any decoder
or same-brain sensory encoder can read pixels, samples or temporal windows.
No web attachment/selection, human message or sampled imagination is invented.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack, nullcontext
from contextvars import ContextVar
import copy
import hashlib
import math
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import weakref


_KEY, _ISSUED = object(), weakref.WeakSet()
_LEARNING, _LEARNERS = ContextVar("omni_actual_inherited_artifact_learning", default=None), weakref.WeakSet()
_MEDIA_RECORDS = weakref.WeakSet()
_MEDIA_BINDINGS, _MEDIA_IMAGES, _MEDIA_PENDING, _MEDIA_CALLBACKS, _MEDIA_FRONTIERS = (weakref.WeakKeyDictionary() for _ in range(5))
_MEDIA_BUDGETS, _MEDIA_HASHES = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_MEDIA_DECODERS, _MEDIA_BUSY, _MEDIA_SCOPES = (weakref.WeakKeyDictionary() for _ in range(3))
_MEDIA_SCOPE_SOURCES = weakref.WeakKeyDictionary()
_MEDIA_SCOPE_ERRORS = weakref.WeakKeyDictionary()


def validate_inherited_media_cursor(value):
    """Closed ingestion DATA only, never a Source or a teaching capability."""
    from .ultra_inherited_imagination_files import digest
    fields = {"format", "version", "recordOrdinal", "evidenceId", "evidenceSha256", "executionId",
        "participantSha256", "sourceBrainId", "sourceActionId", "rootActionId", "contentSha256",
        "decoderConfigSha256", "streams", "observedMedia", "result"}
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-inherited-artifact-media-window"
            or type(value["version"]) is not int or value["version"] != 1 or type(value["recordOrdinal"]) is not int
            or value["recordOrdinal"] != 1):
        raise ValueError("original artifact media cursor has another closed DATA shape")
    for name in ("evidenceId", "evidenceSha256", "participantSha256", "contentSha256", "decoderConfigSha256"):
        if type(value[name]) is not str or len(value[name]) != 64 or any(c not in "0123456789abcdef" for c in value[name]):
            raise ValueError("original artifact media cursor lost its exact source hash")
    for name in ("executionId", "sourceBrainId", "sourceActionId", "rootActionId"):
        if type(value[name]) is not str or not value[name] or "\0" in value[name]:
            raise ValueError("original artifact media cursor has no original action/participant identity")
    streams = value["streams"]
    if type(streams) is not dict or not streams or set(streams) - {"primary", "embedded-audio"} or "primary" not in streams:
        raise ValueError("original artifact media cursor has another actual decoder stage")
    stream_fields = {"kind", "contentSha256", "unit", "windowSize", "stepsPerWindow", "targetShape",
        "decodedPrefixSha256", "windows", "processedUnits", "tailUnits", "lossSum", "lossCount", "initialLoss",
        "finalLoss", "sensorySum", "sensoryAssemblyIds", "visionContrastive", "primaryResult"}
    for key, stream in streams.items():
        if (type(stream) is not dict or set(stream) != stream_fields or stream["kind"] not in ("image", "audio", "video")
                or key == "embedded-audio" and stream["kind"] != "audio"
                or stream["contentSha256"] != value["contentSha256"] + (":embedded-audio" if key == "embedded-audio" else "")
                or stream["unit"] != {"image": "images", "audio": "samples", "video": "frames"}[stream["kind"]]):
            raise ValueError("original artifact media cursor changed its actual stream identity")
        for name in ("windowSize", "stepsPerWindow", "windows", "processedUnits", "tailUnits", "lossCount"):
            if type(stream[name]) is not int or not 0 <= stream[name] < 1 << 63:
                raise ValueError("original artifact media cursor has an invalid stream count")
        if (stream["windowSize"] < 1 or stream["stepsPerWindow"] < 1 or stream["windows"] < 1
                or stream["lossCount"] != stream["windows"] * stream["stepsPerWindow"]
                or not (stream["windows"] - 1) * stream["windowSize"] < stream["processedUnits"] <= stream["windows"] * stream["windowSize"]
                or stream["tailUnits"] != (stream["processedUnits"] % stream["windowSize"])
                or type(stream["targetShape"]) is not list or not stream["targetShape"]
                or any(type(n) is not int or n < 1 for n in stream["targetShape"])
                or type(stream["decodedPrefixSha256"]) is not str or len(stream["decodedPrefixSha256"]) != 64
                or any(c not in "0123456789abcdef" for c in stream["decodedPrefixSha256"])):
            raise ValueError("original artifact media cursor does not close its completed window prefix")
        for name in ("lossSum", "initialLoss", "finalLoss"):
            if type(stream[name]) not in (int, float) or not math.isfinite(stream[name]):
                raise ValueError("original artifact media cursor has a nonfinite learned aggregate")
        if (type(stream["sensorySum"]) is not list or not stream["sensorySum"]
                or any(type(n) not in (int, float) or not math.isfinite(n) for n in stream["sensorySum"])
                or type(stream["sensoryAssemblyIds"]) is not list or len(stream["sensoryAssemblyIds"]) != stream["windows"]
                or any(type(n) is not str or not n or "\0" in n for n in stream["sensoryAssemblyIds"])):
            raise ValueError("original artifact media cursor omitted actual completed sensory activity")
        result = stream["primaryResult"]
        if result is not None and (type(result) is not dict or result.get("trained") is not True
                or result.get("windows") != stream["windows"] or result.get("primarySteps") != stream["lossCount"]
                or type(result.get("coverage")) is not dict or result["coverage"].get("complete") is not True):
            raise ValueError("original artifact media stage has no complete actual primary result")
        if stream["visionContrastive"] is not None and (stream["kind"] != "image" or type(stream["visionContrastive"]) is not dict):
            raise ValueError("original media cursor moved an image-only contrastive receipt")
    if "embedded-audio" in streams and (streams["primary"]["kind"] != "video" or streams["primary"]["primaryResult"] is None):
        raise ValueError("embedded audio cursor precedes its completed original video stage")
    observed = value["observedMedia"]
    if observed is not None and (type(observed) is not dict or set(observed) != {"windows", "sum"}
            or type(observed["windows"]) is not int or observed["windows"] != streams["primary"]["windows"]
            or type(observed["sum"]) is not list or not observed["sum"]
            or any(type(n) not in (int, float) or not math.isfinite(n) for n in observed["sum"])):
        raise ValueError("original artifact media cursor lost its actual observation aggregate")
    result = value["result"]
    if result is not None and (type(result) is not dict or result.get("trained") is not True
            or type(result.get("coverage")) is not dict or result["coverage"].get("complete") is not True or streams["primary"]["primaryResult"] is None):
        raise ValueError("original artifact media cursor invents an unfinished learned result")
    # Finite JSON is checked without granting the parsed object live authority.
    digest(value)
    return value


def inherited_media_cursor_sha256(value):
    from .ultra_inherited_imagination_files import digest
    return digest(validate_inherited_media_cursor(value))


def _inherited_media_config_sha256(config):
    from .config import OmniConfig
    from .runtime_load_config import REVIEWED_CONFIG_FIELDS
    from .ultra_inherited_imagination_files import digest
    if type(config) is not OmniConfig: raise ValueError("original media has no actual constructor config")
    # The existing LIVE participant receipt binds its actual staged Source,
    # host/tree and config object. Do not deepcopy its possibly large native
    # descriptor just to stamp the scalar decoder/learning recipe. Reviewed
    # RCC overrides and the display name are not a new decoder recipe.
    skipped = REVIEWED_CONFIG_FIELDS | {"name", "native_architecture"}
    values = {name: getattr(config, name) for name in OmniConfig.__dataclass_fields__ if name not in skipped}
    if any(type(value) not in (str, int, float, bool, type(None)) for value in values.values()):
        raise ValueError("original media decoder recipe gained an unreviewed nonscalar field")
    return digest(values)


class _InheritedMediaRecord:
    """Same action/source continuation; each prefix needs a real Root ACK."""
    def __init__(self, owner, checkpoint, callback):
        self.owner, self.callback, self.scope = owner, callback, None
        self.cursor, self.pending, self.frontier = None, None, None
        self.original_resume = None
        self.child_steps = int(owner.child.counters.get("training_steps", 0))
        _MEDIA_RECORDS.add(self)
        source = owner.selection.original_source(owner.root)
        _MEDIA_BINDINGS[self] = (weakref.ref(owner), weakref.ref(owner.root), weakref.ref(owner.child), owner.binding,
            weakref.ref(source), weakref.ref(source.host), weakref.ref(owner.child.config))
        _MEDIA_IMAGES[self] = _MEDIA_PENDING[self] = _MEDIA_FRONTIERS[self] = None
        _MEDIA_CALLBACKS[self] = callback
        _MEDIA_BUDGETS[self], _MEDIA_HASHES[self] = (0, None, 0), None
        _MEDIA_DECODERS[self], _MEDIA_BUSY[self], _MEDIA_SCOPES[self] = ({}, {}), None, None
        _MEDIA_SCOPE_SOURCES[self] = None
        _MEDIA_SCOPE_ERRORS[self] = None
        owner.media_record = self  # Actual continuation custody BEFORE any admission.
        if checkpoint is not None and "activeMediaWindow" in checkpoint:
            value = validate_inherited_media_cursor(checkpoint["activeMediaWindow"])
            self.require_cursor(value)
            if inherited_media_cursor_sha256(value) != checkpoint["activeMediaWindowSha256"]:
                raise ValueError("original media cursor changed its committed journal checksum")
            self.original_resume = inherited_media_cursor_sha256(value)
            self._admit_cursor(value)
            self.cursor = copy.deepcopy(value)
            _MEDIA_IMAGES[self] = self.cursor, self.original_resume

    def require(self):
        binding = _MEDIA_BINDINGS.get(self)
        if (self not in _MEDIA_RECORDS or binding is None or self.owner is not binding[0]()
                or self.owner.root is not binding[1]() or self.owner.child is not binding[2]() or self.owner.binding != binding[3]
                or self.owner.media_record is not self or self.callback is not _MEDIA_CALLBACKS.get(self)
                or self.scope is not _MEDIA_SCOPES.get(self)
                or _LEARNING.get() is not self.owner):
            raise ValueError("media continuation is not the original live action/source")
        self.owner.require(self.owner.root)
        source = self.owner.selection.original_source(self.owner.root)
        if (source is not binding[4]() or source.host is not binding[5]()
                or self.owner.child.config is not binding[6]()):
            raise ValueError("media decoder stamp lost its actual retained Source/host/config receipt")
        for actual, original in ((self.cursor, _MEDIA_IMAGES[self]), (self.pending, _MEDIA_PENDING[self])):
            if ((actual is None) != (original is None) or original is not None
                    and (actual is not original[0] or inherited_media_cursor_sha256(actual) != original[1])):
                raise ValueError("original media cursor changed outside its genuine Root publication")
        if self.frontier is not _MEDIA_FRONTIERS[self]:
            raise ValueError("original media cursor replaced its actual Root disposition")
        return self

    def base(self):
        owner = self.owner
        return {"format": "omni-inherited-artifact-media-window", "version": 1, "recordOrdinal": 1,
            "evidenceId": owner.binding[0], "evidenceSha256": owner.binding[1], "executionId": owner.binding[2],
            "participantSha256": owner.selection.data_sha, "sourceBrainId": owner.child.brain_id,
            "sourceActionId": owner.selection.data["sourceActionId"], "rootActionId": owner.selection.data["rootActionId"],
            "contentSha256": owner.publication.record["sha256"], "decoderConfigSha256": _inherited_media_config_sha256(owner.child.config),
            "streams": {}, "observedMedia": None, "result": None}

    def require_cursor(self, value):
        self.require()
        expected = self.base()
        if any(value.get(name) != item for name, item in expected.items() if name not in ("streams", "observedMedia", "result")):
            raise ValueError("media cursor belongs to another original action/decoder/source")
        for stream in value["streams"].values():
            if len(stream["sensorySum"]) != self.owner.child.config.vsa_dim:
                raise ValueError("media cursor changed its original sensory activity dimensions")
            config = self.owner.child.config
            expected_shape = {"image": [1, 3, config.image_size, config.image_size],
                "audio": [1, 1, config.audio_samples], "video": [1, 3, config.video_frames, config.image_size, config.image_size]}[stream["kind"]]
            expected_window = {"image": 1, "audio": config.audio_samples, "video": config.video_frames}[stream["kind"]]
            if stream["targetShape"] != expected_shape or stream["windowSize"] != expected_window:
                raise ValueError("media cursor changed its actual source decoder/window configuration")
        if value["observedMedia"] is not None and len(value["observedMedia"]["sum"]) != self.owner.child.config.idea_dim:
            raise ValueError("media cursor changed its original native observation dimensions")

    def _admit_cursor(self, value, *, extra=0):
        from .root_metadata_publication import _bound
        # One retained high-water envelope, not a full new lease per window.
        # Current/proposed/journal/proof/COW copies and the outer video stage
        # can coexist across real callback RETURN boundaries. Never retire a
        # former image's quota while such genuine Python frames retain it.
        needed = _bound(value) * 8 + int(extra) + 65536
        capacity, pending, sequence = _MEDIA_BUDGETS[self]
        if pending is not None:
            key, size = pending
            with self.owner.ensure_snapshot().protocol_admission(): self.owner.reserve_metadata(key, size)
            capacity += size
            _MEDIA_BUDGETS[self] = capacity, None, sequence
        if needed <= capacity: return
        key, size = "media-cursor-" + str(sequence), needed - capacity
        _MEDIA_BUDGETS[self] = capacity, (key, size), sequence + 1  # BEFORE the exact original grant callback.
        with self.owner.ensure_snapshot().protocol_admission(): self.owner.reserve_metadata(key, size)
        _MEDIA_BUDGETS[self] = capacity + size, None, sequence + 1

    @contextmanager
    def mutation(self):
        self.require()
        if self.scope is not None or _MEDIA_BUSY[self] is not None:
            raise RuntimeError("original media mutation cannot overlap its writer or callback")
        _MEDIA_BUSY[self] = "media-setup"
        error_info = None
        try:
            self._admit_cursor({}, extra=3 * 65536)  # Bounded CPU hash scratch BEFORE any decoded target exists.
            self._resume_mutation()
            _MEDIA_BUSY[self] = None
            yield self
        except BaseException:
            import sys
            error_info = sys.exc_info()
            raise
        finally: self._suspend_mutation(error_info)

    def _resume_mutation(self):
        self.require()
        if self.scope is not None: raise RuntimeError("original media continuation already owns its mutation")
        self.owner.phase = "learning"
        source = self.owner.ensure_snapshot()
        self.scope = source.mutation(_media_writer=self)
        _MEDIA_SCOPES[self] = self.scope
        _MEDIA_SCOPE_SOURCES[self] = source
        _MEDIA_SCOPE_ERRORS[self] = None
        self.scope.__enter__()
        source.participant(self.owner.child).require(self.owner.child)

    def _suspend_mutation(self, error_info=None):
        scope = _MEDIA_SCOPES[self]
        if self.scope is not scope: raise ValueError("media writer mirror changed its actual retained context")
        if scope is not None:
            from .ultra_connected_transaction import media_mutation_exit_receipt
            source = _MEDIA_SCOPE_SOURCES[self]
            if _MEDIA_SCOPE_ERRORS[self] is None:
                _MEDIA_SCOPE_ERRORS[self] = error_info or (None, None, None)
            receipt = media_mutation_exit_receipt(source, self, scope)
            if receipt is None:
                if scope.gen.gi_frame is None:
                    raise RuntimeError("exhausted original media writer has no actual ExitStack RETURN acknowledgement")
                scope.__exit__(*_MEDIA_SCOPE_ERRORS[self])
                receipt = media_mutation_exit_receipt(source, self, scope)
                if receipt is None: raise RuntimeError("original media writer exit did not acknowledge its actual stack")
            self.scope = None  # Only after the original writer exits.
            _MEDIA_SCOPES[self] = None
            _MEDIA_SCOPE_SOURCES[self] = None
            _MEDIA_SCOPE_ERRORS[self] = None

    def retry_writer_cleanup(self):
        self._suspend_mutation()  # SAME privately retained context; no new Source/generator.

    def sync_counters(self):
        self.require()
        steps = int(self.owner.child.counters.get("training_steps", 0))
        if steps < self.child_steps: raise ValueError("original media child counter moved behind its live mutation")
        self.owner.root.counters["training_steps"] = int(self.owner.root.counters.get("training_steps", 0)) + steps - self.child_steps
        self.child_steps = steps

    def stream(self, brain, kind, content_sha, steps, *, embedded=False):
        self.require()
        if _MEDIA_BUSY[self] is not None: raise RuntimeError("media callback cannot enter another decoder/learner")
        key = "embedded-audio" if embedded else "primary"
        if brain is not self.owner.child or content_sha != self.base()["contentSha256"] + (":embedded-audio" if embedded else ""):
            raise ValueError("media continuation changed its actual original child/stream")
        value = None if self.cursor is None else self.cursor["streams"].get(key)
        if value is not None and (value["kind"] != kind or value["stepsPerWindow"] != max(1, int(steps))):
            raise ValueError("media continuation changed its original decoder window/step schedule")
        _MEDIA_DECODERS[self][0][key] = (0, 0, hashlib.sha256(b"omni-original-media-windows-v1").hexdigest())
        return key, value

    def decoded_window(self, key, target, actual_units):
        """Re-decode for byte verification only; never teach a committed prefix."""
        import torch
        self.require()
        if type(target) is not torch.Tensor or target.dtype != torch.float32 or type(actual_units) is not int or actual_units < 1:
            raise ValueError("original media cursor requires its actual bounded F32 decoded window")
        shape = list(target.shape)
        saved = None if self.cursor is None else self.cursor["streams"].get(key)
        if saved is not None and shape != saved["targetShape"]:
            raise ValueError("original decoded media window changed its committed geometry")
        decoded, shapes = _MEDIA_DECODERS[self]
        previous = shapes.setdefault(key, shape)
        if shape != previous: raise ValueError("original media stream changed its padded decoder geometry")
        from .ultra_inherited_imagination_files import digest
        def binding():
            return (tuple(target.shape), target.dtype, target.device, target._version,
                target.data_ptr(), target.untyped_storage().data_ptr())
        before = binding()
        _MEDIA_BUSY[self] = "decoded-prefix"
        self._suspend_mutation()
        signature = hashlib.sha256()
        signature.update(bytes.fromhex(decoded[key][2]))
        signature.update(bytes.fromhex(digest([shape, actual_units])))
        if target.device.type == "cpu":
            if target.is_contiguous():
                view = memoryview(target.detach().numpy()).cast("B")
                for offset in range(0, len(view), 65536): signature.update(view[offset:offset + 65536])
                view = None
            else:
                # The genuine image decoder returns a CHW permuted view.
                # Walk logical C order with ONE <=64KiB copied last-axis slice,
                # not reshape()/contiguous() of the complete image/video.
                def prefixes(axis=0, prefix=()):
                    if axis == target.ndim - 1:
                        yield prefix
                    else:
                        for index in range(target.shape[axis]):
                            yield from prefixes(axis + 1, prefix + (index,))
                for prefix in prefixes():
                    for start in range(0, target.shape[-1], 16384):
                        part = target[prefix + (slice(start, start + 16384),)].detach().contiguous()
                        signature.update(memoryview(part.numpy()).cast("B"))
                        part = None
        elif target.device.type == "mps":
            from .ultra_device_tensor_state import UltraDeviceTensorFamily
            source = self.owner.ensure_snapshot()
            records = ((('media', key, 'window'), target),)
            family = UltraDeviceTensorFamily(source.host.resources.hooks(), records, chunk_bytes=65536)
            _MEDIA_HASHES[self] = family, source  # BEFORE enter/RCC/readback; no mutable mirror.
            with source.activity_scope(self.owner.child), source.protocol_admission():
                family.__enter__()
                with family.validation_window():
                    for chunk in family.chunks(target): signature.update(chunk)
                    family.assert_closure(records)
                family.__exit__(None, None, None)
            _MEDIA_HASHES[self] = None
        else:
            raise ValueError("original media prefix hashing has no admitted reader for this actual device")
        if binding() != before: raise ValueError("original decoded target changed during exact prefix hashing")
        self._resume_mutation()
        _MEDIA_BUSY[self] = None
        previous = decoded[key]
        state = previous[0] + 1, previous[1] + actual_units, signature.hexdigest()
        decoded[key] = state
        if saved is not None and state[0] <= saved["windows"]:
            if state[0] == saved["windows"] and (state[1] != saved["processedUnits"] or state[2] != saved["decodedPrefixSha256"]):
                raise ValueError("original media prefix differs from its committed source offsets/decoded samples")
            return True
        if saved is not None and state[0] == saved["windows"] + 1 and saved["tailUnits"]:
            raise ValueError("original media stream continued after its committed final tail")
        return False

    def complete_window(self, key, *, kind, content_sha, unit, window_size, steps, windows, processed_units,
            tail_units, loss_sum, loss_count, initial_loss, final_loss, sensory_sum, assemblies, vision_contrastive):
        self.require()
        decoded, shapes = _MEDIA_DECODERS[self]
        stream = {"kind": kind, "contentSha256": content_sha, "unit": unit, "windowSize": window_size,
            "stepsPerWindow": steps, "targetShape": shapes[key], "decodedPrefixSha256": decoded[key][2],
            "windows": windows, "processedUnits": processed_units, "tailUnits": tail_units, "lossSum": loss_sum,
            "lossCount": loss_count, "initialLoss": initial_loss, "finalLoss": final_loss,
            "sensorySum": None, "sensoryAssemblyIds": assemblies, "visionContrastive": vision_contrastive, "primaryResult": None}
        if decoded[key][:2] != (windows, processed_units):
            raise ValueError("original media cursor skipped an unverified decoder prefix")
        self._publish(key, stream, sensory_sum=sensory_sum)

    def require_decoded_prefix(self, key):
        self.require()
        saved = None if self.cursor is None else self.cursor["streams"].get(key)
        if saved is not None and _MEDIA_DECODERS[self][0][key][0] < saved["windows"]:
            raise ValueError("original decoder ended before its actual committed media prefix")

    def primary_result(self, key):
        self.require()
        return None if self.cursor is None else self.cursor["streams"].get(key, {}).get("primaryResult")

    def _publish(self, key, stream, *, sensory_sum=None, result=None):
        from .ultra_action_outcome import capture_inherited_media_observation
        self.require()
        self.sync_counters()
        _MEDIA_BUSY[self] = "window-publication"
        self._suspend_mutation()  # Publication NEVER runs inside a Source writer.
        value = self.base() if self.cursor is None else self.cursor
        extra = (0 if sensory_sum is None else sensory_sum.numel() * 96) + self.owner.child.config.idea_dim * 96 + 65536
        self._admit_cursor({"cursor": value, "stream": stream, "result": result}, extra=extra)
        candidate = copy.deepcopy(value)
        stream = copy.deepcopy(stream)
        if sensory_sum is not None:
            stream["sensorySum"] = sensory_sum.detach().float().cpu().tolist()
        candidate["streams"][key] = stream
        candidate["observedMedia"] = capture_inherited_media_observation(self)
        if result is not None: candidate["result"] = copy.deepcopy(result)
        self.require_cursor(validate_inherited_media_cursor(candidate))
        self.pending = candidate  # BEFORE the actual Root source save.
        _MEDIA_PENDING[self] = candidate, inherited_media_cursor_sha256(candidate)
        self.callback(candidate)
        if self.pending is not None or self.cursor is None or inherited_media_cursor_sha256(self.cursor) != inherited_media_cursor_sha256(candidate):
            raise RuntimeError("media prefix returned without its actual selected Root publication receipt")
        self._resume_mutation()
        _MEDIA_BUSY[self] = None

    def selected(self, value, receipt, proof):
        from .ultra_complete_commit import require_complete_publication_disposition
        self.require()
        require_complete_publication_disposition(receipt, self.owner.root_owner, global_root=True, settled=True, durable=True)
        if (self.pending is None and self.frontier is not None and self.frontier[0] is receipt and self.frontier[1] is proof
                and self.cursor is not None and inherited_media_cursor_sha256(value) == inherited_media_cursor_sha256(self.cursor)):
            return  # SAME actual Root handoff; never replay its callback on lost cleanup ACK.
        if (self.pending is None or inherited_media_cursor_sha256(value) != inherited_media_cursor_sha256(self.pending)
                or proof is None or proof.metadata.get("ingestion_checkpoints", {}).get(self.owner.source_publication["source"], {}).get("activeMediaWindowSha256") != inherited_media_cursor_sha256(value)):
            raise ValueError("media frontier has no SAME original Root/source/cursor disposition")
        self.cursor = self.pending
        _MEDIA_IMAGES[self] = self.cursor, inherited_media_cursor_sha256(self.cursor)
        self.pending = None; _MEDIA_PENDING[self] = None
        self.frontier = (receipt, proof); _MEDIA_FRONTIERS[self] = self.frontier

    def discard_old_pending(self, source):
        import sys
        from .ultra_connected_transaction import UltraConnectedSourceSnapshot
        caller = sys._getframe(1)
        try:
            if (caller.f_code not in (_InheritedArtifactLearning.retry_fate.__code__, _InheritedArtifactLearning.settle_source_publication.__code__)
                    or caller.f_locals.get("self") is not self.owner or _LEARNING.get() is not self.owner
                    or type(source) is not UltraConnectedSourceSnapshot or not source.closed
                    or source.state not in ("restored", "capture")):
                raise ValueError("media pending image has no actual original OLD/abort cleanup continuation")
        finally: del caller
        self.pending = None  # Only the caller's original OLD/abort settlement reaches here.
        _MEDIA_PENDING[self] = None
        _MEDIA_BUSY[self] = None

    def retry_hash_cleanup(self):
        retained = _MEDIA_HASHES[self]
        if retained is None: return
        self.require()
        family, source = retained
        with source.activity_scope(self.owner.child): family.retry_cleanup()
        _MEDIA_HASHES[self] = None

    def retire(self):
        owner = self.owner
        if (self not in _MEDIA_RECORDS or owner.media_record is not self or owner.phase != "cleanup"
                or owner.snapshot is not None or owner.source_publication is not None or owner.result is None
                or self.scope is not None or _MEDIA_HASHES[self] is not None):
            raise ValueError("original media continuation has no final known-fate retirement")
        self.cursor = self.pending = self.frontier = self.callback = None
        _MEDIA_IMAGES[self] = _MEDIA_PENDING[self] = _MEDIA_FRONTIERS[self] = _MEDIA_CALLBACKS[self] = None
        _MEDIA_DECODERS[self] = ({}, {})

    def finish_primary(self, brain, key, primary, *, path, source_name, steps, progress, content_sha,
            conditioning_text, include_embedded):
        """Existing native result math, resumed AFTER the exact committed stage."""
        from .brain import NoAudioTrackError
        self.require()
        if brain is not self.owner.child: raise ValueError("media stage result belongs to another original child")
        stream = self.cursor["streams"][key]
        if stream["primaryResult"] is None:
            stream = {**stream, "primaryResult": primary}
            needs_audio = (stream["kind"] == "video" and include_embedded and brain.config.audio_enabled
                and Path(path).suffix.lower() not in {".gif", ".webp"})
            self._publish(key, stream, result=primary if key == "primary" and not needs_audio else None)
        else:
            primary = stream["primaryResult"]
        if key == "embedded-audio": return primary
        if self.cursor["result"] is not None: return self.cursor["result"]
        embedded, embedded_steps, embedded_loss = None, 0, 0.
        if stream["kind"] == "video" and include_embedded and brain.config.audio_enabled and Path(path).suffix.lower() not in {".gif", ".webp"}:
            try:
                audio = brain._train_media(path, "audio", source_name + " (embedded audio)", steps=steps,
                    progress=progress, content_sha256=content_sha + ":embedded-audio", conditioning_text=conditioning_text,
                    _include_embedded_audio=False, _embedded_audio=True)
                if audio.get("trained") is not True or audio.get("coverage", {}).get("complete") is not True:
                    raise RuntimeError("embedded audio training did not complete")
                embedded_steps, embedded_loss = int(audio.get("steps", 0)), float(audio.get("loss", 0.))
                embedded = {"detected": True, "trained": True, "steps": embedded_steps, "loss": embedded_loss,
                    "coverage": dict(audio.get("coverage", {}))}
            except NoAudioTrackError:
                embedded = {"detected": False, "trained": False, "steps": 0, "loss": 0.,
                    "coverage": brain._empty_media_coverage("audio")}
        total = int(primary["primarySteps"]) + embedded_steps
        result = {**primary, "steps": total,
            "loss": (float(self.cursor["streams"]["primary"]["lossSum"]) + embedded_loss * embedded_steps) / float(max(1, total)),
            "coverage": {**primary["coverage"], **({"embeddedAudio": embedded} if embedded is not None else {})},
            "embeddedAudio": embedded}
        self._publish("primary", self.cursor["streams"]["primary"], result=result)
        return self.cursor["result"]


def require_inherited_media_record(value):
    if type(value) is not _InheritedMediaRecord or value not in _MEDIA_RECORDS:
        raise TypeError("media observation handoff needs its actual original action continuation")
    return value.require()


def inherited_media_writer_scope(record, source):
    """Original context identity only; no Source/data read or compute grant."""
    from .ultra_connected_transaction import UltraConnectedSourceSnapshot
    if (type(record) is not _InheritedMediaRecord or record not in _MEDIA_RECORDS
            or _LEARNING.get() is not record.owner or record.owner.media_record is not record
            or type(source) is not UltraConnectedSourceSnapshot or _MEDIA_SCOPE_SOURCES.get(record) is not source
            or source.brain is not record.owner.root or source.thread != threading.get_ident()):
        raise ValueError("media writer has no actual original Source/context association")
    scope = _MEDIA_SCOPES.get(record)
    frame = None if scope is None else scope.gen.gi_frame
    if (scope is None or record.scope is not scope or frame is None
            or frame.f_code is not UltraConnectedSourceSnapshot.mutation.__wrapped__.__code__
            or frame.f_locals.get("self") is not source or frame.f_locals.get("_media_writer") is not record):
        raise ValueError("media writer scope was not the original actual Source invocation")
    return scope


class InheritedArtifactLearningPending(RuntimeError):
    """Presentation of retained original work, never a low-RAM/fate claim."""
    def __init__(self, owner):
        if type(owner) is not _InheritedArtifactLearning or owner not in _LEARNERS:
            raise ValueError("pending artifact status requires its actual original learner")
        binding, brain_id = owner._closed_origin[4:]
        self.retirement_owner = owner
        self.data = {"inheritedArtifactLearningPending": True, "recoverable": True,
            "sourcePreserved": True, "neuralWorkRepeated": False, "brainId": brain_id,
            "originalMethod": "learn_action_result", "evidenceId": binding[0],
            "evidenceSha256": binding[1], "executionId": binding[2], "retryRequiresOriginalInput": True}
        super().__init__("original-child consequence still owns this Root; retry its exact learn_action_result before another mutation or unload")


class _InheritedArtifactLearning:
    """Original selected child, actual media, CURRENT Root ingestion journal.

    The committed participant/file receipts do not grant mutation. This owner
    also requires the same normal-serial loaded Root request and its exclusive
    owner; existing Root.ingest supplies the real source cursor and rollback.
    """
    def __init__(self, key, worker, root, params, request_id):
        from .brain_lease import BrainOwnerLease
        if key is not _KEY: raise TypeError("inherited artifact learning has no caller/JSON issuer")
        self.worker, self.root, self.params, self.request_id = worker, root, params, str(request_id)
        self.thread, self.owner_lease = threading.get_ident(), worker._brain_leases.get(root.brain_id)
        if (worker.worker_role != "neural" or type(self.owner_lease) is not BrainOwnerLease
                or self.owner_lease.storage_path != root.storage_path
                or Path(str(params.get("storagePath", ""))).absolute() != root.storage_path):
            raise ValueError("inherited outcome has no actual same-loaded exclusive neural Root owner")
        self.reader = self.publication = self.selection = self.child = self.intent = self.cue = None
        self.failure_reader = None
        self.intent_sha = self.cue_binding = None
        self.leases, self.result = [], None
        self.admissions, self.snapshot, self.source_publication = {}, None, None
        self.root_owner = self.error = self.result_seal = None
        self.stop_origin = None
        self.media_record = None
        self.target = None
        self.failed, self.read_ordinal = False, 0
        self.binding = (params["evidenceId"], params["evidenceSha256"], params["executionId"],
            _learning_request_digest(params))
        self._closed_origin = (weakref.ref(worker), weakref.ref(root), weakref.ref(self.owner_lease),
            self.thread, self.binding, root.brain_id)
        self.phase, self.closed = "preparing", False
        self.prepared = False
        self.origin = worker, root, self.owner_lease, self.thread, self.binding
        _LEARNERS.add(self)

    def require_file(self):
        if (self not in _LEARNERS or self.closed or threading.get_ident() != self.thread
                or self.origin != (self.worker, self.root, self.owner_lease, self.thread, self.binding)
                or self.binding != (self.params["evidenceId"], self.params["evidenceSha256"], self.params["executionId"],
                    _learning_request_digest(self.params))
                or self.worker.brains.get(self.root.brain_id) is not self.root
                or self.worker._brain_leases.get(self.root.brain_id) is not self.owner_lease
                or self.worker._active_request != ("learn_action_result", self.request_id)):
            raise ValueError("inherited artifact learning lost its actual CURRENT serial Root operation")
        self.owner_lease.assert_exclusive()

    def rebind_request(self, worker, root, params, request_id):
        # Only the next SAME loaded normal-serial request may retry its actual
        # retained fate. A new RPC id is transport identity, not a new learner.
        if self.closed:
            original_worker, original_root, _lease, thread, binding, _brain_id = self._closed_origin
            if (worker is not original_worker() or root is not original_root() or threading.get_ident() != thread
                    or binding != (params["evidenceId"], params["evidenceSha256"], params["executionId"], _learning_request_digest(params))):
                raise ValueError("closed artifact result cleanup changed its actual original routing identity")
            self.request_id = str(request_id)
            self.require_closed_route()
            return
        if (worker is not self.worker or root is not self.root or threading.get_ident() != self.thread
                or self.binding != (params["evidenceId"], params["evidenceSha256"], params["executionId"],
                    _learning_request_digest(params)) or self.phase == "learning"):
            raise ValueError("native artifact retry changed its original source/execution/serial owner")
        self.request_id = str(request_id)
        self.require_file()

    def require_closed_route(self):
        """SAME fixed cleanup DATA only; no Source, lease grant or learner."""
        if self not in _LEARNERS or not self.closed or self.phase not in ("closed-cleanup", "handoff-retired"):
            raise ValueError("artifact result has no original closed-cleanup receipt")
        worker_ref, root_ref, lease_ref, thread, binding, brain_id = self._closed_origin
        worker, root, lease = worker_ref(), root_ref(), lease_ref()
        if (worker is None or root is None or lease is None or threading.get_ident() != thread or self.binding != binding
                or worker.brains.get(brain_id) is not root or worker._brain_leases.get(brain_id) is not lease
                or worker._active_request != ("learn_action_result", self.request_id)):
            raise ValueError("closed artifact DATA lost its SAME actual loaded Root/serial cleanup route")
        lease.assert_exclusive()
        return self

    def reserve_metadata(self, key, byte_count):
        """Keep the exact lower RAM grant BEFORE its wrapper-return ACK."""
        from .offload import ResourcePolicy, _PolicyResourceLease
        from .shared_resource_ledger import SharedAllocationLease
        self.require_file()
        policy = self.root.resource_policy
        if type(policy) is not ResourcePolicy: raise TypeError("artifact feedback needs its actual Root RCC")
        record = self.admissions.get(key)
        if record is not None and record.get("refused"):
            del self.admissions[key]
            record = None  # Actual pre-grant refusal, not a lost grant ACK.
        if record is None:
            record = {"bytes": byte_count, "lower": None, "error": None, "pending": True}
            self.admissions[key] = record
            try:
                value = policy.reserve_ram(byte_count, "original-child artifact consequence " + key)
                lower = value._lease if type(value) is _PolicyResourceLease else value
                if type(lower) is not SharedAllocationLease or lower.kind != "ram" or lower.ledger is not policy.shared_ledger:
                    raise ValueError("artifact feedback received another lower RAM owner")
                record["lower"], record["pending"] = lower, False
            except BaseException as error:
                record["error"] = error
                self._resolve_admission(key, record)
                raise
        elif record["bytes"] != byte_count:
            raise ValueError("artifact feedback cannot enlarge/rebase an original admission on retry")
        self._resolve_admission(key, record)
        if record["pending"] or record["lower"] is None:
            raise RuntimeError("original artifact feedback RAM admission remains unresolved") from record["error"]
        return record["lower"]

    def _resolve_admission(self, key, record):
        from .offload import ResourcePolicy, _PolicyResourceLease, NeuralStateResourcePause
        from .shared_resource_ledger import SharedAllocationLease
        if not record["pending"] or record["error"] is None: return
        policy, trace, policy_seen = self.root.resource_policy, record["error"].__traceback__, False
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is ResourcePolicy.reserve_ram.__code__ and frame.f_locals.get("self") is policy
                    and frame.f_locals.get("estimated_bytes") == record["bytes"]
                    and frame.f_locals.get("operation") == "original-child artifact consequence " + key):
                policy_seen = True
                lower = frame.f_locals.get("lease")
                if type(lower) is _PolicyResourceLease: lower = lower._lease
                if type(lower) is SharedAllocationLease and lower.kind == "ram" and lower.ledger is policy.shared_ledger:
                    record["lower"], record["pending"], record["error"] = lower, False, None
                    return
                status = frame.f_locals.get("status")
                if (type(record["error"]) is NeuralStateResourcePause and "lease" not in frame.f_locals
                        and type(status) is dict and record["error"].status == status and status.get("memoryPressure") is True):
                    record["pending"], record["refused"] = False, True
                    return
            trace = trace.tb_next
        from .shared_resource_ledger import SharedQuotaPause, SharedResourceLedger
        cause = record["error"].__cause__
        trace = cause.__traceback__ if policy_seen and type(cause) is SharedQuotaPause else None
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is SharedResourceLedger.reserve.__code__ and frame.f_locals.get("self") is policy.shared_ledger
                    and frame.f_locals.get("owner") == policy.shared_resource_owner_id and frame.f_locals.get("kind") == "ram"
                    and frame.f_locals.get("byte_count") == record["bytes"] and frame.f_locals.get("status") == cause.status):
                record["pending"], record["refused"] = False, True  # Actual lower pre-INSERT refusal/rollback.
                return
            trace = trace.tb_next

    def retain(self, value): self.publication = value  # Before its real file/RCC callbacks.

    def retire_metadata_read(self, ordinal):
        prefix = "file-proof-" + str(ordinal) + "-"
        for key in tuple(self.admissions):
            if not key.startswith(prefix): continue
            record = self.admissions[key]
            self._resolve_admission(key, record)
            if record["pending"]: raise RuntimeError("original artifact read retains its unknown actual RAM grant") from record["error"]
            if record["lower"] is not None: record["lower"].release()
            del self.admissions[key]  # Only AFTER actual same-lower close RETURN ACK.

    def prepare(self):
        from .ultra_inherited_imagination_receipt import _PublicationRead, prepare_artifact_learning_publication
        from .ultra_inherited_imagination_files import validate_delivery, validate_intent, digest
        from .connected_execution import validated_connected_executions
        from .ultra_inherited_binding import find_ultra_selected_participant
        self.require_file()
        if self.reader is not None: self.reader.close(); self.reader = None
        if self.failure_reader is not None: self.failure_reader.close(); self.failure_reader = None
        if self.publication is not None: self.publication.close(); self.publication = None
        self.reserve_metadata("custody", 262144)
        path = self.root.engine_path / "action-result-learning" / "evidence" / (self.params["evidenceId"] + ".jsonl")
        if Path(str(self.params.get("evidencePath", ""))).absolute() != path.absolute():
            raise ValueError("inherited artifact outcome must read its actual original Main evidence")
        self.reader = _PublicationRead(self, learning_owner=self)
        body = self.reader.read_json(path, self.params["evidenceSha256"])
        provenance = {name: value for name, value in body.items() if name not in
            {"evidenceId", "executionId", "startedAt", "learningRoute", "arguments", "outputPresent", "output"}}
        output = body.get("output")
        if (body.get("evidenceId") != self.params["evidenceId"] or body.get("executionId") != self.params["executionId"]
                or provenance != self.params.get("provenance") or body.get("executionState") not in ("complete", "failed")
                or body.get("toolId") != "modality.imagine" or body.get("action") != "generate"
                or type(body.get("outputPresent")) is not bool or body["outputPresent"] != ("output" in body)
                or body.get("executionState") == "failed" and body.get("dispatchStarted") is not True):
            raise ValueError("native artifact learning has no exact original dispatched terminal evidence")
        self.failed = body["executionState"] == "failed"
        target = None if self.failed else validate_delivery(output.get("nativeDelivery") if type(output) is dict else None)
        entries = _inherited_outcome_entries(self.root, provenance)
        if target is not None: entries = [row for row in entries if row["id"] == target["inheritedExecutionId"]]
        if len(entries) != 1:
            raise ValueError("native artifact learning lost its actual original Root queue entry")
        entry = entries[0]
        validated_connected_executions(self.root.connected_executions)
        selection = find_ultra_selected_participant(self.root, entry, provenance["neuralActionId"])
        if selection is None:
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("native consequence learning needs its authentic original loaded/adopted participant",
                {"paused": True, "recoverable": True, "nativeOriginalParticipantRequired": True})
        self.selection, self.child = selection, selection.original_source(self.root).brain
        data = selection.data
        reference = data["rootIntentRef"]
        name = reference["sourceRef"][len("trace:"):]
        if self.root.conversation.entry_reference("trace", name) != reference:
            raise ValueError("native artifact learning lost its original Root intent ledger address")
        size = self.root.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
            (reference["sourceRef"],)).fetchone()
        if size is None or type(size[0]) is not int or size[0] < 1: raise ValueError("original media intent lost its actual ledger extent")
        self.reserve_metadata("selected-intent", size[0] * 24 + 65536)
        from .ultra_inherited_binding import require_ultra_selected_participant
        require_ultra_selected_participant(self.root, selection)
        if self.root.conversation.entry_reference("trace", name) != reference: raise ValueError("original media intent changed during admission")
        row = self.root.conversation.payload_by_id("trace", name)
        self.intent = validate_intent(None if row is None else row.get("intent"))
        if digest(self.intent) != data["intentSha256"] or data["predictionRef"] != self.intent["predictionRef"]:
            raise ValueError("native consequence changed its actual original cue/prediction source")
        self.intent_sha = data["intentSha256"]
        if self.failed:
            from .ultra_inherited_imagination_receipt import verify_original_imagination_failure
            verify_original_imagination_failure(self, body, self.reader)
        else:
            prepare_artifact_learning_publication(self.worker, self.root, selection, target,
                self.params["evidenceId"], self.params["evidenceSha256"], retain=self.retain, learning_owner=self)
        self.target = copy.deepcopy(target)
        if not self.failed:
            body = output = None  # Do not retain full canonical result JSON in a later capture-error traceback.
            self.reader.close(); self.reader = None
        self.phase = "prepared"
        self.require(self.root)
        self.ensure_snapshot()  # Real all-source beforeimage BEFORE the first media/credit update.
        self.prepared = True

    def require(self, root):
        from .ultra_inherited_binding import require_ultra_selected_participant
        self.require_file()
        if root is not self.root or self.phase not in ("prepared", "learning", "publishing", "paused", "returned"):
            raise ValueError("inherited artifact learner has another actual Root journal")
        require_ultra_selected_participant(root, self.selection)
        if self.selection.original_source(root).brain is not self.child: raise ValueError("original artifact child was replaced")
        if self.publication is not None: self.publication.require()
        elif not self.failed or self.reader is None: raise ValueError("original native outcome lost its actual evidence/artifact custody")
        else: self.reader.require_files()
        from .ultra_inherited_imagination_files import digest
        if self.intent_sha != self.selection.data["intentSha256"] or digest(self.intent) != self.intent_sha:
            raise ValueError("native consequence changed its actual original cue/RNG/intent DATA")
        if self.cue is not None:
            from .ultra_inherited_imagination import _tensor_sha
            if self.cue_binding is None or _tensor_sha(self.cue, self.cue_binding) != self.intent["generationCue"]["sha256"]:
                raise ValueError("original-child consequence cue changed geometry/storage/raw activity")
        roots = tuple(self.child._trainable_modules())
        if tuple(map(id, roots)) != tuple(map(id, self.selection.contributor_roots(root))):
            raise ValueError("artifact learning cannot train Root/unused sibling modules")
        from .ultra_native_learning import _owners
        allowed = {id(value) for value in self.selection.contributor_owners(root)}
        if any(id(value) not in allowed for value in _owners(roots)):
            raise ValueError("artifact outcome cannot credit new/unselected native contributors")
        return self

    def original_cue(self, brain, content_sha):
        import torch
        self.require(self.root)
        if brain is not self.child or content_sha not in (self.publication.record["sha256"], self.publication.record["sha256"] + ":embedded-audio"):
            raise ValueError("artifact learner changed its actual original child/media source")
        if self.cue is None:
            data = self.intent["generationCue"]
            if data["shape"] != [1, brain.config.idea_dim]: raise ValueError("original media cue has another actual child geometry")
            self.reserve_metadata("cue", brain.config.idea_dim * 16 + 65536)
            self.require(self.root)
            self.cue = torch.tensor([data["values"]], dtype=torch.float32, device=brain.device)
            from .ultra_inherited_imagination import _bind_cpu, _tensor_sha
            self.cue_binding = _bind_cpu(self.cue, torch.float32, (1, brain.config.idea_dim))
            if _tensor_sha(self.cue, self.cue_binding) != data["sha256"]:
                raise ValueError("native consequence cue was not the original committed F32 activity")
        return self.cue

    def require_ingestion(self, *, path, text, name, kind, policy, expected_hash, transaction_key, epoch):
        self.require(self.root)
        if self.failed:
            expected_path = self.root.engine_path / "action-result-learning" / "evidence" / (self.binding[0] + ".jsonl")
            expected_name, expected_kind, content_sha = "action-result-" + self.binding[0], "jsonl", self.binding[1]
        else:
            expected_path, expected_name = self.publication.path, "native-imagination-" + self.binding[0]
            expected_kind, content_sha = self.publication.record["modality"], self.publication.record["sha256"]
        if (text is not None or path is None or Path(path).absolute() != expected_path.absolute()
                or name != expected_name or kind != expected_kind or policy != "pretrain" or expected_hash != content_sha
                or transaction_key != self.binding[0] or epoch != 0):
            raise ValueError("native consequence cannot borrow its current Root journal for another source")

    def require_source_receipt(self, source):
        from .ultra_action_outcome import validate_credit
        self.require(self.root)
        receipt = source.get("completionReceipt", {})
        expected = self.binding[1] if self.failed else self.publication.record["sha256"]
        if type(receipt) is not dict or receipt.get("contentHash") != expected or receipt.get("committedRecords") != 1:
            raise ValueError("native consequence lost its exact one-source Root completion")
        credit = validate_credit(source.get("ultraActionOutcome"), content_sha256=expected,
            transaction_id=receipt["transactionId"], source_identity=receipt["sourceIdentity"])
        data = self.selection.data
        if (credit["evidenceId"] != self.binding[0] or credit["evidenceSha256"] != self.binding[1] or credit["executionId"] != self.binding[2]
                or credit["predictionSource"] != data["predictionRef"]
                or credit.get("originalContributor") != {"sourceBrainId": self.child.brain_id, "sourceActionId": data["sourceActionId"],
                    "rootActionId": data["rootActionId"], "rootExecutionId": data["rootExecutionId"], "participantSha256": self.selection.data_sha}):
            raise ValueError("native consequence receipt belongs to another original selected prediction/effect")
        return receipt

    def ensure_snapshot(self):
        from .ultra_connected_transaction import UltraConnectedSourceSnapshot
        self.require(self.root)
        if self.snapshot is None:
            try: self.snapshot = UltraConnectedSourceSnapshot.capture(self.root)
            except BaseException as error:
                retained = getattr(error, "retirement_owner", None)
                if type(retained) is UltraConnectedSourceSnapshot: self.snapshot = retained
                raise
        if self.snapshot.closed: raise RuntimeError("artifact learning cannot reuse its retired original beforeimage")
        return self.snapshot

    @contextmanager
    def mutation(self):
        snapshot = self.ensure_snapshot()
        with snapshot.mutation():
            snapshot.participant(self.child).require(self.child)
            yield

    def _published(self, proof):
        from .ultra_complete_commit import pending_complete_publication
        self.require_file()
        publication = self.source_publication
        if publication is None: raise ValueError("artifact feedback has no original prepared Root publication")
        state = publication["state"] or pending_complete_publication(self.root_owner)
        if state is None or state.owner is not self.root_owner:
            raise ValueError("artifact feedback lacks its actual GLOBAL Root component publisher")
        publication["state"] = state  # Before fallible FILE/DATA verification.
        proof.require(self.root.engine_path)
        metadata = proof.metadata
        if publication["final"]:
            rows = metadata.get("training_sources", ())
            source = next((row for row in rows if row.get("completionReceipt", {}).get("sourceIdentity") == publication["source"]), None)
            record = None if source is None else source.get("completionReceipt")
            credit = None if source is None else source.get("ultraActionOutcome")
        else:
            record = metadata.get("ingestion_checkpoints", {}).get(publication["source"])
            credit = None if record is None else record.get("ultraOutcomeCredit")
        media = publication["media"]
        if media is not None: require_inherited_media_record(self.media_record)
        if (type(record) is not dict or record.get("transactionId") != publication["transaction"]
                or record.get("contentHash") != publication["content"]
                or record.get("committedRecords") != (0 if media is not None else 1) or record.get("sourceIdentity") != publication["source"]
                or credit != publication["credit"]):
            raise ValueError("Root publication changed the exact original-child artifact/credit cursor")
        if media is not None and (record.get("activeMediaWindowSha256") != inherited_media_cursor_sha256(media)
                or record.get("activeMediaWindow") != media or publication["final"]):
            raise ValueError("Root publication changed its actual original completed-media-window frontier")
        publication["proof"] = proof

    @contextmanager
    def publish_source(self, *, source_identity, transaction_id, content_sha, credit, final, media_cursor=None):
        from .root_metadata_publication import observe_root_metadata_publication
        from .ultra_complete_state import owned_complete_state
        from .ultra_complete_commit import pending_complete_publication
        self.require(self.root)
        if self.source_publication is not None: raise RuntimeError("original artifact source publication has not settled")
        if media_cursor is not None:
            record = require_inherited_media_record(self.media_record)
            if record.pending is not media_cursor:
                raise ValueError("Root media cursor has no actual original completed-window continuation")
        self.ensure_snapshot().prepare_publication()
        self.root_owner = owned_complete_state(self.root)
        self.source_publication = {"source": source_identity, "transaction": transaction_id, "content": content_sha,
            "credit": copy.deepcopy(credit), "final": final, "media": media_cursor,
            "observation": None, "state": None, "proof": None}
        self.phase = "publishing"
        try:
            with observe_root_metadata_publication(self.root, self._published, publisher_owner=self.root_owner) as observation:
                self.source_publication["observation"] = observation
                try: yield
                except BaseException:
                    self.source_publication["state"] = self.source_publication["state"] or pending_complete_publication(self.root_owner)
                    raise
            self.settle_source_publication(require_selected=True)
        except BaseException:
            self.phase = "paused"
            raise

    def settle_source_publication(self, *, require_selected=False):
        from .ultra_complete_commit import pending_complete_publication, require_complete_publication_disposition
        self.require_file()
        publication = self.source_publication
        if publication is None: return
        observation = publication["observation"]
        from .ultra_complete_abort import CompleteEnclosingAbortAcknowledged, require_complete_enclosing_abort
        if type(self.error) is CompleteEnclosingAbortAcknowledged:
            require_complete_enclosing_abort(self.error.receipt, self.root_owner, self.snapshot)
            if self.media_record is not None: self.media_record.discard_old_pending(self.snapshot)
            if observation is not None and observation.proof() is not None: observation.retire_old()
            self.snapshot, self.source_publication, self.phase = None, None, "prepared"
            if require_selected: raise RuntimeError("original artifact publication has an acknowledged abort, not a global Root selection")
            return
        state = publication["state"] or pending_complete_publication(self.root_owner)
        if state is None:
            from .ultra_complete_abort import pending_complete_enclosing_publication
            state = pending_complete_enclosing_publication(self.root_owner, self.snapshot)
        publication["state"] = state
        if state is None:
            if not require_selected and (observation is None or observation.proof() is None and observation.fate() == "not-attempted"):
                # No Root replacement was attempted. The original beforeimage
                # still owns this uncommitted suffix and is restored on retry.
                self.source_publication = None
                return
            raise RuntimeError("artifact source FILE fact lacks its actual original Complete component fate")
        from .ultra_complete_abort import settle_complete_enclosing_abort, require_complete_enclosing_abort
        aborted = settle_complete_enclosing_abort(state, self.root_owner, self.snapshot)
        if aborted is not None:
            require_complete_enclosing_abort(aborted, self.root_owner, self.snapshot)
            if self.media_record is not None: self.media_record.discard_old_pending(self.snapshot)
            if observation is not None and observation.proof() is not None: observation.retire_old()
            self.snapshot, self.source_publication, self.phase = None, None, "prepared"
            if require_selected: raise RuntimeError("original artifact publication aborted before its global Root frontier")
            return  # Cleanup-only receipt, never a learner/replacement-Source call.
        receipt = state.resolve(state.owner)
        require_complete_publication_disposition(receipt, self.root_owner, global_root=True, settled=False,
            durable=receipt.outcome == "selected")
        receipt = state.settle(state.owner)
        require_complete_publication_disposition(receipt, self.root_owner, global_root=True, settled=True,
            durable=receipt.outcome == "selected")
        if receipt.outcome == "selected":
            if not observation.acknowledged or publication["proof"] is not observation.proof():
                raise RuntimeError("actual Root source component lacks its original artifact-credit handoff ACK")
            if publication["media"] is not None:
                require_inherited_media_record(self.media_record).selected(publication["media"], receipt, publication["proof"])
            if self.snapshot is not None:
                if not self.snapshot.closed: self.snapshot.accept()
                elif self.snapshot.state != "accepted": raise ValueError("selected artifact consequence cannot restore its committed child")
        else:
            if require_selected: raise RuntimeError("native consequence has no selected actual Root completion")
            if observation is not None and observation.proof() is not None: observation.retire_old()
            if self.snapshot is not None: self.snapshot.close()
            if self.media_record is not None: self.media_record.discard_old_pending(self.snapshot)
        self.snapshot = None
        self.source_publication = None
        self.phase = "prepared"
        if receipt.outcome == "selected" and not publication["final"]:
            self.ensure_snapshot()  # Before the remaining original ingestion suffix mutates metadata.

    def retry_fate(self):
        """Only original component/resource fate, before any learner reentry."""
        if self.closed:
            self.require_closed_route(); self.require_result()
            return
        self.require_file()
        if self.result is not None:
            self.require_result()
            return
        if self.media_record is not None: self.media_record.retry_hash_cleanup()
        if self.media_record is not None: self.media_record.retry_writer_cleanup()
        if self.source_publication is not None: self.settle_source_publication()
        suffix = self.snapshot
        if self.snapshot is not None:
            from .ultra_native_training import UltraNativeTrainingCleanupError
            if type(self.error) is UltraNativeTrainingCleanupError: self.error.retry_cleanup()
            self.snapshot.close()  # Exact uncommitted suffix only; accepted fate never restores.
            self.snapshot = None
        if self.media_record is not None and suffix is not None: self.media_record.discard_old_pending(suffix)
        # Each selected window accepted its former Source before the next one
        # was captured. Only the uncommitted suffix was restored above. Stop
        # never resumes by itself; only this exact later action RPC reaches here.
        self.stop_origin = None
        if self.phase != "preparing": self.phase = "prepared"
        self.error = None

    def bind_result(self, result):
        from .chat_output_custody import _json_profile
        from .root_metadata_publication import _bound
        if self.closed:
            if result is not self.result: raise ValueError("closed artifact cleanup cannot substitute its original result")
            self.require_result(); return
        self.require_file()
        if self.result is not None:
            if result is not self.result: raise ValueError("artifact learner cannot replace its actual returned result")
            self.require_result(); return
        if self.source_publication is not None: raise RuntimeError("artifact learner returned before original Root fate settled")
        self.reserve_metadata("returned-result", _bound(result) * 2 + 65536)
        self.require(self.root)
        self.result, self.result_seal, self.phase = result, _json_profile(result)[0], "returned"

    def require_result(self):
        from .chat_output_custody import _json_profile
        self.require_closed_route() if self.closed else self.require_file()
        if self.result is None or self.result_seal != _json_profile(self.result)[0]:
            raise ValueError("retained original artifact learning result changed before its cleanup ACK")
        return self.result

    def close(self):
        if self.closed: return
        if self.source_publication is not None: raise RuntimeError("artifact source publication still owns its original fate")
        if self.snapshot is not None:
            if not self.snapshot.closed: self.snapshot.accept() if self.result is not None else self.snapshot.close()
            self.snapshot = None
        self.phase = "cleanup"
        if self.reader is not None: self.reader.close(); self.reader = None
        if self.failure_reader is not None: self.failure_reader.close(); self.failure_reader = None
        if self.publication is not None: self.publication.close(); self.publication = None
        self.cue = self.cue_binding = self.intent = self.child = self.selection = None
        if self.media_record is not None: self.media_record.retire()
        self.media_record = None
        while self.leases: self.leases[0].release(); self.leases.pop(0)
        for key, record in self.admissions.items():
            if key == "returned-result": continue  # SAME result's metadata custody survives source-close RETURN ACK loss.
            self._resolve_admission(key, record)
            if record["pending"]: raise RuntimeError("artifact consequence retains its unknown original RAM admission") from record["error"]
            if record["lower"] is not None: record["lower"].release(); record["lower"] = None
        self.admissions = {key: record for key, record in self.admissions.items() if key == "returned-result"}
        self.closed = True
        self.phase = "closed-cleanup"
        # An earlier failed response may retain this now-retired actor. Only
        # small historical error/result DATA may survive the real cleanup ACK.
        self.root_owner = self.root = self.worker = self.owner_lease = self.params = self.origin = self.error = self.stop_origin = None

    def finish_result_handoff(self):
        """Retire only the already-returned DATA admission, exactly once."""
        self.require_closed_route(); self.require_result()
        if self.phase == "handoff-retired": return
        record = self.admissions.get("returned-result")
        if record is None or record["pending"] or record["lower"] is None:
            raise ValueError("closed artifact result lost its original actual metadata admission")
        record["lower"].release()  # SAME lower token; lost RETURN ACK is retried, never replaced.
        record["lower"] = None
        self.admissions.clear()
        self.phase = "handoff-retired"
        self.error = None

    def detach_result(self):
        if self.phase != "handoff-retired": raise ValueError("artifact result registry cannot drop an unacknowledged original handoff")
        self.result = self.result_seal = None


def _learning_request_digest(params):
    from .ultra_inherited_imagination_files import digest
    return digest({key: params.get(key) for key in ("brainId", "storagePath", "evidenceId", "evidenceSha256", "executionId",
        "evidencePath", "provenance", "mergeContinuation")})


def _inherited_outcome_entries(root, provenance):
    """Routing only. Actual original participation is required separately."""
    return [row for row in root.connected_executions["entries"]
        if row["rootTurnId"] == provenance.get("chatTurnId") and any(
            alias["rootActionId"] == provenance.get("neuralActionId")
            for alias in row.get("ultraNativeResume", {}).get("actionAliases", ()))]


class InheritedArtifactLearningPreflightFailed(RuntimeError):
    """Admission failed before there was an original-child learner to recover."""

    def __init__(self, original):
        super().__init__("inherited artifact evidence admission failed before custody")
        self.original = original


@contextmanager
def inherited_artifact_learning_scope(worker, root, params, request_id):
    from .ultra_connected_host import UltraConnectedBrainHost
    provenance = params.get("provenance")
    if (getattr(root.config, "hardware_tier", None) != "ultra-workstation"
            or type(root.__dict__.get("_ultra_native_host")) is not UltraConnectedBrainHost
            or type(provenance) is not dict or (provenance.get("toolId"), provenance.get("action")) != ("modality.imagine", "generate")
            or provenance.get("executionState") not in ("complete", "failed") or not _inherited_outcome_entries(root, provenance)):
        yield None; return
    if _LEARNING.get() is not None: raise RuntimeError("inherited artifact learners cannot overlap")
    key = root.brain_id, params["evidenceId"]
    owners = worker.__dict__.get("_native_imagination_learning", {})
    owner = owners.get(key)
    if owner is None:
        from .unlearning_action_result import AutomaticActionResultRefused, admit_completed_action_evidence
        # A policy refusal on a new request owns neither original-child DATA
        # nor a Root beforeimage. Existing owners must still settle that fate
        # (or retry only their original returned result's ACK) unchanged.
        try:
            admit_completed_action_evidence(root, params["evidenceId"], params["executionId"], params.get("evidencePath"),
                params["evidenceSha256"], provenance, cancelled=getattr(root, "_learning_cancel_check", None))
        except AutomaticActionResultRefused:
            raise
        except Exception as error:
            raise InheritedArtifactLearningPreflightFailed(error) from error
        owners = worker.__dict__.setdefault("_native_imagination_learning", owners)
        if key in owners: raise RuntimeError("inherited artifact learner appeared during its first admission")
        owner = _InheritedArtifactLearning(_KEY, worker, root, params, request_id)
        owners[key] = owner  # BEFORE first evidence/file/neural admission.
    else:
        if type(owner) is not _InheritedArtifactLearning or owner not in _LEARNERS:
            raise ValueError("artifact learner registry contains another actual custody owner")
        owner.rebind_request(worker, root, params, request_id)
    token = None
    try:
        token = _LEARNING.set(owner)
        owner.retry_fate()
        if owner.result is None:
            if not owner.prepared: owner.prepare()
            else: owner.require(root); owner.ensure_snapshot()
            owner.phase = "learning"
        yield owner
        if owner.result is None: raise RuntimeError("actual artifact learner returned without retaining its exact Root result")
        owner.close()
        owner.finish_result_handoff()
        owners.pop(key)
        owner.detach_result()  # Callback-free AFTER true source/metadata ACK + registry removal.
    except BaseException as error:
        from .brain import ChatGenerationCancelled
        if isinstance(error, ChatGenerationCancelled) and owner.stop_origin is None: owner.stop_origin = error
        owner.error = error
        if not owner.closed and owner.phase != "cleanup": owner.phase = "paused" if owner.prepared else "preparing"
        error.retirement_owner = owner
        raise
    finally:
        if token is not None: _LEARNING.reset(token)


def retained_inherited_artifact_learning(worker, root, params):
    """Actual same owner only: a Worker must not unload its unknown Root."""
    owner = worker.__dict__.get("_native_imagination_learning", {}).get((root.brain_id, params.get("evidenceId")))
    if owner is None: return None
    if type(owner) is not _InheritedArtifactLearning or owner not in _LEARNERS:
        raise ValueError("retained artifact learner is not this actual loaded Root operation")
    if owner.closed:
        original_worker, original_root = owner._closed_origin[:2]
        if original_worker() is not worker or original_root() is not root:
            raise ValueError("closed artifact result receipt belongs to another original Worker/Root")
        owner.require_closed_route()
    elif owner.worker is not worker or owner.root is not root:
        raise ValueError("retained artifact learner is not this actual loaded Root operation")
    return owner


def _require_pending_learning_origin(owner, worker, root, key):
    if type(owner) is not _InheritedArtifactLearning or owner not in _LEARNERS:
        raise ValueError("pending artifact learner is not its privately issued original owner")
    worker_ref, root_ref, lease_ref, thread, binding, brain_id = owner._closed_origin
    lease = lease_ref()
    if (worker_ref() is not worker or root_ref() is not root or brain_id != root.brain_id
            or threading.get_ident() != thread or owner.binding != binding or key != (brain_id, binding[0])
            or worker.brains.get(brain_id) is not root or lease is None
            or worker._brain_leases.get(brain_id) is not lease
            or not owner.closed and owner.origin != (worker, root, lease, thread, binding)):
        raise ValueError("pending artifact learner lost its SAME original loaded Root/thread/lease")
    lease.assert_exclusive()
    return binding


def _pending_learning_error(owner):
    return InheritedArtifactLearningPending(owner)


def require_inherited_artifact_learning_entry(worker, root, params):
    """Fence lifecycle/mutation effects without blocking the original retry.

    A different request cannot retire or replace the Root behind this actual
    learner's beforeimage, Complete publication, or retained result. Only the
    same loaded serial learn_action_result input may reach its existing retry
    scope; this check itself never settles fate or reenters the learner.
    """
    owners = worker.__dict__.get("_native_imagination_learning")
    if owners is None: return
    if type(owners) is not dict: raise ValueError("artifact learner registry lost its actual Worker custody")
    for key, owner in owners.items():
        if type(key) is not tuple or len(key) != 2:
            raise ValueError("artifact learner registry has a foreign routing key")
        if key[0] != root.brain_id: continue
        binding = _require_pending_learning_origin(owner, worker, root, key)
        active = worker._active_request
        if (_LEARNING.get() is None and owner.phase != "learning"
                and type(active) is tuple and len(active) == 2 and active[0] == "learn_action_result"
                and binding[:3] == (params.get("evidenceId"), params.get("evidenceSha256"), params.get("executionId"))
                and binding[3] == _learning_request_digest(params)):
            continue  # rebind_request + retry_fate perform the actual original settlement.
        raise _pending_learning_error(owner)


def require_inherited_artifact_retirement(target):
    """Refuse direct brain/host close before touching a pending Source.

    Use the existing weak issued-learner registry plus its original Worker's
    live custody, not a saved flag. Completed actors no longer in that actual
    registry do not keep their former Root or private child shells alive.
    """
    for owner in _LEARNERS:
        worker_ref, root_ref, _lease_ref, _thread, binding, brain_id = owner._closed_origin
        root = root_ref()
        if root is None: continue
        matched = target is root or target is root.__dict__.get("_ultra_native_host")
        snapshot = owner.snapshot
        if not matched and snapshot is not None:
            from .ultra_connected_transaction import UltraConnectedSourceSnapshot
            if type(snapshot) is not UltraConnectedSourceSnapshot:
                raise ValueError("pending artifact participant retirement lost its original typed Source")
            # These are the actual original participant objects retained by
            # this Source, not child names supplied by caller/metadata.
            matched = any(target is current or target is current.__dict__.get("_ultra_native_host")
                for current, _host in snapshot.pairs)
        if not matched: continue
        worker = worker_ref()
        owners = None if worker is None else worker.__dict__.get("_native_imagination_learning")
        key = brain_id, binding[0]
        if type(owners) is not dict or owners.get(key) is not owner:
            if owner.closed and owner.phase == "handoff-retired": continue
            raise ValueError("pending artifact Source lost its actual original Worker custody")
        _require_pending_learning_origin(owner, worker, root, key)
        raise _pending_learning_error(owner)


@contextmanager
def inherited_artifact_source_publication(root, *, source_identity, transaction_id, content_sha, credit, final, media_cursor=None):
    owner = current_inherited_artifact_learning(root)
    if owner is None:
        yield; return
    with owner.publish_source(source_identity=source_identity, transaction_id=transaction_id,
            content_sha=content_sha, credit=credit, final=final, media_cursor=media_cursor):
        yield


@contextmanager
def inherited_artifact_mutation(root):
    owner = current_inherited_artifact_learning(root)
    if owner is None:
        yield; return
    with owner.mutation(): yield


def current_inherited_artifact_learning(root):
    value = _LEARNING.get()
    return value.require(root) if type(value) is _InheritedArtifactLearning and value in _LEARNERS and value.root is root else None


def bind_inherited_media_record(root, checkpoint, callback):
    """Only the real ingestion body, AFTER its current source/joint checks."""
    import inspect
    import sys
    from .brain import AdaptiveBrain
    owner = current_inherited_artifact_learning(root)
    if owner is None: return None
    frame = sys._getframe(1)
    try:
        if (frame.f_code is not inspect.unwrap(AdaptiveBrain.ingest).__code__ or frame.f_locals.get("self") is not root
                or frame.f_locals.get("checkpoint") is not checkpoint
                or frame.f_locals.get("record_cursor") != 1
                or frame.f_locals.get("inherited_consequence") is not owner
                or frame.f_locals.get("commit_inherited_media_window") is not callback
                or frame.f_locals.get("content_hash") != owner.publication.record["sha256"]):
            raise ValueError("media cursor has no actual current ingestion/source continuation")
    finally: del frame
    if owner.failed: raise ValueError("failed native effects cannot create media windows")
    value = owner.media_record
    if value is None:
        value = _InheritedMediaRecord(owner, checkpoint, callback)
    else:
        require_inherited_media_record(value)
        if value.scope is not None or value.pending is not None:
            raise RuntimeError("original media cursor still owns its previous writer/publication")
        saved = None if checkpoint is None else checkpoint.get("activeMediaWindow")
        if value.cursor is None and saved is not None and value.original_resume == inherited_media_cursor_sha256(saved):
            value._admit_cursor(saved)
            value.cursor = copy.deepcopy(saved)
            _MEDIA_IMAGES[value] = value.cursor, value.original_resume
        if ((value.cursor is None) != (saved is None) or saved is not None
                and inherited_media_cursor_sha256(value.cursor) != inherited_media_cursor_sha256(saved)):
            raise ValueError("original Root journal no longer matches its actual selected media frontier")
        value.callback = callback
        _MEDIA_DECODERS[value] = ({}, {})
        _MEDIA_CALLBACKS[value] = callback
        value.child_steps = int(owner.child.counters.get("training_steps", 0))
    if value.cursor is not None:
        from .ultra_action_outcome import restore_inherited_media_observation
        with owner.ensure_snapshot().protocol_admission():
            restore_inherited_media_observation(value, value.cursor["observedMedia"])
    return value


def inherited_artifact_media_owner(brain, path, kind, content_sha):
    value = _LEARNING.get()
    if type(value) is not _InheritedArtifactLearning or value not in _LEARNERS: return None
    value.require(value.root)
    if value.failed: raise ValueError("a failed native effect cannot claim successful media observations")
    record = value.publication.record
    embedded = record["modality"] == "video" and kind == "audio" and content_sha == record["sha256"] + ":embedded-audio"
    if (Path(path).absolute() != value.publication.path.absolute() or not embedded and (kind != record["modality"]
            or content_sha != record["sha256"])):
        raise ValueError("native artifact media ingestion changed its actual committed source")
    return value if brain is value.root or brain is value.child else None


def consume_original_failure_record(root, *, content_sha, ordinal):
    """A genuine parsed failure row feeds its original transition, not siblings.

    The original body was already authenticated before parsing. The normal
    ingestion cursor still counts/checks that real row; only its child-native
    outcome objective runs before the same Root cursor/Parent publication.
    """
    owner = current_inherited_artifact_learning(root)
    if owner is None or not owner.failed: return False
    owner.require(root)
    if content_sha != owner.binding[1] or ordinal != 1:
        raise ValueError("native failed consequence changed its exact single Main evidence row")
    return True


def require_original_consequence_boundary(brain):
    owner = _LEARNING.get()
    if type(owner) is not _InheritedArtifactLearning or owner not in _LEARNERS: return
    if brain is not owner.root and brain is not owner.child:
        raise ValueError("original native outcome cannot mutate an unused Root sibling")
    owner.require(owner.root)
    if brain is owner.child:
        cancelled = owner.root.__dict__.get("_learning_cancel_check")
        if cancelled is not None and cancelled():
            from .brain import ChatGenerationCancelled
            raise ChatGenerationCancelled("original-child consequence stopped at its actual neural boundary")


class InheritedArtifactObservation:
    def __init__(self, key, session, holder, observation):
        if key is not _KEY: raise TypeError("native artifact observation requires its actual file/session issuer")
        self.session, self.holder, self.brain, self.snapshot = session, holder, session.brain, session.source_snapshot
        self.identity = tuple(observation[name] for name in ("observationId", "brainId", "turnId", "neuralActionId", "executionId"))
        self.closed, self.reading = False, False
        self.byte_source = None
        _ISSUED.add(self)

    def require(self, brain, observation):
        if (self not in _ISSUED or self.closed or brain is not self.brain or self.session.brain is not brain
                or self.session.source_snapshot is not self.snapshot
                or tuple(observation[name] for name in ("observationId", "brainId", "turnId", "neuralActionId", "executionId")) != self.identity):
            raise ValueError("native artifact observation lost its exact original source/receipt")
        self.session._require(); self.holder.require_file()

    def close(self):
        if self.closed: return
        if self.reading: raise RuntimeError("native artifact observation cannot retire its active decoder")
        if self.byte_source is not None: self.byte_source.close(); self.byte_source = None
        self.closed = True
        self.session = self.holder = self.brain = self.snapshot = None


def bind_artifact_observation(session, observation, payload):
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .ultra_inherited_imagination_job import require_inherited_imagination_delivery
    if type(session) is not UltraInheritedExecutionSession:
        raise TypeError("native artifact observation needs the actual inherited source session")
    session._require()
    if payload.get("executionState") == "failed" or payload.get("outputPresent") is not True:
        return None  # Truthful failed attempt follows the existing JSON/clock route.
    pointer = payload.get("output")
    if (type(pointer) is not dict or set(pointer) != {"format", "version", "delivery"}
            or pointer["format"] != "omni-ultra-inherited-imagination-observation"
            or type(pointer["version"]) is not int or pointer["version"] != 1):
        raise ValueError("native imagination consequence needs its exact committed artifact data pointer")
    alias = session.aliases.get(observation["neuralActionId"])
    if alias is None: raise ValueError("native artifact observation has no actual original root alias")
    holder = require_inherited_imagination_delivery(session._imagination_artifact_authorities.get(alias["rootActionId"]))
    holder.require_file()
    if (pointer["delivery"] != holder.observation_target()
            or observation["executionId"] != holder.authorization_id
            or observation["brainId"] != session.brain.brain_id or observation["turnId"] != session.original_turn_id
            or observation["neuralActionId"] != holder.source_action_id
            or (observation["toolId"], observation["action"]) != ("modality.imagine", "generate")):
        raise ValueError("native artifact consequence differs from its actual source/authenticated execution/file")
    return InheritedArtifactObservation(_KEY, session, holder, observation)


def rebind_artifact_observation_frontier(session, inbox):
    """Bind unread SAME observations to their genuine newly restored CURRENT.

    This is only an accepted-old-snapshot -> actual new retained-snapshot
    transition after real cursor CAS/restore. A saved pointer alone, or a
    caller-selected replacement snapshot, cannot issue this transition.
    """
    from .ultra_connected_execution import UltraInheritedExecutionSession
    from .chat_tool_observation import ChatToolObservationInbox
    if (type(session) is not UltraInheritedExecutionSession or type(inbox) is not ChatToolObservationInbox
            or inbox.observation_authority is not session or inbox.brain_id != session.brain.brain_id
            or inbox.turn_id != session.original_turn_id or threading.get_ident() != session._lifetime_thread):
        raise TypeError("native observation rebind requires its actual current session/inbox")
    with inbox.lock:
        if not any(getattr(value, "native_imagination_source", None) is not None for value in inbox.pending):
            return  # No new binding or stricter schema on an ordinary-tool frontier.
    session._require()
    current = session.source_snapshot
    if current is None or current.closed or current.state != "retained" or session._call_depth != 1:
        raise RuntimeError("native observation rebind precedes its actual CURRENT cursor/source restore")
    saved = session.manifest["worker"].get("inbox")
    if (type(saved) is not dict or saved.get("brainId") != inbox.brain_id or saved.get("turnId") != inbox.turn_id
            or type(saved.get("pending")) is not list or type(saved.get("receipts")) is not dict):
        raise ValueError("native observation rebind has no exact saved CURRENT inbox frontier")
    with inbox.lock:
        if inbox.closed: raise RuntimeError("native observation rebind cannot reopen a closed inbox")
        for observation in inbox.pending:
            owner = getattr(observation, "native_imagination_source", None)
            if owner is None: continue  # Existing ordinary-tool path remains unchanged.
            if (type(owner) is not InheritedArtifactObservation or owner not in _ISSUED or owner.closed
                    or owner.session is not session or owner.brain is not session.brain or owner.reading
                    or owner.byte_source is not None
                    or tuple(observation[name] for name in ("observationId", "brainId", "turnId", "neuralActionId", "executionId")) != owner.identity):
                raise ValueError("native observation rebind lost its actual unread original owner")
            row = dict(observation)
            receipt = {name: value for name, value in row.items() if name != "payloadJson"}
            if (saved["receipts"].get(observation["observationId"]) != receipt
                    or sum(item == row for item in saved["pending"]) != 1):
                raise ValueError("native observation is not the exact original pending CURRENT receipt/bytes")
            owner.holder.require_file()
            if owner.snapshot is current:
                owner.require(session.brain, observation)
                continue  # Fixed same-owner ACK, never a new grant or read.
            if owner.snapshot is None or not owner.snapshot.closed or owner.snapshot.state != "accepted":
                raise RuntimeError("native observation cannot rebind an unaccepted or still-live source")
            # No await, quota callback, decode, model operation or allocation
            # between the exact old/new source checks and this sole binding.
            previous = owner.snapshot
            owner.snapshot = current
            try: owner.require(session.brain, observation)
            except BaseException:
                owner.snapshot = previous  # Preserve the exact old holder on a refused transition.
                raise


class _ArtifactBytes:
    """Independent readonly FD adapter for existing bounded media decoders."""
    def __init__(self, owner):
        from .web_image_observation import _BorrowedReader
        self.owner, self.path, self._file = owner, owner.holder.source_path, None
        owner.byte_source = self  # Actual FD custody before first open/stat can fail.
        self.block = SimpleNamespace(mime_type=owner.holder.record["mimeType"], decoded_bytes=owner.holder.before[2])
        self.identity = owner.holder.before
        self._file = os.fdopen(os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)), "rb", buffering=0)
        self.handle = _BorrowedReader(self._file)
        self.verify_path()

    def verify_path(self):
        self.owner.holder.require_file()
        key = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        if (self.path.is_symlink() or key(self.path.lstat()) != self.identity
                or key(os.fstat(self._file.fileno())) != self.identity):
            raise ValueError("native artifact bytes changed before/during real perception")
        return self.path

    def ensure_path(self): return self.verify_path()

    def close(self):
        if self._file is not None: self._file.close(); self._file = None


def _artifact_video_windows(brain, source, receipt):
    windows = brain._iter_video_windows(str(source.ensure_path()))
    try:
        for tensor, frames in windows:
            receipt["decodedWindows"] += 1; receipt["sourceFrames"] += frames
            # Upload training uses fixed-sized batches; observing an actual
            # generated clip must not treat that batch padding as real motion.
            yield tensor[:, :, :frames], float(frames)
    finally:
        windows.close()


@contextmanager
def perceive_artifact(brain, observation, *, cancelled=lambda: False):
    """Existing image/audio/video decoders + SAME source sensory modules."""
    import torch
    from torch.nn import functional as F
    from .parameter_diagnostics import native_parameter_read_only
    from .native_sensory_feedback import perceive_native
    from .mcp_sampling_media import _image_windows, _audio_windows
    owner = getattr(observation, "native_imagination_source", None)
    if type(owner) is not InheritedArtifactObservation or owner not in _ISSUED:
        raise TypeError("media pointer has no actual privately issued source observation")
    owner.require(brain, observation)
    if owner.reading or threading.get_ident() != owner.session._lifetime_thread:
        raise RuntimeError("native artifact perception requires its actual original neural boundary")
    owner.reading = True
    source, windows = None, None
    modes = []
    try:
        modality = owner.holder.record["modality"]
        count = sum(1 for _module in brain.modalities.modules())
        with owner.snapshot.protocol_admission():
            lease = brain.resource_policy.reserve_ram(262144 + count * 256 + brain.config.vsa_dim * 64,
                "native inherited artifact exact sensory/metadata window")
        with lease, owner.snapshot.mutation(), ExitStack() as held:
            owner.snapshot.participant(brain).require(brain)
            owner.require(brain, observation)
            modes = [(module, module.training) for module in brain.modalities.modules()]
            brain.modalities.eval()
            held.enter_context(torch.no_grad()); held.enter_context(native_parameter_read_only())
            pager = getattr(brain, "working_attention_pager", None)
            if pager is not None: held.enter_context(pager.activate(cancelled))
            source = _ArtifactBytes(owner)
            receipt = {"format": "omni-ultra-inherited-artifact-perception", "version": 1,
                "sourceBrainId": brain.brain_id, "sourceActionId": owner.holder.source_action_id,
                "rootActionId": owner.holder.root_action_id, "artifactSha256": owner.holder.artifact_sha,
                "sourceBytes": owner.holder.before[2], "decodedWindows": 0, "sourceFrames": 0,
                "wholeInputTraversed": False, "nativeSensory": False, "rawSourceTextInjected": False}
            if modality == "image": windows = _image_windows(brain, source, receipt, cancelled)
            elif modality == "audio": windows = _audio_windows(brain, source, receipt, cancelled)
            else: windows = _artifact_video_windows(brain, source, receipt)
            total, correction = torch.zeros(brain.config.vsa_dim), torch.zeros(brain.config.vsa_dim)
            for index, (tensor, weight) in enumerate(windows):
                if cancelled(): raise InterruptedError("native artifact perception stopped at its actual window")
                source.verify_path(); owner.require(brain, observation)
                with brain.resource_policy.reserve_ram(tensor.numel() * tensor.element_size() * 8
                        + brain.config.idea_dim * 128 + brain.config.vsa_dim * 64 + 131072,
                        "native inherited artifact same-source encoder activity"):
                    source.verify_path()
                    embedding = perceive_native(brain, modality, tensor, live_sequence=modality == "video")
                    vector = brain._sensory_substrate_vector(embedding, modality, owner.holder.artifact_sha)
                    position = brain.memory.space.symbol("imagination-artifact-window:%d" % index)
                    increment = brain.memory.space.permute(brain.memory.space.bind(vector, position), index + 1) * max(1e-6, float(weight)) - correction
                    updated = total + increment; correction = (updated - total) - increment; total = updated
            source.verify_path(); owner.require(brain, observation)
            if receipt["decodedWindows"] < 1 or not bool(torch.isfinite(total).all()) or float(total.norm()) <= 1e-8:
                raise ValueError("native artifact has no completely traversed actual sensory observation")
            receipt.update(wholeInputTraversed=True, nativeSensory=True)
            yield F.normalize(total.reshape(1, -1), dim=-1)[0], receipt
    finally:
        try:
            if windows is not None: windows.close()
        finally:
            try:
                if owner.byte_source is not None: owner.byte_source.close(); owner.byte_source = None
            finally:
                for module, mode in modes: module.training = mode
                owner.reading = False


def actual_artifact_observation(value):
    owner = getattr(value, "native_imagination_source", None)
    return type(owner) is InheritedArtifactObservation and owner in _ISSUED and not owner.closed


__all__ = ["bind_artifact_observation", "rebind_artifact_observation_frontier", "perceive_artifact", "actual_artifact_observation"]
