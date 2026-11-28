"""Full protected format-9 paired geometry evaluation, not promotion.

Both arms use their own real joined decoder/cortex and the stock token,
reconstruction and typed tool losses. Only the original mounted owner can
read the registered data or pay for evaluation/temporary score records.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
import tempfile

import torch

from .paired_geometry_statistics import PairedLossWriter


_OBJECTIVES = ("language-prediction", "modality-reconstruction", "typed-tool-prediction")


@dataclass(frozen=True, slots=True)
class ConnectedMiniNapRegisteredEvaluation:
    root_sha256: str
    architecture_sha256: str
    benchmark_sha256: str
    development_sha256: str
    original_parameter_sha256: str
    teacher_parameter_sha256: str
    capture_sha256: str
    original: dict
    teacher: dict
    original_paired_score_sha256: str
    teacher_paired_score_sha256: str
    statistics: dict
    promotion_authorized: bool = False


def _evaluation_digest(result):
    return sha256(json.dumps(asdict(result), sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


class MiniConnectedNapEvaluationNotImproved(ValueError):
    """The real paired evaluator finished but did not meet stock acceptance."""


def _require_positive_evaluation(teacher, result):
    if type(result) is not ConnectedMiniNapRegisteredEvaluation:
        raise ValueError("Connected Mini candidate requires the complete registered paired evaluator")
    issued = teacher._lifetime.final_evaluation
    # The dictionaries are useful diagnostics, not editable promotion proof.
    if issued is None or issued[0] is not result or issued[1] != _evaluation_digest(result):
        raise ValueError("Connected Mini candidate needs the actual unchanged issued result")
    _require_positive_geometry(result.original, result.teacher, result.statistics)
    return issued[1]


def _require_positive_geometry(before, after, stats):
    groups = {"token", "modality", "tool"}
    if (stats["passed"] is not True or stats["allRegisteredPairs"] is not True
            or stats["preservationPassed"] is not True or not stats["supportedObjectiveDomains"]
            or set(stats["domains"]) != groups or any(stats["domains"][group]["nonRegression"] is not True for group in groups)
            or any(report["resources"]["withinSelectedEnvelope"] is not True for report in (before, after))
            or any(report[group]["heldOut"] is not True or report[group]["trainingOverlapCount"] != 0
                for report in (before, after) for group in groups)
            or any(type(report[group]["loss"]) not in (int, float) or not math.isfinite(report[group]["loss"])
                or report[group]["loss"] < 0 or type(report[group]["examples"]) is not int or report[group]["examples"] < 1
                for report in (before, after) for group in groups)
            or any((before[group]["sourceSha256"], before[group]["examples"]) != (after[group]["sourceSha256"], after[group]["examples"])
                for group in groups)
            or any(after[group]["loss"] > before[group]["loss"] + 1e-12 * max(1., abs(before[group]["loss"])) for group in groups)):
        raise MiniConnectedNapEvaluationNotImproved("Connected Mini candidate did not achieve preserved, statistically supported paired improvement")


class _ExistingCodec:
    """Capture an already-selected runtime once, for both paired arms."""
    def __init__(self, brain_id, stopped):
        from codec_gateway import _SCOPE, CodecRuntimeGateway

        self.brain_id, self.stopped, self.selection = brain_id, stopped, None
        scope = _SCOPE.get()
        if scope is not None and type(scope[0]) is CodecRuntimeGateway and scope[1].brain_id == brain_id:
            gateway, owner, cancelled = scope
            with gateway.condition:
                if gateway.selected_path:
                    self.selection = (gateway, owner, cancelled, deepcopy(gateway.selected_configuration),
                        gateway.selected_path, gateway.selected_identity)

    @contextmanager
    def lease(self, purpose):
        from codec_gateway import CodecRuntimeUnavailable

        if self.selection is None:
            raise CodecRuntimeUnavailable("private registered evaluation cannot provision or borrow a codec")
        gateway, owner, cancelled, configuration, path, identity = self.selection
        if gateway.current_owner() is not owner:
            raise CodecRuntimeUnavailable("private registered evaluation lost its original codec owner")
        with gateway.pinned_scope(owner, lambda: cancelled() or self.stopped(), configuration), \
                gateway.lease(self.brain_id, purpose) as executable:
            if executable != path or gateway.selected_identity != identity:
                raise CodecRuntimeUnavailable("private registered evaluation cannot switch codecs between paired arms")
            yield executable


class _Format9GeometryReadout:
    """Stock evaluator's interfaces with no brain facade or writable app data."""
    def __init__(self, original, decoder, cortex, training_window, stopped, codec):
        from .mini_connected_cortex import MiniConnectedCortex
        from .mini_connected_decoder import MiniConnectedDecoder
        from .offload import ResourcePolicy
        from .tokenizer import ByteTokenizer

        payer = original.resource_policy
        if (type(decoder) is not MiniConnectedDecoder or type(cortex) is not MiniConnectedCortex
                or cortex._decoder() is not decoder or type(payer) is not ResourcePolicy
                or cortex._policy is not payer or decoder._working_pager().resource_policy is not payer
                or decoder.modalities.connected_decoder is not decoder
                or tuple(region.identity for region in decoder.regions) != tuple(region.identity for region in original.decoder.regions)):
            raise ValueError("Connected Mini final evaluation requires its actual paired native regions and CPU payer")
        cortex._require()
        self.brain_id, self.engine_path, self.resource_policy = original.brain_id, original.engine_path, payer
        self.decoder, self.config, self.cortex = decoder, decoder.config, cortex
        self.memory, self.modalities = decoder.mini_memory, decoder.modalities
        self.memory_bridge, self.idea_adapter = cortex.memory_bridge, cortex.idea_adapter
        self.device, self.tokenizer = torch.device("cpu"), ByteTokenizer()
        self._runtime_training_max_seq_len, self._learning_cancel_check = training_window, stopped
        self._codec = codec

    def _trainable_modules(self):
        # The actual Mini controller's other roots are borrowed bound
        # methods. The owning modules are already inside the decoder; the
        # real modality hub is a separate root, not a duplicate model.
        return self.decoder, self.modalities

    def parameter_checksum(self):
        return self.cortex.learned_checksum()

    def _idea_model_vector(self, vector):
        from .brain import AdaptiveBrain
        return AdaptiveBrain._idea_model_vector(self, vector)

    @staticmethod
    def _tool_action_input_schema(schema, action):
        from .brain import AdaptiveBrain
        return AdaptiveBrain._tool_action_input_schema(schema, action)

    def _decode_image(self, path):
        from PIL import Image
        from .brain import AdaptiveBrain

        with self.resource_policy.reserve_ram(2 * 1024 * 1024 + 65536, "Connected Mini final image header"):
            with Image.open(path) as header:
                pixels = header.width * header.height
                if not 0 < pixels < (1 << 48):
                    raise ValueError("Connected Mini registered image has invalid native extent")
        side = int(self.config.image_size)
        with self.resource_policy.reserve_ram(65536 + 16 * pixels + 128 * side * side, "Connected Mini final image decode"):
            return AdaptiveBrain._decode_image(self, path)

    @staticmethod
    def _pcm_mono_values(raw, sample_width, channels):
        from .brain import AdaptiveBrain
        return AdaptiveBrain._pcm_mono_values(raw, sample_width, channels)

    def _bounded_audio_target(self, values):
        from .brain import AdaptiveBrain
        return AdaptiveBrain._bounded_audio_target(self, values)

    def _iter_audio_windows(self, path):
        from .brain import AdaptiveBrain
        with self.resource_policy.reserve_ram(65536 + 128 * int(self.config.audio_samples), "Connected Mini final audio window"):
            yield from AdaptiveBrain._iter_audio_windows(self, path)

    def _video_window_tensor(self, frames):
        from .brain import AdaptiveBrain
        return AdaptiveBrain._video_window_tensor(self, frames)

    def _iter_video_windows(self, path):
        from .brain import AdaptiveBrain
        side, frames = int(self.config.image_size), int(self.config.video_frames)
        with self.resource_policy.reserve_ram(65536 + 128 * side * side * frames, "Connected Mini final video window"):
            yield from AdaptiveBrain._iter_video_windows(self, path)

    @contextmanager
    def _video_runtime_executable(self, purpose):
        with self._codec.lease(purpose) as executable:
            yield executable


class _PrivatePairedLossWriter(PairedLossWriter):
    def abort(self):
        # The owner below retires both possible pathnames by exact inode.
        # An aborted scorer itself has no permission to remove a replacement.
        if not self.stream.closed:
            self.stream.close()


class _OwnedPairedScores:
    """Temporarily retain real stock score files under their original leases."""
    def __init__(self, engine, payer):
        self.root = Path(tempfile.mkdtemp(prefix=".mini-connected-nap-pairs-", dir=engine))
        info = self.root.lstat()
        self.identity = info.st_dev, info.st_ino
        self.payer, self.writers = payer, {}
        self.closed = False

    def _require_directory(self):
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self.identity or self.root.resolve(strict=True) != self.root:
            raise RuntimeError("Connected Mini paired evaluation lost its original scratch owner")

    def create(self, path, payer, count):
        path = Path(path)
        self._require_directory()
        if (self.closed or payer is not self.payer or path.parent != self.root or path.name not in {"original.jsonl", "teacher.jsonl"}
                or path in self.writers or os.path.lexists(path)):
            raise ValueError("Connected Mini evaluation cannot borrow another paired-score writer")
        writer = _PrivatePairedLossWriter(path, payer, count)
        self.writers[path] = writer, None
        value = os.fstat(writer.stream.fileno())
        self.writers[path] = writer, (value.st_dev, value.st_ino)
        return writer

    def close(self):
        if self.closed:
            return
        self._require_directory()
        for path, (writer, identity) in tuple(self.writers.items()):
            if not writer.stream.closed:
                writer.stream.close()
            for candidate in (writer.stage, path):
                try:
                    value = candidate.lstat()
                except FileNotFoundError:
                    continue
                if (candidate.parent != self.root or not stat.S_ISREG(value.st_mode) or value.st_nlink != 1
                        or (value.st_dev, value.st_ino) != identity):
                    raise RuntimeError("Connected Mini paired evaluation cannot retire an unowned score file")
                candidate.unlink()
            writer.lease.release()
            del self.writers[path]
        self.root.rmdir()
        self.closed = True


def _score(arm, *, original, manifest, excluded, stopped, path, writer):
    from .acceleration import acceleration_scope
    from .geometry_holdout_evaluation import evaluate_isolated_geometry_holdouts
    from .mini_connected_cpu_acceleration import _private_rotary_tables
    from .model import RotaryEmbedding
    from .nap_sampling import _private_read

    rotations = tuple(node for node in arm.decoder.modules() if type(node) is RotaryEmbedding)
    config, payer = arm.config, arm.resource_policy
    # Reserve the returned transient target/reconstruction across each stock
    # loss. Native per-op and codec window admissions remain in force.
    side, frames, samples = int(config.image_size), int(config.video_frames), int(config.audio_samples)
    amount = 2 * 65536 + 128 * max(side * side, frames * side * side, samples)
    with payer.reserve_ram(amount, "Connected Mini registered geometry live targets"), acceleration_scope(False), \
            _private_read(arm), _private_rotary_tables(rotations), arm.decoder._working_pager().activate(cancelled=stopped):
        return evaluate_isolated_geometry_holdouts(arm, excluded_text_sha256=excluded,
            expected_benchmark_sha256=manifest["benchmarkSha256"], registered_manifest=manifest, cancelled=stopped,
            score_path=path, _source_owner=original, _writer_factory=writer)


def evaluate_mini_connected_nap_final(teacher):
    """Run the full stock paired benchmark on the actual frozen private arm."""
    from .mini_connected_nap_evaluation import _open_nap_evidence
    from .mini_connected_nap_teacher import ConnectedMiniNapTeacher
    from .mini_connected_nap_transfer import ConnectedMiniNapTransferCandidate
    from .nap_development import _protected
    from .paired_geometry_statistics import paired_improvement_statistics

    if type(teacher) not in (ConnectedMiniNapTeacher, ConnectedMiniNapTransferCandidate):
        raise ValueError("Connected Mini final evaluation requires its actual frozen private arm")
    lifetime = teacher._lifetime
    if lifetime.training_hashes is None:
        raise ValueError("Connected Mini final evaluation needs the actual objective text capture")
    with teacher._read():
        lifetime.final_evaluation = None
        brain, request = lifetime.brain, lifetime.mount.request
        payer, stopped = brain.resource_policy, lifetime.stopped
        lifetime.require_parent(verify_parameters=True)
        with _open_nap_evidence(request.storage, brain.brain_id, payer,
                expected_root_sha256=lifetime.root_sha256, cancelled=stopped, brain=brain,
                excluded_text_sha256=lifetime.training_hashes) as evidence:
            if evidence is None:
                raise ValueError("Connected Mini final evaluation requires its actual selected heldout registration")
            manifest = evidence.geometry
            if type(teacher) is ConnectedMiniNapTransferCandidate and (
                    teacher.receipt.benchmark_sha256 != manifest["benchmarkSha256"]
                    or teacher.receipt.development_sha256 != evidence.development["developmentSha256"]):
                raise ValueError("Connected Mini final evaluation changed the learner's exact registered split")
            with _protected(Path(manifest["root"]), payer, stopped, registered_geometry=manifest) as (benchmark, protected):
                if benchmark != manifest["benchmarkSha256"] or lifetime.training_hashes.intersection(protected):
                    raise ValueError("Connected Mini final evidence overlaps the actual teacher source observation")
            codec = _ExistingCodec(brain.brain_id, stopped)
            original = _Format9GeometryReadout(brain, brain.decoder, brain._mini_connected_cortex, lifetime.training_window, stopped, codec)
            candidate = _Format9GeometryReadout(brain, lifetime.checkpoint.decoder, lifetime.cortex, lifetime.training_window, stopped, codec)
            dimensions = ("max_seq_len", "vocab_size", "image_size", "audio_samples", "video_frames", "image_enabled", "audio_enabled", "video_enabled")
            if (original.decoder is candidate.decoder or original.modalities is candidate.modalities
                    or any(getattr(original.config, name) != getattr(candidate.config, name) for name in dimensions)):
                raise ValueError("Connected Mini paired evaluator cannot substitute graph or codec geometry")
            scratch = _OwnedPairedScores(brain.engine_path, payer)
            retire = scratch.close
            lifetime.cleanup.append(retire)
            try:
                left_path, right_path = scratch.root / "original.jsonl", scratch.root / "teacher.jsonl"
                before = _score(original, original=brain, manifest=manifest, excluded=lifetime.training_hashes,
                    stopped=stopped, path=left_path, writer=scratch.create)
                lifetime.require_parent(verify_parameters=True)
                after = _score(candidate, original=brain, manifest=manifest, excluded=lifetime.training_hashes,
                    stopped=stopped, path=right_path, writer=scratch.create)
                left, right = before.pop("pairedScores"), after.pop("pairedScores")
                for report in (before, after):
                    if (report["benchmarkSha256"] != benchmark or any(report[group]["sourceSha256"] != picked["sourceSha256"]
                            or report[group]["examples"] != picked["examples"] or report[group]["heldOut"] is not True
                            or report[group]["trainingOverlapCount"] != 0 for group, picked in manifest["categories"].items())):
                        raise RuntimeError("Connected Mini final evaluation omitted actual registered source records")
                if stopped():
                    raise InterruptedError("Connected Mini final pair evaluation stopped")
                with payer.reserve_ram(4 * 1024 * 1024, "Connected Mini stock paired geometry statistics"):
                    statistics = paired_improvement_statistics(left_path, right_path, left, right, objectives=_OBJECTIVES)
                lifetime.require_parent(verify_parameters=True)
                lifetime.require_frozen()
                receipt = teacher.receipt
                result = ConnectedMiniNapRegisteredEvaluation(evidence.root_sha256, evidence.architecture_sha256,
                    benchmark, evidence.development["developmentSha256"], receipt.original_parameter_sha256,
                    receipt.adapted_parameter_sha256, receipt.capture_sha256, before, after,
                    left["sha256"], right["sha256"], statistics)
            finally:
                retire()
                if lifetime.cleanup[-1] is not retire:
                    raise RuntimeError("Connected Mini paired evaluator lost its private retirement order")
                lifetime.cleanup.pop()
    # _open_nap_evidence and _read have now both acknowledged their final
    # data/owner rechecks; an exception in retirement cannot issue a receipt.
    lifetime.final_evaluation = result, _evaluation_digest(result)
    return result
