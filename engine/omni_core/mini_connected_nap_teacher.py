"""One private, source-adapted Connected Mini teacher observation.

Reopen the exact same saved native generation under the original CPU payer.
Only the stock Nap fast group adapts to the issued factor derivatives. The
frozen teacher serves genuine stock Nap samples/logits, never Chat, a new
installation, mutation of the original, or promotion evidence.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import tempfile
from threading import get_ident

import torch

from .generation_invocation import current_generation_invocation
from .mini_connected_learning import _joined_qat, _mounted_graph
from .mini_connected_nap import (ConnectedMiniNapCapture, _DIGEST, _private_activity,
    _capture_text_hashes, _require_issued_capture, _require_nap_source, _targets, _text_hashes)
from .mini_native_linear import MiniNativeLinear
from .nap_core_targets import _build_nap_groups, validate_nap_update_intervals
from .nap_gradients import NapGradientRecord
from .nap_sampling import NapSample, _policy_source_in_eval, sample_same_brain


_RETIREMENTS = {}


@dataclass(frozen=True, slots=True)
class ConnectedMiniNapTeacherReceipt:
    brain_id: str
    original_root_sha256: str
    original_parameter_sha256: str
    adapted_parameter_sha256: str
    capture_sha256: str
    loss: float
    terms: int
    fast_owners: tuple[str, ...]
    changed_owners: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ConnectedMiniNapValidation:
    original_root_sha256: str
    original_parameter_sha256: str
    teacher_parameter_sha256: str
    capture_sha256: str
    validation_texts_sha256: str
    examples: int
    original_loss: float
    teacher_loss: float
    outcome: str
    registered_final_holdout: bool = False
    promotion_authorized: bool = False


@dataclass(frozen=True, slots=True)
class ConnectedMiniNapRegisteredTokenEvaluation:
    root_sha256: str
    benchmark_sha256: str
    token_source_sha256: str
    original_parameter_sha256: str
    teacher_parameter_sha256: str
    capture_sha256: str
    records: int
    target_tokens: int
    original_loss: float
    teacher_loss: float
    teacher_wins: int
    teacher_regressions: int
    ties: int
    modality_evaluated: bool = False
    tool_evaluated: bool = False
    promotion_authorized: bool = False


@dataclass(frozen=True, slots=True)
class _OriginalNapBinding:
    root_sha256: str
    parameter_sha256: str
    architecture_sha256: str


class _Readout:
    """A real private decoder with only the stock sampler's required roles."""
    def __init__(self, decoder, payer, training_window):
        from .tokenizer import ByteTokenizer

        self.decoder, self.resource_policy = decoder, payer
        self.config, self.device = decoder.config, torch.device("cpu")
        self.tokenizer = ByteTokenizer()
        self._runtime_training_max_seq_len = training_window

    def _trainable_modules(self):
        return (self.decoder,)


class _RegisteredTokenReadout(_Readout):
    def __init__(self, decoder, cortex, payer, training_window):
        super().__init__(decoder, payer, training_window)
        self.memory, self.memory_bridge, self.idea_adapter = decoder.mini_memory, cortex.memory_bridge, cortex.idea_adapter

    def condition(self, text):
        from .brain import AdaptiveBrain

        return AdaptiveBrain._idea_model_vector(self, self.memory.vector_for_text(text)).detach().reshape(1, -1).to(self.device)


def _registered_token_record(arm, text, totals, check):
    from .architecture_migration import preserve_runtime_rng
    from .geometry_holdout_evaluation import _token_loss_windows
    from .nap_sampling import _private_read

    total, tokens = 0., 0
    with preserve_runtime_rng(arm.device), _private_read(arm):
        vector = arm.condition(text)
        for loss, count in _token_loss_windows(arm, text, vector, check):
            if count < 1 or not math.isfinite(loss) or loss < 0:
                raise ValueError("Connected Mini registered token evaluation has an incomplete or nonfinite native token loss")
            weighted = loss * count
            total += weighted; tokens += count
            # Maintain the stock within-category accumulation in exactly
            # the order the original conditioned token windows were visited.
            totals[0] += weighted; totals[1] += count
    if tokens < 1 or not math.isfinite(total):
        raise ValueError("Connected Mini registered token record produced no actual targets")
    return total / tokens, tokens


class _TeacherLifetime:
    def __init__(self, brain, mount, hosts, operation_id, capture, stopped):
        self.brain, self.mount, self.hosts, self.operation_id = brain, mount, hosts, operation_id
        self.root_sha256, self.before = capture.root_sha256, capture.parameter_sha256
        self.architecture_sha256, self.stopped = capture.architecture_sha256, stopped
        self.thread, self.live, self.reading = get_ident(), True, False
        self.cleanup = []
        self.checkpoint = self.cortex = self.readout = self.receipt = None
        self.work_directory = self.work_identity = None
        self.final_evaluation = None
        self.issued_learner, self.candidate_stage_attempted = None, False
        self.training_hashes = None
        self.training_window = getattr(brain, "_runtime_training_max_seq_len", brain.config.max_seq_len)

    def peer(self):
        self.require_parent(verify_parameters=True)
        return _TeacherLifetime(self.brain, self.mount, self.hosts, self.operation_id,
            _OriginalNapBinding(self.root_sha256, self.before, self.architecture_sha256), self.stopped)

    def require_parent(self, *, verify_parameters=False, stopping=True):
        if not self.live or self.thread != get_ident():
            raise RuntimeError("Connected Mini Nap teacher lost its original private writer")
        architecture = _require_nap_source(self.brain, self.mount, self.hosts, self.root_sha256,
            self.operation_id, self.stopped if stopping else lambda: False)
        if (architecture["sha256"] != self.architecture_sha256
                or verify_parameters and self.brain.parameter_checksum() != self.before):
            raise ValueError("Connected Mini Nap teacher lost its exact original learned brain")
        return architecture

    def require_frozen(self, *, stopping=True):
        self.require_parent(stopping=stopping)
        if self.receipt is None or self.cortex.learned_checksum() != self.receipt.adapted_parameter_sha256:
            raise RuntimeError("Connected Mini Nap frozen teacher changed its actual learned owners")

    def close(self):
        if self.thread != get_ident() or self.reading:
            error = RuntimeError("Connected Mini Nap teacher retirement needs its original idle writer")
            _RETIREMENTS[id(self)] = self
            error.retirement_owner = self
            raise error
        self.live = False
        try:
            while self.cleanup:
                self.cleanup[-1]()
                self.cleanup.pop()
        except BaseException as error:
            _RETIREMENTS[id(self)] = self
            error.retirement_owner = self
            raise
        self.readout = self.cortex = self.checkpoint = self.brain = self.mount = self.hosts = None
        self.work_directory = self.work_identity = None
        self.final_evaluation = None
        self.issued_learner = None
        _RETIREMENTS.pop(id(self), None)


class ConnectedMiniNapTeacher:
    """Frozen teacher read operations. The private decoder is never yielded."""
    def __init__(self, lifetime):
        self._lifetime = lifetime

    @property
    def receipt(self):
        return self._lifetime.receipt

    @contextmanager
    def _read(self):
        lifetime = self._lifetime
        if lifetime.reading or current_generation_invocation() is not None:
            raise RuntimeError("Connected Mini Nap teacher cannot join another active generation")
        lifetime.require_frozen()
        lifetime.reading = True
        try:
            yield lifetime.readout
            lifetime.require_frozen()
        finally:
            lifetime.reading = False

    def sample(self, prompt_tokens, *, max_new_tokens, seed, temperature):
        with self._read() as teacher:
            return sample_same_brain(teacher, prompt_tokens, max_new_tokens=max_new_tokens,
                seed=seed, temperature=temperature, cancelled=self._lifetime.stopped)

    @contextmanager
    def logits(self, sample):
        """Stock detached teacher distributions for a real bounded Nap sample."""
        from .nap import _teacher_logits

        with self._read() as teacher:
            if (type(sample) is not NapSample or type(sample.prompt_tokens) is not tuple
                    or type(sample.completion_tokens) is not tuple or not sample.prompt_tokens or not sample.completion_tokens
                    or len(sample.prompt_tokens) + len(sample.completion_tokens) > teacher.config.max_seq_len
                    or type(sample.policy_source_sha256) is not str or not _DIGEST.fullmatch(sample.policy_source_sha256)
                    or any(type(token) is not int or not 0 <= token < teacher.config.vocab_size
                           for tokens in (sample.prompt_tokens, sample.completion_tokens) for token in tokens)):
                raise ValueError("Connected Mini Nap teacher needs an exact bounded same-vocabulary sample")
            # Stock helper leaves its private no-grad decoder frame before
            # yielding the charged, detached rows to the student.
            with _teacher_logits(teacher, sample, self._lifetime.stopped) as rows:
                yield rows

    def evaluate(self, texts):
        """Same stock causal loss on explicit hash-disjoint validation texts.

        This evaluates what was supplied. It cannot substitute for the
        installed independent token/modality/tool promotion benchmark.
        """
        from .architecture_migration import preserve_runtime_rng
        from .nap import _development_loss

        lifetime = self._lifetime
        if lifetime.training_hashes is None or type(texts) is not tuple or not texts:
            raise ValueError("Connected Mini Nap comparison needs an actual text capture and explicit disjoint validation texts")
        with self._read() as teacher, lifetime.brain.resource_policy.reserve_ram(8 * 65536 + len(texts) * 1024,
                "Connected Mini paired literal Nap validation custody"):
            brain = lifetime.brain
            lifetime.require_parent(verify_parameters=True)
            hashes = _text_hashes(brain, texts, lifetime.stopped)
            if lifetime.training_hashes.intersection(hashes):
                raise ValueError("Connected Mini Nap validation text overlaps actual teacher training material")
            original = _Readout(brain.decoder, brain.resource_policy, lifetime.training_window)
            with preserve_runtime_rng(original.device):
                baseline = _development_loss(original, texts, lifetime.stopped, source_owner=brain)
            lifetime.require_frozen()
            with preserve_runtime_rng(teacher.device):
                adapted = _development_loss(teacher, texts, lifetime.stopped, source_owner=brain)
            lifetime.require_parent(verify_parameters=True)
            if _text_hashes(brain, texts, lifetime.stopped) != hashes:
                raise ValueError("Connected Mini Nap paired validation source changed")
            seal = sha256(b"omni-connected-mini-nap-explicit-validation-1\0")
            for value in hashes:
                seal.update(value.encode("ascii"))
            receipt = self.receipt
            outcome = "teacher-improved" if adapted < baseline else "teacher-regressed" if adapted > baseline else "tied"
            return ConnectedMiniNapValidation(receipt.original_root_sha256, receipt.original_parameter_sha256,
                receipt.adapted_parameter_sha256, receipt.capture_sha256, seal.hexdigest(), len(hashes), baseline, adapted, outcome)

    def evaluate_registered_token_holdouts(self):
        """One actual registered final arm; never a complete Nap promotion."""
        from .mini_connected_nap_evaluation import _open_nap_evidence
        from .nap_development import _protected, _record, _rows
        from .offload import NeuralStateResourcePause
        from .registered_geometry_holdouts import _registered_file
        from .unlearning_fence import reject_source, require_brain_source_fence
        from .unlearning_replay import literal_span_matcher

        lifetime = self._lifetime
        if lifetime.training_hashes is None:
            raise ValueError("Registered Connected Mini evaluation needs the actual objective text capture")
        with self._read():
            brain = lifetime.brain
            allows = literal_span_matcher(brain, require_brain_source_fence(brain), cancelled=lifetime.stopped)
            payer, request = brain.resource_policy, lifetime.mount.request
            lifetime.require_parent(verify_parameters=True)
            with _open_nap_evidence(request.storage, brain.brain_id, payer, expected_root_sha256=lifetime.root_sha256,
                    cancelled=lifetime.stopped, brain=brain, excluded_text_sha256=lifetime.training_hashes) as evidence:
                if evidence is None:
                    raise ValueError("Connected Mini has no actual Root-selected protected Nap registrations")
                scope = Path(evidence.geometry["root"])
                with _protected(scope, payer, lifetime.stopped, registered_geometry=evidence.geometry) as (benchmark, protected):
                    if benchmark != evidence.geometry["benchmarkSha256"] or lifetime.training_hashes.intersection(protected):
                        raise ValueError("Connected Mini actual teacher sources overlap the registered final evidence")
                original = _RegisteredTokenReadout(brain.decoder, brain._mini_connected_cortex, payer, lifetime.training_window)
                teacher = _RegisteredTokenReadout(lifetime.checkpoint.decoder, lifetime.cortex, payer, lifetime.training_window)
                token = evidence.geometry["categories"]["token"]
                before, after = [0., 0], [0., 0]
                records, wins, regressions, ties = 0, 0, 0, 0
                def check():
                    if lifetime.stopped():
                        raise InterruptedError("Connected Mini registered token evaluation stopped")
                    status = payer.status()
                    if status.get("memoryPressure") or status.get("diskPressure"):
                        raise NeuralStateResourcePause("Connected Mini registered token evaluation paused at its existing envelope", status)

                with payer.reserve_ram(2 * 65536 + 320 * token["examples"], "Connected Mini registered paired token evidence"):
                    seen = set()
                    for entry in token["files"]:
                        check()
                        reject_source(brain, hashes=(entry["sha256"],))
                        rows = _rows(_registered_file(scope, entry["path"]), payer, lifetime.stopped)
                        in_file = 0
                        try:
                            for row in rows:
                                check()
                                text, fingerprint = _record(row)
                                if fingerprint in seen or fingerprint in lifetime.training_hashes:
                                    raise ValueError("Connected Mini registered token data duplicates or overlaps its actual training")
                                reject_source(brain, hashes=(fingerprint,))
                                if allows is not None and not allows(text):
                                    raise ValueError("Connected Mini registered evidence is excluded by an active forgetting request")
                                seen.add(fingerprint)
                                left, a_tokens = _registered_token_record(original, text, before, check)
                                right, b_tokens = _registered_token_record(teacher, text, after, check)
                                if a_tokens != b_tokens:
                                    raise ValueError("Connected Mini registered token arms scored different exact targets")
                                wins += left > right; regressions += left < right; ties += left == right
                                in_file += 1
                                if in_file > entry["records"]:
                                    raise ValueError("Connected Mini registered token file exceeded its witnessed records")
                        finally:
                            rows.close()
                        if in_file != entry["records"]:
                            raise ValueError("Connected Mini registered token file omitted witnessed records")
                        records += in_file
                if (records != token["examples"] or not 0 < before[1] == after[1]
                        or not all(math.isfinite(arm[0]) for arm in (before, after))):
                    raise ValueError("Connected Mini registered token evaluation did not score its complete paired records")
                lifetime.require_parent(verify_parameters=True)
                lifetime.require_frozen()
                receipt = self.receipt
                return ConnectedMiniNapRegisteredTokenEvaluation(evidence.root_sha256, benchmark, token["sourceSha256"],
                    receipt.original_parameter_sha256, receipt.adapted_parameter_sha256, receipt.capture_sha256,
                    records, before[1], before[0] / before[1], after[0] / after[1], wins, regressions, ties)

    def evaluate_registered_holdouts(self):
        """Score all three registered domains; no native publication authority."""
        from .mini_connected_nap_final import evaluate_mini_connected_nap_final
        return evaluate_mini_connected_nap_final(self)

    def stage_evaluated_candidate(self, evaluation):
        raise ValueError("A FAST-only Connected Mini teacher is not a learned Nap candidate")


def _open_teacher(lifetime, architecture, *, role="teacher", trial_source=None):
    from .architecture_migration import preserve_runtime_rng
    from .mini_connected_adoption import _retire_empty_scratch, _retire_weights
    from .mini_connected_application import open_mini_connected_checkpoint
    from .mini_connected_cortex import bind_mini_connected_cortex
    from .native_core_paging import NativeCorePager
    from .working_attention_paging import WorkingAttentionPager

    request = lifetime.mount.request
    plan, payer = request.plan, request.plan.policy
    if role == "dream-trial":
        from .mini_connected_nap_trial_source import _NapDreamTrialSource
        if type(trial_source) is not _NapDreamTrialSource or trial_source.lifetime.brain is not lifetime.brain:
            raise ValueError("Connected Mini dream trial needs its actual sealed transferred source")
    elif role not in ("teacher", "consolidation", "factor-baseline", "factor-candidate", "unlearning-read", "idle-speech",
                      "evolution-baseline", "evolution-candidate") or trial_source is not None:
        raise ValueError("Connected Mini Nap cannot borrow an undeclared private role")
    if plan.scratch_bytes != 0 or payer is not lifetime.brain.resource_policy:
        raise ValueError("Connected Mini Nap teacher needs the original admitted no-spill CPU owner")
    # Same fixed pager geometry and same owner ledger. Check simultaneous
    # headroom before construction; the actual pagers meter their own bytes.
    with payer.reserve_ram(2 * (plan.cpu_hot_bytes + plan.resident_bytes) + plan.tile_bytes,
            "Connected Mini same-owner private Nap teacher admission"):
        pass
    payer.require_disk(0, "Connected Mini Nap private primary storage")
    scratch = lifetime.work_directory = Path(tempfile.mkdtemp(prefix=f".mini-connected-nap-{role}-", dir=request.storage / "engine"))
    original = scratch.lstat()
    identity = lifetime.work_identity = (original.st_dev, original.st_ino)
    lifetime.cleanup.append(lambda: _retire_empty_scratch(scratch, identity))
    weights = NativeCorePager(scratch / "weights", cpu_hot_bytes=plan.cpu_hot_bytes,
        accelerator_hot_bytes=0, resource_policy=payer, reserve_disk=payer.require_disk)
    lifetime.cleanup.append(lambda: _retire_weights(weights))
    working = WorkingAttentionPager(scratch / "context", resident_budget_bytes=plan.resident_bytes,
        scratch_budget_bytes=0, device_tile_budget_bytes=plan.tile_bytes, page_tokens=plan.page_tokens, resource_policy=payer)
    lifetime.cleanup.append(working.close)
    with preserve_runtime_rng(torch.device("cpu")):
        opened = (open_mini_connected_checkpoint(request.storage, weights, working, scratch / "regions", cancelled=lifetime.stopped)
            if trial_source is None else trial_source.open(lifetime, architecture, weights, working, scratch / "regions"))
        checkpoint = lifetime.checkpoint = opened.__enter__()
        lifetime.cleanup.append(lambda: opened.__exit__(None, None, None))
        lifetime.cortex = bind_mini_connected_cortex(checkpoint.decoder, checkpoint.links, architecture)
    if (checkpoint.decoder is lifetime.brain.decoder or checkpoint.links is lifetime.mount.checkpoint.links
            or checkpoint.selected_root != (lifetime.mount.checkpoint.selected_root if trial_source is None
                else trial_source.lifetime.checkpoint.selected_root) or checkpoint.suspended_clock is not None
            or checkpoint.decoder._working_pager() is not working
            or checkpoint.decoder.config.vocab_size != lifetime.brain.config.vocab_size
            or checkpoint.decoder.config.max_seq_len != lifetime.brain.config.max_seq_len
            or lifetime.cortex.learned_checksum() != (lifetime.before if trial_source is None else trial_source.parameter_sha256)):
        raise ValueError("Connected Mini private Nap graph differs from its actual authorized learned source")
    lifetime.readout = _Readout(checkpoint.decoder, payer, lifetime.training_window)
    lifetime.readout.working_attention_pager = working


def _all_owner_seals(checkpoint, cortex):
    from .mini_connected_links import _BANKS, _require_link_bank_graph

    cortex._require()
    links = ()
    if checkpoint.links is not None:
        bank = _BANKS[checkpoint.links]
        with bank.pager._lock:
            links = _require_link_bank_graph(checkpoint.links, bank)
    owners = (*links, *(owner for host in cortex._hosts for owner in host.owners()))
    if len(set(owners)) != len(owners):
        raise ValueError("Connected Mini teacher found a duplicated native owner")
    return {owner: owner._publication for owner in owners}


def _apply_fast_observation(lifetime, capture, capture_sha, learning_rate, intervals):
    from .parameter_diagnostics import native_parameter_read_only

    decoder, cortex = lifetime.checkpoint.decoder, lifetime.cortex
    before, writable = _all_owner_seals(lifetime.checkpoint, cortex), set()
    with torch.inference_mode(False), torch.enable_grad(), \
            native_parameter_read_only(owner_predicate=lambda owner: owner not in writable), \
            _joined_qat(lifetime.readout, cortex._hosts,
            lifetime.checkpoint.links) as updates:
        paths = {id(owner): "decoder" + ("." + path if path else "") for path, owner in decoder.named_modules()}
        owners, streams, source = _targets(decoder, paths, updates)
        targets = tuple(sorted((paths[id(update._owner)], update._owner) for update in updates))
        schema = tuple((path, role, value.numel()) for path, role, value in streams)
        census = tuple({"name": path, "shape": [geometry[0], geometry[1]], "bias": geometry[2], "family": geometry[3]}
            for path, geometry in sorted(owners.items()))
        record = capture.record
        if schema != record.schema or source != record.before_selected_sha256 or census != record.selected_owners:
            raise ValueError("Connected Mini Nap teacher cannot borrow foreign derivative coordinates")
        groups = _build_nap_groups(decoder, targets, intervals, lambda value: value.owner if type(value) is MiniNativeLinear else value)
        fast = tuple(targets[index][0] for index in groups[0]["targetIndices"])
        writable.update(target for path, target in targets if path in fast)
        wanted = {(path, role): value for path, role, value in streams if path in fast}
        changed_paths = set()
        with torch.no_grad():
            for path, role, offset, values in record.tiles():
                if lifetime.stopped():
                    raise InterruptedError("Connected Mini Nap stopped before its private teacher update")
                target = wanted.get((path, role))
                if target is None:
                    continue
                if not 0 <= offset < offset + values.numel() <= target.numel():
                    raise ValueError("Connected Mini Nap teacher derivative exceeds its native factor stream")
                vector = values.to(dtype=torch.float32, device="cpu")
                if not bool(torch.isfinite(vector).all()):
                    raise ValueError("Connected Mini Nap derivative is not representable in its FP32 master")
                if bool(torch.count_nonzero(vector)):
                    target.view(-1)[offset:offset + vector.numel()].add_(vector, alpha=-learning_rate)
                    changed_paths.add(path)
            for update in updates:
                if paths[id(update._owner)] in changed_paths:
                    update.publish()
            if lifetime.stopped():
                raise InterruptedError("Connected Mini Nap stopped at its private teacher publication boundary")
        del updates, streams, wanted
    # Check immutable bytes on every actual native owner and preserve the
    # exact revisions of every slower/protected parameter outside FAST.
    after = _all_owner_seals(lifetime.checkpoint, cortex)
    adapted = cortex.learned_checksum()
    if after.keys() != before.keys() or any(after[owner] is not seal and owner not in writable for owner, seal in before.items()):
        raise RuntimeError("Connected Mini Nap teacher changed a protected or original slower owner")
    changed = tuple(path for path, owner in targets if before[owner].digests != after[owner].digests)
    if not changed or adapted == lifetime.before:
        raise ValueError("Connected Mini Nap observation produced no actual fast teacher parameter change")
    lifetime.require_parent(verify_parameters=True)
    return ConnectedMiniNapTeacherReceipt(lifetime.brain.brain_id, lifetime.root_sha256, lifetime.before, adapted,
        capture_sha, float(record.loss), record.terms, fast, changed)


@contextmanager
def prepare_connected_mini_nap_teacher(brain, operation_id, capture, *, learning_rate, intervals=(1, 4, 20), cancelled=None):
    """Adapt one private teacher source observation using an actual live capture.

    This is the first native stock teacher clock boundary, not a full
    multi-step Nap/evaluator or an independent promotion authorization.
    """
    if (type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0
            or cancelled is not None and not callable(cancelled) or current_generation_invocation() is not None
            or type(capture) is not ConnectedMiniNapCapture or type(capture.record) is not NapGradientRecord):
        raise ValueError("Connected Mini Nap teacher needs an idle owner, positive finite learning rate and Stop policy")
    intervals = validate_nap_update_intervals(intervals)
    mount, hosts = _mounted_graph(brain)

    def stopped():
        return mount.request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    with brain.resource_policy.reserve_ram(2 * 65536 + len(capture.record.schema) * 512,
            "Connected Mini actual Nap teacher capture review"):
        source = _require_issued_capture(brain, operation_id, capture, stopped)
    lifetime = _TeacherLifetime(brain, mount, hosts, operation_id, capture, stopped)
    operation_error = None
    try:
        architecture = lifetime.require_parent(verify_parameters=True)
        actual_texts = _capture_text_hashes(capture)
        if actual_texts is not None:
            held = brain.resource_policy.reserve_ram(65536 + 320 * len(actual_texts), "Connected Mini frozen teacher text custody")
            lifetime.cleanup.append(held.release)
            lifetime.training_hashes = frozenset(actual_texts)
        with torch.inference_mode(False), torch.no_grad(), _private_activity(brain):
            if _policy_source_in_eval(brain) != capture.policy_source_sha256:
                raise ValueError("Connected Mini Nap teacher capture predates the original native policy")
        brain._check_neural_learning_boundary("Connected Mini private Nap teacher preparation")
        _open_teacher(lifetime, architecture)
        lifetime.receipt = _apply_fast_observation(lifetime, capture, source, float(learning_rate), intervals)
        lifetime.require_frozen()
        yield ConnectedMiniNapTeacher(lifetime)
        lifetime.require_frozen()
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
