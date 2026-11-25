"""Borrow the actual Basic operation beforeimage for existing slow callers.

This module issues no snapshot, store, model or rollback capability. The
original operation/Step owns fast and slow work, its private RNG and actual
saved-Root fate. A slow failure must reach that owner, not restore a later
legacy optimizer/global-RNG image and then continue a half-rewound operation.
"""
from __future__ import annotations

import math
import itertools
import uuid

import torch


_KEY = object()


class _CandidateRejected(RuntimeError):
    """A requested result, NOT a snapshot/restore owner or saved authority."""
    def __init__(self, key, snapshot, reason):
        if key is not _KEY or not is_basic_slow_beforeimage(snapshot):
            raise TypeError("Basic candidate rejection needs its actual original source")
        self.snapshot = snapshot
        super().__init__(reason)


def borrow_basic_slow_beforeimage(brain, *, learning_rate=None):
    from .basic_learning import (basic_domain_for_brain, basic_operation_snapshot,
        _current_brain_operation, _SESSION)
    from .basic_brain_factory import selected_basic_descriptor
    domain = basic_domain_for_brain(brain)
    if domain is None:
        if selected_basic_descriptor(brain.config) is not None:
            raise RuntimeError("Basic slow learning requires its actual loaded six-root domain")
        return None
    if learning_rate is not None and (type(learning_rate) not in (int, float)
            or not math.isfinite(learning_rate) or learning_rate < 0):
        raise ValueError("Basic slow source requires its actual finite nonnegative learning rate")
    operation = _current_brain_operation(brain, domain)
    if operation is None:
        session = _SESSION.get()
        if session is None:
            raise RuntimeError("Basic slow caller must enter its actual operation session before learning")
        session.require()
        if session.brain is not brain or session.domain is not domain:
            raise RuntimeError("Basic slow source cannot borrow another actual session")
        operation = session.begin_phase(learning_rate=learning_rate)
    elif learning_rate is not None and operation.step.rate != float(learning_rate):
        raise RuntimeError("Basic slow source cannot change its earlier fast operation's learning rate")
    operation.require()
    snapshot = basic_operation_snapshot(domain)
    from .basic_batch_snapshot import require_basic_batch_snapshot
    require_basic_batch_snapshot(snapshot, domain)
    if (snapshot is not operation.snapshot or snapshot._step is not operation.step
            or snapshot.source_token is not operation.step.source_token or operation.sealed
            or operation.step._failed or operation.step.phase != "collecting"):
        raise RuntimeError("Basic slow source lost its original early operation beforeimage")
    return snapshot


def is_basic_slow_beforeimage(value):
    """Private issuer recognition only; never a local restore/write grant."""
    from .basic_batch_snapshot import BasicBatchSnapshot, _SNAPSHOTS
    return type(value) is BasicBatchSnapshot and value in _SNAPSHOTS


def _train_group(brain, operation, group, physical, *, progress, completed, total, checkpoint_bytes):
    """Original physical-microbatch mean, one real native prefix/clip."""
    from .basic_learning import basic_packed_online_step
    from .basic_experience_learning import _admit_workspace, _objectives
    batches = [group[index:index + physical] for index in range(0, len(group), physical)]
    losses = []
    with basic_packed_online_step(tuple(brain._trainable_modules())) as step:
        if step is not operation.step: raise RuntimeError("Basic training replaced its actual original Step")
        for batch in batches:
            measured = []
            for window, vector in batch:
                brain._check_neural_learning_boundary("slow-training-microbatch")
                ids = window.unsqueeze(0)
                promise = _admit_workspace(brain, step, operation, vector, int(ids.shape[1]))
                try:
                    value = _objectives(brain, step, operation, promise, ids, vector,
                        loss_scale=1. / float(len(batches) * len(batch)), clip=False)
                    measured.append(float(value["loss"]))
                finally: promise.close()
                # Keep only the SAME SQLite logical derivatives between
                # rows, not every prior forward's saved inputs/envelopes.
                step.retire_completed_derivative_inputs()
            losses.append(sum(measured) / float(len(measured)))
            # Exactly the already-selected rows, not a second experience or
            # unused autograd graph for an operational replay projection.
            with torch.no_grad():
                brain._append_selected_replay_batch(brain._idea_model_vector(vector) for _window, vector in batch)
            completed += len(batch)
            if progress is not None:
                progress(completed / float(total), "Training candidate", {"resourceReadings":
                    brain.resource_policy.status(estimated_write_bytes=checkpoint_bytes)})
        step.clip_grad_norm(float(brain.config.grad_clip))
    # The SAME packed-prefix context has actually returned before counters.
    brain.counters["training_steps"] += 1
    return losses, completed


def train_basic_candidate(brain, samples, epochs, learning_rate, training_plan, progress):
    """Same native objectives; original operation is the sole rollback store."""
    from .basic_learning import basic_domain_for_brain, basic_operation_session, _current_brain_operation
    from .basic_outer_fate import require_basic_outer_retired
    domain = basic_domain_for_brain(brain)
    if domain is None: raise TypeError("Basic candidate requires its actual loaded native brain")
    if type(epochs) is not int or epochs < 1 or not samples: raise ValueError("Basic candidate requires real passes/samples")
    sequence = int(training_plan["windowTokens"])
    physical = max(1, int(training_plan["physicalBatchRecords"]))
    accumulation = max(1, int(training_plan["gradientAccumulation"]))
    effective = physical * accumulation
    stride = max(1, sequence - 1)
    total = epochs * sum(max(1, len(sample.encode("utf-8")) // stride + 1) for sample in samples)
    checkpoint_bytes = int(training_plan.get("scratch", {}).get("estimatedCheckpointBytes", 0))
    before = brain.parameter_checksum()
    losses, completed, optimizer_steps = [], 0, 0
    candidate_id, candidate_dir, snapshot = None, None, None
    baseline_loss = final_loss = 0.
    promoted, rejection = False, ""

    def report():
        return {"brainId": brain.brain_id, "epochs": epochs, "samples": len(samples), "steps": completed,
            "optimizerSteps": optimizer_steps, "physicalBatchSize": physical, "gradientAccumulation": accumulation,
            "trainingSequenceTokens": sequence, "trainingResourcePlan": training_plan,
            "meanLoss": sum(losses) / len(losses) if losses else 0., "baselineLoss": baseline_loss,
            "finalLoss": final_loss, "parameterChecksumBefore": before, "parameterChecksumAfter": brain.parameter_checksum(),
            "candidateId": candidate_id, "promoted": promoted, "rejection": rejection}

    try:
        with basic_operation_session(brain), torch.no_grad():
            snapshot = borrow_basic_slow_beforeimage(brain, learning_rate=learning_rate)
            operation = _current_brain_operation(brain, domain)
            if operation is None or snapshot is not operation.snapshot:
                raise RuntimeError("Basic candidate lost its original actual operation")
            # User-visible attempt metadata only. Root/MSS and the original
            # beforeimage already own the model; no stable/core backup store
            # or legacy optimizer/global-RNG checkpoint is constructed here.
            candidate_id = uuid.uuid4().hex
            candidate_dir = brain.engine_path / "candidates" / candidate_id
            brain.resource_policy.require_disk(65536, "Basic training candidate metadata")
            candidate_dir.mkdir(parents=True, exist_ok=False)
            brain._record_candidate(candidate_dir, id=candidate_id, kind="slow-training", status="training")
            brain.decoder.eval(); brain.memory_bridge.eval(); brain.idea_adapter.eval(); brain.liquid.eval()
            baseline = [brain._evaluate_experience(sample, brain.memory.vector_for_text(sample)) for sample in samples]
            baseline_loss = sum(baseline) / len(baseline)
            for _epoch in range(epochs):
                def units():
                    for sample in samples:
                        vector = brain.memory.vector_for_text(sample)
                        for window in brain.tokenizer.window_tensors(sample, torch.device("cpu"), max_length=sequence,
                                add_bos=True, add_eos=True):
                            if window.shape[1] >= 2: yield window[0], vector
                stream = iter(units())
                while True:
                    group = list(itertools.islice(stream, effective))
                    if not group: break
                    brain._check_neural_learning_boundary("slow-training-wave")
                    brain.resource_policy.require_disk(checkpoint_bytes, "slow training")
                    values, completed = _train_group(brain, operation, group, physical,
                        progress=progress, completed=completed, total=total, checkpoint_bytes=checkpoint_bytes)
                    losses.extend(values); optimizer_steps += 1
                    brain._maintain_neural_state_resources()
            if not losses: raise ValueError("Basic candidate source contains no actual causal targets")
            final = [brain._evaluate_experience(sample, brain.memory.vector_for_text(sample)) for sample in samples]
            final_loss = sum(final) / len(final)
            if not math.isfinite(final_loss): rejection = "candidate loss was non-finite"
            elif final_loss > baseline_loss * 1.05 + 1e-6: rejection = "candidate regressed validation loss"
            if rejection:
                # Throw through the REAL enclosing phase. A nested caller is
                # not allowed to catch this before its original Root retires.
                raise _CandidateRejected(_KEY, snapshot, rejection)
            brain._record_candidate(candidate_dir, status="promoting", baselineLoss=baseline_loss, finalLoss=final_loss)
            brain.save()
            require_basic_outer_retired(snapshot.outer_owner, brain, domain)
            promoted = True
        result = report()
    except _CandidateRejected as error:
        actual = error.snapshot
        if (actual is not snapshot or actual.outer_owner is None or not actual._closed or actual._fate != "aborted"):
            raise
        # Original private retirement receipts, not the rejection/data flags,
        # establish that the user's stable model really remained the old one.
        require_basic_outer_retired(actual.outer_owner, brain, domain)
        from .basic_batch_snapshot import _RETIREMENTS
        retired = actual._retirement
        if retired not in _RETIREMENTS or retired.source is not actual or retired.token is not actual.source_token:
            raise RuntimeError("Basic rejected candidate has no actual original OLD retirement") from error
        final_loss = baseline_loss
        result = report()
    except BaseException:
        # No local restore/truncate or candidate-file reload. Unknown/committed
        # fates and all SQL/host changes remain with their actual Root owner.
        raise
    brain._record_candidate(candidate_dir, status="promoted" if promoted else "rejected", reason=rejection,
        baselineLoss=baseline_loss, finalLoss=final_loss)
    brain.events.append("slow-training", {key: value for key, value in result.items() if key != "brainId"})
    result["metrics"] = brain.metrics()
    return result


__all__ = ["borrow_basic_slow_beforeimage", "is_basic_slow_beforeimage", "train_basic_candidate"]
