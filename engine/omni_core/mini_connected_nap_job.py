"""Same-owner Connected Mini Nap through independently verified private staging.

The mounted brain's selected attention records are the only practice input.
No external training corpus, live Root replacement or promotion is admitted.
"""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
import json
import re

from .mini_connected_application_state import _open_selected_completed_turn_ledger
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_learning import _mounted_graph
from .mini_connected_nap import _require_nap_source
from .mini_connected_nap_final import (MiniConnectedNapEvaluationNotImproved, _evaluation_digest,
    _require_positive_evaluation)
from .mini_connected_nap_transfer import _issued_full_learner, prepare_mini_connected_nap_dream
from .nap import _nap_attention_rows, _sha, _utf8_count
from .unlearning_fence import require_brain_source_fence, source_blocked
from .unlearning_replay import literal_span_matcher


@contextmanager
def _selected_contexts(brain, mount, hosts, root_sha, operation_id, stopped):
    policy = mount.request.plan.policy
    root = mount.checkpoint.selected_root
    conversation = root.get("applicationState", {}).get("conversation")
    conversation_sha = None if conversation is None else conversation["sha256"]
    epoch = root.get("fresh_attention_boundary", {}).get("epoch", 0)
    if (type(epoch) is not int or epoch < 0 or brain._attention_epoch() != epoch
            or conversation is not None and not is_mini_connected_digest(conversation_sha)):
        raise ValueError("Connected Mini Nap source needs its actual selected attention and conversation")
    digest = sha256(b"omni-mini-connected-nap-practice-source-1\0")
    allows = literal_span_matcher(brain, require_brain_source_fence(brain), cancelled=stopped)
    digest.update(json.dumps((brain.brain_id, root_sha, conversation_sha, epoch), separators=(",", ":")).encode("utf-8"))
    with ExitStack() as retained:
        texts, proofs, seen = [], [], set()
        ledger, extent = retained.enter_context(_open_selected_completed_turn_ledger(brain))
        if (ledger is None) != (conversation is None) or conversation is not None and extent != conversation["bytes"]:
            raise ValueError("Connected Mini Nap selected another conversation image")
        if ledger is not None:
            with closing(_nap_attention_rows(brain, ledger, epoch, stopped, maximum_extent=extent)) as rows:
                for key, identifier, row in rows:
                    text = row.get("content")
                    if type(text) is not str or not text.strip() or "\0" in text:
                        continue  # Stock retained human context eligibility.
                    fingerprint = _sha(text)
                    if fingerprint in seen or source_blocked(brain, logical_ids=(str(key),), hashes=(fingerprint,),
                            turn_ids=(str(row.get("turn_id", "")),)) or allows is not None and not allows(text):
                        continue
                    witness = ledger.entry_reference("message", identifier)
                    if (witness is None or witness["sourceRef"] != key or witness["attentionEpoch"] != epoch
                            or not is_mini_connected_digest(witness["rowDigest"])):
                        raise ValueError("Connected Mini Nap selected conversation row lost its original owner")
                    retained.enter_context(policy.reserve_ram(65536 + _utf8_count(text) * 16,
                        "Connected Mini Nap retained exact selected human context"))
                    seen.add(fingerprint)
                    texts.append(text)
                    proofs.append((witness["sequence"], witness["rowDigest"], fingerprint))
        _require_nap_source(brain, mount, hosts, root_sha, operation_id, stopped)
        if brain._attention_epoch() != epoch:
            raise ValueError("Connected Mini Nap attention changed while selecting its saved sources")
        for proof in reversed(proofs):  # Same chronology and newest-proven dedup as stock Nap.
            digest.update(json.dumps(proof, separators=(",", ":")).encode("utf-8"))
        yield tuple(reversed(texts)), {"conversationSha256": conversation_sha, "attentionEpoch": epoch,
            "examples": len(texts), "sha256": digest.hexdigest()}
        _require_nap_source(brain, mount, hosts, root_sha, operation_id, stopped)


def run_mini_connected_nap_job(brain, operation_id, *, cancelled=None, progress=None):
    """Return a closed measured status; a stage receipt never authorizes install."""
    if (type(operation_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id) is None
            or cancelled is not None and not callable(cancelled) or progress is not None and not callable(progress)):
        raise ValueError("Connected Mini Nap needs its explicit original operation and cooperative Stop")
    mount, hosts = _mounted_graph(brain)
    root_sha = mount.root_sha256

    def stopped():
        return mount.request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    descriptor = _require_nap_source(brain, mount, hosts, root_sha, operation_id, stopped)
    with _selected_contexts(brain, mount, hosts, root_sha, operation_id, stopped) as (texts, source):
        result = {"format": "omni-mini-connected-nap-job", "version": 1, "brainId": brain.brain_id,
            "operationId": operation_id, "originalRootSha256": root_sha, "status": "no-eligible-context", "source": source,
            "learner": None, "evaluation": None, "candidate": None, "promotionAuthorized": False}
        if texts:
            with prepare_mini_connected_nap_dream(brain, operation_id, texts, cancelled=stopped, progress=progress) as learner:
                lifetime = _issued_full_learner(learner)
                receipt, dream = learner.receipt, learner.receipt.dream
                result["learner"] = {"parameterSha256": receipt.adapted_parameter_sha256, "measurementSha256": receipt.capture_sha256,
                    "observations": receipt.observations, "dreamOutcome": dream.outcome,
                    "dreamImprovedTrials": dream.improved_trials, "dreamGeneratorObservations": dream.generator_observations}
                evaluation = learner.evaluate_registered_holdouts()
                if ((evaluation.root_sha256, evaluation.architecture_sha256, evaluation.capture_sha256,
                        evaluation.original_parameter_sha256, evaluation.teacher_parameter_sha256) !=
                        (root_sha, descriptor["sha256"], receipt.capture_sha256, receipt.original_parameter_sha256,
                         receipt.adapted_parameter_sha256)):
                    raise ValueError("Connected Mini Nap final score is not the actual job's frozen learner")
                try:
                    evaluation_sha = _require_positive_evaluation(learner, evaluation)
                except MiniConnectedNapEvaluationNotImproved:
                    evaluation_sha, passed = _evaluation_digest(evaluation), False
                else:
                    passed = True
                result["evaluation"] = {"sha256": evaluation_sha, "benchmarkSha256": evaluation.benchmark_sha256,
                    "developmentSha256": evaluation.development_sha256, "passed": passed}
                result["status"] = "holdouts-rejected"
                if passed:
                    stage = learner.stage_evaluated_candidate(evaluation)
                    if (stage.brain_id != brain.brain_id or stage.operation_id != operation_id
                            or stage.original_root_sha256 != root_sha or stage.promotion_authorized is not False
                            or stage.candidate_parameter_sha256 != receipt.adapted_parameter_sha256):
                        raise RuntimeError("Connected Mini Nap stage cannot prove this actual job result")
                    result["candidate"] = {"candidateId": stage.candidate_id, "manifestSha256": stage.candidate_manifest_sha256,
                        "prospectiveRootSha256": stage.prospective_root_sha256}
                    result["status"] = "candidate-staged"
                lifetime.require_parent(verify_parameters=True)
    return result  # Only after all exact source/learner/temporary resource retirement rechecks.


__all__ = ["run_mini_connected_nap_job"]
