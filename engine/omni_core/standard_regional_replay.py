"""Existing authenticated replay windows joined to the same native16 learner.

This owns only a temporary source/strength binding. Queue selection, causal
byte targets, progress, whole-source rollback and durable commit stay in the
existing chat learner. No answers, new memories or alternate model are stored.
"""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import hashlib
import json
import math

import torch

from .conversation_ledger import NeuralConversationLedger
from .online_replay import replay_window, validate_replay_cursor
from .slow_state_snapshot import snapshot_metadata_bytes
from .standard_regional import standard_regional_for
from .standard_regional_tensor_read import standard_source_read_fence
from .tokenizer import ByteTokenizer


_CURRENT = ContextVar("omni_standard_observed_replay", default=None)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha(value): return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _literal_sha(text):
    digest = hashlib.sha256()
    for start in range(0, len(text), 65536): digest.update(text[start:start + 65536].encode("utf-8"))
    return digest.hexdigest()


class StandardReplaySource:
    def __init__(self, brain, record, message, ids, cue, strength):
        self.brain, self.runtime, self.record, self.message = brain, standard_regional_for(brain.decoder), record, message
        self.connected = None
        if self.runtime is None:
            from .standard_connected_learning import learning_binding
            self.connected = learning_binding(brain)
            if self.connected is not None: self.runtime = self.connected.runtimes[0]
        self.runtimes = (() if self.runtime is None else (self.runtime,)) if self.connected is None else self.connected.runtimes
        self.routes = None if self.connected is None else tuple(_sha(route.record()) for route in self.connected.routes)
        self.ids, self.cue, self.strength = ids, cue, strength
        self.custody, self.claimed_step, self.live = None, None, False
        self.conversation, self.decoder, self.policy = brain.conversation, brain.decoder, brain.resource_policy
        self.counter = brain.counters.get("training_steps", 0)
        if (self.runtime is None or type(self.conversation) is not NeuralConversationLedger
                or self.conversation.brain_id != brain.brain_id or type(brain.tokenizer) is not ByteTokenizer
                or type(record) is not dict or type(message) is not dict or type(self.counter) is not int or self.counter < 0
                or type(strength) not in (int, float) or not math.isfinite(strength) or not .02 <= strength <= 1
                or not isinstance(ids, torch.Tensor) or ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 2
                or not isinstance(cue, torch.Tensor) or not cue.is_floating_point() or not bool(torch.isfinite(cue).all())):
            raise ValueError("Standard replay requires its actual original source/window/learner")

    def _job(self):
        record = self.record
        if (not any(value is record for value in self.brain.pending_chat_slow_learning)
                or record.get("format") != "omni-chat-slow-learning-job"
                or type(record.get("formatVersion")) is not int or record["formatVersion"] != 1):
            raise ValueError("Standard replay lost its original queued source")
        keys = ("jobId", "turnId", "inputSha256", "humanMessageId", "evidenceRole", "inputProvenance",
            "completedReplayPasses", "onlineSteps", "replayStrength")
        body = {key: record.get(key) for key in keys}
        body["replayCursor"] = validate_replay_cursor(record.get("replayCursor"))
        expected = hashlib.sha256(("%s\0%s\0%s\0chat-slow-learning-v1" %
            (self.brain.brain_id, body["turnId"], body["inputSha256"])).encode()).hexdigest()
        if (body["jobId"] != expected or type(body["replayStrength"]) not in (int, float)
                or not math.isfinite(body["replayStrength"])
                or max(.02, min(1., float(body["replayStrength"]))) != self.strength):
            raise ValueError("Standard replay source/retention strength changed")
        return body

    def _verify_source(self):
        job, message = self._job(), self.message
        source = self.conversation.entry_reference("message", job["humanMessageId"])
        role = job["evidenceRole"] or "human"
        if (role not in ("human", "brain", "mcp-app") or type(message.get("content")) is not str
                or message.get("id") != job["humanMessageId"] or message.get("turn_id") != job["turnId"]
                or message.get("role") != ("human" if role == "mcp-app" else role)
                or source is None or source["sourceDigest"] != NeuralConversationLedger._payload_sha(message)
                or _literal_sha(message["content"]) != job["inputSha256"]
                or role == "mcp-app" and message.get("input_provenance") != job["inputProvenance"]):
            raise ValueError("Standard replay lost its exact observed conversation source")
        return job, source

    def prepare(self):
        self.custody = self.runtime._acquire(589824 + self.ids.numel() * 128 + self.cue.numel() * 32
            + 12 * snapshot_metadata_bytes((self.record, self.message)), "Standard observed replay source binding")
        job, self.source = self._verify_source()
        maximum = max(2, min(self.brain.config.max_seq_len, self.brain._runtime_training_max_seq_len))
        expected, _next, _complete = replay_window(self.message["content"], job["replayCursor"], maximum, self.brain.tokenizer)
        digest = hashlib.sha256(str(((1, len(expected)), str(torch.long))).encode())
        for value in expected: digest.update(int(value).to_bytes(8, "little", signed=True))
        self.ids_sha, self.cue_sha = self.runtime.source_digest(self.ids), self.runtime.source_digest(self.cue)
        if self.ids_sha != digest.hexdigest():
            raise ValueError("Standard replay window differs from its original causal source cursor")
        from .standard_regional_learning import source_identity
        self.text_sha = source_identity((self.message["content"],), policy=self.policy)
        self.job_sha = _sha(job)
        self.signature = _sha(dict(format="omni-standard-observed-replay-source-v1", job=job,
            source=self.source, idsSha256=self.ids_sha, cueSha256=self.cue_sha, beforeStep=self.counter))
        if self.routes is not None: self.signature = _sha([self.signature, self.routes])

    def bind_step(self, step):
        if (not self.live or _CURRENT.get() is not self or self.claimed_step is not None
                or step.brain is not self.brain or step.runtime is not self.runtime or step._step != self.counter
                or step._source != self.text_sha or _sha(self._job()) != self.job_sha):
            raise ValueError("Standard replay cannot claim another source or logical learner step")
        if (tuple(step.runtimes) != tuple(self.runtimes)
                or self.connected is None and step._connected is not None
                or self.connected is not None and (step._connected is None
                    or tuple(_sha(route.record()) for route in step._connected.require(self.brain).routes) != self.routes)):
            raise ValueError("Standard replay cannot credit a partial or differently routed owner closure")
        self.claimed_step = step
        step._source = _sha([step._source, self.signature])
        step._replay_scope, step._replay_scale = self, self.strength
        step.gradient_scale = step._normalization_scale * self.strength

    def require_step(self, step):
        if (not self.live or self.claimed_step is not step or step.brain is not self.brain
                or self.brain.decoder is not self.decoder
                or self.connected is None and standard_regional_for(self.decoder) is not self.runtime
                or self.brain.resource_policy is not self.policy or self.brain.conversation is not self.conversation
                or _sha(self._job()) != self.job_sha):
            raise RuntimeError("Standard replay derivative lost its original live observed source")
        if self.connected is not None:
            self.connected.require(self.brain)
            if (tuple(step.runtimes) != tuple(self.runtimes) or step._connected is None
                    or tuple(_sha(route.record()) for route in step._connected.require(self.brain).routes) != self.routes):
                raise RuntimeError("Standard replay lost its exact all-leaf root derivative binding")

    def finish(self):
        step = self.claimed_step
        if (step is None or not step.committed or self.brain.counters.get("training_steps") != self.counter + 1
                or _sha(self._job()) != self.job_sha
                or self._verify_source() != (self._job(), self.source)
                or self.runtime.source_digest(self.ids) != self.ids_sha or self.runtime.source_digest(self.cue) != self.cue_sha):
            raise RuntimeError("Standard replay did not commit exactly its original source window once")

    def description(self):
        result = {"format": "omni-standard-observed-replay-v1", "source": dict(self.source),
            "sourceBindingSha256": self.signature, "nativeGradientScale": self.strength,
            "sourceTargets": "original-authenticated-causal-bytes", "newQueueOrCurriculum": False}
        if self.connected is not None: result["connectedRoutes"] = [route.record() for route in self.connected.routes]
        return result

    def close(self):
        self.live = False
        try:
            if self.custody is not None: self.custody.close(); self.custody = None
        finally:
            self.ids = self.cue = self.record = self.message = self.claimed_step = None


def bind_current_replay(step):
    current = _CURRENT.get()
    if current is not None: current.bind_step(step)


@contextmanager
def standard_replay_scope(brain, record, message, ids, cue, strength):
    if _CURRENT.get() is not None: raise RuntimeError("Standard observed replay sources cannot nest")
    from .standard_regional_learning import retry_standard_learning_cleanup
    retry_standard_learning_cleanup(brain)
    current = StandardReplaySource(brain, record, message, ids, cue, strength)
    for runtime in current.runtimes: runtime.retry_cleanup()
    try:
        with standard_source_read_fence((ids, cue)):
            with ExitStack() as admissions:
                if current.connected is not None: admissions.enter_context(current.connected.source_fence())
                for runtime in current.runtimes: admissions.enter_context(runtime._operation("observed-replay-source-admission"))
                current.prepare()
            current.live = True
            token = _CURRENT.set(current)
            try:
                yield current
                current.finish()
            finally: _CURRENT.reset(token)
    finally: current.close()


__all__ = ["standard_replay_scope", "bind_current_replay"]
