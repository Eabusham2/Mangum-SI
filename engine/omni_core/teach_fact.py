"""Short explicit lessons: native token residency plus ordinary weight learning.

No history message, hidden answer index, alternate network or tokenizer. One
ordinary root checkpoint publishes learned state, context and hash-only proof.
"""
from __future__ import annotations
import copy
import hashlib
import re
from .recent_token_activity import RecentTokenActivity

FORMAT = "omni-teach-fact-receipt"
VERSION = 1
MAX_CHARACTERS = 500
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_KEY = object()


class TeachFactRefused(ValueError):
    def __init__(self, message, *, reason, **data):
        super().__init__(message)
        self.data = {"requiresLearn": True, "reason": reason, **data}


def validated_teach_receipts(value, brain_id):
    if value is None: return {}
    if type(value) is not dict: raise ValueError("Teach request receipts must be a mapping")
    result = {}
    for key, raw in value.items():
        if type(key) is not str or _ID.fullmatch(key) is None or type(raw) is not dict:
            raise ValueError("Teach request receipt identity is invalid")
        if (set(raw) != {"format", "version", "brainId", "requestId", "contentSha256", "characters", "tokenCount", "context", "learning", "committed"}
                or raw.get("format") != FORMAT or raw.get("version") != VERSION or raw.get("requestId") != key
                or type(raw.get("brainId")) is not str or type(raw.get("contentSha256")) is not str
                or _SHA.fullmatch(raw["contentSha256"]) is None or raw.get("committed") is not True):
            raise ValueError("Teach request receipt is invalid")
        context, learning = raw.get("context"), raw.get("learning")
        if (type(context) is not dict or set(context) != {"beforeTokens", "afterTokens", "capacityTokens"}
                or type(learning) is not dict or set(learning) != {"policy", "parameterSteps"} or learning.get("policy") != "experience"
                or type(learning.get("parameterSteps")) is not int or learning["parameterSteps"] < 1
                or type(raw.get("characters")) is not int or not 1 <= raw["characters"] <= MAX_CHARACTERS
                or type(raw.get("tokenCount")) is not int or raw["tokenCount"] < 3
                or any(type(context.get(name)) is not int or context[name] < 0 for name in ("beforeTokens", "afterTokens", "capacityTokens"))
                or context["afterTokens"] != context["beforeTokens"] + raw["tokenCount"]
                or context["afterTokens"] + 1 > context["capacityTokens"]):
            raise ValueError("Teach context/learning receipt is invalid")
        # A new copied/merged identity inherits knowledge, not another brain's
        # RPC idempotency authority. Its own future requests remain independent.
        if raw["brainId"] == brain_id: result[key] = copy.deepcopy(raw)
    return result


class PreparedTeachContext:
    """Exact pre-admitted metadata lease, consumed once by its native owner."""
    def __init__(self, key, brain, tokens, request_id):
        if key is not _KEY: raise TypeError("Teach context admission requires native preparation")
        self.brain, self.tokens, self.request_id = brain, tuple(tokens), request_id
        self.owner, self.lease, self.applied = None, None, False
        self.before, self.capacity = len(brain.recent_token_context), int(brain.config.max_seq_len)
        if self.before + len(tokens) + 1 > self.capacity:
            raise TeachFactRefused("This fact does not fit the available native context. Use Learn instead.", reason="context-fit",
                requiredTokens=len(tokens) + 1, availableTokens=max(0, self.capacity - self.before), capacityTokens=self.capacity)
        if "_ultra_native_registry_domain" in getattr(brain.decoder, "__dict__", {}):
            from .ultra_working_continuation import working_owner, source_token_id
            owner = self.owner = working_owner(brain)
            self.budget = 8192 + sum(512 + len(name.encode()) + len(values) * 256 for name, values in owner.recent_spans)
            self.budget += 512 + len(request_id.encode()) + 6 + len(tokens) * 256
            self.lease = owner.resources.acquire(self.budget, "Teach native recent-token source publication")
            try:
                owner.recent_pairs(brain.recent_token_context, brain._recent_token_activity())
                namespace = "teach:" + request_id
                self.pairs = tuple((token, source_token_id(namespace, "fact", index, token)) for index, token in enumerate(tokens))
            except BaseException as error:
                try: self.close()
                except BaseException as cleanup:
                    brain.__dict__.setdefault("_teach_fact_retirements", []).append(self)
                    cleanup.retirement_owner = self
                    raise cleanup from error
                raise
        else:
            self.budget = 8192 + (self.before + len(tokens)) * 256
            self.lease = brain.resource_policy.reserve_ram(self.budget, "Teach native retained-token context")
        try: self.prefix = tuple(brain.recent_token_context)
        except BaseException as error:
            try: self.close()
            except BaseException as cleanup:
                brain.__dict__.setdefault("_teach_fact_retirements", []).append(self)
                cleanup.retirement_owner = self
                raise cleanup from error
            raise
        self.holding = False

    def claim(self, owner, estimate):
        if type(self) is not PreparedTeachContext or self.owner is not owner or self.lease is None or estimate > self.budget:
            raise ValueError("Teach publication lost its exact prepaid owner/size")
        lease, self.lease = self.lease, None
        return lease

    def commit(self):
        brain, before = self.brain, len(self.brain.recent_token_context)
        if before != self.before or tuple(brain.recent_token_context) != self.prefix or int(brain.config.max_seq_len) != self.capacity or before + len(self.tokens) + 1 > self.capacity:
            raise RuntimeError("native context changed outside the admitted Teach boundary")
        activity = RecentTokenActivity.from_state(brain._recent_token_activity().metadata(brain.recent_token_context), brain.recent_token_context)
        tokens = activity.append(brain.recent_token_context, self.tokens, "teach:" + self.request_id)
        if self.owner is not None:
            self.owner.recent_pairs(brain.recent_token_context, brain._recent_token_activity())
            self.owner.replace_recent((*self.owner.recent_spans, ("teach:" + self.request_id, self.pairs)),
                _brain_publication=(brain, tokens, activity, {}, None), _teach_admission=self)
        else:
            brain.recent_token_context, brain.recent_token_activity = tokens, activity
        self.applied = True; brain._sync_recent_dialogue_counts()
        return {"beforeTokens": before, "afterTokens": len(tokens), "capacityTokens": self.capacity}

    def close(self):
        if self.lease is None: return
        if self.applied and callable(getattr(self.lease, "mark_allocated", None)): self.lease.mark_allocated()
        self.lease.release(); self.lease = None


def teach_fact(brain, text, request_id):
    if getattr(brain, "_native_execution_restore_required", False): raise RuntimeError("Teach requires explicit recovery of the last committed native state")
    if type(request_id) is not str or _ID.fullmatch(request_id) is None: raise ValueError("Teach requires a stable requestId")
    if type(text) is not str or not text.strip(): raise ValueError("Teach requires a nonempty fact")
    if "\0" in text: raise ValueError("Teach fact cannot contain NUL characters")
    if len(text) > MAX_CHARACTERS:
        raise TeachFactRefused("Teach accepts at most 500 Unicode characters. Use Learn for longer material.", reason="too-long", characters=len(text))
    for pending in tuple(getattr(brain, "_teach_fact_retirements", ())):
        pending.close(); brain._teach_fact_retirements.remove(pending)
    content_hash = hashlib.sha256(text.encode("utf8")).hexdigest()
    receipts = getattr(brain, "teach_fact_receipts", {})
    if type(receipts) is not dict: raise ValueError("Teach request receipts must be a mapping")
    old = validated_teach_receipts({request_id: receipts[request_id]}, brain.brain_id).get(request_id) if request_id in receipts else None
    if old is not None:
        if old["contentSha256"] != content_hash: raise ValueError("Teach requestId already belongs to a different fact")
        return copy.deepcopy(old)
    if getattr(brain.config, "online_learning", None) is not True:
        raise TeachFactRefused("The ordinary experience learner is disabled. Use Learn or enable learning before Teach.", reason="learning-disabled")
    payload = brain.tokenizer.encode(text)
    if not payload: raise ValueError("Teach fact has no native tokens")
    turn = (brain.tokenizer.human_id, *payload, brain.tokenizer.eos_id)
    prepared = PreparedTeachContext(_KEY, brain, turn, request_id)
    mutation_started = False
    try:
        plan = brain._training_resource_plan()
        if plan.get("pauseBeforeStep"):
            from .offload import NeuralStateResourcePause
            raise NeuralStateResourcePause("Teach waits for its existing training/RCC allocation", {**plan, "stage": "teach-before-step", "recoverable": True})
        boundary = getattr(brain, "_check_neural_learning_boundary", None)
        if callable(boundary): boundary("teach-fact")
        if getattr(brain, "_teach_context_hold", None) is not None: raise RuntimeError("Teach cannot reenter a current context publication")
        prepared.holding = True
        brain._teach_context_hold = prepared
        before_steps = int(brain.counters["training_steps"])
        mutation_started = True
        brain.learn_experience(text, kind="knowledge", source="teach", source_label="Explicit taught fact", steps=1)
        steps = int(brain.counters["training_steps"]) - before_steps
        if steps < 1: raise RuntimeError("Teach produced no real ordinary parameter-learning step; no completion receipt was issued")
        context = prepared.commit()
        receipt = {"format": FORMAT, "version": VERSION, "brainId": brain.brain_id, "requestId": request_id,
            "contentSha256": content_hash, "characters": len(text), "tokenCount": len(turn), "context": context,
            "learning": {"policy": "experience", "parameterSteps": steps}, "committed": True}
        brain.teach_fact_receipts = {**receipts, request_id: receipt}
        brain.save()  # The same atomic root publishes learned state, context and proof.
        return copy.deepcopy(receipt)
    except BaseException:
        if mutation_started: brain._native_execution_restore_required = True
        raise
    finally:
        if getattr(brain, "_teach_context_hold", None) is prepared: del brain._teach_context_hold
        prepared.holding = False
        try: prepared.close()
        except BaseException as error:
            pending = brain.__dict__.setdefault("_teach_fact_retirements", [])
            if prepared not in pending: pending.append(prepared)
            error.retirement_owner = prepared
            raise


def teach_context_held(brain):
    value = getattr(brain, "_teach_context_hold", None)
    return type(value) is PreparedTeachContext and value.brain is brain and value.holding
