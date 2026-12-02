"""Private whole-task practice using the brain's existing native action heads.

Ordinary chat keeps its existing decision policy. This operation samples the
same tool-route and argument heads, retains exact source/mask/feature custody,
and credits verified whole episodes with Monte Carlo returns. It creates no
critic, reward model, neural module, or deployed alternative agent. Only the
existing decision projections can change; their feature-producing core stays
frozen. Public-only features are separately recomputed for reviewed replay.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import copy
import hashlib
import json
import math
import threading
import weakref

import torch

from .nap_sampling import _private_read, policy_source_identity
from .nap_gradients import nap_gradient_step


_ISSUER = object()
_DECISIONS = weakref.WeakKeyDictionary()
_JOINED_ACTIVITY = weakref.WeakKeyDictionary()


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _finite(value, name, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value) or positive and value <= 0:
        raise ValueError(name + " must be finite" + (" and positive" if positive else ""))
    return float(value)


def _tensor_sha(value):
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        raise ValueError("practice activity must be an actual dense tensor")
    raw = value.detach().contiguous().cpu()
    digest = hashlib.sha256(str((tuple(raw.shape), str(raw.dtype))).encode())
    # The retained state is small activity, not a learned-parameter mirror.
    digest.update(raw.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _heads(brain):
    from .model import ToolRouteHead, ActionArgumentHead
    from .connected_regions import ConnectedToolRouteHead, ConnectedArgumentHead
    route, argument = brain.decoder.tool_route_head, brain.decoder.action_argument_head
    if type(route) not in (ToolRouteHead, ConnectedToolRouteHead) or type(argument) not in (ActionArgumentHead, ConnectedArgumentHead):
        raise TypeError("practice needs the existing native route and argument heads")
    expected = ConnectedToolRouteHead.forward_internal if type(route) is ConnectedToolRouteHead else ToolRouteHead.forward_internal
    if (getattr(route.forward_internal, "__func__", None) is not expected
            or getattr(argument.forward, "__func__", None) is not ActionArgumentHead.forward):
        raise TypeError("practice cannot substitute a different decision policy")
    return route, argument


def _connected_mini(brain):
    from .mini_connected_decoder import MiniConnectedDecoder
    return type(brain.decoder) is MiniConnectedDecoder


def practice_policy_source_identity(brain):
    if _connected_mini(brain):
        from .mini_connected_practice_credit import connected_practice_policy_identity
        return connected_practice_policy_identity(brain)
    return policy_source_identity(brain)


def select_practice_targets(brain):
    """Resolve only existing decision projections, including borrowed regions."""
    if _connected_mini(brain):
        from .mini_connected_practice_credit import connected_practice_inventory
        return tuple((path, view) for path, view, _owner in connected_practice_inventory(brain))
    if getattr(brain, "_mini_native_host", None) is not None:
        from .mini_practice_credit import mini_practice_inventory
        return tuple((path, view) for path, view, _owner in mini_practice_inventory(brain))
    from .model import PackedAdaptiveBitLinear, ToolRouteHead, ActionArgumentHead
    from .basic_packed_owner import BasicPackedOwner
    from .ultra_torch import UltraPackedLinear, UltraTorchMatrixOwner
    route, argument = _heads(brain)
    selected, pending, visited = set(), [route, argument], set()
    while pending:
        head = pending.pop()
        if id(head) in visited:
            continue
        visited.add(id(head))
        borrowed = getattr(head, "_borrowed_learning_heads", None)
        if borrowed is not None:
            pending.extend(borrowed)
            continue
        fields = ("internal_query", "candidate") if type(head) is ToolRouteHead else ("condition", "transition", "output")
        if type(head) not in (ToolRouteHead, ActionArgumentHead):
            raise TypeError("practice borrowed head has a foreign owner")
        for field in fields:
            selected.update(id(value) for value in getattr(head, field).modules())
    native = (PackedAdaptiveBitLinear, BasicPackedOwner, UltraPackedLinear, UltraTorchMatrixOwner)
    targets, owners = [], set()
    for path, module in brain.decoder.named_modules():
        if id(module) not in selected or type(module) not in native:
            continue
        owner = module.owner if type(module) is UltraPackedLinear else module
        if id(owner) in owners:
            continue
        owners.add(id(owner))
        targets.append(("decoder." + path, module))
    if not targets:
        raise ValueError("practice has no genuine existing native decision projections")
    return tuple(sorted(targets, key=lambda item: item[0]))


def practice_target_geometry(brain):
    from .model import PackedAdaptiveBitLinear
    from .basic_packed_owner import BasicPackedOwner
    from .ultra_torch import UltraPackedLinear
    if _connected_mini(brain):
        from .mini_connected_practice_credit import FAMILY, connected_practice_inventory
        return tuple({"path": path, "family": FAMILY, "rows": owner.layout.rows,
                      "columns": owner.layout.cols, "bias": owner._has_bias}
                     for path, _view, owner in connected_practice_inventory(brain))
    if getattr(brain, "_mini_native_host", None) is not None:
        from .mini_practice_credit import mini_practice_inventory
        return tuple({"path": path, "family": "mini", "rows": owner.layout.rows,
                      "columns": owner.layout.cols, "bias": owner._has_bias}
                     for path, _view, owner in mini_practice_inventory(brain))
    result = []
    for path, module in select_practice_targets(brain):
        owner = module.owner if type(module) is UltraPackedLinear else module
        if type(owner) is PackedAdaptiveBitLinear:
            family, rows, columns, bias = "standard", owner.out_features, owner.in_features, owner.has_bias
        elif type(owner) is BasicPackedOwner:
            family, rows, columns, bias = "basic", owner.layout.rows, owner.layout.columns, owner.layout.bias_stream is not None
        else:
            family, rows, columns, bias = "ultra", owner.matrix.rows, owner.matrix.columns, owner.bias_matrix is not None
        result.append({"path": path, "family": family, "rows": rows, "columns": columns, "bias": bool(bias)})
    if len({row["family"] for row in result}) != 1:
        raise ValueError("practice cannot mix native architecture families")
    return tuple(result)


class _ArgumentGrammar:
    """Exact JSON-object/string subset used by the owned file task sandbox.

    Literal punctuation/field names are structural masks, never supplied
    answers. Path enums come from the public task; free string contents remain
    sampled. Unsupported schema constructs are refused, not silently ignored.
    """
    def __init__(self, schema):
        if (type(schema) is not dict or schema.get("type") != "object"
                or set(schema) - {"type", "properties", "required", "additionalProperties"}
                or schema.get("additionalProperties") is not False
                or type(schema.get("properties")) is not dict
                or type(schema.get("required")) is not list):
            raise ValueError("practice requires a closed string-field object schema")
        properties = schema["properties"]
        if "action" in properties:
            raise ValueError("practice arguments cannot replace the sampled action route")
        if len(schema["required"]) != len(set(schema["required"])) or set(schema["required"]) != set(properties):
            raise ValueError("practice schema must declare every field required")
        self.segments = []
        literal = b"{"
        for index, name in enumerate(sorted(properties)):
            spec = properties[name]
            if type(name) is not str or type(spec) is not dict or spec.get("type") != "string" or set(spec) - {"type", "enum"}:
                raise ValueError("practice argument schema has an unsupported field")
            literal += (b"," if index else b"") + _json(name).encode("utf-8") + b":"
            self.segments.append(("literal", literal))
            if "enum" in spec:
                if (type(spec["enum"]) is not list or not spec["enum"]
                        or any(type(value) is not str for value in spec["enum"])
                        or len(set(spec["enum"])) != len(spec["enum"])):
                    raise ValueError("practice string enum must contain distinct strings")
                self.segments.append(("enum", tuple(_json(value).encode("utf-8") for value in spec["enum"])))
            else:
                self.segments.append(("string", None))
            literal = b""
        self.segments.append(("literal", literal + b"}"))
        self.index, self.prefix = 0, b""
        self.escape, self.unicode_remaining, self.utf8_remaining = False, 0, 0
        self.utf8_min, self.utf8_max = 128, 191

    @property
    def complete(self):
        return self.index == len(self.segments)

    def allowed(self):
        if self.complete:
            return (256,)
        kind, value = self.segments[self.index]
        if kind == "literal":
            return (value[len(self.prefix)],)
        if kind == "enum":
            return tuple(sorted({item[len(self.prefix)] for item in value if item.startswith(self.prefix)}))
        if not self.prefix:
            return (34,)
        if self.unicode_remaining:
            return tuple(b"0123456789abcdefABCDEF")
        if self.escape:
            return tuple(b'"\\/bfnrtu')
        if self.utf8_remaining:
            return tuple(range(self.utf8_min, self.utf8_max + 1))
        return tuple(range(32, 127)) + tuple(range(194, 245))

    def accept(self, token):
        if type(token) is not int or token not in self.allowed():
            raise ValueError("sampled argument byte is outside its recorded schema mask")
        if self.complete:
            return
        kind, value = self.segments[self.index]
        self.prefix += bytes((token,))
        done = kind == "literal" and self.prefix == value or kind == "enum" and self.prefix in value
        if kind == "string" and len(self.prefix) > 1:
            if self.unicode_remaining:
                self.unicode_remaining -= 1
            elif self.escape:
                self.escape = False
                if token == 117:
                    self.unicode_remaining = 4
            elif self.utf8_remaining:
                self.utf8_remaining -= 1
                self.utf8_min, self.utf8_max = 128, 191
            elif token == 34:
                done = True
            elif token == 92:
                self.escape = True
            elif token >= 194:
                self.utf8_remaining = 1 if token <= 223 else 2 if token <= 239 else 3
                self.utf8_min = 160 if token == 224 else 144 if token == 240 else 128
                self.utf8_max = 159 if token == 237 else 143 if token == 244 else 191
        if done:
            self.index += 1
            self.prefix = b""


def _log_probability(logits, token, mask, temperature):
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not logits.is_floating_point()
            or not bool(torch.isfinite(logits).all()) or not mask or token not in mask
            or any(type(index) is not int or not 0 <= index < logits.numel() for index in mask)):
        raise ValueError("practice policy needs finite actual logits and an exact sampled support")
    allowed = torch.tensor(mask, dtype=torch.long, device=logits.device)
    scores = logits.float().index_select(0, allowed) / temperature
    return scores.log_softmax(-1)[mask.index(token)]


def _sample(logits, mask, temperature, generator):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not bool(torch.isfinite(logits).all()):
        raise ValueError("practice sampler received nonfinite/foreign decision logits")
    allowed = torch.tensor(mask, dtype=torch.long, device=logits.device)
    probabilities = torch.softmax(logits.float().index_select(0, allowed) / temperature, -1).detach().cpu()
    index = int(torch.multinomial(probabilities, 1, generator=generator).item())
    token = mask[index]
    return token, float(_log_probability(logits, token, mask, temperature).detach())


class PracticeDecision:
    __slots__ = ("__weakref__",)
    def __init__(self, issuer):
        if issuer is not _ISSUER:
            raise TypeError("practice decisions are issued only by the actual native sampler")

    @property
    def action(self):
        return copy.deepcopy(_decision(self)[1]["action"])

    @property
    def valid(self):
        return bool(_decision(self)[1]["valid"])

    @property
    def reason(self):
        return _decision(self)[1]["reason"]

    def evidence(self):
        session, record, _state, _public_state, _schema = _decision(self)
        return {**copy.deepcopy(record), "policySha256": session.policy_sha256,
                "decisionSha256": _sha(record)}


def _decision(value):
    if type(value) is not PracticeDecision or value not in _DECISIONS:
        raise ValueError("practice has no live sampler-issued decision")
    result = _DECISIONS[value]
    session, record, state, public_state, schema = result
    session._require()
    if (_tensor_sha(state) != record["featureSha256"] or _tensor_sha(public_state) != record["publicFeatureSha256"]
            or schema is not None and _tensor_sha(schema) != record["schemaFeatureSha256"]):
        raise ValueError("practice retained conditioning activity changed")
    if session._connected_mini:
        from .mini_connected_practice_credit import connected_activity_sha256
        joined = _JOINED_ACTIVITY.get(value)
        if joined is None or connected_activity_sha256(*joined) != record["connectedActivitySha256"]:
            raise ValueError("Connected Mini practice retained joined decision activity changed")
    return result


class PracticePolicySession:
    """A single private, frozen-policy task episode; never ordinary chat."""
    def __init__(self, brain, routes, *, seed, temperature=1.0, max_argument_bytes=4096, cancelled=None):
        if type(seed) is not int or not 0 <= seed < (1 << 63):
            raise ValueError("practice requires a private nonnegative int63 RNG seed")
        if type(max_argument_bytes) is not int or max_argument_bytes < 1:
            raise ValueError("practice requires an explicit positive argument-byte budget")
        if type(routes) is not tuple or not routes:
            raise ValueError("practice requires explicit enabled task routes")
        self.brain, self.route_head, self.argument_head = brain, *_heads(brain)
        self._connected_mini = _connected_mini(brain)
        self.routes = copy.deepcopy(routes)
        self._routes_sha = _sha(self.routes)
        seen = set()
        for route in self.routes:
            if (type(route) is not dict or set(route) != {"toolId", "action", "inputSchema"}
                    or type(route["toolId"]) is not str or not route["toolId"]
                    or type(route["action"]) is not str or not route["action"] or route["action"] == "finish"):
                raise ValueError("practice route must have a real tool/action and exact schema")
            pair = route["toolId"], route["action"]
            if pair in seen:
                raise ValueError("practice routes cannot repeat")
            seen.add(pair)
            _ArgumentGrammar(route["inputSchema"])
        self.temperature = _finite(temperature, "practice temperature", positive=True)
        self.max_argument_bytes, self.cancelled = max_argument_bytes, cancelled
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self._thread, self._open, self._learned = threading.get_ident(), True, False
        self._verification = None
        self._stack, self.decisions, self.dispatched, self.turns = ExitStack(), [], [], set()
        try:
            self.targets = select_practice_targets(brain)
            self.geometry = practice_target_geometry(brain)
            self.policy_sha256 = practice_policy_source_identity(brain)
            self._stack.enter_context(brain.resource_policy.reserve_ram(65536 + len(routes) * 8192,
                "Private practice route/schema metadata"))
            with torch.inference_mode(False), _private_read(brain):
                device = brain.device
                self.features = torch.stack([self.route_head.encode(route["toolId"] + " " + route["action"])
                    for route in self.routes]).to(device)
            self._features_sha = _tensor_sha(self.features)
        except BaseException:
            self.close()
            raise

    def _require(self):
        if not self._open or self._learned or self._thread != threading.get_ident():
            raise ValueError("practice episode is closed, consumed or owned by another thread")
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("practice cancelled; no completed-task reward was invented")
        if _sha(self.routes) != self._routes_sha or _heads(self.brain) != (self.route_head, self.argument_head):
            raise ValueError("practice structural routes or native decision heads changed")
        if practice_policy_source_identity(self.brain) != self.policy_sha256:
            raise ValueError("practice episode no longer belongs to its unchanged sampled policy")
        if hasattr(self, "features") and _tensor_sha(self.features) != self._features_sha:
            raise ValueError("practice structural route features changed")

    def _state(self, tokens):
        if (type(tokens) not in (tuple, list) or not tokens or len(tokens) > self.brain.config.max_seq_len
                or any(type(value) is not int or not 0 <= value < self.brain.config.vocab_size for value in tokens)):
            raise ValueError("practice public/guide prefix must fit exact native context without truncation")
        with torch.inference_mode(False), _private_read(self.brain):
            output = self.brain.decoder(torch.tensor([tokens], dtype=torch.long, device=self.brain.device))
            state = output.get("hidden")
            if (not isinstance(state, torch.Tensor) or state.ndim != 3 or state.shape[0] != 1
                    or state.shape[1] != len(tokens) or state.shape[2] != self.argument_head.dimensions
                    or not bool(torch.isfinite(state).all())):
                raise ValueError("practice decoder returned another native hidden-state geometry")
            return state[:, -1].detach().clone()

    def sample(self, prompt_tokens, *, turn_id, guide_tokens=()):
        self._require()
        if type(prompt_tokens) not in (tuple, list) or type(guide_tokens) not in (tuple, list):
            raise ValueError("practice prefixes must be exact token sequences")
        width = self.argument_head.dimensions
        transient = 131072 + (len(prompt_tokens) + len(guide_tokens)) * (width * 32 + 32) + width * 128
        # Decoder/argument-forward scratch is temporary. Only actual retained
        # states and decision evidence remain charged across later turns.
        with self.brain.resource_policy.reserve_ram(transient, "Private practice transient feature/sampling computation"):
            return self._sample_scoped(prompt_tokens, turn_id=turn_id, guide_tokens=guide_tokens)

    def _sample_scoped(self, prompt_tokens, *, turn_id, guide_tokens=()):
        self._require()
        if self._verification is not None:
            raise ValueError("verified practice episode cannot sample another decision")
        if type(turn_id) is not str or not turn_id or turn_id in self.turns:
            raise ValueError("practice needs a distinct actual turn identity")
        if type(guide_tokens) not in (tuple, list):
            raise ValueError("practice guide must remain separately identified token IDs")
        public, guide = tuple(prompt_tokens), tuple(guide_tokens)
        actual = (*public, *guide)
        width = self.argument_head.dimensions
        joined_fixed = (len(self.routes) + 3) * (16 * width + 256) if self._connected_mini else 0
        joined_step = (16 * width + 4096) if self._connected_mini else 0
        # Maximum sampled evidence is admitted first and shrunk to the actual
        # finished/invalid decision. No already-freed decoder graph is retained.
        held = self.brain.resource_policy.reserve_ram(131072 + len(public) * 64
            + (self.max_argument_bytes + 1) * (8192 + joined_step) + width * 32 + len(self.routes) * 8192 + joined_fixed,
            "Private practice retained exact decision and public-replay activity")
        self._stack.enter_context(held)
        state = self._state(actual)
        with torch.inference_mode(False):
            public_state = self._state(public) if guide else state.detach().clone()
        tokens, masks, probabilities, schema_features = [], [], [], None
        joined, joined_digest = None, None
        with torch.inference_mode(False), _private_read(self.brain):
            if self._connected_mini:
                from .mini_connected_practice_credit import (JoinedPracticeActivity, capture_connected_route,
                    connected_activity_sha256, replay_connected_activity)
                route_activity = capture_connected_route(self.brain, state, self.features)
                logits = route_activity[0]
                states, embeddings, argument_logits = [], [], []
            else:
                logits = self.route_head.forward_internal(state, self.features)[0]
            route_mask = tuple(range(len(self.routes) + 1))
            selected, route_log_probability = _sample(logits, route_mask, self.temperature, self.generator)
            if selected == 0:
                action, valid, reason = {"action": "finish"}, True, "sampled-finish"
            else:
                route = self.routes[selected - 1]
                schema_features = self.argument_head.schema_features(route["toolId"], route["action"], {
                    "id": route["toolId"], "actions": [route["action"]], "grant": "auto",
                    "inputSchema": route["inputSchema"]})
                if schema_features is None:
                    raise ValueError("practice schema has no existing native argument representation")
                schema_features = schema_features.to(state)[None].detach().clone()
                grammar = _ArgumentGrammar(route["inputSchema"])
                recurrent = torch.tanh(self.argument_head.condition(torch.cat((state, schema_features), -1)))
                if self._connected_mini:
                    states.append(recurrent)
                previous = self.argument_head.start_id
                ended = False
                for _ in range(self.max_argument_bytes + 1):
                    if self.cancelled is not None and self.cancelled():
                        raise InterruptedError("practice argument sampling cancelled")
                    embedded = self.argument_head.token_embedding(torch.tensor([previous], device=state.device))
                    recurrent = torch.tanh(self.argument_head.transition(torch.cat((recurrent, embedded), -1)))
                    mask = grammar.allowed()
                    byte_logits = self.argument_head.output(recurrent)[0]
                    if self._connected_mini:
                        embeddings.append(embedded); states.append(recurrent); argument_logits.append(byte_logits)
                    token, probability = _sample(byte_logits, mask, self.temperature, self.generator)
                    tokens.append(token); masks.append(mask); probabilities.append(probability)
                    grammar.accept(token)
                    if token == self.argument_head.eos_id:
                        ended = True
                        break
                    previous = token
                    if len(tokens) == self.max_argument_bytes and not grammar.complete:
                        break
                valid, reason = ended, "sampled-typed-arguments" if ended else "argument-budget"
                try:
                    arguments = json.loads(bytes(tokens[:-1]).decode("utf-8")) if ended else None
                    if arguments is not None:
                        _json(arguments).encode("utf-8")  # Reject lone escaped surrogate scalars.
                except (ValueError, UnicodeError):
                    valid, reason, arguments = False, "invalid-argument-json", None
                action = ({"action": route["action"], **arguments} if valid else
                          {"action": "invalid", "reason": reason})
            if self._connected_mini:
                actual_activity = JoinedPracticeActivity(route_activity, tuple(states), tuple(embeddings), tuple(argument_logits))
                public_activity = replay_connected_activity(self.brain, public_state, self.features, schema_features,
                    tokens, self.cancelled) if guide else actual_activity
                joined = (actual_activity, public_activity)
                joined_digest = connected_activity_sha256(*joined)
        self._require()
        record = {"format": "omni-native-practice-decision-v1", "turnId": turn_id, "ordinal": len(self.decisions),
            "publicTokens": list(public), "guideSha256": _sha(list(guide)), "guideTokenCount": len(guide),
            "actualPrefixSha256": _sha(list(actual)), "featureSha256": _tensor_sha(state),
            "publicFeatureSha256": _tensor_sha(public_state), "schemaFeatureSha256": None if schema_features is None else _tensor_sha(schema_features),
            "routeIndex": selected, "routeMask": list(route_mask), "routeLogProbability": route_log_probability,
            "argumentTokens": list(tokens), "argumentMasks": [list(mask) for mask in masks],
            "argumentLogProbabilities": probabilities, "temperature": self.temperature,
            "action": action, "valid": valid, "reason": reason, "routesSha256": _sha(self.routes)}
        if joined is not None:
            record["connectedActivitySha256"] = joined_digest
        decision = PracticeDecision(_ISSUER)
        _DECISIONS[decision] = (self, record, state, public_state, schema_features)
        if joined is not None:
            _JOINED_ACTIVITY[decision] = joined
        self.decisions.append(decision); self.turns.add(turn_id)
        shrink = getattr(held, "shrink_pending", None)
        if callable(shrink):
            shrink(131072 + len(public) * 64 + width * 32 + len(self.routes) * 8192
                   + sum(256 + len(mask) * 32 for mask in masks) + joined_fixed + joined_step * len(tokens))
        return decision

    def validate_decision(self, decision, action):
        session, record, *_ = _decision(decision)
        if (self._verification is not None or session is not self or decision in self.dispatched
                or len(self.dispatched) >= len(self.decisions) or decision is not self.decisions[len(self.dispatched)]):
            raise ValueError("practice dispatch requires its next actual unused native decision")
        if type(action) is not dict or _json(action) != _json(record["action"]):
            raise ValueError("practice executed action differs from its actual sampled action")
        self.dispatched.append(decision)
        return {"policySha256": self.policy_sha256, "decisionSha256": _sha(record)}

    def finish(self, proof):
        from .autonomous_practice_tasks import require_verification
        self._require()
        verified = require_verification(proof)
        hashes = [_sha(_decision(value)[1]) for value in self.dispatched]
        if (not hashes or len(self.dispatched) != len(self.decisions)
                or verified.get("policySha256") != self.policy_sha256 or verified.get("decisionSha256s") != hashes):
            raise ValueError("task verification is not bound to this exact sampled decision chain")
        if self._verification is not None and self._verification is not proof:
            raise ValueError("practice episode already owns another terminal verification")
        self._verification = proof
        return verified

    def close(self):
        if getattr(self, "_open", False):
            self._open = False
            for decision in getattr(self, "decisions", ()):
                _DECISIONS.pop(decision, None)
                _JOINED_ACTIVITY.pop(decision, None)
            self._stack.close()

    def __enter__(self):
        self._require()
        return self

    def __exit__(self, *_):
        self.close()


def _returns(count, terminal_reward, gamma):
    """Zero-value, lambda=1 TB-GAE special case: turn-boundary return-to-go."""
    gamma = _finite(gamma, "practice turn discount")
    if not 0 <= gamma <= 1 or type(count) is not int or count < 1:
        raise ValueError("practice return needs actual turns and a discount in [0,1]")
    return tuple(terminal_reward * gamma ** (count - index - 1) for index in range(count))


def learn_practice_episodes(episodes, *, learning_rate, gamma_turn=1.0, cancelled=None):
    """One actual native commit for same-policy sampled and verified replay data.

    Each entry is (live_session, opaque_verification, 'reinforce' or
    'verified-replay'). Reward is derived only from the task verifier. Reviewed
    replay uses recomputed public-only features, never private guide activity.
    """
    if type(episodes) not in (tuple, list) or not episodes:
        raise ValueError("practice learning needs actual verified episode evidence")
    rows, sessions = [], []
    brain, source, targets, geometry = None, None, None, None
    for item in episodes:
        if type(item) not in (tuple, list) or len(item) != 3:
            raise ValueError("practice episode entry must bind session, verifier and objective")
        session, proof, mode = item
        if type(session) is not PracticePolicySession or session in sessions or mode not in ("reinforce", "verified-replay"):
            raise ValueError("practice objective has duplicate/foreign episode authority")
        session._require()
        verified = session.finish(proof)
        hashes = [_sha(_decision(value)[1]) for value in session.dispatched]
        if (not hashes or len(session.dispatched) != len(session.decisions)
                or verified.get("policySha256") != session.policy_sha256
                or verified.get("decisionSha256s") != hashes):
            raise ValueError("task verification is not bound to this exact sampled decision chain")
        if mode == "verified-replay" and verified.get("strictSuccess") is not True:
            raise ValueError("only independently verified successful public replay teaches demonstrations")
        if (session._connected_mini and mode == "reinforce"
                and any(_DECISIONS[value][1]["guideTokenCount"] for value in session.dispatched)):
            raise ValueError("Connected Mini practice cannot reinforce private guidance; use verified public replay")
        if brain is None:
            brain, source, targets, geometry = session.brain, session.policy_sha256, session.targets, session.geometry
        if (session.brain is not brain or session.policy_sha256 != source or session.targets != targets
                or session.geometry != geometry):
            raise ValueError("one practice update requires the same untouched native policy and owners")
        # Strict whole-task completion, not agent declaration or tool status.
        reward = 1.0 if verified.get("strictSuccess") is True else 0.0
        returns = _returns(len(hashes), reward, gamma_turn)
        rows.append((session, verified, mode, returns))
        sessions.append(session)
    rate = _finite(learning_rate, "practice native learning rate", positive=True)
    pre = practice_policy_source_identity(brain)
    if pre != source:
        raise ValueError("practice policy changed before native credit")

    episode_evidence = []
    for session, evidence, mode, returns in rows:
        # Bind proof to the actual issued decision records. Private guide text
        # is never serialized, only its digest and separate public features.
        estimate = 65536 + sum(8192 + len(_DECISIONS[decision][1]["publicTokens"]) * 64
            + sum(512 + len(mask) * 48 for mask in _DECISIONS[decision][1]["argumentMasks"])
            for decision in session.dispatched)
        session._stack.enter_context(brain.resource_policy.reserve_ram(estimate,
            "Practice exact decision proof copy and serialization"))
        records = [decision.evidence() for decision in session.dispatched]
        episode_evidence.append({"mode": mode, "verification": evidence, "turnReturns": list(returns),
            "publicOnlyReplay": mode == "verified-replay", "decisionEvidence": records,
            "turnTermCounts": [0 if mode == "reinforce" and returns[index] == 0.0 else
                1 + int(bool(record["argumentTokens"])) for index, record in enumerate(records)],
            "turnSampledDecisionCounts": [1 + len(record["argumentTokens"]) for record in records]})
    common = {"format": "omni-native-whole-task-practice-credit-v1",
        "method": "turn-boundary-monte-carlo-and-verified-public-imitation", "critic": False,
        "ordinaryPolicyChanged": False, "newNeuralModules": 0,
        "featureCoreFrozen": True, "targetPaths": [path for path, _module in targets],
        "geometryBefore": list(geometry), "geometryAfter": list(practice_target_geometry(brain)),
        "episodes": episode_evidence}
    if not any(mode == "verified-replay" or any(returns) for _session, _verified, mode, returns in rows):
        for session in sessions:
            session._learned = True
        return {**common, "completed": False, "reason": "no-verified-successful-episode",
            "nativeUpdate": {"applied": False, "changed": False, "terms": 0, "loss": 0.0,
                "sourceSha256": source}}

    def weighted_turns():
        for session, _verified, mode, returns in rows:
            for index, decision in enumerate(session.dispatched):
                if cancelled is not None and cancelled():
                    raise InterruptedError("practice native credit cancelled")
                # No source hashing inside an active native transaction. All
                # immutable activity operands were authenticated beforehand.
                _session, record, state, public_state, schema = _DECISIONS[decision]
                joined = _JOINED_ACTIVITY.get(decision)
                conditioning = public_state if mode == "verified-replay" else state
                weight = 1.0 if mode == "verified-replay" else returns[index]
                if weight == 0.0:
                    # A zero outcome is not a native plasticity observation.
                    # Mixed successful/failed batches must not manufacture
                    # decay/stability updates from zero-gradient failed rows.
                    continue
                yield session, record, conditioning, schema, weight, None if joined is None else joined[mode == "verified-replay"]

    def terms(frozen_token_activity=None):
        for session, record, conditioning, schema, weight, _joined in weighted_turns():
            route_logits = session.route_head.forward_internal(conditioning, session.features)[0]
            yield -weight * _log_probability(route_logits, record["routeIndex"], tuple(record["routeMask"]), session.temperature)
            if schema is not None:
                sampled = record["argumentTokens"]
                byte_prefix = (session.argument_head.start_id, *sampled[:-1])
                if frozen_token_activity is None:
                    prefixes = torch.tensor([byte_prefix], dtype=torch.long, device=conditioning.device)
                    logits = session.argument_head(conditioning, schema, prefixes)[0]
                    # One admitted recurrence graph, not a quadratic replay of
                    # every earlier argument prefix for each new byte.
                    yield sum(-weight * _log_probability(logits[position], token,
                        tuple(record["argumentMasks"][position]), session.temperature)
                        for position, token in enumerate(sampled))
                else:
                    from .mini_practice_credit import _MiniArgumentObjective
                    yield _MiniArgumentObjective(session.argument_head, conditioning, schema, tuple(sampled),
                        tuple(tuple(mask) for mask in record["argumentMasks"]), session.temperature,
                        weight, frozen_token_activity)

    if geometry[0]["family"] == "mini-connected":
        from .mini_connected_practice_credit import apply_connected_practice_credit
        objective = ((state, session.features, schema, joined, record, weight)
            for session, record, state, schema, weight, joined in weighted_turns())
        scope = nullcontext(apply_connected_practice_credit(brain, targets, objective,
            source=source, learning_rate=rate, cancelled=cancelled))
    elif geometry[0]["family"] == "mini":
        from .mini_practice_credit import _apply_mini_practice_credit
        byte_ids = set()
        for session, _verified, mode, returns in rows:
            for index, decision in enumerate(session.dispatched):
                sampled = _DECISIONS[decision][1]["argumentTokens"]
                if sampled and (mode == "verified-replay" or returns[index]):
                    byte_ids.add(session.argument_head.start_id)
                    byte_ids.update(sampled[:-1])
        scope = nullcontext(_apply_mini_practice_credit(brain, targets, terms, tuple(sorted(byte_ids)),
            source=source, learning_rate=rate, cancelled=cancelled))
    else:
        scope = nap_gradient_step(brain, tuple(module for _path, module in targets), terms,
                                  apply=True, learning_rate=rate, cancelled=cancelled)
    with scope as update:
        if update.applied:
            for session in sessions:
                session._learned = True
        result = {**common, "completed": True, "geometryAfter": list(practice_target_geometry(brain)),
            "nativeUpdate": {"applied": update.applied, "sourceSha256": update.source_sha256,
                "beforeSelectedSha256": update.before_selected_sha256, "afterSelectedSha256": update.after_selected_sha256,
                "changed": update.changed, "selectedOwners": update.selected_owners,
                "ownerDescriptors": update.selected_owners, "terms": update.terms, "loss": update.loss}}
        if result["geometryBefore"] != result["geometryAfter"]:
            raise RuntimeError("practice changed native decision geometry")
    for session in sessions:
        session._learned = True
    return result


__all__ = ["PracticeDecision", "PracticePolicySession", "select_practice_targets", "practice_target_geometry",
           "practice_policy_source_identity", "learn_practice_episodes"]
