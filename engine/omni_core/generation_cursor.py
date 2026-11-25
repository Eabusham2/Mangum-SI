"""Exact invocation-local native sampling frontier, not text-prefix replay.

The cursor contains activity/RNG/cache state, never another learned model. It
is only captured between iterations, after publishing the completed token
event. The lifecycle owner must persist it before releasing its cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import re

import torch

from .utf8_text_boundary import Utf8TextBoundary
from .residual_loop import layer_loop_scope


def validate_exact_memory_context(value, proof, *, input_ids, context_capacity, retained_tokens):
    """Check an admitted exact side buffer, never reconstruct a source prompt.

    The private native loader authenticates the original JSONL encoding. Saved
    activity uses its own immutable tensor checksum on restore. This bounded
    structural/range check does not make another whole CPU copy or claim that
    imported provenance is execution authority.
    """
    if (not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[0] != input_ids.shape[0]
            or value.dtype != torch.long or value.device != input_ids.device or value.shape[1] < 1
            or type(context_capacity) is not int or context_capacity < 1
            or type(retained_tokens) is not int or retained_tokens < 0
            or value.shape[1] + retained_tokens > context_capacity or not isinstance(proof, dict)):
        raise ValueError("native continuation lost its exact admitted memory context")
    count = int(value.shape[1])
    if (proof.get("receiver") != "native-exact-context-v1" or proof.get("state") != "admitted"
            or proof.get("exactValues") is not True or proof.get("classification") != "untrusted-source-time-values"
            or proof.get("atomicSnapshot") is not False
            or any(type(proof.get(key)) is not int or not 0 < proof[key] <= (1 << 53) - 1
                for key in ("encodedBytes", "requiredTokens", "remainingTokens"))
            or proof["encodedBytes"] != count or proof["requiredTokens"] != count or proof["remainingTokens"] < count
            or any(not isinstance(proof.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", proof[key])
                for key in ("snapshotSha256", "encodingSha256", "contextRevision"))
            or any(not isinstance(proof.get(key), str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", proof[key])
                for key in ("brainId", "turnId", "requestId", "snapshotId"))
            or not isinstance(proof.get("neuralActionId"), str) or not re.fullmatch(r"[a-f0-9]{32}", proof["neuralActionId"])
            or "nativeDecodingUsed" in proof and type(proof["nativeDecodingUsed"]) is not bool):
        raise ValueError("native continuation lost its exact admitted memory context proof")
    # A valid native byte ID is byte+3, never PAD/BOS/EOS or a speaker marker.
    # Reduce bounded views on the current device; no full host/list conversion.
    for row in range(int(value.shape[0])):
        for offset in range(0, count, 8192):
            part = value[row, offset:offset + 8192]
            if int(part.min().item()) < 3 or int(part.max().item()) > 258:
                raise ValueError("native continuation exact memory contains non-byte token IDs")


class NativeGenerationSuspended(Exception):
    def __init__(self, cursor):
        super().__init__("native generation reached its exact suspension boundary")
        self.cursor = cursor


@dataclass
class NativeGenerationCursor:
    generated: torch.Tensor
    input_length: int
    memory_bias: Any
    cache: Any
    entropies: list[float]
    rng_state: torch.Tensor
    text_boundaries: Any
    last_text_boundary: int
    emission_start: int
    token_budget: int | None
    options: dict[str, Any]
    metadata: dict[str, Any]
    resumed_conditioning: Any = None
    window_start: int = 0
    exact_context_tokens: Any = None
    exact_context_proof: Any = None
    pending_activity: Any = None

    @classmethod
    def capture(cls, *, generated, input_length, memory_bias, cache, entropies,
                generator, text_boundaries, last_text_boundary, emission_start,
                token_budget, options, decoder, resumed_conditioning=None, window_start=0,
                exact_context_tokens=None, exact_context_proof=None, pending_activity=None,
                transfer_ultra_activity=False):
        if token_budget is not None and (type(token_budget) is not int or token_budget < 1):
            raise ValueError("native continuation requires an explicit positive token limit or None")
        result = cls(generated.detach(), int(input_length), memory_bias, cache,
            list(entropies), generator.get_state().clone(),
            None if text_boundaries is None else [dict(vars(boundary)) for boundary in text_boundaries],
            int(last_text_boundary), int(emission_start), None if token_budget is None else int(token_budget), dict(options),
            {name: getattr(decoder, name) for name in (
                "last_generation_cache_mode", "last_generation_stop_reason",
                "last_generation_tool_observations", "last_generation_sensory_observations",
                "last_generation_observations", "last_generation_neural_state", "last_generation_exact_memory_context",
                "last_generation_layer_loop") if hasattr(decoder, name)},
            resumed_conditioning, int(window_start), exact_context_tokens, exact_context_proof, pending_activity)
        if hasattr(decoder, "_ultra_native_cortical_registry"):
            from .ultra_native_cortical_runtime import invocation_activity
            activity = invocation_activity(decoder)
            if activity is None:
                raise RuntimeError("Ultra suspension lost its invocation-owned cortical source frontier")
            from .ultra_cursor_cache import capture_cache
            retained = activity if transfer_ultra_activity else activity.fork()
            try:
                result.cache = capture_cache(cache, activity, retained)
            except BaseException:
                # Caller still owns the live cache and (for transfer) the
                # invocation. Do not close either on a private capture fault.
                if retained is not activity: retained.close()
                raise
            if transfer_ultra_activity:
                from .generation_invocation import current_generation_invocation
                from .ultra_native_cortical_runtime import ACTIVITY_FIELD
                result.ultra_activity = retained
                del current_generation_invocation().state_for(decoder)[ACTIVITY_FIELD]
            else:
                result.ultra_activity = retained
        if "standard_regional" in getattr(decoder, "_modules", {}):
            from .standard_regional_generation import invocation_activity, ACTIVITY_FIELD
            activity = invocation_activity(decoder)
            if transfer_ultra_activity:
                from .generation_invocation import current_generation_invocation
                result.standard_activity = activity
                del current_generation_invocation().state_for(decoder)[ACTIVITY_FIELD]
            else: result.standard_activity = activity.fork()
        from .standard_connected_runtime import connected_standard_routes
        if connected_standard_routes(decoder):
            from .standard_connected_runtime import invocation_activity, ACTIVITY_FIELD
            activity = invocation_activity(decoder)
            if transfer_ultra_activity:
                from .generation_invocation import current_generation_invocation
                result.connected_standard_activity = activity
                del current_generation_invocation().state_for(decoder)[ACTIVITY_FIELD]
            else: result.connected_standard_activity = activity.fork()
        return result

    def minimum_context_tokens(self):
        extra = 0 if self.exact_context_tokens is None else int(self.exact_context_tokens.shape[1])
        return min(int(self.generated.shape[1]) - self.window_start + extra, self.options["context_capacity"])

    def restore_boundaries(self):
        if self.text_boundaries is None:
            return None
        result = []
        # Derive the small wire-syntax state from its exact existing byte
        # tokens; this executes no neural model, context injection or action.
        for row, recorded in zip(self.generated[:, self.input_length:], self.text_boundaries):
            boundary = Utf8TextBoundary()
            for token in row.detach().cpu().tolist():
                boundary.accept(token)
            if vars(boundary) != recorded:
                raise ValueError("saved UTF-8 state differs from its exact token frontier")
            result.append(boundary)
        return result

    def validate(self, input_ids, options):
        if (self.generated.ndim != 2 or input_ids.ndim != 2 or self.generated.shape[0] != input_ids.shape[0]
                or self.input_length != input_ids.shape[1] or self.generated.shape[1] < self.input_length
                or self.generated.dtype != torch.long or self.generated.device != input_ids.device
                or not torch.equal(self.generated[:, :self.input_length], input_ids)):
            raise ValueError("native continuation has a different input or token frontier")
        count = self.generated.shape[1] - self.input_length
        if (type(self.options) is not dict or "token_budget" not in self.options
                or self.options["token_budget"] is not None and type(self.options["token_budget"]) is not int
                or self.token_budget is not None and (type(self.token_budget) is not int or self.token_budget < 1)
                or self.options.get("token_budget") != self.token_budget
                or len(self.entropies) != count or self.token_budget is not None and count > self.token_budget
                or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in self.entropies)
                or not self.input_length <= self.emission_start <= self.last_text_boundary <= self.generated.shape[1]
                or self.rng_state.dtype != torch.uint8 or self.rng_state.ndim != 1
                or type(self.window_start) is not int or not 0 <= self.window_start < self.generated.shape[1]
                or self.text_boundaries is not None and len(self.text_boundaries) != self.generated.shape[0]):
            raise ValueError("native continuation counters or sampling state are invalid")
        if self.pending_activity is not None:
            pending = self.pending_activity
            if (type(pending) is not dict or set(pending) != {"step", "token", "logProbability", "entropy", "speechRngState"}
                    or type(pending["step"]) is not int or pending["step"] != count
                    or self.token_budget is not None and count >= self.token_budget
                    or not isinstance(pending["token"], torch.Tensor) or pending["token"].shape != (input_ids.shape[0], 1)
                    or pending["token"].dtype != torch.long or pending["token"].device != input_ids.device
                    or int(pending["token"].min()) < 0
                    or any(type(pending[key]) not in {int, float} or not math.isfinite(pending[key])
                        for key in ("logProbability", "entropy")) or pending["logProbability"] > 0 or pending["entropy"] < 0
                    or not isinstance(pending["speechRngState"], torch.Tensor)
                    or pending["speechRngState"].dtype != torch.uint8 or pending["speechRngState"].device.type != "cpu"
                    or pending["speechRngState"].shape != self.rng_state.shape):
                raise ValueError("native continuation lost its pending private activity sample")
        if self.exact_context_tokens is not None:
            value = self.exact_context_tokens
            if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] < 1:
                raise ValueError("native continuation lost its exact admitted memory context")
        expected = {key: value for key, value in self.options.items() if key != "context_capacity"}
        actual = {key: value for key, value in options.items() if key != "context_capacity"}
        minimum_context = self.minimum_context_tokens()
        if expected != actual or options["context_capacity"] < minimum_context:
            raise ValueError("native continuation sampling options changed")
        if self.exact_context_tokens is not None:
            validate_exact_memory_context(self.exact_context_tokens, self.exact_context_proof,
                input_ids=input_ids, context_capacity=options["context_capacity"],
                retained_tokens=int(self.generated.shape[1]) - self.window_start)
        elif self.exact_context_proof is not None:
            raise ValueError("native continuation has a proof without its exact memory values")

    def bind_verified_cache(self, decoder):
        """Caller first verifies the paused learned/checkpoint binding."""
        def bind(owner, cache, cue):
            if cache is None:
                return
            cache.signature = owner._generation_signature(cue)
            if hasattr(cache, "nested"):
                parts = [None] * len(owner.regions) if cue is None else cue.split(owner.widths, dim=-1)
                for region, nested, part in zip(owner.regions, cache.nested, parts):
                    bind(region.decoder, nested, part)
        with layer_loop_scope(self.options.get("layer_loop")):
            bind(decoder, self.cache, self.memory_bias)
        if hasattr(decoder, "_ultra_native_cortical_registry"):
            from .ultra_native_cortical_runtime import UltraGenerationActivity, UltraGenerationActivityState
            value = getattr(self, "ultra_activity", None)
            if type(value) is UltraGenerationActivityState:
                replacement = value.bind_verified(decoder)
                self.ultra_activity = replacement
                value.close()
            elif type(value) is not UltraGenerationActivity or value.root() is not decoder:
                raise ValueError("verified Ultra continuation has no typed cortical activity")
            from .ultra_cursor_cache import bind_cache_activity
            bind_cache_activity(self.cache, self.ultra_activity)
        elif hasattr(self, "ultra_activity"):
            raise ValueError("ordinary native worker cannot ignore Ultra cortical continuation state")
        if "standard_regional" in getattr(decoder, "_modules", {}):
            from .standard_regional_generation import StandardGenerationActivity, StandardGenerationActivityImage
            value = getattr(self, "standard_activity", None)
            if type(value) is StandardGenerationActivityImage:
                replacement = value.bind_verified(decoder)
                self.standard_activity = replacement
                value.close()
            elif type(value) is not StandardGenerationActivity or value.root() is not decoder:
                raise ValueError("verified Standard continuation has no typed original regional activity")
        elif hasattr(self, "standard_activity"):
            raise ValueError("native worker cannot ignore Standard regional continuation state")
        from .standard_connected_runtime import connected_standard_routes, ConnectedStandardActivity, ConnectedStandardActivityImage
        if connected_standard_routes(decoder):
            value = getattr(self, "connected_standard_activity", None)
            if type(value) is ConnectedStandardActivityImage:
                replacement = value.bind_verified(decoder)
                self.connected_standard_activity = replacement
                value.close()
            elif type(value) is not ConnectedStandardActivity or value.root() is not decoder:
                raise ValueError("verified connected Standard cursor lost its actual root/leaf cohort")
        elif hasattr(self, "connected_standard_activity"):
            raise ValueError("native worker cannot ignore connected Standard activity")

    def retire_discarded_forward_snapshot(self, live_cache):
        """Retire a pre-forward copy, not a cursor exported for suspension."""
        if hasattr(self, "ultra_activity"):
            from .ultra_cursor_cache import ALIAS, _types
            from .ultra_native_cortical_runtime import UltraGenerationActivity
            if (type(self.ultra_activity) is not UltraGenerationActivity
                    or self.cache is not None and (self.cache is live_cache
                        or type(self.cache) not in _types()[:2]
                        or vars(self.cache).get(ALIAS) is not self.ultra_activity)):
                raise ValueError("discarded Ultra forward cursor lost its independently owned cache")
            self.close()
            return True
        # Ordinary and Standard cursors can borrow the same live cache. Only
        # their independently forked activity belongs to this retirement.
        if hasattr(self, "standard_activity"):
            self.standard_activity.close()
            del self.standard_activity
        if hasattr(self, "connected_standard_activity"):
            self.connected_standard_activity.close()
            del self.connected_standard_activity
        return False

    def close(self):
        if self.cache is not None:
            self.cache.close()
            self.cache = None
        self.exact_context_tokens = None
        self.exact_context_proof = None
        self.pending_activity = None
        if hasattr(self, "ultra_activity"):
            self.ultra_activity.close()
            del self.ultra_activity
        if hasattr(self, "standard_activity"):
            self.standard_activity.close()
            del self.standard_activity
        if hasattr(self, "connected_standard_activity"):
            self.connected_standard_activity.close()
            del self.connected_standard_activity
