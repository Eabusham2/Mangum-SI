"""Actual control-method extraction with inert arrays; no torch or brain runs.

This proves sequencing/RNG/ledger contracts, not neural decisions or quality.
"""
from __future__ import annotations

import ast
import copy
import math
import re
import struct
import types
import unittest
from contextlib import nullcontext
from pathlib import Path

from test_ponder_episode_provenance import Ledger, FRONTIERS, FRAMES

ENGINE = (Path(__file__).resolve().parents[2] / "engine")


def method(path, name, namespace):
    namespace.setdefault("NativePonderSuspended", FRONTIERS.NativePonderSuspended)
    namespace.setdefault("NativeActivitySuspended", FRONTIERS.NativeActivitySuspended)
    tree = ast.parse((ENGINE / path).read_text())
    node = copy.deepcopy(next(value for value in ast.walk(tree)
        if isinstance(value, ast.FunctionDef) and value.name == name))
    node.decorator_list = []
    body = [ast.parse("from __future__ import annotations").body[0], node]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), path, "exec"), namespace)
    return namespace[name]


class Array:
    device = "inert"
    ndim = 2
    dtype = "long"
    def __init__(self, values): self.values = list(values)
    @property
    def shape(self): return (1, len(self.values))
    def __getitem__(self, key): return Array(self.values[key[1]])
    def __eq__(self, value): return types.SimpleNamespace(all=lambda: all(item == value for item in self.values))
    def detach(self): return self
    def cpu(self): return self
    def contiguous(self): return self
    def element_size(self): return 8
    def min(self): return types.SimpleNamespace(item=lambda: min(self.values))
    def max(self): return types.SimpleNamespace(item=lambda: max(self.values))
    def numpy(self): return types.SimpleNamespace(tobytes=lambda: b"".join(struct.pack("<q", value) for value in self.values))


class Rng:
    def __init__(self, **_): self.state = 0
    def manual_seed(self, _): return self
    def get_state(self): return self.state
    def set_state(self, value): self.state = value


class Vector(Array):
    def __add__(self, other): return Vector([self.values[0] + other.values[0]])
    def __mul__(self, scalar): return Vector([self.values[0] * scalar])
    __rmul__ = __mul__


class CognitionSpeechBoundary(unittest.TestCase):
    def test_actual_exact_input_lane_is_admitted_before_ack_never_emitted_and_reaches_forward(self):
        self.exact_input()

    def test_natural_eos_services_pending_exact_context_without_deadlocking_or_publishing_eos(self):
        self.exact_input(late=True)

    def exact_input(self, late=False):
        original_device = Array.device
        Array.device = types.SimpleNamespace(type="cpu")
        self.addCleanup(lambda: setattr(Array, "device", original_device))
        events, windows, published, leases, occupancy = [], [], [], [], []
        proof = {"receiver": "native-exact-context-v1", "state": "admitted", "requiredTokens": 3,
            "encodedBytes": 3, "remainingTokens": 6,
            "encodingSha256": __import__("hashlib").sha256(b"CDE").hexdigest(),
            "exactValues": True, "snapshotId": "snapshot", "snapshotSha256": "a" * 64,
            "requestId": "memory-request", "brainId": "root", "turnId": "turn", "neuralActionId": "c" * 32,
            "contextRevision": "b" * 64, "classification": "untrusted-source-time-values", "atomicSnapshot": False}
        class Input:
            received = False
            ready = not late
            def __call__(self, *_): return {}
            def note_context_occupancy(self, count):
                assert 0 <= count <= 8
                occupancy.append(count)
            def take_exact_memory_context(self, **capacity):
                if self.received or not self.ready: return None
                self.received = True
                self_hash = capacity["context_revision"]()
                assert len(self_hash) == 64
                proof["contextRevision"] = self_hash
                assert capacity["retained_tokens"] == 2 and capacity["max_context_tokens"] == 8
                def commit():
                    assert occupancy[-1] == 5
                    events.append("native-retention-ack")
                return types.SimpleNamespace(tokens=Array([70, 71, 72]), proof=proof,
                    commit=commit, reject=lambda error: events.append(str(error)),
                    release=lambda: events.append("temporary-admission-released"))
            def wait_for_evidence(self, *_args, service_exact_context=None):
                if not self.received:
                    self.ready = True
                    service_exact_context()
                return {}
        class Lease:
            def __init__(self): self.released = False
            def mark_allocated(self, size): self.size = size
            def release(self): self.released = True
        def reserve(_size, _label):
            lease = Lease(); leases.append(lease); return lease
        pager = types.SimpleNamespace(resource_policy=types.SimpleNamespace(reserve_ram=reserve))
        inputs = Input()
        def forward(window, _cue, _cache):
            if inputs.received: self.assertEqual(events[:2], ["native-retention-ack", "temporary-admission-released"])
            else: self.assertEqual(events, [])
            windows.append(window.values)
            host.last_generation_neural_state = Array([0])
            return "logits", None
        samples = iter([2, 100, 2] if late else [100, 2])
        space = {"torch": types.SimpleNamespace(Generator=Rng, Tensor=Array, long="long",
                cat=lambda values, dim: Array([item for value in values for item in value.values])),
            "Mapping": dict, "world_callback": lambda value: value, "hashlib": __import__("hashlib"), "json": __import__("json"),
            "sample_native_token": lambda *_args, **_options: (Array([next(samples)]), -.1, .3),
            "dispatch_reply_sample": lambda _owner, **kw: kw["ordinary"](),
            "WorkingAttentionCancelled": type("WorkingAttentionCancelled", (Exception,), {})}
        for key in ("reusable_cached_sampling_operation", "full_prefix_sampling_operation", "cached_sampling_operation"): space[key] = None
        space["validate_exact_memory_context"] = method("omni_core/generation_cursor.py", "validate_exact_memory_context",
            {"torch": space["torch"], "re": re})
        run = method("omni_core/model.py", "_generate_scoped_iter", space)
        host = types.SimpleNamespace(eval=lambda: None, config=types.SimpleNamespace(max_seq_len=8),
            _generation_step=forward, _working_pager=lambda: pager)
        result = list(run(host, Array([1, 260]), max_new_tokens=2, printable_only=False,
            conditioning_callback=inputs, token_callback=lambda tokens, *_: published.extend(tokens.values)))
        self.assertEqual(published, [100, 2])
        expected = [[70, 71, 72, 1, 260], [70, 71, 72, 1, 260, 100]]
        self.assertEqual(windows, [[1, 260], *expected] if late else expected)
        self.assertEqual(len(result), 2)
        self.assertTrue(all(lease.released for lease in leases))
        self.assertEqual([lease.size for lease in leases], [40, 48])
        self.assertEqual(len(host.last_generation_exact_memory_context), 1)
        self.assertTrue(host.last_generation_exact_memory_context[0]["nativeDecodingUsed"])
        self.assertTrue(host.last_generation_exact_memory_context[0]["separateInputLane"])
        self.assertEqual(occupancy, [2, 5, 5, 6] if late else [2, 5, 6])

    def test_observation_bridge_forwards_only_current_exact_provider_occupancy(self):
        make = method("omni_core/brain.py", "_generation_observation_callback", {})
        note = lambda count: count
        take = lambda **capacity: capacity
        provider = types.SimpleNamespace(supports_exact_memory_context=True,
            take_exact_memory_context=take, note_context_occupancy=note)
        callback = make(types.SimpleNamespace(), provider)
        self.assertIs(callback.take_exact_memory_context, take)
        self.assertIs(callback.note_context_occupancy, note)
        legacy = make(types.SimpleNamespace(), types.SimpleNamespace())
        self.assertFalse(hasattr(legacy, "take_exact_memory_context"))
        self.assertFalse(hasattr(legacy, "note_context_occupancy"))

    def test_actual_activity_callback_keeps_same_prefix_decisions_and_saved_frontier(self):
        selected, emitted = [], []
        choices = iter([
            [{"kind": "ponder", "confidence": .99, "arguments": {}}],
            [{"kind": "ponder", "confidence": .99, "arguments": {}}], []])
        def ponder(*_args, **options):
            selected.append(options["registered"])
            return Vector([len(selected)]), {"completed": True, "passes": 1, "stop_reason": "learned-action-transition"}
        host = types.SimpleNamespace(config=types.SimpleNamespace(vocab_size=261, max_seq_len=100),
            decoder=types.SimpleNamespace(action_policy=lambda _: Vector([1]), internal_action_policy=lambda _: Vector([2])),
            _select_structured_actions=lambda *_args, **_options: ({}, next(choices)),
            _selected_native_ponder=ponder)
        space = {"torch": types.SimpleNamespace(Tensor=Vector, tanh=lambda value: value, no_grad=nullcontext),
            "math": math, "decode_ponder_self_report": lambda *_args, **_options: None,
            "emit_registered_action": lambda _emit, action: emitted.append(action)}
        make = method("omni_core/brain.py", "_generation_activity_callback", space)
        ledger = Ledger("actual-callback")
        options = dict(schemas=[], input_text="actual input", assembly_ids=[], organic_state={},
            action_cue=Vector([0]), ledger=ledger, seed=10, emit=lambda *_: None)
        callback = make(host, **options)
        for _ in range(2): self.assertTrue(callback(Vector([0]), 0, .3)["recomputeBeforeSpeech"])
        self.assertEqual(callback(Vector([0]), 0, .3), {"stop": False})
        self.assertEqual([action["selectionDecision"] for action in selected], [0, 1])
        self.assertEqual([action["selectionStep"] for action in selected], [0, 0])
        self.assertEqual(callback.suspension_state()["decisionIndex"], 2)
        resumed = make(host, **options, continuation_state=callback.suspension_state())
        self.assertEqual(resumed.suspension_state()["decisionIndex"], 2)
        self.assertEqual(len(emitted), 2)

    def test_actual_cooperative_owner_does_not_score_internal_yields_as_output(self):
        tree = ast.parse((ENGINE / "omni_core/cooperative_generation.py").read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        for node in ast.walk(owner):
            if isinstance(node, ast.FunctionDef): node.decorator_list = []
        space = {"_ABSENT": object(), "_FIELDS": ("last_generation_stop_reason",), "nullcontext": nullcontext,
            "GenerationInvocation": FRAMES.GenerationInvocation, "GenerationMetadataOwner": FRAMES.GenerationMetadataOwner,
            "NativeGenerationSuspended": type("NativeGenerationSuspended", (Exception,), {})}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[owner], type_ignores=[])), "actual-cooperative-owner", "exec"), space)
        def stream(*_, **__):
            yield {"step": 0, "internal": True, "entropy": .3, "terminal": False}
            yield {"step": 0, "logProbability": -.2, "entropy": .3, "terminal": False}
            return Array([1, 260, 100]), [.3]
        decoder = types.SimpleNamespace(config=types.SimpleNamespace(max_seq_len=10),
            _generate_scoped_iter=stream, _working_pager=lambda: None)
        decoder.modules = lambda: [decoder]
        session = space["CooperativeNativeGeneration"](decoder, Array([1, 260]))
        self.assertTrue(session.advance()["internal"])
        self.assertEqual(session.log_probabilities, [])
        session.advance()
        self.assertEqual(session.log_probabilities, [-.2])
        self.assertFalse(session.done)
        session.advance()
        self.assertTrue(session.done)
        self.assertTrue(session.closed)

    def test_actual_loop_discards_preponder_token_then_allows_repeated_ponder_and_speech(self):
        sampled, published, cache_closes = [], [], []
        activities = iter([7, 8, None, 9, None, None])
        call = 0
        def sample(_logits, generator, **_):
            nonlocal call
            sampled.append(generator.get_state())
            generator.state += 1
            token = [88, 89, 100, 90, 101, 2][call]
            call += 1
            return Array([token]), -.1, .3
        def forward(window, cue, cache):
            host.last_generation_neural_state = Array([cue.values[0] if cue else 0])
            return "logits", types.SimpleNamespace(close=lambda: cache_closes.append(True))
        def activity(_hidden, _step, _entropy):
            refined = next(activities)
            return {} if refined is None else {"memoryBias": Array([refined]), "recomputeBeforeSpeech": True}
        torch = types.SimpleNamespace(Generator=Rng, Tensor=Array,
            cat=lambda values, dim: Array([item for value in values for item in value.values]),
            isfinite=lambda _: types.SimpleNamespace(all=lambda: True))
        space = {"torch": torch, "Mapping": dict,
            "world_callback": lambda value: value,
            "sample_native_token": sample,
            "dispatch_reply_sample": lambda _owner, **kw: kw["ordinary"](),
            "WorkingAttentionCancelled": type("WorkingAttentionCancelled", (Exception,), {})}
        # The actual dispatcher receives these alternate consumers but the
        # inert path executes only the real ordinary callback above.
        for key in ("reusable_cached_sampling_operation", "full_prefix_sampling_operation", "cached_sampling_operation"):
            space[key] = None
        run = method("omni_core/model.py", "_generate_scoped_iter", space)
        host = types.SimpleNamespace(eval=lambda: None, config=types.SimpleNamespace(max_seq_len=100),
            _generation_step=forward, _working_pager=lambda: None)
        events = list(run(host, Array([1, 260]), max_new_tokens=3, printable_only=False,
            activity_callback=activity, token_callback=lambda token, *_: published.extend(token.values)))
        self.assertEqual(published, [100, 101, 2])
        self.assertEqual([event["step"] for event in events if event.get("internal")], [0, 0, 1])
        self.assertEqual([event["step"] for event in events if not event.get("internal")], [0, 1, 2])
        self.assertEqual(sampled, [0, 0, 0, 1, 1, 2])
        self.assertEqual(len(cache_closes), 3)
        self.assertEqual(host.last_generation_stop_reason, "learned-boundary")

    def test_ponder_decisions_at_same_speech_offset_remain_distinct_and_resume_exactly(self):
        ledger = Ledger("same-prefix")
        action = {"kind": "ponder", "arguments": {"organic": True}}
        first = ledger.register(action, step=0, phase="pre-speech", decision_index=0)
        second = ledger.register(action, step=0, phase="pre-speech", decision_index=1)
        self.assertNotEqual(first["actionId"], second["actionId"])
        self.assertIsNone(ledger.register(action, step=0, phase="pre-speech", decision_index=1))
        restored = Ledger.from_suspension_state(copy.deepcopy(ledger.suspension_state()), "same-prefix")
        self.assertIsNone(restored.register(action, step=0, phase="pre-speech", decision_index=1))
        self.assertIsNotNone(restored.register(action, step=0, phase="pre-speech", decision_index=2))
        for invalid in (-1, True, 1.5):
            with self.assertRaises(ValueError): restored.register(action, step=0, phase="pre-speech", decision_index=invalid)

    def test_same_host_effect_is_not_repeated_by_a_new_internal_decision(self):
        ledger = Ledger("effects")
        action = {"kind": "tool", "toolId": "system.files", "action": "write", "arguments": {"path": "fixture"}}
        self.assertIsNotNone(ledger.register(action, step=0, phase="pre-speech", decision_index=0))
        self.assertIsNone(ledger.register(action, step=0, phase="pre-speech", decision_index=1))


if __name__ == "__main__": unittest.main()
