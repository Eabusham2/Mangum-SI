"""Actual generation/codec/policy methods; no brain or decoder constructor.

The forward fixture supplies controlled logits, not a learned language model.
Sampling, output history, Stop/Steer/suspension and safe cursor encoding are
the actual implementation over real tiny Torch tensors and SQLite escrow.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
import ast
import gc
import importlib
import inspect
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import types
import unittest
from unittest.mock import patch

import torch


PACKAGE = "_omni_unbounded_generation_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
model = importlib.import_module(PACKAGE + ".model")
brain_module = importlib.import_module(PACKAGE + ".brain")
offload = importlib.import_module(PACKAGE + ".offload")
history_module = importlib.import_module(PACKAGE + ".generation_history")
cursor_module = importlib.import_module(PACKAGE + ".generation_cursor")
codec = importlib.import_module(PACKAGE + ".execution_state_codec")
cooperative = importlib.import_module(PACKAGE + ".cooperative_generation")
invocations = importlib.import_module(PACKAGE + ".generation_invocation")
paging = importlib.import_module(PACKAGE + ".working_attention_paging")
ledger_module = importlib.import_module(PACKAGE + ".shared_resource_ledger")


class Host(invocations.GenerationMetadataOwner):
    generate = model.OmniDecoder.generate
    _generate_scoped = model.OmniDecoder._generate_scoped
    _generate_scoped_iter = model.OmniDecoder._generate_scoped_iter
    _generate_scoped_iter_impl = model.OmniDecoder._generate_scoped_iter_impl

    def __init__(self, pager, *, eos_after=700, byte_ids=None):
        self._modules = {}  # Explicitly no optional Standard regional module in this inert forward host.
        self.pager, self.eos_after = pager, eos_after
        self.config = types.SimpleNamespace(max_seq_len=16)
        self.calls, self.windows = 0, []
        self.byte_ids = byte_ids or [ord("A") + 3]
        self.last_generation_stop_reason = "not-started"

    def eval(self):
        return self

    def _working_pager(self):
        return self.pager

    def modules(self):
        return iter((self,))

    def named_modules(self):
        return iter((("", self),))

    def _isolated_generation_logits(self, window, _cue):
        self.windows.append(int(window.shape[1]))
        value = 2 if self.calls >= self.eos_after else self.byte_ids[self.calls % len(self.byte_ids)]
        self.calls += 1
        logits = torch.full((window.shape[0], 259), -float("inf"), device=window.device)
        logits[:, value] = 0
        return logits, torch.zeros((1, 2), device=window.device)

    def _generation_step(self, window, cue, _cache):
        logits, self.last_generation_neural_state = self._isolated_generation_logits(window, cue)
        return logits, None


class UnboundedGenerationTests(unittest.TestCase):
    def setUp(self):
        self.scope = ExitStack()
        self.addCleanup(self.scope.close)
        self.scope.enter_context(patch.dict(os.environ, {}, clear=True))
        self.folder = self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-response-history-"))
        self.root = Path(self.folder)
        # Retire native views/readers before deleting their real escrow DB.
        # This callback runs after later reader/pager callbacks, before the
        # earlier TemporaryDirectory cleanup; it is not production GC policy.
        self.scope.callback(self.retire_history)
        self.scope.enter_context(patch.object(model.OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden")))
        self.scope.enter_context(patch.object(brain_module.AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden")))
        self.reading = offload.ResourceReading(32 * offload.GIB, 31 * offload.GIB,
            offload.MIB, 128 * offload.GIB, 100 * offload.GIB)
        self.ledger = ledger_module.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = offload.ResourcePolicy(self.root, reading_provider=lambda: self.reading,
            shared_resource_owner_id="response-fixture", shared_storage_pool_bytes=offload.MIB,
            shared_ledger=self.ledger)
        self.pager = paging.WorkingAttentionPager(self.root / "pages", resource_policy=self.policy,
            resident_budget_bytes=4096, scratch_budget_bytes=offload.MIB, device_tile_budget_bytes=64)
        self.scope.callback(self.pager.close)
        self.prompt = torch.tensor([[1, 259, 260]], dtype=torch.long)

    @staticmethod
    def retire_history():
        gc.collect()
        history_module.retry_generation_history_cleanup()

    def test_default_has_no_tier_context_or_activity_response_ceiling(self):
        for tier in ("micro", "personal", "gpu", "workstation"):
            for extended in (False, True):
                config = model.OmniConfig.from_external({"hardwareTier": tier, "extendedWorkingMemory": extended,
                    "contextWindowTokens": 2048})
                self.assertEqual([config.generation_token_budget(d) for d in (0, .5, 1)], [None] * 3)
        owner = types.SimpleNamespace(_explicit_response_length_constraint=brain_module.AdaptiveBrain._explicit_response_length_constraint,
            tokenizer=types.SimpleNamespace(encode=lambda text: list(text.encode("utf8"))))
        budget, trace = brain_module.AdaptiveBrain._response_generation_budget(owner, "Explain the complete design.",
            cognitive_demand=1, caller_limit=None)
        self.assertIsNone(budget)
        self.assertIsNone(trace["stateCeilingTokens"])
        self.assertIsNone(trace["stateLengthHead"])
        self.assertEqual(trace["source"], "natural-completion-resource-guarded")
        limited, trace = brain_module.AdaptiveBrain._response_generation_budget(owner, "Explain the complete design.",
            cognitive_demand=0, caller_limit=900)
        self.assertEqual(limited, 900)
        self.assertEqual(trace["source"], "explicit-caller-response-length")
        explicit, trace = brain_module.AdaptiveBrain._response_generation_budget(owner, "Reply in two words.",
            cognitive_demand=1, caller_limit=900)
        self.assertLess(explicit, 900)
        self.assertEqual(trace["source"], "explicit-user-response-length")

    def test_natural_eos_past_old_512_and_context_uses_growing_real_ram_promises_not_tile_cap(self):
        owner, actions, reservations = Host(self.pager), [], []
        original = self.policy.reserve_ram
        def reserve(size, purpose):
            reservations.append((size, purpose, owner.calls))
            return original(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=reserve):
            generated, entropies = owner.generate(self.prompt, seed=18, use_cache=False,
                activity_callback=lambda _state, step, _entropy: actions.append(step))
        self.assertEqual(generated.shape[1] - self.prompt.shape[1], 701)
        self.assertEqual(len(entropies), 701)
        self.assertEqual(actions, list(range(701)))
        self.assertEqual(owner.last_generation_stop_reason, "learned-boundary")
        self.assertLessEqual(max(owner.windows), owner.config.max_seq_len)
        admissions = [(size, calls) for size, purpose, calls in reservations if purpose == "growing response token history"]
        self.assertEqual([calls for _size, calls in admissions], list(range(0, 701, 64)))
        self.assertLess(admissions[0][0], 100000)
        self.assertLess(admissions[-1][0], 300000)
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        view = generated.detach()[:, 1:]
        del generated
        gc.collect()
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        del view
        gc.collect()
        history_module.retry_generation_history_cleanup()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_explicit_caller_budget_and_immediate_stop_steer_are_preserved(self):
        owner = Host(self.pager)
        generated, entropies = owner.generate(self.prompt, max_new_tokens=7, use_cache=False)
        self.assertEqual(len(entropies), 7)
        self.assertEqual(owner.last_generation_stop_reason, "token-budget")
        del generated
        for field, reason in (("cancelled", "cancelled"), ("steer_check", "steered")):
            owner = Host(self.pager)
            emitted = []
            generated, entropies = owner.generate(self.prompt, use_cache=False,
                token_callback=lambda value, *_: emitted.extend(value.reshape(-1).tolist()),
                **{field: lambda: len(emitted) >= 5})
            self.assertEqual(len(entropies), 5)
            self.assertEqual(owner.calls, 5)
            self.assertEqual(owner.last_generation_stop_reason, reason)
            del generated

    def test_unbounded_utf8_allows_full_scalars_after_old_budget_without_wire_truncation(self):
        encoded = "𐐀".encode("utf8")
        owner = Host(self.pager, eos_after=560, byte_ids=[value + 3 for value in encoded])
        emitted = []
        output, entropy = owner.generate(self.prompt, use_cache=False,
            token_callback=lambda value, *_: emitted.extend(value.reshape(-1).tolist()))
        self.assertEqual(bytes(value - 3 for value in emitted if value != 2).decode("utf8"), "𐐀" * 140)
        self.assertEqual(len(entropy), 561)
        self.assertEqual(output[0, -1].item(), 2)
        self.assertEqual(owner.last_generation_stop_reason, "learned-boundary")

    def test_real_quota_refusal_suspends_before_next_forward_and_resumes_without_actions_or_tokens_replayed(self):
        owner, emitted, actions, boundaries = Host(self.pager, eos_after=70), [], [], []
        def act(_state, step, _entropy):
            actions.append(step)
            if len(actions) == 64:
                self.reading = replace(self.reading, available_memory_bytes=0)
        options = dict(seed=31, use_cache=False,
            token_callback=lambda value, *_: emitted.extend(value.reshape(-1).tolist()), activity_callback=act,
            suspension_check=lambda: boundaries.append(owner.calls) or False)
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as paused:
            owner.generate(self.prompt, **options)
        cursor = paused.exception.cursor
        self.assertIsInstance(paused.exception.resource_pause, offload.NeuralStateResourcePause)
        self.assertEqual(owner.calls, 64)
        self.assertEqual(actions, list(range(64)))
        self.assertEqual(cursor.generated.shape[1] - cursor.input_length, 64)
        self.assertIsNone(cursor.token_budget)
        self.assertIsNone(cursor.options["token_budget"])
        cursor.validate(self.prompt, cursor.options)
        self.assertEqual(boundaries[-2:], [64, 64])
        self.reading = replace(self.reading, available_memory_bytes=31 * offload.GIB)
        generated, entropies = owner.generate(self.prompt, resume_cursor=cursor, **options)
        self.assertEqual(owner.calls, 71)
        self.assertEqual(actions, list(range(71)))
        self.assertEqual(emitted, generated[0, self.prompt.shape[1]:].tolist())
        self.assertEqual(len(entropies), 71)
        cursor.close()

    def test_unbounded_cursor_roundtrips_actual_safe_codec_and_cannot_resume_as_a_different_limit(self):
        owner = Host(self.pager, eos_after=72)
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as paused:
            owner.generate(self.prompt, seed=12, use_cache=False, suspension_check=lambda: owner.calls >= 65)
        cursor = paused.exception.cursor
        snapshot = self.root / "snapshot"
        snapshot.mkdir()
        writer = codec.ExecutionStateWriter(snapshot, policy=self.policy)
        tree = writer.encode(cursor)
        reader = codec.ExecutionStateReader(snapshot, writer.files, pager=self.pager, device="cpu", policy=self.policy)
        self.scope.callback(reader.close)
        restored = reader.decode(tree)
        restored.validate(self.prompt, restored.options)
        self.assertIsNone(restored.token_budget)
        self.assertEqual(restored.options, cursor.options)
        self.assertTrue(torch.equal(restored.rng_state, cursor.rng_state))
        with self.assertRaisesRegex(ValueError, "sampling options"):
            restored.validate(self.prompt, {**restored.options, "token_budget": 100})
        resumed = Host(self.pager, eos_after=72)
        resumed.calls = owner.calls
        output, entropy = resumed.generate(self.prompt, seed=12, use_cache=False, resume_cursor=restored)
        self.assertEqual(len(entropy), 73)
        self.assertEqual(output[0, -1].item(), 2)
        cursor.close()

    def test_private_cooperative_generation_grows_the_same_unbounded_history(self):
        owner = Host(self.pager, eos_after=520)
        session = cooperative.CooperativeNativeGeneration(owner, self.prompt, seed=72, use_cache=False)
        self.scope.callback(session.close)
        while not session.done:
            session.advance()
        self.assertEqual(len(session.result[1]), 521)
        self.assertEqual(session.stop_reason, "learned-boundary")
        self.assertEqual(len(session.log_probabilities), 521)
        self.assertEqual(owner.last_generation_stop_reason, "not-started")

    def test_unbounded_private_activity_resumes_its_unspoken_sample_without_forward_or_action_replay(self):
        owner, actions, pause = Host(self.pager, eos_after=5), [], [True]
        def activity(_state, step, _entropy):
            if step == 2 and pause[0]:
                raise model.NativeActivitySuspended()
            actions.append(step)
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as suspended:
            owner.generate(self.prompt, seed=91, use_cache=False, activity_callback=activity)
        cursor = suspended.exception.cursor
        self.assertEqual(owner.calls, 3)
        self.assertEqual(actions, [0, 1])
        self.assertIsNone(cursor.token_budget)
        cursor.validate(self.prompt, cursor.options)
        self.assertEqual(cursor.pending_activity["step"], 2)
        pause[0] = False
        output, entropy = owner.generate(self.prompt, seed=91, use_cache=False,
            activity_callback=activity, resume_cursor=cursor)
        self.assertEqual(owner.calls, 6)
        self.assertEqual(actions, list(range(6)))
        self.assertEqual(len(entropy), 6)
        self.assertEqual(output[0, -1].item(), 2)
        cursor.close()

    def test_none_cursor_budget_must_be_explicit_and_cannot_be_a_bool_alias(self):
        owner = Host(self.pager)
        with self.assertRaises(cursor_module.NativeGenerationSuspended) as suspended:
            owner.generate(self.prompt, use_cache=False, suspension_check=lambda: True)
        cursor = suspended.exception.cursor
        cursor.validate(self.prompt, cursor.options)
        del cursor.options["token_budget"]
        with self.assertRaisesRegex(ValueError, "counters or sampling state"):
            cursor.validate(self.prompt, cursor.options)
        cursor.options["token_budget"] = True
        cursor.token_budget = 1
        with self.assertRaisesRegex(ValueError, "counters or sampling state"):
            cursor.validate(self.prompt, cursor.options)
        cursor.close()

    def test_actual_finalizer_reaches_precommit_with_correct_unbounded_and_explicit_stop_telemetry(self):
        # The original body now sits behind admitted frontier custody. This
        # precommit telemetry fixture exercises that body, not source restore.
        actual = brain_module.AdaptiveBrain._finish_chat_admitted
        tree = ast.parse(textwrap.dedent(inspect.getsource(actual)))
        keys = {node.slice.value for node in ast.walk(tree) if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name) and node.value.id == "context"
            and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)}
        class AtPrecommit(Exception):
            pass
        for budget, count, reason, expected, truncated in ((None, 700, "learned-boundary", "learned-boundary", False),
                (4, 4, "token-budget", "token-budget", True), (4, 4, "learned-boundary", "learned-boundary", False),
                (None, 3, "steered", "steered", False)):
            with self.subTest(budget=budget, reason=reason):
                context = dict.fromkeys(keys)
                context.update(generated=torch.cat((self.prompt, torch.full((1, count), 68, dtype=torch.long)), dim=1),
                    prompt_ids=self.prompt, generation_tokens=budget, private_generation_steered=False, proposed_actions=[],
                    decoder_training_before_generation=False)
                owner = types.SimpleNamespace(config=types.SimpleNamespace(hardware_tier="personal"),
                    decoder=types.SimpleNamespace(last_generation_stop_reason=reason, train=lambda _value: None),
                    tokenizer=types.SimpleNamespace(decode=lambda _tokens: "A"), resource_policy=self.policy,
                    _release_training_allocator_cache=lambda *_: None)
                observed = {}
                def stop(kind, _payload):
                    self.assertEqual(kind, "phase")
                    state = sys._getframe(1).f_locals
                    observed.update(reason=state["generation_stop_reason"], truncated=state["generation_budget_truncated"])
                    raise AtPrecommit()
                with self.assertRaises(AtPrecommit):
                    actual(owner, context, stream_callback=stop)
                self.assertEqual(observed, {"reason": expected, "truncated": truncated})

    def test_output_storage_cleanup_failure_retains_exact_retryable_lease_custody(self):
        original = self.policy.reserve_ram
        failures = []
        class Once:
            def __init__(self, lease):
                self.lease, self.failed = lease, False
            def release(self):
                if not self.failed:
                    self.failed = True
                    failures.append(True)
                    raise OSError("retirement acknowledgement fault")
                return self.lease.release()
        with patch.object(self.policy, "reserve_ram", side_effect=lambda size, purpose: Once(original(size, purpose))):
            owner = Host(self.pager, eos_after=1)
            output, _entropy = owner.generate(self.prompt, use_cache=False)
        del output
        gc.collect()
        with self.assertRaises(history_module.GenerationHistoryCustodyError):
            history_module.retry_generation_history_cleanup()
        self.assertTrue(failures)
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        history_module.retry_generation_history_cleanup()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_status_only_reaps_expired_history_but_preserves_live_detached_views(self):
        owner = Host(self.pager, eos_after=1)
        output, _entropy = owner.generate(self.prompt, use_cache=False)
        view = output.detach()[:, 1:]
        del output
        gc.collect()
        self.policy.status()
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        del view
        gc.collect()
        self.policy.status()
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_exact_window_success_does_not_mistake_a_callers_handled_exception_for_stop(self):
        actual = self.policy.reserve_ram(4096, "exact memory joined input window")
        fault, attempts = OSError("exact window grant did not acknowledge release"), []

        class Lease:
            def release(self):
                attempts.append(actual)
                if len(attempts) == 1:
                    raise fault
                return actual.release()

        held = history_module.ExactWindowRetirement()
        held.lease = Lease()
        try:
            raise ValueError("handled by the outer caller, unrelated to this window")
        except ValueError:
            with self.assertRaises(OSError) as raised:
                held.retire()
        self.assertIs(raised.exception, fault)
        self.assertIs(fault.exact_window_retirement_owner, held)
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        history_module.retry_generation_history_cleanup()
        held.retire()
        self.assertEqual(attempts, [actual, actual])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual Metal readback required")
    def test_metal_calibration_keeps_original_stop_and_its_exact_retryable_host_grant(self):
        matrix = importlib.import_module(PACKAGE + ".metal_packed_i8_matrix")
        output = torch.tensor([[0., -0.]], dtype=torch.float32, device="mps")
        stop = InterruptedError("fixture stopped after the actual baseline readback")
        fault = OSError("host proof grant release did not acknowledge")
        attempts, issued = [], []
        def reserve(size, purpose):
            actual = self.policy.reserve_ram(size, purpose)
            issued.append((actual, size, purpose))
            class Lease:
                def release(self):
                    attempts.append(actual)
                    if len(attempts) == 1: raise fault
                    return actual.release()
            return Lease()

        with self.assertRaises(InterruptedError) as raised:
            with matrix._calibration_output_check(output, reserve) as verify:
                self.assertIsNotNone(verify)
                self.assertTrue(verify(True))
                raise stop
        self.assertIs(raised.exception, stop)
        self.assertIs(stop.metal_calibration_cleanup_error, fault)
        (actual, size, purpose), = issued
        self.assertEqual(size, 65536 + 2 * output.numel() * output.element_size())
        self.assertEqual(purpose, "Metal calibration exact-output host buffers")
        self.assertEqual(attempts, [actual])
        self.assertGreater(self.ledger.status()["ramEscrowBytes"], 0)
        self.assertIsNotNone(stop.metal_calibration_retirement_owner.lease)
        history_module.retry_generation_history_cleanup()
        self.assertEqual(attempts, [actual, actual])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_status_retirement_is_reentrancy_guarded_and_does_not_import_an_unloaded_helper(self):
        original, calls = self.policy.reserve_ram, []
        policy = self.policy
        class NestedStatus:
            def __init__(self, lease): self.lease = lease
            def release(self):
                calls.append(1)
                policy.status()
                self.lease.release()
        with patch.object(self.policy, "reserve_ram", side_effect=lambda size, purpose: NestedStatus(original(size, purpose))):
            owner = Host(self.pager, eos_after=1)
            output, _entropy = owner.generate(self.prompt, use_cache=False)
        del output
        gc.collect()
        self.policy.status()
        self.assertEqual(calls, [1])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)
        name = PACKAGE + ".generation_history"
        with patch.dict(sys.modules):
            del sys.modules[name]
            self.policy.status()
            self.assertNotIn(name, sys.modules)


if __name__ == "__main__":
    unittest.main()
