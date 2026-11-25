"""Inert decoder metadata/control owners, never a neural model."""
from __future__ import annotations

import ast
import copy
import importlib.util
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("pure_generation_invocation", CORE / "generation_invocation.py")
frames = importlib.util.module_from_spec(spec); spec.loader.exec_module(frames)
tree = ast.parse((CORE / "cooperative_generation.py").read_text())
tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
namespace = {"__name__": "omni_core._inert_cooperative_test", "__package__": "omni_core",
    "torch": torch, "nullcontext": nullcontext, "GenerationInvocation": frames.GenerationInvocation,
    "GenerationMetadataOwner": frames.GenerationMetadataOwner, "GENERATION_FIELDS": frames.GENERATION_FIELDS,
    "NativeGenerationSuspended": type("NativeGenerationSuspended", (Exception,), {})}
exec(compile(ast.fix_missing_locations(tree), "inert-cooperative-session", "exec"), namespace)
Session = namespace["CooperativeNativeGeneration"]


class Owner(frames.GenerationMetadataOwner):
    pass


class InertDecoder(Owner):
    def __init__(self, *, legacy=False, fail=False):
        self.config = SimpleNamespace(max_seq_len=16)
        self.last_generation_stop_reason = "outside"
        self.last_generation_observations = [{"kept": [1]}]
        self.child = SimpleNamespace() if legacy else Owner()
        self.child.last_generation_stop_reason = "child-outside"
        self.fail = fail
    def modules(self): return iter((self, self.child))
    def named_modules(self): return iter((("", self), ("child", self.child)))
    def _working_pager(self): return None
    def _generate_scoped_iter(self, input_ids, **options):
        for step in range(2):
            self.last_generation_stop_reason = str(options["seed"])
            self.child.last_generation_stop_reason = "child-" + str(options["seed"])
            self.last_generation_neural_state = input_ids + step
            self.last_expert_activation = {"branch": options["seed"]}
            if self.fail: raise ValueError("inert decoder failure")
            yield {"step": step, "entropy": .5, "logProbability": -.1, "terminal": False}
        self.last_generation_stop_reason = "done"
        return torch.cat((input_ids, input_ids[:, :2]), 1), [.5, .5]


class GenerationInvocationTests(unittest.TestCase):
    def test_loop_reports_include_nested_owners_but_never_old_public_counters(self):
        owner = InertDecoder()
        owner.last_generation_layer_loop = {"windows": 50}
        owner.child.last_generation_layer_loop = {"windows": 60}
        session = Session(owner, torch.tensor([[1, 2, 3]]), seed=7, layer_loop={"inert": True})
        self.assertEqual(session.layer_loop_evidence()["owners"], {})
        with session.invocation.activate():
            owner.child.last_generation_layer_loop = {"windows": 2, "window": [1, 5]}
        evidence = session.layer_loop_evidence()
        self.assertEqual(evidence["owners"], {"child": {"windows": 2, "window": [1, 5]}})
        self.assertFalse(evidence["correctnessProven"])
        evidence["owners"]["child"]["window"].append(99)
        self.assertEqual(session.layer_loop_evidence()["owners"]["child"]["window"], [1, 5])
        restored = {"cursor": None, "invocation": session.invocation.snapshot(),
            "logProbabilities": [], "result": (torch.tensor([[1, 2, 3]]), []), "done": True}
        resumed = Session(owner, torch.tensor([[1, 2, 3]]), seed=7, layer_loop={"inert": True}, restored=restored)
        self.assertEqual(resumed.layer_loop_evidence()["owners"]["child"]["windows"], 2)
        self.assertEqual(owner.last_generation_layer_loop, {"windows": 50})
        self.assertEqual(owner.child.last_generation_layer_loop, {"windows": 60})
        session.close(); resumed.close()

    def test_unscoped_attribute_api_and_missing_field_behavior_stay_unchanged(self):
        owner = Owner()
        self.assertFalse(hasattr(owner, "last_generation_neural_state"))
        owner.last_generation_neural_state = "ordinary"
        self.assertEqual(owner.__dict__["last_generation_neural_state"], "ordinary")
        del owner.last_generation_neural_state
        self.assertFalse(hasattr(owner, "last_generation_neural_state"))
    def test_containers_are_private_while_no_activity_or_weight_copy_is_created(self):
        owner = Owner(); tensor = torch.ones(2)
        owner.last_generation_observations = [{"nested": [1]}]
        owner.last_generation_neural_state = tensor
        frame = frames.GenerationInvocation((("", owner),))
        with frame.activate():
            owner.last_generation_observations[0]["nested"].append(2)
            self.assertIs(owner.last_generation_neural_state, tensor)
        self.assertEqual(owner.last_generation_observations, [{"nested": [1]}])
        self.assertEqual(frame.snapshot()[""]["last_generation_observations"], [{"nested": [1, 2]}])
    def test_parallel_frames_do_not_swap_shared_owner_fields(self):
        owner, child = Owner(), Owner()
        owner.last_generation_stop_reason = "public"
        child.last_region_activity = "public-child"
        barrier = threading.Barrier(2)
        def branch(index):
            frame = frames.GenerationInvocation((("", owner), ("child", child)))
            with frame.activate():
                owner.last_generation_stop_reason = index
                child.last_region_activity = index + 10
                barrier.wait(timeout=2)
                self.assertEqual(owner.last_generation_stop_reason, index)
                self.assertEqual(child.last_region_activity, index + 10)
                self.assertEqual(owner.__dict__["last_generation_stop_reason"], "public")
            return frame.snapshot()
        with ThreadPoolExecutor(max_workers=2) as pool:
            states = list(pool.map(branch, (1, 2)))
        self.assertEqual([state[""]["last_generation_stop_reason"] for state in states], [1, 2])
        self.assertEqual(owner.last_generation_stop_reason, "public")
        self.assertEqual(child.last_region_activity, "public-child")
    def test_nested_scope_and_baseexception_restore_context(self):
        owner = Owner(); owner.last_generation_stop_reason = "outside"
        first = frames.GenerationInvocation((("", owner),))
        second = frames.GenerationInvocation((("", owner),))
        class Stop(BaseException): pass
        with first.activate():
            owner.last_generation_stop_reason = "outer"
            with self.assertRaises(Stop):
                with second.activate():
                    owner.last_generation_stop_reason = "inner"
                    raise Stop()
            self.assertEqual(owner.last_generation_stop_reason, "outer")
        self.assertEqual(owner.last_generation_stop_reason, "outside")
    def test_foreign_owner_and_restored_topology_mismatch_fail_closed(self):
        owner, foreign = Owner(), Owner()
        frame = frames.GenerationInvocation((("", owner),))
        with frame.activate():
            with self.assertRaises(RuntimeError): foreign.last_generation_stop_reason = "unsafe"
        with self.assertRaises(ValueError): frames.GenerationInvocation((("", owner),), restored={"child": {}})
        with self.assertRaises(ValueError): frames.GenerationInvocation((("", owner),), restored={"": {"weight": 1}})
        with self.assertRaises(ValueError): frames.GenerationInvocation((("", owner), ("alias", owner)))
    def test_snapshot_roundtrip_and_public_metadata_are_independent(self):
        owner = Owner(); owner.last_expert_activation = {"indices": [0, 2]}
        initial = frames.GenerationInvocation((("", owner),))
        state = initial.snapshot()
        restored = frames.GenerationInvocation((("", owner),), restored=state)
        state[""]["last_expert_activation"]["indices"].append(7)
        self.assertEqual(restored.snapshot()[""]["last_expert_activation"]["indices"], [0, 2])
    def test_actual_cooperative_control_uses_private_root_and_nested_metadata(self):
        owner = InertDecoder()
        sessions = [Session(owner, torch.tensor([[1, 2, 3]]), seed=seed) for seed in (7, 9)]
        self.assertTrue(all(session.concurrent_metadata_safe for session in sessions))
        for _ in range(3):
            for session in sessions:
                session.advance()
                self.assertEqual(owner.last_generation_stop_reason, "outside")
                self.assertEqual(owner.child.last_generation_stop_reason, "child-outside")
        self.assertTrue(all(session.done and session.closed for session in sessions))
        self.assertEqual([session.regional_metadata[id(owner.child)]["last_generation_stop_reason"] for session in sessions], ["child-7", "child-9"])
        self.assertEqual([session.metadata["last_expert_activation"]["branch"] for session in sessions], [7, 9])
    def test_unknown_metadata_stays_serial_and_legacy_restore_still_works(self):
        owner = InertDecoder(legacy=True)
        session = Session(owner, torch.tensor([[1, 2, 3]]), seed=7)
        self.assertFalse(session.concurrent_metadata_safe)
        session.advance()
        self.assertEqual(owner.child.last_generation_stop_reason, "child-outside")
        self.assertEqual(session.regional_metadata[id(owner.child)]["last_generation_stop_reason"], "child-7")
        session.close()
    def test_failed_advance_leaves_public_fields_unchanged(self):
        owner = InertDecoder(fail=True)
        session = Session(owner, torch.tensor([[1, 2, 3]]), seed=7)
        with self.assertRaises(ValueError): session.advance()
        self.assertTrue(session.closed)
        self.assertEqual(owner.last_generation_stop_reason, "outside")
        self.assertEqual(owner.child.last_generation_stop_reason, "child-outside")
    def test_model_base_and_seal_use_invocation_owner_without_new_neural_weights(self):
        tree = ast.parse((CORE / "model.py").read_text())
        decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
        self.assertIn("GenerationMetadataOwner", [ast.unparse(base) for base in decoder.bases])
        source = (CORE / "generation_invocation.py").read_text()
        self.assertNotIn("nn.Parameter", source)
        self.assertNotIn("torch", source)
        self.assertIn('"generation_invocation.py"', (CORE / "execution_compatibility.py").read_text())


if __name__ == "__main__": unittest.main()
