"""Pure tensors/extracted branch handoff, no neural module construction."""
from __future__ import annotations

import ast
import copy
import contextvars
import importlib.util
import sys
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
PACKAGE = "inert_forward_loop_package"
package = types.ModuleType(PACKAGE); package.__path__ = [str(CORE)]; sys.modules[PACKAGE] = package
loop_spec = importlib.util.spec_from_file_location(PACKAGE + ".residual_loop", CORE / "residual_loop.py")
loops = importlib.util.module_from_spec(loop_spec); sys.modules[loop_spec.name] = loops; loop_spec.loader.exec_module(loops)
# These test decoders are not connected Standard owners. Keep the real
# forward lifetime without importing unrelated native model dependencies.
standard_runtime = types.ModuleType(PACKAGE + ".standard_connected_runtime")
standard_runtime.connected_standard_routes = lambda _inert_decoder: ()
sys.modules[standard_runtime.__name__] = standard_runtime
spec = importlib.util.spec_from_file_location("pure_forward_invocation", CORE / "generation_invocation.py")
frames = importlib.util.module_from_spec(spec); spec.loader.exec_module(frames)
tree = ast.parse((CORE / "generation_forward.py").read_text())
tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
PRIVATE = contextvars.ContextVar("inert-private-forward", default=False)
namespace = {"torch": torch, "Lock": threading.Lock, "nullcontext": nullcontext, "contextmanager": contextmanager,
    "__name__": PACKAGE + ".extracted_forward", "__package__": PACKAGE,
    "current_generation_invocation": frames.current_generation_invocation, "PRIVATE_OPERATION": PRIVATE,
    "native_parameter_read_only": nullcontext, "suppress_native_activity_observation": nullcontext,
    "validate_layer_loop_policy": loops.validate_layer_loop_policy, "layer_loop_scope": loops.layer_loop_scope}
exec(compile(ast.fix_missing_locations(tree), "inert-native-forward-request", "exec"), namespace)
Request = namespace["NativeForwardRequest"]


class Decoder(frames.GenerationMetadataOwner):
    def __init__(self, barrier=None):
        self._modules = {}
        self.revision, self.calls, self.closed = 1, 0, 0
        self.barrier, self.failure, self.mutate = barrier, None, False
        self.policies = []
        self.last_generation_neural_state = "public"
    def _generation_signature(self, _cue): return (self.revision, loops.layer_loop_identity())
    def _working_pager(self): return None
    def _generation_step_bounded(self, value, _cue, _cache):
        assert PRIVATE.get()
        self.calls += 1
        self.policies.append(loops.current_layer_loop_policy())
        if self.barrier is not None: self.barrier.wait(timeout=2)
        if self.failure is not None: raise self.failure
        logits = value.to(torch.float32) * 2
        self.last_generation_neural_state = value.to(torch.float32) + 10
        cache = SimpleNamespace(close=self.close_cache)
        if self.mutate: self.revision += 1
        return logits, cache
    def close_cache(self): self.closed += 1
    def forward(self, value, **_):
        self.calls += 1
        return {"logits": value[:, :, None].to(torch.float32) * 2, "hidden": value[:, :, None].to(torch.float32) + 10}


def request(owner, value=3, *, cache=True, layer_loop=None):
    frame = frames.GenerationInvocation((("", owner),))
    with frame.activate(): result = Request(owner, torch.tensor([[value]]), None, None, use_cache=cache, layer_loop=layer_loop)
    return frame, result


class NativeForwardTests(unittest.TestCase):
    def test_device_work_drains_inside_private_pager_and_recall_scopes(self):
        for failure in (None, ValueError("failed branch")):
            with self.subTest(failure=failure):
                owner, events = Decoder(), []
                owner.failure = failure
                @contextmanager
                def scope(name):
                    events.append("enter " + name)
                    try: yield
                    finally: events.append("exit " + name)
                owner._working_pager = lambda: SimpleNamespace(activate=lambda _stop: scope("pager"))
                wave = SimpleNamespace(worker=lambda _stop: scope("recall"))
                _frame, work = request(owner)
                work.run(lambda: False, recall_wave=wave, drain_before_release=lambda: events.append("device drain"))
                self.assertEqual(events, ["enter pager", "enter recall", "device drain", "exit recall", "exit pager"])
                self.assertIs(work.error, failure)
                work.close()

    def test_loop_policy_is_immutable_and_follows_the_worker_without_context_leak(self):
        policy = {"version": 1, "method": "anchored-euler", "steps": 2,
            "width": 4, "anchor": .5, "cache": "first", "integrationTime": 1}
        owner = Decoder()
        frame, work = request(owner, layer_loop=policy)
        original = dict(policy); policy["steps"] = 3
        shown = work.layer_loop; shown["width"] = 3
        self.assertEqual(work.layer_loop, original)
        self.assertTrue(work.owner_unchanged())
        self.assertIsNone(loops.current_layer_loop_policy())
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(work.run, lambda: False).result()
            self.assertIsNone(pool.submit(loops.current_layer_loop_policy).result())
        self.assertEqual(owner.policies, [original])
        with frame.activate(): work.take()[1].close()
        work.close()
        self.assertIsNone(loops.current_layer_loop_policy())

    def test_real_threads_overlap_pure_forward_but_results_keep_branch_owner(self):
        owner = Decoder(threading.Barrier(2))
        first, a = request(owner, 3); second, b = request(owner, 7)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(value.run, lambda: False) for value in (a, b)]
            for future in futures: future.result()
        self.assertEqual(owner.last_generation_neural_state, "public")
        with first.activate(): left = a.take()
        with second.activate(): right = b.take()
        self.assertEqual(left[0].item(), 6); self.assertEqual(right[0].item(), 14)
        self.assertEqual(left[2].item(), 13); self.assertEqual(right[2].item(), 17)
        a.close(); b.close()
        self.assertEqual(owner.closed, 0)  # Delivered caches are now the owner caller's responsibility.
        left[1].close(); right[1].close()
    def test_run_once_and_deliver_once_with_exact_invocation_identity(self):
        owner = Decoder(); frame, work = request(owner)
        work.run(lambda: False)
        with self.assertRaises(RuntimeError): work.run(lambda: False)
        with self.assertRaises(RuntimeError): work.take()
        with frame.activate():
            output = work.take()
            with self.assertRaises(RuntimeError): work.take()
        output[1].close(); work.close()
    def test_source_revision_drift_fails_before_mutation_or_delivery(self):
        for after in (False, True):
            owner = Decoder(); frame, work = request(owner)
            if after: owner.mutate = True
            else: owner.revision += 1
            work.run(lambda: False)
            with frame.activate(), self.assertRaisesRegex(RuntimeError, "owner changed"): work.take()
            work.close()
            self.assertEqual(owner.calls, int(after))
            self.assertEqual(owner.closed, int(after))
    def test_failure_and_stop_are_owned_results_without_automatic_retry(self):
        owner = Decoder(); owner.failure = ValueError("inert failure")
        frame, work = request(owner); work.run(lambda: False)
        with frame.activate(), self.assertRaises(ValueError): work.take()
        work.close(); self.assertEqual(owner.calls, 1)
        stopped_owner = Decoder(); frame, work = request(stopped_owner); work.run(lambda: True)
        with frame.activate(), self.assertRaises(InterruptedError): work.take()
        work.close(); self.assertEqual(stopped_owner.calls, 0)
    def test_close_requires_join_and_unconsumed_cache_is_released(self):
        owner = Decoder(); frame, work = request(owner)
        work.running = True
        with self.assertRaisesRegex(RuntimeError, "join"): work.close()
        work.running = False
        work.run(lambda: False); work.close(); work.close()
        self.assertEqual(owner.closed, 1)
    def test_uncached_reference_returns_activity_without_a_cache_or_sampling(self):
        owner = Decoder(); frame, work = request(owner, cache=False)
        before = torch.get_rng_state().clone()
        work.run(lambda: False)
        with frame.activate(): logits, cache, hidden = work.take()
        self.assertEqual(logits.item(), 6); self.assertEqual(hidden.item(), 13); self.assertIsNone(cache)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        work.close()
    def test_extracted_real_generator_stage_samples_and_checks_world_only_on_owner(self):
        source = ast.parse((CORE / "model.py").read_text())
        method = next(node for node in ast.walk(source) if isinstance(node, ast.FunctionDef) and node.name == "_generate_scoped_iter_impl")
        stage = copy.deepcopy(next(node for node in ast.walk(method) if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "_defer_forward"))
        class RemoveImport(ast.NodeTransformer):
            def visit_ImportFrom(self, node): return None
        stage = RemoveImport().visit(stage)
        stage.orelse = [ast.Raise(exc=ast.Call(func=ast.Name(id="AssertionError", ctx=ast.Load()), args=[], keywords=[]), cause=None)]
        function = ast.FunctionDef(name="stage", args=ast.arguments(posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=[stage, ast.Return(value=ast.Name(id="sampled", ctx=ast.Load()))], decorator_list=[])
        events, owner_thread = [], threading.get_ident()
        owner = Decoder(); frame = frames.GenerationInvocation((("", owner),))
        def boundary(*_args, **_kwargs):
            events.append(("boundary", threading.get_ident())); return True
        def sample(logits, generator, **_):
            events.append(("sample", threading.get_ident())); return logits.item()
        scope = {"_defer_forward": True, "NativeForwardRequest": Request, "self": owner,
            "_frontier_owner": None,
            "window_start": 0, "exact_count": 0, "exact_context_proof": None,
            "window": torch.tensor([[3]]), "memory_bias": None, "original_cache": None,
            "use_cache": True, "step": 0, "record_forward": boundary, "sample_native_token": sample,
            "sampling": {}, "generator": object(), "layer_loop": None}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "inert-extracted-owner-stage", "exec"), scope)
        iterator = scope["stage"]()
        with frame.activate(): event = next(iterator)
        self.assertEqual(events, [])
        with ThreadPoolExecutor(max_workers=1) as pool: pool.submit(event["forwardRequest"].run, lambda: False).result()
        with frame.activate(), self.assertRaises(StopIteration) as result: next(iterator)
        self.assertEqual(result.exception.value, 6.)
        self.assertEqual(events, [("boundary", owner_thread), ("sample", owner_thread)])


class JoinedProjectionSourceContracts(unittest.TestCase):
    """Current logical owners, source-only; no neural modules constructed."""
    def test_qkv_and_gate_value_still_use_one_existing_packed_owner_each(self):
        source = ast.parse((CORE / "model.py").read_text())
        for class_name, owner, method_name, pieces in (("CausalSelfAttention", "qkv", "_project", 3),
                ("SwiGLU", "up", "forward", 2)):
            cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == class_name)
            init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
            assignment = next(node for node in ast.walk(init) if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Attribute) and target.attr == owner for target in node.targets))
            self.assertEqual(assignment.value.func.id, "PackedAdaptiveBitLinear")
            width = assignment.value.args[1]
            self.assertIsInstance(width, ast.BinOp); self.assertIsInstance(width.op, ast.Mult)
            self.assertEqual(width.right.value, pieces)
            method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
            calls = [node for node in ast.walk(method) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == owner]
            self.assertEqual(len(calls), 1)
            split = next(node for node in ast.walk(method) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == "chunk")
            self.assertIs(split.func.value, calls[0]); self.assertEqual(split.args[0].value, pieces)

    def test_cached_readout_keeps_prefix_work_but_normalizes_projects_only_last_row(self):
        source = (CORE / "model.py").read_text()
        tree = ast.parse(source)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OmniDecoder")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_generation_step_bounded")
        body = ast.get_source_segment(source, method)
        self.assertIn("pooled_hidden = hidden_sum / float(length)", body)
        self.assertIn("hidden = ultra_hidden[:, -1:]", body)
        self.assertIn("hidden[:, -1:], pooled_hidden=pooled_hidden", body)
        self.assertIn("normalized = self.final_norm(hidden)", body)
        self.assertIn("logits = self.language_head(normalized)[:, -1]", body)
        standard = (CORE / "standard_regional_generation.py").read_text()
        self.assertIn("normalized = decoder.final_norm(trial.readout[:, None])", standard)
        self.assertIn("logits = standard_readout(decoder, normalized, trial)", standard)
        readout = (CORE / "staged_readout.py").read_text()
        self.assertIn("if capture is None: return decoder.language_head(normalized)[:, -1]", readout)


if __name__ == "__main__": unittest.main()
