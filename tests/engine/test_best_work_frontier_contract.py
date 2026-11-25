"""Closed activity objects and an in-memory codec; never a model/checkpoint."""
from __future__ import annotations

import ast
import copy
import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path

import torch


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
PACKAGE = "inert_best_work_frontier_package"
package = types.ModuleType(PACKAGE); package.__path__ = [str(CORE)]; sys.modules[PACKAGE] = package


def load(name):
    qualified = PACKAGE + "." + name
    spec = importlib.util.spec_from_file_location(qualified, CORE / (name + ".py"))
    module = importlib.util.module_from_spec(spec); sys.modules[qualified] = module; spec.loader.exec_module(module)
    return module


generation = load("generation_cursor")
search = load("best_work_frontier")


def cursor(index=0):
    prompt = torch.tensor([[1, 259, 70, 260]])
    options = {"seed": 7 + index * 7919, "temperature": .65 if index == 0 else .2,
        "token_budget": 3, "context_capacity": 16}
    return generation.NativeGenerationCursor(prompt, 4, None, None, [], torch.Generator().get_state(), None,
        4, 4, 3, options, {})


def state():
    branch = cursor()
    scheduler = {"format": "omni-best-work-scheduler", "version": 1, "seed": 7,
        "ordinaryTemperature": .65, "normalizedEntropy": .5, "explorationBudget": 4,
        "desired": 4, "nextIndex": 2, "rounds": 1, "admissionPaused": False,
        "exploredTemperatures": [.2], "completed": [{"index": 1, "text": "inert candidate"}], "failures": [],
        "earlyStopped": [], "roundEvents": {}, "roundStarted": True, "execution": {}}
    return search.NativeSearchCursor(branch.generated, scheduler, [{"spec": {"index": 0, "seed": 7, "temperature": .65, "ordinary": True},
        "session": {"cursor": branch, "invocation": {"": {}}, "logProbabilities": [], "result": None, "done": False},
        "metadata": {"activity": {"cue": torch.zeros((1, 3)), "decisionIndex": 0}}}])


class RemoveImports(ast.NodeTransformer):
    def visit_ImportFrom(self, node): return None


def codec_method(class_name, name, namespace):
    tree = ast.parse((CORE / "execution_state_codec.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = copy.deepcopy(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name))
    method = RemoveImports().visit(method)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.parse("from __future__ import annotations").body[0], method], type_ignores=[])),
        "inert-execution-state-codec", "exec"), namespace)
    return namespace[name]


class BestWorkFrontierTests(unittest.TestCase):
    def test_cursor_fixture_binds_exact_explicit_or_unlimited_token_policy(self):
        branch = cursor()
        branch.validate(branch.generated, branch.options)
        branch.token_budget = branch.options["token_budget"] = None
        branch.validate(branch.generated, branch.options)
        for cause in ("missing", "mismatched", "boolean", "zero"):
            branch = cursor()
            if cause == "missing": del branch.options["token_budget"]
            if cause == "mismatched": branch.options["token_budget"] = 4
            if cause == "boolean": branch.token_budget = branch.options["token_budget"] = True
            if cause == "zero": branch.token_budget = branch.options["token_budget"] = 0
            with self.subTest(cause=cause), self.assertRaisesRegex(ValueError, "counters or sampling"):
                branch.validate(branch.generated, branch.options)

    def test_loop_policy_is_preserved_in_cursor_and_must_match_search_owner(self):
        value = state()
        row = value.branches[0]
        row["spec"].update(index=1, seed=7919 + 7, temperature=.2, ordinary=False)
        branch = row["session"]["cursor"] = cursor(1)
        value.scheduler["completed"] = [{"index": 0, "text": "ordinary result"}]
        policy = {"version": 1, "method": "anchored-euler", "steps": 2,
            "width": 4, "anchor": .5, "cache": "first", "integrationTime": 1}
        branch.options["layer_loop"] = dict(policy)
        row["metadata"]["layerLoop"] = dict(policy)
        value.validate()
        with self.assertRaisesRegex(ValueError, "sampling options"):
            branch.validate(value.prompt, {**branch.options, "layer_loop": {**policy, "steps": 3}})
        row["metadata"]["layerLoop"]["steps"] = 3
        with self.assertRaisesRegex(ValueError, "middle-layer policy"):
            value.validate()

    def test_exact_cache_rebinding_uses_loop_identity_and_restores_context(self):
        loops = sys.modules[PACKAGE + ".residual_loop"]
        branch = cursor(1)
        branch.options["layer_loop"] = {"version": 1, "method": "anchored-euler", "steps": 2,
            "width": 4, "anchor": .5, "cache": "first", "integrationTime": 1}
        branch.cache = types.SimpleNamespace(signature=None)
        owner = types.SimpleNamespace(_generation_signature=lambda _cue: loops.layer_loop_identity())
        branch.bind_verified_cache(owner)
        self.assertIsNotNone(branch.cache.signature)
        self.assertIsNone(loops.current_layer_loop_policy())
        with loops.layer_loop_scope(branch.options["layer_loop"]):
            self.assertEqual(branch.cache.signature, loops.layer_loop_identity())

    def test_reader_cleanup_attempts_every_owner_and_retries_only_failed_handles(self):
        calls = []
        class Owner:
            def __init__(self, name, fail=False): self.name, self.fail = name, fail
            def close(self):
                calls.append(self.name)
                if self.fail:
                    self.fail = False
                    raise OSError("inert cleanup retry")
        owners = [Owner("first"), Owner("middle", True), Owner("last")]
        scope = {}
        close = codec_method("ExecutionStateReader", "close", scope)
        reader = types.SimpleNamespace(_owners=owners, _values={"held": True}, _finalization_source=None)
        reader.release = lambda: (reader._owners.clear(), reader._values.clear())
        with self.assertRaises(OSError): close(reader)
        self.assertEqual(calls, ["last", "middle", "first"])
        self.assertEqual([owner.name for owner in reader._owners], ["middle"])
        self.assertTrue(reader._values)
        close(reader)
        self.assertEqual(calls, ["last", "middle", "first", "middle"])
        self.assertEqual(reader._values, {})
    def test_search_frontier_keeps_all_active_and_completed_branches_with_no_public_tokens(self):
        value = state().validate()
        self.assertEqual(value.frontier_kind, "native-private-search-boundary")
        self.assertEqual(value.input_length, value.emission_start)
        self.assertEqual(value.minimum_context_tokens(), 4)
        self.assertEqual(value.scheduler["completed"][0]["index"], 1)
    def test_missing_duplicate_or_reseeded_branch_is_rejected(self):
        for cause in ("missing", "duplicate", "seed", "temperature", "capacity"):
            value = state()
            if cause == "missing": value.scheduler["completed"].clear()
            if cause == "duplicate": value.scheduler["failures"].append({"index": 1})
            if cause == "seed": value.branches[0]["spec"]["seed"] = 8
            if cause == "temperature": value.branches[0]["spec"]["temperature"] = .95
            if cause == "capacity": value.scheduler["explorationBudget"] = 17
            with self.subTest(cause=cause), self.assertRaises(ValueError): value.validate()
    def test_live_work_and_callback_objects_cannot_enter_round_events(self):
        value = state(); value.scheduler["roundEvents"] = {"0": {"step": 0, "forwardRequest": object()}}
        with self.assertRaises(ValueError): value.validate()
        value.scheduler["roundEvents"] = {"0": {"step": 0, "internal": True, "entropy": .2}}
        value.validate()
    def test_complete_existing_codec_roundtrip_retains_search_and_pending_activity(self):
        value = state()
        value.hold_releases([lambda: None])
        branch = value.branches[0]["session"]["cursor"]
        branch.pending_activity = {"step": 0, "token": torch.tensor([[68]]), "logProbability": -.2,
            "entropy": .3, "speechRngState": branch.rng_state.clone()}
        scope = {"torch": torch, "math": math, "NativeSearchCursor": search.NativeSearchCursor,
            "NativeGenerationCursor": generation.NativeGenerationCursor}
        for name in ("PagedRecalledAssemblies", "SuspendedRecallView", "PagedTensorSequence", "SavedActivityTensor",
            "_DecoderInferenceCache", "_AttentionInferenceCache", "_WorkspaceInferenceChunk", "_ConnectedInferenceCache"):
            scope[name] = type(name, (), {})
        encoder = codec_method("ExecutionStateWriter", "encode", scope)
        decoder = codec_method("ExecutionStateReader", "decode", scope)
        values = {}
        class Writer:
            _check = lambda self: None
            encode = encoder
            def tensor(self, value):
                name = str(len(values)); values[name] = value
                return {"kind": "tensor", "file": name}
        class Reader:
            def __init__(self): self._owners = []
            decode = decoder
            def tensor(self, name): return values[name]
        encoded = Writer().encode(value)
        self.assertEqual(encoded["kind"], "best-work-search")
        restored = Reader().decode(encoded)
        restored.validate()
        self.assertIsInstance(restored, search.NativeSearchCursor)
        self.assertTrue(torch.equal(restored.branches[0]["session"]["cursor"].pending_activity["token"], torch.tensor([[68]])))
        self.assertEqual(restored.scheduler, value.scheduler)
        self.assertEqual(restored.minimum_context_tokens(), 4)
    def test_close_releases_every_cursor_even_if_one_owner_fails(self):
        value = state(); second = cursor(1)
        events = []
        first = value.branches[0]["session"]["cursor"]
        first.close = lambda: (events.append(0), (_ for _ in ()).throw(ValueError("inert close failure")))[1]
        second.close = lambda: events.append(1)
        value.branches.append({"session": {"cursor": second}})
        with self.assertRaises(ValueError): value.close()
        self.assertEqual(events, [0, 1])
        self.assertIs(value.branches[0]["session"]["cursor"], first)
        self.assertIsNone(value.branches[-1]["session"]["cursor"])
        first.close = lambda: events.append(0)
        value.close(); value.close()
        self.assertEqual(events, [0, 1, 0])
    def test_store_binds_payload_frontier_kind_and_uses_search_context_minimum(self):
        source = (CORE / "execution_checkpoint.py").read_text()
        self.assertIn('"native-private-search-boundary"', source)
        self.assertIn('getattr(cursor, "frontier_kind", "native-text-token-boundary")', source)
        self.assertIn('cursor.minimum_context_tokens()', source)


if __name__ == "__main__": unittest.main()
