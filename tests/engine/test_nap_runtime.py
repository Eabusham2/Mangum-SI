"""Actual Nap stage/clock receipt producers with inert native-effects seams.

No Brain/Decoder is constructed, loaded, trained or run. Real native owner,
capture and delayed-publication math have separate component suites. These
tests bind operation ordering, source fences, clock receipts and proof joins.
"""
from contextlib import ExitStack, contextmanager
import copy
import hashlib
import importlib
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch


PACKAGE = "_omni_nap_runtime_components"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
N = importlib.import_module(PACKAGE + ".nap")
C = importlib.import_module(PACKAGE + ".nap_timescales")


class Lease:
    def __init__(self, held): self.held, self.closed = held, False; held.append(self)
    def release(self):
        if not self.closed: self.held.remove(self); self.closed = True
    def __enter__(self): return self
    def __exit__(self, *_): self.release()


class Record(types.SimpleNamespace):
    def __enter__(self): return self
    def __exit__(self, *_): self.closed = True
    def dot(self, other): return 1.


class RuntimeHarness:
    """Inert math/ownership stand-ins, not an alternative neural model."""
    paths = ("decoder.blocks.0.feed_forward.down", "decoder.blocks.0.feed_forward.up", "decoder.language_head")
    groups = ({"groupId": "fast", "period": 1, "targetIndices": [2]},
        {"groupId": "slow", "period": 4, "targetIndices": [0, 1]})
    def __init__(self, case, *, candidate_changes=True, useful_dreams=True):
        self.case, self.candidate_changes, self.useful_dreams = case, candidate_changes, useful_dreams
        self.held, self.log, self.serial, self.dream_count = [], [], 0, 0
        self.brain = self.brain_copy(None, "candidate")
        self.recipe = N.NapRecipe(update_intervals=(1, 2, 4), consolidation_steps=4, teacher_samples=1,
            dream_candidates=2, dream_greedy=1, dream_random=1, rollout_tokens=2)
        self.prepared = {"texts": ("source",), "textSha256": frozenset({N._sha("source")}), "inputTokens": 6,
            "development": {"examples": 1, "developmentSha256": "d" * 64, "holdoutBenchmarkSha256": "e" * 64},
            "holdoutBenchmarkSha256": "e" * 64, "leases": []}

    def brain_copy(self, source, role):
        brain = types.SimpleNamespace(role=role, revision=0 if source is None else source.revision,
            values={path: 0. for path in self.paths} if source is None else dict(source.values),
            targets=tuple((path, object()) for path in self.paths), counters={"training_steps": 0}, training_sources=[],
            config=types.SimpleNamespace(learning_rate=1., max_seq_len=16, vocab_size=259),
            engine_path=Path("/fixture/" + role.replace(":", "-") + "/engine"),
            resource_policy=types.SimpleNamespace(reserve_ram=lambda *_args: Lease(self.held)),
            tokenizer=types.SimpleNamespace(decode=lambda _tokens: "B"))
        brain.parameter_checksum = lambda: N._json_sha(brain.values)
        return brain

    @staticmethod
    def policy(brain): return N._json_sha({"revision": brain.revision})

    @staticmethod
    def descriptors(paths):
        return tuple({"name": "0." + path[len("decoder."):], "shape": [2, 2], "bias": False, "family": "standard"} for path in paths)

    def require_targets(self, brain, targets): self.case.assertEqual(brain.targets, targets)

    @contextmanager
    def clone(self, source, _destination, *, role, cancelled):
        result = self.brain_copy(source, role)
        self.log.append(("clone-open", role, result.parameter_checksum()))
        try: yield result
        finally: self.log.append(("clone-close", role, result.parameter_checksum()))

    def sample(self, brain, prompt, *, seed, max_new_tokens, **_options):
        source = self.policy(brain)
        return N.NapSample(tuple(prompt), (66,), "B", "budget", seed, source, None,
            token_budget=max_new_tokens, policy_source_sha256=source)

    def source_sample(self, brain, _texts, _recipe, rng, *, dream=False, **_options):
        result = self.sample(brain, (1, 65), seed=rng.randrange(1 << 63), max_new_tokens=2)
        if dream:
            text = "useful" if self.dream_count == 0 else "harmful"; self.dream_count += 1
            result = N.NapSample(result.prompt_tokens, result.completion_tokens, text, result.stop_reason,
                result.seed, result.source_revision_sha256, None, token_budget=2, policy_source_sha256=result.policy_source_sha256)
        return result

    def require_source(self, brain, sample): self.case.assertEqual(sample.policy_source_sha256, self.policy(brain))

    @contextmanager
    def teacher_rows(self, _teacher, sample, _cancelled):
        row = torch.zeros(259); row[66] = 1.
        yield tuple(row for _ in sample.completion_tokens)

    def sample_terms(self, brain, samples, **_options):
        brain.learned_sample = samples[0].text
        return iter((torch.tensor(.25),))

    def capture(self, brain, projections, loss_fn, *, apply, **_options):
        self.case.assertFalse(apply)
        self.serial += 1
        terms = loss_fn(); terms = (terms,) if isinstance(terms, torch.Tensor) else tuple(terms)
        self.case.assertTrue(terms)
        identifier = str(self.serial).zfill(32); loss = math.fsum(float(term.detach()) for term in terms)
        record = Record(capture_id=identifier, source_sha256=self.policy(brain), loss=loss, terms=len(terms),
            digest=N._json_sha([identifier, loss, len(terms)]), closed=False)
        self.log.append(("capture", brain.role, identifier))
        return record

    def window(self, brain, projections, _rate, _cancelled):
        harness = self
        paths = tuple(path for path, owner in brain.targets if any(owner is projection for projection in projections))
        class Window:
            def __init__(self):
                self.before = N._json_sha({path: brain.values[path] for path in paths})
                self.rows, self.closed = [], False
                self.chain = hashlib.sha256(b"omni-nap-issued-observation-chain-v1\0").hexdigest()
            def add(self, capture):
                harness.case.assertEqual(N._json_sha({path: brain.values[path] for path in paths}), self.before)
                self.rows.append(capture)
                self.chain = hashlib.sha256((self.chain + capture.capture_id + capture.digest).encode()).hexdigest()
                return {"captureId": capture.capture_id, "captureDigestSha256": capture.digest,
                    "captureSourceSha256": capture.source_sha256, "selectedSourceSha256": self.before,
                    "observationCount": len(self.rows), "accumulatedSourcesSha256": self.chain}
            def apply(self):
                harness.case.assertNotEqual(brain.role, "teacher")
                source = harness.policy(brain)
                if brain is not harness.brain or harness.candidate_changes:
                    for path in paths: brain.values[path] += len(self.rows)
                brain.revision += 1
                after = N._json_sha({path: brain.values[path] for path in paths})
                harness.log.append(("publish", brain.role, paths, len(self.rows)))
                return Record(loss=math.fsum(row.loss for row in self.rows), terms=sum(row.terms for row in self.rows),
                    applied=True, source_sha256=source, before_selected_sha256=self.before, after_selected_sha256=after,
                    changed=self.before != after, selected_owners=harness.descriptors(paths), observations=len(self.rows),
                    accumulated_sources_sha256=self.chain, accumulated_gradient_sha256=N._json_sha([len(self.rows), paths]))
            def close(self): self.closed = True
        return Window()

    @contextmanager
    def activated(self):
        with ExitStack() as owned:
            for module, name, value in (
                (N, "require_brain_source_fence", lambda _brain: None),
                (N, "select_nap_core_targets", lambda brain: brain.targets),
                (N, "require_nap_core_targets", self.require_targets),
                (N, "build_nap_parameter_groups", lambda *_args: copy.deepcopy(self.groups)),
                (N, "_resolve_cohort", lambda brain, _targets: brain.targets),
                (N, "nap_private_clone", self.clone), (N, "_sample", self.source_sample),
                (N, "sample_same_brain", self.sample), (N, "require_sample_source", self.require_source),
                (N, "_teacher_logits", self.teacher_rows), (N, "semantic_equivalence", lambda *_args, **_kwargs: 1),
                (N, "_prefix", lambda *_args: (torch.zeros(259, requires_grad=True), torch.tensor(0.))),
                (N, "_text_terms", lambda *_args, **_kwargs: iter((torch.tensor(.75),))),
                (N, "_sample_terms", self.sample_terms), (N, "_dev_texts", lambda *_args: ("development",)),
                (N, "nap_gradient_step", self.capture),
                (N, "_development_loss", lambda brain, *_args: 10. if brain is self.brain else
                    9. if self.useful_dreams and getattr(brain, "learned_sample", None) == "useful" else 11.),
                (N, "load_nap_development", lambda *_args, **_kwargs: self.prepared["development"]),
                (C, "require_nap_core_targets", self.require_targets),
                (C, "require_brain_source_fence", lambda _brain: None), (C, "nap_gradient_step", self.capture),
                (C, "_make_window", self.window)):
                owned.enter_context(patch.object(module, name, value))
            yield

    def run(self):
        practice = types.SimpleNamespace(seen=set())
        practice.admit = lambda sample: practice.seen.add(N._sha(sample.text))
        with self.activated():
            return N._run_nap(self.brain, "/fixture/candidate", self.prepared, recipe=self.recipe, practice=practice)

    def baseline(self, result):
        owners = sorted(self.descriptors(self.paths), key=lambda item: item["name"])
        # Real immutable baselines pass through DATA sealing/JSON before
        # this verifier; normalize the one tuple-valued recipe field here.
        recipe = {**result["nap"]["recipe"], "update_intervals": list(result["nap"]["recipe"]["update_intervals"])}
        return {"recipe": recipe, "parentParameterSha256": result["parameterChecksumBefore"],
            "sourceTextSha256": sorted(self.prepared["textSha256"]), "inputTokens": 6,
            "developmentSha256": "d" * 64, "finalHoldoutBenchmarkSha256": "e" * 64,
            "timescaleGroups": list(copy.deepcopy(self.groups)), "nativeGeometry": {"targetPaths": list(self.paths),
                "selectedOwners": owners, "targetOwnerNames": [item["name"] for item in self.descriptors(self.paths)],
                "modelGraph": [{"path": "decoder.blocks.0.feed_forward", "type": PACKAGE + ".model.SwiGLU"}]}}


class NapRuntimeTests(unittest.TestCase):
    def test_actual_pipeline_uses_fast_adapted_frozen_teacher_and_real_scheduled_stage_producers(self):
        h = RuntimeHarness(self); original = h.brain.targets; result = h.run(); nap = result["nap"]
        self.assertEqual(h.brain.targets, original); self.assertEqual(h.held, [])
        self.assertEqual(nap["addedMemoryLayerCount"], 0); self.assertTrue(nap["modelTopologyPreserved"])
        self.assertEqual(nap["teacherAdaptation"]["targetPaths"], ["decoder.language_head"])
        self.assertEqual(nap["timescales"]["scope"], "nap-only"); self.assertFalse(nap["timescales"]["ordinaryLearningChanged"])
        self.assertFalse(nap["timescales"]["recyclingPerformed"]); self.assertFalse(nap["timescales"]["transferQualityVerified"])
        clocks = {row["clockId"]: row for row in nap["timescales"]["clocks"]}
        self.assertEqual(clocks["teacher"]["observations"], 1)
        self.assertEqual([row["groupId"] for row in clocks["teacher"]["commits"]], ["fast"])
        self.assertEqual(clocks["candidate"]["observations"], 5)
        self.assertEqual(result["steps"], 7)  # fast5, slow due4 plus final partial5; helpers excluded.
        self.assertEqual([row["lastObservation"] for row in clocks["candidate"]["commits"] if row["groupId"] == "slow"], [4, 5])
        self.assertEqual(nap["dreaming"]["routingMode"], "single-existing-path")
        self.assertEqual(nap["dreaming"]["extraExpertDraws"], 0)
        self.assertTrue(all(row["pendingObservations"] == 0 for row in clocks.values()))

    def test_actual_runtime_clock_receipt_passes_v3_proof_and_rejects_invented_cadence_or_owner(self):
        proof = importlib.import_module(PACKAGE + ".nap_evolution_proof")
        h = RuntimeHarness(self); result = h.run(); baseline = h.baseline(result)
        updates, changes = proof._completed_training(result, baseline)
        self.assertEqual(updates, 7); self.assertEqual(changes, 7)
        for field, value in (("observationCount", 1), ("partialFlush", True)):
            wrong = copy.deepcopy(result)
            row = next(row for row in wrong["nap"]["timescales"]["clocks"][0]["commits"] if row["groupId"] == "slow")
            row[field] = value
            with self.assertRaises(ValueError): proof._completed_training(wrong, baseline)
        wrong = copy.deepcopy(result); wrong["steps"] += 1
        with self.assertRaises(ValueError): proof._completed_training(wrong, baseline)

    def test_temporary_teacher_or_trial_changes_cannot_claim_candidate_learning(self):
        h = RuntimeHarness(self, candidate_changes=False); result = h.run()
        self.assertFalse(result["promoted"]); self.assertFalse(result["nap"]["completed"])
        self.assertEqual(result["parameterChecksumBefore"], result["parameterChecksumAfter"])
        self.assertEqual(h.held, [])

    def test_no_positive_dream_does_not_invent_sft_or_partial_window(self):
        h = RuntimeHarness(self, useful_dreams=False); result = h.run()
        candidate = result["nap"]["timescales"]["clocks"][0]
        self.assertEqual(candidate["observations"], 4); self.assertEqual(result["steps"], 5)
        self.assertEqual(result["nap"]["dreaming"]["generatorSftSteps"], 0)
        self.assertFalse(any(row["partialFlush"] for row in candidate["commits"]))

    def test_no_source_is_honest_noop_without_a_fake_completed_clock(self):
        h = RuntimeHarness(self); h.prepared["texts"] = ()
        with h.activated(): result = N.run_nap(h.brain, "/fixture/candidate", h.prepared, recipe=h.recipe)
        self.assertFalse(result["nap"]["completed"]); self.assertNotIn("timescales", result["nap"])
        self.assertEqual(h.log, []); self.assertEqual(h.held, [])

    def test_transfer_failure_closes_both_copies_and_never_dreams(self):
        h = RuntimeHarness(self)
        with h.activated(), patch.object(N, "_consolidate", side_effect=RuntimeError("injected transfer failure")):
            with self.assertRaisesRegex(RuntimeError, "injected transfer"):
                N._run_nap(h.brain, "/fixture/candidate", h.prepared, recipe=h.recipe, practice=types.SimpleNamespace(seen=set()))
        self.assertEqual([row[1] for row in h.log if row[0] == "clone-close"], ["teacher", "prospective-student"])
        self.assertFalse(any(row[:2] == ("clone-open", "dream-trial") for row in h.log)); self.assertEqual(h.held, [])

    def test_cancel_before_first_effect_does_not_create_private_copy_or_modify_core(self):
        h = RuntimeHarness(self)
        with h.activated(), self.assertRaises(InterruptedError):
            N._run_nap(h.brain, "/fixture/candidate", h.prepared, recipe=h.recipe,
                practice=types.SimpleNamespace(seen=set()), cancelled=lambda: True)
        self.assertEqual(h.log, []); self.assertEqual(h.held, [])

    def test_recipe_rejects_incomplete_integration_before_trial_baselines(self):
        with self.assertRaisesRegex(ValueError, "cadence boundary"):
            N.NapRecipe(update_intervals=(1, 2, 4), consolidation_steps=3).validate()
        self.assertIsNotNone(N.NapRecipe(update_intervals=(1, 2, 4), consolidation_steps=4).validate())

    def test_active_operation_has_no_new_layer_reset_or_ordinary_learning_entrypoint(self):
        for name in ("_grow", "_reset", "_ensure_level", "_new_temporary", "_apply"):
            self.assertFalse(hasattr(N, name), name)
        self.assertNotIn("rank", N.NapRecipe.__dataclass_fields__)
        self.assertNotIn("initial_intervals", N.NapRecipe.__dataclass_fields__)

    def test_explicit_forgotten_source_does_not_fall_back_to_chat(self):
        h = RuntimeHarness(self)
        with patch.object(N, "require_brain_source_fence"), patch.object(N, "source_blocked", return_value=True), \
                self.assertRaisesRegex(ValueError, "forgetting request"):
            N.prepare_nap(h.brain, texts=("forgotten source",))
        self.assertEqual(h.held, [])

    def test_nap_excludes_literal_copies_before_reserving_source_text(self):
        h = RuntimeHarness(self)
        forgotten = "forgotten snippet 🌱"
        quote = f"An actual written quote: **{forgotten}** in a longer file."
        good = quote.replace("🌱", "🌿")
        h.brain.training_sources = []
        h.brain.conversation = object()
        h.brain._attention_epoch = lambda: 4
        fence = {"selected": [{"sha256": N._sha(forgotten), "spans": [{
            "start": 4, "end": 4 + len(forgotten), "textSha256": N._sha(forgotten)}]}]}
        @contextmanager
        def protected(*_args):
            yield "e" * 64, set()
        def current_rows(*_args, **_options):
            yield "message:bad", "bad", {"content": quote}
            yield "message:good", "good", {"content": good}
        with (patch.object(N, "require_brain_source_fence", return_value=fence),
              patch.object(N, "source_blocked", return_value=False), patch.object(N, "_protected", protected),
              patch.object(N, "_nap_attention_rows", current_rows),
              patch.object(N, "load_nap_development", return_value={"holdoutBenchmarkSha256": "e" * 64})):
            with self.assertRaisesRegex(ValueError, "forgetting request"):
                N.prepare_nap(h.brain, texts=(quote,))
            self.assertEqual(h.held, [])
            prepared = N.prepare_nap(h.brain)
            try:
                self.assertEqual(prepared["texts"], (good,))
            finally:
                N.close_prepared_nap(prepared)
        self.assertEqual(h.held, [])

    def test_generated_development_or_final_text_is_refused_before_training(self):
        h = RuntimeHarness(self)
        @contextmanager
        def protected(*_args): yield "e" * 64, {N._sha("final")}
        with patch.object(N, "_protected", protected), patch.object(N, "_dev_texts", return_value=iter(("development",))), \
                patch.object(N, "reject_source"), ExitStack() as owned:
            fence = N._PracticeFence(h.brain, h.prepared, owned, None)
            for text in ("final", "development"):
                with self.assertRaisesRegex(ValueError, "overlaps protected"): fence.admit(types.SimpleNamespace(text=text))
        self.assertEqual(h.held, [])

    def test_development_reads_each_actual_private_copy_under_its_own_source_fence(self):
        h = RuntimeHarness(self); seen = []
        trial = h.brain_copy(h.brain, "dream-trial")
        def rows(manifest, policy, *, brain, excluded_text_sha256, cancelled):
            self.assertEqual(manifest["root"], str(brain.engine_path.resolve()))
            self.assertIs(policy, brain.resource_policy); self.assertIn(N._sha("source"), excluded_text_sha256)
            seen.append(brain); yield "dev"
        with patch.object(N, "iter_nap_development_texts", rows):
            view = N._dev_texts(h.brain, h.prepared, (), None)
            self.assertEqual(list(view), ["dev"]); self.assertEqual(list(view.for_brain(trial)), ["dev"])
        self.assertEqual(seen, [h.brain, trial])

    def test_auxiliary_native_returns_receive_real_zero_adjoints(self):
        action = torch.tensor([[1., 2.]], requires_grad=True); workspace = torch.tensor([[3., 4.]], requires_grad=True)
        logits = torch.tensor([[[1., 2.]]], requires_grad=True)
        brain = types.SimpleNamespace(config=types.SimpleNamespace(max_seq_len=4), device="cpu",
            decoder=lambda _ids: {"logits": logits, "action_logits": action, "workspace": workspace})
        actual, zero = N._prefix(brain, [1]); (actual.sum() + zero).backward()
        self.assertTrue(torch.equal(action.grad, torch.zeros_like(action)))
        self.assertTrue(torch.equal(workspace.grad, torch.zeros_like(workspace)))

    def test_source_windows_cover_every_target_without_whole_record_token_materialization(self):
        h = RuntimeHarness(self); calls = []
        class Tokenizer:
            def encode(self, *_args, **_kwargs): raise AssertionError("whole-record token list")
            def window_tensors(self, *_args, **_kwargs):
                yield torch.tensor([[256, 100, 101]]); yield torch.tensor([[101, 102, 257]])
        brain = types.SimpleNamespace(config=types.SimpleNamespace(max_seq_len=3), device="cpu", tokenizer=Tokenizer(),
            resource_policy=h.brain.resource_policy)
        def prefix(_brain, tokens): calls.append(tuple(tokens.tolist())); return torch.zeros(259), torch.tensor(0.)
        with patch.object(N, "reject_source"), patch.object(N, "_prefix", prefix):
            result = sum(float(term) for term in N._text_terms(brain, ("abc",)))
        self.assertEqual(calls, [(256,), (256, 100), (101,), (101, 102)])
        self.assertAlmostEqual(result, math.log(259), places=6); self.assertEqual(h.held, [])


if __name__ == "__main__": unittest.main()
