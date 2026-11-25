"""Actual compact Standard activity factors; no full model/brain constructors."""
import gc
import importlib
import unittest

import torch

from tests.engine import test_standard_regional as fixture

E = importlib.import_module(fixture.PACKAGE + ".standard_regional_eligibility")
H = importlib.import_module(fixture.PACKAGE + ".standard_regional_history")


class StandardEligibilityCases(unittest.TestCase):
    module, state = fixture.StandardRegionalCases.module, fixture.StandardRegionalCases.state
    keep, close = fixture.StandardRegionalCases.keep, fixture.StandardRegionalCases.close
    def setUp(self): fixture.StandardRegionalCases.setUp(self)

    @torch.no_grad()
    def test_actual_original_projection_factors_preserve_math_and_exact_inventory(self):
        owner = self.module(); state = self.state(owner)
        value, cue = torch.tensor([[.3, -.2]]), torch.tensor([[.05, .1]])
        baseline, expected = owner.step(value, state, context=cue); self.keep(expected)
        trace = E.StandardRegionalContribution(owner, 1, value.device, best_pick=False)
        actual = []
        handles = [node.register_forward_hook(lambda module, args, out, name=name:
            actual.append((name, args[0].detach().clone(), out.detach().clone())))
            for name, node in owner.named_modules() if type(node) is fixture.N.PackedAdaptiveBitLinear]
        try:
            output, result = owner.step(value, state, context=cue, _contributions=trace); self.keep(result)
        finally:
            for handle in handles: handle.remove()
        self.assertTrue(torch.equal(output, baseline)); self.assertTrue(torch.equal(result.activity, expected.activity))
        record = trace.record()
        counts = fixture.L.standard_regional_inventory(2)
        self.assertEqual(len(actual), counts["contributionCalls"])
        self.assertEqual(sum(t.numel() * t.element_size() for t in E.contribution_values(record)), counts["contributionTensorBytes"])
        self.assertFalse(any(part["owner"].startswith("branches.") for part in record["factors"]))
        for (name, pre, post), factor in zip(actual, record["factors"]):
            self.assertEqual(name, factor["owner"])
            for index, (source, key) in enumerate(((pre, "pre"), (post, "post"))):
                rebuilt = factor[key].float() * factor["scale"][:, index:index+1]
                self.assertTrue(torch.all((rebuilt-source).abs() <= factor["scale"][:, index:index+1] * .51 + 1e-7))
        del record, actual
        trace.close()

    @torch.no_grad()
    def test_best_pick_captures_only_real_calls_and_masks_noncontributing_rows(self):
        owner = self.module(); state = self.state(owner, 2)
        trace = E.StandardRegionalContribution(owner, 2, torch.device("cpu"), best_pick=True)
        output, result = owner.step(torch.tensor([[.3, -.2], [.4, .1]]), state,
            valid=torch.tensor([True, False]), best_pick=True, _contributions=trace); self.keep(result)
        record = trace.record(); counts = fixture.L.standard_regional_inventory(2, batch=2, best_pick=True)
        self.assertEqual(len(record["factors"]), counts["contributionCalls"])
        self.assertEqual(sum(t.numel()*t.element_size() for t in E.contribution_values(record)), counts["contributionTensorBytes"])
        self.assertEqual([part["owner"] for part in record["factors"]].count("query"), 7)
        self.assertTrue(all(not bool(part["pre"][1].any()) and not bool(part["post"][1].any()) for part in record["factors"]))
        self.assertTrue(torch.equal(output[1], torch.tensor([.4, .1])))
        del record
        trace.close()

    @torch.no_grad()
    def test_history_v3_forks_exact_factors_and_refuses_first_admission_raw_alias_mutation(self):
        owner = self.module(); history = H.StandardRegionalHistory(owner)
        source = H.StandardRegionalSource(owner, torch.tensor([[1, 3]]), generated_length=2)
        try:
            trial = history.trial(source, torch.tensor([[[.1, .2], [.3, -.1]]])); trial.commit()
            original = history._root.contribution
            fork = history.fork()
            try:
                left, right = original.record(), fork._root.contribution.record()
                self.assertEqual(history.record()["version"], 3)
                for a, b in zip(E.contribution_values(left), E.contribution_values(right)):
                    self.assertTrue(torch.equal(a, b)); self.assertNotEqual(a.data_ptr(), b.data_ptr())
                target = left["factors"][0]["pre"]
                before = target.clone()
                def mutate(_size, purpose):
                    if "frontier and readout" in purpose: target.data.zero_()
                self.ledger.on_reserve = mutate
                with self.assertRaisesRegex(RuntimeError, "read-only"): history.fork()
                self.assertTrue(torch.equal(before, target))
                self.ledger.on_reserve = None
                del left, right, target
            finally: fork.close()
        finally:
            self.ledger.on_reserve = None
            source.close(); history.close()

    @torch.no_grad()
    def test_detached_factor_storage_retains_custody_and_failed_release_is_retryable(self):
        owner = self.module(); state = self.state(owner)
        trace = E.StandardRegionalContribution(owner, 1, torch.device("cpu"), best_pick=False)
        _, result = owner.step(torch.tensor([[.2, .1]]), state, _contributions=trace); self.keep(result)
        view = trace.record()["factors"][0]["pre"].detach().view(-1)
        promise = trace.promise
        trace.close()
        self.assertIsNotNone(promise.lease)
        self.assertTrue(promise.storages)
        self.ledger.release_fault = True
        del view
        gc.collect()
        with self.assertRaises(Exception): promise.retry_cleanup()
        self.assertIsNotNone(promise.lease)
        self.ledger.release_fault = False
        promise.retry_cleanup()
        self.assertIsNone(promise.lease)

    @torch.no_grad()
    def test_new_trace_quota_denial_retains_original_history_and_all_native_source_bytes(self):
        owner = self.module(); history = H.StandardRegionalHistory(owner)
        source = H.StandardRegionalSource(owner, torch.tensor([[1]]), generated_length=1)
        following = None
        try:
            first = history.trial(source, torch.tensor([[[.2, -.1]]])); first.commit()
            original, before = history._root, {key: value.clone() for key, value in owner.named_buffers()}
            following = H.StandardRegionalSource(owner, torch.tensor([[1, 3]]), generated_length=2)
            self.ledger.fail = "factorized contribution history"
            with self.assertRaises(fixture.Pressure): history.trial(following, torch.ones(1, 2, 2))
            self.assertIs(history._root, original)
            self.assertEqual(history.source_frontier, 1)
            for key, value in owner.named_buffers(): self.assertTrue(torch.equal(before[key], value))
        finally:
            self.ledger.fail = None
            if following is not None: following.close()
            source.close(); history.close()


if __name__ == "__main__": unittest.main()
