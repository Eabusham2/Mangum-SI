"""The real regional return seams over private paged KV, with no brain."""
import ast
from contextlib import nullcontext
import importlib
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import test_attention_sibling_retirement as local_fixture
from .test_manual_regional_execution import topology


pages = local_fixture.pages
regional = importlib.import_module(pages.PACKAGE + ".regional_execution")
MODEL = Path(__file__).resolve().parents[2] / "engine/omni_core/model.py"


class RegionalAttentionReturnTests(unittest.TestCase):
    setUp = pages.AttentionPageIOCases.setUp
    _ledger_pager = pages.AttentionPageIOCases._ledger_pager
    _small_tokens = staticmethod(local_fixture.AttentionSiblingRetirementTests._small_tokens)

    def _block(self):
        _attention, local, method = local_fixture.AttentionSiblingRetirementTests._forward_workers(self)
        tree = ast.parse(MODEL.read_text())
        decoder = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DecoderBlock")
        routed = next(node for node in decoder.body if isinstance(node, ast.FunctionDef) and node.name == "forward_cached")
        helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "_retire_undelivered_block_cache"]
        namespace = dict(method.__globals__, regional_block_call=regional.regional_block_call)
        exec(compile(ast.Module(body=[*helpers, routed], type_ignores=[]), str(MODEL), "exec"), namespace)

        class Block:
            forward_cached = namespace["forward_cached"]
            training = False
            def modules(self): return (self,)

        block = Block()
        block.__dict__.update(vars(local), _buffers={}, _parameters={})
        return block, method

    def _manual(self, block, pager):
        preferences = {"version": 1, "enabled": True, "mode": "manual", "routes": [
            {"regionId": "decoder.blocks.0", "deviceId": "ram:system", "executionMode": "native"}]}
        owner = pager.resource_policy

        def move(value, destination):
            result = value.clone()  # Tiny CPU copy; CUDA is only a regional label in this fixture.
            result._fixture_device = destination
            return result

        consumer = regional.RegionalExecutionConsumer(owner_id="regional-return-test", settings=lambda: preferences,
            policy_identity=lambda: owner, policy_sha=lambda: "4" * 64, topology=topology,
            quiescent=lambda: None, describe=lambda _block: {"dimensions": 2},
            tensor_bytes=lambda value: value.numel() * value.element_size(),
            tensor_device=lambda value: getattr(value, "_fixture_device", "cpu"),
            transfer=move, reserve_transfer=lambda *_: nullcontext(), admit_compute=lambda *_: None,
            training=lambda current: current.training)
        regional.bind_regional_blocks(consumer, [("decoder.blocks.0", block)])
        self.addCleanup(consumer.close)
        proof = consumer.prepare()
        consumer.activate({key: proof[key] for key in ("policySha256", "topologyIdentitySha256", "registrySha256", "topology")})
        return consumer

    def _track_sequences(self, pager):
        captured = []
        original = pager.sequence

        def create(value):
            sequence = original(value)
            captured.append(sequence)
            self.addCleanup(sequence.close)
            return sequence

        return captured, patch.object(pager, "sequence", create)

    def test_manual_return_stop_retires_value_and_preserves_the_exact_refused_key(self):
        pager, ledger = self._ledger_pager("manual-regional-return")
        block, _ = self._block()
        consumer = self._manual(block, pager)
        input_value = self._small_tokens(2)
        input_value._fixture_device = "cuda:0"
        unrelated = pager.sequence(input_value.unsqueeze(1))
        self.addCleanup(unrelated.close)
        original, retire = consumer.transfer, pager._retire_page_backing
        stop, refusal = InterruptedError("regional output transfer stopped"), OSError("key release refused")
        captured, track = self._track_sequences(pager)
        retired = []

        def move(value, destination):
            if destination == "cuda:0":
                self.assertEqual(len(captured), 2)
                raise stop
            return original(value, destination)

        def refuse_key(page):
            retired.append(page.identifier)
            if captured and page.identifier in captured[0].pages:
                raise refusal
            return retire(page)

        with pager.activate(), torch.no_grad(), track, patch.object(consumer, "transfer", move), \
                patch.object(pager, "_retire_page_backing", refuse_key):
            with self.assertRaises(InterruptedError) as caught:
                block.forward_cached(input_value)
        self.assertIs(caught.exception, stop)
        key, value = captured
        self.assertIs(getattr(stop, "cleanup_error", None), refusal)
        self.assertFalse(key._closed)
        self.assertTrue(value._closed)
        self.assertEqual(len(retired), 2)
        self.assertFalse(unrelated._closed)
        self.assertEqual(pager.status()["livePages"], 2)
        self.assertEqual(consumer.status()["activeCalls"], 0)
        self.assertFalse(consumer.status()["trace"][-1]["completed"])
        stop.retirement_owner.close()
        self.assertEqual(pager.status()["livePages"], 1)
        unrelated.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_manual_validation_stop_does_not_close_the_caller_cache(self):
        pager, ledger = self._ledger_pager("manual-regional-borrow")
        block, local = self._block()
        consumer = self._manual(block, pager)
        input_value, one_token = self._small_tokens(2), self._small_tokens(1)
        input_value._fixture_device = one_token._fixture_device = "cuda:0"
        stop, checkpoints = InterruptedError("regional post-body validation stopped"), []

        def cancel_after_local_return():
            checkpoints.append(1)
            if len(checkpoints) == 4:
                raise stop
            return False

        with torch.no_grad():
            reference, _ = local(block, input_value)
            with pager.activate():
                output, borrowed = block.forward_cached(input_value)
                self.addCleanup(borrowed.close)
                self.assertTrue(pages.raw_equal(output, reference))
                with patch.object(consumer, "cancelled", cancel_after_local_return), self.assertRaises(InterruptedError) as caught:
                    block.forward_cached(one_token, cache=borrowed)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(checkpoints), 4)
        self.assertFalse(borrowed.key._closed)
        self.assertFalse(borrowed.value._closed)
        self.assertGreater(ledger.status()["physicalSpillUsageBytes"], 0)
        borrowed.close()
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)

    def test_mixed_wrapper_retires_fresh_kv_on_output_transfer_stop(self):
        pager, ledger = self._ledger_pager("mixed-regional-return")
        block, _ = self._block()
        native = importlib.import_module(pages.PACKAGE + ".cached_whole_operation_native")
        consumer_type = importlib.import_module(pages.PACKAGE + ".mixed_region_native").MixedDecoderBlockConsumer
        descriptor = {"dimensions": 2, "feedForward": 4}
        candidate = {"regionSchedule": {"segments": [{"first": 0, "count": 1, "candidate": {"executionDevice": "cpu"}}]}}
        brain = SimpleNamespace(_regional_describe=lambda _: descriptor, core_pager=SimpleNamespace(_owners={}),
            working_attention_pager=pager, resource_policy=pager.resource_policy)
        stopped, stop, transfers = Event(), InterruptedError("mixed output transfer stopped"), []
        captured, track = self._track_sequences(pager)

        def move(value, destination):
            transfers.append(destination)
            if len(transfers) == 2:
                self.assertEqual(len(captured), 2)
                raise stop
            return value

        ops = SimpleNamespace(brain=brain, admit_candidate=lambda _: None, move_activity=move)
        pool = SimpleNamespace(ops=ops, require=lambda _: None, closed=False,
            by_object={id(block): (0, block, {"descriptor": descriptor})})
        target = object.__new__(native._Target)
        target._inner = SimpleNamespace(stopped=stopped, active=True, _lease={"epoch": "owned-mixed-return"},
            policy_identity=lambda: pager.resource_policy)
        target._mixed = consumer_type(ops, candidate, {"mixedRegionPool": pool}, stopped)
        with torch.no_grad(), pager.activate(), regional.transient_regional_scope(target), track:
            with self.assertRaises(InterruptedError) as caught:
                block.forward_cached(self._small_tokens(2))
        self.assertIs(caught.exception, stop)
        self.assertEqual(transfers, ["cpu", "cpu"])
        self.assertTrue(all(sequence._closed for sequence in captured))
        self.assertEqual(pager.status()["livePages"], 0)
        self.assertEqual(ledger.status()["physicalSpillUsageBytes"], 0)


if __name__ == "__main__":
    unittest.main()
