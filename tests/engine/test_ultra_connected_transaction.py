"""Actual tiny connected sources and fast-source transaction boundaries.

All setup/helpers in imported component fixtures were inspected. Both complete
brain and OmniDecoder constructors are actively forbidden by that fixture.
No app brain, corpus, reply generation or text-learning pipeline runs here.
"""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

import torch
import test_ultra_connected_complete as fixture


T = importlib.import_module(fixture.P + ".ultra_connected_transaction")
C = importlib.import_module(fixture.P + ".connected_transaction")
U = importlib.import_module(fixture.P + ".ultra_substrate_paging")
Brain = importlib.import_module(fixture.P + ".brain").AdaptiveBrain


class ConnectedSourceTransactionCases(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.ConnectedCompleteCases(methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)
        self.brain, self.complete, self.original = self.fixture.joined()
        for brain, _host in T.actual_live_hosts(self.brain):
            brain.device = torch.device("cpu")
            brain.novelty_streak, brain.growth_pause = 0, None
        self.source = None
        self.addCleanup(self.close_source)

    def close_source(self):
        if self.source is not None and not self.source.closed:
            self.source.close()

    def capture(self):
        self.source = T.UltraConnectedSourceSnapshot.capture(self.brain)
        return self.source

    def test_real_all_sources_recover_same_objects_with_no_new_admission_and_no_process_rng(self):
        brain, original = self.brain, self.original
        pairs = T.actual_live_hosts(brain)
        before = [(value, value.memory, value.parameter_checksum(), U._full_digest(value.memory),
            value.replay.checkpoint(), value.paged_working_memory.checkpoint(), value.conversation.summary()) for value, _host in pairs]
        original_bytes = (original.engine_path / "brain.json").read_bytes()
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("process RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("process RNG reset")):
            source = self.capture()
            self.assertTrue(all(domain.execution_status()["exclusiveKind"] is None for domain in source.domains))
            with source.mutation():
                for index, (value, _host) in enumerate(pairs):
                    source.participant(value).require(value)
                    value.memory_bridge.owner.learn_from_gradient(torch.ones(1, value.config.vsa_dim),
                        torch.full((1, value.config.d_model), -200.))
                    value.memory.neurons["uncommitted-" + str(index)] = {"id": "uncommitted-" + str(index), "activation": .5}
                    value.replay.append(torch.tensor([float(index)]))
                    value.paged_working_memory.append(torch.tensor([9.]), {"id": "uncommitted"})
                    value.conversation.append("message", [{"id": "uncommitted", "role": "human", "content": "inert metadata"}])
            with patch.object(brain.resource_policy, "reserve_ram", side_effect=AssertionError("new rollback RAM")), \
                    patch.object(brain.resource_policy, "reserve_spill", side_effect=AssertionError("new rollback disk")):
                source.restore()
        self.assertTrue(source.closed)
        for value, memory, checksum, digest, replay, working, conversation in before:
            self.assertIs(value.memory, memory)
            self.assertEqual(value.parameter_checksum(), checksum)
            self.assertEqual(U._full_digest(memory), digest)
            self.assertEqual(value.replay.checkpoint(), replay)
            self.assertEqual(value.paged_working_memory.checkpoint(), working)
            self.assertEqual(value.conversation.summary(), conversation)
        self.assertEqual((original.engine_path / "brain.json").read_bytes(), original_bytes)

    def test_actual_legacy_dispatch_selects_native_transaction_and_local_capability_is_not_ambient(self):
        brain = self.brain
        calls = []
        original = brain.resource_policy.require_disk
        def admission(*args, **kwargs):
            with self.assertRaisesRegex(RuntimeError, "callbacks"):
                Brain.learn_experience(brain, "never interpreted fixture data", steps=0)
            calls.append(True)
            return original(*args, **kwargs)
        with patch.object(brain.resource_policy, "require_disk", side_effect=admission):
            transaction = C.ConnectedExperienceTransaction(brain)
            self.assertIs(type(transaction), T.UltraConnectedExperienceTransaction)
            with transaction:
                self.source = transaction.source
                actual_domains = tuple(self.source.domains)
                cap = transaction.participant()
                cap.require(brain)
                with self.assertRaises(ValueError): T.UltraConnectedSourceParticipant(object(), self.source, brain)
                with self.assertRaises(RuntimeError): cap.require(self.original)
        self.assertTrue(calls)
        self.assertTrue(self.source.closed)
        with self.assertRaises(RuntimeError): cap.require(brain)
        self.assertTrue(actual_domains)
        self.assertTrue(all(domain.execution_status()["exclusiveKind"] is None for domain in actual_domains))


if __name__ == "__main__": unittest.main()
