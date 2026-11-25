"""Three NEW genuine tiny plain-memory COMPONENT controls.

No Brain, Decoder, corpus, model producer or native build is permitted. The
reviewed runner supplies hash-verified existing ABI3/4 binaries. One real
matrix domain/control owner, real policy/pagers/private RNG and the genuine
component Step/MSS/namespace issuers exercise memory growth and fate. These
controls do not qualify the assembled application's learning or cognition.
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as N, offload as O
from omni_core import basic_native_factory as F, basic_native_state as S, basic_substrate as M
from omni_core.basic_learning import basic_packed_online_step
from omni_core.basic_training_namespace import BasicTrainingNamespace
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.basic_ternary_codec import iter_pack_trits
from omni_core.memory_lifecycle import OrganicMemoryLifecycle
from omni_core.native_core_paging import NativeCorePager
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


@unittest.skipUnless(os.environ.get("OMNI_BASIC_SUBSTRATE_COMPONENT_REVIEWED") == "1",
    "requires the one reviewed frozen-source bounded memory component runner")
class BasicSubstrateComponentCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for kind in (B.AdaptiveBrain, N.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__new__", side_effect=AssertionError("full neural constructor forbidden")))
        self.directory = Path(tempfile.mkdtemp(prefix="memory-case-", dir=os.environ["OMNI_BASIC_SUBSTRATE_SCRATCH_ROOT"]))
        self.native = Path(os.environ["OMNI_BASIC_SUBSTRATE_KERNEL_DIRECTORY"])
        self.domains, self.pagers, self.working, self.namespaces = [], [], [], []
        self.ledger = None
        self.addCleanup(self.retire)
        # Isolated fixture policy only; actual OS/statfs/RSS are not replaced.
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-memory-component", shared_storage_pool_bytes=16 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 16 * O.MIB:
            self.skipTest("actual statfs does not cover fixture pool plus1GiB floor")
        if self.policy.status(estimated_ram_bytes=16 * O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual policy refused tiny memory control; no synthetic capacity")
        self.global_rng = torch.get_rng_state().clone()

    def pager(self, name):
        result = NativeCorePager(self.directory / name, resource_policy=self.policy,
            cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        self.pagers.append(result); return result

    def bind_activity(self, domain, name):
        value = WorkingAttentionPager(self.directory / name, resident_budget_bytes=O.MIB,
            scratch_budget_bytes=65536, device_tile_budget_bytes=65536, resource_policy=self.policy,
            page_tokens=8, compute_device="cpu")
        self.working.append(value); domain.bind_working_pager(value)

    def born(self, name="born"):
        domain = F.BasicNativeDomain.component(self.policy, self.pager(name),
            (F.BasicMatrixDeclaration("control", BasicOwnerLayout(1, 1), .125),),
            seed=9187, kernel_directory=self.native)
        self.domains.append(domain); self.bind_activity(domain, name + "-activity")
        memory = M.construct_basic_substrate(domain, 16, seed=9187)
        self.assertIs(memory.domain, domain); self.assertIs(F._OWNER_DOMAINS[domain._owners["control"]], domain)
        with torch.no_grad():
            output = domain.root.control(torch.ones((1, 1), dtype=torch.float32))
            self.assertEqual(tuple(output.shape), (1, 1)); self.assertTrue(bool(torch.isfinite(output).all()))
        output = None; gc.collect(); domain._owners["control"].retry_cleanup()
        return domain, memory

    @staticmethod
    def bytes(value): return value.numpy().tobytes()

    @staticmethod
    def canonical(domain):
        return tuple((name, owner, owner._canonical_state, owner._digests()) for name, owner in domain.owners)

    def learn(self, domain, memory, *, lifecycle=False):
        with basic_packed_online_step((domain.root,), learning_rate=.08, max_scratch_synapses=256):
            result = memory.learn("alpha beta", kind="experience", source="memory-component", importance=.8)
            if lifecycle:
                # The actual lifecycle's memory half is exercised. No router
                # is fabricated; its separate decay branch is disabled here.
                settled = OrganicMemoryLifecycle().settle(memory=memory, router=None, vector=result["vector"],
                    assembly_id=result["assembly_id"], source="component", salience=.8, novelty=.7,
                    prediction_error=.3, importance=.8, spike_rate=0., forgetting_rate=0., long_term_threshold=.5)
                self.assertTrue(settled["automatic"])
            identifier = result["assembly_id"]
            result = None
        return identifier

    def test_actual_plain_growth_recall_lifecycle_and_old_root_rollback(self):
        domain, memory = self.born()
        initial, before_rng, before = M.basic_substrate_record(domain), domain._rng_state(), self.canonical(domain)
        self.assertEqual(M.basic_substrate_owners(domain), ())
        self.assertEqual(initial["neuronVectorRows"], 0)
        self.assertEqual(initial["learnedPayloadBytes"], 0)
        with self.assertRaisesRegex(RuntimeError, "deliberate actual memory rollback"):
            with basic_packed_online_step((domain.root,), learning_rate=.08, max_scratch_synapses=256):
                result = memory.learn("alpha beta", kind="experience", source="memory-component", importance=.8)
                result = None; gc.collect()
                raise RuntimeError("deliberate actual memory rollback")
        self.assertEqual(M.basic_substrate_record(domain), initial)
        self.assertTrue(torch.equal(domain._rng_state(), before_rng))
        for actual, original in zip(self.canonical(domain), before):
            self.assertEqual(actual[0], original[0]); self.assertIs(actual[1], original[1])
            self.assertIs(actual[2], original[2]); self.assertEqual(actual[3], original[3])
        identifier = self.learn(domain, memory, lifecycle=True)
        record = M.basic_substrate_record(domain)
        self.assertGreater(record["neuronVectorRows"], 0); self.assertGreater(record["synapseCount"], 0)
        recipes = M.parse_basic_substrate_record(record)
        self.assertEqual(record["learnedPayloadBytes"], sum(value.layout.payload_bytes for value in recipes))
        self.assertEqual(record["logicalVectorParameters"] + record["logicalSynapseParameters"],
            sum(owner.layout.logical_parameters for _name, owner in M.basic_substrate_owners(domain)))
        self.assertTrue(any(owner._digest(owner._basic_codes) != hashlib.sha256(b"".join(iter_pack_trits(
            (0 for _index in range(owner.layout.weights.count)), owner.layout.weights.count))).digest()
            for _name, owner in M.basic_substrate_owners(domain)))
        for _name, owner in M.basic_substrate_owners(domain):
            self.assertEqual(set(owner._buffers), {"_basic_codes", "_basic_scales_le"})
            self.assertEqual(list(owner.parameters()), [])
        for contact in memory.synapses.values():
            self.assertFalse(set(contact.metadata).intersection(M._FORBIDDEN))
        cue = memory.assembly_vectors[identifier]
        activity, recalled = memory.recall_vector(cue, record_activity=False)
        self.assertEqual(tuple(activity.shape), (16,)); self.assertTrue(bool(torch.isfinite(activity).all()))
        self.assertIn(identifier, {item["assembly_id"] for item in recalled})
        cue = activity = recalled = None; gc.collect()
        self.assertTrue(torch.equal(torch.get_rng_state(), self.global_rng))

    def test_actual_component_mss_preserves_plain_memory_and_private_rng(self):
        domain, memory = self.born(); identifier = self.learn(domain, memory)
        descriptor, before, rng = M.basic_substrate_record(domain), self.canonical(domain), domain._rng_state()
        metadata = self.bytes(M.basic_substrate_state_tensors(domain)["basic.memory.structure"])
        store = O.MutableStateStore(self.directory / "state", domain.source_id, self.policy)
        replay = O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        with domain.checkpoint_source() as source:
            pointer = source.stage(store, replay); source.publish(store, pointer)
        restored = S.restore_basic_component(store, pointer, self.pager("restored"), replay,
            self.directory / "restored-engine", kernel_directory=self.native)
        self.domains.append(restored); self.bind_activity(restored, "restored-activity")
        actual = M.basic_substrate_for_domain(restored)
        self.assertIsNot(actual, memory); self.assertEqual(M.basic_substrate_record(restored), descriptor)
        self.assertEqual(self.bytes(M.basic_substrate_state_tensors(restored)["basic.memory.structure"]), metadata)
        self.assertTrue(torch.equal(restored._rng_state(), rng))
        after = self.canonical(restored)
        self.assertEqual(tuple((name, raw) for name, _owner, _state, raw in after),
            tuple((name, raw) for name, _owner, _state, raw in before))
        self.assertTrue(all(left[1] is not right[1] for left, right in zip(before, after)))
        cue = actual.assembly_vectors[identifier]
        activity, recalled = actual.recall_vector(cue, record_activity=False)
        self.assertIn(identifier, {item["assembly_id"] for item in recalled})
        cue = activity = recalled = None; gc.collect()
        self.assertTrue(torch.equal(torch.get_rng_state(), self.global_rng))

    def test_actual_private_namespace_keeps_original_memory_bytes_and_rng(self):
        domain, memory = self.born(); self.learn(domain, memory)
        before, rng, record = self.canonical(domain), domain._rng_state(), M.basic_substrate_record(domain)
        metadata = self.bytes(M.basic_substrate_state_tensors(domain)["basic.memory.structure"])
        root = memory._module_root
        namespace = BasicTrainingNamespace.prepare(domain, self.directory / "private", cancelled=lambda: False)
        self.namespaces.append(namespace)
        with namespace:
            private = namespace.private_domain; actual = M.basic_substrate_for_domain(private)
            self.assertIsNot(actual, memory); self.assertIsNot(actual._module_root, root)
            self.assertEqual(M.basic_substrate_record(private), record)
            self.assertTrue(all(left[1] is right[1] for left, right in zip(
                M.basic_substrate_owners(domain), M.basic_substrate_owners(private))))
            with basic_packed_online_step((private.root,), learning_rate=.08, max_scratch_synapses=256):
                result = actual.learn("gamma delta", kind="experience", source="private-component", importance=.8)
                result = None
            self.assertGreater(len(actual.neurons), len(memory.neurons))
            self.assertEqual(M.basic_substrate_record(domain), record)
            namespace.require_original()
        self.assertIs(M.basic_substrate_for_domain(domain), memory); self.assertIs(memory._module_root, root)
        self.assertEqual(M.basic_substrate_record(domain), record)
        self.assertEqual(self.bytes(M.basic_substrate_state_tensors(domain)["basic.memory.structure"]), metadata)
        self.assertTrue(torch.equal(domain._rng_state(), rng))
        for actual, original in zip(self.canonical(domain), before):
            self.assertIs(actual[1], original[1]); self.assertIs(actual[2], original[2]); self.assertEqual(actual[3], original[3])
        self.assertTrue(torch.equal(torch.get_rng_state(), self.global_rng))

    def retire(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(test is self for test, _error in result.failures + result.errors)
        cleanup = None
        try:
            gc.collect()
            for namespace in reversed(self.namespaces): namespace.close()
            for domain in reversed(self.domains):
                if domain._learning_step is not None: domain._learning_step.retry_cleanup()
                memory = M.basic_substrate_for_domain(domain)
                if memory is not None: M.prepare_basic_substrate_close(memory, domain)
                domain.close()
                if memory is not None: M.retire_basic_substrate_metadata(memory, domain)
            for value in reversed(self.working): value.close()
            for value in reversed(self.pagers): value.close()
            if self.ledger is not None:
                with self.ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        except BaseException as error: cleanup = error
        retained = failed or cleanup is not None
        print("BASIC_MEMORY_COMPONENT " + json.dumps({"test": self.id(), "scratch": str(self.directory),
            "retained": retained, "cleanupAcknowledged": cleanup is None,
            "wholeBrainVerified": False}, sort_keys=True), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup

