"""Ordinary VSA recall through actual paged stores and a real private quota.

The fixture authors deterministic records directly. It never constructs a
model or brain or trains the substrate.
"""
from contextlib import nullcontext
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core.offload import ResourcePolicy
from omni_core.paged_assembly_index import PagedAssemblyIndex
from omni_core.paged_assembly_vector_view import PagedAssemblyVectorView
from omni_core.paged_assembly_view import PagedAssemblyView
from omni_core.paged_neuron_metadata import PagedNeuronMetadata
from omni_core.paged_packed_vectors import PagedPackedVectors
from omni_core import recall_source_counts, trusted_backend_extensions
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.vsa import NeuralSubstrate, _RevisionedSynapses


class PagedRecallFixture:
    """Reusable native-store fixture for explicit and public recall selection."""

    def __init__(self, case, *, edges=8_448, assemblies=264, native_disk=True):
        root = Path(case.enterContext(TemporaryDirectory(prefix="native-vsa-count-entry-"))).resolve()
        self.ledger = SharedResourceLedger(root / "quota.sqlite3")
        self.policy = ResourcePolicy(root, execution_device="cpu", include_accelerator_memory=False,
            shared_ledger=self.ledger, shared_resource_owner_id="vsa-count-entry", shared_storage_pool_bytes=16 << 20,
            device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": True,
                "autoIncreaseStorage": False, "storageDirectories": []})
        status = self.policy.status(fresh_memory_sample=True)
        if status.get("memoryPressure") or not status.get("ramAdmissionVerified"):
            case.skipTest("real native RAM admission unavailable")

        self.round_admissions = []
        self.stop = None
        disk = {"resource_policy": self.policy} if native_disk else {"disk_reserve": self.wrapped_disk}
        self.index = PagedAssemblyIndex(root / "assemblies.sqlite3", memory_reserve=self.memory_reserve, **disk)
        vectors = PagedPackedVectors(root / "vectors.sqlite3", 16, seed=73, resource_policy=self.policy)
        nodes = PagedNeuronMetadata(root / "nodes.sqlite3", resource_policy=self.policy)
        names = tuple(f"node-{i:04d}" for i in range(max(96, assemblies + 24)))
        for name in names:
            nodes[name] = {"id": name}
        for i, name in enumerate(names[:assemblies]):
            self.index.upsert({"id": name, "fingerprint": f"assembly-{i:04d}", "neuron_ids": [name]})
            vector = torch.ones(16)
            vector[1:1 + i % 4] = -1.0
            vector[14] = 0.0
            vectors[name] = vector

        synapses = {}
        for i in range(edges):
            source = names[i % len(names)]
            target = names[(i // len(names) + (i % len(names)) * 5 + 1) % len(names)]
            identifier = f"{source}>{target}:associates"
            synapses[identifier] = {"id": identifier, "source_id": source, "target_id": target,
                "effective_weight": -1 if i % 7 < 2 else 1, "connection_strength": 1 + i % 16}
        missing = f"{names[0]}>absent:associates"
        synapses[missing] = {"id": missing, "source_id": names[0], "target_id": "absent", "effective_weight": -1}

        self.substrate = object.__new__(NeuralSubstrate)
        self.substrate.assemblies = PagedAssemblyView(self.index, page_size=5)
        self.substrate.neuron_vectors = vectors
        self.substrate.assembly_vectors = PagedAssemblyVectorView(self.index, vectors)
        self.substrate.neurons = nodes
        self.substrate.synapses = _RevisionedSynapses(synapses)
        self.cue = torch.ones(16)
        case.addCleanup(self.substrate.release_paged_recall_scratch)

    def wrapped_disk(self, size, label):
        # Real disk checks, but not the exact authorizing native method.
        return self.policy.require_disk(size, label)

    def memory_reserve(self, size, label):
        if label == "recurrent settling disk round":
            self.round_admissions.append((size, label))
            if self.stop is not None:
                raise self.stop
        return True

    @property
    def graph(self):
        return self.substrate._paged_recall_graph[1]

    def recall(self, *, qualify=None, cancelled=None):
        """Call the public entry unless an explicit qualification override is wanted."""
        self.round_admissions.clear()
        options = dict(workspace_slots=6, record_activity=False, cancelled=cancelled)
        if qualify is None:
            return self.substrate.recall_vector(self.cue, **options)
        return self.substrate._recall_vector_paged(self.cue, **options, _qualify_source_counts=qualify)

    def snapshot(self, *, qualify=None, cancelled=None):
        signal, recalled = self.recall(qualify=qualify, cancelled=cancelled)
        state = recalled.state
        try:
            records = [dict(item, score=struct.pack("<d", item["score"])) for item in recalled]
            proof = (signal.contiguous().view(torch.int32).tolist(), records,
                [(key, struct.pack("<d", value)) for key, value in state.iter_activation()],
                dict(self.substrate._last_recall_audit, convergenceDelta=struct.pack("<d", state.convergence_delta)))
            return proof, state.count_round_reads, tuple(self.round_admissions)
        finally:
            recalled.close()
            state.close()


class VsaSourceCountsEntryTests(unittest.TestCase):
    def test_public_auto_uses_paid_counts_only_under_ordinary_unobserved_selection(self):
        fixture = PagedRecallFixture(self)
        expected, reads, admissions = fixture.snapshot(qualify=False)
        self.assertEqual(reads, 0)
        self.assertIsNone(fixture.graph._source_counts)
        # Source tests (including the release-pinned interpreter) do not
        # claim to be a closed frozen worker. Qualify only that gate below;
        # every workload, observer and ownership guard remains real.
        if recall_source_counts.ordinary_counts_runtime_ready():
            runtime = nullcontext()
        else:
            self.assertEqual(fixture.snapshot(), (expected, 0, admissions))
            self.assertIsNone(fixture.graph._source_counts)
            runtime = patch.object(recall_source_counts, "ordinary_counts_runtime_ready", return_value=True)
        with runtime, patch.object(trusted_backend_extensions, "_NATIVE_CODE_WAS_EXPOSED", False):
            stop = InterruptedError("fixture stopped before automatic source-count admission")
            fixture.stop = stop
            with self.assertRaises(InterruptedError) as caught:
                fixture.recall()
            self.assertIs(caught.exception, stop)
            self.assertEqual(fixture.round_admissions, [admissions[0]])
            self.assertIsNone(fixture.graph._source_counts)
            self.assertEqual(fixture.ledger.status()["physicalSpillUsageBytes"], 0)
            fixture.stop = None

            actual, reads, auto_admissions = fixture.snapshot()
            self.assertEqual(actual, expected)
            self.assertEqual(auto_admissions, admissions)
            self.assertGreater(reads, 0)
            self.assertLess(reads, 2 * expected[3]["settledRounds"])
            owner = fixture.graph._source_counts
            self.assertIsNotNone(owner)
            self.assertTrue(owner.path.is_file())

            polls = []
            def opaque_stop():
                polls.append(True)
                return False
            fallback, reads, fallback_admissions = fixture.snapshot(cancelled=opaque_stop)
            self.assertTrue(polls)
            self.assertEqual((fallback, reads, fallback_admissions), (expected, 0, admissions))

            with patch.object(trusted_backend_extensions, "_NATIVE_CODE_WAS_EXPOSED", True):
                fallback, reads, fallback_admissions = fixture.snapshot()
            self.assertEqual((fallback, reads, fallback_admissions), (expected, 0, admissions))
        self.assertIs(fixture.graph._source_counts, owner)
        self.assertIsNone(fixture.graph._counts_borrower)

    def test_explicit_large_vsa_recall_matches_bits_and_reuses_owned_count_file(self):
        fixture = PagedRecallFixture(self)
        reference, reads, admission = fixture.snapshot(qualify=False)
        self.assertTrue(reference[1])
        self.assertEqual(reads, 0)
        self.assertEqual(fixture.substrate._last_recall_paged_state.seed_count, 264)
        self.assertEqual(fixture.graph.eligible_edges, 8_448)
        self.assertGreater(fixture.graph.inhibitory_edges, 0)
        self.assertIsNone(fixture.graph._source_counts)
        actual, reads, candidate_admission = fixture.snapshot(qualify=True)
        self.assertEqual(reads, 2 * reference[3]["settledRounds"])
        self.assertEqual(actual, reference)
        self.assertEqual(candidate_admission, admission)

        owner = fixture.graph._source_counts
        sidecar = owner.path
        self.assertTrue(sidecar.is_file())
        self.assertGreater(fixture.ledger.status()["physicalSpillUsageBytes"], 0)
        warm, reads, warm_admission = fixture.snapshot(qualify=True)
        self.assertIs(fixture.graph._source_counts, owner)
        self.assertEqual(reads, 2 * reference[3]["settledRounds"])
        self.assertEqual(warm, reference)
        self.assertEqual(warm_admission, admission)
        self.assertIsNone(fixture.graph._counts_borrower)

        with patch.object(fixture.index, "_disk_reserve", fixture.wrapped_disk):
            fallback, reads, fallback_admission = fixture.snapshot(qualify=True)
        self.assertEqual(reads, 0)
        self.assertEqual(fallback, reference)
        self.assertEqual(fallback_admission, admission)

        fixture.substrate.release_paged_recall_scratch()
        self.assertFalse(sidecar.exists())
        ledger = fixture.ledger.status()
        self.assertEqual((ledger["physicalSpillUsageBytes"], ledger["pendingSpillBytes"]), (0, 0))

    def test_small_public_vsa_recall_does_not_build_owned_counts(self):
        fixture = PagedRecallFixture(self, edges=384, assemblies=12)
        actual, reads, admissions = fixture.snapshot()
        self.assertTrue(actual[1])
        self.assertTrue(admissions)
        self.assertEqual(fixture.graph.eligible_edges, 384)
        self.assertEqual(reads, 0)
        self.assertIsNone(fixture.graph._source_counts)
        self.assertEqual(fixture.ledger.status()["physicalSpillUsageBytes"], 0)

    def test_original_dynamic_round_stop_crosses_full_vsa_entry_once_and_detaches_counts(self):
        fixture = PagedRecallFixture(self)
        expected, reads, _ = fixture.snapshot(qualify=True)
        self.assertGreater(reads, 0)
        sidecar = fixture.graph._source_counts
        stop = InterruptedError("fixture stopped in its original frontier admission")
        fixture.stop = stop
        with self.assertRaises(InterruptedError) as caught:
            fixture.recall(qualify=True)
        self.assertIs(caught.exception, stop)
        self.assertEqual(len(fixture.round_admissions), 1)
        self.assertIsNone(fixture.graph._counts_borrower)
        self.assertIs(fixture.graph._source_counts, sidecar)
        self.assertFalse(getattr(fixture.substrate, "_ordinary_recall_frontier_retirements", None))
        fixture.stop = None
        again, reads, _ = fixture.snapshot(qualify=True)
        self.assertEqual(again, expected)
        self.assertGreater(reads, 0)


if __name__ == "__main__":
    unittest.main()
