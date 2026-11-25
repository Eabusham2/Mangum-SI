"""NEW memory-only evidence for completed lifecycle scan hints.

These affected controls require the real host lifecycle serializer to ignore
only non-init scan memoization without resetting it. They do not construct a
model or host, publish a checkpoint, or resume any retained execution.
"""
from contextlib import ExitStack
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import resource
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import ultra_host_activity_state as H
from omni_core.memory_lifecycle import OrganicMemoryLifecycle
from omni_core.paged_assembly_view import PagedAssemblyView
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.ultra_host_resources import UltraHostResources
from omni_core.ultra_substrate import UltraNeuralSubstrate
from omni_core.ultra_substrate_paging import migrate_ultra_substrate_to_paged
from omni_core.ultra_substrate_topology import UltraAssemblyRecords


HINTS = ("_legacy_clean_memory", "_legacy_clean_assemblies",
    "_legacy_clean_neurons", "_legacy_clean_count")


class NativeLifecycleMemoizationDiagnosticCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(B.AdaptiveBrain, "__init__",
            side_effect=AssertionError("no full Brain constructor")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "__init__",
            side_effect=AssertionError("no Decoder constructor")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "generate",
            side_effect=AssertionError("no sampler")))
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(
            prefix="omni-lifecycle-memo-"))).resolve()
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation",
            execution_device="cpu", ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="native-lifecycle-diagnostic",
            shared_storage_pool_bytes=64 * O.MIB, shared_ledger=self.ledger)
        # Diagnostic-only floor; the actual filesystem reading is unchanged.
        self.policy._adaptive_disk_reserve = lambda _total: O.GIB
        self.assertIsNone(self.policy.reading_provider)
        reading = os.statvfs(self.root)
        self.free_before = reading.f_bavail * reading.f_frsize
        self.assertGreater(self.free_before, O.GIB + 64 * O.MIB)
        self.resources = UltraHostResources(self.policy)
        self.stack.callback(self.resources.close)
        self.memories = []
        self.trace = []

    def memory(self, name, *, paged=False):
        value = UltraNeuralSubstrate(16, 19, owner_id="lifecycle:" + name,
            resources=self.resources.hooks())
        self.stack.callback(value.close)
        self.memories.append(value)
        if paged:
            migrate_ultra_substrate_to_paged(value, self.root / (name + "-paged"))
            self.assertIs(type(value.assemblies), PagedAssemblyView)
        else:
            self.assertIs(type(value.assemblies), UltraAssemblyRecords)
        return value

    def capture_attempt(self, lifecycle, memory):
        hints = tuple(getattr(lifecycle, name) for name in HINTS)
        expected = {value.name: getattr(lifecycle, value.name)
            for value in fields(OrganicMemoryLifecycle) if value.init and value.name != "afterimage_vectors"}
        expected_bytes = H.canonical(expected)
        vectors = lifecycle.afterimage_vectors
        vector_sources = tuple((value, int(value._version), value.numpy().tobytes()) for value in vectors)
        learned_source = memory.generation_signature()
        owner, record = H._lifecycle(SimpleNamespace(memory_lifecycle=lifecycle))
        self.assertIs(owner, lifecycle)
        self.assertEqual(set(record), set(expected))
        self.assertEqual(H.canonical(record), expected_bytes)
        for name, value in record.items():
            self.assertIs(value, expected[name])
        self.assertTrue(set(HINTS).isdisjoint(record))
        for name, value in zip(HINTS, hints):
            self.assertIs(getattr(lifecycle, name), value)
        self.assertIs(lifecycle.afterimage_vectors, vectors)
        self.assertEqual(len(vectors), len(vector_sources))
        for value, (original, version, raw) in zip(vectors, vector_sources):
            self.assertIs(value, original)
            self.assertEqual((int(value._version), value.numpy().tobytes()), (version, raw))
        self.assertEqual(memory.generation_signature(), learned_source)
        return {"status": "captured", "fieldNames": sorted(record),
            "recordSha256": hashlib.sha256(H.canonical(record)).hexdigest(),
            "afterimageSourceSha256": [hashlib.sha256(raw).hexdigest() for _value, _version, raw in vector_sources],
            "hintOwnersAndLearnedGenerationUnchanged": True}

    def note(self, label, lifecycle, memory, **extra):
        # This is assertion data, NOT a source record or saved authority.
        init_fields = {value.name for value in fields(OrganicMemoryLifecycle) if value.init}
        self.assertTrue(set(HINTS).isdisjoint(init_fields))
        count = lifecycle._legacy_clean_count
        record = {"label": label, "memoryType": type(memory).__name__,
            "assembliesType": type(memory.assemblies).__name__,
            "neuronsType": type(memory.neurons).__name__,
            "assemblyCount": len(memory.assemblies), "cycle": lifecycle.cycle,
            "afterimageCount": len(lifecycle.afterimage_items),
            "hintTypes": {name: type(getattr(lifecycle, name)).__name__ for name in HINTS},
            "sameMemoryHint": lifecycle._legacy_clean_memory is memory,
            "sameAssembliesHint": lifecycle._legacy_clean_assemblies is memory.assemblies,
            "sameNeuronsHint": lifecycle._legacy_clean_neurons is memory.neurons,
            "cachedCount": count if type(count) in (int, float, bool, str) or count is None else repr(count),
            "hostLifecycle": self.capture_attempt(lifecycle, memory),
            "metadataHintKeys": sorted(set(lifecycle.metadata()) & set(HINTS)), **extra}
        self.trace.append(record)
        return record

    def settle(self, lifecycle, memory, learned):
        # No router/model: with exact zero forgetting the real method never
        # accesses router. All memory/local afterimage updates remain real.
        return lifecycle.settle(memory=memory, router=None, vector=learned["vector"],
            assembly_id=learned["assembly_id"], source="numeric-lifecycle-diagnostic",
            salience=0.5, novelty=learned["novelty"], prediction_error=0.0,
            importance=0.5, spike_rate=0.0, forgetting_rate=0.0,
            long_term_threshold=0.5)

    def finish_diagnostic(self):
        physical = sum(path.stat().st_blocks * 512 for path in self.root.rglob("*") if path.is_file())
        self.assertLess(physical, 64 * O.MIB)
        self.assertLess(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 768 * O.MIB)
        for memory in self.memories:
            memory.close()
        self.resources.close()
        status = self.ledger.status()
        self.assertEqual(status["ramEscrowBytes"], 0)
        print("NATIVE_LIFECYCLE_DIAGNOSTIC " + json.dumps({
            "case": self._testMethodName, "trace": self.trace,
            "actualStatfsFreeBytesBefore": self.free_before,
            "physicalTargetBytes": physical, "finalRamEscrowBytes": status["ramEscrowBytes"],
            "modelOrHostConstructed": False, "checkpointPublished": False}, sort_keys=True), flush=True)

    def normal_sequence(self, *, paged):
        memory = self.memory("normal", paged=paged)
        lifecycle = OrganicMemoryLifecycle()
        before = self.note("fresh", lifecycle, memory)
        self.assertEqual(before["hostLifecycle"]["status"], "captured")
        first = memory.learn("amber harbor trace", source="fixture", retain_source_text=False)
        self.settle(lifecycle, memory, first)
        settled = self.note("normal-settle-completed", lifecycle, memory)
        self.assertEqual(settled["hostLifecycle"]["status"], "captured")
        self.assertEqual(lifecycle._legacy_clean_count, len(memory.assemblies))
        self.assertEqual(lifecycle.cycle, 1)
        old_count = lifecycle._legacy_clean_count
        second = memory.learn("violet ridge signal", source="fixture", retain_source_text=False)
        appended = self.note("append-leaves-legitimate-stale-count", lifecycle, memory)
        self.assertGreater(len(memory.assemblies), old_count)
        self.assertEqual(lifecycle._legacy_clean_count, old_count)
        self.assertTrue(appended["sameAssembliesHint"])
        if paged:
            with self.assertRaisesRegex(TypeError, "slices are unbounded"):
                memory.assemblies[old_count:]
            slicing = "not-supported; real helper takes its explicit PagedAssemblyView branch"
        else:
            tail = memory.assemblies[old_count:]
            self.assertIs(type(tail), list)
            self.assertEqual([row["id"] for row in tail], [second["assembly_id"]])
            slicing = "actual resident list slice supported"
        self.settle(lifecycle, memory, second)
        final = self.note("second-normal-settle-completed", lifecycle, memory, sliceBehavior=slicing)
        self.assertEqual(final["hostLifecycle"]["status"], "captured")
        self.assertEqual(lifecycle._legacy_clean_count, len(memory.assemblies))
        self.assertEqual(lifecycle.cycle, 2)
        self.assertTrue(all("source_text" not in row and "memory_stage" not in row for row in memory.assemblies))
        self.finish_diagnostic()

    def test_actual_resident_normal_settle_append_and_second_settle(self):
        self.normal_sequence(paged=False)

    def test_actual_paged_normal_settle_append_and_second_settle(self):
        self.normal_sequence(paged=True)

    def test_actual_foreign_and_invalid_memo_hints_are_not_pending_work(self):
        memory = self.memory("target")
        foreign = self.memory("foreign")
        memory.learn("amber harbor trace", source="fixture", retain_source_text=False)
        foreign.learn("other owner collection", source="fixture", retain_source_text=False)
        scenarios = (
            ("foreign-memory-and-collections", None, None),
            ("foreign-collection-only", "_legacy_clean_assemblies", foreign.assemblies),
            ("invalid-memory-hint-type", "_legacy_clean_memory", "not-a-memory"),
            ("invalid-assemblies-hint-type", "_legacy_clean_assemblies", {}),
            ("invalid-neurons-hint-type", "_legacy_clean_neurons", []),
            ("negative-count", "_legacy_clean_count", -1),
            ("ahead-count", "_legacy_clean_count", len(memory.assemblies) + 10),
            ("boolean-count", "_legacy_clean_count", True),
            ("invalid-none-count", "_legacy_clean_count", None),
            ("invalid-text-count", "_legacy_clean_count", "1"),
            ("invalid-fraction-count", "_legacy_clean_count", 0.5),
        )
        for label, field, value in scenarios:
            with self.subTest(label=label):
                lifecycle = OrganicMemoryLifecycle()
                lifecycle._discard_legacy_stage_labels_for_settle(foreign if field is None else memory)
                if field is not None:
                    setattr(lifecycle, field, value)  # isolated corruption diagnostic, never authority
                before = self.note(label + ":before-recheck", lifecycle, memory)
                outcome = {"status": "completed"}
                try:
                    lifecycle._discard_legacy_stage_labels_for_settle(memory)
                except TypeError as error:
                    outcome = {"status": "refused-invalid-count", "type": type(error).__name__, "error": str(error)}
                after = self.note(label + ":after-recheck", lifecycle, memory, helperOutcome=outcome)
                self.assertEqual(before["cycle"], 0)
                self.assertEqual(after["cycle"], 0)
                self.assertEqual(after["afterimageCount"], 0)
                if label.startswith("invalid-") and field == "_legacy_clean_count":
                    self.assertEqual(outcome["status"], "refused-invalid-count")
                else:
                    self.assertEqual(outcome["status"], "completed")
                    self.assertTrue(after["sameMemoryHint"] and after["sameAssembliesHint"] and after["sameNeuronsHint"])
                    self.assertEqual(lifecycle._legacy_clean_count, len(memory.assemblies))
        self.finish_diagnostic()
