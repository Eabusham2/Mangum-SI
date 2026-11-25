"""Small execution gate checks; no model, brain or retained data is created."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import patch


PATH = Path(__file__).resolve().parents[2] / "engine/omni_core/ultra_native_execution.py"
SPEC = importlib.util.spec_from_file_location("owned_ultra_execution_fixture", PATH)
E = importlib.util.module_from_spec(SPEC); sys.modules[SPEC.name] = E; SPEC.loader.exec_module(E)


class Domain:
    def __init__(self):
        self.lifetime = types.SimpleNamespace(_closed=False, _closing=False)
        self._mutation_revision = 0


class UltraExecutionCases(unittest.TestCase):
    def gate(self): return E.UltraExecutionGate(Domain())

    def test_parallel_reads_and_writer_fair_exclusion(self):
        gate = self.gate()
        entered, release, writer, late_reader = (threading.Event() for _ in range(4))
        failures = []
        def first():
            try:
                with gate.read(): entered.set(); release.wait(2)
            except BaseException as error: failures.append(error)
        def write():
            try:
                with gate.exclusive("learning"):
                    writer.set()
                    self.assertFalse(late_reader.is_set())
            except BaseException as error: failures.append(error)
        def late():
            try:
                with gate.read(): self.assertTrue(writer.is_set()); late_reader.set()
            except BaseException as error: failures.append(error)
        threads = [threading.Thread(target=first), threading.Thread(target=write), threading.Thread(target=late)]
        threads[0].start(); self.assertTrue(entered.wait(2))
        with gate.read(): self.assertEqual(gate.status()["activeReadLeases"], 2)
        threads[1].start()
        for _ in range(10000):
            if gate.status()["waitingWriters"]: break
            threading.Event().wait(.0001)
        self.assertEqual(gate.status()["waitingWriters"], 1)
        threads[2].start(); self.assertFalse(writer.is_set()); release.set()
        for thread in threads: thread.join(2); self.assertFalse(thread.is_alive())
        self.assertTrue(late_reader.is_set()); self.assertEqual(failures, [])
        self.assertEqual(gate.status()["activeReadLeases"], 0)

    def test_write_read_nesting_and_read_upgrade_refusal(self):
        gate = self.gate()
        with gate.exclusive("learning"):
            with gate.read(kind="forward") as receipt: self.assertFalse(receipt.exclusive)
            with self.assertRaises(E.UltraExecutionError):
                with gate.exclusive("learning"): pass
            with self.assertRaises(E.UltraExecutionError):
                with gate.exclusive("topology"): pass
        with gate.read():
            with self.assertRaisesRegex(E.UltraExecutionError, "read-to-write"):
                with gate.exclusive("learning"): pass
        with gate.exclusive("learning"): pass

    def test_slow_transaction_has_real_between_step_topology_boundary(self):
        gate = self.gate()
        with gate.exclusive("slow"):
            with gate.exclusive("learning"):
                with gate.read(): pass
                with self.assertRaises(E.UltraExecutionError):
                    with gate.exclusive("topology"): pass
            with gate.exclusive("topology"):
                self.assertTrue(gate.owns("topology"))
                for context in (gate.read(), gate.exclusive("learning"), gate.exclusive("topology")):
                    with self.assertRaises(E.UltraExecutionError):
                        with context: pass
            with gate.read(): pass
        self.assertIsNone(gate.status()["exclusiveKind"])

    def test_retained_bindings_do_not_hold_execution_and_stale_or_foreign_reuse_refuses(self):
        gate, other = self.gate(), self.gate()
        with gate.read() as receipt: binding = receipt.binding
        self.assertEqual(gate.status()["activeReadLeases"], 0)
        gate.validate(binding)
        with self.assertRaisesRegex(E.UltraExecutionError, "another domain"): other.validate(binding)
        with gate.exclusive("topology"): gate.domain._mutation_revision += 1
        with self.assertRaisesRegex(E.UltraExecutionError, "rebind or rebase"): gate.validate(binding)
        with gate.read(): gate.validate(gate.binding())

    def test_writer_cancellation_does_not_consume_lease_or_leak_waiter(self):
        gate = self.gate(); stop = threading.Event(); refused = threading.Event()
        failures = []
        def write():
            try:
                with gate.exclusive("topology", cancelled=stop.is_set): failures.append("entered")
            except InterruptedError: refused.set()
            except BaseException as error: failures.append(error)
        with gate.read():
            thread = threading.Thread(target=write); thread.start(); stop.set()
            self.assertTrue(refused.wait(2)); thread.join(2)
        self.assertEqual(failures, []); self.assertEqual(gate.status()["waitingWriters"], 0)
        with gate.exclusive("topology"): pass

    def test_failure_and_closed_lifetime_refuse_without_stale_execution(self):
        gate = self.gate()
        with self.assertRaisesRegex(ValueError, "fixture"):
            with gate.exclusive("learning"): raise ValueError("fixture")
        self.assertIsNone(gate.status()["exclusiveKind"])
        gate.domain.lifetime._closing = True
        with self.assertRaises(E.UltraExecutionError):
            with gate.read(): pass
        with self.assertRaises(E.UltraExecutionError):
            with gate.exclusive("learning"): pass

    def test_receipt_allocation_failure_releases_read_or_write_claim_and_preserves_outer_slow(self):
        gate = self.gate()
        for context in (gate.read(), gate.exclusive("learning")):
            with patch.object(E, "UltraExecutionReceipt", side_effect=MemoryError("fixture receipt")):
                with self.assertRaises(MemoryError):
                    with context: pass
            self.assertEqual(gate.status()["activeReadLeases"], 0)
            self.assertIsNone(gate.status()["exclusiveKind"])
        with gate.exclusive("slow"):
            with patch.object(E, "UltraExecutionReceipt", side_effect=MemoryError("fixture receipt")):
                with self.assertRaises(MemoryError):
                    with gate.exclusive("snapshot"): pass
            self.assertTrue(gate.owns("slow"))
        with gate.exclusive("learning"): pass


if __name__ == "__main__": unittest.main()
