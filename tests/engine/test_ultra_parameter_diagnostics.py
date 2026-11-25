"""Actual tiny packed26 journal/mutation/pin tests, no model construction."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import test_ultra_host_activity_state as fixture

PACKAGE = fixture.PACKAGE
D = importlib.import_module(PACKAGE + ".parameter_diagnostics")
U = importlib.import_module(PACKAGE + ".ultra_parameter_diagnostics")
N = importlib.import_module(PACKAGE + ".model")
C = importlib.import_module(PACKAGE + ".ultra_native_construction")
M = importlib.import_module(PACKAGE + ".ultra_connections")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")


class DiagnosticCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory(prefix="omni-ultra-diagnostic-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.ledger = fixture.Ledger(); self.resources = fixture.R.ResourceHooks(self.ledger.reserve)
        self.owners, self.journals, self.pools, self.backends = [], [], [], []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for value in reversed(self.journals): value.close()
        for value in reversed(self.owners): value.close()
        for value in reversed(self.backends): value.close()
        for value in reversed(self.pools): value.close()
        self.assertEqual(self.ledger.held, 0)

    def operator(self, paged=False, cortical=False):
        pool = None
        if paged:
            pool = P.UltraPagePool(self.root / ("pool-" + str(len(self.pools))), "diag-scope", resources=self.resources,
                page_bytes=64, cache_bytes=4096, max_disk_bytes=10**7, max_metadata_bytes=10**7)
            self.pools.append(pool)
        backend = C.UltraNativeConstruction("diag-scope", seed=7, resources=self.resources, page_pool=pool,
            metadata_budget_bytes=1024 * 1024, auxiliary_budget_bytes=65536)
        self.backends.append(backend)
        def source():
            root = torch.nn.Module(); root.projection = N.PackedAdaptiveBitLinear(3, 2)
            if cortical: root.region = backend.construct_cortical_region(2)
            return root
        result = backend.build(source)
        self.owners.append(result)
        return result

    def journal(self, result):
        value = D.ParameterDeltaJournal([("decoder", result.module)], directory=self.root / "journal",
            reserve_ram=lambda _size: None, reserve_disk=lambda *_args: None)
        self.journals.append(value)
        return value

    @staticmethod
    def change_first(owner, strength):
        state = owner.get_extra_state()
        before = owner.matrix
        contacts = [before.contact(row, column) for row in range(before.rows) for column in range(before.columns)]
        matrix = M.UltraConnectionMatrix.from_values(before.rows, before.columns,
            [contact.sign for contact in contacts], [strength] + [contact.strength for contact in contacts[1:]],
            [contact.resistance for contact in contacts])
        old_snapshot, staged = state["matrix"], None
        try:
            if owner._paged_activity_state:
                staged = P.UltraPagedConnectionMatrix.from_resident(owner.paged_state_pool, matrix)
                state["matrix"] = staged.snapshot()
            else:
                state["matrix"] = matrix.snapshot()
            owner.set_extra_state(state)
        finally:
            P.release_snapshot_readers(old_snapshot)
            P.release_snapshot_readers(state)
            if staged is not None: staged.close()

    def test_actual_declared_journal_observes_strength1_to26_and_exact_net_reversion(self):
        result = self.operator()
        journal = self.journal(result)
        self.assertIsInstance(journal, D.ParameterDeltaJournal)
        self.assertIs(type(journal._ultra), U.UltraParameterDeltaJournal)
        owner = result.module.projection.owner
        self.assertEqual(journal.delta_norm(), 0.)
        self.change_first(owner, 26)
        self.assertEqual(journal.delta_norm(), 25.)
        self.change_first(owner, 1)
        self.assertEqual(journal.delta_norm(), 0.)
        self.assertFalse(journal.inventory()["legacyTensorGetterUsed"])

    def test_paged_baseline_has_independent_reader_and_no_dense_tensor_getter(self):
        result = self.operator(paged=True)
        journal = self.journal(result)
        owner = result.module.projection.owner
        matrix = owner.matrix
        self.change_first(owner, 26)
        self.assertTrue(matrix._closed)
        with patch.object(torch, "stack", side_effect=AssertionError("dense model stack")):
            self.assertEqual(journal.delta_norm(), 25.)
        self.assertTrue(any(type(value) is P.UltraPagedConnectionMatrix and not value._closed for value in journal._ultra.matrices.values()))

    def test_independent_opposing_parallel_contacts_are_not_coalesced(self):
        base = M.UltraConnectionMatrix.from_values(1, 1, [0], [1])
        after = base.with_parallel_contacts([M.UltraContact(0, 0, 1, 26), M.UltraContact(0, 0, -1, 26)])
        self.assertEqual(U.matrix_square(base, after), 2 * (1 + 25**2))
        self.assertEqual(U.matrix_square(after, base), 2 * (1 + 25**2))

    def test_actual_learned_neuronal_codes_participate_separately_from_projection_weights(self):
        result = self.operator(cortical=True)
        journal = self.journal(result)
        owner = result.cortical_owners[0]
        role, name = next(iter(owner.codes)), next(iter(next(iter(owner.codes.values()))))
        before = owner.codes[role][name][0]
        owner.codes[role][name][0] = 26 if before != 26 else 25
        owner.revision += 1
        self.assertEqual(journal.delta_norm(), abs(owner.codes[role][name][0] - before))

    def test_resume_baseline_uses_closed_native_store_not_legacy16_tensor_files(self):
        result = self.operator(paged=True, cortical=True)
        journal = self.journal(result)
        self.change_first(result.module.projection.owner, 26)
        expected = journal.delta_norm()
        destination = self.root / "exported"
        receipt = journal.export_resume_state(destination, binding_id="a" * 64)
        self.assertEqual(receipt["format"], U.FORMAT)
        self.assertFalse((destination / "controls.safetensors").exists())
        self.assertFalse((destination / "changed.sqlite").exists())
        restored = D.ParameterDeltaJournal.from_resume_state([("decoder", result.module)], destination,
            binding_id="a" * 64, expected_manifest_sha256=receipt["manifestSha256"], directory=self.root / "resumed",
            reserve_ram=lambda _size, *_args: None, reserve_disk=lambda *_args: None)
        self.journals.append(restored)
        self.assertEqual(restored.delta_norm(), expected)

    def test_authenticated_inventory_rejects_missing_blob_and_changed_scope_before_model_restore(self):
        result = self.operator(paged=True, cortical=True)
        journal = self.journal(result)
        destination = self.root / "verified"
        receipt = journal.export_resume_state(destination, binding_id="a" * 64)
        path = destination / "manifest.json"
        body = json.loads(path.read_text())
        with U.verified_resume_source(destination, binding_id="a" * 64,
                expected_manifest_sha256=receipt["manifestSha256"]) as (manifest, _store, state):
            self.assertEqual(manifest["pointer"], body["pointer"])
            self.assertEqual(state["rootNames"], ("decoder",))
            self.assertEqual((destination / "state/LOCK").stat().st_size, 1)
        missing = dict(body, files=dict(body["files"]))
        omitted = next(name for name in missing["files"] if "/blobs/" in name)
        missing["files"].pop(omitted)
        path.write_bytes(U.canonical(missing))
        from hashlib import sha256
        with self.assertRaisesRegex(U.UltraDiagnosticError, "closure"):
            with U.verified_resume_source(destination, binding_id="a" * 64,
                    expected_manifest_sha256=sha256(path.read_bytes()).hexdigest()): pass
        changed = dict(body, scope=dict(body["scope"], wholeBrainDelta=True))
        path.write_bytes(U.canonical(changed))
        with self.assertRaisesRegex(U.UltraDiagnosticError, "scope"):
            with U.verified_resume_source(destination, binding_id="a" * 64,
                    expected_manifest_sha256=sha256(path.read_bytes()).hexdigest()): pass

    def test_verified_resume_keeps_blob_stop_if_its_automatic_store_close_also_fails(self):
        operator = self.operator()
        journal = self.journal(operator)
        destination = self.root / "stop-resume"
        receipt = journal.export_resume_state(destination, binding_id="a" * 64)
        offload = importlib.import_module(PACKAGE + ".offload")
        ledger = offload.SharedResourceLedger(self.root / "materialize-quota.sqlite3")
        policy = offload.ResourcePolicy(self.root, shared_resource_owner_id="diagnostic-resume-blob", shared_ledger=ledger,
            include_accelerator_memory=False, disk_reserve_bytes=0, execution_device="cpu")
        stop = InterruptedError("original Stop reading a verified diagnostic blob")
        first_error = OSError("initial RAM release lost acknowledgement")
        close_error = OSError("automatic Store close lost its RAM acknowledgement")
        claims, attempts, active = [], [], []
        def reserve(size, label):
            lease = policy.reserve_ram(size, label)
            if label == "Ultra full blob materialization": claims.append(lease)
            return lease
        release = ledger.release
        def lose_ack(token):
            if claims and token == claims[0]._lease.token:
                attempts.append(token)
                if len(attempts) == 1: raise first_error
                if len(attempts) == 2: raise close_error
            return release(token)
        try:
            with patch.object(ledger, "release", lose_ack):
                with self.assertRaises(InterruptedError) as caught:
                    with U.verified_resume_source(destination, binding_id="a" * 64,
                            expected_manifest_sha256=receipt["manifestSha256"], reserve=reserve) as (_manifest, store, state):
                        active.append(store)
                        blob = state["matrices"][0][1]["signs"]
                        self.assertIs(type(blob), U.VerifiedBlob)
                        with patch.object(store, "_read_exact", side_effect=stop): blob.materialize()
                self.assertIs(caught.exception, stop)
                self.assertIs(stop.cleanup_error, first_error)
                self.assertIs(stop.store_close_error, close_error)
                self.assertIs(stop.cleanup_retirement_owner, store)
                claim, = claims
                self.assertEqual(attempts, [claim._lease.token] * 2)
                self.assertGreater(ledger.status()["ramEscrowBytes"], 0)
                store.close()
                self.assertEqual(attempts, [claim._lease.token] * 3)
                self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
        finally:
            for store in active: store.close()


if __name__ == "__main__": unittest.main()
