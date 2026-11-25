"""TWO new real tiny numeric/journal COMPONENT controls, not a Brain.

Existing hash-verified ABI3 is supplied by the reviewed external runner. No
Brain/Decoder constructor, corpus, sampler, model checkpoint or native build
runs. Real component Step/OLD and the existing journal persistence are used.
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as N, offload as O, basic_native_factory as F
from omni_core.basic_learning import basic_packed_online_step
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.basic_ternary_codec import iter_unpack_trits
from omni_core.native_core_paging import NativeCorePager
from omni_core.parameter_diagnostics import ParameterDeltaJournal
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.working_attention_paging import WorkingAttentionPager


@unittest.skipUnless(os.environ.get("OMNI_BASIC_DIAGNOSTIC_REVIEWED") == "1", "requires the exact guarded two-method component runner")
class BasicParameterDiagnosticCases(unittest.TestCase):
    def setUp(self):
        self.body_passed = False
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for kind in (B.AdaptiveBrain, N.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__new__", side_effect=AssertionError("full neural construction forbidden")))
        self.directory = Path(tempfile.mkdtemp(prefix="diagnostic-case-", dir=os.environ["OMNI_BASIC_DIAGNOSTIC_SCRATCH_ROOT"]))
        self.domains, self.pagers, self.activities, self.journals = [], [], [], []
        self.ledger = None; self.addCleanup(self.retire)
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-diagnostic-component", shared_storage_pool_bytes=16 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 16 * O.MIB:
            self.skipTest("actual statfs refused fixture pool plus1GiB floor")
        if self.policy.status(estimated_ram_bytes=16 * O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual policy refused tiny diagnostic component headroom")
        self.global_rng = torch.get_rng_state().clone()

    def _callTestMethod(self, method):
        result = super()._callTestMethod(method)
        self.body_passed = True
        return result

    def component(self):
        pager = NativeCorePager(self.directory / "pages", resource_policy=self.policy, cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        self.pagers.append(pager)
        domain = F.BasicNativeDomain.component(self.policy, pager,
            (F.BasicMatrixDeclaration("matrix", BasicOwnerLayout(2, 128, True), .25),), seed=9187,
            kernel_directory=Path(os.environ["OMNI_BASIC_DIAGNOSTIC_KERNEL_DIRECTORY"]))
        self.domains.append(domain)
        activity = WorkingAttentionPager(self.directory / "activity", resident_budget_bytes=O.MIB,
            scratch_budget_bytes=65536, device_tile_budget_bytes=65536, resource_policy=self.policy,
            page_tokens=8, compute_device="cpu")
        self.activities.append(activity); domain.bind_working_pager(activity)
        return domain, domain._owners["matrix"]

    @staticmethod
    def physical(owner):
        result = []
        for codes, scales, spec in (("_basic_codes", "_basic_scales_le", owner.layout.weights),
                ("_basic_bias_codes", "_basic_bias_scales_le", owner.layout.bias_stream)):
            raw = bytes(owner._read_bytes(owner._buffers[codes], 0, owner._buffers[codes].numel()))
            scale = bytes(owner._read_bytes(owner._buffers[scales], 0, owner._buffers[scales].numel()))
            result.extend(value * struct.unpack_from("<e", scale, index // 128 * 2)[0]
                for index, value in enumerate(iter_unpack_trits(spec, raw)))
        return result

    def journal(self, domain):
        result = ParameterDeltaJournal((("component", domain.root),), directory=self.directory / "diagnostic",
            reserve_ram=self.reserve,
            reserve_disk=self.policy.require_disk, resource_policy=self.policy)
        self.journals.append(result)
        self.assertEqual(result.scope["packedUnit"], "physical-radix3-trit-times-own-F16-shared-scale")
        self.assertFalse(result.scope["includesVsaVectors"])
        return result

    def reserve(self, amount):
        status = self.policy.status(estimated_ram_bytes=amount, fresh_memory_sample=True)
        if status["memoryPressure"]:
            raise O.NeuralStateResourcePause("actual tiny diagnostic component headroom refused", status)

    def update(self, domain, owner, *, before_abort=None, sign=1.):
        with basic_packed_online_step((domain.root,), learning_rate=.7, max_scratch_synapses=512) as step:
            inputs = torch.ones((2, 128), dtype=torch.float32, requires_grad=True)
            output = owner(inputs)
            loss = output.sum() * sign
            loss.backward()
            loss = output = inputs = None; gc.collect()
            step.retire_completed_derivative_inputs()
            if before_abort is not None:
                step.controller.commit(retain_rollback=True)
                before_abort()

    def test_actual_physical_nonzero_delta_and_original_old_restoration_to_zero(self):
        domain, owner = self.component()
        before, state, rng = self.physical(owner), owner._canonical_state, domain._rng_state()
        journal = self.journal(domain)
        def check_then_abort():
            current = self.physical(owner)
            expected = math.sqrt(sum((after - old) ** 2 for old, after in zip(before, current)))
            self.assertGreater(expected, 0.)
            self.assertAlmostEqual(journal.delta_norm(), expected, places=12)
            raise RuntimeError("deliberate actual component OLD")
        with self.assertRaisesRegex(RuntimeError, "deliberate actual component OLD"):
            self.update(domain, owner, before_abort=check_then_abort)
        self.assertIs(owner._canonical_state, state)
        self.assertEqual(self.physical(owner), before)
        self.assertTrue(torch.equal(domain._rng_state(), rng))
        self.assertEqual(journal.delta_norm(), 0.)
        self.assertTrue(torch.equal(torch.get_rng_state(), self.global_rng))

    def test_actual_export_resume_keeps_first_before_radix3_scaled_baseline(self):
        domain, owner = self.component()
        before = self.physical(owner)
        journal = self.journal(domain)
        self.update(domain, owner)
        expected = math.sqrt(sum((after - old) ** 2 for old, after in zip(before, self.physical(owner))))
        self.assertGreater(expected, 0.)
        binding = hashlib.sha256(b"synthetic-component-diagnostic-binding-not-a-Root-grant").hexdigest()
        destination = self.directory / "export"
        receipt = journal.export_resume_state(destination, binding_id=binding)
        manifest = json.loads((destination / "manifest.json").read_text())
        self.assertTrue(all(row["basic_encoding"] == "omni-basic-radix3-g128-f16" for row in manifest["owners"]))
        restored = ParameterDeltaJournal.from_resume_state((("component", domain.root),), destination,
            binding_id=binding, expected_manifest_sha256=receipt["manifestSha256"], directory=self.directory / "resumed",
            reserve_ram=self.reserve,
            reserve_disk=self.policy.require_disk, resource_policy=self.policy)
        self.journals.append(restored)
        self.assertAlmostEqual(restored.delta_norm(), expected, places=12)
        self.update(domain, owner, sign=-1.)
        expected = math.sqrt(sum((after - old) ** 2 for old, after in zip(before, self.physical(owner))))
        self.assertAlmostEqual(journal.delta_norm(), expected, places=12)
        self.assertAlmostEqual(restored.delta_norm(), expected, places=12)
        self.assertTrue(torch.equal(torch.get_rng_state(), self.global_rng))

    def retire(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(test is self for test, _error in result.failures + result.errors)
        cleanup = None
        try:
            gc.collect()
            for journal in reversed(self.journals): journal.close()
            for domain in reversed(self.domains):
                if domain._learning_step is not None: domain._learning_step.retry_cleanup()
                domain.close()
            for activity in reversed(self.activities): activity.close()
            for pager in reversed(self.pagers): pager.close()
            if self.ledger is not None:
                with self.ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        except BaseException as error: cleanup = error
        retained = not self.body_passed or failed or cleanup is not None
        print("BASIC_DIAGNOSTIC_COMPONENT " + json.dumps({"test": self.id(), "scratch": str(self.directory),
            "retained": retained, "cleanupAcknowledged": cleanup is None, "wholeBrainVerified": False}, sort_keys=True), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup
