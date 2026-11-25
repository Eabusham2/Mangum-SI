"""Actual Standard source receipt and MPS transfers, without model training."""
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from . import test_standard_regional_mps as existing


def native(name):
    return importlib.import_module(existing.P + "." + name)


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class StandardImageReceiptCases(unittest.TestCase):
    setUp = existing.StandardRegionalMpsCases.setUp
    retire = staticmethod(existing.StandardRegionalMpsCases.retire)
    decoder = existing.StandardRegionalMpsCases.decoder

    def require_startup_witness(self):
        if sys.version_info[:3] != (3, 11, 9) or not native("jsonl_span_runtime").initialize_at_worker_startup():
            self.skipTest("no qualified startup definition witness")

    @staticmethod
    def target(rows=8, columns=8):
        pixels = torch.arange(rows * columns * 3, dtype=torch.float32).remainder_(256).reshape(rows, columns, 3)
        return pixels.permute(2, 0, 1).unsqueeze(0).to("mps") / 127.5 - 1.0

    def digest_observed(self, value):
        helper, outcomes = native("standard_image_source_read"), []
        update = helper.update_dense_image_digest
        def witness(*args):
            accepted = update(*args)
            outcomes.append(accepted)
            return accepted
        with patch.object(helper, "update_dense_image_digest", new=witness):
            with native("standard_regional_tensor_read").standard_source_read_fence((value,)):
                result = self.owner._source_reader.digest(value, _qualify_bulk_image=True)
        return result, outcomes

    def test_actual_dense_image_receipts_preserve_raw_payload_and_nonzero_offset(self):
        for raw in (False, True):
            with self.subTest(raw=raw):
                if raw:
                    words = [0, -(1 << 31), 1, 0x7fc01234, -0x3fedcc, -0x800000]
                    storage = torch.tensor((words * 40)[:197], dtype=torch.int32).to("mps")
                    value = storage[5:].view(torch.float32).reshape(8, 8, 3).permute(2, 0, 1).unsqueeze(0)
                else:
                    value = self.target()
                expected = self.owner.source_digest(value)
                result, outcomes = self.digest_observed(value)
                self.assertEqual(result, expected)
                self.assertEqual(outcomes, [True])

    def test_holes_and_unknown_dispatch_leave_original_fragment_path(self):
        class OpaqueMode(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                return function(*args, **(kwargs or {}))
        normal, holes = self.target(), self.target(8, 16)[:, :, :, ::2]
        self.assertEqual(self.digest_observed(holes), (self.owner.source_digest(holes), [False]))
        with OpaqueMode():
            self.assertEqual(self.digest_observed(normal), (self.owner.source_digest(normal), [False]))

    def test_late_profile_falls_back_after_the_original_admission_without_repeating_it(self):
        value = self.target()
        expected = self.owner.source_digest(value)
        original = self.pager.admit_compute
        previous = sys.getprofile()
        events = []
        def admit(*args, **kwargs):
            events.append(1)
            result = original(*args, **kwargs)
            sys.setprofile(lambda *_: None)
            return result
        try:
            with patch.object(self.pager, "admit_compute", new=admit):
                self.assertEqual(self.digest_observed(value), (expected, [False]))
        finally: sys.setprofile(previous)
        self.assertEqual(events, [1])

    @unittest.skipUnless(hasattr(sys, "monitoring"), "local monitoring requires CPython 3.12+")
    def test_local_monitoring_keeps_original_image_fragments_even_without_global_events(self):
        value = self.target()
        expected = self.owner.source_digest(value)
        method = native("standard_regional_tensor_read").StandardRegionalTensorReader._fragment_bytes
        monitor = sys.monitoring
        slot = next((number for number in range(6) if monitor.get_tool(number) is None), None)
        if slot is None: self.skipTest("no monitoring slot available")
        monitor.use_tool_id(slot, "owned-image-source-regression")
        try:
            monitor.set_local_events(slot, method.__code__, monitor.events.PY_START)
            self.assertEqual(monitor.get_events(slot), 0)
            self.assertEqual(self.digest_observed(value), (expected, [False]))
        finally:
            monitor.set_local_events(slot, method.__code__, 0)
            monitor.free_tool_id(slot)

    def test_actual_learning_boundary_only_opts_in_image_without_replacing_existing_owner(self):
        L = native("standard_regional_learning")
        helper = native("standard_image_source_read")
        value = self.target()
        brain = SimpleNamespace(decoder=self.decoder(), resource_policy=self.policy)
        identities, uses = [], []
        update = helper.update_dense_image_digest
        def witness(*args):
            used = update(*args)
            uses.append(used)
            return used
        @contextmanager
        def no_training(_brain, *, source_sha256):
            identities.append(source_sha256)
            yield None
        def run(kind="image", flag=False):
            with L.standard_regional_media_learning_batch(brain, value, fingerprint="c" * 64,
                    window=1, step=0, kind=kind, _qualify_bulk_image=flag):
                pass  # No optimizer step, learning or gradient work.
        with patch.object(L, "standard_regional_learning_batch", new=no_training), \
                patch.object(helper, "update_dense_image_digest", new=witness):
            run()
            run(flag=True)
            run(kind="video", flag=True)
            with patch.object(self.owner, "source_digest", wraps=self.owner.source_digest) as legacy:
                run(flag=True)
                legacy.assert_called_once_with(value)
        self.assertEqual(uses, [True])
        self.assertEqual(identities[0], identities[1])
        self.assertNotEqual(identities[0], identities[2])
        self.assertEqual(identities[0], identities[3])

    def test_default_image_receipt_uses_original_runtime_metadata_not_a_fabricated_reader_lease(self):
        self.require_startup_witness()
        learning = native("standard_regional_learning")
        image = native("standard_image_source_read")
        extensions = native("trusted_backend_extensions")
        value = self.target(16, 16)
        brain = SimpleNamespace(decoder=self.decoder(), resource_policy=self.policy)
        reader = self.owner._source_reader
        self.assertIsNone(reader.lease)  # The generated source window is part of _metadata.
        self.assertIsNotNone(self.owner._metadata.lease)
        physical = value.detach().as_strided((value.numel(),), (1,), 0).view(torch.uint8).cpu()
        identities = []

        @contextmanager
        def no_training(_brain, *, source_sha256):
            identities.append(source_sha256)
            yield None

        def run(kwargs):
            reader.buffer.fill_(165)
            with learning.standard_regional_media_learning_batch(brain, value, fingerprint="a" * 64,
                    window=1, step=0, kind="image", **kwargs):
                pass
            return reader.buffer[:physical.numel()].clone()

        with patch.object(image, "automatic_image_profile_ready", return_value=True), \
                patch.object(extensions, "_NATIVE_CODE_WAS_EXPOSED", False), \
                patch.object(learning, "standard_regional_learning_batch", new=no_training):
            literal = run({"_qualify_bulk_image": False})
            automatic = run({})
            with patch.object(extensions, "_NATIVE_CODE_WAS_EXPOSED", True):
                observed = run({})
        self.assertTrue(torch.equal(automatic, physical))
        self.assertFalse(torch.equal(literal, physical))
        self.assertTrue(torch.all(literal[4:] == 165))
        self.assertTrue(torch.equal(observed, literal))
        self.assertEqual(identities, [identities[0]] * 3)

    def test_late_in_place_code_change_cannot_authorize_bulk_fragments(self):
        value = self.target()
        expected = self.owner.source_digest(value)
        read = native("standard_regional_tensor_read")
        function = read.StandardRegionalTensorReader._fragment_bytes
        baseline = function.__code__
        original = self.pager.admit_compute
        count = []

        def forged(reader, value, storage, start, size):
            reader.buffer[:size].copy_(storage[start:start + size], non_blocking=False)
            torch.mps.synchronize()
            if size > 4: reader.buffer[:size].zero_()
            return reader.buffer[:size]

        def late(*args, **kwargs):
            count.append(1)
            result = original(*args, **kwargs)
            function.__code__ = forged.__code__
            return result

        try:
            with patch.object(self.pager, "admit_compute", new=late):
                result, attempts = self.digest_observed(value)
        finally: function.__code__ = baseline
        self.assertEqual((result, attempts, count), (expected, [False], [1]))

    def test_default_backs_off_if_admission_replaces_the_prepaid_buffer(self):
        self.require_startup_witness()
        learning = native("standard_regional_learning")
        image = native("standard_image_source_read")
        extensions = native("trusted_backend_extensions")
        value = self.target(16, 16)
        brain = SimpleNamespace(decoder=self.decoder(), resource_policy=self.policy)
        reader = self.owner._source_reader
        retained = reader.buffer
        original = self.pager.admit_compute
        checked, receipts = [], []

        @contextmanager
        def no_training(_brain, *, source_sha256):
            receipts.append(source_sha256)
            yield None

        def run(kwargs):
            with learning.standard_regional_media_learning_batch(brain, value, fingerprint="d" * 64,
                    window=1, step=0, kind="image", **kwargs):
                pass

        with self.policy.reserve_ram(retained.numel(), "independent CPU source-window control"):
            replacement = torch.full_like(retained, 165)
            def late(*args, **kwargs):
                checked.append(True)
                value = original(*args, **kwargs)
                reader.buffer = replacement
                return value

            try:
                with patch.object(image, "automatic_image_profile_ready", return_value=True), \
                        patch.object(extensions, "_NATIVE_CODE_WAS_EXPOSED", False), \
                        patch.object(learning, "standard_regional_learning_batch", new=no_training):
                    run({"_qualify_bulk_image": False})
                    with patch.object(self.pager, "admit_compute", new=late): run({})
                self.assertIs(reader.buffer, replacement)
                self.assertTrue(torch.all(replacement[4:] == 165))
            finally: reader.buffer = retained
        self.assertEqual(checked, [True])
        self.assertEqual(receipts, [receipts[0]] * 2)


class StandardCpuImageReceiptCases(unittest.TestCase):
    def test_private_cpu_word_rows_match_the_literal_receipt_and_leave_scratch_untouched(self):
        if (sys.version_info[:3] != (3, 11, 9)
                or not native("jsonl_span_runtime").initialize_at_worker_startup()):
            self.skipTest("no qualified startup definition witness")
        helpers = native("standard_image_source_read")
        if torch.version.git_version != helpers._MEASURED_TORCH_REVISION:
            self.skipTest("different Torch native read profile")
        offload = native("offload")
        with TemporaryDirectory(prefix="cpu-image-receipt-") as directory:
            root = Path(directory)
            ledger = native("shared_resource_ledger").SharedResourceLedger(root / "quota.sqlite3")
            policy = offload.ResourcePolicy(
                root, shared_ledger=ledger, shared_resource_owner_id="cpu-image-receipt",
                shared_storage_pool_bytes=4 * offload.MIB, execution_device="cpu",
                device_resource_settings={"version": 1, "allocations": [], "allowStorageSpill": False,
                    "autoIncreaseStorage": False, "storageDirectories": []})
            owner = native("standard_regional").StandardRegionalRevisiting(2, reserve=policy.reserve_ram,
                generator=torch.Generator(device="cpu").manual_seed(13)).eval()
            try:
                reader = owner._source_reader
                source = torch.arange(3 * 32 * 32, dtype=torch.int32)
                source[:5] = torch.tensor([1, -0x80000000, 0x7F800001, 0x7FC00001, 0x7F800000], dtype=torch.int32)
                target = source.view(torch.float32).reshape(1, 32, 32, 3).permute(0, 3, 1, 2).clone()
                self.assertIsNone(target._base)
                self.assertEqual(target.stride()[1:], (1, 96, 3))
                known = owner.source_digest(target)
                before = target.view(torch.int32).clone()
                reader.buffer.fill_(173)
                with patch.object(helpers, "automatic_image_profile_ready", return_value=True):
                    with native("standard_regional_tensor_read").standard_source_read_fence((target,)):
                        qualifier = helpers.issue_automatic_image_receipt(owner, reader, target, _private_cpu_target=target)
                        self.assertIs(type(qualifier), helpers._ImageReceipt)
                        self.assertEqual(reader.digest(target, _qualify_bulk_image=qualifier), known)
                        del qualifier
                self.assertTrue(torch.equal(target.view(torch.int32), before))
                self.assertTrue(bool((reader.buffer == 173).all()))
            finally:
                owner.close()
            self.assertEqual(policy.status(fresh_memory_sample=True)["sharedQuota"]["ramEscrowBytes"], 0)


if __name__ == "__main__": unittest.main()
