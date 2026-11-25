"""Actual Standard CPU receipt entry and stock decoder, without training."""
from contextlib import ExitStack, contextmanager
import importlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .test_standard_regional import PACKAGE


def native(name):
    return importlib.import_module(PACKAGE + "." + name)


@unittest.skipUnless(sys.platform == "darwin" and sys.version_info[:3] == (3, 11, 9)
    and torch.__version__ == "2.10.0" and torch.version.git_version == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0",
    "no pinned native reader for this runtime")
class StandardCpuImageReceiptCases(unittest.TestCase):
    def setUp(self):
        try: from PIL import Image
        except ImportError: self.skipTest("stock image decoder requires Pillow")
        self.scope = ExitStack(); self.addCleanup(self.scope.close)
        self.root = Path(self.scope.enter_context(TemporaryDirectory(prefix="omni-cpu-image-receipt-")))
        o, s, r = native("offload"), native("shared_resource_ledger"), native("standard_regional")
        b, m = native("brain"), native("model")
        self.image, self.learning = native("standard_image_source_read"), native("standard_regional_learning")
        if not native("jsonl_span_runtime").initialize_at_worker_startup():
            self.skipTest("no qualified startup definition witness")
        self.ledger = s.SharedResourceLedger(self.root / "quota.sqlite3")
        reading = o.ResourceReading(32 * o.GIB, 24 * o.GIB, o.MIB, 128 * o.GIB, 100 * o.GIB)
        self.policy = o.ResourcePolicy(self.root, disk_reserve_bytes=0, reading_provider=lambda: reading,
            shared_resource_owner_id="standard-cpu-image-fixture", shared_storage_pool_bytes=4 * o.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.owner = r.StandardRegionalRevisiting(2, reserve=self.policy.reserve_ram,
            generator=torch.Generator(device="cpu").manual_seed(13)).eval()
        self.scope.callback(self.owner.close)
        self.fixture = SimpleNamespace(decoder=SimpleNamespace(_modules={"standard_regional": self.owner},
            config=SimpleNamespace(d_model=2)), resource_policy=self.policy)
        self.scope.enter_context(patch.object(b.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain forbidden")))
        self.scope.enter_context(patch.object(m.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")))
        self.scope.enter_context(patch.object(self.image, "automatic_image_profile_ready", return_value=True))
        self.brain_module, self.Image = b, Image

    def decoded(self, side):
        path = self.root / "fixture.png"
        pixels = bytes((i * 13) % 256 for i in range(side * side * 3))
        self.Image.frombytes("RGB", (side, side), pixels).save(path)
        fixture = SimpleNamespace(config=SimpleNamespace(image_size=side), device=torch.device("cpu"))
        decode = MethodType(self.brain_module.AdaptiveBrain._decode_image, fixture)
        value = decode(str(path))
        return value, decode, self.brain_module._IMAGE_DECODE_DEFINITIONS

    def receipt(self, target, **options):
        result, bulk = [], []
        original = self.image.update_dense_image_digest

        @contextmanager
        def no_training(_fixture, *, source_sha256):
            result.append(source_sha256)
            yield

        def trace(*args):
            accepted = original(*args)
            bulk.append(accepted)
            return accepted

        with patch.object(self.learning, "standard_regional_learning_batch", new=no_training), \
                patch.object(self.image, "update_dense_image_digest", new=trace):
            with self.learning.standard_regional_media_learning_batch(self.fixture, target,
                    fingerprint="a" * 64, kind="image", window=1, step=0, **options): pass
        return result[0], bulk

    def test_private_decoder_batches_exact_receipt_without_using_prepaid_staging(self):
        for side in (16, 32):
            with self.subTest(side=side):
                target, decode, definition = self.decoded(side)
                private = self.image.private_decoded_cpu_image(target, decode, definition)
                self.assertIs(private, target)
                buffer = self.owner._source_reader.buffer
                buffer.fill_(165)
                original, literal = self.receipt(target)
                accelerated, grouped = self.receipt(target, _private_cpu_target=private)
                self.assertEqual((literal, grouped), ([], [True]))
                self.assertEqual(accelerated, original)
                self.assertTrue(torch.all(buffer == 165))

    def test_nonoriginal_producer_alias_and_opaque_dispatch_remain_literal(self):
        class OpaqueMode(TorchDispatchMode):
            def __torch_dispatch__(self, function, types, args=(), kwargs=None):
                return function(*args, **(kwargs or {}))

        target, decode, definition = self.decoded(16)
        self.assertIsNone(self.image.private_decoded_cpu_image(target, lambda _: target, definition))
        private = self.image.private_decoded_cpu_image(target, decode, definition)
        baseline = self.receipt(target)
        with OpaqueMode():
            self.assertEqual(self.receipt(target, _private_cpu_target=private), (baseline[0], [False]))
        alias = target.as_strided(tuple(target.shape), target.stride())
        self.assertEqual(self.receipt(alias), self.receipt(alias, _private_cpu_target=alias))

    def test_profiler_installed_at_final_guard_preserves_second_original_fragment_stop(self):
        target, decode, definition = self.decoded(16)
        private = self.image.private_decoded_cpu_image(target, decode, definition)
        reader = native("standard_regional_tensor_read")
        fragment = reader.StandardRegionalTensorReader._fragment_bytes.__code__
        original_guard = self.image._dispatch_current
        fragments = []
        stop = InterruptedError("original second fragment")

        def observe(frame, event, _arg):
            if event == "call" and frame.f_code is fragment:
                fragments.append(frame.f_locals["count"])
                if len(fragments) == 2: raise stop

        def late_guard(device):
            accepted = original_guard(device)
            self.assertTrue(accepted)
            sys.setprofile(observe)
            return accepted

        old = sys.getprofile()
        try:
            with patch.object(self.image, "_dispatch_current", new=late_guard), self.assertRaises(InterruptedError) as caught:
                self.receipt(target, _private_cpu_target=private)
        finally:
            sys.setprofile(old)
        self.assertIs(caught.exception, stop)
        self.assertEqual(fragments, [4, 4])

    def test_same_bound_decoder_with_replaced_code_cannot_issue_private_image(self):
        target, decode, definition = self.decoded(16)
        function = decode.__func__
        original = function.__code__

        def replaced(_self, _path): return None

        try:
            function.__code__ = replaced.__code__
            self.assertIsNone(self.image.private_decoded_cpu_image(target, decode, definition))
        finally:
            function.__code__ = original
        self.assertIs(self.image.private_decoded_cpu_image(target, decode, definition), target)

    def test_missing_startup_argument_readers_remain_literal(self):
        target, decode, definition = self.decoded(16)
        baseline = self.receipt(target)
        with patch.object(native("jsonl_span_runtime"), "_argument_witnesses", None):
            self.assertIsNone(self.image.private_decoded_cpu_image(target, decode, definition))
            self.assertEqual(self.receipt(target, _private_cpu_target=target), baseline)

    def test_automatic_lane_does_not_add_audited_definition_reads(self):
        # A Python audit hook cannot be removed, even when the condition is
        # disabled. Keep this observer out of the rest of discovery.
        command = [sys.executable, "-B", "-m", "unittest",
            __name__ + ".StandardCpuImageReceiptCases._assert_audit_quiet_lane"]
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[2],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("skipped", result.stdout + result.stderr)

    def _assert_audit_quiet_lane(self):
        target, decode, definition = self.decoded(16)
        reader_hook = self.image._READ_ONLY_DISPATCH

        def reject(event, args):
            if (event == "object.__getattr__" and (args[0] is decode.__func__ or args[0] is reader_hook)
                    and args[1] in {"__code__", "__defaults__", "__kwdefaults__"}):
                raise InterruptedError("proof added an audited metadata lookup")

        sys.addaudithook(reject)
        literal, _ = self.receipt(target)
        private = self.image.private_decoded_cpu_image(target, decode, definition)
        self.assertIs(private, target)
        self.assertEqual(self.receipt(target, _private_cpu_target=private), (literal, [True]))


if __name__ == "__main__": unittest.main()
