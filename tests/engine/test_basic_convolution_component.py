"""DRAFT real CONVOLUTION v5 COMPONENT controls; never whole Basic coverage.

Only an explicit later review opt-in imports Torch/production. A separately
approved existing temporary ABI6+ABI4 bundle is REQUIRED; this fixture never
builds, installs or imports a Brain/Decoder instance. Real policy/SQLite/pager/
MSS/Step participants are used. Tiny dense learned tensors occur ONLY in test
references. No corpus, source producer, sampler, optimizer loop or root grant.
"""
from contextlib import ExitStack
import gc
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("OMNI_BASIC_CONV_COMPONENT_REVIEWED") == "1", "draft Conv5 source awaits whole joined review")
class BasicConvolutionComponentCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = {"torch": "torch", "B": "omni_core.brain", "M": "omni_core.model", "O": "omni_core.offload",
            "F": "omni_core.basic_native_factory", "C": "omni_core.basic_native_state", "Q": "omni_core.basic_convolutions",
            "L": "omni_core.basic_convolution_learning", "T": "omni_core.basic_tables", "S": "omni_core.basic_learning",
            "D": "omni_core.basic_convolution_layout", "P": "omni_core.basic_ternary_codec",
            "N": "omni_core.basic_training_namespace", "A": "omni_core.native_core_paging",
            "W": "omni_core.working_attention_paging", "R": "omni_core.shared_resource_ledger",
            "TR": "omni_core.training_randomness"}
        for name, module in modules.items():
            setattr(cls, name, importlib.import_module(module))
        supplied = os.environ.get("OMNI_BASIC_CONV_COMPONENT_KERNEL_DIRECTORY")
        if not supplied:
            raise RuntimeError("Conv5 fixture needs its separately approved existing temporary ABI6+ABI4 bundle; never auto-build")
        cls.native = Path(supplied).resolve()
        from omni_core.basic_convolution_kernel import basic_convolution_library_name
        from omni_core.basic_table_kernel import basic_table_library_name
        for name in (basic_convolution_library_name(), basic_table_library_name(),
                "basic-convolution-manifest.json", "basic-tables-manifest.json"):
            if (cls.native / name).is_symlink() or not (cls.native / name).is_file():
                raise RuntimeError("Conv5 fixture lacks its actual approved plain native dependency: " + name)

    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-convolution-component-",
            dir=os.environ.get("OMNI_BASIC_CONV_COMPONENT_SCRATCH_ROOT")))
        self.domains, self.pagers, self.activities, self.namespaces = [], [], [], []
        self.ledger = None; self.addCleanup(self.retire)
        for kind in (self.B.AdaptiveBrain, self.M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(self.O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: self.O.GIB)))
        self.ledger = self.R.SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = self.O.ResourcePolicy(self.directory, ram_reserve_bytes=self.O.MIB, disk_reserve_bytes=self.O.GIB,
            shared_resource_owner_id="basic-convolution-component", shared_storage_pool_bytes=8 * self.O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < self.O.GIB + 8 * self.O.MIB:
            self.skipTest("actual statfs refused fixture1GiB floor/8MiB pool")
        if self.policy.status(estimated_ram_bytes=8 * self.O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS policy refused headroom; no fabricated capacity readings")

    def retire(self):
        outcome = self._outcome
        result = None if outcome is None else outcome.result
        # Python3.10 feeds outcome.errors/skipped into TestResult only AFTER
        # doCleanups. Looking only at result.errors would delete this case's
        # failure root and incorrectly label it verified during cleanup.
        failed = (any(test is self and error is not None for test, error in getattr(outcome, "errors", ()))
            or result is not None and any(test is self for test, _error in result.failures + result.errors))
        skipped = (any(test is self for test, _reason in getattr(outcome, "skipped", ()))
            or result is not None and any(test is self for test, _reason in result.skipped))
        cleanup = None
        try:
            gc.collect()
            for namespace in reversed(self.namespaces): namespace.close()
            for domain in reversed(self.domains):
                if domain._learning_step is not None: domain._learning_step.retry_cleanup()
                for owner in domain._children: owner.retry_cleanup()
                domain.close()
            for pager in reversed(self.activities): pager.close()
            for pager in reversed(self.pagers): pager.close()
            if self.ledger is not None:
                with self.ledger._transaction() as database:
                    self.assertEqual(database.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        except BaseException as error:
            cleanup = error
        physical, seen = 0, set()
        for path in self.directory.rglob("*"):
            value = path.lstat()
            if (value.st_dev, value.st_ino) not in seen:
                seen.add((value.st_dev, value.st_ino))
                physical += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
        if physical > 8 * self.O.MIB and cleanup is None:
            cleanup = AssertionError("actual physical convolution component scratch exceeded8MiB")
        retained = failed or cleanup is not None
        print("BASIC_CONVOLUTION_COMPONENT_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory),
            "physicalBytes": physical, "retained": retained, "cleanupAcknowledged": cleanup is None,
            "verified": not failed and not skipped and cleanup is None, "wholeBrain": False}), flush=True)
        if not retained:
            shutil.rmtree(self.directory)
        if cleanup is not None:
            raise cleanup

    def pager(self, name):
        pager = self.A.NativeCorePager(self.directory / name, resource_policy=self.policy,
            cpu_hot_bytes=self.O.MIB, chunk_bytes=65536)
        self.pagers.append(pager)
        return pager

    def activity(self, domain, name):
        working = self.W.WorkingAttentionPager(self.directory / name, resource_policy=self.policy, compute_device="cpu",
            resident_budget_bytes=self.O.MIB, scratch_budget_bytes=65536, device_tile_budget_bytes=65536, page_tokens=8)
        self.activities.append(working); domain.bind_working_pager(working)

    def declarations(self, *, all_bias=True):
        return tuple(self.D.BasicConvolutionDeclaration("media." + ("transpose" if transposed else "ordinary") + str(dimensions),
            dimensions, transposed, 6, 6, 3, stride=2, padding=1, groups=2,
            output_padding=1 if transposed else 0, shared_scale=.125,
            bias=all_bias or (dimensions + int(transposed)) % 2 == 0)
            for transposed in (False, True) for dimensions in (1, 2, 3))

    def born(self, name="born", *, declarations=None):
        declarations = self.declarations() if declarations is None else declarations
        with patch.object(self.M._PackedAdaptiveConvBase, "__init__", side_effect=AssertionError("old native16 convolution initializer forbidden")), \
                patch.object(self.M.PackedAdaptiveTernaryEmbedding, "__init__", side_effect=AssertionError("old embedding initializer forbidden")):
            domain = self.F.BasicNativeDomain.native_convolution_component(self.policy, self.pager(name), declarations,
                seed=72109, kernel_directory=self.native)
        self.domains.append(domain); self.activity(domain, name + "-activity")
        return domain, tuple(domain._nodes[value.module_name] for value in declarations)

    def raw_reference(self, owner):
        codes = b"".join(owner._read_bytes(owner._basic_codes, start, min(65536, owner._basic_codes.numel() - start))
            for start in range(0, owner._basic_codes.numel(), 65536))
        scales = b"".join(owner._read_bytes(owner._basic_scales_le, start, min(65536, owner._basic_scales_le.numel() - start))
            for start in range(0, owner._basic_scales_le.numel(), 65536))
        trits = tuple(self.P.iter_unpack_trits(owner.layout.weights, codes))
        return self.torch.tensor([value * struct.unpack_from("<e", scales, index // 128 * 2)[0]
            for index, value in enumerate(trits)], dtype=self.torch.float64).view(owner.layout.rows, owner.layout.columns)

    def test_owned_interleaved_rgb_digest_and_convolution_match_literal_bytes(self):
        import ctypes
        import hashlib
        from omni_core import basic_activity as activity
        from omni_core.acceleration import acceleration_scope
        if not activity.initialize_basic_stride_reader():
            self.skipTest("reviewed Basic stride reader runtime unavailable")
        torch = self.torch
        raw = torch.arange(1 + 32 * 32 * 3, dtype=torch.int32)
        raw[1:6] = torch.tensor([-0x80000000, 1, 0x7F800001, 0x7FC00001, 0x7F800000], dtype=torch.int32)
        bits = raw[1:].reshape(1, 32, 32, 3).permute(0, 3, 1, 2)
        scratch = bytearray(65536)
        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(scratch))
        expected_digest = hashlib.sha256(bits.contiguous().numpy().tobytes()).digest()
        self.assertEqual(activity.logical_digest(bits.view(torch.float32), scratch, address), expected_digest)
        borrow, arguments = activity._STRIDE_VIEW
        calls = []
        def observe(*args):
            calls.append(True)
            return borrow(*args)
        observe.argtypes, observe.restype, observe.errcheck = arguments, borrow.restype, borrow.errcheck
        with patch.object(activity, "_STRIDE_VIEW", (observe, arguments)):
            with acceleration_scope(False):
                self.assertEqual(activity.logical_digest(bits.view(torch.float32), scratch, address), expected_digest)
            self.assertFalse(calls)
            self.assertEqual(activity.logical_digest(bits.view(torch.float32), scratch, address), expected_digest)
            self.assertTrue(calls)
        declaration = self.D.BasicConvolutionDeclaration("media.strided_rgb", 2, False,
            3, 8, 3, stride=2, padding=1, bias=True)
        domain, (view,) = self.born("strided-rgb", declarations=(declaration,))
        owner = self.Q.require_basic_convolution(view).owner
        packed_before = owner._digests()
        random_before = domain._rng_state().clone()
        source = (torch.arange(1 + 32 * 32 * 3, dtype=torch.float32) % 37 - 18) / 16
        value = source[1:].reshape(1, 32, 32, 3).permute(0, 3, 1, 2)
        self.assertEqual(value.stride()[-1], 3)
        self.assertEqual(value.storage_offset(), 1)
        with torch.no_grad():
            with acceleration_scope(False):
                old_digest = owner._activity_digest(value)
                expected = view(value)
            self.assertEqual(owner._activity_digest(value), old_digest)
            actual = view(value)
        self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
        self.assertEqual(actual.stride(), expected.stride())
        self.assertEqual(owner._digests(), packed_before)
        self.assertTrue(torch.equal(domain._rng_state(), random_before))

    def test_ordinary_abi6_vision_forward_preserves_original_fp64_order_and_fp32_bias(self):
        from omni_core.acceleration import acceleration_scope
        torch = self.torch
        declaration = self.D.BasicConvolutionDeclaration("media.exact_spatial", 2, False,
            16, 3, 3, stride=2, padding=1, bias=True)
        domain, (view,) = self.born("exact-spatial", declarations=(declaration,))
        origin = self.Q.require_basic_convolution(view)
        weights = self.raw_reference(origin.owner).reshape(3, 16, 3, 3).tolist()
        bias = self.raw_reference(origin.bias_origin[1]).reshape(1, 3, 1, 1).float()
        packed = origin.owner._digests(), origin.bias_origin[1]._digests()
        private_rng, global_rng = domain._rng_state().clone(), torch.get_rng_state().clone()
        # Include a partial final packed group, top/left clipping, an eight-
        # pixel row, and the ordinary fallback for a final finite outlier.
        normal = ((torch.arange(16 * 12 * 16, dtype=torch.float32) % 41) - 20).reshape(1, 16, 12, 16) / 16
        normal[0, 0, 0, 0] = -0.0
        outside = normal.clone(); outside[0, -1, -1, -1] = 2.0 ** 97
        with torch.no_grad(), patch.object(self.Q, "_VISION_AUTO_QUALIFIED", False):
            for value in (normal, outside):
                original = value[0].tolist()
                expected = []
                for channel in range(3):
                    for y in range(6):
                        for x in range(8):
                            total = 0.0
                            for c in range(16):
                                for ky in range(3):
                                    iy = 2 * y - 1 + ky
                                    if not 0 <= iy < 12:
                                        continue
                                    for kx in range(3):
                                        ix = 2 * x - 1 + kx
                                        if 0 <= ix < 16:
                                            total += original[c][iy][ix] * weights[channel][c][ky][kx]
                            expected.append(total)
                # Actual ABI6 rounds to F32 before the independent native bias.
                expected = torch.tensor(expected, dtype=torch.float32).reshape(1, 3, 6, 8).add_(bias)
                before = value.view(torch.int32).clone()
                actual = view(value)
                with acceleration_scope(False):
                    literal = view(value)
                self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
                self.assertTrue(torch.equal(literal.view(torch.int32), expected.view(torch.int32)))
                self.assertTrue(torch.equal(value.view(torch.int32), before))
                del actual, literal
        self.assertNotIn(origin.owner, self.Q._VISION_KERNELS)
        self.assertEqual((origin.owner._digests(), origin.bias_origin[1]._digests()), packed)
        self.assertTrue(torch.equal(domain._rng_state(), private_rng))
        self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))

    def test_vision_sidecar_and_original_mapping_have_separate_custody(self):
        from omni_core import basic_convolution_kernel as kernel
        from omni_core.basic_activity import _bounded_vision_words
        from omni_core.basic_native_kernel import BasicNativeKernelError
        if not kernel.BASIC_CONVOLUTION_VISION_PROCESS:
            self.skipTest("the isolated ABI6 forward is Darwin arm64 only")
        vision_image = "omni_basic_radix3_convolution_vision_kernel.dylib"
        vision_manifest = "basic-convolution-vision-manifest.json"
        if not (self.native / vision_image).is_file() or not (self.native / vision_manifest).is_file():
            self.skipTest("requires the separately built exact vision component artifact")
        # Independently test signed bit magnitudes at a short last tile and
        # both sides of the tile boundary, without evaluating FP32 values.
        for offset in (0, 63, 64, 128):
            for word in (0, 0x80000000, 0x6f800000, 0x6f800001, 0xef800000,
                         0xef800001, 0x7f800000, 0xff801234):
                words = [0x3f800000] * 129
                words[offset] = word
                run = memoryview(struct.pack("<129I", *words))
                self.assertEqual(_bounded_vision_words(run), (word & 0x7fffffff) <= 0x6f800000)
        ordinary = self.directory / "literal-kernels"
        partial = self.directory / "partial-vision-kernels"
        ordinary.mkdir()
        partial.mkdir()
        from omni_core.basic_table_kernel import basic_table_library_name
        for target in (ordinary, partial):
            for name in (kernel.basic_convolution_library_name(), "basic-convolution-manifest.json",
                         basic_table_library_name(), "basic-tables-manifest.json"):
                shutil.copy2(self.native / name, target / name)
        shutil.copy2(self.native / vision_manifest, partial / vision_manifest)

        decl = self.D.BasicConvolutionDeclaration("media.joined_vision", 2, False, 3, 16, 3,
            stride=2, padding=1, bias=True)
        domain, (view,) = self.born(name="vision", declarations=(decl,))
        refused_domain, (refused,) = self.born(name="refused-vision", declarations=(decl,))
        stop_domain, (stopped,) = self.born(name="stopped-vision", declarations=(decl,))
        old_bundle = self.native
        try:
            self.native = ordinary
            literal_domain, (literal,) = self.born(name="literal", declarations=(decl,))
            self.native = partial
            bad_domain, (bad,) = self.born(name="partial", declarations=(decl,))
        finally:
            self.native = old_bundle
        live = self.Q.require_basic_convolution(view)
        stock = self.Q.require_basic_convolution(literal)
        broken = self.Q.require_basic_convolution(bad)
        refused_owner = self.Q.require_basic_convolution(refused).owner
        stop_owner = self.Q.require_basic_convolution(stopped).owner
        torch = self.torch
        rng = torch.get_rng_state().clone()
        weights = self.raw_reference(live.owner)
        bias = self.raw_reference(live.bias_origin[1])
        big = (((torch.arange(3 * 24 * 24) % 37) - 18).float() / 16).reshape(1, 3, 24, 24)
        tiny = big[:, :, :7, :8].contiguous()
        outside = big.clone()
        outside.reshape(-1)[-1] = torch.nextafter(torch.tensor(2.0 ** 96), torch.tensor(float("inf")))
        odd_storage = torch.empty((1, 3, 24, 48), dtype=torch.float32)
        odd = odd_storage[..., ::2]
        odd.copy_(-outside)
        nonfinite = big.clone()
        nonfinite.view(torch.int32).reshape(-1)[-1] = 0x7f801234  # Signaling NaN; no float conversion.
        def raw(value):
            return value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        before_inputs = tuple(map(raw, (big, tiny, outside, odd, nonfinite)))
        # Normal code is not allowed to load a not-yet-qualified candidate.
        # The private component test separately exercises both policy states.
        with torch.no_grad(), patch.object(self.Q, "_VISION_AUTO_QUALIFIED", False):
            self.assertEqual(raw(bad(big)), raw(literal(big)))
            self.assertNotIn(broken.owner, self.Q._VISION_KERNELS)
        self.stack.enter_context(patch.object(self.Q, "_VISION_AUTO_QUALIFIED", True))
        with torch.no_grad():
            # A half pair is ignored only when the exact geometry cannot
            # select it; an eligible forward must not silently map stock.
            torch.testing.assert_close(bad(tiny), literal(tiny), rtol=0, atol=0)
            self.assertIsNone(self.Q._VISION_KERNELS.get(broken.owner))
            # Both magnitude signs, a noncontiguous input, and a NaN must
            # reach the ordinary owner without reading this half pair.
            for sample in (outside, odd):
                self.assertEqual(raw(bad(sample)), raw(literal(sample)))
            rejected = []
            for candidate in (bad, literal):
                with self.assertRaises(BasicNativeKernelError) as error:
                    candidate(nonfinite)
                rejected.append(str(error.exception))
            self.assertEqual(rejected[0], rejected[1])
            profile = sys.getprofile()
            sys.setprofile(lambda *_args: None)
            try:
                self.assertEqual(raw(bad(big)), raw(literal(big)))
            finally:
                sys.setprofile(profile)
            reserve_workspace = self.policy.reserve_ram
            def activate_profile_after_proof(amount, operation):
                grant = reserve_workspace(amount, operation)
                if operation == "Basic convolution original activity and bounded direct native workspace":
                    sys.setprofile(lambda *_args: None)
                return grant
            try:
                with patch.object(self.policy, "reserve_ram", side_effect=activate_profile_after_proof):
                    self.assertEqual(raw(bad(big)), raw(literal(big)))
            finally:
                sys.setprofile(profile)
            self.assertNotIn(broken.owner, self.Q._VISION_KERNELS)
            with self.assertRaises(RuntimeError):
                bad(big)
            a, b = view(big), literal(big)
            self.assertEqual((raw(a), a.stride(), a._version), (raw(b), b.stride(), b._version))
            fast = self.Q._VISION_KERNELS[live.owner]
            self.assertEqual(fast.artifact[0][0].name, vision_image)
            self.assertIsNone(self.Q._KERNELS.get(live.owner))
            self.assertIsNone(self.Q._VISION_KERNELS.get(stock.owner))
            self.assertEqual(self.Q._KERNELS[stock.owner].artifact[0][0].name, kernel.basic_convolution_library_name())

            for sample in (tiny, outside, big):
                actual, expected = view(sample), literal(sample)
                self.assertEqual((raw(actual), actual.stride(), actual._version),
                                 (raw(expected), expected.stride(), expected._version))
            self.assertIs(self.Q._VISION_KERNELS.get(live.owner), fast)
            self.assertEqual(self.Q._KERNELS[live.owner].artifact[0][0].name, kernel.basic_convolution_library_name())
            self.assertEqual(self.Q._KERNELS[live.bias_origin[1]].artifact[0][0].name, basic_table_library_name())

            reserve, sample_status = self.policy.reserve_ram, self.policy.status
            def refuse_only_optional(amount, operation):
                if operation == "Basic convolution optional verified vision ABI6 code mapping":
                    # Inject pressure, but use the actual policy's canonical
                    # no-grant exception and the real owner/SQLite closure.
                    with patch.object(self.policy, "status", side_effect=lambda **kw: {
                            **sample_status(**kw), "memoryPressure": True}):
                        return reserve(amount, operation)
                return reserve(amount, operation)
            with patch.object(self.policy, "reserve_ram", side_effect=refuse_only_optional):
                self.assertEqual(raw(refused(big)), raw(b))
            retry = self.Q._VISION_KERNELS[refused_owner]
            self.assertIsNone(retry.lease)
            self.assertIsNone(retry.library)
            self.assertNotIn(retry, self.T._RAM_PENDING)
            self.assertIn(refused_owner, self.Q._KERNELS)
            self.assertEqual(raw(refused(big)), raw(b))
            self.assertIs(self.Q._VISION_KERNELS[refused_owner], retry)
            self.assertIsNotNone(retry.library)

            marker = InterruptedError("Stop after separate code admission")
            with patch.object(self.Q, "load_basic_convolution_vision_kernel", side_effect=marker):
                with self.assertRaises(InterruptedError) as raised:
                    stopped(big)
            self.assertIs(raised.exception, marker)
            self.assertNotIn(stop_owner, self.Q._KERNELS)
            self.assertIsNotNone(self.Q._VISION_KERNELS[stop_owner].lease)
        self.assertEqual(tuple(map(raw, (big, tiny, outside, odd, nonfinite))), before_inputs)
        self.assertTrue(torch.equal(weights, self.raw_reference(live.owner)))
        self.assertTrue(torch.equal(bias, self.raw_reference(live.bias_origin[1])))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        del a, b, actual, expected
        gc.collect()
        for owned in (domain, literal_domain, bad_domain, refused_domain, stop_domain):
            owned.close()
        self.assertIsNone(self.Q._KERNELS.get(live.owner))
        self.assertIsNone(self.Q._VISION_KERNELS.get(live.owner))

    def input(self, view, *, requires_grad=False):
        dimensions = view.dimensions
        shape = (2, 6, *((3,) * (dimensions - 1)), 8)
        values = self.torch.arange(math.prod(shape), dtype=self.torch.float32).view(shape)[..., ::2] / 16 - .5
        # Division materializes, so slice once more from a fresh interleaved
        # source to keep a genuine positive-stride, noncontiguous logical x.
        interleaved = self.torch.empty((*values.shape[:-1], values.shape[-1] * 2), dtype=self.torch.float32)
        interleaved[..., ::2].copy_(values)
        interleaved[..., 1::2].fill_(19.)
        return interleaved[..., ::2].requires_grad_(requires_grad)

    def reference(self, view, inputs, *, requires_grad=False):
        origin = self.Q.require_basic_convolution(view)
        d = origin.declaration
        matrix = self.raw_reference(origin.owner)
        if d.transposed:
            axes = tuple(range(2, 2 + d.dimensions))
            weight = matrix.reshape(d.groups, d.out_channels // d.groups, *d.kernel_size, d.in_channels // d.groups)
            weight = weight.permute(0, d.dimensions + 2, 1, *axes).reshape(d.in_channels, d.out_channels // d.groups, *d.kernel_size)
        else:
            weight = matrix.reshape(d.out_channels, d.in_channels // d.groups, *d.kernel_size)
        weight = weight.detach().requires_grad_(requires_grad)
        bias = None if origin.bias_origin is None else self.raw_reference(origin.bias_origin[1]).flatten().detach().requires_grad_(requires_grad)
        original = inputs.detach().double().requires_grad_(requires_grad)
        name = "conv_transpose" if d.transposed else "conv"
        function = getattr(self.torch.nn.functional, name + str(d.dimensions) + "d")
        output = (function(original, weight, bias, d.stride, d.padding, d.output_padding, d.groups, d.dilation) if d.transposed
            else function(original, weight, bias, d.stride, d.padding, d.dilation, d.groups))
        return output, original, weight, bias

    def canonical_weight_gradient(self, view, gradient):
        d = self.Q.require_basic_convolution(view).declaration
        if not d.transposed:
            return gradient.reshape(-1).float()
        incoming, outgoing = d.in_channels // d.groups, d.out_channels // d.groups
        axes = tuple(range(3, 3 + d.dimensions))
        return gradient.reshape(d.groups, incoming, outgoing, *d.kernel_size).permute(0, 2, *axes, 1).reshape(-1).float()

    def train(self, domain, views, *, inspect=True, repeats=1):
        owner_states = {name: owner._canonical_state for name, owner in domain.owners}
        before_rng, expected = domain._rng_state(), {}
        with self.S.basic_packed_online_step((domain.root,), learning_rate=.03125) as step:
            for view in views:
                inputs = self.input(view, requires_grad=True)
                reference, ref_input, ref_weight, ref_bias = self.reference(view, inputs, requires_grad=True)
                dy = self.torch.arange(reference.numel(), dtype=self.torch.float32).view(reference.shape) % 7 / 16 - .125
                for _repeat in range(repeats):
                    actual = view(inputs)
                    self.assertTrue(self.torch.equal(actual, reference.detach().float()))
                    loss = (actual * dy).sum(); loss.backward()
                    actual = loss = None
                (reference * dy.double() * repeats).sum().backward()
                self.assertTrue(self.torch.equal(inputs.grad, ref_input.grad.float()))
                origin = self.Q.require_basic_convolution(view)
                expected[origin.owner.owner_id] = self.canonical_weight_gradient(view, ref_weight.grad)
                if origin.bias_origin is not None:
                    expected[origin.bias_origin[1].owner_id] = ref_bias.grad.float().flatten()
                inputs = reference = ref_input = ref_weight = ref_bias = dy = None
            if inspect:
                self.assertIs(step.snapshot.domain, domain)
                self.assertIsNone(step.snapshot.outer_owner)
                self.assertTrue(all(type(binding) is self.L.BasicConvolutionBackwardBinding for binding in step._bindings))
                self.assertTrue(self.torch.equal(domain._rng_state(), before_rng))
                for name, owner in domain._owners.items(): self.assertIs(owner._canonical_state, owner_states[name])
                found = {name: self.torch.zeros_like(value) for name, value in expected.items()}
                for owner, stream, group, gradient in step.controller.basic_groups.gradients():
                    self.assertEqual(stream, "weights")
                    span = self.L.group_bit_span(owner.layout.weights, group)
                    found[owner.owner_id][span.logical_start:span.logical_start + span.trits] = gradient
                for name in expected: self.assertTrue(self.torch.equal(found[name], expected[name]), name)
        self.assertIsNone(domain._batch_snapshot)

    def test_six_real_constructor_routes_read_bias_cardinality_no_master_and_exact_reference(self):
        from torch.utils._python_dispatch import _get_current_dispatch_mode_stack, is_in_torch_dispatch_mode
        before = self.torch.get_rng_state().clone()
        domain, views = self.born(declarations=self.declarations(all_bias=False))
        self.assertIs(self.F.require_basic_component(domain), domain)
        self.assertEqual(tuple(type(view) for view in views), self.Q.BASIC_CONVOLUTION_TYPES)
        self.assertEqual(list(domain.root.parameters()), [])
        self.assertTrue(all(value.dtype == self.torch.uint8 for value in domain.root.buffers()))
        for view in views:
            origin = self.Q.require_basic_convolution(view)
            self.assertFalse(hasattr(origin.owner, "_connection_state"))
            if origin.bias_origin is not None:
                self.assertEqual((origin.bias_origin[1].layout.rows, origin.bias_origin[1].layout.columns), (1, 6))
            inputs = self.input(view)
            expected, _x, _w, _b = self.reference(view, inputs)
            dispatch = tuple(_get_current_dispatch_mode_stack()), is_in_torch_dispatch_mode()
            with self.torch.no_grad():
                actual = view(inputs)
                empty = view(inputs[:0])
            self.assertEqual((tuple(_get_current_dispatch_mode_stack()), is_in_torch_dispatch_mode()), dispatch)
            self.assertTrue(self.torch.equal(actual, expected.float()))
            self.assertEqual(tuple(empty.shape), (0, *actual.shape[1:]))
            with self.torch.no_grad(), self.assertRaises(ValueError): view(inputs, output_size=[1])
            actual = empty = expected = inputs = _x = _w = _b = None
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()
        self.assertTrue(self.torch.equal(before, self.torch.get_rng_state()))

    def test_six_original_input_adjoints_raw_grouped_derivatives_and_repeat_sums_before_step_publication(self):
        before = self.torch.get_rng_state().clone()
        domain, views = self.born()
        reserve, callbacks = self.policy.reserve_ram, []
        def callback(amount, purpose="native RAM allocation", *args, **kwargs):
            active = next((owner._active_source for owner in domain._owners.values()
                if type(owner._active_source) is self.Q.BasicConvolutionReadSource), None)
            if active is not None and purpose.startswith("Basic convolution"):
                step = active.step
                self.assertIsNotNone(step)
                callbacks.append(purpose)
                rng = step.require_trial_generator().get_state()
                with self.assertRaisesRegex(RuntimeError, "planning scope"):
                    self.TR.learning_rand((1,), device="cpu", dtype=self.torch.float32)
                with self.assertRaises(RuntimeError): step.require_compute_entry(active.owner)
                with self.assertRaises(RuntimeError): active.close()
                with self.assertRaises(RuntimeError): step.close()
                self.assertTrue(self.torch.equal(rng, step.require_trial_generator().get_state()))
            return reserve(amount, purpose, *args, **kwargs)
        with patch.object(self.policy, "reserve_ram", side_effect=callback):
            self.train(domain, views, repeats=2)
        self.assertTrue(callbacks)
        self.assertEqual(domain._learning_head[0], 1)
        self.assertTrue(self.torch.equal(before, self.torch.get_rng_state()))

    def test_actual_v5_mss_fresh_deferred_roles_bytes_rng_and_continuation_no_v4_relabel(self):
        domain, views = self.born()
        self.train(domain, views)
        store = self.O.MutableStateStore(self.directory / "state", domain.source_id, self.policy)
        replay = self.O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        with domain.checkpoint_source() as source:
            pointer = source.stage(store, replay); source.publish(store, pointer)
        record = store._generation(pointer)["metadata"]["basicComponent"]
        self.assertEqual(record["version"], 5)
        restored = self.C.restore_basic_component(store, pointer, self.pager("restored"), replay,
            self.directory / "restored-engine", kernel_directory=self.native)
        self.domains.append(restored); self.activity(restored, "restored-activity")
        fresh = tuple(restored._nodes[self.Q.require_basic_convolution(view).declaration.module_name] for view in views)
        for old_view, new_view in zip(views, fresh):
            self.assertIsNot(old_view, new_view)
            left, right = self.Q.require_basic_convolution(old_view), self.Q.require_basic_convolution(new_view)
            self.assertEqual(left.declaration, right.declaration)
            self.assertIsNot(left.owner, right.owner)
            self.assertEqual(left.owner._digests(), right.owner._digests())
            self.assertEqual(left.bias_origin[1]._digests(), right.bias_origin[1]._digests())
        self.assertTrue(self.torch.equal(domain._rng_state(), restored._rng_state()))
        self.train(domain, views); self.train(restored, fresh)
        self.assertEqual({name: owner._digests() for name, owner in domain.owners}, {name: owner._digests() for name, owner in restored.owners})
        self.assertTrue(self.torch.equal(domain._rng_state(), restored._rng_state()))
        for changed in (dict(record, version=4), dict(record, coverage=["whole-brain"]), dict(record, factory="untrusted")):
            with self.assertRaises((TypeError, ValueError)): self.C._parse_record(changed)
        for field, value in (("entries", True), ("entries", 1.0), ("dimensions", 6.0), ("initialLevel", False)):
            changed = json.loads(json.dumps(record))
            changed["views"][0][field] = value
            with self.assertRaises((TypeError, ValueError)):
                self.C._parse_record(changed)

    def test_actual_two_owner_pins_callback_fences_quotas_and_no_out_of_birth_view_issuer(self):
        # Observe the REAL first owner-admission callback, after bind() has
        # appended the actual partial owner but BEFORE its initializer returned.
        # Neither a proxy Source nor hand-assembled model participant is used.
        reserve = self.policy.reserve_ram
        early, duplicates = [], []
        actual_create = self.Q.create_basic_convolution_view
        def birth_callback(amount, purpose="native RAM allocation", *args, **kwargs):
            if purpose == "Basic packed owner/read custody":
                pending = [(domain, frame) for domain, frame in tuple(self.F._CONV_PENDING.items())
                    if domain.policy is self.policy and frame[0].module_name == "birth_control"]
                if pending:
                    domain, frame = pending[0]
                    source, owner = frame[1], frame[1].owner
                    self.assertIsNotNone(owner)
                    self.assertFalse(source.complete)
                    self.assertIsNone(self.F._CONV_RETURNS.get(source))
                    early.append(True)
                    with self.assertRaises((TypeError, RuntimeError)):
                        actual_create(domain, frame[0], owner, None)
            return reserve(amount, purpose, *args, **kwargs)
        def observed_create(domain, declaration, owner, bias):
            view = actual_create(domain, declaration, owner, bias)
            if declaration.module_name == "birth_control":
                self.assertIs(self.F._CONV_RETURNS.get(self.F._CONV_PENDING[domain][1]), owner)
                with self.assertRaises((TypeError, RuntimeError)):
                    actual_create(domain, declaration, owner, bias)
                duplicates.append(True)
            return view
        declaration = self.D.BasicConvolutionDeclaration("birth_control", 1, False, 2, 2, 3,
            bias=False, shared_scale=.125)
        with patch.object(self.policy, "reserve_ram", side_effect=birth_callback), \
                patch.object(self.Q, "create_basic_convolution_view", side_effect=observed_create):
            issued, _views = self.born("birth-control", declarations=(declaration,))
        self.assertEqual(early, [True]); self.assertEqual(duplicates, [True])
        self.assertIs(self.F.require_basic_component(issued), issued)
        domain, (view,) = self.born(declarations=(self.declarations()[4],))
        origin, reserve, seen = self.Q.require_basic_convolution(view), self.policy.reserve_ram, []
        inputs = self.input(view)
        before = {name: owner._digests() for name, owner in domain.owners}, domain._rng_state()
        def callback(amount, purpose="native RAM allocation", *args, **kwargs):
            if purpose == "Basic convolution original activity and bounded direct native workspace":
                seen.append(purpose)
                for owner in (origin.owner, origin.bias_origin[1]):
                    self.assertGreaterEqual(domain.pager._owners[owner].pins, 1)
                    with self.assertRaisesRegex(RuntimeError, "read-only"): owner._basic_codes.data.add_(1)
                with self.assertRaises(RuntimeError): view(inputs)
                with self.assertRaises(RuntimeError): domain.close()
                self.assertEqual(domain._phase, "ready")
            return reserve(amount, purpose, *args, **kwargs)
        with patch.object(self.policy, "reserve_ram", side_effect=callback), self.torch.no_grad():
            output = view(inputs)
        self.assertEqual(len(seen), 1)
        output = None; gc.collect(); origin.owner.retry_cleanup()
        self.ledger.set_ram_ceiling(0)
        try:
            with self.torch.no_grad(), self.assertRaises(self.O.NeuralStateResourcePause): view(inputs)
        finally: self.ledger.set_ram_ceiling(None)
        self.assertTrue(all(owner._active_source is None for _name, owner in domain.owners))
        self.assertEqual(before[0], {name: owner._digests() for name, owner in domain.owners})
        self.assertTrue(self.torch.equal(before[1], domain._rng_state()))
        with self.assertRaises((TypeError, RuntimeError)):
            self.Q.create_basic_convolution_view(domain, origin.declaration, origin.owner, origin.bias)

    def test_actual_output_return_ack_and_storage_alias_keep_original_custody_until_cleanup(self):
        domain, (view,) = self.born(declarations=(self.declarations()[3],))
        owner, caught = self.Q.require_basic_convolution(view).owner, []
        reserve, swaps, invoked = self.policy.reserve_ram, [], []
        def substitute_target(amount, purpose="native RAM allocation", *args, **kwargs):
            lease = reserve(amount, purpose, *args, **kwargs)
            if purpose == "Basic convolution output native storage custody" and not swaps:
                library = self.Q._KERNELS[owner].library  # The REAL admitted mapping, never a fake grant.
                original = library.omni_basic_radix3_convolution_forward_f32
                swaps.append((library, original))
                def forbidden(*_arguments):
                    invoked.append(True)
                    return 0
                library.omni_basic_radix3_convolution_forward_f32 = forbidden
            return lease
        try:
            with patch.object(self.policy, "reserve_ram", side_effect=substitute_target), self.torch.no_grad(), \
                    self.assertRaisesRegex(RuntimeError, "native"):
                view(self.input(view))
        finally:
            for library, original in swaps:
                library.omni_basic_radix3_convolution_forward_f32 = original
        self.assertEqual(len(swaps), 1); self.assertEqual(invoked, [])
        self.assertTrue(all(actual._active_source is None for _name, actual in domain.owners))
        owner.retry_cleanup()

        # Real Python publication-prefix failures, not claimed atomic tuple
        # stores. Each unreturned Source retains its original fate and retries
        # without rebasing bytes or clearing another owner's claim.
        prepare = self.Q.BasicConvolutionReadSource.prepare.__func__
        retirement = self.Q.BasicConvolutionReadSource._retire_mirrors
        close = self.Q.BasicConvolutionReadSource.close
        boundaries = (("claim", prepare, 'owner._phase = "read-preparation"'),
            ("retire-phase", retirement, 'owner._active_source = claim.source'),
            ("retire-operands", close, '_RETIRED_SOURCES.add(self)'))
        for label, function, marker in boundaries:
            lines, start = inspect.getsourcelines(function)
            target_lines = {start + index for index, text in enumerate(lines) if marker in text}
            self.assertEqual(len(target_lines), 1)
            fired, actual_sources = [], []
            def interrupt(frame, event, value):
                if event == "line" and frame.f_code is function.__code__ and frame.f_lineno in target_lines and not fired:
                    actual = frame.f_locals["source" if label == "claim" else "self"]
                    self.assertIs(type(actual), self.Q.BasicConvolutionReadSource)
                    self.assertIn(actual, self.Q._SOURCE_CUSTODY)
                    self.assertIsNotNone(self.Q._CLAIMS.get(actual))
                    if label == "claim":
                        self.assertIs(owner._active_source, actual)
                        self.assertEqual(owner._phase, "idle")
                    elif label == "retire-phase":
                        self.assertIs(owner._active_source, actual)
                        self.assertEqual(owner._phase, "idle")
                    else:
                        self.assertIsNone(actual.inputs)
                        self.assertTrue(all(participant._active_source is not actual
                            for _name, participant in domain._owners.items()))
                    actual_sources.append(actual); fired.append(True)
                    raise RuntimeError("controlled actual convolution " + label + " publication prefix")
                return interrupt
            previous_trace = sys.gettrace(); sys.settrace(interrupt)
            try:
                with self.torch.no_grad(), self.assertRaises(RuntimeError) as failure:
                    view(self.input(view))
            finally: sys.settrace(previous_trace)
            self.assertEqual(fired, [True])
            actual = actual_sources[0]
            self.assertIs(failure.exception.retirement_owner, actual)
            actual.retry_cleanup()
            self.assertTrue(actual._closed)
            self.assertNotIn(actual, self.Q._SOURCE_CUSTODY)
            self.assertTrue(all(participant._active_source is None and participant._phase == "idle"
                for _name, participant in domain.owners))
            actual_sources.clear(); failure = None; gc.collect(); owner.retry_cleanup()

        canonical_reserve = self.O.ResourcePolicy.reserve_ram
        lines, start = inspect.getsourcelines(canonical_reserve)
        return_lines = {start + index for index, line in enumerate(lines) if line.strip() == "return result"}
        self.assertEqual(len(return_lines), 1)
        purpose = "Basic convolution output native storage custody"
        marker = RuntimeError("actual canonical convolution output RETURN ACK lost")

        def trace(frame, event, _value):
            # CPython can omit the traced frame from a return-event exception.
            # Interrupt after the canonical lease is bound, before its caller
            # receives it, with the actual recovery evidence still available.
            if (event == "line" and frame.f_code is canonical_reserve.__code__ and frame.f_lineno in return_lines
                    and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("operation") == purpose and not caught):
                wrapper, raw = frame.f_locals["result"], frame.f_locals["lease"]
                self.assertIs(type(wrapper), self.O._PolicyResourceLease)
                self.assertIs(type(raw), self.R.SharedAllocationLease)
                self.assertIs(wrapper._lease, raw)
                self.assertIs(raw.ledger, self.ledger)
                self.assertEqual(raw.kind, "ram")
                caught.append((raw, frame.f_locals["estimated_bytes"]))
                raise marker
            return trace
        previous_trace = sys.gettrace(); sys.settrace(trace)
        try:
            with self.torch.no_grad(), self.assertRaises(RuntimeError) as failure:
                view(self.input(view))
        finally: sys.settrace(previous_trace)
        self.assertIs(failure.exception, marker)
        self.assertEqual(len(caught), 1)
        raw, amount = caught[0]
        pending = [value for value in owner._outputs if self.Q.convolution_output_pending(value)]
        self.assertEqual(len(pending), 1)
        self.assertIs(self.T._RAM_PENDING[pending[0]].raw, raw)
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT owner, kind, bytes, state FROM leases WHERE token=?", (raw.token,)).fetchone(),
                (self.policy.shared_resource_owner_id, "ram", amount, "pending"))
        self.assertTrue(all(actual._active_source is None for _name, actual in domain.owners))
        owner.retry_cleanup()
        self.assertFalse(any(self.Q.convolution_output_pending(value) for value in owner._outputs))
        with self.ledger._transaction() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (raw.token,)).fetchone())
        with self.torch.no_grad(): output = view(self.input(view)); alias = output[..., :1]
        output = None; gc.collect(); owner.retry_cleanup()
        self.assertTrue(any(value.lease is not None for value in owner._outputs))
        alias = None; gc.collect(); owner.retry_cleanup()
        self.assertFalse(any(value.lease is not None for value in owner._outputs))

    def test_genuine_private_namespace_convolution_restores_original_owner_bytes_rng_and_roles(self):
        domain, (view,) = self.born(declarations=(self.declarations()[5],))
        before = {name: (owner._canonical_state, owner._digests()) for name, owner in domain.owners}
        rng = domain._rng_state()
        namespace = self.N.BasicTrainingNamespace.prepare(domain, self.directory / "private", cancelled=lambda: False)
        self.namespaces.append(namespace)
        self.train(namespace.private_domain, (view,))
        namespace.close()
        for name, owner in domain.owners:
            self.assertIs(owner._canonical_state, before[name][0]); self.assertEqual(owner._digests(), before[name][1])
        self.assertTrue(self.torch.equal(domain._rng_state(), rng))
        self.assertIs(self.F.require_basic_component(domain), domain)
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()


if __name__ == "__main__":
    unittest.main()
