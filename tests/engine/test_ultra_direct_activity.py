"""Old-gather Metal bit oracle for actual owned direct activity projection."""
from contextlib import closing
import ast
import importlib
import inspect
import sys
import textwrap
import types
import unittest
from unittest.mock import patch

import torch

import test_ultra_device_projection as FIXTURE


C, D = FIXTURE.C, FIXTURE.D
DIRECT = importlib.import_module(FIXTURE.PACKAGE + ".ultra_direct_activity")
ACTIVITY = importlib.import_module(FIXTURE.PACKAGE + ".ultra_device_activity")
GROUPED = importlib.import_module(FIXTURE.PACKAGE + ".ultra_float_projection_kernel")


def original_gather_project():
    """Read-only source equivalent: keep the real incumbent/grouped selection."""
    class LiteralGather(ast.NodeTransformer):
        def visit_Assign(self, node):
            if any(isinstance(target, ast.Name) and target.id in {"known_library", "direct_project", "direct_repeat"}
                    for target in node.targets): return None
            return self.generic_visit(node)
        def visit_ImportFrom(self, node):
            return None if node.module == "ultra_direct_activity" else node
        def visit_With(self, node):
            node = self.generic_visit(node)
            if any(isinstance(item.optional_vars, ast.Name) and item.optional_vars.id == "direct" for item in node.items):
                return node.body
            return node
        def visit_IfExp(self, node):
            node = self.generic_visit(node)
            if (isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                    and node.test.left.id == "direct"):
                return node.body
            return node
        def visit_If(self, node):
            node = self.generic_visit(node)
            if (isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name)
                    and node.test.left.id == "direct"):
                return node.orelse
            return node
    source = inspect.getsource(D.project)
    tree = ast.fix_missing_locations(LiteralGather().visit(ast.parse(textwrap.dedent(source))))
    namespace = dict(D.__dict__)
    exec(compile(tree, "<literal-original-ultra-gather>", "exec"), namespace)
    result = types.FunctionType(namespace["project"].__code__, D.__dict__, "original_gather_project")
    result.__kwdefaults__ = namespace["project"].__kwdefaults__
    return result


_ORIGINAL_GATHER_PROJECT = original_gather_project()


class UnknownMathCases(unittest.TestCase):
    @unittest.skipUnless(hasattr(sys, "monitoring"), "requires official PEP669 API")
    def test_freed_local_shared_registry_and_compile_helper_decline_before_extra_calls(self):
        monitor = sys.monitoring
        tool = next((number for number in range(6) if monitor.get_tool(number) is None), None)
        if tool is None: self.skipTest("all monitoring IDs owned")
        compile_module = importlib.import_module(FIXTURE.PACKAGE + ".metal_compile_mode")
        functions = (DIRECT._prefix._helper_definition_value_matches, compile_module._fast_flag, compile_module._state)
        class Unknown:
            def __getattribute__(self, _name): raise AssertionError("declined metadata inspected unknown value")
        for function in functions:
            calls = []
            monitor.use_tool_id(tool, "direct-preflight-local")
            try:
                monitor.register_callback(tool, monitor.events.LINE, lambda *_arguments: calls.append(1))
                monitor.set_local_events(tool, function.__code__, monitor.events.LINE)
                monitor.free_tool_id(tool)
                self.assertFalse(DIRECT._observers_clear())
                with DIRECT.direct_activity(Unknown(), Unknown(), 0, 1, 0, 1, storage=Unknown(),
                        methods=Unknown(), original=Unknown(), enabled=True) as direct:
                    self.assertIsNone(direct)
                self.assertEqual(calls, [])
            finally:
                if monitor.get_tool(tool) is None: monitor.use_tool_id(tool, "direct-preflight-cleanup")
                monitor.set_local_events(tool, function.__code__, 0)
                monitor.register_callback(tool, monitor.events.LINE, None)
                monitor.free_tool_id(tool)
        self.assertTrue(DIRECT._observers_clear())
    def test_opaque_metadata_type_is_refused_without_metaclass_equality(self):
        called = []
        class OpaqueType(type):
            def __eq__(self, other): called.append(other); raise AssertionError("opaque equality executed")
        class Opaque(metaclass=OpaqueType): pass
        self.assertFalse(DIRECT._plain_metadata(Opaque()))
        self.assertEqual(called, [])
        self.assertFalse(DIRECT._plain_metadata([None] * 8193))
        self.assertFalse(DIRECT._plain_metadata({str(index): None for index in range(8193)}))
    def test_unknown_math_returns_before_inspecting_tensor_allocator_or_methods(self):
        class Unknown:
            def __getattribute__(self, _name): raise AssertionError("unknown provenance inspected a value")
        with patch.object(DIRECT, "witnessed_safe_metal_compile", return_value=False):
            with DIRECT.direct_activity(Unknown(), Unknown(), 0, 1, 0, 1,
                    storage=Unknown(), methods=Unknown(), original=Unknown(), enabled=True) as direct:
                self.assertIsNone(direct)

    def test_original_helper_definition_rejects_method_alias_and_property_changes_without_calling_them(self):
        policy = FIXTURE.O.ResourcePolicy
        self.assertIsNotNone(DIRECT._definitions(FIXTURE.O))
        called = []
        def changed(*_args, **_kwargs):
            called.append(1)
            raise AssertionError("changed helper executed")
        with patch.object(policy, "readings", changed):
            self.assertIsNone(DIRECT._definitions(FIXTURE.O))
        with patch.object(FIXTURE.O, "default_managed_process_sampler", changed):
            self.assertIsNone(DIRECT._definitions(FIXTURE.O))
        descriptor = policy.__dict__["shared_ledger"]
        original = descriptor.fget.__code__
        try:
            descriptor.fget.__code__ = (lambda self: None).__code__
            self.assertIsNone(DIRECT._definitions(FIXTURE.O))
        finally: descriptor.fget.__code__ = original
        self.assertEqual(called, [])

    def test_shared_ledger_direct_file_import_stays_no_torch(self):
        import subprocess
        source = str(FIXTURE.ROOT / "engine/omni_core/shared_resource_ledger.py")
        script = ("import importlib.util,sys;spec=importlib.util.spec_from_file_location('native_standalone_ledger',"
            + repr(source) + ");m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;"
            "spec.loader.exec_module(m);assert 'torch' not in sys.modules;print('no-Torch')")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20, check=True)
        self.assertEqual(result.stdout.strip(), "no-Torch")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS hardware required")
class DirectActivityCases(unittest.TestCase):
    setUp = FIXTURE.Cases.setUp
    cleanup = FIXTURE.Cases.cleanup
    owner = FIXTURE.Cases.owner
    device = FIXTURE.Cases.device

    def fixture(self, rows, columns):
        return C.UltraConnectionMatrix.from_values(rows, columns,
            (index % 3 - 1 for index in range(rows * columns)),
            ((index * 17 + 5) % 26 + 1 for index in range(rows * columns)),
            (index % 16 for index in range(rows * columns)))

    def project(self, owner, incoming, *, ordinary=False, transpose=False, bias=False, owned=True):
        self.policy.execution_device = torch.device("cpu")
        with closing(owner.capture_projection()) as snapshot:
            def call(): return owner.project(incoming, snapshot, transpose=transpose, use_bias=bias)
            def run():
                if owned:
                    with ACTIVITY.UltraDeviceActivity(self.allocator): return call()
                return call()
            if ordinary:
                with patch.object(D, "project", _ORIGINAL_GATHER_PROJECT): return run()
            return run()

    def assert_bits(self, actual, expected):
        self.assertTrue(torch.equal(actual.cpu().view(torch.uint8), expected.cpu().view(torch.uint8)),
            "direct source projection changed old-gather Metal storage bits")

    def test_profile_and_freed_local_reader_callbacks_are_retained_with_original_values_and_rng(self):
        owner = self.owner(self.fixture(2, 17), scale=.125)
        root_rng = torch.get_rng_state().clone()
        target = D._gather.__code__
        def run(ordinary, local=False):
            incoming = self.device([[.125] * 17])
            calls = []
            def profile(frame, event, _argument):
                if event == "call" and frame.f_code is target:
                    calls.append(1)
                    frame.f_locals["tensor"].add_(.125)
            if not local:
                previous = sys.getprofile()
                try:
                    sys.setprofile(profile)
                    value = self.project(owner, incoming, ordinary=ordinary)
                finally: sys.setprofile(previous)
            else:
                monitor = sys.monitoring
                tool = next((number for number in range(6) if monitor.get_tool(number) is None), None)
                if tool is None: self.skipTest("all monitoring IDs owned")
                monitor.use_tool_id(tool, "direct-original-reader")
                try:
                    monitor.register_callback(tool, monitor.events.PY_START, lambda *_args: calls.append(1))
                    monitor.set_local_events(tool, target, monitor.events.PY_START)
                    monitor.free_tool_id(tool)
                    value = self.project(owner, incoming, ordinary=ordinary)
                finally:
                    if monitor.get_tool(tool) is None: monitor.use_tool_id(tool, "direct-reader-cleanup")
                    monitor.set_local_events(tool, target, 0)
                    monitor.register_callback(tool, monitor.events.PY_START, None)
                    monitor.free_tool_id(tool)
            return value, calls, incoming._version
        # Compile normally, before installing any original-reader observer.
        self.project(owner, self.device([[.125] * 17]), ordinary=True)
        for local in (False, True) if hasattr(sys, "monitoring") else (False,):
            actual, calls, version = run(False, local)
            expected, ordinary_calls, ordinary_version = run(True, local)
            self.assert_bits(actual, expected)
            self.assertEqual(calls, ordinary_calls)
            self.assertEqual(len(calls), 1)
            self.assertEqual(version, ordinary_version)
        self.assertTrue(torch.equal(root_rng, torch.get_rng_state()))

    def test_native_chain_rejects_injected_callbacks_and_a_replaced_default_sampler_without_invoking_them(self):
        owner = self.owner(self.fixture(2, 17))
        self.project(owner, self.device([[.125] * 17]), ordinary=True)
        managed = importlib.import_module(FIXTURE.PACKAGE + ".managed_process_memory")
        sampler = managed._default_sampler
        calls = []
        def unknown(*_args):
            calls.append(1)
            raise AssertionError("callback executed during metadata proof")
        with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(self.allocator) as activity:
            self.assertIsNotNone(DIRECT._native_resources(self.allocator, activity, current_owner=owner, snapshot=snapshot))
            for target, name in ((self.policy, "reading_provider"), (self.policy.device_resources, "topology_provider"),
                    (self.ledger, "process_alive"), (self.ledger, "now_ns"), (sampler, "provider"),
                    (sampler, "now"), (sampler, "owner_inventory_provider")):
                with patch.object(target, name, unknown):
                    self.assertIsNone(DIRECT._native_resources(self.allocator, activity, current_owner=owner, snapshot=snapshot), name)
            replacement = managed.ManagedProcessMemorySampler()
            with patch.object(managed, "_default_sampler", replacement):
                self.assertIsNone(DIRECT._native_resources(self.allocator, activity, current_owner=owner, snapshot=snapshot))
        self.assertEqual(calls, [])

    def test_changed_live_device_observer_is_not_invoked_by_native_proof(self):
        owner = self.owner(self.fixture(2, 17))
        self.project(owner, self.device([[.125] * 17]), ordinary=True)
        calls = []
        def unknown(): calls.append(1); raise AssertionError("changed observer invoked")
        lease = next(iter(self.allocator._leases.values()))
        with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(self.allocator) as activity:
            self.assertIsNotNone(DIRECT._native_resources(self.allocator, activity, current_owner=owner, snapshot=snapshot))
            with patch.object(lease.native, "observer", unknown):
                self.assertIsNone(DIRECT._native_resources(self.allocator, activity, current_owner=owner, snapshot=snapshot))
            observer = lease.native.observer
            cells = dict(zip(observer.__code__.co_freevars, observer.__closure__))
            for name in ("grant", "host_status"):
                cell, previous = cells[name], cells[name].cell_contents
                try:
                    for replacement in (None, [], 1):
                        cell.cell_contents = replacement
                        self.assertIsNone(DIRECT._native_resources(self.allocator, activity, current_owner=owner, snapshot=snapshot))
                finally: cell.cell_contents = previous
        self.assertEqual(calls, [])

    def test_custom_incumbent_grouped_hook_is_retained_by_ordinary_gather(self):
        owner = self.owner(self.fixture(2, 17), scale=.125)
        incoming = self.device([[.125] * 17])
        self.project(owner, incoming, ordinary=True)
        calls = []
        def custom(*_arguments, **_keywords): calls.append(1); return False
        with patch.object(GROUPED, "maybe_grouped_float_forward", custom):
            actual = self.project(owner, incoming)
            self.assertEqual(calls, [1])
            expected = self.project(owner, incoming, ordinary=True)
        self.assertEqual(calls, [1, 1])
        self.assert_bits(actual, expected)

    def test_stop_from_original_reader_is_propagated_without_replay_or_rng_change(self):
        owner = self.owner(self.fixture(2, 17))
        incoming = self.device([[.125] * 17])
        self.project(owner, incoming, ordinary=True)
        rng = torch.get_rng_state().clone()
        for ordinary in (False, True):
            calls = []
            def stop(frame, event, _argument):
                if event == "call" and frame.f_code is D._gather.__code__:
                    calls.append(1)
                    raise InterruptedError("original gather Stop")
            previous = sys.getprofile()
            try:
                sys.setprofile(stop)
                with self.assertRaisesRegex(InterruptedError, "original gather Stop"):
                    self.project(owner, incoming, ordinary=ordinary)
            finally: sys.setprofile(previous)
            self.assertEqual(calls, [1])
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_mode_factory_identity_not_equality_and_thread_must_be_native(self):
        calls = []
        class Pretend:
            def __eq__(self, other): calls.append(other); return True
        with ACTIVITY.UltraDeviceActivity(self.allocator) as activity:
            self.assertIs(DIRECT._owned(self.allocator), activity)
            with patch.object(activity, "_factories", Pretend()):
                self.assertIsNone(DIRECT._owned(self.allocator))
            with patch.object(activity, "thread", -1):
                self.assertIsNone(DIRECT._owned(self.allocator))
        self.assertEqual(calls, [])

    def test_typed_half_bfloat_subnormal_and_nan_payload_cases_preserve_published_bits_or_error(self):
        owner = self.owner(self.fixture(2, 17), scale=.125)
        cases = ((torch.float16, [0, -32768, 1, -32767, 1023, -31745, 1024, -31744, 15360]),
            (torch.bfloat16, [0, -32768, 1, -32767, 127, -32641, 128, -32640, 16256]))
        for dtype, raw in cases:
            source = torch.tensor([raw[index % len(raw)] for index in range(17)], dtype=torch.int16).view(dtype).reshape(1, 17)
            incoming = self.allocator.from_cpu(source, device="mps", purpose="caller typed storage-bit primitive")
            self.project(owner, incoming, ordinary=True)
            with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(self.allocator):
                with DIRECT.direct_activity(self.allocator, incoming, 0, 1, 0, 17, storage=D._storage,
                        methods=(D._gather, D._offsets, D._storage, D._typed_source),
                        original=D._DIRECT_ACTIVITY_METHODS, enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                    self.assertIsNotNone(direct)
            self.assert_bits(self.project(owner, incoming), self.project(owner, incoming, ordinary=True))
            payloads = (0x7c01, 0x7e17) if dtype is torch.float16 else (0x7f81, 0x7fc7)
            for payload in payloads:
                source = torch.zeros((1, 17), dtype=torch.int16)
                source[0, -1] = payload
                incoming = self.allocator.from_cpu(source.view(dtype), device="mps", purpose="caller typed NaN payload primitive")
                for ordinary in (False, True):
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        self.project(owner, incoming, ordinary=ordinary)

    def test_reachable_forward_adjoint_bias_and_independent_contacts_cross_every_tile_boundary(self):
        rows, columns, samples = 35, 259, 129
        matrix = self.fixture(rows, columns)
        self.assertEqual({matrix.contact(0, column).strength for column in range(columns)}, set(range(1, 27)))
        matrix = matrix.with_parallel_contact(34, 258, sign=1, strength=26, resistance=15)
        matrix = matrix.with_parallel_contact(34, 258, sign=-1, strength=25, resistance=7)
        bias = self.fixture(1, rows)
        owner = self.owner(matrix, bias=bias, scale=.125)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            cpu = ((torch.arange((samples + 1) * columns).remainder(19).float() - 9) / 8).reshape(samples + 1, columns).to(dtype)
            base = self.allocator.from_cpu(cpu, device="mps", purpose="caller-owned contiguous activity with offset")
            incoming = base[1:].reshape(3, 43, columns)
            self.assertGreater(incoming.storage_offset(), 0)
            expected = self.project(owner, incoming, ordinary=True, bias=True)
            calls = []
            codes = {D._gather.__code__, D._offsets.__code__, D._unravel.__code__}
            def profile(frame, event, _argument):
                if event == "call" and frame.f_code in codes: calls.append(frame.f_code)
            previous = sys.getprofile(); sys.setprofile(profile)
            try: actual = self.project(owner, incoming, bias=True)
            finally: sys.setprofile(previous)
            self.assertGreater(len(calls), 0)  # Observed original readers cannot be skipped.
            self.assert_bits(actual, expected)
            reverse_cpu = ((torch.arange((samples + 1) * rows).remainder(17).float() - 8) / 8).reshape(samples + 1, rows).to(dtype)
            reverse_base = self.allocator.from_cpu(reverse_cpu, device="mps", purpose="caller-owned contiguous adjoint with offset")
            reverse = reverse_base[1:].reshape(3, 43, rows)
            self.assert_bits(self.project(owner, reverse, transpose=True),
                self.project(owner, reverse, transpose=True, ordinary=True))
        self.assertEqual(owner.revision, 0); self.assertEqual(owner.matrix, matrix)

    def test_cancellation_signed_zero_subnormal_and_mixed_exponent_inputs_match_bits(self):
        matrix = self.fixture(7, 67)
        owner = self.owner(matrix, scale=.125)
        f32 = torch.tensor([0, -2147483648, 1, -2147483647, 0x007fffff, -2139095041,
            0x00800000, -2139095040, 0x3f800000, -1082130432, 0x4b800000, -880803840,
            0x71000001, -251658239], dtype=torch.int32).view(torch.float32)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            values = f32 if dtype != torch.float16 else torch.tensor([0., -0., 2. ** -24, -(2. ** -24),
                2. ** -14, -(2. ** -14), .125, -.125, 1., -1., 16., -16.])
            cpu = torch.stack([values[(torch.arange(67) + shift) % values.numel()] for shift in range(3)]).to(dtype)
            incoming = self.allocator.from_cpu(cpu, device="mps", purpose="caller-owned adversarial source bits")
            self.assert_bits(self.project(owner, incoming), self.project(owner, incoming, ordinary=True))

    def test_nonfinite_activity_is_rejected_even_when_all_connections_have_zero_sign(self):
        owner = self.owner(C.UltraConnectionMatrix.from_values(2, 17, [0] * 34))
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for value in (float("nan"), float("inf"), -float("inf")):
                cpu = torch.zeros((1, 17), dtype=dtype); cpu[0, 16] = value
                incoming = self.allocator.from_cpu(cpu, device="mps", purpose="caller-owned nonfinite source")
                for ordinary in (False, True):
                    with self.assertRaisesRegex(ValueError, "nonfinite"):
                        self.project(owner, incoming, ordinary=ordinary)

    def test_noncontiguous_unowned_mode_and_custom_address_method_keep_old_gather(self):
        owner = self.owner(self.fixture(2, 17))
        cpu = torch.arange(68).float().reshape(2, 34) / 16
        whole = self.allocator.from_cpu(cpu, device="mps", purpose="caller-owned strided source")
        incoming = whole[:, ::2]
        self.assertFalse(incoming.is_contiguous())
        self.assert_bits(self.project(owner, incoming), self.project(owner, incoming, ordinary=True))
        contiguous = self.device([[.125] * 17])
        self.assert_bits(self.project(owner, contiguous, owned=False), self.project(owner, contiguous, ordinary=True))
        original = D._offsets
        calls = []
        def offsets(*arguments, **options): calls.append(True); return original(*arguments, **options)
        with patch.object(D, "_offsets", offsets):
            actual = self.project(owner, contiguous)
        self.assertEqual(calls, [True])
        self.assert_bits(actual, self.project(owner, contiguous, ordinary=True))

    def test_custom_generated_library_source_is_not_certified_by_an_unchanged_codec_shader(self):
        owner = self.owner(self.fixture(2, 17)); incoming = self.device([[.125] * 17])
        expected = self.project(owner, incoming, ordinary=True)
        calls = []
        def profile(frame, event, _argument):
            if event == "call" and frame.f_code is D._gather.__code__: calls.append(True)
        with patch.object(D, "_COMMON", D._COMMON + "\n// custom backend source\n"), \
                patch.object(D, "_LIBRARY", None), patch.object(D, "_LIBRARY_SOURCE_BINDING", None):
            previous = sys.getprofile(); sys.setprofile(profile)
            try: actual = self.project(owner, incoming)
            finally: sys.setprofile(previous)
            self.assertFalse(D._LIBRARY_SOURCE_BINDING[2])
        self.assertEqual(calls, [True])
        self.assert_bits(actual, expected)

    def test_canonical_current_owner_cache_payload_preserves_actual_direct_view(self):
        self.policy.execution_device = torch.device("cpu")
        incoming = self.device([[.125] * 17])
        owner = self.owner(self.fixture(2, 17))
        expected = self.project(owner, incoming, ordinary=True)
        cache = owner.__dict__["_ultra_packed_tile_residency"]
        self.assertGreater(len(cache.entries), 0)
        with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(self.allocator):
            with DIRECT.direct_activity(self.allocator, incoming, 0, 1, 0, 17, storage=D._storage,
                    methods=(D._gather, D._offsets, D._storage, D._typed_source), original=D._DIRECT_ACTIVITY_METHODS,
                    enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                self.assertIsNotNone(direct, "real default cache payload must remain qualified")
                self.assertEqual((direct[1], direct[2]), (0, 17))
            # No direct borrow while the allocator still owns an
            # unpublished RAM record. The ordinary path can reconcile it.
            with patch.object(self.allocator, "_cache_growth", object()):
                with DIRECT.direct_activity(self.allocator, incoming, 0, 1, 0, 17, storage=D._storage,
                        methods=(D._gather, D._offsets, D._storage, D._typed_source), original=D._DIRECT_ACTIVITY_METHODS,
                        enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                    self.assertIsNone(direct)
        self.assert_bits(self.project(owner, incoming), expected)

    def test_hostile_payload_and_foreign_owner_keep_literal_without_deferring_finalizers(self):
        import gc
        import weakref
        self.policy.execution_device = torch.device("cpu")
        incoming = self.device([[.125] * 17])
        owner = self.owner(self.fixture(2, 17))
        self.project(owner, incoming, ordinary=True)
        cache = owner.__dict__["_ultra_packed_tile_residency"]
        tile = next(iter(cache.entries.values()))
        original, effects = tile.values, []
        class Hostile:
            def __getattribute__(self, name): effects.append("get:" + name); raise AssertionError("payload getter ran")
            def __eq__(self, other): effects.append("equality"); raise AssertionError("payload equality ran")
            def __del__(self): effects.append("payload-finalized")
        payload = Hostile()
        try:
            tile.values = (payload, original[1])
            with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(self.allocator):
                with DIRECT.direct_activity(self.allocator, incoming, 0, 1, 0, 17, storage=D._storage,
                        methods=(D._gather, D._offsets, D._storage, D._typed_source), original=D._DIRECT_ACTIVITY_METHODS,
                        enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                    self.assertIsNone(direct)
                    self.assertEqual(effects, [])
        finally:
            tile.values = original
            payload = None
            gc.collect()
        self.assertEqual(effects, ["payload-finalized"])
        foreign = self.owner(self.fixture(2, 17))
        self.project(foreign, incoming, ordinary=True)
        class Finalizer:
            def __del__(self): effects.append("foreign-finalized")
        foreign.payload = Finalizer()
        reference = weakref.ref(foreign)
        with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(self.allocator):
            with DIRECT.direct_activity(self.allocator, incoming, 0, 1, 0, 17, storage=D._storage,
                    methods=(D._gather, D._offsets, D._storage, D._typed_source), original=D._DIRECT_ACTIVITY_METHODS,
                    enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                self.assertIsNone(direct, "a foreign cache has no original caller-held owner anchor")
                foreign.close()
                self.owners.remove(foreign)
                foreign = None
                gc.collect()
                self.assertIsNone(reference(), "eligibility must not retain another owner's last reference")
                self.assertIn("foreign-finalized", effects)

    def test_read_fence_blocks_mutation_and_bad_geometry_does_not_create_a_direct_view(self):
        self.policy.execution_device = torch.device("cpu")
        incoming = self.device([[.125] * 17, [.25] * 17])
        # The source compile must be a real naturally required projection,
        # never an install-time probe or fabricated Safe witness.
        owner = self.owner(self.fixture(2, 17))
        self.project(owner, incoming, ordinary=True)
        with closing(owner.capture_projection()) as snapshot, ACTIVITY.UltraDeviceActivity(self.allocator):
            for arguments in ((-1, 1, 0, 17), (0, 3, 0, 17), (0, 1, 16, 2), (0, 1, 0, 0)):
                with DIRECT.direct_activity(self.allocator, incoming, *arguments, storage=D._storage,
                        methods=(D._gather, D._offsets, D._storage, D._typed_source), original=D._DIRECT_ACTIVITY_METHODS,
                        enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                    self.assertIsNone(direct)
            with DIRECT.direct_activity(self.allocator, incoming, 1, 1, 3, 9, storage=D._storage,
                    methods=(D._gather, D._offsets, D._storage, D._typed_source), original=D._DIRECT_ACTIVITY_METHODS,
                    enabled=True, current_owner=owner, snapshot=snapshot) as direct:
                self.assertEqual(direct[1:], (20, 17))
                self.assertTrue(self.allocator.storage_frozen(incoming))
                with self.assertRaisesRegex(RuntimeError, "frozen Ultra device source"):
                    incoming.zero_()
        self.assertFalse(self.allocator.storage_frozen(incoming))


if __name__ == "__main__": unittest.main()
