"""Original native helper witnesses; tiny packed operator, never a brain."""
from __future__ import annotations

import importlib
import gc
import sys
import types
import unittest
import weakref
from unittest.mock import patch

import torch

from . import test_standard_regional as F


N = F.N
C = importlib.import_module(F.PACKAGE + ".exact_prefix_reuse")
P = importlib.import_module(F.PACKAGE + ".prefix_code_closure")


class NativePrefixHelperProvenanceCases(unittest.TestCase):
    def component(self):
        with N.native_packed_initialization(torch.Generator().manual_seed(11)):
            layer = N.PackedAdaptiveBitLinear(2, 2)
        layer.fill_ternary_(1)
        return layer.eval()

    @torch.no_grad()
    def test_stateful_quantizer_changes_ordinary_output_but_prefix_declines_before_replay(self):
        layer, inputs = self.component(), torch.tensor([[.25, .75]])
        function, original = N._quantize_activation_int8, N._quantize_activation_int8.__code__
        namespace = {}
        exec(compile("""def quantize(inputs):
    values = inputs.float()
    scale = (values.detach().abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(torch.finfo(torch.float32).eps)
    quantized = (values / scale).round().clamp(-127, 127).to(torch.int8)
    _prefix_component_counter[0] += 1
    return quantized, scale * _prefix_component_counter[0]
""", N.__file__, "exec"), namespace)
        counter = [0]
        with patch.dict(vars(N), {"_prefix_component_counter": counter}):
            try:
                # Same real callable, globals, source filename, methods and
                # hooks, changed BEFORE any component prefix-code capture.
                function.__code__ = namespace["quantize"].__code__
                first, second = layer(inputs), layer(inputs)
                self.assertFalse(torch.equal(first.view(torch.uint8), second.view(torch.uint8)))
                self.assertEqual(counter, [2])
                self.assertFalse(C.canonical_pure_function(function))
                with self.assertRaisesRegex(ValueError, "original native definition"):
                    P._Closure((F.PACKAGE,)).function(function, deep=True)
                self.assertIsNone(P.prefix_code_closure((("linear", layer),), cache={},
                    metadata_limit=P.MAX_METADATA_BYTES))
                self.assertEqual(counter, [2], "declined prefix metadata must not replay the helper")
            finally:
                function.__code__ = original

    def test_native_code_defaults_closure_and_import_alias_changes_are_not_first_use_trust(self):
        function, original = N._quantize_activation_int8, N._quantize_activation_int8.__code__
        try:
            function.__code__ = original.replace()
            self.assertFalse(C.canonical_pure_function(function))
        finally:
            function.__code__ = original
        defaults = function.__defaults__
        try:
            function.__defaults__ = (None,)
            self.assertFalse(C.canonical_pure_function(function))
        finally:
            function.__defaults__ = defaults
        wrapped = N.PackedAdaptiveBitLinear.forward
        cell = next(cell for cell in wrapped.__closure__ if type(cell.cell_contents) is types.FunctionType)
        previous = cell.cell_contents
        try:
            cell.cell_contents = object()
            self.assertFalse(C.canonical_pure_function(wrapped))
        finally:
            cell.cell_contents = previous
        with patch.object(N, "_quantize_activation_int8", N.pack_ternary_weight):
            self.assertFalse(C.canonical_pure_global(vars(N), "_quantize_activation_int8", N._quantize_activation_int8))
        self.assertTrue(C.canonical_pure_function(function))
        self.assertTrue(C.canonical_pure_function(wrapped))

    def test_compact_definition_metadata_does_not_retain_changed_code_defaults_or_cells(self):
        effects = []
        class Holder:
            def __eq__(self, other): effects.append("equality"); raise AssertionError("metadata must not call equality")
        holder = Holder()
        def build(captured):
            def helper(value=None): return captured, value
            helper.__defaults__ = (captured,)
            return helper
        function = build(holder)
        # Data-only weak-compaction primitive. This declares no function pure
        # and installs no registry, source, request or reusable prefix entry.
        row = C._compact_helper_row(C._helper_state(function))
        self.assertTrue(C._helper_current(row))
        different = Holder()
        token = C._helper_definition_value(holder)
        self.assertFalse(C._helper_definition_value_matches(different, token))
        self.assertEqual(effects, [])
        holder_ref, function_ref = weakref.ref(holder), weakref.ref(function)
        function.__code__ = function.__code__.replace(co_consts=function.__code__.co_consts + ("private replacement literal",))
        replaced_code = weakref.ref(function.__code__)
        holder = function = None
        gc.collect()
        self.assertIsNone(holder_ref()); self.assertIsNone(function_ref()); self.assertIsNone(replaced_code())
        self.assertFalse(C._helper_current(row))

    def test_unsupported_definition_metadata_refuses_without_installing_partial_registry(self):
        module = types.ModuleType("_unsupported_definition_metadata_only")
        def helper(value={1: 2}): return value
        module.helper = helper
        definitions = ((("helper", helper),), (), (), (C._helper_state(helper),))
        # A deliberately unsupported data-only snapshot. It is never declared
        # pure, given a native source filename, or installed as cache authority.
        with patch.dict(sys.modules, {module.__name__: module}):
            self.assertFalse(C._install_helper_definitions(vars(module), definitions))
            self.assertNotIn(module, C._NATIVE_HELPER_MODULES)
            self.assertIsNone(C.native_pure_helper_codes(vars(module)))

    def test_imported_native_class_alias_is_not_rebound_to_another_original_class(self):
        self.assertIsNotNone(C.native_pure_helper_codes(vars(N)))
        original = N.PooledParallelConnections
        with patch.object(N, "PooledParallelConnections", N.WorkingAttentionPager):
            self.assertFalse(C.canonical_pure_global(vars(N), "PooledParallelConnections", N.PooledParallelConnections))
            self.assertIsNone(C.native_pure_helper_codes(vars(N)))
        self.assertIs(N.PooledParallelConnections, original)
        self.assertIsNotNone(C.native_pure_helper_codes(vars(N)))

    def test_loaded_standard_target_caller_uses_its_original_definition_footer(self):
        generation = importlib.import_module(F.PACKAGE + ".standard_regional_generation")
        self.assertTrue(C.canonical_pure_function(generation.generation_step))
        self.assertIsNotNone(C.native_pure_helper_codes(vars(generation)))
        self.assertIs(generation.generation_step.__code__, generation._GENERATION_STEP_CODE)
        codes = P.prefix_code_closure((("linear", self.component()),), callers=(generation.generation_step,),
            cache={}, metadata_limit=P.MAX_METADATA_BYTES)
        self.assertIsNotNone(codes)
        self.assertTrue(any(code is generation.generation_step.__code__ for code in codes))

    def test_original_shared_api_code_closure_is_complete_and_changed_callees_are_not_invoked(self):
        codes = C.native_pure_helper_api_codes()
        self.assertIsNotNone(codes)
        for function in (C._helper_definition_value_matches, C._helper_atom_matches,
                C._install_helper_definitions, C._compact_helper_row, C.native_pure_helper_api_codes):
            self.assertTrue(any(code is function.__code__ for code in codes), function.__name__)
        function, original, effects = C._helper_definition_value_matches, C._helper_definition_value_matches.__code__, []
        with patch.object(C, "_helper_definition_value_matches", lambda *_args: effects.append("changed") or True):
            self.assertIsNone(C.native_pure_helper_api_codes())
            self.assertEqual(effects, [])
        try:
            function.__code__ = original.replace()
            self.assertIsNone(C.native_pure_helper_api_codes())
        finally:
            function.__code__ = original
        self.assertIs(C.native_pure_helper_api_codes(), codes)

    def test_connected_transaction_commit_uses_its_original_definition_metadata(self):
        transaction = importlib.import_module(F.PACKAGE + ".connected_transaction")
        function = transaction._ConnectionLease.commit
        self.assertTrue(C.canonical_pure_function(function))
        self.assertIsNotNone(C.native_pure_helper_codes(vars(transaction)))

        # Code metadata only: construct no transaction/lease, open no SQLite
        # connection, and run neither commit nor a neural operation.
        P._Closure((F.PACKAGE,)).function(function, deep=False)
        original = function.__code__
        try:
            function.__code__ = original.replace()
            self.assertFalse(C.canonical_pure_function(function))
            self.assertIsNone(C.native_pure_helper_codes(vars(transaction)))
            with self.assertRaisesRegex(ValueError, "original native definition"):
                P._Closure((F.PACKAGE,)).function(function, deep=False)
        finally:
            function.__code__ = original
        self.assertTrue(C.canonical_pure_function(function))
        self.assertIsNotNone(C.native_pure_helper_codes(vars(transaction)))

    def test_loaded_basic_runtime_helpers_keep_their_original_definition_metadata(self):
        learning = importlib.import_module(F.PACKAGE + ".basic_learning")
        updates = importlib.import_module(F.PACKAGE + ".basic_group_update")
        substrate = importlib.import_module(F.PACKAGE + ".basic_substrate")
        vsa = importlib.import_module(F.PACKAGE + ".vsa")
        for module, function in ((learning, learning.current_basic_learning_step),
                (updates, updates.BasicGroupUpdate.__exit__),
                (substrate, substrate.retire_basic_substrate_metadata),
                (vsa, vsa.NeuralSubstrate.release_paged_recall_scratch)):
            with self.subTest(module=module.__name__):
                self.assertTrue(C.canonical_pure_function(function))
                self.assertIsNotNone(C.native_pure_helper_codes(vars(module)))
                P._Closure((F.PACKAGE,)).function(function, deep=False)
                original = function.__code__
                try:
                    function.__code__ = original.replace()
                    self.assertFalse(C.canonical_pure_function(function))
                    self.assertIsNone(C.native_pure_helper_codes(vars(module)))
                    with self.assertRaisesRegex(ValueError, "original native definition"):
                        P._Closure((F.PACKAGE,)).function(function, deep=False)
                finally:
                    function.__code__ = original
                self.assertTrue(C.canonical_pure_function(function))
                self.assertIsNotNone(C.native_pure_helper_codes(vars(module)))

    def test_consumed_activity_and_publication_helpers_use_original_eof_definitions(self):
        activity = importlib.import_module(F.PACKAGE + ".basic_activity")
        publication = importlib.import_module(F.PACKAGE + ".bounded_tensor_io")
        controls = importlib.import_module(F.PACKAGE + ".basic_brain_controls")
        factory = importlib.import_module(F.PACKAGE + ".basic_native_factory")
        media = importlib.import_module(F.PACKAGE + ".basic_media_learning")
        layout = importlib.import_module(F.PACKAGE + ".basic_table_layout")
        paging = importlib.import_module(F.PACKAGE + ".router_state_paging")
        randomness = importlib.import_module(F.PACKAGE + ".training_randomness")
        reads = importlib.import_module(F.PACKAGE + ".standard_regional_tensor_read")
        invocation = importlib.import_module(F.PACKAGE + ".generation_invocation")
        cooperation = importlib.import_module(F.PACKAGE + ".cooperative_projection")
        plans = importlib.import_module(F.PACKAGE + ".cooperative_projection_plans")
        search = importlib.import_module(F.PACKAGE + ".measured_cooperative_search")
        before_rng = torch.get_rng_state().clone()
        for module, function in ((activity, activity.activity_binding), (publication, publication._OwnedTensorPublication.close),
                (controls, controls.basic_rotary_ensure), (factory, factory.require_basic_domain),
                (media, media._MediaOutput.__init__), (media, media._MediaOutput.retry_cleanup),
                (media, media.basic_media_output_pending), (layout, layout.validate_table_declaration),
                (paging, paging.release_router_tensor_chunk), (randomness, randomness.learning_rand),
                (reads, reads._binding), (invocation, invocation.current_generation_invocation),
                (cooperation, cooperation.maybe_cooperative_projection), (plans, plans.group_batch),
                (plans, plans.GroupBatch.__repr__), (search, search.candidate_capacity_denied)):
            with self.subTest(module=module.__name__):
                self.assertTrue(C.canonical_pure_function(function))
                self.assertIsNotNone(C.native_pure_helper_codes(vars(module)))
                # Pure code metadata only; create no Tensor/publication,
                # open no file and invoke no actual helper operation.
                P._Closure((F.PACKAGE,)).function(function, deep=False)
                original = function.__code__
                try:
                    function.__code__ = original.replace()
                    self.assertFalse(C.canonical_pure_function(function))
                    self.assertIsNone(C.native_pure_helper_codes(vars(module)))
                    with self.assertRaisesRegex(ValueError, "original native definition"):
                        P._Closure((F.PACKAGE,)).function(function, deep=False)
                finally:
                    function.__code__ = original
                self.assertTrue(C.canonical_pure_function(function))
                self.assertIsNotNone(C.native_pure_helper_codes(vars(module)))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()), "code metadata must not draw learner RNG")

    def test_mps_dispatch_reply_control_and_path_scheduler_have_original_definitions(self):
        dispatch = importlib.import_module(F.PACKAGE + ".metal_packed_i8_matrix")
        reply = importlib.import_module(F.PACKAGE + ".reply_execution_planner")
        schedule = importlib.import_module(F.PACKAGE + ".whole_path_scheduler")
        construction = importlib.import_module(F.PACKAGE + ".native_projection_construction")
        layout = importlib.import_module(F.PACKAGE + ".basic_table_layout")
        projection = importlib.import_module(F.PACKAGE + ".staged_readout_projection")
        invocation = importlib.import_module(F.PACKAGE + ".generation_invocation")
        plans = importlib.import_module(F.PACKAGE + ".cooperative_projection_plans")
        search = importlib.import_module(F.PACKAGE + ".measured_cooperative_search")
        for module, function in ((dispatch, dispatch.maybe_dispatch_matrix_i8),
                (reply, reply.inference_thread_stopped), (schedule, schedule.current_owned_path),
                (construction, construction.native_neural_activity), (construction, construction.finish_native_slow_execution),
                (projection, projection.prepared_readout_projection)):
            with self.subTest(module=module.__name__):
                self.assertTrue(C.canonical_pure_function(function))
                self.assertIsNotNone(C.native_pure_helper_codes(vars(module)))
                P._Closure((F.PACKAGE,)).function(function, deep=False)
                original = function.__code__
                try:
                    function.__code__ = original.replace()
                    self.assertFalse(C.canonical_pure_function(function))
                    self.assertIsNone(C.native_pure_helper_codes(vars(module)))
                    with self.assertRaisesRegex(ValueError, "original native definition"):
                        P._Closure((F.PACKAGE,)).function(function, deep=False)
                finally:
                    function.__code__ = original
                self.assertTrue(C.canonical_pure_function(function))
                self.assertIsNotNone(C.native_pure_helper_codes(vars(module)))
        # The control/construction modules retain their stdlib-only imports.
        import subprocess
        from pathlib import Path
        script = ("import importlib,sys,types; p=types.ModuleType('original_control_metadata');"
            "p.__path__=[" + repr(str(Path(N.__file__).resolve().parent)) + "];sys.modules[p.__name__]=p;"
            "importlib.import_module(p.__name__+'.reply_execution_planner');"
            "importlib.import_module(p.__name__+'.whole_path_scheduler');"
            "importlib.import_module(p.__name__+'.native_projection_construction');"
            "importlib.import_module(p.__name__+'.basic_table_layout');"
            "importlib.import_module(p.__name__+'.staged_readout_projection');"
            "importlib.import_module(p.__name__+'.generation_invocation');"
            "importlib.import_module(p.__name__+'.cooperative_projection_plans');"
            "importlib.import_module(p.__name__+'.measured_cooperative_search');"
            "assert not any(name.startswith(p.__name__+'.ultra') for name in sys.modules);"
            "assert 'torch' not in sys.modules; print('no-Torch')")
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=20, check=True)
        self.assertEqual(result.stdout.strip(), "no-Torch")
        for module in (construction, projection, invocation):
            direct = ("import runpy,sys; runpy.run_path(" + repr(str(Path(module.__file__).resolve())) + ");"
                "assert 'torch' not in sys.modules;"
                "assert not any('.ultra' in name for name in sys.modules); print('no-Torch')")
            result = subprocess.run([sys.executable, "-c", direct], capture_output=True, text=True, timeout=20, check=True)
            self.assertEqual(result.stdout.strip(), "no-Torch")
        for module in (layout, plans, search):
            direct_layout = ("import importlib.util,sys,types; p=types.ModuleType('direct_source_metadata');"
                "p.__path__=[" + repr(str(Path(module.__file__).resolve().parent)) + "];sys.modules[p.__name__]=p;"
                "s=importlib.util.spec_from_file_location(p.__name__+'.' + " + repr(Path(module.__file__).stem) + ","
                + repr(str(Path(module.__file__).resolve())) + ");m=importlib.util.module_from_spec(s);"
                "sys.modules[s.name]=m;s.loader.exec_module(m);assert 'torch' not in sys.modules;"
                "assert not any(name.startswith(p.__name__+'.ultra') for name in sys.modules);print('no-Torch')")
            result = subprocess.run([sys.executable, "-c", direct_layout], capture_output=True, text=True, timeout=20, check=True)
            self.assertEqual(result.stdout.strip(), "no-Torch")

    def test_internal_projection_receipt_marker_is_weak_data_and_defaults_remain_checked(self):
        from dataclasses import FrozenInstanceError
        cooperation = importlib.import_module(F.PACKAGE + ".cooperative_projection")
        key, receipt_type = cooperation._KEY, cooperation._GpuReceipt
        self.assertIs(weakref.ref(key)(), key)
        self.assertFalse(hasattr(key, "__dict__"))
        with self.assertRaises(AttributeError): key.owner = object()
        identity, foreign = ("receipt-source", 1), object()
        first, second = receipt_type(identity), receipt_type(identity)
        self.assertIs(first.key, key)
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))
        self.assertIs(receipt_type(identity, key=foreign).key, foreign)
        self.assertIsNone(receipt_type(identity, key=None).key)
        self.assertNotEqual(first, receipt_type(identity, key=foreign))
        with self.assertRaises(FrozenInstanceError): first.key = foreign
        function, defaults = receipt_type.__init__, receipt_type.__init__.__defaults__
        self.assertIs(defaults[-1], key)
        self.assertTrue(C.canonical_pure_function(function))
        P._Closure((F.PACKAGE,)).function(function, deep=False)
        try:
            function.__defaults__ = (*defaults[:-1], None)
            self.assertFalse(C.canonical_pure_function(function))
            with self.assertRaisesRegex(ValueError, "original native definition"):
                P._Closure((F.PACKAGE,)).function(function, deep=False)
        finally: function.__defaults__ = defaults
        self.assertTrue(C.canonical_pure_function(function))

    def test_current_decode_and_storage_helpers_keep_only_original_definitions(self):
        for name, owner, field in (
                ("standard_cpu_swiglu", None, "maybe_raw"),
                ("jsonl_span_runtime", None, "configured"),
                ("chat_finalization", "_ReadOnlyOriginals", "__torch_dispatch__"),
                ("drive_pool", "PlacedSpillLease", "backing_closed")):
            with self.subTest(module=name, field=field):
                module = importlib.import_module(F.PACKAGE + "." + name)
                function = getattr(module if owner is None else getattr(module, owner), field)
                self.assertTrue(C.canonical_pure_function(function))
                code = function.__code__
                try:
                    function.__code__ = code.replace()
                    self.assertFalse(C.canonical_pure_function(function))
                finally:
                    function.__code__ = code
                self.assertTrue(C.canonical_pure_function(function))

    @torch.no_grad()
    def test_pristine_native_component_reuses_original_checked_code_inventory(self):
        layer, inputs, cache = self.component(), torch.tensor([[.25, .75]]), {}
        before = layer(inputs)
        first = P.prefix_code_closure((("linear", layer),), cache=cache, metadata_limit=P.MAX_METADATA_BYTES)
        self.assertIsNotNone(first)
        self.assertTrue(any(code is N._quantize_activation_int8.__code__ for code in first))
        self.assertTrue(any(code is N._PackedOnlyTernaryLinear.forward.__code__ for code in first))
        self.assertIs(P.prefix_code_closure((("linear", layer),), cache=cache,
            metadata_limit=P.MAX_METADATA_BYTES), first)
        self.assertTrue(torch.equal(before.view(torch.uint8), layer(inputs).view(torch.uint8)))


if __name__ == "__main__": unittest.main()
