"""Code/observer metadata only; no decoder, brain, provider or accelerator."""
from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch
import weakref

import torch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("_prefix_code_closure_component",
    ROOT / "engine/omni_core/prefix_code_closure.py")
P = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = P; SPEC.loader.exec_module(P)
# Explicit inert-component definition boundary, not a production capability.
P.pin_external_wrappers()


def leaf_helper(value): return value + 1


class Leaf:
    def forward(self, value): return self.adjust(leaf_helper(value))
    def adjust(self, value):
        def nested(item): return item * 2
        return nested(value)


def original_caller(value): return value + 3


def exercise_loaded_basic_brain_domain():
    """Real source definitions, no brain instance, isolated warm module order."""
    from . import test_standard_regional as F
    case = unittest.TestCase()
    native = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
    for name in ("basic_learning", "basic_substrate"):
        importlib.import_module(F.PACKAGE + "." + name)
    brain_name = F.PACKAGE + ".brain"
    learning = sys.modules[F.PACKAGE + ".basic_learning"]
    bindings = learning.basic_domain_for_brain.__builtins__
    importer = bindings["__import__"]
    def guarded_import(name, *args, **kwargs):
        if name in ("brain", brain_name): case.fail("proof invoked the changed import")
        return importer(name, *args, **kwargs)
    owner = importlib.import_module(F.PACKAGE + ".basic_packed_owner")
    gain = importlib.import_module(F.PACKAGE + ".basic_gains")
    table = importlib.import_module(F.PACKAGE + ".basic_tables")
    N = F.N
    classes = (N.GlobalWorkspace, N.DecoderBlock, N.CausalSelfAttention, N.SwiGLU, N.RotaryEmbedding,
        owner.BasicPackedOwner, gain.BasicRMSNorm, gain.BasicPackedScalar,
        table.BasicPackedEmbedding, table.BasicColumnCodebook)
    nodes = (("", object.__new__(N.OmniDecoder)),) + tuple((str(i), object.__new__(item)) for i, item in enumerate(classes))
    saved = {}
    def capture(cache):
        return native.prefix_code_closure(nodes, callers=(N.OmniDecoder._generation_step_bounded,),
            cache=cache, metadata_limit=native.MAX_METADATA_BYTES)

    case.assertNotIn(brain_name, sys.modules)
    cold = {}
    cold_codes = capture(cold)
    case.assertIsNotNone(cold_codes)
    with patch.dict(bindings, {"__import__": guarded_import}):
        case.assertIsNone(capture(cold))
        case.assertIsNone(capture({}))
    with patch.dict(sys.modules, {brain_name: None}): case.assertIsNone(capture(cold))
    case.assertIs(capture(cold), cold_codes)
    brain = importlib.import_module(brain_name)
    cls, method = brain.AdaptiveBrain, brain.AdaptiveBrain._trainable_modules
    case.assertIsNone(capture(cold))
    codes = capture(saved)
    case.assertIsNotNone(codes)
    case.assertTrue(any(code is method.__code__ for code in codes))
    case.assertFalse(any(code is cls.merge_overlay.__code__ for code in codes))
    entry = next(iter(saved.values()))
    case.assertLessEqual(entry.metadata_bytes(), native.MAX_METADATA_BYTES)
    with patch.dict(bindings, {"__import__": guarded_import}):
        case.assertIsNone(capture(saved))
        case.assertIsNone(capture({}))
    original = method.__code__
    try:
        method.__code__ = original.replace()
        case.assertIsNone(capture(saved))
        case.assertIsNone(capture({}))
    finally: method.__code__ = original
    with patch.object(cls, "router", property(lambda _receiver: case.fail("proof invoked a replacement descriptor")),
            create=True):
        case.assertIsNone(capture(saved))
        case.assertIsNone(capture({}))
    with patch.object(brain, "AdaptiveBrain", object):
        case.assertIsNone(capture(saved))
        case.assertIsNone(capture({}))
    case.assertIs(capture(saved), codes)


class PrefixCodeClosureCases(unittest.TestCase):
    def setUp(self): self.cache = {}
    def test_nonweak_values_use_weak_exact_type_ids_without_retaining_custom_class(self):
        effects, charges = [], []
        class Meta(type):
            def __getattribute__(self, name): effects.append("getattr"); return super().__getattribute__(name)
            def __eq__(self, _other): effects.append("eq"); return False
            def __hash__(self): effects.append("hash"); return 1
        class Slot(metaclass=Meta): __slots__ = ()
        class Other: __slots__ = ()
        value = Slot(); reference = weakref.ref(Slot); effects.clear()
        token = P._identity(value, charge_weak_type=charges.append)
        self.assertIs(type(token), tuple)
        self.assertIs(token[0], P._WEAK_TYPE_ID)
        self.assertIs(type(token[1]), weakref.ReferenceType)
        self.assertTrue(P._same(value, token))
        self.assertFalse(P._same(Other(), token))
        self.assertFalse(P._same(value, (token[0], weakref.ref(Other), id(value))))
        self.assertFalse(P._same(value, (token[0], token[1], id(value) + 1)))
        self.assertFalse(P._same(value, (token[0], None, id(value))))
        self.assertEqual(charges, [96]); self.assertEqual(effects, [])
        value = Slot = None; gc.collect()
        self.assertIsNone(reference())
        self.assertFalse(P._same(Other(), token))

    def codes(self):
        return P.prefix_code_closure((("leaf", object.__new__(Leaf)),),
            callers=(original_caller,), cache=self.cache)
    def test_real_leaf_method_nested_helper_and_original_caller_are_in_closed_code_set(self):
        codes = self.codes()
        self.assertIsNotNone(codes)
        self.assertIn(Leaf.forward.__code__, codes)
        self.assertIn(Leaf.adjust.__code__, codes)
        self.assertIn(leaf_helper.__code__, codes)
        self.assertIn(original_caller.__code__, codes)
        self.assertTrue(any(code.co_name == "nested" for code in codes))
        self.assertIs(self.codes(), codes)
    def test_global_helper_replacement_keeps_ordinary_instead_of_blessing_new_effects(self):
        global leaf_helper
        self.assertIsNotNone(self.codes())
        original = leaf_helper
        try:
            leaf_helper = lambda value: value - 7
            self.assertIsNone(self.codes())
        finally: leaf_helper = original
        self.assertIsNotNone(self.codes())
    def test_shared_namespace_witnesses_keep_distinct_globals_and_mid_capture_changes(self):
        original, separate = object(), object()
        shared = {"target": original}
        other = {"target": separate}
        first = types.FunctionType(leaf_helper.__code__, shared)
        second = types.FunctionType(original_caller.__code__, shared)
        independent = types.FunctionType(leaf_helper.__code__, other)
        proof = P._Closure()
        proof.lookup(first, "global", "target", original)
        proof.lookup(second, "global", "target", original)
        proof.lookup(independent, "global", "target", separate)
        self.assertEqual(len(proof.lookups), 2)
        self.assertTrue(proof.current())
        shared["target"] = separate
        with self.assertRaisesRegex(ValueError, "shared global changed"):
            proof.lookup(second, "global", "target", separate)
        self.assertFalse(proof.current())
        shared["target"] = original
        self.assertTrue(proof.current())
        other["target"] = original
        self.assertFalse(proof.current())
    def test_compact_absence_is_still_a_late_import_witness_and_counts_toward_limit(self):
        name = "_prefix_code_test_missing_import"
        second = name + "_second"
        loaded = types.ModuleType(name)
        with patch.dict(sys.modules, {name: None, second: None}), patch.object(P, "_LOOKUP_LIMIT", 2):
            proof = P._Closure()
            proof.lookup(None, "import", name, None)
            proof.lookup(None, "import", second, None)
            self.assertEqual(proof.lookups, [])
            with self.assertRaisesRegex(ValueError, "lookup closure is too large"):
                proof.lookup(None, "import", name + "_third", None)
            sys.modules[name] = loaded
            # A later observation must not replace the original absence.
            proof.lookup(None, "import", name, loaded)
            proof.compact()
            self.assertEqual(proof.absent_imports, (name, second))
            self.assertFalse(proof.current())
            sys.modules[name] = None
            self.assertTrue(proof.current())
            self.assertTrue(proof.weaken_for_parking())
            sys.modules[name] = loaded
            self.assertFalse(proof.current())
    def test_two_traversal_modes_share_only_an_identical_function_witness(self):
        def helper(value=1): return value
        proof = P._Closure()
        proof.add(helper, deep=False)
        proof.add(helper, deep=True)
        proof.build()
        self.assertEqual(len(proof.functions), 1)
        self.assertIn(id(helper.__code__), proof.codes)
        self.assertTrue(proof.current())
        helper.__defaults__ = (2,)
        self.assertFalse(proof.current())
        earlier = P._Closure()
        earlier.function(helper, deep=False)
        helper.__defaults__ = (3,)
        with self.assertRaisesRegex(ValueError, "changed between closure visits"):
            earlier.function(helper, deep=True)
    def test_in_place_function_code_mutation_is_not_hidden_by_same_callable_identity(self):
        self.assertIsNotNone(self.codes())
        original = leaf_helper.__code__
        def changed(value): return value - 7
        try:
            leaf_helper.__code__ = changed.__code__
            self.assertIsNone(self.codes())
        finally: leaf_helper.__code__ = original
    def test_opaque_keyword_defaults_decline_without_running_container_callbacks(self):
        effects = []
        class Opaque(dict):
            def items(self): effects.append("items"); return super().items()
            def __bool__(self): effects.append("bool"); return True
            def __len__(self): effects.append("len"); return super().__len__()
        self.assertIsNotNone(self.codes())
        original = leaf_helper.__kwdefaults__
        try:
            leaf_helper.__kwdefaults__ = Opaque(optional=object())
            self.assertIsNone(P._function_identity(leaf_helper))
            with self.assertRaisesRegex(ValueError, "opaque default"):
                P._Closure().function(leaf_helper, deep=False)
            self.assertIsNone(self.codes())
            self.assertEqual(effects, [])
        finally: leaf_helper.__kwdefaults__ = original
        wrapper, original = torch.nn.functional.silu, torch.nn.functional.silu.__kwdefaults__
        try:
            wrapper.__kwdefaults__ = Opaque(optional=object())
            self.assertIsNone(self.codes())
            self.assertEqual(effects, [])
        finally: wrapper.__kwdefaults__ = original
    def test_opaque_global_class_metadata_getters_are_not_executed_by_capture(self):
        effects = []
        class Opaque:
            @property
            def __class__(self): effects.append("class"); return type
            @property
            def __module__(self): effects.append("module"); return __name__
            @property
            def __code__(self): effects.append("code"); return leaf_helper.__code__
        def caller(value): return metadata_opaque_global, value
        with patch.dict(globals(), {"metadata_opaque_global": Opaque()}):
            codes = P.prefix_code_closure((("leaf", object.__new__(Leaf)),), callers=(caller,), cache={})
        self.assertIsNotNone(codes)
        self.assertIn(caller.__code__, codes)
        self.assertEqual(effects, [])
    def test_torch_wrapper_hotpatch_after_native_definition_before_first_capture_declines(self):
        original = torch.nn.functional.silu
        try:
            torch.nn.functional.silu = lambda value, inplace=False: value
            self.assertIsNone(self.codes())
        finally: torch.nn.functional.silu = original
    def test_same_callable_equal_but_distinct_wrapper_code_is_not_canonical(self):
        function = torch.nn.functional.silu
        original = function.__code__
        try:
            function.__code__ = original.replace()
            self.assertIsNot(function.__code__, original)
            self.assertEqual(function.__code__, original)
            self.assertIsNone(self.codes())
        finally: function.__code__ = original
    def test_native_c_bridge_hotpatch_is_not_hidden_by_unchanged_functional_wrapper(self):
        original = torch._C._nn.silu
        try:
            torch._C._nn.silu = lambda value: value
            self.assertIsNone(self.codes())
        finally: torch._C._nn.silu = original
    def test_cache_retains_no_captured_owner_or_local_function(self):
        class Owner: pass
        owner = Owner(); reference = weakref.ref(owner)
        def build(captured):
            class LocalLeaf:
                def forward(self, value):
                    return captured, value
            local = LocalLeaf.forward
            return P.prefix_code_closure((("leaf", object.__new__(LocalLeaf)),), cache=self.cache), weakref.ref(local)
        codes, function = build(owner)
        self.assertIsNotNone(codes)
        owner = None; gc.collect()
        self.assertIsNone(reference()); self.assertIsNone(function())
    def test_bounds_decline_without_an_unbounded_retained_partial_graph(self):
        original = P.METADATA_BYTES
        try:
            P.METADATA_BYTES = 64
            self.assertIsNone(self.codes())
            self.assertEqual(len(self.cache), 1)
            self.assertEqual(tuple(self.cache.values()), (None,))
        finally: P.METADATA_BYTES = original
    def test_optional_code_inventory_allocation_failure_is_an_ordinary_path_miss(self):
        with patch.object(P._Closure, "build", side_effect=MemoryError("optional code inventory")):
            self.assertIsNone(self.codes())
        self.assertEqual(tuple(self.cache.values()), (None,))
    def test_production_inventory_never_allocates_deep_diagnostic_sizing_scratch(self):
        with patch.object(P._Closure, "metadata_bytes", side_effect=AssertionError("diagnostic sizing is not runtime admission")):
            self.assertIsNotNone(self.codes())
        self.assertFalse(any(type(value) is types.CodeType and value.co_name in value.co_freevars
            for value in P._Closure.metadata_bytes.__code__.co_consts))
    def test_distinct_connected_leaf_code_graphs_keep_separate_admitted_weak_witnesses(self):
        first = self.codes(); admissions = []
        class OtherLeaf:
            def forward(self, value): return value * 3
        second = P.prefix_code_closure((("leaf", object.__new__(OtherLeaf)),), cache=self.cache,
            admit_graph=lambda: admissions.append(1) or True)
        self.assertIsNotNone(first); self.assertIsNotNone(second)
        self.assertEqual(admissions, [1]); self.assertEqual(len(self.cache), 2)
        self.assertIs(self.codes(), first)
    def test_new_graph_cannot_rebless_a_changed_existing_helper(self):
        global leaf_helper
        self.assertIsNotNone(self.codes())
        class OtherLeaf:
            def forward(self, value): return value * 3
        original = leaf_helper
        try:
            leaf_helper = lambda value: value - 7
            self.assertIsNone(P.prefix_code_closure((("leaf", object.__new__(OtherLeaf)),), cache=self.cache,
                admit_graph=lambda: self.fail("unknown changed helper cannot request another metadata grant")))
        finally: leaf_helper = original
    def test_original_native_math_classes_are_reachable_without_constructing_any_model(self):
        from . import test_standard_regional as F
        N = F.N
        actual = __import__(F.PACKAGE + ".prefix_code_closure", fromlist=["prefix_code_closure"])
        classes = (N.GlobalWorkspace, N.DecoderBlock, N.CausalSelfAttention, N.SwiGLU, N.RMSNorm,
            N.PackedAdaptiveBitLinear, N.PackedAdaptiveTernaryEmbedding, N.RotaryEmbedding)
        nodes = (("", object.__new__(N.OmniDecoder)),) + tuple((str(i), object.__new__(cls)) for i, cls in enumerate(classes))
        codes = actual.prefix_code_closure(nodes, callers=(N.OmniDecoder._generation_step_bounded,), cache={},
            metadata_limit=actual.MAX_METADATA_BYTES)
        self.assertIsNotNone(codes)
        for function in (N.GlobalWorkspace.causal_summaries, N.CausalSelfAttention._project,
                N.DecoderBlock.forward_cached.__wrapped__, N._native_packed_projection,
                N.OmniDecoder._generation_step_bounded):
            self.assertTrue(any(code is function.__code__ for code in codes), function.__qualname__)
    def test_actual_basic_plain_owner_gain_and_table_graph_fits_existing_metadata_envelope(self):
        from . import test_standard_regional as F
        import importlib
        N = F.N
        actual = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        owner = importlib.import_module(F.PACKAGE + ".basic_packed_owner")
        gain = importlib.import_module(F.PACKAGE + ".basic_gains")
        table = importlib.import_module(F.PACKAGE + ".basic_tables")
        classes = (N.GlobalWorkspace, N.DecoderBlock, N.CausalSelfAttention, N.SwiGLU, N.RotaryEmbedding,
            owner.BasicPackedOwner, gain.BasicRMSNorm, gain.BasicPackedScalar,
            table.BasicPackedEmbedding, table.BasicColumnCodebook)
        nodes = (("", object.__new__(N.OmniDecoder)),) + tuple((str(i), object.__new__(cls)) for i, cls in enumerate(classes))
        cache = {}
        codes = actual.prefix_code_closure(nodes, callers=(N.OmniDecoder._generation_step_bounded,), cache=cache,
            metadata_limit=actual.MAX_METADATA_BYTES)
        self.assertIsNotNone(codes)
        self.assertTrue(any(code is owner.BasicPackedOwner.forward.__code__ for code in codes))
        self.assertTrue(any(code is owner.BasicReadSource._compute.__code__ for code in codes))
        self.assertLessEqual(next(iter(cache.values())).metadata_bytes(), actual.MAX_METADATA_BYTES)
    def test_loaded_basic_brain_domain_needs_only_original_type_and_root_list(self):
        # Native source imports must not contaminate the pristine graph's
        # separate 3 MiB assertion or neighboring component fixtures.
        result = subprocess.run([sys.executable, "-B", "-c",
            "from tests.engine.test_prefix_code_closure import exercise_loaded_basic_brain_domain; "
            "exercise_loaded_basic_brain_domain()"], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_original_generated_and_frozen_origins_reopen_one_physical_code_catalog(self):
        from tempfile import TemporaryDirectory
        from omni_core import (basic_gain_layout as G, basic_gains, basic_packed_owner, basic_tables,
            exact_prefix_reuse as E, jsonl_span_runtime as J, model as N, offload, prefix_code_closure as actual)
        from omni_core.shared_resource_ledger import SharedResourceLedger

        if not J.initialize_at_worker_startup():
            self.skipTest("non-auditing native constructor witnesses unavailable")
        constructor = G.BasicRmsDeclaration.__new__
        original_code = constructor.__code__
        self.assertIs(E.canonical_tuple_constructor_origin(constructor), G)
        forged = types.FunctionType(original_code, constructor.__globals__, "__new__", constructor.__defaults__)
        self.assertIsNone(E.canonical_tuple_constructor_origin(forged))
        with patch.object(G, "BasicRmsDeclaration", object):
            self.assertIsNone(E.canonical_tuple_constructor_origin(constructor))

        names = (N.GlobalWorkspace, N.DecoderBlock, N.CausalSelfAttention, N.SwiGLU, N.RotaryEmbedding,
            N.PackedAdaptiveBitLinear, N.PackedAdaptiveTernaryEmbedding, N.RMSNorm)
        nodes = (("", object.__new__(N.OmniDecoder)),) + tuple((str(i), object.__new__(value)) for i, value in enumerate(names))
        with TemporaryDirectory(prefix="omni-prefix-original-origin") as directory:
            directory = Path(directory).resolve()
            ledger = SharedResourceLedger(directory / "quota.sqlite3")
            policy = offload.ResourcePolicy(directory, shared_ledger=ledger, shared_resource_owner_id="prefix-origin-test",
                disk_reserve_bytes=0, include_accelerator_memory=False, execution_device="cpu")
            def open_owner():
                holder = E.PrefixCodeMetadataOwner(policy)
                owner, supported = E._checkout_policy_code(holder)
                self.assertTrue(supported)
                holder.code_metadata = owner
                if owner.lease is None: owner.admit(policy, 2 * offload.MIB)
                codes = actual.prefix_code_closure(nodes, callers=(N.OmniDecoder._generation_step_bounded,),
                    cache=owner.cache, metadata_limit=2 * offload.MIB,
                    expand_graph=lambda amount: E._admit_code_metadata(owner, policy, amount))
                self.assertIsNotNone(codes)
                return holder, owner, codes

            try:
                with patch.object(actual, "_TUPLE_ORIGIN", None):
                    old_holder, old_owner, old_codes = open_owner()
                    old_holder.close()
                    self.assertFalse(old_owner.parked)
                holder, owner, first = open_owner()
                token = owner.lease._lease.token
                holder.close()
                self.assertTrue(owner.parked)
                entry, = owner.cache.values()
                self.assertTrue(entry.weak_codes)
                self.assertTrue(entry.__dict__.get("_parking_tuple_origins"))
                frozen = entry.__dict__.get("_parking_frozen_abc")
                if frozen is not None:
                    with patch.dict(sys.modules, {"_collections_abc": types.ModuleType("_collections_abc")}):
                        self.assertFalse(entry.current())
                try:
                    constructor.__code__ = original_code.replace()
                    self.assertFalse(entry.current())
                finally:
                    constructor.__code__ = original_code
                self.assertTrue(entry.current())
                second_holder, reopened, second = open_owner()
                self.assertIs(reopened, owner)
                self.assertEqual(reopened.lease._lease.token, token)
                self.assertEqual(tuple(map(id, first)), tuple(map(id, second)))
                self.assertEqual(tuple(map(id, first)), tuple(map(id, old_codes)))
                second_holder.close()
            finally:
                E.retire_policy_code_metadata(policy, require_retired=True)
            with ledger._transaction() as db:
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())
    @unittest.skipUnless(sys.platform == "darwin", "actual native macOS RAM sample")
    def test_actual_os_admission_refresh_keeps_only_pristine_sampler_inventory_current(self):
        from . import test_standard_regional as F
        import importlib
        from tempfile import TemporaryDirectory
        actual = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        offload = importlib.import_module(F.PACKAGE + ".offload")
        with TemporaryDirectory(prefix="omni-native-memory-code-proof-") as directory:
            policy = offload.ResourcePolicy(Path(directory), execution_device="cpu",
                include_accelerator_memory=False, disk_reserve_bytes=0,
                shared_resource_owner_id="native-code-metadata")
            with policy.reserve_ram(4 * offload.MIB, "actual OS code-inventory envelope") as envelope:
                envelope.mark_allocated(4 * offload.MIB)
                entry = actual._Closure((F.PACKAGE,), metadata_limit=actual.MAX_METADATA_BYTES)
                entry.add(offload._mac_process_memory); entry.build()
                self.assertTrue(entry.current())
                before = offload._mac_footprint_cache
                with policy.reserve_ram(4096, "actual subsequent metadata admission"):
                    self.assertIsNot(offload._mac_footprint_cache, before)
                    self.assertTrue(entry.current())
                original = offload._mac_process_memory
                with patch.object(offload, "_mac_process_memory", lambda **_kwargs: (0, 0)):
                    self.assertFalse(entry.current())
                    changed = actual._Closure((F.PACKAGE,), metadata_limit=actual.MAX_METADATA_BYTES)
                    changed.add(offload._process_memory)
                    with self.assertRaises(ValueError): changed.build()
                code = original.__code__
                try:
                    original.__code__ = code.replace()
                    self.assertFalse(entry.current())
                finally: original.__code__ = code
                with patch.object(offload, "_mac_process_rusage", lambda: (0, 0)):
                    self.assertFalse(entry.current())
                with patch.object(offload, "_mac_process_rusage_binding", lambda: None):
                    self.assertFalse(entry.current())
                with patch.object(offload, "_mac_footprint_cache", (0., True, 1)):
                    self.assertFalse(entry.current())
                self.assertTrue(entry.current())

    def test_native_os_sampler_default_identity_never_invokes_custom_equality_or_bool(self):
        from . import test_standard_regional as F
        import importlib
        actual = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        offload = importlib.import_module(F.PACKAGE + ".offload")
        entry = actual._Closure((F.PACKAGE,), metadata_limit=actual.MAX_METADATA_BYTES)
        entry.add(offload._mac_process_memory); entry.build()
        effects = []
        class Hostile:
            def __eq__(self, _other): effects.append("eq"); raise AssertionError("default equality must not run")
            def __bool__(self): effects.append("bool"); raise AssertionError("default truthiness must not run")
        function, original = offload._mac_process_memory, offload._mac_process_memory.__kwdefaults__
        try:
            function.__kwdefaults__ = {"fresh": Hostile()}
            self.assertFalse(entry.current())
            changed = actual._Closure((F.PACKAGE,), metadata_limit=actual.MAX_METADATA_BYTES)
            changed.add(offload._process_memory)
            with self.assertRaises(ValueError): changed.build()
            function.__kwdefaults__ = {"fresh": 0}  # Equal to False, not its original identity.
            self.assertFalse(entry.current())
            self.assertEqual(effects, [])
        finally: function.__kwdefaults__ = original


class PrefixCodeMetadataCustodyCases(unittest.TestCase):
    def setUp(self):
        from . import test_exact_prefix_reuse as F
        from types import SimpleNamespace
        self.P = F.P
        self.brain = SimpleNamespace(resource_policy=SimpleNamespace())
        self.scope = self.P.ExactPrefixRequest(self.brain)
        class Lease:
            def __init__(self): self.fail, self.pending, self.attempts = OSError("lost metadata release ACK"), True, 0
            def release(self):
                self.attempts += 1
                if self.fail is not None: raise self.fail
                self.pending = False
            def mark_allocated(self, amount): self.allocated = amount
        self.lease = Lease()
        self.owner = self.P._PrefixCodeMetadata(self.lease)
        self.owner.policy = self.brain.resource_policy
        self.owner.total_admitted_bytes = P.METADATA_BYTES
        self.scope.code_metadata = self.owner
    def test_lost_release_ack_keeps_original_metadata_custody_until_retry(self):
        self.scope.close()
        self.assertIsNone(self.scope.code_metadata)
        self.assertIs(self.owner.lease, self.lease)
        self.assertTrue(self.lease.pending)
        self.assertEqual(self.brain._exact_prefix_retirements, [self.owner])
        self.lease.fail = None
        self.P.retire_exact_prefixes(self.brain, persistent=False)
        self.assertFalse(self.lease.pending)
        self.assertIsNone(self.owner.lease)
        self.assertEqual(self.brain._exact_prefix_retirements, [])
    def test_stop_is_propagated_after_preserving_metadata_release_owner(self):
        self.lease.fail = InterruptedError("stop metadata retirement")
        with self.assertRaisesRegex(InterruptedError, "stop metadata"): self.scope.close()
        self.assertIs(self.owner.lease, self.lease)
        self.assertEqual(self.brain._exact_prefix_retirements, [self.owner])
        self.lease.fail = None; self.owner.close()
    def test_existing_pressure_hook_can_retire_optional_code_metadata_before_one_retry(self):
        self.lease.fail = None
        token = self.P._REQUEST.set(self.scope)
        try: self.assertTrue(self.P.reclaim_optional_prefixes(self.brain.resource_policy))
        finally: self.P._REQUEST.reset(token)
        self.assertFalse(self.lease.pending)
        self.assertIsNone(self.scope.code_metadata)
        self.scope.close()
    def test_second_graph_partial_admission_is_released_without_discarding_previous_witness(self):
        leases = []
        def reserve(amount, _label):
            if leases: raise RuntimeError("optional second metadata page refused")
            self.assertLessEqual(amount, 1024 * 1024)
            lease = type(self.lease)(); lease.fail = None; leases.append(lease)
            return lease
        self.brain.resource_policy.reserve_ram = reserve
        self.assertFalse(self.scope.admit_code_graph(P.METADATA_BYTES))
        self.assertFalse(leases[0].pending)
        self.assertTrue(self.lease.pending)
        self.assertEqual(self.owner.children, [])
        self.lease.fail = None; self.scope.close()
    def test_final_code_metadata_cleanup_can_decline_an_apparent_speed_win(self):
        from .test_exact_prefix_reuse import Clock
        clock = Clock()
        self.scope.last_timing = {"decision": "observed-prefix-reuse-win", "referencePrefixNs": 100,
            "setupNs": 1, "restoreNs": 1}
        self.lease.fail = None
        original = self.lease.release
        def release(): clock.advance(500); original()
        self.lease.release = release
        with patch.object(self.P, "_clock_ns", clock): self.scope.close()
        self.assertFalse(self.lease.pending)
        self.assertGreaterEqual(self.scope.last_timing["codeMetadataCleanupNs"], 500)
        self.assertTrue(self.scope.last_timing["codeMetadataRetirementSettled"])
        self.assertEqual(self.scope.last_timing["decision"], "declined-observed-code-metadata-complete-overhead")
    def test_owner_code_inventory_does_not_invoke_custom_dictionary_getters(self):
        class Opaque:
            @property
            def __dict__(self): raise AssertionError("optional proof must not invoke owner property")
        self.assertIsNone(self.P._owner_callback_codes((Opaque(),)))
        self.lease.fail = None; self.scope.close()
    def test_retired_empty_helper_closure_is_unknown_not_an_eligibility_exception(self):
        from types import SimpleNamespace
        def helper():
            captured = 3
            def callback(): return captured
            del captured
            return callback
        self.assertIsNone(self.P._owner_callback_codes((SimpleNamespace(callback=helper()),)))
        self.lease.fail = None; self.scope.close()


class PrefixCodeDataOwnerCases(unittest.TestCase):
    def setUp(self):
        import importlib
        from tempfile import TemporaryDirectory
        from . import test_standard_regional as F
        from .test_cached_activity_ownership import Policy

        self.P = importlib.import_module(F.PACKAGE + ".exact_prefix_reuse")
        pager_source = importlib.import_module(F.PACKAGE + ".working_attention_paging")
        self.directory = TemporaryDirectory(prefix="omni-code-only-metadata-")
        self.addCleanup(self.directory.cleanup)
        self.policy = Policy()
        self.pager = pager_source.WorkingAttentionPager(Path(self.directory.name), resident_budget_bytes=0,
            scratch_budget_bytes=64 * 1024, device_tile_budget_bytes=64 * 1024, resource_policy=self.policy,
            page_tokens=4)
        self.addCleanup(self.pager.close)

        def shell(kind):
            value = object.__new__(kind)
            torch.nn.Module.__init__(value)
            return value

        # Code custody only: inspect registered runtime definitions, not a
        # recompiled decoder method, and execute no projection or forward.
        # The mixed-graph test below separately exercises graph expansion.
        self.decoder = shell(F.N.OmniDecoder)
        self.decoder.embedding = shell(F.N.PackedAdaptiveTernaryEmbedding)
        self.decoder.global_workspace = torch.nn.Identity()
        self.decoder.workspace_strength = shell(F.N.PackedAdaptiveTernaryScalar)
        self.decoder.memory_projection = shell(F.N.PackedAdaptiveBitLinear)
        self.decoder.memory_strength = shell(F.N.PackedAdaptiveTernaryScalar)
        self.decoder.blocks = torch.nn.ModuleList()
        self.decoder.working_attention_pager = self.pager
        self.decoder.eval()
        self.owners = []
        self.addCleanup(self.close_owners)
    def close_owners(self):
        for owner in reversed(self.owners): owner.close()
    def owner(self, policy=None):
        owner = self.P.PrefixCodeMetadataOwner(self.policy if policy is None else policy)
        self.owners.append(owner)
        return owner
    def test_data_only_code_scope_reuses_admitted_escrows_without_a_brain_or_request(self):
        owner = self.owner()
        self.assertEqual(self.policy.leases, [])
        with owner.activate():
            first = self.P._code(self.decoder)
            self.assertIsNotNone(first)
            count = len(self.policy.leases)
            self.assertEqual(count, 2)
            self.assertTrue(all(lease.allocated == lease.size == 1024 * 1024 for lease in self.policy.leases))
            proof, = owner.code_metadata.cache.values()
            codes = proof.borrowed_codes()
            self.assertTrue(any(code is type(self.decoder)._generation_step_bounded.__code__ for code in codes))
            self.assertTrue(any(code is type(self.decoder.memory_projection).forward.__code__ for code in codes))
            self.assertEqual(self.P._code(self.decoder), first)
            self.assertEqual(len(self.policy.leases), count)
            self.assertIsNone(self.P._REQUEST.get()); self.assertIsNone(self.P._WAVE.get())
            self.assertIsNone(self.P._ORDINARY.get())
        owner.close()
        self.assertTrue(all(lease.released for lease in self.policy.leases))
        with owner.activate(): self.assertIsNone(self.P._code(self.decoder))
    def test_foreign_policy_or_thread_never_authorizes_code_inventory_admission(self):
        foreign = type(self.policy)()
        owner = self.owner(foreign)
        with owner.activate(): self.assertIsNone(self.P._code(self.decoder))
        self.assertEqual(foreign.leases, [])
        local = self.owner()
        thread = local.thread
        try:
            local.thread = thread + 1
            with local.activate(): self.assertIsNone(self.P._code(self.decoder))
        finally: local.thread = thread
        self.assertEqual(self.policy.leases, [])
    def test_same_pressure_hook_retires_data_only_metadata_without_any_neural_scope(self):
        owner = self.owner()
        with owner.activate():
            self.assertIsNotNone(self.P._code(self.decoder))
            @self.P.optional_prefix_work
            def borrowed_proof():
                self.assertFalse(self.P.reclaim_optional_prefixes(self.policy))
                self.assertIsNotNone(owner.code_metadata)
            borrowed_proof()
            self.assertIsNone(owner.code_metadata)
        self.assertTrue(all(lease.released for lease in self.policy.leases))
    def test_failed_cleanup_remains_in_actual_policy_custody_until_same_owner_retry(self):
        owner = self.owner()
        with owner.activate(): self.assertIsNotNone(self.P._code(self.decoder))
        metadata, lease = owner.code_metadata, owner.code_metadata.extra_lease
        with patch.object(lease, "release", side_effect=OSError("code-only release ACK lost")):
            with self.assertRaisesRegex(OSError, "ACK lost") as caught: owner.close()
        self.assertIs(caught.exception.retirement_owner, metadata)
        self.assertEqual(self.policy._exact_prefix_code_retirements, [metadata])
        self.assertFalse(lease.released)
        self.owner()  # Constructor retries only the same private metadata custody.
        self.assertTrue(all(item.released for item in self.policy.leases))
        self.assertEqual(self.policy._exact_prefix_code_retirements, [])
    def test_stop_during_data_only_cleanup_keeps_original_policy_custody(self):
        owner = self.owner()
        with owner.activate(): self.assertIsNotNone(self.P._code(self.decoder))
        metadata, lease = owner.code_metadata, owner.code_metadata.extra_lease
        with patch.object(lease, "release", side_effect=InterruptedError("stop code-only cleanup")):
            with self.assertRaisesRegex(InterruptedError, "stop code-only") as caught: owner.close()
        self.assertIs(caught.exception.retirement_owner, metadata)
        self.assertEqual(self.policy._exact_prefix_code_retirements, [metadata])
        self.assertFalse(lease.released)
        self.owner()
        self.assertTrue(all(item.released for item in self.policy.leases))
    def test_actual_standard_plus_loaded_basic_helpers_admits_extra_page_before_inventory_growth(self):
        from . import test_standard_regional as F
        import importlib
        N = F.N
        common = importlib.import_module(F.PACKAGE + ".exact_prefix_reuse")
        for name in ("basic_packed_owner", "basic_gains", "basic_tables", "basic_native_factory"):
            importlib.import_module(F.PACKAGE + "." + name)
        classes = (N.GlobalWorkspace, N.DecoderBlock, N.CausalSelfAttention, N.SwiGLU, N.RMSNorm,
            N.PackedAdaptiveBitLinear, N.PackedAdaptiveTernaryEmbedding, N.RotaryEmbedding)
        nodes = (("", object.__new__(N.OmniDecoder)),) + tuple((str(i), object.__new__(cls)) for i, cls in enumerate(classes))
        owner = common.PrefixCodeMetadataOwner(self.policy)
        try:
            with owner.activate():
                self.assertTrue(owner.instrumentation_clear(nodes, (N.OmniDecoder._generation_step_bounded,),
                    (self.test_actual_standard_plus_loaded_basic_helpers_admits_extra_page_before_inventory_growth.__code__,)))
                self.assertEqual(owner.code_metadata.total_admitted_bytes, 3 * 1024 * 1024)
                self.assertEqual(len(self.policy.leases), 3)
                self.assertTrue(all(lease.size <= 1024 * 1024 for lease in self.policy.leases))
                self.assertIsNone(common._REQUEST.get())
        finally: owner.close()
        self.assertTrue(all(lease.released for lease in self.policy.leases))


if __name__ == "__main__": unittest.main()
