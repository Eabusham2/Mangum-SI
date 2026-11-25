"""Real policy/SQLite code-only catalog; no Brain/Decoder construction."""
from contextlib import contextmanager
import ast
import gc
import importlib
from pathlib import Path
import tempfile
import threading
import types
import weakref
import unittest
from unittest.mock import patch

from . import test_standard_regional as F

C = importlib.import_module(F.PACKAGE + ".exact_prefix_reuse")
O = importlib.import_module(F.PACKAGE + ".offload")
L = importlib.import_module(F.PACKAGE + ".shared_resource_ledger")


class PolicyCodeCatalogCases(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="omni-policy-code-only-")
        root = Path(self.directory.name)
        self.ledger = L.SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _pid: True)
        reading = O.ResourceReading(16 * O.GIB, 12 * O.GIB, O.MIB, 100 * O.GIB, 90 * O.GIB)
        self.policy = O.ResourcePolicy(root, execution_device="cpu", reading_provider=lambda: reading,
            shared_resource_owner_id="code-only", shared_storage_pool_bytes=16 * O.MIB, shared_ledger=self.ledger)
        self.owners = []
    def tearDown(self):
        for owner in self.owners: owner.close()
        C.retire_policy_code_metadata(self.policy)
        self.directory.cleanup()
    def query(self, owner, function=None):
        function = O._mac_process_memory if function is None else function
        with owner.activate():
            return owner.instrumentation_clear((), (function,), (function.__code__,))
    def owner(self):
        owner = C.PrefixCodeMetadataOwner(self.policy); self.owners.append(owner)
        return owner
    def parked(self):
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        first.close(); self.assertIs(self.policy._exact_prefix_code_catalog, metadata)
        self.assertTrue(metadata.parked)
        return metadata
    def test_same_policy_reuses_original_lease_objects_not_request_authority(self):
        metadata = self.parked()
        self.assertTrue(all(entry.weak_codes and all(type(value) is weakref.ReferenceType for value in entry.codes)
            and all(type(record[1]) is weakref.ReferenceType for record in entry.functions)
            and entry._parking_audited[0] is entry.codes and entry._parking_audited[1] is entry.functions
            for entry in metadata.cache.values()))
        leases = metadata.lease, metadata.extra_lease
        second = self.owner()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("warm catalog cannot mint another escrow")):
            self.assertTrue(self.query(second))
        self.assertIs(second.code_metadata, metadata)
        self.assertEqual((metadata.lease, metadata.extra_lease), leases)
        self.assertIsNone(C._REQUEST.get()); self.assertIsNone(C._WAVE.get()); self.assertIsNone(C._ORDINARY.get())
        second.close()
    def test_full_native_operator_code_catalog_is_parkable_without_constructing_a_decoder(self):
        N = F.N
        classes = (N.GlobalWorkspace, N.DecoderBlock, N.CausalSelfAttention, N.SwiGLU, N.RMSNorm,
            N.PackedAdaptiveBitLinear, N.PackedAdaptiveTernaryEmbedding, N.RotaryEmbedding)
        nodes = (("", object.__new__(N.OmniDecoder)),) + tuple((str(index), object.__new__(kind))
            for index, kind in enumerate(classes))
        first = self.owner()
        with first.activate(): self.assertTrue(first.instrumentation_clear(nodes,
            (N.OmniDecoder._generation_step_bounded,), (N.OmniDecoder._generation_step_bounded.__code__,)))
        metadata = first.code_metadata
        first.close()
        self.assertIs(self.policy._exact_prefix_code_catalog, metadata)
        second = self.owner()
        with second.activate(): self.assertTrue(second.instrumentation_clear(nodes,
            (N.OmniDecoder._generation_step_bounded,), (N.OmniDecoder._generation_step_bounded.__code__,)))
        self.assertIs(second.code_metadata, metadata)

    def test_cleanup_definitions_are_witnessed_before_first_capture(self):
        P = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        R = importlib.import_module(F.PACKAGE + ".cached_activity_snapshot")
        H = importlib.import_module(F.PACKAGE + ".generation_history")
        for helper in (R.retire_activity_siblings, H.GenerationHistoryCustodyError.__init__, H._HistoryPromise.close):
            with self.subTest(helper=helper.__qualname__):
                self.assertTrue(C.canonical_pure_function(helper))
                code = helper.__code__
                try:
                    helper.__code__ = code.replace(co_name="changed_retirement")
                    self.assertFalse(C.canonical_pure_function(helper))
                    with self.assertRaisesRegex(ValueError, "lacks its original native definition"):
                        P._Closure().function(helper, deep=False)
                finally:
                    helper.__code__ = code

    def test_relative_or_traversal_code_filenames_are_not_source_root_proof(self):
        P = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        original = O._parse_mac_process_footprint
        paths = ("omni_core/offload.py", str(Path(O.__file__).parent / ".." / "omni_core" / "offload.py"),
            str(Path(O.__file__).parent / "invalid\0offload.py"))
        for path in paths:
            with self.subTest(filename=path):
                code = original.__code__.replace(co_filename=path)
                function = types.FunctionType(code, vars(O), original.__name__, original.__defaults__)
                entry = P._Closure()
                entry.function(function, deep=False); entry.compact()
                self.assertTrue(entry.current())
                self.assertFalse(entry.parking_safe())
    def test_live_checkout_is_exclusive_and_same_ident_different_thread_is_not_owner(self):
        first, second = self.owner(), self.owner()
        self.assertTrue(self.query(first))
        self.assertFalse(self.query(second)); self.assertIsNone(second.code_metadata)
        metadata = first.code_metadata; first.close()
        other = threading.Thread()
        thread_ref = metadata.thread_owner
        try:
            metadata.thread_owner = weakref.ref(other)  # Ident unchanged: weak actual Thread still must match.
            self.assertFalse(self.query(second))
        finally: metadata.thread_owner = thread_ref
        self.assertTrue(self.query(second))
    def test_unknown_thread_query_or_collected_original_thread_keeps_ordinary(self):
        metadata = self.parked(); second = self.owner()
        with patch.object(threading, "current_thread", lambda: None):
            self.assertFalse(self.query(second))
        other = threading.Thread(); metadata.thread_owner = weakref.ref(other)
        other = None; gc.collect()
        self.assertIsNone(metadata.thread_owner())
        self.assertFalse(self.query(second))
        self.assertTrue(C.retire_policy_code_metadata(self.policy))
    def test_custom_strong_type_fallback_is_rejected_without_value_callbacks(self):
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        entry = next(iter(metadata.cache.values()))
        effects = []
        class Meta(type):
            def __hash__(self): effects.append("hash"); return 1
            def __eq__(self, _other): effects.append("eq"); return False
        class Slot(metaclass=Meta): __slots__ = ()
        value = Slot()
        with patch.dict(O.__dict__, {"_code_catalog_opaque_test": value}):
            entry.lookups += ((weakref.ref(O._mac_process_memory), "global", "_code_catalog_opaque_test", (Slot, id(value))),)
            first.close()
        self.assertEqual(effects, [])
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        self.assertIsNone(metadata.lease)
    def test_fresh_callback_queries_still_decline_on_a_warm_catalog(self):
        import sys
        metadata = self.parked(); second = self.owner()
        previous = sys.getprofile()
        try:
            sys.setprofile(lambda *_args: None)
            self.assertFalse(self.query(second))
        finally: sys.setprofile(previous)
        self.assertIs(second.code_metadata, metadata)
        self.assertTrue(self.query(second)); second.close()
    def test_changed_live_source_is_not_dropped_and_reblessed_on_next_request(self):
        metadata = self.parked()
        original = O._mac_process_memory.__code__
        second = self.owner()
        try:
            O._mac_process_memory.__code__ = original.replace()
            self.assertFalse(self.query(second))
            self.assertTrue(self.policy._exact_prefix_code_catalog_poisoned)
        finally: O._mac_process_memory.__code__ = original
        self.assertFalse(self.query(second))
        C.retire_policy_code_metadata(self.policy)
        self.assertIsNone(metadata.lease)
    def test_holder_inputs_frames_decoder_cue_and_default_objects_are_not_retained(self):
        class Sentinel: pass
        first = self.owner()
        values = [Sentinel() for _ in range(6)]
        refs = [weakref.ref(value) for value in values]
        for field, value in zip(("request", "frame", "decoder", "input", "cue", "learned"), values): setattr(first, field, value)
        value = None
        self.assertTrue(self.query(first))
        first.close()
        self.assertTrue(self.policy._exact_prefix_code_catalog.parked)
        self.owners.remove(first); first = None; values = None
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))
        # Default/cell identity retention is independently a data-only code
        # primitive. Do not alter a real native parser then demand permission
        # to treat its changed defaults as original pure math.
        P = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        default = Sentinel(); default_ref = weakref.ref(default)
        def inert(value=default): return value
        entry = P._Closure(native_packages=())
        entry.add(inert, deep=False); entry.build(); entry.compact()
        self.assertTrue(entry.weaken_for_parking())
        inert.__defaults__ = None
        default = None; gc.collect()
        self.assertIsNone(default_ref())
        self.assertFalse(entry.current())
    def test_pre_capture_native_helper_constant_patch_is_refused_without_registry_edits(self):
        N = F.N
        classes = (N.GlobalWorkspace, N.DecoderBlock, N.CausalSelfAttention, N.SwiGLU, N.RMSNorm,
            N.PackedAdaptiveBitLinear, N.PackedAdaptiveTernaryEmbedding, N.RotaryEmbedding)
        nodes = (("", object.__new__(N.OmniDecoder)),) + tuple((str(index), object.__new__(kind))
            for index, kind in enumerate(classes))
        helper, original = N._quantize_activation_int8, N._quantize_activation_int8.__code__
        personal_text = "private user data appended before the first inventory " * 128
        injected = original.replace(co_consts=original.co_consts + (personal_text,))
        injected_ref = weakref.ref(injected)
        first = self.owner()
        self.assertTrue(C.canonical_pure_function(helper))
        try:
            helper.__code__ = injected
            self.assertFalse(C.canonical_pure_function(helper))
            with first.activate(): self.assertFalse(first.instrumentation_clear(nodes,
                (N.OmniDecoder._generation_step_bounded,), (N.OmniDecoder._generation_step_bounded.__code__,)))
            metadata = first.code_metadata
            first.close()
            self.assertIsNone(self.policy._exact_prefix_code_catalog)
            self.assertIsNone(metadata.lease)
        finally: helper.__code__ = original
        injected = personal_text = None; gc.collect()
        self.assertIsNone(injected_ref())
    def test_metadata_only_weak_conversion_keeps_no_restored_code_constants(self):
        P = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        # Identity/retention primitive only: no ResourcePolicy, native purity
        # registration, Brain/request, feature lookup or neural permission.
        def inert(value): return value
        original = inert.__code__
        personal_text = "private constant in an inert metadata-only function " * 128
        injected = original.replace(co_consts=original.co_consts + (personal_text,))
        injected_ref = weakref.ref(injected)
        try:
            inert.__code__ = injected
            entry = P._Closure(native_packages=())
            entry.add(inert, deep=False); entry.build(); entry.compact()
            self.assertTrue(entry.current())
            self.assertTrue(entry.weaken_for_parking())
            self.assertTrue(entry.weak_codes)
            self.assertTrue(all(type(value) is weakref.ReferenceType for value in entry.codes))
            self.assertTrue(all(type(record[1]) is weakref.ReferenceType for record in entry.functions))
            self.assertIsNone(entry._parking_audited)  # Conversion cannot mint an unaudited origin proof.
        finally: inert.__code__ = original
        injected = personal_text = None; gc.collect()
        self.assertIsNone(injected_ref())
        self.assertFalse(entry.current())
    def test_parking_conversion_allocation_failure_retires_original_lease(self):
        P = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        raw = metadata.extra_lease._lease
        with patch.object(raw, "release", wraps=raw.release) as released, \
                patch.object(P._Closure, "weaken_for_parking", side_effect=MemoryError("weak code conversion refused")) as conversion:
            first.close()
        self.assertEqual(conversion.call_count, 1)
        self.assertEqual(released.call_count, 1)
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        self.assertIsNone(metadata.lease)
        with self.ledger._transaction() as database:
            row = database.execute("SELECT state FROM leases WHERE token=?", (raw.token,)).fetchone()
        # Existing committed-RAM custody may await its fresh residency sample;
        # optional retirement cannot fabricate a pending/free SQL state.
        self.assertTrue(row is None or row == ("allocated",))
    def test_weak_conversion_cannot_exceed_its_existing_admitted_graph_headroom(self):
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        entry = next(iter(metadata.cache.values()))
        entry.remaining = 0
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("no new hidden catalog allowance")):
            first.close()
        self.assertFalse(entry.weak_codes)
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        self.assertIsNone(metadata.lease)
    def test_parking_conversion_stop_keeps_stop_and_original_failed_ack_custody(self):
        P = importlib.import_module(F.PACKAGE + ".prefix_code_closure")
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        raw = metadata.extra_lease._lease
        release, stop = raw.release, InterruptedError("weak code conversion Stop")
        def failed(): raise OSError("conversion cleanup ACK lost")
        raw.release = failed
        try:
            with patch.object(P._Closure, "weaken_for_parking", side_effect=stop) as conversion:
                with self.assertRaises(InterruptedError) as caught: first.close()
            self.assertEqual(conversion.call_count, 1)
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.retirement_owner, metadata)
            self.assertIs(self.policy._exact_prefix_code_retirements[0].extra_lease._lease, raw)
            self.assertIsNone(self.policy._exact_prefix_code_catalog)
        finally: raw.release = release
        self.assertTrue(C.retire_policy_code_metadata(self.policy))
    def test_body_stop_at_owner_close_is_not_replaced_by_failed_release_ack(self):
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        raw = metadata.extra_lease._lease
        release, stop = raw.release, InterruptedError("body Stop before metadata close")
        def failed(): raise OSError("body Stop cleanup ACK lost")
        raw.release = failed
        try:
            with self.assertRaises(InterruptedError) as caught:
                try: raise stop
                finally: first.close()
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.retirement_owner, metadata)
            self.assertIs(self.policy._exact_prefix_code_retirements[0].extra_lease._lease, raw)
            self.assertIsNone(self.policy._exact_prefix_code_catalog)
        finally: raw.release = release
        self.assertTrue(C.retire_policy_code_metadata(self.policy))
    def test_opaque_code_constants_and_status_values_keep_transient_close(self):
        class Sentinel: pass
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        marker = Sentinel(); ref = weakref.ref(marker)
        entry = next(iter(metadata.cache.values()))
        entry.codes = entry.codes + (O._mac_process_memory.__code__.replace(co_consts=(marker,)),)
        first.close()
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        marker = entry = None; gc.collect(); self.assertIsNone(ref())
        second = self.owner(); self.assertTrue(self.query(second)); metadata = second.code_metadata
        metadata.lease.status["opaque"] = Sentinel()
        second.close()
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        self.assertIsNone(metadata.lease)
    def test_opaque_constant_and_status_metaclass_equality_is_never_called(self):
        effects = []
        class Meta(type):
            def __eq__(self, _other): effects.append("eq"); return False
            def __hash__(self): effects.append("hash"); return 1
        class Opaque(metaclass=Meta): pass
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        entry = next(iter(metadata.cache.values()))
        entry.codes += (O._mac_process_memory.__code__.replace(co_consts=(Opaque(),)),)
        first.close()
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        second = self.owner(); self.assertTrue(self.query(second)); metadata = second.code_metadata
        metadata.lease.status["opaque"] = Opaque()
        second.close()
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        self.assertEqual(effects, [])
    def test_idle_pressure_retirement_works_without_request_and_ack_failure_keeps_same_owner(self):
        metadata = self.parked(); raw = metadata.extra_lease._lease
        release = raw.release
        def failed(): raise OSError("parked catalog release ACK lost")
        raw.release = failed
        try:
            with self.assertRaisesRegex(OSError, "ACK lost") as caught: C.reclaim_optional_prefixes(self.policy)
            self.assertIs(caught.exception.retirement_owner, metadata)
            self.assertIs(self.policy._exact_prefix_code_retirements[0], metadata)
            self.assertIs(metadata.extra_lease._lease, raw)
        finally: raw.release = release
        self.assertTrue(C.retire_policy_code_metadata(self.policy))
        self.assertEqual(self.policy._exact_prefix_code_retirements, [])
        self.assertIsNone(metadata.lease)
    def test_idle_retirement_stop_retains_original_policy_lease_until_same_ack(self):
        metadata = self.parked(); actual = metadata.extra_lease._lease
        release, stop = actual.release, InterruptedError("parked metadata Stop")
        def stopped(): raise stop
        actual.release = stopped
        try:
            with self.assertRaises(InterruptedError) as caught: C.retire_policy_code_metadata(self.policy)
            self.assertIs(caught.exception, stop)
            self.assertIs(stop.retirement_owner, metadata)
            self.assertIs(self.policy._exact_prefix_code_retirements[0].extra_lease._lease, actual)
        finally: actual.release = release
        self.assertTrue(C.retire_policy_code_metadata(self.policy))
        self.assertEqual(self.policy._exact_prefix_code_retirements, [])
    def test_normal_request_entry_does_not_retire_parked_code_but_explicit_boundary_does(self):
        from types import SimpleNamespace
        metadata = self.parked()
        # This inert owner is used ONLY for the existing retirement hook;
        # no neural request, decoder invocation or input authority is issued.
        owner = SimpleNamespace(resource_policy=self.policy)
        C.retire_exact_prefixes(owner, persistent=False, code_metadata=False)
        self.assertIs(self.policy._exact_prefix_code_catalog, metadata)
        C.retire_exact_prefixes(owner, persistent=False)
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        self.assertIsNone(metadata.lease)
    def test_same_thread_policy_replacement_retires_live_code_borrow_not_neural_work(self):
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        self.assertTrue(C.retire_policy_code_metadata(self.policy, require_retired=True))
        self.assertIsNone(first.code_metadata); self.assertIsNone(metadata.lease)
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
    def test_catalog_type_checks_and_parking_do_not_invoke_factories_or_ledger_property(self):
        first = self.owner(); self.assertTrue(self.query(first)); metadata = first.code_metadata
        with patch.object(threading, "RLock", side_effect=AssertionError("no new lock factory")), \
                patch.object(O.ResourcePolicy, "shared_ledger", property(lambda _self: self.fail("no ledger getter while parking"))):
            first.close()
        self.assertIs(self.policy._exact_prefix_code_catalog, metadata)
        original = O.ResourcePolicy
        class Replacement(original): pass
        with patch.object(O, "ResourcePolicy", Replacement):
            custom = object.__new__(Replacement)
            self.assertIsNone(C._policy_code_fields(custom))
            self.assertIsNotNone(C._policy_code_fields(self.policy))
    def test_admission_callback_code_inventory_does_not_invoke_opaque_class_metadata(self):
        effects = []
        class Opaque:
            @property
            def __class__(self): effects.append("class"); return staticmethod
        class Facade: opaque = Opaque()
        self.assertEqual(C._owner_callback_codes((Facade(),)), ())
        self.assertEqual(effects, [])
    def test_other_thread_code_borrow_marks_retirement_without_a_new_repartition_pause(self):
        ready, finish = threading.Event(), threading.Event()
        errors = []
        def worker():
            try:
                owner = C.PrefixCodeMetadataOwner(self.policy)
                with owner.activate():
                    if not self.query(owner): raise AssertionError("worker code inventory did not qualify")
                    ready.set()
                    if not finish.wait(10): raise AssertionError("policy boundary did not release worker")
                    if self.query(owner): raise AssertionError("retirement-pending code must not be reused")
                owner.close()
            except BaseException as error: errors.append(error); ready.set()
        thread = threading.Thread(target=worker); thread.start()
        try:
            self.assertTrue(ready.wait(10))
            self.assertEqual(errors, [])
            metadata = self.policy._exact_prefix_code_catalog
            self.assertFalse(C.retire_policy_code_metadata(self.policy, require_retired=True))
            self.assertTrue(metadata.retire_pending)
            self.assertIsNotNone(metadata.lease)  # Real original custody until worker leaves proof.
        finally:
            finish.set(); thread.join(10)
        self.assertFalse(thread.is_alive()); self.assertEqual(errors, [])
        self.assertIsNone(self.policy._exact_prefix_code_catalog)
        self.assertIsNone(metadata.lease)
    def test_existing_lifecycle_joins_retire_before_forget_and_policy_replacement(self):
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root / "engine/omni_core/brain.py").read_text())
        brain = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        for name in ("close", "_clear_recent_dialogue"):
            method = next(node for node in brain.body if isinstance(node, ast.FunctionDef) and node.name == name)
            self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "retire_exact_prefixes" for node in ast.walk(method)))
        method = next(node for node in brain.body if isinstance(node, ast.FunctionDef) and node.name == "update_config")
        retire = [node.lineno for node in ast.walk(method) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "retire_policy_code_metadata"]
        replace = [node.lineno for node in ast.walk(method) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Attribute) and target.attr == "resource_policy" for target in node.targets)]
        self.assertTrue(retire and replace and min(retire) < min(replace))


if __name__ == "__main__": unittest.main()
