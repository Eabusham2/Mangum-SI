"""Actual tokenizer/scope components; no neural imports or brain construction."""
from __future__ import annotations

import ast
import codecs
import copy
import importlib
from pathlib import Path
import pickle
import sys
import threading
from types import CodeType, FunctionType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_tokenization_component"
package = ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
T = ModuleType(PACKAGE + ".tokenizer")
T.__package__ = PACKAGE
sys.modules[T.__name__] = T
tree = ast.parse((ROOT / "engine/omni_core/tokenizer.py").read_text())
tree.body = [node for node in tree.body if not isinstance(node, ast.Import)
             or not any(name.name == "torch" for name in node.names)]
tree.body.insert(1, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
exec(compile(ast.fix_missing_locations(tree), "actual-stdlib-tokenizer-components", "exec"), T.__dict__)


class ResourcePause(RuntimeError): pass


offload = ModuleType(PACKAGE + ".offload")
offload.NeuralStateResourcePause = ResourcePause
sys.modules[offload.__name__] = offload


class Lease:
    def __init__(self, fail_release=0):
        self.releases, self.fail_release = 0, fail_release
    def release(self):
        self.releases += 1
        if self.releases <= self.fail_release:
            raise OSError("inert ledger retry")
    def mark_allocated(self, *_args):
        raise AssertionError("a future-fill envelope must remain pending")


class Policy:
    def __init__(self, *, refused=False, fail_release=0):
        self.refused, self.fail_release, self.calls, self.leases = refused, fail_release, [], []
    def reserve_ram(self, size, purpose):
        self.calls.append((size, purpose))
        if self.refused:
            raise ResourcePause("inert selected ceiling")
        lease = Lease(self.fail_release)
        self.leases.append(lease)
        return lease


def reference(tokenizer, text, add_bos=False, add_eos=False, max_length=0):
    ids = [tokenizer.bos_id] if add_bos else []
    ids.extend(int(value) + tokenizer.byte_offset for value in text.encode("utf-8"))
    if add_eos: ids.append(tokenizer.eos_id)
    if max_length and len(ids) > max_length:
        ids = ids[:max_length]
        if add_eos: ids[-1] = tokenizer.eos_id
    return ids


class TokenizationReuseTests(unittest.TestCase):
    def scope(self, tokenizer, policy, **options):
        options.setdefault("minimum_characters", 0)
        return T.tokenization_reuse_scope(tokenizer, policy.reserve_ram, owner=options.pop("owner", tokenizer),
            refused=(MemoryError, ResourcePause), **options)

    def test_master_off_does_not_read_or_create_memo_entries(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        setting = importlib.import_module(PACKAGE + ".acceleration")
        text = "Keep original Unicode bytes Ω🧠\n" * 128
        with self.scope(tokenizer, policy) as active:
            tokenizer.encode(text)
            with setting.acceleration_scope(False), self.scope(tokenizer, policy) as refused:
                self.assertIsNone(refused)
                hits = active.hits
                self.assertEqual(tokenizer.encode(text), reference(tokenizer, text))
                self.assertEqual(tokenizer.dialogue(text, complete=False),
                    [tokenizer.bos_id, tokenizer.human_id, *reference(tokenizer, text), tokenizer.brain_id])
                self.assertEqual(active.hits, hits)
        self.assertEqual(len(policy.calls), 1)

    def test_exact_utf8_format_flags_and_truncation_match_existing_reference(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        samples = ("", "ASCII\x00\n", "é中文🧠", "e\u0301", "\ufffd", "\U0010ffff")
        with self.scope(tokenizer, policy) as memo:
            for text in samples:
                for bos in (False, True):
                    for eos in (False, True):
                        for limit in (-100, -2, -1, 0, 1, 2, 7, 100):
                            arguments = dict(add_bos=bos, add_eos=eos, max_length=limit)
                            try:
                                expected = reference(tokenizer, text, **arguments)
                            except Exception as error:
                                with self.assertRaises(type(error)):
                                    tokenizer.encode(text, **arguments)
                            else:
                                self.assertEqual(tokenizer.encode(text, **arguments), expected)
                                self.assertEqual(tokenizer.encode(text, **arguments), expected)
            self.assertGreater(memo.hits, 0)
        self.assertEqual(len(policy.calls), 1)
        self.assertEqual(policy.leases[0].releases, 1)

    def test_hits_return_fresh_lists_and_dialogue_reuses_encoded_payload(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        text = "Retain exact bytes Ω🧠"
        with self.scope(tokenizer, policy) as memo:
            first = tokenizer.encode(text)
            expected = list(first)
            first[:] = [999]
            self.assertEqual(tokenizer.encode(text), expected)
            before = memo.hits
            actual = tokenizer.dialogue(text, text, complete=False)
            self.assertEqual(actual, [tokenizer.bos_id, tokenizer.human_id, *expected, tokenizer.brain_id, *expected])
            self.assertEqual(memo.hits - before, 2)
        self.assertEqual(memo.entries, {})
        self.assertIsNone(memo.owner)
        self.assertIsNone(tokenizer.__dict__["_tokenization_reuse"].get())
        self.assertEqual(tokenizer.encode(text), expected)

    def test_controls_mutation_clears_old_entries(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        with self.scope(tokenizer, policy) as memo:
            tokenizer.encode("old")
            tokenizer.byte_offset = 17
            self.assertEqual(tokenizer.encode("old"), reference(tokenizer, "old"))
            self.assertEqual(len(memo.entries), 1)
            self.assertEqual(memo.hits, 0)

    def test_no_cache_outside_scope_or_across_requests(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        tokenizer.encode("never retained outside a request")
        self.assertNotIn("_tokenization_reuse", tokenizer.__dict__)
        with self.scope(tokenizer, policy) as first:
            tokenizer.encode("one")
        with self.scope(tokenizer, policy) as second:
            tokenizer.encode("one")
            self.assertEqual(second.hits, 0)
        self.assertIsNot(first, second)
        self.assertTrue(first.closed and second.closed)

    def test_copy_and_serialization_never_retain_inputs_or_runtime_leases(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        tokenizer.byte_offset = 17
        with self.scope(tokenizer, policy):
            tokenizer.encode("private payload must not be exported")
            copied = copy.deepcopy(tokenizer)
            encoded = pickle.dumps(tokenizer)
            restored = pickle.loads(encoded)
            self.assertNotIn(b"private payload", encoded)
            for other in (copied, restored):
                self.assertEqual(other.__dict__, {"byte_offset": 17})
                self.assertEqual(other.encode("exact"), reference(tokenizer, "exact"))

    def test_nested_owner_and_tokenizer_isolation(self):
        tokenizer, other, policy = T.ByteTokenizer(), T.ByteTokenizer(), Policy()
        owner, foreign = object(), object()
        with self.scope(tokenizer, policy, owner=owner) as first:
            tokenizer.encode("private")
            with self.scope(tokenizer, policy, owner=owner) as nested:
                self.assertIs(nested, first)
            with self.scope(tokenizer, policy, owner=foreign) as second:
                tokenizer.encode("private")
                self.assertEqual(second.hits, 0)
                self.assertIsNot(first, second)
            with self.scope(other, policy, owner=owner) as third:
                other.encode("private")
                self.assertEqual(third.hits, 0)
            tokenizer.encode("private")
            self.assertEqual(first.hits, 1)

    def test_same_tokenizer_concurrent_threads_have_separate_inputs(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        outcomes, barrier = [], threading.Barrier(2)
        def run(text):
            with self.scope(tokenizer, policy, owner=object()) as memo:
                tokenizer.encode(text)
                barrier.wait(timeout=5)
                tokenizer.encode(text)
                outcomes.append((memo.hits, tuple(memo.entries)))
        threads = [threading.Thread(target=run, args=(text,)) for text in ("private A", "private B")]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(sorted((hits, len(keys)) for hits, keys in outcomes), [(1, 1), (1, 1)])
        self.assertNotEqual(outcomes[0][1], outcomes[1][1])

    def test_bounded_lru_and_oversized_input_fallback_never_truncate(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        with self.scope(tokenizer, policy, maximum_bytes=64 * 1024) as memo:
            for index in range(30): tokenizer.encode("entry " + str(index))
            self.assertLessEqual(len(memo.entries), T._REUSE_ENTRIES)
            self.assertLessEqual(memo.used + 4096, memo.maximum_bytes)
            text = "🧠" * 30_000
            self.assertEqual(tokenizer.encode(text), reference(tokenizer, text))
            self.assertNotIn((text, False, False, 0), memo.entries)
        self.assertEqual(len(policy.calls), 1)

    def test_refused_optional_reservation_keeps_ordinary_output(self):
        tokenizer, policy = T.ByteTokenizer(), Policy(refused=True)
        with self.scope(tokenizer, policy) as memo:
            for _ in range(3): self.assertEqual(tokenizer.encode("complete text"), reference(tokenizer, "complete text"))
            self.assertTrue(memo.disabled)
            self.assertEqual(memo.entries, {})
        self.assertEqual(len(policy.calls), 1)

    def test_exception_clears_input_and_releases_pending_envelope(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with self.scope(tokenizer, policy) as memo:
                tokenizer.encode("input must not survive Stop")
                raise RuntimeError("stop")
        self.assertEqual(memo.entries, {})
        self.assertIsNone(tokenizer.__dict__["_tokenization_reuse"].get())
        self.assertEqual(policy.leases[0].releases, 1)

    def test_cleanup_failure_preserves_only_lease_for_next_scope_retry(self):
        tokenizer, policy = T.ByteTokenizer(), Policy(fail_release=1)
        with self.scope(tokenizer, policy) as memo:
            tokenizer.encode("sensitive input")
        self.assertEqual(memo.entries, {})
        self.assertIsNone(memo.tokenizer)
        lease = policy.leases[0]
        self.assertEqual(tokenizer.__dict__["_tokenization_reuse_retired_leases"], [lease])
        with self.scope(tokenizer, Policy()): pass
        self.assertEqual(lease.releases, 2)
        self.assertEqual(tokenizer.__dict__["_tokenization_reuse_retired_leases"], [])

    def test_noncanonical_values_keep_original_behavior_without_caching(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        class CustomText(str):
            def encode(self, *_args): return b"custom"
        with self.scope(tokenizer, policy) as memo:
            custom = CustomText("different")
            self.assertEqual(tokenizer.encode(custom), reference(tokenizer, custom))
            self.assertEqual(tokenizer.encode("hi", add_bos=1, max_length=True), reference(tokenizer, "hi", add_bos=1, max_length=True))
            self.assertEqual(memo.entries, {})
            with self.assertRaises(UnicodeEncodeError): tokenizer.encode("\ud800")

    def test_request_decorator_covers_real_call_and_generator_cleanup(self):
        brain = SimpleNamespace(tokenizer=T.ByteTokenizer(), resource_policy=Policy())
        seen = []
        repeated = "same" * (T._REUSE_MIN_CHARACTERS // 4 + 1)
        @T.request_tokenization
        def call(owner):
            owner.tokenizer.encode(repeated)
            owner.tokenizer.encode(repeated)
            seen.append(owner.tokenizer.__dict__["_tokenization_reuse"].get())
            return "ordinary result"
        self.assertEqual(call(brain), "ordinary result")
        self.assertEqual(seen[0].hits, 1)
        self.assertTrue(seen[0].closed)
        @T.request_tokenization
        def stream(owner):
            owner.tokenizer.encode("streamed" * 32)
            yield owner.tokenizer.__dict__["_tokenization_reuse"].get()
            raise AssertionError("the caller closes before this body")
        iterator = stream(brain)
        memo = next(iterator)
        self.assertFalse(memo.closed)
        iterator.close()
        self.assertTrue(memo.closed)
        self.assertEqual(memo.entries, {})

    def test_default_short_input_bypass_performs_no_cache_admission(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        with T.tokenization_reuse_scope(tokenizer, policy.reserve_ram, owner=tokenizer) as memo:
            for _ in range(3): self.assertEqual(tokenizer.encode("hi"), reference(tokenizer, "hi"))
            self.assertEqual(memo.entries, {})
            self.assertEqual(memo.hits, 0)
        self.assertEqual(policy.calls, [])

    def test_default_retention_threshold_skips_short_work_but_explicit_zero_still_reuses(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        with T.tokenization_reuse_scope(tokenizer, policy.reserve_ram, owner=tokenizer) as memo:
            for _ in range(2):
                self.assertEqual(tokenizer.encode("x" * 128), [123] * 128)
            self.assertEqual(memo.entries, {})
            self.assertEqual(memo.hits, 0)
            self.assertEqual(memo.misses, 0)
        self.assertEqual(policy.calls, [])
        with self.scope(tokenizer, policy) as memo:
            tokenizer.encode("x" * 128)
            tokenizer.encode("x" * 128)
            self.assertEqual(memo.hits, 1)

    def test_actual_chat_and_resume_entries_are_wired_without_model_import(self):
        tree = ast.parse((ROOT / "engine/omni_core/brain.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        for name in ("chat", "resume_chat"):
            method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
            self.assertIn("request_tokenization", [item.id for item in method.decorator_list if isinstance(item, ast.Name)])


class ColdByteMappingTests(unittest.TestCase):
    def test_fixed_codec_and_full_long_utf8_flags_truncation_and_error_equivalence(self):
        tokenizer = T.ByteTokenizer()
        self.assertEqual(T._COLD_BYTE_IDS, tuple(range(3, 259)))
        self.assertIs(type(T._COLD_BYTE_IDS), tuple)
        self.assertTrue(T._cold_byte_mapping(tokenizer, False, False, 0))
        samples = ("x" * 127, "x" * 128, "x" * T._COLD_MIN_CHARACTERS, "é中文🧠" * 600, "e\u0301\0\n" * 100,
            "\U0010ffff" * 129, "x" * 128 + "\ud800")
        for text in samples:
            for bos in (False, True, 1):
                for eos in (False, True, 1):
                    for limit in (-1000, -2, -1, 0, 1, 2, 128, 10 ** 30):
                        with self.subTest(characters=len(text), bos=bos, eos=eos, limit=limit):
                            try:
                                expected = reference(tokenizer, text, bos, eos, limit)
                            except Exception as error:
                                with self.assertRaises(type(error)) as actual:
                                    tokenizer.encode(text, bos, eos, limit)
                                self.assertEqual(actual.exception.args, error.args)
                            else:
                                self.assertEqual(tokenizer.encode(text, bos, eos, limit), expected)

    def test_nonbuiltin_flags_and_controls_do_not_qualify(self):
        tokenizer = T.ByteTokenizer()
        self.assertFalse(T._cold_byte_mapping(tokenizer, 1, False, 0))
        self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, True))
        tokenizer.byte_offset = 17
        self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
        self.assertEqual(tokenizer.encode("x" * 128), [ord("x") + 17] * 128)
        calls = []
        class Offset(int):
            def __radd__(self, value):
                calls.append(value)
                return value + int(self)
        tokenizer.byte_offset = Offset(3)
        self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
        self.assertEqual(tokenizer.encode("x" * 128), [ord("x") + 3] * 128)
        self.assertEqual(calls, [ord("x")] * 128)

    def test_custom_byte_descriptor_keeps_its_exact_per_byte_reads(self):
        tokenizer, reads = T.ByteTokenizer(), []
        class Offset:
            def __get__(self, instance, owner):
                reads.append(instance)
                return 3 + len(reads)
        with patch.object(T.ByteTokenizer, "byte_offset", Offset()):
            self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
            actual = tokenizer.encode("x" * 128)
        self.assertEqual(actual, [ord("x") + 3 + index for index in range(1, 129)])
        self.assertEqual(reads, [tokenizer] * 128)

    def test_subclasses_and_custom_text_encoders_keep_literal_out_of_codec_values(self):
        class Child(T.ByteTokenizer):
            byte_offset = 9
        class Text(str):
            def encode(self, *_args):
                return [0, 255, 300]
        child = Child()
        self.assertFalse(T._cold_byte_mapping(child, False, False, 0))
        self.assertEqual(child.encode("x" * 128), [ord("x") + 9] * 128)
        self.assertEqual(T.ByteTokenizer().encode(Text("x" * 1000)), [3, 258, 303])

    def test_changed_class_method_code_or_defaults_never_qualify(self):
        tokenizer = T.ByteTokenizer()
        with patch.object(T.ByteTokenizer, "decode", lambda *_args: "changed"):
            self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
            self.assertEqual(tokenizer.encode("x" * 128), [ord("x") + 3] * 128)
        method = T.ByteTokenizer.decode
        def changed(self, ids, skip_special=True):
            return "changed"
        original_code = method.__code__
        try:
            method.__code__ = changed.__code__
            self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
            self.assertEqual(tokenizer.encode("x" * 128), [ord("x") + 3] * 128)
        finally:
            method.__code__ = original_code
        original_defaults = method.__defaults__
        try:
            method.__defaults__ = (False,)
            self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
        finally:
            method.__defaults__ = original_defaults
        self.assertTrue(T._cold_byte_mapping(tokenizer, False, False, 0))

    def test_custom_attribute_access_keeps_literal_read_order(self):
        tokenizer, reads = T.ByteTokenizer(), []
        def observe(self, name):
            reads.append(name)
            return object.__getattribute__(self, name)
        with patch.object(T.ByteTokenizer, "__getattribute__", observe, create=True):
            actual = tokenizer.encode("x" * 128)
        self.assertEqual(actual, [ord("x") + 3] * 128)
        self.assertEqual(reads, ["encode"] + ["byte_offset"] * 128)

    def test_replaced_builtin_bindings_do_not_gain_extra_callbacks(self):
        tokenizer, reads = T.ByteTokenizer(), []
        def integer(value):
            reads.append(value)
            return int(value) + 1
        with patch.object(T, "int", integer, create=True):
            self.assertEqual(tokenizer.encode("x" * 128), [ord("x") + 4] * 128)
        self.assertEqual(reads, [ord("x")] * 128)
        reads.clear()
        def length(value):
            reads.append(value)
            return len(value)
        with patch.object(T, "len", length, create=True):
            self.assertEqual(tokenizer.encode("x" * 128), [ord("x") + 3] * 128)
        self.assertEqual(reads, [])  # Ordinary max_length=0 performs no len callback.

    def test_replaced_private_guard_or_codec_keeps_the_literal_path(self):
        tokenizer = T.ByteTokenizer()
        text = "x" * T._COLD_MIN_CHARACTERS
        def unexpected(*_args):
            raise AssertionError("a replaced mapping primitive must not run")
        for name, value in (("_COLD_MAP", unexpected), ("_COLD_BYTE_GET", unexpected),
                ("_COLD_BYTE_IDS", tuple(range(256))), ("_cold_byte_mapping", unexpected)):
            with self.subTest(binding=name), patch.object(T, name, value):
                self.assertEqual(tokenizer.encode(text), [ord("x") + 3] * len(text))
        method = T._cold_byte_mapping
        original_code = method.__code__
        try:
            method.__code__ = unexpected.__code__
            self.assertEqual(tokenizer.encode(text), [ord("x") + 3] * len(text))
        finally:
            method.__code__ = original_code

    def test_custom_boolean_flag_is_only_called_at_ordinary_control_points(self):
        calls = []
        class Flag:
            def __bool__(self):
                calls.append("bos")
                return True
        self.assertEqual(T.ByteTokenizer().encode("x" * 128, add_bos=Flag()), [1] + [ord("x") + 3] * 128)
        self.assertEqual(calls, ["bos"])


class FormatterCallbackRegressionTests(unittest.TestCase):
    def scope(self, tokenizer, policy):
        return T.tokenization_reuse_scope(tokenizer, policy.reserve_ram, owner=tokenizer,
            minimum_characters=0, refused=(MemoryError, ResourcePause))

    def test_custom_attribute_entry_and_scope_do_not_read_instance_dictionary(self):
        tokenizer, reads, policy = T.ByteTokenizer(), [], Policy()
        def observe(self, name):
            reads.append(name)
            if name == "__dict__":
                object.__setattr__(self, "byte_offset", 9)
            return object.__getattribute__(self, name)
        with patch.object(T.ByteTokenizer, "__getattribute__", observe, create=True):
            self.assertEqual(tokenizer.encode("x"), [123])
            with self.scope(tokenizer, policy) as memo:
                self.assertIsNone(memo)
                self.assertEqual(tokenizer.encode("x"), [123])
        self.assertNotIn("__dict__", reads)
        self.assertEqual(policy.calls, [])

    def test_instance_dictionary_subclass_get_is_not_used_by_encode_dialogue_or_scope(self):
        tokenizer, calls, policy = T.ByteTokenizer(), [], Policy()
        class Dictionary(dict):
            def get(self, *_args, **_kwargs):
                calls.append("get")
                tokenizer.byte_offset = 9
                return None
        tokenizer.__dict__ = Dictionary()
        self.assertEqual(tokenizer.encode("x"), [123])
        self.assertEqual(tokenizer.dialogue("x", ""), [1, 259, 123, 260, 2])
        with self.scope(tokenizer, policy) as memo:
            self.assertIsNone(memo)
        self.assertEqual(calls, [])
        self.assertEqual(policy.calls, [])

    def test_strict_handler_control_change_is_seen_after_exactly_one_utf8_encode(self):
        prior, tokenizer, calls = codecs.lookup_error("strict"), T.ByteTokenizer(), []
        def handler(error):
            calls.append(error)
            tokenizer.byte_offset = 9
            return "?", error.end
        try:
            codecs.register_error("strict", handler)
            actual = tokenizer.encode("x" * T._COLD_MIN_CHARACTERS + "\ud800")
        finally:
            codecs.register_error("strict", prior)
        self.assertEqual(actual, [129] * T._COLD_MIN_CHARACTERS + [72])
        self.assertEqual(len(calls), 1)

    def test_nondeterministic_strict_handler_text_never_becomes_a_memo_hit(self):
        prior, tokenizer, policy, calls = codecs.lookup_error("strict"), T.ByteTokenizer(), Policy(), []
        def handler(error):
            calls.append(error)
            return ("A" if len(calls) % 2 else "B"), error.end
        try:
            codecs.register_error("strict", handler)
            with self.scope(tokenizer, policy) as memo:
                self.assertEqual(tokenizer.encode("\ud800" * 128), [68])
                self.assertEqual(tokenizer.encode("\ud800" * 128), [69])
                self.assertEqual(memo.hits, 0)
                self.assertEqual(memo.entries, {})
        finally:
            codecs.register_error("strict", prior)
        self.assertEqual(len(calls), 2)
        self.assertEqual(policy.calls, [])

    def test_warm_memo_refuses_replaced_len_before_extra_length_callbacks(self):
        tokenizer, policy, calls = T.ByteTokenizer(), Policy(), []
        with self.scope(tokenizer, policy) as memo:
            self.assertEqual(len(tokenizer.encode("x" * 200, max_length=100)), 100)
            def changed(value):
                calls.append(type(value))
                return len(value) - 100 if type(value) is list else len(value)
            with patch.object(T, "len", changed, create=True):
                self.assertEqual(len(tokenizer.encode("x" * 200, max_length=100)), 200)
            self.assertEqual(memo.hits, 0)
        self.assertEqual(calls, [list])

    def test_warm_memo_refuses_raw_control_descriptor_before_its_first_read(self):
        tokenizer, policy, calls = T.ByteTokenizer(), Policy(), []
        with self.scope(tokenizer, policy) as memo:
            tokenizer.encode("xxx")
            class Offset:
                def __get__(self, instance, owner):
                    calls.append(instance)
                    return 3 if len(calls) == 1 else 9
            with patch.object(T.ByteTokenizer, "byte_offset", Offset()):
                self.assertEqual(tokenizer.encode("xxx"), [123, 129, 129])
            self.assertEqual(memo.hits, 0)
        self.assertEqual(len(calls), 3)

    def test_dialogue_does_not_delegate_to_replaced_class_or_instance_encode(self):
        tokenizer, policy, calls = T.ByteTokenizer(), Policy(), []
        with self.scope(tokenizer, policy):
            def replaced(*_args, **_kwargs):
                calls.append(1)
                return [99]
            with patch.object(T.ByteTokenizer, "encode", replaced):
                self.assertEqual(tokenizer.dialogue("x", ""), [1, 259, 123, 260, 2])
            tokenizer.encode = replaced
            try:
                self.assertEqual(tokenizer.dialogue("x", ""), [1, 259, 123, 260, 2])
            finally:
                del tokenizer.encode
            with patch.object(T, "_ENCODE_METHOD", replaced):
                self.assertEqual(tokenizer.dialogue("x", ""), [1, 259, 123, 260, 2])
        self.assertEqual(calls, [])

    def test_profile_callback_at_utf8_or_extend_keeps_literal_live_controls_even_after_warmup(self):
        literal = FunctionType(reference.__code__, T.__dict__, "literal_formatter", reference.__defaults__)
        for target in ("encode", "extend"):
            results = []
            for actual in (False, True):
                tokenizer, policy, calls = T.ByteTokenizer(), Policy(), []
                with self.scope(tokenizer, policy) as memo:
                    tokenizer.encode("x" * 128)
                    def profiler(frame, event, function):
                        if event == "c_call" and getattr(function, "__name__", "") == target:
                            owner = getattr(function, "__self__", None)
                            if (target == "encode" and type(owner) is str) or (target == "extend" and type(owner) is list):
                                calls.append(target)
                                tokenizer.byte_offset = 9
                    prior = sys.getprofile()
                    try:
                        sys.setprofile(profiler)
                        result = tokenizer.encode("x" * 128) if actual else literal(tokenizer, "x" * 128)
                    finally:
                        sys.setprofile(prior)
                    results.append(result)
                    self.assertEqual(memo.hits, 0)
                self.assertEqual(calls, [target])
            self.assertEqual(results, [[129] * 128, [129] * 128])

    def test_active_trace_refuses_memo_and_cold_shortcuts(self):
        tokenizer, policy = T.ByteTokenizer(), Policy()
        with self.scope(tokenizer, policy) as memo:
            tokenizer.encode("x" * 128)
            def tracer(frame, event, value):
                return tracer
            prior = sys.gettrace()
            try:
                sys.settrace(tracer)
                self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
                self.assertEqual(tokenizer.encode("x" * 128), [123] * 128)
            finally:
                sys.settrace(prior)
            self.assertEqual(memo.hits, 0)

    def test_release_and_reaper_stop_preserve_real_lease_and_reraise(self):
        tokenizer, attempts = T.ByteTokenizer(), []
        def release():
            attempts.append(1)
            if len(attempts) < 3:
                raise InterruptedError("injected Stop")
        lease = SimpleNamespace(release=release)
        with self.assertRaisesRegex(InterruptedError, "injected Stop"):
            with T.tokenization_reuse_scope(tokenizer, lambda *_args: lease, owner=tokenizer, minimum_characters=0) as memo:
                tokenizer.encode("entry")
        self.assertTrue(memo.closed)
        self.assertEqual(memo.entries, {})
        self.assertIsNone(memo.state)
        self.assertEqual(tokenizer.__dict__["_tokenization_reuse_retired_leases"], [lease])
        with self.assertRaisesRegex(InterruptedError, "injected Stop"):
            with self.scope(tokenizer, Policy()):
                self.fail("reaper Stop must not admit a new scope")
        self.assertEqual(tokenizer.__dict__["_tokenization_reuse_retired_leases"], [lease])
        with self.scope(tokenizer, Policy()):
            pass
        self.assertEqual(tokenizer.__dict__["_tokenization_reuse_retired_leases"], [])
        self.assertEqual(len(attempts), 3)

    @unittest.skipUnless(hasattr(sys, "monitoring"), "PEP669 requires Python 3.12+")
    def test_monitoring_call_and_freed_local_generator_masks_refuse_reuse(self):
        monitoring = sys.monitoring
        tool = next((value for value in range(6) if monitoring.get_tool(value) is None), None)
        if tool is None:
            self.skipTest("no free official monitoring tool slot")
        tokenizer, policy, calls = T.ByteTokenizer(), Policy(), []
        text = "x" * 128
        local_code = next(value for value in T.ByteTokenizer.encode.__code__.co_consts if type(value) is CodeType and value.co_name == "<genexpr>")
        with self.scope(tokenizer, policy) as memo:
            tokenizer.encode(text)
            monitoring.use_tool_id(tool, "omni-tokenizer-component")
            try:
                def callback(code, offset, function, argument):
                    if getattr(function, "__name__", "") == "encode" and (argument is text or getattr(function, "__self__", None) is text):
                        calls.append(1)
                        tokenizer.byte_offset = 9
                monitoring.register_callback(tool, monitoring.events.CALL, callback)
                monitoring.set_events(tool, monitoring.events.CALL)
                self.assertEqual(tokenizer.encode(text), [129] * 128)
                monitoring.set_events(tool, 0)
                self.assertEqual(calls, [1])
                self.assertEqual(memo.hits, 0)
                tokenizer.byte_offset = 3
                monitoring.set_local_events(tool, local_code, monitoring.events.CALL)
                monitoring.free_tool_id(tool)
                self.assertFalse(T._cold_byte_mapping(tokenizer, False, False, 0))
                self.assertEqual(tokenizer.encode(text), [123] * 128)
                self.assertEqual(memo.hits, 0)
                monitoring.use_tool_id(tool, "omni-tokenizer-component-cleanup")
            finally:
                if monitoring.get_tool(tool) is None:
                    monitoring.use_tool_id(tool, "omni-tokenizer-component-cleanup")
                monitoring.set_events(tool, 0)
                monitoring.set_local_events(tool, local_code, 0)
                monitoring.register_callback(tool, monitoring.events.CALL, None)
                monitoring.free_tool_id(tool)


if __name__ == "__main__": unittest.main()
