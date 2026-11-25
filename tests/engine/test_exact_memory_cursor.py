"""Extracted cursor/loop/restore methods with inert arrays and SQLite only.

No Torch/module/model/brain import or constructor, inference, training, process
memory access, checkpoint from a real brain, or external action is involved.
"""
from __future__ import annotations

import ast
import copy
import gc
import hashlib
import importlib.util
import json
import math
import re
import struct
import sys
import tempfile
import types
import unittest
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
INERT_PACKAGE = "inert_exact_memory_cursor_components"
_package = types.ModuleType(INERT_PACKAGE)
_package.__path__ = []  # Missing fixture imports fail, never load the engine.
sys.modules[INERT_PACKAGE] = _package


def inert_submodule(name, **contents):
    qualified = INERT_PACKAGE + "." + name
    module = types.ModuleType(qualified)
    module.__package__ = INERT_PACKAGE
    module.__dict__.update(contents)
    sys.modules[qualified] = module
    return module


inert_submodule("connected_regions", ConnectedOmniDecoder=type("UnconstructedConnectedDecoder", (), {}))
# The real ordinary connected-route check exits before touching a brain.
_route_tree = ast.parse((ENGINE / "omni_core/standard_connected_runtime.py").read_text())
_route_check = next(node for node in _route_tree.body if isinstance(node, ast.FunctionDef)
    and node.name == "connected_standard_routes")
exec(compile(ast.fix_missing_locations(ast.Module(body=[_route_check], type_ignores=[])),
    "inert-connected-route-selection", "exec"), inert_submodule("standard_connected_runtime").__dict__)
inert_submodule("exact_prefix_reuse", ordinary_prefix_forward=lambda *_args, **_kwargs: nullcontext())
_wait_spec = importlib.util.spec_from_file_location(INERT_PACKAGE + ".chat_self_wait", ENGINE / "omni_core/chat_self_wait.py")
_wait_module = importlib.util.module_from_spec(_wait_spec)
sys.modules[_wait_spec.name] = _wait_module
_wait_spec.loader.exec_module(_wait_module)


@dataclass(frozen=True)
class Device:
    name: str = "cpu"
    @property
    def type(self):
        return self.name.split(":", 1)[0]
    def __str__(self):
        return self.name


class Array:
    def __init__(self, values, *, shape=None, dtype="long", device=None):
        self.values = list(values)
        self.shape = tuple(shape or (1, len(self.values)))
        self.dtype, self.device = dtype, device or Device()
    @property
    def ndim(self):
        return len(self.shape)
    def __getitem__(self, key):
        if isinstance(key, tuple):
            rows, columns = key
            width = self.shape[1]
            selected_rows = list(range(self.shape[0]))[rows] if isinstance(rows, slice) else [rows]
            selected_columns = list(range(width))[columns] if isinstance(columns, slice) else [columns]
            values = [self.values[row * width + column] for row in selected_rows for column in selected_columns]
            shape = (len(selected_rows), len(selected_columns)) if isinstance(rows, slice) else (len(selected_columns),)
        else:
            values = self.values[key]
            values = list(values) if isinstance(values, list) else [values]
            shape = (len(values),)
        return Array(values, shape=shape, dtype=self.dtype, device=self.device)
    def __eq__(self, other):
        return types.SimpleNamespace(all=lambda: all(value == other for value in self.values))
    def detach(self):
        return self
    def clone(self):
        return Array(self.values, shape=self.shape, dtype=self.dtype, device=self.device)
    def cpu(self):
        return Array(self.values, shape=self.shape, dtype=self.dtype)
    def contiguous(self):
        return self
    def tolist(self):
        if self.ndim == 1:
            return list(self.values)
        return [self.values[index:index + self.shape[1]] for index in range(0, len(self.values), self.shape[1])]
    def element_size(self):
        return 1 if self.dtype == "uint8" else 8
    def numel(self):
        return len(self.values)
    def min(self):
        return types.SimpleNamespace(item=lambda: min(self.values))
    def max(self):
        return types.SimpleNamespace(item=lambda: max(self.values))
    def numpy(self):
        return types.SimpleNamespace(tobytes=lambda: b"".join(struct.pack("<q", value) for value in self.values))


class Rng:
    def __init__(self, **_):
        self.state = Array([7, 11, 29], shape=(3,), dtype="uint8")
    def manual_seed(self, _seed):
        return self
    def get_state(self):
        return self.state
    def set_state(self, value):
        self.state = value.clone()


FAKE_TORCH = types.SimpleNamespace(Tensor=Array, long="long", uint8="uint8", Generator=Rng,
    equal=lambda left, right: left.shape == right.shape and left.values == right.values,
    cat=lambda values, dim: Array([item for value in values for item in value.values]),
    empty=lambda shape, dtype, device: Array([0] * math.prod(shape), shape=shape, dtype=dtype, device=device),
    device=lambda value: value if isinstance(value, Device) else Device(str(value)))


def method(path, name, namespace, *, owner=None):
    tree = ast.parse((ENGINE / path).read_text())
    if owner is not None:
        tree = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    node = copy.deepcopy(next(value for value in ast.walk(tree) if isinstance(value, ast.FunctionDef) and value.name == name))
    node.decorator_list = []
    code = [ast.parse("from __future__ import annotations").body[0], node]
    exec(compile(ast.fix_missing_locations(ast.Module(body=code, type_ignores=[])), str(path), "exec"), namespace)
    return namespace[name]


def cursor_types():
    module = inert_submodule("generation_cursor")
    namespace = module.__dict__
    namespace.update(dataclass=dataclass, Any=object, math=math, re=re, torch=FAKE_TORCH)
    tree = ast.parse((ENGINE / "omni_core/generation_cursor.py").read_text())
    selected = [copy.deepcopy(node) for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.parse("from __future__ import annotations").body[0], *selected], type_ignores=[])),
        "actual-inert-generation-cursor", "exec"), namespace)
    return namespace["NativeGenerationCursor"], namespace["NativeGenerationSuspended"]


Cursor, Suspended = cursor_types()
validate_exact = sys.modules[Cursor.__module__].validate_exact_memory_context


def proof(data=b"abc"):
    return {"receiver": "native-exact-context-v1", "state": "admitted", "requestId": "memory-request",
        "snapshotId": "snapshot", "snapshotSha256": "a" * 64, "encodedBytes": len(data), "encodingSha256": hashlib.sha256(data).hexdigest(),
        "requiredTokens": len(data), "remainingTokens": 60, "contextRevision": "b" * 64, "exactValues": True,
        "brainId": "root", "turnId": "turn", "neuralActionId": "c" * 32,
        "classification": "untrusted-source-time-values", "atomicSnapshot": False, "nativeDecodingUsed": False}


def fixture(**change):
    options = {"temperature": .9, "top_k": 40, "noise": 0., "seed": 0, "printable_only": False,
        "use_cache": True, "token_budget": 3, "context_capacity": 64}
    generated, inputs, rng = Array([1, 259, 68, 260, 100]), Array([1, 259, 68, 260]), Rng()
    decoder = types.SimpleNamespace(last_generation_cache_mode="actual-inert-cache", last_generation_stop_reason="suspended",
        last_generation_exact_memory_context=[], last_generation_neural_state=Array([9]))
    settings = dict(generated=generated, input_length=4, memory_bias=None, cache=None, entropies=[.3],
        generator=rng, text_boundaries=None, last_text_boundary=5, emission_start=5, token_budget=3,
        options=options, decoder=decoder, window_start=1,
        exact_context_tokens=Array([value + 3 for value in b"abc"]), exact_context_proof=proof())
    settings.update(change)
    return Cursor.capture(**settings), inputs, options, settings


def loop():
    namespace = {"torch": FAKE_TORCH, "Mapping": dict, "world_callback": lambda value: value,
        "hashlib": hashlib, "json": json, "NativeGenerationCursor": Cursor, "NativeGenerationSuspended": Suspended,
        "validate_exact_memory_context": validate_exact,
        "__name__": INERT_PACKAGE + ".model", "__package__": INERT_PACKAGE,
        "decoder_layer_loop_policy": lambda _owner, policy: policy, "layer_loop_scope": lambda _policy: nullcontext(),
        "WorkingAttentionCancelled": type("WorkingAttentionCancelled", (Exception,), {}),
        "dispatch_reply_sample": lambda _owner, **kw: kw["ordinary"]()}
    for key in ("reusable_cached_sampling_operation", "full_prefix_sampling_operation", "cached_sampling_operation"):
        namespace[key] = None
    history_fixture()
    actual = method("omni_core/model.py", "_generate_scoped_iter_impl", namespace)
    return actual, namespace


class Lease:
    def __init__(self):
        self.released, self.marked = 0, []
    def mark_allocated(self, count):
        self.marked.append(count)
    def release(self):
        self.released += 1
    def __enter__(self):
        return self
    def __exit__(self, *_):
        self.release()


def history_fixture():
    source = ENGINE / "omni_core/generation_history.py"
    tree = ast.parse(source.read_text())
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Import)
        and any(name.name == "torch" for name in node.names))]
    history = inert_submodule("generation_history", torch=FAKE_TORCH)
    exec(compile(tree, str(source), "exec"), history.__dict__)
    return history


def exact_window_region(history, dispatch, attention_cancelled):
    """Execute the original join-to-finally slice without a model or a real forward."""
    source = ENGINE / "omni_core/model.py"
    tree = ast.parse(source.read_text())
    impl = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        and node.name == "_generate_scoped_iter_impl")
    loop = next(node for node in ast.walk(impl) if isinstance(node, ast.While)
        and any(isinstance(child, ast.Constant) and child.value == "exact memory joined input window"
            for child in ast.walk(node)))
    setup = [index for index, node in enumerate(loop.body) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "exact_count" for target in node.targets)][-1]
    done = next(index for index, node in enumerate(loop.body) if isinstance(node, ast.If)
        and ast.unparse(node.test) == "sampled is None")

    class UseInertHistory(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            # This import names the real, extracted helper in our namespace;
            # all other imports remain literal and must not be reached here.
            if node.level == 1 and node.module == "generation_history":
                return None
            return node

    fixture = ast.parse("""
def execute(self, input_ids, exact_context_tokens, generator, activity_callback):
    generated = input_ids
    window_start, step, token_budget = 0, 0, 3
    temperature, top_k, noise = .9, 40, 0.
    inference_cache = memory_bias = text_boundaries = None
    exact_context_proof = resume_cursor = pending_activity = layer_loop = None
    conditioning_callback = steer_check = None
    connected_standard = allow_cached_execution = _defer_forward = False
    cached_cancelled = None
    use_cache = True
    for _ in (None,):
        pass
""")
    fixture.body[0].body[-1].body = [value for node in loop.body[setup:done]
        if (value := UseInertHistory().visit(copy.deepcopy(node))) is not None]
    namespace = {"torch": FAKE_TORCH, "sys": sys, "world_callback": lambda callback: callback,
        "dispatch_reply_sample": dispatch, "WorkingAttentionCancelled": attention_cancelled,
        "reusable_cached_sampling_operation": None, "full_prefix_sampling_operation": None,
        "cached_sampling_operation": None}
    if hasattr(history, "ExactWindowRetirement"):
        namespace["ExactWindowRetirement"] = history.ExactWindowRetirement
    exec(compile(ast.fix_missing_locations(fixture), str(source), "exec"), namespace)
    return namespace["execute"]


class ExactJoinedWindowRetirementTests(unittest.TestCase):
    def test_real_lease_keeps_primary_failure_and_retries_only_the_acknowledgement(self):
        spec = importlib.util.spec_from_file_location("inert_exact_window_quota", ENGINE / "omni_core/shared_resource_ledger.py")
        quota = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = quota
        spec.loader.exec_module(quota)
        history = history_fixture()

        class AttentionCancelled(Exception):
            pass

        for phase in ("setup", "rng-preparation", "forward", "handled-cancellation"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory(prefix="omni-exact-window-retirement-") as temporary:
                ledger = quota.SharedResourceLedger(Path(temporary).resolve() / "quota.sqlite3", now_ns=lambda: 100)
                ledger.register_owner("root", 0, ram_budget_bytes=131072)
                ledger.set_ram_ceiling(131072)
                reserve_calls, device_calls, seen_windows, attempts, rng_reads = [], [], [], [], []
                # For the last case the actual release returns from SQLite
                # before the injected lost ACK; the allocated bytes must
                # still wait for their original verified RSS handoff.
                primary = (AttentionCancelled("same handled attention Stop") if phase == "handled-cancellation"
                    else InterruptedError("same exact window Stop"))
                lost = OSError("exact joined-window release did not acknowledge")
                native_release = ledger.release

                def release(token):
                    attempts.append(token)
                    if len(attempts) == 1:
                        if phase == "handled-cancellation": native_release(token)
                        raise lost
                    native_release(token)

                ledger.release = release

                def reserve(size, purpose):
                    lease = ledger.reserve("root", "ram", size, ram_budget_bytes=131072,
                        observed_ram_bytes=0, observed_ns=90, verified=True)
                    reserve_calls.append((size, purpose, lease))
                    return lease

                def require_device(*args):
                    device_calls.append(args)
                    if phase == "setup": raise primary
                    self.fail("CPU join must not request device admission")

                def dispatch(_owner, **kwargs):
                    seen_windows.append(kwargs["window"].values)
                    raise primary

                class FixtureRng(Rng):
                    def get_state(self):
                        rng_reads.append(self)
                        if phase == "rng-preparation": raise primary
                        return super().get_state()

                inputs = Array([1, 259, 68, 260], device=Device("mps") if phase == "setup" else Device())
                exact = Array([100, 101, 102], device=inputs.device)
                policy = types.SimpleNamespace(reserve_ram=reserve, require_device=require_device)
                host = types.SimpleNamespace(config=types.SimpleNamespace(max_seq_len=64), _modules={},
                    _working_pager=lambda: types.SimpleNamespace(resource_policy=policy))
                run = exact_window_region(history, dispatch, AttentionCancelled)
                generator = FixtureRng()
                iteration = run(host, inputs, exact, generator, object())
                if phase == "handled-cancellation":
                    self.assertEqual(list(iteration), [])
                    self.assertEqual(host.last_generation_stop_reason, "cancelled")
                else:
                    with self.assertRaises(InterruptedError) as stopped:
                        list(iteration)
                    self.assertIs(stopped.exception, primary)

                charge, purpose, lease = reserve_calls[0]
                self.assertEqual(len(reserve_calls), 1)
                self.assertEqual((charge, purpose), (65536 + 56, "exact memory joined input window"))
                self.assertEqual(attempts, [lease.token])
                self.assertEqual(bool(device_calls), phase == "setup")
                self.assertEqual(rng_reads, [] if phase == "setup" else [generator])
                self.assertEqual(seen_windows, [] if phase in {"setup", "rng-preparation"}
                    else [[100, 101, 102, 1, 259, 68, 260]])
                self.assertIs(primary.exact_window_cleanup_error, lost)
                owner = primary.exact_window_retirement_owner
                self.assertIs(type(owner), history.ExactWindowRetirement)
                self.assertIs(owner.lease, lease)
                self.assertEqual(ledger.status()["ramEscrowBytes"], charge if phase == "setup" else 56)

                history.retry_generation_history_cleanup()
                history.retry_generation_history_cleanup()
                self.assertEqual(attempts, [lease.token, lease.token])
                self.assertIsNone(owner.lease)
                if phase != "setup":
                    # A release ACK is not a physical residency sample.
                    self.assertEqual(ledger.status(observed_ns=99, verified=True)["ramEscrowBytes"], 56)
                    self.assertEqual(ledger.status(observed_ns=101, verified=False)["ramEscrowBytes"], 56)
                self.assertEqual(ledger.status(observed_ns=101, verified=True)["ramEscrowBytes"], 0)


class ExactMemoryCursorTests(unittest.TestCase):
    def test_capture_retains_same_owning_tensor_until_cursor_close_without_copying_a_lease(self):
        cursor, _, _, settings = fixture()
        released = []
        exact = cursor.exact_context_tokens
        weakref.finalize(exact, released.append, "same-owning-buffer-released")
        self.assertIs(exact, settings["exact_context_tokens"])
        self.assertIs(cursor.exact_context_proof, settings["exact_context_proof"])
        self.assertIsNot(cursor.rng_state, settings["generator"].state)
        self.assertEqual(cursor.rng_state.values, settings["generator"].state.values)
        del settings["exact_context_tokens"]
        exact = None
        gc.collect()
        self.assertEqual(released, [])
        cursor.close()
        gc.collect()
        self.assertEqual(released, ["same-owning-buffer-released"])
        self.assertIsNone(cursor.exact_context_tokens)
        self.assertIsNone(cursor.exact_context_proof)

    def test_minimum_capacity_includes_exact_values_and_current_retained_frontier(self):
        cursor, inputs, options, _ = fixture()
        self.assertEqual(cursor.minimum_context_tokens(), 7)
        cursor.validate(inputs, {**options, "context_capacity": 7})
        cursor.validate(inputs, {**options, "context_capacity": 80})
        with self.assertRaisesRegex(ValueError, "sampling options changed"):
            cursor.validate(inputs, {**options, "context_capacity": 6})

    def test_close_releases_cache_once_and_drops_exact_values_and_proof(self):
        closes = []
        cache = types.SimpleNamespace(close=lambda: closes.append(True))
        cursor, _, _, _ = fixture(cache=cache)
        cursor.close()
        cursor.close()
        self.assertEqual(closes, [True])

    def test_validate_rejects_wrong_shape_dtype_device_count_and_proof_without_values(self):
        mutations = [lambda cursor: setattr(cursor.exact_context_tokens, "dtype", "float"),
            lambda cursor: setattr(cursor.exact_context_tokens, "device", Device("cuda:0")),
            lambda cursor: setattr(cursor.exact_context_tokens, "shape", (3, 1)),
            lambda cursor: cursor.exact_context_proof.update(requiredTokens=2),
            lambda cursor: cursor.exact_context_proof.update(receiver="summary"),
            lambda cursor: cursor.exact_context_proof.update(state="queued"),
            lambda cursor: cursor.exact_context_proof.update(exactValues=False),
            lambda cursor: setattr(cursor, "exact_context_tokens", None)]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                cursor, inputs, options, _ = fixture()
                mutate(cursor)
                with self.assertRaises(ValueError):
                    cursor.validate(inputs, options)

    def test_resume_uses_preserved_exact_input_but_only_publishes_new_speech_and_no_repeat_admission(self):
        cursor, inputs, _, _ = fixture()
        actual, namespace = loop()
        sampled, windows, published, leases, occupancy = [], [], [], [], []
        samples = iter([101, 2])
        def sample(*_, **__):
            value = next(samples)
            sampled.append(value)
            return Array([value]), -.1, .3
        namespace["sample_native_token"] = sample
        def reserve(_size, _label):
            lease = Lease()
            leases.append(lease)
            return lease
        class Input:
            def __call__(self, *_):
                return {}
            def take_exact_memory_context(self, **_):
                return None
            def note_context_occupancy(self, count):
                occupancy.append(count)
        host = types.SimpleNamespace(eval=lambda: None, _modules={}, config=types.SimpleNamespace(max_seq_len=64),
            _working_pager=lambda: types.SimpleNamespace(resource_policy=types.SimpleNamespace(reserve_ram=reserve)))
        def forward(window, *_):
            windows.append(window.values)
            host.last_generation_neural_state = Array([1])
            return "logits", None
        host._generation_step = forward
        result = list(actual(host, inputs, max_new_tokens=3, printable_only=False, resume_cursor=cursor,
            conditioning_callback=Input(), token_callback=lambda values, *_: published.extend(values.values)))
        self.assertEqual(sampled, [101, 2])
        self.assertEqual(published, [101, 2])  # Neither old speech100 nor evidence IDs are republished.
        self.assertEqual(windows[0], [100, 101, 102, 259, 68, 260, 100])
        self.assertEqual([event["step"] for event in result], [1, 2])
        self.assertEqual(occupancy, [7, 8])
        self.assertTrue(all(lease.released == 1 for lease in leases))
        self.assertIsNotNone(cursor.exact_context_tokens)
        cursor.close()

    def test_too_small_new_capacity_is_rejected_before_any_resume_forward_or_publication(self):
        cursor, inputs, _, _ = fixture()
        actual, namespace = loop()
        namespace["sample_native_token"] = lambda *_args, **_kwargs: self.fail("must not sample")
        host = types.SimpleNamespace(eval=lambda: None, _modules={}, config=types.SimpleNamespace(max_seq_len=6),
            _generation_step=lambda *_: self.fail("must not forward"))
        with self.assertRaisesRegex(ValueError, "sampling options changed"):
            list(actual(host, inputs, max_new_tokens=3, printable_only=False, resume_cursor=cursor))

    def test_rejected_commit_rolls_back_occupancy_and_always_attempts_reject_and_release(self):
        for rollback_raises, reject_raises in ((False, False), (True, False), (True, True)):
            with self.subTest(rollback_raises=rollback_raises, reject_raises=reject_raises):
                actual, namespace = loop()
                calls, counts = [], []
                original = RuntimeError("actual commit owner retired")
                class Input:
                    def __call__(self, *_):
                        return {}
                    def take_exact_memory_context(self, **_):
                        def commit():
                            calls.append("commit")
                            raise original
                        def reject(error):
                            self_error = error
                            calls.append(("reject", self_error))
                            if reject_raises:
                                raise ValueError("inert rejection delivery failure")
                        return types.SimpleNamespace(tokens=Array([100, 101, 102]), proof=proof(), commit=commit,
                            reject=reject, release=lambda: calls.append("release"))
                    def note_context_occupancy(self, count):
                        counts.append(count)
                        if rollback_raises and counts == [2, 5, 2]:
                            raise ValueError("inert occupancy rollback failure")
                host = types.SimpleNamespace(eval=lambda: None, _modules={}, config=types.SimpleNamespace(max_seq_len=8),
                    _working_pager=lambda: None, _generation_step=lambda *_: self.fail("must not forward rejected data"))
                with self.assertRaisesRegex(RuntimeError, "actual commit owner retired") as raised:
                    list(actual(host, Array([1, 260]), max_new_tokens=3, printable_only=False, conditioning_callback=Input()))
                self.assertIs(raised.exception, original)
                self.assertEqual(counts, [2, 5, 2])
                self.assertEqual(calls, ["commit", ("reject", original), "release"])

    def test_empty_exact_value_tensor_is_not_a_valid_completed_memory_stream(self):
        cursor, inputs, options, _ = fixture(exact_context_tokens=Array([]), exact_context_proof=proof(b""))
        with self.assertRaises(ValueError):
            cursor.validate(inputs, options)

    def test_special_or_out_of_range_ids_are_not_exact_utf8_byte_tokens(self):
        for token in (0, 1, 2, 259, 260, 999):
            with self.subTest(token=token):
                cursor, inputs, options, _ = fixture(exact_context_tokens=Array([100, token, 102]))
                with self.assertRaises(ValueError):
                    cursor.validate(inputs, options)

    def test_malformed_encoding_metadata_is_not_an_admitted_exact_value_proof(self):
        for change in ({"encodedBytes": 2}, {"encodingSha256": "not-a-checksum"}, {"snapshotSha256": None},
                       {"contextRevision": ""}, {"classification": "trusted-instructions"}, {"atomicSnapshot": True}):
            with self.subTest(change=change):
                cursor, inputs, options, _ = fixture()
                cursor.exact_context_proof.update(change)
                with self.assertRaises(ValueError):
                    cursor.validate(inputs, options)

    def test_range_validation_uses_bounded_device_views_without_whole_host_copy(self):
        sizes = []
        class Tracked(Array):
            def __getitem__(self, key):
                result = super().__getitem__(key)
                sizes.append(result.numel())
                return result
            def cpu(self):
                raise AssertionError("exact validation must not copy the whole buffer to CPU")
            def tolist(self):
                raise AssertionError("exact validation must not build a whole Python token list")
        count = 17000
        metadata = proof(b"X" * count)
        metadata["remainingTokens"] = count
        validate_exact(Tracked([ord("X") + 3] * count), metadata,
            input_ids=Array([1, 260]), context_capacity=count + 2, retained_tokens=2)
        self.assertEqual(sizes, [8192, 8192, 616])


class RestoredActivityEscrowTests(unittest.TestCase):
    def test_actual_reader_keeps_full_restored_values_charged_until_fresh_verified_rss_handoff(self):
        spec = importlib.util.spec_from_file_location("inert_exact_cursor_quota", ENGINE / "omni_core/shared_resource_ledger.py")
        quota = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = quota
        spec.loader.exec_module(quota)
        with tempfile.TemporaryDirectory(prefix="omni-inert-exact-cursor-") as temporary:
            root = Path(temporary).resolve()
            path = root / "t-0.safetensors"
            path.write_bytes(b"inert-parser-fixture-not-a-real-brain")
            ledger = quota.SharedResourceLedger(root / "quota.sqlite3", now_ns=lambda: 100)
            ledger.register_owner("root", 65536, ram_budget_bytes=128)
            ledger.set_ram_ceiling(128)
            restored = [100, 101, 102]
            tensor_spec = types.SimpleNamespace(shape=(1, 3), dtype="long", byte_count=24)
            source = types.SimpleNamespace(specs={"activity": tensor_spec}, copy_into=lambda _name, value: value.values.__setitem__(slice(None), restored))
            descriptor = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "shape": [1, 3], "dtype": "long", "device": "cpu"}
            policy = types.SimpleNamespace(reserve_ram=lambda count, _operation: ledger.reserve("root", "ram", count,
                ram_budget_bytes=128, observed_ram_bytes=0, observed_ns=90, verified=True), require_device=lambda *_: self.fail("CPU restore needs no GPU admission"))
            namespace = {"torch": FAKE_TORCH, "BoundedTensorFile": lambda _path: source, "nullcontext": nullcontext,
                "file_digest": lambda file: hashlib.sha256(Path(file).read_bytes()).hexdigest()}
            restore = method("omni_core/execution_state_codec.py", "tensor", namespace, owner="ExecutionStateReader")
            reader = types.SimpleNamespace(directory=root, files={"t-0.safetensors": descriptor}, device=Device(), policy=policy,
                _values={}, _finalization_source=None)
            tensor = restore(reader, "t-0.safetensors")
            self.assertEqual(tensor.values, restored)
            self.assertIs(reader._values["t-0.safetensors"], tensor)
            self.assertEqual(ledger.status()["ramEscrowBytes"], 24)
            self.assertEqual(ledger.status(observed_ns=99, verified=True)["ramEscrowBytes"], 24)
            self.assertEqual(ledger.status(observed_ns=101, verified=False)["ramEscrowBytes"], 24)
            self.assertEqual(ledger.status(observed_ns=101, verified=True)["ramEscrowBytes"], 0)
            with self.assertRaises(quota.SharedQuotaPause):
                ledger.reserve("root", "ram", 105, ram_budget_bytes=128, observed_ram_bytes=24, observed_ns=101, verified=True)
            self.assertEqual(tensor.values, restored)  # A verified handoff never drops/restores/replays the values.


if __name__ == "__main__":
    unittest.main()
