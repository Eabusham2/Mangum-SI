"""The actual token loop and cursor over inert, stdlib-only sample fixtures."""
from __future__ import annotations

import ast
import importlib
import math
import sys
import types
import unittest
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch


CORE = Path(__file__).resolve().parents[2] / "engine" / "omni_core"
PACKAGE = "_omni_ponder_token_frontier_fixture"
CPU = types.SimpleNamespace(type="cpu")


def load_declarations(filename, names, **namespace):
    path = CORE / filename
    source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [next(node for node in ast.walk(source) if getattr(node, "name", None) == name) for name in names]
    for node in nodes:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = []  # No autograd or neural model in this fixture.
    tree = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], *nodes], type_ignores=[])
    namespace.update(__name__=__name__, __package__=PACKAGE)
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace


class Tokens:
    device, dtype, ndim = CPU, "long", 2

    def __init__(self, values):
        self.values = tuple(values)
        self.shape = (1, len(self.values))

    def __getitem__(self, key): return Tokens(self.values[key[1]])
    def __iter__(self): return iter((self,))
    def __eq__(self, value): return types.SimpleNamespace(all=lambda: all(token == value for token in self.values))
    def detach(self): return Tokens(self.values)
    def cpu(self): return self
    def reshape(self, *_): return self
    def tolist(self): return list(self.values)
    def min(self): return min(self.values)


@dataclass(frozen=True)
class RngState:
    offset: int
    dtype, device, ndim, shape = "uint8", CPU, 1, (1,)

    def clone(self): return RngState(self.offset)


class ScriptedGenerator:
    def __init__(self, *, device): self.offset = 0
    def manual_seed(self, seed): self.offset = seed
    def get_state(self): return RngState(self.offset)
    def set_state(self, state): self.offset = state.offset


def concatenate(values, *, dim):
    assert dim == 1
    return Tokens(token for part in values for token in part.values)


class PrefixCallback:
    def __init__(self, *, pause_at=None, error=None):
        self.bound, self.received, self.calls = None, [], []
        self.pause_at, self.error = pause_at, error

    def bind_best_work_ponder_prefix(self, generated, emission_start, input_length, step):
        if self.bound is not None:
            raise AssertionError("previous prefix was retained")
        self.bound = (generated, emission_start, input_length, step)

    def clear_best_work_ponder_prefix(self):
        self.bound = None

    def __call__(self, _hidden, step, _entropy):
        self.calls.append(step)
        self.received.append(self.bound)
        if step == self.pause_at:
            raise self.error


class BestWorkPonderTokenFrontierTests(unittest.TestCase):
    def setUp(self):
        package = types.ModuleType(PACKAGE)
        package.__path__ = [str(CORE)]
        connected = types.ModuleType(PACKAGE + ".standard_connected_runtime")
        connected.connected_standard_routes = lambda _host: ()
        modules = patch.dict(sys.modules, {PACKAGE: package, connected.__name__: connected})
        modules.start()
        self.addCleanup(modules.stop)
        boundary = importlib.import_module(PACKAGE + ".utf8_text_boundary").Utf8TextBoundary
        self.pause = importlib.import_module(PACKAGE + ".ponder_frontier").NativeActivitySuspended
        barrier = importlib.import_module(PACKAGE + ".whole_path_scheduler").world_effect_barrier
        wrap = load_declarations("reply_execution_planner.py", ("_WorldCallback", "world_callback"),
            world_effect_barrier=barrier)["world_callback"]
        fake_torch = types.SimpleNamespace(Tensor=(Tokens, RngState), Generator=ScriptedGenerator, long="long", uint8="uint8",
            cat=concatenate, equal=lambda a, b: a.values == b.values)
        cursor = load_declarations("generation_cursor.py", ("NativeGenerationSuspended", "NativeGenerationCursor"),
            torch=fake_torch, dataclass=dataclass, math=math, Utf8TextBoundary=boundary)
        self.suspended = cursor["NativeGenerationSuspended"]
        self.input_ids = Tokens([1, 259, 260])
        self.forwards, self.draws = [], []
        script = (68, 198, 172, 2)  # A, both UTF-8 bytes of é, EOS.

        def forward(window, _bias):
            self.forwards.append(window.values)
            return script[len(self.forwards) - 1], object()

        def sample(logits, generator, **_options):
            self.draws.append(generator.offset)
            generator.offset += 1
            return Tokens([logits]), -.1, .3

        self.host = types.SimpleNamespace(eval=lambda: None, config=types.SimpleNamespace(max_seq_len=8),
            _modules={}, _isolated_generation_logits=forward)
        self.loop = load_declarations("model.py", ("_generate_scoped_iter_impl",), torch=fake_torch,
            Mapping=Mapping, world_callback=wrap, Utf8TextBoundary=boundary, NativeActivitySuspended=self.pause,
            NativeGenerationSuspended=self.suspended, NativeGenerationCursor=cursor["NativeGenerationCursor"],
            layer_loop_scope=nullcontext, decoder_layer_loop_policy=lambda _host, loop: loop,
            sample_native_token=sample, dispatch_reply_sample=lambda _host, **kw: kw["ordinary"](),
            WorkingAttentionCancelled=type("WorkingAttentionCancelled", (Exception,), {}),
            cached_sampling_operation=None, reusable_cached_sampling_operation=None,
            full_prefix_sampling_operation=None)["_generate_scoped_iter_impl"]

    def generate(self, callback, *, cursor=None, publish=None):
        stream = self.loop(self.host, self.input_ids, seed=7, use_cache=False, max_new_tokens=8,
            activity_callback=callback, token_callback=publish, resume_cursor=cursor)
        while True:
            try:
                next(stream)
            except StopIteration as stopped:
                return stopped.value

    def test_prefix_is_borrowed_before_publication_and_cleared_before_emitting(self):
        callback, emitted = PrefixCallback(), []

        def publish(tokens, step, _entropy):
            self.assertIsNone(callback.bound)
            emitted.append((tokens.values, step))

        generated, entropies = self.generate(callback, publish=publish)
        self.assertEqual(callback.calls, [0, 1, 2, 3])
        self.assertTrue(all(item is not None for item in callback.received))
        self.assertIs(callback.received[0][0], self.input_ids)
        self.assertEqual([(tensor.values, start, size, step) for tensor, start, size, step in callback.received], [
            ((1, 259, 260), 3, 3, 0), ((1, 259, 260, 68), 4, 3, 1),
            ((1, 259, 260, 68, 198), 4, 3, 2), ((1, 259, 260, 68, 198, 172), 6, 3, 3)])
        self.assertEqual(emitted, [((68,), 0), ((198, 172), 2), ((2,), 3)])
        self.assertEqual(generated.values, (1, 259, 260, 68, 198, 172, 2))
        self.assertEqual(entropies, [.3] * 4)
        self.assertIsNone(callback.bound)

    def test_resumed_pending_activity_borrows_the_cursor_history_without_resampling(self):
        initial, emitted = PrefixCallback(pause_at=2, error=self.pause()), []

        def publish(tokens, step, _entropy):
            emitted.append((tokens.values, step))

        with self.assertRaises(self.suspended) as paused:
            self.generate(initial, publish=publish)
        cursor = paused.exception.cursor
        self.assertIsNone(initial.bound)
        self.assertEqual(emitted, [((68,), 0)])
        self.assertEqual(cursor.pending_activity["token"].values, (172,))
        original_history = cursor.generated
        resumed = PrefixCallback()
        self.generate(resumed, cursor=cursor, publish=publish)
        self.assertEqual(resumed.calls, [2, 3])
        self.assertIsNotNone(resumed.received[0])
        self.assertIs(resumed.received[0][0], original_history)
        self.assertEqual(resumed.received[0][1:], (4, 3, 2))
        self.assertIsNone(resumed.bound)
        self.assertEqual(emitted, [((68,), 0), ((198, 172), 2), ((2,), 3)])
        self.assertEqual(len(self.forwards), 4)
        self.assertEqual(self.draws, [7, 8, 9, 10])

    def test_callback_error_releases_borrowed_history_before_propagating(self):
        error = RuntimeError("inert callback failure")
        callback = PrefixCallback(pause_at=0, error=error)
        with self.assertRaises(RuntimeError) as raised:
            self.generate(callback, publish=lambda *_: self.fail("sample escaped callback failure"))
        self.assertIs(raised.exception, error)
        self.assertIsNotNone(callback.received[0])
        self.assertIsNone(callback.bound)

    def test_legacy_activity_callback_needs_no_prefix_protocol(self):
        seen = []
        result, _ = self.generate(lambda _hidden, step, entropy: seen.append((step, entropy)))
        self.assertEqual(seen, [(0, .3), (1, .3), (2, .3), (3, .3)])
        self.assertEqual(result.values, (1, 259, 260, 68, 198, 172, 2))


if __name__ == "__main__":
    unittest.main()
