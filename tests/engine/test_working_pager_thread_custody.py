"""Extract pager synchronization/control with inert pages; no neural imports."""
from __future__ import annotations

import ast
import copy
import contextvars
import functools
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
SOURCE = (CORE / "working_attention_paging.py").read_text()
TREE = ast.parse(SOURCE)
namespace = {"contextmanager": contextmanager, "functools": functools,
    "_ACTIVE_PAGER": contextvars.ContextVar("inert-current-pager", default=None),
    "_ACTIVE_CANCELLATION": contextvars.ContextVar("inert-current-cancellation", default=None),
    "WorkingAttentionCancelled": type("WorkingAttentionCancelled", (RuntimeError,), {})}


def extract(name):
    node = copy.deepcopy(next(value for value in ast.walk(TREE) if isinstance(value, ast.FunctionDef) and value.name == name))
    tree = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "inert-working-pager-control", "exec"), namespace)
    return namespace[name]


extract("_pager_state_guard")


class Pager:
    def __init__(self):
        self._state_lock = threading.RLock()
        self._closed = self._closing = False
        self._migration_pins = set()
        self._fixed_write_pins = set()
        self._cancelled = None
        self._metrics = {"cancellationChecks": 0, "largestPrefillBlockTokens": 0, "processedPrefillTokens": 0}
        self._pages = {"shared": SimpleNamespace(references=1, unlink_confirmed=False, retiring=False)}
    check_cancelled = extract("check_cancelled")
    activate = extract("activate")
    retain_page = extract("retain_page")
    release_page = extract("release_page")
    note_prefill = extract("note_prefill")


class PagerThreadCustodyTests(unittest.TestCase):
    def test_concurrent_activation_has_distinct_cancellation_and_no_shared_swap(self):
        pager = Pager(); barrier = threading.Barrier(2)
        first_stopped, second_stopped = threading.Event(), threading.Event()
        def run(index):
            event = first_stopped if index == 0 else second_stopped
            with pager.activate(event.is_set):
                barrier.wait(timeout=2)
                if index == 0: first_stopped.set()
                barrier.wait(timeout=2)
                if index == 0:
                    with self.assertRaises(namespace["WorkingAttentionCancelled"]): pager.check_cancelled()
                else: pager.check_cancelled()
                self.assertIs(namespace["_ACTIVE_PAGER"].get(), pager)
                self.assertIsNone(pager._cancelled)
            self.assertIsNone(namespace["_ACTIVE_PAGER"].get())
            self.assertIsNone(namespace["_ACTIVE_CANCELLATION"].get())
        with ThreadPoolExecutor(max_workers=2) as pool: list(pool.map(run, (0, 1)))
    def test_nested_scopes_inherit_only_their_current_owner(self):
        first, other = Pager(), Pager()
        stop = threading.Event()
        with first.activate(stop.is_set):
            with first.activate():
                stop.set()
                with self.assertRaises(namespace["WorkingAttentionCancelled"]): first.check_cancelled()
            with other.activate(): other.check_cancelled()
            with self.assertRaises(namespace["WorkingAttentionCancelled"]): first.check_cancelled()
        first.check_cancelled()
    def test_baseexception_restores_control_scope_without_clearing_stop(self):
        pager = Pager(); stop = threading.Event()
        class Stopped(BaseException): pass
        with self.assertRaises(Stopped):
            with pager.activate(stop.is_set):
                stop.set()
                raise Stopped()
        self.assertTrue(stop.is_set())
        self.assertIsNone(namespace["_ACTIVE_CANCELLATION"].get())
        pager.check_cancelled()
    def test_page_references_and_counts_are_atomic_under_real_thread_contention(self):
        pager = Pager()
        def run(_index):
            for _ in range(500):
                pager.retain_page("shared")
                pager.note_prefill(1)
                pager.release_page("shared")
        with ThreadPoolExecutor(max_workers=4) as pool: list(pool.map(run, range(4)))
        self.assertEqual(pager._pages["shared"].references, 1)
        self.assertEqual(pager._metrics["processedPrefillTokens"], 2000)
        self.assertEqual(pager._metrics["largestPrefillBlockTokens"], 1)
    def test_guard_is_reentrant_but_does_not_wrap_activation_lifetime(self):
        pager = Pager()
        with pager._state_lock:
            pager.retain_page("shared"); pager.release_page("shared")
        completed = threading.Event()
        with pager.activate():
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(lambda: (pager.note_prefill(1), completed.set()))
                self.assertTrue(completed.wait(2)); future.result()
    def test_admission_page_ownership_and_close_entrypoints_are_guarded(self):
        cls = next(node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == "WorkingAttentionPager")
        methods = {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}
        for name in ("status", "configure_retained_context_pools", "retained_pool_policy", "reclaim_device",
            "admit_compute", "reserve_owned_spill", "save_page", "read_page", "read_page_range", "retain_page", "release_page", "close", "save_activation", "note_prefill"):
            with self.subTest(name=name): self.assertIn("_pager_state_guard", [ast.unparse(value) for value in methods[name].decorator_list])
        self.assertNotIn("_pager_state_guard", [ast.unparse(value) for value in methods["activate"].decorator_list])
        self.assertNotIn("self._cancelled =", ast.get_source_segment(SOURCE, methods["activate"]))
    def test_closed_owner_fails_before_an_external_callback(self):
        pager = Pager(); pager._closed = True
        pager._cancelled = lambda: self.fail("retired pager called a world callback")
        with self.assertRaisesRegex(RuntimeError, "closed"): pager.check_cancelled()


if __name__ == "__main__": unittest.main()
