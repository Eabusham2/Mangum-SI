"""Extracted cleanup/lock methods only: no Torch, model or checkpoint imports.

Default checks CURRENT product source. OMNI_PAGER_CLOSE_PROPOSAL=1 overlays the
review patch in memory only; a pass in that mode is NOT current-source proof.
"""
import ast
import copy
import functools
import os
import re
import sys
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGER = "engine/omni_core/working_attention_paging.py"
FORWARD = "engine/omni_core/generation_forward.py"
PROPOSED = os.environ.get("OMNI_PAGER_CLOSE_PROPOSAL") == "1"
MODE = "PROPOSED IN-MEMORY PATCH (not product source)" if PROPOSED else "CURRENT PRODUCT SOURCE"


def proposed_sources():
    """Apply exact unified hunks to strings, never to workspace files."""
    patch = (ROOT / "work/pager-close-retry.patch").read_text(encoding="utf-8").splitlines()
    result = {}
    index = 0
    while index < len(patch):
        if not patch[index].startswith("+++ b/"):
            index += 1
            continue
        path = patch[index][6:]
        original = (ROOT / path).read_text(encoding="utf-8").splitlines()
        output, consumed = [], 0
        index += 1
        while index < len(patch) and not patch[index].startswith("diff --git "):
            match = re.fullmatch(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@", patch[index])
            if match is None:
                raise AssertionError("unexpected proposed patch header: " + patch[index])
            start, count = int(match[1]) - 1, int(match[2])
            if start < consumed:
                raise AssertionError("overlapping proposed patch hunks")
            output.extend(original[consumed:start])
            consumed, observed_old, observed_new = start, 0, 0
            index += 1
            while index < len(patch) and not patch[index].startswith(("@@ ", "diff --git ")):
                line = patch[index]
                if not line or line[0] not in " +-":
                    raise AssertionError("invalid proposed hunk line")
                if line[0] in " -":
                    if consumed >= len(original) or original[consumed] != line[1:]:
                        raise AssertionError("proposal is stale for %s:%d; rerun current-source mode after application" % (path, consumed + 1))
                    consumed += 1
                    observed_old += 1
                if line[0] in " +":
                    output.append(line[1:])
                    observed_new += 1
                index += 1
            if observed_old != count or observed_new != int(match[4]):
                raise AssertionError("proposed hunk line counts differ")
        output.extend(original[consumed:])
        result[path] = "\n".join(output) + "\n"
    return result


SOURCES = proposed_sources() if PROPOSED else {}


def source(path):
    return SOURCES.get(path) or (ROOT / path).read_text(encoding="utf-8")


def extracted(path, owner_name, method_name):
    """Compile only the named method and its ordinary locking decorator."""
    tree = ast.parse(source(path), filename=path)
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner_name)
    method = next((node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == method_name), None)
    if method is None:
        raise AssertionError("%s lacks %s.%s in %s" % (MODE, owner_name, method_name, path))
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    if method.decorator_list:
        guard = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_pager_state_guard")
        body.append(copy.deepcopy(guard))
    body.append(copy.deepcopy(method))
    namespace = {"functools": functools}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), path, "exec"), namespace)
    return namespace[method_name]


class FailingPath:
    def __init__(self, failures=0):
        self.failures, self.present, self.attempts, self.removals = failures, True, 0, 0

    def unlink(self, missing_ok=False):
        self.attempts += 1
        if self.failures:
            self.failures -= 1
            raise OSError("synthetic unlink refusal")
        if self.present:
            self.present = False
            self.removals += 1


class FailingLease:
    def __init__(self, failures=0):
        self.failures, self.attempts, self.releases = failures, 0, 0

    def release(self):
        self.attempts += 1
        if self.failures:
            self.failures -= 1
            raise OSError("synthetic quota refusal")
        if not self.releases:
            self.releases += 1


class FakePager:
    release_page = extracted(PAGER, "WorkingAttentionPager", "release_page")

    def __init__(self, pages):
        self._pages, self._state_lock = pages, threading.RLock()
        self._spill_bytes = sum(page.size for page in pages.values() if page.path is not None)
        self._allocated_spill_bytes = sum(page.allocated_size for page in pages.values() if page.path is not None)
        self._writes_since_policy = self._allocated_spill_bytes
        self.forgotten = []

    def _forget_resident(self, page):
        self.forgotten.append(page.identifier)


def page(identifier, references=1, *, unlink_failures=0, quota_failures=0):
    return types.SimpleNamespace(identifier=identifier, references=references, size=4, allocated_size=4096,
        tensor=None, path=FailingPath(unlink_failures), quota_lease=FailingLease(quota_failures))


def holder(kind, pager, pages, lease=None):
    value = types.SimpleNamespace(pager=pager, pages=list(pages), _closed=False,
        _fork_meta_lease=lease, ends=list(range(1, len(pages) + 1)), _restore_image=object())
    value.close = types.MethodType(extracted(PAGER, kind, "close"), value)
    return value


class TrackedLock:
    def __init__(self):
        self.lock, self.local = threading.RLock(), threading.local()

    def __enter__(self):
        self.lock.acquire()
        self.local.depth = getattr(self.local, "depth", 0) + 1

    def __exit__(self, *_):
        self.local.depth -= 1
        self.lock.release()

    def held(self):
        return getattr(self.local, "depth", 0) > 0


class LockedMetrics(dict):
    def __init__(self, lock):
        super().__init__(largestQueryTileTokens=0, largestKeyTileTokens=0, largestScoreElements=0)
        self.lock = lock

    def __getitem__(self, key):
        if not self.lock.held():
            raise AssertionError("shared max metric read outside pager lock")
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        if not self.lock.held():
            raise AssertionError("shared max metric write outside pager lock")
        return super().__setitem__(key, value)


class PagerCloseRetryContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\nCleanup contract mode: " + MODE, flush=True)

    def test_final_reference_quota_failure_keeps_page_and_counts_retryable(self):
        value = page("only", quota_failures=1)
        lease = value.quota_lease
        pager = FakePager({"only": value})
        with self.assertRaisesRegex(OSError, "quota refusal"):
            pager.release_page("only")
        self.assertIn("only", pager._pages)
        self.assertEqual((pager._spill_bytes, pager._allocated_spill_bytes, pager._writes_since_policy), (4, 4096, 4096))
        self.assertEqual(pager.forgotten, [])
        self.assertFalse(value.path.present)
        pager.release_page("only")
        self.assertNotIn("only", pager._pages)
        self.assertEqual((pager._spill_bytes, pager._allocated_spill_bytes, pager._writes_since_policy), (0, 0, 0))
        self.assertEqual((lease.attempts, lease.releases, value.path.removals), (2, 1, 1))
        self.assertEqual(pager.forgotten, ["only"])

    def test_final_reference_unlink_failure_never_releases_quota_early(self):
        value = page("only", unlink_failures=1)
        lease = value.quota_lease
        pager = FakePager({"only": value})
        with self.assertRaisesRegex(OSError, "unlink refusal"):
            pager.release_page("only")
        self.assertEqual(lease.attempts, 0)
        self.assertIn("only", pager._pages)
        pager.release_page("only")
        pager.release_page("only")
        self.assertEqual((lease.releases, value.path.removals, len(pager.forgotten)), (1, 1, 1))

    def check_partial_close(self, kind):
        for failure in ("unlink", "quota"):
            with self.subTest(kind=kind, failure=failure):
                shared = page("shared", references=2)
                unique = page("unique", unlink_failures=int(failure == "unlink"), quota_failures=int(failure == "quota"))
                pager = FakePager({"shared": shared, "unique": unique})
                fork = holder(kind, pager, ["shared", "unique"])
                sibling = holder(kind, pager, ["shared"])
                with self.assertRaisesRegex(OSError, "synthetic"):
                    fork.close()
                self.assertFalse(fork._closed)
                self.assertEqual(fork.pages, ["unique"], "successfully released references must not remain retry operands")
                self.assertEqual(shared.references, 1)
                fork.close()
                self.assertTrue(fork._closed)
                self.assertIn("shared", pager._pages, "retry must preserve the sibling's live page")
                self.assertTrue(shared.path.present)
                self.assertEqual(shared.references, 1)
                sibling.close()
                self.assertEqual(shared.path.removals, 1)
                self.assertEqual(pager._pages, {})
                self.assertEqual(pager._allocated_spill_bytes, 0)

    def test_sequence_partial_failure_preserves_sibling_references(self):
        self.check_partial_close("PagedTensorSequence")

    def test_saved_activity_partial_failure_preserves_sibling_references(self):
        self.check_partial_close("SavedActivityTensor")

    def check_metadata_retry(self, kind):
        value = page("only")
        pager = FakePager({"only": value})
        lease = FailingLease(1)
        owner = holder(kind, pager, ["only"], lease)
        with self.assertRaisesRegex(OSError, "quota refusal"):
            owner.close()
        self.assertFalse(owner._closed)
        self.assertEqual(owner.pages, [])
        owner.close()
        owner.close()
        self.assertTrue(owner._closed)
        self.assertIsNone(owner._fork_meta_lease)
        self.assertEqual((lease.attempts, lease.releases, value.path.removals), (2, 1, 1))

    def test_sequence_metadata_lease_release_remains_retryable(self):
        self.check_metadata_retry("PagedTensorSequence")

    def test_saved_activity_metadata_lease_release_remains_retryable(self):
        self.check_metadata_retry("SavedActivityTensor")

    def test_native_forward_cache_close_failure_keeps_result_for_retry(self):
        class Cache:
            calls, released = 0, False
            def close(self):
                self.calls += 1
                if self.calls == 1:
                    raise OSError("synthetic cache close refusal")
                self.released = True
        cache = Cache()
        request = types.SimpleNamespace(_lock=threading.Lock(), running=False, closed=False,
            cache=object(), result=(object(), cache, object()))
        close = extracted(FORWARD, "NativeForwardRequest", "close")
        with self.assertRaisesRegex(OSError, "cache close"):
            close(request)
        self.assertFalse(request.closed)
        self.assertIs(request.result[1], cache)
        close(request)
        close(request)
        self.assertTrue(request.closed)
        self.assertIsNone(request.result)
        self.assertTrue(cache.released)
        self.assertEqual(cache.calls, 2)

    def test_native_forward_does_not_close_its_callers_input_cache(self):
        cache = types.SimpleNamespace(close=lambda: self.fail("input cache belongs to its caller"))
        request = types.SimpleNamespace(_lock=threading.Lock(), running=False, closed=False,
            cache=cache, result=(object(), cache, object()))
        extracted(FORWARD, "NativeForwardRequest", "close")(request)
        self.assertTrue(request.closed)

    def test_attention_maximum_updates_hold_the_pager_lock(self):
        lock = TrackedLock()
        pager = types.SimpleNamespace(_state_lock=lock, _metrics=LockedMetrics(lock))
        note = extracted(PAGER, "WorkingAttentionPager", "note_attention_tile")
        errors = []
        def worker(base):
            try:
                for count in range(base, base + 100):
                    note(pager, count, count * 2, count * 3)
            except BaseException as error:
                errors.append(error)
        threads = [threading.Thread(target=worker, args=(base,)) for base in (1, 101)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertEqual(errors, [])
        with lock:
            self.assertEqual(pager._metrics["largestQueryTileTokens"], 200)
            self.assertEqual(pager._metrics["largestKeyTileTokens"], 400)
            self.assertEqual(pager._metrics["largestScoreElements"], 600)

    def test_attention_forward_uses_the_guarded_metric_entry_point(self):
        tree = ast.parse(source(PAGER))
        forward = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_attention_forward")
        calls = [node for node in ast.walk(forward) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "note_attention_tile"]
        self.assertEqual(len(calls), 1)
        keys = {"largestQueryTileTokens", "largestKeyTileTokens", "largestScoreElements"}
        writes = [node for node in ast.walk(forward) if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store)
                  and isinstance(node.slice, ast.Constant) and node.slice.value in keys]
        self.assertEqual(writes, [])

    def test_harness_has_not_imported_any_neural_runtime(self):
        self.assertNotIn("torch", sys.modules)
        self.assertFalse(any(name == "omni_core" or name.startswith("omni_core.") for name in sys.modules))


if __name__ == "__main__":
    unittest.main()
