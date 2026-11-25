"""NEW small CPU activity/sampling checks; never constructs a neural model.

Actual pager/cache classes are AST-loaded without omni_core's brain imports.
Only tiny CPU tensors, owned temporary raw pages and injected resource policy.
"""
from __future__ import annotations

import ast
import bisect
import contextvars
import copy
import functools
import gc
import hashlib
import importlib.util
import math
import mmap
import os
import stat
import sys
import threading
import time
import types
import unittest
import uuid
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F

from test_retained_context_capacity import ACTIVITY_FILE_PACKAGE, acceleration_enabled

ROOT = (Path(__file__).resolve().parents[2] / "engine")


def standalone(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Pause(RuntimeError):
    def __init__(self, message, status): super().__init__(message); self.status = status


def selected_definitions(name, relative, definitions, namespace):
    module = types.ModuleType(name); module.__dict__.update(namespace)
    sys.modules[name] = module
    source = ast.parse((ROOT / relative).read_text())
    selected = [node for node in source.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in definitions]
    assert {node.name for node in selected} == set(definitions)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    exec(compile(tree, str(ROOT / relative), "exec"), module.__dict__)
    return module


REGIONAL = standalone("owned_cached_regional", "omni_core/regional_execution.py")
_helpers = types.ModuleType("owned_cached_helpers")
_helpers.__path__ = [str(ROOT / "omni_core")]
sys.modules[_helpers.__name__] = _helpers
READ_SESSION = __import__("importlib").import_module("owned_cached_helpers.paged_read_session")
PAGER = selected_definitions("owned_cached_pager", "omni_core/working_attention_paging.py", {
    "_pager_state_guard", "WorkingAttentionCancelled", "_ActivityPage", "_ActivitySpill", "_OwnedSpillLease", "WorkingAttentionPager",
    "PagedTensorSequence", "_open_hot_append_scratch", "_saved_activity_scratch", "_SavedActivityImage", "_SavedActivityMapping", "SavedActivityTensor",
}, {"__package__": ACTIVITY_FILE_PACKAGE, "torch": torch, "bisect": bisect, "contextvars": contextvars, "hashlib": hashlib,
    "math": math, "mmap": mmap, "os": os, "stat": stat, "time": time, "uuid": uuid,
    "functools": functools, "threading": threading,
    "OrderedDict": OrderedDict, "contextmanager": contextmanager, "nullcontext": nullcontext,
    "dataclass": dataclass, "Path": Path, "NeuralStateResourcePause": Pause,
    "acceleration_enabled": acceleration_enabled,
    "canonical_device": REGIONAL.canonical_device, "current_regional_target": REGIONAL.current_regional_target,
    "ReadSession": READ_SESSION.ReadSession, "activity_page_file": READ_SESSION.activity_page_file,
    "activity_file_identity": READ_SESSION.activity_file_identity,
    "_ACTIVE_PAGER": contextvars.ContextVar("owned_cached_pager", default=None),
    "_ACTIVE_HOT_TAIL": contextvars.ContextVar("owned_cached_hot_tail", default=None),
    "_ACTIVE_CANCELLATION": contextvars.ContextVar("owned_cached_cancellation", default=None)})
SNAPSHOT = standalone("owned_cached_snapshot", "omni_core/cached_activity_snapshot.py")
CACHE = selected_definitions("owned_cached_containers", "omni_core/model.py", {
    "_AttentionInferenceCache", "_WorkspaceInferenceChunk", "_DecoderInferenceCache",
}, {"torch": torch, "dataclass": dataclass, "PagedTensorSequence": PAGER.PagedTensorSequence,
    "SavedActivityTensor": PAGER.SavedActivityTensor, "retire_activity_siblings": SNAPSHOT.retire_activity_siblings})
SAMPLING = __import__("importlib").import_module("owned_cached_helpers.native_token_sampling")
NATIVE = selected_definitions("owned_cached_native_source", "omni_core/cached_decoder_native.py", {
    "NativeCachedDecoderOps",
}, {"NativeDecoderExecutionOps": object, "torch": torch, "os": os, "stat": stat,
    "hashlib": hashlib, "_identity_proof_supported": lambda _path, _details: True})


class Lease:
    def __init__(self, policy, size):
        self.policy, self.size, self.released, self.allocated = policy, size, False, 0
    def mark_allocated(self, size): self.allocated = size
    def release(self): self.released = True
    def __enter__(self): return self
    def __exit__(self, *_args): self.release()


class Policy:
    def __init__(self): self.leases, self.reject = [], None
    def reserve_ram(self, size, label):
        if size > 1024 * 1024: raise AssertionError("tiny CPU fixture requested over 1 MiB")
        if self.reject and self.reject in label: raise Pause("owned RAM pressure", {})
        lease = Lease(self, size); self.leases.append(lease); return lease
    def status(self, **_kwargs): return {}


def make_pager(root, policy=None, *, hot=0, page_tokens=4):
    return PAGER.WorkingAttentionPager(Path(root), resident_budget_bytes=hot,
        scratch_budget_bytes=1024 * 1024, device_tile_budget_bytes=64 * 1024,
        resource_policy=policy or Policy(), page_tokens=page_tokens)


def legacy_sample(logits, generator, *, temperature, top_k, noise, text_boundaries, remaining_tokens):
    # The pre-extraction inline law, including operation order and draw count.
    if noise > 0:
        jitter = torch.randn(logits.shape, generator=generator, device=logits.device, dtype=logits.dtype)
        logits = logits + float(noise) * jitter
    logits = logits / max(float(temperature), 1e-4)
    if text_boundaries is not None:
        allowed = torch.zeros_like(logits, dtype=torch.bool)
        for row, boundary in enumerate(text_boundaries):
            allowed[row, boundary.allowed_token_ids(remaining_tokens)] = True
        logits = logits.masked_fill(~allowed, -float("inf"))
    if top_k > 0 and top_k < logits.shape[-1]:
        values, indices = torch.topk(logits, top_k, dim=-1)
        probabilities = F.softmax(values.float(), dim=-1)
        sampled = torch.multinomial(probabilities, 1, generator=generator)
        token = indices.gather(-1, sampled)
        selected = probabilities.gather(-1, sampled)
    else:
        probabilities = F.softmax(logits.float(), dim=-1)
        token = torch.multinomial(probabilities, 1, generator=generator)
        selected = probabilities.gather(-1, token)
    log_probability = float(selected.clamp_min(1e-45).log().mean().item())
    entropy = -(probabilities * probabilities.clamp_min(1e-9).log()).sum(dim=-1)
    return token, log_probability, float(entropy.mean().item())


class CachedActivityOwnership(unittest.TestCase):
    def test_copy_on_write_shell_refusal_precedes_actual_metadata_admission(self):
        ledger_type = __import__("importlib").import_module("owned_cached_helpers.shared_resource_ledger").SharedResourceLedger
        with TemporaryDirectory(prefix="omni-cached-fork-shell-") as root:
            base = Policy()
            pager = make_pager(root, base, hot=1024, page_tokens=2)
            source = torch.arange(8, dtype=torch.float32).reshape(1, 1, 4, 2)
            sources = (pager.sequence(source), pager.save_activation(source))
            ledger = ledger_type(Path(root) / "quota.sqlite3")
            ledger.register_owner("owned", 4096)
            issued = []
            def reserve(size, _label):
                lease = ledger.reserve("owned", "ram", size, ram_budget_bytes=4096, observed_ram_bytes=0, verified=True)
                issued.append(lease)
                return lease
            base.reserve_ram = reserve
            failure = MemoryError("injected refusal to allocate the fork's actual owner")
            def refuse(_kind): raise failure
            try:
                for original in sources:
                    with self.subTest(kind=type(original).__name__):
                        with patch.object(PAGER, "object", types.SimpleNamespace(__new__=refuse), create=True):
                            with self.assertRaises(MemoryError) as caught:
                                original.fork()
                        self.assertIs(caught.exception, failure)
                        self.assertEqual(issued, [])
                        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
            finally:
                for lease in issued: lease.release()
                for original in sources: original.close()
                pager.close()

    def test_copy_on_write_preserves_stop_and_same_real_lease_after_partial_fork(self):
        ledger_type = __import__("importlib").import_module("owned_cached_helpers.shared_resource_ledger").SharedResourceLedger
        with TemporaryDirectory(prefix="omni-cached-fork-stop-") as root:
            base = Policy()
            pager = make_pager(root, base, hot=1024, page_tokens=2)
            # Force both actual source types to own multiple tiny pages.
            pager.device_tile_budget_bytes = 64
            source = torch.arange(8, dtype=torch.float32).reshape(1, 1, 4, 2)
            sources = (pager.sequence(source), pager.save_activation(source))
            ledger = ledger_type(Path(root) / "quota.sqlite3")
            ledger.register_owner("owned", 4096)
            reserve, retain, release = base.reserve_ram, pager.retain_page, ledger.release
            try:
                for original in sources:
                    with self.subTest(kind=type(original).__name__):
                        self.assertGreaterEqual(len(original.pages), 2)
                        issued, attempts, count = [], [], 0
                        original_stop = InterruptedError("original fork Stop at second page")
                        cleanup_error = OSError("inert refusal before releasing the actual metadata token")
                        def real_reserve(size, _label):
                            lease = ledger.reserve("owned", "ram", size, ram_budget_bytes=4096,
                                                   observed_ram_bytes=0, verified=True)
                            issued.append((lease, size))
                            return lease
                        def stopped(identifier):
                            nonlocal count
                            count += 1
                            if count >= 2: raise original_stop
                            retain(identifier)
                        def refused(token):
                            attempts.append(token)
                            raise cleanup_error
                        base.reserve_ram, pager.retain_page, ledger.release = real_reserve, stopped, refused
                        owner = None
                        try:
                            with self.assertRaises(InterruptedError) as caught:
                                original.fork()
                            self.assertIs(caught.exception, original_stop)
                            self.assertIs(caught.exception.cleanup_error, cleanup_error)
                            owner = caught.exception.retirement_owner
                            lease, amount = issued[0]
                            self.assertIs(owner._fork_meta_lease, lease)
                            self.assertEqual(owner.pages, [])
                            self.assertEqual(attempts, [lease.token])
                            self.assertEqual(ledger.status()["ramEscrowBytes"], amount)
                            self.assertTrue(all(pager._pages[key].references == 1 for key in original.pages))
                        finally:
                            base.reserve_ram, pager.retain_page, ledger.release = reserve, retain, release
                            if owner is not None: owner.close()
                            else:
                                for lease, _amount in issued: lease.release()
                        self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
            finally:
                for original in sources: original.close()
                pager.close()

    def test_cold_cow_tail_keeps_exact_original_pages_until_last_owner(self):
        with TemporaryDirectory(prefix="omni-cached-cow-") as root:
            pager = make_pager(root)
            values = torch.arange(6, dtype=torch.float32).reshape(1, 1, 3, 2)
            original = pager.sequence(values)
            source_ids = list(original.pages)
            source_hashes = {key: hashlib.sha256(pager._pages[key].path.read_bytes()).hexdigest() for key in source_ids}
            fork = original.fork()
            self.assertTrue(all(pager._pages[key].references == 2 for key in source_ids))
            fork.append(torch.tensor([[[[10., 11.]]]]))
            self.assertEqual((original.length, fork.length), (3, 4))
            self.assertTrue(torch.equal(original.read(0, 3, torch.device("cpu")), values))
            self.assertTrue(torch.equal(fork.read(0, 4, torch.device("cpu")), torch.cat((values, torch.tensor([[[[10., 11.]]]])), dim=2)))
            self.assertEqual(source_hashes, {key: hashlib.sha256(pager._pages[key].path.read_bytes()).hexdigest() for key in source_ids})
            original.close()
            self.assertFalse(any(key in pager._pages for key in source_ids))
            self.assertEqual(fork.read(0, 4, torch.device("cpu")).shape, (1, 1, 4, 2))
            fork.close()
            self.assertEqual((pager.status()["livePages"], pager.status()["spillBytes"]), (0, 0))
            self.assertTrue(all(lease.released for lease in pager.resource_policy.leases))
            pager.close()

    def test_saved_workspace_first_restore_and_shared_image_stay_immutable(self):
        with TemporaryDirectory(prefix="omni-cached-workspace-") as root:
            pager = make_pager(root)
            values = torch.arange(16, dtype=torch.float32).reshape(4, 4)
            original = pager.save_activation(values)
            restored = original.restore()
            self.assertTrue(torch.equal(restored, values))
            image_path = original._restore_image.path
            before = hashlib.sha256(image_path.read_bytes()).hexdigest()
            fork = original.fork()
            restored.zero_()  # ACCESS_COPY storage must not mutate the image.
            other = fork.restore()
            self.assertTrue(torch.equal(other, values))
            self.assertEqual(hashlib.sha256(image_path.read_bytes()).hexdigest(), before)
            original.close(); fork.close()
            self.assertTrue(image_path.exists())  # Both exported tensors own it.
            del restored, other
            gc.collect()
            self.assertFalse(image_path.exists())
            self.assertEqual(pager.status()["spillBytes"], 0)
            pager.close()

    def test_partial_fork_pressure_and_cancel_release_refs_not_source(self):
        with TemporaryDirectory(prefix="omni-cached-pressure-") as root:
            policy = Policy(); pager = make_pager(root, policy, page_tokens=2)
            values = torch.arange(8, dtype=torch.float32).reshape(1, 1, 4, 2)
            original = pager.sequence(values)
            policy.reject = "KV sequence metadata"
            with self.assertRaises(Pause): original.fork()
            policy.reject = None
            checks = [0]
            def stopped(): checks[0] += 1; return checks[0] >= 2
            pager._cancelled = stopped
            with self.assertRaises(PAGER.WorkingAttentionCancelled): original.fork()
            pager._cancelled = None
            self.assertTrue(all(pager._pages[key].references == 1 for key in original.pages))
            self.assertTrue(torch.equal(original.read(0, 4, torch.device("cpu")), values))
            original.close(); pager.close()
            self.assertTrue(all(lease.released for lease in policy.leases))

    def test_failed_last_unlink_retains_physical_quota_until_successful_retry(self):
        with TemporaryDirectory(prefix="omni-cached-unlink-") as root:
            pager = make_pager(root)
            original = pager.sequence(torch.ones((1, 1, 1, 2)))
            fork = original.fork(); original.close()
            key = fork.pages[0]; path = pager._pages[key].path
            allocated = pager.status()["spillBytes"]
            unlink = os.unlink
            def refuse(name, *args, **kwargs):
                if Path(name).name == path.name: raise OSError("owned unlink failure")
                return unlink(name, *args, **kwargs)
            with patch.object(os, "unlink", refuse):
                with self.assertRaisesRegex(OSError, "owned unlink failure"): fork.close()
            self.assertTrue(path.exists()); self.assertIn(key, pager._pages)
            self.assertEqual(pager.status()["spillBytes"], allocated)
            self.assertFalse(fork._closed)
            fork.close(); self.assertFalse(path.exists())
            self.assertEqual(pager.status()["spillBytes"], 0); pager.close()

    def test_decoder_cow_admits_partial_copies_and_transfers_cache_ownership_once(self):
        with TemporaryDirectory(prefix="omni-cached-structural-") as root:
            policy = Policy(); pager = make_pager(root, policy)
            saved = pager.save_activation(torch.ones(4))
            key = pager.sequence(torch.ones((1, 1, 2, 2)))
            value = pager.sequence(torch.zeros((1, 1, 2, 2)))
            original = CACHE._DecoderInferenceCache(2, ("same",), [CACHE._WorkspaceInferenceChunk(saved, saved.fork(), saved.fork())],
                [CACHE._AttentionInferenceCache(key, value)], torch.tensor([[2., 3.]]), None, torch.tensor([[4., 5.]]))
            before = {identifier: page.references for identifier, page in pager._pages.items()}
            copies = [0]
            def tensor(source):
                copies[0] += 1
                if copies[0] == 2: raise Pause("owned second copy pressure", {})
                lease = policy.reserve_ram(source.numel() * source.element_size(), "raw stats")
                result = source.clone(); lease.mark_allocated(result.numel() * result.element_size())
                return result, lease
            kwargs = dict(activity=lambda source: source.fork() if isinstance(source, (PAGER.PagedTensorSequence, PAGER.SavedActivityTensor)) else None,
                tensor=tensor, workspace=CACHE._WorkspaceInferenceChunk, attention=CACHE._AttentionInferenceCache,
                decoder=CACHE._DecoderInferenceCache, reserve_metadata=lambda size: policy.reserve_ram(size, "containers"))
            with self.assertRaises(Pause): SNAPSHOT.fork_decoder_cache(original, **kwargs)
            self.assertEqual(before, {identifier: page.references for identifier, page in pager._pages.items()})
            copies[0] = -100
            fork = SNAPSHOT.fork_decoder_cache(original, **kwargs)
            self.assertIsNot(fork.cache.workspace, original.workspace)
            fork.cache.hidden_sum.zero_()
            self.assertTrue(torch.equal(original.hidden_sum, torch.tensor([[2., 3.]])))
            adopted = fork.take(); fork.close()
            self.assertIsNone(fork.cache)
            original.close()
            self.assertEqual(adopted.attention[0].key.read(0, 2, torch.device("cpu")).shape, (1, 1, 2, 2))
            adopted.close(); pager.close()
            self.assertTrue(all(lease.released for lease in policy.leases))

    def test_fork_keeps_the_same_lease_when_real_release_loses_its_acknowledgement(self):
        ledger_type = __import__("importlib").import_module("owned_cached_helpers.shared_resource_ledger").SharedResourceLedger
        with TemporaryDirectory(prefix="omni-cached-fork-lost-ack-") as folder:
            ledger = ledger_type(Path(folder) / "quota.sqlite3")
            ledger.register_owner("owned", 4096)
            def reserve(size):
                return ledger.reserve("owned", "ram", size, ram_budget_bytes=4096, observed_ram_bytes=0, verified=True)
            older, uncertain, settled = reserve(29), reserve(47), reserve(53)
            fork = SNAPSHOT.CacheFork()
            fork.leases.extend((older, uncertain, settled))
            release, calls, lost_ack = ledger.release, [], True
            fault = OSError("injected lost release ACK after real SQLite commit")
            def acknowledgement(token):
                calls.append(token)
                release(token)
                if lost_ack and token == uncertain.token: raise fault
            ledger.release = acknowledgement
            with self.assertRaises(OSError) as caught: fork.close()
            self.assertIs(caught.exception, fault)
            self.assertFalse(fork.closed)
            self.assertEqual(fork.leases, [older, uncertain])
            self.assertEqual(ledger.status()["ramEscrowBytes"], 29)
            lost_ack = False
            fork.close(); fork.close()
            self.assertEqual(calls, [settled.token, uncertain.token, uncertain.token, older.token])
            self.assertTrue(fork.closed); self.assertEqual(fork.leases, [])
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)

    def test_partial_cache_fork_preserves_original_stop_and_retry_owner_after_a_page_close_ack(self):
        ledger_type = __import__("importlib").import_module("owned_cached_helpers.shared_resource_ledger").SharedResourceLedger
        with TemporaryDirectory(prefix="omni-partial-cache-fork-") as root:
            ledger = ledger_type(Path(root) / "quota.sqlite3")
            ledger.register_owner("owned", 4096)
            pager = make_pager(Path(root) / "pages")
            source = torch.ones((1, 1, 2, 2))
            keys, values = pager.sequence(source), pager.sequence(source * 2)
            cache = CACHE._DecoderInferenceCache(2, ("same",), [], [CACHE._AttentionInferenceCache(keys, values)],
                torch.ones((1, 2)), None, None)
            stop = InterruptedError("fixture stops after creating actual shared-page owners")
            failure = OSError("lost acknowledgement after closing the key fork")
            attempts, children, leases = [], [], []

            def reserve(size):
                lease = ledger.reserve("owned", "ram", size, ram_budget_bytes=4096, observed_ram_bytes=0, verified=True)
                leases.append(lease)
                return lease

            def activity(sequence):
                if type(sequence) is not PAGER.PagedTensorSequence:
                    return None
                child = sequence.fork()
                children.append(child)
                # Put the lost acknowledgement after the real child close.
                def close(boundary):
                    def wrapped():
                        attempts.append(sequence)
                        boundary()
                        if sequence is keys and attempts.count(keys) == 1: raise failure
                    return wrapped
                child.close = close(child.close)
                return child

            def refuse(_value):
                raise stop

            try:
                with self.assertRaises(InterruptedError) as caught:
                    SNAPSHOT.fork_decoder_cache(cache, activity=activity, tensor=refuse,
                        workspace=CACHE._WorkspaceInferenceChunk, attention=CACHE._AttentionInferenceCache,
                        decoder=CACHE._DecoderInferenceCache, reserve_metadata=reserve)
                self.assertIs(caught.exception, stop)
                self.assertIs(stop.cleanup_error, failure)
                owner = stop.cache_fork_retirement_owner
                self.assertIs(stop.retirement_owner, owner)
                self.assertEqual(attempts, [values, keys])
                self.assertEqual(owner.leases, leases)
                self.assertGreater(ledger.status()["ramEscrowBytes"], 0)
                with self.assertRaisesRegex(RuntimeError, "unpublished"):
                    owner.take()
                owner.close(); owner.close()
                self.assertEqual(attempts, [values, keys, keys])
                self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
                self.assertTrue(torch.equal(keys.read(0, 2, torch.device("cpu")), source))
                self.assertTrue(torch.equal(values.read(0, 2, torch.device("cpu")), source * 2))
            finally:
                for child in children:
                    # Direct release only fixture-owned leftover copies; do not
                    # rerun the injected failure during an assertion unwind.
                    PAGER.PagedTensorSequence.close(child)
                for lease in leases: lease.release()
                cache.close(); pager.close()

    def test_fork_take_keeps_its_original_pages_until_real_release_acknowledges(self):
        ledger_type = __import__("importlib").import_module("owned_cached_helpers.shared_resource_ledger").SharedResourceLedger
        with TemporaryDirectory(prefix="omni-cached-take-lost-ack-") as folder:
            ledger = ledger_type(Path(folder) / "quota.sqlite3")
            ledger.register_owner("owned", 4096)
            def reserve(size):
                return ledger.reserve("owned", "ram", size, ram_budget_bytes=4096, observed_ram_bytes=0, verified=True)
            older, uncertain, settled = reserve(29), reserve(47), reserve(53)
            pager = make_pager(folder, Policy())
            key = pager.sequence(torch.ones((1, 1, 2, 2)))
            value = pager.sequence(torch.zeros((1, 1, 2, 2)))
            owned = CACHE._DecoderInferenceCache(2, ("same",), [], [CACHE._AttentionInferenceCache(key, value)], None, None, None)
            fork = SNAPSHOT.CacheFork(owned)
            fork.leases.extend((older, uncertain, settled))
            release, calls, lost_ack = ledger.release, [], True
            fault = OSError("transfer release ACK lost after real SQLite commit")
            def acknowledgement(token):
                calls.append(token)
                if token == uncertain.token:
                    with self.assertRaisesRegex(RuntimeError, "cannot reenter"): fork.close()
                    with self.assertRaisesRegex(RuntimeError, "cannot reenter"): fork.take()
                release(token)
                if lost_ack and token == uncertain.token: raise fault
            ledger.release = acknowledgement
            try:
                with self.assertRaises(OSError) as caught: fork.take()
                self.assertIs(caught.exception, fault)
                self.assertIs(fork.cache, owned)
                self.assertFalse(fork.closed)
                self.assertEqual(fork.leases, [older, uncertain])
                self.assertEqual(ledger.status()["ramEscrowBytes"], 29)
                self.assertEqual(key.read(0, 2, torch.device("cpu")).shape, (1, 1, 2, 2))
                lost_ack = False
                fork.close()
                self.assertEqual(calls, [settled.token, uncertain.token, uncertain.token, older.token])
                self.assertIsNone(fork.cache)
                self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
                self.assertFalse(pager._pages)
            finally:
                lost_ack = False
                fork.close()
                owned.close()
                pager.close()

    def test_sampling_is_exact_legacy_law_and_does_not_accept_or_publish_boundaries(self):
        class Boundary:
            def __init__(self): self.pending = [19]
            def allowed_token_ids(self, remaining): return [0, 2, 4] if remaining > 0 else [0]
            def accept(self, *_args): self.fail("sampling helper must not accept/publish tokens")
        logits = torch.tensor([[.2, -.3, 1.5, .9, -.8], [1., 2., .3, -1., 0.]])
        unchanged = logits.clone(); global_rng = torch.get_rng_state().clone()
        for top_k, noise, temperature, masked in ((0, 0., .65, False), (3, .2, .95, False), (2, .1, 0., True), (99, 0., .8, True)):
            with self.subTest(top_k=top_k, noise=noise, temperature=temperature, masked=masked):
                current, old = torch.Generator().manual_seed(1234), torch.Generator().manual_seed(1234)
                boundaries = [Boundary(), Boundary()] if masked else None
                options = dict(top_k=top_k, noise=noise, temperature=temperature, text_boundaries=boundaries, remaining_tokens=2)
                actual, expected = SAMPLING.sample_native_token(logits, current, **options), legacy_sample(logits, old, **options)
                self.assertTrue(torch.equal(actual[0], expected[0])); self.assertEqual(actual[1:], expected[1:])
                self.assertTrue(torch.equal(current.get_state(), old.get_state()))
                if boundaries: self.assertEqual([boundary.pending for boundary in boundaries], [[19], [19]])
        self.assertTrue(torch.equal(logits, unchanged)); self.assertTrue(torch.equal(torch.get_rng_state(), global_rng))

    def test_exact_opened_page_proof_reuses_only_matching_identity_and_rejects_tamper_symlink_cancel(self):
        with TemporaryDirectory(prefix="omni-cached-proof-") as root:
            pager = make_pager(root); ops = NATIVE.NativeCachedDecoderOps()
            ops.brain = types.SimpleNamespace(resource_policy=pager.resource_policy)
            original = pager.sequence(torch.tensor([[[[1., 2.]]]]))
            identifier = original.pages[0]; page = pager._pages[identifier]
            expected = page.digest
            self.assertEqual(ops._page_sha(pager, identifier), expected)
            first_read = pager._metrics["bytesRead"]
            self.assertEqual(ops._page_sha(pager, identifier), expected)
            if os.name == "posix" and hasattr(os, "O_NOFOLLOW"):
                self.assertEqual(pager._metrics["bytesRead"], first_read)
            # Unknown/network/Windows eligibility cannot promote inode/times
            # alone into a reusable crypto proof, even after a matching hit.
            with patch.object(NATIVE, "_identity_proof_supported", return_value=False):
                before_unknown = pager._metrics["bytesRead"]
                self.assertEqual(ops._page_sha(pager, identifier), expected)
                self.assertEqual(ops._page_sha(pager, identifier), expected)
                self.assertEqual(pager._metrics["bytesRead"] - before_unknown, 2 * page.size)
            replacement, created = (page.path.with_suffix(suffix) for suffix in (".replacement", ".created"))
            replacement.write_bytes(page.path.read_bytes())
            page.path.rename(created)
            try:
                replacement.replace(page.path)
                self.assertEqual(ops._page_sha(pager, identifier), expected)
                self.assertGreater(pager._metrics["bytesRead"], first_read)
                changed = bytearray(page.path.read_bytes()); changed[-1] ^= 1; page.path.write_bytes(changed)
                with self.assertRaisesRegex(RuntimeError, "integrity failed"): ops._page_sha(pager, identifier)
                # Even a cached prior proof cannot follow a subsequently substituted link.
                target = page.path.with_suffix(".tampered"); page.path.rename(target); page.path.symlink_to(target)
                with self.assertRaisesRegex(RuntimeError, "regular file"): ops._page_sha(pager, identifier)
                pager._cancelled = lambda: True
                with self.assertRaises(PAGER.WorkingAttentionCancelled): ops._page_sha(pager, identifier)
            finally:
                pager._cancelled = None
                created.replace(page.path)  # The original inode is the only cleanup authority.
                original.close(); pager.close()

    def test_transient_route_preserves_default_dispatch_and_requires_exact_budget_owner(self):
        policy = object(); calls = []
        class Consumer:
            def packed_limits(self, current):
                if current is not policy: raise RuntimeError("wrong physical resource owner")
                return {"mps": {"memoryGroupId": "ram:system", "hotBytes": 64}}
            def execute(self, module, method, value, args, kwargs):
                calls.append(("transient", module)); return method(module, value, *args, **kwargs)
        class Block:
            @REGIONAL.regional_block_call
            def forward(self, value): calls.append(("actual", self)); return value + 1
        block = Block()
        self.assertEqual(block.forward(1), 2)
        self.assertIsNone(REGIONAL.transient_regional_limits(policy))
        with REGIONAL.transient_regional_scope(Consumer()):
            self.assertEqual(block.forward(2), 3)
            self.assertEqual(REGIONAL.transient_regional_limits(policy)["mps"]["hotBytes"], 64)
            with self.assertRaisesRegex(RuntimeError, "wrong physical"): REGIONAL.transient_regional_limits(object())
        self.assertIsNone(REGIONAL.transient_regional_limits(policy))
        self.assertEqual(block.forward(3), 4)
        self.assertEqual([call[0] for call in calls], ["actual", "transient", "actual", "actual"])


if __name__ == "__main__": unittest.main()
