"""Inert connected owners and exact derived-graph borrowing, no neural run."""
from __future__ import annotations

import ast
import copy
import contextvars
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
ACTIVE = contextvars.ContextVar("inert-learning-transaction", default=None)
READ = contextvars.ContextVar("inert-read-session", default=None)


class PathIdentity:
    version = 1
    def stat(self): return SimpleNamespace(st_dev=1, st_ino=2, st_size=1024, st_mtime_ns=self.version, st_ctime_ns=self.version)


class Lease:
    def __init__(self, policy): self.policy = policy; policy.active += 1
    def __enter__(self): return self
    def __exit__(self, *_): self.release()
    def mark_allocated(self, _): pass
    def release(self): self.policy.active -= 1


class Policy:
    def __init__(self): self.active = 0
    def reserve_ram(self, size, label): return Lease(self)


class Binding:
    def __init__(self, source): self.authoritative_source = source
    def private(self, *, cancelled, transfer, reserve_metadata):
        lease = reserve_metadata(4096)
        source = self.authoritative_source
        view = SimpleNamespace(synapses=source.synapses, neurons=source.neurons)
        def release():
            view._paged_recall_graph[1].close()
            source.releases.append(threading.get_ident())
        view.release_paged_recall_scratch = release
        def callback(cue):
            if cancelled(): raise InterruptedError()
            assert READ.get() is None
            view._paged_recall_graph[1].refresh(source.synapses, source.neurons)
            return (source.name, cue, threading.get_ident())
        return view, callback, lease


class Region:
    def __init__(self, binding): self._recall = binding


def snapshot(binding, *, reserve, check_cancelled):
    check_cancelled()
    with reserve(4096):
        source = binding.authoritative_source
        return {"source": id(source), "revision": source.revision}


class RemoveRelativeImports(ast.NodeTransformer):
    def visit_ImportFrom(self, node): return None if node.level else node


tree = RemoveRelativeImports().visit(ast.parse((CORE / "connected_recall_wave.py").read_text()))
namespace = {"NativeRegion": Region, "ConnectedRecallBinding": Binding,
    "recall_source_snapshot": snapshot, "_ACTIVE": ACTIVE, "_READ": READ}
exec(compile(ast.fix_missing_locations(tree), "inert-connected-recall-wave", "exec"), namespace)
Wave, Frozen, current = (namespace[name] for name in ("PreparedConnectedRecallWave", "FrozenRecallGraph", "current_connected_recall"))


def owners():
    source = SimpleNamespace(name="actual-source", revision=1, releases=[],
        synapses=SimpleNamespace(graph_revision=2), neurons=SimpleNamespace(graph_revision=3))
    graph = SimpleNamespace(path=PathIdentity(), closed=False, invalid=False, eligible_edges=11, inhibitory_edges=4,
        applied_synapse_revision=2, applied_neuron_revision=3, queued_synapse_revision=2, queued_neuron_revision=3)
    source._prepare_paged_recall_graph = lambda **_: graph
    region = Region(Binding(source))
    decoder = SimpleNamespace(modules=lambda: iter((region,)))
    return source, graph, region, decoder, Policy()


class ConnectedRecallWaveTests(unittest.TestCase):
    def test_parallel_workers_have_private_callbacks_and_do_not_swap_the_region(self):
        source, graph, region, decoder, policy = owners()
        ordinary = region._recall
        wave = Wave(decoder, policy, cancelled=lambda: False)
        barrier = threading.Barrier(2)
        def run(index):
            token = READ.set("inherited-owner-connection")
            try:
                with wave.worker(lambda: False):
                    private = current(region, ordinary)
                    self.assertIsNot(private, ordinary)
                    barrier.wait(timeout=2)
                    self.assertIs(region._recall, ordinary)
                    result = private(index)
                self.assertEqual(READ.get(), "inherited-owner-connection")
                return result
            finally: READ.reset(token)
        with ThreadPoolExecutor(max_workers=2) as pool: results = list(pool.map(run, (1, 2)))
        self.assertEqual([row[:2] for row in results], [(source.name, 1), (source.name, 2)])
        self.assertEqual(len({row[2] for row in results}), 2)
        self.assertEqual(len(source.releases), 2)
        self.assertFalse(graph.closed)
        self.assertEqual(policy.active, 0)
        wave.validate(); wave.close()
    def test_frozen_graph_detects_revision_file_and_lifetime_changes(self):
        for cause in ("revision", "file", "closed", "queued"):
            with self.subTest(cause=cause):
                source, graph, _, _, _ = owners()
                frozen = Frozen(graph, source.synapses, source.neurons)
                if cause == "revision": source.synapses.graph_revision += 1
                if cause == "file": graph.path.version += 1
                if cause == "closed": graph.closed = True
                if cause == "queued": graph.queued_neuron_revision += 1
                with self.assertRaises(RuntimeError): frozen.refresh(source.synapses, source.neurons)
    def test_worker_cannot_fall_back_to_unknown_regional_authority(self):
        _, _, region, decoder, policy = owners()
        wave = Wave(decoder, policy, cancelled=lambda: False)
        foreign = Region(None)
        with wave.worker(lambda: False):
            with self.assertRaises(RuntimeError): current(foreign, lambda _: "wrong")
        self.assertEqual(policy.active, 0)
        region._recall = object()
        with self.assertRaises(RuntimeError): wave.validate()
        wave.close()
    def test_learning_transactions_and_opaque_callbacks_are_not_worker_authority(self):
        _, _, region, decoder, policy = owners()
        token = ACTIVE.set(object())
        try:
            with self.assertRaises(RuntimeError): Wave(decoder, policy, cancelled=lambda: False)
        finally: ACTIVE.reset(token)
        region._recall = lambda _: "opaque"
        with self.assertRaises(ValueError): Wave(decoder, policy, cancelled=lambda: False)
    def test_exception_cleanup_leaves_canonical_graph_and_bindings_alive(self):
        source, graph, region, decoder, policy = owners()
        wave = Wave(decoder, policy, cancelled=lambda: False)
        ordinary = region._recall
        class Stopped(BaseException): pass
        with self.assertRaises(Stopped):
            with wave.worker(lambda: False): raise Stopped()
        self.assertEqual(policy.active, 0)
        self.assertIs(region._recall, ordinary)
        self.assertFalse(graph.closed)
        self.assertIsNone(namespace["_BINDINGS"].get())
        wave.close()
    def test_missing_recall_keeps_the_existing_empty_graph_path(self):
        _, _, region, decoder, policy = owners(); region._recall = None
        wave = Wave(decoder, policy, cancelled=lambda: False)
        with wave.worker(lambda: False): self.assertIsNone(current(region, None))
        wave.validate(); wave.close()
        self.assertEqual(policy.active, 0)
    def test_real_recall_helper_uses_frozen_graph_without_rebuild_or_observer_write(self):
        tree = ast.parse((CORE / "vsa.py").read_text())
        method = copy.deepcopy(next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_prepare_paged_recall_graph"))
        method.body = [node for node in method.body if not isinstance(node, ast.ImportFrom)]
        code = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], method], type_ignores=[])
        scope = {"PagedRecallGraph": lambda *_args, **_kwargs: self.fail("borrowed graph was rebuilt")}
        exec(compile(ast.fix_missing_locations(code), "inert-exact-recall-graph-control", "exec"), scope)
        source, graph, _, _, _ = owners()
        frozen = Frozen(graph, source.synapses, source.neurons)
        view = SimpleNamespace(synapses=source.synapses, neurons=source.neurons,
            _paged_recall_graph=((id(source.synapses), id(source.neurons)), frozen))
        self.assertIs(scope["_prepare_paged_recall_graph"](view, lambda *_: True), frozen)
        self.assertFalse(hasattr(source.neurons, "_recall_graph_observer"))
        self.assertFalse(hasattr(source.synapses, "_recall_graph_observer"))
    def test_connected_forward_reads_the_invocation_callback_and_retains_native_exchange(self):
        source = (CORE / "connected_regions.py").read_text()
        self.assertIn("recall = current_connected_recall(self, self._recall)", source)
        self.assertIn("recalled = recall(row.detach())", source)
        self.assertIn("hidden = self.workspace_exchange(torch.cat(prepared, -1))", source)
        self.assertIn("hidden = self.cortical_exchange(torch.cat(updated, -1))", source)


if __name__ == "__main__": unittest.main()
