"""Real tiny held-boundary composition, no brain/model constructor or corpus."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.engine import test_ultra_native_connected as fixture

N = fixture.NS
STORE = importlib.import_module(fixture.PACKAGE + ".ultra_state_store")


class ComposedNeuralCases(unittest.TestCase):
    setUp = fixture.UltraNativeConnectedTests.setUp
    cleanup = fixture.UltraNativeConnectedTests.cleanup
    backend = fixture.UltraNativeConnectedTests.backend
    parent = fixture.UltraNativeConnectedTests.parent
    compose = fixture.UltraNativeConnectedTests.compose
    roots = staticmethod(fixture.UltraNativeConnectedTests.roots)

    def setup_sources(self):
        parents = (self.parent("same-native-source", "left"), self.parent("same-native-source", "right"))
        forest = self.compose(parents)
        temp = tempfile.TemporaryDirectory(prefix="omni-native-compose-"); self.addCleanup(temp.cleanup)
        directory = Path(temp.name).resolve(); stores, adapters = [], []
        @contextmanager
        def reserve(size, purpose):
            lease = self.ledger.hooks().acquire(size, purpose)
            try: yield lease
            finally: lease.release()
        def adapter(root, name):
            store = STORE.UltraStateStore(directory / name, name, chunk_bytes=1024, metadata_budget_bytes=2 * 1024 * 1024,
                max_depth=128, max_nodes=1000000, reserve=reserve)
            stores.append(store)
            result = N.UltraNativeNeuralState(root, store, resources=self.ledger.hooks()); adapters.append(result)
            return result
        sources = []
        for index, parent in enumerate(parents):
            root, _ = N._roots(tuple(getattr(parent.component.root, name) for name in
                ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")))
            sources.append(adapter(root, "parent-" + str(index)))
        root = N.component_neural_root(forest.bridge_result)
        sources.append(adapter(root, "bridge"))
        root, _ = N._roots(self.roots(forest)); target = adapter(root, "global")
        def close():
            self.ledger.callback = self.ledger.deny = self.ledger.release_failure = None
            for value in reversed(adapters): value.close()
            for value in reversed(stores): value.close()
        self.addCleanup(close)
        self.make_adapter = adapter
        return forest, sources, target, directory

    @contextmanager
    def held(self, sources, target):
        with ExitStack() as scopes:
            receipts = {id(domain): scopes.enter_context(domain._execution_gate.exclusive("snapshot"))
                for domain in target._inspect().domains}
            values = []
            for source in sources:
                boundary = scopes.enter_context(source.save_boundary(_execution_receipts=receipts))
                with self.assertRaisesRegex(ValueError, "no actual just-saved"):
                    _ = boundary.saved_pointer
                boundary.save_streamed(1)
                values.append((source, boundary, boundary.saved_pointer))
            yield scopes, values, receipts

    def test_exact_saved_sources_compose_all_qualified_families_and_new_activity_without_phase_reentry(self):
        forest, sources, target, _directory = self.setup_sources()
        before = forest.learned_checksum()
        with self.held(sources, target) as (_scopes, values, receipts):
            with patch.object(N, "_stream_capture", side_effect=AssertionError("fresh full learned capture")), \
                 patch.object(N.UltraNativeNeuralState, "_size", side_effect=AssertionError("whole payload RAM admission")), \
                 patch.object(fixture.torch, "save", side_effect=AssertionError("Torch pickle")):
                with target.compose_boundary(sources=values, _execution_receipts=receipts) as boundary:
                    result = boundary.save_streamed(2)
                    self.assertEqual(boundary.saved_pointer.record(), result["pointer"])
                    boundary.validate()
            self.assertEqual(target.store.current_pointer().record(), result["pointer"])
        state = target.store.load(lazy=True)
        self.assertEqual(state["version"], 3); self.assertEqual(state["connectedOwnership"], forest.domain.descriptor())
        closure = target._inspect(); N._validate_snapshot(state, closure, target.store.owner_scope, 2)
        self.assertEqual(len(state["projections"]), len(closure.projections))
        self.assertEqual(len(state["activity"]), len(closure.activity))
        self.assertGreater(len(state["activity"]), sum(len(source._inspect().activity) for source in sources))
        self.assertEqual(forest.learned_checksum(), before)
        self.assertFalse(result["wholeBrainCheckpoint"])

    def test_missing_duplicate_expired_or_forged_sources_cannot_publish_global_neural_state(self):
        _forest, sources, target, _directory = self.setup_sources()
        with self.held(sources, target) as (_scopes, values, receipts):
            with self.assertRaisesRegex(ValueError, "source coverage"):
                target.compose_streamed(2, sources=values[:-1], _execution_receipts=receipts)
            with self.assertRaisesRegex(ValueError, "duplicated|multiple"):
                target.compose_streamed(2, sources=[*values, values[0]], _execution_receipts=receipts)
            source, boundary, pointer = values[0]
            with self.assertRaisesRegex(ValueError, "exact active saved boundary|active owner/thread"):
                target.compose_streamed(2, sources=[(source, replace(boundary), pointer), *values[1:]], _execution_receipts=receipts)
            with self.assertRaisesRegex(ValueError, "exact active saved boundary"):
                target.compose_streamed(2, sources=[(source, boundary, STORE.StatePointer.from_record(pointer.record())), *values[1:]], _execution_receipts=receipts)
        with self.assertRaisesRegex(ValueError, "active owner/thread"):
            target.compose_streamed(2, sources=values)
        self.assertIsNone(target.store.current_pointer())

    def test_late_raw_saved_file_or_target_activity_change_refuses_before_global_current(self):
        for mutation in ("file", "activity"):
            with self.subTest(mutation=mutation):
                _forest, sources, target, _directory = self.setup_sources()
                changed = []
                class Disk:
                    def bind_path(self, path): pass
                    def release(self): pass
                    def commit(lease, *, path):
                        if path.name.startswith("current-") and not changed:
                            changed.append(True)
                            if mutation == "activity":
                                extra = next(module for module in target._inspect().activity
                                    if id(module) not in {id(value) for source in sources for value in source._inspect().activity})
                                tensor = next(value for value in extra._buffers.values() if value.numel())
                                tensor.data.reshape(-1)[0] += 1
                            else:
                                pointer = sources[0].store.current_pointer()
                                raw = sources[0].store.load(pointer, lazy=True)
                                leaf = next(entry["state"]["matrix"]["signs"] for entry in raw["projections"])
                                file = sources[0].store.root / pointer.generation / "blobs" / (leaf.sha256 + ".bin")
                                with file.open("r+b") as output:
                                    first = output.read(1); output.seek(0); output.write(bytes([first[0] ^ 1]))
                with self.held(sources, target) as (_scopes, values, receipts):
                    target.store.reserve_spill = lambda *_: Disk()
                    with self.assertRaisesRegex(ValueError, "changed|checksum|digest"):
                        target.compose_streamed(2, sources=values, _execution_receipts=receipts)
                self.assertTrue(changed); self.assertIsNone(target.store.current_pointer())

    def test_nested_composed_source_preserves_original_capabilities_and_exact_outer_qualified_closure(self):
        inner, sources, inner_target, _directory = self.setup_sources()
        liquid = fixture.torch.tensor([[.1, -.2]], dtype=fixture.torch.float32)
        component = fixture.D.UltraConnectedComponent("prior-merge", ("prior-parent",), inner,
            inner.learned_checksum(), hashlib.sha256(liquid.numpy().tobytes()).hexdigest())
        new_parent = self.parent("same-native-source", "third")
        outer = self.compose((fixture.J.UltraNativeParent(component, fixture._config(2), liquid), new_parent))
        root, _ = N._roots(tuple(getattr(new_parent.component.root, name) for name in
            ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")))
        last = self.make_adapter(root, "third")
        bridge = self.make_adapter(N.component_neural_root(outer.bridge_result), "outer-bridge")
        root, _ = N._roots(self.roots(outer)); target = self.make_adapter(root, "outer-global")
        before = outer.learned_checksum()
        with self.held([*sources, last, bridge], target) as (scopes, values, receipts):
            inherited = scopes.enter_context(inner_target.compose_boundary(sources=values[:3], _execution_receipts=receipts))
            inherited.save_streamed(2)
            with target.compose_boundary(sources=[(inner_target, inherited, inherited.saved_pointer), *values[3:]], _execution_receipts=receipts) as boundary:
                result = boundary.save_streamed(3)
                self.assertEqual(set(boundary._capabilities), {id(value) for value in (*boundary._closure.projections, *boundary._closure.recurrences, *boundary._closure.cortical)})
                for key, capability in inherited._capabilities.items(): self.assertIs(boundary._capabilities[key], capability)
                boundary.validate()
            self.assertTrue(inherited._capabilities); inherited.validate()
        state = target.store.load(lazy=True)
        N._validate_snapshot(state, target._inspect(), target.store.owner_scope, 3)
        self.assertEqual(state["connectedOwnership"], outer.domain.descriptor())
        self.assertEqual(outer.learned_checksum(), before)
        self.assertFalse(result["wholeBrainCheckpoint"])

    def test_read_only_tree_expires_without_writes_and_composed_release_failure_retains_committed_fate(self):
        _forest, sources, target, _directory = self.setup_sources()
        with self.held(sources, target) as (_scopes, values, receipts):
            first = values[0][1]
            original = sources[0].store.current_pointer()
            tree = first.read_only_state(revision=original.revision)
            leaf = tree["projections"][0]["state"]["matrix"]["signs"]
            self.assertTrue(b"".join(leaf._chunks(sources[0].store.chunk_bytes)))
            self.assertEqual(sources[0].store.current_pointer(), original)
            with self.assertRaises(N.UltraNativeNeuralCleanupError) as raised:
                with target.compose_boundary(sources=values, _execution_receipts=receipts) as boundary:
                    result = boundary.save_streamed(2)
                    self.ledger.release_failure = "held child-file source guard"
            self.assertTrue(raised.exception.committed)
            self.assertEqual(raised.exception.receipt["pointer"], result["pointer"])
            self.ledger.release_failure = None; target.retry_cleanup()
        with self.assertRaisesRegex(ValueError, "active owner/thread"):
            b"".join(leaf._chunks(sources[0].store.chunk_bytes))


if __name__ == "__main__": unittest.main()
