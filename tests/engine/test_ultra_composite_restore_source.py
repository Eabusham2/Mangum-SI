"""Real qualified foreign-Store byte adoption; no brain/model constructor."""
from contextlib import ExitStack, contextmanager
import importlib
from pathlib import Path
import tempfile
import unittest

from tests.engine.test_ultra_torch_cortex import Ledger, PACKAGE, torch
from tests.engine.test_ultra_native_connected import _config, native_source

C = importlib.import_module(PACKAGE + ".ultra_native_construction")
N = importlib.import_module(PACKAGE + ".model")
D = importlib.import_module(PACKAGE + ".ultra_connected_ownership")
P = importlib.import_module(PACKAGE + ".ultra_paged_connections")
S = importlib.import_module(PACKAGE + ".ultra_state_store")
NS = importlib.import_module(PACKAGE + ".ultra_native_neural_state")
F = importlib.import_module(PACKAGE + ".ultra_native_fingerprint")
J = importlib.import_module(PACKAGE + ".ultra_connected_native")


class CompositeRestoreCases(unittest.TestCase):
    def test_global_neural3_restores_original_pools_only_through_exact_candidate_provenance(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix="omni-native-qualified-restore-") as temp, ExitStack() as lifetime:
            rootdir, ledger = Path(temp).resolve(), Ledger()
            pools, backends, results, adapters, stores = [], [], [], [], []
            domain = forest = None
            def close():
                for adapter in reversed(adapters): adapter.close()
                for store in reversed(stores): store.close()
                if forest is not None: forest.close(adopted=False)
                elif domain is not None: domain.close()
                for result in reversed(results): result.close()
                for backend in reversed(backends): backend.close()
                for pool in reversed(pools): pool.close()
                self.assertFalse(ledger.held)
            lifetime.callback(close)
            @contextmanager
            def reserve(size, purpose):
                lease = ledger.hooks().acquire(size, purpose)
                try: yield lease
                finally: lease.release()
            parents = []
            def backend_for(label):
                pool = P.UltraPagePool(rootdir / (label + "-pages"), label, page_bytes=4096,
                    cache_bytes=8192, max_metadata_bytes=8 * 1024 * 1024, resources=ledger.hooks())
                pools.append(pool)
                backend = C.UltraNativeConstruction("same-original" if label != "bridge" else "fresh-bridge",
                    resources=ledger.hooks(), page_pool=pool, metadata_budget_bytes=2 * 1024 * 1024, auxiliary_budget_bytes=131072)
                backends.append(backend)
                return backend
            for label in ("left", "right"):
                backend, cfg = backend_for(label), _config()
                result = backend.build(lambda: native_source(backend, cfg)); results.append(result)
                component = D.UltraConnectedComponent(label, (label + "-original",), result, "a" * 64, "b" * 64)
                parents.append(J.UltraNativeParent(component, cfg, torch.zeros(1, cfg.idea_dim)))
            bridge = backend_for("bridge")
            forest = J.UltraNativeConnectedForest(_config(2), tuple(parents), backend=bridge)
            results.append(forest.bridge_result)
            root, domain = forest.root, forest.domain
            def adapter(module, path, scope):
                store = S.UltraStateStore(rootdir / path, scope, metadata_budget_bytes=8 * 1024 * 1024,
                    payload_budget_bytes=10**7, chunk_bytes=1024, max_depth=128, reserve=reserve)
                stores.append(store)
                value = NS.UltraNativeNeuralState(module, store, resources=ledger.hooks()); adapters.append(value)
                return value
            sources = [adapter(NS.component_neural_root(result), "saved-" + str(index), pools[index].owner_scope)
                for index, result in enumerate(results)]
            wrapped, _ = NS._roots(tuple(getattr(root, name) for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")))
            target = adapter(wrapped, "global", pools[-1].owner_scope)
            before = F.ultra_native_checksum((root,))
            with ExitStack() as held:
                receipts = {id(value): held.enter_context(value._execution_gate.exclusive("snapshot")) for value in domain.domains}
                triples = []
                for value in sources:
                    boundary = held.enter_context(value.save_boundary(_execution_receipts=receipts))
                    boundary.save_streamed(1); triples.append((value, boundary, boundary.saved_pointer))
                composed = held.enter_context(target.compose_boundary(sources=triples, _execution_receipts=receipts))
                composed.save_streamed(2); pointer = composed.saved_pointer
            state = target.store.load(pointer, lazy=True)
            self.assertEqual(state["version"], 3)
            foreign = next(entry for entry in state["projections"] if entry["state"]["storage"]["owner_scope"] == "left")
            with self.assertRaises((ValueError, RuntimeError)):
                P.UltraPagedConnectionMatrix.from_snapshot(pools[0], foreign["state"]["matrix"])
            target.restore(pointer)
            self.assertEqual(F.ultra_native_checksum((root,)), before)
            self.assertEqual(tuple(pool.owner_scope for pool in pools), ("left", "right", "bridge"))
            self.assertEqual(results[0].owners[0].owner_id, results[1].owners[0].owner_id)


if __name__ == "__main__": unittest.main()
