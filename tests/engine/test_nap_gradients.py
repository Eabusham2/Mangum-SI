"""Actual tiny native projection derivatives; no brain/decoder construction."""
from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
from omni_core import model as M
from omni_core import nap_gradients as N
from omni_core import ultra_torch as U
from omni_core import ultra_connections as C
from omni_core import ultra_native_fingerprint as F
from omni_core import ultra_temporal as T
from omni_core import nap_sampling as S
from omni_core.offload import NeuralStateResourcePause


class Lease:
    def __init__(self, policy, count):
        self.policy, self.count, self.open = policy, count, True
        policy.held += count
    def release(self):
        if self.open:
            self.policy.held -= self.count
            self.open = False
    def __enter__(self): return self
    def __exit__(self, *_): self.release()


class FileLease:
    def __init__(self, policy, count):
        self.policy, self.count = policy, count
        self.path = policy.directory / ("gradient-" + str(policy.next_file) + ".sqlite3")
        policy.next_file += 1
        self.live = True
        policy.files.append(self.path)
    def open(self):
        import os
        return os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    def owns_path(self, path): return self.live and path == self.path
    def commit(self, **_): return self
    def backing_closed(self): self.live = False


class Policy:
    """Test-only admission ledger; not hardware/runtime performance evidence."""
    def __init__(self, directory):
        self.directory, self.held, self.next_file = Path(directory), 0, 0
        self.force_spill, self.no_spill, self.files = False, False, []
    def reserve_ram(self, count, purpose):
        if self.force_spill and "RAM journal" in purpose:
            raise NeuralStateResourcePause("component RAM-first refusal", {"memoryPressure": True})
        return Lease(self, count)
    def allocate_spill_file(self, count, purpose, suffix):
        return None if self.no_spill else FileLease(self, count)


def standard_checksum(root):
    digest = hashlib.sha256()
    for name, node in root.named_modules():
        if type(node) is M.PackedAdaptiveBitLinear:
            digest.update(name.encode())
            for value in node.authoritative_packed_tensors():
                digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def component_source_identity(brain):
    """Real operator versions, without constructing a brain/decoder fixture.

    Production uses the actual decoder policy identity. This component-only
    seam retains the same native version invariant for these tiny operators.
    """
    root = tuple(brain._trainable_modules())[0]
    rows = []
    for name, module in root.named_modules():
        if type(module) is U.UltraTorchMatrixOwner:
            rows.append((name, module.generation_signature()))
        elif type(module).__name__ == "BasicPackedOwner":
            rows.append((name, id(module._canonical_state), module.mutation_epoch))
        else:
            for field, value in module.named_buffers(recurse=False):
                if field not in module._non_persistent_buffers_set:
                    rows.append((name, field, id(value), value._version))
    return hashlib.sha256(repr(rows).encode()).hexdigest()


class NapGradientTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.policy = Policy(self.directory.name)
        self.addCleanup(lambda: self.assertEqual(self.policy.held, 0))
        self.ultra_owners = []
        self.addCleanup(self.close_owners)
        identity = patch.object(S, "policy_source_identity", side_effect=component_source_identity)
        identity.start()
        self.addCleanup(identity.stop)

    def close_owners(self):
        import gc
        gc.collect()
        for owner in reversed(self.ultra_owners): owner.close()

    def standard(self, *, b_value=1):
        with M.native_packed_initialization(torch.Generator().manual_seed(8)):
            old, a, b = M.PackedAdaptiveBitLinear(2, 2, bias=False), M.PackedAdaptiveBitLinear(2, 1, bias=False), M.PackedAdaptiveBitLinear(1, 2, bias=False)
        for node in (old, a): node.fill_ternary_(1)
        b.fill_ternary_(b_value)
        root = nn.ModuleList((old, a, b))
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), parameter_checksum=lambda: standard_checksum(root))
        return brain, root, old, a, b

    def ultra(self, *, parallel=False):
        def owner(name, rows, columns):
            matrix = C.UltraConnectionMatrix.from_values(rows, columns, [1] * (rows * columns), [1] * (rows * columns))
            if parallel and name == "a": matrix = matrix.with_parallel_contact(0, 0, sign=1, strength=1)
            value = U.UltraTorchMatrixOwner(name, matrix, scale=1., learning_rate=1.,
                resources=T.ResourceHooks(lambda count, purpose: self.policy.reserve_ram(count, purpose), lambda lease: lease.release()))
            self.ultra_owners.append(value)
            return U.UltraPackedLinear(value)
        old, a, b = owner("old", 2, 2), owner("a", 1, 2), owner("b", 2, 1)
        root = nn.ModuleList((old, a, b))
        root.__dict__["_ultra_native_owner_registry"] = tuple(node.owner for node in root)
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), parameter_checksum=lambda: F.ultra_native_checksum((root,)))
        return brain, root, old, a, b

    def capture(self, brain, selected, function, **options):
        result = N.nap_gradient_step(brain, selected, function, apply=options.pop("apply", False),
            learning_rate=options.pop("learning_rate", 1.), **options)
        self.addCleanup(result.close)
        return result

    def values(self, record):
        result = {}
        for name, stream, start, tile in record.tiles():
            result.setdefault((name, stream), []).extend(tile.tolist())
        return result

    def test_standard_captures_raw_multi_sample_gradients_not_sample_average(self):
        brain, root, old, a, b = self.standard()
        before, modes, rng = brain.parameter_checksum(), [node.training for node in root.modules()], torch.get_rng_state().clone()
        inputs = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        with torch.no_grad():
            incoming = old(inputs)
            hidden = a(incoming)
            b_weight = b.effective_weight().float() * b._packed_forward_scale
        result = self.capture(brain, (a, b), lambda: b(a(old(inputs))).sum())
        values = self.values(result)
        self.assertTrue(torch.allclose(torch.tensor(values[("0.1", "weight")]), (b_weight.sum(0)[:, None] * incoming.sum(0)[None]).reshape(-1)))
        self.assertTrue(torch.allclose(torch.tensor(values[("0.2", "weight")]), hidden.sum(0).repeat(2)))
        self.assertEqual(brain.parameter_checksum(), before)
        self.assertEqual([node.training for node in root.modules()], modes)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertIsNotNone(inputs.grad)
        self.assertEqual(result.before_selected_sha256, result.after_selected_sha256)
        self.assertFalse(result.changed)

    def test_streaming_terms_equal_one_objective_under_one_source(self):
        brain, _, old, a, b = self.standard()
        inputs = torch.tensor([[1., 2.], [3., 4.]])
        full = self.capture(brain, (a, b), lambda: b(a(old(inputs))).sum() * .25)
        def terms():
            for row in inputs:
                yield b(a(old(row[None]))).sum() * .25
        streamed = self.capture(brain, (a, b), terms)
        self.assertAlmostEqual(full.loss, streamed.loss, places=6)
        self.assertEqual(streamed.terms, 2)
        self.assertEqual(self.values(full), self.values(streamed))
        self.assertAlmostEqual(full.dot(streamed), full.dot(full), places=12)

    def test_standard_apply_changes_only_selected_native_contacts(self):
        brain, _, old, a, b = self.standard(b_value=0)
        old_before = tuple(value.clone() for value in old.authoritative_packed_tensors())
        before, rng = brain.parameter_checksum(), torch.get_rng_state().clone()
        result = self.capture(brain, (a, b), lambda: b(a(old(torch.ones((2, 2))))).sum(), apply=True, learning_rate=100.)
        self.assertTrue(result.applied)
        self.assertTrue(result.changed)
        self.assertNotEqual(result.before_selected_sha256, result.after_selected_sha256)
        self.assertNotEqual(brain.parameter_checksum(), before)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(old_before, old.authoritative_packed_tensors())))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_standard_existing_core_ffn_updates_without_new_memory_layers(self):
        with M.native_packed_initialization(torch.Generator().manual_seed(31)):
            root = nn.Module()
            root.context = M.PackedAdaptiveBitLinear(2, 2, bias=False)
            root.feed_forward = M.SwiGLU(2, 3)
        for projection in (root.context, root.feed_forward.up, root.feed_forward.down):
            projection.fill_ternary_(1)
        root.feed_forward.up.add_parallel_connection_(0, 1, sign=1, strength=4)
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), parameter_checksum=lambda: standard_checksum(root))
        selected = root.feed_forward.up, root.feed_forward.down
        modules = tuple((name, id(module)) for name, module in root.named_modules())
        original = tuple(value.clone() for value in root.context.authoritative_packed_tensors())
        objective = lambda: root.feed_forward(root.context(torch.ones((1, 2)))).sum()
        dry = self.capture(brain, selected, objective)
        self.assertFalse(dry.changed)
        self.assertEqual(dry.selected_owners, (
            {"name": "0.feed_forward.up", "shape": [6, 2], "bias": False, "family": "standard"},
            {"name": "0.feed_forward.down", "shape": [2, 3], "bias": False, "family": "standard"}))
        changed = self.capture(brain, selected, objective, apply=True, learning_rate=100.)
        self.assertTrue(changed.changed)
        self.assertEqual(tuple((name, id(module)) for name, module in root.named_modules()), modules)
        self.assertTrue(all(torch.equal(left, right) for left, right in zip(original, root.context.authoritative_packed_tensors())))
        self.assertNotIn("nap_levels", root.feed_forward._modules)
        exported = changed.selected_owners
        exported[0]["shape"][0] = 999
        self.assertEqual(changed.selected_owners[0]["shape"], [6, 2])

    def test_standard_direct_update_keeps_native_saturation_contact_growth(self):
        brain, root, frozen, selected, _unused = self.standard()
        selected._connection_state.fill_(15)  # Existing native16 strength=16.
        before = tuple(value.clone() for value in frozen.authoritative_packed_tensors())
        dimensions = selected.out_features, selected.in_features
        result = self.capture(brain, (selected,), lambda: -selected(torch.ones((1, 2))).sum(),
            apply=True, learning_rate=100.)
        self.assertTrue(result.changed)
        self.assertGreater(len(selected.parallel_connections), 0)
        self.assertEqual((selected.out_features, selected.in_features), dimensions)
        self.assertTrue(all(torch.equal(left, right) for left, right in zip(before, frozen.authoritative_packed_tensors())))
        self.assertFalse(any("nap" in name for name, _ in root.named_modules()))

    def test_ultra_actual_deferred_gradients_and_discard_match_dense_chain(self):
        brain, _, old, a, b = self.ultra()
        before = brain.parameter_checksum()
        inputs = torch.tensor([[1., 2.], [3., 4.]])
        result = self.capture(brain, (a, b), lambda: b(a(old(inputs))).sum())
        self.assertEqual(self.values(result), {("a", "weight"): [20., 20.], ("b", "weight"): [20., 20.]})
        self.assertEqual(brain.parameter_checksum(), before)
        self.assertFalse(result.changed)
        repeated = self.capture(brain, (a, b), lambda: b(a(old(inputs))).sum())
        self.assertEqual(result.dot(repeated), 1600.)

    def test_ultra_apply_only_selected_and_parallel_contacts_count_in_dot(self):
        brain, _, old, a, b = self.ultra(parallel=True)
        inputs = torch.ones((1, 2))
        before_old = old.owner.get_extra_state()
        record = self.capture(brain, (a, b), lambda: b(a(old(inputs))).sum())
        values = self.values(record)
        parallel = [value for (name, stream), value in values.items() if stream.startswith("parallel-")]
        self.assertEqual(parallel, [[4.]])
        expected = sum(value * value for vector in values.values() for value in vector)
        self.assertEqual(record.dot(record), expected)
        learned = self.capture(brain, (a, b), lambda: b(a(old(inputs))).sum(), apply=True, learning_rate=100.)
        self.assertTrue(learned.applied)
        self.assertTrue(learned.changed)
        self.assertEqual(old.owner.get_extra_state(), before_old)

    def test_ultra_existing_core_mixed_rates_and_embedding_owner_update_directly(self):
        def projection(name, rows, columns, rate, *, embedding=False):
            matrix = C.UltraConnectionMatrix.from_values(rows, columns, [1] * (rows * columns),
                [4] * (rows * columns))
            owner = U.UltraTorchMatrixOwner(name, matrix, scale=1., learning_rate=rate,
                resources=T.ResourceHooks(lambda count, purpose: self.policy.reserve_ram(count, purpose), lambda lease: lease.release()))
            self.ultra_owners.append(owner)
            return U.UltraPackedEmbedding(owner) if embedding else U.UltraPackedLinear(owner)
        root = nn.Module()
        root.embedding = projection("core.embedding", 3, 2, .25, embedding=True)
        root.up = projection("core.up", 6, 2, .5)
        root.down = projection("core.down", 2, 3, 2.)
        root.frozen = projection("core.frozen", 2, 2, 7.)
        root.__dict__["_ultra_native_owner_registry"] = tuple(module.owner for module in
            (root.embedding, root.up, root.down, root.frozen))
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), parameter_checksum=lambda: F.ultra_native_checksum((root,)))
        rates = tuple(owner.learning_rate for owner in root.__dict__["_ultra_native_owner_registry"])
        original = root.frozen.owner.get_extra_state()
        geometry = tuple((name, id(module)) for name, module in root.named_modules())
        def objective():
            inputs = root.frozen(root.embedding(torch.tensor([0, 2], dtype=torch.long)))
            gate, value = root.up(inputs).chunk(2, -1)
            return root.down(torch.nn.functional.silu(gate) * value).sum()
        selected = root.embedding.owner, root.up, root.down
        dry = self.capture(brain, selected, objective)
        self.assertFalse(dry.changed)
        self.assertTrue(any(name == "core.embedding" for name, _stream, _start, _values in dry.tiles()))
        result = self.capture(brain, selected, objective, apply=True, learning_rate=1.)
        self.assertTrue(result.changed)
        self.assertEqual(tuple(owner.learning_rate for owner in root.__dict__["_ultra_native_owner_registry"]), rates)
        self.assertEqual(root.frozen.owner.get_extra_state(), original)
        self.assertEqual(tuple((name, id(module)) for name, module in root.named_modules()), geometry)
        self.assertEqual({row["name"] for row in result.selected_owners}, {"core.embedding", "core.up", "core.down"})
        self.assertTrue(all(row["family"] == "ultra" for row in result.selected_owners))

    def test_ultra_direct_update_keeps_native_saturation_contact_growth(self):
        matrix = C.UltraConnectionMatrix.from_values(1, 1, [1], [26])
        owner = U.UltraTorchMatrixOwner("core.saturated", matrix, scale=1., learning_rate=1.,
            resources=T.ResourceHooks(lambda count, purpose: self.policy.reserve_ram(count, purpose), lambda lease: lease.release()))
        self.ultra_owners.append(owner)
        projection = U.UltraPackedLinear(owner)
        root = nn.ModuleList((projection,))
        root.__dict__["_ultra_native_owner_registry"] = (owner,)
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), parameter_checksum=lambda: F.ultra_native_checksum((root,)))
        record = self.capture(brain, (projection,), lambda: -projection(torch.ones((1, 1))).sum(), apply=True)
        self.assertTrue(record.changed)
        self.assertGreater(len(owner.matrix.parallel), 0)
        self.assertEqual(owner.matrix.shape, (1, 1))
        self.assertEqual(record.selected_owners, ({"name": "core.saturated", "shape": [1, 1], "bias": False, "family": "ultra"},))

    def test_ultra_operation_rate_is_equal_across_different_existing_owner_defaults(self):
        views = []
        for name, rate in (("core.slow", .25), ("core.fast", 2.)):
            matrix = C.UltraConnectionMatrix.from_values(1, 1, [1], [4])
            owner = U.UltraTorchMatrixOwner(name, matrix, scale=1., learning_rate=rate,
                resources=T.ResourceHooks(lambda count, purpose: self.policy.reserve_ram(count, purpose), lambda lease: lease.release()))
            self.ultra_owners.append(owner)
            views.append(U.UltraPackedLinear(owner))
        root = nn.ModuleList(views)
        root.__dict__["_ultra_native_owner_registry"] = tuple(view.owner for view in views)
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory.name,
            _trainable_modules=lambda: (root,), parameter_checksum=lambda: F.ultra_native_checksum((root,)))
        record = self.capture(brain, tuple(views), lambda: sum(view(torch.ones((1, 1))).sum() for view in views),
            apply=True, learning_rate=1.)
        self.assertTrue(record.changed)
        self.assertEqual([view.owner.matrix.contact(0, 0).weight for view in views], [3, 3])
        self.assertEqual([view.owner.learning_rate for view in views], [.25, 2.])
        self.assertEqual([tile.tolist() for _name, _stream, _start, tile in record.tiles()], [[1.], [1.]])

    def test_capture_uses_native_versions_and_never_scans_whole_brain(self):
        for factory in (self.standard, self.ultra):
            brain, _, old, a, b = factory()
            before = component_source_identity(brain)
            with self.subTest(family=factory.__name__), patch.object(brain, "parameter_checksum",
                    side_effect=AssertionError("whole-brain checksum must not run")):
                result = self.capture(brain, (a, b), lambda: b(a(old(torch.ones((1, 2))))).sum())
            self.assertEqual(component_source_identity(brain), before)
            self.assertEqual(result.source_sha256, before)
            self.assertEqual(len(result.before_selected_sha256), 64)
            self.assertFalse(result.changed)

    def test_ultra_no_update_finish_retires_without_restoring_source_epoch(self):
        from omni_core.ultra_native_learning import _DeferredStep
        brain, _, _, a, b = self.ultra()
        owners = (a.owner, b.owner)
        before = tuple(owner.generation_signature() for owner in owners)
        step = _DeferredStep(owners, sum(owner.logical_ternary_parameter_count for owner in owners)).begin()
        b(a(torch.ones((1, 2)))).sum().backward()
        self.assertTrue(all(entry.calls for entry in step.entries))
        step.finish_without_update()
        self.assertEqual(tuple(owner.generation_signature() for owner in owners), before)
        self.assertFalse(step.committed)
        self.assertFalse(step.transaction.active)
        self.assertEqual(step.phase, "finished")
        self.assertFalse(step.installed)
        with self.assertRaisesRegex(RuntimeError, "successful collecting"):
            step.finish_without_update()

    def test_callback_failure_discards_partial_stream_without_publishing(self):
        for kind in (self.standard, self.ultra):
            brain, _, old, a, b = kind()
            before = brain.parameter_checksum()
            def terms():
                yield b(a(old(torch.ones((1, 2))))).sum()
                raise RuntimeError("second term failed")
            with self.subTest(kind=kind.__name__), self.assertRaisesRegex(RuntimeError, "second term failed"):
                self.capture(brain, (a, b), terms, apply=True)
            self.assertEqual(brain.parameter_checksum(), before)

    def test_invalid_or_missing_loss_terms_never_count_as_completed(self):
        brain, _, old, a, b = self.standard()
        for bad in (lambda: torch.tensor(1.), lambda: torch.tensor(float("nan"), requires_grad=True),
                lambda: iter(()), lambda: iter((None,)), lambda: torch.ones(2, requires_grad=True),
                lambda: torch.tensor(1., requires_grad=True), lambda: None):
            with self.subTest(callback=bad), self.assertRaises(ValueError):
                self.capture(brain, (a, b), bad)

    def test_foreign_duplicate_and_mixed_selected_owners_are_rejected(self):
        brain, _, _, a, b = self.standard()
        other_brain, _, _, foreign, _ = self.ultra()
        for selected in ((a, a), (a, foreign), (), [a, b]):
            with self.subTest(selected=type(selected)), self.assertRaises(ValueError):
                self.capture(brain, selected, lambda: self.fail("invalid selection computed loss"))

    def test_different_sources_or_coordinates_cannot_be_compared(self):
        brain, _, old, a, b = self.standard()
        first = self.capture(brain, (a, b), lambda: b(a(old(torch.ones((1, 2))))).sum())
        other = self.capture(brain, (a,), lambda: b(a(old(torch.ones((1, 2))))).sum())
        with self.assertRaisesRegex(ValueError, "identical actual"):
            first.dot(other)
        a.fill_ternary_(-1)
        changed = self.capture(brain, (a, b), lambda: b(a(old(torch.ones((1, 2))))).sum())
        with self.assertRaisesRegex(ValueError, "identical actual"):
            first.dot(changed)

    def test_selected_drive_spill_and_explicit_close_release_owned_files(self):
        self.policy.force_spill = True
        brain, _, old, a, b = self.standard()
        result = self.capture(brain, (a, b), lambda: b(a(old(torch.ones((1, 2))))).sum())
        self.assertGreater(result.dot(result), 0.)
        self.assertTrue(any(path.exists() for path in self.policy.files))
        result.close()
        self.assertTrue(all(not path.exists() for path in self.policy.files))
        self.assertEqual(self.policy.held, 0)
        with self.assertRaisesRegex(RuntimeError, "lifetime"):
            list(result.tiles())

    def test_ram_refusal_does_not_use_unselected_storage(self):
        self.policy.force_spill, self.policy.no_spill = True, True
        brain, _, _, a, b = self.standard()
        with self.assertRaises(NeuralStateResourcePause):
            self.capture(brain, (a, b), lambda: self.fail("unadmitted work ran"))
        self.assertEqual(self.policy.files, [])

    def test_stop_between_terms_discards_without_updates(self):
        brain, _, old, a, b = self.standard()
        before, stopped = brain.parameter_checksum(), False
        def terms():
            nonlocal stopped
            yield b(a(old(torch.ones((1, 2))))).sum()
            stopped = True
            yield b(a(old(torch.ones((1, 2))))).sum()
        with self.assertRaises(InterruptedError):
            self.capture(brain, (a, b), terms, apply=True, cancelled=lambda: stopped)
        self.assertEqual(brain.parameter_checksum(), before)

    def test_record_repartitions_unaligned_tiles_without_dropping_or_repeating_values(self):
        with N.NapGradientRecord(self.policy, self.directory.name, (("a", "weight", 400),), "a" * 64, 2 ** 20) as record:
            record._add("a", "weight", 100, torch.arange(260, dtype=torch.float64))
            record._add("a", "weight", 110, torch.ones(3, dtype=torch.float64))
            record._seal(loss=1., terms=1, applied=False)
            dense = torch.zeros(400, dtype=torch.float64)
            for _owner, _stream, start, values in record.tiles():
                self.assertLessEqual(values.numel(), 128)
                dense[start:start + values.numel()] = values
            expected = torch.zeros(400, dtype=torch.float64)
            expected[100:360] = torch.arange(260, dtype=torch.float64)
            expected[110:113] += 1
            self.assertTrue(torch.equal(dense, expected))
            self.assertEqual(record.dot(record), float(expected.square().sum()))

    def test_postcommit_result_failure_reports_committed_native_update(self):
        brain, _, old, a, b = self.standard(b_value=0)
        before = brain.parameter_checksum()
        with patch.object(N.NapGradientRecord, "_seal", side_effect=RuntimeError("retaining result failed")):
            with self.assertRaisesRegex(RuntimeError, "retaining result failed") as failure:
                self.capture(brain, (a, b), lambda: b(a(old(torch.ones((2, 2))))).sum(), apply=True, learning_rate=100.)
        self.assertTrue(failure.exception.nap_native_update_committed)
        self.assertNotEqual(brain.parameter_checksum(), before)
        self.assertEqual(self.policy.held, 0)


from tests.engine import test_basic_learning as BL


class BasicNapGradientTests(unittest.TestCase):
    setUpClass = classmethod(BL.BasicLearningCases.setUpClass.__func__)
    retire_native = classmethod(BL.BasicLearningCases.retire_native.__func__)
    retire_scratch = BL.BasicLearningCases.retire_scratch
    pager = BL.BasicLearningCases.pager
    bind_activity = BL.BasicLearningCases.bind_activity
    born = BL.BasicLearningCases.born
    matrix = BL.BasicLearningCases.matrix
    raw = staticmethod(BL.BasicLearningCases.raw)

    def setUp(self):
        BL.BasicLearningCases.setUp(self)
        identity = patch.object(S, "policy_source_identity", side_effect=component_source_identity)
        identity.start()
        self.addCleanup(identity.stop)

    def fixture(self):
        domain = self.born(declarations=(
            BL.F.BasicMatrixDeclaration("old", BL.BasicOwnerLayout(2, 2), .125),
            BL.F.BasicMatrixDeclaration("a", BL.BasicOwnerLayout(1, 2), .125),
            BL.F.BasicMatrixDeclaration("b", BL.BasicOwnerLayout(2, 1), .125)))
        def checksum():
            digest = hashlib.sha256()
            for name, owner in domain._owners.items():
                digest.update(name.encode())
                for field, value in owner._digests(): digest.update(field.encode()); digest.update(value)
            return digest.hexdigest()
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory,
            _trainable_modules=lambda: (domain.root,), parameter_checksum=checksum)
        return domain, brain, domain._owners["old"], domain._owners["a"], domain._owners["b"]

    def test_basic_full_native_capture_preserves_actual_head_rng_and_contacts(self):
        domain, brain, old, a, b = self.fixture()
        before, head, rng = brain.parameter_checksum(), domain._learning_head, domain._rng_state()
        inputs = torch.tensor([[1., 2.], [3., 4.]])
        old_weight, _ = self.matrix(old)
        a_weight, _ = self.matrix(a)
        b_weight, _ = self.matrix(b)
        incoming = inputs @ old_weight.T
        hidden = incoming @ a_weight.T
        with N.nap_gradient_step(brain, (a, b), lambda: b(a(old(inputs))).sum(),
                apply=False, learning_rate=1.) as result:
            captured = {(name, stream): values for name, stream, _start, values in result.tiles()}
            a_name = next(name for name, stream in captured if name.endswith("a"))
            b_name = next(name for name, stream in captured if name.endswith("b"))
            self.assertTrue(torch.allclose(captured[(a_name, "weight")],
                (b_weight.sum(0)[:, None] * incoming.sum(0)[None]).reshape(-1).double(), atol=1e-7))
            self.assertTrue(torch.allclose(captured[(b_name, "weight")], hidden.sum(0).repeat(2).double(), atol=1e-7))
            self.assertEqual(brain.parameter_checksum(), before)
            self.assertIs(domain._learning_head, head)
            self.assertTrue(torch.equal(domain._rng_state(), rng))
            self.assertEqual(result.before_selected_sha256, result.after_selected_sha256)
            self.assertFalse(result.changed)
        self.assertIsNone(domain._learning_step)

    def test_basic_apply_is_partitioned_and_missing_callback_term_discards(self):
        domain, brain, old, a, b = self.fixture()
        old_before, before = old._digests(), brain.parameter_checksum()
        inputs = torch.ones((2, 2))
        def broken():
            yield b(a(old(inputs))).sum()
            yield None
        with self.assertRaises(ValueError):
            N.nap_gradient_step(brain, (a, b), broken, apply=True, learning_rate=1.)
        self.assertEqual(brain.parameter_checksum(), before)
        with N.nap_gradient_step(brain, (a, b), lambda: b(a(old(inputs))).sum() * 1000,
                apply=True, learning_rate=1.) as result:
            self.assertTrue(result.applied)
            self.assertTrue(result.changed)
            self.assertEqual(old._digests(), old_before)
            self.assertEqual(result.terms, 1)
        self.assertIsNone(domain._learning_step)

    def test_basic_selected_fingerprint_pins_only_actual_selected_sources(self):
        domain, brain, old, a, b = self.fixture()
        _roots, _modules, family, entries, _schema, _parallels = N._inventory(brain, (a, b))
        before = component_source_identity(brain)
        with patch.object(domain.pager, "pin_cpu_source", wraps=domain.pager.pin_cpu_source) as pin:
            value = N._selected_sha256(brain, family, entries, None)
        self.assertEqual(len(value), 64)
        self.assertEqual([call.args[0] for call in pin.call_args_list], [a, b])
        self.assertEqual(component_source_identity(brain), before)

    def test_basic_existing_core_ffn_updates_original_plain_streams_without_growth(self):
        domain = self.born(declarations=(
            BL.F.BasicMatrixDeclaration("context", BL.BasicOwnerLayout(3, 3), .125),
            BL.F.BasicMatrixDeclaration("up", BL.BasicOwnerLayout(8, 3, True), .125),
            BL.F.BasicMatrixDeclaration("down", BL.BasicOwnerLayout(3, 4, True), .125)))
        context, up, down = (domain._owners[name] for name in ("context", "up", "down"))
        brain = SimpleNamespace(resource_policy=self.policy, _live_paging_cache_directory=self.directory,
            _trainable_modules=lambda: (domain.root,),
            parameter_checksum=lambda: self.fail("direct gradient operation scanned the whole brain"))
        original = context._digests()
        geometry = tuple((name, id(owner), id(owner.layout), owner.layout.rows, owner.layout.columns)
            for name, owner in domain._owners.items())
        inputs = torch.arange(1, 10, dtype=torch.float32).reshape(3, 3)
        def objective():
            gate, value = up(context(inputs)).chunk(2, -1)
            return down(torch.nn.functional.silu(gate) * value).sum() * 10000
        before = component_source_identity(brain)
        with N.nap_gradient_step(brain, (up, down), objective, apply=False, learning_rate=1.) as captured:
            self.assertFalse(captured.changed)
            self.assertEqual(component_source_identity(brain), before)
            self.assertEqual({tuple(row["shape"]) for row in captured.selected_owners}, {(8, 3), (3, 4)})
            self.assertTrue(all(row["family"] == "basic" and row["bias"] for row in captured.selected_owners))
        with N.nap_gradient_step(brain, (up, down), objective, apply=True, learning_rate=1.) as applied:
            self.assertTrue(applied.changed)
            self.assertEqual(context._digests(), original)
            self.assertEqual(tuple((name, id(owner), id(owner.layout), owner.layout.rows, owner.layout.columns)
                for name, owner in domain._owners.items()), geometry)
            self.assertFalse(any("nap" in name or "strength" in name for name, _ in domain.root.named_buffers()))


if __name__ == "__main__": unittest.main()
