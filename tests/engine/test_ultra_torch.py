"""Bounded CPU tensor/operator contracts; no brain, model, GPU or saved instances."""
from __future__ import annotations

import copy
import gc
import importlib
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


PACKAGE = "_omni_ultra_torch_operator_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
operators = importlib.import_module(PACKAGE + ".ultra_torch")
connections = importlib.import_module(PACKAGE + ".ultra_connections")
native = importlib.import_module(PACKAGE + ".ultra_native_kernel")
temporal = importlib.import_module(PACKAGE + ".ultra_temporal")


class QuotaFailure(RuntimeError):
    pass


class Ledger:
    def __init__(self):
        self.held = {}
        self.serial = 0
        self.fail_label = None

    def reserve(self, size, label):
        if self.fail_label and self.fail_label in label:
            raise QuotaFailure(label)
        self.serial += 1
        self.held[self.serial] = size
        return self.serial

    def release(self, token):
        if token not in self.held:
            raise AssertionError("Torch adapter reservation released twice")
        del self.held[token]

    def hooks(self):
        return temporal.ResourceHooks(self.reserve, self.release)


class RecordingExecutor(native.UltraProjectionExecutor):
    def __init__(self):
        super().__init__()
        self.invocations = []

    def _run(self, matrix, values, *, transpose):
        elements = len(values) * (matrix.rows + matrix.columns)
        if elements > native.MAX_INVOCATION_VECTOR_ELEMENTS:
            raise AssertionError("adapter exceeded the native activity envelope")
        self.invocations.append((matrix.shape, len(values), transpose))
        return super()._run(matrix, values, transpose=transpose)


def matrix(rows, columns, values=None, strengths=None):
    return connections.UltraConnectionMatrix.from_values(rows, columns,
        [0] * (rows * columns) if values is None else values, strengths)


def owner(value=None, **settings):
    return operators.UltraTorchMatrixOwner("brain/projection", value or matrix(1, 1), **settings)


def dense(value):
    result = torch.tensor(value.decode_tile(0, value.rows, 0, value.columns), dtype=torch.float64)
    for contact in value.parallel.iter_contacts():
        result[contact.row, contact.column] += contact.weight
    return result


class UltraTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_forward_and_input_adjoint_include_all_strengths_parallel_contacts_and_bias(self):
        packed = matrix(2, 3, [1, -1, 0, -1, 1, 1], [26, 17, 1, 5, 19, 8])
        packed = packed.with_parallel_contact(0, 1, sign=1, strength=21)
        packed = packed.with_parallel_contact(0, 1, sign=-1, strength=2)
        bias = matrix(1, 2, [1, -1], [9, 23]).with_parallel_contact(0, 0, sign=1, strength=4)
        canonical = owner(packed, bias=bias, scale=0.25)
        layer = operators.UltraPackedLinear(canonical).eval()
        inputs = torch.tensor([[2., -3., 1.], [-4., 1., 0.]], dtype=torch.float64, requires_grad=True)
        downstream = torch.tensor([[1., 3.], [-2., 4.]], dtype=torch.float64)
        before = canonical.get_extra_state()
        actual = layer(inputs)
        expected = (inputs.detach().matmul(dense(packed).t()) + dense(bias)) * 0.25
        self.assertTrue(torch.equal(actual, expected))
        actual.backward(downstream)
        self.assertTrue(torch.equal(inputs.grad, downstream.matmul(dense(packed)) * 0.25))
        self.assertEqual(canonical.get_extra_state(), before)

    def test_forward_is_read_only_and_registered_state_contains_no_float_master(self):
        canonical = owner(matrix(2, 2, [1, 0, -1, 1]))
        layer = operators.UltraPackedLinear(canonical)
        before = canonical.get_extra_state()
        output = layer(torch.ones((1, 2), dtype=torch.float64))
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertEqual(tuple(layer.parameters()), ())
        self.assertEqual(set(layer.state_dict()), {"_extra_state", "owner._extra_state"})
        self.assertEqual(set(dict(layer.named_buffers())), {"owner._autograd_trigger"})
        self.assertEqual(layer.owner._autograd_trigger.numel(), 1)
        self.assertTrue(output.requires_grad)
        for stream in ("signs", "strengths", "resistance"):
            self.assertIs(type(before["matrix"][stream]), bytes)

    def test_double_precision_input_gradient_passes_finite_difference_check(self):
        packed = matrix(2, 3, [1, -1, 1, 0, 1, -1], [26, 3, 19, 1, 21, 7])
        packed = packed.with_parallel_contact(1, 0, sign=1, strength=11)
        bias = matrix(1, 2, [1, -1], [3, 14])
        layer = operators.UltraPackedLinear(owner(packed, bias=bias, scale=0.37)).eval()
        values = torch.tensor([[0.13, -0.29, 0.41]], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(layer, (values,), eps=1e-6, atol=1e-7, rtol=1e-6))

    def test_first_layer_backward_without_input_requires_grad_learns_discrete_contacts(self):
        canonical = owner(learning_rate=0.5)
        layer = operators.UltraPackedLinear(canonical)
        inputs = torch.ones((1, 1), dtype=torch.float64)
        loss = (layer(inputs) - 1).square().mean()
        loss.backward()
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 1)
        self.assertEqual(float((layer.eval()(inputs) - 1).square().mean()), 0)
        self.assertEqual(canonical.revision, 1)

    def test_input_adjoint_uses_forward_contacts_after_an_intervening_local_update(self):
        canonical = owner(matrix(1, 1, [1], [3]), learning_rate=1)
        layer = operators.UltraPackedLinear(canonical)
        inputs = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        old_output = layer(inputs)
        canonical.learn_from_gradient(inputs.detach(), torch.ones_like(inputs))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 2)
        old_output.sum().backward()
        self.assertEqual(float(inputs.grad), 3)
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 1)

    def test_retained_graph_does_not_apply_the_same_local_credit_twice(self):
        canonical = owner(matrix(1, 1, [1], [3]), learning_rate=1)
        layer = operators.UltraPackedLinear(canonical)
        inputs = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        output = layer(inputs)
        output.sum().backward(retain_graph=True)
        committed = canonical.get_extra_state()
        output.sum().backward()
        self.assertEqual(canonical.get_extra_state(), committed)
        self.assertEqual(float(inputs.grad), 6)

    def test_persistent_subthreshold_eligibility_survives_state_restore(self):
        canonical = owner(learning_rate=1)
        for _ in range(6):
            canonical.learn_from_gradient(torch.ones((1, 1)), torch.full((1, 1), 0.1))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 0)
        saved = canonical.get_extra_state()
        self.assertNotEqual(saved["eligibility"], b"\x00\x00")
        restored = owner(learning_rate=1)
        restored.set_extra_state(saved)
        for _ in range(5):
            restored.learn_from_gradient(torch.ones((1, 1)), torch.full((1, 1), 0.1))
        self.assertEqual(restored.matrix.contact(0, 0).weight, -1)
        self.assertEqual(canonical.get_extra_state(), saved)

    def test_parallel_contact_identity_and_resistance_are_independent_during_learning(self):
        packed = matrix(1, 1, [1], [26]).with_parallel_contact(0, 0, sign=1, strength=26, resistance=15)
        canonical = owner(packed, learning_rate=1)
        original = tuple(canonical.matrix.parallel.iter_contacts())[0]
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        repeated = tuple(canonical.matrix.parallel.iter_contacts())[0]
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 25)
        self.assertEqual(repeated.weight, 26)
        self.assertEqual(repeated.contact_id, original.contact_id)
        self.assertEqual(repeated.resistance, 15)
        self.assertNotEqual(canonical.get_extra_state()["eligibility"][-2:], b"\x00\x00")

    def test_bias_companion_learning_is_separate_storage_but_one_atomic_commit(self):
        canonical = owner(matrix(1, 1), bias=matrix(1, 1), learning_rate=1)
        before = canonical.get_extra_state()
        original = connections.UltraConnectionMatrix.apply_eligibility
        calls = []

        def fail_bias(value, entries, **options):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("bias candidate failed")
            return original(value, entries, **options)

        with patch.object(connections.UltraConnectionMatrix, "apply_eligibility", fail_bias):
            with self.assertRaisesRegex(RuntimeError, "bias candidate"):
                canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)), use_bias=True)
        self.assertEqual(canonical.get_extra_state(), before)
        changed = canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)), use_bias=True)
        self.assertEqual(changed, 2)
        self.assertEqual(canonical.matrix.shape, (1, 1))
        self.assertEqual(canonical.bias_matrix.shape, (1, 1))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, -1)
        self.assertEqual(canonical.bias_matrix.contact(0, 0).weight, -1)
        self.assertEqual(canonical.revision, 1)

    def test_late_quota_failure_does_not_commit_weight_or_bias_or_leak(self):
        ledger = Ledger()
        canonical = owner(matrix(1, 1), bias=matrix(1, 1), learning_rate=1, resources=ledger.hooks())
        before, held = canonical.get_extra_state(), dict(ledger.held)
        ledger.fail_label = "packed-bias loss-gradient"
        with self.assertRaises(QuotaFailure):
            canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)), use_bias=True)
        gc.collect()
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertEqual(ledger.held, held)

    def test_bounded_projection_and_batch_tiling_preserve_every_record(self):
        executor = RecordingExecutor()
        packed = matrix(5, 7, [1] * 35, [26] * 35).with_parallel_contact(4, 6, sign=-1, strength=25)
        canonical = owner(packed, executor=executor)
        layer = operators.UltraPackedLinear(canonical).eval()
        inputs = torch.arange(6 * 7, dtype=torch.float64).reshape(2, 3, 7).transpose(0, 1).requires_grad_(True)
        with patch.object(operators, "_ROW_TILE", 2), patch.object(operators, "_COLUMN_TILE", 3), patch.object(operators, "_BATCH_TILE", 2):
            output = layer(inputs)
            output.sum().backward()
        self.assertTrue(torch.equal(output, inputs.detach().matmul(dense(packed).t())))
        self.assertTrue(torch.equal(inputs.grad, torch.ones_like(output).matmul(dense(packed))))
        self.assertGreater(len(executor.invocations), 10)
        self.assertTrue(all(rows <= 2 and columns <= 3 and batch <= 2 for (rows, columns), batch, _ in executor.invocations))

    def test_resident_tile_grant_counts_original_parallel_contacts(self):
        if not operators._REPEAT_COUNT_RUNTIME or not connections._slice_runtime.initialize_at_worker_startup():
            self.skipTest("qualified native startup witness unavailable")
        count = connections._quiet_resident_projection_repeat_count
        plain = matrix(2, 3)
        self.assertIsNone(count(plain, 1, 1, 2, 1))
        repeats = [connections.UltraContact(i % 2, i % 3, i % 3 - 1, i % 26 + 1, i % 16) for i in range(4096)]
        packed = plain.with_parallel_contacts(repeats)
        expected = sum(contact.row == 1 and contact.column == 2 for contact in repeats)
        self.assertEqual(count(packed, 1, 1, 2, 1), expected)
        with patch.object(connections.UltraParallelContacts, "iter_contacts"):
            self.assertIsNone(count(packed, 1, 1, 2, 1))

    def test_one_vector_larger_than_native_activity_envelope_is_projection_tiled(self):
        width = native.MAX_INVOCATION_VECTOR_ELEMENTS + 3
        packed = connections.UltraConnectionMatrix.from_values(1, width, (1 for _ in range(width)))
        packed = packed.with_parallel_contact(0, width - 1, sign=1, strength=26)
        executor = RecordingExecutor()
        layer = operators.UltraPackedLinear(owner(packed, executor=executor)).eval()
        inputs = torch.ones((1, width), dtype=torch.float64)
        with torch.no_grad():
            output = layer(inputs)
        self.assertEqual(float(output), width + 26)
        self.assertGreater(len(executor.invocations), 1)

    def test_state_dict_interop_uses_only_a_scoped_builtin_bytes_allowlist(self):
        canonical = owner(matrix(2, 2, [1, 0, -1, 1]), bias=matrix(1, 2, [1, -1]), learning_rate=1)
        layer = operators.UltraPackedLinear(canonical)
        canonical.learn_from_gradient(torch.ones((1, 2)), torch.full((1, 2), 0.2), use_bias=True)
        memory = io.BytesIO()
        torch.save(layer.state_dict(), memory)
        memory.seek(0)
        # Torch2.13 rejects even builtin bytes by default. This interoperability
        # test permits that single builtin only inside its context; the engine's
        # actual checkpoint/import protocol does not use untrusted torch.load.
        with torch.serialization.safe_globals([bytes]):
            saved = torch.load(memory, map_location="cpu", weights_only=True)
        target = operators.UltraPackedLinear(owner(matrix(2, 2), bias=matrix(1, 2)))
        target.load_state_dict(saved)
        self.assertEqual(target.owner.get_extra_state(), canonical.get_extra_state())
        inputs = torch.tensor([[2., 3.]], dtype=torch.float64)
        self.assertTrue(torch.equal(target.eval()(inputs), layer.eval()(inputs)))

    def test_invalid_restore_is_owner_checked_atomic_and_resource_clean(self):
        ledger = Ledger()
        canonical = owner(matrix(1, 1), bias=matrix(1, 1), resources=ledger.hooks())
        before, held = canonical.get_extra_state(), dict(ledger.held)
        changes = [lambda state: state.update(owner_id="other-brain"),
                   lambda state: state.update(version=True),
                   lambda state: state.update(scale=float("nan")),
                   lambda state: state.update(eligibility=b""),
                   lambda state: state.update(bias_eligibility=b""),
                   lambda state: state.update(bias=None),
                   lambda state: state["matrix"].update(signs=b"\xff"),
                   lambda state: state["bias"].update(strengths=b"\x1f")]
        for change in changes:
            saved = copy.deepcopy(before)
            change(saved)
            with self.subTest(change=change), self.assertRaises(ValueError):
                canonical.set_extra_state(saved)
            self.assertEqual(canonical.get_extra_state(), before)
            self.assertEqual(ledger.held, held)

    def test_restore_invalidates_old_learning_but_not_its_read_only_input_adjoint(self):
        canonical = owner(matrix(1, 1, [1], [3]), learning_rate=1)
        layer = operators.UltraPackedLinear(canonical)
        inputs = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        output = layer(inputs)
        saved = canonical.get_extra_state()
        canonical.set_extra_state(saved)
        with self.assertRaisesRegex(ValueError, "predates"):
            output.sum().backward()
        self.assertEqual(canonical.get_extra_state(), saved)
        frozen = operators.UltraPackedLinear(canonical).eval()
        tensor = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        value = frozen(tensor)
        canonical.set_extra_state(saved)
        value.sum().backward()
        self.assertEqual(float(tensor.grad), 3)

    def test_fork_copies_mutable_eligibility_and_keeps_independent_owner(self):
        canonical = owner(matrix(1, 1, [1], [3]), learning_rate=1)
        before = canonical.get_extra_state()
        fork = canonical.fork("brain/private/projection")
        self.assertEqual(fork.matrix, canonical.matrix)
        self.assertIs(fork.matrix.signs, canonical.matrix.signs)
        fork.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertEqual(canonical.get_extra_state(), before)
        self.assertNotEqual(fork.matrix, canonical.matrix)

    def test_graph_snapshot_reservations_end_when_discarded_without_backward(self):
        ledger = Ledger()
        canonical = owner(resources=ledger.hooks())
        layer = operators.UltraPackedLinear(canonical)
        held = dict(ledger.held)
        output = layer(torch.ones((1, 1)))
        self.assertGreater(len(ledger.held), len(held))
        del output
        gc.collect()
        self.assertEqual(ledger.held, held)
        canonical.close()
        canonical.close()
        self.assertEqual(ledger.held, {})

    def test_failed_projection_and_failed_restore_return_all_temporary_resources(self):
        ledger = Ledger()
        canonical = owner(resources=ledger.hooks())
        layer = operators.UltraPackedLinear(canonical)
        before, held = canonical.get_extra_state(), dict(ledger.held)
        ledger.fail_label = "tensor packed projection tile"
        with self.assertRaises(QuotaFailure):
            layer(torch.ones((1, 1)))
        gc.collect()
        self.assertEqual(ledger.held, held)
        self.assertEqual(canonical.get_extra_state(), before)
        ledger.fail_label = "atomic restored packed authority"
        with self.assertRaises(QuotaFailure):
            canonical.set_extra_state(before)
        self.assertEqual(ledger.held, held)
        self.assertEqual(canonical.get_extra_state(), before)

    def test_empty_linear_and_embedding_batches_do_not_change_learning_state(self):
        canonical = owner(matrix(2, 3), learning_rate=1)
        before = canonical.get_extra_state()
        layer = operators.UltraPackedLinear(canonical)
        output = layer(torch.empty((0, 3), dtype=torch.float64))
        self.assertEqual(output.shape, (0, 2))
        output.sum().backward()
        embedding = operators.UltraPackedEmbedding(canonical, dtype=torch.float64)
        embeddings = embedding(torch.empty((0, 2), dtype=torch.long))
        self.assertEqual(embeddings.shape, (0, 2, 3))
        embeddings.sum().backward()
        self.assertEqual(canonical.get_extra_state(), before)

    def test_embedding_gathers_only_real_touched_rows_with_all_strengths_and_parallel_contacts(self):
        packed = matrix(4, 3, [1, 0, -1, -1, 1, 1, 0, -1, 1, 1, 1, 0],
                        [26, 1, 18, 6, 9, 25, 1, 19, 24, 11, 21, 1])
        packed = packed.with_parallel_contact(1, 2, sign=-1, strength=23)
        canonical = owner(packed, scale=0.5)
        embedding = operators.UltraPackedEmbedding(canonical, dtype=torch.float64).eval()
        indices = torch.tensor([[1, 3], [2, 1], [0, 2]], dtype=torch.long).t()
        before = canonical.get_extra_state()
        with patch.object(operators, "_COLUMN_TILE", 2), patch.object(operators, "_BATCH_TILE", 2):
            actual = embedding(indices)
        self.assertTrue(torch.equal(actual, dense(packed)[indices] * 0.5))
        self.assertEqual(canonical.get_extra_state(), before)

    def test_embedding_backward_aggregates_repeated_rows_and_respects_padding(self):
        canonical = owner(matrix(5, 2), learning_rate=1)
        embedding = operators.UltraPackedEmbedding(canonical, padding_idx=0, dtype=torch.float64)
        indices = torch.tensor([0, 1, 1, 3], dtype=torch.long)
        embedding(indices).sum().backward()
        for column in range(2):
            self.assertEqual(canonical.matrix.contact(0, column).weight, 0)
            self.assertEqual(canonical.matrix.contact(1, column).weight, -2)
            self.assertEqual(canonical.matrix.contact(3, column).weight, -1)
            self.assertEqual(canonical.matrix.contact(2, column).weight, 0)
            self.assertEqual(canonical.matrix.contact(4, column).weight, 0)

    def test_embedding_and_projection_views_share_one_actual_packed_owner(self):
        canonical = owner(matrix(3, 2), learning_rate=1)
        embedding = operators.UltraPackedEmbedding(canonical, dtype=torch.float64)
        projection = operators.UltraPackedLinear(canonical)
        self.assertIs(embedding.owner, projection.owner)
        embedding(torch.tensor([1], dtype=torch.long)).sum().backward()
        output = projection.eval()(torch.ones((1, 2), dtype=torch.float64))
        self.assertTrue(torch.equal(output, torch.tensor([[0., -2., 0.]], dtype=torch.float64)))

    def test_invalid_activity_indices_and_closed_snapshots_are_rejected(self):
        canonical = owner(matrix(2, 2))
        layer = operators.UltraPackedLinear(canonical)
        for values in (torch.ones((1, 2), dtype=torch.long), torch.ones((1, 3)), torch.tensor([[float("nan"), 0.]])):
            with self.assertRaises(ValueError):
                layer(values)
        embedding = operators.UltraPackedEmbedding(canonical)
        for indices in (torch.tensor([-1]), torch.tensor([2]), torch.tensor([0.5])):
            with self.assertRaises(ValueError):
                embedding(indices)
        snapshot = canonical.capture_projection()
        snapshot.close()
        with self.assertRaises(ValueError):
            canonical.project(torch.ones((1, 2)), snapshot)

    def test_metaplasticity_defaults_off_without_changing_the_existing_adapter_rule(self):
        canonical = owner(learning_rate=1)
        self.assertFalse(canonical.packed_stability_status()["metaplasticityEnabled"])
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.ones((1, 1)))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, -1)
        self.assertEqual(canonical.matrix.contact(0, 0).resistance, 0)
        self.assertEqual(canonical.get_extra_state()["row_stability"], b"\x00")
        self.assertEqual(canonical.drain_packed_stability_events(), 0)

    def test_enabled_policy_reinforces_contacts_and_rows_once_per_logical_update(self):
        canonical = owner(matrix(1, 2), bias=matrix(1, 1), learning_rate=1)
        canonical.configure_packed_stability(enabled=True, strength=0.025)
        self.assertEqual(canonical._packed_stability_strength, 0.1)
        with patch.object(operators, "_COLUMN_TILE", 1):
            canonical.learn_from_gradient(torch.ones((1, 2)), -torch.ones((1, 1)), use_bias=True)
        for column in range(2):
            self.assertEqual(canonical.matrix.contact(0, column).weight, 1)
            self.assertEqual(canonical.matrix.contact(0, column).resistance, 1)
        saved = canonical.get_extra_state()
        self.assertEqual(saved["row_stability"], b"\x01")
        self.assertEqual(saved["bias_row_stability"], b"\x01")
        self.assertEqual(saved["pending_stability_events"], 1)
        self.assertEqual(canonical.bias_matrix.contact(0, 0).resistance, 1)
        self.assertEqual(canonical.drain_packed_stability_events(), 1)
        self.assertEqual(canonical.drain_packed_stability_events(), 0)

    def test_source_coefficient_resists_further_movement_but_never_hard_freezes_it(self):
        canonical = owner(learning_rate=1)
        canonical.configure_packed_stability(enabled=True, strength=0.025)
        canonical.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)))
        canonical.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 1)
        self.assertEqual(canonical.get_extra_state()["row_stability"], b"\x01")
        canonical.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 2)
        self.assertEqual(canonical.get_extra_state()["row_stability"], b"\x02")
        self.assertEqual(canonical.get_extra_state()["pending_stability_events"], 2)

    def test_contrary_learning_changes_content_without_age_or_resistance_decay(self):
        canonical = owner(learning_rate=1)
        canonical.configure_metaplasticity(enabled=True, strength=0.025)
        canonical.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)))
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.full((1, 1), 3.0))
        contact = canonical.matrix.contact(0, 0)
        self.assertEqual(contact.weight, 0)
        self.assertEqual(contact.resistance, 2)
        self.assertEqual(canonical.get_extra_state()["row_stability"], b"\x02")
        before = canonical.get_extra_state()
        for _ in range(3):
            operators.UltraPackedLinear(canonical).eval()(torch.ones((1, 1)))
        self.assertEqual(canonical.get_extra_state(), before)

    def test_metaplastic_policy_uses_source_physical_rate_over_scale_conversion(self):
        canonical = owner(learning_rate=1, scale=0.25)
        canonical.configure_packed_stability(enabled=True, strength=0.025)
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.full((1, 1), -0.25))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 1)
        self.assertEqual(canonical.matrix.contact(0, 0).resistance, 1)

    def test_parallel_only_changes_use_contact_resistance_not_base_row_stability(self):
        packed = matrix(1, 1, [1], [26]).with_parallel_contact(0, 0, sign=1, strength=1)
        canonical = owner(packed, learning_rate=1)
        canonical.configure_packed_stability(enabled=True, strength=0.025)
        saved = canonical.get_extra_state()
        saved["row_stability"] = b"\x0f"
        canonical.set_extra_state(saved)
        canonical.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)))
        contact = tuple(canonical.matrix.parallel.iter_contacts())[0]
        self.assertEqual(contact.weight, 2)
        self.assertEqual(contact.resistance, 1)
        self.assertEqual(canonical.get_extra_state()["row_stability"], b"\x0f")

    def test_maximum_contact_and_row_resistance_remains_revisable_and_bounded(self):
        packed = connections.UltraConnectionMatrix.from_values(1, 1, [1], [1], [15])
        canonical = owner(packed, learning_rate=1)
        canonical.configure_packed_stability(enabled=True, strength=0.025)
        saved = canonical.get_extra_state()
        saved["row_stability"] = b"\x0f"
        canonical.set_extra_state(saved)
        canonical.learn_from_gradient(torch.ones((1, 1)), torch.full((1, 1), -32.0))
        self.assertEqual(canonical.matrix.contact(0, 0).weight, 2)
        self.assertEqual(canonical.matrix.contact(0, 0).resistance, 15)
        self.assertEqual(canonical.get_extra_state()["row_stability"], b"\x0f")

    def test_existing_stability_history_snapshot_fork_and_disable_are_lossless(self):
        canonical = owner(matrix(2, 2), bias=matrix(1, 2))
        history = canonical.get_extra_state()
        history.update(row_stability=b"\x0b\x04", bias_row_stability=b"\x07",
                       stability_strength=0.1, pending_stability_events=27)
        canonical.set_extra_state(history)
        fork = canonical.fork("brain/private/history")
        copied = fork.get_extra_state()
        copied["owner_id"] = canonical.owner_id
        self.assertEqual(copied, history)
        canonical.configure_packed_stability(enabled=False, strength=0.025)
        disabled = canonical.get_extra_state()
        self.assertEqual(disabled["row_stability"], history["row_stability"])
        self.assertEqual(disabled["bias_row_stability"], history["bias_row_stability"])
        self.assertEqual(disabled["pending_stability_events"], 27)
        self.assertEqual(disabled["stability_strength"], 0)
        accounting = canonical.owned_payload_accounting()
        self.assertEqual(accounting["metaplasticityBytes"], 19)
        self.assertEqual(accounting["ownedPayloadBytes"], accounting["packedLearnedBytes"] +
                         accounting["eligibilityBytes"] + 19)

    def test_invalid_metaplasticity_configuration_and_history_do_not_partially_replace_state(self):
        ledger = Ledger()
        canonical = owner(resources=ledger.hooks())
        before, held = canonical.get_extra_state(), dict(ledger.held)
        for enabled, strength in ((1, 0.025), (True, -1), (True, float("nan")), (True, 1e308)):
            with self.assertRaises(ValueError):
                canonical.configure_packed_stability(enabled=enabled, strength=strength)
            self.assertEqual(canonical.get_extra_state(), before)
        for field, value in (("row_stability", b"\x10"), ("row_stability", b""),
                             ("bias_row_stability", b"\x00"), ("stability_strength", float("nan")),
                             ("pending_stability_events", True), ("pending_stability_events", -1)):
            state = copy.deepcopy(before)
            state[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                canonical.set_extra_state(state)
            self.assertEqual(canonical.get_extra_state(), before)
            self.assertEqual(ledger.held, held)

    def test_failed_adaptive_bias_candidate_rolls_back_all_new_history_and_counters(self):
        canonical = owner(matrix(1, 1), bias=matrix(1, 1), learning_rate=1)
        canonical.configure_packed_stability(enabled=True, strength=0.025)
        before = canonical.get_extra_state()
        original = connections.UltraConnectionMatrix.apply_local_updates
        calls = []
        def fail_second(matrix, updates):
            calls.append(1)
            if len(calls) == 2: raise RuntimeError("adaptive bias failure")
            return original(matrix, updates)
        with patch.object(connections.UltraConnectionMatrix, "apply_local_updates", fail_second):
            with self.assertRaisesRegex(RuntimeError, "adaptive bias"):
                canonical.learn_from_gradient(torch.ones((1, 1)), -torch.ones((1, 1)), use_bias=True)
        self.assertEqual(canonical.get_extra_state(), before)


if __name__ == "__main__":
    unittest.main()
