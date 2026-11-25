"""Actual Basic owner, native library pair and local quota ledger; no brain.

Selection tests inject timings, not outputs or native worker execution. The
old literal owner path is the reference; this file is not a speed benchmark.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
import itertools
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from omni_core import brain, model
from omni_core.basic_cpu_worker_kernel import cpu_worker_runtime_supported
from omni_core.basic_native_factory import BasicMatrixDeclaration, BasicNativeDomain
from omni_core.basic_native_kernel import basic_library_name
from omni_core.basic_packed_owner import BasicPackedOwner
from omni_core.basic_ternary_codec import iter_pack_scales, iter_pack_trits
from omni_core.basic_ternary_layout import BasicOwnerLayout
from omni_core.device_resources import DeviceResourceManager
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB, NeuralStateResourcePause, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger

from .test_basic_cpu_worker_kernel import builder


_STACKS = "Basic CPU native companion owned pthread stacks"
_QUALIFICATION = "Basic CPU worker qualification outputs"


@unittest.skipUnless(cpu_worker_runtime_supported(), "needs the Darwin arm64 Basic worker image")
class BasicCPUWorkerOwnerCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stage = tempfile.TemporaryDirectory(prefix="omni-basic-worker-owner-components-")
        cls.addClassCleanup(stage.cleanup)
        cls.stage = Path(stage.name)
        cls.worker_directory = cls.stage / "both"
        cls.stock_directory = cls.stage / "stock-only"
        native = builder("build-basic-native-kernels.py")
        native.build(cls.stock_directory)
        cls.worker_directory.mkdir()
        for name in ("basic-manifest.json", basic_library_name()):
            shutil.copy2(cls.stock_directory / name, cls.worker_directory / name)
        builder("build-basic-cpu-worker-kernel.py").build(cls.worker_directory)

        cls.layout = BasicOwnerLayout(512, 2048, True)
        # Non-neutral radix ranks and distinct scales including exactly
        # representable halves across both full groups and bias rows.
        def packed(spec, values):
            trits = itertools.islice(itertools.cycle(values), spec.count)
            gains = itertools.islice(itertools.cycle((0.03125, 5.25, 0.5, 1.0)), spec.groups)
            return (b"".join(iter_pack_trits(trits, spec.count)),
                    b"".join(iter_pack_scales(gains, spec.groups)))
        cls.codes, cls.scales = packed(cls.layout.weights, (1, 0, -1, 1, -1, 0, -1, 1, 1))
        cls.bias_codes, cls.bias_scales = packed(cls.layout.bias_stream, (1, -1, 0))

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="omni-basic-worker-owner-ledger-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        for target in (brain.AdaptiveBrain, model.OmniDecoder):
            no_brain = patch.object(target, "__init__", side_effect=AssertionError("component must not construct a brain"))
            no_brain.start()
            self.addCleanup(no_brain.stop)
        self.ledger = SharedResourceLedger(self.directory / "resource.sqlite3")
        self.policy = ResourcePolicy(self.directory, ram_reserve_bytes=MIB, disk_reserve_bytes=0,
            shared_resource_owner_id="basic-worker-owner-component", shared_storage_pool_bytes=8 * MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        # The real manager is present, with no secondary accelerator selected.
        self.policy.device_resources = DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": False, "autoIncreaseStorage": False, "storageDirectories": []}, policy=self.policy)
        status = self.policy.status(estimated_ram_bytes=24 * MIB, fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            self.skipTest("actual OS memory sample does not admit bounded Basic worker component")
        self.assertIsNone(self.policy.reading_provider)
        self.pager = NativeCorePager(self.directory / "paged", resource_policy=self.policy,
            cpu_hot_bytes=8 * MIB, chunk_bytes=65536)
        self.owners, self.domains = [], []
        self.timing_ticks = 0
        self.addCleanup(self.retire)
        self.activity = (torch.arange(32 * self.layout.columns, dtype=torch.float32)
            .remainder(103).sub(57).div(13).reshape(32, self.layout.columns))

    def make_owner(self, directory=None):
        name = "component.matrix" + str(len(self.owners))
        with self.pager.construction():
            owner = BasicPackedOwner(self.layout, policy=self.policy, owner_id=name,
                kernel_directory=self.worker_directory if directory is None else directory, codes=self.codes,
                scales=self.scales, bias_codes=self.bias_codes, bias_scales=self.bias_scales)
        self.owners.append(owner)
        self.pager.bind_names(((name, owner),))
        owner.eval()
        return owner

    def retire(self):
        # Earlier synthetic refusal tracebacks can form unreachable cycles
        # over their private outputs. Let the real native storage disappear
        # before requiring its owner's acknowledged close, never force credit.
        gc.collect()
        for domain in reversed(self.domains):
            domain.close()
        for owner in reversed(self.owners):
            owner.retry_cleanup()
            owner.close()
        self.pager.close()
        with self.ledger._transaction() as database:
            # Allocated RSS escrow can legitimately await another fresh
            # sample; no pending source, stack or output grants may remain.
            self.assertEqual(database.execute(
                "SELECT COUNT(*) FROM leases WHERE kind='ram' AND state='pending'").fetchone(), (0,))

    @staticmethod
    def snapshot(output):
        # Read raw words, including signed zero; preserve the original
        # output tensor's version as well as its data and geometry.
        return output.contiguous().view(torch.uint8).numpy().tobytes(), output._version, tuple(output.shape)

    def forward(self, owner, activity):
        with torch.no_grad():
            value = self.snapshot(owner(activity))
        owner.retry_cleanup()
        self.assertEqual(self.pager._owners[owner].pins, 0)
        return value

    def test_single_token_internal_qkv_and_swiglu_keep_each_original_workspace_grant(self):
        self._check_single_token_internal_workspace_grants(672)

    def test_single_token_starter_qkv_and_swiglu_keep_each_original_workspace_grant(self):
        self._check_single_token_internal_workspace_grants(64)

    def _workspace_component_projection(self, rows, columns):
        self.layout = BasicOwnerLayout(rows, columns, False)
        spec = self.layout.weights
        digits = (1, 0, -1, 1, -1, 0, -1, 1) * 128
        blocks, rest = divmod(spec.count, len(digits))
        self.codes = b"".join(iter_pack_trits(iter(digits), len(digits))) * blocks
        if rest:
            self.codes += b"".join(iter_pack_trits(iter(digits[:rest]), rest))
        self.scales = b"".join(iter_pack_scales(itertools.repeat(.125, spec.groups), spec.groups))
        self.bias_codes = self.bias_scales = None
        return self.make_owner(self.stock_directory)

    def _workspace_component_attention(self, width):
        attention = object.__new__(model.CausalSelfAttention)
        torch.nn.Module.__init__(attention)
        attention.n_heads = 4 if width <= 64 else 8
        attention.head_dim = width // attention.n_heads
        attention.rotary = model.RotaryEmbedding(attention.head_dim, 32)
        attention.qkv = self._workspace_component_projection(3 * width, width)
        attention.output = self._workspace_component_projection(width, width)
        attention.query_chunk_tokens = attention.key_chunk_tokens = 256
        attention.dropout = 0.0
        return attention.eval()

    def test_expanded_basic_decode_projections_keep_exact_outputs_and_paid_custody(self):
        from omni_core import basic_packed_owner as matrix, basic_tables as tables, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic decode workspace qualification")
        self.policy._cooperative_basic_projection_auto = False

        for rows, width in ((261, 320), (261, 384), (261, 512), (2304, 768), (768, 768)):
            with self.subTest(rows=rows, width=width):
                owner = self._workspace_component_projection(rows, width)
                if rows == 2304:
                    attention = object.__new__(model.CausalSelfAttention)
                    torch.nn.Module.__init__(attention)
                    attention.n_heads, attention.head_dim = width // 64, 64
                    attention.rotary = model.RotaryEmbedding(attention.head_dim, 32)
                    attention.qkv = owner
                    def output(signal):
                        return tuple(self.snapshot(value) for value in attention._project(signal, 3))
                else:
                    def output(signal):
                        return self.snapshot(owner(signal))

                x = torch.linspace(-3., 2., width).reshape(1, 1, width)
                prefill = x.repeat(1, 2, 1)
                original_geometry = matrix._MATRIX_WORKSPACE_GEOMETRIES - {(rows, width)}
                with torch.no_grad(), patch.object(matrix, "_MATRIX_WORKSPACE_GEOMETRIES", original_geometry):
                    expected = output(x), output(prefill)
                owner.retry_cleanup()
                state, rng = owner._digests(), torch.get_rng_state().clone()
                seen = []
                retire_scratch = tables._handoff_workspace_output

                def witness(loans, source):
                    self.assertIs(loans, matrix._MATRIX_LOANS)
                    self.assertIs(source.owner, owner)
                    loan = loans[source]
                    self.assertIs(source._lease, loan.output.lease)
                    token = loan.lease._lease.token
                    retire_scratch(loans, source)
                    with self.ledger._transaction() as db:
                        self.assertEqual(db.execute("SELECT bytes FROM leases WHERE token=?", (token,)).fetchone(),
                            (rows * 4 + 4096,))
                    seen.append(token)

                with torch.no_grad(), patch.object(tables, "_handoff_workspace_output", witness):
                    self.assertEqual((output(x), output(prefill)), expected)
                owner.retry_cleanup()
                self.assertEqual(len(seen), 1)
                self.assertEqual(owner._digests(), state)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(self.pager._owners[owner].pins, 0)
                with self.ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (seen[0],)).fetchone())

    def test_short_basic_qkv_prefill_preserves_rope_bytes_and_original_result_grant(self):
        from omni_core import basic_packed_owner as matrix, basic_tables as tables, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic prefill workspace qualification")
        self.policy._cooperative_basic_projection_auto = False

        for width, tokens in ((64, 2), (384, 4), (672, 2)):
            with self.subTest(width=width, tokens=tokens):
                owner = self._workspace_component_projection(3 * width, width)
                attention = object.__new__(model.CausalSelfAttention)
                torch.nn.Module.__init__(attention)
                attention.n_heads = 4 if width <= 64 else 8
                attention.head_dim = width // attention.n_heads
                attention.rotary = model.RotaryEmbedding(attention.head_dim, 32)
                attention.qkv = owner
                x = torch.linspace(-3., 2., width * tokens).reshape(1, tokens, width)
                state, random_before = owner._digests(), torch.get_rng_state().clone()
                kept = 4 * tokens * owner.layout.rows + 4096
                handoff, seen = tables._handoff_workspace_output, []

                def snapshot(outputs):
                    return tuple(self.snapshot(value) + (tuple(value.stride()),) for value in outputs)

                def observe(loans, source):
                    self.assertIs(loans, matrix._MATRIX_LOANS)
                    self.assertIs(source.owner, owner)
                    loan = loans[source]
                    self.assertIs(source._lease, loan.output.lease)
                    self.assertEqual(loan.output_bytes, kept)
                    token = loan.lease._lease.token
                    handoff(loans, source)
                    with self.ledger._transaction() as db:
                        self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone(),
                            (kept, "pending"))
                    seen.append(token)

                with torch.no_grad(), patch.object(matrix, "_MATRIX_PREFILL_WORKSPACE_GEOMETRIES", frozenset()):
                    expected = snapshot(attention._project(x, 9))
                owner.retry_cleanup()
                with torch.no_grad(), patch.object(tables, "_handoff_workspace_output", observe):
                    output = attention._project(x, 9)
                    self.assertEqual(snapshot(output), expected)
                    alias = output[2][..., :1]
                del output
                owner.retry_cleanup()
                self.assertEqual(len(seen), 1)
                with self.ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (seen[0],)).fetchone(),
                        (kept, "pending"))
                del alias
                owner.retry_cleanup()
                self.assertEqual(owner._digests(), state)
                self.assertTrue(torch.equal(torch.get_rng_state(), random_before))
                self.assertEqual(self.pager._owners[owner].pins, 0)
                with self.ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (seen[0],)).fetchone())

    def test_short_basic_complete_attention_preserves_square_output_and_separate_result_grants(self):
        from omni_core import basic_packed_owner as matrix, basic_tables as tables, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic attention workspace qualification")
        self.policy._cooperative_basic_projection_auto = False

        for width, tokens in ((512, 2), (768, 4)):
            with self.subTest(width=width, tokens=tokens):
                attention = self._workspace_component_attention(width)
                owners = attention.qkv, attention.output
                signal = torch.linspace(-3., 2., width * tokens).reshape(1, tokens, width)
                learned = tuple(owner._digests() for owner in owners)
                rng = torch.get_rng_state().clone()
                original = matrix._MATRIX_PREFILL_WORKSPACE_GEOMETRIES - {(tokens, width, width)}
                layouts = frozenset((rows, columns) for _, rows, columns in original)

                with (torch.no_grad(), patch.object(matrix, "_MATRIX_PREFILL_WORKSPACE_GEOMETRIES", original),
                        patch.object(matrix, "_MATRIX_PREFILL_WORKSPACE_LAYOUTS", layouts)):
                    expected = self.snapshot(attention(signal))
                for owner in owners:
                    owner.retry_cleanup()

                handoff, seen = tables._handoff_workspace_output, []
                def witness(loans, source):
                    self.assertIs(loans, matrix._MATRIX_LOANS)
                    loan = loans[source]
                    self.assertIs(source._lease, loan.output.lease)
                    token = loan.lease._lease.token
                    kept = 4 * tokens * source.owner.layout.rows + matrix.OUTPUT_CONTROL_BYTES
                    handoff(loans, source)
                    with self.ledger._transaction() as db:
                        self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone(),
                            (kept, "pending"))
                    seen.append((source.owner, token))

                with torch.no_grad(), patch.object(tables, "_handoff_workspace_output", witness):
                    value = attention(signal)
                    self.assertEqual(self.snapshot(value), expected)
                    alias = value[..., :1]
                del value
                eligible = owners if (tokens, 3 * width, width) in original else (attention.output,)
                self.assertEqual(tuple(owner for owner, _ in seen), eligible)
                self.assertEqual(len({token for _, token in seen}), len(seen))
                for owner in owners:
                    owner.retry_cleanup()
                output = seen[-1][1]
                with self.ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (output,)).fetchone(),
                        (4 * tokens * width + matrix.OUTPUT_CONTROL_BYTES, "pending"))
                del alias
                for owner in owners:
                    owner.retry_cleanup()
                    self.assertEqual(self.pager._owners[owner].pins, 0)
                with self.ledger._transaction() as db:
                    for _, token in seen:
                        self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone())
                self.assertEqual(tuple(owner._digests() for owner in owners), learned)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_short_basic_attention_output_preserves_original_pressure_and_stop(self):
        from omni_core import basic_cortical_inspection as inspection, basic_packed_owner as matrix
        from omni_core import basic_tables as tables, exact_prefix_reuse, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic attention workspace qualification")
        self.policy._cooperative_basic_projection_auto = False
        width, tokens = 512, 2
        attention = self._workspace_component_attention(width)
        owners = attention.qkv, attention.output
        signal = torch.linspace(-1., 1., tokens * width).reshape(1, tokens, width)
        with torch.no_grad():
            expected = self.snapshot(attention(signal))
        for owner in owners:
            owner.retry_cleanup()

        prepay, seen = matrix._prepay_matrix_output, []
        def refuse_only_output(source, amount, purpose):
            if source.owner is attention.output:
                self.assertTrue(matrix._stock_matrix_loan(source))
                self.ledger.set_ram_ceiling(0)
                try:
                    with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                            side_effect=AssertionError("this optional projection must not reclaim")):
                        accepted = prepay(source, amount, purpose)
                finally:
                    self.ledger.set_ram_ceiling(None)
                self.assertNotIn(source, tables._RAM_PENDING)
            else:
                accepted = prepay(source, amount, purpose)
            seen.append((source.owner, accepted))
            return accepted

        with torch.no_grad(), patch.object(matrix, "_prepay_matrix_output", refuse_only_output):
            self.assertEqual(self.snapshot(attention(signal)), expected)
        self.assertEqual(seen, [(attention.qkv, True), (attention.output, False)])

        stop, observed = InterruptedError("Stop at the original Basic attention output"), []
        def stop_at_output(source, _activity, output):
            observed.append(source.owner)
            if source.owner is attention.output:
                self.assertIn(source, matrix._MATRIX_LOANS)
                self.assertEqual(self.snapshot(output), expected)
                raise stop
            # No inspection is requested in this fixture. The real observer
            # authenticates its immediate native caller; a wrapper cannot delegate.
        with (torch.no_grad(), patch.object(inspection, "observe_basic_output", stop_at_output),
                self.assertRaises(InterruptedError) as stopped):
            attention(signal)
        self.assertIs(stopped.exception, stop)
        self.assertEqual(observed, list(owners))
        del stopped, stop
        gc.collect()
        for owner in owners:
            owner.retry_cleanup()
            self.assertIsNone(owner._active_source)
            self.assertEqual(self.pager._owners[owner].pins, 0)
        with torch.no_grad(), patch.object(tables, "_handoff_workspace_output",
                side_effect=AssertionError("unqualified B3 must use the original path")):
            attention(signal[:, :1].repeat(1, 3, 1))

    def test_short_basic_qkv_refused_prepay_and_output_stop_preserve_original_boundaries(self):
        from omni_core import basic_cortical_inspection as inspection, basic_packed_owner as matrix
        from omni_core import basic_tables as tables, exact_prefix_reuse, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic prefill workspace qualification")
        self.policy._cooperative_basic_projection_auto = False
        owner = self._workspace_component_projection(576, 192)
        x = torch.linspace(-1., 1., 384).reshape(1, 2, 192)
        with patch.object(matrix, "_MATRIX_PREFILL_WORKSPACE_GEOMETRIES", frozenset()):
            expected = self.forward(owner, x)
        prepay, attempts = matrix._prepay_matrix_output, []

        def refuse(source, amount, purpose):
            self.assertTrue(matrix._stock_matrix_loan(source))
            self.ledger.set_ram_ceiling(0)
            try:
                with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                        side_effect=AssertionError("optional prepay cannot reclaim")):
                    attempts.append(prepay(source, amount, purpose))
            finally:
                self.ledger.set_ram_ceiling(None)
            self.assertNotIn(source, tables._RAM_PENDING)
            return attempts[-1]

        with patch.object(matrix, "_prepay_matrix_output", refuse):
            self.assertEqual(self.forward(owner, x), expected)
        self.assertEqual(attempts, [False])

        stop, seen = InterruptedError("Stop at the original Basic prefill output"), []
        def stopped(source, activity, output):
            self.assertIs(activity, x)
            self.assertEqual(self.snapshot(output), expected)
            seen.append(source in matrix._MATRIX_LOANS)
            raise stop

        with torch.no_grad(), patch.object(inspection, "observe_basic_output", stopped):
            with self.assertRaises(InterruptedError) as error:
                owner(x)
        self.assertIs(error.exception, stop)
        self.assertEqual(seen, [True])
        gc.collect()
        owner.retry_cleanup()
        self.assertIsNone(owner._active_source)
        self.assertEqual(self.pager._owners[owner].pins, 0)
        self.assertEqual(self.forward(owner, x), expected)

    def test_short_basic_swiglu_hands_off_independent_up_and_down_results(self):
        from omni_core import basic_packed_owner as matrix, basic_tables as tables, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic prefill workspace qualification")
        self.policy._cooperative_basic_projection_auto = False
        for width, tokens in ((64, 2), (384, 4), (768, 2), (1024, 4)):
            with self.subTest(width=width, tokens=tokens):
                component = object.__new__(model.SwiGLU)
                torch.nn.Module.__init__(component)
                component.up = self._workspace_component_projection(6 * width, width)
                component.down = self._workspace_component_projection(width, 3 * width)
                owners = (component.up, component.down)
                data = torch.linspace(-3., 2., tokens * width).reshape(1, tokens, width)
                learned = tuple(owner._digests() for owner in owners)
                rng = torch.get_rng_state().clone()
                new = {(tokens, owner.layout.rows, owner.layout.columns) for owner in owners}
                original = matrix._MATRIX_PREFILL_WORKSPACE_GEOMETRIES - new
                layouts = frozenset((rows, columns) for _, rows, columns in original)
                def snapshot(value): return self.snapshot(value) + (tuple(value.stride()),)
                with (torch.no_grad(), patch.object(matrix, "_MATRIX_PREFILL_WORKSPACE_GEOMETRIES", original),
                        patch.object(matrix, "_MATRIX_PREFILL_WORKSPACE_LAYOUTS", layouts)):
                    expected = snapshot(component(data))
                for owner in owners:
                    owner.retry_cleanup()

                seen = []
                handoff = tables._handoff_workspace_output
                def observe(loans, source):
                    self.assertIs(loans, matrix._MATRIX_LOANS)
                    loan = loans[source]
                    self.assertIs(source._lease, loan.output.lease)
                    token = loan.lease._lease.token
                    kept = tokens * source.owner.layout.rows * 4 + matrix.OUTPUT_CONTROL_BYTES
                    handoff(loans, source)
                    with self.ledger._transaction() as db:
                        self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone(),
                            (kept, "pending"))
                    seen.append((source.owner, token))

                with torch.no_grad(), patch.object(tables, "_handoff_workspace_output", observe):
                    actual = component(data)
                    self.assertEqual(snapshot(actual), expected)
                    alias = actual[..., :1]
                del actual
                self.assertEqual(tuple(owner for owner, _ in seen), owners)
                self.assertEqual(len({token for _, token in seen}), 2)
                for owner in owners:
                    owner.retry_cleanup()
                with self.ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (seen[0][1],)).fetchone())
                    self.assertEqual(db.execute("SELECT state FROM leases WHERE token=?", (seen[1][1],)).fetchone(), ("pending",))
                del alias
                for owner in owners:
                    owner.retry_cleanup()
                    self.assertEqual(self.pager._owners[owner].pins, 0)
                with self.ledger._transaction() as db:
                    for _, token in seen:
                        self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone())
                self.assertEqual(tuple(owner._digests() for owner in owners), learned)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_short_basic_swiglu_retains_original_pressure_and_stop_boundaries(self):
        from omni_core import basic_cortical_inspection as inspection, basic_packed_owner as matrix
        from omni_core import basic_tables as tables, exact_prefix_reuse, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic prefill workspace qualification")
        self.policy._cooperative_basic_projection_auto = False
        width = 768  # Neither half of this FFN has a qualified B1 workspace.
        component = object.__new__(model.SwiGLU)
        torch.nn.Module.__init__(component)
        component.up = self._workspace_component_projection(6 * width, width)
        component.down = self._workspace_component_projection(width, 3 * width)
        self.assertFalse(any(matrix._matrix_workspace_geometry(owner.layout) for owner in (component.up, component.down)))
        inputs = torch.linspace(-1., 1., 2 * width).reshape(1, 2, width)
        with torch.no_grad():
            expected = self.snapshot(component(inputs))
        for owner in (component.up, component.down):
            owner.retry_cleanup()

        prepay, admissions = matrix._prepay_matrix_output, []
        def refuse_up(source, amount, purpose):
            if source.owner is component.up:
                self.assertTrue(matrix._stock_matrix_loan(source))
                self.ledger.set_ram_ceiling(0)
                try:
                    with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                            side_effect=AssertionError("this optional prepay must not reclaim")):
                        result = prepay(source, amount, purpose)
                finally:
                    self.ledger.set_ram_ceiling(None)
                self.assertNotIn(source, tables._RAM_PENDING)
            else:
                result = prepay(source, amount, purpose)
            admissions.append((source.owner, result))
            return result

        with torch.no_grad(), patch.object(matrix, "_prepay_matrix_output", refuse_up):
            self.assertEqual(self.snapshot(component(inputs)), expected)
        self.assertEqual(admissions, [(component.up, False), (component.down, True)])

        stop, outputs = InterruptedError("Stop at the original Basic SwiGLU down output"), []
        def stopped(source, activity, output):
            outputs.append(source.owner)
            if source.owner is component.down:
                self.assertIn(source, matrix._MATRIX_LOANS)
                self.assertEqual(self.snapshot(output), expected)
                raise stop
            # No observation is requested for either fixture owner. The
            # original hook also authenticates its direct caller, so this
            # replacement must not delegate to it from a wrapper.
        with (torch.no_grad(), patch.object(inspection, "observe_basic_output", stopped),
                self.assertRaises(InterruptedError) as caught):
            component(inputs)
        self.assertIs(caught.exception, stop)
        self.assertEqual(outputs, [component.up, component.down])
        del caught, stop
        gc.collect()
        for owner in (component.up, component.down):
            owner.retry_cleanup()
            self.assertIsNone(owner._active_source)
            self.assertEqual(self.pager._owners[owner].pins, 0)

        with torch.no_grad(), patch.object(tables, "_handoff_workspace_output",
                side_effect=AssertionError("unmeasured B1/B3 SwiGLU must use original admissions")):
            component(inputs[:, :1].contiguous())
            component(inputs[:, :1].repeat(1, 3, 1))

    def _check_single_token_internal_workspace_grants(self, width):
        from omni_core import basic_packed_owner as matrix, basic_tables as tables, jsonl_span_runtime
        if not tables._table_loan_runtime() or not jsonl_span_runtime.initialize_at_worker_startup():
            self.skipTest("requires pinned M1 Basic decode workspace qualification")
        self.policy._cooperative_basic_projection_auto = False

        qkv = self._workspace_component_projection(width * 3, width)
        component = object.__new__(model.SwiGLU)
        torch.nn.Module.__init__(component)
        component.up = self._workspace_component_projection(width * 6, width)
        component.down = self._workspace_component_projection(width, width * 3)
        x = torch.linspace(-1, 1, width, dtype=torch.float32).reshape(1, 1, width)
        literal_prefill = x.repeat(1, 3, 1)
        owners = (qkv, component.up, component.down)
        state = tuple(owner._digests() for owner in owners)
        rng = torch.get_rng_state().clone()

        with torch.no_grad(), patch.object(tables, "_TABLE_LOAN_TARGET", False):
            reference = self.snapshot(qkv(x)), self.snapshot(component(x))
            batch_reference = self.snapshot(qkv(literal_prefill)), self.snapshot(component(literal_prefill))
        for owner in owners:
            owner.retry_cleanup()

        seen, tokens = [], []
        handoff = tables._handoff_workspace_output
        def verify(loans, source):
            self.assertIs(loans, matrix._MATRIX_LOANS)
            loan = loans[source]
            token = loan.lease._lease.token
            self.assertIs(source._lease, loan.output.lease)
            handoff(loans, source)
            with self.ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone(),
                    (source.owner._layout.rows * 4 + 4096, "pending"))
            seen.append(source.owner)
            tokens.append(token)

        with torch.no_grad(), patch.object(tables, "_handoff_workspace_output", verify):
            self.assertEqual((self.snapshot(qkv(x)), self.snapshot(component(x))), reference)
            self.assertEqual((self.snapshot(qkv(literal_prefill)), self.snapshot(component(literal_prefill))), batch_reference)
        self.assertEqual(tuple(seen), owners)
        self.assertEqual(len(set(tokens)), 3)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(tuple(owner._digests() for owner in owners), state)
        for owner in owners:
            owner.retry_cleanup()
            self.assertEqual(self.pager._owners[owner].pins, 0)
        with self.ledger._transaction() as db:
            for token in tokens:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone())

    def bootstrap(self, owner):
        self.policy._cooperative_basic_projection_auto = False
        expected = self.forward(owner, self.activity)
        self.policy._cooperative_basic_projection_auto = True
        self.forward(owner, self.activity[:1])
        controller = owner.__dict__["_basic_measured_projection"]
        self.assertIsNotNone(controller)
        return expected, controller

    @contextmanager
    def measured(self, controller, *, before_publish=None):
        # Keep the real selector and every operation. This makes the
        # policy choice deterministic despite fixture-to-fixture OS noise.
        trace = []
        execute = controller.search.execute_cpu_sliced

        def timed_run(role, run):
            def timed(plan, axis, stop):
                value = run(plan, axis, stop)
                if before_publish is not None:
                    before_publish()
                trace.append((role, len(plan)))
                self.timing_ticks += {1: 240_000, 2: 160_000, 4: 100_000}[len(plan)]
                return value

            return timed

        def timed_execute(**kwargs):
            return execute(**{**kwargs,
                "run_live": timed_run("live", kwargs["run_live"]),
                "run_trial": timed_run("trial", kwargs["run_trial"]),
            })

        with patch.object(controller.search, "clock_ns", lambda: self.timing_ticks), \
                patch.object(controller.search, "execute_cpu_sliced", timed_execute):
            yield trace

    def observe_first_shape(self, owner, controller, expected):
        reserve, admitted = self.policy.reserve_ram, []

        def traced(size, purpose):
            admitted.append(purpose)
            return reserve(size, purpose)

        with self.measured(controller) as trace, patch.object(self.policy, "reserve_ram", traced):
            self.assertEqual(self.forward(owner, self.activity), expected)
        self.assertEqual(trace, [("live", 1)])
        self.assertNotIn(_QUALIFICATION, admitted)
        self.assertNotIn(_STACKS, admitted)

    def test_actual_prefill_selects_and_reuses_worker_without_changing_owner_output(self):
        if torch.get_num_threads() < 2:
            self.skipTest("current Torch CPU allowance has no parallel candidate")
        owner = self.make_owner()
        before, rng = owner._digests(), torch.get_rng_state().clone()
        expected, controller = self.bootstrap(owner)
        next_activity = -self.activity
        self.policy._cooperative_basic_projection_auto = False
        expected_next = self.forward(owner, next_activity)
        self.policy._cooperative_basic_projection_auto = True
        self.observe_first_shape(owner, controller, expected)
        with self.measured(controller) as trace:
            warmed, brackets = set(), {}
            for turn in range(9):  # At most two candidates, warm + three brackets each.
                trace.clear()
                activity, reference = (next_activity, expected_next) if turn % 2 else (self.activity, expected)
                self.assertEqual(self.forward(owner, activity), reference)
                self.assertEqual(trace[:1], [("live", 1)])
                self.assertIn(len(trace), (2, 3), trace)
                role, count = trace[1]
                self.assertEqual(role, "trial")
                self.assertIn(count, (2, 4))
                if len(trace) == 2:
                    self.assertNotIn(count, warmed, trace)
                    warmed.add(count)
                else:
                    self.assertEqual(trace[2], ("trial", 1))
                    self.assertIn(count, warmed)
                    brackets[count] = brackets.get(count, 0) + 1
                if controller.last["complete"]:
                    break
            else:
                self.fail(f"CPU comparison never completed: {controller.last}")
            self.assertTrue(warmed)
            self.assertEqual(brackets, {count: 3 for count in warmed})
            self.assertEqual(controller.last["timingScope"], "basic-cpu-weight-projection")
            self.assertEqual(controller.last["cpuWeightWorkers"], 1, "the final qualification still published serial")
            trace.clear()
            self.assertEqual(self.forward(owner, next_activity), expected_next)
            self.assertEqual(trace, [("live", max(warmed))])
            self.assertEqual(controller.last["cpuWeightWorkers"], max(warmed))
        self.assertEqual(owner._digests(), before)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_pairs_real_native_prefill_and_decode_under_one_cpu_owner(self):
        from omni_core import basic_cpu_worker_projection as workers

        allowance = torch.get_num_threads()
        if allowance < 2:
            self.skipTest("current CPU allowance has no parallel candidate")
        owner = self.make_owner()
        inputs = (self.activity[:8], self.activity[:1])
        expected = tuple(self.forward(owner, value) for value in inputs)
        before = owner._digests()
        self.policy._cooperative_basic_projection_auto = True
        # Keep the real native work; only lower the test-sized decode crossover.
        with patch.object(workers, "_MIN_WORK", 262144):
            self.assertEqual(self.forward(owner, inputs[0]), expected[0])
            controller = owner.__dict__["_basic_measured_projection"]
            with self.measured(controller) as trace:
                for value, reference in zip(inputs, expected):
                    for _ in range(9):
                        self.assertEqual(self.forward(owner, value), reference)
                        if controller.last["complete"]: break
                    else:
                        self.fail(f"paired CPU phase did not qualify: {controller.last}")
                joint = controller.last.get("cpuJointCost")
                self.assertIsNotNone(joint)
                self.assertTrue(joint["adopted"])
                for name in ("prefillNanoseconds", "decodeNanoseconds"):
                    incumbent, candidate = joint[name]
                    self.assertLess(candidate, incumbent)
                for value, reference in zip(inputs, expected):
                    trace.clear()
                    self.assertEqual(self.forward(owner, value), reference)
                    self.assertEqual(trace, [("live", controller.last["cpuWeightWorkers"])])
                    self.assertGreater(controller.last["cpuWeightWorkers"], 1)
                    self.assertTrue(controller.last["cpuJointCost"]["adopted"])
        self.assertEqual(torch.get_num_threads(), allowance)
        self.assertEqual(owner._digests(), before)

    def test_genuine_viewport_receives_final_bits_without_observing_private_comparisons(self):
        if torch.get_num_threads() < 2:
            self.skipTest("current Torch CPU allowance has no parallel candidate")
        name, capture = "component.observed_matrix", "native-cpu-worker-fixture"
        domain = BasicNativeDomain.component(self.policy, self.pager,
            (BasicMatrixDeclaration(name, self.layout, 0.25),), seed=2309,
            kernel_directory=self.worker_directory)
        self.domains.append(domain)
        owner = domain.owners[0][1]
        expected, controller = self.bootstrap(owner)
        self.observe_first_shape(owner, controller, expected)
        viewport = self.pager.observation(name, enabled=True, start=3, count=2, capture_id=capture)
        self.assertTrue(viewport["available"])
        self.assertFalse(viewport["observed"])
        prior = None
        try:
            def no_trial_view():
                self.assertIs(self.pager._observations.get(name), prior)

            with self.measured(controller, before_publish=no_trial_view) as trace:
                for _ in range(9):
                    trace.clear()
                    prior = self.pager._observations.get(name)
                    self.assertEqual(self.forward(owner, self.activity), expected)
                    self.assertEqual(trace[:1], [("live", 1)])
                    self.assertTrue(any(role == "trial" and count > 1 for role, count in trace), trace)
                    self.assertIsNot(self.pager._observations.get(name), prior)
                    self.assertEqual(controller.last["cpuWeightWorkers"], 1)
                    if controller.last["complete"]:
                        break
                else:
                    self.fail(f"CPU comparison never completed: {controller.last}")
                trace.clear()
                prior = self.pager._observations.get(name)
                self.assertEqual(self.forward(owner, self.activity), expected)
                self.assertIn(trace, ([("live", 2)], [("live", 4)]))
                self.assertIsNot(self.pager._observations.get(name), prior)
            observed = self.pager.observation(name, enabled=True, start=3, count=2, capture_id=capture)
            self.assertTrue(observed["observed"])
            last_row_offset = (31 * self.layout.rows + 3) * 4
            expected_view = list(struct.unpack_from("<2f", expected[0], offset=last_row_offset))
            self.assertEqual(observed["observation"]["values"], expected_view)
            self.assertFalse(observed["observation"]["fullPopulationObserved"])
        finally:
            self.pager.observation(name, enabled=False, start=3, count=2, capture_id=capture)

    def test_single_token_absent_pair_and_foreign_dispatch_stay_on_literal_path(self):
        complete, absent = self.make_owner(), self.make_owner(self.stock_directory)
        self.policy._cooperative_basic_projection_auto = False
        single = self.forward(complete, self.activity[:1])
        stock = self.forward(absent, self.activity)
        reserve, admitted = self.policy.reserve_ram, []

        def traced(size, purpose):
            admitted.append(purpose)
            return reserve(size, purpose)

        self.policy._cooperative_basic_projection_auto = True
        with patch.object(self.policy, "reserve_ram", traced):
            self.assertEqual(self.forward(complete, self.activity[:1]), single)
            self.assertEqual(self.forward(absent, self.activity), stock)

            class ForeignMode(TorchDispatchMode):
                def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                    return func(*args, **({} if kwargs is None else kwargs))

            with ForeignMode():
                self.assertEqual(self.forward(complete, self.activity), stock)
        self.assertNotIn(_QUALIFICATION, admitted)
        self.assertNotIn(_STACKS, admitted)

    def test_real_stop_from_late_stack_grant_keeps_identity_and_retires_that_lease(self):
        if torch.get_num_threads() < 2:
            self.skipTest("current Torch CPU allowance has no parallel candidate")
        owner = self.make_owner()
        expected, controller = self.bootstrap(owner)
        self.observe_first_shape(owner, controller, expected)
        stop = InterruptedError("Stop after the real Basic companion stack admission")
        stack_tokens = []
        reserve = self.policy.reserve_ram

        def traced(size, purpose):
            value = reserve(size, purpose)
            if purpose == _STACKS:
                stack_tokens.append(value._lease.token)
            return value

        def cancelled():
            if stack_tokens:
                raise stop
            return False

        try:
            with self.measured(controller), patch.object(self.policy, "reserve_ram", traced), \
                    patch.object(self.policy, "_learning_cancel_check", cancelled, create=True), torch.no_grad():
                with self.assertRaises(InterruptedError) as caught:
                    owner(self.activity)
            self.assertIs(caught.exception, stop)
        finally:
            # Do not keep the intentionally interrupted private frame's
            # output views alive past the fixture's explicit retirement.
            stop.__traceback__ = None
            stop.__context__ = None
        self.assertTrue(stack_tokens, "the Stop must follow an actual admitted stack token")
        self.assertIsNone(controller.active_source)
        self.assertEqual(self.pager._owners[owner].pins, 0)
        with self.ledger._transaction() as database:
            for token in stack_tokens:
                self.assertIsNone(database.execute("SELECT state FROM leases WHERE token=?", (token,)).fetchone())
        self.policy._cooperative_basic_projection_auto = False
        self.assertEqual(self.forward(owner, self.activity), expected)

    def test_actual_policy_no_grant_at_optional_stack_keeps_original_result(self):
        if torch.get_num_threads() < 2:
            self.skipTest("current Torch CPU allowance has no parallel candidate")
        owner = self.make_owner()
        expected, controller = self.bootstrap(owner)
        self.observe_first_shape(owner, controller, expected)
        reserve, pressure = self.policy.reserve_ram, []

        def pressure_only_for_optional_stack(size, purpose):
            if purpose != _STACKS:
                return reserve(size, purpose)
            # Exercise the real canonical no-grant path against fresh OS
            # readings and SQLite. Restore this fixture-only reserve before
            # the original operator or another allocation can run.
            original = self.policy.configured_ram_reserve
            self.policy.configured_ram_reserve = 1 << 60
            try:
                return reserve(size, purpose)
            except NeuralStateResourcePause as error:
                pressure.append(error.status["memoryPressure"])
                raise
            finally:
                self.policy.configured_ram_reserve = original

        was_collecting = gc.isenabled()
        gc.disable()
        try:
            with self.measured(controller), patch.object(self.policy, "reserve_ram", pressure_only_for_optional_stack):
                self.assertEqual(self.forward(owner, self.activity), expected)
            # Do not wait for the fixture's final GC/close: a clean soft
            # miss must not create an unreachable traceback/output cycle.
            self.assertEqual(owner._outputs, [])
        finally:
            if was_collecting:
                gc.enable()
        self.assertTrue(pressure and all(pressure), pressure)
        self.assertFalse(any(window.purpose == _STACKS for window in controller.pending_ram))

    def test_exact_stop_survives_stack_release_fault_and_active_source_can_retry(self):
        if torch.get_num_threads() < 2:
            self.skipTest("current Torch CPU allowance has no parallel candidate")
        owner = self.make_owner()
        expected, controller = self.bootstrap(owner)
        self.observe_first_shape(owner, controller, expected)
        stop = InterruptedError("Stop before dispatch, with a real pending stack grant")
        reserve = self.policy.reserve_ram
        allowed, tokens, releases = [False], [], []

        def fault_stack_release(size, purpose):
            value = reserve(size, purpose)
            if purpose != _STACKS:
                return value
            token, release = value._lease.token, value.release
            tokens.append(token)

            def release_with_fault():
                releases.append((token, allowed[0]))
                if not allowed[0]:
                    raise OSError("fixture loses this stack lease's release acknowledgement")
                return release()

            value.release = release_with_fault
            return value

        def cancelled():
            if tokens:
                raise stop
            return False

        try:
            with self.measured(controller), patch.object(self.policy, "reserve_ram", fault_stack_release), \
                    patch.object(self.policy, "_learning_cancel_check", cancelled, create=True), torch.no_grad():
                with self.assertRaises(InterruptedError) as caught:
                    owner(self.activity)
            self.assertIs(caught.exception, stop)
            self.assertEqual(len(tokens), 1)
            self.assertGreaterEqual(len(releases), 2, "both operation and source-close reached the faulty lease")
            self.assertTrue(all(token == tokens[0] and not ack for token, ack in releases))
            source = owner._active_source
            self.assertIsNotNone(source)
            self.assertIs(stop.basic_cpu_worker_retirement_owner, source)
            self.assertEqual(self.pager._owners[owner].pins, 1)
            with self.ledger._transaction() as database:
                self.assertEqual(database.execute("SELECT state FROM leases WHERE token=?", (tokens[0],)).fetchone(),
                    ("pending",))
        finally:
            allowed[0] = True
            if owner._active_source is not None:
                owner._active_source.retry_cleanup()
            stop.__traceback__ = stop.__cause__ = stop.__context__ = None
            if hasattr(stop, "basic_cpu_worker_cleanup_error"):
                del stop.basic_cpu_worker_cleanup_error
        self.assertIsNone(owner._active_source)
        self.assertIsNone(controller.active_source)
        self.assertEqual(releases[-1], (tokens[0], True))
        self.assertEqual(self.pager._owners[owner].pins, 0)
        with self.ledger._transaction() as database:
            self.assertIsNone(database.execute("SELECT state FROM leases WHERE token=?", (tokens[0],)).fetchone())
        owner.retry_cleanup()
        self.policy._cooperative_basic_projection_auto = False
        self.assertEqual(self.forward(owner, self.activity), expected)
