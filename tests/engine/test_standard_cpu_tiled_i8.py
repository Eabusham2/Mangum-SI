"""Actual Standard packed CPU layer and private RCC ledger; no Brain."""
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from omni_core import model as M, native_core_paging as P, offload as O, standard_cpu_tiled_i8 as T
from omni_core import jsonl_span_runtime as R
from omni_core.shared_resource_ledger import SharedResourceLedger


@contextmanager
def owned(samples=128, width=4096, rows=256, *, configured=False, hot_bytes=8 * O.MIB, bias=True):
    with TemporaryDirectory(prefix="standard-tiled-i8-") as path:
        root = Path(path).resolve()
        ledger = SharedResourceLedger(root / "quota.sqlite3")
        settings = {"version": 1, "allocations": [{"deviceId": "ram:system", "enabled": True,
            "mode": "auto", "percent": 100, "autoIncrease": False}], "allowStorageSpill": False,
            "autoIncreaseStorage": False, "storageDirectories": []} if configured else None
        policy = O.ResourcePolicy(root, disk_reserve_bytes=0, shared_resource_owner_id="standard-tiled-probe",
            shared_ledger=ledger, shared_storage_pool_bytes=8 * O.MIB, execution_device="cpu", device_resource_settings=settings)
        pager = P.NativeCorePager(root / "weights", cpu_hot_bytes=hot_bytes, resource_policy=policy, chunk_bytes=65536)
        rng = torch.Generator().manual_seed(190123)
        with M.native_packed_initialization(rng), pager.construction():
            layer = M.PackedAdaptiveBitLinear(width, rows, bias=bias)
        pager.bind_names((("probe", layer),))
        layer.eval()
        try:
            yield layer, torch.randn((1, samples, width), generator=rng), policy
        finally:
            pager.close()
            with ledger._transaction() as db:
                assert db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0] == 0


def bits(value):
    return value.detach().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()


def literal(layer, inputs):
    with patch.object(T, "_runtime", return_value=None):
        return bits(layer(inputs))


class StandardCPUTiledI8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if T._runtime() is None:
            raise unittest.SkipTest("qualified Standard tiled CPU bundle unavailable")
        if not R.initialize_at_worker_startup():
            raise unittest.SkipTest("qualified startup witness unavailable")

    @torch.no_grad()
    def test_whole_projection_uses_one_native_workspace(self):
        with owned(configured=True) as (layer, inputs, policy):
            layer.add_parallel_connection_(0, 59, sign=1, strength=16)
            layer.add_parallel_connection_(131, 4095, sign=-1, strength=4)
            baseline = literal(layer, inputs)
            expected_rng = torch.get_rng_state().clone()
            calls = []
            native = T._Workspace.project

            def watch(self, *args):
                result = native(self, *args)
                calls.append(result is not None)
                return result

            with patch.object(T._Workspace, "project", watch), patch.object(policy, "reserve_ram", wraps=policy.reserve_ram) as leases:
                self.assertEqual(bits(layer(inputs)), baseline)
            self.assertEqual(calls, [True] * 4)
            self.assertEqual(sum(call.args[1] == "Standard CPU tiled projection workspace"
                for call in leases.call_args_list), 1)
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_2048_prefill_keeps_exact_contact_tiles_and_original_stop(self):
        with owned(128, 2048, 512, configured=True) as (layer, inputs, policy):
            layer.add_parallel_connection_(0, 59, sign=1, strength=16)
            layer.add_parallel_connection_(511, 2047, sign=-1, strength=4)
            baseline = literal(layer, inputs)
            expected_rng = torch.get_rng_state().clone()
            packed = tuple(bits(value) for value in (layer._connection_state, layer.packed_forward_weight()))
            calls = []
            native = T._Workspace.project

            def watch(self, activity, signs, state, width, rows):
                result = native(self, activity, signs, state, width, rows)
                calls.append((width, rows, result is not None))
                return result

            with patch.object(T._Workspace, "project", watch), patch.object(policy, "reserve_ram", wraps=policy.reserve_ram) as leases:
                self.assertEqual(bits(layer(inputs)), baseline)
            self.assertEqual(calls, [(2048, 64, True)] * 8)
            self.assertEqual(sum(call.args[1] == "Standard CPU tiled projection workspace"
                for call in leases.call_args_list), 1)

            reserve = policy.reserve_ram
            stop = InterruptedError("Stop at the original 2048 prefill admission")

            def stop_admission(size, purpose):
                if purpose == "Standard CPU tiled projection workspace":
                    raise stop
                return reserve(size, purpose)

            with patch.object(policy, "reserve_ram", stop_admission), self.assertRaises(InterruptedError) as stopped:
                layer(inputs)
            self.assertIs(stopped.exception, stop)

            original_profile = sys.getprofile()
            def observe(size, purpose):
                lease = reserve(size, purpose)
                if purpose == "Standard CPU tiled projection workspace":
                    sys.setprofile(lambda *_args: None)
                return lease

            try:
                with patch.object(policy, "reserve_ram", observe), patch.object(T._Workspace, "project",
                        side_effect=AssertionError("late profile reached 2048 prefill")):
                    self.assertEqual(bits(layer(inputs)), baseline)
            finally:
                sys.setprofile(original_profile)
            self.assertEqual(tuple(bits(value) for value in (layer._connection_state, layer.packed_forward_weight())), packed)
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))

    @torch.no_grad()
    def test_2048_small_owner_keeps_literal_prefill(self):
        with owned(128, 2048, 128, configured=True) as (layer, inputs, _policy):
            expected = literal(layer, inputs)
            with patch.object(T, "workspace", side_effect=AssertionError("small 2048 owner asked for a workspace")):
                self.assertEqual(bits(layer(inputs)), expected)

    @torch.no_grad()
    def test_2048_new_gate_does_not_emit_a_projection_code_audit(self):
        with owned(128, 2048, 512, configured=True) as (layer, inputs, _policy):
            expected = literal(layer, inputs)
            target = M._ORDINARY_PACKED_PROJECTION
            active, calls = False, []
            original = T._Workspace.project
            def watch(owner, *args):
                result = original(owner, *args)
                calls.append(result is not None)
                return result
            def audit(event, args):
                if (active and event == "object.__getattr__" and len(args) == 2
                        and args[0] is target and args[1] == "__code__"):
                    raise AssertionError("new 2048 route inspected the original projection with an audit")
            sys.addaudithook(audit)
            try:
                active = True
                with patch.object(T._Workspace, "project", watch):
                    self.assertEqual(bits(layer(inputs)), expected)
            finally:
                active = False
            self.assertEqual(calls, [True] * 8)

    @torch.no_grad()
    def test_wide_4096_prefill_retains_outer_audit_contacts_and_one_workspace(self):
        with owned(128, 4096, 2048, configured=True, hot_bytes=128 << 20) as (layer, inputs, policy):
            for row, column, sign, strength in ((0, 19, 1, 16), (64, 77, -1, 3), (2047, 4095, 1, 7)):
                layer.add_parallel_connection_(row, column, sign=sign, strength=strength)
            with patch.object(T, "_GEOMETRIES_WIDE_4096", frozenset()):
                expected = bits(layer(inputs))
            source = tuple(bits(value) for value in (layer._connection_state, layer.packed_forward_weight()))
            rng = torch.get_rng_state().clone()
            active, audits, tiles = False, [], []
            original = T._Workspace.project
            target = M._ORDINARY_PACKED_PROJECTION

            def audit(event, args):
                if (active and event == "object.__getattr__" and len(args) == 2
                        and args[0] is target and args[1] == "__code__"):
                    audits.append(args[0])
                    if len(audits) > 1:
                        raise AssertionError("wide 4096 emitted an extra projection-code audit")

            def visit(holder, activity, signs, state, width, rows):
                answer = original(holder, activity, signs, state, width, rows)
                tiles.append((width, rows, answer is not None))
                return answer

            sys.addaudithook(audit)
            try:
                active = True
                with patch.object(T._Workspace, "project", visit), patch.object(policy, "reserve_ram", wraps=policy.reserve_ram) as grants:
                    self.assertEqual(bits(layer(inputs)), expected)
            finally:
                active = False
            self.assertEqual(audits, [target])
            self.assertEqual(tiles, [(4096, 64, True)] * 32)
            self.assertEqual(sum(call.args[1] == "Standard CPU tiled projection workspace"
                for call in grants.call_args_list), 1)
            self.assertEqual(tuple(bits(value) for value in (layer._connection_state, layer.packed_forward_weight())), source)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))

            reserve = policy.reserve_ram
            stop = InterruptedError("original wide 4096 admission Stop")
            def stop_workspace(size, purpose):
                if purpose == "Standard CPU tiled projection workspace":
                    raise stop
                return reserve(size, purpose)
            with patch.object(policy, "reserve_ram", stop_workspace), self.assertRaises(InterruptedError) as error:
                layer(inputs)
            self.assertIs(error.exception, stop)

            profile = sys.getprofile()
            def late_observer(size, purpose):
                lease = reserve(size, purpose)
                if purpose == "Standard CPU tiled projection workspace":
                    sys.setprofile(lambda *_args: None)
                return lease
            try:
                with patch.object(policy, "reserve_ram", late_observer), patch.object(T._Workspace, "project",
                        side_effect=AssertionError("late profiler reached the wide 4096 candidate")):
                    self.assertEqual(bits(layer(inputs)), expected)
            finally:
                sys.setprofile(profile)

    @torch.no_grad()
    def test_midbatch_prefill_preserves_contacts_stop_and_literal_audit_order(self):
        active = False
        target = M._ORDINARY_PACKED_PROJECTION

        def audit(event, args):
            if (active and event == "object.__getattr__" and len(args) == 2
                    and args[0] is target and args[1] == "__code__"):
                raise AssertionError("midbatch prefill acquired a projection code audit")

        sys.addaudithook(audit)
        for samples, width in ((64, 4096), (96, 2048)):
            with self.subTest(samples=samples, width=width), owned(samples, width, 2048,
                    configured=True, hot_bytes=32 << 20) as (layer, inputs, policy):
                for row, column, sign, strength in ((0, 11, -1, 16), (64, 73, 1, 7), (64, 73, -1, 1),
                        (2047, width - 1, 1, 3)):
                    layer.add_parallel_connection_(row, column, sign=sign, strength=strength)
                expected = literal(layer, inputs)
                source = tuple(bits(value) for value in (layer._connection_state, layer.packed_forward_weight()))
                rng = torch.get_rng_state().clone()
                tiles = []
                project, reserve = T._Workspace.project, policy.reserve_ram

                def record(holder, *args):
                    value = project(holder, *args)
                    tiles.append(value is not None)
                    return value

                try:
                    active = True
                    with patch.object(T._Workspace, "project", record), patch.object(policy, "reserve_ram", wraps=reserve) as grants:
                        self.assertEqual(bits(layer(inputs)), expected)
                finally:
                    active = False
                self.assertEqual(tiles, [True] * 32)
                self.assertEqual([call.args[0] for call in grants.call_args_list
                    if call.args[1] == "Standard CPU tiled projection workspace"], [425984])

                stop = InterruptedError("original midbatch prefill admission Stop")
                declined = O.NeuralStateResourcePause("cannot hold midbatch prefill candidate", {"memoryPressure": True})
                for failure in (stop, declined):
                    def reject(size, purpose):
                        if purpose == "Standard CPU tiled projection workspace":
                            raise failure
                        return reserve(size, purpose)

                    with patch.object(policy, "reserve_ram", reject):
                        if failure is stop:
                            with self.assertRaises(InterruptedError) as caught:
                                layer(inputs)
                            self.assertIs(caught.exception, stop)
                        else:
                            self.assertEqual(bits(layer(inputs)), expected)
                self.assertEqual(tuple(bits(value) for value in (layer._connection_state, layer.packed_forward_weight())), source)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    @torch.no_grad()
    def test_midbatch_unmeasured_shapes_do_not_admit_native_workspace(self):
        for samples, width, rows in ((65, 2048, 2048), (95, 4096, 2048), (96, 2048, 128), (64, 4096, 512)):
            with self.subTest(samples=samples, width=width, rows=rows), owned(samples, width, rows,
                    configured=True, hot_bytes=32 << 20) as (layer, inputs, _policy):
                expected = literal(layer, inputs)
                with patch.object(T, "workspace", side_effect=AssertionError("unqualified midbatch workspace")):
                    self.assertEqual(bits(layer(inputs)), expected)

    @torch.no_grad()
    def test_single_stream_256_row_qkv_uses_exact_tiled_prefill(self):
        shape = (256, 1024, 3072)
        with owned(*shape, configured=True, hot_bytes=32 << 20, bias=False) as (layer, inputs, _policy):
            attention = object.__new__(M.CausalSelfAttention)
            torch.nn.Module.__init__(attention)
            attention.n_heads, attention.head_dim = 16, 64
            attention.qkv, attention.rotary = layer, M.RotaryEmbedding(64, 1024)
            attention.eval()
            layer.add_parallel_connection_(63, 29, sign=1, strength=16)
            layer.add_parallel_connection_(64, 11, sign=-1, strength=7)
            source = bits(inputs)

            def projection():
                values = attention._project(inputs, position_offset=17)
                return tuple((value.shape, value.stride(), bits(value)) for value in values)

            with patch.object(M, "_CPU_TILED_PREFILL_GEOMETRIES", M._CPU_TILED_PREFILL_GEOMETRIES - {shape}):
                expected = projection()
            calls, original = [], T._Workspace.project

            def watch(workspace, activity, signs, states, width, rows):
                result = original(workspace, activity, signs, states, width, rows)
                calls.append((activity.shape[0], width, rows, result is not None))
                return result

            with patch.object(T._Workspace, "project", watch):
                self.assertEqual(projection(), expected)
            self.assertEqual(calls, [(256, 1024, 64, True)] * 48)
            self.assertEqual(bits(inputs), source)

    @torch.no_grad()
    def test_square_prefill_attention_output_keeps_its_original_observation_and_stop(self):
        width, batch = 1024, 128
        shape = (batch, width, width)
        with owned(batch, width, width, configured=True, hot_bytes=24 << 20) as (layer, in_data, policy):
            pager = layer._native_core_pager
            layer.add_parallel_connection_(63, 29, sign=1, strength=16)
            layer.add_parallel_connection_(64, 11, sign=-1, strength=7)
            attention = object.__new__(M.CausalSelfAttention)
            torch.nn.Module.__init__(attention)
            attention.n_heads, attention.head_dim, attention.dropout = 16, 64, 0.
            attention.query_chunk_tokens = attention.key_chunk_tokens = 256
            attention.output = layer
            attention.eval()
            query = in_data.view(1, batch, 16, 64).transpose(1, 2).contiguous()
            key, values = query.clone(), -query
            source = tuple(bits(t) for t in (query, key, values))
            state = tuple(bits(t.reshape(-1)) for t in layer.state_dict().values())
            rng = torch.get_rng_state().clone()
            gate = M._CPU_TILED_PREFILL_GEOMETRIES
            project, original_observe = T._Workspace.project, pager.observe_output
            seen, tokens, observations = [], set(), []

            def receipt(tensor):
                return bits(tensor), tensor.shape, tensor.stride(), tensor.dtype, tensor._version

            def observe(owner, activity, result):
                observations.append((owner, receipt(activity), receipt(result)))
                return original_observe(owner, activity, result)

            def watch(holder, *args):
                tokens.add(holder.lease._lease.token)
                result = project(holder, *args)
                seen.append(result is not None)
                return result

            with patch.object(pager, "observe_output", observe):
                with patch.object(M, "_CPU_TILED_PREFILL_GEOMETRIES", gate - {shape}):
                    expected = receipt(attention._attend(query, key, values))
                with patch.object(T._Workspace, "project", watch):
                    self.assertEqual(receipt(attention._attend(query, key, values)), expected)
            self.assertEqual(len(observations), 2)
            self.assertEqual(observations[0], observations[1])
            self.assertEqual(seen, [True] * (width // 64))
            self.assertEqual(len(tokens), 1)
            token = tokens.pop()
            stop = InterruptedError("original attention output projection Stop")
            with patch.object(pager, "observe_output", side_effect=stop), self.assertRaises(InterruptedError) as caught:
                attention._attend(query, key, values)
            self.assertIs(caught.exception, stop)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertEqual(tuple(bits(t) for t in (query, key, values)), source)
            self.assertEqual(tuple(bits(t.reshape(-1)) for t in layer.state_dict().values()), state)
            self.assertEqual(pager._owners[layer].pins, 0)
            with policy.shared_ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT token FROM leases WHERE token=?", (token,)).fetchone())
                self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_prefill_swiglu_keeps_both_original_stages_and_independent_workspace_loans(self):
        from .test_standard_cpu_swiglu import inputs as ffn_inputs, owned as owned_ffn, snapshot

        for width, batch, select_down in ((512, 64, True), (1024, 32, True), (1536, 16, False)):
            with self.subTest(width=width, batch=batch), owned_ffn(width, 3 * width, configured=True,
                    hot_bytes=96 << 20) as (unit, pager, policy):
                for layer in (unit.up, unit.down):
                    layer.add_parallel_connection_(63, 11, sign=1, strength=12)
                    layer.add_parallel_connection_(64, 31, sign=-1, strength=5)
                in_data = ffn_inputs(batch, width)
                state, rng = snapshot(unit), torch.get_rng_state().clone()
                candidates = {(batch, width, 6 * width), (batch, 3 * width, width)}
                gate = M._CPU_TILED_PREFILL_GEOMETRIES
                original, reader = T._Workspace.project, pager.observe_output
                activations, observations, issued, hits = [], [], {}, []
                stop = InterruptedError("original SwiGLU down output Stop")
                ledger = policy.shared_ledger

                def receipt(value):
                    return bits(value), value.shape, value.stride(), value.dtype, value._version

                def activate(_layer, args):
                    activations.append(receipt(args[0]))

                def observe(layer, activity, output):
                    observations.append((layer, receipt(output)))
                    return reader(layer, activity, output)

                def visit(holder, *args):
                    if holder.owner not in issued:
                        token = holder.lease._lease.token
                        with ledger._transaction() as db:
                            self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone(),
                                (425984, "pending"))
                            for previous in issued.values():
                                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (previous,)).fetchone())
                        issued[holder.owner] = token
                    output = original(holder, *args)
                    hits.append((holder.owner, output is not None))
                    return output

                def stop_after_projection(layer, *args):
                    if layer is unit.down:
                        raise stop
                    return reader(layer, *args)

                hook = unit.down.register_forward_pre_hook(activate)
                try:
                    with patch.object(pager, "observe_output", observe):
                        with patch.object(M, "_CPU_TILED_PREFILL_GEOMETRIES", gate - candidates):
                            expected = receipt(unit(in_data))
                        with patch.object(T._Workspace, "project", visit):
                            self.assertEqual(receipt(unit(in_data)), expected)
                    self.assertEqual(activations, [activations[0]] * 2)
                    self.assertEqual([layer for layer, _ in observations], [unit.up, unit.down] * 2)
                    self.assertEqual(observations[:2], observations[2:])
                    selected = [unit.up, unit.down] if select_down else [unit.up]
                    self.assertEqual(list(issued), selected)
                    expected_hits = [(unit.up, True)] * (6 * width // 64)
                    if select_down:
                        expected_hits += [(unit.down, True)] * (width // 64)
                    self.assertEqual(hits, expected_hits)
                    with patch.object(pager, "observe_output", stop_after_projection), self.assertRaises(InterruptedError) as stopped:
                        unit(in_data)
                    self.assertIs(stopped.exception, stop)
                finally:
                    hook.remove()
                self.assertEqual(snapshot(unit), state)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertTrue(all(pager._owners[layer].pins == 0 for layer in (unit.up, unit.down)))
                with ledger._transaction() as db:
                    self.assertFalse(db.execute("SELECT token FROM leases WHERE state='pending'").fetchall())

    @torch.no_grad()
    def test_new_prefill_qkv_rotary_keeps_bits_contacts_and_audit_order(self):
        with owned(32, 1024, 3072, configured=True, bias=False) as (layer, inputs, policy):
            layer.add_parallel_connection_(63, 22, sign=1, strength=16)
            layer.add_parallel_connection_(64, 31, sign=-1, strength=5)
            attention = object.__new__(M.CausalSelfAttention)
            torch.nn.Module.__init__(attention)
            attention.head_dim, attention.n_heads = 64, 16
            attention.qkv, attention.rotary = layer, M.RotaryEmbedding(64, 64)

            def result():
                return tuple((bits(tensor), tensor.shape, tensor.stride(), tensor.dtype, tensor._version)
                    for tensor in attention._project(inputs, 4))

            with patch.object(M, "_CPU_TILED_PREFILL_GEOMETRIES", frozenset()):
                expected = result()
            packed = tuple(bits(t.reshape(-1)) for t in layer.state_dict().values())
            rng = torch.get_rng_state().clone()
            original, visits, admitted = T._Workspace.project, [], set()
            active = False

            def audit(event, args):
                if (active and event == "object.__getattr__" and len(args) == 2 and args[1] == "__code__"
                        and (args[0] is M._ORDINARY_PACKED_PROJECTION or args[0] is M.packed_forward_i8)):
                    raise AssertionError("new prefill offered an observable audit not in the literal path")

            def observe(holder, *args):
                value = original(holder, *args)
                visits.append(value is not None)
                admitted.add(holder.lease._lease.token)
                return value

            sys.addaudithook(audit)
            try:
                active = True
                with patch.object(T._Workspace, "project", observe):
                    self.assertEqual(result(), expected)
            finally:
                active = False
            self.assertEqual(visits, [True] * 48)
            self.assertEqual(len(admitted), 1)
            self.assertEqual(tuple(bits(t.reshape(-1)) for t in layer.state_dict().values()), packed)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            with policy.shared_ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (admitted.pop(),)).fetchone())

    @torch.no_grad()
    def test_new_prefill_actual_atomic_denial_falls_back_without_reclaim(self):
        from omni_core import exact_prefix_reuse as reuse
        with owned(32, 1024, 3072, configured=True, bias=False) as (layer, inputs, policy):
            expected = literal(layer, inputs)
            ledger = policy.shared_ledger
            status, reserve_code = ledger._status, SharedResourceLedger.reserve.__code__
            observed = []

            def deny(db, owner=None):
                original = status(db, owner)
                frame = sys._getframe(1)
                if frame.f_code is reserve_code and frame.f_locals.get("byte_count") == T._SCRATCH:
                    observed.append(frame.f_locals["token"])
                    return {**original, "ownerRamCeilingBytes": 0, "globalRamCeilingBytes": 0}
                return original

            with patch.object(ledger, "_status", deny), patch.object(reuse, "reclaim_optional_prefixes",
                    side_effect=AssertionError("optional tiled workspace attempted reclamation")), \
                    patch.object(T._Workspace, "project", side_effect=AssertionError("refused scratch executed")):
                self.assertEqual(bits(layer(inputs)), expected)
            self.assertEqual(len(observed), 1)
            with ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (observed[0],)).fetchone())

    @torch.no_grad()
    def test_new_prefill_recovers_lost_scratch_ack_without_replay(self):
        with owned(32, 1024, 3072, configured=True, bias=False) as (layer, inputs, policy):
            ledger = policy.shared_ledger
            transact, release = ledger._transaction, ledger.release
            original = InterruptedError("original Stop after workspace issue")
            refusal = O.NeuralStateResourcePause("workspace close acknowledgement temporarily lost", {"memoryPressure": True})
            issued, released = [], []

            @contextmanager
            def no_return_ack():
                with transact() as db:
                    yield db
                    row = db.execute("SELECT token FROM leases WHERE kind='ram' AND state='pending' AND bytes=?",
                        (T._SCRATCH,)).fetchone()
                if row and not issued:
                    issued.append(row[0])
                    raise original

            def no_release_ack(token):
                if issued and token == issued[0]:
                    released.append(token)
                    if len(released) == 1:
                        raise refusal
                return release(token)

            with patch.object(ledger, "_transaction", no_return_ack), patch.object(ledger, "release", no_release_ack), \
                    patch.object(T._Workspace, "project", side_effect=AssertionError("unacknowledged scratch executed")), \
                    self.assertRaises(InterruptedError) as error:
                layer(inputs)
            self.assertIs(error.exception, original)
            self.assertIs(original.cleanup_error, refusal)
            self.assertEqual(issued, released)
            self.assertEqual(len(issued), 1)
            self.assertEqual(original.retirement_owner.lease.token, issued[0])
            self.assertIsNone(original.retirement_owner.tensor)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (issued[0],)).fetchone(),
                    (T._SCRATCH, "pending"))
            original.retirement_owner.close()
            with ledger._transaction() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (issued[0],)).fetchone())

    @torch.no_grad()
    def test_admission_stop_and_capacity_fallback(self):
        with owned() as (layer, inputs, policy):
            reserve = policy.reserve_ram
            baseline = literal(layer, inputs)
            for error in (InterruptedError("original tiled Stop"),
                    O.NeuralStateResourcePause("cannot hold candidate", {"memoryPressure": True})):
                def fail(size, purpose):
                    if purpose == "Standard CPU tiled projection workspace":
                        raise error
                    return reserve(size, purpose)
                with patch.object(policy, "reserve_ram", fail):
                    if isinstance(error, InterruptedError):
                        with self.assertRaises(InterruptedError) as stopped:
                            layer(inputs)
                        self.assertIs(stopped.exception, error)
                    else:
                        self.assertEqual(bits(layer(inputs)), baseline)

    @torch.no_grad()
    def test_original_stop_survives_unacknowledged_workspace_retirement(self):
        with owned() as (layer, inputs, policy):
            reserve = policy.reserve_ram
            original = InterruptedError("stop during literal contacts")
            unavailable = O.NeuralStateResourcePause("late release refused", {"memoryPressure": True})
            attempts = []

            def lose_first_release(size, purpose):
                lease = reserve(size, purpose)
                if purpose == "Standard CPU tiled projection workspace":
                    actual = lease.release

                    def retry():
                        attempts.append(1)
                        if len(attempts) == 1:
                            raise unavailable
                        return actual()

                    lease.release = retry
                return lease

            with patch.object(policy, "reserve_ram", lose_first_release), patch.object(layer,
                    "iter_parallel_connection_records", side_effect=original):
                with self.assertRaises(InterruptedError) as stopped:
                    layer(inputs)
            self.assertIs(stopped.exception, original)
            self.assertIs(original.cleanup_error, unavailable)
            self.assertIsNone(original.retirement_owner.tensor)
            original.retirement_owner.close()
            self.assertEqual(len(attempts), 2)

    @torch.no_grad()
    def test_late_profile_and_unmeasured_geometry_are_literal(self):
        with owned() as (layer, inputs, policy):
            reserve = policy.reserve_ram
            baseline = literal(layer, inputs)
            old = sys.getprofile()

            def observe(size, purpose):
                lease = reserve(size, purpose)
                if purpose == "Standard CPU tiled projection workspace":
                    sys.setprofile(lambda *_args: None)
                return lease

            try:
                with patch.object(policy, "reserve_ram", observe), patch.object(T._Workspace, "project",
                        side_effect=AssertionError("late profile must decline the candidate")):
                    self.assertEqual(bits(layer(inputs)), baseline)
            finally:
                sys.setprofile(old)
            control = inputs[:, :1]
            expected = literal(layer, control)
            with patch.object(T, "workspace", side_effect=AssertionError("unmeasured shape asked for a workspace")):
                self.assertEqual(bits(layer(control)), expected)

    @torch.no_grad()
    def test_late_changed_stock_operation_and_missing_library_use_original(self):
        with owned() as (layer, inputs, policy):
            baseline = literal(layer, inputs)
            with patch.object(T._stock, "_library", return_value=None), patch.object(T._Workspace, "project",
                    side_effect=AssertionError("missing stock must not reach the sidecar")):
                with self.assertRaisesRegex(RuntimeError, "Native packed CPU kernel is not built"):
                    layer(inputs)
            calls = []
            reserve, ordinary = policy.reserve_ram, M._native_packed_projection

            def replacement(*args, **kwargs):
                calls.append(1)
                return ordinary(*args, **kwargs)

            def install(size, purpose):
                lease = reserve(size, purpose)
                if purpose == "Standard CPU tiled projection workspace":
                    M._native_packed_projection = replacement
                return lease

            with patch.object(M, "_native_packed_projection", ordinary), patch.object(policy, "reserve_ram", install):
                self.assertEqual(bits(layer(inputs)), baseline)
            self.assertEqual(len(calls), 4)
