"""NEW actual scalar/RMS COMPONENT controls; no whole-brain/corpus claims.

Real private factory/Generator/policy/pagers/ABI5/journal/MSS are used. Tiny
floating references below are test-only, not learned engine masters. Full
Brain/Decoder constructors and old scalar/norm initializers are forbidden.
Temp ABI5 only, actual OS readings, fixture1GiB floor/8MiB pool. Source draft
ONLY until Root reviews and authorizes this new bounded runtime cohort.
"""
from contextlib import ExitStack
import ctypes
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import basic_gains as V, basic_gain_learning as L, basic_native_factory as F, basic_native_state as C
from omni_core import basic_group_update as G
from omni_core.basic_gain_layout import BasicRmsDeclaration, BasicScalarDeclaration, GAIN_MATH
from omni_core.basic_learning import basic_packed_online_step
from omni_core.basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _output_pending
from omni_core.basic_ternary_codec import iter_unpack_trits
from omni_core.basic_training_namespace import BasicTrainingNamespace
from omni_core.native_core_paging import NativeCorePager
from omni_core.device_resources import DeviceResourceManager
from omni_core.drive_pool import PlacedSpillLease
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.training_randomness import learning_rand
from omni_core.working_attention_paging import WorkingAttentionPager


ROOT = Path(__file__).resolve().parents[2]


class BasicGainCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = Path(tempfile.mkdtemp(prefix="omni-basic-gain-abi5-", dir=os.environ.get("OMNI_BASIC_GAIN_SCRATCH_ROOT")))
        cls.retain_native = True; cls.addClassCleanup(cls.retire_native)
        spec = importlib.util.spec_from_file_location("omni_basic_gain_temp_build", ROOT / "scripts/build-basic-gain-native-kernels.py")
        builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
        builder.build(cls.native)  # ONLY separate temp ABI5; no installed/old artifacts.
        cls.retain_native = False
    @classmethod
    def retire_native(cls):
        print("BASIC_GAIN_ABI " + json.dumps({"path": str(cls.native), "retained": cls.retain_native}), flush=True)
        if not cls.retain_native: shutil.rmtree(cls.native)
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-gain-", dir=os.environ.get("OMNI_BASIC_GAIN_SCRATCH_ROOT")))
        self.domains, self.pagers, self.activities, self.namespaces, self.ledger = [], [], [], [], None
        self.addCleanup(self.retire)
        for kind in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-gain-component", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB: self.skipTest("actual statfs refused fixture floor/pool")
        if self.policy.status(estimated_ram_bytes=8 * O.MIB, fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS refused component headroom; no fabricated readings")
    def retire(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(t is self or getattr(t, "test_case", None) is self
            for t, _error in result.failures + result.errors)
        skipped = result is not None and any(t is self for t, _reason in result.skipped)
        cleanup = None
        try:
            gc.collect()
            for namespace in reversed(self.namespaces): namespace.close()
            for domain in reversed(self.domains):
                if domain._learning_step is not None: domain._learning_step.retry_cleanup()
                for owner in domain._children: owner.retry_cleanup()
                domain.close()
            for pager in reversed(self.activities): pager.close()
            for pager in reversed(self.pagers): pager.close()
            if self.ledger is not None:
                with self.ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        except BaseException as error: cleanup = error
        physical, seen = 0, set()
        for path in self.directory.rglob("*"):
            value = path.lstat()
            if (value.st_dev, value.st_ino) not in seen:
                seen.add((value.st_dev, value.st_ino)); physical += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
        if physical > 8 * O.MIB and cleanup is None: cleanup = AssertionError("actual physical scratch exceeded8MiB")
        retained = failed or cleanup is not None; type(self).retain_native |= retained
        print("BASIC_GAIN_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory), "physicalBytes": physical,
            "retained": retained, "cleanupAcknowledged": cleanup is None, "verified": not failed and not skipped and cleanup is None}), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup
    def pager(self, name):
        value = NativeCorePager(self.directory / name, resource_policy=self.policy, cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        self.pagers.append(value); return value
    def activity(self, domain, name):
        value = WorkingAttentionPager(self.directory / name, resource_policy=self.policy, compute_device="cpu",
            resident_budget_bytes=O.MIB, scratch_budget_bytes=65536, device_tile_budget_bytes=65536, page_tokens=8)
        self.activities.append(value); domain.bind_working_pager(value)
    def born(self, name="born"):
        views = (BasicRmsDeclaration("decoder.blocks.0.norm", 137), BasicScalarDeclaration("decoder.residual_gain", .3, 137, .025))
        with patch.object(M.RMSNorm, "__init__", side_effect=AssertionError("old RMS initializer forbidden")), \
                patch.object(M.PackedAdaptiveTernaryScalar, "__init__", side_effect=AssertionError("old scalar initializer forbidden")), \
                patch.object(M.PackedAdaptiveTernaryEmbedding, "__init__", side_effect=AssertionError("old gain embedding initializer forbidden")):
            domain = F.BasicNativeDomain.native_gain_component(self.policy, self.pager(name), views, seed=9323, kernel_directory=self.native)
        self.domains.append(domain); self.activity(domain, name + "-activity")
        return domain, tuple(domain._nodes[value.module_name] for value in views)
    @staticmethod
    def raw(owner, key):
        value = owner._buffers[key]; return bytes(owner._read_bytes(value, 0, value.numel()))
    def delta(self, view):
        owner = view.gain_owner
        values = tuple(iter_unpack_trits(owner.layout.weights, self.raw(owner, "_basic_codes")))
        scales = self.raw(owner, "_basic_scales_le")
        return torch.tensor([q * struct.unpack_from("<e", scales, index // 128 * 2)[0]
            for index, q in enumerate(values)], dtype=torch.float64)
    def fixed_offset(self, view):
        owner = view.gain_owner
        trits = tuple(index % 3 - 1 for index in range(128))
        with torch.no_grad(), owner.prepare_group_update((G.BasicGroupReplacement("weights", 0, trits),), expected_epoch=owner.mutation_epoch) as tx:
            tx.apply()
    def operator(self, domain, views, inspect=None):
        norm, scalar = views
        inputs = (torch.arange(2 * 3 * 137, dtype=torch.float32).view(2, 137, 3).transpose(1, 2) / 97 - 2).requires_grad_()
        downstream = torch.arange(2 * 3 * 137, dtype=torch.float32).view(2, 137, 3).transpose(1, 2) / 191 - .4
        with basic_packed_online_step((domain.root,), learning_rate=.05) as step:
            output, value = norm(inputs), scalar()
            loss = (output * downstream).sum() + value * .7
            try:
                loss.backward()
                if inspect is not None: inspect(step, inputs, downstream)
            finally: inputs.grad = None; output = value = loss = None
    def save(self, domain, name):
        store = O.MutableStateStore(self.directory / (name + "-state"), domain.source_id, self.policy)
        replay = O.DurableReplayBuffer(self.directory / (name + "-replay.sqlite3"), self.policy)
        with domain.checkpoint_source() as source:
            pointer = source.stage(store, replay); source.publish(store, pointer)
        return store, replay, pointer

    def selected_drive(self):
        # Controlled local-picker enrollment against actual directory/inode
        # facts. Actual DrivePool/SQLite quotas/statfs are used below; this is
        # NOT a Main picker/OS-authority integration qualification.
        root = self.directory / "selected-drive"; root.mkdir()
        backing = root / ".omni-spill-gain-fixture"; backing.mkdir()
        original, owned = root.stat(), backing.stat()
        with self.ledger._transaction() as db:
            db.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)", ("gain-fixture", str(root), str(backing),
                str(original.st_dev), str(original.st_ino), str(owned.st_dev), str(owned.st_ino), str(original.st_dev), 0))
            db.execute("INSERT INTO drive_access VALUES(?,?)", (self.policy.shared_resource_owner_id, "gain-fixture"))
        settings = {"version": 1, "allocations": [{"deviceId": "storage:" + hashlib.sha256(str(root).encode()).hexdigest()[:24],
            "enabled": True, "mode": "manual", "percent": 100, "autoIncrease": False}],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": [str(root)]}
        self.policy.device_resources = DeviceResourceManager(settings, policy=self.policy, torch_module=torch)

    def test_actual_native_composites_skip_old_init_zero_gain_scalar_and_no_global_rng(self):
        before = torch.get_rng_state().clone()
        domain, (norm, scalar) = self.born()
        self.assertIs(type(norm), V.BasicRMSNorm); self.assertIs(type(scalar), V.BasicPackedScalar)
        self.assertIs(F.require_basic_component(domain), domain)
        self.assertEqual(norm.gain_owner.owner_id, "decoder.blocks.0.norm.scale_delta.owner")
        self.assertEqual(scalar.gain_owner.owner_id, "decoder.residual_gain.levels.owner")
        self.assertEqual(list(domain.root.parameters()), []); self.assertTrue(all(v.dtype == torch.uint8 for v in domain.root.buffers()))
        self.assertEqual(domain._drawn_trits, 0); self.assertTrue(torch.equal(self.delta(norm), torch.zeros(137, dtype=torch.float64)))
        inputs = torch.arange(2 * 3 * 137, dtype=torch.float32).view(2, 137, 3).transpose(1, 2) / 71 - 4
        inverse = torch.rsqrt(inputs.double().square().mean(-1, keepdim=True) + norm.eps)
        with torch.no_grad():
            output, value, empty = norm(inputs), scalar(), norm(torch.empty((2, 0, 137)))
        self.assertTrue(torch.equal(output, (inputs.double() * inverse).float()))
        self.assertEqual(float(value), float(torch.tensor(math.tanh(.3), dtype=torch.float32)))
        self.assertEqual(tuple(empty.shape), (2, 0, 137)); output = value = empty = None
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()

    def test_real_nd_input_adjoint_flat_gain_gradients_stats_preadmission_and_callback_barrier(self):
        domain, views = self.born(); norm, scalar = views
        self.fixed_offset(norm)
        before, delta = {v.gain_owner: v.gain_owner._canonical_state for v in views}, self.delta(norm)
        original_empty, reserve, active, observed, barriers = torch.empty, self.policy.reserve_ram, [], [], []
        initialize = L.BasicGainBackwardBinding.__init__
        def bind(binding, key, step, view, inputs):
            if not active: active.append(step)
            return initialize(binding, key, step, view, inputs)
        def empty(*args, **kwargs):
            source = norm.gain_owner._active_source
            if type(source) is V.BasicGainReadSource and source.gradient is not None and kwargs.get("dtype") == torch.float64:
                self.assertEqual(tuple(args[0]), (6,)); self.assertIsNotNone(source._lease)
                lease = source._lease._lease
                with self.ledger._transaction() as db: row = db.execute("SELECT bytes,state FROM leases WHERE token=?", (lease.token,)).fetchone()
                self.assertEqual(row[1], "pending"); self.assertGreaterEqual(row[0], 6 * 8 + 128 * 4 + 160)
                observed.append(lease.token)
            return original_empty(*args, **kwargs)
        def admission(count, purpose, *args, **kwargs):
            if active and purpose.startswith("Basic gain ") or active and purpose == "Basic ABI5 verified gain code mapping":
                step = active[0]; state = step.require_trial_generator().get_state()
                with self.assertRaises(RuntimeError): learning_rand((1,), dtype=torch.float32, device="cpu")
                with self.assertRaisesRegex(RuntimeError, "cannot reenter"): step.close()
                self.assertTrue(torch.equal(state, step.require_trial_generator().get_state())); barriers.append(purpose)
            return reserve(count, purpose, *args, **kwargs)
        def inspect(step, inputs, dy):
            self.assertTrue(all(owner._canonical_state is state for owner, state in before.items()))
            x, g, gain = inputs.detach().double(), dy.double(), 1 + delta
            a = torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.eps); u = x * a
            dx = (a * (g * gain - u * (g * gain * u).sum(-1, keepdim=True) / 137)).float()
            self.assertTrue(torch.allclose(inputs.grad, dx, atol=2e-5, rtol=1e-5))
            expected = {norm.gain_owner: (g * x * a).sum((0, 1)).float(), scalar.gain_owner:
                torch.full((137,), float(torch.tensor(.7)) * (1 - math.tanh(.3) ** 2), dtype=torch.float32)}
            found = {owner: torch.zeros(137) for owner in before}
            for owner, stream, group, gradient in step.controller.basic_groups.gradients():
                self.assertEqual(stream, "weights"); span = G.group_bit_span(owner.layout.weights, group)
                found[owner][span.logical_start:span.logical_start + span.trits] = gradient
            for owner, values in expected.items(): self.assertTrue(torch.allclose(found[owner], values, atol=2e-5, rtol=1e-6))
            self.assertIsNone(step.snapshot.outer_owner)
        with patch.object(L.BasicGainBackwardBinding, "__init__", bind), patch.object(torch, "empty", side_effect=empty), \
                patch.object(self.policy, "reserve_ram", side_effect=admission):
            self.operator(domain, views, inspect)
        self.assertEqual(len(observed), 1); self.assertTrue(barriers); self.assertEqual(domain._learning_head[0], 1)

    def test_full_gain_gradient_tile_preserves_chronological_sums_and_error_order(self):
        from omni_core.basic_gain_kernel import load_basic_gain_kernel

        kernel = load_basic_gain_kernel(self.native).omni_basic_radix3_rms_gain_gradient_f32
        rows, width, first, count = 512, 384, 256, 128
        n = rows * width
        x = (ctypes.c_float * n)(*(((index % 47) - 20) / 13 for index in range(n)))
        dy = (ctypes.c_float * n)(*(((index % 53) - 17) / 19 for index in range(n)))
        inverse = (ctypes.c_double * rows)(*(0.13 / (1 + row % 11) for row in range(rows)))
        sentinel = 0x7fc25c71
        out = (ctypes.c_uint32 * count)(*([sentinel] * count))

        def run():
            return kernel(x, n, dy, n, inverse, rows, rows, width, first, count, out, count)

        self.assertEqual(run(), 0)
        reference = bytearray()
        for channel in range(first, first + count):
            total = 0.0
            for row in range(rows):
                index = row * width + channel
                total += (x[index] * inverse[row]) * dy[index]
            reference.extend(struct.pack("=f", total))
        self.assertEqual(bytes(out), reference)

        out[:] = [sentinel] * count
        dy[n - 1] = math.inf
        self.assertEqual(run(), 8)  # Nonfinite activity in the final channel/sample.
        self.assertEqual(list(out), [sentinel] * count)

        x[first] = dy[first] = float.fromhex("0x1.fffffep127")
        self.assertEqual(run(), 9)  # The earlier channel's overflow wins.
        self.assertEqual(list(out), [sentinel] * count)

    def test_actual_mss_v4_fresh_composite_restore_same_owned_rng_and_private_trial(self):
        domain, views = self.born(); self.operator(domain, views)
        store, replay, pointer = self.save(domain, "saved")
        record = store._generation(pointer)["metadata"]["basicComponent"]
        self.assertEqual(record["version"], 4); self.assertTrue(all(v["math"] == GAIN_MATH for v in record["gainViews"]))
        target = C.restore_basic_component(store, pointer, self.pager("restored"), replay,
            self.directory / "restored-engine", kernel_directory=self.native)
        self.domains.append(target); self.activity(target, "restored-activity")
        restored = tuple(target._nodes[V.require_basic_gain(v)[0].module_name] for v in views)
        for original, after in zip(views, restored):
            self.assertIsNot(after, original); self.assertIsNot(after.gain_owner, original.gain_owner)
            self.assertEqual(after.gain_owner._digests(), original.gain_owner._digests())
        self.operator(domain, views); self.operator(target, restored)
        self.assertTrue(torch.equal(target._rng_state(), domain._rng_state()))
        self.assertEqual([v.gain_owner._digests() for v in views], [v.gain_owner._digests() for v in restored])
        before, rng = {v.gain_owner: v.gain_owner._canonical_state for v in views}, domain._rng_state()
        private = BasicTrainingNamespace.prepare(domain, self.directory / "private", cancelled=lambda: False)
        self.namespaces.append(private); self.operator(private.private_domain, views); private.close()
        self.assertTrue(all(owner._canonical_state is state for owner, state in before.items()))
        self.assertTrue(torch.equal(rng, domain._rng_state()))
        malformed = json.loads(json.dumps(record)); malformed["gainViews"][0]["eps"] = False
        with self.assertRaises(ValueError): C._parse_record(malformed)
        malformed = json.loads(json.dumps(record)); malformed["gainViews"][1]["leafPath"] = "decoder.other"
        with self.assertRaises(ValueError): C._parse_record(malformed)

    def test_real_quota_and_callback_role_or_raw_drift_refuse_without_source_rebaseline(self):
        domain, (norm, _scalar) = self.born()
        owner, reserve = norm.gain_owner, self.policy.reserve_ram
        for mutation in ("view", "raw", "workspace"):
            inputs = torch.ones((2, 137), dtype=torch.float32); fired = []
            def callback(count, purpose, *args, **kwargs):
                lease = reserve(count, purpose, *args, **kwargs)
                target = ("Basic ABI5 verified gain code mapping" if mutation == "workspace" else
                    "Basic gain original activity and bounded statistics workspace")
                if purpose == target and not fired:
                    fired.append(True)
                    if mutation == "view": norm._modules = dict(norm._modules)
                    elif mutation == "raw": ctypes.c_float.from_address(inputs.data_ptr()).value = 7.25
                    else:
                        source = owner._active_source
                        source._scratch = torch.empty((1,), dtype=torch.uint8)
                        source._workspace = None  # Cannot suppress the PRIVATE expected binding.
                return lease
            with torch.no_grad(), patch.object(self.policy, "reserve_ram", side_effect=callback):
                with self.assertRaises(RuntimeError): norm(inputs)
            self.assertEqual(fired, [True]); self.assertIsNone(owner._active_source)
            if mutation == "view": norm._modules = V._VIEWS[norm][3]
            elif mutation == "raw": self.assertEqual(float(inputs[0, 0]), 7.25)  # Never undo caller mutation.
        self.ledger.set_ram_ceiling(0)
        try:
            with torch.no_grad(), self.assertRaises(O.NeuralStateResourcePause): norm(torch.ones((2, 137)))
        finally: self.ledger.set_ram_ceiling(None)
        self.assertIsNone(owner._active_source); F.require_basic_component(domain)
        self.selected_drive()
        reserve, disk, refresh = self.policy.reserve_ram, self.policy.require_disk, PlacedSpillLease.refresh_physical
        for target in ("stats", "tile", "refresh-tile"):
            with self.subTest(selectedDriveTamper=target):
                actual, views = self.born("spill-" + target)
                before = {v.gain_owner: v.gain_owner._canonical_state for v in views}; rng = actual._rng_state()
                forced, mutated, restored, pending = [], [], [], []
                def ram(count, purpose, *args, **kwargs):
                    if purpose == "Basic existing collective RAM-first derivative journal":
                        # Deliberately oversized ACTUAL request gives the
                        # canonical real no-grant branch. Fault-only, NOT a
                        # measured-capacity claim or fabricated free reading.
                        status = self.policy.status(fresh_memory_sample=True)
                        forced.append(count)
                        return reserve(2 * status["systemRamBudgetBytes"] + 1, purpose, *args, **kwargs)
                    return reserve(count, purpose, *args, **kwargs)
                def current():
                    frame = V._JOURNAL_TILE.get()
                    if frame is None or type(frame[0].origin[0]) is not BasicRmsDeclaration: return None
                    source = frame[0]
                    self.assertIs(type(source.step._spill), PlacedSpillLease)
                    self.assertEqual(source.step._spill.path.suffix, ".activity")
                    self.assertTrue(source.step._spill.path.is_file())
                    self.assertIsNone(self.policy.reading_provider)
                    return frame
                def mutate(frame, statistics):
                    source, tile = frame[0], frame[2]
                    with self.assertRaises(RuntimeError): source.compute()
                    with self.assertRaises(RuntimeError): source.close()
                    value = source._statistics if statistics else tile
                    size = 8 if statistics else 4
                    address = value.data_ptr(); old = ctypes.string_at(address, size)
                    pending.append((address, old))
                    if statistics: ctypes.c_double.from_address(address).value *= 2
                    else: ctypes.c_float.from_address(address).value += 1.25
                    mutated.append(True)
                def require_disk(count, purpose="native allocation"):
                    result = disk(count, purpose)
                    frame = current()
                    if purpose == "Basic next existing derivative journal write" and frame is not None and not mutated and target != "refresh-tile":
                        mutate(frame, target == "stats")
                    return result
                def refreshed(lease):
                    refresh(lease)
                    frame = current()
                    if frame is not None and target == "refresh-tile" and not mutated: mutate(frame, False)
                    elif frame is not None and pending:
                        address, old = pending.pop(); ctypes.memmove(address, old, len(old)); restored.append(True)
                with patch.object(self.policy, "reserve_ram", side_effect=ram), patch.object(self.policy, "require_disk", side_effect=require_disk), \
                        patch.object(PlacedSpillLease, "refresh_physical", refreshed):
                    with self.assertRaises(RuntimeError): self.operator(actual, views)
                self.assertEqual(len(forced), 1); self.assertEqual(mutated, [True]); self.assertEqual(restored, [])
                self.assertTrue(all(v.gain_owner._canonical_state is before[v.gain_owner] for v in views))
                self.assertTrue(torch.equal(rng, actual._rng_state())); self.assertIsNone(actual._learning_step)

    def test_actual_output_return_ack_live_view_and_source_close_ack_retry_same_owner(self):
        domain, (norm, _scalar) = self.born(); owner = norm.gain_owner
        fired = []
        def trace(frame, event, argument):
            if (event == "return" and frame.f_code is O.ResourcePolicy.reserve_ram.__code__ and frame.f_locals.get("self") is self.policy
                    and frame.f_locals.get("operation") == "Basic gain output native storage custody" and not fired):
                fired.append(argument); raise RuntimeError("gain output actual RETURN ACK lost")
            return trace
        sys.settrace(trace)
        try:
            with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "RETURN ACK"): norm(torch.ones((2, 137)))
        finally: sys.settrace(None)
        self.assertEqual(len(fired), 1); self.assertTrue(any(_output_pending(v) for v in owner._outputs))
        owner.retry_cleanup(); self.assertFalse(any(_output_pending(v) for v in owner._outputs))
        inputs = torch.ones((2, 137))
        with torch.no_grad(): source = V.BasicGainReadSource.prepare(norm, inputs); output = source.compute()
        release, lost = source._lease.release, []
        def lose():
            release()
            if not lost: lost.append(True); raise RuntimeError("gain Source actual release ACK lost")
        with patch.object(source._lease, "release", side_effect=lose), self.assertRaises(BasicOwnerCleanupPending): source.close()
        self.assertIs(owner._active_source, source)
        with self.assertRaises(RuntimeError): source.compute()
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("cleanup cannot admit/recompute")): source.close()
        alias = output[:, :1]; output = None; gc.collect(); owner.retry_cleanup()
        self.assertTrue(any(v.lease is not None for v in owner._outputs)); alias = None; gc.collect(); owner.retry_cleanup()
        self.assertFalse(any(v.lease is not None for v in owner._outputs))

    def test_partial_second_composite_union_restores_same_joint_beforeimage_and_private_rng(self):
        domain, views = self.born(); self.fixed_offset(views[0])
        owners = tuple(v.gain_owner for v in views)
        before = {owner: (owner._canonical_state, owner._digests()) for owner in owners}; rng = domain._rng_state()
        low, high = owners[1]._basic_codes.data_ptr(), owners[1]._basic_codes.data_ptr() + owners[1]._basic_codes.numel()
        write, fired = G._write_bytes, []
        def fail(destination, value):
            write(destination, value)
            if low <= destination < high and not fired:
                fired.append(True); raise RuntimeError("actual second scalar canonical write lost ACK")
        with patch.object(G, "_write_bytes", fail), self.assertRaisesRegex(RuntimeError, "lost ACK"):
            self.operator(domain, views)
        self.assertEqual(fired, [True])
        self.assertTrue(all(owner._canonical_state is state and owner._digests() == raw for owner, (state, raw) in before.items()))
        self.assertTrue(torch.equal(rng, domain._rng_state())); self.assertIsNone(domain._batch_snapshot)

    def test_single_token_rms_shares_only_its_original_workspace_and_output(self):
        from omni_core import basic_tables as tables
        if not tables._table_loan_runtime() or not tables._share_observer.initialize_at_worker_startup():
            self.skipTest("needs the qualified one-token M1/Torch RMS route")
        name, width = "decoder.blocks.0.norm", 256
        domain = F.BasicNativeDomain.native_gain_component(self.policy, self.pager("rms"),
            (BasicRmsDeclaration(name, width),), seed=9323, kernel_directory=self.native)
        self.domains.append(domain); self.activity(domain, "rms-activity")
        view = domain._nodes[name]; owner = view.gain_owner
        x = torch.linspace(-2, 2, width).reshape(1, 1, width)
        rng, state = torch.get_rng_state().clone(), owner._digests()
        moved = []
        original = tables._handoff_workspace_output

        def witness(loans, source):
            self.assertIs(loans, V._GAIN_LOANS)
            self.assertTrue(all(value is None for value in source._work()))
            loan = loans[source]
            self.assertIs(loan.lease, loan.output.lease)
            original(loans, source)
            moved.append(loan.lease._lease.token)

        with torch.no_grad(), patch.object(tables, "_TABLE_LOAN_TARGET", False):
            reference = view(x).view(torch.uint8).clone()
            two = x.repeat(1, 2, 1)
            batch_reference = view(two).view(torch.uint8).clone()
        with torch.no_grad(), patch.object(tables, "_handoff_workspace_output", witness):
            y = view(x)
            self.assertTrue(torch.equal(y.view(torch.uint8), reference))
            self.assertTrue(torch.equal(view(two).view(torch.uint8), batch_reference))
        self.assertEqual(len(moved), 1)
        self.assertEqual(owner._digests(), state)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        with self.ledger._transaction() as db:
            self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (moved[0],)).fetchone(),
                (4096 + width * 4, "pending"))
        y = None; gc.collect(); owner.retry_cleanup()
        with self.ledger._transaction() as db:
            self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (moved[0],)).fetchone())

    def test_measured_rms_prefill_and_small_decode_keep_the_original_output_loan(self):
        from omni_core import basic_tables as tables
        if not tables._table_loan_runtime() or not tables._share_observer.initialize_at_worker_startup():
            self.skipTest("needs the qualified M1 Basic RMS workspace path")
        for samples, width in ((1, 128), (2, 320), (4, 384)):
            with self.subTest(samples=samples, width=width):
                name = "decoder.blocks.0.norm"
                domain = F.BasicNativeDomain.native_gain_component(self.policy, self.pager(f"rms-{samples}-{width}"),
                    (BasicRmsDeclaration(name, width),), seed=9323, kernel_directory=self.native)
                self.domains.append(domain)
                self.activity(domain, f"rms-activity-{samples}-{width}")
                view = domain._nodes[name]
                owner = view.gain_owner
                self.fixed_offset(view)
                source = torch.linspace(-3., 2., samples * width).reshape(1, samples, width)
                rng, state = torch.get_rng_state().clone(), owner._digests()
                old = V._MEASURED_RMS_WORKSPACE_GEOMETRIES - {(samples, width)}
                with (torch.no_grad(), patch.object(V, "_MEASURED_RMS_WORKSPACE_GEOMETRIES", old),
                        patch.object(V, "_MEASURED_RMS_WORKSPACE_WIDTHS", frozenset(w for _, w in old))):
                    reference = view(source)
                    expected = reference.view(torch.uint8).clone(), reference.stride(), reference.dtype, reference._version
                del reference
                owner.retry_cleanup()

                original, moved = tables._handoff_workspace_output, []

                def witness(loans, read):
                    self.assertIs(loans, V._GAIN_LOANS)
                    self.assertIs(read.owner, owner)
                    self.assertTrue(all(value is None for value in read._work()))
                    loan = loans[read]
                    self.assertIs(read._lease, loan.output.lease)
                    token = loan.lease._lease.token
                    original(loans, read)
                    moved.append(token)

                with torch.no_grad(), patch.object(tables, "_handoff_workspace_output", witness):
                    output = view(source)
                    self.assertTrue(torch.equal(output.view(torch.uint8), expected[0]))
                    self.assertEqual((output.stride(), output.dtype, output._version), expected[1:])
                    alias = output[..., :1]
                del output
                owner.retry_cleanup()
                self.assertEqual(len(moved), 1)
                with self.ledger._transaction() as db:
                    self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (moved[0],)).fetchone(),
                        (4096 + 4 * samples * width, "pending"))
                del alias
                owner.retry_cleanup()
                with self.ledger._transaction() as db:
                    self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (moved[0],)).fetchone())
                self.assertEqual(owner._digests(), state)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_measured_rms_prefill_keeps_atomic_pressure_fallback_and_original_stop(self):
        from omni_core import basic_cortical_inspection as inspection, basic_tables as tables, exact_prefix_reuse
        if not tables._table_loan_runtime() or not tables._share_observer.initialize_at_worker_startup():
            self.skipTest("needs the qualified M1 Basic RMS workspace path")
        name, width, samples = "decoder.blocks.0.norm", 320, 4
        domain = F.BasicNativeDomain.native_gain_component(self.policy, self.pager("rms-prefill-pressure"),
            (BasicRmsDeclaration(name, width),), seed=9323, kernel_directory=self.native)
        self.domains.append(domain)
        self.activity(domain, "rms-prefill-pressure-activity")
        view = domain._nodes[name]
        owner = view.gain_owner
        self.fixed_offset(view)
        inputs = torch.linspace(2., -1., samples * width).reshape(1, samples, width)
        rng, state = torch.get_rng_state().clone(), owner._digests()
        with torch.no_grad():
            expected = view(inputs).view(torch.uint8).clone()
        owner.retry_cleanup()

        def pending():
            with self.ledger._transaction() as db:
                return db.execute("SELECT token,bytes FROM leases WHERE kind='ram' AND state='pending' ORDER BY token").fetchall()

        before = pending()
        original, refused = V._prepay_gain_output, []

        def refuse(read, amount, purpose):
            self.assertTrue(V._stock_gain_loan(read))
            self.ledger.set_ram_ceiling(0)
            try:
                with patch.object(exact_prefix_reuse, "reclaim_optional_prefixes",
                        side_effect=AssertionError("optional RMS admission must not reclaim")):
                    eligible = original(read, amount, purpose)
            finally:
                self.ledger.set_ram_ceiling(None)
            self.assertNotIn(read, tables._RAM_PENDING)
            self.assertNotIn(read, V._GAIN_LOANS)
            refused.append(eligible)
            return eligible

        with torch.no_grad(), patch.object(V, "_prepay_gain_output", refuse):
            self.assertTrue(torch.equal(view(inputs).view(torch.uint8), expected))
        self.assertEqual(refused, [False])
        owner.retry_cleanup()
        stop, seen = InterruptedError("Stop at the original Basic RMS output"), []

        def stop_here(read, activity, output):
            self.assertIs(activity, inputs)
            self.assertIn(read, V._GAIN_LOANS)
            self.assertTrue(torch.equal(output.view(torch.uint8), expected))
            seen.append(read.owner)
            raise stop

        with (torch.no_grad(), patch.object(inspection, "observe_basic_output", stop_here),
                self.assertRaises(InterruptedError) as caught):
            view(inputs)
        self.assertIs(caught.exception, stop)
        self.assertEqual(seen, [owner])
        stop.__traceback__ = None
        del caught, stop
        gc.collect()
        owner.retry_cleanup()
        self.assertIsNone(owner._active_source)
        self.assertEqual(owner._native_core_pager._owners[owner].pins, 0)
        self.assertEqual(pending(), before)
        self.assertEqual(owner._digests(), state)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))

    def test_scalar_gains_separately_transfer_original_tokens_and_restore_late_observer_path(self):
        from omni_core import basic_tables as tables
        if not tables._table_loan_runtime() or not tables._share_observer.initialize_at_worker_startup():
            self.skipTest("needs the qualified M1/Torch packed scalar route")
        declarations = (BasicScalarDeclaration("decoder.workspace_strength", .12),
            BasicScalarDeclaration("decoder.memory_strength", .15))
        domain = F.BasicNativeDomain.native_gain_component(self.policy, self.pager("scalar"),
            declarations, seed=9323, kernel_directory=self.native)
        self.domains.append(domain); self.activity(domain, "scalar-activity")
        views = tuple(domain._nodes[d.module_name] for d in declarations)
        owners = tuple(v.gain_owner for v in views)
        state, rng = [o._digests() for o in owners], torch.get_rng_state().clone()

        def bits(value): return bytes(value.reshape(1).view(torch.uint8).tolist())

        with torch.no_grad(), patch.object(tables, "_TABLE_LOAN_TARGET", False):
            expected = tuple(bits(view()) for view in views)
        with torch.no_grad():
            outputs = tuple(view() for view in views)
        self.assertEqual(tuple(map(bits, outputs)), expected)
        grants = [owner._outputs[-1].lease for owner in owners]
        tokens = [grant._lease.token for grant in grants]
        self.assertEqual(len(set(tokens)), 2)
        with self.ledger._transaction() as db:
            for grant, token in zip(grants, tokens):
                self.assertEqual(grant.operation, "Basic gain original activity and bounded statistics workspace")
                self.assertEqual(db.execute("SELECT bytes,state FROM leases WHERE token=?", (token,)).fetchone(),
                    (4100, "pending"))

        borrow, actions = tables._borrow_workspace_output, []
        def profile(frame, event, _arg):
            if event == "call" and frame.f_code is O.ResourcePolicy.reserve_ram.__code__:
                actions.append(frame.f_locals["operation"])
        def observe_after_prepay(loans, source, result, amount, output_type, still_qualified):
            self.assertIn(source, loans)
            sys.setprofile(profile)
            return borrow(loans, source, result, amount, output_type, still_qualified)
        try:
            with torch.no_grad(), patch.object(tables, "_borrow_workspace_output", observe_after_prepay):
                self.assertEqual(bits(views[0]()), expected[0])
        finally:
            sys.setprofile(None)
        self.assertIn("Basic gain output native storage custody", actions)
        self.assertEqual([o._digests() for o in owners], state)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        outputs = None; gc.collect()
        for owner in owners: owner.retry_cleanup()
        with self.ledger._transaction() as db:
            for token in tokens:
                self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?", (token,)).fetchone())


if __name__ == "__main__": unittest.main()
