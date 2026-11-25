"""Actual tiny native16 MPS activity/source/cursor operators, no full model.

The fixture has a real ResourcePolicy, device manager and shared pager. It
forbids CPU native arithmetic during accelerator work; byte readback is not a
CPU neural fallback or proof of a full trained/app lifecycle.
"""
from contextlib import ExitStack
import gc
import hashlib
import importlib
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tests.engine import test_standard_regional as fixture

P = fixture.PACKAGE
R, N = fixture.R, fixture.N
H = importlib.import_module(P + ".standard_regional_history")
G = importlib.import_module(P + ".standard_regional_generation")
I = importlib.import_module(P + ".generation_invocation")
O = importlib.import_module(P + ".offload")
D = importlib.import_module(P + ".device_resources")
W = importlib.import_module(P + ".working_attention_paging")
S = importlib.import_module(P + ".shared_resource_ledger")
K = importlib.import_module(P + ".packed_native_kernel")


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
class StandardRegionalMpsCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.scope = ExitStack(); self.addCleanup(self.scope.close)
        self.directory = Path(self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-standard-regional-mps-")))
        self.scope.callback(self.retire)
        self.reading = O.ResourceReading(32 * O.GIB, 24 * O.GIB, O.MIB, 128 * O.GIB, 100 * O.GIB)
        self.ledger = S.SharedResourceLedger(self.directory / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = O.ResourcePolicy(self.directory, disk_reserve_bytes=O.GIB, reading_provider=lambda: self.reading,
            shared_resource_owner_id="standard-regional-fixture", shared_storage_pool_bytes=4 * O.MIB,
            shared_ledger=self.ledger, execution_device="mps")
        self.policy.device_resources = D.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=self.policy)
        self.pager = W.WorkingAttentionPager(self.directory / "pages", resource_policy=self.policy,
            resident_budget_bytes=65536, scratch_budget_bytes=O.MIB, device_tile_budget_bytes=O.MIB,
            compute_device=torch.device("mps"))
        self.scope.callback(self.pager.close)
        self.owner = R.StandardRegionalRevisiting(2, reserve=self.policy.reserve_ram, working_pager=self.pager,
            generator=torch.Generator(device="cpu").manual_seed(13)).to("mps").eval()
        self.scope.callback(self.owner.close)
        self.scope.enter_context(patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")))
        B = importlib.import_module(P + ".brain")
        self.scope.enter_context(patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain forbidden")))

    @staticmethod
    def retire():
        gc.collect(); torch.mps.synchronize()
        importlib.import_module(P + ".generation_history").retry_generation_history_cleanup()

    def decoder(self):
        value = fixture.StandardRegionalCases.decoder_shell(self)
        value.standard_regional = self.owner
        value.to("mps").eval(); value.config.max_seq_len = 3
        value.language_head.fill_ternary_(0)
        return value

    @staticmethod
    def forbid_cpu_arithmetic():
        # Device topology may inspect library availability without executing
        # arithmetic. Permit that genuine capability query, forbid every CPU
        # projection/adjoint function itself instead of the loader/probe.
        def forbidden(*_args): raise AssertionError("CPU neural arithmetic forbidden")
        library = SimpleNamespace(**{name: forbidden for name in (
            "omni_weighted_ternary_forward_i8", "omni_weighted_ternary_input_gradient_f32",
            "omni_weighted_ternary_forward_f32", "omni_weighted_ternary_forward_f64")})
        return patch.object(K, "_library", return_value=library)

    @torch.no_grad()
    def test_strided_original_device_bytes_and_read_fence_are_bounded_and_do_not_escape(self):
        base = torch.arange(96, dtype=torch.float32, device="mps").reshape(4, 4, 6)
        values = (base, base.transpose(0, 2), base[1:, ::2, 1::2], base[0, 0, :1])
        buffer_pointer = self.owner._source_reader.buffer.data_ptr()
        for value in values:
            expected = hashlib.sha256(str((tuple(value.shape), str(value.dtype))).encode())
            expected.update(value.cpu().contiguous().view(torch.uint8).numpy().tobytes())
            self.assertEqual(self.owner.source_digest(value), expected.hexdigest())
            self.assertEqual(self.owner._source_reader.buffer.data_ptr(), buffer_pointer)
        admit = self.pager.admit_compute
        def changed(size, purpose, **options):
            base.data.add_(1)
            return admit(size, purpose, **options)
        with patch.object(self.pager, "admit_compute", side_effect=changed), self.assertRaisesRegex(RuntimeError, "read-only"):
            self.owner.source_digest(base)
        base.data.add_(1)  # The exact read fence must not persist across this call.
        self.assertEqual(base[0, 0, 0].item(), 1.)

    @torch.no_grad()
    def test_device_admission_cannot_retire_or_reenter_the_actual_source_owner(self):
        state = self.owner.initial_state(1, device=torch.device("mps"), dtype=torch.float32)
        self.scope.callback(state.close)
        value = state.activity
        digest = self.owner.source_digest(value)
        admit = self.pager.admit_compute
        def reenter(size, purpose, **options):
            with self.assertRaisesRegex(RuntimeError, "active source read"): self.owner.close()
            with self.assertRaisesRegex(RuntimeError, "active native/source"): state.close()
            with self.assertRaisesRegex(RuntimeError, "recursively"):
                self.owner.initial_state(1, device=torch.device("mps"), dtype=torch.float32)
            return admit(size, purpose, **options)
        with patch.object(self.pager, "admit_compute", side_effect=reenter):
            self.assertEqual(self.owner.source_digest(value), digest)
        self.assertFalse(self.owner._closed); self.assertFalse(state._closed)
        self.assertIs(state.activity, value)

    @torch.no_grad()
    def test_column_identity_uses_bounded_transfer_runs_not_one_gpu_command_per_token(self):
        value = torch.arange(2 * 1025, dtype=torch.long, device="mps").reshape(2, 1025)
        synchronize = torch.mps.synchronize
        with self.policy.reserve_ram(65536 + 1025 * 1056, "test-owned selected column identity metadata"), \
                patch.object(torch.mps, "synchronize", wraps=synchronize) as sync:
            digests = self.owner._source_reader.column_digests(value)
        self.assertEqual(sync.call_count, 2)
        cpu = value.cpu()
        for index in (0, 1024): self.assertEqual(digests[index], H._tensor_sha(cpu[:, index]))

    @torch.no_grad()
    def test_gpu_wire_image_fences_all_original_activity_before_first_window_admission(self):
        history = H.StandardRegionalHistory(self.owner); self.scope.callback(history.close)
        source = H.StandardRegionalSource(self.owner, torch.tensor([[1]], dtype=torch.long, device="mps"), generated_length=1)
        self.scope.callback(source.close)
        trial = history.trial(source, torch.ones(1, 1, 2, device="mps")); trial.commit()
        record = history.record(); readout = record["root"]["readout"]
        before, reserve = readout.clone(), self.policy.reserve_ram
        def changed(size, purpose):
            if purpose == "Standard restored exact source validation window": readout.data.add_(1)
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=changed), self.assertRaisesRegex(RuntimeError, "read-only"):
            H.StandardRegionalHistoryImage(record, source_policy=self.policy)
        self.assertTrue(torch.equal(readout, before))

    @torch.no_grad()
    def test_first_device_source_read_already_fences_the_other_original_cue(self):
        window, cue = torch.tensor([[1, 3]], device="mps"), torch.ones(1, 2, device="mps")
        admit = self.pager.admit_compute
        def changed(size, purpose, **options):
            cue.data.add_(1)
            return admit(size, purpose, **options)
        with patch.object(self.pager, "admit_compute", side_effect=changed), self.assertRaisesRegex(RuntimeError, "read-only"):
            H.StandardRegionalSource(self.owner, window, generated_length=2, cue=cue)
        self.assertTrue(torch.equal(cue, torch.ones_like(cue)))

    def _pending_source_token(self, lease):
        with self.ledger._transaction() as database:
            return database.execute("SELECT state FROM leases WHERE token=?", (lease._lease.token,)).fetchone()

    @torch.no_grad()
    def test_source_stop_retires_the_original_ram_lease_or_queues_only_that_lease(self):
        window = torch.tensor([[1, 3]], dtype=torch.long, device="mps")
        original_reserve, original_read = self.owner.reserve, self.pager.admit_compute
        for stop_on_read, lose_ack, stop_type in ((1, None, InterruptedError),
                (1, "before", W.WorkingAttentionCancelled), (2, "after", InterruptedError)):
            with self.subTest(stop_on_read=stop_on_read, lose_ack=lose_ack):
                held, callbacks, reads = [], [], []
                stop = stop_type("real device read stopped after source ownership was issued")
                release_error = OSError("exact source retirement lost its acknowledgement")

                def reserve(size, purpose):
                    lease = original_reserve(size, purpose)
                    if purpose == "Standard bounded original regional source identities":
                        release = lease.release
                        held.append((lease, release))
                        def retire():
                            callbacks.append(self.owner._phase)
                            if lose_ack != "before": release()
                            if lose_ack is not None: raise release_error
                        lease.release = retire
                    return lease

                def read(size, purpose, **options):
                    actual = original_read(size, purpose, **options)
                    if held:
                        reads.append(purpose)
                        if len(reads) == stop_on_read: raise stop
                    return actual

                try:
                    with patch.object(self.owner, "reserve", reserve), patch.object(self.pager, "admit_compute", read):
                        try: H.StandardRegionalSource(self.owner, window, generated_length=2)
                        except BaseException as raised: caught = raised
                        else: self.fail("source unexpectedly completed")
                    # Keep the original traceback alive here; assertRaises
                    # would detach it and hide a leak behind __del__ cleanup.
                    self.assertIs(caught, stop)
                    lease, _release = held[0]
                    self.assertEqual(callbacks, ["resource-retirement"])
                    if lose_ack is None:
                        self.assertIsNone(self._pending_source_token(lease))
                        self.assertEqual(self.owner._retired, [])
                    else:
                        self.assertIs(stop.cleanup_retirement_owner, self.owner)
                        self.assertIs(stop.cleanup_error.__cause__, release_error)
                        pending, = self.owner._retired
                        self.assertIs(pending.lease, lease)
                        self.assertEqual(self._pending_source_token(lease), ("pending",) if lose_ack == "before" else None)
                        frame = stop.__traceback__
                        while frame.tb_frame.f_code is not H.StandardRegionalSource.__init__.__code__:
                            frame = frame.tb_next
                        partial = frame.tb_frame.f_locals["self"]
                        partial.close()
                        self.assertEqual(callbacks, ["resource-retirement"])
                        self.assertIs(self.owner._retired[0], pending)
                finally:
                    # Retire failed baselines too, without letting test
                    # teardown lose the actual charged token or mask Stop.
                    for lease, release in held: lease.release = release
                    self.owner.retry_cleanup()
                    for custody in tuple(self.owner._custodies):
                        if any(custody.lease is lease for lease, _release in held): custody.close()
                self.assertIsNone(self._pending_source_token(held[0][0]))
                self.assertFalse(self.owner._retired)

    @torch.no_grad()
    def test_equal_bytes_with_changed_final_source_binding_retire_the_original_lease(self):
        window = torch.tensor([[1, 3]], dtype=torch.long, device="mps")
        held, original_reserve = [], self.owner.reserve

        def reserve(size, purpose):
            lease = original_reserve(size, purpose)
            if purpose == "Standard bounded original regional source identities":
                held.append(lease)
                # The actual final fence must notice this metadata-only
                # change even though every original source hash is equal.
                torch.autograd.graph.increment_version(window)
            return lease

        try:
            with patch.object(self.owner, "reserve", reserve):
                try: H.StandardRegionalSource(self.owner, window, generated_length=2)
                except ValueError as error: retained = error
                else: self.fail("the original closure binding was not checked")
            self.assertRegex(str(retained), "closure changed")
            lease, = held
            self.assertIsNone(self._pending_source_token(lease))
            self.assertEqual(self.owner._retired, [])
        finally:
            for custody in tuple(self.owner._custodies):
                if custody.lease in held: custody.close()
        self.assertEqual(window.cpu().tolist(), [[1, 3]])

    @torch.no_grad()
    def test_source_custody_shell_is_created_before_any_ram_can_be_issued(self):
        window = torch.tensor([[1, 3]], dtype=torch.long, device="mps")
        fault = MemoryError("cannot allocate original source custody shell")
        issued = []
        original = self.owner.reserve

        def capture(size, purpose):
            lease = original(size, purpose)
            issued.append(lease)
            return lease

        try:
            with patch.object(self.owner, "reserve", capture), patch.object(R, "_Custody", side_effect=fault):
                with self.assertRaises(MemoryError) as caught:
                    H.StandardRegionalSource(self.owner, window, generated_length=2)
            self.assertIs(caught.exception, fault)
            self.assertEqual(issued, [])
        finally:
            for lease in issued: lease.release()

    @torch.no_grad()
    def test_actual_mps_generation_and_typed_wire_resume_keep_regional_state_on_device(self):
        codec = importlib.import_module(P + ".execution_state_codec")
        cursor_module = importlib.import_module(P + ".generation_cursor")
        decoder, inputs = self.decoder(), torch.tensor([[1]], dtype=torch.long, device="mps")
        options = dict(max_new_tokens=4, top_k=1, printable_only=False, seed=7)
        global_rng = torch.random.get_rng_state().clone()
        with self.forbid_cpu_arithmetic():
            expected, entropies = decoder.generate(inputs, **options)
            calls = []
            def suspend(): calls.append(True); return len(calls) == 3
            with self.assertRaises(cursor_module.NativeGenerationSuspended) as raised:
                decoder.generate(inputs, suspension_check=suspend, **options)
            cursor = raised.exception.cursor; self.scope.callback(cursor.close)
            self.assertEqual(cursor.standard_activity.history._root.state.activity.device.type, "mps")
            writer = codec.ExecutionStateWriter(self.directory, policy=self.policy)
            tree = writer.encode(cursor)
            reader = codec.ExecutionStateReader(self.directory, writer.files, pager=self.pager, device=inputs.device, policy=self.policy)
            try:
                restored = reader.decode(tree)
                self.assertEqual(restored.standard_activity.history.record()["root"]["state"]["activity"].device.type, "mps")
                restored.bind_verified_cache(decoder)
                actual, resumed_entropy = decoder.generate(inputs, resume_cursor=restored, **options)
                self.assertTrue(torch.equal(actual, expected)); self.assertEqual(resumed_entropy, entropies)
                self.assertEqual(actual.device.type, "mps")
            finally: reader.close()
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))

    @torch.no_grad()
    def test_actual_gpu_source_quota_refusal_preserves_accepted_history_without_cpu_substitution(self):
        history = H.StandardRegionalHistory(self.owner); self.scope.callback(history.close)
        window = torch.tensor([[1]], dtype=torch.long, device="mps")
        source = H.StandardRegionalSource(self.owner, window, generated_length=1); self.scope.callback(source.close)
        with self.forbid_cpu_arithmetic():
            trial = history.trial(source, torch.ones(1, 1, 2, device="mps")); trial.commit()
        original, reserve = history._root, self.policy.reserve_ram
        def refuse(size, purpose):
            if "original regional source identities" in purpose:
                raise O.NeuralStateResourcePause("exact source identity quota refused", {"paused": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=refuse), \
                patch.object(self.owner, "reserve", side_effect=refuse), self.assertRaises(O.NeuralStateResourcePause):
            H.StandardRegionalSource(self.owner, torch.tensor([[1, 3]], dtype=torch.long, device="mps"), generated_length=2)
        self.assertIs(history._root, original)
        self.assertEqual((history.source_frontier, history.transition_frontier), (1, 1))


if __name__ == "__main__": unittest.main()
