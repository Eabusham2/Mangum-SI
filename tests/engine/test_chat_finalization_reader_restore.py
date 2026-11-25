"""New reader-only fault controls over genuine direct/selected-Store owners.

The shared fixture uses actual tiny source tensors, policy/SQLite custody,
selected capsule files, compatibility seal and parameter-journal import. It
does not construct a Brain/Decoder, generate, train or claim Complete/CAS.
"""
import unittest
from unittest.mock import patch

import torch

from test_chat_finalization_sources import FinalizationSourcesCases, C, S, R, O


@unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; no GPU claim")
class FinalizationReaderRestoreCases(unittest.TestCase):
    def setUp(self):
        self.fixture = FinalizationSourcesCases(methodName="test_selected_store_issues_authenticated_source_and_reuses_same_window_without_rebaseline")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.select_mps()

    def test_actual_legacy_direct_mps_entry_keeps_default_no_manager_and_prepaid_original_window(self):
        self.fixture.policy.device_resources = None
        owner, cursor = self.fixture.direct_cursor()
        reader = owner.source_reader
        buffer, lease = reader._buffer, reader._lease
        group = "ram:system" if R.platform.system() == "Darwin" and R.platform.machine().lower() in {"arm64", "aarch64"} else "mps:0"
        self.assertEqual(reader._legacy_budget[1:3], ("mps", group))
        self.assertIsNone(self.fixture.policy.device_resources)
        with patch.object(self.fixture.policy, "reserve_ram", side_effect=AssertionError("late read admission")), \
                patch.object(self.fixture.policy, "require_device", side_effect=AssertionError("invented device manager")):
            cursor.require_prepared_source_integrity()
            with cursor.admission_guard():
                with self.assertRaisesRegex(RuntimeError, "read-only"): cursor.generated.data.zero_()
        self.assertIs(reader._buffer, buffer)
        self.assertIs(reader._lease, lease)
        self.assertEqual(self.fixture.policy.configured_system_ram_share_percent, 0.)

    def test_direct_mps_raw_callback_edit_overrides_pressure_without_new_read_admission(self):
        owner, cursor = self.fixture.direct_cursor()
        reader = owner.source_reader
        buffer, lease = reader._buffer, reader._lease
        version, pointer = cursor.generated._version, cursor.generated.data_ptr()
        pressure = O.NeuralStateResourcePause("controlled output pressure", {"fixture": True})
        with patch.object(self.fixture.policy, "reserve_ram", side_effect=AssertionError("late read admission")), \
                patch.object(self.fixture.policy, "require_device", side_effect=AssertionError("late device admission")), \
                patch.object(torch, "empty", side_effect=AssertionError("new tensor storage")), \
                patch.object(torch.Tensor, "cpu", side_effect=AssertionError("whole tensor CPU transfer")), \
                patch.object(torch.Tensor, "clone", side_effect=AssertionError("whole tensor clone")), \
                self.assertRaisesRegex(ValueError, "raw tensor bytes changed") as failed:
            with reader.admission_guard(cursor):
                with torch._C._DisableTorchDispatch(): cursor.generated.data.fill_(119)
                raise pressure
        self.assertIs(failed.exception.operation_error, pressure)
        self.assertEqual((cursor.generated._version, cursor.generated.data_ptr()), (version, pointer))
        self.assertIs(reader._buffer, buffer)
        self.assertIs(reader._lease, lease)
        self.assertIs(cursor._source_reader, reader)
        with self.assertRaisesRegex(ValueError, "source changed"):
            cursor.require_prepared_source_integrity()

    def test_initial_restore_verification_raw_edit_rolls_back_binding_before_store_cleanup(self):
        store, manifest = self.fixture.saved_source()
        verify, bind = S.RestoreFinalizationSourceScope.verify_decoded_sources, R.FinalizationSourceReader.bind_sources
        edited, refused = [], []

        def edit_after_authentication(scope, reader, cursor):
            verify(scope, reader, cursor)
            if not edited:
                source = scope.context["generated"]
                version, pointer = source._version, source.data_ptr()
                with torch._C._DisableTorchDispatch(): source.data.fill_(121)
                self.assertEqual((source._version, source.data_ptr()), (version, pointer))
                edited.append(True)

        def observed_bind(reader, cursor, records=None):
            original_buffer, original_lease = reader._buffer, reader._lease
            try: return bind(reader, cursor, records)
            except ValueError:
                self.assertIsNone(reader._cursor)
                self.assertIsNone(reader._closure)
                self.assertIsNone(reader._restored_raw)
                self.assertFalse(reader._restored_live)
                self.assertIs(reader._buffer, original_buffer)
                self.assertIs(reader._lease, original_lease)
                self.assertEqual(reader._state, "ready")
                self.assertIs(reader.scope.source_reader, reader)
                refused.append(True)
                raise

        with patch.object(S.RestoreFinalizationSourceScope, "verify_decoded_sources", edit_after_authentication), \
                patch.object(R.FinalizationSourceReader, "bind_sources", observed_bind), \
                self.assertRaisesRegex(ValueError, "changed during authenticated verification"):
            store.restore(self.fixture.brain, manifest["checkpointId"])
        self.assertEqual(edited, [True])
        self.assertEqual(refused, [True])
        self.assertNotIn(S._RESTORE, self.fixture.brain.__dict__)
        self.assertNotIn(C._SLOT, self.fixture.brain.__dict__)
        # ExecutionStateReader marks the actual decoded Tensor bytes allocated;
        # the ledger keeps those until verified RSS, even after source close.
        # No pending source metadata/window promise may survive this failure.
        self.fixture.assert_only_materialized_tensor_charges_remain()

    def test_live_restore_cannot_reset_authenticated_raw_baseline_or_read_foreign_gpu_source(self):
        store, manifest = self.fixture.saved_source()
        _value, payload, _state = self.fixture.restore(store, manifest)
        cursor = payload["cursor"]; reader = cursor.verified_source_reader()
        raw, closure, buffer, lease = reader._restored_raw, reader._closure, reader._buffer, reader._lease
        foreign = torch.tensor([[1, 100, 68, 69]], dtype=torch.long, device="mps")
        with reader.read_scope(cursor), self.assertRaisesRegex(ValueError, "foreign undeclared"):
            reader.digest(foreign)
        version, pointer = cursor.generated._version, cursor.generated.data_ptr()
        cursor.generated.data[0, -1] = 122
        self.assertEqual((cursor.generated._version, cursor.generated.data_ptr()), (version, pointer))
        with patch.object(self.fixture.policy, "reserve_ram", side_effect=AssertionError("late source admission")):
            reader.bind_sources(cursor)
            self.assertEqual((reader._restored_raw, reader._closure), (raw, closure))
            with self.assertRaisesRegex(RuntimeError, "unconsumed"):
                reader.rebind_after_restore(cursor, cursor._verified_restore)
            with self.assertRaisesRegex(ValueError, "source changed"):
                cursor.require_prepared_source_integrity()
        self.assertIs(reader._buffer, buffer)
        self.assertIs(reader._lease, lease)
        self.assertIs(reader.scope, cursor._source_owner)


class LegacyDeviceObservationCases(unittest.TestCase):
    """Metadata routing only: no discrete-MPS/CUDA hardware execution claim."""
    def observation(self, device="cuda:1"):
        return {"devices": [{"id": "cuda:device1", "kind": "gpu", "backend": "cuda",
            "executionDevice": device, "memoryGroupId": "cuda:device1", "unifiedMemory": False,
            "totalBytes": 16 * R.CHUNK_BYTES, "availableBytes": 8 * R.CHUNK_BYTES,
            "allocatedBytes": R.CHUNK_BYTES, "reservedBytes": 2 * R.CHUNK_BYTES}]}

    def test_cuda_metadata_route_is_exact_and_never_borrows_unified_ram_identity(self):
        initialized = torch.cuda.is_initialized()
        observed = self.observation()
        self.assertEqual(R._legacy_device_observation(torch.device("cuda:1"), observed),
            ("cuda:device1", 16 * R.CHUNK_BYTES, 8 * R.CHUNK_BYTES, 2 * R.CHUNK_BYTES, R.CHUNK_BYTES))
        with self.assertRaisesRegex(R.FinalizationReadNotQualified, "unique actual selected"):
            R._legacy_device_observation(torch.device("cuda:0"), observed)
        observed["devices"][0]["memoryGroupId"] = "ram:system"
        with self.assertRaisesRegex(R.FinalizationReadNotQualified, "physical memory pool"):
            R._legacy_device_observation(torch.device("cuda:1"), observed)
        self.assertEqual(torch.cuda.is_initialized(), initialized, "metadata routing must not initialize CUDA")

    def test_unknown_nonfinite_or_insufficient_accelerator_metrics_never_issue_a_witness(self):
        for name, bad in (("totalBytes", None), ("availableBytes", float("inf")),
                ("availableBytes", R.CHUNK_BYTES - 1), ("allocatedBytes", True), ("reservedBytes", None)):
            with self.subTest(name=name, value=bad):
                observed = self.observation(); observed["devices"][0][name] = bad
                with self.assertRaisesRegex(R.FinalizationReadNotQualified, "measured selected-device"):
                    R._legacy_device_observation(torch.device("cuda:1"), observed)
        observed = self.observation(); observed["devices"].append(dict(observed["devices"][0]))
        with self.assertRaisesRegex(R.FinalizationReadNotQualified, "unique actual selected"):
            R._legacy_device_observation(torch.device("cuda:1"), observed)

    def test_discrete_mps_metadata_needs_own_measured_pool_not_apple_silicon_identity(self):
        observed = {"devices": [{"id": "mps:0", "kind": "gpu", "backend": "mps", "executionDevice": "mps",
            "memoryGroupId": "mps:0", "unifiedMemory": False, "totalBytes": None,
            "recommendedLimitBytes": 16 * R.CHUNK_BYTES, "availableBytes": 8 * R.CHUNK_BYTES,
            "allocatedBytes": R.CHUNK_BYTES, "reservedBytes": 2 * R.CHUNK_BYTES}]}
        with patch.object(R.platform, "system", return_value="Darwin"), \
                patch.object(R.platform, "machine", return_value="x86_64"):
            self.assertEqual(R._legacy_device_observation(torch.device("mps"), observed)[0], "mps:0")
            observed["devices"][0]["memoryGroupId"] = "ram:system"
            with self.assertRaisesRegex(R.FinalizationReadNotQualified, "physical unified-device"):
                R._legacy_device_observation(torch.device("mps"), observed)


if __name__ == "__main__": unittest.main()
