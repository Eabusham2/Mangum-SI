"""Actual Standard source labels and private quota custody, no model run."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import jsonl_span_runtime as witness, standard_regional_tensor_read as tensor_read
from omni_core.offload import ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.standard_regional import StandardRegionalRevisiting
from omni_core.standard_regional_history import StandardRegionalSource


batch = tensor_read._column_batch


@contextmanager
def owned():
    with patch.dict(os.environ, {}, clear=True), tempfile.TemporaryDirectory(prefix="standard-column-custody-") as scratch:
        root = Path(scratch)
        journal = SharedResourceLedger(root / "actual.sqlite3")
        policy = ResourcePolicy(root, execution_device="cpu", disk_reserve_bytes=0, shared_ledger=journal,
            shared_resource_owner_id="standard-source-label-component", shared_storage_pool_bytes=32 * 1024**2,
            include_accelerator_memory=False)
        runtime = StandardRegionalRevisiting(2, reserve=policy.reserve_ram, generator=torch.Generator().manual_seed(83))
        try:
            yield runtime, policy
        finally:
            runtime.close()
            with journal._transaction() as connection:
                assert not connection.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0]


@unittest.skipUnless(batch is not None and batch.ENABLED, "pinned native column package not loaded")
class StandardColumnBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not witness.initialize_at_worker_startup():
            raise unittest.SkipTest("pinned startup witness not available")

    @torch.no_grad()
    def test_original_labels_and_source_bytes_on_both_sides_of_read_boundary(self):
        with owned() as (runtime, _):
            for width in (4096, 8198):
                value = torch.arange(width + 3, dtype=torch.long).reshape(1, -1)[:, 3:]
                value[0, -2], value[0, -1] = -(2**63), 2**63-1
                with patch.object(batch, "ENABLED", False):
                    expected = runtime._source_reader.column_digests(value)
                outputs = []
                original = batch.maybe_labels
                def capture(*args):
                    result = original(*args)
                    outputs.append(result is not None)
                    return result
                with patch.object(batch, "maybe_labels", capture):
                    source = StandardRegionalSource(runtime, value, generated_length=width + 5, window_start=5)
                    try:
                        self.assertEqual(tuple(value for _, value in source.records), expected)
                        source.validate()
                        value.data[0, -1] = 0
                        with self.assertRaisesRegex(ValueError, "source changed"):
                            source.validate()
                    finally:
                        source.close()
                self.assertEqual(outputs, [True])

    @torch.no_grad()
    def test_original_hash_stop_installed_by_real_source_admission(self):
        with owned() as (runtime, policy):
            value = torch.arange(4097, dtype=torch.long).reshape(1, -1)
            stop = InterruptedError("original observed column hash Stop")
            prior, original = sys.getprofile(), policy.reserve_ram
            base = tensor_read.StandardRegionalTensorReader.column_digests.__code__
            def profile(frame, event, called):
                if (event == "c_call" and called is hashlib.sha256 and frame.f_code.co_name == "<listcomp>"
                        and frame.f_back.f_code is base):
                    raise stop
            def observe(size, purpose):
                lease = original(size, purpose)
                if purpose == "Standard bounded original regional source identities":
                    sys.setprofile(profile)
                return lease
            try:
                with patch.object(runtime, "reserve", observe), patch.object(batch, "maybe_labels",
                        side_effect=AssertionError("an installed profiler must retain the original hash")):
                    with self.assertRaises(InterruptedError) as result:
                        StandardRegionalSource(runtime, value, generated_length=value.shape[1])
                self.assertIs(result.exception, stop)
            finally:
                sys.setprofile(prior)
            self.assertFalse(runtime._source_reader.reading)

    @torch.no_grad()
    def test_opaque_fragment_original_stop_and_other_layouts_remain_literal(self):
        with owned() as (runtime, _):
            reader = runtime._source_reader
            values = torch.arange(8194, dtype=torch.long).reshape(1, -1)
            with patch.object(batch, "ENABLED", False):
                expected = reader.column_digests(values[:, ::2])
            self.assertEqual(reader.column_digests(values[:, ::2]), expected)
            stop = InterruptedError("original opaque fragment Stop")
            fragment = reader._fragment_bytes
            def replaced(*args):
                if sys._getframe(1).f_code is tensor_read.StandardRegionalTensorReader.column_digests.__code__:
                    raise stop
                return fragment(*args)
            with patch.object(reader, "_fragment_bytes", replaced):
                with self.assertRaises(InterruptedError) as result:
                    StandardRegionalSource(runtime, values, generated_length=values.shape[1])
            self.assertIs(result.exception, stop)
            self.assertFalse(reader.reading)
