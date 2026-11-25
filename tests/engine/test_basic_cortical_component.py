"""Two NEW bounded Basic map checks, NOT a full saved-Brain/Source proof.

Production FILE/DATA window arithmetic and ONE actual tiny matrix-component
native-return viewport only. No Brain/Decoder constructors, MSS/catalog stand-in,
training, source producer, build or install. Existing ABI3 is supplied readonly.
Actual OS/ResourcePolicy/SQLite admissions; fixture-only disk floor1GiB.
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import basic_native_factory as F
from omni_core.basic_cortical_inspection import iter_basic_contact_values
from omni_core.basic_ternary_codec import iter_pack_trits, iter_pack_scales
from omni_core.basic_ternary_layout import BasicOwnerLayout, BasicTernarySpec
from omni_core.native_core_paging import NativeCorePager
from omni_core.shared_resource_ledger import SharedResourceLedger


@unittest.skipUnless(os.environ.get("OMNI_BASIC_CORTICAL_REVIEWED") == "1",
    "requires the exact guarded three-method component/DATA runner")
class BasicCorticalComponentCases(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-cortical-", dir=os.environ["OMNI_BASIC_CORTICAL_SCRATCH_ROOT"]))
        self.stack, self.domains, self.pagers, self.ledger = ExitStack(), [], [], None
        self.addCleanup(self.finish)
        for kind in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB:
            self.fail("actual statfs refused fixture1GiB floor plus tiny8MiB pool; no retry/weakening")

    def finish(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(case is self for case, _ in result.failures + result.errors)
        cleanup = None
        try:
            gc.collect()
            for domain in reversed(self.domains):
                for owner in domain._children: owner.retry_cleanup()
                domain.close()
            for pager in reversed(self.pagers): pager.close()
            self.stack.close()  # Teardown errors must retain the exact root too.
            if self.ledger is not None:
                with self.ledger._transaction() as database:
                    self.assertEqual(database.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        except BaseException as error: cleanup = error
        seen, physical = set(), 0
        for path in self.directory.rglob("*"):
            info = path.lstat()
            if (info.st_dev, info.st_ino) not in seen:
                seen.add((info.st_dev, info.st_ino)); physical += getattr(info, "st_blocks", 0) * 512
        if physical > 8 * O.MIB and cleanup is None: cleanup = AssertionError("component scratch exceeded8MiB")
        retained = failed or cleanup is not None
        print("BASIC_CORTICAL_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory),
            "physicalBytes": physical, "retained": retained, "cleanupAcknowledged": cleanup is None,
            "fullBrainOrSavedReaderProof": False}, sort_keys=True), flush=True)
        if not retained: shutil.rmtree(self.directory)
        if cleanup is not None: raise cleanup

    def test_real_file_window_flat_groups_tail_rank_padding_scale_and_exact_extents(self):
        spec = BasicTernarySpec(3 * 91)
        trits = [index % 3 - 1 for index in range(spec.count)]
        scales = (.25, .5, .75)
        codes = b"".join(iter_pack_trits(trits, spec.count))
        scale_bytes = b"".join(iter_pack_scales(scales, len(scales)))
        code_path, scale_path = self.directory / "codes.u8", self.directory / "scales.f16le"
        code_path.write_bytes(codes); scale_path.write_bytes(scale_bytes)
        originals = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (code_path, scale_path)}
        reads = []
        def decode(code_file, scale_file, layout, first, count):
            with code_file.open("rb") as code, scale_file.open("rb") as scale:
                def selected(stream, maximum, offset, length):
                    self.assertLessEqual(length, maximum)
                    reads.append((stream.name, offset, length)); stream.seek(offset); return stream.read(length)
                return list(iter_basic_contact_values(layout,
                    lambda first, count: selected(code, 27, first, count),
                    lambda first, count: selected(scale, 2, first, count), first, count))
        for first, count in ((126, 8), (254, 19), (spec.count, 0)):
            values = decode(code_path, scale_path, spec, first, count)
            self.assertEqual(values, [(index, trits[index], scales[index // 128]) for index in range(first, first + count)])
        self.assertGreater(spec.code_bytes, 0)
        self.assertEqual(spec.code_bits, 2 * 203 + (3 ** 17 - 1).bit_length())
        self.assertTrue(any(offset == 2 for name, offset, _ in reads if name.endswith("scales.f16le")))
        self.assertTrue(any(offset == 4 for name, offset, _ in reads if name.endswith("scales.f16le")))
        malformed = self.directory / "malformed.u8"
        malformed.write_bytes(bytes((3,)))  # count1 rank3 is reserved, not another valid trit.
        with self.assertRaisesRegex(ValueError, "reserved radix3"):
            decode(malformed, scale_path, BasicTernarySpec(1), 0, 1)
        malformed.write_bytes(codes[:-1] + bytes((codes[-1] | 128,)))
        with self.assertRaisesRegex(ValueError, "padding"): decode(malformed, scale_path, spec, 254, 19)
        bad_scale = self.directory / "invalid.f16le"; bad_scale.write_bytes(struct.pack("<eee", .25, 0., .75))
        with self.assertRaisesRegex(ValueError, "positive finite"): decode(code_path, bad_scale, spec, 128, 1)
        malformed.write_bytes(codes[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"): decode(malformed, scale_path, spec, 254, 19)
        self.assertEqual(originals, {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (code_path, scale_path)})

    def test_one_genuine_component_native_return_records_only_requested_viewport_and_retires_exact_metadata_lease(self):
        native = Path(os.environ["OMNI_BASIC_CORTICAL_ABI3"])
        self.assertTrue((native / "basic-manifest.json").is_file())
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-cortical-component", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(policy.reading_provider)
        status = policy.status(estimated_ram_bytes=4 * O.MIB, fresh_memory_sample=True)
        self.assertFalse(status["memoryPressure"], "actual OS policy refused tiny component; no synthetic readings")
        pager = NativeCorePager(self.directory / "pager", resource_policy=policy, cpu_hot_bytes=O.MIB, chunk_bytes=65536)
        self.pagers.append(pager)
        declaration = F.BasicMatrixDeclaration("inspection.matrix", BasicOwnerLayout(3, 7, True), .25)
        domain = F.BasicNativeDomain.component(policy, pager, (declaration,), seed=901, kernel_directory=native)
        self.domains.append(domain)
        owner = domain.owners[0][1]
        before = owner._digests()
        descriptor = pager.observation(owner.owner_id, enabled=True, start=1, count=2, capture_id="new-real-viewport")
        self.assertTrue(descriptor["available"]); self.assertFalse(descriptor["observed"])
        self.assertEqual((descriptor["outputAxis"], descriptor["outputSize"]), ("output-row", 3))
        inputs = torch.arange(14, dtype=torch.float32).reshape(2, 7) / 16
        with torch.no_grad(): output = owner(inputs)
        observed = pager.observation(owner.owner_id, enabled=True, start=1, count=2, capture_id="new-real-viewport")
        self.assertTrue(observed["observed"])
        sample = observed["observation"]
        self.assertEqual((sample["axis"], sample["start"], sample["end"]), ("output-row", 1, 3))
        self.assertEqual(sample["values"], output[-1, 1:3].tolist())
        self.assertIs(sample["fullPopulationObserved"], False); self.assertIsNone(sample["firingClassification"])
        self.assertEqual(owner._digests(), before)
        self.assertEqual(pager._owners[owner].pins, 0)
        actor = pager.__dict__["_basic_observation_custody"]
        raw = actor.lease._lease
        self.assertIs(raw.ledger, self.ledger); self.assertEqual(raw.kind, "ram"); self.assertTrue(raw.allocated)
        with self.ledger._transaction() as database:
            self.assertEqual(database.execute("SELECT bytes,state FROM leases WHERE token=?", (raw.token,)).fetchone(), (32768, "allocated"))
        disabled = pager.observation(owner.owner_id, enabled=False, start=1, count=2, capture_id="new-real-viewport")
        self.assertFalse(disabled["enabled"]); self.assertNotIn("_basic_observation_custody", pager.__dict__)
        # Allocated RAM does NOT disappear from accounting on release alone.
        # The canonical policy retires this exact row after a fresh genuine
        # OS sample has observed the allocation/allocator lifetime.
        del output, inputs
        gc.collect(); owner.retry_cleanup()
        sampled = policy.status(fresh_memory_sample=True)
        self.assertTrue(sampled["ramAdmissionVerified"])
        with self.ledger._transaction() as database:
            self.assertIsNone(database.execute("SELECT token FROM leases WHERE token=?", (raw.token,)).fetchone())
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()
