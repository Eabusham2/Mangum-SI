"""Small tensor math and extracted custody control; no model/checkpoint run.

The saved-state fixture is an in-memory byte map, not a native checkpoint.
No neural module, optimizer, training loop or saved brain is instantiated.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import io
import json
import math
import re
import struct
import unittest
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

import torch


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"
spec = importlib.util.spec_from_file_location("pure_image_contrastive", CORE / "image_contrastive.py")
image = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image)
CURRENT = "a" * 64


def extract(file, name, namespace):
    node = copy.deepcopy(next(value for value in ast.walk(ast.parse((CORE / file).read_text()))
        if isinstance(value, ast.FunctionDef) and value.name == name))
    node.decorator_list = []
    node.body = [value for value in node.body if not isinstance(value, ast.ImportFrom)]
    tree = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "inert-image-custody", "exec"), namespace)
    return namespace[name]


def item(letter, identifier=None, **changes):
    return {"id": identifier or letter, "source": "media-image", "assemblyId": letter * 24,
        "imageSourceIdentityVersion": 1, "imageSourceSha256": letter * 64, **changes}


class MemoryPath:
    files = {}
    clocks = {}

    def __init__(self, path): self.path = PurePosixPath(str(path))
    def __str__(self): return str(self.path)
    def __truediv__(self, suffix): return MemoryPath(self.path / suffix)
    def is_file(self): return str(self) in self.files
    def resolve(self, strict=False):
        if strict and not self.is_file(): raise FileNotFoundError(str(self))
        return self
    def read_bytes(self): return self.files[str(self)]
    def open(self, mode):
        if mode != "rb": raise AssertionError("inert fixture forbids file writes")
        return io.BytesIO(self.read_bytes())
    def stat(self):
        value = self.read_bytes()
        clock = self.clocks.get(str(self), 1)
        return SimpleNamespace(st_dev=1, st_ino=hash(str(self)), st_size=len(value), st_mtime_ns=clock, st_ctime_ns=clock)


class Policy:
    def __init__(self): self.events, self.active, self.refuse = [], [], ""
    @contextmanager
    def reserve_ram(self, size, label):
        self.events.append(("ram", size, label))
        if self.refuse and self.refuse in label: raise RuntimeError("inert RAM refusal")
        self.active.append(label)
        try: yield
        finally: self.active.remove(label)
    def require_device(self, device, size, label):
        self.events.append(("device", size, label))


class InMemoryActivity:
    """Actual provenance/row control consumes these inert byte receipts."""
    def __init__(self, items=None):
        MemoryPath.files, MemoryPath.clocks = {}, {}
        image._BLOB_PROOFS.clear()
        self.items = items or [item("b"), item("c"), item("d")]
        self.rows = [[float(index + 1), float(index + 2), 0.] for index in range(len(self.items))]
        payload = struct.pack("<Q", 2) + b"{}" + b"".join(struct.pack("<3f", *row) for row in self.rows)
        checksum = hashlib.sha256(payload).hexdigest()
        self.blob = MemoryPath("/engine/state/blobs/" + checksum + ".safetensors")
        MemoryPath.files[str(self.blob)] = payload
        body = {"format": "omni-mutable-state", "formatVersion": 1, "brainId": "ancestor-or-self",
            "roles": {"plasticity": {"sha256": checksum, "path": "blobs/" + checksum + ".safetensors", "bytes": len(payload)}}}
        self.generation = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        manifest = json.dumps({**body, "contentSha256": self.generation}).encode()
        self.manifest = MemoryPath("/engine/state/generations/" + self.generation + "/manifest.json")
        MemoryPath.files[str(self.manifest)] = manifest
        self.metadata = {"brain_id": "owner", "memory_lifecycle": {"afterimageItems": self.items},
            "mutable_state": {"format": "omni-mutable-state", "formatVersion": 1, "activeGeneration": self.generation,
                "contentSha256": self.generation, "generationManifest": "generations/" + self.generation + "/manifest.json",
                "generationManifestSha256": hashlib.sha256(manifest).hexdigest()}}
        self.write_metadata()
        self.policy, self.calls, self.boundaries = Policy(), [], []
        self.pager = SimpleNamespace(device_tile_budget_bytes=1_000_000, admit_compute=self.admit)
        self.brain = SimpleNamespace(engine_path=MemoryPath("/engine"), brain_id="owner", resource_policy=self.policy,
            mutable_state_manifest=copy.deepcopy(self.metadata["mutable_state"]),
            memory_lifecycle=SimpleNamespace(afterimage_items=copy.deepcopy(self.items)), working_attention_pager=self.pager,
            config=SimpleNamespace(idea_dim=3, modality_channels=1), _check_neural_learning_boundary=self.boundary)
        self.target = torch.zeros((1, 3, 2, 2))
        self.reader_shape = (len(self.items), 3)
        namespace = dict(vars(image), BoundedTensorFile=self.reader)
        self.prepare = extract("image_contrastive.py", "prepare_image_cohort", namespace)
    def write_metadata(self): MemoryPath.files["/engine/brain.json"] = json.dumps(self.metadata).encode()
    def admit(self, size, label, **_): self.calls.append(("admit", size, label))
    def boundary(self, label): self.boundaries.append(label)
    def reader(self, path):
        self.calls.append(("reader", str(path)))
        return SimpleNamespace(specs={"memory_lifecycle.afterimage_vectors": SimpleNamespace(dtype=torch.float32, shape=self.reader_shape, offset=10)})
    def run(self, inspect=lambda cohort: cohort.receipt()):
        @image.image_contrastive_lifetime
        def owned(): return inspect(self.prepare(self.brain, self.target, CURRENT))
        with patch.object(image, "Path", MemoryPath): return owned()


class ContrastiveArithmetic(unittest.TestCase):
    def test_batch_one_has_real_negative_gradient_without_negative_mutation(self):
        first = torch.tensor([[1., .2, .1]], requires_grad=True)
        second = torch.tensor([[.9, .3, .1]], requires_grad=True)
        negatives = torch.tensor([[.8, .5, .1], [-.5, .5, .2]], requires_grad=True)
        loss = image.image_contrastive_loss(first, second, negatives)
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        self.assertGreater(first.grad.norm().item(), 0.)
        self.assertGreater(second.grad.norm().item(), 0.)
        self.assertIsNone(negatives.grad)
    def test_negative_similarity_changes_the_objective(self):
        positive = torch.tensor([[1., 0.]])
        near = image.image_contrastive_loss(positive, positive, torch.tensor([[.9, .1]]))
        far = image.image_contrastive_loss(positive, positive, torch.tensor([[-1., 0.]]))
        self.assertGreater(near.item(), far.item())
    def test_zero_negatives_are_not_reported_as_a_successful_constant_loss(self):
        self.assertIsNone(image.image_contrastive_loss(torch.ones((1, 3)), torch.ones((1, 3)), torch.empty((0, 3))))
    def test_bad_shapes_values_and_temperatures_fail(self):
        good = torch.ones((1, 3))
        for temp in (0., -1., float("inf"), float("nan")):
            with self.subTest(temp=temp), self.assertRaises(ValueError): image.image_contrastive_loss(good, good, good, temperature=temp)
        for bad in (torch.ones(3), torch.empty((0, 3)), torch.full((1, 3), float("nan"))):
            with self.assertRaises(ValueError): image.image_contrastive_loss(bad, bad, good)
    def test_second_view_preserves_shape_orientation_and_input(self):
        target = torch.tensor([[[[-1., -.2], [.3, 1.]]]])
        before = target.clone()
        viewed = image.mild_image_view(target, torch.ones_like(target))
        self.assertTrue(torch.equal(target, before))
        self.assertTrue(torch.allclose(viewed, torch.tensor([[[[-.98, -.18], [.32, 1.]]]])))
        with self.assertRaises(ValueError): image.mild_image_view(target, torch.full_like(target, float("nan")))


class ContrastiveCustody(unittest.TestCase):
    def test_exact_sources_assemblies_and_duplicate_episodes_are_excluded(self):
        entries = [item("b", "old"), item("a"), item("c", assemblyId="excluded"),
            item("d", imageSourceIdentityVersion=True), item("e", source="self-imagination"),
            item("f", imageSourceSha256=""), item("b", "new"), item("9")]
        selected, eligible = image.select_image_afterimages(entries, CURRENT, {"excluded"}, 10)
        self.assertEqual([row["id"] for row in selected], ["9", "new"])
        self.assertEqual(eligible, 2)
        self.assertEqual(image.select_image_afterimages(entries, CURRENT, {"excluded"}, 1)[0][0]["id"], "9")
    def test_no_negative_case_does_not_read_a_generation_or_allocate_a_bank(self):
        fixture = InMemoryActivity([item("a")])
        receipt = fixture.run()
        self.assertEqual(receipt["zeroNegativeRecords"], 1)
        self.assertEqual(receipt["selectedImages"], 0)
        self.assertEqual(fixture.calls, [])
        self.assertEqual(fixture.policy.active, [])
    def test_only_live_and_committed_provenance_qualified_rows_are_frozen(self):
        fixture = InMemoryActivity()
        fixture.brain.memory_lifecycle.afterimage_items = [item("b"), item("d"), item("e")]
        captured = {}
        def inspect(cohort):
            captured["rows"] = cohort.negatives.clone()
            captured["cohort"] = cohort
            self.assertIn("frozen contrastive image activity and extra view", fixture.policy.active)
            cohort.applied_steps = 2
            return image.safe_contrastive_receipt(cohort.receipt())
        receipt = fixture.run(inspect)
        self.assertTrue(torch.equal(captured["rows"], torch.tensor([fixture.rows[2], fixture.rows[0]])))
        self.assertIsNone(captured["cohort"].negatives)
        self.assertEqual(receipt["selectedImages"], 2)
        self.assertEqual(receipt["negativePairs"], 8)
        self.assertFalse(receipt["learnedQualityVerified"])
        self.assertEqual(fixture.policy.active, [])
    def test_capacity_restricts_cohort_not_a_permanent_image_count_limit(self):
        fixture = InMemoryActivity()
        fixture.pager.device_tile_budget_bytes = 128 + 65536 + 560
        receipt = fixture.run()
        self.assertEqual(receipt["selectedImages"], 1)
        self.assertEqual(receipt["eligibleImages"], 3)
    def test_uncommitted_or_rebound_live_identity_is_not_used(self):
        fixture = InMemoryActivity()
        fixture.brain.memory_lifecycle.afterimage_items = [item("b", imageSourceSha256="e" * 64), item("f")]
        receipt = fixture.run()
        self.assertEqual(receipt["selectedImages"], 0)
        self.assertEqual(fixture.calls, [])
    def test_wrong_owner_generation_checksum_row_shape_and_blob_damage_fail(self):
        for failure in ("owner", "manifest", "shape", "blob"):
            with self.subTest(failure=failure):
                fixture = InMemoryActivity()
                if failure == "owner": fixture.metadata["brain_id"] = "other"
                if failure == "manifest": fixture.metadata["mutable_state"]["generationManifestSha256"] = "0" * 64
                if failure == "shape": fixture.reader_shape = (2, 3)
                if failure == "blob": MemoryPath.files[str(fixture.blob)] = MemoryPath.files[str(fixture.blob)][:-1] + b"!"
                fixture.write_metadata()
                fixture.brain.mutable_state_manifest = copy.deepcopy(fixture.metadata["mutable_state"])
                with self.assertRaises(ValueError): fixture.run()
                self.assertEqual(fixture.policy.active, [])
    def test_stale_live_commit_pointer_is_rejected(self):
        fixture = InMemoryActivity()
        fixture.brain.mutable_state_manifest["activeGeneration"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "pointer no longer matches"): fixture.run()
        self.assertEqual(fixture.policy.active, [])
    def test_content_proof_cache_cannot_hide_a_changed_blob(self):
        fixture = InMemoryActivity()
        fixture.run()
        MemoryPath.files[str(fixture.blob)] = MemoryPath.files[str(fixture.blob)][:-1] + b"!"
        MemoryPath.clocks[str(fixture.blob)] = 2
        with self.assertRaisesRegex(ValueError, "checksum mismatch"): fixture.run()
        self.assertEqual(fixture.policy.active, [])
    def test_cohort_reservation_refusal_cannot_expose_an_unadmitted_tensor(self):
        fixture = InMemoryActivity()
        fixture.policy.refuse = "frozen contrastive"
        with patch.object(torch, "empty", side_effect=AssertionError("unadmitted allocation")):
            with self.assertRaisesRegex(RuntimeError, "RAM refusal"): fixture.run()
        self.assertEqual(fixture.policy.active, [])
    def test_baseexception_closes_cohort_and_resets_context(self):
        fixture = InMemoryActivity()
        captured = []
        class Stopped(BaseException): pass
        def inspect(cohort):
            captured.append(cohort)
            raise Stopped()
        with self.assertRaises(Stopped): fixture.run(inspect)
        self.assertIsNone(captured[0].negatives)
        self.assertEqual(fixture.policy.active, [])
        self.assertIsNone(image._LIFETIME.get())
    def test_nested_lifetimes_do_not_close_outer_cohort_early(self):
        @image.image_contrastive_lifetime
        def inner():
            cohort = image.ImageCohort()
            cohort.negatives = torch.ones((1, 1))
            return cohort
        @image.image_contrastive_lifetime
        def outer():
            cohort = image.ImageCohort(); cohort.negatives = torch.ones((1, 1))
            nested = inner()
            self.assertIsNone(nested.negatives)
            self.assertIsNotNone(cohort.negatives)
            return cohort
        self.assertIsNone(outer().negatives)
    def test_tagging_changes_only_matching_existing_activity_metadata(self):
        lifecycle = SimpleNamespace(afterimage_items=[item("b"), item("c")])
        before = copy.deepcopy(lifecycle.afterimage_items[1])
        sensory = {"assemblyId": "b" * 24, "memorySettling": {"afterimageId": "b"}}
        self.assertTrue(image.tag_image_afterimage(lifecycle, sensory, CURRENT))
        self.assertEqual(lifecycle.afterimage_items[0]["imageSourceSha256"], CURRENT)
        self.assertEqual(lifecycle.afterimage_items[1], before)
        self.assertFalse(image.tag_image_afterimage(lifecycle, {"memorySettling": {}}, CURRENT))
        with self.assertRaises(ValueError): image.tag_image_afterimage(lifecycle, {**sensory, "assemblyId": "wrong"}, CURRENT)
    def test_actual_source_checksum_and_mutation_are_verified(self):
        policy = Policy()
        MemoryPath.files = {"/actual-image": b"inert-image-bytes"}
        MemoryPath.clocks = {}
        checksum = hashlib.sha256(MemoryPath.files["/actual-image"]).hexdigest()
        with patch.object(image, "Path", MemoryPath):
            source = image.verified_image_source("/actual-image", checksum, policy, lambda: None)
            image.require_image_source(source)
            with self.assertRaises(ValueError): image.verified_image_source("/actual-image", "b" * 64, policy, lambda: None)
            MemoryPath.clocks["/actual-image"] = 2
            with self.assertRaises(ValueError): image.require_image_source(source)
        self.assertEqual(policy.active, [])


class ContrastiveReceiptsAndIntegration(unittest.TestCase):
    def receipt(self, selected=2, applied=3, skipped=0):
        return {"method": image.METHOD, "appliedSteps": applied, "skippedSteps": skipped,
            "negativePairs": 2 * selected * applied, "zeroNegativeRecords": int(selected == 0),
            "selectedImages": selected, "eligibleImages": selected, "cohortSha256": "f" * 64 if selected else "",
            "reason": "contrastive-episode-ready" if selected else "no-distinct-committed-image-afterimages"}
    def test_receipts_reject_false_success_and_keep_actual_aggregate_counts(self):
        success = self.receipt()
        zero = self.receipt(0, 0, 3)
        total = image.accumulate_contrastive_receipt(image.accumulate_contrastive_receipt(None, success), zero)
        self.assertEqual((total["appliedSteps"], total["skippedSteps"], total["negativePairs"], total["zeroNegativeRecords"]), (3, 3, 12, 1))
        self.assertNotIn("cohortSha256", total)
        for change in ({"appliedSteps": True}, {"negativePairs": 0}, {"cohortSha256": ""}, {"skippedSteps": 1}, {"zeroNegativeRecords": 1}):
            with self.assertRaises(ValueError): image.safe_contrastive_receipt({**success, **change})
    def test_existing_receipt_and_checkpoint_control_preserves_optional_counts(self):
        namespace = {"Mapping": Mapping, "hashlib": hashlib, "json": json, "re": re,
            "safe_contrastive_receipt": image.safe_contrastive_receipt,
            "accumulate_contrastive_receipt": image.accumulate_contrastive_receipt,
            "MEDIA_COUNTER_MAX": (1 << 63) - 1, "MEDIA_DIAGNOSTIC_SAMPLES": 8,
            "MEDIA_ACCUMULATOR_FORMAT": "inert-existing-format", "MEDIA_ACCUMULATOR_VERSION": 1,
            "_finite_number": lambda value, fallback: float(value) if isinstance(value, (float, int)) and math.isfinite(value) else fallback}
        owner = type("InertCoverageOwner", (), {})
        for name in ("_media_counter", "_media_hash", "_empty_media_accumulator"):
            setattr(owner, name, staticmethod(extract("brain.py", name, namespace)))
        for name in ("_safe_media_coverage", "_safe_media_sample", "_accumulate_media_report", "_checkpoint_media_accumulator"):
            setattr(owner, name, classmethod(extract("brain.py", name, namespace)))
        legacy = owner._safe_media_coverage("image", {"windows": 1, "complete": True})
        self.assertNotIn("visionContrastive", legacy)
        with self.assertRaises(ValueError): owner._safe_media_coverage("audio", {"visionContrastive": self.receipt()})
        accumulator = owner._empty_media_accumulator()
        report = {"kind": "image", "trained": True, "steps": 3, "name": "inert", "contentSha256": CURRENT,
            "coverage": {"windows": 1, "complete": True, "visionContrastive": self.receipt()}}
        owner._accumulate_media_report(accumulator, report)
        restored = owner._checkpoint_media_accumulator(accumulator)
        self.assertEqual(restored["byModality"]["image"]["visionContrastive"]["negativePairs"], 12)
        self.assertEqual(restored["recordSamples"][0]["coverage"]["visionContrastive"]["selectedImages"], 2)
        self.assertEqual(owner._checkpoint_media_accumulator(restored), restored)
    def test_real_image_caller_keeps_positive_path_rng_custody_and_commit_order(self):
        source = (CORE / "brain.py").read_text()
        tree = ast.parse(source)
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_train_media")
        text = ast.get_source_segment(source, method)
        self.assertIn("image_contrastive_lifetime", [ast.unparse(value) for value in method.decorator_list])
        self.assertLess(text.index("prepare_image_cohort("), text.index("optimizer.zero_grad("))
        self.assertIn("embedding = self.modalities.vision(target)", text)
        self.assertIn("positive = self.modalities.vision(mild_image_view(target, learning_randn_like(target)))", text)
        self.assertIn("components.append(0.2 * contrastive)", text)
        self.assertLess(text.index("optimizer.step()"), text.index("image_cohort.applied_steps += 1"))
        self.assertEqual(text.count("tag_image_afterimage("), 2)
        self.assertIn('media_coverage["visionContrastive"] = image_cohort.receipt()', text)
        lifecycle = (CORE / "memory_lifecycle.py").read_text()
        self.assertIn('afterimages = [dict(item) for item in self.afterimage_items]', lifecycle)
        self.assertNotIn("nn.Parameter", (CORE / "image_contrastive.py").read_text())
        self.assertIn('"image_contrastive.py"', (CORE / "execution_compatibility.py").read_text())


if __name__ == "__main__": unittest.main()
