"""Native owner components only: no whole brain, provider or training run."""
from contextlib import ExitStack, nullcontext
import hashlib
import ast
import copy
import threading
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from omni_core import weight_space as W
from omni_core.model import PackedAdaptiveBitLinear, OmniDecoder
from omni_core.brain import AdaptiveBrain
from omni_core.ultra_connections import UltraConnectionMatrix, UltraConnectionUpdate
from omni_core.ultra_torch import UltraTorchMatrixOwner
from omni_core.ultra_temporal import ResourceHooks


class Scope:
    """Explicit synthetic host metadata around real tiny owners, not a brain."""
    brain_id = "weight-components"
    def __init__(self, owner):
        self.owner = owner
        self.resource_policy = SimpleNamespace(reserve_ram=lambda *_args: nullcontext())
    def _ternary_export_roots(self): return {"decoder": self.owner}
    def parameter_checksum(self):
        if isinstance(self.owner, UltraTorchMatrixOwner):
            payload = self.owner.matrix.identity()
            if self.owner.bias_matrix is not None: payload += self.owner.bias_matrix.identity()
            return hashlib.sha256(payload.encode()).hexdigest()
        if hasattr(self.owner, "_canonical_state"):
            return hashlib.sha256(repr(self.owner._canonical_digest).encode()).hexdigest()
        digest = hashlib.sha256()
        for name, value in self.owner.named_buffers():
            digest.update(name.encode()); digest.update(value.detach().numpy().tobytes())
        return digest.hexdigest()


class WeightSpaceTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        for cls in (AdaptiveBrain, OmniDecoder):
            self.stack.enter_context(patch.object(cls, "__init__", side_effect=AssertionError("whole brain forbidden")))
        torch.set_num_threads(1)

    def standard(self):
        owner = PackedAdaptiveBitLinear(5, 2, bias=True, scale=0.25).eval()
        owner.fill_ternary_(0)
        return Scope(owner)

    def ultra(self):
        matrix = UltraConnectionMatrix.from_values(2, 5, [0] * 10)
        owner = UltraTorchMatrixOwner("component", matrix,
            bias=UltraConnectionMatrix.from_values(1, 2, [0, 0]), scale=0.5)
        self.stack.callback(owner.close)
        return Scope(owner)

    def basic(self):
        from omni_core.basic_packed_owner import BasicPackedOwner
        from omni_core.basic_ternary_layout import BasicOwnerLayout
        from omni_core.basic_ternary_codec import iter_pack_trits, iter_pack_scales
        from omni_core.native_core_paging import NativeCorePager
        from omni_core.offload import ResourcePolicy, MIB
        from omni_core.shared_resource_ledger import SharedResourceLedger
        directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-weight-basic-component-")))
        ledger = SharedResourceLedger(directory / "quota.sqlite3")
        policy = ResourcePolicy(directory, ram_reserve_bytes=MIB, disk_reserve_bytes=0,
            shared_resource_owner_id="weight-components", shared_storage_pool_bytes=8 * MIB,
            shared_ledger=ledger, execution_device="cpu")
        pager = NativeCorePager(directory / "pages", resource_policy=policy, cpu_hot_bytes=MIB, chunk_bytes=65536)
        self.stack.callback(pager.close)
        layout = BasicOwnerLayout(3, 73, True)
        with pager.construction(from_checkpoint=False):
            owner = BasicPackedOwner(layout, policy=policy, owner_id="component", kernel_directory=directory,
                codes=b"".join(iter_pack_trits([0] * 219, 219)),
                scales=b"".join(iter_pack_scales([0.25, 0.5], 2)),
                bias_codes=b"".join(iter_pack_trits([0] * 3, 3)),
                bias_scales=b"".join(iter_pack_scales([0.125], 1)))
        pager.bind_names((("component", owner),))
        self.stack.callback(owner.close)
        return Scope(owner)

    def edit(self, scope, values, offset=0, component="weight"):
        return {"format": W.FORMAT, "version": 1, "brainId": scope.brain_id,
            "baseParameterChecksum": scope.parameter_checksum(),
            "edits": [{"target": "decoder", "component": component, "offset": offset, "values": values}]}

    def test_inspection_is_paged_and_checksum_pinned(self):
        scope = self.standard()
        inventory = W.inspect_weights(scope, count=1)
        self.assertEqual(inventory["format"], "omni-weight-inspection")
        self.assertEqual(inventory["targets"][0]["family"], "standard-16")
        self.assertEqual(inventory["targets"][0]["components"][0]["shape"], [2, 5])
        page = W.inspect_weights(scope, target="decoder", offset=3, count=4,
            base_parameter_checksum=scope.parameter_checksum())
        self.assertEqual(page["nextOffset"], 7)
        self.assertEqual(len(page["values"]), 4)
        self.assertEqual(page["values"][0], {"sign": 0, "strength": 1, "resistance": 0, "scale": 0.25})
        with self.assertRaisesRegex(ValueError, "stale"):
            W.inspect_weights(scope, base_parameter_checksum="f" * 64)

    def test_standard_cross_row_patch_preserves_neighbors_padding_bias_and_scale(self):
        scope = self.standard(); owner = scope.owner
        before = owner._packed_forward_weight.clone(); bias = owner._packed_forward_bias.clone()
        receipt = W.apply_weight_patch(scope, self.edit(scope, [
            {"sign": 1, "strength": 16, "resistance": 15}, {"sign": -1}], offset=4))
        values = W.inspect_weights(scope, target="decoder", count=10)["values"]
        self.assertEqual(values[4], {"sign": 1, "strength": 16, "resistance": 15, "scale": 0.25})
        self.assertEqual(values[5]["sign"], -1)
        self.assertTrue(all(values[i]["sign"] == 0 for i in (0, 1, 2, 3, 6, 7, 8, 9)))
        self.assertEqual(int(owner._packed_forward_weight[0, 1]) & 0xFC, int(before[0, 1]) & 0xFC)
        self.assertTrue(torch.equal(owner._packed_forward_bias, bias))
        self.assertEqual(receipt["changedContacts"], 2)
        self.assertFalse(receipt["trainingPerformed"])

    def test_all_owner_values_are_validated_before_first_write(self):
        scope = self.standard(); original = scope.parameter_checksum()
        request = self.edit(scope, [{"sign": 1}])
        request["edits"].append({"target": "decoder", "component": "bias", "offset": 0,
            "values": [{"sign": 1, "strength": 26}]})
        with self.assertRaisesRegex(ValueError, "Standard"):
            W.apply_weight_patch(scope, request)
        self.assertEqual(original, scope.parameter_checksum())

    def test_stale_duplicate_and_unknown_targets_are_rejected(self):
        scope = self.standard()
        request = self.edit(scope, [{"sign": 1}]); request["edits"] *= 2
        with self.assertRaisesRegex(ValueError, "overlapping"): W.apply_weight_patch(scope, request)
        request = self.edit(scope, [{"sign": 1}]); request["edits"][0]["target"] = "../../secrets"
        with self.assertRaisesRegex(ValueError, "non-advertised"): W.apply_weight_patch(scope, request)
        request = self.edit(scope, [{"sign": 1}]); request["baseParameterChecksum"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "stale"): W.apply_weight_patch(scope, request)

    def test_basic_actual_radix3_groups_preserve_shared_scales(self):
        scope = self.basic(); owner = scope.owner
        before_scales = owner._basic_scales_le.clone()
        receipt = W.apply_weight_patch(scope, self.edit(scope, [{"sign": 1}, {"sign": -1}, {"sign": 1}], offset=127))
        page = W.inspect_weights(scope, target="decoder", offset=126, count=5)
        self.assertEqual([x["sign"] for x in page["values"]], [0, 1, -1, 1, 0])
        self.assertEqual([x["scale"] for x in page["values"]], [0.25, 0.25, 0.5, 0.5, 0.5])
        self.assertTrue(torch.equal(owner._basic_scales_le, before_scales))
        self.assertEqual(receipt["changedContacts"], 3)
        with self.assertRaisesRegex(ValueError, "plain ternary"):
            W.apply_weight_patch(scope, self.edit(scope, [{"sign": 1, "strength": 1}]))

    def test_ultra_native26_replacement_retains_parallel_contacts_and_activity(self):
        scope = self.ultra(); owner = scope.owner
        credits = owner._eligibility.tobytes()
        receipt = W.apply_weight_patch(scope, self.edit(scope, [{"sign": -1, "strength": 26, "resistance": 15}], offset=6))
        page = W.inspect_weights(scope, target="decoder", offset=6, count=1)
        self.assertEqual(page["values"][0], {"sign": -1, "strength": 26, "resistance": 15, "scale": 0.5})
        self.assertEqual(owner._eligibility.tobytes(), credits)
        self.assertEqual(owner.revision, 1)
        self.assertEqual(receipt["changedContacts"], 1)

    def test_ultra_native_owner_resource_failure_is_before_publication(self):
        active = set(); serial = [0]; refuse = [False]
        def reserve(size, label):
            if refuse[0] and "weight replacement" in label: raise RuntimeError("controlled RCC pause")
            serial[0] += 1; active.add(serial[0]); return serial[0]
        def release(token): active.remove(token)
        owner = UltraTorchMatrixOwner("bounded", UltraConnectionMatrix.from_values(1, 1, [0]),
            resources=ResourceHooks(reserve, release))
        original = owner.matrix; refuse[0] = True
        with self.assertRaisesRegex(RuntimeError, "RCC pause"):
            owner.apply_weight_space_updates((UltraConnectionUpdate(0, 0, sign=1),))
        self.assertIs(owner.matrix, original); self.assertEqual(owner.revision, 0)
        refuse[0] = False; owner.close(); self.assertFalse(active)

    def test_receipt_is_not_training_or_proof_of_improvement(self):
        scope = self.standard(); request = self.edit(scope, [{"sign": 1}])
        receipt = W.apply_weight_patch(scope, request)
        baseline = {"brainId": scope.brain_id, "parentParameterChecksum": request["baseParameterChecksum"],
            "weightPatch": request, "weightPatchSha256": W.patch_sha256(request)}
        self.assertTrue(W.valid_patch_receipt({"weightPatchReceipt": receipt}, baseline, scope.parameter_checksum()))
        receipt["candidateParameterChecksum"] = "0" * 64
        self.assertFalse(W.valid_patch_receipt({"weightPatchReceipt": receipt}, baseline, scope.parameter_checksum()))

    def test_bias_components_are_real_and_do_not_change_weight_components(self):
        for make in (self.standard, self.basic, self.ultra):
            with self.subTest(family=make.__name__):
                scope = make()
                before = W.inspect_weights(scope, target="decoder", count=5)["values"]
                receipt = W.apply_weight_patch(scope, self.edit(scope, [{"sign": -1}], component="bias"))
                self.assertEqual(W.inspect_weights(scope, target="decoder", count=5)["values"], before)
                self.assertEqual(W.inspect_weights(scope, target="decoder", component="bias", count=1)["values"][0]["sign"], -1)
                self.assertEqual(receipt["changedContacts"], 1)

    def test_cancelled_before_patch_keeps_owner_unchanged(self):
        scope = self.standard(); before = scope.parameter_checksum()
        with self.assertRaises(InterruptedError):
            W.apply_weight_patch(scope, self.edit(scope, [{"sign": 1}]), cancelled=lambda: True)
        self.assertEqual(scope.parameter_checksum(), before)

    def test_patch_larger_than_transport_page_is_one_receipt_without_contact_quota(self):
        owner = PackedAdaptiveBitLinear(W.PAGE + 4, 1, scale=1).eval()
        owner.fill_ternary_(0)
        scope = Scope(owner)
        request = self.edit(scope, [{"sign": 1}] * (W.PAGE + 4))
        with patch.object(W, "_write_standard", wraps=W._write_standard) as writer:
            receipt = W.apply_weight_patch(scope, request)
        self.assertEqual(writer.call_count, 2)
        self.assertEqual(receipt["requestedContacts"], W.PAGE + 4)
        self.assertEqual(receipt["changedContacts"], W.PAGE + 4)
        large = self.edit(scope, [{"sign": 1}] * 17000)
        self.assertEqual(len(W.validate_weight_patch(large, scope.brain_id)["edits"][0]["values"]), 17000)

    def test_patch_admission_cannot_substitute_operands(self):
        scope = self.standard(); before = scope.parameter_checksum()
        request = self.edit(scope, [{"sign": 1}])
        def reserve(*_args):
            request["edits"][0]["values"][0]["sign"] = -1
            return nullcontext()
        scope.resource_policy.reserve_ram = reserve
        with self.assertRaisesRegex(ValueError, "operands changed"):
            W.apply_weight_patch(scope, request)
        self.assertEqual(scope.parameter_checksum(), before)

    def test_ultra_paged_authority_uses_cow_and_preserves_old_reader(self):
        from omni_core.ultra_paged_connections import UltraPagePool, UltraPagedConnectionMatrix
        directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-weight-pages-"))).resolve()
        pool = UltraPagePool(directory, "weight-pages", page_bytes=33, cache_bytes=99, batch_pages=8)
        self.stack.callback(pool.close)
        source = UltraPagedConnectionMatrix.from_resident(pool, UltraConnectionMatrix.from_values(2, 5, [0] * 10))
        self.stack.callback(source.close)
        owner = UltraTorchMatrixOwner("component", source, paged_state_pool=pool)
        self.stack.callback(owner.close)
        scope = Scope(owner)
        receipt = W.apply_weight_patch(scope, self.edit(scope, [{"sign": 1, "strength": 26}], offset=4))
        self.assertEqual(source.contact(0, 4).sign, 0)
        self.assertEqual(owner.matrix.contact(0, 4).weight, 26)
        self.assertEqual(receipt["changedContacts"], 1)

    def test_basic_domain_publishes_actual_direct_head_without_rng_or_training(self):
        from omni_core.basic_native_factory import BasicNativeDomain, BasicMatrixDeclaration
        from omni_core.basic_ternary_layout import BasicOwnerLayout
        from omni_core.basic_batch_snapshot import basic_learning_head_record
        from omni_core.basic_parameter_accounting import basic_parameter_checksum
        from omni_core.native_core_paging import NativeCorePager
        from omni_core.offload import ResourcePolicy, MIB
        from omni_core.shared_resource_ledger import SharedResourceLedger
        directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-weight-domain-component-")))
        policy = ResourcePolicy(directory, ram_reserve_bytes=MIB, disk_reserve_bytes=0,
            shared_resource_owner_id="weight-domain", shared_storage_pool_bytes=8 * MIB,
            shared_ledger=SharedResourceLedger(directory / "quota.sqlite3"), execution_device="cpu")
        pager = NativeCorePager(directory / "pages", resource_policy=policy, cpu_hot_bytes=MIB, chunk_bytes=65536)
        self.stack.callback(pager.close)
        domain = BasicNativeDomain.component(policy, pager,
            (BasicMatrixDeclaration("projection", BasicOwnerLayout(1, 4), 0.25),), seed=7, kernel_directory=directory)
        self.stack.callback(domain.close)
        root = domain.root
        scope = Scope(root)
        scope.parameter_checksum = lambda: basic_parameter_checksum((root,))
        before_rng = domain._rng_state().clone()
        request = self.edit(scope, [{"sign": 1}]); request["edits"][0]["target"] = "decoder.projection"
        W.apply_weight_patch(scope, request)
        first = basic_learning_head_record(domain)
        self.assertEqual(first["sequence"], 1)
        request = self.edit(scope, [{"sign": -1}]); request["edits"][0]["target"] = "decoder.projection"
        W.apply_weight_patch(scope, request)
        self.assertEqual(basic_learning_head_record(domain)["sequence"], 2)
        self.assertTrue(torch.equal(domain._rng_state(), before_rng))
        self.assertIsNone(domain._learning_step)

    def test_live_inspection_queue_runs_only_at_owner_tick_and_stops_narrowly(self):
        from live_sensory_queue import LiveSensoryInbox
        from worker_live_sensory import WorkerLiveSensory
        scope = self.standard(); scope.storage_path = Path("/synthetic-weight-component")
        replies = []
        inbox = LiveSensoryInbox(scope.brain_id, "turn", "chat", replies.append, lambda: True)
        service = object.__new__(WorkerLiveSensory)
        service.brains = {scope.brain_id: scope}
        service._live_sensory_lock = threading.RLock()
        service._live_sensory = {(scope.brain_id, "turn"): inbox}
        def request(identifier):
            return {"id": identifier, "params": {"brainId": scope.brain_id, "streamId": "turn",
                "operation": "weight_inspect", "payload": {"brainId": scope.brain_id,
                    "storagePath": str(scope.storage_path), "target": "decoder", "count": 2}}}
        class Lease:
            released = 0
            def release(self): self.released += 1
        one, two = Lease(), Lease()
        inbox.offer(request("one"), one); inbox.offer(request("two"), two)
        self.assertFalse(replies)
        service.cancel_weight_inspection_control({"brainId": scope.brain_id, "streamId": "turn", "requestId": "two"})
        self.assertEqual(replies[0]["id"], "two"); self.assertIn("error", replies[0]); self.assertEqual(two.released, 1)
        service.service_native_weight_inspection(scope.brain_id, "turn")
        self.assertEqual(replies[1]["id"], "one")
        self.assertEqual(replies[1]["result"]["format"], "omni-weight-inspection")
        self.assertEqual(one.released, 1)
        self.assertFalse(inbox.closed)

    def test_idle_worker_inspection_uses_loaded_owner_and_actual_native_page(self):
        path = Path(__file__).resolve().parents[2] / "engine/worker.py"
        node = next(item for item in ast.walk(ast.parse(path.read_text()))
            if isinstance(item, ast.FunctionDef) and item.name == "weight_inspect")
        node.decorator_list = []
        namespace = {}
        module = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
        scope, seen = self.standard(), []
        def get(params, **options): seen.append(options); return scope
        handler = SimpleNamespace(_get=get, _request_cancel_check=lambda _id: lambda: False)
        result = namespace["weight_inspect"](handler, {"target": "decoder", "offset": 9, "count": 10}, "read")
        self.assertEqual(seen, [{"allow_load": False}])
        self.assertEqual(len(result["values"]), 1)
        self.assertIsNone(result["nextOffset"])

    def test_evaluator_benchmark_binds_patch_and_source_has_nontraining_route(self):
        from omni_core.evolution import _benchmark_payload
        baseline = {"parentStateChecksum": "a" * 64, "anchorTensorSha256": "b" * 64,
            "architecture": {}, "weightPatchSha256": "c" * 64}
        self.assertEqual(_benchmark_payload(baseline)["weightPatchSha256"], "c" * 64)
        directory = Path(__file__).resolve().parents[2] / "engine/omni_core"
        for filename in ("evolution.py", "ultra_native_evolution.py"):
            tree = ast.parse((directory / filename).read_text())
            branches = [item for item in ast.walk(tree) if isinstance(item, ast.If)
                and ast.unparse(item.test) == "weight_patch is not None"
                and any(isinstance(call, ast.Call) and ast.unparse(call.func) == "apply_weight_patch"
                    for child in item.body for call in ast.walk(child))]
            self.assertEqual(len(branches), 1)
            calls = [ast.unparse(call.func) for child in branches[0].body for call in ast.walk(child) if isinstance(call, ast.Call)]
            self.assertNotIn("candidate.train", calls)
            self.assertNotIn("_train", calls)
            self.assertIn('"directPatchCompleted"', (directory / filename).read_text())

    def inspected_edit(self, scope, *, offset=0, count=1, sign=1):
        page = W.inspect_weights(scope, target="decoder", offset=offset, count=count)
        request = self.edit(scope, [{"sign": sign}] * count, offset=offset)
        request["baseParameterChecksum"] = page["baseParameterChecksum"]
        request["inspectionReceipts"] = [page["inspectionReceipt"]]
        return request

    def test_signed_page_cas_preserves_unrelated_learning_and_original_inspection_base(self):
        source = self.standard()
        request = self.inspected_edit(source)
        original = request["baseParameterChecksum"]
        W.apply_weight_patch(source, self.edit(source, [{"sign": -1, "strength": 4}], offset=8))
        current = source.parameter_checksum()
        self.assertNotEqual(original, current)
        admission = W.admit_weight_patch(source, request)
        candidate = Scope(copy.deepcopy(source.owner))
        result = W.apply_weight_patch(candidate, request, admission=admission)
        self.assertEqual(result["baseParameterChecksum"], original)
        self.assertEqual(result["admission"]["appliedParentParameterChecksum"], current)
        self.assertTrue(result["admission"]["reconciledUnrelatedLearning"])
        self.assertEqual(W.inspect_weights(candidate, target="decoder", offset=8, count=1)["values"][0]["sign"], -1)
        self.assertEqual(W.inspect_weights(source, target="decoder", count=1)["values"][0]["sign"], 0)
        baseline = {"brainId": source.brain_id, "parentParameterChecksum": current, "weightPatch": request,
            "weightPatchSha256": W.patch_sha256(request), "weightPatchAdmission": W.weight_patch_admission_record(admission)}
        self.assertTrue(W.valid_patch_receipt({"weightPatchReceipt": result}, baseline, candidate.parameter_checksum()))
        baseline["parentParameterChecksum"] = original
        self.assertFalse(W.valid_patch_receipt({"weightPatchReceipt": result}, baseline, candidate.parameter_checksum()))

    def test_target_or_scale_change_rejects_before_candidate_writes(self):
        for change in ("contact", "scale"):
            with self.subTest(change=change):
                source = self.standard(); request = self.inspected_edit(source)
                if change == "contact": W.apply_weight_patch(source, self.edit(source, [{"sign": -1}]))
                else: source.owner._packed_forward_scale.fill_(0.75)
                before = source.parameter_checksum()
                with self.assertRaisesRegex(ValueError, "contacts or shared scale changed"):
                    W.admit_weight_patch(source, request)
                self.assertEqual(source.parameter_checksum(), before)

    def test_inspection_mac_owner_epoch_and_target_geometry_are_not_provider_authority(self):
        source = self.standard(); request = self.inspected_edit(source)
        forged = copy.deepcopy(request); forged["inspectionReceipts"][0]["valuesSha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "modified"):
            W.admit_weight_patch(source, forged)
        replacement_owner = Scope(copy.deepcopy(source.owner))
        with self.assertRaisesRegex(ValueError, "unloaded or replaced"):
            W.admit_weight_patch(replacement_owner, request)
        source.owner = PackedAdaptiveBitLinear(6, 2, bias=True, scale=.25).eval()
        source.owner.fill_ternary_(0)
        with self.assertRaisesRegex(ValueError, "format or shape"):
            W.admit_weight_patch(source, request)

    def test_pages_from_different_global_frontiers_require_one_live_owner_and_complete_coverage(self):
        source = self.standard()
        request = self.inspected_edit(source)
        W.apply_weight_patch(source, self.edit(source, [{"sign": -1}], offset=9))
        second = W.inspect_weights(source, target="decoder", offset=2, count=1)["inspectionReceipt"]
        self.assertNotEqual(second["baseParameterChecksum"], request["baseParameterChecksum"])
        request["inspectionReceipts"].append(second)
        request["edits"].append({"target": "decoder", "component": "weight", "offset": 2, "values": [{"sign": 1}]})
        admission = W.admit_weight_patch(source, request)
        self.assertEqual(len(W.weight_patch_admission_record(admission)["inspectedParameterChecksums"]), 2)
        candidate = Scope(copy.deepcopy(source.owner))
        self.assertEqual(W.apply_weight_patch(candidate, request, admission=admission)["changedContacts"], 2)
        uncovered = copy.deepcopy(request); uncovered["edits"][0]["values"] *= 2
        with self.assertRaisesRegex(ValueError, "do not cover"):
            W.admit_weight_patch(source, uncovered)

    def test_receipt_pages_reject_duplicates_and_admission_cannot_authorize_different_patch(self):
        source = self.standard(); request = self.inspected_edit(source)
        duplicate = copy.deepcopy(request); duplicate["inspectionReceipts"] *= 2
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            W.admit_weight_patch(source, duplicate)
        admission = W.admit_weight_patch(source, request)
        changed = copy.deepcopy(request); changed["edits"][0]["values"][0]["sign"] = -1
        with self.assertRaisesRegex(ValueError, "differs from its admitted"):
            W.apply_weight_patch(Scope(copy.deepcopy(source.owner)), changed, admission=admission)
        with self.assertRaisesRegex(ValueError, "no native parent admission"):
            W.apply_weight_patch(Scope(copy.deepcopy(source.owner)), request, admission={"verified": True})


if __name__ == "__main__": unittest.main()
