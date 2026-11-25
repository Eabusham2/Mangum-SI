"""Primitive packed collectives only: no neural modules/brains are built."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omni_core.model import _apply_packed_gradient_rows, unpack_ternary_weight_rows
from omni_core.packed_collective import PackedCollectiveController
from omni_core import packed_collective as collective_module
from omni_core.packed_collective_hooks import defer_packed_rows, packed_derivative_sink, packed_row_owner
from omni_core.collective_controls import synchronize_control_state
from omni_core.window_wave_buffer import PreparedWindowWave


def owner():
    return SimpleNamespace(_packed_forward_weight=torch.full((1, 1), 0x55, dtype=torch.uint8),
        _packed_forward_bias=None, _packed_forward_scale=torch.tensor(1.0),
        _row_stability=torch.zeros(1, dtype=torch.uint8), _bias_row_stability=None,
        _packed_stability_strength=1.0, _pending_stability_events=0)


def primitive_rank(rank, size, root):
    dist.init_process_group("gloo", init_method="file://" + str(Path(root) / "rendezvous"), rank=rank, world_size=size)
    try:
        model_owner = owner()
        context = SimpleNamespace(rank=rank, world_size=size, distributed=True, device=torch.device("cpu"), backend="gloo", is_rank_zero=rank == 0)
        controller = PackedCollectiveController({"projection": model_owner}, context, Path(root) / ("rank-%d" % rank), _apply_packed_gradient_rows)
        controller.begin("same-native-step-0")
        gradient = torch.tensor([[1.0, -2.0, 0.0, 0.0]]) if rank == 0 else torch.tensor([[-3.0, 1.0, 0.0, 0.0]])
        wave = PreparedWindowWave(physical_batch=3 if rank == 0 else 1, ram_budget=0,
            directory=Path(root) / ("input-%d" % rank), reserve=lambda **_: None)
        splits = 2 if rank == 0 else 3
        for index in range(splits):
            # Different microbatch cardinality/short target counts, same
            # globally weighted aggregate mathematical derivative.
            wave.append(torch.tensor([1, 8 + index, 2]), gradient[0] / splits, torch.tensor([0.]))
        with packed_derivative_sink(controller), packed_row_owner(model_owner):
            for batch in wave.batches():
                accumulated = sum((cue for _ids, cue, _noise in batch), torch.zeros(4)).reshape(1, 4)
                staged = defer_packed_rows(model_owner._packed_forward_weight, 4, 0, accumulated, 100.0,
                    model_owner._packed_forward_scale, model_owner._row_stability, 1.0)
        wave.close()
        if staged != 0 or int(model_owner._packed_forward_weight.item()) != 0x55:
            raise AssertionError("rank privately mutated packed bytes during backward deferral")
        controller.commit()
        values = unpack_ternary_weight_rows(model_owner._packed_forward_weight, 4, 0, 1).tolist()
        # Existing scalar controls/moments are primitive tensors, not a
        # constructed neural module or a floating projection master.
        control = torch.tensor(0.25 if rank == 0 else 99.0)
        module = SimpleNamespace(named_parameters=lambda: [("gain", control)])
        optimizer = SimpleNamespace(state={control: {"step": torch.tensor(3. if rank == 0 else 91.),
            "exp_avg": torch.tensor([0.125 if rank == 0 else 50.])}})
        brain = SimpleNamespace(slow_anchors={"gain": torch.tensor(0.2 if rank == 0 else 70.)},
            slow_importance={"gain": torch.tensor(0.3 if rank == 0 else 80.)},
            counters={"training_steps": 29 if rank == 0 else 99})
        synchronize_control_state(controller, module, optimizer, brain)
        shared_identity = controller.identity()
        model_owner._packed_forward_scale.fill_(2. if rank else 1.)
        try:
            controller.begin("different-scale-must-fail")
        except RuntimeError as error:
            mismatch_rejected = "one packed neural identity" in str(error)
        else:
            raise AssertionError("different packed scales were silently accepted")
        model_owner._packed_forward_scale.fill_(1.)
        controller.begin("rollback-canonical-apply")
        with packed_derivative_sink(controller), packed_row_owner(model_owner):
            defer_packed_rows(model_owner._packed_forward_weight, 4, 0, torch.tensor([[1., 1., 0., 0.]]),
                100., model_owner._packed_forward_scale, model_owner._row_stability, 1.)
        def failing_apply(*args):
            _apply_packed_gradient_rows(*args)
            raise RuntimeError("injected after canonical packed mutation")
        controller.apply_rows = failing_apply
        try:
            controller.commit()
        except RuntimeError:
            rollback_exact = controller.identity() == shared_identity
        else:
            raise AssertionError("injected canonical mutation failure was ignored")
        Path(root, "result-%d.json" % rank).write_text(json.dumps({"levels": values, "identity": shared_identity,
            "control": control.item(), "moment": optimizer.state[control]["exp_avg"].item(),
            "step": optimizer.state[control]["step"].item(), "counters": brain.counters,
            "mismatchRejected": mismatch_rejected, "rollbackExact": rollback_exact}))
        controller.close()
    finally:
        dist.destroy_process_group()


class PackedCollectivePrimitiveTests(unittest.TestCase):
    def test_ordered_packed_byte_handoff_uses_only_a_faster_exact_candidate(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as root:
                device = torch.device("cpu")
                context = SimpleNamespace(rank=1, world_size=2, distributed=True, device=device,
                    backend="gloo", is_rank_zero=False)
                controller = PackedCollectiveController({}, context, root, None)
                try:
                    group = object()
                    sizes = (3, 2, 4)
                    original = (bytes([0, 255, 24]), bytes([127, 3]), bytes([4, 5, 128, 99]))
                    canonical = b"".join(original)
                    local = tuple(torch.zeros(size, dtype=torch.uint8) for size in sizes)
                    messages, elapsed, split_index = [], 0, 0
                    def broadcast(block, *, src, group):
                        nonlocal elapsed, split_index
                        self.assertIs(group, group_owner)
                        self.assertEqual(src, 0)
                        messages.append(block.numel())
                        if block.numel() == sum(sizes):
                            wire = (b"\x01" + canonical[1:]) if corrupt else canonical
                            elapsed += 30
                        else:
                            wire = original[split_index % len(sizes)]
                            split_index += 1
                            elapsed += 100
                        block.copy_(torch.tensor(list(wire), dtype=torch.uint8))
                    def objects(value):
                        proof = hashlib.sha256(canonical).digest()
                        return [proof, None] if value is None else [(20, proof), value]
                    group_owner = group
                    with patch.object(dist, "group", SimpleNamespace(WORLD=group)), patch.object(dist, "is_initialized", return_value=True), \
                            patch.object(dist, "broadcast", side_effect=broadcast), patch.object(controller, "_phase", side_effect=lambda op: op()), \
                            patch.object(controller, "_objects", side_effect=objects), patch.object(collective_module.time, "perf_counter_ns", side_effect=lambda: elapsed):
                        fields, slot = controller._packed_wire_buffers(local, device)
                        controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(messages, [*sizes, sum(sizes), *sizes])
                        self.assertEqual([bytes(field.tolist()) for field in fields], list(original))
                        messages.clear()
                        original = tuple(bytes(value ^ 0x55 for value in field) for field in original)
                        canonical = b"".join(original)
                        fields, slot = controller._packed_wire_buffers(local, device)
                        controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(messages, list(sizes) if corrupt else [sum(sizes)])
                        self.assertEqual([bytes(field.tolist()) for field in fields], list(original))
                        self.assertTrue(all(not bool(field.any()) for field in local))
                        messages.clear()
                        controller._packed_wire_choices.clear()
                        with patch.object(controller, "_phase", side_effect=[None, RuntimeError("peer source fence failed")]):
                            with self.assertRaisesRegex(RuntimeError, "peer source fence failed"):
                                controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(messages, [])
                finally:
                    controller.close()

    def test_scatter_gather_packed_bytes_preserves_rank_order_and_falls_back_before_wire(self):
        for peer_corrupt in (False, True):
            with self.subTest(peer_corrupt=peer_corrupt), tempfile.TemporaryDirectory() as root:
                device = torch.device("cpu")
                context = SimpleNamespace(rank=0, world_size=2, distributed=True, device=device,
                    backend="gloo", is_rank_zero=True)
                reservations = []
                controller = PackedCollectiveController({}, context, root, None,
                    reserve=lambda **amounts: reservations.append(amounts["ram_bytes"]))
                try:
                    world = object()
                    local = (torch.tensor([29, 0, 255], dtype=torch.uint8),
                        torch.tensor([193, 3, 7, 67, 1], dtype=torch.uint8))
                    canonical = torch.cat(local)
                    expected = hashlib.sha256(bytes(canonical.tolist())).digest()
                    calls, ticks, peer_ready = [], 0, True
                    def broadcast(block, *, src, group):
                        nonlocal ticks
                        self.assertIs(group, world); self.assertEqual(src, 0)
                        calls.append(("broadcast", block.numel()))
                        ticks += 90 if block.numel() == canonical.numel() else 100
                    def scatter(part, *, scatter_list, src, group):
                        nonlocal ticks
                        self.assertIs(group, world); self.assertEqual(src, 0)
                        self.assertEqual([chunk.tolist() for chunk in scatter_list], [canonical[:4].tolist(), canonical[4:].tolist()])
                        calls.append(("scatter", part.numel()))
                        part.copy_(scatter_list[0]); ticks += 10
                    def gather(wire, part, *, group):
                        nonlocal ticks
                        self.assertIs(group, world)
                        calls.append(("gather", wire.numel()))
                        wire[:4].copy_(part); wire[4:].copy_(canonical[4:]); ticks += 10
                    def objects(value):
                        nonlocal ticks
                        if type(value) is bool:
                            ticks += 10  # Account for the required per-use readiness collective.
                            return [value, peer_ready]
                        if type(value) is bytes: return [value, None]
                        receipt = b"wrong peer bytes" if peer_corrupt and calls[-1][0] == "gather" else expected
                        return [value, (20, receipt)]
                    with patch.multiple(dist, group=SimpleNamespace(WORLD=world), ProcessGroup=type(world),
                            is_initialized=lambda: True, get_backend=lambda _: "gloo", get_rank=lambda _: 0,
                            get_world_size=lambda _: 2, broadcast=broadcast, scatter=scatter, all_gather_into_tensor=gather), \
                            patch.object(torch, "__version__", "2.10.0"), patch.object(controller, "_phase", side_effect=lambda op: op()), \
                            patch.object(controller, "_objects", side_effect=objects), patch.object(collective_module.time, "perf_counter_ns", side_effect=lambda: ticks):
                        fields, slot = controller._packed_wire_buffers(local, device)
                        controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(calls, [("broadcast", 3), ("broadcast", 5), ("broadcast", 8),
                            ("scatter", 4), ("gather", 8), ("broadcast", 3), ("broadcast", 5)])
                        self.assertEqual(reservations, [8 + 4 * 2 + 4096 * 2])
                        self.assertTrue(torch.equal(torch.cat(fields), canonical))
                        calls.clear()
                        controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(calls, [("broadcast", 8)] if peer_corrupt else [("scatter", 4), ("gather", 8)])
                        calls.clear()
                        peer_ready = False
                        controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(calls, [("broadcast", 8)])
                finally:
                    controller.close()

    def test_composite_packed_wire_prices_copying_and_rejects_replaced_links(self):
        for rank, copy_cost in ((0, 35), (1, 35), (1, 350)):
            with self.subTest(rank=rank, copy_cost=copy_cost), tempfile.TemporaryDirectory() as root:
                gpu, cpu = torch.device("cuda:0"), torch.device("cpu")
                context = SimpleNamespace(rank=rank, world_size=2, distributed=True, device=gpu,
                    backend="nccl", is_rank_zero=rank == 0)
                controller = PackedCollectiveController({}, context, root, None)
                try:
                    original = torch.tensor([29, 0, 255, 193, 3, 7, 67, 1, 131], dtype=torch.uint8)
                    expected = hashlib.sha256(bytes(original.tolist())).digest()
                    calls, copies, ticks = [], [], 0
                    original_empty = torch.empty
                    class Wire:
                        def __init__(self, value, device): self.data, self.device = value, device
                        def __getitem__(self, key): return self.data[key]
                        def numel(self): return self.data.numel()
                        def copy_(self, source, *, non_blocking):
                            nonlocal ticks
                            if non_blocking: raise AssertionError("unowned host copy was queued")
                            copies.append((source.device.type, self.device.type))
                            self.data.copy_(source.data)
                            ticks += copy_cost
                    class Group:
                        group_name, bound_device_id = "packed-world", gpu
                        gloo = SimpleNamespace(name=lambda: "gloo")
                        nccl = SimpleNamespace(name=lambda: "nccl")
                        def rank(self): return rank
                        def _get_backend(self, device): return self.gloo if device.type == "cpu" else self.nccl
                    group = Group()
                    wire = Wire(original.clone(), gpu)
                    fields = (Wire(wire.data[:4], gpu), Wire(wire.data[4:], gpu))
                    slot = (group, wire, (4, 5))
                    def broadcast(value, *, src, group):
                        nonlocal ticks
                        self.assertIs(group, group_owner); self.assertEqual(src, 0)
                        calls.append((value.device.type, value.numel()))
                        ticks += 10 if value.device.type == "cpu" else 200
                        if value.device.type == "cpu":
                            if rank == 0: self.assertTrue(torch.equal(value.data, original))
                            else: value.data.copy_(original)
                    def objects(value):
                        nonlocal ticks
                        if type(value) is bool:
                            ticks += 10
                            return [True, value] if rank else [value, True]
                        if value is None or type(value) is bytes: return [expected, None]
                        return [value, (20, expected)]
                    group_owner = group
                    with patch.multiple(dist, ProcessGroup=Group, group=SimpleNamespace(WORLD=group),
                            get_backend_config=lambda _: "cpu:gloo,cuda:nccl",
                            get_process_group_ranks=lambda _: [0, 1], broadcast=broadcast), \
                            patch.object(torch, "__version__", "2.10.0"), patch.object(torch, "empty", side_effect=lambda size, **kw: Wire(original_empty(size, **kw), cpu)), \
                            patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(synchronize=lambda: None)), \
                            patch.dict(collective_module.os.environ, {"GLOO_DEVICE_TRANSPORT": "TCP", "GLOO_SOCKET_IFNAME": "test"}), \
                            patch.object(controller, "_phase", side_effect=lambda op: op()), patch.object(controller, "_objects", side_effect=objects), \
                            patch.object(collective_module.time, "perf_counter_ns", side_effect=lambda: ticks):
                        controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(calls, [("cuda", 4), ("cuda", 5), ("cuda", 9), ("cpu", 9), ("cuda", 4), ("cuda", 5)])
                        self.assertEqual(copies, [("cpu", "cuda")] if rank else [("cuda", "cpu")])
                        calls.clear()
                        controller._broadcast_packed_bytes(fields, slot)
                        self.assertEqual(calls, [("cpu", 9)] if copy_cost == 35 else [("cuda", 9)])
                        if copy_cost == 35:
                            calls.clear()
                            group.gloo = SimpleNamespace(name=lambda: "gloo")
                            controller._broadcast_packed_bytes(fields, slot)
                            self.assertEqual(calls, [("cuda", 4), ("cuda", 5)])
                        self.assertTrue(torch.equal(wire.data, original))
                finally:
                    controller.close()

    def test_no_sink_preserves_normal_direct_path_and_missing_owner_fails_closed(self):
        self.assertIsNone(defer_packed_rows(None, 1, 0, None, 1, 1))
        with packed_derivative_sink(SimpleNamespace(stage=lambda *_: 0)):
            with self.assertRaisesRegex(RuntimeError, "registered owner"):
                defer_packed_rows(None, 1, 0, None, 1, 1)

    def test_single_rank_collective_stages_derivatives_without_weight_master_and_can_rollback(self):
        with tempfile.TemporaryDirectory() as root:
            model_owner = owner()
            context = SimpleNamespace(rank=0, world_size=1, distributed=False, device=torch.device("cpu"), backend="gloo", is_rank_zero=True)
            controller = PackedCollectiveController({"projection": model_owner}, context, root, _apply_packed_gradient_rows)
            try:
                initial = controller.identity()
                controller.begin("step-0")
                with packed_derivative_sink(controller), packed_row_owner(model_owner):
                    defer_packed_rows(model_owner._packed_forward_weight, 4, 0, torch.tensor([[-1., 1., 0., 0.]]),
                        100., model_owner._packed_forward_scale, model_owner._row_stability, 1.)
                self.assertEqual(controller.identity(), initial)
                controller.commit(retain_rollback=True)
                self.assertNotEqual(controller.identity(), initial)
                controller.rollback()
                self.assertEqual(controller.identity(), initial)
                self.assertEqual(model_owner._packed_forward_weight.dtype, torch.uint8)
            finally:
                controller.close()

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo primitive infrastructure is unavailable")
    def test_two_ranks_reduce_derivatives_then_broadcast_one_identical_packed_update(self):
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(primitive_rank, args=(2, root), nprocs=2, join=True)
            results = [json.loads(Path(root, "result-%d.json" % rank).read_text()) for rank in range(2)]
            self.assertEqual(results[0], results[1])
            self.assertEqual(results[0]["levels"], [[1, 1, 0, 0]])
            self.assertEqual(results[0]["control"], 0.25)
            self.assertEqual(results[0]["moment"], 0.125)
            self.assertEqual(results[0]["step"], 3.)
            self.assertEqual(results[0]["counters"], {"training_steps": 29})
            self.assertTrue(results[0]["mismatchRejected"])
            self.assertTrue(results[0]["rollbackExact"])


if __name__ == "__main__":
    unittest.main()
