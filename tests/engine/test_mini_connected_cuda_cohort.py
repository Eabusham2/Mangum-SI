from importlib import import_module
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from omni_core.mini_littlebit import MiniLayout, MiniPath, pack_payload
from omni_core.mini_littlebit_ops import PackedMiniProjection


def _module():
    try:
        return import_module("omni_core.mini_connected_cuda_cohort")
    except ModuleNotFoundError as error:
        if error.name != "omni_core.mini_connected_cuda_cohort":
            raise
        pytest.fail("Connected Mini has no multi-device projection dispatcher")


def test_cohort_acquires_every_bound_arena_then_runs_one_body_and_retires_in_reverse():
    run = _module()._run_cohort_arenas
    events = []
    def open_one(device, _shapes, body):
        events.append(("open", device))
        try:
            return body(f"arena:{device}")
        finally:
            events.append(("close", device))
    def forward(arenas):
        events.append(("call", tuple(arenas)))
        return arenas["A"], arenas["B"]
    geometry = (("A", ((1, 2),)), ("B", ((3, 4),)))
    assert run(geometry, open_one, forward) == ("arena:A", "arena:B")
    assert events == [("open", "A"), ("open", "B"), ("call", ("A", "B")), ("close", "B"), ("close", "A")]


def test_best_work_cuda_lane_borrows_only_its_device_and_never_replays(monkeypatch):
    module = _module()
    grants = ({"device_id": "A"}, {"device_id": "B"})
    programs = object(), object()
    calls = []
    route = SimpleNamespace(decoder=object(), payer=object(), kernel=None, grant=grants, _grant=lambda: grants,
        _program_current=lambda *args: True, _artifact_stamp=lambda: "exact")
    layout = MiniLayout(2, 3, (1,))
    source = SimpleNamespace(layers={})
    rows = ((layout, 1),)
    lanes = tuple((row, {}, rows, frozenset()) for row in grants)
    projection = module.MiniCudaBranchProjection(route, source, lanes, programs, "exact")
    monkeypatch.setattr(module, "mini_cuda_cohort_runner",
        lambda payer, cohort, device: SimpleNamespace(device=device, close=lambda: calls.append(("close", device))))
    def run(runner, geometry, body, **options):
        calls.append((runner.device, geometry, options["expected_grant"], options["expected_program"]))
        return body(object())
    monkeypatch.setattr(module, "_with_mini_cuda_tiles", run)
    assert projection.run(1, SimpleNamespace(decoder=route.decoder), lambda: False, lambda: calls.append("entered")) is False
    assert calls == [("B", rows, grants[1], programs[1]), "entered", ("close", "B")]
    assert route.decoder not in module._RUNNERS
    calls.clear()
    def fail_after_entry(runner, geometry, body, **options):
        body(object())
        raise OSError("completion failed")
    monkeypatch.setattr(module, "_with_mini_cuda_tiles", fail_after_entry)
    with pytest.raises(OSError, match="completion failed"):
        projection.run(0, SimpleNamespace(decoder=route.decoder), lambda: False, lambda: calls.append("once"))
    assert calls == ["once", ("close", "A")]


def test_best_work_keeps_the_original_programs_for_a_viable_subset_of_the_cuda_cohort(monkeypatch):
    from omni_core.mini_native_linear import MiniNativeLinear

    module = _module()
    class Decoder: pass
    class Owner: pass
    decoder = Decoder()
    grants = tuple({"device_id": device, "execution_device": f"cuda:{index}", "memory_group_id": device,
                    "ceiling": 4096, "epoch": 7, "selection_sha256": "a" * 64}
                   for index, device in enumerate(("A", "B", "C")))
    programs = object(), object(), object()
    small, too_large = MiniLayout(2, 3, (1,)), MiniLayout(8192, 8192, (128,))
    layers, decoder.regions = [], []
    for index, layout in enumerate((too_large, small, small)):
        layer, owner = object.__new__(MiniNativeLinear), Owner()
        torch.nn.Module.__init__(layer)  # Empty wrapper only; no learned tensors.
        owner.layout, owner._publication = layout, object()
        layer.owner, layer._pager = owner, object()
        layers.append(layer)
        decoder.regions.append(SimpleNamespace(identity=SimpleNamespace(region_id=f"region-{index}"),
            decoder=SimpleNamespace(modules=lambda layer=layer: (layer,))))
    closure = {"modules": tuple((str(i), layer) for i, layer in enumerate(layers)),
               "owners": tuple((str(i), layer.owner) for i, layer in enumerate(layers))}
    route = object.__new__(module._CohortForward)
    route.decoder, route.grant, route.kernel = decoder, grants, None
    route.payer = SimpleNamespace(_mini_regional_cuda_projection_cohort=tuple(
        (grant["device_id"], (f"region-{i}",)) for i, grant in enumerate(grants)))
    route._grant, route._artifact_stamp = lambda: grants, lambda: "exact"
    route._program_current = lambda observed, stamp: observed is programs and stamp == "exact"
    monkeypatch.setattr(module, "_ROUTING_FORWARD", SimpleNamespace(get=lambda: route))
    monkeypatch.setitem(module._HISTORY, decoder, SimpleNamespace(program=programs))

    projection = module.prepare_mini_best_work_cuda_lanes(decoder, closure)
    assert projection is not None
    assert projection.width == 2 and projection.devices == ("cuda:1", "cuda:2")
    assert [row["deviceId"] for row in projection.budgets()] == ["B", "C"]
    calls = []
    monkeypatch.setattr(module, "mini_cuda_cohort_runner",
        lambda payer, cohort, device: SimpleNamespace(device=device, close=lambda: calls.append(("retired", device))))
    def run(runner, shapes, body, **options):
        calls.append((runner.device, options["expected_grant"], options["expected_program"]))
        assert shapes == ((small, 1),)
        return body(object())
    monkeypatch.setattr(module, "_with_mini_cuda_tiles", run)
    for lane in range(2):
        projection.run(lane, SimpleNamespace(decoder=decoder), lambda: False, lambda: calls.append("entered once"))
    assert calls == [("B", grants[1], programs[1]), "entered once", ("retired", "B"),
                     ("C", grants[2], programs[2]), "entered once", ("retired", "C")]
    assert decoder not in module._RUNNERS
    layers[1].owner.layout = too_large
    assert module.prepare_mini_best_work_cuda_lanes(decoder, closure) is None


def test_cohort_refuses_before_forward_if_one_device_does_not_open_but_never_replays_after_entry():
    run = _module()._run_cohort_arenas
    calls = []
    geometry = (("A", ((1, 2),)), ("B", ((3, 4),)))
    def refuse_second(device, _shapes, body):
        return None if device == "B" else body(object())
    def forward(_arenas):
        calls.append("forward")
        return "completed"
    assert run(geometry, refuse_second, forward) is None
    assert not calls

    def lose_after_entering(device, _shapes, body):
        result = body(object())
        return None if device == "B" else result
    with pytest.raises(RuntimeError, match="entered"):
        run(geometry, lose_after_entering, forward)
    assert calls == ["forward"]


@pytest.mark.parametrize("active", [("A", "B"), ("B",)])
def test_cohort_dispatches_identical_layouts_by_original_layer_not_by_shape(active):
    module = _module()
    layout = MiniLayout(2, 3, (1,))
    values = [1., .5, 2.]
    reports = []
    packed = [
        PackedMiniProjection(layout, pack_payload(layout, (MiniPath((scale, -.5), (.25,) * 3, (.5,), (-1, 1), (1,) * 3),)))
        for scale in (1., 2., 3.)
    ]
    class Layer:
        training = False
        _pager = SimpleNamespace(_closed=False)
        def __init__(self):
            self.owner = SimpleNamespace(layout=layout, _publication=SimpleNamespace(revision=4),
                                         _active_update=None, _poisoned=False)
    first, second, unrouted = (Layer() for _ in range(3))
    layers = (first, second, unrouted)
    source = SimpleNamespace(layers={layer: (layer.owner, layout, layer.owner._publication, layer._pager) for layer in layers})
    kernel = SimpleNamespace(project=lambda shape, payload, rows: tuple(
        PackedMiniProjection(shape, payload).forward(row) for row in rows))
    def execute_device(device, shapes, call):
        assert shapes == ((layout, 1),)
        def project(projection, inputs):
            reports.append((device, packed.index(projection)))
            return torch.tensor([projection.forward(row.tolist()) for row in inputs], dtype=torch.float64)
        return call(SimpleNamespace(project=project))
    def forward():
        from omni_core.mini_linear_acceleration import _JOINED
        current = _JOINED.get()
        return tuple(current.project(layer, SimpleNamespace(revision=4, projection=projection, bias=None),
            torch.tensor([values], dtype=torch.float64)) for layer, projection in zip(layers, packed, strict=True))
    decoder = SimpleNamespace(regions=tuple(SimpleNamespace(identity=SimpleNamespace(region_id=f"mini-region-{i}"),
        decoder=SimpleNamespace(modules=lambda layer=layer: (layer,))) for i, layer in enumerate(layers)))
    route = SimpleNamespace(grant=tuple({"device_id": device} for device in active), payer=SimpleNamespace(
        _mini_regional_cuda_projection_cohort=(("A", ("mini-region-0",)), ("B", ("mini-region-1",)))))
    def window(geometry, call, cancelled):
        assert tuple(device for device, _ in geometry) == active
        return module._run_cohort_arenas(geometry, execute_device, call, cancelled)
    result, receipt = module._CohortForward.cached_tiles(route, decoder, source, kernel,
        frozenset((id(layer), 1) for layer in layers), window, module._CohortProjection, forward, None, 1)
    assert reports == ([("A", 0), ("B", 1)] if active == ("A", "B") else [("B", 1)])
    assert tuple(tuple(tuple(row) for row in block) for block in result) == tuple((projection.forward(values),) for projection in packed)
    routed = frozenset((id(layer), 1) for device, layer in (("A", first), ("B", second)) if device in active)
    assert receipt == (True, routed, len(active))


@pytest.mark.parametrize("variation", ["exact", "changed-kv", "changed-rng", "slow"])
def test_combined_cuda_route_requires_exact_cached_state_and_two_speed_wins(monkeypatch, variation):
    from omni_core import mini_connected_cache_proof, mini_connected_cached_acceleration as proof
    from omni_core.mini_linear_acceleration import _JOINED

    cohort = _module()
    layout = MiniLayout(2, 3, (1,))
    packed = PackedMiniProjection(layout, pack_payload(layout, (MiniPath((1., -.5), (.25,) * 3, (.5,), (-1, 1), (1,) * 3),)))
    class Layer:
        training = False
        _pager = SimpleNamespace(_closed=False)
        def __init__(self):
            self.owner = SimpleNamespace(layout=layout, _publication=SimpleNamespace(revision=4),
                                         _active_update=None, _poisoned=False)
    layers = (Layer(), Layer())
    assignment = tuple((id(layer), device) for layer, device in zip(layers, ("A", "B"), strict=True))
    rows = torch.tensor([[1., .5, 2.]], dtype=torch.float64)
    source = SimpleNamespace(generations=(), rotaries=(), policy=SimpleNamespace(reserve_ram=lambda *_a, **_k: nullcontext()),
        layers={layer: (layer.owner, layout, layer.owner._publication, layer._pager) for layer in layers}, cache_demand=None)
    kernel = SimpleNamespace(project=lambda _shape, _payload, inputs: tuple(packed.forward(row) for row in inputs))
    class Decoder:
        last_generation_neural_state, last_region_activity = (1,), (2,)
        _forward_window_bytes = lambda *_: 128
        _generation_signature = lambda *_: "same-owner"
        def generate(self, ids, *, memory_bias, max_new_tokens, **_options):
            cache = None
            for _ in range(max_new_tokens):
                def forward():
                    mode = _JOINED.get()
                    result = [packed.forward(rows[0].tolist())] * len(layers) if mode is None else [
                        mode.project(layer, SimpleNamespace(revision=4, projection=packed, bias=None), rows)[0] for layer in layers]
                    logits = torch.tensor(result, dtype=torch.float64)
                    current = cache if cache is not None else SimpleNamespace(signature="same-owner")
                    current.length, current.image = ids.shape[1], logits.numpy().tobytes()
                    return logits, current
                _, cache = proof.connected_cached_forward(self, ids, memory_bias, cache, forward)
                ids = torch.cat((ids, torch.tensor([[7]])), dim=1)
            return ids, (1., 2.)
    def describe(_decoder, _source, _kernel, *, retained_cache=None):
        return SimpleNamespace(**{**vars(_source), "cache_demand": None if retained_cache is None else (retained_cache.length,)})
    monkeypatch.setattr(proof, "_current_source", describe)
    monkeypatch.setattr(mini_connected_cache_proof, "connected_cached_receipt", lambda _decoder, cache, *, contents: (None, cache.image))
    durations = (2, 2, 2 if variation == "slow" else 1, 1, 2, 2)
    ticks = iter(value for duration in durations for value in (0, duration))
    monkeypatch.setattr(proof, "perf_counter", lambda: next(ticks))
    class Route:
        program, grant = object(), object()
        def _grant(self):
            return self.grant
        _artifact_stamp = lambda *_: "fixed"
        _program_current = lambda self, program, stamp: program is self.program and stamp == "fixed"
        def window(self, geometry, body, stop):
            def open_one(_device, _shapes, visit):
                return visit(SimpleNamespace(project=lambda projection, inputs: torch.tensor(
                    [projection.forward(row.tolist()) for row in inputs], dtype=torch.float64)))
            return cohort._run_cohort_arenas(geometry, open_one, body, stop)
        def cached_tiles(self, _decoder, source, kernel, cpu_keys, window, _projection, forward, cancelled, _rows, keys=None):
            result, witnesses = cohort._owned_cohort_tiles(source, kernel, cpu_keys, assignment, None,
                forward, cancelled, keys, window=window)
            if variation == "changed-kv":
                result[1].image += b"unexpected"
            elif variation == "changed-rng":
                torch.rand(1)
            return result, witnesses
    original_rng = torch.get_rng_state().clone()
    checked = proof.compare_cached_device(Decoder(), source, kernel, Route().window,
        torch.tensor([[3, 4, 5]]), None, None, backend="cudaCohort", projection=cohort._CohortProjection)
    assert torch.equal(torch.get_rng_state(), original_rng)
    assert checked.report["faster"] is (variation == "exact")
    assert checked.report["exact"] is (variation in {"exact", "slow"})
