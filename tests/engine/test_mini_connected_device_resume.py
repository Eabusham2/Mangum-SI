"""Retained Connected Mini resume eligibility and exact CPU/CUDA route reuse."""

import importlib
from types import SimpleNamespace


def test_only_plain_root_selected_connected_cache_can_request_resume_device_review():
    module = importlib.import_module("omni_core.mini_connected_cached_acceleration")
    assert hasattr(module, "connected_mini_resume_manifest_eligible"), "no Connected Resume device eligibility boundary"
    eligible = module.connected_mini_resume_manifest_eligible

    def record(**fields):
        return {"kind": "map", "entries": [[key, value] for key, value in fields.items()]}

    def manifest(**activity):
        return {"version": 2, "phase": "single-pass", "status": "suspended", "backend": "cpu",
            "binding": {"connectedMiniSourceSha256": "a" * 64},
            "frontier": {"phase": "native-text-token-boundary", "sampledTokens": 2, "exactSupportedResume": True},
            "worker": {"actions": [], "inbox": {"expected": {}, "receipts": {}, "seen": [], "awaiting": [], "pending": []}},
            "payload": record(cursor={"kind": "generation", "fields": record(
                cache={"kind": "connected-cache"}, window_start=0, options=record(use_cache=True))},
                continuation=record(format="omni-visible-chat-continuation", version=1, phase="single-pass",
                    activity=record(cue={}, decisionIndex=0, **activity)))}

    saved = manifest()
    assert eligible(saved)
    assert not eligible(manifest(nativeEffectDirective={}))
    assert not eligible({**saved, "phase": "selected-replay"})
    saved["worker"]["inbox"]["pending"].append({"actionId": "owned"})
    assert not eligible(saved)


def test_warm_cuda_cohort_resume_reuses_only_the_exact_complete_grant(monkeypatch):
    from omni_core import (mini_connected_cached_acceleration as cached, mini_connected_cpu_acceleration as cpu,
        mini_connected_cuda_cohort as cohort, mini_connected_metal_acceleration as metal,
        mini_cuda_chat_authority as cuda, mini_native_kernel as native)

    class Decoder:
        pass

    decoder, payer = Decoder(), object()
    brain = SimpleNamespace(decoder=decoder, resource_policy=payer)
    source = SimpleNamespace(signature=("saved-regional-owner",), policy=payer)
    kernel = object.__new__(native._MiniCpuKernel)
    grants = ({"device_id": "cuda:one", "ceiling": 4096}, {"device_id": "cuda:two", "ceiling": 8192})
    programs = tuple(SimpleNamespace(device_id=row["device_id"], execution_device=f"cuda:{index}",
                                     kernel=object(), artifact=SimpleNamespace(manifest={"sha256": "a" * 64}))
                     for index, row in enumerate(grants))
    route = cohort._CohortForward(decoder, payer, kernel, grants, lambda: False)
    receipt = cached.CachedDeviceChoice({"exact": True, "faster": True}, frozenset({(4, 1)}),
        frozenset({(4, 1)}), {None: frozenset({(4, 1)}), ("owned-cold-append",): frozenset({(4, 1)})})
    stamp = ("compiled",)
    monkeypatch.setattr(cached, "connected_mini_resume_manifest_eligible", lambda _: True)
    monkeypatch.setattr(cpu, "_source", lambda selected, original: source if selected is decoder and original is kernel else None)
    monkeypatch.setattr(native, "installed_mini_cpu_kernel", lambda: kernel)
    monkeypatch.setattr(metal, "_selected_ram_epoch", lambda _: None)
    monkeypatch.setattr(cohort._CohortForward, "_artifact_stamp", lambda _: stamp)
    monkeypatch.setattr(cohort._CohortForward, "_program_current", lambda _, program, selected: program is programs and selected == stamp)
    current = [grants]
    monkeypatch.setattr(cuda, "selected_mini_cuda_chat_cohort", lambda _: current[0])
    choice = SimpleNamespace(signature=metal._measured_source(source), program_identity=route._program_id(programs), result=receipt)
    history = SimpleNamespace(program=programs, choices={(True, route._grant_key(), stamp, 12, None): choice})
    monkeypatch.setitem(cohort._CohortForward.histories, decoder, history)

    prepared = cached.prepare_mini_connected_cached_resume(brain, {}, cancelled=lambda: False)
    assert prepared is not None
    selected, owner, plans = prepared
    assert selected.grant == grants and selected.program is programs and owner is source
    assert plans == {(12, None): receipt}
    with monkeypatch.context() as pending:
        pending.setitem(cohort._CohortForward.runners, decoder, {"unretired": object()})
        assert cached.prepare_mini_connected_cached_resume(brain, {}, cancelled=lambda: False) is None
    current[0] = (grants[0], {**grants[1], "ceiling": 4096})
    assert cached.prepare_mini_connected_cached_resume(brain, {}, cancelled=lambda: False) is None
    current[0] = None
    assert cached.prepare_mini_connected_cached_resume(brain, {}, cancelled=lambda: False) is None


def test_retained_connected_resume_only_routes_qualified_tiles_from_the_same_source(monkeypatch):
    from omni_core.acceleration import acceleration_scope
    from omni_core import mini_connected_cpu_acceleration as speed
    from omni_core.mini_linear_acceleration import _batch_projection

    assert hasattr(speed, "_ResumeProjection"), "the restored cursor cannot borrow an exact CPU projection"
    decoder, reader, payer = object(), object(), object()
    layout = SimpleNamespace(rows=1, cols=1, ranks=(1,))
    publication = SimpleNamespace(revision=3)
    pager = SimpleNamespace(_closed=False)
    owner = SimpleNamespace(layout=layout, _publication=publication, _active_update=None, _poisoned=False)
    layer = type("BorrowedLayer", (), {})()
    layer.owner, layer._pager, layer.training = owner, pager, False
    layers = {layer: (owner, layout, publication, pager)}
    signature = ("selected-native-source",)
    prepared_source = speed._Source(signature, payer, layers, (), (), 0)
    source = SimpleNamespace(revision=3, projection=SimpleNamespace(layout=layout, payload=b"pack"), bias=(0.25,))
    rows = [SimpleNamespace(tolist=lambda: [2.0])]
    decision = speed._Decision(signature, {"status": "verified-candidate"}, frozenset({(id(layer), 1)}))
    kernel = SimpleNamespace(project=lambda layout, payload, inputs: ((6.0,),))
    current = prepared_source

    def inspect(actual_decoder, actual_kernel, *, retained_reader):
        assert (actual_decoder, actual_kernel, retained_reader) == (decoder, kernel, reader)
        return current

    monkeypatch.setattr(speed, "_source", inspect)
    prepared = speed._ResumeProjection(decoder, prepared_source, kernel, decision)
    assert _batch_projection(layer, source, rows) is None
    with prepared.execution(decoder, reader):
        assert _batch_projection(layer, source, rows) == ((6.25,),)
        assert _batch_projection(layer, source, rows * 2) is None
        owner._publication = SimpleNamespace(revision=4)
        assert _batch_projection(layer, source, rows) is None
    assert _batch_projection(layer, source, rows) is None

    owner._publication = publication
    current = speed._Source(("changed-source",), payer, layers, (), (), 0)
    with prepared.execution(decoder, reader):
        assert _batch_projection(layer, source, rows) is None
    current = prepared_source
    with acceleration_scope(False), prepared.execution(decoder, reader):
        assert _batch_projection(layer, source, rows) is None
