from types import SimpleNamespace

from omni_core.acceleration import acceleration_scope
from omni_core import mini_connected_cpu_acceleration as speed
from omni_core.mini_linear_acceleration import _batch_projection


def test_retained_connected_resume_only_routes_qualified_tiles_from_the_same_source(monkeypatch):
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
