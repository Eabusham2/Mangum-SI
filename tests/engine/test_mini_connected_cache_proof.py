from importlib.util import find_spec
from types import SimpleNamespace

import torch


def test_resident_append_class_tracks_page_cost_without_hiding_changed_bits():
    assert find_spec("omni_core.mini_connected_cache_proof") is not None, "Connected Mini has no exact cache receipt"
    from omni_core.mini_connected_cache_proof import _append_page_cost, _tensor_bits

    attention = SimpleNamespace(query_chunk_tokens=32, key_chunk_tokens=32)
    pager = SimpleNamespace(device_tile_budget_bytes=1 << 20)
    early = _append_page_cost(attention, pager, 4, 64, 1, 32, 3)
    assert early == _append_page_cost(attention, pager, 4, 64, 1, 32, 4)
    assert early != _append_page_cost(attention, pager, 4, 64, 1, 32, 16)
    assert early != _append_page_cost(attention, pager, 4, 64, 1, 32, 32)
    assert early != _append_page_cost(attention, pager, 4, 64, 2, 32, 3)
    assert _tensor_bits(torch.tensor([[0.0]]), (1, 1)) != _tensor_bits(torch.tensor([[-0.0]]), (1, 1))
