from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from omni_core.mini_connected_resident_conditioning import scoped_resident_working_vector


def _scope(first, count, owner):
    return {"firstRegion": first, "regionCount": count, "sourceGraphId": owner, "sourceRootSha256": "a" * 64}


def _row(salience, scope=None):
    return {"salience": salience, "rehearsals": 1, **({"connectedMiniWorkingScope": scope} if scope else {})}


def test_disjoint_parent_cues_preserve_each_parents_resident_recency_and_coordinates():
    vectors = [torch.tensor(row) for row in ([2., -4., 0.], [3., 5., 0.], [0., 0., 7.])]
    metadata = [_row(.5, _scope(0, 1, "first-mini")), _row(.5, _scope(0, 1, "first-mini")), _row(.5, _scope(1, 1, "second-mini"))]
    # Both first-parent rows have equal salience, but native two-row
    # recency gives their respective weights 0.55 / 1.55 and 1 / 1.55.
    actual = scoped_resident_working_vector(vectors, metadata, (2, 1))
    expected = torch.tanh(torch.tensor([[(.55 * 2. + 3.) / 1.55, (.55 * -4. + 5.) / 1.55, 7.]]))
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


def test_overlapping_and_new_local_cues_share_only_their_applicable_region_order():
    vectors = [torch.tensor(row) for row in ([2., 4., 0.], [0., 8., 10.], [3., 5., 7.])]
    metadata = [_row(.5, _scope(0, 2, "first-mini")), _row(.5, _scope(1, 2, "second-mini")), _row(.5)]
    actual = scoped_resident_working_vector(vectors, metadata, (1, 1, 1))
    expected = torch.tanh(torch.tensor([[(.55 * 2 + 3) / 1.55,
        (.55 * 4 + .775 * 8 + 5) / 2.325, (.55 * 10 + 7) / 1.55]]))
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)


def test_scoped_conditioning_refuses_unowned_geometry():
    with pytest.raises(ValueError, match="scope"):
        scoped_resident_working_vector([torch.tensor([0., 1.])], [_row(.5, _scope(2, 1, "first-mini"))], (1, 1))


def test_live_working_vector_uses_selected_regions_and_refuses_new_source_fences(monkeypatch):
    from omni_core import unlearning_fence
    from omni_core.brain import AdaptiveBrain
    from omni_core.mini_connected_decoder import MiniConnectedDecoder

    decoder = object.__new__(MiniConnectedDecoder)
    object.__setattr__(decoder, "widths", (1, 1))
    admissions = []

    @contextmanager
    def reserve(amount, purpose):
        admissions.append((amount, purpose))
        yield

    fenced = set()
    monkeypatch.setattr(unlearning_fence, "read_source_fence", lambda owner, **_: {} if owner in fenced else None)
    controller = SimpleNamespace(brain_id="merged-mini", decoder=decoder, device=torch.device("cpu"), config=SimpleNamespace(idea_dim=2),
        resource_policy=SimpleNamespace(reserve_ram=reserve), working_memory=[torch.tensor([2., 0.]), torch.tensor([0., 4.])],
        workspace_items=[_row(.5, _scope(0, 1, "first-mini")), _row(.5, _scope(1, 1, "second-mini"))],
        _mini_connected_working_origin_ids=("first-mini", "second-mini"))
    actual = AdaptiveBrain._active_working_memory_vector(controller)
    torch.testing.assert_close(actual, torch.tanh(torch.tensor([[2., 4.]])), rtol=0, atol=0)
    assert len(admissions) == 1 and admissions[0][0] >= 8
    fenced.add("first-mini")
    with pytest.raises(ValueError, match="source exclusions"):
        AdaptiveBrain._active_working_memory_vector(controller)
    assert len(admissions) == 1
