from contextlib import ExitStack
from threading import Event

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.generation_invocation import GenerationInvocation
from omni_core.mini_lookahead_source import _RoundSources, mini_lookahead_projection_sources
from omni_core.operation_auto_registry import PRIVATE_OPERATION
from tests.engine.test_mini_connected_memory import connected, parents, policy
from tests.engine.test_mini_paged_owner import owner, resources


@torch.no_grad()
def test_private_rows_reuse_only_the_original_cpu_pager_for_each_packed_owner(resources):
    left, right = resources("first-exact-source"), resources("second-exact-source")
    owners = {owner(left, "regional.first"): left, owner(right, "regional.second"): right}
    stop = Event()
    seen = []
    with acceleration_scope(True), ExitStack() as pins:
        sources = _RoundSources(left, owners, pins, stop.is_set)
        for _ in range(2):
            frame = GenerationInvocation(())
            with frame.activate(), sources.row(frame):
                private = PRIVATE_OPERATION.set(True)
                try:
                    row = []
                    for projection, pager in owners.items():
                        with projection.inference(pager=pager) as snapshot:
                            assert snapshot.projection.forward((2, 1, 4)) == (12., -18.)
                            row.append(snapshot)
                        assert pager._owners[projection].pins == 1
                    seen.append(row)
                    with pytest.raises(ValueError, match="original.*scope|exact.*pager"):
                        with list(owners)[1].inference(pager=left):
                            pytest.fail("a same-shaped foreign pager borrowed the original packed bytes")
                finally:
                    PRIVATE_OPERATION.reset(private)
        assert all(one is two for one, two in zip(*seen, strict=True))
        sources.settle()
        stop.set()
        with pytest.raises(InterruptedError, match="stopped"):
            sources.settle()
    assert all(pager._owners[projection].pins == 0 and projection.revision == 0 for projection, pager in owners.items())


@torch.no_grad()
def test_genuine_connected_private_round_reads_both_pagers_and_the_link_bank_once(connected, monkeypatch):
    from omni_core.portable_lookahead import NativeLookaheadRound
    from tests.engine.test_mini_portable_lookahead import _frame

    decoder, _, hosts, _ = connected
    weights = decoder.native_core_pager
    leaves = (decoder.regions[0].decoder.language_head.owner, decoder.regions[1].decoder.language_head.owner,
              decoder.workspace_exchange.bridges["r0_to_r1"].owner)
    pagers = (hosts[0].memory.pager, hosts[1].memory.pager, weights)
    assert len(set(pagers)) == 3
    assert all(leaf in pager._owners for leaf, pager in zip(leaves, pagers, strict=True))
    with acceleration_scope(False), mini_lookahead_projection_sources(decoder, lambda: False) as off:
        assert off is None

    seen = {leaf: [] for leaf in leaves}
    before = tuple(leaf._publication for leaf in leaves)
    rng = torch.random.get_rng_state().clone()
    prefix = torch.tensor([[1, 68, 69, 68, 69]], dtype=torch.long)
    frame = _frame(decoder)
    draft = cache = None
    with frame.activate(), acceleration_scope(True):
        try:
            _, cache = decoder._generation_step(prefix, None, None)
            with monkeypatch.context() as patch:
                for leaf in leaves:
                    def watch(buffers, name, publication, original=leaf._snapshot_bytes, source=leaf):
                        data = original(buffers, name, publication)
                        seen[source].append(name)
                        return data
                    patch.setattr(leaf, "_snapshot_bytes", watch)
                draft = NativeLookaheadRound(decoder, prefix, None, cache, (68, 69), lambda: False,
                    reserve=weights.shared_resource_policy.reserve_ram)
                assert draft._mini_source_reuse
            assert all(names.count("_mini_packed_weights") == 1 for names in seen.values())
            assert all(names.count("_mini_fp32_masters") == 0 for names in seen.values())
            assert all(pager._owners[leaf].pins == 0 for leaf, pager in zip(leaves, pagers, strict=True))
        finally:
            if draft is not None:
                draft.close()
            if cache is not None:
                cache.close()
            frame.close_ultra_activity()
    assert tuple(leaf._publication for leaf in leaves) == before
    assert torch.equal(torch.random.get_rng_state(), rng)
