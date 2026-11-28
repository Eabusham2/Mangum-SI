"""Local Mini STDP: bounded factor projection and route-wide publication.

The Basic old-trace timing equation supplies a continuous physical update,
not Basic trit weights. Each touched sparse tile is projected back into its
existing LittleBit geometry. The next tick reads the frozen FP16/sign bytes
that will actually publish, never an unquantized surrogate. This is a local
router transaction; it is not yet a whole-brain learning transaction.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math

import torch

from .basic_router_layout import ROUTER_BLOCK, router_block_address, router_block_key, router_block_recipe
from .mini_littlebit_learning import TiledWeight, dual_svid_initialize
from .mini_littlebit_ops import PackedMiniProjection
from .mini_littlebit_state import freeze_mini_training_state, restore_mini_training_state
from .mini_paged_owner import mini_group_update
from .mini_projection_birth import MiniProjectionBirthRecipe, projection_birth_memory


def _project_timing(binding, key, projection, pre, post, old_pre, old_post):
    """Read at most half a physical tile; retain only thin factors."""
    declaration = binding.declaration
    _, _, r0, c0, rows, columns = router_block_address(declaration, key)

    def read(rs, cs):
        # gather is bounded to <=32x64, never the whole recurrent matrix.
        block = torch.tensor(projection.gather(tuple(range(rs.start, rs.stop))),
                             dtype=torch.float32, device="cpu")[:, cs].contiguous()
        ri = torch.arange(rs.start, rs.stop, device="cpu")
        ci = torch.arange(cs.start, cs.stop, device="cpu")
        valid = (ri[:, None] < rows) & (ci[None, :] < columns)
        ri = (ri + r0).clamp_max(declaration.neurons - 1)
        ci = (ci + c0).clamp_max(declaration.neurons - 1)
        timing = declaration.a_plus * post[ri, None] * old_pre[None, ci]
        timing.sub_(declaration.a_minus * old_post[ri, None] * pre[None, ci])
        block.add_(timing * declaration.learning_rate).mul_(valid)
        return block

    layout = projection.layout
    state = dual_svid_initialize(TiledWeight(ROUTER_BLOCK, ROUTER_BLOCK, read),
        layout.ranks[0], residual_rank=layout.ranks[1] if len(layout.ranks) == 2 else 0,
        seed=binding.plan.seed, tile_rows=ROUTER_BLOCK // 2, tile_cols=ROUTER_BLOCK)
    # Low-rank sketches can have arbitrary singular vectors in zero space.
    # Mask physical padding in the multiplicative scales, exactly and forever.
    for path in (state.primary, state.residual):
        if path is not None:
            path.h[rows:].zero_()
            path.g[columns:].zero_()
    return freeze_mini_training_state(layout, state)


class _RouterLearning:
    def __init__(self, router, binding, grants):
        self.router, self.binding, self.grants = router, binding, grants
        self.candidates = {}

    def recurrent(self, previous):
        """The exact previous tick's staged packed state is causally visible."""
        binding = self.binding
        result = torch.zeros_like(previous)
        for key, (view, _) in sorted(binding.blocks.items(),
                key=lambda item: router_block_address(binding.declaration, item[0])[:2]):
            _, _, r0, c0, rows, columns = router_block_address(binding.declaration, key)
            padded = torch.zeros((1, ROUTER_BLOCK), dtype=torch.float32, device="cpu")
            padded[0, :columns].copy_(previous[c0:c0 + columns])
            streams = self.candidates.get(key)
            if streams is None:
                block = view(padded)[0]
            else:
                projection = PackedMiniProjection(streams.layout, streams.packed_weights)
                block = torch.tensor(projection.forward(padded[0].tolist()), dtype=torch.float32, device="cpu")
            result[r0:r0 + rows].add_(block[:rows])
        if not bool(result.isfinite().all()):
            raise ValueError("Mini STDP recurrence produced nonfinite activity")
        return result

    def step(self, pre, post, *, check=None):
        from .mini_native_router import _record

        binding, declaration = self.binding, self.binding.declaration
        synapses = self.router.synapses
        old_pre, old_post = synapses.pre_trace.clone(), synapses.post_trace.clone()
        if not all(bool(value.isfinite().all()) for value in (pre, post, old_pre, old_post)):
            raise ValueError("Mini STDP requires finite old traces and spikes")
        total, events = 0., 0
        for row in range((declaration.neurons + ROUTER_BLOCK - 1) // ROUTER_BLOCK):
            if check is not None:
                check()
            r0 = row * ROUTER_BLOCK
            r1 = min(r0 + ROUTER_BLOCK, declaration.neurons)
            if not (bool(post[r0:r1].any()) or bool(old_post[r0:r1].any())):
                continue
            for column in range((declaration.neurons + ROUTER_BLOCK - 1) // ROUTER_BLOCK):
                c0 = column * ROUTER_BLOCK
                c1 = min(c0 + ROUTER_BLOCK, declaration.neurons)
                if not ((bool(post[r0:r1].any()) and bool(old_pre[c0:c1].any())) or
                        (bool(old_post[r0:r1].any()) and bool(pre[c0:c1].any()))):
                    continue
                # One bounded timing tile, not N-by-N storage or controls.
                timing = declaration.a_plus * post[r0:r1, None] * old_pre[None, c0:c1]
                timing.sub_(declaration.a_minus * old_post[r0:r1, None] * pre[None, c0:c1])
                active = int(timing.ne(0).sum())
                if not active:
                    continue
                total += float(timing.abs().double().sum()) * declaration.learning_rate
                events += active
                if not declaration.learning_rate:
                    continue
                if check is not None:
                    check()
                key = router_block_key(row, column)
                first = key not in self.candidates
                view = self.router.synapses.allocate_block(key)
                if first:
                    # Candidate bytes survive until the one final paired
                    # publication. Admission precedes both copies and factors.
                    size = 4096 + 4 * sum(view.owner._sizes.values())
                    self.grants.enter_context(binding.pager.shared_resource_policy.reserve_ram(
                        size, "Mini STDP retained factor candidate"))
                recipe = MiniProjectionBirthRecipe.from_basic_owner(
                    _record(router_block_recipe(declaration, key)), seed=binding.plan.seed)
                with binding.pager.shared_resource_policy.reserve_ram(
                        projection_birth_memory(recipe).reservation_bytes, "Mini STDP bounded factor projection"):
                    streams = self.candidates.get(key)
                    if streams is None:
                        with view.owner.inference(pager=binding.pager) as source:
                            streams = _project_timing(binding, key, source.projection, pre, post, old_pre, old_post)
                    else:
                        streams = _project_timing(binding, key,
                            PackedMiniProjection(streams.layout, streams.packed_weights), pre, post, old_pre, old_post)
                    self.candidates[key] = streams
        if not math.isfinite(total):
            raise ValueError("Mini STDP timing update is not finite")
        synapses._advance_traces(pre, post)
        if events > (1 << 63) - 1 - int(synapses.plasticity_events):
            raise ValueError("Mini STDP event counter exhausted")
        synapses.plasticity_events.add_(events)
        return total

    def active_synapses(self):
        count = 0
        for key, (_, owner) in self.binding.blocks.items():
            _, _, _, _, rows, columns = router_block_address(self.binding.declaration, key)
            streams = self.candidates.get(key)
            with ExitStack() as sources:
                projection = (PackedMiniProjection(streams.layout, streams.packed_weights) if streams is not None else
                    sources.enter_context(owner.inference(pager=self.binding.pager)).projection)
                for row in range(rows):
                    count += sum(value != 0. for value in projection.gather((row,))[0][:columns])
        return count

    def publish(self):
        if not self.candidates:
            return
        ordered = tuple(sorted(self.candidates,
            key=lambda key: router_block_address(self.binding.declaration, key)[:2]))
        expected = tuple((self.binding.blocks[key][1], self.binding.blocks[key][1].revision) for key in ordered)
        with mini_group_update(self.binding.pager, expected) as updates:
            for key, update in zip(ordered, updates, strict=True):
                source = restore_mini_training_state(self.candidates[key])
                for target, value in zip(update.training_state.parameters(), source.parameters(), strict=True):
                    target.copy_(value)
                update.publish()


@contextmanager
def mini_router_learning(router, binding):
    """One route has one factor/activity/birth/RNG fate under its pager lock."""
    pager = binding.pager
    original_owners = frozenset(pager._owners)
    original_keys = frozenset(binding.blocks)
    epochs = pager._revision, pager._learning_revision
    # The outer route already reserves O(N) activity/snapshot workspace.
    before = tuple((value, value.clone()) for _, value in binding.activity)
    rng = torch.get_rng_state().clone()
    with ExitStack() as grants:
        transaction = _RouterLearning(router, binding, grants)
        try:
            yield transaction
            transaction.publish()
        except BaseException:
            for target, value in before:
                target.copy_(value)
            torch.set_rng_state(rng)
            for key in tuple(binding.blocks):
                if key not in original_keys:
                    del router.synapses.blocks[key]
                    del binding.blocks[key]
            for owner in tuple(pager._owners):
                if owner not in original_owners:
                    pager.retire(owner)
            pager._revision, pager._learning_revision = epochs
            raise
        finally:
            transaction.candidates.clear()
