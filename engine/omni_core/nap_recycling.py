"""Invocation-owned temporary contacts in the existing regional FFNs.

Only a newly issued slot, or an explicitly owned inactive slot previously
reset by Nap, is borrowed. Existing active contacts (including every permanent slot zero) are
never reset. The enclosing isolated RSI candidate owns failure/rollback.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


def _family(decoder):
    from .basic_packed_owner import BasicPackedOwner
    from .model import PackedAdaptiveBitLinear
    from .ultra_torch import UltraPackedLinear
    owner = decoder.blocks[0].feed_forward.up
    if type(owner) is BasicPackedOwner: return "basic"
    if type(owner) is UltraPackedLinear: return "ultra"
    if type(owner) is PackedAdaptiveBitLinear: return "standard"
    raise ValueError("Nap temporary contacts need their actual native growth issuer")


def _reset(brain, decoder, ffn, level, expert, family, generator, *, activate):
    if expert not in decoder.blocks[ffn].feed_forward.nap_levels[level].temporary_indices():
        raise ValueError("Nap cannot reset an unowned legacy/inactive native expert")
    if family == "basic":
        from .nap_native_reset import reset_basic_nap_expert
        return reset_basic_nap_expert(decoder, ffn, level, expert, activate=activate)
    if family == "ultra":
        from .nap_native_reset import reset_ultra_nap_expert
        return reset_ultra_nap_expert(decoder, ffn, level, expert, activate=activate)
    from .standard_nap_memory import reset_standard_nap_expert
    return reset_standard_nap_expert(brain, decoder, ffn, level, expert, generator, activate=activate)


def _grow(brain, decoder, ffn, level, interval, rank, family, generator, cancelled):
    if family == "basic":
        from .basic_brain_growth import grow_basic_nap_expert
        return grow_basic_nap_expert(decoder, ffn, level, interval=interval, rank=rank)
    if family == "ultra":
        from .ultra_native_growth import grow_ultra_nap_expert, _target
        with _target(decoder).quiescent_growth(cancelled=cancelled):
            return grow_ultra_nap_expert(decoder, ffn, level, interval=interval, rank=rank, cancelled=cancelled)
    from .standard_nap_memory import grow_standard_nap_expert
    return grow_standard_nap_expert(brain, decoder, ffn, level, interval, rank, generator)


class NapTemporaryCapacity:
    def __new__(cls, brain, leaves, interval, seed, cancelled):
        from .mini_native_linear import MiniNativeLinear
        if any(type(decoder.blocks[0].feed_forward.up) is MiniNativeLinear for _path, decoder in leaves):
            from .mini_nap_recycling import create_mini_nap_capacity
            return create_mini_nap_capacity(brain, leaves, interval, seed, cancelled)
        return super().__new__(cls)

    def __init__(self, brain, leaves, interval, seed, cancelled):
        self.brain, self.cancelled = brain, cancelled
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.slots, self.masked, self.recycled, self.transferred = [], False, False, False
        self.added_levels = self.added_experts = 0
        for path, decoder in leaves:
            family = _family(decoder)
            for ffn, block in enumerate(decoder.blocks):
                self._check()
                levels = block.feed_forward._modules.get("nap_levels")
                if levels is None:
                    # Omni integration default, not a paper hyperparameter.
                    rank = max(1, decoder.config.d_model // 8)
                    _grow(brain, decoder, ffn, 0, interval, rank, family, self.generator, cancelled)
                    levels = block.feed_forward.nap_levels
                    self.added_levels += 1
                    self.added_experts += 1
                index, level = len(levels) - 1, levels[-1]
                level._check_layout()
                active = level.active_indices()
                inactive = tuple(slot for slot in range(1, len(level.experts))
                    if slot not in active and slot in level.temporary_indices() and level.reset_count > 0)
                if inactive:
                    expert = inactive[0]
                    _reset(brain, decoder, ffn, index, expert, family, self.generator, activate=True)
                else:
                    expert = len(level.experts)
                    _grow(brain, decoder, ffn, index, level.interval, level.rank, family, self.generator, cancelled)
                    if len(level.experts) != expert + 1:
                        raise RuntimeError("Nap temporary ownership requires the exact fresh append frontier")
                    level.temporary_experts = tuple(sorted((*level.temporary_indices(), expert)))
                    self.added_experts += 1
                if expert < 1 or expert not in level.active_indices():
                    raise RuntimeError("Nap did not acquire genuine reusable temporary capacity")
                prefix = path + ".blocks." + str(ffn) + ".feed_forward.nap_levels." + str(index)
                self.slots.append((decoder, ffn, index, expert, family, level, prefix))

    def _check(self):
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("Nap stopped before its next temporary-contact effect")

    def targets(self):
        if self.masked or self.recycled:
            raise RuntimeError("Nap sender is no longer an active temporary learner")
        result = []
        for decoder, ffn, index, expert, _family_name, level, prefix in self.slots:
            if decoder.blocks[ffn].feed_forward.nap_levels[index] is not level or expert not in level.active_indices():
                raise RuntimeError("Nap temporary sender lost its exact issuing FFN")
            node = level.experts[expert]
            result.extend(((prefix + ".experts." + str(expert) + ".a", node.a),
                (prefix + ".experts." + str(expert) + ".b", node.b),
                (prefix + ".routes." + str(expert), level.routes[expert])))
        return tuple(sorted(result))

    @contextmanager
    def prospective_student(self):
        """Hide ONLY this invocation's sender while its frozen teacher teaches.

        No learned bytes are cleared before transfer. A failed transfer restores
        the original activation mask and leaves rollback to the RSI owner.
        """
        self.targets(); self._check()
        masks = tuple(level.active_experts for *_head, level, _prefix in self.slots)
        for _decoder, _ffn, _index, expert, _family_name, level, _prefix in self.slots:
            level.active_experts = tuple(value for value in level.active_indices() if value != expert)
        self.masked = True
        try:
            yield
        finally:
            if not self.recycled:
                for slot, mask in zip(self.slots, masks): slot[5].active_experts = mask
                self.masked = False

    def transfer_completed(self):
        if not self.masked or self.recycled:
            raise RuntimeError("Nap transfer completion lost its prospective-student scope")
        self.transferred = True

    def recycle(self):
        if not self.masked or self.recycled or not self.transferred:
            raise RuntimeError("Nap recycles its sender only after completed prospective-student transfer")
        records = []
        for decoder, ffn, index, expert, family, level, prefix in self.slots:
            self._check()
            if decoder.blocks[ffn].feed_forward.nap_levels[index] is not level:
                raise RuntimeError("Nap temporary capacity changed before recycling")
            result = _reset(self.brain, decoder, ffn, index, expert, family, self.generator, activate=False)
            records.append({"modulePath": prefix, "expert": expert, **result["record"]})
        self.recycled = True
        return {"completed": True, "temporaryExpertsReset": len(records), "records": records,
            "permanentBaseReset": False, "existingActiveExpertsReset": False,
            "capacityRetainedForReuse": True, "extraRetentionGate": False}


__all__ = ["NapTemporaryCapacity"]
