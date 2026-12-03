"""Reset/reuse genuine installed Basic/Ultra Nap slots, never model substitutes.

The enclosing Nap coordinator owns its isolated candidate and keeps the
pre-transfer teacher until transfer, reset and ordinary fast update all pass.
These operations retain owner/container identities and reset real native
contacts plus native learning history. Inactive capacity remains allocated;
this is reusable capacity, not a claim that RAM or disk was freed.
"""
from __future__ import annotations

import hashlib
import json
import weakref

import torch
from torch import nn

from .nap_memory import NapMemoryLevel


_SAFE = (1 << 53) - 1
_KEY = object()
_RESET_GRANTS = weakref.WeakKeyDictionary()
_SLOT_RESETS = weakref.WeakKeyDictionary()


class NapNativeResetGrant:
    """Ephemeral actual-call provenance, never serialized authority."""
    def __init__(self, key):
        if key is not _KEY: raise TypeError("Nap reset grants are issued only by a completed native reset")


def _issue_reset_grant(decoder, feed_forward, level_index, expert_index, result):
    grant = NapNativeResetGrant(_KEY)
    level = result["level"]
    owners = result["a"], result["b"], result["route"]
    _RESET_GRANTS[grant] = (weakref.ref(decoder), feed_forward, level_index, expert_index,
        weakref.ref(level), weakref.ref(result["expert"]), tuple(weakref.ref(owner) for owner in owners),
        _sha(result["record"]))
    _SLOT_RESETS.setdefault(level, {})[expert_index] = weakref.ref(grant)
    result["resetGrant"] = grant
    return result


def require_native_nap_reset_grant(grant, decoder, feed_forward, level_index, expert_index):
    """Resolve only the current successful reset of this exact native slot."""
    issued = _RESET_GRANTS.get(grant) if type(grant) is NapNativeResetGrant else None
    if issued is None or issued[0]() is not decoder or issued[1:4] != (feed_forward, level_index, expert_index):
        raise TypeError("Nap reusable capacity lacks its actual native reset grant")
    _ffn, level, expert, route, _controls = _slot(decoder, feed_forward, level_index, expert_index, False)
    current = _SLOT_RESETS.get(level, {}).get(expert_index)
    owners = tuple(reference() for reference in issued[6])
    actual = tuple(getattr(module, "owner", module) for module in (expert.a, expert.b, route))
    if (issued[4]() is not level or issued[5]() is not expert or current is None or current() is not grant
            or any(owner is None for owner in owners) or actual != owners):
        raise RuntimeError("Nap reset grant was superseded or its original native owner slot changed")
    return owners


def _slot(decoder, feed_forward, level_index, expert_index, activate):
    if (type(feed_forward) is not int or not 0 <= feed_forward < len(decoder.blocks)
            or type(level_index) is not int or level_index < 0 or type(expert_index) is not int or expert_index < 1
            or type(activate) is not bool):
        raise ValueError("Nap native reset requires an existing temporary expert index >=1; permanent base 0 cannot reset")
    ffn = decoder.blocks[feed_forward].feed_forward
    levels = ffn._modules.get("nap_levels")
    if type(levels) is not nn.ModuleList or level_index >= len(levels) or type(levels[level_index]) is not NapMemoryLevel:
        raise ValueError("Nap native reset cannot invent a receiving-memory level")
    level = levels[level_index]; level._check_layout()
    if expert_index >= len(level.experts): raise ValueError("Nap native reset cannot invent a receiving expert")
    controls = level.active_indices(), level.observed_tokens, level.last_update_tokens, level.reset_count
    if (any(type(value) is not int or not 0 <= value <= _SAFE for value in controls[1:])
            or controls[2] > controls[1] or controls[3] == _SAFE):
        raise ValueError("Nap native reset has an invalid existing cadence frontier")
    expert, route = level.experts[expert_index], level.routes[expert_index]
    return ffn, level, expert, route, controls


def _activate(level, expert_index, controls, activate):
    if (level.active_indices(), level.observed_tokens, level.last_update_tokens, level.reset_count) != controls:
        raise RuntimeError("Nap receiving-memory controls changed during native reset")
    active = controls[0]
    level.active_experts = tuple(sorted(set(active) | {expert_index})) if activate else tuple(value for value in active if value != expert_index)
    level.reset_count = controls[3] + 1


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def reset_basic_nap_expert(decoder, feed_forward, level_index, expert_index, *, activate=False):
    from .basic_brain_growth import _target, _idle_operations
    from .basic_learning import basic_packed_online_step, _current_brain_operation
    from .basic_packed_owner import BasicPackedOwner
    brain, domain = _target(decoder)
    _idle_operations(decoder)
    if (_current_brain_operation(domain=domain) is not None or domain._learning_step is not None
            or domain._batch_snapshot is not None):
        raise RuntimeError("Basic Nap reset requires its fresh isolated candidate step, not another operation's immutable partition")
    ffn, level, expert, route, controls = _slot(decoder, feed_forward, level_index, expert_index, activate)
    owners = expert.a, expert.b, route
    if any(type(owner) is not BasicPackedOwner or domain._owners.get(owner.owner_id) is not owner for owner in owners):
        raise ValueError("Basic Nap reset requires the actual original registered plain-ternary owner triple")
    with domain.policy.reserve_ram(65536, "Basic Nap reset actual slot/RNG receipt"):
        before = tuple((owner.owner_id, owner.mutation_epoch, owner._digests()) for owner in owners)
        rng = hashlib.sha256(domain._rng_state().numpy().tobytes()).hexdigest()
        with basic_packed_online_step((domain._root,), learning_rate=0.) as step:
            step.reset_contact_owners(((expert.a, None), (expert.b, 0), (route, 0)))
        _activate(level, expert_index, controls, activate)
        after = tuple((owner.owner_id, owner.mutation_epoch, owner._digests()) for owner in owners)
        record = {"format": "omni-basic-nap-reset", "version": 1, "feedForward": feed_forward,
            "level": level_index, "expert": expert_index, "active": activate,
            "constructor": "fresh-original-plain-ternary-distribution-zero-B-and-route",
            "constructorRngBeforeSha256": rng,
            "constructorRngAfterSha256": hashlib.sha256(domain._rng_state().numpy().tobytes()).hexdigest(),
            "stateBeforeSha256": _sha(before), "stateAfterSha256": _sha(after),
            "ownerEpochsBefore": [row[1] for row in before], "ownerEpochsAfter": [row[1] for row in after],
            "resetCount": level.reset_count, "fpWeightMaster": False,
            "temporaryExpert": expert_index in level.temporary_indices()}
    return _issue_reset_grant(decoder, feed_forward, level_index, expert_index,
        {"a": expert.a, "b": expert.b, "route": route, "expert": expert,
        "level": level, "feedForward": ffn, "record": record})


def reset_ultra_nap_expert(decoder, feed_forward, level_index, expert_index, *, activate=False):
    from .ultra_native_growth import _target, _operation_arms
    from .ultra_torch import UltraTorchMatrixOwner
    from .ultra_torch_ops import UltraLearningTransaction
    domain = _target(decoder); _operation_arms(decoder)
    ffn, level, expert, route, controls = _slot(decoder, feed_forward, level_index, expert_index, activate)
    owners = tuple(getattr(module, "owner", None) for module in (expert.a, expert.b, route))
    if (any(type(owner) is not UltraTorchMatrixOwner or owner not in domain.lifetime.owners for owner in owners)
            or len(set(owners)) != 3):
        raise ValueError("Ultra Nap reset requires its actual original registered native26 owner triple")
    with domain.execution_write(kind="learning"):
        domain._current()
        lease = domain.resources.acquire(65536, "Ultra Nap reset actual slot/RNG receipt")
        transaction = UltraLearningTransaction(owners)
        before_rng, original_generator, original_mask = None, domain.generator, level.active_experts
        committed, result = False, None
        try:
            before_rng = original_generator.get_state().clone()
            generator = torch.Generator(device="cpu"); generator.set_state(before_rng)
            before = tuple((owner.owner_id, owner._epoch, owner.revision, owner.matrix.identity()) for owner in owners)
            transaction.begin()
            with transaction._phase_all("nap-native-contact-reset") as capabilities:
                for owner, zero in zip(owners, (False, True, True)):
                    owner._reset_nap_contacts_in_phase(generator, zero=zero, capability=capabilities[owner])
            if domain.generator is not original_generator or not torch.equal(original_generator.get_state(), before_rng):
                raise RuntimeError("Ultra Nap reset changed its source RNG outside the private candidate")
            domain._current()
            _activate(level, expert_index, controls, activate)
            original_generator.set_state(generator.get_state())
            after = tuple((owner.owner_id, owner._epoch, owner.revision, owner.matrix.identity()) for owner in owners)
            record = {"format": "omni-ultra-nap-reset", "version": 1, "feedForward": feed_forward,
                "level": level_index, "expert": expert_index, "active": activate,
                "constructor": "fresh-original-native26-distribution-zero-B-and-route",
                "constructorRngBeforeSha256": hashlib.sha256(before_rng.numpy().tobytes()).hexdigest(),
                "constructorRngAfterSha256": hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest(),
                "stateBeforeSha256": _sha(before), "stateAfterSha256": _sha(after),
                "ownerEpochsBefore": [row[1] for row in before], "ownerEpochsAfter": [row[1] for row in after],
                "resetCount": level.reset_count, "fpWeightMaster": False,
                "temporaryExpert": expert_index in level.temporary_indices()}
            result = {"a": owners[0], "b": owners[1], "route": owners[2], "expert": expert,
                "level": level, "feedForward": ffn, "record": record}
            try: transaction.commit()
            except BaseException as error:
                if not transaction.active and getattr(error, "committed", False):
                    committed = True
                    result = _issue_reset_grant(decoder, feed_forward, level_index, expert_index, result)
                    error.napResetCommitted, error.nap_receipt = True, result
                raise
            committed = True
            return _issue_reset_grant(decoder, feed_forward, level_index, expert_index, result)
        except BaseException:
            try:
                if transaction.active: transaction.discard()
            finally:
                if not committed and before_rng is not None:
                    original_generator.set_state(before_rng)
                    level.active_experts, level.reset_count = original_mask, controls[3]
            raise
        finally:
            try: lease.release()
            except BaseException as error:
                if committed: error.napResetCommitted, error.nap_receipt = True, result
                raise


__all__ = ["reset_basic_nap_expert", "reset_ultra_nap_expert", "require_native_nap_reset_grant"]
