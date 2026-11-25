"""Optional verified-checkpoint identity, not authority over cached tensor data.

Only complete load/publication callers issue these process-private handles.
The durable binding names the already verified checkpoint; a cheap live epoch
must still match. A cache/JSON/pickle cannot issue or revive a handle. Derived
bytes additionally need their own installation-private authentication before
cross-process adoption. None of this freezes learning or hashes weight bytes.
"""
from __future__ import annotations

import hashlib
import json
import struct
import threading
import weakref


_KEY = object()
_LOCK = threading.RLock()
_ANCHORS = weakref.WeakKeyDictionary()
_RETIRED = []
_ENVELOPE = 1024 * 1024


def _release(lease):
    if lease is None: return
    try: lease.release()
    except Exception:
        with _LOCK:
            if not any(value is lease for value in _RETIRED): _RETIRED.append(lease)


def _reap():
    with _LOCK: leases = tuple(_RETIRED)
    for lease in leases:
        try: lease.release()
        except Exception: continue
        with _LOCK:
            _RETIRED[:] = [value for value in _RETIRED if value is not lease]


def _freeze(value, budget, depth=0):
    if depth > 32: raise ValueError("checkpoint epoch nesting is unsupported")
    budget[0] += 128
    if budget[0] > _ENVELOPE: raise ValueError("optional checkpoint epoch metadata is too large")
    if value is None: return ("none",)
    if type(value) is bool: return ("bool", value)
    if type(value) is int:
        budget[0] += (value.bit_length() + 7) // 8
        if budget[0] > _ENVELOPE: raise ValueError("optional checkpoint epoch metadata is too large")
        return ("int", value)
    if type(value) is str:
        budget[0] += len(value) * 4
        if budget[0] > _ENVELOPE: raise ValueError("optional checkpoint epoch metadata is too large")
        return ("str", value)
    if type(value) is float: return ("float64-bits", struct.pack("!d", value))
    if type(value) in (tuple, list):
        # Basic's exact canonical owner signature includes its operational
        # train/eval flag. That flag is not a learned checkpoint mutation;
        # runtime prefix claims still bind it independently. Normalize ONLY
        # this named, closed layout, not arbitrary booleans in neural state.
        if (type(value) is tuple and len(value) == 11
                and type(value[0]) is str and value[0] == "ultra-packed26-owner-v2"):
            if type(value[10]) is not bool:
                raise ValueError("Ultra checkpoint owner epoch layout is unsupported")
            value = (*value[:10], "checkpoint-operational-training-mode")
        elif (type(value) is tuple and len(value) == 9
                and type(value[0]) is str and value[0] == "basic-cpu-radix3-generation-v1"
                and type(value[7]) is tuple):
            owners = []
            for owner in value[7]:
                if type(owner) is not tuple or len(owner) != 9 or type(owner[7]) is not bool:
                    raise ValueError("Basic checkpoint owner epoch layout is unsupported")
                owners.append((*owner[:7], "checkpoint-operational-training-mode", owner[8]))
            value = (*value[:7], tuple(owners), value[8])
        return ("tuple" if type(value) is tuple else "list",
            tuple(_freeze(item, budget, depth + 1) for item in value))
    import torch
    if type(value) is torch.dtype: return ("dtype", str(value))
    if type(value) is torch.device: return ("device", str(value))
    raise ValueError("checkpoint epoch contains an opaque or tensor value")


def _epoch(brain):
    decoder = brain.decoder
    value = decoder._generation_signature(None, learned_only=True)
    if value is None: raise ValueError("checkpoint has no exact live parameter epoch")
    return id(decoder), _freeze(value, [0])


def _pointer_digest(value):
    if value is None: return None
    if type(value) is not dict: raise ValueError("checkpoint pointer is not canonical metadata")
    # Actual committed pointers only: never an arbitrary repr or tensor read.
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    encoded = data.encode("utf-8")
    if len(encoded) > 65536: raise ValueError("optional checkpoint pointer metadata is too large")
    return hashlib.sha256(encoded).hexdigest()


def _binding(brain):
    identifier = brain.brain_id
    if type(identifier) is not str or not identifier or len(identifier) > 512:
        raise ValueError("checkpoint anchor needs its real brain identity")
    mutable = getattr(brain, "mutable_state_manifest", None)
    pointer = mutable.get("pointer") if type(mutable) is dict and "pointer" in mutable else mutable
    if (type(pointer) is not dict or not any(type(pointer.get(name)) is str and pointer[name]
            for name in ("activeGeneration", "generation", "generationId"))):
        raise ValueError("checkpoint anchor has no complete committed neural pointer")
    memory = getattr(getattr(brain, "memory", None), "persistence_manifest", None)
    body = {"brainId": identifier, "neural": _pointer_digest(mutable),
        "memory": _pointer_digest(memory), "completeUltra": _pointer_digest(getattr(brain, "ultra_state_manifest", None)),
        "connected": _pointer_digest(getattr(brain, "_connected_graph_states", None))}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"format": "omni-verified-checkpoint-cache-binding", "version": 1,
        "brainId": identifier, "committedSourceSha256": digest}


class _Candidate:
    def __init__(self, key, brain, epoch, lease):
        if key is not _KEY: raise TypeError("checkpoint candidates have no serialized issuer")
        self.brain, self.epoch, self.lease = weakref.ref(brain), epoch, lease
        self.thread, self.closed = threading.get_ident(), False
    def close(self):
        if self.closed: return
        self.closed = True
        lease, self.lease, self.epoch = self.lease, None, None
        _release(lease)
    def __reduce_ex__(self, _protocol): raise TypeError("checkpoint cache custody is process-private")
    def __deepcopy__(self, _memo): return None
    def __del__(self):
        try: self.close()
        except Exception: pass


class _Anchor(_Candidate):
    def __init__(self, key, brain, epoch, lease, binding):
        super().__init__(key, brain, epoch, lease)
        self.binding = binding


def prepare_checkpoint_anchor(brain):
    """Before publication/caller tails; refusal cannot make a save fail."""
    lease = None
    try:
        _reap()
        lease = brain.resource_policy.reserve_ram(_ENVELOPE, "optional verified checkpoint cache identity")
        epoch = _epoch(brain)
        candidate = _Candidate(_KEY, brain, epoch, lease)
        lease = None
        return candidate
    except Exception:
        _release(lease)
        return None


def commit_checkpoint_anchor(brain, candidate):
    """Only a selected complete-root publication may call this once.

    Capture-before/compare-at-commit prevents an arbitrary publication tail
    from mutating parameters and accidentally blessing the old checkpoint.
    """
    if type(candidate) is not _Candidate or candidate.closed:
        return False
    try:
        if (candidate.brain() is not brain or candidate.thread != threading.get_ident()
                or candidate.epoch != _epoch(brain)):
            return False
        binding = _binding(brain)
        if candidate.epoch != _epoch(brain): return False
        anchor = _Anchor(_KEY, brain, candidate.epoch, candidate.lease, binding)
        candidate.lease = None
        with _LOCK:
            old = _ANCHORS.get(brain)
            _ANCHORS[brain] = anchor
        if old is not None: old.close()
        return True
    except Exception:
        return False
    finally:
        candidate.close()


def note_verified_checkpoint_load(brain):
    """Call after complete validated source/state/runtime installation only."""
    candidate = prepare_checkpoint_anchor(brain)
    return commit_checkpoint_anchor(brain, candidate)


def retire_checkpoint_anchor(brain):
    with _LOCK: anchor = _ANCHORS.pop(brain, None)
    if anchor is not None: anchor.close()


def current_checkpoint_anchor(brain, *, _delivery_only=False):
    with _LOCK: anchor = _ANCHORS.get(brain)
    if anchor is None or anchor.closed: return None
    try:
        if (anchor.brain() is brain and anchor.thread == threading.get_ident()
                and anchor.epoch == _epoch(brain) and anchor.binding == _binding(brain)):
            with _LOCK:
                if _ANCHORS.get(brain) is anchor: return anchor
    except InterruptedError:
        if _delivery_only:
            raise
    except Exception: pass
    if _delivery_only:
        # No anchor retirement/lease-release callback inside the final
        # delivery check. Ordinary anchor ownership still handles staleness.
        return None
    # A reentrant epoch check may have installed a newer anchor. Retire only
    # the stale capability actually inspected by this call.
    with _LOCK:
        if _ANCHORS.get(brain) is anchor: _ANCHORS.pop(brain, None)
    anchor.close()
    return None


def checkpoint_anchor_binding(brain, anchor):
    """Data only; matching hashes do not authenticate a derived cache file."""
    if type(anchor) is _Anchor and current_checkpoint_anchor(brain) is anchor:
        return dict(anchor.binding)
    return None
