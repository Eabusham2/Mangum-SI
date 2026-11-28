"""Sparse, exact net movement of native Mini FP32 factor/scalar masters."""
from __future__ import annotations

import array
from hashlib import sha256
import math
import struct
from types import MethodType

import torch


ENCODING = "mini-littlebit-f32-master-stream-v1"
MASTER = "_mini_fp32_masters"
SCOPE = {"format": "mini-core-master-net-delta-v1", "modules": ["decoder", "memory_bridge", "idea_adapter", "liquid"],
         "packedUnit": "not-counted-separately", "floatingUnit": "native-fp32-factor-and-vector-master-value",
         "substrateDeltaMeasured": False, "includesVsaVectors": False, "includesSparseEdges": False}


def normalize_roots(roots):
    """Resolve the controller's exact borrowed methods, not arbitrary callables."""
    if all(callable(getattr(root, "named_modules", None)) for _, root in roots):
        return roots
    from .mini_connected_cortex import MiniConnectedCortex
    from .mini_connected_decoder import MiniConnectedDecoder

    if tuple(name for name, _ in roots) != tuple(SCOPE["modules"]) or type(roots[0][1]) is not MiniConnectedDecoder:
        raise ValueError("parameter diagnostics require actual registered modules or the issued Mini cortex")
    decoder = roots[0][1]
    bridge = roots[1][1]
    cortex = bridge.__self__ if type(bridge) is MethodType else None
    if (type(cortex) is not MiniConnectedCortex or cortex._decoder() is not decoder
            or any(type(method) is not MethodType or method.__self__ is not cortex
                   or method.__func__ is not getattr(MiniConnectedCortex, name) for name, method in roots[1:])):
        raise ValueError("Mini parameter diagnostics cannot borrow a foreign cortical facade")
    cortex._require()
    # Each original regional bridge, adapter and liquid controller is
    # already a registered child of this exact decoder.
    return (roots[0],)


def _master_sha(owner):
    return owner._publication.digests[tuple(owner._sizes).index(MASTER)]


def mini_inventory(roots, *, include_state, resource_policy):
    # Existing Mini slow-rollback snapshots retain their original state
    # codec and native publication beforeimage. This diagnostic is separate.
    if include_state:
        return None
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector

    types = (MiniPagedProjection, MiniPagedVector)
    result, seen, mini = {}, set(), False
    for prefix, root in roots:
        for path, owner in root.named_modules():
            if type(owner) not in types or id(owner) in seen:
                continue
            seen.add(id(owner))
            mini = True
            # Regional router and associative owners may be reachable via
            # the joined module graph; neither edge nor VSA state is a core
            # baseline. Do not assign an implicit zero to a new such owner.
            if owner._name.startswith(("router.", "memory.")):
                continue
            pager = owner._pager
            with pager._lock:
                record = pager._owners.get(owner)
                value = owner._buffers.get(MASTER)
                size = owner._sizes[MASTER]
                if (owner._native_core_pager is not pager or pager._closed or owner._policy is not resource_policy
                        or pager.shared_resource_policy is not resource_policy or record is None or record.name != owner._name
                        or not record.loaded or owner._publication is None or owner._poisoned
                        or size < 4 or size % 4 or type(value) is not torch.Tensor or value.device.type != "cpu"
                        or value.dtype is not torch.uint8 or tuple(value.shape) != (size,) or not value.is_contiguous()):
                    raise ValueError("Mini diagnostics lost an original loaded native master stream")
                key = prefix + ("." + path if path else "") + "." + MASTER
                if key in result:
                    raise ValueError("Mini parameter diagnostic owner path is duplicated")
                result[key] = {"kind": "packed", "key": key, "module": owner, "name": MASTER,
                               "shape": (size,), "elements": size, "structural_state": True,
                               "mini_encoding": ENCODING, "mini_original_sha256": _master_sha(owner)}
    if not mini:
        return None
    if not result:
        raise ValueError("Mini parameter diagnostics need actual core owners")
    for _, root in roots:
        if any(True for _ in root.named_parameters()) or any(
                type(module) not in types and callable(getattr(module, "authoritative_packed_tensors", None))
                and any(True for _ in module.authoritative_packed_tensors()) for module in root.modules()):
            raise ValueError("Mini parameter diagnostics cannot silently omit a foreign learned owner")
    return result


def capture_group(journal, members):
    """Use the group's existing authenticated original, without another copy."""
    from .parameter_diagnostics import BLOCK_BYTES

    for member in members:
        item = journal.by_module.get((id(member.owner), MASTER))
        if item is None or item.get("mini_encoding") != ENCODING:
            continue
        before, proposed = memoryview(member.before[MASTER]), memoryview(member.candidate[MASTER])
        if len(before) != item["elements"] or len(proposed) != len(before):
            raise ValueError("Mini parameter diagnostic master write changed its actual extent")
        for start in range(0, len(before), BLOCK_BYTES):
            previous, next_value = before[start:start + BLOCK_BYTES], proposed[start:start + BLOCK_BYTES]
            if previous != next_value:
                journal.reserve_ram(len(previous) * 192 + 131072)
                journal._record_first_original(item, start // BLOCK_BYTES,
                    ((index, original) for index, original in enumerate(previous) if original != next_value[index]))


def register_mini_expert_birth(decoder, attachment):
    """Enroll a complete issued cohort's actual F32 birth before later learning."""
    from .mini_decoder_growth import mini_expert_attachments
    from .parameter_diagnostics import ParameterDeltaJournal, _OBSERVERS

    attached = mini_expert_attachments(decoder)
    if not attached or attached[-1] is not attachment:
        raise RuntimeError("Mini diagnostic birth needs the actual newly issued expert")
    owners = {owner for _, _, owner in attachment.views}
    if len(owners) != 4 or any(owner.revision != 0 for owner in owners):
        raise RuntimeError("Mini diagnostic birth cannot reuse an already learned expert")
    pending = []
    for journal in _OBSERVERS.get():
        if (type(journal) is not ParameterDeltaJournal or not getattr(journal, "_mini_native", False)
                or not any(root is decoder for _, root in journal.roots)):
            continue
        journal.reserve_ram(65536 + 4096 * len(owners))
        current = journal.inventory()
        new = {key: item for key, item in current.items() if item["module"] in owners}
        if (journal.closed or len(new) != len(owners) or set(new).intersection(journal.original)
                or set(current) != set(journal.original).union(new)
                or any((id(item["module"]), MASTER) in journal.by_module for item in new.values())):
            raise RuntimeError("Mini diagnostic birth has a stale or untyped owner census")
        pending.append((journal, new))
    try:
        for journal, new in pending:
            journal._mini_expert_births = getattr(journal, "_mini_expert_births", {})
            journal._mini_expert_births[id(attachment)] = new
            journal.original.update(new)
            journal.by_module.update(((id(item["module"]), MASTER), item) for item in new.values())
    except BaseException:
        # No sparse rows can exist for this cohort before its first update.
        for journal, new in pending:
            getattr(journal, "_mini_expert_births", {}).pop(id(attachment), None)
            for key, item in new.items():
                if journal.original.get(key) is item:
                    del journal.original[key]
                if journal.by_module.get((id(item["module"]), MASTER)) is item:
                    del journal.by_module[(id(item["module"]), MASTER)]
        raise


def forget_unpublished_mini_expert_birth(attachment):
    """Original slow rollback may forget an untouched tentative birth only."""
    from .parameter_diagnostics import ParameterDeltaJournal, _OBSERVERS

    pending = []
    for journal in _OBSERVERS.get():
        if type(journal) is not ParameterDeltaJournal or not getattr(journal, "_mini_native", False):
            continue
        births = getattr(journal, "_mini_expert_births", {})
        entries = births.get(id(attachment))
        if entries is None:
            continue
        if (journal.closed or any(journal.original.get(key) is not item
                or journal.by_module.get((id(item["module"]), MASTER)) is not item
                or next(journal._rows(key), None) is not None for key, item in entries.items())):
            raise RuntimeError("Mini diagnostic rollback cannot forget a learned or changed expert birth")
        pending.append((journal, births, entries))
    for journal, births, entries in pending:
        del births[id(attachment)]
        for key, item in entries.items():
            del journal.original[key]
            del journal.by_module[(id(item["module"]), MASTER)]


def mini_delta_norm(journal):
    from .mini_paged_owner import _bytes_view
    from .native_core_paging import release_native_tensor_chunk
    from .parameter_diagnostics import BLOCK_BYTES

    current = journal.inventory()
    if set(current) != set(journal.original):
        raise RuntimeError("Mini parameter diagnostic core owner topology changed")
    journal.reserve_ram(131072 + BLOCK_BYTES * 48)
    total = 0.0
    for key, original in journal.original.items():
        item, owner = current[key], original["module"]
        if item["module"] is not owner or item["shape"] != original["shape"]:
            raise RuntimeError("Mini parameter diagnostic master owner changed")
        pager = owner._pager
        with owner._exclusive(pager), owner._pin(pager) as pin:
            tensor = dict(pin.buffers)[MASTER]
            raw = _bytes_view(tensor)
            rows = iter(journal._rows(key))
            row = next(rows, None)
            before_digest = sha256() if row is not None else None
            current_digest = sha256()
            for block, start in enumerate(range(0, len(raw), BLOCK_BYTES)):
                data = raw[start:start + BLOCK_BYTES]
                current_digest.update(data)
                baseline = data
                if row is not None and row[0] == block:
                    _, encoded, codes = row
                    positions = array.array("H")
                    positions.frombytes(encoded)
                    baseline = bytearray(data)
                    for i, value in zip(positions, codes, strict=True):
                        baseline[i] = value
                    # A byte edit can be any part of one F32 coefficient:
                    # read the full before/after coefficient only once.
                    for offset in sorted({position // 4 * 4 for position in positions}):
                        before = struct.unpack_from("<f", baseline, offset)[0]
                        after = struct.unpack_from("<f", data, offset)[0]
                        if not math.isfinite(before) or not math.isfinite(after):
                            raise ValueError("Mini parameter diagnostic master contains a non-finite value")
                        total += (after - before) ** 2
                    row = next(rows, None)
                if before_digest is not None:
                    before_digest.update(baseline)
                release_native_tensor_chunk(tensor, start, len(data))
            pin.require()
            current_sha = current_digest.hexdigest()
            if current_sha != _master_sha(owner):
                raise RuntimeError("Mini parameter diagnostics observed an unauthenticated master stream")
            original_sha = current_sha if before_digest is None else before_digest.hexdigest()
            if row is not None or original_sha != original["mini_original_sha256"]:
                raise RuntimeError("Mini parameter diagnostics observed an unjournaled native master write")
    return math.sqrt(total)
