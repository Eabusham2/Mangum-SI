"""Bounded learned-byte fingerprints for explicit native Ultra projections.

Tensor-only diagnostics cannot observe these byte authorities. This protocol
hashes actual packed signs/strengths/resistance and distinct logical parallel
contacts, not dummy tensors, autograd triggers, eligibility or revision counters.
Resident and paged storage produce the same digest for the same learned state.
Other learned authority families require their own exact typed adapter; they
are never silently omitted from an apparently complete checksum.
"""
from __future__ import annotations

from array import array
from contextlib import ExitStack
import hashlib
import struct

import torch
from torch import nn

from .ultra_connections import UltraConnectionMatrix
from .ultra_paged_connections import UltraPagedConnectionMatrix
from .ultra_native_runtime import REGISTRY_ATTRIBUTE, _registry_read
from .ultra_torch import UltraTorchMatrixOwner


FORMAT = "omni-ultra-projection-learned-fingerprint-v1"
NATIVE_FORMAT = "omni-ultra-native-learned-fingerprint-v2"
RECURRENCE_REGISTRY = "_ultra_native_recurrence_registry"
CORTICAL_REGISTRY = "_ultra_native_cortical_registry"
SUBSTRATE_REGISTRY = "_ultra_native_substrate_registry"
_OTHER_REGISTRIES = ("_ultra_native_recurrence_registry", "_ultra_native_substrate_registry",
                     "_ultra_native_cortical_registry")
_OTHER_MARKERS = ("_ultra_native_recurrence", "_ultra_native_substrate", "_ultra_native_cortical_owner",
                  "_ultra_cortical_authority")
_ROLES = (("signs", 2), ("strengths", 5), ("resistance", 4))


class UltraFingerprintError(ValueError): pass


def _direct_substrates(module):
    from .ultra_substrate import UltraNeuralSubstrate
    result = {}
    for name, value in vars(module).items():
        if name in (REGISTRY_ATTRIBUTE, RECURRENCE_REGISTRY, CORTICAL_REGISTRY, SUBSTRATE_REGISTRY,
                    "_ultra_native_registry_domain"):
            continue
        if isinstance(value, UltraNeuralSubstrate) or getattr(value, "_ultra_native_substrate", False) is True:
            if type(value) is not UltraNeuralSubstrate:
                raise UltraFingerprintError("learned substrate needs an exact canonical owner")
            result[id(value)] = value
    return tuple(result.values())


def _substrates_below(root):
    from .ultra_substrate import UltraNeuralSubstrate
    if type(root) is UltraNeuralSubstrate: return (root,)
    return tuple({id(owner): owner for module in root.modules() for owner in _direct_substrates(module)}.values())


def _declared(roots, include_recurrence):
    from .ultra_torch_cortex import UltraCorticalControlOwner
    from .ultra_substrate import UltraNeuralSubstrate
    owners, recurrences, controls, substrates = {}, {}, {}, {}
    for root in roots:
        if type(root) is UltraNeuralSubstrate:
            if not include_recurrence:
                raise UltraFingerprintError("nonprojection learned state needs an explicit complete fingerprint adapter")
            substrates[id(root)] = root
            continue
        registry = root.__dict__.get(REGISTRY_ATTRIBUTE)
        if registry is None and REGISTRY_ATTRIBUTE not in root.__dict__ and include_recurrence:
            registry = ()
        elif type(registry) is not tuple or not registry or any(type(item) is not UltraTorchMatrixOwner for item in registry):
            raise UltraFingerprintError("packed learned checksum requires every root's exact nonempty registry")
        if len({id(item) for item in registry}) != len(registry):
            raise UltraFingerprintError("packed learned checksum registry duplicates an authority")
        owners.update((id(item), item) for item in registry)
        if RECURRENCE_REGISTRY in root.__dict__:
            if not include_recurrence:
                raise UltraFingerprintError("nonprojection learned state needs an explicit complete fingerprint adapter")
            from .ultra_spiking import UltraSTDPSynapses
            recurrent = root.__dict__[RECURRENCE_REGISTRY]
            if (type(recurrent) is not tuple or not recurrent or
                    any(type(item) is not UltraSTDPSynapses for item in recurrent) or
                    len({id(item) for item in recurrent}) != len(recurrent)):
                raise UltraFingerprintError("learned recurrence registry is not an exact canonical tuple")
            recurrences.update((id(item), item) for item in recurrent)
        if CORTICAL_REGISTRY in root.__dict__:
            if not include_recurrence:
                raise UltraFingerprintError("nonprojection learned state needs an explicit complete fingerprint adapter")
            cortical = root.__dict__[CORTICAL_REGISTRY]
            if (type(cortical) is not tuple or not cortical or
                    any(type(item) is not UltraCorticalControlOwner for item in cortical) or
                    len({id(item) for item in cortical}) != len(cortical)):
                raise UltraFingerprintError("learned cortical registry is not an exact canonical tuple")
            controls.update((id(item), item) for item in cortical)
        if SUBSTRATE_REGISTRY in root.__dict__:
            if not include_recurrence:
                raise UltraFingerprintError("nonprojection learned state needs an explicit complete fingerprint adapter")
            memory = root.__dict__[SUBSTRATE_REGISTRY]
            if (type(memory) is not tuple or not memory or
                    any(type(item) is not UltraNeuralSubstrate for item in memory) or
                    len({id(item) for item in memory}) != len(memory)):
                raise UltraFingerprintError("learned substrate registry is not an exact canonical tuple")
            substrates.update((id(item), item) for item in memory)
        if not registry and not any(key in root.__dict__ for key in (RECURRENCE_REGISTRY, CORTICAL_REGISTRY, SUBSTRATE_REGISTRY)):
            raise UltraFingerprintError("packed learned checksum root has no exact learned registry")
    combined = (*owners.values(), *recurrences.values(), *controls.values(), *substrates.values())
    from .ultra_connected_ownership import scope_for_roots, stable_identity
    scope = scope_for_roots(roots)
    if len({stable_identity(scope, owner) for owner in combined}) != len(combined):
        raise UltraFingerprintError("packed learned checksum repeats a stable owner identity")
    return tuple(owners.values()), tuple(recurrences.values()), tuple(controls.values()), tuple(substrates.values())


def _scan(roots, declared, recurrences, controls, substrates, budget):
    from .ultra_torch_cortex import UltraCorticalControlOwner
    from .ultra_substrate import UltraNeuralSubstrate
    visited, visiting, authorities, recurrent, cortical, edges = set(), set(), [], [], [], []
    known_recurrence = {id(item) for item in recurrences}
    known_controls = {id(item) for item in controls}
    memory, known_substrates = {}, {id(item) for item in substrates}
    estimate = 8192
    def walk(module):
        nonlocal estimate
        if id(module) in visiting: raise UltraFingerprintError("learned checksum module closure is cyclic")
        if id(module) in visited: return
        estimate += 768 + sum(96 + len(name.encode("utf-8")) * 4 for name in module._modules)
        if estimate > budget: raise UltraFingerprintError("learned checksum metadata exceeds admitted closure budget")
        visited.add(id(module)); visiting.add(id(module))
        children = tuple((name, child) for name, child in module._modules.items() if child is not None)
        edges.append((id(module), tuple((name, id(child)) for name, child in children)))
        unsupported_registries = tuple(key for key in _OTHER_REGISTRIES
            if (key != RECURRENCE_REGISTRY or not recurrences) and (key != CORTICAL_REGISTRY or not controls) and
               (key != SUBSTRATE_REGISTRY or not substrates))
        unsupported_markers = tuple(key for key in _OTHER_MARKERS
            if (key != "_ultra_native_recurrence" or id(module) not in known_recurrence) and
               (key != "_ultra_cortical_authority" or id(module) not in known_controls))
        if (any(key in module.__dict__ for key in unsupported_registries) or
                any(getattr(module, key, False) for key in unsupported_markers)):
            raise UltraFingerprintError("nonprojection learned state needs an explicit complete fingerprint adapter")
        if any(value is not None for value in module._parameters.values()):
            raise UltraFingerprintError("mixed dense learned parameters cannot be omitted from packed checksum")
        if (id(module) not in known_recurrence and
                (getattr(module, "ternary_eligible", False) or callable(getattr(module, "authoritative_packed_tensors", None)))):
            raise UltraFingerprintError("mixed legacy packed authority cannot be omitted from checksum")
        tensors = dict(module._buffers)
        tensors.update((key, value) for key, value in vars(module).items() if isinstance(value, torch.Tensor))
        if type(module) in (UltraTorchMatrixOwner, UltraCorticalControlOwner):
            if type(module) is UltraTorchMatrixOwner: authorities.append(module)
            elif id(module) in known_controls: cortical.append(module)
            else: raise UltraFingerprintError("unregistered learned cortical control owner")
            if any(name != "_autograd_trigger" or value.numel() != 1 or value.is_complex()
                   for name, value in tensors.items() if value is not None):
                raise UltraFingerprintError("packed owner contains an unaccounted tensor shadow")
        elif isinstance(module, UltraTorchMatrixOwner):
            raise UltraFingerprintError("packed owner subclass has no exact learned checksum protocol")
        elif id(module) in known_recurrence:
            recurrent.append(module)
        elif any(value is not None and value.requires_grad for value in tensors.values()):
            raise UltraFingerprintError("unregistered learned activity/master buffer cannot be omitted from checksum")
        direct = _direct_substrates(module)
        if direct:
            estimate += len(direct) * 1024
            if estimate > budget: raise UltraFingerprintError("learned checksum metadata exceeds admitted closure budget")
            memory.update((id(item), item) for item in direct)
            edges.append((id(module), tuple(("substrate", id(owner)) for owner in direct)))
        for _name, child in children: walk(child)
        visiting.remove(id(module))
    for root in roots:
        if type(root) is UltraNeuralSubstrate:
            memory[id(root)] = root
            continue
        # Check each root's closure, not just the union: an incomplete child
        # registry must not hide behind a complete unrelated parent registry.
        actual = {id(item) for item in root.modules() if isinstance(item, UltraTorchMatrixOwner)}
        if actual != {id(item) for item in root.__dict__.get(REGISTRY_ATTRIBUTE, ())}:
            raise UltraFingerprintError("learned checksum registry differs from actual descendants")
        actual_recurrent = {id(item) for item in root.modules() if getattr(item, "_ultra_native_recurrence", False)}
        if actual_recurrent != {id(item) for item in root.__dict__.get(RECURRENCE_REGISTRY, ())}:
            raise UltraFingerprintError("learned recurrence registry differs from actual descendants")
        actual_controls = {id(item) for item in root.modules() if getattr(item, "_ultra_cortical_authority", False)}
        if actual_controls != {id(item) for item in root.__dict__.get(CORTICAL_REGISTRY, ())}:
            raise UltraFingerprintError("learned cortical registry differs from actual descendants")
        if {id(item) for item in _substrates_below(root)} != {id(item) for item in root.__dict__.get(SUBSTRATE_REGISTRY, ())}:
            raise UltraFingerprintError("learned substrate registry differs from actual descendants")
        walk(root)
    if {id(item) for item in authorities} != {id(item) for item in declared}:
        raise UltraFingerprintError("learned checksum authority closure changed")
    if {id(item) for item in recurrent} != known_recurrence:
        raise UltraFingerprintError("learned recurrence closure changed")
    if {id(item) for item in cortical} != known_controls:
        raise UltraFingerprintError("learned cortical closure changed")
    if set(memory) != known_substrates:
        raise UltraFingerprintError("learned substrate closure changed")
    return tuple(authorities), tuple(recurrent), tuple(cortical), tuple(memory.values()), tuple(edges)


def _cortical_guard(owner, chunk_bytes):
    """Detect unsupported direct array writes without copying control arrays.

    Control revision alone cannot detect a callback changing a mutable code or
    remainder array in place. Remainders do not enter the learned digest, but
    they must remain unchanged during this collective read just like codes.
    """
    from .ultra_torch_cortex import CORTICAL_ROLES, CONTROL_NAMES, dynamics
    digest = hashlib.sha256()
    for field, typecode, itemsize, limit in (("codes", "b", 1, 26), ("remainders", "h", 2, dynamics._UPDATE_SCALE - 1)):
        values = getattr(owner, field)
        if type(values) is not dict or set(values) != set(CORTICAL_ROLES):
            raise UltraFingerprintError("learned cortical control roles differ")
        for role in CORTICAL_ROLES:
            families = values[role]
            if type(families) is not dict or set(families) != set(CONTROL_NAMES):
                raise UltraFingerprintError("learned cortical control families differ")
            for name in CONTROL_NAMES:
                vector = families[name]
                if (type(vector) is not array or vector.typecode != typecode or vector.itemsize != itemsize or
                        len(vector) != owner.width or any(not -limit <= item <= limit for item in vector)):
                    raise UltraFingerprintError("learned cortical control code geometry/range differs")
                view = memoryview(vector).cast("B")
                for start in range(0, len(view), chunk_bytes): digest.update(view[start:start + chunk_bytes])
    return (owner.generation_signature(), owner.width, owner.seed, owner.learning_rate,
            tuple((name, id(value), value._version) for name, value in owner._buffers.items() if value is not None),
            digest.digest())


def _retire_scratch(owner, lease, checksum, size, capability):
    if type(owner) is UltraTorchMatrixOwner:
        owner._retire(lease, checksum, size, capability=capability, committed=False)
    else:
        # Exact owner-specific queues retain failed cleanup while the collective
        # phase is still held; invoking the public retire method here would try
        # to reenter that phase.
        from .ultra_torch_cortex import UltraCorticalControlOwner
        if type(owner) is UltraCorticalControlOwner:
            owner._queue(lease, checksum, size)
            owner._cleanup(committed=False)
        else:
            from .ultra_substrate import UltraNeuralSubstrate
            if type(owner) is UltraNeuralSubstrate:
                owner._retire_parameter_reservation(lease)
            else:
                from .ultra_spiking import _Retired
                owner._retired.append(_Retired(lease))
                owner._cleanup(False)


def _matrix_records(matrix):
    if type(matrix) not in (UltraConnectionMatrix, UltraPagedConnectionMatrix):
        raise UltraFingerprintError("learned checksum matrix codec is not explicitly supported")
    yield struct.pack("<QQ", matrix.rows, matrix.columns)
    for role, bits in _ROLES:
        size = matrix.rows * ((matrix.columns * bits + 7) // 8)
        yield struct.pack("<BQ", bits, size)
        if type(matrix) is UltraPagedConnectionMatrix:
            yield from matrix._streams[role].chunks()
        else:
            yield memoryview(getattr(matrix, role))
    yield struct.pack("<Q", len(matrix.parallel))
    for contact in matrix.parallel.iter_contacts():
        # Tombstone slots are not extra learned contacts. Their independent
        # live identities/endpoints remain exact across resident/page storage.
        yield struct.pack("<QQQbBB", contact.contact_id, contact.row, contact.column,
            contact.sign, contact.strength, contact.resistance)


def _observation_signature(owner, capability):
    from .ultra_substrate import UltraNeuralSubstrate
    return owner._parameter_signature(capability) if type(owner) is UltraNeuralSubstrate else owner.generation_signature()


def _checksum(roots, *, chunk_bytes=65536, reserve=None, on_chunk=None,
              metadata_budget_bytes=None, include_recurrence=False, _held_sources=None, _excluded_projections=()):
    """Hash one frozen explicit projection closure without copying full weights.

    ``reserve`` is the existing optional per-chunk preflight checker. Actual
    transient scratch/metadata also acquire a retained owner resource lease;
    a failed release remains on that owner for explicit retry. Process IDs,
    owner namespaces and storage layout do not enter the learned digest.
    """
    if type(chunk_bytes) is not int or not 1 <= chunk_bytes <= 1024 * 1024:
        raise UltraFingerprintError("learned checksum chunk must be one byte through one MiB")
    if any(callback is not None and not callable(callback) for callback in (reserve, on_chunk)):
        raise TypeError("learned checksum callbacks must be callable")
    roots = tuple(roots)
    from .ultra_substrate import UltraNeuralSubstrate
    if not roots or any(not isinstance(root, nn.Module) and type(root) is not UltraNeuralSubstrate for root in roots):
        raise UltraFingerprintError("learned checksum roots must be actual native modules or exact Ultra substrates")
    roots = tuple({id(root): root for root in roots}.values())
    from .ultra_torch_cortex import UltraCorticalControlOwner
    declared, recurrences, controls, substrates = _declared(roots, include_recurrence)
    if (type(_excluded_projections) is not tuple or len({id(owner) for owner in _excluded_projections}) != len(_excluded_projections)
            or any(type(owner) is not UltraTorchMatrixOwner or owner not in declared for owner in _excluded_projections)):
        raise UltraFingerprintError("projection exclusions require distinct actual owners in this complete registered source")
    excluded = frozenset(_excluded_projections)
    all_owners = (*declared, *recurrences, *controls, *substrates)
    if metadata_budget_bytes is None: metadata_budget_bytes = 32768 + len(all_owners) * 8192
    if type(metadata_budget_bytes) is not int or not 8192 <= metadata_budget_bytes <= (1 << 53) - 1:
        raise UltraFingerprintError("learned checksum metadata budget is invalid")
    # Cortical waves take projection locks before the compact control lock.
    # Honor that family order even when private stable names sort differently.
    ordered = (*sorted((*declared, *recurrences), key=lambda owner: (owner.owner_id, id(owner))),
               *sorted(controls, key=lambda owner: (owner.owner_id, id(owner))),
               *sorted(substrates, key=lambda owner: (owner.owner_id, id(owner))))
    borrowed = None
    if _held_sources is not None:
        from .ultra_held_fingerprint import UltraHeldFingerprintSources
        if type(_held_sources) is not UltraHeldFingerprintSources:
            raise UltraFingerprintError("learned fingerprint reuse requires its exact held checkpoint source proof")
        borrowed = _held_sources.capabilities(ordered)
    with ExitStack() as locks:
        for owner in ordered: locks.enter_context(owner._lock)
        for owner in (() if borrowed is not None else ordered):
            if type(owner) is UltraTorchMatrixOwner:
                owner._open()
                if owner._mutation_phase is not None or owner.pending_retirements:
                    raise UltraFingerprintError("learned checksum requires a quiescent canonical owner boundary")
            elif type(owner) is UltraCorticalControlOwner:
                if (owner._closed or owner._mutation_phase is not None or owner._active_wave is not None or
                        owner._readers or owner.pending_retirements):
                    raise UltraFingerprintError("learned checksum requires a quiescent cortical owner boundary")
            elif owner._closed or owner._busy or owner._retired:
                raise UltraFingerprintError("learned checksum requires a quiescent recurrent owner boundary")
        with ExitStack() as phases:
            capabilities = borrowed if borrowed is not None else {id(owner): phases.enter_context(owner._mutation("learned-byte-fingerprint")
                if type(owner) is UltraTorchMatrixOwner else owner._learned_phase()) for owner in ordered}
            transfer = max([chunk_bytes] + [matrix.pool.page_bytes for owner in ordered
                if type(owner) is UltraTorchMatrixOwner
                for matrix in (owner.matrix, owner.bias_matrix) if type(matrix) is UltraPagedConnectionMatrix]
                + [max(64, owner.pool.page_bytes if owner.pool else 0) for owner in recurrences]
                + [owner.pool.page_bytes for owner in substrates if owner.pool is not None]
                + ([64] if controls else []))
            size = metadata_budget_bytes + transfer * 3 + sum(8192 + len(owner._blocks) * 1024 for owner in recurrences)
            first, lease, digest_value = all_owners[0], None, None
            admission_signatures = tuple(_observation_signature(owner, capabilities[id(owner)]) for owner in all_owners)
            admission_controls = tuple(_cortical_guard(owner, chunk_bytes) for owner in controls)
            try:
                lease = first.resources.acquire(size, "Ultra learned checksum metadata and bounded transfer")
                if (tuple(_observation_signature(owner, capabilities[id(owner)]) for owner in all_owners) != admission_signatures or
                        tuple(_cortical_guard(owner, chunk_bytes) for owner in controls) != admission_controls):
                    raise UltraFingerprintError("learned checksum source changed during admission")
                with ExitStack() as domains:
                    for root in roots: domains.enter_context(_registry_read(root))
                    authorities, recurrent, cortical, memory, edges = _scan(roots, declared, recurrences, controls, substrates, metadata_budget_bytes)
                    observed = (*authorities, *recurrent, *cortical, *memory)
                    before = tuple(_observation_signature(owner, capabilities[id(owner)]) for owner in observed)
                    control_guards = tuple(_cortical_guard(owner, chunk_bytes) for owner in cortical)
                    format = ("omni-ultra-native-unselected-fingerprint-v1" if excluded else NATIVE_FORMAT if include_recurrence else FORMAT)
                    digest = hashlib.sha256((format + "\0").encode("ascii"))
                    if excluded:
                        from .ultra_connected_ownership import encoded_identity, scope_for_roots
                        scope = scope_for_roots(roots)
                        digest.update(struct.pack("<Q", len(excluded)))
                        for identity in sorted(encoded_identity(scope, owner) for owner in excluded):
                            encoded = identity.encode("utf-8")
                            digest.update(struct.pack("<Q", len(encoded))); digest.update(encoded)
                    digest.update(struct.pack("<Q", sum(owner not in excluded for owner in authorities)))
                    for owner in authorities:
                        if owner in excluded: continue
                        digest.update(b"owner\0")
                        for matrix in (owner.matrix, owner.bias_matrix):
                            digest.update(b"none\0" if matrix is None else b"matrix\0")
                            if matrix is None: continue
                            for record in _matrix_records(matrix):
                                view = memoryview(record)
                                for start in range(0, len(view), chunk_bytes):
                                    block = view[start:start + chunk_bytes]
                                    if reserve is not None: reserve(len(block) * 3 + 4096)
                                    digest.update(block)
                                    if on_chunk is not None: on_chunk(len(block))
                    if include_recurrence:
                        digest.update(struct.pack("<Q", len(recurrent)))
                        for owner in recurrent:
                            digest.update(b"recurrent\0")
                            for record in owner._iter_learned_chunks(capability=capabilities[id(owner)], chunk_bytes=max(64, chunk_bytes)):
                                for start in range(0, len(record), chunk_bytes):
                                    block = memoryview(record)[start:start + chunk_bytes]
                                    if reserve is not None: reserve(len(block) * 3 + 4096)
                                    digest.update(block)
                                    if on_chunk is not None: on_chunk(len(block))
                        digest.update(struct.pack("<Q", len(cortical)))
                        for owner in cortical:
                            digest.update(b"cortical-controls\0")
                            for record in owner._iter_learned_chunks(capability=capabilities[id(owner)], chunk_bytes=max(64, chunk_bytes)):
                                for start in range(0, len(record), chunk_bytes):
                                    block = memoryview(record)[start:start + chunk_bytes]
                                    if reserve is not None: reserve(len(block) * 3 + 4096)
                                    digest.update(block)
                                    if on_chunk is not None: on_chunk(len(block))
                        digest.update(struct.pack("<Q", len(memory)))
                        for owner in memory:
                            digest.update(b"substrate-parameters\0")
                            for block in owner._iter_parameter_chunks(capability=capabilities[id(owner)], chunk_bytes=chunk_bytes):
                                if type(block) is not bytes or not block or len(block) > chunk_bytes:
                                    raise UltraFingerprintError("learned substrate stream violated its bounded transfer")
                                if reserve is not None: reserve(len(block) * 3 + 4096)
                                digest.update(block)
                                if on_chunk is not None: on_chunk(len(block))
                    if (_scan(roots, declared, recurrences, controls, substrates, metadata_budget_bytes) != (authorities, recurrent, cortical, memory, edges) or
                            tuple(_observation_signature(owner, capabilities[id(owner)]) for owner in observed) != before or
                            tuple(_cortical_guard(owner, chunk_bytes) for owner in cortical) != control_guards):
                        raise UltraFingerprintError("learned checksum source changed during observation")
                    digest_value = digest.hexdigest()
                if _held_sources is not None: _held_sources.validate()
                return digest_value
            finally:
                if lease is not None:
                    try:
                        _retire_scratch(first, lease, digest_value, size, capabilities[id(first)])
                    except BaseException as error:
                        error.checksum_ready = digest_value is not None
                        error.checksum = digest_value
                        error.operation = "learned-byte-fingerprint"
                        raise


def ultra_projection_checksum(roots, **kwargs):
    """Projection-only protocol; refuse any other learned family in the tree."""
    if "_excluded_projections" in kwargs:
        raise UltraFingerprintError("whole projection checksum cannot exclude original owners")
    return _checksum(roots, **kwargs)


def ultra_native_checksum(roots, **kwargs):
    """Exact projection/STDP/cortical/substrate learned bytes and topology."""
    if "_excluded_projections" in kwargs:
        raise UltraFingerprintError("whole native checksum cannot exclude original owners")
    return _checksum(roots, include_recurrence=True, **kwargs)


def ultra_native_checksum_except_projections(roots, excluded, **kwargs):
    """Protect unselected learned bytes using the FULL actual native registry.

    Only the supplied distinct original projection objects are excluded from
    byte contributions. Every source is still locked, inventoried and fenced;
    recurrent, cortical and substrate families are never excluded. This is an
    explicitly partial proof, not a replacement whole-brain checksum. The
    default existing checksums retain their original exact byte protocol.
    """
    return _checksum(roots, include_recurrence=True, _excluded_projections=excluded, **kwargs)


__all__ = ["ultra_projection_checksum", "ultra_native_checksum", "ultra_native_checksum_except_projections", "UltraFingerprintError"]
