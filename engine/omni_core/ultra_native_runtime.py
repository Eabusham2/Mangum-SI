"""Explicit native-tree ownership bridges for the opt-in Ultra runtime.

The fresh native factory installs an operational registry; ordinary native
trees have no registry and do not import or scan Ultra operators on their hot
path. Registry references do not own a second copy of learned state and are not
a replacement checkpoint. Every entry must be the actual descendant authority,
including when several projection views share it.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext

from torch import nn

from .ultra_torch import UltraTorchMatrixOwner


REGISTRY_ATTRIBUTE = "_ultra_native_owner_registry"
DOMAIN_ATTRIBUTE = "_ultra_native_registry_domain"
RECURRENCE_ATTRIBUTE = "_ultra_native_recurrence_registry"
CORTICAL_ATTRIBUTE = "_ultra_native_cortical_registry"


def _qualified_identities(root, owners):
    # Only explicitly composed native roots gain qualified regional addresses.
    # Single-domain/ordinary owner identity and return shapes stay unchanged.
    if "_ultra_native_composite_domain" not in root.__dict__:
        return tuple(owner.owner_id for owner in owners)
    from .ultra_connected_ownership import composite_domain
    domain = composite_domain(root)
    return tuple(domain.qualified_address(owner) for owner in owners)


def _auxiliary_in_registry_scope(root, projections):
    """Exact additional learned families; metadata only under domain lock.

    A cortical control update need not change any projection Tensor or byte
    generation. Omitting that family would allow a decoder cache from different
    learned dynamics to remain apparently current. This is not a substitute for
    invocation-owned activity or a whole-brain persistence protocol.
    """
    if ("_ultra_native_substrate_registry" in root.__dict__ or
            any(getattr(value, "_ultra_native_substrate", False) is True
                for module in root.modules() for value in vars(module).values())):
        raise ValueError("Ultra generation needs the substrate's complete typed signature adapter")
    from .ultra_spiking import UltraSTDPSynapses
    from .ultra_torch_cortex import UltraCorticalControlOwner
    result = []
    for attribute, marker, owner_type in ((RECURRENCE_ATTRIBUTE, "_ultra_native_recurrence", UltraSTDPSynapses),
            (CORTICAL_ATTRIBUTE, "_ultra_cortical_authority", UltraCorticalControlOwner)):
        declared = root.__dict__.get(attribute, ())
        if (type(declared) is not tuple or (attribute in root.__dict__ and not declared) or
                any(type(owner) is not owner_type for owner in declared) or
                len({id(owner) for owner in declared}) != len(declared)):
            raise ValueError("Ultra learned family registry is not an exact canonical tuple")
        actual = tuple(module for module in root.modules()
            if isinstance(module, owner_type) or getattr(module, marker, False))
        if (any(type(owner) is not owner_type for owner in actual) or
                {id(owner) for owner in actual} != {id(owner) for owner in declared}):
            raise ValueError("Ultra learned family registry differs from actual descendants")
        if any(owner._closed for owner in declared):
            raise RuntimeError("Ultra learned family contains a closed canonical owner")
        result.append(declared)
    combined = (*projections, *result[0], *result[1])
    if len(set(_qualified_identities(root, combined))) != len(combined):
        raise ValueError("Ultra learned families repeat a stable owner identity")
    return tuple(result)


def _registry_read(root):
    if not hasattr(root, DOMAIN_ATTRIBUTE):
        # Explicit standalone fixture/operator trees need not be adopted into
        # a fresh factory domain. This does not infer a production tier.
        return nullcontext()
    domain = getattr(root, DOMAIN_ATTRIBUTE)
    read = getattr(domain, "registry_read", None)
    if not callable(read):
        raise ValueError("Ultra native registry has an invalid ownership domain")
    scope = read()
    if not callable(getattr(scope, "__enter__", None)) or not callable(getattr(scope, "__exit__", None)):
        raise ValueError("Ultra native registry domain did not supply a read scope")
    return scope


def ultra_native_owners(root: nn.Module) -> tuple[UltraTorchMatrixOwner, ...]:
    """Validate an explicitly installed closure; never infer an Ultra tier.

    Returning an empty tuple is appropriate only for an ordinary unregistered
    tree. A malformed, stale or incomplete Ultra registry fails closed instead
    of making an apparently valid cache/learning boundary that omits weights.
    """
    if not isinstance(root, nn.Module):
        raise TypeError("Ultra native ownership requires an actual module tree")
    if not hasattr(root, REGISTRY_ATTRIBUTE):
        return ()
    # Only metadata is read under the domain lock: never take owner locks in
    # this scope, since growth publishes in owner-lock -> domain-lock order.
    with _registry_read(root):
        return _owners_in_registry_scope(root)


def _owners_in_registry_scope(root):
    registry = getattr(root, REGISTRY_ATTRIBUTE)
    if type(registry) is not tuple or not registry:
        raise ValueError("Ultra native owner registry must be a nonempty canonical tuple")
    if any(not isinstance(owner, UltraTorchMatrixOwner) for owner in registry):
        raise ValueError("Ultra native registry contains a non-authoritative owner")
    if len({id(owner) for owner in registry}) != len(registry):
        raise ValueError("Ultra native registry bills a shared authority more than once")
    if len(set(_qualified_identities(root, registry))) != len(registry):
        raise ValueError("Ultra native authorities must have distinct stable identities")
    actual = tuple(module for module in root.modules() if isinstance(module, UltraTorchMatrixOwner))
    if {id(owner) for owner in actual} != {id(owner) for owner in registry}:
        raise ValueError("Ultra native registry no longer matches its actual module closure")
    return registry


def ultra_generation_signature(root: nn.Module) -> tuple:
    """Cache identity for actual packed generations, not dummy Tensor buffers.

    Ultra weights are immutable packed byte generations rather than mutable
    legacy weight buffers. A Tensor-version-only signature cannot observe their
    learning. Restore epochs also prevent an ABA reuse when a saved revision is
    restored to the same live owner.
    """
    for _attempt in range(4):
        owners = ultra_native_owners(root)
        if not owners:
            raise ValueError("Ultra generation requires an explicitly registered native closure")
        with _registry_read(root):
            recurrence, cortical = _auxiliary_in_registry_scope(root, owners)
        # A growth publication may have occurred after the first metadata
        # read. Lock the observed owners in the publication order, then verify
        # that this is still the entire closure under the domain read lock.
        with ExitStack() as locks:
            for owner in sorted((*owners, *recurrence), key=lambda item: (item.owner_id, id(item))):
                locks.enter_context(owner._lock)
            # All projection/recurrent locks precede the cortical control lock,
            # matching actual cortical forward/learning publication order.
            for owner in sorted(cortical, key=lambda item: (item.owner_id, id(item))):
                locks.enter_context(owner._lock)
            with _registry_read(root):
                if (_owners_in_registry_scope(root) != owners or
                        _auxiliary_in_registry_scope(root, owners) != (recurrence, cortical)):
                    continue
                signatures = tuple(owner.generation_signature() for owner in owners)
                qualified = "_ultra_native_composite_domain" in root.__dict__
                if qualified:
                    signatures = tuple(zip(_qualified_identities(root, owners), signatures))
                if recurrence or cortical:
                    signatures = ("ultra-learned-families-v1", signatures,
                        tuple(zip(_qualified_identities(root, recurrence), (owner.generation_signature() for owner in recurrence))) if qualified else
                            tuple(owner.generation_signature() for owner in recurrence),
                        tuple(zip(_qualified_identities(root, cortical), (owner.generation_signature() for owner in cortical))) if qualified else
                            tuple(owner.generation_signature() for owner in cortical))
                domain = getattr(root, DOMAIN_ATTRIBUTE, None)
                if domain is None:
                    return signatures
                revision = getattr(domain, "mutation_revision", None)
                if type(revision) is not int or revision < 0:
                    raise ValueError("Ultra native registry domain has no valid topology revision")
                return (("ultra-registry-domain-v1", id(domain), revision), signatures)
    raise RuntimeError("Ultra native registry kept changing during cache admission; retry at a quiescent boundary")


def ultra_native_runtime_audit(root: nn.Module) -> dict:
    """Inspect real typed storage, not a claim of complete brain capability.

    This is the explicit Ultra branch of the existing native runtime audit.
    Counting only legacy Tensor owners would incorrectly report a byte-owned
    tree as complete with zero learned owners. No code here runs a projection,
    materializes paged weights or treats a fixed auxiliary buffer as a neuron.
    """
    from . import model as native
    from . import ultra_torch_ops as operators
    from .ultra_connections import UltraConnectionMatrix, ULTRA_CONNECTION_VERSION
    from .ultra_paged_connections import UltraPagedConnectionMatrix
    from .ultra_torch import UltraPackedLinear, UltraPackedEmbedding
    from .ultra_torch_cortex import UltraCorticalControlOwner, UltraTorchCorticalRegion, CORTICAL_ROLES, CONTROL_NAMES
    from .ultra_spiking import UltraSTDPSynapses, _Block, _CONTROL_SPECS
    from .ultra_recurrent_controls import RecurrentControl
    from array import array

    owners = ultra_native_owners(root)
    if not owners:
        raise ValueError("Ultra packed runtime audit requires an explicit complete owner registry")
    with _registry_read(root):
        recurrence, cortical = _auxiliary_in_registry_scope(root, owners)
    with ExitStack() as locks:
        for owner in sorted((*owners, *recurrence), key=lambda item: (item.owner_id, id(item))):
            locks.enter_context(owner._lock)
        for owner in sorted(cortical, key=lambda item: (item.owner_id, id(item))):
            locks.enter_context(owner._lock)
        with _registry_read(root):
            if (_owners_in_registry_scope(root) != owners or
                    _auxiliary_in_registry_scope(root, owners) != (recurrence, cortical)):
                raise RuntimeError("Ultra runtime topology changed during inspection; retry at a quiescent boundary")
            linear = embedding = convolution = 0
            dense_linear, dense_embedding, dense_convolution = [], [], []
            floating, float_masters, unsupported = [], [], []
            recurrence_bytes = recurrence_controls = cortical_bytes = cortical_remainders = 0
            convolutions = (operators.UltraPackedConv1d, operators.UltraPackedConv2d, operators.UltraPackedConv3d,
                operators.UltraPackedConvTranspose1d, operators.UltraPackedConvTranspose2d, operators.UltraPackedConvTranspose3d)
            for name, parameter in root.named_parameters():
                if parameter.is_floating_point() or parameter.is_complex():
                    floating.append(name or "<root>")
            for name, module in root.named_modules():
                path = name or "<root>"
                if not isinstance(module, (UltraTorchMatrixOwner, UltraCorticalControlOwner)):
                    local = dict(module.named_buffers(recurse=False))
                    local.update({key: value for key, value in vars(module).items()
                                  if isinstance(value, native.torch.Tensor)})
                    for field, value in local.items():
                        if value.requires_grad and (value.is_floating_point() or value.is_complex()):
                            float_masters.append(path + "." + field)
                if isinstance(module, (UltraTorchMatrixOwner, UltraCorticalControlOwner)):
                    if type(module) not in (UltraTorchMatrixOwner, UltraCorticalControlOwner):
                        unsupported.append(path + ":unregistered-owner-subclass")
                    # The scalar trigger is activity plumbing, not a learned
                    # master or a second unpacked integer weight authority.
                    fields = dict(module.named_buffers(recurse=False))
                    fields.update({key: value for key, value in vars(module).items()
                                   if isinstance(value, native.torch.Tensor)})
                    for field, value in fields.items():
                        if field == "_autograd_trigger" and value.numel() == 1 and not value.is_complex():
                            continue
                        (float_masters if value.is_floating_point() or value.is_complex() else unsupported).append(path + "." + field)
                    if type(module) is UltraTorchMatrixOwner:
                        for matrix in (module.matrix, module.bias_matrix):
                            if matrix is not None and type(matrix) not in (UltraConnectionMatrix, UltraPagedConnectionMatrix):
                                unsupported.append(path + ":unsupported-packed-authority")
                    else:
                        if module._closed:
                            unsupported.append(path + ":closed-cortical-authority")
                        for field, code, width in (("codes", "b", 1), ("remainders", "h", 2)):
                            values = getattr(module, field)
                            if type(values) is not dict or set(values) != set(CORTICAL_ROLES):
                                unsupported.append(path + ":invalid-cortical-roles")
                                continue
                            for role in CORTICAL_ROLES:
                                family = values[role]
                                if type(family) is not dict or set(family) != set(CONTROL_NAMES):
                                    unsupported.append(path + ":invalid-cortical-control-families")
                                    continue
                                for value in family.values():
                                    if (type(value) is not array or value.typecode != code or value.itemsize != width or
                                            len(value) != module.width):
                                        unsupported.append(path + ":invalid-cortical-compact-layout")
                                    elif field == "codes": cortical_bytes += len(value)
                                    else: cortical_remainders += len(value) * width
                elif type(module) is UltraSTDPSynapses:
                    if module._closed:
                        unsupported.append(path + ":closed-recurrent-authority")
                    allowed_buffers = {"pre_trace": ((module.pre_neurons,), native.torch.float32),
                        "post_trace": ((module.post_neurons,), native.torch.float32),
                        "plasticity_events": ((), native.torch.long), "decay_cycles": ((), native.torch.long)}
                    fields = dict(module.named_buffers(recurse=False))
                    fields.update({key: value for key, value in vars(module).items() if isinstance(value, native.torch.Tensor)})
                    if set(fields) != set(allowed_buffers): unsupported.append(path + ":unmapped-recurrent-tensor")
                    for field, value in fields.items():
                        if (field not in allowed_buffers or (tuple(value.shape), value.dtype) != allowed_buffers[field] or value.requires_grad):
                            unsupported.append(path + ":invalid-recurrent-activity-layout")
                    for block in module._blocks.values():
                        if (type(block) is not _Block or block.closed or
                                type(block.matrix) not in (UltraConnectionMatrix, UltraPagedConnectionMatrix)):
                            unsupported.append(path + ":unsupported-recurrent-block-authority")
                            continue
                        if len(block.matrix.parallel): unsupported.append(path + ":unmapped-recurrent-parallel-storage")
                        recurrence_bytes += block.matrix.packed_authoritative_bytes
                        if type(block.controls) is not dict or set(block.controls) != set(_CONTROL_SPECS):
                            unsupported.append(path + ":unmapped-recurrent-controls")
                            continue
                        for name, value in block.controls.items():
                            dtype, bounds = _CONTROL_SPECS[name]
                            if (type(value) is not RecurrentControl or value._closed or value.dtype != dtype or
                                    value.bounds != bounds or value.length != block.matrix.rows * block.matrix.columns or
                                    value.pool is not module.pool):
                                unsupported.append(path + ":invalid-recurrent-control-layout")
                            else: recurrence_controls += value.nbytes
                elif isinstance(module, UltraTorchCorticalRegion):
                    if type(module) is not UltraTorchCorticalRegion:
                        unsupported.append(path + ":unsupported-cortical-region-subclass")
                elif type(module) is UltraPackedLinear:
                    linear += 1
                elif type(module) is UltraPackedEmbedding:
                    embedding += 1
                elif type(module) in convolutions:
                    convolution += 1
                elif type(module) in (operators.UltraPackedGain, operators.UltraRMSNorm, operators.UltraPackedScalar):
                    pass  # Their actual packed embedding/owner children are counted below.
                elif isinstance(module, (UltraPackedLinear, UltraPackedEmbedding, *convolutions,
                                         operators.UltraPackedGain, operators.UltraRMSNorm, operators.UltraPackedScalar)):
                    unsupported.append(path + ":unsupported-view-subclass")
                elif isinstance(module, native.nn.Linear):
                    dense_linear.append(path)
                elif isinstance(module, native.nn.Embedding):
                    dense_embedding.append(path)
                elif isinstance(module, (native.nn.Conv1d, native.nn.Conv2d, native.nn.Conv3d,
                                       native.nn.ConvTranspose1d, native.nn.ConvTranspose2d, native.nn.ConvTranspose3d)):
                    dense_convolution.append(path)
                elif (isinstance(module, native.PACKED_AUTHORITATIVE_PROJECTION_TYPES)
                      or callable(getattr(module, "authoritative_packed_tensors", None))
                      or getattr(module, "ternary_eligible", False)):
                    unsupported.append(path + ":legacy-or-unmapped-packed-owner")
            records = tuple(owner.owned_payload_accounting() for owner in owners)
            complete = not any((dense_linear, dense_embedding, dense_convolution, floating, float_masters, unsupported))
            return {"format": "omni-native-packed-runtime-audit", "formatVersion": 2,
                "complete": complete, "weightFormat": "sign2-strength5-resistance4-ultra26",
                "connectionStateVersion": ULTRA_CONNECTION_VERSION,
                "activationFormat": "floating-activity-bounded-packed-projection", "connectionStrengthLevels": 26,
                "packedBitLinearModules": linear, "packedConvolutionModules": convolution,
                "packedAuthoritativeLinearModules": linear, "packedAuthoritativeConvolutionModules": convolution,
                "packedAuthoritativeEmbeddingModules": embedding, "canonicalPackedOwners": len(owners) + len(recurrence) + len(cortical),
                "residentFloatMasterBlockers": float_masters, "floatingLearnedParameterBlockers": floating,
                "denseLinearBlockers": dense_linear, "denseConvolutionBlockers": dense_convolution,
                "denseEmbeddingBlockers": dense_embedding, "unsupportedPackedOwners": unsupported,
                "denseBf16LinearWeightMaterialized": any(module.weight.dtype == native.torch.bfloat16
                    for module in root.modules() if isinstance(module, native.nn.Linear)),
                "packedLearnedBytes": sum(record["packedLearnedBytes"] for record in records) + recurrence_bytes + cortical_bytes,
                "auditScope": ("registered-native-projection-recurrence-cortical-closure" if recurrence or cortical else
                               "registered-native-projection-closure"), "wholePayloadScanned": False,
                "fullBrainArchitectureVerified": False,
                **({"canonicalPackedProjectionOwners": len(owners), "canonicalRecurrentOwners": len(recurrence),
                    "canonicalCorticalControlOwners": len(cortical), "packedRecurrentLearnedBytes": recurrence_bytes,
                    "recurrentActivityControlBytes": recurrence_controls, "packedCorticalControlBytes": cortical_bytes,
                    "corticalRemainderBytes": cortical_remainders} if recurrence or cortical else {})}
