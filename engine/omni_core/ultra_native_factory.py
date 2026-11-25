"""Explicit fresh-tree factory from current native packed leaves to Ultra26.

The supplied source is never edited or installed in place. All eligibility,
packed owners, views and copied auxiliary buffers are private until the complete
tree passes its source-boundary check. This is not an old-brain migration or a
claim that legacy sampler/pager/diagnostic protocols already accept these views.

Only packed bytes, integer contact records and bounded auxiliary-buffer chunks
are copied. There is no full decoded floating learned matrix. Resource hooks
admit destination authority, sort chunks, copy scratch and auxiliary buffers.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import copy
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import heapq
import math
import struct
import sys
import threading
import uuid
from typing import Callable, Mapping

import torch
from torch import nn

from . import model as native
from .native_core_paging import NativePackedModuleMixin
from .packed_connections import CONTACT_PAGE_CAPACITY
from .parameter_diagnostics import native_parameter_read_only
from .ultra_connections import UltraConnectionMatrix, UltraParallelContacts
from .ultra_native_kernel import UltraProjectionExecutor
from .ultra_temporal import ResourceHooks
from .ultra_torch import UltraTorchMatrixOwner, UltraPackedLinear, UltraPackedEmbedding
from . import ultra_torch_ops as ops


VERSION = 1
RAW_COPY_BYTES = 4096
CONTACT_SORT_CHUNK = 4096
OWNER_REGISTRY = "_ultra_native_owner_registry"
REGISTRY_DOMAIN = "_ultra_native_registry_domain"
RECURRENCE_REGISTRY = "_ultra_native_recurrence_registry"
SUBSTRATE_REGISTRY = "_ultra_native_substrate_registry"
from .ultra_native_cortical_ownership import CORTICAL_REGISTRY, cortical_plan


def _direct_substrate_owners(module):
    """Only explicit plain-owner attachments, never arbitrary closables."""
    from .ultra_substrate import UltraNeuralSubstrate
    owners, seen = [], set()
    for name, value in vars(module).items():
        if name in (OWNER_REGISTRY, REGISTRY_DOMAIN, RECURRENCE_REGISTRY, SUBSTRATE_REGISTRY): continue
        if isinstance(value, UltraNeuralSubstrate) or getattr(value, "_ultra_native_substrate", False):
            if type(value) is not UltraNeuralSubstrate:
                raise UltraNativeFactoryError("substrate lifetime requires exact UltraNeuralSubstrate ownership")
            if id(value) not in seen: owners.append(value); seen.add(id(value))
    return tuple(owners)
_MISSING_REGISTRY = object()
_CONTACT = struct.Struct("<QQQBB")
_ENDPOINT = struct.Struct("<QQQ")
_HOOK_FIELDS = ("_forward_pre_hooks", "_forward_hooks", "_backward_pre_hooks", "_backward_hooks",
                "_state_dict_hooks", "_state_dict_pre_hooks", "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks")
_CONV_TYPES = {
    native.PackedAdaptiveBitConv1d: ops.UltraPackedConv1d,
    native.PackedAdaptiveBitConv2d: ops.UltraPackedConv2d,
    native.PackedAdaptiveBitConv3d: ops.UltraPackedConv3d,
    native.PackedAdaptiveBitConvTranspose1d: ops.UltraPackedConvTranspose1d,
    native.PackedAdaptiveBitConvTranspose2d: ops.UltraPackedConvTranspose2d,
    native.PackedAdaptiveBitConvTranspose3d: ops.UltraPackedConvTranspose3d,
}
_MATRIX_TYPES = (native.PackedAdaptiveBitLinear, native.PackedAdaptiveTernaryEmbedding, *_CONV_TYPES)
_COMPOSITE_TYPES = (native.RMSNorm, native.PackedAdaptiveTernaryScalar)
_SOURCE_FIELDS = ("_packed_forward_weight", "_connection_state", "_packed_forward_bias", "_bias_connection_state",
                  "_row_stability", "_bias_row_stability", "_packed_forward_scale", "_online_learning_rate")
_GAPS = (
    "legacy sampler/cached-decoder call sites require explicit Ultra owner interfaces",
    "legacy native-core paging and diagnostics must enumerate Ultra extra-state owners",
    "architecture/checkpoint/export manifests and sampler-owned learning transactions need host integration",
    "accelerator placement, native ABI2 availability and full-brain capability are not verified by this factory",
)


class UltraNativeFactoryError(ValueError):
    """The source cannot be copied exactly into the supported fresh Ultra tree."""


@dataclass
class _Node:
    source: nn.Module
    path: str
    aliases: list[str]


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Ultra native construction stopped before publishing its fresh tree")


def _storage(tensor):
    return (str(tensor.device), tensor.untyped_storage()._cdata, tensor.storage_offset(),
            tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)


def _interval(tensor):
    return ((str(tensor.device), tensor.untyped_storage()._cdata),
            tensor.storage_offset() * tensor.element_size(),
            (tensor.storage_offset() + tensor.numel()) * tensor.element_size())


def _tensor_descriptor(value):
    if value is None:
        return None
    return id(value), int(value._version), tuple(value.shape), tuple(value.stride()), str(value.device), str(value.dtype)


def _shape(source):
    if type(source) is native.PackedAdaptiveBitLinear:
        return source.out_features, source.in_features
    if type(source) is native.PackedAdaptiveTernaryEmbedding:
        return source.num_embeddings, source.embedding_dim
    return source._matrix_rows, source._matrix_width


def _authority_key(source):
    return (tuple((name, None if getattr(source, name, None) is None else _storage(getattr(source, name)))
                  for name in _SOURCE_FIELDS), id(source.parallel_connections),
            float(source._packed_stability_strength), int(source._pending_stability_events))


def _source_signature(source):
    pool = source.parallel_connections
    pages = tuple((name, tuple((field, _tensor_descriptor(value)) for field, value in page._buffers.items()
                               if field != "_sort_order")) for name, page in pool.pages.items())
    return (tuple((name, _tensor_descriptor(getattr(source, name, None))) for name in _SOURCE_FIELDS),
            _tensor_descriptor(pool._next_page), pool._revision, pages,
            float(source._packed_stability_strength), int(source._pending_stability_events),
            getattr(source, "_online_transaction", None) is not None, bool(source.training))


def _preflight(source):
    if not isinstance(source, nn.Module):
        raise UltraNativeFactoryError("fresh Ultra factory requires an actual module tree")
    nodes, visiting = {}, set()
    def visit(module, path):
        identity = id(module)
        if identity in visiting:
            raise UltraNativeFactoryError("cyclic module trees require an explicit Ultra constructor")
        if identity in nodes:
            nodes[identity].aliases.append(path)
            return
        node = _Node(module, path, [])
        nodes[identity] = node
        visiting.add(identity)
        if type(module) not in _MATRIX_TYPES:
            for name, child in module._modules.items():
                if child is not None:
                    visit(child, path + "." + name if path else name)
        visiting.remove(identity)
    visit(source, "")
    known_ids = set(nodes)
    auxiliary = {}
    matrix_nodes = []
    for node in nodes.values():
        module = node.source
        if any(getattr(module, name, {}) for name in _HOOK_FIELDS):
            raise UltraNativeFactoryError("registered hooks need explicit Ultra mapping at " + (node.path or "<root>"))
        if "forward" in module.__dict__:
            raise UltraNativeFactoryError("instance forward overrides need an explicit Ultra constructor")
        if type(module) in (*_MATRIX_TYPES, *_COMPOSITE_TYPES) and (
                any(value is not None for value in module._parameters.values())):
            raise UltraNativeFactoryError("custom learned fields/forward overrides need an explicit Ultra constructor")
        if type(module) in _MATRIX_TYPES:
            if set(module._modules) != {"parallel_connections"}:
                raise UltraNativeFactoryError("packed leaf has unsupported extra child modules at " + node.path)
            if getattr(module, "_online_transaction", None) is not None:
                raise UltraNativeFactoryError("active legacy online derivative transactions cannot be converted")
            if set(module._buffers) - {*_SOURCE_FIELDS, "_autograd_trigger"}:
                raise UltraNativeFactoryError("packed leaf has unsupported extra buffers")
            rows, columns = _shape(module)
            if type(rows) is not int or type(columns) is not int or min(rows, columns) < 1:
                raise UltraNativeFactoryError("source packed geometry is invalid")
            expected = {"_packed_forward_weight": (rows, (columns + 3) // 4),
                        "_connection_state": (rows, columns), "_row_stability": (rows,)}
            if module.has_bias:
                width = module.out_features if type(module) is native.PackedAdaptiveBitLinear else module.out_channels
                expected.update({"_packed_forward_bias": (1, (width + 3) // 4),
                                 "_bias_connection_state": (1, width), "_bias_row_stability": (1,)})
            elif any(getattr(module, name, None) is not None for name in (
                    "_packed_forward_bias", "_bias_connection_state", "_bias_row_stability")):
                raise UltraNativeFactoryError("source without bias contains an unexpected bias authority")
            for name, shape in expected.items():
                tensor = getattr(module, name, None)
                if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.uint8 or tensor.is_meta
                        or not tensor.is_contiguous() or tuple(tensor.shape) != shape):
                    raise UltraNativeFactoryError("source packed byte geometry is invalid: " + name)
            matrix_nodes.append(node)
        elif type(module) in _COMPOSITE_TYPES:
            name = "scale_delta" if type(module) is native.RMSNorm else "levels"
            index_name = "_gain_index" if type(module) is native.RMSNorm else "_index"
            if set(module._modules) != {name} or type(getattr(module, name)) is not native.PackedAdaptiveTernaryEmbedding:
                raise UltraNativeFactoryError("native gain/scalar constructor differs from its supported layout")
            if getattr(module, name).num_embeddings != 1:
                raise UltraNativeFactoryError("native gain/scalar needs one packed row")
            index = getattr(module, index_name, None)
            if (set(module._buffers) != {index_name} or not isinstance(index, torch.Tensor)
                    or index.dtype != torch.long or index.is_meta or tuple(index.shape) != (1,)
                    or not index.is_contiguous()):
                raise UltraNativeFactoryError("native gain/scalar has unsupported auxiliary fields")
        else:
            if (getattr(module, "ternary_eligible", False) or isinstance(module, NativePackedModuleMixin)
                    or isinstance(module, (*_MATRIX_TYPES, *_COMPOSITE_TYPES, UltraTorchMatrixOwner))):
                raise UltraNativeFactoryError("unsupported eligible module before conversion: " + type(module).__name__)
            if any(value is not None for value in module._parameters.values()):
                raise UltraNativeFactoryError("unmapped module parameters before conversion: " + type(module).__name__)
            seen = set()
            def inspect(value):
                if id(value) in seen:
                    return
                seen.add(id(value))
                if isinstance(value, nn.Module):
                    if id(value) not in known_ids:
                        raise UltraNativeFactoryError("unregistered/consumed module alias needs explicit Ultra mapping")
                elif isinstance(value, torch.Tensor):
                    if (isinstance(value, nn.Parameter) or value.layout != torch.strided or value.is_meta
                            or not value.is_contiguous() or value.grad_fn is not None):
                        raise UltraNativeFactoryError("unsupported auxiliary tensor ownership before conversion")
                    auxiliary[id(value)] = value
                elif isinstance(value, Mapping):
                    for item in value.values(): inspect(item)
                elif isinstance(value, (list, tuple, set, frozenset)):
                    for item in value: inspect(item)
                elif is_dataclass(value) and not isinstance(value, type):
                    for field in fields(value): inspect(getattr(value, field.name))
                elif hasattr(value, "__dict__") and not callable(value):
                    if "__deepcopy__" in type(value).__dict__:
                        raise UltraNativeFactoryError("custom metadata clone protocols need explicit Ultra mapping")
                    inspect(vars(value))
            for name, value in module.__dict__.items():
                if name not in ("_modules", OWNER_REGISTRY, REGISTRY_DOMAIN): inspect(value)
    if not matrix_nodes:
        raise UltraNativeFactoryError("source tree contains no supported native packed operators")
    authorities, storage_owners = {}, {}
    for node in matrix_nodes:
        key = _authority_key(node.source)
        authorities[id(node.source)] = key
        for name in _SOURCE_FIELDS:
            value = getattr(node.source, name, None)
            if value is not None:
                storage, start, end = _interval(value)
                entries = storage_owners.setdefault(storage, [])
                if any(start < prior_end and prior_start < end and prior_key != key
                       for prior_start, prior_end, prior_key in entries):
                    raise UltraNativeFactoryError("partial packed/control aliases need an explicit shared Ultra owner")
                entries.append((start, end, key))
    aux_ranges = {}
    for tensor in auxiliary.values():
        storage, start, end = _interval(tensor)
        if any(start < other_end and other_start < end for other_start, other_end, _key in storage_owners.get(storage, ())):
            raise UltraNativeFactoryError("raw learned-tensor aliases cannot be exposed as fake legacy tensor owners")
        descriptor = _storage(tensor)
        entries = aux_ranges.setdefault(storage, [])
        if any(start < other_end and other_start < end and (descriptor != previous or tensor.requires_grad != required_grad)
               for other_start, other_end, previous, required_grad in entries):
            raise UltraNativeFactoryError("overlapping auxiliary views require an explicit owned buffer constructor")
        entries.append((start, end, descriptor, tensor.requires_grad))
    return nodes, matrix_nodes, auxiliary, authorities


def _descendant_authorities(nodes, authority_keys):
    """Precompute owner closure without scanning or converting ordinary tiers."""
    result = {}
    def visit(module):
        identity = id(module)
        if identity in result:
            return result[identity]
        if identity in authority_keys:
            keys = (authority_keys[identity],)
        else:
            keys, seen = [], set()
            for child in module._modules.values():
                if child is None:
                    continue
                for key in visit(child):
                    if key not in seen:
                        seen.add(key)
                        keys.append(key)
            keys = tuple(keys)
        result[identity] = keys
        return keys
    for node in nodes.values():
        visit(node.source)
    return result


def _metadata_bytes(nodes):
    """Conservative copied Python metadata, excluding separately owned tensors."""
    seen = set()
    def count(value):
        if id(value) in seen or isinstance(value, (nn.Module, torch.Tensor)):
            return 0
        seen.add(id(value))
        size = sys.getsizeof(value)
        if isinstance(value, Mapping):
            size += sum(count(key) + count(item) for key, item in value.items())
        elif isinstance(value, (list, tuple, set, frozenset)):
            size += sum(count(item) for item in value)
        elif is_dataclass(value) and not isinstance(value, type):
            size += sum(count(getattr(value, field.name)) for field in fields(value))
        elif hasattr(value, "__dict__") and not callable(value):
            size += count(vars(value))
        return size
    return 8192 + len(nodes) * 2048 + sum(count({name: value for name, value in node.source.__dict__.items()
                if name not in (OWNER_REGISTRY, REGISTRY_DOMAIN)}) for node in nodes.values()
                if type(node.source) not in (*_MATRIX_TYPES, *_COMPOSITE_TYPES))


def _read_bytes(tensor, resources, cancelled):
    """Bounded uint8 chunks, including paged/current-device byte authorities."""
    flat = tensor.detach().view(-1)
    for start in range(0, flat.numel(), RAW_COPY_BYTES):
        _check(cancelled)
        count = min(RAW_COPY_BYTES, flat.numel() - start)
        lease = resources.acquire(4096 + count * 48, "Ultra native bounded byte read")
        try:
            yield start, bytes(flat[start:start + count].to(device="cpu", dtype=torch.uint8).tolist())
        finally:
            lease.release()


def _write(stream, stride, row, column, bits, value):
    offset, shift = row * stride + (column * bits) // 8, (column * bits) % 8
    mask = (1 << bits) - 1
    stream[offset] = (stream[offset] & ~((mask << shift) & 255)) | ((value << shift) & 255)
    if shift + bits > 8:
        remaining = shift + bits - 8
        stream[offset + 1] = (stream[offset + 1] & ~((1 << remaining) - 1)) | (value >> (8 - shift))


def _packed_base(source, packed, state, rows, columns, resources, cancelled):
    sign_stride = (columns + 3) // 4
    signs = bytearray(rows * sign_stride)
    for start, block in _read_bytes(packed, resources, cancelled):
        signs[start:start + len(block)] = block
        for offset, byte in enumerate(block, start):
            column = (offset % sign_stride) * 4
            for slot in range(4):
                code = (byte >> (slot * 2)) & 3
                if (column + slot < columns and code == 3) or (column + slot >= columns and code != 1):
                    raise UltraNativeFactoryError("source contains a reserved sign or noncanonical padding code")
                if (type(source) is native.PackedAdaptiveTernaryEmbedding and source.padding_idx is not None
                        and offset // sign_stride == source.padding_idx and column + slot < columns and code != 1):
                    raise UltraNativeFactoryError("source embedding padding row must remain zero")
    strength_stride, resistance_stride = (columns * 5 + 7) // 8, (columns * 4 + 7) // 8
    strengths, resistance = bytearray(rows * strength_stride), bytearray(rows * resistance_stride)
    for start, block in _read_bytes(state, resources, cancelled):
        for offset, value in enumerate(block, start):
            row, column = divmod(offset, columns)
            _write(strengths, strength_stride, row, column, 5, value & 15)
            _write(resistance, resistance_stride, row, column, 4, value >> 4)
    return bytes(signs), bytes(strengths), bytes(resistance)


def _parallel(source, *, bias, count, next_id, resources, cancelled):
    if not count:
        return UltraParallelContacts(next_id=next_id)
    chunks, records, observed = [], [], 0
    chunk_limit = min(CONTACT_SORT_CHUNK, count)
    lease = resources.acquire(4096 + chunk_limit * 512, "Ultra bounded parallel contact sort chunk")
    try:
        for key, row, column, sign, state in source.iter_parallel_connection_records(bias=bias):
            _check(cancelled)
            role, expected_row, expected_column, identity = source.parallel_connections.parse_key(key)
            if ((role == "b") != bias or (row, column) != (expected_row, expected_column)
                    or type(sign) is not int or sign >> 2 != 0x15 or sign & 3 == 3
                    or type(state) is not int or not 0 <= state <= 255 or not 0 <= identity < 1 << 64):
                raise UltraNativeFactoryError("source parallel identity, endpoint or code is invalid")
            records.append((identity, row, column, sign & 3, state))
            observed += 1
            if len(records) == chunk_limit:
                records.sort()
                chunks.append(b"".join(_CONTACT.pack(*item) for item in records))
                records.clear()
        if records:
            records.sort()
            chunks.append(b"".join(_CONTACT.pack(*item) for item in records))
        if observed != count:
            raise UltraNativeFactoryError("source parallel inventory changed during conversion")
        endpoints = bytearray(count * _ENDPOINT.size)
        signs = bytearray([0x55]) * ((count * 2 + 7) // 8)
        strengths, resistance = bytearray((count * 5 + 7) // 8), bytearray((count * 4 + 7) // 8)
        previous = -1
        merged = heapq.merge(*(_CONTACT.iter_unpack(chunk) for chunk in chunks))
        for index, (identity, row, column, sign, state) in enumerate(merged):
            if identity <= previous or identity >= next_id:
                raise UltraNativeFactoryError("source parallel IDs are reused or newer than their allocation epoch")
            previous = identity
            _ENDPOINT.pack_into(endpoints, index * _ENDPOINT.size, identity, row, column)
            _write(signs, len(signs), 0, index, 2, sign)
            _write(strengths, len(strengths), 0, index, 5, state & 15)
            _write(resistance, len(resistance), 0, index, 4, state >> 4)
        return UltraParallelContacts(bytes(endpoints), bytes(signs), bytes(strengths), bytes(resistance), next_id)
    finally:
        lease.release()


def _history(tensor, resources, cancelled):
    if tensor is None:
        return b""
    result = b"".join(block for _offset, block in _read_bytes(tensor, resources, cancelled))
    if any(value > 15 for value in result):
        raise UltraNativeFactoryError("source output-row resistance contains an invalid code")
    return result


def _scalar(tensor, resources, label):
    if not isinstance(tensor, torch.Tensor) or tensor.numel() != 1 or not tensor.is_floating_point() or tensor.is_meta:
        raise UltraNativeFactoryError("source " + label + " must be a real scalar control")
    lease = resources.acquire(4096, "Ultra native scalar control read")
    try:
        value = float(tensor.detach().to(device="cpu", dtype=torch.float64).item())
    finally:
        lease.release()
    if not math.isfinite(value) or (value <= 0 if label == "scale" else value < 0):
        raise UltraNativeFactoryError("source " + label + " is invalid")
    return value


def _copy_owner(source, owner_id, resources, executor, cancelled):
    rows, columns = _shape(source)
    pool = source.parallel_connections
    with source._packed_residency_scope(source._packed_forward_weight.device):
        before = _source_signature(source)
        with ExitStack() as scopes:
            scopes.enter_context(pool._packed_residency_scope(torch.device("cpu")))
            counter = pool._counter()
        counts = {False: 0, True: 0}
        for key, page in pool.pages.items():
            with page._packed_residency_scope(torch.device("cpu")):
                count = page.header()[1]
            counts[pool.parse_page_key(key)[0] == "b"] += count
        if counts[True] and not source.has_bias:
            raise UltraNativeFactoryError("source without bias contains unexpected parallel bias contacts")
        next_id = counter * CONTACT_PAGE_CAPACITY
        if next_id > 1 << 64:
            raise UltraNativeFactoryError("source parallel allocation epoch exceeds the Ultra stable-ID range")
        bias_columns = (source.out_features if type(source) is native.PackedAdaptiveBitLinear else
                        source.out_channels) if source.has_bias else 0
        size = rows * sum((columns * bits + 7) // 8 for bits in (2, 5, 4))
        size += sum((bias_columns * bits + 7) // 8 for bits in (2, 5, 4))
        parallel_count = counts[False] + counts[True]
        size += parallel_count * 27 + 16
        # Bytearray→immutable authority, compact merge records, and optional
        # metaplasticity restore are charged before allocating those candidates.
        scratch = resources.acquire(16384 + size * 4 + parallel_count * 26
            + 4 * (rows * columns + bias_columns + parallel_count) + rows + 1,
            "Ultra native packed26 conversion candidates")
        owner = None
        try:
            signs, strengths, resistance = _packed_base(source, source._packed_forward_weight,
                source._connection_state, rows, columns, resources, cancelled)
            repeated = _parallel(source, bias=False, count=counts[False], next_id=next_id,
                                 resources=resources, cancelled=cancelled)
            matrix = UltraConnectionMatrix(rows, columns, signs, strengths, resistance, repeated)
            bias = None
            if source.has_bias:
                signs, strengths, resistance = _packed_base(source, source._packed_forward_bias,
                    source._bias_connection_state, 1, bias_columns, resources, cancelled)
                repeated = _parallel(source, bias=True, count=counts[True], next_id=next_id,
                                     resources=resources, cancelled=cancelled)
                bias = UltraConnectionMatrix(1, bias_columns, signs, strengths, resistance, repeated)
            scale = _scalar(source._packed_forward_scale, resources, "scale")
            rate = _scalar(source._online_learning_rate, resources, "learning rate")
            row_state = _history(source._row_stability, resources, cancelled)
            bias_row_state = _history(source._bias_row_stability, resources, cancelled)
            effective = float(source._packed_stability_strength)
            pending = source._pending_stability_events
            if (not math.isfinite(effective) or effective < 0 or type(pending) is not int or not 0 <= pending < 1 << 63):
                raise UltraNativeFactoryError("source metaplasticity policy or pending counter is invalid")
            owner = UltraTorchMatrixOwner(owner_id, matrix, bias=bias, scale=scale,
                                          learning_rate=rate, resources=resources, executor=executor)
            if any(row_state) or any(bias_row_state) or effective or pending:
                state = owner.get_extra_state()
                state.update(row_stability=row_state, bias_row_stability=bias_row_state,
                             stability_strength=effective, pending_stability_events=pending)
                owner.set_extra_state(state)
            _check(cancelled)
            if _source_signature(source) != before:
                raise UltraNativeFactoryError("source packed authority changed during its bounded copy")
            return owner, before
        except BaseException:
            if owner is not None:
                owner.close()
            raise
        finally:
            scratch.release()


@dataclass
class _GrowthTicket:
    domain: object
    revision: int
    bindings: tuple
    owners: tuple
    signatures: tuple
    generator: object
    namespace: str
    family_owners: tuple = ()
    family_signatures: tuple = ()
    committed: bool = False
    source_rng: bytes = b""
    growth_counter: int = 0
    journal_record: object = None
    geometry_signature: object = None
    nap_activation: object = None


@contextmanager
def _domain_learned_locks(domain, projections=None):
    """All learned locks before registry metadata; projection before cortex."""
    projections = domain.lifetime.owners if projections is None else tuple(projections)
    groups = ((*projections, *domain.lifetime.recurrence_owners),
              domain.lifetime.substrate_owners, domain.lifetime.cortical_owners)
    with ExitStack() as stack:
        seen = set()
        for group in groups:
            for owner in sorted(group, key=lambda value: (value.owner_id, id(value))):
                if id(owner) not in seen: stack.enter_context(owner._lock); seen.add(id(owner))
        yield


def _family_boundary(domain):
    owners = (*domain.lifetime.recurrence_owners, *domain.lifetime.substrate_owners, *domain.lifetime.cortical_owners)
    for owner in owners:
        if (owner._closed or getattr(owner, "_busy", False) or getattr(owner, "_admitting", False)
                or getattr(owner, "_mutation_phase", None) is not None or getattr(owner, "_active_wave", None) is not None
                or getattr(owner, "_readers", 0)
                or getattr(owner, "_retired", ()) or getattr(owner, "_retired_leases", ())
                or getattr(owner, "_ultra_native_deferred_step", None) is not None):
            raise UltraNativeFactoryError("Ultra family authority is active, closed or awaiting cleanup")
    return tuple(owners), tuple(owner.generation_signature() for owner in owners)


class UltraRegistryDomain:
    """One learned-owner lifetime, execution gate and topology authority."""
    def __init__(self, lifetime):
        self.lifetime, self.root = lifetime, lifetime.module
        resource_owner = (lifetime.owners or lifetime.recurrence_owners or lifetime.substrate_owners)[0]
        self.resources = resource_owner.resources
        self.executor = getattr(resource_owner, "executor", None)
        self._lock, self._active, self._boundary_thread = lifetime._lock, False, None
        self._boundary_cancelled = None
        self._mutation_revision, self._registry_lease = 0, None
        self._registry_bytes, self._retired = 0, []
        self._growth_history, self._growth_counter = (), 0
        self._router_geometry_history = ()
        self._geometry_history = ()
        self._retirement_committed = False
        self._device_adapter = None
        from .ultra_native_execution import UltraExecutionGate
        self._execution_gate = UltraExecutionGate(self)
        plan, _bindings = self._plan()
        self._domain_bytes = 32768 + len(plan) * 256
        self._domain_lease = self.resources.acquire(self._domain_bytes, "Ultra owned registry domain and growth RNG")
        try:
            seed = getattr(getattr(self.root, "config", None), "seed", None)
            if seed is None:
                seeds = {getattr(module.config, "seed", None) for module, _owners in plan
                         if getattr(module, "config", None) is not None}
                seeds.discard(None)
                seed = (next(iter(seeds)) if len(seeds) == 1 else
                        int.from_bytes(hashlib.sha256(lifetime._receipt["owner"].encode()).digest()[:8], "little"))
            if type(seed) is not int:
                raise UltraNativeFactoryError("Ultra growth RNG seed must be an integer")
            self.generator = torch.Generator(device="cpu")
            self.generator.manual_seed(seed)
            from .ultra_native_auxiliary import install as install_auxiliary
            for index, (module, owners) in enumerate(plan):
                if type(module) in (native.ToolRouteHead, native.ActionArgumentHead):
                    install_auxiliary(module, lifetime._receipt["owner"] + ":native-tool-state:" + str(index))
                module.__dict__[REGISTRY_DOMAIN] = self
                if owners: module.__dict__[OWNER_REGISTRY] = owners
                else: module.__dict__.pop(OWNER_REGISTRY, None)
            for module, owners in self._recurrence_plan():
                if owners: module.__dict__[RECURRENCE_REGISTRY] = owners
                else: module.__dict__.pop(RECURRENCE_REGISTRY, None)
            for module, owners in self._substrate_plan():
                if owners: module.__dict__[SUBSTRATE_REGISTRY] = owners
                else: module.__dict__.pop(SUBSTRATE_REGISTRY, None)
            for module, owners in self._cortical_plan():
                if owners: module.__dict__[CORTICAL_REGISTRY] = owners
                else: module.__dict__.pop(CORTICAL_REGISTRY, None)
        except BaseException:
            self._domain_lease.release()
            raise

    @property
    def mutation_revision(self):
        with self._lock: return self._mutation_revision

    @contextmanager
    def registry_read(self):
        with self._lock:
            if self.lifetime._closed or self.lifetime._closing:
                raise RuntimeError("Ultra registry lifetime is closed or closing")
            yield

    def execution_read(self, *, kind="forward"):
        if self._device_adapter is not None:
            return self._device_execution(self._execution_gate.read(kind=kind))
        return self._execution_gate.read(kind=kind)

    def execution_write(self, *, kind="learning"):
        if kind != "learning":
            raise ValueError("public Ultra writes cover a complete logical learning update")
        if self._device_adapter is not None:
            return self._device_execution(self._execution_gate.exclusive(kind))
        return self._execution_gate.exclusive(kind)

    def slow_transaction(self):
        if self._device_adapter is not None:
            return self._device_execution(self._execution_gate.exclusive("slow"))
        return self._execution_gate.exclusive("slow")

    @contextmanager
    def _device_execution(self, execution):
        with execution as receipt:
            with self._device_adapter.domain_activity():
                yield receipt

    def install_device_adapter(self, adapter):
        from .ultra_native_device import UltraNativeDeviceAdapter
        if (type(adapter) is not UltraNativeDeviceAdapter or adapter.result is not self.lifetime
                or adapter.result.registry_domain is not self or not adapter.prepared or adapter._closed):
            raise UltraNativeFactoryError("native device activity requires its exact prepared same-domain host adapter")
        if self._device_adapter is not None and self._device_adapter is not adapter:
            raise UltraNativeFactoryError("native registry already belongs to another device activity lifetime")
        self._device_adapter = adapter

    def execution_binding(self):
        return self._execution_gate.binding()

    def validate_execution_binding(self, binding):
        return self._execution_gate.validate(binding)

    def execution_status(self):
        return self._execution_gate.status()

    def capture_topology_anchor(self, scope):
        from .ultra_native_topology import UltraDomainTopologyAnchor
        return UltraDomainTopologyAnchor.capture(self, scope)

    def _plan(self, replacements=()):
        overrides = {id(module): children for module, children in replacements}
        nodes, visiting, bindings = {}, set(), []
        def visit(module):
            identity = id(module)
            if identity in visiting:
                raise UltraNativeFactoryError("cyclic Ultra registry adoption is unsupported")
            if identity in nodes:
                return nodes[identity][1]
            visiting.add(identity)
            children = overrides.get(identity, module._modules)
            bindings.append((identity, tuple((name, id(child)) for name, child in module._modules.items())))
            owners, seen = [], set()
            if isinstance(module, UltraTorchMatrixOwner):
                if type(module) is not UltraTorchMatrixOwner:
                    raise UltraNativeFactoryError("Ultra registry adoption needs exact owner semantics")
                owners.append(module)
                seen.add(identity)
            for child in children.values():
                if child is not None:
                    for owner in visit(child):
                        if id(owner) not in seen:
                            seen.add(id(owner))
                            owners.append(owner)
            visiting.remove(identity)
            nodes[identity] = (module, tuple(owners))
            return tuple(owners)
        visit(self.root)
        return tuple(nodes.values()), tuple(bindings)

    def _current(self):
        plan, bindings = self._plan()
        for module, owners in plan:
            if module.__dict__.get(REGISTRY_DOMAIN) is not self:
                raise UltraNativeFactoryError("Ultra registry subtree belongs to another adoption lifetime")
            if owners != module.__dict__.get(OWNER_REGISTRY, ()):
                raise UltraNativeFactoryError("Ultra registry domain contains stale subtree authority")
        for module, owners in self._recurrence_plan():
            if owners != module.__dict__.get(RECURRENCE_REGISTRY, ()):
                raise UltraNativeFactoryError("Ultra recurrence registry has stale learned authority")
        for module, owners in self._substrate_plan():
            if owners != module.__dict__.get(SUBSTRATE_REGISTRY, ()):
                raise UltraNativeFactoryError("Ultra substrate registry has stale learned authority")
        for module, owners in self._cortical_plan():
            if owners != module.__dict__.get(CORTICAL_REGISTRY, ()):
                raise UltraNativeFactoryError("Ultra cortical registry has stale learned authority")
        return plan, bindings

    def _cortical_plan(self):
        return cortical_plan(self.root, self.lifetime.cortical_regions)

    def _substrate_plan(self):
        nodes, visiting = {}, set()
        def visit(module):
            if id(module) in visiting: raise UltraNativeFactoryError("cyclic substrate closure is unsupported")
            if id(module) in nodes: return nodes[id(module)][1]
            visiting.add(id(module)); owners = list(_direct_substrate_owners(module))
            seen = {id(owner) for owner in owners}
            for child in module._modules.values():
                if child is not None:
                    for owner in visit(child):
                        if id(owner) not in seen: seen.add(id(owner)); owners.append(owner)
            visiting.remove(id(module)); nodes[id(module)] = module, tuple(owners)
            return tuple(owners)
        actual = visit(self.root)
        if {id(owner) for owner in actual} != {id(owner) for owner in self.lifetime.substrate_owners}:
            raise UltraNativeFactoryError("actual substrate learned closure changed outside its lifetime")
        return tuple(nodes.values())

    def _recurrence_plan(self):
        """Exact learned STDP closure, deliberately separate from projections."""
        if not self.lifetime.recurrence_owners:
            return tuple((module, ()) for module in self.root.modules())
        from .ultra_spiking import UltraSTDPSynapses
        nodes, visiting = {}, set()
        def visit(module):
            identity = id(module)
            if identity in visiting: raise UltraNativeFactoryError("cyclic recurrence closure is unsupported")
            if identity in nodes: return nodes[identity][1]
            visiting.add(identity)
            owners = [module] if type(module) is UltraSTDPSynapses else []
            if isinstance(module, UltraSTDPSynapses) and type(module) is not UltraSTDPSynapses:
                raise UltraNativeFactoryError("recurrence adoption needs exact Ultra STDP semantics")
            seen = {id(value) for value in owners}
            for child in module._modules.values():
                if child is not None:
                    for owner in visit(child):
                        if id(owner) not in seen: seen.add(id(owner)); owners.append(owner)
            visiting.remove(identity); nodes[identity] = module, tuple(owners)
            return tuple(owners)
        actual = visit(self.root)
        if {id(owner) for owner in actual} != {id(owner) for owner in self.lifetime.recurrence_owners}:
            raise UltraNativeFactoryError("actual recurrent learned closure changed outside its lifetime")
        return tuple(nodes.values())

    @contextmanager
    def quiescent_growth(self, *, cancelled=None):
        """Actual exclusive topology lease; never a caller quiescence claim."""
        from .generation_invocation import current_generation_invocation
        if cancelled is not None and not callable(cancelled):
            raise TypeError("Ultra growth cancellation must be callable")
        if current_generation_invocation() is not None:
            raise RuntimeError("Ultra growth cannot run inside a generation invocation")
        with self._execution_gate.exclusive("topology", cancelled=cancelled):
            with self._lock:
                if self._active or self._boundary_thread is not None or self.lifetime._closed or self.lifetime._closing:
                    raise RuntimeError("Ultra growth boundary is active or its lifetime is closed")
                self._boundary_thread = threading.get_ident()
                self._boundary_cancelled = cancelled
            try: yield self
            finally:
                with self._lock: self._boundary_thread, self._boundary_cancelled = None, None

    @contextmanager
    def stage(self, *, _geometry_fence=None):
        from .ultra_native_checkpoint import _locked, _signature
        from .generation_invocation import current_generation_invocation
        with self._lock:
            if self._active or self._boundary_thread != threading.get_ident():
                raise RuntimeError("Ultra growth requires its actual non-reentrant quiescent_growth execution lease")
            if not self._execution_gate.owns("topology"):
                raise RuntimeError("Ultra growth has no exclusive topology execution lease")
            if self.lifetime._closed or self.lifetime._closing or self._retired:
                raise RuntimeError("Ultra growth lifetime is closed or awaits cleanup")
            if current_generation_invocation() is not None:
                raise RuntimeError("Ultra growth cannot run inside a generation invocation")
            self._active = True
        lease, ticket = None, None
        try:
            with self._lock:
                plan, bindings = self._current()
                owners = next(owners for module, owners in plan if module is self.root)
                revision = self._mutation_revision
            with _domain_learned_locks(self, owners):
                if _geometry_fence is None:
                    signatures = tuple(_signature(owner) for owner in owners)
                    family_owners, family_signatures = _family_boundary(self)
                else:
                    from .ultra_native_width import _GeometrySourceFence
                    if type(_geometry_fence) is not _GeometrySourceFence:
                        raise UltraNativeFactoryError("geometry staging requires its exact held collective source custody")
                    signatures, family_owners, family_signatures = _geometry_fence.require(self, owners)
            from .ultra_geometry_journal import history_signature, history_reserve as geometry_reserve
            geometry_before = history_signature(self._geometry_history)
            stage_bytes = 32768 + geometry_reserve(self._geometry_history)
            lease = self.resources.acquire(stage_bytes, "Ultra staged local growth RNG and boundary")
            generator = torch.Generator(device="cpu")
            with self._lock:
                generator.set_state(self.generator.get_state())
                source_rng = generator.get_state().numpy().tobytes()
                growth_counter = self._growth_counter
                if history_signature(self._geometry_history) != geometry_before:
                    raise UltraNativeFactoryError("Ultra geometry chronology changed during staged admission")
            namespace = "growth:" + hashlib.sha256((self.lifetime._receipt["owner"] + uuid.uuid4().hex).encode()).hexdigest()
            ticket = _GrowthTicket(self, revision, bindings, owners, signatures, generator, namespace,
                                   family_owners, family_signatures, source_rng=source_rng, growth_counter=growth_counter,
                                   geometry_signature=geometry_before)
            yield ticket
        finally:
            with self._lock:
                if lease is not None: self._retired.append((lease, None, stage_bytes))
                try:
                    self._cleanup(committed=bool(ticket and ticket.committed))
                finally:
                    self._active = False

    def adopt(self, ticket, results, replacements, *, cancelled=None):
        """Publish staged tree maps, every registry and transferred charges together."""
        from .ultra_native_checkpoint import _locked, _signature
        if type(ticket) is not _GrowthTicket or ticket.domain is not self or ticket.committed:
            raise UltraNativeFactoryError("Ultra registry adoption has a stale or foreign stage ticket")
        results, replacements = tuple(results), tuple(replacements)
        with self._lock:
            if any(getattr(result, "recurrence_owners", ()) or getattr(result, "substrate_owners", ())
                   or getattr(result, "cortical_regions", ()) for result in results):
                raise UltraNativeFactoryError("new recurrence/substrate/cortex transfers need their explicit adapter; append-only growth preserves existing families")
            if not self._active or self._boundary_thread != threading.get_ident():
                raise RuntimeError("Ultra registry adoption lacks its active growth boundary")
            current_plan, current_bindings = self._current()
            if ticket.revision != self._mutation_revision or current_bindings != ticket.bindings:
                raise UltraNativeFactoryError("Ultra source closure changed during growth staging")
            if self._mutation_revision >= (1 << 63) - 1:
                raise UltraNativeFactoryError("Ultra registry adoption revision is exhausted")
            known = {id(module) for module, _owners in current_plan}
            from .ultra_native_growth_journal import validate_record
            record = validate_record(ticket.journal_record)
            nap_activation = None
            if record.kind == "nap-expert" and record.nap_memory[4] > 0:
                from .nap_memory import NapMemoryLevel
                decoder = self.root.get_submodule(record.target) if record.target else self.root
                ffn, level_index, _interval, _rank, expert_index = record.nap_memory
                receiving = decoder.blocks[ffn].feed_forward.nap_levels[level_index]
                value = ticket.nap_activation
                if (type(value) is not tuple or len(value) != 3 or value[0] is not receiving
                        or type(receiving) is not NapMemoryLevel or receiving.active_experts != value[1]
                        or len(receiving.experts) != expert_index
                        or value[2] != (None if value[1] is None else (*value[1], expert_index))):
                    raise UltraNativeFactoryError("Nap adoption lost its original existing-level activation frontier")
                receiving.active_indices()
                nap_activation = value
            elif ticket.nap_activation is not None:
                raise UltraNativeFactoryError("non-appending Nap/ordinary growth cannot alter an existing level mask")
            def nap_attachment(module, children):
                # The sole named-child growth arm is the genuine recorded
                # receiving-memory attachment to this existing native FFN.
                if record.kind != "nap-expert" or type(module) is not native.SwiGLU or type(children) is not dict:
                    return False
                from .nap_memory import NapMemoryLevel
                decoder = self.root.get_submodule(record.target) if record.target else self.root
                ffn, level, interval, rank, expert = record.nap_memory
                levels = children.get("nap_levels")
                if (type(decoder) is not native.OmniDecoder or ffn >= len(decoder.blocks)
                        or decoder.blocks[ffn].feed_forward is not module or level != 0 or expert != 0
                        or "nap_levels" in module._modules or tuple(children) != (*module._modules, "nap_levels")
                        or any(children.get(name) is not child for name, child in module._modules.items())
                        or type(levels) is not nn.ModuleList or len(levels) != 1):
                    return False
                first = levels[0]
                return (type(first) is NapMemoryLevel and (first.width, first.rank, first.interval) == (record.geometry[0], rank, interval)
                    and len(first.experts) == len(first.routes) == 1)
            if (not results or len({id(result) for result in results}) != len(results)
                    or len({id(module) for module, _children in replacements}) != len(replacements)):
                raise UltraNativeFactoryError("Ultra adoption requires distinct fresh candidates and target containers")
            if any(id(module) not in known or (type(module) is not nn.ModuleList and not nap_attachment(module, children)) or type(children) is not dict
                   for module, children in replacements):
                raise UltraNativeFactoryError("Ultra growth must replace owned module-list maps explicitly")
            if any(not nap_attachment(module, children) and (tuple(children) != tuple(str(index) for index in range(len(children)))
                   or any(not isinstance(child, nn.Module) for child in children.values())
                   ) for module, children in replacements):
                raise UltraNativeFactoryError("Ultra adopted module-list maps must have canonical actual children")
            if any(len(children) <= len(module._modules) or
                   any(children.get(name) is not child for name, child in module._modules.items()) or
                   any(id(child) in known for child in tuple(children.values())[len(module._modules):])
                   for module, children in replacements):
                raise UltraNativeFactoryError("Ultra growth is append-only and must retain every existing module-list identity")
            if any(type(result) is not UltraNativeFactoryResult or result._closed or result._closing
                   or result is self.lifetime for result in results):
                raise UltraNativeFactoryError("Ultra growth candidates have no transferable live lifetime")
            if any(result.registry_domain._active or result.registry_domain._retired
                   or result.registry_domain._mutation_revision or result.registry_domain._boundary_thread is not None
                   for result in results):
                raise UltraNativeFactoryError("Ultra adoption candidates must be fresh quiescent factory lifetimes")
            new_plan, _future_bindings = self._plan(replacements)
            allowed = known | {id(module) for result in results for module in result.module.modules()}
            if any(id(module) not in allowed for module, _owners in new_plan):
                raise UltraNativeFactoryError("Ultra adoption introduces an unowned auxiliary module")
            future_owners = next(owners for module, owners in new_plan if module is self.root)
            expected = {id(owner) for owner in self.lifetime.owners}
            expected.update(id(owner) for result in results for owner in result.owners)
            if {id(owner) for owner in future_owners} != expected:
                raise UltraNativeFactoryError("Ultra adoption omits or invents a packed owner")
            if len({owner.owner_id for owner in future_owners}) != len(future_owners):
                raise UltraNativeFactoryError("Ultra growth owner identities collide")
            from .ultra_native_growth_journal import history_reserve
            if (record.ordinal != ticket.growth_counter or ticket.growth_counter != self._growth_counter
                    or record.namespace != ticket.namespace
                    or record.rng_after != ticket.generator.get_state().numpy().tobytes()):
                raise UltraNativeFactoryError("Ultra growth construction journal has a stale or mismatched frontier")
            history = self._growth_history + (record,)
            from .ultra_geometry_journal import append_event, history_reserve as geometry_reserve, history_signature
            geometry_history = append_event(self, record.kind, record, record.geometry[0])
            # Existing families remain exactly where they were. New candidate
            # subtrees have no such authority; no family transfer is invented.
            family_plans = tuple((key, {id(module): owners for module, owners in plan}) for key, plan in (
                (RECURRENCE_REGISTRY, self._recurrence_plan()), (SUBSTRATE_REGISTRY, self._substrate_plan()),
                (CORTICAL_REGISTRY, self._cortical_plan())))
            size = (8192 + len(new_plan) * 512 + sum(sys.getsizeof(owners) for _module, owners in new_plan)
                + history_reserve(history) + geometry_reserve(geometry_history))
        lease = self.resources.acquire(size, "Ultra atomic adopted subtree registries")
        committed = False
        try:
            _check(cancelled)
            changes = []
            for module, children in replacements:
                changes.append((module.__dict__, "_modules", True, module._modules, children))
            if nap_activation is not None:
                receiving, previous_mask, next_mask = nap_activation
                changes.append((receiving.__dict__, "active_experts", True, previous_mask, next_mask))
            for module, owners in new_plan:
                entries = [(OWNER_REGISTRY, owners or _MISSING_REGISTRY), (REGISTRY_DOMAIN, self)]
                entries.extend((key, values.get(id(module), ()) or _MISSING_REGISTRY) for key, values in family_plans)
                for key, value in entries:
                    changes.append((module.__dict__, key, key in module.__dict__, module.__dict__.get(key), value))
            parent = self.lifetime
            new_buffers = parent._buffer_leases + tuple(lease for result in results for lease in result._buffer_leases)
            new_metadata = parent._metadata_leases + tuple(lease for result in results for lease in result._metadata_leases)
            new_auxiliary = parent._auxiliary_bytes + sum(result._auxiliary_bytes for result in results)
            new_metadata_bytes = parent._metadata_bytes + sum(result._metadata_bytes for result in results)
            new_rng = ticket.generator
            with _domain_learned_locks(self, (*ticket.owners, *future_owners)), self._lock:
                if (self._mutation_revision != ticket.revision or self._current()[1] != ticket.bindings
                        or tuple(_signature(owner) for owner in ticket.owners) != ticket.signatures
                        or _family_boundary(self) != (ticket.family_owners, ticket.family_signatures)
                        or self._growth_counter != ticket.growth_counter
                        or history_signature(self._geometry_history) != ticket.geometry_signature
                        or nap_activation is not None and nap_activation[0].active_experts != nap_activation[1]
                        or self.generator.get_state().numpy().tobytes() != ticket.source_rng):
                    raise UltraNativeFactoryError("Ultra source changed before atomic growth publication")
                # A cancellation callback has no publication capability and
                # must have completed before these callback-free assignments.
                old_registry = self._registry_lease, self._registry_bytes
                parent_before = (parent.owners, parent._buffer_leases, parent._metadata_leases,
                                 parent._auxiliary_bytes, parent._metadata_bytes)
                domain_before = (self.generator, self._registry_lease, self._registry_bytes, self._mutation_revision,
                                 self._retired, self._growth_history, self._growth_counter, self._geometry_history)
                child_before = tuple((result, result._closed, result._transferred,
                    result._buffer_leases, result._metadata_leases, result.registry_domain._domain_lease) for result in results)
                retirements = list(self._retired)
                if old_registry[0] is not None:
                    retirements.append((old_registry[0], None, old_registry[1]))
                for result in results:
                    child_domain = result.registry_domain
                    if child_domain._domain_lease is not None:
                        retirements.append((child_domain._domain_lease, child_domain, child_domain._domain_bytes))
                try:
                    for target, key, _existed, _old, value in changes:
                        if value is _MISSING_REGISTRY: target.pop(key, None)
                        else: target[key] = value
                    parent.owners = tuple(future_owners)
                    parent._buffer_leases, parent._metadata_leases = new_buffers, new_metadata
                    parent._auxiliary_bytes, parent._metadata_bytes = new_auxiliary, new_metadata_bytes
                    self.generator = new_rng
                    self._registry_lease, self._registry_bytes = lease, size
                    self._retired = retirements
                    self._growth_history, self._growth_counter = history, ticket.growth_counter + 1
                    self._geometry_history = geometry_history
                    self._mutation_revision += 1
                    for result in results:
                        result._closed = result._transferred = True
                        result._buffer_leases = result._metadata_leases = ()
                        result.registry_domain._domain_lease = None
                    committed = ticket.committed = True
                except BaseException:
                    for target, key, existed, old, _value in reversed(changes):
                        if existed: target[key] = old
                        else: target.pop(key, None)
                    (parent.owners, parent._buffer_leases, parent._metadata_leases,
                     parent._auxiliary_bytes, parent._metadata_bytes) = parent_before
                    (self.generator, self._registry_lease, self._registry_bytes,
                     self._mutation_revision, self._retired, self._growth_history, self._growth_counter,
                     self._geometry_history) = domain_before
                    for result, closed, transferred, buffers, metadata, domain_lease in child_before:
                        result._closed, result._transferred = closed, transferred
                        result._buffer_leases, result._metadata_leases = buffers, metadata
                        result.registry_domain._domain_lease = domain_lease
                    raise
            return self._mutation_revision
        finally:
            if not committed:
                with self._lock: self._retired.append((lease, None, size))

    def _cleanup(self, *, committed):
        from .ultra_native_checkpoint import UltraNativeCheckpointCleanupError
        self._retirement_committed = committed
        while self._retired:
            lease, payload, _size = self._retired[0]
            try:
                lease.close() if isinstance(lease, UltraNativeFactoryResult) else lease.release()
            except Exception as error:
                failure = UltraNativeCheckpointCleanupError(len(self._retired), committed=committed)
                failure.retirement_owner = self.lifetime
                raise failure from error
            self._retired.pop(0)
        self._retirement_committed = False

    def retry_cleanup(self):
        with self._lock:
            if self._active:
                raise RuntimeError("cannot reenter active Ultra growth cleanup")
            self._active = True
            try:
                count = len(self._retired)
                self._cleanup(committed=self._retirement_committed)
                return count
            finally:
                self._active = False

    def close(self):
        with self._lock:
            if self._active: raise RuntimeError("cannot close an active Ultra growth domain")
            if self._registry_lease is not None:
                self._retired.append((self._registry_lease, None, self._registry_bytes))
                self._registry_lease, self._registry_bytes = None, 0
            if self._domain_lease is not None:
                self._retired.append((self._domain_lease, self.generator, self._domain_bytes))
                self._domain_lease = None
            self._cleanup(committed=True)


class UltraNativeFactoryResult:
    """The published new tree and its explicitly owned lifetime resources."""

    def __init__(self, root, owners, receipt, buffer_leases, metadata_lease, auxiliary_bytes, metadata_bytes, *, recurrence_owners=(), substrate_owners=(), cortical_regions=()):
        recurrence_owners = tuple(recurrence_owners)
        if recurrence_owners:
            from .ultra_spiking import UltraSTDPSynapses
            if (any(type(owner) is not UltraSTDPSynapses for owner in recurrence_owners)
                    or len({id(owner) for owner in recurrence_owners}) != len(recurrence_owners)):
                raise UltraNativeFactoryError("factory recurrence lifetime needs distinct exact UltraSTDPSynapses")
            actual = tuple(module for module in root.modules() if isinstance(module, UltraSTDPSynapses))
            if {id(owner) for owner in actual} != {id(owner) for owner in recurrence_owners}:
                raise UltraNativeFactoryError("factory recurrence lifetime differs from actual learned descendants")
        elif any(getattr(module, "_ultra_native_recurrence", False) for module in root.modules()):
            raise UltraNativeFactoryError("a learned recurrence cannot be accepted as fixed auxiliary metadata")
        self.module = root
        self.owners = tuple(owners)
        self.recurrence_owners = recurrence_owners
        self.substrate_owners = tuple(substrate_owners)
        actual_substrates = {id(owner): owner for module in root.modules() for owner in _direct_substrate_owners(module)}
        if self.substrate_owners:
            from .ultra_substrate import UltraNeuralSubstrate
            if (any(type(owner) is not UltraNeuralSubstrate for owner in self.substrate_owners)
                    or len({id(owner) for owner in self.substrate_owners}) != len(self.substrate_owners)
                    or set(actual_substrates) != {id(owner) for owner in self.substrate_owners}):
                raise UltraNativeFactoryError("factory substrate lifetime differs from actual exact plain owners")
        elif actual_substrates:
            raise UltraNativeFactoryError("a learned substrate cannot be fixed auxiliary metadata")
        self.cortical_regions = tuple(cortical_regions)
        cortical_plan(root, self.cortical_regions)
        self.cortical_owners = tuple(region.control_owner for region in self.cortical_regions)
        all_owners = (*self.owners, *self.recurrence_owners, *self.substrate_owners, *self.cortical_owners)
        if len({owner.owner_id for owner in all_owners}) != len(all_owners):
            raise UltraNativeFactoryError("projection and recurrent owners need distinct stable identities")
        self._receipt = receipt
        self._buffer_leases, self._metadata_lease = tuple(buffer_leases), metadata_lease
        self._auxiliary_bytes, self._closed = auxiliary_bytes, False
        self._metadata_bytes = metadata_bytes
        self._lock = threading.RLock()
        self._metadata_leases = (metadata_lease,)
        self._closing = self._transferred = False
        self.registry_domain = UltraRegistryDomain(self)

    def receipt(self):
        result = copy.deepcopy(self._receipt)
        result.update(currentPackedOwners=len(self.owners), registryMutationRevision=self.registry_domain.mutation_revision,
                      growthRngCheckpointed=False)
        if self.recurrence_owners:
            result.update(currentRecurrentOwners=len(self.recurrence_owners),
                recurrenceRegistryAttribute=RECURRENCE_REGISTRY, projectionOnlyCheckpointOmitsRecurrence=True,
                completeHostNeuralCheckpointVerified=False)
        if self.substrate_owners:
            result.update(currentSubstrateOwners=len(self.substrate_owners), substrateRegistryAttribute=SUBSTRATE_REGISTRY,
                projectionOnlyCheckpointOmitsSubstrate=True, completeHostNeuralCheckpointVerified=False)
        if self.cortical_regions:
            result.update(currentCorticalRegions=len(self.cortical_regions), currentCorticalOwners=len(self.cortical_owners),
                corticalRegistryAttribute=CORTICAL_REGISTRY, projectionOnlyCheckpointOmitsCortex=True,
                completeHostNeuralCheckpointVerified=False)
        return result

    def quiescent_growth(self, *, cancelled=None):
        return self.registry_domain.quiescent_growth(cancelled=cancelled)

    def retry_cleanup(self):
        if self._closing:
            raise RuntimeError("Ultra factory is closing; retry close instead")
        return self.registry_domain.retry_cleanup()

    def inventory(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Ultra native factory result is closed")
            owners = self.owners
        records = tuple({"ownerId": owner.owner_id, **owner.owned_payload_accounting()} for owner in owners)
        recurrences = tuple(owner.inventory() for owner in self.recurrence_owners)
        substrates = tuple(owner.inventory() for owner in self.substrate_owners)
        cortical = tuple(region.inventory() for region in self.cortical_regions)
        with self._lock:
            return {"owners": records, "ownerCount": len(records),
                    "packedOwnerPayloadBytes": sum(record["ownedPayloadBytes"] for record in records),
                    "auxiliaryBufferBytes": self._auxiliary_bytes,
                    "auxiliaryMetadataReserveBytes": len(self._buffer_leases) * 512,
                    "factoryMetadataReserveBytes": self._metadata_bytes,
                    "metadataReserveBytes": sum(record["metadataReserveBytes"] for record in records),
                    "registryDomainReserveBytes": self.registry_domain._domain_bytes,
                    "adoptedRegistryReserveBytes": self.registry_domain._registry_bytes,
                    "retiredRegistryReserveBytes": sum(size for _lease, _payload, size in self.registry_domain._retired),
                    "retiredAdoptionResourceReserveBytes": sum(size for _lease, _payload, size in self.registry_domain._retired),
                    "registryMutationRevision": self.registry_domain._mutation_revision, "growthRngCheckpointed": False,
                    "growthJournalEntries": len(self.registry_domain._growth_history),
                    "growthConstructionCounter": self.registry_domain._growth_counter,
                    "recurrentOwners": recurrences, "recurrentOwnerCount": len(recurrences),
                    "recurrentPackedLearnedBytes": sum(record["packedLearnedBytes"] for record in recurrences),
                    "recurrentControlBytes": sum(record["controlBytes"] for record in recurrences),
                    "recurrentTraceActivityBytes": sum((owner.pre_neurons + owner.post_neurons) * 4 + 16 for owner in self.recurrence_owners),
                    "projectionOnlyCheckpointOmitsRecurrence": bool(recurrences),
                    "substrateOwners": substrates, "substrateOwnerCount": len(substrates),
                    "projectionOnlyCheckpointOmitsSubstrate": bool(substrates),
                    "corticalRegions": cortical, "corticalRegionCount": len(cortical),
                    "corticalControlPayloadBytes": sum(record["controlOwner"]["ownedPayloadBytes"] for record in cortical),
                    "corticalViewMetadataReserveBytes": sum(record["viewMetadataReserveBytes"] for record in cortical),
                    "projectionOnlyCheckpointOmitsCortex": bool(cortical),
                    "legacyRuntimeIntegrationComplete": False, "processRssMeasured": False}

    def close(self):
        """Invalidate the returned tree only after its host has saved/discarded it."""
        with self._lock:
            if self._closed: return
        with self.registry_domain._execution_gate.exclusive("close"):
            with self._lock:
                if self.registry_domain._active:
                    raise RuntimeError("cannot close an active Ultra growth lifetime")
                self._closing = True
            try:
                for region in reversed(self.cortical_regions): region.close()
                for owner in reversed(self.substrate_owners): owner.retry_cleanup(); owner.close()
                for owner in reversed(self.recurrence_owners): owner.retry_cleanup(); owner.close()
                for owner in reversed(self.owners): owner.close()
                for lease in reversed(self._buffer_leases): lease.release()
                for lease in reversed(self._metadata_leases): lease.release()
                self.registry_domain.close()
            except BaseException as error:
                error.retirement_owner = self
                raise
            with self._lock:
                self._closed = True


def build_ultra_native_tree(source: nn.Module, *, owner_id: str,
                            resources: ResourceHooks | None = None,
                            executor: UltraProjectionExecutor | None = None,
                            cancelled: Callable[[], bool] | None = None) -> UltraNativeFactoryResult:
    """Build a separate Ultra tree; no old-tier constructor or source is patched.

    Eligible types and alias closure are checked before staging any destination.
    The caller owns a fresh, quiescent source tree for this operation. Concurrent
    packed changes are detected and never rolled back over the source's work.
    """
    if not isinstance(owner_id, str) or not owner_id or len(owner_id) > 128 or any(ord(char) < 32 for char in owner_id):
        raise UltraNativeFactoryError("factory owner namespace must be a stable identifier")
    if cancelled is not None and not callable(cancelled):
        raise UltraNativeFactoryError("factory cancellation must be callable")
    resources = resources or ResourceHooks()
    _check(cancelled)
    nodes, matrix_nodes, auxiliary, authority_keys = _preflight(source)
    registry_keys = _descendant_authorities(nodes, authority_keys)
    graph = tuple((identity, tuple((name, id(child)) for name, child in node.source._modules.items()))
                  for identity, node in nodes.items())
    auxiliary_boundary = {identity: _tensor_descriptor(value) for identity, value in auxiliary.items()}
    composite_boundary = {identity: (_tensor_descriptor(getattr(node.source,
        "_gain_index" if type(node.source) is native.RMSNorm else "_index")),
        node.source.eps if type(node.source) is native.RMSNorm else node.source.base)
        for identity, node in nodes.items() if type(node.source) in _COMPOSITE_TYPES}
    registry_bytes = sum(sys.getsizeof(keys) for keys in registry_keys.values() if keys)
    metadata_bytes = _metadata_bytes(nodes) + len(auxiliary) * 512 + registry_bytes
    metadata = resources.acquire(metadata_bytes, "Ultra fresh module tree metadata")
    owners, buffer_leases, memo, owner_cache, signatures, records = [], [], {}, {}, {}, []
    auxiliary_bytes = 0
    try:
        with native_parameter_read_only():
            for identity, node in nodes.items():
                if type(node.source) in _COMPOSITE_TYPES:
                    index_name = "_gain_index" if type(node.source) is native.RMSNorm else "_index"
                    index = getattr(node.source, index_name)
                    if any(byte for _offset, block in _read_bytes(index.view(torch.uint8), resources, cancelled)
                           for byte in block):
                        raise UltraNativeFactoryError("native gain/scalar has an invalid derived zero index")
            for node in matrix_nodes:
                _check(cancelled)
                source_module = node.source
                key = authority_keys[id(source_module)]
                if key not in owner_cache:
                    digest = hashlib.sha256((owner_id + "\x00" + node.path).encode("utf-8")).hexdigest()
                    owner, signature = _copy_owner(source_module, "ultra-native:" + digest,
                                                   resources, executor, cancelled)
                    owners.append(owner)
                    owner_cache[key] = owner
                    signatures[id(source_module)] = signature
                else:
                    owner = owner_cache[key]
                    signatures[id(source_module)] = _source_signature(source_module)
                if type(source_module) is native.PackedAdaptiveBitLinear:
                    replacement = UltraPackedLinear(owner)
                elif type(source_module) is native.PackedAdaptiveTernaryEmbedding:
                    replacement = UltraPackedEmbedding(owner, padding_idx=source_module.padding_idx,
                                                       dtype=source_module._packed_forward_scale.dtype)
                else:
                    replacement = _CONV_TYPES[type(source_module)](owner, source_module.in_channels, source_module.out_channels,
                        source_module.kernel_size, stride=source_module.stride, padding=source_module.padding,
                        dilation=source_module.dilation, groups=source_module.groups,
                        padding_mode=source_module.padding_mode, output_padding=source_module.output_padding)
                # Per-view train/eval modes must not toggle a shared owner's
                # learning permission for another independently trained view.
                replacement.training = source_module.training
                memo[id(source_module)] = replacement
                records.append({"sourcePath": node.path or "<root>", "sourceType": type(source_module).__name__,
                    "targetType": type(replacement).__name__, "ownerId": owner.owner_id,
                    "shape": owner.matrix.shape, "biasShape": None if owner.bias_matrix is None else owner.bias_matrix.shape,
                    "parallelContactIdsPreserved": True, "biasStoredSeparately": True})
            for identity, node in nodes.items():
                if type(node.source) is native.RMSNorm:
                    embedding = memo[id(node.source.scale_delta)]
                    replacement = ops.UltraRMSNorm(embedding.owner, eps=node.source.eps)
                    replacement.gain.offset = embedding
                    replacement.training = node.source.training
                    memo[identity] = replacement
                elif type(node.source) is native.PackedAdaptiveTernaryScalar:
                    embedding = memo[id(node.source.levels)]
                    replacement = ops.UltraPackedScalar(embedding.owner, base=node.source.base)
                    replacement.levels = embedding
                    replacement.training = node.source.training
                    memo[identity] = replacement
                elif identity not in memo:
                    memo[identity] = object.__new__(type(node.source))
            cloned_auxiliary = {}
            for identity, tensor in auxiliary.items():
                _check(cancelled)
                descriptor = _storage(tensor)
                if descriptor in cloned_auxiliary:
                    memo[identity] = cloned_auxiliary[descriptor]
                    continue
                size = tensor.numel() * tensor.element_size()
                lease = resources.acquire(size + 512, "Ultra copied auxiliary buffer")
                buffer_leases.append(lease)
                copied = torch.empty_like(tensor, requires_grad=False)
                flat, destination = tensor.detach().view(-1), copied.view(-1)
                elements = max(1, RAW_COPY_BYTES // tensor.element_size())
                for start in range(0, tensor.numel(), elements):
                    _check(cancelled)
                    scratch = resources.acquire(4096 + RAW_COPY_BYTES * 2, "Ultra bounded auxiliary buffer copy")
                    try:
                        destination[start:start + elements].copy_(flat[start:start + elements])
                    finally:
                        scratch.release()
                copied.requires_grad_(tensor.requires_grad)
                memo[identity] = copied
                cloned_auxiliary[descriptor] = copied
                auxiliary_bytes += size
            for identity, node in nodes.items():
                if type(node.source) not in (*_MATRIX_TYPES, *_COMPOSITE_TYPES):
                    memo[identity].__dict__.update({name: copy.deepcopy(value, memo) for name, value in node.source.__dict__.items()
                                                   if name not in (OWNER_REGISTRY, REGISTRY_DOMAIN)})
                if registry_keys[identity]:
                    # Operational refs only: never register another module or
                    # clone a stale source registry into the new owner closure.
                    memo[identity].__dict__[OWNER_REGISTRY] = tuple(owner_cache[key] for key in registry_keys[identity])
            _check(cancelled)
            current_graph = tuple((identity, tuple((name, id(child)) for name, child in node.source._modules.items()))
                                  for identity, node in nodes.items())
            if graph != current_graph or any(_source_signature(node.source) != signatures[id(node.source)] for node in matrix_nodes):
                raise UltraNativeFactoryError("source module/packed boundary changed before fresh tree publication")
            if any(_tensor_descriptor(value) != auxiliary_boundary[identity] for identity, value in auxiliary.items()):
                raise UltraNativeFactoryError("source auxiliary buffers changed before publication")
            if any((_tensor_descriptor(getattr(nodes[identity].source,
                    "_gain_index" if type(nodes[identity].source) is native.RMSNorm else "_index")),
                    nodes[identity].source.eps if type(nodes[identity].source) is native.RMSNorm else nodes[identity].source.base)
                   != before for identity, before in composite_boundary.items()):
                raise UltraNativeFactoryError("source gain/scalar configuration changed before publication")
            receipt = {"format": "omni-ultra-native-factory", "version": VERSION, "owner": owner_id,
                "sourceTreeChanged": False, "freshTreePublished": True, "converted": tuple(records),
                "moduleAliases": tuple((node.path or "<root>", tuple(node.aliases)) for node in nodes.values() if node.aliases),
                "uniquePackedOwners": len(owners), "fullFloatLearnedMatrixCreated": False,
                "registeredSubtrees": sum(bool(keys) for keys in registry_keys.values()),
                "ownerRegistryAttribute": OWNER_REGISTRY, "ownerRegistryMetadataReserveBytes": registry_bytes,
                "sourceStrengthRange": (1, 16), "destinationStrengthRange": (1, 26),
                "activationArithmetic": {"source": "per-row activity-int8 quantization",
                    "destination": "floating activity and packed integer contacts",
                    "fractionalLegacyForwardParity": False},
                "parallelNextIdPolicy": "preserve current IDs and reserve the source page-allocation epoch",
                "nativeRuntimeIntegrationComplete": False, "remainingCompatibilityGaps": _GAPS}
            return UltraNativeFactoryResult(memo[id(source)], owners, receipt, buffer_leases, metadata,
                                            auxiliary_bytes, metadata_bytes)
    except BaseException:
        for owner in reversed(owners): owner.close()
        for lease in reversed(buffer_leases): lease.release()
        metadata.release()
        raise


__all__ = ["UltraNativeFactoryError", "UltraNativeFactoryResult", "UltraRegistryDomain", "build_ultra_native_tree"]
