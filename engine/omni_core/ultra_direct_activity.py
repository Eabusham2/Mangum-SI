"""Owned contiguous Ultra activity reads without offset uploads/FP32 copies.

The existing typed load, ascending product/add sequence, packed parameters and
output epilogue are unchanged. Unknown compiler/dispatch/layout/source methods
keep the original gather path. Only metadata views are made under a live read
fence; there is no unaccounted device allocation or floating learned matrix.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import deque
import math
import sys
import threading
import time
import types
import weakref

import torch

from .metal_compile_mode import witnessed_safe_metal_compile
from .ultra_temporal import UltraTemporalPause
from . import execution_instrumentation as _instrumentation
from . import exact_prefix_reuse as _prefix


_U32 = (1 << 32) - 1
_CALLBACK_QUERY = _instrumentation.python_callbacks_clear
_CALLBACK_CODE = _CALLBACK_QUERY.__code__
_REGISTRY_API_QUERY = _prefix.native_pure_helper_api_codes
_REGISTRY_API_QUERY_CODE = _REGISTRY_API_QUERY.__code__
_REGISTRY_API_CODES = _REGISTRY_API_QUERY()
_COMPILE_NAMESPACE = witnessed_safe_metal_compile.__globals__
_COMPILE_CODES = _prefix.native_pure_helper_codes(_COMPILE_NAMESPACE)
_BASE_SOURCES = ("offload", "device_resources", "shared_resource_ledger", "ultra_device_resources",
    "managed_process_memory", "darwin_memory", "darwin_process_memory", "device_topology",
    "demand_allocation", "developmental_growth_allocation", "accelerator_storage",
    "optional_native_execution", "graph_npu", "packed_native_kernel", "ultra_device_activity",
    "ultra_device_projection", "ultra_float_projection_kernel", "ultra_packed_tile_cache")


def _definitions(module):
    """Consume original definition witnesses from the existing native registry."""
    if type(module) is not types.ModuleType: return None
    namespace = vars(module)
    snapshot = namespace.get("_DIRECT_ACTIVITY_DEFINITIONS")
    if snapshot is not None:
        if not _prefix.register_native_pure_helpers(namespace, definitions=snapshot): return None
    return _prefix.native_pure_helper_codes(namespace)


def _native_class(module, name):
    # _definitions has already checked the original module/class identity.
    value = vars(module).get(name)
    return value if isinstance(value, type) else None


def _plain(owner, expected):
    if type(owner) is not expected: return None
    fields = _prefix._owner_dictionary(owner)
    if fields is None: return None
    for cls in expected.__mro__:
        for name, member in vars(cls).items():
            if name in fields and (type(member) is types.FunctionType or isinstance(member, (property, staticmethod, classmethod))):
                return None
    return fields


def _plain_metadata(value):
    pending, visited = [value], 0
    while pending:
        current = pending.pop()
        visited += 1
        if visited > 8192: return False
        kind = type(current)
        if current is None or any(kind is native for native in (bool, int, float, str, bytes)): continue
        remaining = 8192 - visited - len(pending)
        if kind is tuple or kind is list:
            if len(current) > remaining: return False
            pending.extend(current)
        elif kind is dict:
            if len(current) > remaining: return False
            if any(type(key) is not str for key in current): return False
            pending.extend(current.values())
        else: return False
    return True


def _ram_lease(value, policy_module, ledger_module, ledger):
    if value is None: return True
    wrapper = _plain(value, _native_class(policy_module, "_PolicyResourceLease"))
    if wrapper is None: return False
    actual = _plain(wrapper.get("_lease"), _native_class(ledger_module, "SharedAllocationLease"))
    return (actual is not None and actual.get("ledger") is ledger and type(actual.get("kind")) is str and actual["kind"] == "ram"
        and type(actual.get("token")) is str and _plain_metadata(wrapper.get("status")))


def _native_lease_callbacks(fields, allocator, source, policy_module, ledger_module, ledger):
    leases = fields.get("_leases")
    if type(leases) is not dict: return False
    for lease in leases.values():
        kind = type(lease)
        if kind is not _native_class(source, "_DeviceLease") and kind is not _native_class(source, "_DeviceBatchLease"): return False
        state = _plain(lease, kind)
        if (state is None or state.get("owner") is not allocator or type(state.get("closed")) is not bool
                or state.get("unused_ram_retirement") is not None
                or not _ram_lease(state.get("ram"), policy_module, ledger_module, ledger)): return False
        native = _plain(state.get("native"), _native_class(ledger_module, "SharedDeviceAllocationLease"))
        if native is None or native.get("ledger") is not ledger: return False
        observer = native.get("observer")
        if (type(observer) is not types.FunctionType
                or observer.__code__ is not vars(source).get("_DIRECT_ACTIVITY_NATIVE_OBSERVER_CODE")
                or observer.__globals__ is not vars(source) or observer.__defaults__ is not None
                or observer.__kwdefaults__ is not None): return False
        try: closed = dict(zip(observer.__code__.co_freevars, (cell.cell_contents for cell in observer.__closure__ or ())))
        except ValueError: return False
        if (closed.get("self") is not allocator or type(closed.get("device")) is not str or closed["device"] != "mps"
                or type(closed.get("grant")) is not dict or type(closed.get("host_status")) is not dict
                or not _plain_metadata(closed["grant"]) or not _plain_metadata(closed["host_status"])): return False
    return True


def _cache_callbacks(caches, allocator, cache_module, policy_module, ledger_module, ledger, *, current_owner=None, snapshot=None):
    kind = _native_class(cache_module, "_PackedTiles")
    tile_kind = _native_class(cache_module, "_Tile")
    owner_module = sys.modules.get(__package__ + ".ultra_torch")
    source_module = sys.modules.get(__package__ + ".ultra_device_resources")
    projection_module = sys.modules.get(__package__ + ".ultra_device_projection")
    if type(source_module) is not types.ModuleType or type(projection_module) is not types.ModuleType: return False
    owner_fields = snapshot_fields = None
    current_reference = None
    allocator_fields = _prefix._owner_dictionary(allocator)
    leases = None if allocator_fields is None else allocator_fields.get("_leases")
    if type(leases) is not dict: return False
    for reference in caches:
        if type(reference) is not weakref.ReferenceType: return False
        cache = reference()
        if cache is None: continue
        if type(cache) is not kind: return False
        # Only original native slot descriptors may read this metadata. A
        # replaced descriptor is not allowed to run while proving itself.
        slots = ("allocator", "owner", "source", "resources", "binding", "metadata", "entries", "borrowers", "closed")
        descriptors = {name: vars(kind).get(name) for name in slots}
        if any(type(value) is not types.MemberDescriptorType for value in descriptors.values()): return False
        state = {name: descriptors[name].__get__(cache, kind) for name in slots}
        if owner_fields is None:
            original = _definitions(owner_module)
            if original is None or not _observers_clear(original): return False
            owner_kind = _native_class(owner_module, "UltraTorchMatrixOwner")
            snapshot_kind = _native_class(owner_module, "UltraProjectionSnapshot")
            owner_fields, snapshot_fields = _plain(current_owner, owner_kind), _plain(snapshot, snapshot_kind)
            if (owner_fields is None or snapshot_fields is None or owner_fields.get("_closed") is not False
                    or snapshot_fields.get("closed") is not False or snapshot_fields.get("retirement_owner") is not current_owner):
                return False
            # Never resolve a foreign owner weakref: doing so can change its
            # original last-reference/finalizer timing. This argument is the
            # owner already held by the ordinary full project call.
            current_reference = weakref.ref(current_owner)
        if (type(state["owner"]) is not weakref.ReferenceType or state["owner"] is not current_reference
                or state["source"] is not owner_fields.get("_matrix")
                or state["source"] is not snapshot_fields.get("authority_matrix")
                or state["resources"] is not owner_fields.get("resources")):
            return False
        from collections import OrderedDict
        if (state["allocator"] is not allocator or type(state["entries"]) is not OrderedDict
                or type(state["borrowers"]) is not int or type(state["closed"]) is not bool
                or not _ram_lease(state["metadata"], policy_module, ledger_module, ledger)): return False
        binding, methods = state["binding"], vars(projection_module).get("_PACKED_CACHE_METHODS")
        if (type(binding) is not tuple or len(binding) != 8 or any(type(item) is not int for item in binding[:6])
                or type(owner_fields.get("_epoch")) is not int or type(owner_fields.get("revision")) is not int
                or binding[0] != owner_fields["_epoch"] or binding[1] != owner_fields["revision"]
                or binding[2] != id(state["source"]) or binding[3] != id(allocator)
                or binding[4] != id(allocator_fields.get("policy")) or binding[5] != id(allocator_fields.get("manager"))
                or type(binding[6]) is not tuple or not _plain_metadata(binding[6]) or binding[7] is not methods): return False
        tile_slots = ("values", "frontiers", "leases", "borrowers")
        tile_descriptors = {name: vars(tile_kind).get(name) for name in tile_slots}
        if any(type(value) is not types.MemberDescriptorType for value in tile_descriptors.values()): return False
        base = vars(torch._C.TensorBase)
        storage_id = vars(torch._C).get("_storage_id")
        if type(storage_id) is not types.BuiltinFunctionType or storage_id.__name__ != "_storage_id": return False
        if any(type(base.get(name)) is not types.GetSetDescriptorType for name in ("dtype", "device", "ndim", "_version")):
            return False
        if any(type(base.get(name)) is not types.MethodDescriptorType for name in ("storage_offset", "numel")): return False
        for key, value in state["entries"].items():
            if (type(key) is not tuple or len(key) != 4 or any(type(item) is not int for item in key)
                    or type(value) is not tile_kind): return False
            tile = {name: tile_descriptors[name].__get__(value, tile_kind) for name in tile_slots}
            if (type(tile["borrowers"]) is not int or type(tile["values"]) is not tuple
                    or type(tile["frontiers"]) is not tuple or type(tile["leases"]) is not tuple
                    or len(tile["values"]) != 2 or len(tile["frontiers"]) != 2 or len(tile["leases"]) != 2): return False
            for tensor, frontier, lease in zip(tile["values"], tile["frontiers"], tile["leases"]):
                if (type(tensor) is not torch.Tensor or type(frontier) is not tuple or len(frontier) != 5
                        or any(type(item) is not int for item in frontier)): return False
                metadata = _prefix._owner_dictionary(tensor)
                if metadata is None or len(metadata): return False
                # The already-proven native modes have no callbacks. These
                # immutable TensorBase metadata calls issue no command or new
                # storage; no Python Storage wrapper/finalizer is acquired.
                with torch._C._DisableTorchDispatch(), torch._C.DisableTorchFunction():
                    if (base["dtype"].__get__(tensor) is not torch.uint8 or base["ndim"].__get__(tensor) != 1
                            or base["device"].__get__(tensor).type != "mps"): return False
                    actual = (id(tensor), base["_version"].__get__(tensor), storage_id(tensor),
                        base["storage_offset"](tensor), base["numel"](tensor))
                if actual != frontier: return False
                lease_kind = _native_class(source_module, "_DeviceLease")
                lease_fields = _plain(lease, lease_kind)
                native = None if lease_fields is None else _plain(lease_fields.get("native"),
                    _native_class(ledger_module, "SharedDeviceAllocationLease"))
                token = None if native is None else native.get("token")
                if (lease_fields is None or type(token) is not str or leases.get(token) is not lease
                        or lease_fields.get("owner") is not allocator or lease_fields.get("closed") is not False
                        or lease_fields.get("bound") is not True or type(lease_fields.get("weak")) is not int
                        or lease_fields["weak"] != frontier[2]): return False
    return True


def _native_resources(allocator, activity, *, current_owner=None, snapshot=None):
    """Actual initialized native chain; no getter, admission or grant query."""
    modules = [sys.modules.get(__package__ + "." + name) for name in _BASE_SOURCES]
    modules.append(sys.modules.get("accelerator_bootstrap"))
    codes = []
    for module in modules:
        part = _definitions(module)
        if part is None or not _observers_clear(part): return None
        codes.append(part)
    by_name = {module.__name__.rpartition(".")[2]: module for module in modules}
    source = by_name["ultra_device_resources"]
    fields = _plain(allocator, _native_class(source, "UltraDeviceResources"))
    if (fields is None or fields.get("_busy") is not False or fields.get("_closed") is not False
            or fields.get("_byte_storage_only") is not False or fields.get("_factory_thread") is not None
            or fields.get("_cache_growth") is not None or fields.get("_cache_zero_retirement") is not None
            or fields.get("_cache_uncertain_shrink") is not None):
        return None
    # Reclamation can enter another owner's callbacks. This small direct path
    # does not certify those optional clients or pending retirement work.
    for name, expected in (("_retired_ram", deque), ("_runtime_transfers", list), ("_packed_tile_retirement_pending", set)):
        value = fields.get(name)
        if type(value) is not expected or len(value): return None
    caches = fields.get("_packed_tile_caches")
    cache_fields = _prefix._owner_dictionary(caches) if type(caches) is weakref.WeakSet else None
    if (cache_fields is None or type(cache_fields.get("data")) is not set
            or fields.get("_reclaiming_packed_tiles") is not False):
        return None
    policy, manager = fields.get("policy"), fields.get("manager")
    policy_fields = _plain(policy, _native_class(by_name["offload"], "ResourcePolicy"))
    manager_fields = _plain(manager, _native_class(by_name["device_resources"], "DeviceResourceManager"))
    if (policy_fields is None or manager_fields is None or "reading_provider" not in policy_fields
            or policy_fields.get("reading_provider") is not None
            or policy_fields.get("device_resources") is not manager or manager_fields.get("policy") is not policy
            or manager_fields.get("torch") is not torch or "topology_provider" not in manager_fields
            or manager_fields.get("topology_provider") is not None
            or manager_fields.get("regional_execution_provider") is not None):
        return None
    ledger = policy_fields.get("_shared_ledger_instance")
    ledger_module = by_name["shared_resource_ledger"]
    ledger_fields = _plain(ledger, _native_class(ledger_module, "SharedResourceLedger"))
    if (ledger_fields is None or ledger_fields.get("process_alive") is not vars(ledger_module).get("_DIRECT_ACTIVITY_LEDGER_ALIVE")
            or ledger_fields.get("now_ns") is not vars(ledger_module).get("_DIRECT_ACTIVITY_LEDGER_CLOCK")
            or vars(time).get("time_ns") is not ledger_fields.get("now_ns")):
        return None
    if (not _native_lease_callbacks(fields, allocator, source, by_name["offload"], ledger_module, ledger)
            or not _cache_callbacks(cache_fields["data"], allocator, by_name["ultra_packed_tile_cache"],
                by_name["offload"], ledger_module, ledger, current_owner=current_owner, snapshot=snapshot)):
        return None
    managed = by_name["managed_process_memory"]
    sampler = vars(managed).get("_default_sampler")
    sampler_fields = _plain(sampler, _native_class(managed, "ManagedProcessMemorySampler"))
    pin = vars(managed).get("_default_sampler_pin")
    clock = vars(managed).get("_DIRECT_ACTIVITY_SAMPLER_CLOCK")
    if (sampler_fields is None or type(pin) is not tuple or len(pin) != 2
            or type(pin[0]) is not weakref.ReferenceType or pin[0]() is not sampler
            or pin[1] is not vars(managed).get("_default_sampler_key")
            or "provider" not in sampler_fields or "owner_inventory_provider" not in sampler_fields
            or sampler_fields.get("provider") is not None or sampler_fields.get("owner_inventory_provider") is not None
            or sampler_fields.get("now") is not clock or vars(time).get("monotonic") is not clock):
        return None
    if sampler_fields.get("brain_scope") is True:
        for name in (__package__ + ".owner_process_inventory", "managed_memory_inventory",
                __package__ + ".device_family_accounting", "device_usage_scope"):
            part = _definitions(sys.modules.get(name))
            if part is None or not _observers_clear(part): return None
            codes.append(part)
    for module, cls in ((by_name["offload"], type(policy)), (by_name["device_resources"], type(manager)),
            (ledger_module, type(ledger)), (source, type(allocator))):
        names = vars(module).get("_DIRECT_ACTIVITY_RESOURCE_METHODS")
        if type(names) is not tuple or not names or any(not _prefix.canonical_pure_type(cls, name) for name in names):
            return None
    return tuple(codes)


def _owned(allocator):
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
    from torch.overrides import _get_current_function_mode_stack
    from . import ultra_device_activity as module
    if _definitions(module) is None: return None
    queries = vars(module).get("_DIRECT_ACTIVITY_STACK_QUERIES")
    if (type(queries) is not tuple or len(queries) != 4
            or _get_current_dispatch_mode_stack is not queries[0] or queries[0].__code__ is not queries[1]
            or _get_current_function_mode_stack is not queries[2] or queries[2].__code__ is not queries[3]
            or vars(module).get("_ACTIVE") is not vars(module).get("_DIRECT_ACTIVITY_ACTIVE_CONTEXT")
            or threading.get_ident is not vars(module).get("_DIRECT_ACTIVITY_THREAD_IDENT")):
        return None
    if not _observers_clear((queries[1], queries[3])): return None
    activity = module.current_device_activity()
    state = _plain(activity, _native_class(module, "UltraDeviceActivity"))
    if state is None: return None
    factories = state.get("_factories")
    factory_state = _plain(factories, _native_class(module, "_Factories"))
    dispatch, functions = queries[0](), queries[2]()
    if (factory_state is None or state.get("allocator") is not allocator or state.get("_phase") is not None
            or type(state.get("thread")) is not int or state["thread"] != threading.get_ident()
            or factory_state.get("activity") is not activity
            or len(dispatch) != 1 or dispatch[0] is not activity or len(functions) != 1 or functions[0] is not factories
            or not _prefix.canonical_pure_type(type(activity), "__torch_dispatch__")
            or not _prefix.canonical_pure_type(type(factories), "__torch_function__")):
        return None
    return activity


def _observers_clear(codes=()):
    if (_DIRECT_CALLBACK_CODES is None or _REGISTRY_API_CODES is None or _COMPILE_CODES is None
            or _instrumentation.python_callbacks_clear is not _CALLBACK_QUERY or _CALLBACK_QUERY.__code__ is not _CALLBACK_CODE
            or _prefix.native_pure_helper_api_codes is not _REGISTRY_API_QUERY
            or _REGISTRY_API_QUERY.__code__ is not _REGISTRY_API_QUERY_CODE):
        return False
    if not _CALLBACK_QUERY((*_DIRECT_CALLBACK_CODES, *_REGISTRY_API_CODES, *_COMPILE_CODES, *codes)):
        return False
    if _REGISTRY_API_QUERY() is not _REGISTRY_API_CODES: return False
    current = _prefix.native_pure_helper_codes(_COMPILE_NAMESPACE)
    return (current is not None and len(current) == len(_COMPILE_CODES)
        and all(actual is original for actual, original in zip(current, _COMPILE_CODES)))


def _frontier(value):
    return (id(value), value._version, value.untyped_storage()._cdata, value.storage_offset(),
        tuple(value.shape), tuple(value.stride()), value.dtype, value.device)


@contextmanager
def direct_activity(allocator, value, start, count, column, width, *, storage, methods, original, enabled,
                    current_owner=None, snapshot=None):
    """Yield (storage view, element offset, sample stride), or ordinary None."""
    if (type(enabled) is not bool or not enabled or sys.platform != "darwin" or not _observers_clear()
            or not witnessed_safe_metal_compile()):
        yield None
        return
    if (type(methods) is not tuple or type(original) is not tuple or len(methods) != 4 or len(original) != 4
            or storage is not methods[2] or any(type(issued) is not tuple or len(issued) != 2
                or actual is not issued[0] or getattr(actual, "__code__", None) is not issued[1]
                for actual, issued in zip(methods, original))):
        yield None
        return
    try:
        activity = _owned(allocator)
        resources = None if activity is None else _native_resources(allocator, activity,
            current_owner=current_owner, snapshot=snapshot)
        eligible = resources is not None and all(_observers_clear(codes) for codes in resources)
    except InterruptedError:
        raise
    except (AttributeError, MemoryError, RuntimeError, TypeError, ValueError):
        eligible = False  # Optional metadata cannot replace the original gather/error path.
    if not eligible:
        yield None
        return
    if (type(value) is not torch.Tensor or value.device.type != "mps" or value.ndim < 1
            or value.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or value.layout != torch.strided or not value.is_contiguous() or value.stride(-1) != 1
            or value.is_conj() or value.is_neg() or torch._is_functional_tensor(value)
            or torch.jit.is_tracing() or torch.jit.is_scripting() or torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active() or not allocator.owns_storage(value)
            or any(type(item) is not int for item in (start, count, column, width))
            or start < 0 or count < 1 or start + count > math.prod(value.shape[:-1])
            or column < 0 or width < 1 or column + width > value.shape[-1]):
        yield None
        return
    stride = value.shape[-1]
    first = value.storage_offset() + start * stride + column
    last = first + (count - 1) * stride + width - 1
    if min(first, stride) < 0 or max(first, stride, last) > _U32 or last >= value.untyped_storage().nbytes() // value.element_size():
        yield None
        return
    try: before = _frontier(value)
    except RuntimeError:
        yield None
        return
    with allocator.read_fence((value,)) as pins:
        source = storage(pins[0])
        yield source, first, stride
        if before != _frontier(value):
            raise UltraTemporalPause("Ultra direct source activity changed during its owned projection read")


_DIRECT_CALLBACK_CODES = _instrumentation.callback_code_tree(tuple(function.__code__
    for function in (_definitions, _native_class, _plain, _plain_metadata, _ram_lease,
        _native_lease_callbacks, _cache_callbacks, _native_resources, _owned, _frontier,
        _observers_clear, direct_activity, direct_activity.__wrapped__, _CALLBACK_QUERY,
        _instrumentation._sys_query, _instrumentation._monitor_query, _prefix._owner_dictionary,
        _prefix.canonical_pure_type, _prefix._callable_state, _prefix.native_pure_helper_codes,
        _prefix.register_native_pure_helpers, _prefix._helper_definitions_current, _prefix._helper_current,
        _prefix._helper_state, _prefix._helper_class_namespace)))
