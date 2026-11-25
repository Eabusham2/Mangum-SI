"""Use one real CPU projection scratch grant for successive paged tile stages.

The original staging extent and every file/page/reader operation stay in
place. The inner tile only borrows the live, sufficient outer RAM grant; it
owns no token or release. Unknown resource hooks and observed execution keep
the two original grants.
"""
from __future__ import annotations

import gc
from functools import partial
import hashlib
import sys
from types import CodeType, FunctionType, MethodType

import torch

from . import jsonl_span_runtime as _observer
from . import ultra_connections as _resident
from . import ultra_native_kernel as _kernel
from . import ultra_paged_connections as _pages
from . import ultra_source_initialization as _source
from . import trusted_backend_extensions as _extension
from .offload import ResourcePolicy, _PolicyResourceLease
from .shared_resource_ledger import SharedAllocationLease, SharedResourceLedger
from .ultra_connections import MAX_TILE_CONTACTS, UltraConnectionMatrix
from .ultra_host_resources import UltraHostResources
from .ultra_paged_connections import UltraPagePool, UltraPagedConnectionMatrix, _GuardedResources, _Pin
from .ultra_temporal import ResourceHooks, UltraTemporalPause, _Lease
from .ultra_torch_layout import ROW_TILE, COLUMN_TILE


_PURPOSE = "Ultra tensor packed projection tile"
_STOCK_PLATFORM = (sys.platform == "darwin" and sys.implementation.name == "cpython"
    and sys.version_info[:3] == (3, 11, 9) and sys.byteorder == "little"
    and torch.__version__ == "2.10.0" and getattr(torch.version, "git_version", None)
    == "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0")
_HOST_RESERVE, _HOST_DEVICE = UltraHostResources.reserve_ram, UltraHostResources.device_allocator
_ISSUER = _source.source_resource_reservation
_NATIVE_OBSERVERS = _extension.ordinary_native_observers_qualified
_RESERVE_RELEASE_CODE = next(value for value in ResourceHooks.acquire.__code__.co_consts
    if type(value) is CodeType and value.co_name == "<lambda>")
_RESERVE_RELEASE_ID = id(_RESERVE_RELEASE_CODE)
_PROFILE, _TRACE = _observer.PROFILE, _observer.TRACE
_profile, _trace = _observer.profile, _observer.trace
_DYNAMIC_DEPTH = torch._C._functorch.get_dynamic_layer_stack_depth
_DISPATCH_DEPTH = torch._C._len_torch_dispatch_stack
_FUNCTION_DEPTH = torch._C._len_torch_function_stack
_PROFILER = torch.autograd._profiler_enabled
_PINS = tuple((cls, name, fn, code, id(code), default, None if default is None else id(default), keyword,
        None if keyword is None else id(keyword)) for cls, names in (
    (ResourcePolicy, ("reserve_ram", "status")), (SharedResourceLedger, ("reserve",)),
    (UltraHostResources, ("reserve_ram", "device_allocator")), (ResourceHooks, ("acquire",)),
    (_GuardedResources, ("acquire",)), (UltraPagePool, ("_temporary",)),
    (UltraPagedConnectionMatrix, ("resident_tile", "_tile_geometry", "_resident_base_tile")),
    (_source, ("source_resource_reservation",)), (_extension, ("ordinary_native_observers_qualified",)))
    for name in names for fn in (getattr(cls, name),)
    for code, default, keyword in ((fn.__code__, fn.__defaults__, fn.__kwdefaults__),))
_TEMPORARY_BODY = UltraPagePool._temporary.__wrapped__
_TEMPORARY_BODY_CODE = _TEMPORARY_BODY.__code__
_REPEAT_STREAMS = _pages._ROLES[3:]
_REPEAT_ROLES, _REPEAT_ENDPOINTS, _REPEAT_HASH = _pages._ROLES, _pages._ENDPOINT, hashlib.sha256
# Only the measured larger owner broadens the pre-admission census. The
# five original one-page/SHA proofs and the empty-contact bound stay literal.
_MAX_PAGED_REPEAT_SLOTS = 1024
_LARGE_PAGED_REPEAT_GEOMETRY = (128, 1024)
_REPEAT_TYPES = (_pages._PagedParallel, _pages._Stream, _pages._Page, _pages._Batch, _pages._CacheEntry)
_REPEAT_MAPPING = _pages.MappingProxyType
_REPEAT_SOURCE = _pages._canonical_packed_slice_source
_REPEAT_SOURCE_ID = id(_REPEAT_SOURCE.__code__)
_REPEAT_READS = tuple((name, fn, code, id(code), keywords, None if keywords is None else id(keywords))
    for name in ("iter_contacts", "iter_contact_slots", "_slot", "_contact")
    for fn in (_REPEAT_TYPES[0].__dict__[name],) for code, keywords in ((fn.__code__, fn.__kwdefaults__),))
_REPEAT_ATTRIBUTES = tuple((owner, name, owner.__dict__.get(name)) for owner, names in (
    (_REPEAT_TYPES[0], ("matrix", "slots", "active")), (UltraPagedConnectionMatrix, ("parallel",)))
    for name in (*names, "__getattribute__", "__getattr__", "__dict__"))
_EMPTY_REPEAT_CONTACT_TYPE = _pages.UltraContact
_EMPTY_REPEAT_CONTACT_FIELDS = tuple((name, _EMPTY_REPEAT_CONTACT_TYPE.__dict__.get(name))
    for name in ("__new__", "__setattr__", "__del__", "__dict__"))
_EMPTY_REPEAT_SUM, _EMPTY_REPEAT_ZIP = sum, zip
_MEASURED_EMPTY_B1_PROJECTIONS = frozenset(((96, 768),))
_GC_COUNT, _GC_THRESHOLD = gc.get_count, gc.get_threshold
_repeat_gc_count, _repeat_gc_threshold = partial(_GC_COUNT), partial(_GC_THRESHOLD)
_INCREMENTAL_REPEAT_GEOMETRIES = frozenset(((64, 512), (64, 672)))
_DENSE_REPEAT_VALIDATION_GEOMETRIES = frozenset(((64, 512), (64, 672)))
_WARM_PROJECTION_REPEAT_GEOMETRY = (128, 1024)
_INCREMENTAL_REPEAT_LAYOUT = (_resident.UltraContact, _resident.UltraParallelContacts,
    _resident.ULTRA_STRENGTH_CODEBOOK, _resident._CONTACT_ENDPOINT, _resident.replace)
_INCREMENTAL_CONTACT_PROPERTIES = tuple((name, _resident.UltraContact.__dict__.get(name))
    for name in ("__new__", "__setattr__", "__getattr__", "__getattribute__"))
_PACK_KEYWORDS = _resident._pack.__kwdefaults__
_PACK_KEYWORDS_ID = id(_PACK_KEYWORDS)
_INCREMENTAL_REPEAT_FUNCTIONS = tuple((owner, name, fn, code, id(code)) for owner, names in (
    (_resident, ("_pack", "_stride", "_read", "_write", "_integer", "_parallel_append_records")),
    (UltraConnectionMatrix, ("with_parallel_contact", "with_parallel_contacts")),
    (_resident.UltraParallelContacts, ("iter_contacts", "__len__")),
    (_resident.UltraContact, ("__init__",)),
) for name in names for fn in (getattr(owner, name),) for code in (fn.__code__,))


def _quiet():
    return (sys.getprofile is _PROFILE and sys.gettrace is _TRACE and _profile() is None and _trace() is None
        and not gc.callbacks and _observer.configured() and not _PROFILER() and not _DYNAMIC_DEPTH()
        and not _DISPATCH_DEPTH() and not _FUNCTION_DEPTH()
        and torch.autograd._profiler_enabled is _PROFILER
        and torch._C._functorch.get_dynamic_layer_stack_depth is _DYNAMIC_DEPTH
        and torch._C._len_torch_dispatch_stack is _DISPATCH_DEPTH
        and torch._C._len_torch_function_stack is _FUNCTION_DEPTH
        and not torch.is_grad_enabled() and not torch.is_autocast_enabled("cpu"))


def _append_packed_repeat(result, row, column, contact):
    """Extend canonical prefix bytes, keeping each old constructor/validator."""
    parent = result.parallel
    if (type(result) is not UltraConnectionMatrix
            or type(parent) is not _INCREMENTAL_REPEAT_LAYOUT[1] or type(contact) is not _INCREMENTAL_REPEAT_LAYOUT[0]
            or _resident.UltraConnectionMatrix is not UltraConnectionMatrix
            or not all(live is original for live, original in zip((_resident.UltraContact,
                _resident.UltraParallelContacts, _resident.ULTRA_STRENGTH_CODEBOOK,
                _resident._CONTACT_ENDPOINT, _resident.replace), _INCREMENTAL_REPEAT_LAYOUT))
            or not _quiet() or not _extension.ordinary_native_observers_qualified()
            or gc.get_count is not _GC_COUNT or gc.get_threshold is not _GC_THRESHOLD
            or _repeat_gc_threshold()[0] - _repeat_gc_count()[0] < 64
            or any(_resident.UltraContact.__dict__.get(name) is not expected
                for name, expected in _INCREMENTAL_CONTACT_PROPERTIES)
            or not all(getattr(owner, name) is fn and _observer.matches(fn, address)
                for owner, name, fn, _code, address in _INCREMENTAL_REPEAT_FUNCTIONS)
            or not _observer.matches_kwdefaults(_resident._pack, _PACK_KEYWORDS_ID)
            or len(_PACK_KEYWORDS) != 1 or "_after_first" not in _PACK_KEYWORDS
            or _PACK_KEYWORDS["_after_first"] is not None):
        return result.with_parallel_contact(row, column, sign=contact.sign,
            strength=contact.strength, resistance=contact.resistance)

    previous = len(parent.endpoints) // _resident._CONTACT_ENDPOINT.size if type(parent.endpoints) is bytes else 0
    streams = parent.signs, parent.strengths, parent.resistance
    if (not previous or parent.next_id != previous or len(parent.endpoints) != previous * _resident._CONTACT_ENDPOINT.size
            or not all(type(stream) is bytes and len(stream) == _resident._stride(previous, width)
                for stream, width in zip(streams, (2, 5, 4)))):
        return result.with_parallel_contact(row, column, sign=contact.sign,
            strength=contact.strength, resistance=contact.resistance)
    return _extend_packed_repeat(result, parent, previous, streams, row, column, contact)


def _extend_packed_repeat(result, parent, previous, streams, row, column, contact):
    # Same record checks, before any new packed-field write. The constructors
    # below still perform the literal stream and endpoint validation, including
    # its audit events. Only the repack of already accepted digits is removed.
    record, = _resident._parallel_append_records((_resident.UltraContact(row, column,
        contact.sign, contact.strength, contact.resistance),), result.rows, result.columns,
        parent.next_id, limit=_resident.MAX_LOCAL_UPDATES)
    count = len(parent) + 1
    packed = []
    for source, width, pad, value in zip(streams, (2, 5, 4), (0x55, 0, 0),
            (record.sign + 1, record.strength - 1, record.resistance)):
        encoded = bytearray(source)
        if len(encoded) < _resident._stride(count, width):
            encoded.append(pad)
        _resident._write(encoded, 0, previous, count, width, value)
        used = (count * width) % 8
        if used:
            mask = (1 << used) - 1
            encoded[-1] = (encoded[-1] & mask) | (pad & ~mask)
        packed.append(bytes(encoded))
    endpoints = parent.endpoints + _resident._CONTACT_ENDPOINT.pack(parent.next_id, row, column)
    return _resident.replace(result, parallel=_resident.UltraParallelContacts(endpoints,
        packed[0], packed[1], packed[2], parent.next_id + 1))


def _stock_repeat_reader(matrix, parallel):
    return (_quiet() and _source._SOURCE.get() is None
        and _extension.ordinary_native_observers_qualified is _NATIVE_OBSERVERS and _NATIVE_OBSERVERS()
        and (_pages._PagedParallel, _pages._Stream, _pages._Page, _pages._Batch, _pages._CacheEntry) == _REPEAT_TYPES
        and _pages._ROLES is _REPEAT_ROLES and _pages._ENDPOINT is _REPEAT_ENDPOINTS
        and hashlib.sha256 is _REPEAT_HASH and _pages._canonical_packed_slice_source is _REPEAT_SOURCE
        and _observer.matches(_REPEAT_SOURCE, _REPEAT_SOURCE_ID)
        and gc.get_count is _GC_COUNT and gc.get_threshold is _GC_THRESHOLD
        and _repeat_gc_threshold()[0] - _repeat_gc_count()[0] >= 128
        and all(owner.__dict__.get(name) is value for owner, name, value in _REPEAT_ATTRIBUTES)
        and all(name not in vars(parallel) and _REPEAT_TYPES[0].__dict__.get(name) is function
            and _observer.matches(function, address) and _observer.matches_defaults(function, None)
            and _observer.matches_kwdefaults(function, keyword_id)
            and (keywords is None or len(keywords) == 1 and keywords.get("_projection", False) is None)
            for name, function, _code, address, keywords, keyword_id in _REPEAT_READS)
        and _REPEAT_SOURCE(matrix, _quiet=True))


def _stock_empty_repeat_fields():
    return (_pages.UltraContact is _EMPTY_REPEAT_CONTACT_TYPE and sum is _EMPTY_REPEAT_SUM and zip is _EMPTY_REPEAT_ZIP
        and all(_EMPTY_REPEAT_CONTACT_TYPE.__dict__.get(name) is value for name, value in _EMPTY_REPEAT_CONTACT_FIELDS))


def maybe_paged_cpu_repeat_count(matrix, row, rows, column, columns, *, _empty_only=False):
    """Count one tile from completely hot repeat streams, without decoding weights.

    This never admits, reads backing files or changes a generation. The
    following native projection still uses the stock selected-contact build
    and validators. Until the whole count is proved, leave LRU untouched.
    """
    if (not _STOCK_PLATFORM or type(matrix) is not UltraPagedConnectionMatrix
            or not all(owner.__dict__.get(name) is value for owner, name, value in _REPEAT_ATTRIBUTES)):
        return None
    if _empty_only and not _stock_empty_repeat_fields():
        return None
    parallel = matrix.parallel
    if (type(parallel) is not _REPEAT_TYPES[0] or parallel.matrix is not matrix
            or type(parallel.slots) is not int or not 128 <= parallel.slots <= (256 if _empty_only else _MAX_PAGED_REPEAT_SLOTS)
            or type(parallel.active) is not int or not 64 <= parallel.active <= parallel.slots
            or type(matrix._streams) is not _REPEAT_MAPPING
            or not _stock_repeat_reader(matrix, parallel)):
        return None
    if parallel.slots > 256 and (matrix.rows, matrix.columns) != _LARGE_PAGED_REPEAT_GEOMETRY:
        return None
    pool, pin = matrix.pool, matrix._pin_owner
    count = parallel.slots
    with pool._lock:
        cache, streams = pool._cache, matrix._streams
        if (pool._closed or pool._busy or pool._in_callback or matrix._closed or matrix.parallel is not parallel
                or "borrow" in vars(pool)
                or type(pin) is not _Pin or pin.pool is not pool or pin.closed):
            return None
        plans = []
        lengths = (count * 24, count, (count * 2 + 7) // 8, (count * 5 + 7) // 8, (count * 4 + 7) // 8)
        try:
            for role, size in zip(_REPEAT_STREAMS, lengths):
                stream = streams[role]
                if (type(stream) is not _REPEAT_TYPES[1] or stream.pool is not pool
                        or type(stream.length) is not int or stream.length != size
                        or type(stream.pages) is not tuple or len(stream.pages) != 1 or "read" in vars(stream)
                        or type(pool.page_bytes) is not int or size > pool.page_bytes):
                    return None
                page = stream.pages[0]
                if (type(page) is not _REPEAT_TYPES[2] or type(page.size) is not int
                        or page.size != size or type(page.digest) is not str
                        or type(page.batch) is not _REPEAT_TYPES[3] or page.batch.removed is not False):
                    return None
                entry = cache.get(page.digest)
                if (type(entry) is not _REPEAT_TYPES[4] or type(entry.data) is not bytes or len(entry.data) != size
                        or type(entry.borrows) is not int or entry.borrows < 0):
                    return None
                data = entry.data
                if _REPEAT_HASH(data).hexdigest() != page.digest:
                    return None
                plans.append((page.digest, entry, data))
            endpoints, flags = plans[0][2], plans[1][2]
            if flags.count(1) != parallel.active or flags.count(0) + parallel.active != count:
                return None
            # The pinned pre-grant iterator does only fixed-extent byte
            # decoding and plain UltraContact field assignment, not contact
            # validation. The selected tile still validates those stock
            # contacts through the original resident constructor afterward.
            row_end, column_end = row + rows, column + columns
            result = sum(1 for (_, r, c), active in zip(_REPEAT_ENDPOINTS.iter_unpack(endpoints), flags)
                if active and row <= r < row_end and column <= c < column_end)
            if _empty_only and result:
                return None  # Leave the selected-contact iterator's LRU untouched.
        except (KeyError, MemoryError):
            return None
        if (matrix.pool is not pool or matrix._pin_owner is not pin or pin.closed or matrix._closed
                or matrix._streams is not streams or pool._cache is not cache or pool._closed
                or matrix.parallel is not parallel or not _stock_repeat_reader(matrix, parallel)
                or (_empty_only and not _stock_empty_repeat_fields())
                or any(cache.get(digest) is not entry or entry.data is not data for digest, entry, data in plans)):
            return None
        # Stock reads endpoints and flags even for inactive (tombstone) slots.
        # Only the last active slot touches signs, strengths and resistance.
        for role in ((0, 1, 2, 3, 4) if flags[-1] else (2, 3, 4, 0, 1)):
            cache.move_to_end(plans[role][0])
        return result


_EMPTY_REPEAT_CENSUS = maybe_paged_cpu_repeat_count
_EMPTY_REPEAT_CENSUS_CODE = _EMPTY_REPEAT_CENSUS.__code__
_EMPTY_REPEAT_CENSUS_ID = id(_EMPTY_REPEAT_CENSUS_CODE)


def _bound(method, original, host=None):
    return (type(method) is MethodType and method.__func__ is original
        and (type(method.__self__) is UltraHostResources if host is None else method.__self__ is host))


def _plain_hooks(hooks, host):
    return (type(hooks) is ResourceHooks and hooks.release is None and "acquire" not in vars(hooks)
        and _bound(hooks.reserve, _HOST_RESERVE, host) and _bound(hooks.device_allocator, _HOST_DEVICE, host))


def _unwrap_constructor(owner, matrix, hooks, scratch):
    construction = sys.modules.get(__package__ + ".ultra_native_construction")
    types = getattr(construction, "_CPU_PAGED_TILE_TYPES", None)
    if type(types) is not tuple or len(types) != 3:
        return None
    resource_type, lease_type, backend_type = types
    if (type(hooks) is not resource_type or type(scratch) is not lease_type or scratch.released
            or type(hooks.backend) is not backend_type or scratch.backend is not hooks.backend):
        return None
    backend = hooks.backend
    if (backend.resources is not hooks or backend.page_pool is not matrix.pool or backend.executor is not owner.executor
            or backend._active or backend._constructing or backend._publishing or backend._closed or backend._closing
            or backend._callback or any(name in vars(hooks) for name in ("acquire", "device_allocator"))
            or "release" in vars(scratch) or "_callback_phase" in vars(backend)
            or construction._Resources is not resource_type or construction._Lease is not lease_type
            or construction.UltraNativeConstruction is not backend_type):
        return None
    if (getattr(backend_type._callback_phase, "__wrapped__", None) is not construction._CPU_PAGED_TILE_BODY
            or not _observer.matches(construction._CPU_PAGED_TILE_BODY, id(construction._CPU_PAGED_TILE_BODY_CODE))
            or any(getattr(cls, name) is not fn or not _observer.matches(fn, address)
                or not _observer.matches_defaults(fn, positional) or not _observer.matches_kwdefaults(fn, keywords)
                for cls, name, fn, _code, address, _default, positional, _keyword, keywords in construction._CPU_PAGED_TILE_WRAPPER)):
        return None
    return hooks.hooks, scratch.lease


def maybe_paged_cpu_tile(owner, values, snapshot, scratch, byte_count, row, rows, column, columns, *,
                         empty_repeat_hint=False):
    matrix, hooks = snapshot.matrix, owner.resources
    native = _kernel._PACKAGED_F64_FORWARD
    if (not _STOCK_PLATFORM or not _quiet() or native is None or type(owner.executor) is not _kernel.UltraProjectionExecutor
            or owner.executor.native is not native[0] or owner.executor.reserve is not None
            or type(matrix) is not UltraPagedConnectionMatrix or not (1 <= rows <= ROW_TILE and 1 <= columns <= COLUMN_TILE)
            or matrix.rows < ROW_TILE or matrix.columns < COLUMN_TILE
            or type(values) is not torch.Tensor or values.dtype != torch.float32 or values.device.type != "cpu"
            or owner.training is not False or snapshot.closed
            or _source._SOURCE.get() is not None):
        return None
    if type(hooks) is not ResourceHooks:
        wrapped = _unwrap_constructor(owner, matrix, hooks, scratch)
        if wrapped is None:
            return None
        hooks, scratch = wrapped
    if type(hooks) is not ResourceHooks or not _bound(hooks.reserve, _HOST_RESERVE):
        return None
    host = hooks.reserve.__self__
    pool, policy = matrix.pool, host.policy
    if (type(pool) is not UltraPagePool or owner.paged_state_pool is not pool or type(policy) is not ResourcePolicy
            or pool._closed or pool._busy or pool._in_callback or host._closed or host._closing
            or type(matrix._pin_owner) is not _Pin or matrix._pin_owner.pool is not pool or matrix._pin_owner.closed
            or type(pool.resources) is not _GuardedResources or pool.resources.pool is not pool
            or not _plain_hooks(hooks, host) or not _plain_hooks(pool.resources.hooks, host)
            or policy.reading_provider is not None or type(policy._shared_ledger_instance) is not SharedResourceLedger
            or any(name in vars(matrix) for name in ("resident_tile", "_tile_geometry", "_resident_base_tile"))
            or "_temporary" in vars(pool) or "acquire" in vars(pool.resources) or "reserve_ram" in vars(host)
            or any(name in vars(policy) for name in ("status", "reserve_ram")) or "reserve" in vars(policy._shared_ledger_instance)):
        return None
    if (getattr(UltraPagePool._temporary, "__wrapped__", None) is not _TEMPORARY_BODY
            or not _observer.matches(_TEMPORARY_BODY, id(_TEMPORARY_BODY_CODE))
            or _source.source_resource_reservation is not _ISSUER
            or _extension.ordinary_native_observers_qualified is not _NATIVE_OBSERVERS
            or any(getattr(cls, name) is not fn or not _observer.matches(fn, address)
                or not _observer.matches_defaults(fn, positional) or not _observer.matches_kwdefaults(fn, keywords)
                for cls, name, fn, _code, address, _default, positional, _keyword, keywords in _PINS)
            or not _NATIVE_OBSERVERS()):
        return None
    if (type(scratch) is not _Lease or scratch.released or type(scratch._release) is not FunctionType
            or not _observer.matches(scratch._release, _RESERVE_RELEASE_ID) or type(scratch.token) is not _PolicyResourceLease):
        return None
    receipt, ledger = scratch.token, policy._shared_ledger_instance
    lease = receipt._lease
    if (receipt.operation != _PURPOSE or type(receipt.status) is not dict or receipt.status.get("ramAdmissionVerified") is not True
            or receipt.status.get("estimatedRamBytes") != byte_count or type(lease) is not SharedAllocationLease
            or lease.ledger is not ledger or lease.kind != "ram" or lease.allocated is not False
            or not _quiet()):
        return None

    matrix._tile_geometry(row, rows, column, columns)
    required = 8192 + rows * columns * 96 + min(len(matrix.parallel), MAX_TILE_CONTACTS) * 128
    if required > byte_count:
        return None
    # Staging and the subsequent FP64 call use successive phases of the
    # existing grant. Keep the production payload/read/repeat order unchanged.
    result = matrix._resident_base_tile(row, rows, column, columns)
    # A pre-grant zero is only a hint. Recheck all original reader and
    # observer bindings and the five live packed streams after the base read.
    # The successful zero proof leaves the original final hot-page LRU.
    empty = (empty_repeat_hint is True and (matrix.rows, matrix.columns) in _MEASURED_EMPTY_B1_PROJECTIONS
        and maybe_paged_cpu_repeat_count is _EMPTY_REPEAT_CENSUS
        and _observer.matches(maybe_paged_cpu_repeat_count, _EMPTY_REPEAT_CENSUS_ID)
        and maybe_paged_cpu_repeat_count(matrix, row, rows, column, columns, _empty_only=True) == 0)
    incremental = ((matrix.rows, matrix.columns) in _INCREMENTAL_REPEAT_GEOMETRIES
        and values.numel() == matrix.columns and values.shape[-1] == matrix.columns
        and 384 <= matrix.parallel.slots <= 1024)
    token = None
    dense_scope = _resident._DENSE_VALIDATION_SCOPE
    if (not empty and type(result) is UltraConnectionMatrix and columns >= 128
            and (matrix.rows, matrix.columns) in _DENSE_REPEAT_VALIDATION_GEOMETRIES
            and values.numel() == matrix.columns and values.shape[-1] == matrix.columns
            and 384 <= matrix.parallel.slots <= 1024 and _quiet() and dense_scope.get() is None):
        try:
            token = dense_scope.set(_resident._DenseValidationReceipt(result))
        except MemoryError:
            pass  # An optional receipt must not tighten the original grant.
    try:
        contacts = ()
        if not empty:
            parallel, bounds = matrix.parallel, None
            try:
                if ((matrix.rows, matrix.columns) == _WARM_PROJECTION_REPEAT_GEOMETRY
                        and sys.getprofile is _PROFILE and sys.gettrace is _TRACE and _profile() is None and _trace() is None
                        and type(parallel) is _REPEAT_TYPES[0] and parallel.slots == 1024 and 768 <= parallel.active <= 1024
                        and _quiet() and values.numel() == matrix.columns and values.shape[-1] == matrix.columns
                        and _pages._stock_repeat_forward is _pages._PROJECTION_REPEAT_READER[0]
                        and _pages._projection_warm_gap is _pages._PROJECTION_WARM_GAP[0]
                        and _observer.matches(_pages._stock_repeat_forward, _pages._PROJECTION_REPEAT_READER[1])
                        and _observer.matches(_pages._projection_warm_gap, _pages._PROJECTION_WARM_GAP[1])
                        and _pages._stock_repeat_forward(matrix, parallel)):
                    bounds = row, row + rows, column, column + columns
            except MemoryError:
                pass  # Optional gap locator, no admission or source read.
            contacts = parallel.iter_contacts() if bounds is None else parallel.iter_contacts(_projection=bounds)
        for contact in contacts:
            if row <= contact.row < row + rows and column <= contact.column < column + columns:
                if len(result.parallel) >= MAX_TILE_CONTACTS:
                    raise UltraTemporalPause("parallel tile needs a smaller admitted range")
                if incremental:
                    result = _append_packed_repeat(result, contact.row - row, contact.column - column, contact)
                else:
                    result = result.with_parallel_contact(contact.row - row, contact.column - column,
                        sign=contact.sign, strength=contact.strength, resistance=contact.resistance)
    finally:
        if token is not None: dense_scope.reset(token)
    if type(result) is not UltraConnectionMatrix or result.shape != (rows, columns):
        raise ValueError("Ultra paged projection returned an invalid resident tile")
    return result
