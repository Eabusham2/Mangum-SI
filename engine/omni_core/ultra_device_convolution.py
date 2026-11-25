"""Bounded device-side Ultra convolution activity, without decoded weights.

The existing convolution geometry remains authoritative. Only coordinate
metadata is prepared on CPU; gathers, packed projections, scatters, input
adjoints and derivative products execute on the requested accelerator. Every
retained device result uses the same main-granted per-brain allocator.
"""
from __future__ import annotations

import builtins
from array import array
import gc
import math
import sys

import torch

from . import jsonl_span_runtime as _coordinate_runtime
from . import ultra_device_activity as _coordinate_activity


_COORD_LEGACY = (sys.platform == "darwin" and sys.implementation.name == "cpython"
                 and sys.version_info[:3] == (3, 11, 9))
_COORD_PROFILE, _COORD_TRACE = _coordinate_runtime.PROFILE, _coordinate_runtime.TRACE
_coord_profile, _coord_trace = _coordinate_runtime.profile, _coordinate_runtime.trace
_COORD_BUILTINS, _COORD_SYSTEM = vars(builtins), vars(sys)
_COORD_NAMES = tuple((name, _COORD_BUILTINS[name]) for name in
    ("all", "any", "enumerate", "len", "list", "range", "reversed", "tuple", "type", "int", "str", "zip", "divmod", "vars", "getattr", "bytearray"))
_CPU_ARRAY, _COORD_TENSOR, _CPU_BUFFER, _CPU_TENSOR, _CPU_VIEW, _CPU_TO = _coordinate_activity._CONV_BUFFER_FACTORIES
_CPU_LEAVES = _coordinate_activity._MAX_LEAVES
_CPU_VALUES = _coordinate_activity._MAX_HOST_VALUES
_CPU_INT_MAX = (1 << 63) - 1
_CPU_ACTIVITY, _CPU_FACTORIES, _CPU_CURRENT, _CPU_ACTIVE, _CPU_GET_THREAD = _coordinate_activity._CONV_BUFFER_OWNER
_CPU_STACK = _coordinate_activity._CONV_BUFFER_STACK
_CPU_DUMP = _coordinate_activity._CONV_BUFFER_DUMP
_CPU_DISPATCH, _CPU_DISPATCH_KEYS = _coordinate_activity._CONV_BUFFER_DISPATCH, _coordinate_activity._CONV_BUFFER_KEYS
_CPU_MODE_CODE = _coordinate_activity._CONV_BUFFER_CODE
_CPU_MODE_ATTRIBUTES = _coordinate_activity._CONV_BUFFER_ATTRIBUTES


def _allocator(module, values):
    from .ultra_device_projection import allocator_for
    return allocator_for(module.owner, values.device)


def _result(allocator, shape, dtype, device, purpose, factory):
    widths = {torch.float16: 2, torch.bfloat16: 2, torch.float32: 4, torch.float64: 8}
    return allocator._allocate(math.prod(shape) * widths[dtype],
        device, purpose, factory)


def _learning_activity(allocator, value):
    if value.dtype == torch.float32:
        return value
    return _result(allocator, tuple(value.shape), torch.float32, value.device,
        "Ultra device convolution float32 derivative activity", lambda _device: value.float())


def _coordinates(module, records, group, start, count, geometry, *, outgoing):
    axes = [[] for _ in range(module.dimensions + 2)]
    mask = []
    for batch, coordinate in records:
        for feature in range(start, start + count):
            if outgoing:
                channel = group * module.out_per_group + (feature // module.kernel_count if module.transposed else feature)
                location = module._target(coordinate, feature % module.kernel_count, geometry) if module.transposed else coordinate
            else:
                channel = group * module.in_per_group + (feature if module.transposed else feature // module.kernel_count)
                location = coordinate if module.transposed else module._source(coordinate, feature % module.kernel_count, geometry)
            valid = location is not None
            for axis, index in enumerate((batch, channel, *(location or (0,) * module.dimensions))):
                axes[axis].append(index)
            mask.append(valid)
    return axes, mask


def _buffer_scope(allocator, elements):
    # Each original factory supplied one dtype keyword leaf in addition to
    # its plain Python scalar coordinate inventory. This does not relax the
    # general argument gate; only stock private convolution metadata becomes
    # one bounded, closed writable CPU buffer under the existing tile lease.
    if (not _CPU_LEAVES <= elements <= _CPU_VALUES or _CPU_LEAVES != _coordinate_activity._MAX_LEAVES
            or _CPU_VALUES != _coordinate_activity._MAX_HOST_VALUES or not _coordinate_runtime.configured()
            or _COORD_SYSTEM.get("monitoring") is not None or torch.tensor is not _COORD_TENSOR
            or torch.frombuffer is not _CPU_BUFFER or array is not _CPU_ARRAY
            or _coordinate_activity.UltraDeviceActivity is not _CPU_ACTIVITY
            or _coordinate_activity._Factories is not _CPU_FACTORIES
            or _coordinate_activity.current_device_activity is not _CPU_CURRENT
            or _coordinate_activity._ACTIVE is not _CPU_ACTIVE or torch.Tensor is not _CPU_TENSOR
            or not _CPU_DISPATCH or getattr(torch._C, "_dispatch_dump_table", None) is not _CPU_DUMP
            or torch.Tensor.view is not _CPU_VIEW or torch.Tensor.to is not _CPU_TO):
        return False
    for name, function in _CPU_STACK:
        if function is None or getattr(torch._C, name, None) is not function:
            return False
    for namespace, name, function, _code, address, _defaults, positional, keywords, keyword, items in _CPU_MODE_CODE:
        if (namespace.get(name) is not function or not _coordinate_runtime.matches(function, address)
                or not _coordinate_runtime.matches_defaults(function, positional)
                or not _coordinate_runtime.matches_kwdefaults(function, keyword)
                or keywords is not None and (len(keywords) != len(items)
                    or any(key not in keywords or keywords[key] is not original for key, original in items))):
            return False
    for namespace, name, value in _CPU_MODE_ATTRIBUTES:
        if namespace.get(name) is not value: return False
    for operation, rows in _CPU_DISPATCH:
        if (not rows or tuple(line for line in _CPU_DUMP(operation).splitlines()
                if line.startswith(_CPU_DISPATCH_KEYS)) != rows):
            return False
    current = _CPU_CURRENT()
    return (type(current) is _CPU_ACTIVITY and current.allocator is allocator
            and current.thread == _CPU_GET_THREAD() and current._phase is None
            and type(current._factories) is _CPU_FACTORIES and current._factories.activity is current
            and "__torch_dispatch__" not in vars(current) and "__torch_function__" not in vars(current._factories)
            and _CPU_STACK[0][1]() == 1 and _CPU_STACK[1][1](0) is current
            and _CPU_STACK[2][1]() == 1 and _CPU_STACK[3][1](0) is current._factories
            and not _CPU_STACK[4][1](torch._C.DispatchKey.PreDispatch) and _CPU_STACK[5][1]() == "cpu"
            and not _CPU_STACK[6][1]() and _coord_profile() is None and _coord_trace() is None and not gc.callbacks)


def _axis_buffer(allocator, axes, records, features, selected=None):
    for name, value in _COORD_NAMES:
        if _COORD_BUILTINS.get(name) is not value or name in globals(): return None
    if (type(records) is not tuple or not 1 <= len(records) <= 32 or type(features) is not int or not 1 <= features <= 128
            or type(records[0]) is not tuple or len(records[0]) != 2 or type(records[0][1]) is not tuple
            or type(axes) is not list or len(axes) != len(records[0][1]) + 2 or not 3 <= len(axes) <= 5
            or any(type(axis) is not list for axis in axes)):
        return None
    columns = len(records) * features
    if selected is not None and (type(selected) is not list or len(selected) > columns
            or any(type(index) is not int or not 0 <= index < columns for index in selected)):
        return None
    width = columns if selected is None else len(selected)
    if not _buffer_scope(allocator, len(axes) * width) or any(len(axis) != columns for axis in axes):
        return None
    data = _CPU_ARRAY("q")
    if data.itemsize != 8: return None
    for axis in axes:
        items = axis if selected is None else (axis[index] for index in selected)
        for value in items:
            if type(value) is not int or not 0 <= value <= _CPU_INT_MAX: return None
            data.append(value)
    return _CPU_VIEW(_CPU_BUFFER(data, dtype=torch.int64), len(axes), width)


def _position_buffer(allocator, selected, limit):
    for name, value in _COORD_NAMES:
        if _COORD_BUILTINS.get(name) is not value or name in globals(): return None
    if (type(selected) is not list or type(limit) is not int or not 1 <= limit <= 32 * 128
            or not len(selected) <= limit or not _buffer_scope(allocator, len(selected))
            or any(type(index) is not int or not 0 <= index < limit for index in selected)):
        return None
    data = _CPU_ARRAY("q", selected)
    return _CPU_BUFFER(data, dtype=torch.int64) if data.itemsize == 8 else None


def _mask_buffer(allocator, mask, dtype, shape):
    for name, value in _COORD_NAMES:
        if _COORD_BUILTINS.get(name) is not value or name in globals(): return None
    if (type(mask) is not list or type(shape) is not tuple or len(shape) != 2 or any(type(size) is not int for size in shape)
            or not 1 <= shape[0] <= 32 or not 1 <= shape[1] <= 128 or len(mask) != shape[0] * shape[1]
            or not _buffer_scope(allocator, len(mask))
            or any(type(value) is not bool for value in mask)):
        return None
    return _CPU_VIEW(_CPU_TO(_CPU_BUFFER(bytearray(mask), dtype=torch.uint8), dtype=dtype), *shape)


def _bias_axis_buffer(allocator, records, column, width, dimensions):
    for name, value in _COORD_NAMES:
        if _COORD_BUILTINS.get(name) is not value or name in globals(): return None
    if (type(records) is not tuple or not 1 <= len(records) <= 32 or type(dimensions) is not int or not 1 <= dimensions <= 3
            or type(column) is not int or type(width) is not int or not 1 <= width <= 128 or not 0 <= column <= _CPU_INT_MAX - width
            or not _buffer_scope(allocator, len(records) * width * (dimensions + 2))):
        return None
    for record in records:
        if (type(record) is not tuple or len(record) != 2 or type(record[0]) is not int
                or not 0 <= record[0] <= _CPU_INT_MAX or type(record[1]) is not tuple or len(record[1]) != dimensions
                or any(type(value) is not int or not 0 <= value <= _CPU_INT_MAX for value in record[1])):
            return None
    data = _CPU_ARRAY("q")
    if data.itemsize != 8: return None
    # Write the exact axis-major order the original transposed contiguous
    # tensor would produce, without constructing a second nested host table.
    for batch, _ in records: data.extend((batch,) * width)
    for _ in records: data.extend(range(column, column + width))
    for axis in range(dimensions):
        for _, coordinate in records: data.extend((coordinate[axis],) * width)
    return _CPU_VIEW(_CPU_BUFFER(data, dtype=torch.int64), dimensions + 2, len(records) * width)


def _gather(module, values, records, group, start, count, geometry, allocator, *, outgoing, bounded=False):
    axes, mask = _coordinates(module, records, group, start, count, geometry, outgoing=outgoing)
    cpu = (_axis_buffer(allocator, axes, records, count) if bounded and _COORD_LEGACY
        and sys.getprofile is _COORD_PROFILE and sys.gettrace is _COORD_TRACE
        and _coord_profile() is None and _coord_trace() is None and not gc.callbacks else None)
    coordinates = allocator.from_cpu(torch.tensor(axes, dtype=torch.int64) if cpu is None else cpu, device=values.device,
        purpose="Ultra device convolution bounded gather coordinates")
    del cpu
    shape = (len(records), count)
    gathered = _result(allocator, shape, values.dtype, values.device,
        "Ultra device convolution gathered activity", lambda _device:
            values.detach()[tuple(coordinates[index] for index in range(len(axes)))].reshape(shape))
    if not all(mask):
        cpu = (_mask_buffer(allocator, mask, values.dtype, shape) if bounded and _COORD_LEGACY
            and sys.getprofile is _COORD_PROFILE and sys.gettrace is _COORD_TRACE
            and _coord_profile() is None and _coord_trace() is None and not gc.callbacks else None)
        valid = allocator.from_cpu(torch.tensor(mask, dtype=values.dtype).reshape(shape) if cpu is None else cpu, device=values.device,
            purpose="Ultra device convolution padding mask")
        del cpu
        gathered.mul_(valid)
    return gathered


def _scatter(module, target, values, records, group, start, count, geometry, allocator, *, outgoing, bounded=False):
    axes, mask = _coordinates(module, records, group, start, count, geometry, outgoing=outgoing)
    selected = [index for index, valid in enumerate(mask) if valid]
    if not selected:
        return
    cpu = (_axis_buffer(allocator, axes, records, count, selected) if bounded and _COORD_LEGACY
        and sys.getprofile is _COORD_PROFILE and sys.gettrace is _COORD_TRACE
        and _coord_profile() is None and _coord_trace() is None and not gc.callbacks else None)
    coordinates = allocator.from_cpu(torch.tensor([[axis[index] for index in selected] for axis in axes], dtype=torch.int64)
        if cpu is None else cpu,
        device=target.device, purpose="Ultra device convolution bounded scatter coordinates")
    del cpu
    cpu = (_position_buffer(allocator, selected, len(records) * count) if bounded and _COORD_LEGACY
        and sys.getprofile is _COORD_PROFILE and sys.gettrace is _COORD_TRACE
        and _coord_profile() is None and _coord_trace() is None and not gc.callbacks else None)
    positions = allocator.from_cpu(torch.tensor(selected, dtype=torch.int64) if cpu is None else cpu, device=target.device,
        purpose="Ultra device convolution bounded scatter positions")
    del cpu
    selected_values = _result(allocator, (len(selected),), values.dtype, target.device,
        "Ultra device convolution bounded scatter values", lambda _device:
            torch.index_select(values.reshape(-1), 0, positions))
    target.index_put_(tuple(coordinates[index] for index in range(len(axes))), selected_values, accumulate=True)


def forward(module, inputs, snapshot, geometry, capability):
    from .ultra_torch import _matrix_tile
    from .ultra_torch_ops import _POSITION_TILE, _COLUMN_TILE, _ProjectionView
    allocator = _allocator(module, inputs)
    output = allocator.empty((inputs.shape[0], module.out_channels, *geometry[1]), dtype=inputs.dtype,
        device=inputs.device, purpose="Ultra device convolution output", zero=True)
    for group, local_row, row, rows, column, columns, total, positions in module._tiles(inputs, geometry, snapshot.matrix):
        lease = module._tile_lease(rows, columns, min(_POSITION_TILE, total))
        try:
            view = _ProjectionView(snapshot, _matrix_tile(snapshot.matrix, row, rows, column, columns))
            for start in range(0, total, _POSITION_TILE):
                records = module._records(start, min(_POSITION_TILE, total - start), positions)
                incoming = _gather(module, inputs, records, group, column, columns, geometry, allocator, outgoing=False, bounded=True)
                projected = module.owner._project_in_phase(incoming, view, transpose=False,
                    use_bias=False, capability=capability)
                _scatter(module, output, projected, records, group, local_row, rows, geometry, allocator, outgoing=True, bounded=True)
        finally:
            module.owner._release_lease(lease, capability=capability)
    if snapshot.bias is not None:
        for column in range(0, module.out_channels, _COLUMN_TILE):
            width = min(_COLUMN_TILE, module.out_channels - column)
            lease = module.owner.resources.acquire(4096 + width * 64, "Ultra device convolution packed bias transfer")
            try:
                values = list(snapshot.bias.decode_tile(0, 1, column, width)[0])
                for contact in snapshot.bias.parallel.iter_contacts():
                    if column <= contact.column < column + width:
                        values[contact.column - column] += contact.weight
                bias = allocator.from_cpu(torch.tensor(values, dtype=inputs.dtype), device=inputs.device,
                    purpose="Ultra device convolution bias activity")
                bias.mul_(snapshot.scale)
                output[:, column:column + width].add_(bias.view(1, width, *([1] * module.dimensions)))
            finally:
                module.owner._release_lease(lease, capability=capability)
    if not bool(torch.isfinite(output).all().item()):
        raise ValueError("Ultra device convolution overflows its activity dtype")
    return output


def input_gradient(module, inputs, gradient, snapshot, geometry, capability):
    from .ultra_torch import _matrix_tile
    from .ultra_torch_ops import _POSITION_TILE, _ProjectionView
    module._validate_gradient(inputs, gradient, geometry)
    if gradient.device != inputs.device or gradient.dtype != inputs.dtype:
        raise ValueError("Ultra device convolution adjoint requires matching device and dtype")
    allocator = _allocator(module, inputs)
    output = allocator.empty(tuple(inputs.shape), dtype=inputs.dtype, device=inputs.device,
        purpose="Ultra device convolution input adjoint", zero=True)
    for group, local_row, row, rows, column, columns, total, positions in module._tiles(inputs, geometry, snapshot.matrix):
        lease = module._tile_lease(rows, columns, min(_POSITION_TILE, total))
        try:
            view = _ProjectionView(snapshot, _matrix_tile(snapshot.matrix, row, rows, column, columns))
            for start in range(0, total, _POSITION_TILE):
                records = module._records(start, min(_POSITION_TILE, total - start), positions)
                outgoing = _gather(module, gradient, records, group, local_row, rows, geometry, allocator, outgoing=True, bounded=True)
                projected = module.owner._project_in_phase(outgoing, view, transpose=True,
                    use_bias=False, capability=capability)
                _scatter(module, output, projected, records, group, column, columns, geometry, allocator, outgoing=False, bounded=True)
        finally:
            module.owner._release_lease(lease, capability=capability)
    if not bool(torch.isfinite(output).all().item()):
        raise ValueError("Ultra device convolution input adjoint overflows its activity dtype")
    return output


def learn(module, inputs, gradient, snapshot, geometry, capability):
    from .ultra_torch_ops import _POSITION_TILE, _COLUMN_TILE
    module._validate_gradient(inputs, gradient, geometry)
    if gradient.device != inputs.device or gradient.dtype != inputs.dtype:
        raise ValueError("Ultra device convolution learning requires matching device and dtype")
    allocator = _allocator(module, inputs)
    if not inputs.shape[0]:
        return module.owner._empty_learning_in_phase(snapshot, capability=capability)

    def tiles():
        for group, local_row, row, rows, column, columns, total, positions in module._tiles(inputs, geometry, snapshot.matrix):
            lease = module._tile_lease(rows, columns, min(_POSITION_TILE, total))
            try:
                combined = allocator.empty((rows, columns), dtype=torch.float32, device=inputs.device,
                    purpose="Ultra device convolution derivative tile", zero=True)
                for start in range(0, total, _POSITION_TILE):
                    records = module._records(start, min(_POSITION_TILE, total - start), positions)
                    incoming = _learning_activity(allocator,
                        _gather(module, inputs, records, group, column, columns, geometry, allocator, outgoing=False, bounded=True))
                    outgoing = _learning_activity(allocator,
                        _gather(module, gradient, records, group, local_row, rows, geometry, allocator, outgoing=True, bounded=True))
                    product = _result(allocator, (rows, columns), torch.float32, inputs.device,
                        "Ultra device convolution derivative product", lambda _device: outgoing.t().matmul(incoming))
                    combined.add_(product)
                # MPS cannot perform a float64 cast even when a combined .to
                # also requests CPU. Transfer the bounded derivative first.
                yield row, column, combined.cpu().to(dtype=torch.float64)
            finally:
                module.owner._release_lease(lease, capability=capability)

    def biases():
        total = inputs.shape[0] * math.prod(geometry[1])
        for column in range(0, module.out_channels, _COLUMN_TILE):
            width = min(_COLUMN_TILE, module.out_channels - column)
            lease = module._tile_lease(1, width, min(_POSITION_TILE, total))
            try:
                combined = allocator.empty((1, width), dtype=torch.float32, device=inputs.device,
                    purpose="Ultra device convolution bias derivative", zero=True)
                # Bias follows output coordinates, including transpose gaps;
                # it is not repeated once per transposed kernel position.
                for start in range(0, total, _POSITION_TILE):
                    records = module._records(start, min(_POSITION_TILE, total - start), geometry[1])
                    cpu = (_bias_axis_buffer(allocator, records, column, width, module.dimensions)
                        if _COORD_LEGACY and sys.getprofile is _COORD_PROFILE
                        and sys.gettrace is _COORD_TRACE and _coord_profile() is None and _coord_trace() is None
                        and not gc.callbacks else None)
                    if cpu is None:
                        coordinates = [[batch, channel, *coordinate]
                            for batch, coordinate in records for channel in range(column, column + width)]
                        cpu = torch.tensor(coordinates, dtype=torch.int64).t().contiguous()
                    index = allocator.from_cpu(cpu,
                        device=inputs.device, purpose="Ultra device convolution bias derivative coordinates")
                    del cpu
                    gathered = _result(allocator, (len(records), width), gradient.dtype, inputs.device,
                        "Ultra device convolution bias derivative activity", lambda _device:
                            gradient.detach()[tuple(index[axis] for axis in range(module.dimensions + 2))].reshape(len(records), width))
                    reduced = _result(allocator, (1, width), torch.float32, inputs.device,
                        "Ultra device convolution bias derivative reduction", lambda _device:
                            gathered.sum(dim=0, keepdim=True, dtype=torch.float32))
                    combined.add_(reduced)
                yield 0, column, combined.cpu().to(dtype=torch.float64)
            finally:
                module.owner._release_lease(lease, capability=capability)

    return module.owner._learn_tiles_in_phase(snapshot, tiles(),
        bias_tiles=biases() if snapshot.bias is not None else None, capability=capability)
