"""Ultra packed26 convolution, gain and normalization views.

Convolutions preserve the existing native matrix layouts, including transpose
rows=(output channels * kernel volume) and a separate 1×output-channel bias.
Only bounded position/feature tiles are gathered. No full im2col image, decoded
floating learned matrix, gradient master, or alternate learned authority exists.

The explicit transaction below can fence several module owners during a real
training step. The caller must integrate that boundary with its own sampler,
checkpoint, cancellation and execution cursor; merely constructing these views
does not install an engine-wide training transaction.
"""
from __future__ import annotations

from array import array
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
from numbers import Real
import threading

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from .ultra_torch import (UltraPackedEmbedding, UltraTorchMatrixOwner, _FLOAT_DTYPES,
                          _matrix_tile, _unravel, _pin_matrix, _matrix_readers, _PackedOwnerResources)


_POSITION_TILE = 32
_ROW_TILE = 16
_COLUMN_TILE = 128


def _spatial(value, dimensions, label, *, minimum=0):
    if type(value) is int:
        values = (value,) * dimensions
    elif type(value) in (list, tuple) and len(value) == dimensions:
        values = tuple(value)
    else:
        raise ValueError("invalid Ultra convolution " + label)
    if any(type(item) is not int or item < minimum for item in values):
        raise ValueError("invalid Ultra convolution " + label)
    return values


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(label + " must be finite")
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(label + " must be finite") from error
    if not math.isfinite(result): raise ValueError(label + " must be finite")
    return result


@dataclass(frozen=True)
class _ProjectionView:
    """A borrowed tile; the parent graph snapshot owns all original contacts."""
    parent: object
    matrix: object

    @property
    def owner_id(self): return self.parent.owner_id
    @property
    def scale(self): return self.parent.scale
    @property
    def bias(self): return None
    @property
    def closed(self): return self.parent.closed


class _UltraConvolutionAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, trigger, module, learn):
        geometry = module._geometry(inputs)
        snapshot = module.owner.capture_projection(pinned_activity_bytes=inputs.numel() * inputs.element_size())
        try:
            output = module._forward(inputs, snapshot, geometry)
        except BaseException:
            snapshot.close()
            raise
        ctx.module, ctx.snapshot, ctx.geometry, ctx.learn = module, snapshot, geometry, learn
        ctx.save_for_backward(inputs)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (inputs,) = ctx.saved_tensors
        gradient = ctx.module._input_gradient(inputs, grad_output, ctx.snapshot, ctx.geometry) if ctx.needs_input_grad[0] else None
        if ctx.learn:
            ctx.module.learn_from_gradient(inputs, grad_output, snapshot=ctx.snapshot)
        return gradient, None, None, None


class _UltraPackedConv(nn.Module):
    dimensions = 0
    transposed = False

    def __init__(self, owner: UltraTorchMatrixOwner, in_channels: int, out_channels: int,
                 kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 padding_mode="zeros", *, output_padding=0):
        super().__init__()
        if not isinstance(owner, UltraTorchMatrixOwner):
            raise TypeError("Ultra convolution needs an actual packed matrix owner")
        if any(type(item) is not int or item < 1 for item in (in_channels, out_channels, groups)):
            raise ValueError("Ultra convolution channels and groups must be positive integers")
        if in_channels % groups or out_channels % groups:
            raise ValueError("Ultra convolution channels must divide into their groups")
        self.owner, self.in_channels, self.out_channels, self.groups = owner, in_channels, out_channels, groups
        self.kernel_size = _spatial(kernel_size, self.dimensions, "kernel", minimum=1)
        self.stride = _spatial(stride, self.dimensions, "stride", minimum=1)
        self.dilation = _spatial(dilation, self.dimensions, "dilation", minimum=1)
        self.output_padding = _spatial(output_padding, self.dimensions, "output padding")
        if padding_mode not in {"zeros", "reflect", "replicate", "circular"}:
            raise ValueError("unsupported Ultra convolution padding mode")
        self.padding_mode = padding_mode
        if self.transposed:
            self.padding = _spatial(padding, self.dimensions, "padding")
            if padding_mode != "zeros" or any(extra >= max(step, rate) for extra, step, rate in
                                              zip(self.output_padding, self.stride, self.dilation)):
                raise ValueError("invalid Ultra transposed padding configuration")
        else:
            if isinstance(padding, str):
                if padding not in {"same", "valid"} or (padding == "same" and any(step != 1 for step in self.stride)):
                    raise ValueError("Ultra same padding requires unit stride")
                self.padding = padding
            else:
                self.padding = _spatial(padding, self.dimensions, "padding")
            if any(self.output_padding):
                raise ValueError("standard Ultra convolution cannot have output padding")
        self.kernel_count = math.prod(self.kernel_size)
        self.in_per_group, self.out_per_group = in_channels // groups, out_channels // groups
        expected = ((out_channels * self.kernel_count, self.in_per_group) if self.transposed else
                    (out_channels, self.in_per_group * self.kernel_count))
        if owner.matrix.shape != expected:
            raise ValueError("Ultra convolution packed geometry differs from the native constructor layout")
        if owner.bias_matrix is not None and owner.bias_matrix.shape != (1, out_channels):
            raise ValueError("Ultra convolution needs a separate 1×output-channel bias companion")
        self.has_bias = owner.bias_matrix is not None

    def _geometry(self, inputs):
        if (not isinstance(inputs, torch.Tensor) or inputs.layout != torch.strided or inputs.dtype not in _FLOAT_DTYPES or
                inputs.ndim != self.dimensions + 2 or inputs.shape[1] != self.in_channels or
                any(size < 1 for size in inputs.shape[2:])):
            raise ValueError("invalid Ultra convolution input geometry or dtype")
        shape = tuple(inputs.shape[2:])
        if self.transposed:
            pairs = tuple((pad, pad) for pad in self.padding)
            output = tuple((size-1)*step - 2*pad + rate*(width-1) + extra + 1 for size, step, pad, rate, width, extra in
                           zip(shape, self.stride, self.padding, self.dilation, self.kernel_size, self.output_padding))
        else:
            if self.padding == "valid":
                pairs = ((0, 0),) * self.dimensions
            elif self.padding == "same":
                totals = tuple(rate * (width - 1) for rate, width in zip(self.dilation, self.kernel_size))
                pairs = tuple((total // 2, total - total // 2) for total in totals)
            else:
                pairs = tuple((pad, pad) for pad in self.padding)
            for size, (before, after) in zip(shape, pairs):
                if self.padding_mode == "reflect" and max(before, after) >= size:
                    raise ValueError("reflect padding must be smaller than its source dimension")
                if self.padding_mode == "circular" and max(before, after) > size:
                    raise ValueError("circular padding cannot wrap more than once")
            output = tuple((size + before + after - rate*(width-1) - 1)//step + 1 for size, (before, after), rate, width, step in
                           zip(shape, pairs, self.dilation, self.kernel_size, self.stride))
        if any(size < 1 for size in output):
            raise ValueError("Ultra convolution has an empty output")
        return shape, output, pairs

    @staticmethod
    def _records(start, count, shape):
        spatial = math.prod(shape)
        return tuple((index // spatial, _unravel(index % spatial, shape)) for index in range(start, start + count))

    def _source(self, coordinate, kernel_index, geometry):
        shape, _, pairs = geometry
        kernel = _unravel(kernel_index, self.kernel_size)
        source = tuple(position*step - before + offset*rate for position, step, (before, _), offset, rate in
                       zip(coordinate, self.stride, pairs, kernel, self.dilation))
        mapped = []
        for position, size in zip(source, shape):
            if 0 <= position < size:
                mapped.append(position)
            elif self.padding_mode == "zeros":
                return None
            elif self.padding_mode == "replicate":
                mapped.append(max(0, min(size - 1, position)))
            elif self.padding_mode == "circular":
                mapped.append(position % size)
            else:
                reflected = position % (2 * (size - 1))
                mapped.append(reflected if reflected < size else 2*(size-1)-reflected)
        return tuple(mapped)

    def _target(self, coordinate, kernel_index, geometry):
        output = geometry[1]
        kernel = _unravel(kernel_index, self.kernel_size)
        target = tuple(position*step - pad + offset*rate for position, step, pad, offset, rate in
                       zip(coordinate, self.stride, self.padding, kernel, self.dilation))
        return target if all(0 <= value < size for value, size in zip(target, output)) else None

    def _input_tile(self, inputs, records, group, column, columns, geometry):
        values = []
        for batch, coordinate in records:
            vector = []
            for feature in range(column, column + columns):
                channel = group * self.in_per_group + (feature if self.transposed else feature // self.kernel_count)
                source = coordinate if self.transposed else self._source(coordinate, feature % self.kernel_count, geometry)
                vector.append(0.0 if source is None else float(inputs[(batch, channel, *source)].detach().item()))
            values.append(vector)
        result = torch.tensor(values, dtype=torch.float64)
        if not bool(torch.isfinite(result).all().item()):
            raise ValueError("Ultra convolution input activity is nonfinite")
        return result

    def _output_gradient_tile(self, gradient, records, group, row, rows, geometry):
        values = []
        for batch, coordinate in records:
            vector = []
            for feature in range(row, row + rows):
                channel = group * self.out_per_group + (feature // self.kernel_count if self.transposed else feature)
                target = self._target(coordinate, feature % self.kernel_count, geometry) if self.transposed else coordinate
                vector.append(0.0 if target is None else float(gradient[(batch, channel, *target)].detach().item()))
            values.append(vector)
        result = torch.tensor(values, dtype=torch.float64)
        if not bool(torch.isfinite(result).all().item()):
            raise ValueError("Ultra convolution output gradient is nonfinite")
        return result

    def _tiles(self, inputs, geometry, matrix):
        positions = geometry[0] if self.transposed else geometry[1]
        records = inputs.shape[0] * math.prod(positions)
        group_rows = self.out_per_group * (self.kernel_count if self.transposed else 1)
        for group in range(self.groups):
            for local_row in range(0, group_rows, _ROW_TILE):
                rows = min(_ROW_TILE, group_rows - local_row)
                for column in range(0, matrix.columns, _COLUMN_TILE):
                    columns = min(_COLUMN_TILE, matrix.columns - column)
                    yield group, local_row, group * group_rows + local_row, rows, column, columns, records, positions

    def _tile_lease(self, rows, columns, count, *, repeated=0):
        return self.owner.resources.acquire(32768 + rows * columns * 64 + count * (rows + columns) * 128 + repeated * 192,
                                            "Ultra bounded convolution gather/projection tile")

    def _forward(self, inputs, snapshot, geometry):
        with self.owner._mutation("immutable-convolution", allow_closed=True) as capability:
            return self._forward_in_phase(inputs, snapshot, geometry, capability=capability)

    def _forward_in_phase(self, inputs, snapshot, geometry, *, capability):
        self.owner._require_capability(capability)
        if inputs.device.type != "cpu":
            from .ultra_device_convolution import forward
            return forward(self, inputs, snapshot, geometry, capability)
        output = torch.zeros((inputs.shape[0], self.out_channels, *geometry[1]), dtype=inputs.dtype, device=inputs.device)
        for group, local_row, row, rows, column, columns, total, positions in self._tiles(inputs, geometry, snapshot.matrix):
            repeated = sum(row <= contact.row < row + rows and column <= contact.column < column + columns
                           for contact in snapshot.matrix.parallel.iter_contacts())
            lease = self._tile_lease(rows, columns, min(_POSITION_TILE, total), repeated=repeated)
            try:
                tile = _matrix_tile(snapshot.matrix, row, rows, column, columns)
                view = _ProjectionView(snapshot, tile)
                for start in range(0, total, _POSITION_TILE):
                    records = self._records(start, min(_POSITION_TILE, total - start), positions)
                    projected = self.owner._project_in_phase(self._input_tile(inputs, records, group, column, columns, geometry),
                        view, transpose=False, use_bias=False, capability=capability)
                    for index, (batch, coordinate) in enumerate(records):
                        for offset in range(rows):
                            feature = local_row + offset
                            channel = group * self.out_per_group + (feature // self.kernel_count if self.transposed else feature)
                            target = self._target(coordinate, feature % self.kernel_count, geometry) if self.transposed else coordinate
                            if target is not None:
                                output[(batch, channel, *target)].add_(projected[index, offset].to(device=inputs.device, dtype=inputs.dtype))
            finally:
                self.owner._release_lease(lease, capability=capability)
        if snapshot.bias is not None:
            for column in range(0, self.out_channels, _COLUMN_TILE):
                width = min(_COLUMN_TILE, self.out_channels - column)
                lease = self.owner.resources.acquire(4096 + width * 64, "Ultra convolution packed bias activation")
                try:
                    values = list(snapshot.bias.decode_tile(0, 1, column, width)[0])
                    for contact in snapshot.bias.parallel.iter_contacts():
                        if column <= contact.column < column + width:
                            values[contact.column - column] += contact.weight
                    bias = torch.tensor(values, dtype=inputs.dtype, device=inputs.device) * snapshot.scale
                    output[:, column:column + width].add_(bias.view(1, width, *([1] * self.dimensions)))
                finally:
                    self.owner._release_lease(lease, capability=capability)
        if not bool(torch.isfinite(output).all().item()):
            raise ValueError("Ultra convolution overflows its activity dtype")
        return output

    def _input_gradient(self, inputs, gradient, snapshot, geometry):
        with self.owner._mutation("immutable-convolution-adjoint", allow_closed=True) as capability:
            return self._input_gradient_in_phase(inputs, gradient, snapshot, geometry, capability=capability)

    def _input_gradient_in_phase(self, inputs, gradient, snapshot, geometry, *, capability):
        self.owner._require_capability(capability)
        if inputs.device.type != "cpu":
            from .ultra_device_convolution import input_gradient
            return input_gradient(self, inputs, gradient, snapshot, geometry, capability)
        self._validate_gradient(inputs, gradient, geometry)
        result = torch.zeros_like(inputs)
        for group, local_row, row, rows, column, columns, total, positions in self._tiles(inputs, geometry, snapshot.matrix):
            repeated = sum(row <= contact.row < row + rows and column <= contact.column < column + columns
                           for contact in snapshot.matrix.parallel.iter_contacts())
            lease = self._tile_lease(rows, columns, min(_POSITION_TILE, total), repeated=repeated)
            try:
                view = _ProjectionView(snapshot, _matrix_tile(snapshot.matrix, row, rows, column, columns))
                for start in range(0, total, _POSITION_TILE):
                    records = self._records(start, min(_POSITION_TILE, total-start), positions)
                    projected = self.owner._project_in_phase(self._output_gradient_tile(gradient, records, group, local_row, rows, geometry),
                        view, transpose=True, use_bias=False, capability=capability)
                    for index, (batch, coordinate) in enumerate(records):
                        for offset in range(columns):
                            feature = column + offset
                            channel = group * self.in_per_group + (feature if self.transposed else feature // self.kernel_count)
                            source = coordinate if self.transposed else self._source(coordinate, feature % self.kernel_count, geometry)
                            if source is not None:
                                result[(batch, channel, *source)].add_(projected[index, offset].to(device=inputs.device, dtype=inputs.dtype))
            finally:
                self.owner._release_lease(lease, capability=capability)
        if not bool(torch.isfinite(result).all().item()):
            raise ValueError("Ultra convolution input adjoint overflows its activity dtype")
        return result

    def _validate_gradient(self, inputs, gradient, geometry):
        if (not isinstance(gradient, torch.Tensor) or gradient.layout != torch.strided or
                gradient.dtype not in _FLOAT_DTYPES or gradient.shape != (inputs.shape[0], self.out_channels, *geometry[1])):
            raise ValueError("Ultra convolution output gradient has incompatible geometry")

    def learn_from_gradient(self, inputs, gradient, *, snapshot=None):
        with self.owner._mutation("learn-convolution") as capability:
            return self._learn_from_gradient_in_phase(inputs, gradient, snapshot=snapshot, capability=capability)

    def _learn_from_gradient_in_phase(self, inputs, gradient, *, snapshot, capability):
        self.owner._require_capability(capability)
        geometry = self._geometry(inputs)
        self._validate_gradient(inputs, gradient, geometry)
        own_snapshot = snapshot is None
        snapshot = snapshot or self.owner._capture_projection_in_phase(capability=capability)
        try:
            if inputs.device.type != "cpu":
                from .ultra_device_convolution import learn
                return learn(self, inputs, gradient, snapshot, geometry, capability)
            if not inputs.shape[0]:
                return self.owner._empty_learning_in_phase(snapshot, capability=capability)
            def tiles():
                for group, local_row, row, rows, column, columns, total, positions in self._tiles(inputs, geometry, snapshot.matrix):
                    lease = self._tile_lease(rows, columns, min(_POSITION_TILE, total))
                    try:
                        combined = torch.zeros((rows, columns), dtype=torch.float64)
                        for start in range(0, total, _POSITION_TILE):
                            records = self._records(start, min(_POSITION_TILE, total-start), positions)
                            incoming = self._input_tile(inputs, records, group, column, columns, geometry)
                            outgoing = self._output_gradient_tile(gradient, records, group, local_row, rows, geometry)
                            combined.add_(outgoing.t().matmul(incoming))
                        yield row, column, combined
                    finally:
                        self.owner._release_lease(lease, capability=capability)
            def biases():
                total = inputs.shape[0] * math.prod(geometry[1])
                for column in range(0, self.out_channels, _COLUMN_TILE):
                    width = min(_COLUMN_TILE, self.out_channels - column)
                    lease = self._tile_lease(1, width, min(_POSITION_TILE, total))
                    try:
                        combined = torch.zeros((1, width), dtype=torch.float64)
                        for start in range(0, total, _POSITION_TILE):
                            for batch, coordinate in self._records(start, min(_POSITION_TILE, total-start), geometry[1]):
                                combined[0].add_(gradient[(batch, slice(column, column + width), *coordinate)].detach().to(device="cpu", dtype=torch.float64))
                        yield 0, column, combined
                    finally:
                        self.owner._release_lease(lease, capability=capability)
            return self.owner._learn_tiles_in_phase(snapshot, tiles(),
                bias_tiles=biases() if snapshot.bias is not None else None, capability=capability)
        finally:
            if own_snapshot:
                self.owner._close_projection_in_phase(snapshot, capability=capability,
                                                     committed=snapshot.learning_committed)

    def forward(self, inputs, output_size=None):
        if output_size is not None:
            raise ValueError("explicit Ultra transposed-convolution output_size is unsupported")
        learn = self.training and self.owner.training and self.owner.learning_rate > 0
        trigger = self.owner._autograd_trigger if learn else self.owner._autograd_trigger.detach()
        return _UltraConvolutionAutograd.apply(inputs, trigger, self, learn)

    def get_extra_state(self):
        return {"format": "omni-ultra-convolution-view", "version": 1, "owner_id": self.owner.owner_id,
                "dimensions": self.dimensions, "transposed": self.transposed,
                "in_channels": self.in_channels, "out_channels": self.out_channels,
                "kernel": self.kernel_size, "stride": self.stride, "padding": self.padding,
                "dilation": self.dilation, "groups": self.groups, "padding_mode": self.padding_mode,
                "output_padding": self.output_padding}

    def set_extra_state(self, value):
        if value != self.get_extra_state():
            raise ValueError("Ultra convolution view configuration differs from its saved owner")


class UltraPackedConv1d(_UltraPackedConv): dimensions = 1
class UltraPackedConv2d(_UltraPackedConv): dimensions = 2
class UltraPackedConv3d(_UltraPackedConv): dimensions = 3
class UltraPackedConvTranspose1d(UltraPackedConv1d): transposed = True
class UltraPackedConvTranspose2d(UltraPackedConv2d): transposed = True
class UltraPackedConvTranspose3d(UltraPackedConv3d): transposed = True


class UltraPackedGain(nn.Module):
    """A fixed base plus the same owner's learned packed channel offset."""
    def __init__(self, owner: UltraTorchMatrixOwner, *, base=1.0):
        super().__init__()
        if owner.matrix.rows != 1 or owner.bias_matrix is not None:
            raise ValueError("Ultra gain requires a single packed row without bias")
        self.offset = UltraPackedEmbedding(owner, dtype=torch.float32)
        self.base = _finite(base, "Ultra fixed gain base")

    def forward(self, inputs):
        if (not isinstance(inputs, torch.Tensor) or inputs.layout != torch.strided or inputs.dtype not in _FLOAT_DTYPES or
                inputs.ndim < 1 or inputs.shape[-1] != self.offset.embedding_dim):
            raise ValueError("Ultra gain input has a different channel width")
        if inputs.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.offset.owner.resources)
        if not bool(torch.isfinite(inputs).all().item()):
            raise ValueError("Ultra gain requires finite channel activity")
        index = torch.zeros((1,), dtype=torch.long, device=inputs.device)
        delta = self.offset(index).squeeze(0).to(dtype=inputs.dtype)
        output = inputs * (self.base + delta)
        if not bool(torch.isfinite(output).all().item()):
            raise ValueError("Ultra gain output overflows its activity dtype")
        return output

    def get_extra_state(self): return {"format": "omni-ultra-channel-gain", "version": 1, "base": self.base}
    def set_extra_state(self, value):
        if value != self.get_extra_state(): raise ValueError("Ultra fixed gain configuration differs")


class UltraRMSNorm(nn.Module):
    """Native RMS convention: fp32 RMS and identity plus packed gain offset."""
    def __init__(self, owner: UltraTorchMatrixOwner, *, eps=1e-6):
        super().__init__()
        self.eps = _finite(eps, "Ultra RMS epsilon")
        if self.eps <= 0: raise ValueError("Ultra RMS epsilon must be positive")
        self.gain = UltraPackedGain(owner, base=1.0)

    def forward(self, inputs):
        if not isinstance(inputs, torch.Tensor) or inputs.dtype not in _FLOAT_DTYPES or inputs.ndim < 1:
            raise ValueError("Ultra RMS normalization requires floating channel activity")
        if inputs.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.gain.offset.owner.resources)
        rms = inputs.float().square().mean(dim=-1, keepdim=True)
        return self.gain(inputs * torch.rsqrt(rms.to(inputs.dtype) + self.eps))

    def get_extra_state(self): return {"format": "omni-ultra-rms-view", "version": 1, "eps": self.eps}
    def set_extra_state(self, value):
        if value != self.get_extra_state(): raise ValueError("Ultra RMS epsilon differs from saved configuration")


class UltraPackedScalar(nn.Module):
    """Native residual scalar convention: tanh(base + sum(packed digits))."""
    def __init__(self, owner: UltraTorchMatrixOwner, *, base: float):
        super().__init__()
        if owner.matrix.rows != 1 or owner.bias_matrix is not None:
            raise ValueError("Ultra scalar requires a single packed digit row")
        self.levels = UltraPackedEmbedding(owner, dtype=torch.float32)
        self.base = _finite(base, "Ultra fixed scalar base")

    def forward(self):
        if self.levels.owner._autograd_trigger.device.type != "cpu":
            from .ultra_device_activity import require_device_activity
            require_device_activity(self.levels.owner.resources)
        index = torch.zeros((1,), dtype=torch.long, device=self.levels.owner._autograd_trigger.device)
        return torch.tanh(self.base + self.levels(index).sum())

    def get_extra_state(self): return {"format": "omni-ultra-residual-scalar", "version": 1, "base": self.base}
    def set_extra_state(self, value):
        if value != self.get_extra_state(): raise ValueError("Ultra scalar base differs from its saved configuration")


@dataclass(frozen=True)
class _LearningRollback:
    owner: UltraTorchMatrixOwner
    matrix: object
    bias: object
    credits: array
    bias_credits: array
    row_stability: array
    bias_row_stability: array
    stability_strength: float
    pending_stability_events: int
    revision: int
    epoch: int
    lease: object
    discarded_readers: tuple = ()
    reservation_bytes: int = 0
    credit_binding: object = None
    bias_credit_binding: object = None
    dirty_page_limit: int = 2
    resident_lease: object = None
    retired_resident_lease: object = None
    retired_resident_bytes: int = 0
    snapshot_charge_adopted: bool = False


class UltraLearningTransaction:
    """Explicit begin/commit/discard across canonical packed module owners.

    Locks serialize other threads. Each rollback copy and its immutable old
    contact bytes are reserved before the first training mutation. Discard is
    allocation-free and invalidates abandoned graphs through the owner epoch.
    Do not close/restore owners or change geometry inside this learning scope.
    """
    def __init__(self, owners):
        unique = {id(owner): owner for owner in owners}
        if any(not isinstance(owner, UltraTorchMatrixOwner) for owner in unique.values()):
            raise TypeError("Ultra learning transactions require actual canonical packed owners")
        self.owners = tuple(sorted(unique.values(), key=lambda owner: (owner.owner_id, id(owner))))
        self._saved, self._locks, self.active = [], [], False
        self._thread_id = None

    def begin(self):
        if self.active: raise RuntimeError("Ultra learning transaction is already active")
        self._thread_id = threading.get_ident()
        try:
            for owner in self.owners:
                owner._lock.acquire()
                self._locks.append(owner._lock)
                owner._open()
                if owner._epoch >= (1 << 63) - 1:
                    raise OverflowError("Ultra transaction requires an available rollback epoch")
            # Fence ALL owners before the first callback. An allocation for A
            # cannot reenter B's close/restore before B's rollback is captured.
            with self._phase_all("learning-transaction-admission") as capabilities:
                for owner in self.owners:
                    size = owner.matrix.packed_authoritative_bytes + (0 if owner.bias_matrix is None else owner.bias_matrix.packed_authoritative_bytes)
                    size += 2 * (len(owner._eligibility) + len(owner._bias_eligibility)) + 4096
                    size += len(owner._row_stability) + len(owner._bias_row_stability) + 16
                    if owner._paged_activity_state:
                        # Independent page readers reserve their own metadata
                        # through the same pool; no full integer array is cloned.
                        size = 8192
                    lease = owner.resources.acquire(size, "Ultra pre-reserved multi-owner learning rollback")
                    matrix = bias = credits = bias_credits = rows = bias_rows = None
                    try:
                        matrix, bias = _pin_matrix(owner.matrix), _pin_matrix(owner.bias_matrix)
                        if owner._paged_activity_state:
                            credits, bias_credits = _pin_matrix(owner._eligibility), _pin_matrix(owner._bias_eligibility)
                            rows, bias_rows = _pin_matrix(owner._row_stability), _pin_matrix(owner._bias_row_stability)
                        else:
                            credits, bias_credits = array("h", owner._eligibility), array("h", owner._bias_eligibility)
                            rows, bias_rows = array("B", owner._row_stability), array("B", owner._bias_row_stability)
                        entry = _LearningRollback(owner, matrix, bias,
                            credits, bias_credits, rows, bias_rows,
                            owner._packed_stability_strength, owner._pending_stability_events,
                            owner.revision, owner._epoch, lease, reservation_bytes=size,
                            credit_binding=owner._credit_binding, bias_credit_binding=owner._bias_credit_binding,
                            dirty_page_limit=owner._activity_dirty_page_limit, resident_lease=owner._resident_lease)
                    except BaseException:
                        payload = (matrix, bias, credits, bias_credits, rows, bias_rows)
                        owner._retire(_PackedOwnerResources(lease, _matrix_readers(*payload)),
                            payload, size, capability=capabilities[owner], committed=False)
                        raise
                    self._saved.append(entry)
        except BaseException:
            if self._saved:
                self._finish(committed=False)
            else:
                # A rejected same-thread phase reentry owns no snapshot, but
                # may have recursively acquired locks before phase admission.
                # Do not ask the busy owner for another cleanup phase.
                self._unlock()
            raise
        self.active = True
        return self

    @contextmanager
    def _phase_all(self, phase, *, allow_pending=False, allow_closed=False):
        """Explicit caller-held capabilities for this locked canonical closure."""
        if self._thread_id != threading.get_ident():
            raise RuntimeError("Ultra transaction phases require their owning thread")
        with ExitStack() as stack:
            capabilities = {owner: stack.enter_context(owner._mutation(phase,
                allow_pending=allow_pending, allow_closed=allow_closed))
                for owner in self.owners[:len(self._locks)]}
            yield capabilities

    def _finish(self, *, committed, restore=False):
        if any(owner._mutation_phase is not None for owner in self.owners[:len(self._locks)]):
            raise RuntimeError("cannot recursively reenter an Ultra transaction publication phase")
        failures = []
        try:
            with self._phase_all("learning-transaction-retirement", allow_pending=True,
                                 allow_closed=True) as capabilities:
                if restore:
                    for entry in self._saved:
                        owner = entry.owner
                        object.__setattr__(entry, "discarded_readers", _matrix_readers(*owner._owned_payload()))
                        if owner._resident_lease is not entry.resident_lease:
                            # Growth retired/replaced the original resident
                            # charge. The independently admitted old-state copy
                            # now becomes the restored canonical allocation.
                            object.__setattr__(entry, "retired_resident_lease", owner._resident_lease)
                            object.__setattr__(entry, "retired_resident_bytes",
                                owner.owned_payload_accounting()["ownedPayloadBytes"] + 4096)
                            owner._resident_lease = entry.lease
                            object.__setattr__(entry, "snapshot_charge_adopted", True)
                        owner._matrix, owner._bias = entry.matrix, entry.bias
                        owner._eligibility, owner._bias_eligibility = entry.credits, entry.bias_credits
                        owner._row_stability, owner._bias_row_stability = entry.row_stability, entry.bias_row_stability
                        owner._packed_stability_strength = entry.stability_strength
                        owner._pending_stability_events = entry.pending_stability_events
                        owner._credit_binding, owner._bias_credit_binding = entry.credit_binding, entry.bias_credit_binding
                        owner._activity_dirty_page_limit = entry.dirty_page_limit
                        owner.revision, owner._epoch = entry.revision, entry.epoch + 1
                saved, self._saved = self._saved, []
                for entry in reversed(saved):
                    size = entry.reservation_bytes
                    try:
                        readers = entry.discarded_readers if restore else _matrix_readers(entry.matrix, entry.bias,
                            entry.credits, entry.bias_credits, entry.row_stability, entry.bias_row_stability)
                        lease = entry.retired_resident_lease if entry.snapshot_charge_adopted else entry.lease
                        if entry.snapshot_charge_adopted:
                            size = entry.retired_resident_bytes
                        entry.owner._retire(_PackedOwnerResources(lease, readers), entry, size,
                            capability=capabilities[entry.owner], committed=committed)
                    except BaseException as error:
                        failures.append(error)
        finally:
            self._unlock()
        if failures:
            first = failures[0]
            first.retirement_owners = tuple(entry.owner for entry in saved if entry.owner.pending_retirements)
            raise first

    def _unlock(self):
        for lock in reversed(self._locks): lock.release()
        self._locks.clear()
        self.active = False
        self._thread_id = None

    def _require_active(self):
        if not self.active: raise RuntimeError("Ultra learning transaction has not begun")
        if self._thread_id != threading.get_ident():
            raise RuntimeError("Ultra learning transaction must finish on its owning thread")

    def commit(self):
        self._require_active()
        self._finish(committed=True)

    def discard(self):
        self._require_active()
        self._finish(committed=False, restore=True)

    def __enter__(self): return self.begin()
    def __exit__(self, kind, error, traceback):
        if self.active:
            self.discard() if kind is not None else self.commit()
        return False


from .exact_prefix_reuse import register_native_pure_module as _register_pure_module
_register_pure_module(globals())
