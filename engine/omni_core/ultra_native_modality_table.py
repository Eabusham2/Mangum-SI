"""Native modality code tables over their actual transposed packed26 owner.

No legacy sign2/nibble getters, duplicate codebook, float learned master or
whole one-hot matrix. Reads, exact distance scores, adjoints and touched-column
credit use bounded tiles. Learning joins the owner's normal deferred global
transaction when one is active, including parallel contacts/metaplasticity.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable

from .ultra_torch import UltraPackedLinear, UltraTorchMatrixOwner
from .working_attention_paging import current_working_attention_pager


_ROWS, _CODES, _SAMPLES = 32, 64, 32


def native_owner(table):
    view = table.projection
    if type(view) is not UltraPackedLinear: return None
    owner = view.owner
    if (type(owner) is not UltraTorchMatrixOwner or owner.matrix.shape != (table.dimensions, table.rows)
            or owner.bias_matrix is not None or view.has_bias):
        raise ValueError("Ultra modality code table has a foreign owner or transposed geometry")
    return owner


@contextmanager
def _scratch(owner, size, purpose, capability, device=None):
    lease = owner.resources.acquire(size, purpose)
    try:
        activity = current_working_attention_pager()
        if activity is not None:
            activity.check_cancelled()
            if device is not None: activity.admit_compute(size, purpose, device=device)
        yield
    finally: owner._release_lease(lease, byte_count=size, capability=capability)


def _validate_snapshot(owner, snapshot):
    if snapshot.owner_id != owner.owner_id or snapshot.closed or snapshot.bias is not None:
        raise ValueError("Ultra modality table needs its own open bias-free projection snapshot")


def _columns(matrix, row, rows, ids):
    values = [[matrix.contact(feature, code).weight for code in ids] for feature in range(row, row + rows)]
    for contact in matrix.parallel.iter_contacts():
        if row <= contact.row < row + rows:
            for index, code in enumerate(ids):
                if code == contact.column: values[contact.row - row][index] += contact.weight
    return torch.tensor(values, dtype=torch.float64)


def _ids(indices, start, count): return tuple(int(value) for value in indices.reshape(-1)[start:start + count].detach().cpu())


def _read(owner, snapshot, indices):
    if indices.device.type != "cpu":
        from .ultra_device_modality_table import read
        return read(owner, snapshot, indices)
    _validate_snapshot(owner, snapshot)
    owner._validate_indices(indices, snapshot.matrix.columns)
    with owner._mutation("native-modality-column-read", allow_closed=True) as capability:
        size = 65536 + indices.numel() * snapshot.matrix.rows * 4
        with _scratch(owner, size, "Ultra selected modality codes output and bounded tiles", capability, indices.device):
            output = torch.empty((indices.numel(), snapshot.matrix.rows), device=indices.device, dtype=torch.float32)
            for sample in range(0, indices.numel(), _SAMPLES):
                ids = _ids(indices, sample, min(_SAMPLES, indices.numel() - sample))
                for row in range(0, snapshot.matrix.rows, _ROWS):
                    rows = min(_ROWS, snapshot.matrix.rows - row)
                    values = _columns(snapshot.matrix, row, rows, ids).T.mul_(snapshot.scale)
                    converted = values.to(device=indices.device, dtype=torch.float32)
                    if not bool(torch.isfinite(converted).all().item()): raise ValueError("Ultra modality code output overflows")
                    output[sample:sample + len(ids), row:row + rows].copy_(converted)
            return output.reshape(*indices.shape, snapshot.matrix.rows)


def _validate_inputs(inputs, width):
    if not isinstance(inputs, torch.Tensor) or not inputs.is_floating_point() or inputs.ndim < 2 or inputs.shape[-1] != width:
        raise ValueError("Ultra modality table activity has invalid dtype/geometry")
    flat = inputs.reshape(-1, width)
    for start in range(0, flat.shape[0], _SAMPLES):
        if not bool(torch.isfinite(flat[start:start + _SAMPLES]).all().item()):
            raise ValueError("Ultra modality activity must be finite")
    return flat


def _score_tile(matrix, scale, flat, start, count, code, codes):
    product = torch.zeros((count, codes), dtype=torch.float64)
    norm = torch.zeros(codes, dtype=torch.float64)
    ids = tuple(range(code, code + codes))
    for row in range(0, matrix.rows, _ROWS):
        rows = min(_ROWS, matrix.rows - row)
        weights = _columns(matrix, row, rows, ids).mul_(scale)
        values = flat[start:start + count, row:row + rows].detach().to(device="cpu", dtype=torch.float64)
        product.add_(values @ weights)
        norm.add_(weights.square().sum(0))
    return product.mul_(2.).sub_(norm)


def _scores(owner, snapshot, inputs, *, nearest=False):
    if inputs.device.type != "cpu":
        from .ultra_device_modality_table import scores
        return scores(owner, snapshot, inputs, nearest=nearest)
    _validate_snapshot(owner, snapshot)
    flat = _validate_inputs(inputs, snapshot.matrix.rows)
    with owner._mutation("native-modality-distance", allow_closed=True) as capability:
        size = 262144 + flat.shape[0] * (8 if nearest else snapshot.matrix.columns * 4)
        with _scratch(owner, size, "Ultra bounded code distances and selected indices", capability, inputs.device):
            output = torch.empty(flat.shape[0] if nearest else (flat.shape[0], snapshot.matrix.columns),
                device=inputs.device, dtype=torch.long if nearest else torch.float32)
            for start in range(0, flat.shape[0], _SAMPLES):
                count = min(_SAMPLES, flat.shape[0] - start)
                best, indices = torch.full((count,), -torch.inf, dtype=torch.float64), torch.zeros(count, dtype=torch.long)
                for code in range(0, snapshot.matrix.columns, _CODES):
                    codes = min(_CODES, snapshot.matrix.columns - code)
                    scores = _score_tile(snapshot.matrix, snapshot.scale, flat, start, count, code, codes)
                    if not bool(torch.isfinite(scores).all().item()): raise ValueError("Ultra modality distances overflow")
                    if nearest:
                        values, local = scores.max(-1)
                        changed = values > best  # Stable first-code tie, as native argmax.
                        best[changed], indices[changed] = values[changed], local[changed] + code
                    else:
                        converted = scores.to(device=inputs.device, dtype=torch.float32)
                        if not bool(torch.isfinite(converted).all().item()): raise ValueError("Ultra modality distance output overflows")
                        output[start:start + count, code:code + codes].copy_(converted)
                if nearest: output[start:start + count].copy_(indices.to(inputs.device))
            return output.reshape(*inputs.shape[:-1]) if nearest else output.reshape(*inputs.shape[:-1], snapshot.matrix.columns)


def _score_gradient(owner, snapshot, gradient):
    if gradient.device.type != "cpu":
        from .ultra_device_modality_table import score_gradient
        return score_gradient(owner, snapshot, gradient)
    _validate_snapshot(owner, snapshot)
    flat = _validate_inputs(gradient, snapshot.matrix.columns)
    with owner._mutation("native-modality-distance-adjoint", allow_closed=True) as capability:
        with _scratch(owner, 262144 + flat.shape[0] * snapshot.matrix.rows * 4,
                "Ultra exact old-snapshot modality distance input derivative", capability, gradient.device):
            output = torch.empty((flat.shape[0], snapshot.matrix.rows), device=gradient.device, dtype=gradient.dtype)
            for start in range(0, flat.shape[0], _SAMPLES):
                count = min(_SAMPLES, flat.shape[0] - start)
                for row in range(0, snapshot.matrix.rows, _ROWS):
                    rows = min(_ROWS, snapshot.matrix.rows - row)
                    values = torch.zeros((count, rows), dtype=torch.float64)
                    for code in range(0, snapshot.matrix.columns, _CODES):
                        codes = min(_CODES, snapshot.matrix.columns - code)
                        weights = _columns(snapshot.matrix, row, rows, tuple(range(code, code + codes))).mul_(snapshot.scale)
                        incoming = flat[start:start + count, code:code + codes].detach().to(device="cpu", dtype=torch.float64)
                        values.add_(2. * incoming @ weights.T)
                    converted = values.to(device=gradient.device, dtype=gradient.dtype)
                    if not bool(torch.isfinite(converted).all().item()): raise ValueError("Ultra modality distance derivative overflows")
                    output[start:start + count, row:row + rows].copy_(converted)
            return output.reshape(*gradient.shape[:-1], snapshot.matrix.rows)


def _learn(owner, snapshot, gradient, indices=None):
    if gradient.device.type != "cpu":
        from .ultra_device_modality_table import learn
        return learn(owner, snapshot, gradient, indices)
    _validate_snapshot(owner, snapshot)
    rows, columns = snapshot.matrix.shape
    if indices is not None:
        owner._validate_indices(indices, columns)
        if tuple(gradient.shape) != (*indices.shape, rows): raise ValueError("Ultra selected code derivatives have different geometry")
    elif tuple(gradient.shape) != (columns, rows): raise ValueError("Ultra complete code derivatives have different geometry")
    flat = _validate_inputs(gradient, rows)
    def tiles():
        capability = owner._mutation_capability
        size = 262144 + (0 if indices is None else indices.numel() * 96)
        with _scratch(owner, size, "Ultra touched modality-code derivative identities and tiles", capability):
            if indices is None:
                for row in range(0, rows, _ROWS):
                    height = min(_ROWS, rows - row)
                    for code in range(0, columns, _CODES):
                        width = min(_CODES, columns - code)
                        yield row, code, flat[code:code + width, row:row + height].detach().T.to(device="cpu", dtype=torch.float64)
            else:
                touched = set()
                for sample in range(0, indices.numel(), _SAMPLES): touched.update(_ids(indices, sample, _SAMPLES))
                for row in range(0, rows, _ROWS):
                    height = min(_ROWS, rows - row)
                    for code in sorted(touched):
                        values = torch.zeros((height, 1), dtype=torch.float64)
                        for sample in range(0, indices.numel(), _SAMPLES):
                            count = min(_SAMPLES, indices.numel() - sample)
                            ids = _ids(indices, sample, count)
                            incoming = flat[sample:sample + count, row:row + height].detach().to(device="cpu", dtype=torch.float64)
                            for index, identity in enumerate(ids):
                                if identity == code: values[:, 0].add_(incoming[index])
                        yield row, code, values
    return owner._learn_tiles(snapshot, tiles())


class _SelectedRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, indices, trigger, owner, learn):
        snapshot = owner.capture_projection(pinned_activity_bytes=indices.numel() * (indices.element_size() + owner.matrix.rows * 4))
        try: output = _read(owner, snapshot, indices)
        except BaseException: snapshot.close(); raise
        ctx.owner, ctx.snapshot, ctx.learn = owner, snapshot, learn
        ctx.save_for_backward(indices)
        return output
    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        if ctx.learn: _learn(ctx.owner, ctx.snapshot, gradient, ctx.saved_tensors[0])
        return None, None, None, None


class _Distance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, owner):
        snapshot = owner.capture_projection(pinned_activity_bytes=inputs.numel() * inputs.element_size())
        try: output = _scores(owner, snapshot, inputs)
        except BaseException: snapshot.close(); raise
        ctx.owner, ctx.snapshot = owner, snapshot
        return output
    @staticmethod
    @once_differentiable
    def backward(ctx, gradient): return _score_gradient(ctx.owner, ctx.snapshot, gradient), None


def read(table, indices):
    owner = native_owner(table)
    learn = table.training and owner.training and owner.learning_rate > 0
    trigger = owner._autograd_trigger if learn else owner._autograd_trigger.detach()
    return _SelectedRead.apply(indices, trigger, owner, learn)


def scores(table, inputs): return _Distance.apply(inputs, native_owner(table))


def direct(table, operation, value, gradient=None):
    owner = native_owner(table)
    snapshot = owner.capture_projection(pinned_activity_bytes=value.numel() * value.element_size() +
        (0 if gradient is None else gradient.numel() * gradient.element_size()))
    try:
        if operation == "read": return _read(owner, snapshot, value)
        if operation == "nearest": return _scores(owner, snapshot, value, nearest=True)
        if operation == "scores": return _scores(owner, snapshot, value)
        if operation == "score-gradient": return _score_gradient(owner, snapshot, value)
        if operation == "learn-selected": return _learn(owner, snapshot, gradient, value)
        if operation == "learn": return _learn(owner, snapshot, value)
        raise ValueError("unknown native code-table operation")
    finally: snapshot.close()


__all__ = ["native_owner", "read", "scores", "direct"]
