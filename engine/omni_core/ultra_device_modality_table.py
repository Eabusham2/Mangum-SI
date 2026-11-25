"""Actual bounded MPS codebook activity over the SAME transposed Ultra owner.

Selected code IDs are routing metadata only. Packed26 ABI2 projection decodes
bounded code/feature tiles on GPU, then distances/adjoints/credit reductions
run there. Only the final bounded derivative tile returns to CPU discrete
authority. No floating CPU score executor, full one-hot or learned master.
"""
from __future__ import annotations

import torch

from .ultra_device_activity import require_device_activity
from .ultra_torch import _matrix_tile
from .ultra_torch_ops import _ProjectionView
from .ultra_native_modality_table import _scratch, _validate_snapshot, _validate_inputs, _ROWS, _CODES, _SAMPLES


def _allocator(owner, value):
    from .ultra_device_projection import allocator_for
    allocator = allocator_for(owner, value.device)
    if require_device_activity(owner.resources).allocator is not allocator:
        raise ValueError("Ultra codebook activity changed its actual native allocation owner")
    return allocator


def _ids(indices, start, count):
    # Bounded token identity metadata, never latent/logit arithmetic on CPU.
    return tuple(int(value) for value in indices.reshape(-1)[start:start + count].detach().cpu())


def _columns(owner, snapshot, ids, row, rows, capability):
    """GPU selected columns via small one-hot ROUTING tiles, never full table."""
    allocator = require_device_activity(owner.resources).allocator
    device = require_device_activity(owner.resources).target()
    output = allocator.empty((len(ids), rows), dtype=torch.float32, device=device,
        purpose="Ultra GPU selected-code activity tile", zero=True)
    for first in sorted({code // _CODES * _CODES for code in ids}):
        width = min(_CODES, snapshot.matrix.columns - first)
        selected = [(sample, code - first) for sample, code in enumerate(ids) if first <= code < first + width]
        routing = allocator.empty((len(ids), width), dtype=torch.float32, device=device,
            purpose="Ultra bounded code-ID routing tile", zero=True)
        coordinates = allocator.from_cpu(torch.tensor(selected, dtype=torch.int64).T.contiguous(), device=device,
            purpose="Ultra code-ID routing coordinates")
        routing[coordinates[0], coordinates[1]] = 1.
        tile = _matrix_tile(snapshot.matrix, row, rows, first, width)
        view = _ProjectionView(snapshot, tile)
        output.add_(owner._project_in_phase(routing, view, transpose=False, use_bias=False, capability=capability))
    return output


def read(owner, snapshot, indices):
    _validate_snapshot(owner, snapshot); owner._validate_indices(indices, snapshot.matrix.columns)
    allocator = _allocator(owner, indices)
    with owner._mutation("native-GPU-modality-column-read", allow_closed=True) as capability:
        with _scratch(owner, 262144 + indices.numel() * snapshot.matrix.rows * 4,
                "Ultra GPU selected codes and bounded routing metadata", capability, indices.device):
            output = allocator.empty((indices.numel(), snapshot.matrix.rows), dtype=torch.float32, device=indices.device,
                purpose="Ultra GPU selected code output")
            for sample in range(0, indices.numel(), _SAMPLES):
                ids = _ids(indices, sample, min(_SAMPLES, indices.numel() - sample))
                for row in range(0, snapshot.matrix.rows, _ROWS):
                    rows = min(_ROWS, snapshot.matrix.rows - row)
                    values = _columns(owner, snapshot, ids, row, rows, capability)
                    if not bool(torch.isfinite(values).all()): raise ValueError("Ultra GPU selected codes overflow")
                    output[sample:sample + len(ids), row:row + rows].copy_(values)
            return output.reshape(*indices.shape, snapshot.matrix.rows)


def _score_tile(owner, snapshot, flat, start, count, code, codes, capability):
    allocator = _allocator(owner, flat)
    product = allocator.empty((count, codes), dtype=torch.float32, device=flat.device, purpose="Ultra GPU distance product tile", zero=True)
    norm = allocator.empty((codes,), dtype=torch.float32, device=flat.device, purpose="Ultra GPU code squared norms", zero=True)
    for row in range(0, snapshot.matrix.rows, _ROWS):
        rows = min(_ROWS, snapshot.matrix.rows - row)
        weights = _columns(owner, snapshot, tuple(range(code, code + codes)), row, rows, capability)
        product.add_(flat[start:start + count, row:row + rows].float() @ weights.T)
        norm.add_(weights.square().sum(-1))
    return product.mul_(2.).sub_(norm)


def scores(owner, snapshot, inputs, *, nearest=False):
    _validate_snapshot(owner, snapshot); flat = _validate_inputs(inputs, snapshot.matrix.rows)
    allocator = _allocator(owner, inputs)
    with owner._mutation("native-GPU-modality-distance", allow_closed=True) as capability:
        with _scratch(owner, 262144 + flat.shape[0] * (8 if nearest else snapshot.matrix.columns * 4),
                "Ultra GPU code distance output and bounded tiles", capability, inputs.device):
            output = allocator.empty((flat.shape[0],) if nearest else (flat.shape[0], snapshot.matrix.columns),
                dtype=torch.int64 if nearest else torch.float32, device=inputs.device, purpose="Ultra GPU code distances/IDs")
            for start in range(0, flat.shape[0], _SAMPLES):
                count = min(_SAMPLES, flat.shape[0] - start)
                best = torch.full((count,), -torch.inf, dtype=torch.float32, device=inputs.device)
                indices = torch.zeros((count,), dtype=torch.int64, device=inputs.device)
                for code in range(0, snapshot.matrix.columns, _CODES):
                    codes = min(_CODES, snapshot.matrix.columns - code)
                    values = _score_tile(owner, snapshot, flat, start, count, code, codes, capability)
                    if not bool(torch.isfinite(values).all()): raise ValueError("Ultra GPU code distances overflow")
                    if nearest:
                        maximum, local = values.max(-1)
                        changed = maximum > best
                        indices = torch.where(changed, local + code, indices)
                        best = torch.where(changed, maximum, best)
                    else: output[start:start + count, code:code + codes].copy_(values)
                if nearest: output[start:start + count].copy_(indices)
            return output.reshape(*inputs.shape[:-1]) if nearest else output.reshape(*inputs.shape[:-1], snapshot.matrix.columns)


def score_gradient(owner, snapshot, gradient):
    _validate_snapshot(owner, snapshot); flat = _validate_inputs(gradient, snapshot.matrix.columns)
    allocator = _allocator(owner, gradient)
    with owner._mutation("native-GPU-modality-distance-adjoint", allow_closed=True) as capability:
        with _scratch(owner, 262144 + flat.shape[0] * snapshot.matrix.rows * gradient.element_size(),
                "Ultra GPU bounded code distance input adjoint", capability, gradient.device):
            output = allocator.empty((flat.shape[0], snapshot.matrix.rows), dtype=gradient.dtype, device=gradient.device,
                purpose="Ultra GPU code distance adjoint")
            for start in range(0, flat.shape[0], _SAMPLES):
                count = min(_SAMPLES, flat.shape[0] - start)
                for row in range(0, snapshot.matrix.rows, _ROWS):
                    rows = min(_ROWS, snapshot.matrix.rows - row)
                    values = torch.zeros((count, rows), dtype=torch.float32, device=gradient.device)
                    for code in range(0, snapshot.matrix.columns, _CODES):
                        codes = min(_CODES, snapshot.matrix.columns - code)
                        weights = _columns(owner, snapshot, tuple(range(code, code + codes)), row, rows, capability)
                        values.add_(2. * flat[start:start + count, code:code + codes].float() @ weights)
                    output[start:start + count, row:row + rows].copy_(values.to(dtype=gradient.dtype))
            return output.reshape(*gradient.shape[:-1], snapshot.matrix.rows)


def learn(owner, snapshot, gradient, indices=None):
    _validate_snapshot(owner, snapshot); rows, columns = snapshot.matrix.shape
    if indices is not None:
        owner._validate_indices(indices, columns)
        if tuple(gradient.shape) != (*indices.shape, rows): raise ValueError("Ultra GPU code derivatives differ")
    elif tuple(gradient.shape) != (columns, rows): raise ValueError("Ultra GPU complete code derivatives differ")
    flat = _validate_inputs(gradient, rows); _allocator(owner, gradient)
    def tiles():
        capability = owner._mutation_capability
        with _scratch(owner, 262144 + (0 if indices is None else indices.numel() * 96),
                "Ultra GPU code gradient routing and bounded credit transfer", capability):
            if indices is None:
                for row in range(0, rows, _ROWS):
                    height = min(_ROWS, rows - row)
                    for code in range(0, columns, _CODES):
                        width = min(_CODES, columns - code)
                        yield row, code, flat[code:code + width, row:row + height].detach().T.cpu().to(torch.float64)
            else:
                touched = set()
                for sample in range(0, indices.numel(), _SAMPLES): touched.update(_ids(indices, sample, min(_SAMPLES, indices.numel() - sample)))
                for row in range(0, rows, _ROWS):
                    height = min(_ROWS, rows - row)
                    for code in sorted(touched):
                        values = torch.zeros((height, 1), dtype=torch.float32, device=gradient.device)
                        for sample in range(0, indices.numel(), _SAMPLES):
                            count = min(_SAMPLES, indices.numel() - sample)
                            ids = indices.reshape(-1)[sample:sample + count]
                            weights = (ids == code).to(torch.float32).reshape(count, 1)
                            values[:, 0].add_((flat[sample:sample + count, row:row + height].float() * weights).sum(0))
                        yield row, code, values.cpu().to(torch.float64)
    return owner._learn_tiles(snapshot, tiles())
