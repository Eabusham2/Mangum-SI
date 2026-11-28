"""Teacher-free Mini birth from the DATA of one Basic constructor owner.

The logical source is a versioned, indexed ternary field, not a Basic model
or a copy of Basic's cross-owner Torch RNG. No original dense weight,
checkpoint, training batch, or Basic pager is involved.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
import math
import re
import struct

import numpy as np
import torch

from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER
from .mini_littlebit import MiniLayout, choose_layout
from .mini_littlebit_learning import TiledWeight, dual_svid_initialize
from .mini_littlebit_state import freeze_mini_training_state


_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*")
_FIELDS = {"qualifiedName", "rows", "columns", "bias", "scaleBits", "weightInitialLevel",
           "biasInitialLevel", "weights", "biasStream"}
_TILE_ROWS, _TILE_COLS = 64, 128
_SOURCE_DOMAIN = b"omni-mini-projection-birth-v1\0"


def _stream_record(spec):
    if spec is None:
        return None
    return {"count": spec.count, "groups": spec.groups, "codeBits": spec.code_bits,
            "codeBytes": spec.code_bytes, "scaleBytes": spec.scale_bytes, "payloadBytes": spec.payload_bytes}


def _matches_stream(value, spec):
    expected = _stream_record(spec)
    if expected is None:
        return value is None
    return (type(value) is dict and value.keys() == expected.keys()
            and all(type(value[key]) is int and value[key] == size for key, size in expected.items()))


@dataclass(frozen=True, slots=True)
class MiniProjectionBirthRecipe:
    """Copied immutable constructor data; an owning factory validates provenance."""

    qualified_name: str
    rows: int
    cols: int
    bias: bool
    scale_bits: int
    weight_initial_level: int | None
    bias_initial_level: int | None
    seed: int
    padding_idx: int | None = None

    def __post_init__(self):
        BasicOwnerLayout(self.rows, self.cols, self.bias)
        if (type(self.qualified_name) is not str or len(self.qualified_name) > 256
                or not _NAME.fullmatch(self.qualified_name)):
            raise ValueError("Mini birth requires an exact qualified owner name")
        if (type(self.seed) is not int or not 0 <= self.seed <= MAX_SAFE_INTEGER
                or type(self.scale_bits) is not int or not 0 < self.scale_bits < 0x7c00):
            raise ValueError("Mini birth requires a safe seed and positive finite Basic scaleBits")
        if (any(level is not None and (type(level) is not int or level not in (-1, 0, 1))
                for level in (self.weight_initial_level, self.bias_initial_level))
                or not self.bias and self.bias_initial_level is not None):
            raise ValueError("Mini birth levels must be canonical ternary or seeded")
        if self.padding_idx is not None and (
                self.bias or type(self.padding_idx) is not int or not 0 <= self.padding_idx < self.rows):
            raise ValueError("Mini table padding requires an unbiased owner and an in-range row")

    @classmethod
    def from_basic_owner(cls, value, *, seed, padding_idx=None):
        """Read a canonical Basic plan owner without importing a Basic runtime."""
        if type(value) is not dict or set(value) != _FIELDS:
            raise ValueError("Mini birth requires the closed Basic owner recipe")
        recipe = cls(value["qualifiedName"], value["rows"], value["columns"], value["bias"],
                     value["scaleBits"], value["weightInitialLevel"], value["biasInitialLevel"],
                     seed, padding_idx)
        layout = BasicOwnerLayout(recipe.rows, recipe.cols, recipe.bias)
        if (not _matches_stream(value["weights"], layout.weights)
                or not _matches_stream(value["biasStream"], layout.bias_stream)):
            raise ValueError("Mini birth input does not match the Basic owner stream geometry")
        return recipe

    @property
    def scale(self):
        return struct.unpack("<e", struct.pack("<H", self.scale_bits))[0]


def _stream_seed(recipe, purpose):
    name = recipe.qualified_name.encode("ascii")
    return int.from_bytes(sha256(
        _SOURCE_DOMAIN + struct.pack("<Q", recipe.seed) + purpose + b"\0" + name
    ).digest()[:8], "little")


def _tile_shape(recipe):
    r, c = min(_TILE_ROWS, recipe.rows), min(_TILE_COLS, recipe.cols)
    if (r, c) == (recipe.rows, recipe.cols):
        if r >= c and r > 1:
            r = (r + 1) // 2
        elif c > 1:
            c = (c + 1) // 2
    return r, c


def _tile_bounds(value, limit, bound):
    if (type(value) is not slice or value.step is not None
            or type(value.start) is not int or type(value.stop) is not int
            or not 0 <= value.start < value.stop <= limit or value.stop - value.start > bound):
        raise ValueError("Mini birth reader only accepts in-range bounded contiguous tiles")
    return value.stop - value.start


def _signed_field(indices, seed, scale):
    # Indexed SplitMix64 version 1. uint64 overflow is intentional; no
    # backend RNG state, row traversal, tile width or host byte order enters.
    indices += np.uint64(seed)
    indices += np.uint64(0x9e3779b97f4a7c15)
    indices ^= indices >> 30
    indices *= np.uint64(0xbf58476d1ce4e5b9)
    indices ^= indices >> 27
    indices *= np.uint64(0x94d049bb133111eb)
    indices ^= indices >> 31
    indices %= 3
    return (indices.astype(np.float32) - 1.0) * np.float32(scale)


def _read_birth_tile(recipe, rows, cols):
    tile_r, tile_c = _tile_shape(recipe)
    m = _tile_bounds(rows, recipe.rows, tile_r)
    n = _tile_bounds(cols, recipe.cols, tile_c)
    level = recipe.weight_initial_level
    if level is None:
        offsets = np.arange(rows.start, rows.stop, dtype=np.uint64) * recipe.cols
        columns = np.arange(cols.start, cols.stop, dtype=np.uint64)
        values = _signed_field(offsets[:, None] + columns, _stream_seed(recipe, b"weight"), recipe.scale)
        block = torch.from_numpy(values)
    else:
        block = torch.full((m, n), level * recipe.scale, dtype=torch.float32, device="cpu")
    padding = recipe.padding_idx
    if padding is not None and rows.start <= padding < rows.stop:
        block[padding - rows.start].zero_()
    return block


def _birth_bias(recipe):
    if not recipe.bias:
        return None
    if recipe.bias_initial_level is not None:
        return torch.full((recipe.rows,), recipe.bias_initial_level * recipe.scale,
                          dtype=torch.float32, device="cpu")
    bias = torch.empty(recipe.rows, dtype=torch.float32, device="cpu")
    seed = _stream_seed(recipe, b"bias")
    for start in range(0, recipe.rows, _TILE_ROWS):
        stop = min(start + _TILE_ROWS, recipe.rows)
        values = _signed_field(np.arange(start, stop, dtype=np.uint64), seed, recipe.scale)
        bias[start:stop].copy_(torch.from_numpy(values))
    return bias


@dataclass(frozen=True, slots=True)
class MiniProjectionBirthMemory:
    """Exact raw output bytes and a separate CPU scratch admission estimate."""

    stream_bytes: int
    workspace_bytes_estimate: int

    @property
    def reservation_bytes(self):
        return self.stream_bytes + self.workspace_bytes_estimate


def _selected_layout(recipe, layout):
    if type(recipe) is not MiniProjectionBirthRecipe:
        raise TypeError("Mini birth requires an immutable projection recipe")
    if layout is None:
        return choose_layout(recipe.rows, recipe.cols)
    if type(layout) is not MiniLayout or (layout.rows, layout.cols) != (recipe.rows, recipe.cols):
        raise ValueError("Mini birth layout differs from its exact projection geometry")
    return layout


def projection_birth_memory(recipe, *, layout=None):
    layout = _selected_layout(recipe, layout)
    m, n = recipe.rows, recipe.cols
    rank, limit = max(layout.ranks), min(m, n)
    width = min(rank + 8, limit - 1) if rank < limit else rank
    master = 4 * (sum((m + n) * (r + 1) + r for r in layout.ranks) + (m if recipe.bias else 0))
    packed = layout.payload_bytes + (2 * m if recipe.bias else 0)
    tile_r, tile_c = _tile_shape(recipe)
    # Budget live thin QR/SVD operands, workspaces, primary/residual factors,
    # tile integer/float temporaries, and serializer copies. BLAS workspaces
    # and allocator overhead vary: this estimate is not measured process RSS.
    work = (8 * 1024**2 + 4 * (8 * (m + n) * width + 32 * width**2 + 512 * width)
            + 24 * tile_r * tile_c + 16 * (tile_r + tile_c) + 2 * master + packed)
    report = MiniProjectionBirthMemory(master + packed, work)
    if report.reservation_bytes > MAX_SAFE_INTEGER:
        raise ValueError("Mini birth reservation exceeds exact safe arithmetic")
    return report


@contextmanager
def initialize_mini_projection(recipe, *, reserve_ram, layout=None):
    """Stage one projection under the caller's RAM escrow, then yield streams.

    Pass the owning host's real `reserve_ram(bytes, purpose)`. The caller
    must transfer/serialize the streams inside the scope and charge retained
    packed/QAT storage to its own longer-lived admission.
    """
    layout = _selected_layout(recipe, layout)
    memory = projection_birth_memory(recipe, layout=layout)
    if not callable(reserve_ram):
        raise TypeError("Mini birth needs its caller's RAM admission")
    with reserve_ram(memory.reservation_bytes, "Mini LittleBit projection birth: " + recipe.qualified_name):
        tile_rows, tile_cols = _tile_shape(recipe)
        source = TiledWeight(recipe.rows, recipe.cols, lambda r, c: _read_birth_tile(recipe, r, c))
        state = dual_svid_initialize(
            source, layout.ranks[0], residual_rank=layout.ranks[1] if len(layout.ranks) == 2 else 0,
            bias=_birth_bias(recipe), seed=_stream_seed(recipe, b"dual-svid"),
            tile_rows=tile_rows, tile_cols=tile_cols,
        )
        if layout.scale_group != 1:
            # Seed the one trainable coefficient per group from all of its
            # initial SVID scales; each subsequent QAT update shares it.
            if recipe.padding_idx is not None:
                raise ValueError("Mini grouped scales do not support a padded embedding row")
            with torch.no_grad():
                for axis in (state.primary.h, state.primary.g):
                    for group in axis.split(layout.scale_group):
                        group.copy_(group.mean().expand_as(group))
            state = replace(state, scale_group=layout.scale_group)
        if recipe.padding_idx is not None:
            # A zero logical input row remains zero even in a degenerate
            # singular subspace or after the approximate residual fit.
            with torch.no_grad():
                state.primary.h[recipe.padding_idx] = 0
                if state.residual is not None:
                    state.residual.h[recipe.padding_idx] = 0
        streams = freeze_mini_training_state(layout, state)
        del state, source
        yield streams
