"""Mini LittleBit layout and packed CPU reference, independent of the brain runtime.

For each path the payload contains little-endian binary16 h, g, l, then
packed row-major U and V. A low-order bit represents the earlier sign, 1
means +1, and each sign stream pads independently with zero high bits.
Shape, ranks and any row/column scale grouping are supplied out of band.
The budget counts only this payload
(including scale bytes and padding), not container metadata or other state.
"""

from dataclasses import dataclass
import math
import struct
from typing import Iterable


_HALF = struct.Struct("<e")


def _capacity(rows: int, cols: int) -> int:
    if type(rows) is not int or type(cols) is not int or min(rows, cols) < 1:
        raise ValueError("Mini matrix dimensions must be positive integers")
    return min(rows, cols)


def _sign_bytes(count: int) -> int:
    return (count + 7) // 8


def _scale_count(count: int, scale_group: int) -> int:
    return (count + scale_group - 1) // scale_group


def _path_bytes(rows: int, cols: int, rank: int, scale_group: int = 1) -> int:
    return (2 * (_scale_count(rows, scale_group) + _scale_count(cols, scale_group) + rank)
            + _sign_bytes(rows * rank) + _sign_bytes(rank * cols))


@dataclass(frozen=True, slots=True)
class MiniLayout:
    rows: int
    cols: int
    ranks: tuple[int, ...]
    scale_group: int = 1

    def __post_init__(self):
        capacity = _capacity(self.rows, self.cols)
        if (type(self.ranks) is not tuple or len(self.ranks) not in (1, 2)
                or any(type(rank) is not int or rank < 1 for rank in self.ranks)
                or self.ranks[0] != self.ranks[-1] or sum(self.ranks) > capacity):
            raise ValueError("Mini requires one rank or two equal ranks within matrix capacity")
        if (type(self.scale_group) is not int or self.scale_group not in (1, 4)
                or self.scale_group == 4 and len(self.ranks) != 1):
            raise ValueError("Mini grouped scales require a single path and groups of four")

    @property
    def scale_rows(self) -> int:
        return _scale_count(self.rows, self.scale_group)

    @property
    def scale_cols(self) -> int:
        return _scale_count(self.cols, self.scale_group)

    @property
    def budget_bytes(self) -> int:
        """Legacy matrix-local reference; selected profiles budget the graph."""
        return 3 * self.rows * self.cols // 80

    @property
    def payload_bytes(self) -> int:
        return len(self.ranks) * _path_bytes(self.rows, self.cols, self.ranks[0], self.scale_group)

    @property
    def minimum_payload_bytes(self) -> int:
        return _path_bytes(self.rows, self.cols, min(8, self.rows, self.cols), self.scale_group)

    @property
    def minimum_overhead_bytes(self) -> int:
        return max(0, self.minimum_payload_bytes - self.budget_bytes)

    @property
    def fits_budget(self) -> bool:
        return self.payload_bytes <= self.budget_bytes


_LAYOUT_FIELDS = {"rows", "columns", "ranks"}


def mini_layout_record(layout: MiniLayout) -> dict:
    record = {"rows": layout.rows, "columns": layout.cols, "ranks": list(layout.ranks)}
    if layout.scale_group != 1:
        record["scaleGroup"] = layout.scale_group
    return record


def parse_mini_layout_record(value: dict) -> MiniLayout:
    if (type(value) is not dict or set(value) not in (_LAYOUT_FIELDS, _LAYOUT_FIELDS | {"scaleGroup"})
            or type(value["ranks"]) is not list or ("scaleGroup" in value
            and (type(value["scaleGroup"]) is not int or value["scaleGroup"] != 4))):
        raise ValueError("Mini requires an exact serialized factor layout")
    return MiniLayout(value["rows"], value["columns"], tuple(value["ranks"]), value.get("scaleGroup", 1))


def choose_layout(rows: int, cols: int) -> MiniLayout:
    """Prefer the largest two equal ranks that fit, then the largest single rank.

    When neither fits, return one minimum-rank path with fits_budget=False;
    the caller decides whether to admit the explicitly reported overhead.
    """
    capacity = _capacity(rows, cols)
    minimum = min(8, capacity)
    budget = 3 * rows * cols // 80
    for paths in (2, 1):
        low, high = minimum, capacity // paths
        while low <= high:
            mid = (low + high) // 2
            if paths * _path_bytes(rows, cols, mid) <= budget:
                low = mid + 1
            else:
                high = mid - 1
        if high >= minimum:
            return MiniLayout(rows, cols, (high,) * paths)
    return MiniLayout(rows, cols, (minimum,))


@dataclass(frozen=True, slots=True)
class MiniPath:
    h: Iterable[float]
    g: Iterable[float]
    l: Iterable[float]
    u: Iterable[int]
    v: Iterable[int]


def _exact(values, count, label):
    seen = 0
    for value in values:
        if seen == count:
            raise ValueError(f"too many {label} values; expected {count}")
        seen += 1
        yield value
    if seen != count:
        raise ValueError(f"too few {label} values; expected {count}")


def _segments(layout):
    start = 0
    for rank in layout.ranks:
        sign_u = start + 2 * (layout.scale_rows + layout.scale_cols + rank)
        sign_v = sign_u + _sign_bytes(layout.rows * rank)
        end = sign_v + _sign_bytes(rank * layout.cols)
        yield rank, start, sign_u, sign_v, end
        start = end


def _pack_scales(target, offset, values, count):
    for index, value in enumerate(_exact(values, count, "scale")):
        try:
            if not math.isfinite(value):
                raise ValueError("Mini scales must be finite")
            _HALF.pack_into(target, offset + 2 * index, value)
        except (OverflowError, TypeError, struct.error) as error:
            raise ValueError("Mini scales must fit finite binary16") from error


def _pack_signs(target, offset, values, count):
    for index, value in enumerate(_exact(values, count, "sign")):
        if type(value) is not int or value not in (-1, 1):
            raise ValueError("Mini signs must be exact integers -1 or +1")
        if value == 1:
            target[offset + index // 8] |= 1 << (index % 8)


def pack_payload(layout: MiniLayout, paths: Iterable[MiniPath]) -> bytes:
    """Encode one finite binary16 scale per declared group and per rank."""
    out = bytearray(layout.payload_bytes)
    rows, cols = layout.rows, layout.cols
    for path, (rank, start, sign_u, sign_v, _) in zip(
        _exact(paths, len(layout.ranks), "path"), _segments(layout), strict=True,
    ):
        _pack_scales(out, start, path.h, layout.scale_rows)
        _pack_scales(out, start + 2 * layout.scale_rows, path.g, layout.scale_cols)
        _pack_scales(out, start + 2 * (layout.scale_rows + layout.scale_cols), path.l, rank)
        _pack_signs(out, sign_u, path.u, rows * rank)
        _pack_signs(out, sign_v, path.v, rank * cols)
    return bytes(out)


def _validated_view(layout, payload):
    try:
        view = memoryview(payload)
    except TypeError as error:
        raise ValueError("Mini payload must expose a contiguous byte buffer") from error
    if (view.ndim != 1 or not view.c_contiguous or view.format not in ("B", "b", "c")
            or len(view) != layout.payload_bytes):
        raise ValueError("Mini payload must expose exactly the required contiguous bytes")
    view = view if view.format == "B" else view.cast("B")
    for rank, start, sign_u, sign_v, end in _segments(layout):
        for high in range(start + 1, sign_u, 2):
            if view[high] & 0x7C == 0x7C:
                raise ValueError("Mini scale bytes must contain finite binary16")
        for count, stop in ((layout.rows * rank, sign_v), (rank * layout.cols, end)):
            if count % 8 and view[stop - 1] >> (count % 8):
                raise ValueError("Mini sign stream padding must be zero")
    return view


def validate_payload(layout: MiniLayout, payload: bytes) -> None:
    """Reject wrong length, non-finite scales and nonzero padding in place."""
    _validated_view(layout, payload)


def _sign(view, offset, index):
    return 1 if view[offset + index // 8] & (1 << (index % 8)) else -1


def _scales(view, layout, rank, start, *, expand=True):
    rows, cols = layout.scale_rows, layout.scale_cols
    h, g, latent = (
        struct.unpack_from(f"<{rows}e", view, start),
        struct.unpack_from(f"<{cols}e", view, start + 2 * rows),
        struct.unpack_from(f"<{rank}e", view, start + 2 * (rows + cols)),
    )
    group = layout.scale_group
    if not expand or group == 1:
        return h, g, latent
    return (tuple(h[i // group] for i in range(layout.rows)),
            tuple(g[i // group] for i in range(layout.cols)), latent)


def expand_payload(layout: MiniLayout, payload: bytes) -> bytes:
    """Expand only the FP16 scales to the legacy kernel ABI, preserving raw bits."""
    if layout.scale_group == 1:
        return payload if type(payload) is bytes else bytes(payload)
    view = _validated_view(layout, payload)
    out = bytearray()
    for rank, start, u, _, end in _segments(layout):
        cursor = start
        for extent in (layout.rows, layout.cols):
            for first in range(0, extent, layout.scale_group):
                out.extend(bytes(view[cursor:cursor + 2]) * min(layout.scale_group, extent - first))
                cursor += 2
        out.extend(view[u - 2 * rank:end])
    return bytes(out)


def unpack_payload(layout: MiniLayout, payload: bytes) -> tuple[MiniPath, ...]:
    """Decode small fixtures or inspect factors; forward uses packed signs directly."""
    view = _validated_view(layout, payload)
    rows, cols = layout.rows, layout.cols
    return tuple(
        MiniPath(*_scales(view, layout, rank, start, expand=False),
                 tuple(_sign(view, u, i) for i in range(rows * rank)),
                 tuple(_sign(view, v, i) for i in range(rank * cols)))
        for rank, start, u, v, _ in _segments(layout)
    )


def reference_forward(layout: MiniLayout, payload: bytes, inputs: Iterable[float]) -> tuple[float, ...]:
    """Compute Σ h ⊙ [U (l ⊙ [V (g ⊙ x)])] without materializing a weight matrix.

    Scales decode from binary16 to binary64. Products and accumulations are
    separate binary64 operations, with sums in column, rank and path order.
    """
    view = _validated_view(layout, payload)
    rows, cols = layout.rows, layout.cols
    try:
        x = tuple(float(value) for value in _exact(inputs, cols, "input"))
    except (OverflowError, TypeError) as error:
        raise ValueError("Mini input values must fit finite binary64") from error
    if not all(map(math.isfinite, x)):
        raise ValueError("Mini input values must be finite")
    out = [0.0] * rows
    for rank, start, u, v, _ in _segments(layout):
        h, g, l = _scales(view, layout, rank, start)
        scaled = tuple(scale * value for scale, value in zip(g, x))
        inner = [0.0] * rank
        for k in range(rank):
            acc = 0.0
            for j in range(cols):
                acc += _sign(view, v, k * cols + j) * scaled[j]
            inner[k] = l[k] * acc
        for i in range(rows):
            acc = 0.0
            for k in range(rank):
                acc += _sign(view, u, i * rank + k) * inner[k]
            out[i] += h[i] * acc
    return tuple(out)
