"""Pure versioned byte arithmetic for Basic's plain ternary DATA format.

No Torch, neural constructor, device discovery, permission or live-owner grant.
One full group of128 trits has3**128 values and needs203 bits. Group ranks are
concatenated without inter-group byte alignment; only the final byte is padded.
Shared positive binary16 scales are a separate little-endian byte stream.

log2(3) ~=1.5849625 is information content, NOT total storage. Eight full
groups use203 sign bytes +16 scale bytes =219 bytes/1024 logical weights.
Container headers, structural metadata and all runtime/scratch costs are extra.
"""
from __future__ import annotations

from dataclasses import dataclass, field


BASIC_TERNARY_FORMAT = "omni-basic-radix3-g128-f16"
BASIC_TERNARY_VERSION = 1
GROUP_TRITS = 128
FULL_GROUP_BITS = 203
SCALE_BYTES = 2
MAX_SAFE_INTEGER = (1 << 53) - 1
MAX_GROUP_WINDOW_BYTES = 27

# Bounded constants: never form3**logical_matrix_size for a large shape.
_POWERS_3 = tuple(3 ** count for count in range(GROUP_TRITS + 1))
_GROUP_BITS = tuple((value - 1).bit_length() for value in _POWERS_3)


class BasicTernaryError(ValueError):
    """Invalid plain-ternary geometry or noncanonical packed data."""


def _integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_SAFE_INTEGER:
        raise BasicTernaryError(label + " must be an exact safe integer")
    return value


def _safe(value, label):
    if not 0 <= value <= MAX_SAFE_INTEGER:
        raise BasicTernaryError(label + " exceeds exact safe arithmetic")
    return value


def _ceil_bytes(bits):
    return bits // 8 + bool(bits % 8)


@dataclass(frozen=True)
class BasicTernarySpec:
    """A flat logical C-order stream, not a model/shape/permission capability.

    count0 is explicitly empty DATA: both streams have zero bytes and no group
    can be addressed. A scalar is count1. Dense owner shapes are separately
    positive; this does not declare any executable sparse-graph format.
    """
    count: int
    groups: int = field(init=False)
    code_bits: int = field(init=False)
    code_bytes: int = field(init=False)
    scale_bytes: int = field(init=False)
    payload_bytes: int = field(init=False)

    def __post_init__(self):
        count = _integer(self.count, "trit count")
        complete, tail = divmod(count, GROUP_TRITS)
        groups = complete + bool(tail)
        bits = _safe(complete * FULL_GROUP_BITS + _GROUP_BITS[tail], "code bit count")
        codes = _ceil_bytes(bits)
        scales = _safe(groups * SCALE_BYTES, "scale byte count")
        for name, value in (("groups", groups), ("code_bits", bits), ("code_bytes", codes),
                ("scale_bytes", scales), ("payload_bytes", _safe(codes + scales, "learned payload"))):
            object.__setattr__(self, name, int(value))

    def record(self):
        return {"format": BASIC_TERNARY_FORMAT, "version": BASIC_TERNARY_VERSION, "count": self.count}

    @classmethod
    def from_record(cls, value):
        if (type(value) is not dict or set(value) != {"format", "version", "count"}
                or type(value["format"]) is not str or value["format"] != BASIC_TERNARY_FORMAT
                or type(value["version"]) is not int or value["version"] != BASIC_TERNARY_VERSION):
            raise BasicTernaryError("plain ternary record has another closed format/version")
        return cls(value["count"])


@dataclass(frozen=True)
class BasicOwnerLayout:
    """Exact weight/bias payload only; no activation/metadata/RAM-fit claim."""
    rows: int
    columns: int
    bias: bool = False
    weights: BasicTernarySpec = field(init=False)
    bias_stream: BasicTernarySpec | None = field(init=False)
    logical_parameters: int = field(init=False)
    payload_bytes: int = field(init=False)

    def __post_init__(self):
        rows, columns = _integer(self.rows, "rows", 1), _integer(self.columns, "columns", 1)
        if type(self.bias) is not bool:
            raise BasicTernaryError("bias presence must be an exact boolean")
        count = _safe(rows * columns, "shape product")
        weights, bias = BasicTernarySpec(count), BasicTernarySpec(rows) if self.bias else None
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "bias_stream", bias)
        object.__setattr__(self, "logical_parameters", _safe(count + (rows if bias is not None else 0), "logical parameter count"))
        object.__setattr__(self, "payload_bytes", _safe(weights.payload_bytes + (bias.payload_bytes if bias is not None else 0), "owner payload"))


def basic_owner_layout(rows, columns, *, bias=False):
    return BasicOwnerLayout(rows, columns, bias)


@dataclass(frozen=True)
class GroupBitSpan:
    group: int
    logical_start: int
    trits: int
    bit_start: int
    rank_bits: int
    byte_start: int
    byte_count: int
    bit_shift: int


def group_bit_span(spec, group):
    if type(spec) is not BasicTernarySpec:
        raise BasicTernaryError("group addressing needs its exact plain ternary spec")
    group = _integer(group, "group index")
    if group >= spec.groups:
        raise BasicTernaryError("group index exceeds the logical stream")
    start = group * GROUP_TRITS
    count = min(GROUP_TRITS, spec.count - start)
    bit_start = group * FULL_GROUP_BITS
    shift, bits = bit_start % 8, _GROUP_BITS[count]
    return GroupBitSpan(group, start, count, bit_start, bits, bit_start // 8, _ceil_bytes(shift + bits), shift)


__all__ = ["BASIC_TERNARY_FORMAT", "BASIC_TERNARY_VERSION", "GROUP_TRITS", "FULL_GROUP_BITS",
    "SCALE_BYTES", "MAX_SAFE_INTEGER", "MAX_GROUP_WINDOW_BYTES", "BasicTernaryError",
    "BasicTernarySpec", "BasicOwnerLayout", "GroupBitSpan", "basic_owner_layout", "group_bit_span"]


# Original stdlib DATA helper identities only; no runtime or neural authority.
if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
    _register_direct_native_helpers(globals())
