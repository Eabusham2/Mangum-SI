"""Compact integer gain companions for native memory connections.

Graph eligibility, plasticity, uses and stability already have authoritative
owners. This module adds magnitude only; it is not a second floating weight.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch


def _levels(strength_levels):
    if type(strength_levels) is not int or strength_levels not in (16, 26):
        raise ValueError("memory strength profile must explicitly be native16 or Ultra26")
    return strength_levels


def synapse_strength(record: Mapping, *, strength_levels=16) -> int:
    maximum = _levels(strength_levels)
    count = record.get("parallel_count", 0)
    if type(count) is not int or count < 0:
        raise ValueError("memory parallel connection count is invalid")
    value = record.get("connection_strength", 1)
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError("memory connection strength must be an integer from 1 to %d" % maximum)
    return value


def synapse_contribution(record: Mapping, *, strength_levels=16) -> int:
    sign = record.get("effective_weight", 0)
    if isinstance(sign, bool) or not isinstance(sign, (int, float)) or sign not in (-1, 0, 1):
        raise ValueError("memory connection sign must be exact ternary")
    return int(sign) * synapse_strength(record, strength_levels=strength_levels)


def synapse_inspection_fields(record: Mapping, *, strength_levels=16) -> dict:
    """Inspector facts derived from the actual contact, not synthetic links."""
    strength = synapse_strength(record, strength_levels=strength_levels)
    base = "%s>%s:%s" % (record.get("source_id", ""), record.get("target_id", ""), record.get("kind", "associates"))
    identifier = str(record.get("id", ""))
    prefix = base + "#contact="
    suffix = identifier[len(prefix):] if identifier.startswith(prefix) else ""
    ordinal = int(suffix) if suffix.isdecimal() and str(int(suffix)) == suffix and int(suffix) > 0 else 0
    return {"connectionStrength": strength, "effectiveContribution": synapse_contribution(record, strength_levels=strength_levels),
            "isRepeatedContact": ordinal > 0, "parallelRootId": base if ordinal else identifier,
            "parallelOrdinal": ordinal, "additionalContactCount": record.get("parallel_count", 0)}


def validate_contribution(value, *, strength_levels=16) -> int:
    maximum = _levels(strength_levels)
    if type(value) is not int or not -maximum <= value <= maximum:
        raise ValueError("memory connection contribution must be a signed integer of magnitude at most %d" % maximum)
    return value


def pack_strengths(values, *, strength_levels=16) -> bytes:
    if _levels(strength_levels) == 26:
        packed, bit = bytearray(), 0
        for value in values:
            if type(value) is not int or not 1 <= value <= 26:
                raise ValueError("Ultra memory strength must be an integer from 1 to 26")
            code, offset, shift = value - 1, bit // 8, bit % 8
            while len(packed) < (bit + 5 + 7) // 8: packed.append(0)
            packed[offset] |= (code << shift) & 255
            if shift > 3: packed[offset + 1] |= code >> (8 - shift)
            bit += 5
        return bytes(packed)
    packed = bytearray()
    for index, value in enumerate(values):
        if type(value) is not int or not 1 <= value <= 16:
            raise ValueError("memory connection strength must be an integer from 1 to 16")
        if index % 2 == 0:
            packed.append(value - 1)
        else:
            packed[-1] |= (value - 1) << 4
    return bytes(packed)


def strength_at(packed: bytes, index: int, *, strength_levels=16) -> int:
    if _levels(strength_levels) == 26:
        offset, shift = index * 5 // 8, index * 5 % 8
        code = packed[offset] >> shift
        if shift > 3: code |= packed[offset + 1] << (8 - shift)
        code &= 31
        if code > 25: raise ValueError("Ultra memory strength contains a reserved code")
        return code + 1
    return ((packed[index // 2] >> (4 * (index % 2))) & 15) + 1


def validate_strengths(packed: bytes, count: int, *, strength_levels=16) -> bytes:
    if _levels(strength_levels) == 26:
        if type(count) is not int or count < 0 or type(packed) is not bytes or len(packed) != (count * 5 + 7) // 8:
            raise ValueError("Ultra memory strength companion length is invalid")
        if count * 5 % 8 and packed[-1] >> (count * 5 % 8):
            raise ValueError("Ultra memory strength companion padding is invalid")
        for index in range(count): strength_at(packed, index, strength_levels=26)
        return packed
    if not isinstance(packed, bytes) or len(packed) != (count + 1) // 2:
        raise ValueError("memory strength companion length is invalid")
    if count % 2 and packed[-1] >> 4:
        raise ValueError("memory strength companion padding is invalid")
    return packed


def unpack_strengths(value: torch.Tensor | None, count: int, *, strength_levels=16) -> torch.Tensor:
    if _levels(strength_levels) == 26:
        if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or tuple(value.shape) != ((count * 5 + 7) // 8,):
            raise ValueError("Ultra memory strength tensor is invalid")
        raw = validate_strengths(bytes(value.tolist()), count, strength_levels=26)
        return torch.tensor([strength_at(raw, index, strength_levels=26) for index in range(count)], dtype=torch.uint8)
    if value is None:
        return torch.ones(count, dtype=torch.uint8)
    if value.dtype != torch.uint8 or tuple(value.shape) != ((count + 1) // 2,):
        raise ValueError("packed memory strength tensor is invalid")
    raw = validate_strengths(bytes(value.tolist()), count)
    return torch.tensor([strength_at(raw, index) for index in range(count)], dtype=torch.uint8)


class WeightedForwardSigns(bytes):
    """A bounded derived sign page with its compact gain companion."""

    def __new__(cls, signs: bytes, strengths: bytes, count: int, positions=None, *, strength_levels=16):
        result = super().__new__(cls, signs)
        result.strengths = validate_strengths(strengths, count, strength_levels=strength_levels)
        result.positions = positions
        if strength_levels != 16: result.strength_levels = strength_levels
        return result


def forward_contribution(signs: bytes, index: int) -> int:
    code = (signs[index // 4] >> (2 * (index % 4))) & 3
    if code == 3:
        raise ValueError("memory forward sign contains a reserved code")
    strengths = getattr(signs, "strengths", None)
    positions = getattr(signs, "positions", None)
    return (code - 1) * (1 if strengths is None else strength_at(strengths, index if positions is None else positions[index],
        strength_levels=getattr(signs, "strength_levels", 16)))
