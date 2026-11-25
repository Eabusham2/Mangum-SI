"""Closed table-role DATA/layout; no source/admission/whole-brain authority."""
from __future__ import annotations

from typing import NamedTuple

from .basic_ternary_codec import iter_pack_scales
from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER


TABLE_COVERAGE = ("row-embedding-read", "column-codebook-read", "column-codebook-scores",
    "column-codebook-nearest", "activity-only-score-backward", "selected-table-derivative-groups")


class BasicTableDeclaration(NamedTuple):
    module_name: str
    kind: str
    entries: int
    dimensions: int
    shared_scale: float
    padding_index: int | None = None
    initial_level: int | None = None


def validate_table_declaration(value):
    if type(value) is not BasicTableDeclaration:
        raise TypeError("Basic table declaration needs its exact immutable DATA type")
    if (type(value.module_name) is not str or not value.module_name or len(value.module_name) > 512
            or any(not part or not (part.isidentifier() or part.isdecimal()) for part in value.module_name.split("."))
            or type(value.kind) is not str or value.kind not in ("embedding", "column-codebook")
            or type(value.entries) is not int or not 1 <= value.entries <= MAX_SAFE_INTEGER
            or type(value.dimensions) is not int or not 1 <= value.dimensions <= MAX_SAFE_INTEGER
            or value.padding_index is not None and (type(value.padding_index) is not int
                or not 0 <= value.padding_index < value.entries)
            or value.kind == "column-codebook" and value.padding_index is not None
            or value.initial_level is not None and (type(value.initial_level) is not int or value.initial_level not in (-1, 0, 1))):
        raise ValueError("Basic table declaration has another closed role/padding/shape")
    scale = b"".join(iter_pack_scales((value.shared_scale,), 1, chunk_bytes=2))
    layout = (BasicOwnerLayout(value.entries, value.dimensions) if value.kind == "embedding"
        else BasicOwnerLayout(value.dimensions, value.entries))
    owner_name = value.module_name + (".owner" if value.kind == "embedding" else ".projection")
    return owner_name, layout, scale


def table_view_record(declaration):
    owner, _layout, _scale = validate_table_declaration(declaration)
    return {"kind": declaration.kind, "modulePath": declaration.module_name, "ownerPath": owner,
        "entries": declaration.entries, "dimensions": declaration.dimensions,
        "paddingIndex": declaration.padding_index, "initialLevel": declaration.initial_level}


def parse_table_view(value, *, shared_scale):
    if (type(value) is not dict or set(value) != {"kind", "modulePath", "ownerPath", "entries", "dimensions", "paddingIndex", "initialLevel"}):
        raise ValueError("Basic v3 table view has another exact closed DATA schema")
    declaration = BasicTableDeclaration(value["modulePath"], value["kind"], value["entries"], value["dimensions"],
        shared_scale, value["paddingIndex"], value["initialLevel"])
    owner, _layout, _scale = validate_table_declaration(declaration)
    if value["ownerPath"] != owner: raise ValueError("Basic v3 table view changed its canonical owner namespace")
    return declaration


__all__ = ["BasicTableDeclaration", "TABLE_COVERAGE", "validate_table_declaration", "table_view_record", "parse_table_view"]


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
