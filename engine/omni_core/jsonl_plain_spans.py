"""Bounded, optional plain runs for already-spooled JSONL records."""
from __future__ import annotations

import re
import sys

from . import jsonl_span_runtime as _runtime
from . import text_spool as _text


_profile, _trace = _runtime.profile, _runtime.trace
_monitor, _events, _local = _runtime.monitor, _runtime.events, _runtime.local
_legacy, _slots = _runtime.legacy, _runtime.slots
_any, _map, _starmap = _runtime.any_event, _runtime.map_event, _runtime.map_local
_Cursor = _text.BoundedCharacters
_get = _Cursor.get
_get_code = _get.__code__
_get_address = id(_get_code)
_cursor_dict = _Cursor.__dict__["__dict__"]
_else_cursor_fields = frozenset(("offset", "block", "back", "byte_position", "__getattribute__", "__getattr__", "__setattr__"))
_span = re.compile(r'[^"\\\x00-\x1f\ud800-\udfff]+').match
_span_min = 128
_density_divisor = 128
_len, _min, _ord = len, min, ord
_parse, _capture = _text.parse_spooled_json, _text.capture_json_value
_parse_code, _capture_code = _parse.__code__, _capture.__code__
_parse_address, _capture_address = id(_parse_code), id(_capture_code)


def count_separators(seen, block):
    """An optional route hint from an existing admitted write; no new I/O."""
    if (seen is None or type(seen) is not int or type(block) is not bytes or not _runtime.configured()
            or sys.getprofile is not _runtime.PROFILE or sys.gettrace is not _runtime.TRACE
            or _profile() is not None or _trace() is not None
            or (not _legacy and (getattr(sys, "monitoring", None) is not _monitor or _monitor.get_events is not _events
                or _monitor.get_local_events is not _local or _any(_map(_events, _slots))
                or _any(_starmap(_local, _observer_pairs))))):
        return None
    return seen + block.count(b'"') + block.count(b"\\")


def use_plain_row(count, byte_size, capture, parse):
    """The hint is only a cost decision; no source validity is inferred."""
    return (type(count) is int and 0 <= count and type(byte_size) is int and byte_size > 0
            and count * _density_divisor < byte_size and capture is _capture and parse is _parse
            and sys.getprofile is _runtime.PROFILE and sys.gettrace is _runtime.TRACE
            and _profile() is None and _trace() is None
            and (_legacy or (getattr(sys, "monitoring", None) is _monitor and _monitor.get_events is _events
                 and _monitor.get_local_events is _local and not _any(_map(_events, _slots))
                 and not _any(_starmap(_local, _observer_pairs))))
            and _runtime.matches(capture, _capture_address) and _runtime.matches(parse, _parse_address))


def _append_resident(chars, pending, room):
    # Both callers freshly check observers before entering this helper.
    # Substituted or delegated getters never issue skip authority.
    if (type(chars) is not _Cursor or _text.BoundedCharacters is not _Cursor or len is not _len or ord is not _ord
            or _text.__dict__.get("len", _len) is not _len or _text.__dict__.get("ord", _ord) is not _ord
            or _text.TEXT_BLOCK_CHARS != 16 * 1024):
        return 0
    table = _Cursor.__dict__
    if (table.get("get") is not _get or table.get("__dict__") is not _cursor_dict
            or not _else_cursor_fields.isdisjoint(table) or not _runtime.matches(_get, _get_address)):
        return 0
    state = _cursor_dict.__get__(chars, _Cursor)
    if type(state) is not dict or "get" in state:
        return 0
    block, start, position, back = state.get("block"), state.get("offset"), state.get("byte_position"), state.get("back")
    if (type(block) is not str or type(start) is not int or type(position) is not int or type(back) is not str
            or back or not 0 <= start <= _len(block) - _span_min):
        return 0
    try:
        found = _span(block, start, _min(start + room, _len(block)))
        if found is None:
            return 0
        end = found.end()
        length = end - start
        if length < _span_min:
            return 0
        piece = block[start:end]
        # Match BoundedCharacters.get on decoded text, including a real
        # TextIOWrapper's BOM removal and replacement of invalid UTF-8.
        next_position = position + (length if piece.isascii() else _len(piece.encode("utf-8", errors="replace")))
        pending.append(piece)
    except MemoryError:
        return 0  # No original cursor state has been consumed.
    state["offset"], state["byte_position"] = end, next_position
    return length


_append_code = _append_resident.__code__
_observer_pairs = _runtime.observer_pairs(_get, _parse, _capture, _append_resident, count_separators,
    use_plain_row, _runtime.matches, _runtime._CodeWitness.matches, _runtime._CodeWitness.ready)
resident_span = (_append_resident, _observer_pairs, id(_append_code))
