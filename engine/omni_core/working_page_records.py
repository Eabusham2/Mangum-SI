"""Bounded Store page records shared by accepted state and exact prefix reuse.

Loading these definitions must not load a neural runtime. The wire schema,
physical/live pager ownership, and signed Store leaf validation are unchanged.
"""
from __future__ import annotations

import math


_MAX = (1 << 53) - 1


class WorkingPageRecordError(ValueError):
    pass


def dtype_name(value, *, error=WorkingPageRecordError):
    from .ultra_host_activity_state import _DTYPES
    for name, kind in _DTYPES.items():
        if value == kind: return name
    raise error("accepted working tensor needs its exact supported numeric type")


def _page_record(sequence, index, chunk_bytes, device_read, error):
    import torch
    from .ultra_host_activity_state import _tensor_chunks
    from .ultra_state_store import ByteSource

    start = 0 if index == 0 else sequence.ends[index - 1]
    shape = (sequence.ends[index] - start, *(size for axis, size in enumerate(sequence.shape) if axis != sequence.axis))
    size = math.prod(shape) * torch.empty((), dtype=sequence.dtype).element_size()
    identifier, pager = sequence.pages[index], sequence.pager
    with pager._state_lock:
        page = pager._pages[identifier]
        if page.tensor is not None and page.tensor.device.type != "cpu":
            if device_read is None: raise error("GPU accepted page needs its exact held addressed source family")
            record = device_read.tensor_record(page.tensor)
            if record["shape"] != shape or record["dtype"] != dtype_name(sequence.dtype, error=error):
                raise error("GPU readout source page geometry differs")
            return record

    def chunks():
        value = pager.read_page(identifier)
        if tuple(value.shape) != shape or value.dtype != sequence.dtype:
            raise error("accepted working readout page changed shape/type before streaming")
        yield from _tensor_chunks(value, chunk_bytes)

    return {"dtype": dtype_name(sequence.dtype, error=error), "shape": shape, "endianness": "little",
            "data": ByteSource(size, chunks)}


def sequence_page_records(sequence, chunk_bytes, device_read=None, *, error=WorkingPageRecordError):
    from .ultra_state_store import ByteSource

    if not getattr(sequence, "_has_split_layout", False):
        return tuple(sequence.ends), tuple(_page_record(sequence, i, chunk_bytes, device_read, error)
                                           for i in range(len(sequence.pages)))
    ends, records, index = [], [], 0
    for start, end, identifier in sequence._logical_page_groups():
        first = _page_record(sequence, index, chunk_bytes, device_read, error)
        index += 1
        if identifier is None:
            second = _page_record(sequence, index, chunk_bytes, device_read, error)
            index += 1
            a, b = first["data"], second["data"]
            if (type(a) is not ByteSource or type(b) is not ByteSource or first["dtype"] != second["dtype"]
                    or first["shape"][1:] != second["shape"][1:]):
                raise error("shared KV snapshot lost its original host-file geometry")

            def chunks(left=a, right=b):
                yield from left.iter_chunks()
                yield from right.iter_chunks()

            first = {"dtype": first["dtype"], "shape": (end-start, *first["shape"][1:]),
                "endianness": "little", "data": ByteSource(a.size + b.size, chunks)}
        records.append(first); ends.append(end)
    return tuple(ends), tuple(records)


def validate_sequence_record(value, *, error=WorkingPageRecordError):
    from .ultra_host_activity_state import _DTYPES, tensor_bytes

    if (set(value) != {"kind", "shape", "dtype", "axis", "ends", "pageTokens", "pages"}
            or type(value["shape"]) is not tuple or not 1 <= len(value["shape"]) <= 8
            or any(type(size) is not int or not 0 <= size <= _MAX for size in value["shape"])
            or value["dtype"] not in _DTYPES or type(value["axis"]) is not int
            or not 0 <= value["axis"] < len(value["shape"])
            or type(value["ends"]) is not tuple or type(value["pages"]) is not tuple
            or len(value["ends"]) != len(value["pages"])
            or value["pageTokens"] is not None and (type(value["pageTokens"]) is not int or value["pageTokens"] < 1)):
        raise error("accepted working paged sequence has another closed schema")
    start, largest = 0, 0
    for end, page in zip(value["ends"], value["pages"]):
        if type(end) is not int or not start < end <= value["shape"][value["axis"]]:
            raise error("accepted working page source boundaries have gaps or reverse order")
        expected = (end - start, *(size for axis, size in enumerate(value["shape"]) if axis != value["axis"]))
        size = tensor_bytes(page)
        if page["shape"] != expected or page["dtype"] != value["dtype"]:
            raise error("accepted working page geometry differs from its retained sequence")
        largest = max(largest, size); start = end
    if start != value["shape"][value["axis"]]:
        raise error("accepted working pages do not cover the exact retained sequence")
    return largest
