"""Bounded read-only pages of the original LittleBit factors, not dense contacts."""
from hashlib import sha256
from itertools import chain
import math
import struct

from .chat_finalization import _ReadOnlyOriginals
from .mini_littlebit import _segments, _sign
from .mini_paged_owner import MiniPagedProjection, _BIAS, _WEIGHTS, _bytes_view


_FAMILY = "mini-littlebit"
_SCOPE = "native-littlebit-factors"


def _targets(brain):
    mount = getattr(brain, "_mini_connected_mount", None)
    if mount is None:
        host = brain._mini_native_host
        if host.forest.decoder is not brain.decoder or host.memory is not brain.memory:
            raise ValueError("Mini inspection needs the original mounted native owner")
        roots = (("mini", host.owners()),)
    else:
        from .mini_connected_decoder import require_mini_connected_hosts
        from .mini_connected_links import _BANKS, _require_link_bank_graph

        mount.require_owner()
        checkpoint = mount.checkpoint
        if mount.retiring or checkpoint is None or checkpoint.decoder is not brain.decoder:
            raise ValueError("Connected Mini inspection needs its original mounted graph")
        cortex = brain._mini_connected_cortex
        cortex._require()
        hosts = require_mini_connected_hosts(checkpoint.decoder, checkpoint.links, cortex._descriptor)
        binding = _BANKS[checkpoint.links]
        with binding.pager._lock:
            links = _require_link_bank_graph(checkpoint.links, binding)
        roots = chain((("mini.links", links),),
                      ((f"mini.region.{index}", host.owners()) for index, host in enumerate(hosts)))
    for prefix, owners in roots:
        for owner in sorted(owners, key=lambda value: value._name):
            if type(owner) is MiniPagedProjection:
                yield f"{prefix}.{owner._name}", owner


def _fields(layout):
    rows, columns = layout.rows, layout.cols
    row_scales, column_scales = layout.scale_rows, layout.scale_cols
    for path, (rank, start, u, v, _end) in enumerate(_segments(layout)):
        yield path, "rowScale", (row_scales,), start, False
        yield path, "columnScale", (column_scales,), start + 2 * row_scales, False
        yield path, "latentScale", (rank,), start + 2 * (row_scales + column_scales), False
        yield path, "leftSign", (rows, rank), u, True
        yield path, "rightSign", (rank, columns), v, True


def _total(owner, component):
    if component == "bias":
        if not owner._has_bias:
            raise ValueError("Target has no bias component")
        return owner.layout.rows
    return sum(math.prod(shape) for _path, _name, shape, _start, _signs in _fields(owner.layout))


def _page(owner, component, offset, length, cancelled):
    with owner._scope(owner._pager) as pin:
        publication = owner._publication
        storage = _BIAS if component == "bias" else _WEIGHTS
        tensor = pin.buffers[storage]
        expected = publication.digests[tuple(owner._sizes).index(storage)]
        fields = ([(None, "bias", (owner.layout.rows,), 0, False)]
                  if component == "bias" else _fields(owner.layout))
        with _ReadOnlyOriginals((tensor,)):
            pin.require()
            view = _bytes_view(tensor)
            if sha256(view).hexdigest() != expected:
                raise ValueError("Mini inspection factor source changed")
            values, start = [], 0
            for path, factor, shape, byte_offset, signs in fields:
                stop = start + math.prod(shape)
                first, last = max(start, offset), min(stop, offset + length)
                for index in range(first - start, last - start):
                    cancelled()
                    value = (_sign(view, byte_offset, index) if signs
                             else struct.unpack_from("<e", view, byte_offset + 2 * index)[0])
                    values.append({"factorPath": path, "factor": factor, "factorIndex": index,
                                   "factorShape": list(shape), "value": value})
                start = stop
                if start >= offset + length:
                    break
            pin.require()
            if owner._publication is not publication or sha256(view).hexdigest() != expected or len(values) != length:
                raise ValueError("Mini inspection factor source or extent changed")
            return values


def inspect_mini_weights(brain, *, target, component, offset, count, base_parameter_checksum, cancelled):
    """Return actual sign/FP16 coefficients and never issue an editable receipt."""
    with brain.resource_policy.reserve_ram(65536 + count * 2048, "Mini factor inspection page"):
        cancelled()
        before = brain.parameter_checksum()
        if base_parameter_checksum is not None and before != base_parameter_checksum:
            raise ValueError("Weight inspection is stale; inspect the new parameter generation")
        result = {"format": "omni-weight-inspection", "version": 1, "brainId": brain.brain_id,
                  "baseParameterChecksum": before, "scope": _SCOPE, "offset": offset, "editable": False}
        if target is None:
            rows, total = [], 0
            for name, owner in _targets(brain):
                cancelled()
                if offset <= total < offset + count:
                    components = []
                    for key in (("weight", "bias") if owner._has_bias else ("weight",)):
                        size = _total(owner, key)
                        components.append({"name": key, "shape": [1, size], "length": size})
                    rows.append({"target": name, "family": _FAMILY, "ownerType": type(owner).__name__,
                                 "components": components, "logicalProjectionShape": [owner.layout.rows, owner.layout.cols],
                                 "factorRanks": list(owner.layout.ranks), "editable": False})
                total += 1
            if offset > total:
                raise ValueError("Weight inventory offset is outside its extent")
            result.update(targets=rows, total=total, nextOffset=offset + len(rows) if offset + len(rows) < total else None)
        else:
            selected = None
            for name, owner in _targets(brain):
                cancelled()
                if name == target:
                    selected = owner
                    break
            if selected is None:
                raise ValueError("Weight target is not an advertised native Mini projection")
            total = _total(selected, component)
            if offset > total:
                raise ValueError("Weight offset is outside its exact factor extent")
            length = min(count, total - offset)
            result.update(target=target, family=_FAMILY, component=component, shape=[1, total],
                          values=_page(selected, component, offset, length, cancelled) if length else [], total=total,
                          nextOffset=offset + length if offset + length < total else None)
        cancelled()
        if brain.parameter_checksum() != before:
            raise ValueError("Weight inspection changed generation; retry the page")
        return result
