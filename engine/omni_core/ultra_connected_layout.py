"""Torch-free exact NEW native connected constructors, never a fresh decoder.

Preserved parents (including grown/parallel/nested state) are accounted from
their authenticated actual inventories separately. This only describes the
new bridge/global owners built by ultra_connected_native._new_bridge_source.
"""
from __future__ import annotations

from .native_action_kinds import ACTION_KINDS
from .ultra_native_regional_layout import regional_head_layout
from .ultra_torch_layout import ROW_TILE, COLUMN_TILE, BATCH_TILE


_MAX = (1 << 53) - 1


def connected_bridge_layout(parents, shape):
    if (type(parents) not in (tuple, list) or not parents or type(shape) is not dict or
            set(shape) != {"ideaDimensions", "vsaDimensions", "routerNeurons", "modalityChannels", "liquidMode"}):
        raise ValueError("native connected layout needs closed actual parent/global geometry")
    for parent in parents:
        if type(parent) is not dict or set(parent) != {"dModel", "vsaDimensions"}:
            raise ValueError("native connected parent layout is not its closed native geometry")
    numbers = [value for parent in parents for value in parent.values()]
    numbers.extend(value for key, value in shape.items() if key != "liquidMode")
    if any(type(value) is not int or not 1 <= value <= _MAX for value in numbers) or shape["liquidMode"] not in {"cfc", "ltc"}:
        raise ValueError("native connected dimensions must be positive safe integers")
    d, vsa, neurons, channels = (shape[key] for key in ("ideaDimensions", "vsaDimensions", "routerNeurons", "modalityChannels"))
    if d != sum(parent["dModel"] for parent in parents) or vsa != sum(parent["vsaDimensions"] for parent in parents):
        raise ValueError("new native connected geometry cannot replace or omit parent widths")
    result = []
    def linear(name, inputs, outputs, bias=True, initial=None):
        if max(inputs, outputs, inputs * outputs + (outputs if bias else 0)) > _MAX:
            raise ValueError("native connected projection exceeds exact safe inventory arithmetic")
        result.append({"name": name, "constructor": "PackedAdaptiveBitLinear", "inputFeatures": inputs,
            "outputFeatures": outputs, "biasColumns": outputs if bias else 0, "repeat": 1, "initialLevel": initial})
    for exchange in ("workspace_exchange", "cortical_exchange", "argument_exchange"):
        for target, destination in enumerate(parents):
            for source, origin in enumerate(parents):
                if source != target:
                    linear(f"{exchange}.bridges.r{source}_to_r{target}", origin["dModel"], destination["dModel"], False, 0)
    for index, parent in enumerate(parents):
        linear("recall_projections." + str(index), parent["dModel"], parent["vsaDimensions"], False, 0)
    linear("selector", d, len(parents), initial=0)
    linear("memory_bridge", vsa, d)
    linear("idea_adapter.0", d, 2 * d); linear("idea_adapter.2", 2 * d, d)
    linear("router.input_projection", d, neurons); linear("router.output_projection", neurons, d)
    if shape["liquidMode"] == "cfc":
        for name in ("candidate", "gate", "time_constant"): linear("liquid.cell." + name, 2 * d, d)
    else:
        for name in ("conductance", "reversal"): linear("liquid.cell." + name, 2 * d, d)
        linear("liquid.cell.input_drive", d, d)
        linear("liquid.cell.leak_logit", 1, d, False, -1)
        linear("liquid.cell.capacitance_logit", 1, d, False, 0)
    linear("liquid.controls", d, 4)
    for row in regional_head_layout(d, channels, len(ACTION_KINDS)):
        result.append({**row, "name": "ultra_regional.heads." + row["name"]})
    return tuple(result)


def connected_bridge_inventory(parents, shape):
    result = dict(projectionOwners=0, logicalParameters=0, packedSignBytes=0, packedStrengthBytes=0,
        packedResistanceBytes=0, creditRemainderBytes=0, rowStabilityBytes=0,
        maximumPackedOwnerBytes=0, minimumPackedTileBytes=0, minimumPackedTileScratchBytes=0)
    for spec in connected_bridge_layout(parents, shape):
        rows, columns, bias = spec["outputFeatures"], spec["inputFeatures"], spec["biasColumns"]
        total = 0
        for key, bits in (("packedSignBytes", 2), ("packedStrengthBytes", 5), ("packedResistanceBytes", 4)):
            size = rows * ((columns * bits + 7) // 8) + (bias * bits + 7) // 8
            result[key] += size; total += size
        tr, tc = min(ROW_TILE, rows), min(COLUMN_TILE, columns)
        tile = tr * sum((tc * bits + 7) // 8 for bits in (2, 5, 4))
        if bias: tile = max(tile, sum((min(bias, COLUMN_TILE) * bits + 7) // 8 for bits in (2, 5, 4)))
        scratch = 32768 + tr * tc * 16 + BATCH_TILE * (tr + tc) * 128 + 8192 + tr * tc * 96
        result["projectionOwners"] += 1
        result["logicalParameters"] += rows * columns + bias
        result["creditRemainderBytes"] += 2 * (rows * columns + bias)
        result["rowStabilityBytes"] += rows + int(bool(bias))
        result["maximumPackedOwnerBytes"] = max(result["maximumPackedOwnerBytes"], total)
        result["minimumPackedTileBytes"] = max(result["minimumPackedTileBytes"], tile)
        result["minimumPackedTileScratchBytes"] = max(result["minimumPackedTileScratchBytes"], scratch)
    result.update(newCorticalControlOwners=0, newRecurrentContacts=0, newMemoryRows=0,
        newRouterActivityBytes=16 * shape["routerNeurons"] + 32,
        packedConnectionBytes=sum(result[key] for key in ("packedSignBytes", "packedStrengthBytes", "packedResistanceBytes")))
    if any(type(value) is not int or not 0 <= value <= _MAX for value in result.values()):
        raise ValueError("native connected inventory exceeds exact safe integer arithmetic")
    return result


__all__ = ["connected_bridge_layout", "connected_bridge_inventory"]
