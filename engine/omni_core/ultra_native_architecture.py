"""Strict Ultra descriptor3 and fresh native byte layout, with no Torch.

Descriptor acceptance is not runtime availability or measured quality. Public
Ultra construction remains independently guarded until integration/verification
finishes. Variable learned contacts, queues, histories and grown topology are
admitted from their actual owners; they cannot be capped by this fresh layout.
"""
from __future__ import annotations

from collections.abc import Mapping

from .native_architecture import native_core_inventory, native_architecture_sha256, validate_native_shape
from .native_action_kinds import ACTION_KINDS
from .ultra_inventory import ultra_projection_inventory, ultra_cortical_inventory
from .ultra_native_regional_layout import regional_head_layout
from .ultra_torch_layout import ROW_TILE, COLUMN_TILE, BATCH_TILE


VERSION = 3
PROFILE = "native-ultra26-overlapping-cortex-v1"
_MAX = (1 << 53) - 1
_FIELDS = {"format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier",
    "shape", "inventory", "sizing", "qualityEvidence", "runtimeProfile", "sha256"}


def ultra_fresh_inventory(shape):
    shape = validate_native_shape(shape)
    base, cortical = ultra_projection_inventory(shape), ultra_cortical_inventory(shape)
    layouts = []
    native_core_inventory(shape, "block-sparse-v1", 2, layouts.append)
    layouts.append(dict(inputFeatures=shape["dModel"], outputFeatures=shape["dModel"], biasColumns=0,
        repeat=cortical["projectionOwners"]))
    heads = regional_head_layout(shape["dModel"], shape["modalityChannels"], len(ACTION_KINDS))
    layouts.extend(heads)
    counts = dict(projectionOwners=0, logicalParameters=0, packedSignBytes=0,
        packedStrengthBytes=0, packedResistanceBytes=0, creditRemainderBytes=0,
        rowStabilityBytes=0, maximumPackedOwnerBytes=0, minimumPackedTileBytes=0,
        minimumPackedTileScratchBytes=0)
    for layout in layouts:
        width, rows, bias, repeat = (layout[key] for key in
            ("inputFeatures", "outputFeatures", "biasColumns", "repeat"))
        if any(type(value) is not int or not 0 <= value <= _MAX for value in (width, rows, bias, repeat)):
            raise ValueError("Ultra fresh projection geometry is invalid")
        parameters = rows * width + bias
        packed = 0
        for field, bits in (("packedSignBytes", 2), ("packedStrengthBytes", 5), ("packedResistanceBytes", 4)):
            encoded = rows * ((bits * width + 7) // 8) + (bits * bias + 7) // 8
            counts[field] += repeat * encoded
            packed += encoded
        tile_rows, tile_columns = min(ROW_TILE, rows), min(COLUMN_TILE, width)
        tile = tile_rows * sum((tile_columns * bits + 7) // 8 for bits in (2, 5, 4))
        if bias:
            tile = max(tile, sum((min(bias, COLUMN_TILE) * bits + 7) // 8 for bits in (2, 5, 4)))
        scratch = (32768 + tile_rows * tile_columns * 16 + BATCH_TILE * (tile_rows + tile_columns) * 128
            + 8192 + tile_rows * tile_columns * 96)
        counts["projectionOwners"] += repeat
        counts["logicalParameters"] += repeat * parameters
        counts["creditRemainderBytes"] += repeat * parameters * 2
        counts["rowStabilityBytes"] += repeat * (rows + int(bias > 0))
        counts["maximumPackedOwnerBytes"] = max(counts["maximumPackedOwnerBytes"], packed)
        counts["minimumPackedTileBytes"] = max(counts["minimumPackedTileBytes"], tile)
        counts["minimumPackedTileScratchBytes"] = max(counts["minimumPackedTileScratchBytes"], scratch)
    if counts["projectionOwners"] != base["projectionOwners"] + cortical["projectionOwners"] + len(heads):
        raise ValueError("Ultra fresh owner closure lost a native constructor")
    counts.update(learnedCellControlCount=cortical["learnedCellControlCount"],
        learnedCellControlBytes=cortical["learnedCellControlBytes"],
        corticalCreditRemainderBytes=cortical["creditRemainderBytes"],
        corticalControlHeaderBytes=cortical["controlHeaderBytes"],
        minimumCorticalCursorBytes=cortical["minimumFloat32CursorPayloadBytes"],
        corticalReadoutBytesPerToken=cortical["retainedReadoutBytesPerToken"],
        regionalHeadOwners=len(heads), freshRouterContacts=0, freshMemoryRows=0,
        freshRouterActivityBytes=16 * shape["routerNeurons"] + 32,
        # An admission estimate, not a claim of exact Python/OS heap residency.
        ownerMetadataReserveBytes=131072 + (counts["projectionOwners"] + 3) * 16384)
    counts["packedConnectionBytes"] = sum(counts[key] for key in
        ("packedSignBytes", "packedStrengthBytes", "packedResistanceBytes"))
    counts["packedLearnedStateBytes"] = counts["packedConnectionBytes"] + counts["learnedCellControlBytes"]
    for key, value in counts.items():
        if type(value) is not int or not 0 <= value <= _MAX:
            raise ValueError("Ultra fresh " + key + " exceeds exact safe integer arithmetic")
    return counts


def validate_ultra_native_architecture(descriptor):
    if isinstance(descriptor, Mapping) and type(descriptor.get("formatVersion")) is int and descriptor["formatVersion"] == 4:
        from .ultra_connected_architecture import validate_connected_native_architecture
        return validate_connected_native_architecture(descriptor)
    if not isinstance(descriptor, Mapping) or set(descriptor) != _FIELDS:
        raise ValueError("Ultra descriptor3 requires its exact native field closure")
    if (descriptor["format"] != "omni-main-selected-native-architecture"
            or type(descriptor["formatVersion"]) is not int or descriptor["formatVersion"] != VERSION
            or descriptor["architecture"] != "OmniCortex" or descriptor["hardwareTier"] != "ultra-workstation"
            or descriptor["externalPretrainedWeights"] is not False or descriptor["runtimeProfile"] != PROFILE
            or descriptor["qualityEvidence"] != "unmeasured-native-quality-deferred"):
        raise ValueError("Ultra descriptor3 cannot name another architecture, profile or measured quality")
    shape = validate_native_shape(descriptor["shape"])
    inventory = descriptor["inventory"]
    if (type(inventory) is not dict or any(type(value) is not int for value in inventory.values())
            or inventory != ultra_fresh_inventory(shape)):
        raise ValueError("Ultra fresh native inventory does not match the actual shape/layout")
    sizing = descriptor["sizing"]
    if not isinstance(sizing, Mapping) or any(type(key) is not str or type(value) not in (str, bool, int, type(None))
            or type(value) is int and abs(value) > _MAX for key, value in sizing.items()):
        raise ValueError("Ultra sizing must contain flat canonical safe primitives")
    if descriptor["sha256"] != native_architecture_sha256(descriptor):
        raise ValueError("Ultra native descriptor hash mismatch")
    return dict(descriptor)


def make_ultra_native_architecture(shape, sizing):
    shape = validate_native_shape(shape)
    descriptor = dict(format="omni-main-selected-native-architecture", formatVersion=VERSION,
        architecture="OmniCortex", externalPretrainedWeights=False, hardwareTier="ultra-workstation",
        shape=shape, inventory=ultra_fresh_inventory(shape), sizing=dict(sizing),
        qualityEvidence="unmeasured-native-quality-deferred", runtimeProfile=PROFILE)
    descriptor["sha256"] = native_architecture_sha256(descriptor)
    return validate_ultra_native_architecture(descriptor)
