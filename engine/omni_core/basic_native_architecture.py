"""Descriptor6 DATA validation against the actual Basic constructor recipe.

Metadata-only OmniConfig/plan construction calls NO neural root/module
constructor and grants no live domain, Source or public availability.
"""
from __future__ import annotations

import hashlib
import json
import re


VERSION = 6
RUNTIME_PROFILE = "native-basic-radix3-g128-f16-v1"
SAFE_INTEGER = (1 << 53) - 1
_MATERIAL_BIRTH_POLICY = "basic-initial-material-seed-rcc-admission-v1"
_MATERIAL_SELECTION = "initial-learning-developmental-seed"
_MATERIAL_SEED = "initial-material-volume-developmental-seed-v1"
_MIB = 1 << 20
FIELDS = {"format", "formatVersion", "architecture", "externalPretrainedWeights", "hardwareTier",
    "architectureChoice", "shape", "constructorPlan", "sizing", "qualityEvidence", "runtimeProfile", "sha256"}
_SHAPE_FIELDS = {"dModel", "layers", "feedForward", "nHeads", "vsaDimensions", "routerNeurons", "modalityChannels",
    "imageSize", "audioSamples", "videoFrames", "workingMemoryItems", "workspaceLatents", "vocabSize", "liquidMode",
    "maxSequenceLength", "liquidSteps"}


def validate_basic_shape(value):
    from .native_architecture import validate_native_shape
    if type(value) is not dict or set(value) != _SHAPE_FIELDS:
        raise ValueError("Basic descriptor6 needs its exact original constructor shape")
    for name in ("maxSequenceLength", "liquidSteps"):
        if type(value[name]) is not int or not (8 if name == "maxSequenceLength" else 1) <= value[name] <= SAFE_INTEGER:
            raise ValueError("Basic context/solver birth fields need exact safe integers")
    validate_native_shape({name: item for name, item in value.items() if name not in {"maxSequenceLength", "liquidSteps"}})
    return dict(value)


def _exact(value, expected):
    if type(value) is not type(expected): return False
    if type(expected) is dict:
        return set(value) == set(expected) and all(_exact(value[key], expected[key]) for key in expected)
    if type(expected) is list:
        return len(value) == len(expected) and all(_exact(a, b) for a, b in zip(value, expected))
    return value == expected


def is_basic_material_birth_descriptor(value):
    """Identify a Basic descriptor claiming the new birth policy, not a grant."""
    if (type(value) is not dict or type(value.get("formatVersion")) is not int or value["formatVersion"] != VERSION
            or value.get("architectureChoice") != "basic"):
        return False
    sizing = value.get("sizing")
    return type(sizing) is dict and (sizing.get("policy") == _MATERIAL_BIRTH_POLICY
        or sizing.get("selectionMode") == _MATERIAL_SELECTION or sizing.get("initialLearningSeedPolicy") == _MATERIAL_SEED)


def _require_material_birth(shape, sizing):
    # The stock Main/Standard material seed uses only these two inventory
    # extents and integer bands. RAM, storage, current context and liquid
    # selection remain separately validated configuration, not birth inputs.
    baked, selected = sizing.get("initialLearningBakedBytes"), sizing.get("initialLearningSelectedBytes")
    if (type(baked) is not int or type(selected) is not int or min(baked, selected) < 0
            or baked + selected > SAFE_INTEGER or sizing.get("initialLearningInventoryCompleteness") not in ("complete", "estimated")):
        raise ValueError("Basic material birth provenance needs an exact byte inventory and completeness")
    total = baked + selected
    band = ((total + _MIB) // _MIB).bit_length() - 1
    provenance = {
        "policy": _MATERIAL_BIRTH_POLICY, "selectionMode": _MATERIAL_SELECTION,
        "initialLearningSeedPolicy": _MATERIAL_SEED, "initialLearningSeedPolicyVersion": 1,
        "initialLearningTotalBytes": total, "initialLearningWorkloadBand": band,
        "initialLearningBandUnitBytes": _MIB, "initialLearningSeedBaseWidth": 64,
        "initialLearningSeedWidthPerBand": 32, "initialLearningBandsPerLayer": 4,
        "initialLearningSeedWorkspaceBaseRows": 8, "initialLearningSeedWorkspaceRowsPerBand": 4,
        "desiredBirthGeometryUsesRcc": False, "initialLearningSeedIsHumanExact": False,
        "semanticCapacityRequirementKnown": False, "futureGrowthRequirementKnown": False,
        "initialLearningSeedUncertainty": "byte-volume-engineering-heuristic-not-semantic-demand-quality-or-optimal-capacity-proof",
        "initialLearningGrowthBasis": "runtime-learning-evidence-and-explicit-evolution-not-a-fixed-final-parameter-cap",
    }
    if any(not _exact(sizing.get(key), expected) for key, expected in provenance.items()):
        raise ValueError("Basic material birth provenance does not reproduce its original inventory policy")
    width, workspace = 64 + 32 * band, 8 + 4 * band
    derived = {"dModel": width, "layers": 2 + band // 4, "feedForward": 3 * width,
        "nHeads": 16 if width >= 1024 and width % 16 == 0 else 4 if width <= 64 else 8,
        "vsaDimensions": max(128, 4 * width), "routerNeurons": max(128, width // 32 * 8),
        "modalityChannels": max(32, width // 32 * 8), "imageSize": 32, "audioSamples": 1024,
        "videoFrames": 8, "vocabSize": 261, "workspaceLatents": workspace, "workingMemoryItems": 4 * workspace}
    if any(shape[key] != expected for key, expected in derived.items()):
        raise ValueError("Basic material birth geometry differs from its original material band")


def basic_constructor_plan_from_shape(shape, *, seed=7):
    selected = validate_basic_shape(shape)
    if type(seed) is not int or not 0 <= seed < 1 << 63 or seed > SAFE_INTEGER:
        raise ValueError("Basic descriptor6 seed needs its exact nonnegative safe integer")
    from .config import OmniConfig
    from .basic_brain_factory import build_basic_brain_plan, basic_brain_plan_record
    # This is configuration DATA, not AdaptiveBrain/OmniDecoder/nn.Module.
    config = OmniConfig(seed=seed, vocab_size=selected["vocabSize"], max_seq_len=selected["maxSequenceLength"],
        d_model=selected["dModel"], idea_dim=selected["dModel"], n_layers=selected["layers"], n_heads=selected["nHeads"],
        d_ff=selected["feedForward"], vsa_dim=selected["vsaDimensions"], router_neurons=selected["routerNeurons"],
        modality_channels=selected["modalityChannels"], image_size=selected["imageSize"], audio_samples=selected["audioSamples"],
        video_frames=selected["videoFrames"], working_memory_slots=selected["workingMemoryItems"],
        liquid_steps=selected["liquidSteps"], liquid_mode=selected["liquidMode"])
    return basic_brain_plan_record(build_basic_brain_plan(config))


def basic_native_architecture_sha256(value):
    if type(value) is not dict: raise ValueError("Basic descriptor hash needs a closed object")
    payload = {key: entry for key, entry in value.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def validate_basic_native_architecture(value):
    if (type(value) is not dict or set(value) != FIELDS or value["format"] != "omni-main-selected-native-architecture"
            or type(value["formatVersion"]) is not int or value["formatVersion"] != VERSION
            or value["architecture"] != "OmniCortex" or value["architectureChoice"] != "basic"
            or value["externalPretrainedWeights"] is not False or value["hardwareTier"] not in ("micro", "personal", "gpu", "workstation")
            or value["runtimeProfile"] != RUNTIME_PROFILE or value["qualityEvidence"] != "unmeasured-native-quality-deferred"):
        raise ValueError("Basic descriptor6 has another closed architecture/profile/quality schema")
    shape = validate_basic_shape(value["shape"])
    sizing = value["sizing"]
    if type(sizing) is not dict or any(type(key) is not str or item is not None and type(item) not in (str, bool)
            and not (type(item) is int and abs(item) <= SAFE_INTEGER) for key, item in sizing.items()):
        raise ValueError("Basic descriptor6 sizing needs flat safe canonical primitives")
    if is_basic_material_birth_descriptor(value):
        _require_material_birth(shape, sizing)
    supplied = value["constructorPlan"]
    # Refuse huge shape-driven recipe loops unless the actual supplied DATA
    # already has exactly that finite number of owner/view records. No live
    # model allocation or caller-declared RAM/verified capability is accepted.
    owner_count = (112 if shape["liquidMode"] == "ltc" else 110) + 6 * shape["layers"]
    request_count = 89 + 6 * shape["layers"]
    if (type(supplied) is not dict or type(supplied.get("owners")) is not list
            or len(supplied["owners"]) != owner_count or type(supplied.get("views")) is not list
            or len(supplied["views"]) != request_count or type(supplied.get("nonModuleLearnedMemory")) is not dict):
        raise ValueError("Basic descriptor6 supplied DATA omits its exact bounded owner/request recipe")
    seed = supplied["nonModuleLearnedMemory"].get("seed")
    actual = basic_constructor_plan_from_shape(shape, seed=seed)
    if not _exact(supplied, actual):
        raise ValueError("Basic descriptor6 differs from the actual ordered constructor/layout/initialization recipe")
    sha = value["sha256"]
    if (type(sha) is not str or len(sha) != 64 or any(char not in "0123456789abcdef" for char in sha)
            or basic_native_architecture_sha256(value) != sha):
        raise ValueError("Basic descriptor6 canonical UTF8 hash mismatch")
    return dict(value, shape=shape, constructorPlan=actual, sizing=dict(sizing))


def require_basic_architecture_ready():
    # Product availability is not a claim that unrun integration checks passed.
    # A saved descriptor or renderer flag still cannot override source policy.
    from pathlib import Path
    path = Path(__file__).with_name("basic_readiness.json")
    if path.is_symlink() or path.stat().st_size > 8192:
        raise ValueError("Basic availability source is invalid")
    value = json.loads(path.read_text(encoding="utf-8"))
    fields = {"format", "version", "publicAvailability", "wholeLifecycleAccepted", "acceptedSourceSha256"}
    if (type(value) is not dict or set(value) != fields or value["format"] != "omni-basic-architecture-readiness"
            or type(value["version"]) is not int or value["version"] != 1
            or value["publicAvailability"] not in ("blocked", "available") or type(value["wholeLifecycleAccepted"]) is not bool
            or value["acceptedSourceSha256"] is not None and (type(value["acceptedSourceSha256"]) is not str
                or not re.fullmatch(r"[a-f0-9]{64}", value["acceptedSourceSha256"]))
            or value["wholeLifecycleAccepted"] and value["acceptedSourceSha256"] is None):
        raise ValueError("Basic availability/verification declaration is invalid")
    if value["publicAvailability"] != "available":
        raise ValueError("Basic is disabled by this app's availability policy")


__all__ = ["VERSION", "RUNTIME_PROFILE", "validate_basic_shape", "basic_constructor_plan_from_shape",
    "basic_native_architecture_sha256", "validate_basic_native_architecture", "is_basic_material_birth_descriptor",
    "require_basic_architecture_ready"]
