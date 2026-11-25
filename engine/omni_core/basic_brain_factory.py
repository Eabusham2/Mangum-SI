"""One config-derived Basic six-root constructor, never a second model.

The plan is privately issued Python DATA. The actual ordinary constructors
consume its closed request queue inside ONE Basic domain; no legacy packed16
leaf is allocated, decoded, converted or adopted. Public readiness and the
external learned memory graph remain separate obligations. This source has
not been exercised by a full Brain/decoder construction.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import struct
import threading
from types import MethodType
from typing import NamedTuple
import weakref

from .basic_ternary_codec import iter_pack_scales
from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER
from .basic_table_layout import BasicTableDeclaration, validate_table_declaration
from .basic_gain_layout import BasicRmsDeclaration, BasicScalarDeclaration, gain_leaf
from .basic_convolution_layout import (BasicConvolutionDeclaration, validate_convolution_declaration,
    convolution_bias_declaration, convolution_declaration_from_constructor)
from .basic_liquid_layout import BasicCfCDeclaration, cfc_owner_declarations
from .basic_ltc_layout import BasicLtcDeclaration, ltc_owner_recipes, ltc_declaration_from_constructor
from .basic_router_layout import BasicRouterDeclaration, router_projection_recipes, router_activity_specs


BASIC_ROOT_NAMES = ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")
BASIC_BRAIN_PLAN_FORMAT = "omni-basic-six-root-constructor-plan"
BASIC_BRAIN_PLAN_VERSION = 1
BASIC_RUNTIME_PROFILE = "native-basic-radix3-g128-f16-v1"
_KEY = object()
_PLANS, _PLAN_ORIGINS = weakref.WeakSet(), weakref.WeakKeyDictionary()
_ROOT_RECEIPTS = weakref.WeakKeyDictionary()
_BORN_PLANS = weakref.WeakSet()
_RESTORE_PLANS = weakref.WeakKeyDictionary()
_PLAN_DOMAINS = weakref.WeakKeyDictionary()
_PENDING_ROOTS = weakref.WeakKeyDictionary()
_BACKENDS, _BACKEND_ORIGINS, _CURSORS = weakref.WeakSet(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_BUILD = ContextVar("omni_actual_basic_six_root_constructor", default=None)
_FIELDS = ("seed", "vocab_size", "max_seq_len", "d_model", "n_heads", "n_layers", "d_ff", "dropout", "idea_dim",
    "vsa_dim", "router_neurons", "working_memory_slots", "liquid_steps", "liquid_mode", "modality_channels",
    "image_size", "audio_samples", "video_frames", "membrane_leak", "firing_threshold", "stdp_learning_rate",
    "stdp_tau_pre", "stdp_tau_post", "stdp_a_plus", "stdp_a_minus", "metaplasticity", "metaplasticity_rate")


class BasicBrainRequest(NamedTuple):
    module_path: str
    kind: str
    declaration: object
    initial_level: int | None = None


class BasicBrainOwnerRecipe(NamedTuple):
    declaration: object
    weight_initial_level: int | None
    bias_initial_level: int | None


class BasicBrainBufferSpec(NamedTuple):
    qualified_name: str
    dtype: str
    shape: tuple
    persistent: bool = True


def _safe(value):
    if type(value) is not int or not 0 <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic whole constructor exceeds exact safe integer arithmetic")
    return value


def _scale(value):
    return struct.unpack("<e", b"".join(iter_pack_scales((value,), 1, chunk_bytes=2)))[0]


def _config_stamp(config):
    return tuple((name, type(getattr(config, name)), getattr(config, name)) for name in _FIELDS)


def _constructor_methods():
    # Capture actual source methods BEFORE the first domain/RCC admission.
    # No neural constructor is called while deriving this method inventory.
    import torch
    from . import model, modalities, liquid, spiking
    classes = (model.OmniDecoder, model.GlobalWorkspace, model.DecoderBlock, model.TernaryExpert, model.CausalSelfAttention,
        model.SwiGLU, model.RotaryEmbedding, model.ActionPolicyHead, model.ToolRouteHead, model.ActionArgumentHead,
        model.PackedAdaptiveBitLinear, model.PackedAdaptiveTernaryEmbedding, model.RMSNorm,
        model.PackedAdaptiveTernaryScalar, model.PackedAdaptiveBitConv1d, model.PackedAdaptiveBitConv2d,
        model.PackedAdaptiveBitConv3d, model.PackedAdaptiveBitConvTranspose1d, model.PackedAdaptiveBitConvTranspose2d,
        model.PackedAdaptiveBitConvTranspose3d, modalities.ModalityHub, modalities.TinyVisionEncoder,
        modalities.TinyImageImagination, modalities.TinyAudioCodec, modalities.TinyVideoImagination,
        modalities.VectorQuantizer, modalities.PackedTernaryTable, modalities.TernaryLatentTransformer,
        modalities.TernaryTransformerBlock, modalities.LiquidTemporalGate, liquid.LiquidController,
        liquid.CfCCell, liquid.LTCCell, spiking.AssociativeSpikingRouter, spiking.LIFPopulation,
        torch.nn.Sequential, torch.nn.ModuleList, torch.nn.LayerNorm, torch.nn.SiLU, torch.nn.Tanh,
        torch.nn.AdaptiveAvgPool2d)
    return (tuple((kind, kind.__new__, kind.__init__) for kind in classes),
        model.OmniDecoder._initialize_decoder_source, torch.nn.Module.train, torch.nn.Module.eval,
        BasicBrainPlan.build_roots, BasicBrainPlan.auxiliary_reservation_bytes.fget, BasicBrainPlan.seed.fget,
        _build_roots, _restore_constructor_source, _BasicBrainConstructor.construct,
        _BasicBrainConstructor.construct_column_table, _BasicBrainConstructor.construct_temporal,
        _BasicBrainConstructor.construct_router, _BasicBrainConstructor._table_request,
        _BasicBrainConstructor._consume, _BasicBrainConstructor._next, _BasicBrainConstructor.require)


class BasicBrainPlan:
    """Source-issued immutable-geometry plan, not a JSON construction grant."""
    def __init__(self, key, config, requests, recipes, buffers, shape):
        if key is not _KEY: raise TypeError("Basic whole plans have no caller/serialized issuer")
        self.config, self.requests, self.owner_recipes = config, requests, recipes
        self.owner_declarations = tuple(recipe.declaration for recipe in recipes)
        self.nonweight_buffers, self.shape = buffers, shape
        self.thread = threading.get_ident()
        _PLANS.add(self)
        _PLAN_ORIGINS[self] = (config, _config_stamp(config), requests, recipes, self.owner_declarations,
            buffers, shape, self.thread, _constructor_methods())
        self.record_sha256 = _plan_digest(self)
        _PLAN_ORIGINS[self] += (self.record_sha256, _request_stamps(self))
    def build_roots(self, domain):
        return _build_roots(self, domain)
    @property
    def auxiliary_reservation_bytes(self):
        return _record(self)["scratch"]["nonweightConstructorReservationBytes"]
    @property
    def seed(self):
        return next(value for name, _kind, value in _PLAN_ORIGINS[self][1] if name == "seed")


def require_basic_brain_plan(plan):
    if type(plan)is not BasicBrainPlan:
        from .basic_connected_plan import BasicConnectedPlan,require_basic_connected_plan
        if type(plan)is BasicConnectedPlan:return require_basic_connected_plan(plan)
    original = _PLAN_ORIGINS.get(plan)
    if (type(plan) is not BasicBrainPlan or plan not in _PLANS or original is None
            or plan.config is not original[0] or plan not in _BORN_PLANS and _config_stamp(plan.config) != original[1]
            or plan.requests is not original[2] or plan.owner_recipes is not original[3]
            or plan.owner_declarations is not original[4] or plan.nonweight_buffers is not original[5]
            or plan.shape is not original[6] or plan.thread != original[7]
            or threading.get_ident() != original[7] or _constructor_methods() != original[8]
            or plan.record_sha256 != original[9] or _plan_digest(plan) != original[9] or _request_stamps(plan) != original[10]):
        raise TypeError("Basic whole plan changed its original config/constructor/owner geometry")
    return plan


def build_basic_brain_plan(config):
    """Derive the EXACT fresh constructor recipe without constructing roots."""
    from .config import OmniConfig
    from .basic_native_factory import BasicMatrixDeclaration
    if type(config) is not OmniConfig: raise TypeError("Basic plan needs its actual trusted OmniConfig")
    integer_fields = ("vocab_size", "max_seq_len", "d_model", "n_heads", "n_layers", "d_ff", "idea_dim",
        "vsa_dim", "router_neurons", "working_memory_slots", "modality_channels", "image_size", "audio_samples", "video_frames")
    if any(type(getattr(config, name)) is not int or not 1 <= getattr(config, name) <= MAX_SAFE_INTEGER for name in integer_fields):
        raise ValueError("Basic six-root recipe needs exact positive safe dimensions")
    if (config.idea_dim != config.d_model or config.d_model % config.n_heads or (config.d_model // config.n_heads) % 2
            or config.image_size < 8 or config.image_size % 4 or config.audio_samples % 4
            or config.video_frames < 2 or config.liquid_mode not in ("cfc", "ltc")
            or type(config.liquid_steps) not in (int, float) or not math.isfinite(config.liquid_steps)):
        raise ValueError("Basic six-root recipe differs from actual native constructor geometry")
    requests, recipes, buffers = [], [], []
    def owner(name, layout, scale, weight=None, bias=None):
        declaration = BasicMatrixDeclaration(name, layout, _scale(scale))
        recipes.append(BasicBrainOwnerRecipe(declaration, weight, bias))
        return declaration
    def linear(path, incoming, outgoing, bias=False):
        declaration = owner(path, BasicOwnerLayout(outgoing, incoming, bias), math.sqrt(3. / (incoming + outgoing)),
            bias=0 if bias else None)
        requests.append(BasicBrainRequest(path, "linear", declaration))
    def table(path, entries, width, *, scale=.025, padding=None, kind="embedding", level=None):
        declaration = BasicTableDeclaration(path, kind, entries, width, _scale(scale), padding, level)
        name, layout, raw = validate_table_declaration(declaration)
        owner(name, layout, struct.unpack("<e", raw)[0], level)
        requests.append(BasicBrainRequest(path, kind, declaration, level))
    def gain(path, *, base=None, dimensions=None):
        declaration = BasicRmsDeclaration(path, dimensions) if base is None else BasicScalarDeclaration(path, base)
        leaf = gain_leaf(declaration); name, layout, raw = validate_table_declaration(leaf)
        owner(name, layout, struct.unpack("<e", raw)[0], 0)
        requests.append(BasicBrainRequest(path, "rms" if base is None else "scalar", declaration, 0))
    def conv(path, dimensions, incoming, outgoing, kernel, *, transpose=False, stride=1, padding=0):
        declaration = BasicConvolutionDeclaration(path, dimensions, transpose, incoming, outgoing, kernel,
            stride=stride, padding=padding)
        name, layout, raw = validate_convolution_declaration(declaration)
        owner(name, layout, struct.unpack("<e", raw)[0])
        bias = convolution_bias_declaration(declaration)
        if bias is not None:
            name, layout, raw = validate_table_declaration(bias)
            owner(name, layout, struct.unpack("<e", raw)[0], 0)
        requests.append(BasicBrainRequest(path, "convolution", declaration))
    def latent(path, tokens):
        table(path + ".positions", tokens, channels, scale=.02, kind="column-codebook")
        linear(path + ".condition", d, channels, True)
        linear(path + ".diffusion_time.0", 1, channels, True)
        linear(path + ".diffusion_time.2", channels, channels, True)
        for index in range(2):
            block = path + ".blocks." + str(index)
            linear(block + ".qkv", channels, 3 * channels, True)
            linear(block + ".attention_output", channels, channels, True)
            linear(block + ".feed_forward.0", channels, 3 * channels, True)
            linear(block + ".feed_forward.2", 3 * channels, channels, True)
        linear(path + ".output", channels, channels, True)
    d, channels = config.d_model, config.modality_channels
    slots, side, audio, frames = max(8, config.working_memory_slots // 4), config.image_size // 4, config.audio_samples // 4, config.video_frames
    table("decoder.embedding", config.vocab_size, d, padding=0)
    table("decoder.global_workspace.latent_table", slots, d)
    for name in ("query", "key", "value", "update", "broadcast"): linear("decoder.global_workspace." + name, d, d)
    gain("decoder.global_workspace.norm", dimensions=d)
    gain("decoder.workspace_strength", base=.12)
    linear("decoder.memory_projection", d, d)
    gain("decoder.memory_strength", base=.15)
    for index in range(config.n_layers):
        path = "decoder.blocks." + str(index)
        gain(path + ".attention_norm", dimensions=d)
        linear(path + ".attention.qkv", d, 3 * d)
        linear(path + ".attention.output", d, d)
        rope = path + ".attention.rotary."
        for name, shape in (("inverse_frequency", (d // config.n_heads // 2,)), ("cos", (0, d // config.n_heads // 2)),
                ("sin", (0, d // config.n_heads // 2))):
            buffers.append(BasicBrainBufferSpec(rope + name, "F32", shape, False))
        gain(path + ".feed_forward_norm", dimensions=d)
        linear(path + ".feed_forward.up", d, 2 * config.d_ff)
        linear(path + ".feed_forward.down", config.d_ff, d)
    gain("decoder.final_norm", dimensions=d)
    linear("decoder.language_head", d, config.vocab_size)
    for name in ("action_policy", "internal_action_policy"):
        gain("decoder." + name + ".norm", dimensions=d)
        linear("decoder." + name + ".hidden", d, 4 * d, True)
        linear("decoder." + name + ".projection", 4 * d, 8, True)
    linear("decoder.tool_route_head.query", 1024, 96, True)
    linear("decoder.tool_route_head.internal_query", d, 96, True)
    linear("decoder.tool_route_head.candidate", 1024, 96)
    for name, dtype, shape in (("route_keys", "U8", (0, 32)), ("route_features", "F32", (0, 1024)),
            ("training_steps", "I64", ()), ("internal_training_steps", "I64", ()), ("experience_updates", "I64", ()),
            ("experience_event_keys", "U8", (0, 32)), ("null_features", "F32", (1024,))):
        buffers.append(BasicBrainBufferSpec("decoder.tool_route_head." + name, dtype, shape))
    linear("decoder.action_argument_head.condition", d + 1024, d, True)
    table("decoder.action_argument_head.token_embedding", 258, d)
    linear("decoder.action_argument_head.transition", 2 * d, d, True)
    linear("decoder.action_argument_head.output", d, 257, True)
    for name, dtype, shape in (("training_steps", "I64", ()), ("grounded_steps", "I64", ()),
            ("route_keys", "U8", (0, 32)), ("grounded_route_updates", "I64", (0,))):
        buffers.append(BasicBrainBufferSpec("decoder.action_argument_head." + name, dtype, shape))
    linear("memory_bridge", config.vsa_dim, d, True)
    linear("idea_adapter.0", d, 2 * d, True); linear("idea_adapter.2", 2 * d, d, True)
    router = BasicRouterDeclaration("router", d, config.router_neurons, config.membrane_leak, config.firing_threshold,
        config.stdp_learning_rate, config.stdp_tau_pre, config.stdp_tau_post, config.stdp_a_plus, config.stdp_a_minus)
    for item in router_projection_recipes(router):
        owner(item.qualified_name, item.layout, item.shared_scale, item.weight_initial_level, item.bias_initial_level)
    requests.append(BasicBrainRequest("router", "router", router))
    for name, dtype, shape in router_activity_specs(router): buffers.append(BasicBrainBufferSpec("router." + name, dtype, shape))
    if config.liquid_mode == "cfc":
        cell = BasicCfCDeclaration("liquid.cell", d, d)
        for name, layout, scale in cfc_owner_declarations(cell): owner(name, layout, scale, bias=0)
    else:
        cell = BasicLtcDeclaration("liquid.cell", d, d, max(1, int(config.liquid_steps)))
        for item in ltc_owner_recipes(cell):
            owner(item.qualified_name, item.layout, item.shared_scale, item.weight_initial_level, item.bias_initial_level)
    requests.append(BasicBrainRequest("liquid.cell", config.liquid_mode, cell))
    linear("liquid.controls", d, 4, True)
    conv("modalities.vision.features.0", 2, 3, channels, 3, stride=2, padding=1)
    conv("modalities.vision.features.2", 2, channels, 2 * channels, 3, stride=2, padding=1)
    linear("modalities.vision.projection", 2 * channels, d, True)
    conv("modalities.image.encoder.0", 2, 3, channels, 4, stride=2, padding=1)
    conv("modalities.image.encoder.2", 2, channels, channels, 4, stride=2, padding=1)
    table("modalities.image.quantizer.codebook", 32, channels, scale=.08, kind="column-codebook")
    conv("modalities.image.decoder.0", 2, channels, channels, 4, transpose=True, stride=2, padding=1)
    conv("modalities.image.decoder.2", 2, channels, 3, 4, transpose=True, stride=2, padding=1)
    linear("modalities.image.idea_projection", d, channels, True)
    linear("modalities.image.encoder_projection", channels, d, True)
    latent("modalities.image.denoiser", side * side)
    conv("modalities.audio.encoder.0", 1, 1, channels, 4, stride=2, padding=1)
    conv("modalities.audio.encoder.2", 1, channels, channels, 4, stride=2, padding=1)
    table("modalities.audio.quantizer_a.codebook", 32, channels, scale=.08, kind="column-codebook")
    table("modalities.audio.quantizer_b.codebook", 16, channels, scale=.08, kind="column-codebook")
    conv("modalities.audio.decoder.0", 1, channels, channels, 4, transpose=True, stride=2, padding=1)
    conv("modalities.audio.decoder.2", 1, channels, 1, 4, transpose=True, stride=2, padding=1)
    linear("modalities.audio.idea_projection", d, channels * audio, True)
    linear("modalities.audio.encoder_projection", channels, d, True)
    latent("modalities.audio.token_generator", audio)
    linear("modalities.video.idea_projection", d, channels * frames * side * side, True)
    for index in (0, 2): conv("modalities.video.temporal." + str(index), 3, channels, channels, (3, 1, 1), padding=(1, 0, 0))
    for index in (0, 2): conv("modalities.video.spatial." + str(index), 3, channels, channels, (1, 3, 3), padding=(0, 1, 1))
    linear("modalities.video.liquid_gate.proposal", 2 * channels, channels, True)
    linear("modalities.video.liquid_gate.time_constant", 2 * channels, channels, True)
    conv("modalities.video.decoder.0", 3, channels, channels, (1, 4, 4), transpose=True, stride=(1, 2, 2), padding=(0, 1, 1))
    conv("modalities.video.decoder.2", 3, channels, 3, (1, 4, 4), transpose=True, stride=(1, 2, 2), padding=(0, 1, 1))
    conv("modalities.video.encoder.0", 3, 3, channels, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
    conv("modalities.video.encoder.2", 3, channels, channels, (1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
    linear("modalities.video.encoder_projection", channels, d, True)
    linear("modalities.imagination_selector", d, 3, True)
    names = tuple(item.declaration.qualified_name for item in recipes)
    if len(set(names)) != len(names): raise ValueError("Basic whole plan aliases a canonical owner")
    shape = tuple(zip(("dModel", "layers", "feedForward", "nHeads", "vsaDimensions", "routerNeurons", "modalityChannels",
        "imageSize", "audioSamples", "videoFrames", "workingMemoryItems", "workspaceLatents", "vocabSize", "maxSequenceLength",
        "liquidSteps", "liquidMode"), (d, config.n_layers, config.d_ff, config.n_heads, config.vsa_dim, config.router_neurons,
        channels, config.image_size, config.audio_samples, frames, config.working_memory_slots, slots, config.vocab_size,
        config.max_seq_len, max(1, int(config.liquid_steps)), config.liquid_mode)))
    return BasicBrainPlan(_KEY, config, tuple(requests), tuple(recipes), tuple(buffers), shape)


def build_basic_brain_restore_plan(current_config, saved_constructor_record):
    """Recreate saved BIRTH geometry as config DATA, never fresh weights.

    Current context/RAM/working capacity belongs to the actual Brain config.
    Only the separate source-issued plan config restores the born workspace
    and positional capacity; no live owner is resized or converted.
    """
    from dataclasses import replace
    from .config import OmniConfig
    from .basic_native_architecture import validate_basic_shape, _exact
    if type(current_config) is not OmniConfig or type(saved_constructor_record) is not dict:
        raise TypeError("Basic restore plan needs original config/constructor DATA")
    shape = validate_basic_shape(saved_constructor_record.get("shape"))
    expected_owners = (112 if shape["liquidMode"] == "ltc" else 110) + 6 * shape["layers"]
    if (type(saved_constructor_record.get("owners")) is not list or len(saved_constructor_record["owners"]) != expected_owners
            or type(saved_constructor_record.get("views")) is not list
            or len(saved_constructor_record["views"]) != 89 + 6 * shape["layers"]
            or type(saved_constructor_record.get("nonModuleLearnedMemory")) is not dict):
        raise ValueError("Basic saved constructor omits its exact finite owner/view recipe")
    seed = saved_constructor_record["nonModuleLearnedMemory"].get("seed")
    if (type(seed) is not int or not 0 <= seed <= MAX_SAFE_INTEGER
            or type(current_config.seed) is not int or current_config.seed != seed):
        raise ValueError("Basic restore cannot replace its original memory/RNG seed")
    fields = {"d_model": "dModel", "idea_dim": "dModel", "d_ff": "feedForward",
        "n_heads": "nHeads", "vsa_dim": "vsaDimensions", "router_neurons": "routerNeurons",
        "modality_channels": "modalityChannels", "image_size": "imageSize", "audio_samples": "audioSamples",
        "video_frames": "videoFrames", "vocab_size": "vocabSize", "liquid_mode": "liquidMode"}
    if (any(type(getattr(current_config, name)) is not type(shape[key]) or getattr(current_config, name) != shape[key]
            for name, key in fields.items()) or type(current_config.n_layers) is not int
            or current_config.n_layers < shape["layers"]
            or max(1, int(current_config.liquid_steps)) != shape["liquidSteps"]):
        raise ValueError("Basic saved learned geometry/solver cannot be replaced by runtime settings")
    born = replace(current_config, native_architecture=None, n_layers=shape["layers"], max_seq_len=shape["maxSequenceLength"],
        working_memory_slots=shape["workingMemoryItems"], liquid_steps=shape["liquidSteps"])
    plan = build_basic_brain_plan(born)
    if not _exact(saved_constructor_record, basic_brain_plan_record(plan)):
        raise ValueError("Basic saved constructor differs from the actual source-fixed birth recipe")
    _RESTORE_PLANS[plan] = weakref.ref(current_config), _config_stamp(current_config)
    return plan


def _restore_constructor_source(domain):
    if domain._restore_guard is None:
        if domain._restoring: raise TypeError("Basic deferred constructor lost its actual restore source")
        return None
    from .basic_brain_restore import require_basic_brain_restore_guard
    source = require_basic_brain_restore_guard(domain._restore_guard, domain)
    if not domain._restoring: raise TypeError("Basic fresh constructor cannot borrow a deferred restore guard")
    return source


def _stream_record(spec):
    return {"count": spec.count, "groups": spec.groups, "codeBits": spec.code_bits, "codeBytes": spec.code_bytes,
        "scaleBytes": spec.scale_bytes, "payloadBytes": spec.payload_bytes}


def _record(plan):
    owners, parameters, payload, codes, scales, maximum = [], 0, 0, 0, 0, 0
    for recipe in plan.owner_recipes:
        declaration = recipe.declaration; layout = declaration.layout
        streams = (layout.weights,) if layout.bias_stream is None else (layout.weights, layout.bias_stream)
        parameters += layout.logical_parameters; payload += layout.payload_bytes
        codes += sum(spec.code_bytes for spec in streams); scales += sum(spec.scale_bytes for spec in streams)
        maximum = max(maximum, layout.payload_bytes)
        owners.append({"qualifiedName": declaration.qualified_name, "rows": layout.rows, "columns": layout.columns,
            "bias": layout.bias, "scaleBits": struct.unpack("<H", struct.pack("<e", declaration.shared_scale))[0],
            "weightInitialLevel": recipe.weight_initial_level, "biasInitialLevel": recipe.bias_initial_level,
            "weights": _stream_record(layout.weights), "biasStream": None if layout.bias_stream is None else _stream_record(layout.bias_stream)})
    buffers = [{"qualifiedName": item.qualified_name, "dtype": item.dtype, "shape": list(item.shape), "persistent": item.persistent,
        "bytes": _safe(math.prod(item.shape) * {"U8": 1, "F32": 4, "I64": 8}[item.dtype])} for item in plan.nonweight_buffers]
    namespace_units = 1 + sum(declaration.qualified_name.count(".") + 1 for declaration in plan.owner_declarations)
    owner_count = len(owners)
    nonweight_bytes = _safe(sum(item["bytes"] for item in buffers))
    return {"format": BASIC_BRAIN_PLAN_FORMAT, "version": BASIC_BRAIN_PLAN_VERSION, "runtimeProfile": BASIC_RUNTIME_PROFILE,
        "roots": list(BASIC_ROOT_NAMES), "shape": dict(plan.shape), "owners": owners,
        "views": [{"modulePath": request.module_path, "kind": request.kind} for request in plan.requests],
        "nonweightBuffers": buffers, "counts": {"packedOwners": owner_count, "logicalParameters": _safe(parameters),
            "packedCodeBytes": _safe(codes), "sharedScaleBytes": _safe(scales), "packedLearnedPayloadBytes": _safe(payload),
            "maximumOwnerPayloadBytes": maximum, "rootNonweightTensorBytes": nonweight_bytes,
            "externalLiquidStateBytes": _safe(4 * dict(plan.shape)["dModel"]), "freshRouterBlocks": 0},
        "scratch": {"ownerReadWindowBytes": 65536, "ownerControlReservationBytes": 65536,
            "ownerWindowControlReservationTotalBytes": _safe(owner_count * 131072),
            "domainBaseControlReservationBytes": _safe(6 * 65536 + owner_count * 16384 + namespace_units * 2048),
            "nonweightConstructorReservationBytes": _safe(65536 + 2 * nonweight_bytes + 4096 * len(plan.requests)),
            "nonModuleMemoryControlReservationBytes": 16384,
            "birthCodecChunkBytes": 65536, "matrixNativeScratchBytes": 160, "tableNativeScratchBytes": 2208,
            "gainNativeScratchBytes": 160, "convolutionNativeScratchBytes": 160, "convolutionGeometryBytes": 200,
            "maximumDerivativeTileBytes": 512, "workingActivityAndArtifactMappingsIncluded": False},
        "nonModuleLearnedMemory": {"format": "omni-basic-substrate", "version": 1, "encoding": "omni-basic-radix3-g128-f16",
            "groupTrits": 128, "scaleType": "F16", "dimensions": dict(plan.shape)["vsaDimensions"], "seed": plan.seed,
            "neuronVectorRows": 0, "assemblyAliases": 0, "synapseCount": 0, "logicalVectorParameters": 0,
            "logicalSynapseParameters": 0, "learnedPayloadBytes": 0, "topologyBytes": 0,
            "vectorTileRows": 64, "edgeTileTrits": 128, "owners": []}}


def _plan_digest(plan):
    return hashlib.sha256(json.dumps(_record(plan), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def basic_brain_plan_record(plan):
    """Closed integer/boolean/null/string DATA; never live factory authority."""
    require_basic_brain_plan(plan)
    return _record(plan)


def _request_stamps(plan):
    result = []
    for request in plan.requests:
        declaration = request.declaration
        if request.kind == "linear":
            item = (declaration.qualified_name, declaration.layout.rows, declaration.layout.columns,
                declaration.layout.bias, struct.pack("<e", declaration.shared_scale))
        elif request.kind == "convolution":
            item = (declaration.module_name, declaration.dimensions, declaration.transposed, declaration.in_channels,
                declaration.out_channels, declaration.kernel_size, declaration.stride, declaration.padding,
                declaration.dilation, declaration.groups, declaration.bias, declaration.output_padding,
                struct.pack("<e", declaration.shared_scale), declaration.padding_mode)
        else: item = tuple(declaration)
        result.append((type(request), request.module_path, request.kind, type(declaration), item, request.initial_level))
    return tuple(result)


def _arguments(arguments, keywords, positional, allowed):
    if type(arguments) is not tuple or len(arguments) > len(positional) or type(keywords) is not dict:
        raise TypeError("Basic whole native constructor has another exact signature")
    values = dict(zip(positional, arguments))
    for name, value in keywords.items():
        if name not in allowed or name in values: raise TypeError("Basic whole native constructor has unknown/duplicate fields")
        values[name] = value
    return values


class _BasicBrainConstructor:
    """Actual native constructor queue. It never allocates another domain."""
    def __init__(self, key, domain, plan):
        if key is not _KEY: raise TypeError("Basic whole constructor has no public issuer")
        self.domain, self.plan, self.cursor, self.busy, self.closed = domain, plan, 0, False, False
        self.thread = threading.get_ident(); self.returned = weakref.WeakKeyDictionary()
        methods = tuple((name, getattr(type(self), name)) for name in ("require", "_next", "_consume", "construct", "_table_request",
            "construct_column_table", "construct_temporal", "construct_router", "initialize_fresh_projection"))
        _BACKENDS.add(self); _BACKEND_ORIGINS[self] = weakref.ref(domain), weakref.ref(plan), self.thread, methods
        _CURSORS[self] = 0
    def require(self):
        from .basic_native_factory import basic_brain_binding, _BIRTH
        from .native_projection_construction import _FACTORY
        from .native_core_paging import current_native_core_pager
        original = _BACKEND_ORIGINS.get(self)
        if (self not in _BACKENDS or original is None or original[0]() is not self.domain or original[1]() is not self.plan
                or self.thread != original[2] or threading.get_ident() != self.thread or self.closed
                or _BUILD.get() is not self or _FACTORY.get() is not self or _BIRTH.get() is not self.domain
                or not self.domain._busy or self.domain._phase not in ("birthing", "deferred")
                or current_native_core_pager() is not self.domain.pager or _CURSORS.get(self) != self.cursor):
            raise RuntimeError("Basic whole constructor lost its actual original lexical/domain queue")
        _brain, plan = basic_brain_binding(self.domain)
        if plan is not self.plan: raise TypeError("Basic whole constructor has another original plan")
        for name, function in original[3]:
            method = getattr(self, name)
            if type(method) is not MethodType or method.__self__ is not self or method.__func__ is not function:
                raise RuntimeError("Basic original constructor queue method was rebound in a callback")
        require_basic_brain_plan(plan)
        if _config_stamp(plan.config) != _PLAN_ORIGINS[plan][1]:
            raise RuntimeError("Basic actual birth config changed during constructor admission")
        return self
    def _next(self, kind):
        self.require()
        if self.busy or self.cursor >= len(self.plan.requests):
            raise RuntimeError("Basic whole constructor cannot reenter/append an unplanned learned leaf")
        request = self.plan.requests[self.cursor]
        if request.kind != kind: raise TypeError("Basic whole constructor differs from its next original operator role")
        return request
    def _consume(self, request):
        self.require(); self.busy = True
        from .basic_packed_owner import _tensor_binding
        deferred = _restore_constructor_source(self.domain) is not None
        before = tuple((owner, owner._metadata(), owner._canonical_state, owner._canonical_digest,
            owner._inventory(), tuple(_tensor_binding(value) for _name, value in owner._canonical()))
            for owner in self.domain._children)
        try:
            result = type(self.domain).construct_planned_view(self.domain, request)
            self.require()
            if deferred: _restore_constructor_source(self.domain)
            for owner, metadata, state, digest, inventory, bindings in before:
                if (owner._metadata() != metadata or owner._canonical_state is not state or owner._inventory() != inventory
                        or tuple(_tensor_binding(value) for _name, value in owner._canonical()) != bindings
                        or not deferred and owner._digests() != digest):
                    raise RuntimeError("Basic earlier canonical owner changed in a later actual constructor callback")
            self.returned[result] = request
            self.cursor += 1; _CURSORS[self] = self.cursor
            return result
        finally: self.busy = False
    def construct(self, native_type, arguments, keywords):
        from . import model
        convs = (model.PackedAdaptiveBitConv1d, model.PackedAdaptiveBitConv2d, model.PackedAdaptiveBitConv3d,
            model.PackedAdaptiveBitConvTranspose1d, model.PackedAdaptiveBitConvTranspose2d, model.PackedAdaptiveBitConvTranspose3d)
        if native_type in convs:
            request = self._next("convolution"); index = convs.index(native_type)
            if convolution_declaration_from_constructor(request.module_path, index % 3 + 1, index >= 3, arguments, keywords) != request.declaration:
                raise ValueError("Basic whole convolution changed exact constructor geometry")
        elif native_type is model.PackedAdaptiveBitLinear:
            request = self._next("linear"); declaration = request.declaration
            values = _arguments(arguments, keywords, ("in_features", "out_features", "bias"),
                ("in_features", "out_features", "bias", "scale", "online_learning_rate"))
            if (type(values.get("in_features")) is not int or type(values.get("out_features")) is not int
                    or type(values.get("bias", False)) is not bool
                    or (values.get("in_features"), values.get("out_features"), values.get("bias", False)) !=
                        (declaration.layout.columns, declaration.layout.rows, declaration.layout.bias)):
                raise ValueError("Basic whole linear changed exact constructor geometry")
            scale = values.get("scale")
            if scale is None: scale = math.sqrt(3. / (declaration.layout.rows + declaration.layout.columns))
            if struct.pack("<e", _scale(scale)) != struct.pack("<e", declaration.shared_scale):
                raise ValueError("Basic whole linear changed canonical FP16 scale")
            # These ordinary heads pass a fixed online hint. Basic validates
            # it but adopts no legacy per-owner rate/strength buffer: the one
            # original Basic Step owns the actual update rate for all owners.
            expected_rate = 4. if request.module_path in ("decoder.action_policy.hidden", "decoder.action_policy.projection",
                "decoder.internal_action_policy.hidden", "decoder.internal_action_policy.projection") else 1.
            if type(values.get("online_learning_rate", 1.)) not in (int, float) or values.get("online_learning_rate", 1.) != expected_rate:
                raise ValueError("Basic whole linear changed its source-fixed ordinary rate hint")
        elif native_type is model.PackedAdaptiveTernaryEmbedding:
            request = self._table_request("embedding", arguments, keywords)
        elif native_type is model.RMSNorm:
            request = self._next("rms"); declaration = request.declaration
            values = _arguments(arguments, keywords, ("dimensions", "eps"), ("dimensions", "eps"))
            if (type(values.get("dimensions")) is not int or values["dimensions"] != declaration.dimensions
                    or type(values.get("eps", 1e-6)) not in (int, float) or values.get("eps", 1e-6) != declaration.eps):
                raise ValueError("Basic whole RMS changed its exact width/epsilon")
        elif native_type is model.PackedAdaptiveTernaryScalar:
            request = self._next("scalar"); declaration = request.declaration
            values = _arguments(arguments, keywords, ("base",), ("base", "digits", "digit_scale"))
            if (type(values.get("base")) not in (int, float) or values["base"] != declaration.base
                    or type(values.get("digits", 16)) is not int or values.get("digits", 16) != declaration.digits
                    or type(values.get("digit_scale", .025)) not in (int, float) or values.get("digit_scale", .025) != declaration.digit_scale):
                raise ValueError("Basic whole scalar changed its source-fixed correction recipe")
        else: raise TypeError("Basic whole constructor refuses an unplanned native learned family before allocation")
        return self._consume(request)
    def _table_request(self, kind, arguments, keywords):
        request = self._next(kind); declaration = request.declaration
        fields = ("num_embeddings", "embedding_dim", "padding_idx") if kind == "embedding" else ("rows", "dimensions")
        allowed = (*fields, "scale", "initial_level", "online_learning_rate") if kind == "embedding" else (*fields, "scale")
        values = _arguments(arguments, keywords, fields, allowed)
        if (any(type(values.get(name)) is not int for name in fields[:2])
                or (values.get(fields[0]), values.get(fields[1])) != (declaration.entries, declaration.dimensions)
                or kind == "embedding" and (values.get("padding_idx") != declaration.padding_index
                    or values.get("initial_level") != declaration.initial_level or values.get("online_learning_rate", 1.) != 1.)
                or struct.pack("<e", _scale(values.get("scale", .025 if kind == "embedding" else declaration.shared_scale))) !=
                    struct.pack("<e", declaration.shared_scale)):
            raise ValueError("Basic whole table changed exact dimensions/padding/initialization/scale")
        return request
    def construct_column_table(self, native_type, arguments, keywords):
        from .modalities import PackedTernaryTable
        if native_type is not PackedTernaryTable: raise TypeError("Basic whole column-table has another actual native class")
        return self._consume(self._table_request("column-codebook", arguments, keywords))
    def construct_temporal(self, native_type, arguments, keywords):
        from .liquid import CfCCell, LTCCell
        if native_type is LTCCell:
            request = self._next("ltc")
            if ltc_declaration_from_constructor(request.module_path, arguments, keywords) != request.declaration:
                raise ValueError("Basic whole LTC changed actual dimensions/solver configuration")
        elif native_type is CfCCell:
            request = self._next("cfc")
            values = _arguments(arguments, keywords, ("input_size", "hidden_size"), ("input_size", "hidden_size"))
            if any(type(values.get(name)) is not int for name in ("input_size", "hidden_size")) or BasicCfCDeclaration(
                    request.module_path, values["input_size"], values["hidden_size"]) != request.declaration:
                raise ValueError("Basic whole CfC changed actual dimensions")
        else: raise TypeError("Basic whole temporal constructor has another actual native class")
        return self._consume(request)
    def construct_router(self, native_type, arguments, keywords):
        from .spiking import AssociativeSpikingRouter
        if native_type is not AssociativeSpikingRouter: raise TypeError("Basic whole router has another actual native class")
        request = self._next("router"); declaration = request.declaration
        fields = ("idea_dim", "neurons", "leak", "threshold", "learning_rate", "tau_pre", "tau_post", "a_plus", "a_minus", "metaplasticity_rate")
        values = _arguments(arguments, keywords, fields, fields)
        defaults = (.88, .55, .035, 8., 8., 1., 1.05, 0.)
        actual = tuple(values.get(name, default) for name, default in zip(fields[2:], defaults))
        if (any(type(values.get(name)) is not int for name in fields[:2])
                or (values["idea_dim"], values["neurons"]) != (declaration.idea_dim, declaration.neurons)
                or any(type(value) not in (int, float) for value in actual)
                or actual != (*tuple(declaration)[3:], 0.)):
            raise ValueError("Basic whole router changed original LIF/trace recipe or introduced metaplastic contacts")
        return self._consume(request)
    def initialize_fresh_projection(self, view, *, level):
        self.require(); request = self.returned.get(view)
        if request is None or request.initial_level is None or type(level) is not int or level != request.initial_level:
            raise TypeError("Basic initializer may only verify its actual source-born fixed recipe")
        # No mutation, no RNG rebasing and no decoded learned master.
        from .basic_packed_owner import BasicPackedOwner
        if type(view) is BasicPackedOwner and view._digests() != view._canonical_digest:
            raise RuntimeError("Basic source-born initialized owner changed before constructor completion")


def _dynamic_control(name):
    if name.startswith("decoder.blocks.") and name.endswith((".attention.rotary.cos", ".attention.rotary.sin")):
        return "derived-rope-cache"
    if name in ("decoder.tool_route_head.route_keys", "decoder.tool_route_head.route_features", "decoder.tool_route_head.experience_event_keys",
            "decoder.action_argument_head.route_keys", "decoder.action_argument_head.grounded_route_updates"):
        return "typed-route-control"
    if name.startswith(("router.population.", "router.synapses.")) or name in ("router.active_prefix_neurons", "router.region_ends"):
        return "verified-router-activity"
    return None


def _tree_record(roots):
    from .basic_packed_owner import BasicPackedOwner
    records, seen = [], set()
    stack = list(reversed(tuple(roots.items())))
    while stack:
        name, module = stack.pop()
        if id(module) in seen: raise TypeError("Basic actual six-root constructor produced a module alias/cycle")
        seen.add(id(module))
        dynamic_blocks = name == "router.synapses.blocks"
        children = () if dynamic_blocks else tuple((key, weakref.ref(child)) for key, child in module._modules.items() if child is not None)
        records.append((name, weakref.ref(module), type(module), id(module._modules), id(module._buffers), id(module._parameters),
            children, "verified-router-blocks" if dynamic_blocks else tuple(module._modules),
            tuple(module._parameters), frozenset(module._non_persistent_buffers_set),
            () if type(module) is BasicPackedOwner else tuple((key, _dynamic_control(name + "." + key) or
                (None if value is None else (id(value), weakref.ref(value)))) for key, value in module._buffers.items())))
        if not dynamic_blocks:
            stack.extend((name + "." + key, child) for key, child in reversed(tuple(module._modules.items())) if child is not None)
    return tuple(records)


def _build_roots(plan, domain):
    from .basic_native_factory import basic_brain_binding, _BIRTH
    from .native_projection_construction import native_projection_construction
    from .native_core_paging import current_native_core_pager
    import torch
    from .model import OmniDecoder, PackedAdaptiveBitLinear
    from .modalities import ModalityHub
    from .spiking import AssociativeSpikingRouter
    from .liquid import LiquidController
    require_basic_brain_plan(plan); brain, original_plan = basic_brain_binding(domain)
    deferred = _restore_constructor_source(domain) is not None
    previous = _PLAN_DOMAINS.get(plan)
    if (original_plan is not plan or _BIRTH.get() is not domain or not domain._busy or _BUILD.get() is not None
            or domain._phase not in ("birthing", "deferred") or current_native_core_pager() is not domain.pager
            or previous is not None and previous() is not domain or domain in _ROOT_RECEIPTS or domain in _PENDING_ROOTS):
        raise TypeError("Basic roots require their actual once-only same-domain constructor")
    _PLAN_DOMAINS[plan] = weakref.ref(domain)
    roots = {}; _PENDING_ROOTS[domain] = roots  # Real pre-return custody, including failure prefixes.
    backend = _BasicBrainConstructor(_KEY, domain, plan); token = _BUILD.set(backend); config = plan.config
    try:
        with native_projection_construction(backend):
            backend.require(); roots["decoder"] = OmniDecoder(config)
            roots["memory_bridge"] = PackedAdaptiveBitLinear(config.vsa_dim, config.idea_dim, bias=True)
            roots["idea_adapter"] = torch.nn.Sequential(PackedAdaptiveBitLinear(config.idea_dim, 2 * config.idea_dim, bias=True),
                torch.nn.SiLU(), PackedAdaptiveBitLinear(2 * config.idea_dim, config.idea_dim, bias=True))
            roots["router"] = AssociativeSpikingRouter(config.idea_dim, config.router_neurons, leak=config.membrane_leak,
                threshold=config.firing_threshold, learning_rate=config.stdp_learning_rate, tau_pre=config.stdp_tau_pre,
                tau_post=config.stdp_tau_post, a_plus=config.stdp_a_plus, a_minus=config.stdp_a_minus, metaplasticity_rate=0.)
            roots["liquid"] = LiquidController(config.idea_dim, mode=config.liquid_mode, solver_steps=config.liquid_steps)
            roots["modalities"] = ModalityHub(config)
            backend.require()
            if backend.cursor != len(plan.requests): raise TypeError("Basic actual roots omitted original constructor requests")
            for module in roots.values(): module.eval()
            if tuple(roots) != BASIC_ROOT_NAMES: raise TypeError("Basic actual constructor changed its six-root order")
            if len(domain._children) != len(plan.owner_declarations): raise TypeError("Basic actual roots contain missing/additional learned owners")
            for owner, declaration in zip(domain._children, plan.owner_declarations):
                if (owner.owner_id != declaration.qualified_name or owner.layout is not declaration.layout
                        or deferred and (not owner._native_loading_checkpoint or owner._load_verified)
                        or not deferred and owner._digests() != owner._canonical_digest):
                    raise RuntimeError("Basic completed root owner differs from its actual source-born plan")
            from .basic_brain_controls import register_basic_brain_control_roots
            register_basic_brain_control_roots(domain, roots)
            from .basic_brain_growth import register_basic_brain_growth
            register_basic_brain_growth(domain, roots["decoder"], plan)
            _ROOT_RECEIPTS[domain] = weakref.ref(plan), weakref.ref(brain), tuple((name, weakref.ref(root)) for name, root in roots.items()), _tree_record(roots)
            return roots
    finally:
        backend.closed = True; _BUILD.reset(token)
        _BACKEND_ORIGINS.pop(backend, None); _CURSORS.pop(backend, None)


def require_basic_brain_forest(domain):
    """Exact actual six-root identity/geometry, never a coverage JSON flag."""
    from .basic_native_factory import basic_brain_binding
    from .basic_packed_owner import BasicPackedOwner
    from .basic_router import require_basic_router_view
    import torch
    brain, plan = basic_brain_binding(domain); require_basic_brain_plan(plan)
    if type(plan)is not BasicBrainPlan:
        from .basic_connected_plan import require_basic_connected_forest
        return require_basic_connected_forest(domain)
    original = _ROOT_RECEIPTS.get(domain)
    if original is None or original[0]() is not plan or original[1]() is not brain:
        raise TypeError("Basic domain has no actual completed six-root constructor receipt")
    from .basic_brain_controls import require_basic_brain_control_fields
    require_basic_brain_control_fields(domain)
    roots = {name: reference() for name, reference in original[2]}
    from .basic_brain_growth import require_basic_brain_growth_forest, basic_brain_growth_buffers
    tree = require_basic_brain_growth_forest(domain, roots, original[3])
    router_origin = require_basic_router_view(roots["router"])
    keys = tuple(domain._root._modules)
    if keys == (*BASIC_ROOT_NAMES, "memory"):
        from .basic_substrate import basic_substrate_for_domain, basic_substrate_module_root
        memory = basic_substrate_for_domain(domain)
        if memory is None or domain._root._modules["memory"] is not basic_substrate_module_root(memory):
            raise TypeError("Basic outside-six-root memory namespace lacks its actual private constructor")
    elif keys != BASIC_ROOT_NAMES:
        raise TypeError("Basic actual forest acquired an undeclared module root")
    if (tuple(roots) != BASIC_ROOT_NAMES or any(root is None or brain.__dict__.get(name) is not root
            or domain._root._modules.get(name) is not root for name, root in roots.items())
            ):
        raise RuntimeError("Basic actual six-root fields/module/buffer dictionaries changed")
    buffers = {}
    for name, _reference, kind, *_rest in tree:
        module = _reference()
        if any(value is not None for value in module._parameters.values()):
            raise TypeError("Basic six-root tree acquired a floating learned Parameter")
        if kind is not BasicPackedOwner:
            for key, value in module._buffers.items():
                if value is not None: buffers[name + "." + key] = value
    expected_buffers = plan.nonweight_buffers + basic_brain_growth_buffers(domain)
    if set(buffers) != {item.qualified_name for item in expected_buffers}:
        raise TypeError("Basic six-root nonweight controls differ from the source-fixed closed inventory")
    for item in expected_buffers:
        value = buffers[item.qualified_name]
        dynamic = _dynamic_control(item.qualified_name)
        shape = tuple(value.shape) if type(value) is torch.Tensor else ()
        geometry = (len(shape) == len(item.shape) and shape[1:] == item.shape[1:] and all(type(n) is int and n >= 0 for n in shape)) if dynamic else shape == item.shape
        if dynamic == "verified-router-activity":
            geometry = router_origin.activity.values.get(item.qualified_name[len("router."):]) is value
        if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.requires_grad
                or str(value.dtype) != {"U8": "torch.uint8", "F32": "torch.float32", "I64": "torch.int64"}[item.dtype]
                or not geometry):
            raise TypeError("Basic actual nonweight buffer changed its typed constructor geometry")
        _safe(value.numel() * value.element_size())
    if buffers["decoder.tool_route_head.route_keys"].shape[0] != buffers["decoder.tool_route_head.route_features"].shape[0]:
        raise TypeError("Basic actual route identity/features control rows diverged")
    if buffers["decoder.action_argument_head.route_keys"].shape[0] != buffers["decoder.action_argument_head.grounded_route_updates"].shape[0]:
        raise TypeError("Basic actual argument route/control rows diverged")
    return roots


def require_basic_brain_runtime(domain):
    """Full ownership requires the actual OUTSIDE-six-root plain memory too."""
    from .basic_native_factory import basic_brain_binding
    from .basic_substrate import require_basic_substrate
    brain, plan = basic_brain_binding(domain); require_basic_brain_forest(domain)
    if type(plan)is not BasicBrainPlan:
        from .basic_connected_factory import require_basic_connected_runtime
        return require_basic_connected_runtime(domain)
    require_basic_substrate(brain.__dict__.get("memory"), domain)
    if (brain.__dict__.get("_basic_native_domain") is not domain or brain.resource_policy is not domain.policy
            or brain.core_pager is not domain.pager or domain._working_pager is not brain.working_attention_pager):
        raise TypeError("Basic actual Brain runtime changed its original domain/policy/pager/activity owner")
    domain._require_rng()
    return domain


def bind_private_basic_brain_forest(namespace, private):
    """The genuine issued COW namespace borrows the SAME six module roots.

    This is not a second Brain/model or a public copied coverage grant. Only
    the existing pre-admitted namespace may issue its private runtime receipt;
    its explicit typed controls/page participants have already rebound their
    values before the private domain's first inventory check.
    """
    from .basic_training_namespace import require_basic_namespace_preparation, require_basic_namespace_tree
    from .basic_native_factory import basic_brain_binding
    require_basic_namespace_preparation(namespace)
    require_basic_namespace_tree(namespace, private)
    source = namespace.original
    brain, plan = basic_brain_binding(source)
    if type(plan)is not BasicBrainPlan:
        from .basic_connected_plan import bind_private_basic_connected_forest
        return bind_private_basic_connected_forest(namespace,private)
    private_brain, private_plan = basic_brain_binding(private)
    original = _ROOT_RECEIPTS.get(source)
    if (namespace.private_domain is not private or private._namespace is not namespace
            or private_brain is not brain or private_plan is not plan or original is None
            or original[0]() is not plan or original[1]() is not brain or private in _ROOT_RECEIPTS
            or private.policy is not source.policy or private.pager is not namespace.pager
            or private._working_pager is not namespace.working):
        raise TypeError("Basic private forest lacks its actual original namespace/borrowed-root issuance")
    roots = {name: reference() for name, reference in original[2]}
    if any(root is None or brain.__dict__.get(name) is not root or private._root._modules.get(name) is not root
            for name, root in roots.items()):
        raise TypeError("Basic private forest cannot substitute another model/root")
    from .basic_brain_growth import prepare_basic_brain_growth_namespace, basic_brain_growth_born_tree
    prepare_basic_brain_growth_namespace(namespace, private)
    _ROOT_RECEIPTS[private] = weakref.ref(plan), weakref.ref(brain), original[2], basic_brain_growth_born_tree(private, _tree_record(roots))
    return private


def seal_basic_brain_birth(domain):
    """Actual constructor-success hook, not a saved verification setting.

    The enclosing real AdaptiveBrain.__init__ wrapper invokes this only after
    its complete source body returns. Operational settings may change later;
    the original plan/owner geometry is never recomputed from that mutation.
    """
    from .basic_native_factory import basic_brain_binding
    _brain, plan = basic_brain_binding(domain)
    require_basic_brain_runtime(domain)
    if plan not in _BORN_PLANS and _config_stamp(plan.config) != _PLAN_ORIGINS[plan][1]:
        raise RuntimeError("Basic complete birth changed its original constructor config")
    _BORN_PLANS.add(plan)
    from .basic_origin import capture_basic_birth
    capture_basic_birth(_brain, domain)
    return domain


def seal_basic_brain_restore(domain, actual_source):
    """Seal only the genuine loader's complete canonical/control readback.

    No saved flag or phase value grants this boundary. Current operational
    context is applied only AFTER that original learned birth recipe seals.
    """
    from .basic_native_factory import basic_brain_binding
    from .basic_brain_restore import require_basic_brain_restore_source
    require_basic_brain_restore_source(actual_source, domain)
    brain, plan = basic_brain_binding(domain)
    original = _RESTORE_PLANS.get(plan)
    if (original is None or original[0]() is not brain.config
            or _config_stamp(brain.config) != original[1] or plan.config is brain.config):
        raise TypeError("Basic restore lost its original separate born/current config binding")
    require_basic_brain_runtime(domain)
    if _config_stamp(plan.config) != _PLAN_ORIGINS[plan][1]:
        raise RuntimeError("Basic restore changed its original born constructor recipe")
    _BORN_PLANS.add(plan)
    # configure_max_seq_len is the existing admitted Basic-only derived RoPE
    # caller. It may trim a cache, never rebuild learned owners/workspace.
    for block in brain.decoder.blocks:
        block.attention.rotary.configure_max_seq_len(brain.config.max_seq_len)
    require_basic_brain_runtime(domain)
    return domain


def retire_basic_brain_forest(domain):
    """Cleanup-only exact constructor custody after all own canonical ACKs."""
    from .basic_native_factory import _BRAIN_PLANS
    info=_BRAIN_PLANS.get(domain)
    if info is not None and type(info[0])is not BasicBrainPlan:
        from .basic_connected_plan import retire_basic_connected_forest
        return retire_basic_connected_forest(domain)
    from .basic_native_factory import basic_brain_binding
    brain, _plan = basic_brain_binding(domain)
    if (domain._phase != "closing" or threading.get_ident() != domain._thread
            or any(not owner._closed for owner in domain._children)):
        raise RuntimeError("Basic root metadata retires only after original canonical close ACKs")
    from .basic_brain_growth import retire_basic_brain_growth
    retire_basic_brain_growth(domain)
    original = _ROOT_RECEIPTS.get(domain)
    roots = _PENDING_ROOTS.get(domain, {}) if original is None else {name: ref() for name, ref in original[2]}
    for name, module in roots.items():
        if brain.__dict__.get(name) is module: brain.__dict__[name] = None
    _PENDING_ROOTS.pop(domain, None); _ROOT_RECEIPTS.pop(domain, None)


def construct_basic_brain_modules(brain, *, loading_checkpoint=False, kernel_directory=None):
    """Called only by the actual Basic branch of AdaptiveBrain.__init__."""
    from .brain import AdaptiveBrain
    from .basic_native_factory import BasicNativeDomain
    if type(brain) is not AdaptiveBrain or loading_checkpoint:
        raise TypeError("fresh Basic six-root birth cannot masquerade as a deferred full restore")
    if brain.device.type != "cpu": raise RuntimeError("Basic native full device activity remains CPU-only")
    plan = build_basic_brain_plan(brain.config)
    from .basic_native_architecture import _exact
    descriptor = selected_basic_descriptor(brain.config)
    if descriptor is None or not _exact(basic_brain_plan_record(plan), descriptor["constructorPlan"]):
        raise ValueError("Fresh Basic construction must match its actual selected born recipe before admission")
    domain = BasicNativeDomain.brain_domain(brain.resource_policy, brain.core_pager, plan,
        seed=plan.seed, actual_brain=brain, kernel_directory=kernel_directory)
    brain.__dict__["_basic_native_domain"] = domain
    from .basic_router_activity import basic_router_state_view
    brain.router_state_pager = basic_router_state_view(domain, brain.router)
    return domain


def selected_basic_descriptor(config):
    """Architecture choice is independent of the resource hardware preset.

    OmniConfig.validate owns descriptor validation/readiness before this
    selector is reached. Merely selecting it mints no plan/domain/coverage.
    """
    value = config.native_architecture
    if type(value)is dict and type(value.get("formatVersion"))is int and value["formatVersion"]==7:
        from .basic_connected_layout import validate_basic_connected_architecture
        return validate_basic_connected_architecture(value)
    if type(value) is not dict or value.get("formatVersion") != 6: return None
    if value.get("runtimeProfile") != BASIC_RUNTIME_PROFILE:
        raise ValueError("Basic architecture version6 has another runtime profile")
    return value


# Closed named common joins; no configurable callback/protocol dispatch.
from .basic_brain_controls import (require_basic_brain_control_quiescence, basic_brain_projection_entry,
    basic_brain_control_output_pending, prepare_basic_brain_control_namespace, retire_basic_brain_control_namespace,
    retire_basic_brain_controls, basic_brain_control_namespace_originals, require_basic_brain_control_namespace,
    finish_basic_brain_control_namespace, require_basic_brain_control_namespace_quiescence,
    prepare_basic_brain_restore_controls)


__all__ = ["BASIC_ROOT_NAMES", "BASIC_BRAIN_PLAN_FORMAT", "BASIC_BRAIN_PLAN_VERSION", "BASIC_RUNTIME_PROFILE",
    "BasicBrainPlan", "BasicBrainRequest", "BasicBrainOwnerRecipe", "build_basic_brain_plan", "require_basic_brain_plan",
    "basic_brain_plan_record", "construct_basic_brain_modules", "selected_basic_descriptor", "require_basic_brain_forest",
    "require_basic_brain_runtime", "seal_basic_brain_birth", "bind_private_basic_brain_forest",
    "build_basic_brain_restore_plan", "seal_basic_brain_restore", "prepare_basic_brain_restore_controls"]
