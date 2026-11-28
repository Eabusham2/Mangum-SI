"""Bind Mini factor/vector owners to the existing vision, audio and video graph."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import struct
import hashlib
import math
import threading
import weakref

import torch

from .basic_brain_factory import BasicBrainPlan, _arguments, basic_brain_plan_record, require_basic_brain_plan
from .basic_convolution_layout import convolution_declaration_from_constructor, validate_convolution_declaration
from .basic_table_layout import validate_table_declaration
from .mini_checkpoint_context import mini_checkpoint_active
from .mini_native_decoder import _MiniDecoderFactory, _half
from .mini_native_linear import _mini_matrix_layouts
from .native_core_paging import NativeCorePager, current_native_core_pager
from .native_projection_construction import native_projection_construction
from .offload import ResourcePolicy


_ISSUED = weakref.WeakKeyDictionary()
_TRIAL = ContextVar("omni_mini_media_trial", default=None)


class _MiniModalityFactory(_MiniDecoderFactory):
    def construct_column_table(self, native_type, arguments, keywords):
        return self.construct(native_type, arguments, keywords)

    def require_column(self, view):
        if (self.closed or self.busy or self.failed or current_native_core_pager() is not self.pager
                or not self.result or self.result[-1][1] is not view):
            raise RuntimeError("Mini column table did not come from the active modality constructor")

    def _leaf(self, native_type, request, recipe, arguments, keywords):
        from . import modalities, model

        path = request.module_path.removeprefix("modalities.")
        if request.kind == "linear" and native_type is model.PackedAdaptiveBitLinear:
            view = self._construct(request, recipe, arguments, keywords)
            owned = (view.owner,)
        elif request.kind == "column-codebook" and native_type is modalities.PackedTernaryTable:
            from .mini_native_tables import MiniNativeColumnCodebook

            values = _arguments(arguments, keywords, ("rows", "dimensions"), ("rows", "dimensions", "scale"))
            declaration = request.declaration
            name, _, scale = validate_table_declaration(declaration)
            if (type(values.get("rows")) is not int or type(values.get("dimensions")) is not int
                    or (values["rows"], values["dimensions"]) != (declaration.entries, declaration.dimensions)
                    or not _half(values.get("scale"), scale)):
                raise ValueError("Mini media table changed planned dimensions or initialization")
            view = MiniNativeColumnCodebook(self._matrix_owner(self.records[name]), declaration)
            owned = (view.owner,)
        elif request.kind == "convolution":
            from .mini_native_convolution import MiniNativeConvolution
            from .mini_paged_vector import MiniPagedVector

            classes = (model.PackedAdaptiveBitConv1d, model.PackedAdaptiveBitConv2d, model.PackedAdaptiveBitConv3d,
                       model.PackedAdaptiveBitConvTranspose1d, model.PackedAdaptiveBitConvTranspose2d,
                       model.PackedAdaptiveBitConvTranspose3d)
            if not any(native_type is item for item in classes):
                raise ValueError("Mini media convolution requires the exact planned native class")
            index = classes.index(native_type)
            declaration = convolution_declaration_from_constructor(request.module_path, index % 3 + 1,
                                                                       index >= 3, arguments, keywords)
            if declaration != request.declaration:
                raise ValueError("Mini media convolution changed planned geometry")
            name, _, _ = validate_convolution_declaration(declaration)
            matrix = self._matrix_owner(self.records[name])
            if declaration.bias:
                bias = self.records[declaration.bias_owner_name]
                scale = struct.unpack("<e", struct.pack("<H", bias["scaleBits"]))[0]
                level = bias["weightInitialLevel"]
                if type(level) is not int:
                    raise ValueError("Mini media convolution bias needs its fixed Basic birth level")
                if mini_checkpoint_active(self.pager):
                    bias_owner = MiniPagedVector._allocate_for_restore(self.pager, name=declaration.bias_owner_name,
                                                                       length=declaration.out_channels)
                else:
                    bias_owner = MiniPagedVector(self.pager, name=declaration.bias_owner_name,
                                                 initial=(level * scale,) * declaration.out_channels)
            else:
                bias_owner = None
            view = MiniNativeConvolution(matrix, declaration, bias_owner)
            owned = (matrix,) if bias_owner is None else (matrix, bias_owner)
        else:
            raise ValueError("Mini modalities encountered a different planned learned operator")
        self.result.append((path, view, owned))
        return view


def _owners(hub, weights, views, expected):
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector
    from .modalities import ModalityHub

    owners = tuple(owner for _, _, owned in views for owner in owned)
    members = set(hub.modules())
    if (type(hub) is not ModalityHub or tuple(hub.parameters()) or len(set(owners)) != len(owners)
            or set(owners) != {item for item in members if item in weights._owners}
            or frozenset(owner._name for owner in owners) != expected
            or any(hub.get_submodule(path) is not view or view.owner is not owned[0] or
                   (len(owned) == 2 and view.bias_owner is not owned[1]) for path, view, owned in views)
            or any(type(owner) not in (MiniPagedProjection, MiniPagedVector)
                   or weights._owners[owner].name != owner._name for owner in owners)):
        raise RuntimeError("Mini media learned owner closure differs from the actual source graph")
    return owners


def construct_mini_modalities(plan, weights, *, _matrix_layouts=None):
    """Construct the actual modality hub with its complete Mini owner stock."""
    from .modalities import ModalityHub

    if (type(plan) is not BasicBrainPlan or type(weights) is not NativeCorePager
            or current_native_core_pager() is not None or type(weights.shared_resource_policy) is not ResourcePolicy):
        raise TypeError("Mini modality construction needs the exact trusted plan and native pager")
    require_basic_brain_plan(plan)
    records = {item["qualifiedName"]: item for item in basic_brain_plan_record(plan)["owners"]
               if item["qualifiedName"].startswith("modalities.")}
    requests = tuple(item for item in plan.requests if item.module_path.startswith("modalities."))
    layouts = _mini_matrix_layouts(plan, _matrix_layouts)
    factory = _MiniModalityFactory(plan, weights, tuple((item, records.get(item.module_path)) for item in requests), records, layouts.owners)
    if not weights._lock.acquire(blocking=False):
        raise RuntimeError("Mini modalities require exclusive pager construction")
    try:
        if any(entry.name in records for entry in weights._owners.values()):
            raise ValueError("Mini modalities cannot replace an existing owner graph")
        with weights.construction(from_checkpoint=mini_checkpoint_active(weights)), native_projection_construction(factory), torch.device("cpu"):
            hub = ModalityHub(plan.config).eval()
            if factory.failed or factory.cursor != len(factory.queue):
                raise RuntimeError("Mini modality construction did not consume its planned owner queue")
            binding = (weights, tuple(factory.result), frozenset(records))
            _owners(hub, *binding)
        _ISSUED[hub] = binding
        return hub
    finally:
        factory.closed = True
        weights._lock.release()


def mini_modality_owners(hub):
    binding = _ISSUED.get(hub)
    if binding is None:
        raise ValueError("No trusted Mini modality binding for this hub")
    with binding[0]._lock:
        return _owners(hub, *binding)


@contextmanager
def mini_modality_learning(hub, *, seed, expected_revisions):
    """One source-scoped trial; no media draw consumes the process RNG."""
    owners = mini_modality_owners(hub)
    if type(expected_revisions) is not tuple or len(expected_revisions) != len(owners):
        raise ValueError("Mini media learning needs an exact private trial and owner revision census")
    with _mini_modality_trial(hub, tuple(zip(owners, expected_revisions, strict=True)), seed) as updates:
        yield updates


@contextmanager
def _mini_modality_trial(hub, revisions, seed):
    from .mini_native_linear import mini_owner_learning

    if type(seed) is not int or not 0 <= seed < (1 << 64) or _TRIAL.get() is not None:
        raise ValueError("Mini media learning needs an exact private trial and owner revision census")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with mini_owner_learning(_ISSUED[hub][0], revisions) as updates:
        token = _TRIAL.set((hub, generator, threading.get_ident()))
        try:
            yield updates
        finally:
            _TRIAL.reset(token)


@contextmanager
def mini_media_training_step(brain, target, *, fingerprint, kind, window, step, require_source):
    """Run the existing file objective against only its real LittleBit owners."""
    from .mini_native_host import MiniNativeHost

    host = brain._mini_native_host
    hub, working = brain.modalities, brain.working_attention_pager
    if (type(host) is not MiniNativeHost or host.forest.modalities is not hub
            or host.forest.decoder.working_attention_pager is not working
            or kind not in {"image", "audio", "video"} or type(target) is not torch.Tensor
            or target.device.type != "cpu" or target.dtype != torch.float32
            or type(window) is not int or window < 1 or type(step) is not int or step < 0):
        raise ValueError("Mini media step needs its original native host and real decoded source window")
    config = brain.config
    families = ("image", "vision") if kind == "image" else (kind,)
    prefixes = tuple(f"modalities.{family}." for family in families if getattr(config, f"{family}_enabled"))
    owners = tuple(owner for owner in mini_modality_owners(hub)
                   if owner._name == "modalities.imagination_selector" or owner._name.startswith(prefixes))
    rate, clip = config.learning_rate, config.grad_clip
    if not prefixes or not owners or not all(map(math.isfinite, (rate, clip))) or rate <= 0 or clip <= 0:
        raise ValueError("Mini media needs enabled native codec owners and valid learning settings")
    require_source()
    seed = int.from_bytes(hashlib.sha256(f"{fingerprint}:{kind}:{window}:{step}".encode()).digest()[:8], "big")
    revisions = tuple((owner, owner.revision) for owner in owners)
    with torch.inference_mode(False), torch.enable_grad(), _mini_modality_trial(hub, revisions, seed) as updates:
        with working.activate(), working.saved_activation_hooks():
            yield
        require_source()
        gradients = []
        for update in updates:
            state = update.training_state
            parameters = (state,) if type(state) is torch.Tensor else tuple(state.parameters())
            gradients.append((update, tuple(parameter for parameter in parameters if parameter.grad is not None)))
        torch.nn.utils.clip_grad_norm_((parameter for _, group in gradients for parameter in group),
                                      float(clip), error_if_nonfinite=True)
        with torch.no_grad():
            for update, group in gradients:
                if not any(torch.count_nonzero(parameter.grad) for parameter in group):
                    continue
                for parameter in group:
                    parameter.add_(parameter.grad, alpha=-float(rate))
                update.publish()
        require_source()


def mini_media_view_noise(hub, reference):
    """Contrastive augmentation belongs to the file's private native trial."""
    from .mini_native_linear import mini_training_binding

    trial = _TRIAL.get()
    binding = mini_training_binding(hub.vision.projection)
    if trial is None or trial[0] is not hub or trial[2] != threading.get_ident() or binding is None:
        raise RuntimeError("Mini image augmentation needs its source-owned training trial")
    binding[1].enter_context(_ISSUED[hub][0].shared_resource_policy.reserve_ram(
        4096 + reference.numel() * 8, "Mini image view randomness"))
    return torch.randn(reference.shape, dtype=reference.dtype, device="cpu", generator=trial[1])


def mini_media_random(component, reference, *, integer_high=None):
    """Draw only for a live Mini media step using that step's owned source."""
    from .mini_native_linear import MiniNativeLinear, mini_training_binding

    projection = component.encoder_projection
    if type(projection) is not MiniNativeLinear:
        return NotImplemented
    binding = mini_training_binding(projection)
    trial = _TRIAL.get()
    if trial is None:
        from .mini_connected_file_media import joined_mini_media_random
        draw = joined_mini_media_random(component, reference, integer_high=integer_high)
        if draw is not NotImplemented:
            return draw
    if (trial is None or binding is None or trial[2] != threading.get_ident()
            or not any(component is value for value in (trial[0].image, trial[0].audio, trial[0].video))):
        raise RuntimeError("Mini media draws require the active modality learning trial")
    if type(reference) is not torch.Tensor or reference.device.type != "cpu" or not reference.ndim:
        raise ValueError("Mini media randomness needs dense CPU activity")
    samples = reference.numel() if integer_high is None else reference.shape[0]
    binding[1].enter_context(projection._pager.shared_resource_policy.reserve_ram(
        4096 + samples * 8, "Mini private media randomness"))
    if integer_high is None:
        return torch.randn(tuple(reference.shape), device="cpu", dtype=reference.dtype, generator=trial[1])
    return torch.randint(0, integer_high, (samples,), device="cpu", generator=trial[1])
