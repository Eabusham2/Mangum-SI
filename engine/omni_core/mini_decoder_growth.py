"""Append native LittleBit decoder owners on the original Mini pager."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re
import struct

import torch

from .basic_brain_factory import _stream_record
from .mini_expert_growth_layout import (MiniDepthCohort, MiniExpertCohort, declare_mini_depth_cohort,
    declare_mini_expert_cohort, mini_expert_cohorts_from_names)
from .mini_native_decoder import _ISSUED, _MiniDecoderFactory, _require_decoder_binding
from .mini_native_linear import _LEARNING
from .mini_paged_owner import MiniPagedProjection, _MASTERS, _WEIGHTS
from .mini_paged_vector import MiniPagedVector, _VALUES
from .native_core_paging import current_native_core_pager
from .native_projection_construction import native_projection_construction


@dataclass(frozen=True, slots=True)
class _ExpertAttachment:
    cohort: MiniExpertCohort
    expert: torch.nn.Module
    route: torch.nn.Module
    views: tuple


@dataclass(frozen=True, slots=True)
class _DepthAttachment:
    cohort: MiniDepthCohort
    block: torch.nn.Module
    views: tuple


def _recipe_records(cohort):
    records = {}
    for row in cohort.owners:
        recipe = row.recipe
        declaration, layout = recipe.declaration, recipe.declaration.layout
        name = declaration.qualified_name
        records[name] = {"qualifiedName": name, "rows": layout.rows, "columns": layout.columns,
            "bias": layout.bias, "scaleBits": struct.unpack("<H", struct.pack("<e", declaration.shared_scale))[0],
            "weightInitialLevel": recipe.weight_initial_level, "biasInitialLevel": recipe.bias_initial_level,
            "weights": _stream_record(layout.weights), "biasStream": None}
    return records


class _ExpertFactory(_MiniDecoderFactory):
    def __init__(self, binding, cohort, prototype):
        records = _recipe_records(cohort)
        super().__init__(binding.plan, binding.weights,
            tuple((row.request, records[row.recipe.declaration.qualified_name]) for row in cohort.owners), records,
            {row.recipe.declaration.qualified_name: row.layout for row in cohort.owners if row.layout is not None})
        self.route_name = cohort.owners[-1].recipe.declaration.qualified_name
        self.prototype = prototype

    def _matrix_owner(self, recipe, *, padding_idx=None):
        if recipe["qualifiedName"] != self.route_name or self._deferred():
            return super()._matrix_owner(recipe, padding_idx=padding_idx)
        from .mini_littlebit_learning import MiniQATLinear, MiniQATPath
        from .mini_littlebit_state import freeze_mini_training_state

        layout = self.layouts[self.route_name]
        scale = struct.unpack("<e", struct.pack("<H", recipe["scaleBits"]))[0]
        if layout.ranks != (1,) or layout.rows != 1 or recipe["bias"] or self.prototype is None or padding_idx is not None:
            raise ValueError("Mini expert route lost the exact rank-one prototype geometry")
        levels = torch.where(self.prototype.abs() >= self.prototype.abs().mean() * .5,
                             self.prototype.sign(), torch.zeros_like(self.prototype))
        # Exactly the ordinary route's +scale/0/-scale coefficients, not a
        # dense projection or lookup. FP16 G represents the zero locations.
        one = torch.ones(1, dtype=torch.float32, device="cpu")
        state = MiniQATLinear(MiniQATPath(one, levels.abs() * scale, one, one.reshape(1, 1), levels.reshape(1, -1)))
        streams = freeze_mini_training_state(layout, state)
        return MiniPagedProjection(self.pager, name=self.route_name, layout=layout, streams=streams)


def mini_expert_attachments(decoder):
    """Return only actually issued appended cohorts on the present pager."""
    binding = _ISSUED.get(decoder)
    if binding is None:
        return ()
    with binding.weights._lock:
        _require_decoder_binding(decoder, binding)
        return binding.expert_growth


def _require_quiescent(decoder, binding):
    _require_decoder_binding(decoder, binding)
    if (current_native_core_pager() is not None or _LEARNING.get() is not None or binding.weights._closed
            or any(entry.pins or getattr(owner, "_active_update", None) is not None
                   for owner, entry in binding.weights._owners.items())):
        raise RuntimeError("Mini decoder growth requires quiescent original owners")


def _append_depth(decoder, binding, cohort, *, deferred=False, before_publish=None):
    from .model import DecoderBlock

    _require_quiescent(decoder, binding)
    existing = {entry.name for entry in binding.weights._owners.values()}
    if (type(cohort) is not MiniDepthCohort or _ISSUED.get(decoder) is not binding
            or cohort.index != len(decoder.blocks) or cohort.birth_plan_sha256 != binding.plan_hash
            or cohort.runtime_profile != binding.runtime_profile
            or any(row.recipe.declaration.qualified_name in existing for row in cohort.owners)):
        raise ValueError("Mini depth append lost its original frontier or owner recipe")
    records = _recipe_records(cohort)
    factory = _MiniDecoderFactory(binding.plan, binding.weights,
        tuple((row.request, records[row.recipe.declaration.qualified_name]) for row in cohort.owners), records,
        {row.recipe.declaration.qualified_name: row.layout for row in cohort.owners if row.layout is not None},
        checkpoint=True if deferred else None)
    try:
        with (binding.weights.construction(from_checkpoint=deferred), native_projection_construction(factory),
              torch.inference_mode(False), torch.no_grad(), torch.device("cpu")):
            block = DecoderBlock(decoder.config).eval()
            factory.require_plain_end(binding.plan.config.d_model)
            views = tuple(factory.result)
            if tuple(owner._name for _, _, owner in views) != tuple(row.recipe.declaration.qualified_name for row in cohort.owners):
                raise RuntimeError("Mini depth constructor did not close its exact six-owner block")
            attachment = _DepthAttachment(cohort, block, views)
            expanded = replace(binding, views=binding.views + views, depth_growth=binding.depth_growth + (attachment,))
            if before_publish is not None:
                before_publish()
            decoder.blocks.append(block)
            _require_decoder_binding(decoder, expanded)
            _ISSUED[decoder] = expanded
    except BaseException:
        if len(decoder.blocks) == cohort.index + 1:
            del decoder.blocks[-1]
        _ISSUED[decoder] = binding
        raise
    finally:
        factory.closed = True


def _grow_mini_host_depth(brain, host, add_layers, *, boundary):
    """Append only within the mounted host and the existing RCC growth guard."""
    from .basic_ternary_layout import MAX_SAFE_INTEGER
    from .brain import AdaptiveBrain
    from .mini_native_host import MiniNativeHost
    from .mini_projection_birth import MiniProjectionBirthRecipe, projection_birth_memory

    if (type(brain) is not AdaptiveBrain or type(host) is not MiniNativeHost
            or host.memory.policy is not brain.resource_policy or not callable(boundary)):
        raise ValueError("Mini depth needs an original host and its actual selected resource policy")
    decoder = host.forest.decoder
    binding = _ISSUED[decoder]
    if (binding.weights is not host.memory.pager or binding.working.resource_policy is not brain.resource_policy
            or binding.working.status()["livePages"] or type(add_layers) is not int or add_layers < 1):
        raise ValueError("Mini depth needs positive additions on its quiescent original pager")
    with binding.weights._lock:
        _require_quiescent(decoder, binding)
        first = len(decoder.blocks)
        sample = declare_mini_depth_cohort(binding.plan, runtime_profile=binding.runtime_profile, index=first)
        records = _recipe_records(sample)
        birth_ram = max(projection_birth_memory(MiniProjectionBirthRecipe.from_basic_owner(
            records[row.recipe.declaration.qualified_name], seed=binding.plan.seed), layout=row.layout).reservation_bytes
            for row in sample.owners if row.layout is not None)
        retained = 262144 + add_layers * (65536 + sample.artifact_payload_bytes + sample.training_master_bytes)
        width, context, pages = binding.plan.config.d_model, brain.config.max_seq_len, binding.working.page_tokens
        # Main's existing no-spill regional KV tariff: key/value F32 plus page records.
        added_context = context * (8 * width * add_layers + (4096 * add_layers + pages - 1) // pages)
        estimate = birth_ram + retained + 2 * len(brain.decoder.regions) * added_context
        if first + add_layers > MAX_SAFE_INTEGER or estimate > MAX_SAFE_INTEGER:
            raise ValueError("Mini depth growth exceeds exact RCC arithmetic")
        boundary("Mini depth growth preflight")
        if not AdaptiveBrain._allow_substrate_growth(brain, estimate):
            return []
        try:
            with brain.resource_policy.reserve_ram(retained, "Mini append-only depth staged owners"):
                for index in range(first, first + add_layers):
                    boundary("Mini depth growth construction")
                    cohort = sample if index == first else declare_mini_depth_cohort(
                        binding.plan, runtime_profile=binding.runtime_profile, index=index)
                    _append_depth(decoder, _ISSUED[decoder], cohort,
                                  before_publish=lambda: boundary("Mini depth growth attachment"))
            host.owners()
            return list(range(first, first + add_layers))
        except BaseException:
            try:
                retire_mini_depth_suffix(decoder, first)
                host.owners()
            except BaseException:
                brain._native_execution_restore_required = True
                raise
            raise


def _append(decoder, binding, cohort, *, prototype=None, deferred=False, before_publish=None):
    from .model import PackedAdaptiveBitLinear, TernaryExpert

    _require_quiescent(decoder, binding)
    if (type(cohort) is not MiniExpertCohort or _ISSUED.get(decoder) is not binding
            or cohort.index != len(binding.expert_growth) or cohort.birth_plan_sha256 != binding.plan_hash
            or cohort.runtime_profile != binding.runtime_profile or deferred != (prototype is None)):
        raise ValueError("Mini expert append lost its original frontier, plan, or exact source")
    names = {row.recipe.declaration.qualified_name for row in cohort.owners}
    if names.intersection(entry.name for entry in binding.weights._owners.values()):
        raise ValueError("Mini expert append would replace an original owner")
    width = binding.plan.config.d_model
    hidden = max(16, binding.plan.config.d_ff // 2)
    factory = _ExpertFactory(binding, cohort, prototype)
    if deferred:
        # `_LinearFactory._deferred()` otherwise follows the enclosing
        # checkpoint context. The checkpoint loader issues this factory only.
        factory.checkpoint = True
    try:
        with (binding.weights.construction(from_checkpoint=deferred), native_projection_construction(factory),
              torch.inference_mode(False), torch.no_grad(), torch.device("cpu")):
            expert = TernaryExpert(width, hidden).eval()
            route = PackedAdaptiveBitLinear(width, 1, scale=math.sqrt(3.0 / (2.0 * width))).eval()
            factory.require_plain_end(width)
            views = tuple(factory.result)
            if tuple(owner._name for _, _, owner in views) != tuple(row.recipe.declaration.qualified_name for row in cohort.owners):
                raise RuntimeError("Mini expert constructor did not close its planned owner cohort")
            attachment = _ExpertAttachment(cohort, expert, route, views)
            expanded = replace(binding, views=binding.views + views, expert_growth=binding.expert_growth + (attachment,))
            if before_publish is not None:
                before_publish()
            decoder.experts.append(expert)
            decoder.expert_prototypes.append(route)
            _require_decoder_binding(decoder, expanded)
            _ISSUED[decoder] = expanded
    except BaseException:
        for members in (decoder.experts, decoder.expert_prototypes):
            if len(members) == cohort.index + 1:
                del members[-1]
        _ISSUED[decoder] = binding
        raise
    finally:
        factory.closed = True
        factory.prototype = None
    return attachment


def grow_mini_decoder_expert(brain, prototype):
    """Stage through the same selected brain growth guard and original Mini host."""
    from .mini_curriculum_heads import _host, _boundary

    return _grow_mini_host_expert(brain, _host(brain), brain.config.native_architecture, prototype,
                                 boundary=lambda purpose: _boundary(brain, purpose))


def _grow_mini_host_expert(brain, host, descriptor, prototype, *, boundary):
    """Shared native append below the solo or connected owner authority."""
    from .brain import AdaptiveBrain
    from .mini_native_host import MiniNativeHost
    from .mini_parameter_diagnostics import register_mini_expert_birth
    from .mini_projection_birth import MiniProjectionBirthRecipe, projection_birth_memory

    if (type(brain) is not AdaptiveBrain or type(host) is not MiniNativeHost
            or host.memory.policy is not brain.resource_policy or not callable(boundary)):
        raise ValueError("Mini expert needs an original host and its actual selected resource policy")
    decoder = host.forest.decoder
    binding = _ISSUED[decoder]
    if (binding.weights is not host.memory.pager or binding.working.resource_policy is not brain.resource_policy
            or type(descriptor) is not dict or descriptor.get("formatVersion") != 8
            or descriptor.get("runtimeProfile") != binding.runtime_profile
            or type(prototype) is not torch.Tensor or prototype.device.type != "cpu" or prototype.layout is not torch.strided
            or prototype.dtype is not torch.float32 or prototype.numel() != binding.plan.config.d_model):
        raise ValueError("Mini expert needs its original format-8 host prototype and profile")
    with binding.weights._lock:
        _require_quiescent(decoder, binding)
        cohort = declare_mini_expert_cohort(binding.plan, runtime_profile=binding.runtime_profile,
                                            index=len(binding.expert_growth))
        records = _recipe_records(cohort)
        birth_ram = max(projection_birth_memory(MiniProjectionBirthRecipe.from_basic_owner(
            records[row.recipe.declaration.qualified_name], seed=binding.plan.seed), layout=row.layout).reservation_bytes
            for row in cohort.owners[1:-1])
        retained = 262144 + cohort.artifact_payload_bytes + cohort.training_master_bytes + 64 * prototype.numel()
        boundary("Mini expert growth preflight")
        if not AdaptiveBrain._allow_substrate_growth(brain, birth_ram + retained):
            return False
        try:
            with brain.resource_policy.reserve_ram(retained, "Mini append-only expert staged owners"):
                with torch.inference_mode(False), torch.no_grad():
                    literal = prototype.detach().reshape(-1).clone()
                    if not bool(torch.isfinite(literal).all()):
                        raise ValueError("Mini expert prototype is not finite")
                attachment = _append(decoder, binding, cohort, prototype=literal,
                                     before_publish=lambda: boundary("Mini expert growth publication"))
            host.owners()
            register_mini_expert_birth(decoder, attachment)
        except BaseException:
            # A successful append is still part of the original slow Root.
            # If the final escrow/closure failed, retire precisely this suffix.
            try:
                retire_mini_expert_suffix(decoder, cohort.index)
                host.owners()
            except BaseException:
                brain._native_execution_restore_required = True
                raise
            raise
    return True


def checkpoint_mini_expert_cohorts(source, runtime_profile, *, tensor_root):
    """Close both the selected owner ledger and its physical tensor extents."""
    from .mini_native_architecture import RUNTIME_PROFILE

    if runtime_profile is None:
        runtime_profile = RUNTIME_PROFILE
    cohorts = mini_expert_cohorts_from_names(source.plan, runtime_profile, source.owners)
    _require_checkpoint_cohort_streams(source, cohorts, tensor_root,
        lambda name: name.startswith(("experts.", "expert_prototypes.")))
    return cohorts


def checkpoint_mini_depth_cohorts(source, runtime_profile, *, tensor_root, selected_depth=None):
    """Only a selected format-9 Root can authorize a new physical depth."""
    from .mini_native_architecture import RUNTIME_PROFILE

    born = source.plan.config.n_layers
    depth = born if selected_depth is None else selected_depth
    names = {name for name in source.owners if name.startswith("decoder.blocks.")}
    born_names = {item.qualified_name for item in source.plan.owner_declarations if item.qualified_name.startswith("decoder.blocks.")}
    appended = names - born_names
    if type(depth) is not int or depth < born or len(appended) != 6 * (depth - born):
        raise ValueError("Mini checkpoint depth census disagrees with its selected Root")
    cohorts = tuple(declare_mini_depth_cohort(source.plan, runtime_profile=runtime_profile or RUNTIME_PROFILE, index=index)
                    for index in range(born, depth))
    if appended != {row.recipe.declaration.qualified_name for cohort in cohorts for row in cohort.owners}:
        raise ValueError("Mini checkpoint depth skipped a block or contains a foreign owner")
    original = frozenset(f"blocks.{index}." for index in range(born))
    _require_checkpoint_cohort_streams(source, cohorts, tensor_root,
        lambda name: name.startswith("blocks.") and (name.split(".", 2)[0] + "." + name.split(".", 2)[1] + ".") not in original)
    return cohorts


def _require_checkpoint_cohort_streams(source, cohorts, tensor_root, belongs):
    prefix = "" if tensor_root is None else tensor_root + "decoder."
    expected = {}
    for cohort in cohorts:
        for row in cohort.owners:
            name = row.recipe.declaration.qualified_name
            base = prefix + name.removeprefix("decoder.") + (".owner" if row.layout is not None else "")
            expected[base + "." + (_WEIGHTS if row.layout is not None else _VALUES)] = row.packed_bytes
            expected[base + "." + _MASTERS] = row.master_bytes
            seal = source.owners[name]
            if (type(seal) is not list or len(seal) != 2 or type(seal[0]) is not int or not 0 <= seal[0] < (1 << 63)
                    or type(seal[1]) is not list or len(seal[1]) != 2
                    or any(type(digest) is not str or re.fullmatch(r"[a-f0-9]{64}", digest) is None for digest in seal[1])):
                raise ValueError("Mini saved decoder append has the wrong sealed stream count")
    observed = {name for name in source.reader.specs
                if name.startswith(prefix) and belongs(name[len(prefix):]) and not name.endswith("._mini_nap_slot")}
    if (observed != set(expected) or observed.intersection(source.controls)
            or any((spec := source.reader.specs[name]).dtype is not torch.uint8
                   or spec.shape != (extent,) or spec.byte_count != extent for name, extent in expected.items())):
        raise ValueError("Mini checkpoint decoder append owners do not match their exact LittleBit stream extents")


def restore_mini_checkpoint_depth(decoder, source, cohorts):
    binding = _ISSUED[decoder]
    with binding.weights._lock:
        source.require(binding.plan, binding.weights)
        if binding.depth_growth or type(cohorts) is not tuple:
            raise ValueError("Mini depth checkpoint restore needs its original deferred decoder")
        for cohort in cohorts:
            _append_depth(decoder, _ISSUED[decoder], cohort, deferred=True)


def retire_mini_depth_suffix(decoder, expected_depth):
    """Retire only the newest unpublished depth suffix, never a retained owner."""
    binding = _ISSUED[decoder]
    with binding.weights._lock:
        _require_quiescent(decoder, binding)
        if type(expected_depth) is not int or not binding.plan.config.n_layers <= expected_depth <= len(decoder.blocks):
            raise ValueError("Mini rollback cannot recreate or remove its original depth")
        while len(decoder.blocks) > expected_depth:
            item = binding.depth_growth[-1]
            for _, _, owner in reversed(item.views):
                binding.weights.retire(owner)
            del decoder.blocks[-1]
            binding = replace(binding, depth_growth=binding.depth_growth[:-1], views=_without_views(binding, item))
            _ISSUED[decoder] = binding
        _require_decoder_binding(decoder, binding)


def _without_views(binding, attachment):
    removed = {owner for _, _, owner in attachment.views}
    return tuple(row for row in binding.views if row[2] not in removed)


def restore_mini_checkpoint_experts(decoder, source, cohorts):
    """Make deferred owners only; the original selected source installs bytes."""
    binding = _ISSUED[decoder]
    with binding.weights._lock:
        source.require(binding.plan, binding.weights)
        if binding.expert_growth or type(cohorts) is not tuple:
            raise ValueError("Mini expert checkpoint restore needs its original deferred decoder")
        for cohort in cohorts:
            _append(decoder, _ISSUED[decoder], cohort, deferred=True)


def retire_mini_expert_suffix(decoder, expected_count):
    """Retire only unpublished exact appended owners during slow rollback."""
    from .mini_parameter_diagnostics import forget_unpublished_mini_expert_birth

    binding = _ISSUED[decoder]
    with binding.weights._lock:
        _require_quiescent(decoder, binding)
        if type(expected_count) is not int or not 0 <= expected_count <= len(binding.expert_growth):
            raise ValueError("Mini rollback cannot recreate or replace an older expert frontier")
        while len(binding.expert_growth) > expected_count:
            item = binding.expert_growth[-1]
            forget_unpublished_mini_expert_birth(item)
            for _, _, owner in reversed(item.views):
                binding.weights.retire(owner)
            del decoder.experts[-1]
            del decoder.expert_prototypes[-1]
            binding = replace(binding, expert_growth=binding.expert_growth[:-1], views=_without_views(binding, item))
            _ISSUED[decoder] = binding
        _require_decoder_binding(decoder, binding)
