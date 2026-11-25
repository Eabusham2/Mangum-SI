"""Actual native width/head coordinate plans, never a fresh summed decoder.

The coordinating private-candidate transaction owns execution/source fences,
resource admission and publication. This planner names exact native operator
slots and segmented axes; it never guesses from coincidentally equal widths.
"""
from __future__ import annotations

from dataclasses import dataclass

from torch import nn

from . import model as native, modalities, liquid
from .spiking import AssociativeSpikingRouter
from .ultra_torch import UltraPackedLinear, UltraPackedEmbedding, UltraTorchMatrixOwner
from . import ultra_torch_ops as ops
from .ultra_torch_cortex import UltraTorchCorticalRegion, CORTICAL_ROLES
from .ultra_native_regional import UltraRegionalHeads
from .ultra_native_regional_layout import regional_head_layout


class UltraWidthLayoutError(ValueError): pass


def prefix(old, new): return ((0, 0, min(old, new)),)
def groups(old, new, count): return tuple((index * old, index * new, min(old, new)) for index in range(count))


@dataclass(frozen=True)
class ProjectionCoordinates:
    owner: object
    path: str
    before: tuple
    after: tuple
    row_segments: tuple
    column_segments: tuple
    initial_level: int | None
    zero_new_rows: tuple

    @property
    def changed(self):
        return (self.before != self.after or any(old != new for old, new, _count in (*self.row_segments, *self.column_segments)) or
            sum(count for _old, _new, count in self.row_segments) != self.before[0] or
            sum(count for _old, _new, count in self.column_segments) != self.before[1])


@dataclass(frozen=True)
class NativeWidthPlan:
    root: object
    before: dict
    after: dict
    projections: tuple
    attributes: tuple
    rotary: tuple
    cortical: tuple

    def public(self):
        return {"format": "omni-ultra-native-width-coordinate-plan", "version": 1,
            "before": dict(self.before), "after": dict(self.after),
            "projections": [{"ownerId": item.owner.owner_id, "path": item.path, "before": item.before,
                "after": item.after, "rowSegments": item.row_segments, "columnSegments": item.column_segments,
                "initialLevel": item.initial_level, "zeroNewRows": item.zero_new_rows} for item in self.projections],
            "rotary": [{"path": path, "beforeHeadDim": self.before["d_model"] // self.before["n_heads"], "afterHeadDim": width} for path, _module, width in self.rotary],
            "cortical": [{"ownerId": region.owner_id, "beforeWidth": self.before["d_model"], "afterWidth": width} for region, width in self.cortical],
            "functionPreserved": False, "requiresActualTrainingAndEvaluation": True}


class _Plan:
    def __init__(self, root, before, after):
        self.root, self.before, self.after = root, before, after
        self.owners, self.attrs, self.rotary, self.cortical = {}, {}, [], []

    def attribute(self, target, name, old, new):
        if getattr(target, name, None) != old: raise UltraWidthLayoutError("actual native metadata differs: " + name)
        key = id(target), name
        value = target, name, old, new
        if key in self.attrs and self.attrs[key][2:] != value[2:]: raise UltraWidthLayoutError("aliased native geometry metadata disagrees")
        self.attrs[key] = value

    def mark(self, view, path, rows, columns, *, row_segments=None, column_segments=None, initial=None):
        if type(view) not in (UltraPackedLinear, UltraPackedEmbedding) or type(view.owner) is not UltraTorchMatrixOwner:
            raise UltraWidthLayoutError("width-dependent native slot has another actual packed26 view: " + path)
        owner, old = view.owner, view.owner.matrix.shape
        if type(view) is UltraPackedLinear:
            if (view.out_features, view.in_features) != old: raise UltraWidthLayoutError("native linear metadata differs from its actual owner")
        elif (view.num_embeddings, view.embedding_dim) != old: raise UltraWidthLayoutError("native embedding metadata differs from its actual owner")
        record = ProjectionCoordinates(owner, path, old, (rows, columns),
            tuple(row_segments or prefix(old[0], rows)), tuple(column_segments or prefix(old[1], columns)), initial,
            (view.padding_idx,) if type(view) is UltraPackedEmbedding and view.padding_idx is not None else ())
        previous = self.owners.get(id(owner))
        if previous is not None and (previous.before, previous.after, previous.row_segments, previous.column_segments,
                previous.initial_level, previous.zero_new_rows) != (record.before, record.after, record.row_segments,
                record.column_segments, record.initial_level, record.zero_new_rows):
            raise UltraWidthLayoutError("a shared native owner has incompatible semantic geometry: " + path)
        self.owners[id(owner)] = previous or record

    def linear(self, module, path, inputs, outputs, *, old_inputs=None, old_outputs=None, **mapping):
        if type(module) is not UltraPackedLinear:
            raise UltraWidthLayoutError("native geometry needs its exact linear slot: " + path)
        expected = (module.out_features if old_outputs is None else old_outputs,
            module.in_features if old_inputs is None else old_inputs)
        if module.owner.matrix.shape != expected: raise UltraWidthLayoutError("native source shape differs: " + path)
        self.mark(module, path, outputs, inputs, **mapping)

    def norm(self, module, path, old, new):
        if type(module) is not ops.UltraRMSNorm or module.gain.offset.owner.matrix.shape != (1, old):
            raise UltraWidthLayoutError("native RMS gain has another declared source width: " + path)
        self.mark(module.gain.offset, path + ".gain.offset", 1, new, initial=0)

    def fixed(self, module, path):
        # Only named fixed-channel/fixed-schema native subtrees enter here.
        # Unknown learned owners are caught by complete closure validation.
        for name, child in module.named_modules():
            if type(child) in (UltraPackedLinear, UltraPackedEmbedding):
                rows, columns = child.owner.matrix.shape
                self.mark(child, path + ("." + name if name else ""), rows, columns)
            elif isinstance(child, ops._UltraPackedConv):
                owner = child.owner
                record = ProjectionCoordinates(owner, path + ("." + name if name else ""), owner.matrix.shape,
                    owner.matrix.shape, prefix(owner.matrix.rows, owner.matrix.rows), prefix(owner.matrix.columns, owner.matrix.columns), None, ())
                prior = self.owners.get(id(owner))
                if prior is not None and (prior.before, prior.after, prior.row_segments, prior.column_segments) != (
                        record.before, record.after, record.row_segments, record.column_segments): raise UltraWidthLayoutError("fixed native convolution has a conflicting alias")
                self.owners[id(owner)] = prior or record

    def decoder(self, decoder):
        if type(decoder) is not native.OmniDecoder: raise UltraWidthLayoutError("a width target must be an actual leaf decoder, not a flattened connected head")
        d, new, ff, new_ff = self.before["d_model"], self.after["d_model"], self.before["d_ff"], self.after["d_ff"]
        self.mark(decoder.embedding, "decoder.embedding", decoder.embedding.num_embeddings, new)
        workspace = decoder.global_workspace
        if type(workspace) is not native.GlobalWorkspace: raise UltraWidthLayoutError("native width target lost its actual global workspace")
        self.attribute(workspace, "dimensions", d, new)
        self.mark(workspace.latent_table, "decoder.global_workspace.latent_table", workspace.slots, new)
        for name in ("query", "key", "value", "update", "broadcast"):
            self.linear(getattr(workspace, name), "decoder.global_workspace." + name, new, new, old_inputs=d, old_outputs=d)
        self.norm(workspace.norm, "decoder.global_workspace.norm", d, new)
        for name in ("workspace_strength", "memory_strength"): self.fixed(getattr(decoder, name), "decoder." + name)
        self.linear(decoder.memory_projection, "decoder.memory_projection", new, new, old_inputs=d, old_outputs=d)
        for index, block in enumerate(decoder.blocks):
            if type(block) is not native.DecoderBlock or type(block.attention) is not native.CausalSelfAttention:
                raise UltraWidthLayoutError("native width target contains an unsupported decoder block")
            path = "decoder.blocks." + str(index)
            for name in ("attention_norm", "feed_forward_norm"): self.norm(getattr(block, name), path + "." + name, d, new)
            attention = block.attention
            self.attribute(attention, "n_heads", self.before["n_heads"], self.after["n_heads"])
            self.attribute(attention, "head_dim", d // self.before["n_heads"], new // self.after["n_heads"])
            self.linear(attention.qkv, path + ".attention.qkv", new, 3 * new, old_inputs=d, old_outputs=3 * d,
                row_segments=groups(d, new, 3))
            self.linear(attention.output, path + ".attention.output", new, new, old_inputs=d, old_outputs=d)
            if type(attention.rotary) is not native.RotaryEmbedding: raise UltraWidthLayoutError("native attention lost its exact rotary cache")
            self.rotary.append((path + ".attention.rotary", attention.rotary, new // self.after["n_heads"]))
            self.feed_forward(block.feed_forward, path + ".feed_forward", d, new, ff, new_ff)
        if len(decoder.experts) != len(decoder.expert_prototypes): raise UltraWidthLayoutError("native expert/prototype geometry differs")
        for index, (expert, prototype) in enumerate(zip(decoder.experts, decoder.expert_prototypes)):
            if type(expert) is not native.TernaryExpert: raise UltraWidthLayoutError("native width target contains an unsupported expert")
            path = "decoder.experts." + str(index)
            self.norm(expert.norm, path + ".norm", d, new)
            hidden = expert.network.down.in_features
            self.feed_forward(expert.network, path + ".network", d, new, hidden,
                hidden if ff == new_ff else max(hidden, 16, new_ff // 2), residual=True)
            self.mark(prototype, "decoder.expert_prototypes." + str(index), prototype.num_embeddings, new)
        self.norm(decoder.final_norm, "decoder.final_norm", d, new)
        self.linear(decoder.language_head, "decoder.language_head", new, decoder.language_head.out_features, old_inputs=d)
        for name in ("action_policy", "internal_action_policy"):
            policy = getattr(decoder, name)
            if type(policy) is not native.ActionPolicyHead: raise UltraWidthLayoutError("native action width needs its actual learned policy head")
            self.norm(policy.norm, "decoder." + name + ".norm", d, new)
            self.linear(policy.hidden, "decoder." + name + ".hidden", new, 4 * new, old_inputs=d, old_outputs=4 * d)
            self.linear(policy.projection, "decoder." + name + ".projection", 4 * new, len(native.ACTION_KINDS), old_inputs=4 * d)
            self.attribute(policy, "hidden_width", 4 * d, 4 * new)
        route, argument = decoder.tool_route_head, decoder.action_argument_head
        if type(route) is not native.ToolRouteHead or type(argument) is not native.ActionArgumentHead:
            raise UltraWidthLayoutError("native tool geometry needs its exact route and argument heads")
        for name in ("query", "candidate"): self.fixed(getattr(route, name), "decoder.tool_route_head." + name)
        self.linear(route.internal_query, "decoder.tool_route_head.internal_query", new, route.latent_width, old_inputs=d)
        self.attribute(argument, "dimensions", d, new)
        self.linear(argument.condition, "decoder.action_argument_head.condition", new + route.feature_width, new,
            old_inputs=d + route.feature_width, old_outputs=d,
            column_segments=(*prefix(d, new), (d, new, route.feature_width)))
        self.mark(argument.token_embedding, "decoder.action_argument_head.token_embedding", argument.token_count, new)
        self.linear(argument.transition, "decoder.action_argument_head.transition", 2 * new, new, old_inputs=2 * d,
            old_outputs=d, column_segments=groups(d, new, 2))
        self.linear(argument.output, "decoder.action_argument_head.output", new, argument.output_count, old_inputs=d)
        region = decoder._ultra_cortical_region
        if type(region) is not UltraTorchCorticalRegion or region.width != d:
            raise UltraWidthLayoutError("native width target lost its actual six-role cortex")
        for source in CORTICAL_ROLES:
            for target in CORTICAL_ROLES:
                self.linear(region.projections[source + "_" + target], "decoder._ultra_cortical_region.projections." + source + "_" + target,
                    new, new, old_inputs=d, old_outputs=d)
        self.cortical.append((region, new))

    def feed_forward(self, module, path, old, new, hidden, new_hidden, *, residual=False):
        if type(module) is not native.SwiGLU: raise UltraWidthLayoutError("native feed-forward slot is not its actual gated operator")
        self.linear(module.up, path + ".up", new, 2 * new_hidden, old_inputs=old, old_outputs=2 * hidden,
            row_segments=groups(hidden, new_hidden, 2))
        self.linear(module.down, path + ".down", new_hidden, new, old_inputs=hidden, old_outputs=old, initial=0 if residual else None)
        levels = module._modules.get("nap_levels")
        if levels is not None:
            from .nap_memory import NapMemoryLevel, validate_update_intervals
            if type(levels) is not nn.ModuleList or not levels or any(type(level) is not NapMemoryLevel for level in levels):
                raise UltraWidthLayoutError("native width found an undeclared Nap receiving-memory attachment")
            validate_update_intervals(tuple(level.interval for level in levels))
            for index, level in enumerate(levels):
                level._check_layout()
                self.attribute(level, "width", old, new)
                for expert_index, (expert, route) in enumerate(zip(level.experts, level.routes)):
                    base = path + ".nap_levels." + str(index)
                    expert_path = base + ".experts." + str(expert_index)
                    self.attribute(expert, "width", old, new)
                    self.linear(expert.a, expert_path + ".a", new, level.rank, old_inputs=old, old_outputs=level.rank)
                    self.linear(expert.b, expert_path + ".b", level.rank, new, old_inputs=level.rank, old_outputs=old, initial=0)
                    self.linear(route, base + ".routes." + str(expert_index), new, 1, old_inputs=old, old_outputs=1, initial=0)

    def controller(self, root):
        old, new = self.before["idea_dim"], self.after["idea_dim"]
        self.linear(root.memory_bridge, "memory_bridge", root.memory_bridge.in_features, new, old_outputs=old)
        if type(root.idea_adapter) is not nn.Sequential or len(root.idea_adapter) != 3 or type(root.idea_adapter[1]) is not nn.SiLU:
            raise UltraWidthLayoutError("native idea adapter has another actual structure")
        self.linear(root.idea_adapter[0], "idea_adapter.0", new, 2 * new, old_inputs=old, old_outputs=2 * old)
        self.linear(root.idea_adapter[2], "idea_adapter.2", 2 * new, new, old_inputs=2 * old, old_outputs=old)
        router = root.router
        if type(router) is not AssociativeSpikingRouter or router.idea_dim != old: raise UltraWidthLayoutError("native router has another receiving width")
        self.linear(router.input_projection, "router.input_projection", new, router.neurons, old_inputs=old)
        self.linear(router.output_projection, "router.output_projection", router.neurons, new, old_outputs=old)
        self.attribute(router, "idea_dim", old, new)
        controller, cell = root.liquid, root.liquid.cell
        if type(controller) is not liquid.LiquidController or type(cell) not in (liquid.CfCCell, liquid.LTCCell):
            raise UltraWidthLayoutError("native liquid geometry has another actual controller")
        self.attribute(cell, "input_size", old, new); self.attribute(cell, "hidden_size", old, new)
        for name in (("candidate", "gate", "time_constant") if type(cell) is liquid.CfCCell else ("conductance", "reversal")):
            self.linear(getattr(cell, name), "liquid.cell." + name, 2 * new, new, old_inputs=2 * old,
                old_outputs=old, column_segments=groups(old, new, 2))
        if type(cell) is liquid.LTCCell:
            self.linear(cell.input_drive, "liquid.cell.input_drive", new, new, old_inputs=old, old_outputs=old)
            for name, level in (("leak_logit", -1), ("capacitance_logit", 0)):
                self.linear(getattr(cell, name), "liquid.cell." + name, 1, new, old_inputs=1, old_outputs=old, initial=level)
        self.linear(controller.controls, "liquid.controls", new, 4, old_inputs=old)

    def media(self, hub):
        if type(hub) is not modalities.ModalityHub: raise UltraWidthLayoutError("width migration requires the actual native modality hub")
        old, new = self.before["idea_dim"], self.after["idea_dim"]
        expected = {"vision": modalities.TinyVisionEncoder, "image": modalities.TinyImageImagination,
            "audio": modalities.TinyAudioCodec, "video": modalities.TinyVideoImagination}
        for name, kind in expected.items():
            if type(getattr(hub, name)) is not kind: raise UltraWidthLayoutError("native modality width target differs: " + name)
        self.fixed(hub.vision.features, "modalities.vision.features")
        self.linear(hub.vision.projection, "modalities.vision.projection", hub.vision.projection.in_features, new, old_outputs=old)
        for name in ("image", "audio", "video"):
            module, path = getattr(hub, name), "modalities." + name
            for field in ("encoder", "decoder"): self.fixed(getattr(module, field), path + "." + field)
            for field in (("quantizer",) if name == "image" else ("quantizer_a", "quantizer_b") if name == "audio" else ("temporal", "spatial", "liquid_gate")):
                self.fixed(getattr(module, field), path + "." + field)
            self.linear(module.idea_projection, path + ".idea_projection", new, module.idea_projection.out_features, old_inputs=old)
            self.linear(module.encoder_projection, path + ".encoder_projection", module.encoder_projection.in_features, new, old_outputs=old)
            if name != "video":
                field = "denoiser" if name == "image" else "token_generator"
                transformer = getattr(module, field)
                if type(transformer) is not modalities.TernaryLatentTransformer: raise UltraWidthLayoutError("native media condition has another actual transformer")
                self.linear(transformer.condition, path + "." + field + ".condition", new, transformer.channels, old_inputs=old)
                for fixed in ("positions", "diffusion_time", "blocks", "output_norm", "output"): self.fixed(getattr(transformer, fixed), path + "." + field + "." + fixed)
        self.linear(hub.imagination_selector, "modalities.imagination_selector", new, len(modalities.IMAGINATION_MODALITIES), old_inputs=old)
        self.regional(hub.ultra_regional, "modalities.ultra_regional", old, new)

    def regional(self, regional, path, old, new):
        if type(regional) is not UltraRegionalHeads or regional.idea_dim != old:
            raise UltraWidthLayoutError("native regional prediction heads have another actual source geometry")
        before = {item["name"]: item for item in regional_head_layout(old, regional.channels, len(regional.action_kinds))}
        after = regional_head_layout(new, regional.channels, len(regional.action_kinds))
        if set(regional.heads) != set(before): raise UltraWidthLayoutError("native regional prediction layout omitted a learned head")
        for item in after:
            name, mapping = item["name"], {}
            if name == "concept_feedback": mapping["column_segments"] = groups(old, new, 2)
            elif name in ("transition", "spatial_transition"): mapping["column_segments"] = (*groups(old, new, 3), (3 * old, 3 * new, 2))
            self.linear(regional.heads[name], path + ".heads." + name, item["inputFeatures"], item["outputFeatures"],
                old_inputs=before[name]["inputFeatures"], old_outputs=before[name]["outputFeatures"], initial=item["initialLevel"], **mapping)
        self.attribute(regional, "idea_dim", old, new)

    def finish(self):
        actual = {id(module): module for module in self.root.modules() if type(module) is UltraTorchMatrixOwner}
        if set(actual) != set(self.owners): raise UltraWidthLayoutError("semantic width plan omitted or invented an actual learned projection owner")
        for _path, module in self.root.named_modules(remove_duplicate=False):
            if type(module) in (UltraPackedLinear, UltraPackedEmbedding):
                record = self.owners[id(module.owner)]
                if type(module) is UltraPackedLinear:
                    self.attribute(module, "out_features", record.before[0], record.after[0]); self.attribute(module, "in_features", record.before[1], record.after[1])
                else:
                    self.attribute(module, "num_embeddings", record.before[0], record.after[0]); self.attribute(module, "embedding_dim", record.before[1], record.after[1])
        return NativeWidthPlan(self.root, self.before, self.after, tuple(self.owners.values()), tuple(self.attrs.values()), tuple(self.rotary), tuple(self.cortical))


def plan_single_width(root, geometry):
    """Inspect the actual six source modules; no weights/config are changed."""
    config = root.decoder.config
    names = ("d_model", "d_ff", "n_heads", "idea_dim")
    before = {name: getattr(config, name, None) for name in names}
    if type(geometry) is not dict or set(geometry) != set(names): raise UltraWidthLayoutError("native width proposal needs exact typed geometry fields")
    after = dict(geometry)
    for shape in (before, after):
        if any(type(value) is not int or not 1 <= value <= (1 << 53) - 1 for value in shape.values()): raise UltraWidthLayoutError("native width geometry needs positive safe dimensions")
        if shape["idea_dim"] != shape["d_model"] or shape["d_model"] % shape["n_heads"] or (shape["d_model"] // shape["n_heads"]) % 2:
            raise UltraWidthLayoutError("native geometry requires a shared idea width and even divisible attention heads")
    if any(after[name] < before[name] for name in ("d_model", "d_ff", "idea_dim")):
        raise UltraWidthLayoutError("native geometry preserves every learned coordinate; lossy narrowing is not an automatic candidate or RCC fallback")
    plan = _Plan(root, before, after)
    plan.decoder(root.decoder); plan.controller(root); plan.media(root.modalities)
    configs = {id(config): config, id(root.modalities.config): root.modalities.config}
    for current in configs.values():
        for name in names: plan.attribute(current, name, before[name], after[name])
    return plan.finish()


def plan_bridge_width(root, before, after, parent_before, parent_after, *, parent_segments=()):
    """Inspect only the actual fresh-bridge domain, never flattened parents.

    The root's concatenated idea axis is an ordered set of preserved parent
    axes. Growing an earlier parent shifts later coordinates rather than
    treating the old concatenation as one retained prefix.
    """
    from .ultra_geometry_journal import geometry, axis_segments, parent_axis_embeddings
    from .connected_regions import RegionExchange
    old, new = geometry(before, scope="bridge"), geometry(after, scope="bridge")
    parent_before, parent_after = tuple(parent_before), tuple(parent_after)
    if (not parent_before or len(parent_before) != len(parent_after)
            or sum(parent_before) != old[0] or sum(parent_after) != new[0]
            or any(type(a) is not int or type(b) is not int or not 1 <= a <= b for a, b in zip(parent_before, parent_after))
            or any(new[index] < old[index] for index in (0, 1, 3))):
        raise UltraWidthLayoutError("native bridge geometry must preserve every ordered parent coordinate")
    embeddings, segments = parent_axis_embeddings(parent_before, parent_after, parent_segments)
    segments = axis_segments(old[0], new[0], segments)
    plan = _Plan(root, dict(before), dict(after))
    # Controller slots are inspected by the same exact-class closure walker.
    # Replace their idea-coordinate maps explicitly after planning: only these
    # named semantic axes are concatenated, not unrelated coincident widths.
    plan.controller(root)
    idea_axes = {
        "memory_bridge": (False, True), "idea_adapter.0": (True, False),
        "idea_adapter.2": (False, True), "router.input_projection": (True, False),
        "router.output_projection": (False, True), "liquid.controls": (True, False),
    }
    def repeated(count):
        return tuple((base * old[0] + a, base * new[0] + b, size)
            for base in range(count) for a, b, size in segments)
    for identity, record in tuple(plan.owners.items()):
        rows, columns = record.row_segments, record.column_segments
        incoming, outgoing = idea_axes.get(record.path, (False, False))
        if incoming: columns = segments
        if outgoing: rows = segments
        if record.path == "idea_adapter.0": rows = repeated(2)
        elif record.path == "idea_adapter.2": columns = repeated(2)
        elif record.path.startswith("liquid.cell."):
            rows = segments
            if record.path.endswith(("candidate", "gate", "time_constant", "conductance", "reversal")): columns = repeated(2)
            elif record.path.endswith("input_drive"): columns = segments
        plan.owners[identity] = ProjectionCoordinates(record.owner, record.path, record.before, record.after,
            rows, columns, record.initial_level, record.zero_new_rows)
    for name in ("workspace_exchange", "cortical_exchange", "argument_exchange"):
        exchange = getattr(root, name, None)
        if type(exchange) is not RegionExchange or exchange.widths != parent_before:
            raise UltraWidthLayoutError("native bridge lost its exact ordered exchange axes: " + name)
        expected = {f"r{source}_to_r{target}" for source in range(len(parent_before))
            for target in range(len(parent_before)) if source != target}
        if set(exchange.bridges) != expected:
            raise UltraWidthLayoutError("native bridge exchange omitted an actual cross-parent map")
        plan.attribute(exchange, "widths", parent_before, parent_after)
        for source in range(len(parent_before)):
            for target in range(len(parent_before)):
                if source != target:
                    key = f"r{source}_to_r{target}"
                    plan.linear(exchange.bridges[key], name + ".bridges." + key,
                        parent_after[source], parent_after[target], old_inputs=parent_before[source],
                        old_outputs=parent_before[target], initial=0,
                        row_segments=embeddings[target], column_segments=embeddings[source])
    if len(root.recall_projections) != len(parent_before):
        raise UltraWidthLayoutError("native bridge recall axes lost a retained parent")
    for index, view in enumerate(root.recall_projections):
        plan.linear(view, "recall_projections." + str(index), parent_after[index], view.out_features,
            old_inputs=parent_before[index], initial=0, column_segments=embeddings[index])
    plan.linear(root.selector, "selector", new[0], len(parent_before), old_inputs=old[0],
        column_segments=segments, initial=0)
    plan.regional(root.ultra_regional, "ultra_regional", old[0], new[0])
    for identity, record in tuple(plan.owners.items()):
        if not record.path.startswith("ultra_regional.heads."): continue
        name = record.path.rsplit(".", 1)[-1]
        rows, columns = record.row_segments, record.column_segments
        if record.before[0] == old[0] and record.after[0] == new[0]: rows = segments
        if name == "concept_feedback": columns = repeated(2)
        elif name in ("transition", "spatial_transition"): columns = (*repeated(3), (3 * old[0], 3 * new[0], 2))
        elif record.before[1] == old[0] and record.after[1] == new[0]: columns = segments
        plan.owners[identity] = ProjectionCoordinates(record.owner, record.path, record.before, record.after,
            rows, columns, record.initial_level, record.zero_new_rows)
    return plan.finish()


__all__ = ["ProjectionCoordinates", "NativeWidthPlan", "UltraWidthLayoutError", "plan_single_width", "plan_bridge_width", "prefix", "groups"]
