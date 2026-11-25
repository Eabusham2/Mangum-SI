"""Same-transaction native width geometry for actual connected destinations.

The selected qualified leaf keeps its native namespace. Only its enclosing
bridge axes move; unrelated parents keep their operators and learned bytes.
This module stages operational views/configuration alongside the native width
writer, never by entering a portable/read/bind gate inside that writer.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import threading

from . import connected_regions as connected
from . import ultra_geometry_journal as journal
from .ultra_connected_native import UltraNativeConnectedForest
from .ultra_connected_ownership import UltraCompositeDomain
from .ultra_native_factory import UltraNativeFactoryResult
from .ultra_native_width_layout import plan_single_width, plan_bridge_width


class UltraConnectedWidthError(ValueError): pass


_KEY = object()


@dataclass
class _Node:
    brain: object
    result: object
    path: tuple
    domain: object
    before: dict
    after: dict
    children: tuple
    plan: object = None
    coordinates: tuple = ()


def _geometry(config):
    return {name: getattr(config, name) for name in journal.GEOMETRY_FIELDS}


class ConnectedWidthPlan:
    """Issued actual forest/config/view joins, not a serialized permission."""
    def __init__(self, key, brain, forest, nodes):
        if key is not _KEY:
            raise UltraConnectedWidthError("connected width joins require actual qualified component planning")
        self.key, self.brain, self.forest, self.nodes = key, brain, forest, tuple(nodes)
        self.domain_plans = tuple((node.domain, node.plan) for node in nodes if node.plan is not None)
        self.parent_axes = {id(node.domain): (tuple(child.before["d_model"] for child in node.children),
            tuple(child.after["d_model"] for child in node.children)) for node in nodes if node.plan is not None and node.children}
        self.parent_coordinates = {}
        for node in nodes:
            if node.plan is None or not node.children: continue
            maps = tuple(journal.canonical_axis_embedding(child.before["d_model"], child.after["d_model"], child.coordinates)
                for child in node.children)
            if any(mapping != ((0, 0, child.before["d_model"]),) for child, mapping in zip(node.children, maps)):
                self.parent_coordinates[id(node.domain)] = maps
        self.host_by_domain = {id(node.domain): node.brain for node in nodes}
        self._attributes, self.projection_shapes = {}, {}
        self.staged, self.retired, self._source = [], [], None
        for node in nodes:
            if node.plan is not None:
                for owner, name, before, after in node.plan.attributes: self.attribute(owner, name, before, after)
                for item in node.plan.projections: self.projection_shapes[id(item.owner)] = item.after
            for name in journal.GEOMETRY_FIELDS:
                self.attribute(node.brain.config, name, node.before[name], node.after[name])
            if not node.children: continue
            widths = tuple(child.after["d_model"] for child in node.children)
            for child, parent, region in zip(node.children, node.result.parents, node.result.decoder.regions):
                if child.brain.config is not parent.config or region.decoder is not child.brain.decoder:
                    raise UltraConnectedWidthError("connected width lost an original child/config/region binding")
                if region.liquid_state is not parent.liquid_state or child.brain.liquid_state is not parent.liquid_state:
                    raise UltraConnectedWidthError("connected width lost canonical retained parent liquid aliases")
                for name in journal.GEOMETRY_FIELDS:
                    self.attribute(region.config, name, child.before[name], child.after[name])
            decoder, hub = node.result.decoder, node.result.modalities
            self.attribute(decoder, "widths", tuple(child.before["d_model"] for child in node.children), widths)
            self.attribute(hub, "widths", decoder.widths, widths)
            self.attribute(decoder.action_argument_head, "dimensions", node.before["d_model"], node.after["d_model"])
            self.attribute(decoder.tool_route_head.internal_query, "in_features", node.before["d_model"], node.after["d_model"])
        borrowed = (connected._JoinedEmbedding, connected._JoinedNorm, connected._JoinedWorkspace,
            connected._JoinedMemoryProjection, connected._BorrowedGains, connected._JoinedArgumentCondition,
            connected._JoinedArgumentEmbedding, connected._JoinedArgumentTransition, connected._JoinedArgumentOutput,
            connected._JoinedHead, connected.ConnectedToolRouteHead)
        for module in forest.root.modules():
            if type(module) in borrowed:
                widths = tuple(self.future(region.config, "d_model") for region in module.regions)
                self.attribute(module, "widths", module.widths, widths)
        self.composites = tuple(node.result.domain for node in nodes if node.children)

    def attribute(self, owner, name, before, after):
        if getattr(owner, name) != before:
            raise UltraConnectedWidthError("connected native source view/configuration changed: " + name)
        key, value = (id(owner), name), (owner, name, before, after)
        prior = self._attributes.setdefault(key, value)
        if prior[2:] != value[2:]:
            raise UltraConnectedWidthError("aliased connected width attributes have conflicting actual coordinates")

    def future(self, owner, name):
        value = self._attributes.get((id(owner), name))
        return getattr(owner, name) if value is None else value[3]

    def host_for(self, domain):
        try: return self.host_by_domain[id(domain)]
        except KeyError as error: raise UltraConnectedWidthError("width domain lacks its exact original host") from error

    def plan_source_signature(self):
        return (tuple((id(node.brain), id(node.brain.decoder), id(node.brain.config), id(node.result), node.path,
            id(node.domain), tuple(node.before.items()), tuple(node.after.items()), node.coordinates,
            tuple(id(getattr(node.brain, name, None)) for name in ("replay", "paged_working_memory", "liquid_state", "working_memory"))) for node in self.nodes),
            tuple((id(owner), name, before, after) for owner, name, before, after in self._attributes.values()),
            tuple(sorted(self.parent_axes.items())), tuple(sorted(self.parent_coordinates.items())))

    def activity_hosts(self):
        result = []
        for node in self.nodes:
            axis = None
            if node.plan is not None:
                axis = node.before["d_model"], node.after["d_model"], node.coordinates, node.domain.resources
            result.append((node.brain, node.domain, axis))
        return tuple(result)

    def sql_sources(self, *, include_unchanged=False):
        return tuple((node.brain, name, getattr(node.brain, name), node.domain)
            for node in self.nodes if node.plan is not None or include_unchanged for name in ("replay", "paged_working_memory")
            if getattr(node.brain, name, None) is not None)

    def activity_field_axes(self):
        result = {}
        for node in self.nodes:
            if not node.children or node.plan is None: continue
            axes = []
            for child in node.children:
                axes.append((child.before["d_model"], child.after["d_model"], child.coordinates))
            result[id(node.brain.decoder), "last_region_activity"] = tuple(axes)
        return result

    def _signature(self):
        return tuple((id(domain), domain._registry_revision, id(domain._lease), id(domain._views),
            hashlib.sha256(journal.canonical(domain._views)).hexdigest(), domain._bound_revisions,
            tuple((id(module), domain._view_signature(module)) for module, _prior in domain._view_guards))
            for domain in self.composites)

    def fence(self, brain, closure, source_fence, *, scopes):
        from .ultra_native_width import _GeometrySourceFence
        if (self.key is not _KEY or self.brain is not brain or self.forest.root.decoder is not brain.decoder
                or type(source_fence) is not _GeometrySourceFence or source_fence.closure is not closure
                or closure.ownership is not self.forest.domain or self._source is not None):
            raise UltraConnectedWidthError("connected width lacks its actual complete original-domain source custody")
        for domain in self.forest.domain.domains:
            if (domain._boundary_thread != threading.get_ident() or not domain._execution_gate.owns("topology")
                    or domain._execution_gate._writer_stack != ["topology"]):
                raise UltraConnectedWidthError("connected width requires every genuine non-nested topology writer")
        for domain in self.composites:
            if (domain._retired or domain._views != domain._view_plan(domain._addresses)
                    or tuple((id(value), value.mutation_revision) for value in domain.domains) != domain._bound_revisions
                    or any(domain._view_signature(module) != prior for module, prior in domain._view_guards)):
                raise UltraConnectedWidthError("connected width source has an unbound or changed qualified view")
            scopes.enter_context(domain._transition("native-width-publication"))
        self._source = self._signature()
        self.validate()

    def validate(self):
        if self._source is not None and self._source != self._signature():
            raise UltraConnectedWidthError("qualified connected source views changed during width admission")
        if any(getattr(owner, name) != before for owner, name, before, _after in self._attributes.values()):
            raise UltraConnectedWidthError("connected source configuration changed during width admission")

    def _future_signature(self, module):
        if type(module) is connected.ConnectedOmniDecoder:
            return (type(module), tuple(self.future(module, "widths")), tuple((id(region), region.identity,
                self.future(region.config, "d_model"), self.future(region.config, "idea_dim"), region.config.vsa_dim)
                for region in module.regions), id(module.workspace_exchange), id(module.cortical_exchange),
                id(module.action_argument_head.transition.exchange))
        if type(module) is connected.RegionExchange:
            return (type(module), tuple(self.future(module, "widths")), tuple((key, id(value)) for key, value in module.bridges.items()),
                tuple((edge.source, edge.target, edge.slot_key, id(edge.projection)) for edge in module._ultra_connected_edges))
        raise UltraConnectedWidthError("connected width encountered an undeclared operational view")

    def _future_views(self, domain):
        modules = {id(module): module for module, _prior in domain._view_guards}
        result = {}
        for identity, original in domain._views.items():
            module = modules[identity]
            value = dict(original)
            if type(module) is connected.ConnectedOmniDecoder:
                value["regions"] = tuple(dict(row, dModel=self.future(region.config, "d_model"),
                    ideaDimensions=self.future(region.config, "idea_dim")) for row, region in zip(original["regions"], module.regions))
            elif type(module) is connected.RegionExchange:
                value["widths"] = tuple(self.future(module, "widths"))
                edges = {edge.slot_key: edge for edge in module._ultra_connected_edges}
                rows = []
                for row in original["edges"]:
                    owner = edges[row["projectionSlot"]].projection.owner
                    shape = self.projection_shapes.get(id(owner), owner.matrix.shape)
                    rows.append(dict(row, inputFeatures=shape[1], outputFeatures=shape[0]))
                value["edges"] = tuple(rows)
            else: raise UltraConnectedWidthError("connected prospective registry lost its exact view family")
            result[identity] = value
        return result

    def prepare(self, changes):
        self.validate()
        def change(target, name, value): changes.append((target, name, name in target, target.get(name), value))
        def future_dict(target, name):
            return next((value for current, key, _exists, _before, value in reversed(changes)
                if current is target and key == name), target.get(name))
        for owner, name, before, after in self._attributes.values():
            if before != after: change(owner.__dict__, name, after)
        for node in self.nodes:
            if not node.children: continue
            for child, parent, region in zip(node.children, node.result.parents, node.result.decoder.regions):
                value = future_dict(child.brain.__dict__, "liquid_state")
                if value is not parent.liquid_state:
                    change(parent.__dict__, "liquid_state", value)
                    buffers = dict(region._buffers); buffers["liquid_state"] = value
                    change(region.__dict__, "_buffers", buffers)
        for domain in self.composites:
            views = self._future_views(domain)
            size = 32768 + len(journal.canonical(views)) * 8 + len(tuple(domain.root.modules())) * 1024
            lease = domain.resources.acquire(size, "Ultra atomic prospective qualified width views")
            self.staged.append(lease)
            change(domain.__dict__, "_views", views)
            change(domain.__dict__, "_view_guards", tuple((module, self._future_signature(module)) for module, _prior in domain._view_guards))
            change(domain.__dict__, "_bound_revisions", tuple((id(value), future_dict(value.__dict__, "_mutation_revision")) for value in domain.domains))
            change(domain.__dict__, "_registry_revision", domain._registry_revision + 1)
            change(domain.__dict__, "_lease", lease)
            if domain._lease is not None: self.retired.append(domain._lease)


def _plan_connected_components(brain, forest, target_path, geometry, bindings):
    """Trusted component planner; actual host custody is collected below."""
    if (type(forest) is not UltraNativeConnectedForest or forest._closed or forest._closing
            or brain.decoder is not forest.decoder or brain.config is not forest.decoder.config
            or type(target_path) not in (tuple, list) or not target_path
            or any(type(part) is not str or not part or len(part.encode()) > 4096 for part in target_path)):
        raise UltraConnectedWidthError("connected width needs one exact qualified actual leaf path")
    target_path, nodes, seen = tuple(target_path), [], set()
    bindings = dict(bindings)
    def node(result, path):
        if type(result) not in (UltraNativeFactoryResult, UltraNativeConnectedForest) or id(result) in seen:
            raise UltraConnectedWidthError("connected width cannot flatten, cycle or share an original component lifetime")
        seen.add(id(result))
        actual = bindings.get(id(result.module))
        if actual is None or actual.decoder is not result.module.decoder or actual.config is not result.module.decoder.config:
            raise UltraConnectedWidthError("connected width omitted a canonical original host destination")
        before = _geometry(actual.config)
        children = (tuple(node(parent.component.result, (*path, parent.component.region_id)) for parent in result.parents)
            if type(result) is UltraNativeConnectedForest else ())
        current = _Node(actual, result, path, result.bridge_result.registry_domain if children else result.registry_domain,
            before, dict(before), children)
        current.coordinates = ((0, 0, before["d_model"]),)
        if children:
            if before["d_model"] != sum(child.before["d_model"] for child in children):
                raise UltraConnectedWidthError("connected width has another actual ordered parent geometry")
            delta = sum(child.after["d_model"] - child.before["d_model"] for child in children)
            current.after.update(d_model=before["d_model"] + delta, idea_dim=before["idea_dim"] + delta,
                d_ff=before["d_ff"] + sum(child.after["d_ff"] - child.before["d_ff"] for child in children))
            maps = tuple(journal.canonical_axis_embedding(child.before["d_model"], child.after["d_model"], child.coordinates)
                for child in children)
            _maps, current.coordinates = journal.parent_axis_embeddings(tuple(child.before["d_model"] for child in children),
                tuple(child.after["d_model"] for child in children), maps)
            if current.after != before:
                current.plan = plan_bridge_width(result.bridge_result.module, before, current.after,
                    tuple(child.before["d_model"] for child in children), tuple(child.after["d_model"] for child in children),
                    parent_segments=maps)
        elif path == target_path:
            current.plan = plan_single_width(result.module, geometry)
            current.after = dict(current.plan.after)
        nodes.append(current)
        return current
    root = node(forest, ())
    if (set(bindings) != {id(value.result.module) for value in nodes} or root.brain is not brain
            or sum(value.path == target_path and not value.children for value in nodes) != 1
            or not any(value.plan is not None for value in nodes)):
        raise UltraConnectedWidthError("connected width must resolve one existing leaf and every original canonical host")
    return ConnectedWidthPlan(_KEY, brain, forest, nodes)


def _connected_width_hosts(brain):
    """Resolve actual private Complete parent shells, never caller host flags."""
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_native_brain_host import UltraNativeBrainHost
    from .ultra_private_parent import UltraPrivateParentSource
    host = brain.__dict__.get("_ultra_native_host")
    if type(host) is not UltraConnectedBrainHost or host._closed:
        raise UltraConnectedWidthError("qualified width planning requires the actual open connected brain host")
    policy, bindings, seen = host.resources.policy, {}, set()
    def collect(current_brain, current_host):
        if (type(current_host) not in (UltraNativeBrainHost, UltraConnectedBrainHost) or current_host._closed or id(current_host) in seen
                or current_brain.__dict__.get("_ultra_native_host") is not current_host
                or current_host.resources.policy is not policy or current_brain.resource_policy is not policy):
            raise UltraConnectedWidthError("connected width hosts lost their exact one shared RCC authority")
        seen.add(id(current_host))
        bindings[id(current_host.result.module)] = current_brain
        if type(current_host) is UltraConnectedBrainHost:
            if len(current_host._parent_shells) != len(current_host.parent_hosts):
                raise UltraConnectedWidthError("connected width awaits actual privately adopted canonical parent shells")
            for source, parent_host in zip(current_host._parent_shells, current_host.parent_hosts):
                if (type(source) is not UltraPrivateParentSource or source.host is not parent_host
                        or source._adopted_by is not current_host or not source._transferred):
                    raise UltraConnectedWidthError("connected width has a foreign or unadopted private parent")
                collect(source.brain, parent_host)
    collect(brain, host)
    return host, bindings


def connected_width_leaf(brain, target_path):
    """Return one exact actual leaf host, never resolve by width or aliases."""
    if (type(target_path) not in (tuple, list) or not 1 <= len(target_path) <= 128
            or any(type(part) is not str or not part or "\0" in part or len(part.encode()) > 4096 for part in target_path)):
        raise UltraConnectedWidthError("connected width needs one exact bounded nonempty leaf path")
    host, bindings = _connected_width_hosts(brain)
    result = host.result
    for part in target_path:
        if type(result) is not UltraNativeConnectedForest:
            raise UltraConnectedWidthError("qualified width path continues past an actual leaf")
        selected = tuple(parent for parent in result.parents if parent.component.region_id == part)
        if len(selected) != 1:
            raise UltraConnectedWidthError("qualified width path does not name one exact existing original region")
        result = selected[0].component.result
    if type(result) is not UltraNativeFactoryResult:
        raise UltraConnectedWidthError("qualified width changes must name an actual leaf, not an aggregate bridge")
    return bindings[id(result.module)]


def plan_connected_width(brain, target_path, geometry):
    host, bindings = _connected_width_hosts(brain)
    return _plan_connected_components(brain, host.result, target_path, geometry, bindings)


__all__ = ["UltraConnectedWidthError", "ConnectedWidthPlan", "connected_width_leaf", "plan_connected_width"]
