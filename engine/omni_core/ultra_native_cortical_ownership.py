"""Exact learned-control/region lifetime closure for native Ultra factories."""
from __future__ import annotations


CORTICAL_REGISTRY = "_ultra_native_cortical_registry"


def cortical_plan(root, regions):
    """Return actual subtree control registries; never treat codes as auxiliary.

    Regions own view leases and their explicit cursors; controls are canonical
    learned owners below them. A bare or foreign control cannot escape that
    lifetime merely because it has no floating Parameter or persistent Tensor.
    This is metadata-only and invokes no admission or learned computation.
    """
    from .ultra_torch_cortex import UltraTorchCorticalRegion, UltraCorticalControlOwner
    regions = tuple(regions)
    if (any(type(region) is not UltraTorchCorticalRegion for region in regions) or
            len({id(region) for region in regions}) != len(regions)):
        raise ValueError("cortical lifetime requires distinct exact native cortical regions")
    expected = {id(region.control_owner) for region in regions}
    if len(expected) != len(regions):
        raise ValueError("distinct cortical regions cannot silently share one control lifetime")
    nodes, visiting, actual_regions = {}, set(), set()
    def visit(module):
        identity = id(module)
        if identity in visiting: raise ValueError("cortical learned closure is cyclic")
        if identity in nodes: return nodes[identity][1]
        visiting.add(identity)
        controls = []
        if isinstance(module, UltraTorchCorticalRegion):
            if type(module) is not UltraTorchCorticalRegion or module not in regions:
                raise ValueError("foreign or unowned cortical region in native tree")
            actual_regions.add(identity)
        if isinstance(module, UltraCorticalControlOwner) or getattr(module, "_ultra_cortical_authority", False):
            if type(module) is not UltraCorticalControlOwner or identity not in expected:
                raise ValueError("foreign or unattached cortical learned control owner")
            controls.append(module)
        seen = {id(owner) for owner in controls}
        for child in module._modules.values():
            if child is not None:
                for owner in visit(child):
                    if id(owner) not in seen: controls.append(owner); seen.add(id(owner))
        visiting.remove(identity)
        nodes[identity] = module, tuple(controls)
        return tuple(controls)
    actual = visit(root)
    if actual_regions != {id(region) for region in regions} or {id(owner) for owner in actual} != expected:
        raise ValueError("cortical learned lifetime differs from actual module descendants")
    return tuple(nodes.values())


class CorticalRegionRetirement:
    def __init__(self, region): self.region = region
    def release(self):
        from .ultra_torch_cortex import UltraTorchCorticalRegion
        if type(self.region) is not UltraTorchCorticalRegion:
            raise TypeError("cortical retirement requires exact native region")
        self.region.close()


class CorticalControlRetirement:
    """Also journal a partially initialized but caller-validated exact owner."""
    def __init__(self, owner): self.owner = owner
    def release(self):
        from .ultra_torch_cortex import UltraCorticalControlOwner
        if type(self.owner) is not UltraCorticalControlOwner:
            raise TypeError("cortical retirement requires exact native controls")
        self.owner.retry_cleanup()
        self.owner.close()
