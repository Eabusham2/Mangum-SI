"""The ordinary CfC/LTC controller with exclusively Mini-owned learned leaves.

The temporal constructors deliberately fall through to their original source:
only their sealed composite owner recipes are flattened into linear births.
Thus state interpolation, Euler solving, and control interpretation remain the
ordinary model's equations, not an approximate Mini temporal implementation.
"""
from __future__ import annotations

from dataclasses import dataclass
import weakref

import torch

from .basic_brain_factory import (
    BasicBrainPlan, BasicBrainRequest, basic_brain_plan_record, require_basic_brain_plan,
)
from .mini_native_linear import MiniNativeLinear, _LinearFactory, _mini_matrix_layouts
from .native_core_paging import NativeCorePager, current_native_core_pager
from .native_projection_construction import native_projection_construction
from .offload import ResourcePolicy


@dataclass(frozen=True, slots=True)
class _LiquidBinding:
    pager: NativeCorePager
    cell: torch.nn.Module
    mode: str
    width: int
    solver_steps: int | None
    views: tuple


_ISSUED = weakref.WeakKeyDictionary()


class _MiniLiquidFactory(_LinearFactory):
    def __init__(self, plan, pager, queue, layouts):
        super().__init__(plan, pager, queue, layouts)
        self.result = []
        self.pending_initializers = {}

    def _leaf(self, native_type, request, recipe, arguments, keywords):
        view = super()._leaf(native_type, request, recipe, arguments, keywords)
        self.result.append((request.module_path.removeprefix("liquid."), view, view.owner))
        if request.module_path in ("liquid.cell.leak_logit", "liquid.cell.capacitance_logit"):
            self.pending_initializers[view] = recipe["weightInitialLevel"]
        return view

    def initialize_fresh_projection(self, view, *, level):
        # The canonical Mini birth has already installed this fixed level.
        # Only consume the original LTC ctor's initializer, never mutate a
        # learned owner or silently accept an unrelated initialization call.
        if (self.closed or self.failed or self.busy or current_native_core_pager() is not self.pager
                or type(level) is not int or view not in self.pending_initializers
                or self.pending_initializers[view] != level or view.owner.revision != 0):
            self.failed = True
            raise RuntimeError("Mini liquid initializer is not its fresh planned coefficient")
        self.pending_initializers.pop(view)

    def require_end(self):
        require_basic_brain_plan(self.plan)
        if (self.closed or self.failed or self.busy or self.cursor != len(self.queue)
                or self.pending_initializers or current_native_core_pager() is not self.pager):
            raise RuntimeError("Mini liquid did not consume its exact constructor source")


def construct_mini_liquid(plan, weights, *, _matrix_layouts=None):
    """Build one real LiquidController from its source-issued Basic plan."""
    from .liquid import LiquidController
    from .mini_checkpoint_context import mini_checkpoint_active

    if (type(plan) is not BasicBrainPlan or type(weights) is not NativeCorePager
            or type(weights.shared_resource_policy) is not ResourcePolicy
            or current_native_core_pager() is not None):
        raise TypeError("Mini liquid requires its exact trusted plan and weight pager")
    require_basic_brain_plan(plan)
    requests = tuple(item for item in plan.requests if item.module_path.startswith("liquid."))
    if (tuple(item.module_path for item in requests) != ("liquid.cell", "liquid.controls")
            or requests[0].kind != plan.config.liquid_mode or requests[1].kind != "linear"):
        raise ValueError("Mini liquid requires its exact planned cell and controls")
    records = {item["qualifiedName"]: item for item in basic_brain_plan_record(plan)["owners"]}
    # Owner declaration order is the composite's actual ordinary constructor
    # order (three CfC leaves or five LTC leaves), then its controls projection.
    declarations = tuple(recipe.declaration for recipe in plan.owner_recipes
                         if recipe.declaration.qualified_name.startswith("liquid."))
    queue = tuple((BasicBrainRequest(item.qualified_name, "linear", item), records[item.qualified_name])
                  for item in declarations)
    layouts = _mini_matrix_layouts(plan, _matrix_layouts)
    factory = _MiniLiquidFactory(plan, weights, queue, layouts.owners)
    if not weights._lock.acquire(blocking=False):
        raise RuntimeError("Mini liquid requires exclusive pager construction")
    try:
        if any(entry.name == "liquid" or entry.name.startswith("liquid.") for entry in weights._owners.values()):
            raise ValueError("Mini liquid cannot replace an existing owner graph")
        with weights.construction(from_checkpoint=mini_checkpoint_active(weights)), native_projection_construction(factory), torch.device("cpu"):
            controller = LiquidController(plan.config.d_model, mode=plan.config.liquid_mode,
                                          solver_steps=plan.config.liquid_steps).eval()
            factory.require_end()
            binding = _LiquidBinding(weights, controller.cell, controller.mode, plan.config.d_model,
                getattr(controller.cell, "solver_steps", None), tuple(factory.result))
            _require_liquid_binding(controller, binding)
        _ISSUED[controller] = binding
        return controller
    finally:
        factory.closed = True
        weights._lock.release()


def _require_liquid_binding(controller, binding):
    from .liquid import CfCCell, LTCCell, LiquidController
    from .mini_paged_owner import MiniPagedProjection

    expected_cell = CfCCell if binding.mode == "cfc" else LTCCell
    if (type(controller) is not LiquidController or controller.cell is not binding.cell
            or type(controller.cell) is not expected_cell or controller.mode != binding.mode
            or (controller.cell.input_size, controller.cell.hidden_size) != (binding.width, binding.width)
            or getattr(controller.cell, "solver_steps", None) != binding.solver_steps
            or tuple(controller.parameters())):
        raise RuntimeError("Mini liquid lost its original owned representation")
    modules = set(controller.modules())
    owners = tuple(owner for _, _, owner in binding.views)
    if (not owners or len(set(owners)) != len(owners)
            or set(owners) != {module for module in modules if module in binding.pager._owners}
            or any(type(view) is not MiniNativeLinear or type(owner) is not MiniPagedProjection
                   or controller.get_submodule(path) is not view or view.owner is not owner
                   or owner not in modules or owner._pager is not binding.pager
                   or binding.pager._owners[owner].name != "liquid." + path
                   for path, view, owner in binding.views)):
        raise RuntimeError("Mini liquid learned owned closure differs from the actual source graph")
    return owners


def mini_liquid_owners(controller):
    """Return only the exact original Mini owner closure of an issued controller."""
    binding = _ISSUED.get(controller)
    if binding is None:
        raise ValueError("No trusted Mini liquid binding for this controller")
    with binding.pager._lock:
        return _require_liquid_binding(controller, binding)
