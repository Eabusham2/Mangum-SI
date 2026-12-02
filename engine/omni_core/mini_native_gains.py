"""Native Mini FP16 RMS offsets and scalar correction vectors."""
from __future__ import annotations

import torch
from torch import nn

from .basic_activity import activity_geometry
from .basic_gain_layout import BasicRmsDeclaration, BasicScalarDeclaration, gain_leaf
from .mini_native_linear import _inference_geometry
from .mini_paged_vector import MiniPagedVector, mini_qat_vector


class _VectorLeaf(nn.Module):
    """Keep the actual native owner at the existing planned leaf address."""

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.training = False


class _GainView(nn.Module):
    def __init__(self, owner, declaration, expected_type, role):
        super().__init__()
        if type(declaration) is not expected_type or type(owner) is not MiniPagedVector:
            raise ValueError("Mini gain requires its exact gain declaration and FP16 owner")
        leaf = gain_leaf(declaration)  # DATA only: does not issue a Basic owner.
        if owner.length != leaf.dimensions or owner._name != leaf.module_name + ".owner":
            raise ValueError("Mini gain owner differs from its exact declaration")
        self._declaration, self._role, self._pager = declaration, role, owner._pager
        self.add_module(role, _VectorLeaf(owner))
        self.training = False

    @property
    def owner(self):
        return self._modules[self._role].owner

    @property
    def gain_owner(self):
        return self.owner

    def _training_binding(self):
        from .mini_native_linear import mini_training_binding

        binding = mini_training_binding(self)
        if binding is None and (self.training or torch.is_grad_enabled()):
            raise RuntimeError("Mini gradients require an explicit learning scope; inference needs eval/no_grad")
        return binding

    def _admit_training(self, binding, size):
        master, reservations = binding
        if master.shape != (self.owner.length,):
            raise RuntimeError("Mini gain lost its exact FP32 master geometry")
        return mini_qat_vector(master).to(dtype=torch.float64)

    @staticmethod
    def _output(value):
        result = value.to(dtype=torch.float32)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("Mini gain produced an unrepresentable activation")
        return result


class MiniNativeRMSNorm(_GainView):
    """Normalize CPU F32 activity, then multiply by one plus the FP16 offset."""

    def __init__(self, owner, declaration):
        super().__init__(owner, declaration, BasicRmsDeclaration, "scale_delta")

    @property
    def eps(self):
        return self._declaration.eps

    @property
    def dimensions(self):
        return self._declaration.dimensions

    def _compute(self, inputs, delta):
        if not bool(torch.isfinite(inputs).all()):
            raise ValueError("Mini RMS requires finite CPU F32 activity")
        wide = inputs.to(dtype=torch.float64)
        inverse = torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + self.eps)
        return self._output((wide * inverse) * (1.0 + delta))

    def forward(self, inputs):
        binding = self._training_binding()
        leading, samples = (_inference_geometry(inputs, self.dimensions) if binding is None
                            else activity_geometry(inputs, self.dimensions, allow_grad=True))
        scratch = 4096 + 56 * inputs.numel() + 32 * (samples + self.dimensions)
        if binding is not None:
            from .mini_training_spill import mini_qat_operation
            with mini_qat_operation(self._pager, binding[1], 2 * scratch, "Mini gain QAT graph admission"):
                return self._compute(inputs, self._admit_training(binding, 2 * scratch))
        with self._pager.shared_resource_policy.reserve_ram(scratch, "Mini RMS activity and output") as lease:
            with self.owner.inference(pager=self._pager) as source:
                delta = torch.tensor(source.values, dtype=torch.float64, device="cpu")
                result = self._compute(inputs, delta)
            lease.mark_allocated(result.numel() * result.element_size())
            return result.reshape(*leading, self.dimensions)


class MiniNativeScalar(_GainView):
    """Apply tanh to the fixed base plus the sum of exact FP16 corrections."""

    def __init__(self, owner, declaration):
        super().__init__(owner, declaration, BasicScalarDeclaration, "levels")

    @property
    def base(self):
        return self._declaration.base

    @property
    def digits(self):
        return self._declaration.digits

    @property
    def digit_scale(self):
        return self._declaration.digit_scale

    def _compute(self, corrections):
        return self._output(torch.tanh(self.base + corrections.sum()))

    def forward(self):
        binding = self._training_binding()
        scratch = 4096 + 32 * self.digits
        if binding is not None:
            from .mini_training_spill import mini_qat_operation
            with mini_qat_operation(self._pager, binding[1], 2 * scratch, "Mini gain QAT graph admission"):
                return self._compute(self._admit_training(binding, 2 * scratch))
        with self._pager.shared_resource_policy.reserve_ram(scratch, "Mini residual scalar output") as lease:
            with self.owner.inference(pager=self._pager) as source:
                corrections = torch.tensor(source.values, dtype=torch.float64, device="cpu")
                result = self._compute(corrections)
            lease.mark_allocated(result.element_size())
            return result
