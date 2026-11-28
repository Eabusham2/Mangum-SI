from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from omni_core.basic_convolution_layout import BasicConvolutionDeclaration
from omni_core.mini_littlebit import MiniLayout
from omni_core.mini_littlebit_learning import MiniQATLinear, MiniQATPath
from omni_core.mini_littlebit_state import freeze_mini_training_state
from omni_core.mini_paged_owner import MiniPagedProjection
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB, ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger
from tests.engine.test_mini_cpu_native_runtime import compiled_mini


@pytest.fixture
def pager(tmp_path):
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="mini-native-convolution",
        shared_storage_pool_bytes=8 * MIB, shared_ledger=SharedResourceLedger(tmp_path / "quota.sqlite3"),
        execution_device="cpu")
    core = NativeCorePager(Path(tmp_path) / "core", cpu_hot_bytes=0, accelerator_hot_bytes=0,
        resource_policy=policy, reserve_disk=policy.require_disk)
    try:
        yield core
    finally:
        core.close()


def _geometry(dimensions, transposed):
    # An asymmetric spatial shape catches axis swaps, and 3D crosses a patch
    # block boundary. Distinct grouping, dilation and output padding are real.
    return BasicConvolutionDeclaration("media.convolution", dimensions, transposed, 4, 6,
        (3, 2, 2)[:dimensions], stride=(2, 1, 2)[:dimensions], padding=(1, 0, 1)[:dimensions],
        dilation=(1, 2, 1)[:dimensions], groups=2, bias=False,
        output_padding=(1, 0, 1)[:dimensions] if transposed else 0)


def _weight_owner(pager, declaration):
    matrix = declaration.weight_layout
    rank = 2 if min(matrix.rows, matrix.columns) >= 4 else 1
    layout = MiniLayout(matrix.rows, matrix.columns, (rank, rank))
    paths = []
    for index, rank in enumerate(layout.ranks):
        values = lambda count: torch.arange(count, dtype=torch.float32) + index
        paths.append(MiniQATPath(
            h=(1 + values(matrix.rows) % 5) / 8,
            g=(2 + values(matrix.columns) % 3) / 4,
            l=(1 + values(rank)) / (4 * rank),
            u=((values(matrix.rows * rank).reshape(matrix.rows, rank) % 3) - 1) / 256,
            v=((values(rank * matrix.columns).reshape(rank, matrix.columns) % 5) - 2) / 256,
        ))
    state = MiniQATLinear(*paths)
    return MiniPagedProjection(pager, name=declaration.owner_name, layout=layout,
        streams=freeze_mini_training_state(layout, state)), state


def _torch_reference(d, x, state, bias=None):
    matrix = None
    for path in (state.primary, state.residual):
        left = torch.where(path.u >= 0, 1., -1.) * path.h[:, None]
        right = torch.where(path.v >= 0, 1., -1.) * path.g
        path_weight = (left * path.l) @ right
        matrix = path_weight if matrix is None else matrix + path_weight
    if d.transposed:
        # The stored output-channel-first factor rows map to the ordinary
        # Torch (input channels, output channels per group, taps) layout.
        weight = matrix.reshape(d.groups, d.out_channels // d.groups, *d.kernel_size,
            d.in_channels // d.groups).movedim(-1, 1).flatten(0, 1)
        op = getattr(F, f"conv_transpose{d.dimensions}d")
        return op(x, weight, bias, stride=d.stride, padding=d.padding,
            output_padding=d.output_padding, groups=d.groups, dilation=d.dilation)
    weight = matrix.reshape(d.out_channels, d.in_channels // d.groups, *d.kernel_size)
    return getattr(F, f"conv{d.dimensions}d")(x, weight, bias, stride=d.stride,
        padding=d.padding, dilation=d.dilation, groups=d.groups)


@pytest.mark.parametrize("dimensions", (1, 2, 3))
@pytest.mark.parametrize("transposed", (False, True))
def test_paged_factor_view_matches_grouped_spatial_reference(pager, dimensions, transposed):
    from omni_core import mini_native_convolution

    d = _geometry(dimensions, transposed)
    owner, state = _weight_owner(pager, d)
    view = mini_native_convolution.MiniNativeConvolution(owner, d)
    shape = 2, d.in_channels, *((9, 7, 5)[:dimensions])
    size = torch.Size(shape).numel()
    # Test a real noncontiguous input produced inside inference_mode.
    with torch.inference_mode():
        x = torch.arange(2 * size, dtype=torch.float32).reshape(*shape[:-1], shape[-1] * 2)[..., ::2] / 256
        x = x.repeat_interleave(2, dim=-1)[..., ::2]
        assert x.is_inference() and not x.is_contiguous()
        expected = _torch_reference(d, x, state)
        with torch.device("meta"):
            actual = view(x)
    assert not tuple(view.parameters())
    assert not hasattr(view, "weight")
    assert actual.device.type == "cpu"
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_bad_activity_fails_before_borrowing_paged_factors(pager):
    from omni_core import mini_native_convolution

    d = _geometry(2, False)
    owner, _ = _weight_owner(pager, d)
    view = mini_native_convolution.MiniNativeConvolution(owner, d)
    x = torch.zeros((1, d.in_channels, 3, 3))
    with pytest.raises(RuntimeError, match="learning scope"):
        view(x)
    with torch.no_grad(), pytest.raises(ValueError, match="channel-first"):
        view(x[:, :-1])
    with torch.no_grad(), pytest.raises(ValueError, match="output_size"):
        view(x, output_size=(1, 1))
    x[0, 0, 0, 0] = float("nan")
    with torch.no_grad(), pytest.raises(ValueError, match="finite"):
        view(x)


@pytest.mark.parametrize("transposed", (False, True))
def test_qat_factor_and_input_derivatives_publish_through_the_pager(pager, transposed):
    from omni_core.mini_native_convolution import MiniNativeConvolution
    from omni_core.mini_native_linear import mini_linear_learning

    d = _geometry(2, transposed)
    owner, state = _weight_owner(pager, d)
    view = MiniNativeConvolution(owner, d)
    shape = 1, d.in_channels, 7, 6
    x = torch.linspace(-.625, .625, torch.Size(shape).numel()).reshape(shape).requires_grad_()
    expected = _torch_reference(d, x, state)
    dy = torch.linspace(-.25, .5, expected.numel()).reshape_as(expected)
    gradient, = torch.autograd.grad(expected, x, dy)
    with mini_linear_learning(((view, 0),)) as (update,):
        actual = view(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        actual.backward(dy)
        torch.testing.assert_close(x.grad, gradient, rtol=1e-5, atol=1e-6)
        for param in update.training_state.parameters():
            assert torch.count_nonzero(param.grad)
        with torch.no_grad():
            update.training_state.primary.l.mul_(.5)
        update.publish()
        assert owner.revision == 0
    assert owner.revision == 1
    with torch.no_grad():
        updated = view(x.detach())
    assert not torch.equal(updated, expected)


@pytest.mark.parametrize("path, shape", (
    ("modalities.vision.features.0", (7, 9)),
    ("modalities.image.decoder.2", (4, 5)),
    ("modalities.audio.encoder.0", (15,)),
    ("modalities.video.decoder.2", (2, 4, 5)),
))
def test_current_media_geometry_uses_separate_fp16_bias_owner(pager, path, shape):
    from omni_core.basic_brain_factory import build_basic_brain_plan
    from omni_core.config import OmniConfig
    from omni_core.mini_native_convolution import MiniNativeConvolution
    from omni_core.mini_paged_vector import MiniPagedVector

    plan = build_basic_brain_plan(OmniConfig.micro())
    d = next(item.declaration for item in plan.requests if item.module_path == path)
    owner, state = _weight_owner(pager, d)
    values = tuple((index + 1) / 9 for index in range(d.out_channels))
    bias = MiniPagedVector(pager, name=d.bias_owner_name, initial=values)
    with pytest.raises(ValueError, match="bias"):
        MiniNativeConvolution(owner, d)
    view = MiniNativeConvolution(owner, d, bias_owner=bias)
    x = torch.ones((1, d.in_channels, *shape))
    expected = _torch_reference(d, x, state, torch.tensor(values, dtype=torch.float16).float())
    with torch.inference_mode():
        actual = view(x)
    assert view.bias_owner is bias
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_separate_bias_qat_requires_and_publishes_both_owners(pager):
    from dataclasses import replace

    from omni_core.mini_native_convolution import MiniNativeConvolution
    from omni_core.mini_native_linear import mini_owner_learning
    from omni_core.mini_paged_vector import MiniPagedVector

    d = replace(_geometry(1, True), bias=True)
    owner, state = _weight_owner(pager, d)
    bias = MiniPagedVector(pager, name=d.bias_owner_name, initial=(0.0,) * d.out_channels)
    view = MiniNativeConvolution(owner, d, bias_owner=bias)
    x = torch.ones((1, d.in_channels, 9))
    with mini_owner_learning(pager, ((owner, 0),)):
        with pytest.raises(RuntimeError, match="active owner"):
            view(x)
    with mini_owner_learning(pager, ((owner, 0), (bias, 0))) as (weight_update, bias_update):
        result = view(x)
        result.sum().backward()
        vector = bias_update.training_state
        torch.testing.assert_close(vector.grad, torch.full_like(vector, result.shape[-1]))
        with torch.no_grad():
            vector.fill_(.2)
            weight_update.training_state.primary.l.mul_(.5)
            state.primary.l.mul_(.5)
        weight_update.publish()
        bias_update.publish()
        assert (owner.revision, bias.revision) == (0, 0)
    assert (owner.revision, bias.revision) == (1, 1)
    expected = _torch_reference(d, x, state, torch.full((d.out_channels,), .2, dtype=torch.float16).float())
    with torch.no_grad():
        torch.testing.assert_close(view(x), expected)


def test_empty_batch_preserves_zero_gradient_geometry(pager):
    from omni_core.mini_native_convolution import MiniNativeConvolution
    from omni_core.mini_native_linear import mini_linear_learning

    d = _geometry(1, False)
    owner, _ = _weight_owner(pager, d)
    view = MiniNativeConvolution(owner, d)
    x = torch.empty((0, d.in_channels, 9))
    with torch.no_grad():
        assert view(x).shape == (0, d.out_channels, 5)
    with mini_linear_learning(((view, 0),)) as (update,):
        x.requires_grad_()
        result = view(x)
        assert result.shape == (0, d.out_channels, 5)
        result.sum().backward()
        assert x.grad.shape == x.shape
        for parameter in update.training_state.parameters():
            assert torch.equal(parameter.grad, torch.zeros_like(parameter))


def test_transposed_packed_inference_rounds_after_overlap(pager):
    from omni_core.mini_native_convolution import MiniNativeConvolution

    d = BasicConvolutionDeclaration("media.convolution", 1, True, 1, 1, 2, padding=1, bias=False)
    layout = MiniLayout(2, 1, (1,))
    path = MiniQATPath(torch.ones(2), torch.ones(1), torch.tensor([2.]),
                      torch.tensor([[1.], [-1.]]), torch.ones((1, 1)))
    owner = MiniPagedProjection(pager, name=d.owner_name, layout=layout,
        streams=freeze_mini_training_state(layout, MiniQATLinear(path)))
    view = MiniNativeConvolution(owner, d)
    # Padding clips the two edges. The one remaining destination sums
    # +6e38 and -6e38, neither suitable for storing in F32 before scattering.
    with torch.no_grad():
        actual = view(torch.tensor([[[3e38, 3e38]]], dtype=torch.float32))
    torch.testing.assert_close(actual, torch.zeros((1, 1, 1)))


@pytest.mark.parametrize("transposed", (False, True))
def test_ungrouped_mini_convolution_uses_real_lossless_native_tiles_only_when_faster(pager, compiled_mini, monkeypatch, transposed):
    from omni_core import mini_native_convolution as convolution
    from omni_core.acceleration import acceleration_scope

    d = BasicConvolutionDeclaration("media.convolution", 2, transposed, 16, 24, 3, padding=1, bias=False)
    owner, _ = _weight_owner(pager, d)
    view = convolution.MiniNativeConvolution(owner, d)
    x = torch.linspace(-1, 1, 16 * 12 * 10).reshape(1, 16, 12, 10)
    # Both wrappers delegate to the compiled, manifest-verified C++ function.
    # Count invocations rather than asserting that a provider name was set.
    tiles = []

    def forward(*args):
        result = compiled_mini.forward(*args)
        tiles.append(result)
        return result

    actual_kernel = replace(compiled_mini, forward=forward)
    monkeypatch.setattr(convolution, "installed_mini_cpu_kernel", lambda: actual_kernel, raising=False)
    seal, rng = owner._publication, torch.get_rng_state().clone()
    with torch.no_grad(), acceleration_scope(False):
        reference = view(x)
    assert not tiles
    with torch.no_grad(), acceleration_scope(True):
        cold = view(x)
        assert tiles and set(tiles) == {0}
        qualified = len(tiles)
        trial = view._mini_conv_trial
        hot = view(x)
    assert torch.equal(reference.contiguous().view(torch.uint8), cold.contiguous().view(torch.uint8))
    assert torch.equal(reference.contiguous().view(torch.uint8), hot.contiguous().view(torch.uint8))
    assert view._mini_conv_trial is trial
    assert trial.exact
    assert (len(tiles) > qualified) is trial.enabled
    assert trial.enabled is all(new < .95 * old for old, new in zip(trial.reference, trial.candidate, strict=True))
    with torch.no_grad(), acceleration_scope(False):
        assert torch.equal(view(x), reference)
    assert owner._publication is seal and torch.equal(torch.get_rng_state(), rng)


def test_inexact_native_tiles_use_the_original_convolution_without_requalifying(pager, compiled_mini, monkeypatch):
    from omni_core import mini_native_convolution as convolution
    from omni_core.acceleration import acceleration_scope

    d = BasicConvolutionDeclaration("media.convolution", 1, False, 4, 6, 3, padding=1, bias=False)
    owner, _ = _weight_owner(pager, d)
    view = convolution.MiniNativeConvolution(owner, d)
    x = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8) / 32
    calls = []

    def inexact(*args):
        result = compiled_mini.forward(*args)
        if result == 0:
            args[9][0] += 1.
        calls.append(result)
        return result

    faulty = replace(compiled_mini, forward=inexact)
    monkeypatch.setattr(convolution, "installed_mini_cpu_kernel", lambda: faulty)
    with torch.no_grad(), acceleration_scope(False):
        reference = view(x)
    with torch.no_grad(), acceleration_scope(True):
        assert torch.equal(view(x), reference)
        assert calls == [0]
        assert torch.equal(view(x), reference)
    assert calls == [0]


def test_optional_native_convolution_admission_does_not_pause_the_original(pager, compiled_mini, monkeypatch):
    from omni_core import mini_native_convolution as convolution
    from omni_core.acceleration import acceleration_scope
    from omni_core.offload import NeuralStateResourcePause

    d = BasicConvolutionDeclaration("media.convolution", 1, False, 4, 6, 3, padding=1, bias=False)
    owner, _ = _weight_owner(pager, d)
    view = convolution.MiniNativeConvolution(owner, d)
    x = torch.arange(32, dtype=torch.float32).reshape(1, 4, 8) / 32
    policy = pager.shared_resource_policy
    actual_reserve = policy.reserve_ram
    rejected = []

    def reserve(amount, purpose, *, _optional_coalesced=False):
        if _optional_coalesced:
            rejected.append(amount)
            raise NeuralStateResourcePause("fixture denied only optional native convolution memory", {})
        return actual_reserve(amount, purpose)

    monkeypatch.setattr(convolution, "installed_mini_cpu_kernel", lambda: compiled_mini)
    monkeypatch.setattr(policy, "reserve_ram", reserve)
    with torch.no_grad(), acceleration_scope(False):
        reference = view(x)
    with torch.no_grad(), acceleration_scope(True):
        assert torch.equal(view(x), reference)
    assert len(rejected) == 1 and view._mini_conv_trial is None
