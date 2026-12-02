"""Optional CUDA tiles for a qualified format-9 Mini routing forward.

The decoder, cached continuation, ordinary sampler and primary resource
policy stay the same. The shared private comparator requires two measured
whole-decode wins against both CPU arms before redirecting any live tile.
"""
from contextlib import contextmanager
from weakref import WeakKeyDictionary

from .mini_connected_metal_acceleration import _ChatForward, _DeviceProjection, _ROUTING_FORWARD, _forward_hook, _retire_runner
from .mini_cuda_chat_authority import mini_cuda_chat_runner, selected_mini_cuda_chat_grant
from .mini_cuda_packed_runtime import (_CudaTileUnrepresentable, _MAX_TILES, _with_mini_cuda_tiles,
    mini_cuda_artifact_identity, mini_cuda_packaged_candidate_present, mini_cuda_program_is_current)
from .mini_cuda_direct import DirectCudaForward, direct_artifact


_HISTORY = WeakKeyDictionary()
_RUNNERS = {}  # Keep the exact decoder and failed retirement, not guessed free storage.


class _CudaProjection(_DeviceProjection):
    max_tiles = _MAX_TILES
    unrepresentable = _CudaTileUnrepresentable


class _CudaChatForward(_ChatForward):
    backend, label = "cuda", "CUDA"
    projection = _CudaProjection
    histories, runners = _HISTORY, _RUNNERS
    runner_program = "_mini_cuda_program"

    def _grant(self):
        return selected_mini_cuda_chat_grant(self.payer)

    def _runner(self):
        if self._grant() != self.grant:
            return None
        return mini_cuda_chat_runner(self.payer)

    def _artifact_stamp(self):
        return mini_cuda_artifact_identity()

    def _program_current(self, program, stamp):
        if not mini_cuda_program_is_current(program, self.grant):
            return False
        artifact = program.artifact
        return (artifact.binary_stamp, artifact.manifest_stamp, artifact.source_stamps) == stamp

    def _program_id(self, program):
        artifact = program.artifact
        return (artifact.binary_stamp, artifact.manifest_stamp, artifact.source_stamps,
            artifact.manifest["sha256"], artifact.manifest["sourceSha256"], id(program.kernel),
            program.device_id, program.execution_device)

    def _tiles(self, runner, geometry, body, cancelled, live):
        return _with_mini_cuda_tiles(runner, geometry, body, cancelled=cancelled,
            expected_grant=self.grant, expected_program=self.program, allow_cpu_result=live)


def close_joined_cuda(decoder):
    from .mini_connected_cuda_cohort import close_cuda_cohort

    _retire_runner(decoder, _RUNNERS)
    _HISTORY.pop(decoder, None)
    close_cuda_cohort(decoder)


class _DirectCudaChatForward(DirectCudaForward, _CudaChatForward):
    pass


def cuda_chat_forward_type():
    return _DirectCudaChatForward if direct_artifact() is not None else _CudaChatForward


@contextmanager
def mini_connected_cuda_execution(decoder, source, kernel, *, cancelled=None):
    """Borrow only the actual managed request's selected CUDA grant."""
    _retire_runner(decoder, _RUNNERS)
    if getattr(source.policy, "_mini_regional_cuda_projection_cohort", None) is not None:
        from .mini_connected_cuda_cohort import mini_connected_cuda_cohort_execution

        with mini_connected_cuda_cohort_execution(decoder, source, kernel, cancelled=cancelled) as report:
            yield report
        return
    grant = None if _ROUTING_FORWARD.get() is not None else selected_mini_cuda_chat_grant(source.policy)
    if grant is None:
        yield None
        return
    route = cuda_chat_forward_type()(decoder, source.policy, kernel, grant, cancelled)
    with _forward_hook(route):
        try:
            yield route.report
        finally:
            route.used = True  # An inherited invocation cannot resurrect a retired request.
            if route.cached_plan is not None:
                route.cached_plan.done = True
                route.cached_plan = None
            if isinstance(route, DirectCudaForward):
                route.close_direct()


def mini_connected_cuda_chat_available():
    """Launched Worker capability only; not a measured device or speed result."""
    return mini_cuda_packaged_candidate_present() and callable(mini_connected_cuda_execution)
