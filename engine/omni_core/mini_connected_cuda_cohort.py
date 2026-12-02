"""One stock CPU-owned Connected Mini cached operation with routed CUDA tiles."""
from contextlib import contextmanager
from types import MappingProxyType, SimpleNamespace
from threading import Lock, get_ident
from weakref import WeakKeyDictionary

import torch

from .acceleration import acceleration_enabled
from .mini_connected_cpu_acceleration import _cancel, _projection, _regional_projection_layers
from .mini_connected_metal_acceleration import (_ChatForward, _DeviceProjection, _OPTIONAL,
    _ROUTING_FORWARD, _bounded_prompt, _forward_hook, _optional, _qualification_grant_key)
from .mini_cuda_chat_authority import mini_cuda_cohort_runner, selected_mini_cuda_chat_cohort
from .mini_cuda_packed_runtime import (_CudaTileUnrepresentable, _MAX_TILES, _with_mini_cuda_tiles,
    mini_cuda_artifact_identity, mini_cuda_program_is_current)
from .mini_linear_acceleration import _MAX_PROBE_WORK


def _run_cohort_arenas(geometry, open_one, body, cancelled=None, ready=None):
    """Enter the real caller only after every distinct arena is ready.

    Nested owner scopes retire in reverse order. A refusal before entry may
    retain CPU; there is no re-run if delivery or cleanup fails after entry.
    """
    devices = tuple(device for device, _ in geometry)
    if not devices or len(set(devices)) != len(devices) or any(not shapes for _, shapes in geometry):
        raise ValueError("Mini CUDA cohort needs the complete distinct device geometry")
    arenas, admitted, entered = {}, set(), False

    def step(index):
        nonlocal entered
        _cancel(cancelled)
        if index == len(devices):
            if entered:
                raise RuntimeError("Mini CUDA cohort cannot enter its forward twice")
            if ready is not None and not ready():
                return None
            entered = True
            return body(MappingProxyType(arenas))
        device, shapes = geometry[index]

        def own(arena):
            if device in admitted:
                raise RuntimeError("Mini CUDA cohort cannot reuse an entered arena callback")
            admitted.add(device)
            arenas[device] = arena
            try:
                return step(index + 1)
            finally:
                arenas.pop(device)

        result = open_one(device, shapes, own)
        if result is None and entered:
            raise RuntimeError("Mini CUDA cohort lost a result after its native forward entered")
        return result

    try:
        return step(0)
    except _OPTIONAL as error:
        if entered or not _optional(error):
            raise
        return None


class _CohortProjection(_DeviceProjection):
    minimum_rows, maximum_rows = 1, 32
    unrepresentable = _CudaTileUnrepresentable

    def __init__(self, source, kernel, cpu_keys, arenas, targets, *, keys=None):
        super().__init__(source, kernel, cpu_keys, arenas, device_keys=keys)
        self.targets = targets
        self.device_layer_ids = frozenset(targets)
        self.max_tiles = _MAX_TILES * len(arenas)

    def project_arena(self, layer, source, rows):
        return self.arena[self.targets[id(layer)]].project(source.projection, rows)


def _owned_cohort_tiles(source, kernel, cpu_keys, assignment, open_one, forward, cancelled, keys=None, *, window=None):
    targets = dict(assignment)
    layouts = {id(layer): record[1] for layer, record in source.layers.items()}
    if len(targets) != len(assignment) or not set(targets).issubset(layouts):
        raise ValueError("Mini CUDA cohort has an ambiguous or foreign regional layer owner")
    by_device = {device: {} for device in sorted(set(targets.values()))}
    elected = cpu_keys if keys is None else keys
    for owner, rows in sorted(elected):
        device = targets.get(owner)
        if device is None or not 1 <= rows <= 32 or (owner, rows) not in cpu_keys:
            continue
        layout = layouts[owner]
        if rows * sum(layout.ranks) * (layout.rows + layout.cols) <= _MAX_PROBE_WORK:
            by_device[device][layout, rows] = None

    if not by_device or any(not shapes or len(shapes) > _MAX_TILES for shapes in by_device.values()):
        _cancel(cancelled)
        return forward(), (False, frozenset(), 0)

    def dispatch(arenas):
        mode = _CohortProjection(source, kernel, cpu_keys, arenas, targets, keys=keys)
        with _projection(mode):
            result = forward()
        covered = {targets[owner] for owner, _ in mode.device_seen}
        return result, (mode.exact and not mode.refused and not mode.device_refused and covered == set(by_device),
                        frozenset(mode.device_seen), mode.device_calls)

    geometry = tuple((device, tuple(shapes)) for device, shapes in by_device.items())
    result = (_run_cohort_arenas(geometry, open_one, dispatch, cancelled) if window is None else window(geometry, dispatch, cancelled))
    if result is None:
        _cancel(cancelled)
        return forward(), (False, frozenset(), 0)
    return result


_HISTORY = WeakKeyDictionary()
_RUNNERS = {}


def _retire_cohort(decoder):
    from .cooperative_projection import ProjectionRetirementPending

    runners = _RUNNERS.get(decoder)
    if runners is None:
        return
    pending = None
    for device in reversed(tuple(runners)):
        runner = runners[device]
        try:
            runner.close()
        except BaseException as error:
            if pending is None:
                pending = error if isinstance(error, ProjectionRetirementPending) else ProjectionRetirementPending(runner, error)
        else:
            del runners[device]
    if not runners:
        del _RUNNERS[decoder]
    if pending is not None:
        raise pending


def close_cuda_cohort(decoder):
    _retire_cohort(decoder)
    _HISTORY.pop(decoder, None)


class _CohortForward(_ChatForward):
    backend, label = "cudaCohort", "CudaCohort"
    histories, runners = _HISTORY, _RUNNERS
    projection = _CohortProjection

    def _grant(self):
        return selected_mini_cuda_chat_cohort(self.payer)

    def _grant_key(self):
        return tuple(_qualification_grant_key(self.decoder, row) for row in self.grant)

    def _artifact_stamp(self):
        return mini_cuda_artifact_identity()

    def _program_current(self, program, stamp):
        return (type(program) is tuple and len(program) == len(self.grant)
            and all(mini_cuda_program_is_current(module, grant) and
                (module.artifact.binary_stamp, module.artifact.manifest_stamp, module.artifact.source_stamps) == stamp
                for module, grant in zip(program, self.grant, strict=True)))

    def _program_id(self, program):
        return tuple((module.device_id, module.execution_device, id(module.kernel), module.artifact.manifest["sha256"])
                     for module in program)

    def window(self, geometry, body, cancelled, *, live=False):
        _retire_cohort(self.decoder)
        if self._grant() != self.grant or (live and not self._program_current(self.program, self._artifact_stamp())):
            return None
        if tuple(device for device, _ in geometry) != tuple(grant["device_id"] for grant in self.grant):
            return None
        previous = self.program
        choices = {grant["device_id"]: (grant, None if previous is None else previous[index])
                   for index, grant in enumerate(self.grant)}
        runners, learned, failure = {}, {}, None
        _RUNNERS[self.decoder] = runners

        def open_one(device, shapes, visit):
            runner = mini_cuda_cohort_runner(self.payer, self.grant, device)
            if runner is None:
                return None
            runners[device] = runner
            grant, program = choices[device]
            runner._mini_cuda_program = program
            try:
                return _with_mini_cuda_tiles(runner, shapes, visit, cancelled=cancelled, expected_grant=dict(grant),
                    expected_program=program, allow_cpu_result=live)
            finally:
                learned[device] = runner._mini_cuda_program

        try:
            result = _run_cohort_arenas(geometry, open_one, body, cancelled, ready=lambda: self._grant() == self.grant)
            if result is not None:
                if self._grant() != self.grant:
                    raise RuntimeError("Mini CUDA cohort changed after its native forward entered")
                actual = tuple(learned[grant["device_id"]] for grant in self.grant)
                if any(program is None for program in actual):
                    raise RuntimeError("Mini CUDA cohort did not retain every original native program")
                if previous is None or any(new is not old for new, old in zip(actual, previous, strict=True)):
                    self.program = actual
            return result
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                _retire_cohort(self.decoder)
            except BaseException as cleanup:
                if failure is None:
                    raise
                failure.retirement_owner = getattr(cleanup, "retirement_owner", self)
                failure.cleanup_error = cleanup
                raise failure from cleanup

    def cached_tiles(self, decoder, source, kernel, cpu_keys, window, projection, forward, cancelled, rows, keys=None):
        scope = self.payer._mini_regional_cuda_projection_cohort
        active = {grant["device_id"] for grant in self.grant}
        assignment = tuple((owner, device) for device, regions in scope if device in active
            for owner in _regional_projection_layers(decoder, source.layers, (device, regions)))
        return _owned_cohort_tiles(source, kernel, cpu_keys, assignment, None, forward, cancelled, keys, window=window)

    def __call__(self, decoder, ids, cue, forward):
        # Only the proved original cached loop can borrow a cohort. The local
        # routing/conditioning forward remains the stock single CPU call.
        width = self.decoder.config.idea_dim
        if (self.used or decoder is not self.decoder or self.thread != get_ident() or not acceleration_enabled()
                or torch.is_grad_enabled() or not _bounded_prompt(decoder, ids)
                or cue is not None and (type(cue) is not torch.Tensor or cue.device.type != "cpu" or cue.dtype != torch.float32
                    or tuple(cue.shape) not in ((width,), (1, width)))):
            return forward()
        self.used = True
        _cancel(self.cancelled)
        try:
            from .mini_connected_cached_acceleration import CachedDeviceChoice, OwnedCachedDevice
            selected = self.choice(ids, cue, cached=True)
            if selected is not None:
                source, choice = selected
                if type(choice.result) is CachedDeviceChoice:
                    self.cached_plan = OwnedCachedDevice(self, source, choice.result, ids, cue)
        except _OPTIONAL as error:
            if not _optional(error):
                raise
        _cancel(self.cancelled)
        return forward()


class MiniCudaBranchProjection:
    """Each joined branch borrows only its distinct, already selected GPU."""
    def __init__(self, route, source, lanes, programs, stamp):
        self.route, self.source, self.lanes, self.programs, self.stamp = route, source, lanes, programs, stamp
        # A narrower wave still checks the full published cohort. Keep each
        # chosen lane's program bound to its original physical grant, not its
        # new position after dropping a lane that cannot price a branch tile.
        by_device = {grant["device_id"]: program for grant, program in zip(route.grant, programs, strict=True)}
        self.lane_programs = tuple(by_device[grant["device_id"]] for grant, *_ in lanes)
        self.width, self.lock = len(lanes), Lock()
        self.devices = tuple(grant.get("execution_device") for grant, *_ in lanes)

    @property
    def identity(self):
        return (self.route._grant_key(), self.stamp, self.route._program_id(self.programs),
                tuple((grant["device_id"], tuple(sorted(keys))) for grant, _, _, keys in self.lanes))

    def budgets(self):
        return [{"deviceId": grant["device_id"], "memoryGroupId": grant["memory_group_id"], "kind": "gpu",
                 "enabled": True, "ceilingBytes": grant["ceiling"], "autoIncrease": False,
                 "selection": (grant["epoch"], grant["selection_sha256"])} for grant, *_ in self.lanes]

    def observe(self, name, reading):
        from .mini_cuda_chat_authority import _CudaProjectionBudget

        if self.route._grant() != self.route.grant:
            return None
        grant = next((grant for grant, *_ in self.lanes if grant["execution_device"] == name), None)
        if grant is None:
            return None
        observed = _CudaProjectionBudget(self.route.payer, grant).device_resources.device_budget(name, reading, fresh=True)
        if (observed.get("backend") != "cuda" or observed.get("sharedWithRam") is not False
                or observed.get("deviceId") != grant["device_id"] or observed.get("memoryGroupId") != grant["memory_group_id"]
                or observed.get("allocatorMeasurementVerified") is not True or self.route._grant() != self.route.grant):
            return None
        return observed

    def run(self, lane, request, stopped, forward):
        from .cooperative_projection import ProjectionRetirementPending

        route = self.route
        if (not acceleration_enabled() or request.decoder is not route.decoder or stopped()
                or route._grant() != route.grant or route._artifact_stamp() != self.stamp
                or not route._program_current(self.programs, self.stamp)):
            return False
        grant, targets, shapes, keys = self.lanes[lane]
        device, program = grant["device_id"], self.lane_programs[lane]
        runner = mini_cuda_cohort_runner(route.payer, route.grant, device)
        if runner is None:
            return False
        with self.lock:
            pending = _RUNNERS.setdefault(route.decoder, {})
            if device in pending:
                raise RuntimeError("Best Work CUDA lane still owns an earlier window")
            pending[device] = runner
        entered, failure = False, None
        def body(arena):
            nonlocal entered
            if entered:
                raise RuntimeError("Best Work CUDA lane cannot enter the branch twice")
            entered = True
            mode = _CohortProjection(self.source, route.kernel, keys, {device: arena}, targets, keys=keys)
            with _projection(mode):
                forward()
            return bool(mode.exact and not mode.refused and not mode.device_refused and mode.device_calls)
        try:
            try:
                return _with_mini_cuda_tiles(runner, shapes, body, cancelled=stopped, expected_grant=grant,
                    expected_program=program, allow_cpu_result=True) is True
            except _OPTIONAL as error:
                if entered or not _optional(error):
                    raise
                return False
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                runner.close()
            except BaseException as cleanup:
                if failure is None:
                    raise ProjectionRetirementPending(runner, cleanup) from cleanup
                failure.retirement_owner, failure.cleanup_error = runner, cleanup
                raise failure from cleanup
            else:
                with self.lock:
                    del pending[device]
                    if not pending:
                        del _RUNNERS[route.decoder]


def prepare_mini_best_work_cuda_lanes(decoder, closure):
    """Read the exact admitted cohort and original resident regional owners."""
    from .mini_native_linear import MiniNativeLinear

    route = _ROUTING_FORWARD.get()
    if type(route) is not _CohortForward or route.decoder is not decoder or decoder in _RUNNERS:
        return None
    history = _HISTORY.get(decoder)
    programs = None if history is None else history.program
    if programs is None or route._grant() != route.grant:
        return None
    stamp = route._artifact_stamp()
    if not route._program_current(programs, stamp):
        return None
    layers = {layer: (layer.owner, layer.owner.layout, layer.owner._publication, layer._pager)
              for _, layer in closure["modules"] if type(layer) is MiniNativeLinear}
    owned = {owner for _, owner in closure["owners"]}
    if not layers or any(record[0] not in owned for record in layers.values()):
        return None
    layouts = {id(layer): record[1] for layer, record in layers.items()}
    scopes = dict(route.payer._mini_regional_cuda_projection_cohort)
    lanes = []
    for grant in route.grant:
        device = grant["device_id"]
        if device not in scopes:
            return None
        native = _regional_projection_layers(decoder, layers, (device, scopes[device]))
        rows = {owner: layouts[owner] for owner in sorted(native)
                if sum(layouts[owner].ranks) * (layouts[owner].rows + layouts[owner].cols) <= _MAX_PROBE_WORK}
        shapes = tuple(dict.fromkeys((layout, 1) for layout in rows.values()))
        if not shapes or len(shapes) > _MAX_TILES:
            continue  # This selected device cannot admit a bounded branch tile set.
        lanes.append((grant, {owner: device for owner in rows}, shapes, frozenset((owner, 1) for owner in rows)))
    if len(lanes) < 2:
        return None
    return MiniCudaBranchProjection(route, SimpleNamespace(layers=layers), tuple(lanes), programs, stamp)


@contextmanager
def mini_connected_cuda_cohort_execution(decoder, source, kernel, *, cancelled=None):
    _retire_cohort(decoder)
    grant = None if _ROUTING_FORWARD.get() is not None else selected_mini_cuda_chat_cohort(source.policy)
    if grant is None:
        yield None
        return
    route = _CohortForward(decoder, source.policy, kernel, grant, cancelled)
    failure = None
    with _forward_hook(route):
        try:
            yield route.report
        except BaseException as error:
            failure = error
            raise
        finally:
            route.used = True
            if route.cached_plan is not None:
                route.cached_plan.done = True
                route.cached_plan = None
            try:
                _retire_cohort(decoder)
            except BaseException as cleanup:
                if failure is None:
                    raise
                failure.retirement_owner = getattr(cleanup, "retirement_owner", route)
                failure.cleanup_error = cleanup
                raise failure from cleanup
