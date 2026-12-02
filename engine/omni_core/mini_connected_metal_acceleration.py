"""A measured format-9 Metal routing forward, not a second live generation."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import get_ident
from time import perf_counter
from weakref import WeakKeyDictionary

import torch

from .acceleration import acceleration_enabled
from .connected_regions import ConnectedOmniDecoder
from .cooperative_projection import ProjectionRetirementPending
from .mini_connected_cpu_acceleration import _Projection, _cancel, _current_source, _decode, _projection, _source
from .mini_linear_acceleration import _JOINED, _MAX_PROBE_WORK, _bias, _same, _same_decode_values, _selected_ram_epoch, _source_stamp
from .mini_metal_chat_authority import _selected_grant, _selected_runner
from .mini_metal_packed_runtime import _ARENA_MAX_TILES, _MetalTileUnrepresentable, _SHADER, _stamp, _with_mini_metal_tiles
from .native_device_residency import module_warm


_ROUTING_FORWARD = ContextVar("omni_mini_connected_metal_routing_forward", default=None)
_HISTORY = WeakKeyDictionary()
_RUNNERS = {}  # A failed real retirement retains its loaded decoder and exact window.
_MAX_QUALIFICATION_CHOICES = 32
_MAX_ROUTING_TOKENS = 128  # Whole prompt, not a larger native projection tile.
_OPTIONAL = (RuntimeError, ValueError, TypeError, OSError, OverflowError)


@contextmanager
def _forward_hook(hook):
    from .mini_connected_cached_acceleration import connected_cached_hook

    token = _ROUTING_FORWARD.set(hook)
    try:
        with connected_cached_hook(getattr(hook, "cached_forward", None)):
            yield
    finally:
        _ROUTING_FORWARD.reset(token)


@contextmanager
def _private_comparison():
    # No live planner/frontiers or auto qualification are borrowed by the
    # synthetic decoder calls. GenerationInvocation separately owns metadata.
    from .reply_execution_planner import _REPLY
    from .whole_path_scheduler import _CURRENT, request_qualification_gate

    reply, path, projection = _REPLY.set(None), _CURRENT.set(None), _JOINED.set(None)
    try:
        with _forward_hook(None), request_qualification_gate(lambda: False):
            yield
    finally:
        _JOINED.reset(projection)
        _CURRENT.reset(path)
        _REPLY.reset(reply)


def _optional(error):
    return not isinstance(error, InterruptedError) and getattr(error, "retirement_owner", None) is None


class _DeviceProjection(_Projection):
    minimum_rows, maximum_rows = 2, 32

    def __init__(self, source, kernel, cpu_keys, arena, *, device_keys=None):
        super().__init__(source, kernel, cpu_keys)
        self.arena, self.device_keys = arena, device_keys
        self.device_layer_ids = getattr(source, "device_layer_ids", None)
        self.device_seen, self.device_calls = set(), 0
        self.device_refused = False

    def project_arena(self, layer, source, rows):
        return self.arena.project(source.projection, rows)

    def project(self, layer, source, rows):
        n = len(rows)
        key = id(layer), n
        if (not self.device_refused and self.allows(layer) and self.minimum_rows <= n <= self.maximum_rows and key in self.tested
                and (self.device_layer_ids is None or key[0] in self.device_layer_ids)
                and (self.device_keys is None or key in self.device_keys)):
            _, layout, publication, _ = self.layers[layer]
            if (source.projection.layout is layout and source.revision == publication.revision
                    and n * sum(layout.ranks) * (layout.rows + layout.cols) <= _MAX_PROBE_WORK):
                if self.device_calls == self.max_tiles:
                    self.device_refused = True
                    return super().project(layer, source, rows)
                try:
                    projected = self.project_arena(layer, source, rows.to(torch.float64).contiguous()).tolist()
                except self.unrepresentable:
                    # This submitted tile is already fenced. Its unchanged
                    # exact CPU operation can proceed once, not the forward.
                    self.device_refused = True
                    return super().project(layer, source, rows)
                if self.device_keys is None and not _same(tuple(source.projection.forward(row.tolist()) for row in rows), projected):
                    self.exact = False
                    return None
                self.device_seen.add(key)
                self.device_calls += 1
                return _bias(projected, source.bias)
        return super().project(layer, source, rows)


class _MetalProjection(_DeviceProjection):
    max_tiles = _ARENA_MAX_TILES
    unrepresentable = _MetalTileUnrepresentable


def _routing_forward(source, kernel, cpu_keys, window, forward, cancelled, *, metal_keys=None,
                     projection=_MetalProjection):
    layouts = {id(layer): data[1] for layer, data in source.layers.items()}
    scope = getattr(source, "device_layer_ids", None)
    geometry = tuple({(layouts[owner], n) for owner, n in (metal_keys if metal_keys is not None else cpu_keys)
        if (scope is None or owner in scope) and 2 <= n <= 32
        and n * sum(layouts[owner].ranks) * (layouts[owner].rows + layouts[owner].cols) <= _MAX_PROBE_WORK})
    entered = False

    def route(arena):
        nonlocal entered
        mode = projection(source, kernel, cpu_keys, arena, device_keys=metal_keys)
        entered = True
        with _projection(mode):
            output = forward()
        return output, (mode.exact and not mode.refused and not mode.device_refused,
            frozenset(mode.device_seen), mode.device_calls)

    if geometry:
        try:
            output = window(geometry, route, cancelled)
        except _OPTIONAL as error:
            if entered or not _optional(error):
                raise  # Never restart an operation or drop pending device custody.
        else:
            if output is not None:
                return output
            if entered:
                raise RuntimeError("Mini cannot replay a routing forward after device admission")
    _cancel(cancelled)
    return forward(), None


def _decode_metal(decoder, source, kernel, cpu_keys, window, ids, cue, cancelled, *, metal_keys=None,
                  projection=_MetalProjection):
    observed = None

    def route(model, prompt, memory, forward):
        nonlocal observed
        if model is not decoder or prompt is not ids or memory is not cue:
            return forward()
        output, observed = _routing_forward(source, kernel, cpu_keys, window, forward, cancelled,
            metal_keys=metal_keys, projection=projection)
        return output

    result = _decode(decoder, source, ids, cancelled, _Projection(source, kernel, cpu_keys),
        route=lambda: _forward_hook(route), cue=cue, workspace=True)
    return result, observed


@dataclass(frozen=True)
class _Measured:
    report: dict
    cpu_keys: frozenset = frozenset()
    metal_keys: frozenset = frozenset()


def _refused(status, *, exact=False, calls=0, backend="metal"):
    return _Measured({"exact": exact, "faster": False, "status": status, f"{backend}Batches": calls})


def _bounded_prompt(decoder, ids):
    return (type(ids) is torch.Tensor and ids.device.type == "cpu" and ids.dtype == torch.long and ids.ndim == 2
        and ids.shape[0] == 1 and 2 <= ids.shape[1] <= min(_MAX_ROUTING_TOKENS, decoder.config.max_seq_len - 2))


def _compare(decoder, source, kernel, window, ids, cue, cancelled, *, backend="metal", projection=_MetalProjection):
    _cancel(cancelled)
    whole_bytes = 4 * decoder._forward_window_bytes(1, ids.shape[1] + 2) + 65536
    label = "Metal" if backend == "metal" else backend.upper()
    with source.policy.reserve_ram(whole_bytes, f"Mini private joined {label}/CPU comparison", _optional_coalesced=True), \
            torch.random.fork_rng(devices=[]), _private_comparison():
        rng = torch.get_rng_state()
        reference = _decode(decoder, source, ids, cancelled, cue=cue, workspace=True)
        cpu = _Projection(_current_source(decoder, source, kernel), kernel)
        compiled = _decode(decoder, source, ids, cancelled, cpu, cue=cue, workspace=True)
        if not cpu.exact or cpu.refused or not cpu.seen or not _same_decode_values(reference, compiled):
            return _refused("cpu-reference-refused", backend=backend)
        cpu_keys = frozenset(cpu.seen)
        result, observed = _decode_metal(decoder, _current_source(decoder, source, kernel), kernel, cpu_keys,
            window, ids, cue, cancelled, projection=projection)
        if observed is None:
            return _refused("device-refused", backend=backend)
        exact, metal_keys, calls = observed
        exact = exact and _same_decode_values(reference, result) and torch.equal(torch.get_rng_state(), rng)
        if not exact or not metal_keys:
            return _refused("different-or-refused", exact=exact, calls=calls, backend=backend)
        windows = 1
        timings = {"stock": [], "compiled": [], backend: []}
        for order in (("stock", "compiled", backend), (backend, "compiled", "stock")):
            for arm in order:
                _cancel(cancelled)
                start = perf_counter()
                current = _current_source(decoder, source, kernel)
                if arm == backend:
                    result, observed = _decode_metal(decoder, current, kernel, cpu_keys, window, ids, cue, cancelled,
                        metal_keys=metal_keys, projection=projection)
                    if observed is None:
                        return _refused("device-refused", exact=exact, calls=calls, backend=backend)
                    valid, seen, device_calls = observed
                    exact = exact and valid and seen == metal_keys and device_calls > 0
                    windows += 1
                    calls += device_calls
                elif arm == "compiled":
                    mode = _Projection(current, kernel, cpu_keys)
                    result = _decode(decoder, source, ids, cancelled, mode, cue=cue, workspace=True)
                    exact = exact and mode.exact and not mode.refused and mode.calls > 0
                else:
                    result = _decode(decoder, source, ids, cancelled, cue=cue, workspace=True, stock_acceleration=True)
                timings[arm].append(perf_counter() - start)
                _current_source(decoder, source, kernel)
                exact = exact and _same_decode_values(reference, result) and torch.equal(torch.get_rng_state(), rng)
        fastest_cpu = tuple(map(min, timings["stock"], timings["compiled"]))
        faster = exact and all(0 < new < .95 * old for old, new in zip(fastest_cpu, timings[backend], strict=True))
        return _Measured({"exact": exact, "faster": faster, "status": f"{backend}-faster" if faster else "cpu-retained",
            f"{backend}Batches": calls, f"{backend}Windows": windows,
            "cpuSeconds": fastest_cpu, f"{backend}Seconds": tuple(timings[backend]),
            "stockCpuSeconds": tuple(timings["stock"]), "compiledCpuSeconds": tuple(timings["compiled"])},
            cpu_keys if faster else frozenset(), metal_keys if faster else frozenset())


def compare_joined_metal(decoder, kernel, runner, ids, *, cancelled=None):
    """Diagnostic only. Fences the routing arena before the two cached steps."""
    if not acceleration_enabled():
        return _refused("off").report
    if not _bounded_prompt(decoder, ids):
        raise ValueError("Metal comparison needs one bounded CPU prompt plus two output steps")
    source = _source(decoder, kernel)
    return _compare(decoder, source, kernel,
        lambda geometry, body, stop: _with_mini_metal_tiles(runner, geometry, body, cancelled=stop),
        ids, None, cancelled).report


@dataclass(frozen=True)
class _Choice:
    signature: tuple
    result: _Measured
    program_identity: tuple | None = None


@dataclass
class _History:
    choices: dict = field(default_factory=dict)
    program: object = None


def _remember_device_choice(history, key, choice):
    # Bound the certificates held in memory, not the decoder's lifetime.
    history.choices.pop(key, None)
    history.choices[key] = choice
    if len(history.choices) > _MAX_QUALIFICATION_CHOICES:
        del history.choices[next(iter(history.choices))]


def _qualification_grant_key(decoder, grant):
    # A new Chat renews the lease even if it selected the same budget. Only
    # the numerical/timing decision may carry; each tile still uses the
    # exact current grant, including its renewed epoch and selection digest.
    ram = _selected_ram_epoch(decoder)
    if ram is not None and ram[:4] == tuple(grant[name] for name in ("owner", "pid", "session", "epoch")):
        return ("same-capacity", ram[4], tuple(sorted((key, value) for key, value in grant.items()
            if key not in {"epoch", "selection_sha256"})))
    return ("one-grant", tuple(sorted(grant.items())))


def _program_identity(program):
    return (program.stamp, program.source_sha256, program.identity)


def _measured_source(source):
    return (source.signature, _source_stamp(), ConnectedOmniDecoder._forward_bounded.__code__)


def _retire_runner(decoder, runners=_RUNNERS):
    runner = runners.get(decoder)
    if runner is not None:
        try:
            runner.close()
        except ProjectionRetirementPending:
            raise
        except Exception as error:
            raise ProjectionRetirementPending(runner, error) from error
        del runners[decoder]


def close_joined_metal(decoder):
    _retire_runner(decoder)
    _HISTORY.pop(decoder, None)


def _owned_regional_probe_controls(decoder, payer):
    """Borrow the original worker's reader Events, never its effectful callbacks."""
    from .best_work_controls import BestWorkControlFlags
    from .chat_output_custody import chat_output_finalization_origin
    from .mini_connected_decoder import _MOUNTED_CONTROLLERS

    reference = _MOUNTED_CONTROLLERS.get(decoder)
    brain = None if reference is None else reference()
    if brain is None or brain.decoder is not decoder or brain.resource_policy is not payer:
        return None
    flags = getattr(brain, "_native_search_private_flags", None)
    if type(flags) is not BestWorkControlFlags or flags.brain is not brain or not flags.current():
        return None
    try:
        output = chat_output_finalization_origin(brain)
    except ValueError:
        return None
    if (output is None or output.brain is not brain or output.root is not brain or output.decoder is not decoder
            or output.transport_method != "chat" or output.execution_session is not None
            or output.transport_request_id != flags.request_id or output.turn_id != flags.turn_id
            or flags.worker_ref is None or flags.worker_ref() is not output.worker):
        return None
    session = flags.session

    def current():
        if (not flags.current() or output.worker._active_request != ("chat", flags.request_id)
                or not session.generation_open or session.suspension_freezing or session.self_wait_requested.is_set()
                or any(event.is_set() for event in flags.events)):
            return False
        try:
            output.require()
        except ValueError:
            return False
        return True

    return current


class _ChatForward:
    backend = "metal"
    label = "Metal"
    projection = _MetalProjection
    histories, runners = _HISTORY, _RUNNERS
    runner_program = "_mini_metal_program"

    def __init__(self, decoder, payer, kernel, grant, cancelled):
        self.decoder, self.payer, self.kernel, self.grant = decoder, payer, kernel, grant
        self.cancelled, self.thread = cancelled, get_ident()
        self.used, self.program = False, None
        self.probed, self.cached_plan = False, None
        self.regional_current, self.routing_retry = None, None
        self.live_batches = f"live{self.label.title()}Batches"
        self.report = {"status": "cpu-until-qualified", self.live_batches: 0}

    def _grant(self):
        return _selected_grant(self.payer)

    def _grant_key(self):
        return _qualification_grant_key(self.decoder, self.grant)

    def _runner(self):
        return _selected_runner(self.payer, self.grant)

    def _artifact_stamp(self):
        return _stamp(_SHADER.lstat())

    def _program_current(self, program, stamp):
        return program is not None and program.stamp == stamp and module_warm(self.grant["device_id"], kernel=program.shader)

    def _program_id(self, program):
        return _program_identity(program)

    def _tiles(self, runner, geometry, body, cancelled, live):
        return _with_mini_metal_tiles(runner, geometry, body, cancelled=cancelled,
            expected_grant=self.grant, expected_program=self.program)

    def window(self, geometry, body, cancelled, *, live=False):
        _retire_runner(self.decoder, self.runners)
        runner = self._runner()
        if runner is None:
            return None
        self.runners[self.decoder] = runner
        setattr(runner, self.runner_program, self.program)
        stopped = None
        try:
            return self._tiles(runner, geometry, body, cancelled, live)
        except InterruptedError as error:
            stopped = error
            raise
        finally:
            self.program = getattr(runner, self.runner_program)
            try:
                _retire_runner(self.decoder, self.runners)
            except ProjectionRetirementPending as cleanup:
                if stopped is None:
                    raise
                stopped.retirement_owner, stopped.cleanup_error = runner, cleanup
                raise stopped from cleanup

    def _live_window(self, geometry, body, cancelled):
        current = self.regional_current
        if current is None:
            return self.window(geometry, body, cancelled, live=True)
        if not current():
            return None
        # Recheck after opening the arena, before entering the real forward.
        # An already-entered bounded forward keeps its original Stop/fence.
        return self.window(geometry, lambda arena: body(arena) if current() else None, cancelled, live=True)

    def choice(self, ids, cue, *, cached=False):
        # The accepted input can update the real regional VSA owners before
        # routing. The current loaded closure, not a pre-ACK seal, is priced.
        current = self.regional_current
        if (current is not None and not current()) or self._grant() != self.grant:
            return None
        cue_shape = tuple(cue.shape) if cue is not None else None
        stamp = self._artifact_stamp()
        key = (cached, self._grant_key(), stamp, ids.shape[1], cue_shape)
        history = self.histories.setdefault(self.decoder, _History())
        choice = history.choices.get(key)
        report = self.report.setdefault("cachedDecode", {}) if cached else self.report
        if choice is None and self.probed and (cached or self.routing_retry is None):
            return None
        source = _source(self.decoder, self.kernel)
        if source.policy is not self.payer:
            return None
        signature = _measured_source(source)
        program = history.program
        if program is not None and not self._program_current(program, stamp):
            history.program = program = None
        if choice is not None and choice.signature == signature:
            if choice.program_identity is None:
                report.update(status="cpu-retained")
                return None  # Only this exact source's miss is reusable.
            if program is not None and choice.program_identity == self._program_id(program):
                report.update(choice.result.report, qualificationReused=True)
                self.program = program
                return source, choice
        if self.probed:
            # The other geometry gets exactly one chance, and only against
            # the same live source, artifact and grant that just missed.
            if cached or self.routing_retry != (key[1:], signature):
                return None
            self.routing_retry = None
        self.probed = True
        self.program = program  # Reuse the same separately tracked process program, not a tensor arena.
        whole_input_bytes = 4096 + 8 * (ids.numel() + (0 if cue is None else cue.numel()))
        relinquished = False

        def probe_cancelled():
            nonlocal relinquished
            if self.cancelled is not None and self.cancelled():
                return True
            relinquished = relinquished or (current is not None and not current())
            return relinquished

        try:
            with self.payer.reserve_ram(whole_input_bytes, f"Mini private {self.label} probe coordinates", _optional_coalesced=True):
                probe = torch.arange(3, 3 + ids.numel(), dtype=torch.long, device="cpu").reshape_as(ids)
                probe = probe.remainder(self.decoder.config.vocab_size)
                probe_cue = (None if cue is None else torch.linspace(-.125, .125, cue.numel(),
                    dtype=torch.float32, device="cpu").reshape(cue_shape))
                compare = _compare
                if cached:
                    from .mini_connected_cached_acceleration import compare_cached_device
                    compare = compare_cached_device
                result = compare(self.decoder, source, self.kernel, self.window, probe, probe_cue,
                    self.cancelled if current is None else probe_cancelled,
                    backend=self.backend, projection=self.projection)
        except InterruptedError as error:
            if (not relinquished or getattr(error, "retirement_owner", None) is not None
                    or self.cancelled is not None and self.cancelled()):
                raise
            return None  # Steer/Suspend/quiet completion belong to the real Chat, not this probe.
        except _OPTIONAL as error:
            if not _optional(error):
                raise
            result = _refused("device-refused", backend=self.backend)
        _cancel(self.cancelled)
        if (relinquished or self._grant() != self.grant or signature != _measured_source(_current_source(self.decoder, source, self.kernel))
                or self._artifact_stamp() != stamp or current is not None and not current()):
            return None
        program = self.program
        if not self._program_current(program, stamp):
            program = None
        history.program = program
        won = program is not None and result.report.get("exact") is True and result.report["faster"] and bool(result.metal_keys)
        choice = _Choice(signature, result, self._program_id(program) if won else None)
        _remember_device_choice(history, key, choice)
        report.update(result.report, qualificationReused=False)
        if cached and not won and current is not None and source.device_layer_ids:
            self.routing_retry = (key[1:], signature)
        return (source, choice) if won else None

    def cached_forward(self, decoder, window, cue, cache, forward):
        plan = self.cached_plan
        return forward() if plan is None else plan(decoder, window, cue, cache, forward)

    def __call__(self, decoder, ids, cue, forward):
        width = self.decoder.config.idea_dim
        if (self.used or decoder is not self.decoder or self.thread != get_ident() or not acceleration_enabled()
                or torch.is_grad_enabled() or not _bounded_prompt(decoder, ids)
                or cue is not None and (type(cue) is not torch.Tensor or cue.device.type != "cpu" or cue.dtype != torch.float32
                    or tuple(cue.shape) not in ((width,), (1, width)))):
            return forward()
        self.used = True
        _cancel(self.cancelled)
        if self.backend in ("metal", "vulkan") and getattr(self.payer, "_mini_regional_projection", None) is not None:
            self.regional_current = _owned_regional_probe_controls(self.decoder, self.payer)
            if self.regional_current is None:
                return forward()
        try:
            from .mini_connected_cached_acceleration import OwnedCachedDevice
            cached = self.choice(ids, cue, cached=True)
            if cached is not None:
                source, choice = cached
                self.cached_plan = OwnedCachedDevice(self, source, choice.result, ids, cue, window_allowed=self.regional_current)
        except _OPTIONAL as error:
            if not _optional(error):
                raise
        try:
            selected = self.choice(ids, cue)
        except _OPTIONAL as error:
            if not _optional(error):
                raise
            selected = None
        if selected is None:
            _cancel(self.cancelled)
            return forward()
        source, choice = selected
        output, observed = _routing_forward(source, self.kernel, choice.result.cpu_keys, self._live_window,
            forward, self.cancelled, metal_keys=choice.result.metal_keys, projection=self.projection)
        if observed is not None and observed[0] and observed[2] > 0:
            self.report.update({"status": f"{self.backend}-routed", self.live_batches: observed[2]})
        else:
            self.report.update(status="cpu-retained")
        return output


@contextmanager
def mini_connected_metal_execution(decoder, source, kernel, *, cancelled=None):
    """Borrow, never issue, the original Main request's selected Metal grant."""
    _retire_runner(decoder)
    grant = _selected_grant(source.policy)
    if grant is None or _ROUTING_FORWARD.get() is not None:
        yield None
        return
    route = _ChatForward(decoder, source.policy, kernel, grant, cancelled)
    with _forward_hook(route):
        try:
            yield route.report
        finally:
            route.used = True  # An inherited context cannot resurrect the request.
            if route.cached_plan is not None:
                route.cached_plan.done = True
                route.cached_plan = None
