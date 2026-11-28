"""Measured device routing of one owned format-8 Mini Chat."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import get_ident
from time import perf_counter
from weakref import WeakKeyDictionary

import torch

from .acceleration import acceleration_enabled, acceleration_scope
from .generation_invocation import GenerationInvocation, GenerationMetadataOwner, current_generation_invocation
from .mini_connected_cpu_acceleration import _Projection, _projection
from .mini_connected_metal_acceleration import (_ChatForward, _Measured, _MetalProjection, _optional,
    _private_comparison, _qualification_grant_key, _remember_device_choice, _retire_runner, _routing_forward)
from .mini_linear_acceleration import _decoder_signature, _private_rotary_tables, _same_decode_values, _stock_rotaries
from .mini_metal_chat_authority import _selected_grant
from .mini_native_decoder import mini_decoder_owners
from .mini_native_kernel import _MiniCpuKernel, installed_mini_cpu_kernel
from .mini_native_linear import MiniNativeLinear
from .mini_paged_owner import MiniPagedProjection
from .mini_solo_cached_metal import (_LAST_CUDA_APPEND_STEP, _MAX_CACHED_PROMPT, cached_device_forward, private_cached_prefix, private_prefill_receipt,
    require_append_cache, same_cache_append, solo_cached_forward)
from .model import OmniDecoder
from .offload import MIB, ResourcePolicy


_SOLO_FORWARD = ContextVar("omni_mini_solo_metal_routing", default=None)
_HISTORY = WeakKeyDictionary()
_PENDING = {}  # Keep unresolved device/RAM cleanup on the original decoder.
_MAX_PROMPT = _MAX_CACHED_PROMPT
_FIRST_APPEND = (1,)
_TAIL_APPEND = tuple(range(2, _LAST_CUDA_APPEND_STEP + 1))
_OPTIONAL_ERRORS = (RuntimeError, ValueError, TypeError, OSError, OverflowError)


def _stop(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini device routing was cancelled")


@contextmanager
def _solo_forward(callback):
    token = _SOLO_FORWARD.set(callback)
    try:
        yield
    finally:
        _SOLO_FORWARD.reset(token)


@dataclass(frozen=True)
class _Source:
    signature: tuple
    policy: ResourcePolicy
    layers: dict
    rotaries: tuple
    generations: tuple
    cache_demand: bytes | None = None
    append_class: tuple | None = None


def _source(decoder, payer, *, retained_cache=None, measure_demand=False, normalize=False):
    owners = mini_decoder_owners(decoder)
    weights, working = decoder.native_core_pager, decoder._working_pager()
    if (type(decoder) is not OmniDecoder or decoder.training or decoder.config.max_seq_len < 5
            or type(payer) is not ResourcePolicy or payer.execution_device != "cpu"
            or weights.shared_resource_policy is not payer or working.resource_policy is not payer
            or weights._closed or weights.accelerator_hot_bytes or working._closed
            or retained_cache is None and working.status()["livePages"]
            or working._retained_context_pools or not 1 <= len(owners) <= 4096
            or any(weights._owners[owner].pins or weights._owners[owner].scoped_learning_observers
                or owner._active_update is not None or owner._publication is None or owner._poisoned for owner in owners)):
        raise ValueError("Mini Metal needs the quiescent original format-8 CPU closure")
    demand, append_class = None, None
    if retained_cache is not None:
        checked = require_append_cache(decoder, retained_cache, measure_demand=measure_demand, normalize=normalize)
        if normalize:
            demand, append_class = checked
        else:
            demand = checked
    packed_bytes = sum(owner._inference_snapshot_sizes()[1] if type(owner) is MiniPagedProjection else 2 * owner.length
        for owner in owners)
    modules = tuple(decoder.named_modules())
    layers = {layer: (layer.owner, layer.owner.layout, layer.owner._publication, layer._pager)
        for _, layer in modules if type(layer) is MiniNativeLinear}
    rotaries, signature = _stock_rotaries(decoder), _decoder_signature(decoder)
    if (not layers or not {item[0] for item in layers.values()} <= set(owners) or packed_bytes > 8 * MIB
            or rotaries is None or signature is None or any(module.training for _, module in modules)):
        raise ValueError("Mini Metal qualification exceeds its bounded native decoder scope")
    generations = tuple((name, owner) for name, owner in modules if isinstance(owner, GenerationMetadataOwner))
    return _Source(signature, payer, layers, rotaries, generations, demand, append_class)


def _current(decoder, source, *, retained_cache=None, measure_demand=False, normalize=False):
    current = _source(decoder, source.policy, retained_cache=retained_cache, measure_demand=measure_demand, normalize=normalize)
    if current.signature != source.signature:
        raise ValueError("Mini Metal routing lost its exact decoder source")
    return current


def _decode(decoder, source, ids, cue, cancelled, *, mode=None, route=None, stock=False,
            cached=False, prefill=None, witness_cache=False, append_steps=(), step_timing=None, append_demands=None,
            append_class_required=None):
    _stop(cancelled)
    frame = GenerationInvocation(source.generations, restored={name: {} for name, _ in source.generations})
    captured = None
    appended = {}

    def begin_cache(model, window, memory, body):
        nonlocal captured
        if model is not decoder or tuple(window.shape) != tuple(ids.shape) or memory is not cue or not torch.equal(window, ids):
            return body()
        result = body() if prefill is None else prefill(body)
        if witness_cache:
            captured = private_prefill_receipt(decoder, result)
        return result

    def append_cache(model, window, memory, cache, body, *, step):
        if (step not in append_steps or model is not decoder or tuple(window.shape) != (1, ids.shape[1] + step) or memory is not cue
                or not torch.equal(window[:, :ids.shape[1]], ids) or cache.length != window.shape[1] - 1
                or decoder._generation_signature(cue) != cache.signature):
            return body()
        start = perf_counter() if step_timing is not None and prefill is not None else None
        demand, append_class = None, None
        if prefill is not None or witness_cache or append_demands is not None:
            current = _current(decoder, source, retained_cache=cache, measure_demand=append_steps == _TAIL_APPEND,
                normalize=witness_cache and append_steps == _TAIL_APPEND or append_class_required is not None)
            demand, append_class = current.cache_demand, current.append_class
            if (append_demands is not None and demand != append_demands[step]
                    or append_class_required is not None and append_class != append_class_required):
                return body()
        before = private_prefill_receipt(decoder, (None, cache), borrowed=cache) if witness_cache else None
        if step_timing is not None and start is None:
            start = perf_counter()  # CPU incumbent does not pay the optional CUDA guard in its step time.
        result = body() if prefill is None else prefill(body, cache, step)
        if same_cache_append(cache, result[1]):
            if start is not None:
                step_timing[step] = perf_counter() - start
            appended[step] = (demand, before, private_prefill_receipt(decoder, result, borrowed=cache),
                append_class) if witness_cache else None
        # When stock instead rebuilds, let the real private loop acquire and
        # retire its returned cache. The incomplete append proof fails below.
        return result

    try:
        with frame.activate(), _private_rotary_tables(source.rotaries), torch.no_grad(), \
                acceleration_scope(stock or mode is not None), (_projection(mode) if mode is not None else nullcontext()):
            with _solo_forward(route):
                forward = decoder(ids, memory_bias=cue, use_global_workspace=True)
            _stop(cancelled)
            observing = prefill is not None or witness_cache or step_timing is not None
            horizon = append_steps[-1] + 1 if append_steps else 2
            with solo_cached_forward(begin_cache if observing and not append_steps else None,
                    append=append_cache if append_steps and observing else None):
                tokens, scores = decoder.generate(ids, memory_bias=cue, max_new_tokens=horizon, seed=431,
                    use_cache=True, cancelled=cancelled, allow_cached_execution=cached)
            _stop(cancelled)
            if tokens.shape != (1, ids.shape[1] + horizon) or len(scores) != horizon:
                raise ValueError("Mini device comparison did not complete its bounded output profile")
            values = (tuple(forward[field] for field in ("logits", "hidden", "action_logits", "workspace")), tokens, scores,
                decoder.last_generation_neural_state, decoder.last_generation_cache_mode, decoder.last_generation_stop_reason)
            if append_steps and observing and tuple(appended) != append_steps:
                raise ValueError("Mini device comparison did not append each original CPU cache")
            if append_steps and witness_cache:
                captured = tuple(appended.items())
            if witness_cache and captured is None:
                raise ValueError("Mini device comparison did not observe the complete cache operation")
            return (*values, captured) if witness_cache else values
    finally:
        frame.close_ultra_activity()


def _device_decode(decoder, source, kernel, cpu_keys, window, ids, cue, cancelled, *, tested=None,
                   projection=_MetalProjection, cached=False, witness_cache=False, append_steps=(), step_timing=None,
                   append_demands=None, continuation=None):
    observed = {}

    def route(model, prompt, memory, body):
        if model is not decoder or prompt is not ids or memory is not cue:
            return body()
        output, observed[0] = _routing_forward(source, kernel, cpu_keys, window, body, cancelled, metal_keys=None if tested is None else tested[0],
            projection=projection)
        return output

    def prefill(body, cache=None, step=0):
        output, observed[step] = cached_device_forward(source, kernel, cpu_keys, window, body, cancelled,
            projection=projection, device_keys=None if tested is None else tested[step], append_cache=cache,
            append_recipe=None if continuation is None else continuation[1])
        return output

    values = _decode(decoder, source, ids, cue, cancelled, mode=_Projection(source, kernel, cpu_keys),
        route=None if cached else route, prefill=prefill if cached else None, cached=cached,
        witness_cache=witness_cache, append_steps=append_steps, step_timing=step_timing, append_demands=append_demands,
        append_class_required=None if continuation is None else continuation[0])
    return values, observed


def _refused(status, backend):
    return _Measured({"status": status, "exact": False, "faster": False, f"{backend}Batches": 0})


@dataclass(frozen=True)
class _SoloMeasured(_Measured):
    append_keys: tuple = ()
    append_demands: tuple = ()
    continuation: tuple | None = None


def _compare(decoder, source, kernel, window, ids, cue, cancelled, *, backend="metal", projection=_MetalProjection,
             cached=False, append_steps=()):
    _stop(cancelled)
    if append_steps and (backend not in {"cuda", "metal"} or not cached or append_steps not in (_FIRST_APPEND, _TAIL_APPEND)):
        raise ValueError("A Mini cache append needs an exact device comparison")
    horizon = append_steps[-1] + 1 if append_steps else 2
    if ids.shape[1] + horizon > decoder.config.max_seq_len:
        return _refused("outside-context", backend)
    profiles = append_steps or (0,)
    price_steps = append_steps == _TAIL_APPEND
    whole = 4 * decoder._forward_window_bytes(1, ids.shape[1] + horizon) + 65536
    with source.policy.reserve_ram(whole, f"Mini private solo {backend} comparison", _optional_coalesced=True), \
            torch.random.fork_rng(devices=[]), _private_comparison(), _solo_forward(None), \
            (private_cached_prefix() if cached else nullcontext()), \
            (decoder._working_pager().activate(cancelled or (lambda: False)) if cached else nullcontext()):
        rng = torch.get_rng_state()

        def exact(values):
            return _same_decode_values(reference, values) and torch.equal(torch.get_rng_state(), rng)

        reference = _decode(decoder, source, ids, cue, cancelled, stock=cached, cached=cached, witness_cache=cached,
            append_steps=append_steps)
        cpu = _Projection(_current(decoder, source), kernel)
        compiled = _decode(decoder, source, ids, cue, cancelled, mode=cpu, cached=cached, witness_cache=cached,
            append_steps=append_steps)
        if not cpu.exact or cpu.refused or not cpu.seen or not exact(compiled):
            return _refused("cpu-reference-refused", backend)
        cpu_keys = frozenset(cpu.seen)
        candidate, warm = _device_decode(decoder, _current(decoder, source), kernel, cpu_keys, window, ids, cue,
            cancelled, projection=projection, cached=cached, witness_cache=cached, append_steps=append_steps)
        if tuple(warm) != profiles or any(value is None or not all(value) for value in warm.values()) or not exact(candidate):
            return _refused("device-refused", backend)
        tested = {step: warm[step][1] for step in profiles}
        calls = sum(warm[step][2] for step in profiles)
        demands = {step: proof[0] for step, proof in reference[-1]} if price_steps else None
        continuation = None
        if price_steps:
            classes = tuple(proof[3] for _, proof in reference[-1])
            traces = tuple(warm[step][3] for step in profiles)
            if classes[0] is not None and all(value == classes[0] for value in classes) and all(value == traces[0] for value in traces):
                continuation = (classes[0], traces[0])
        if demands is not None and (tuple(demands) != profiles or any(type(value) is not bytes for value in demands.values())):
            return _refused("append-demand-refused", backend)
        if cached:
            reference = reference[:-1]  # Cold cache byte proof is not counted in private timing.
        timings = {"stock": [], "compiled": [], "device": []}
        step_timings = {arm: [] for arm in timings}
        for order in (("stock", "compiled", "device"), ("device", "compiled", "stock")):
            for arm in order:
                start = perf_counter()
                current = _current(decoder, source)
                by_step = {} if price_steps else None
                if arm == "device":
                    values, observed = _device_decode(decoder, current, kernel, cpu_keys, window, ids, cue, cancelled,
                        tested=tested, projection=projection, cached=cached, append_steps=append_steps, step_timing=by_step,
                        append_demands=demands, continuation=continuation)
                    if (tuple(observed) != profiles or any(value is None or not value[0] or not value[2] or value[1] != tested[step]
                            for step, value in observed.items())):
                        return _refused("device-refused", backend)
                    if continuation is not None and any(value[3] != continuation[1] for value in observed.values()):
                        continuation = None
                    calls += sum(value[2] for value in observed.values())
                elif arm == "compiled":
                    cpu = _Projection(current, kernel, cpu_keys)
                    values = _decode(decoder, current, ids, cue, cancelled, mode=cpu, cached=cached,
                        append_steps=append_steps, step_timing=by_step, append_demands=demands)
                    if cpu.refused or not cpu.exact or not cpu.calls:
                        return _refused("cpu-reference-refused", backend)
                else:
                    values = _decode(decoder, current, ids, cue, cancelled, stock=True, cached=cached,
                        append_steps=append_steps, step_timing=by_step, append_demands=demands)
                timings[arm].append(perf_counter() - start)
                if price_steps:
                    if tuple(by_step) != profiles:
                        return _refused("append-profile-refused", backend)
                    step_timings[arm].append(by_step)
                _current(decoder, source)
                if not exact(values):
                    return _refused("not-exact", backend)
        incumbent = tuple(map(min, timings["stock"], timings["compiled"]))
        faster = all(0 < trial < .95 * cpu for cpu, trial in zip(incumbent, timings["device"], strict=True))
        if price_steps:
            faster = faster and all(0 < device[step] < .95 * min(stock[step], compiled[step])
                for stock, compiled, device in zip(step_timings["stock"], step_timings["compiled"], step_timings["device"], strict=True)
                for step in profiles)
        metal_keys = frozenset().union(*tested.values()) if faster else frozenset()
        return _SoloMeasured({"status": f"{backend}-faster" if faster else "cpu-retained", "exact": True, "faster": faster,
            f"{backend}Batches": calls, "cpuSeconds": incumbent, f"{backend}Seconds": tuple(timings["device"])},
            cpu_keys if faster else frozenset(), metal_keys,
            tuple(tested.items()) if append_steps and faster else (),
            tuple(demands.items()) if demands is not None and faster else (), continuation if faster else None)


@dataclass(frozen=True)
class _Choice:
    signature: tuple
    measured: _Measured
    program_identity: tuple | None


@dataclass
class _History:
    choices: dict = field(default_factory=dict)
    program: object = None


def close_solo_projection(decoder):
    _retire_runner(decoder, _PENDING)
    _HISTORY.pop(decoder, None)


def _stage(cached, append_steps):
    if append_steps:
        return "cachedAppend" if append_steps == _FIRST_APPEND else "cachedAppendTail"
    return "cachedPrefill" if cached else "routing"


class _LiveForward(_ChatForward):
    histories, runners = _HISTORY, _PENDING

    def __init__(self, *args):
        super().__init__(*args)
        self.probed, self.prepared_prefill = False, None
        self.prepared_appends = {}
        self.prepared_continuation = None
        self.cached_enabled = self.selected_replay_enabled = False
        self.selected_replay_entered = False

    def _source_identity(self, source, cached, append_steps=()):
        if not cached:
            return source.signature
        model = type(self.decoder)
        return (source.signature, model._generate_scoped_iter_impl.__code__, model._generation_step_bounded.__code__,
            self.decoder._prefill_block_tokens(1), append_steps)

    def choice(self, ids, cue, *, cached=False, append_steps=(), reuse_only=False):
        if (append_steps and ids.shape[1] + append_steps[-1] + 1 > self.decoder.config.max_seq_len
                or self._grant() != self.grant):
            return None
        stage = _stage(cached, append_steps)
        report = self.report.setdefault(stage, {}) if cached else self.report
        history = self.histories.setdefault(self.decoder, {}).setdefault(self.backend, _History())
        stamp = self._artifact_stamp()
        cue_shape = tuple(cue.shape) if cue is not None else None
        key = (stage, _qualification_grant_key(self.decoder, self.grant), stamp, ids.shape[1], cue_shape)
        choice = history.choices.get(key)
        if choice is None and (self.probed or reuse_only):
            return None
        source = _source(self.decoder, self.payer)
        signature = self._source_identity(source, cached, append_steps)
        self.program = history.program
        if self.program is not None and not self._program_current(self.program, stamp):
            history.program = self.program = None
        if choice is not None and choice.signature == signature:
            if choice.program_identity is None:
                return None
            if self.program is not None and choice.program_identity == self._program_id(self.program):
                report.update(choice.measured.report, qualificationReused=True)
                return source, choice.measured
        if self.probed or reuse_only:
            return None
        self.probed = True
        cells = ids.numel() + (cue.numel() if cue is not None else 0)
        try:
            with self.payer.reserve_ram(4096 + 8 * cells, f"Mini private solo {self.label} probe coordinates", _optional_coalesced=True):
                probe = torch.arange(3, 3 + ids.numel(), dtype=torch.long, device="cpu").reshape_as(ids)
                probe = probe.remainder(self.decoder.config.vocab_size)
                probe_cue = (None if cue is None else torch.linspace(-.125, .125, cue.numel(),
                    dtype=torch.float32, device="cpu").reshape(cue_shape))
                measured = _compare(self.decoder, source, self.kernel, self.window, probe, probe_cue, self.cancelled,
                    backend=self.backend, projection=self.projection, cached=cached, append_steps=append_steps)
        except _OPTIONAL_ERRORS as error:
            if not _optional(error):
                raise
            measured = _refused("device-refused", self.backend)
        _stop(self.cancelled)
        if (self._grant() != self.grant or self._artifact_stamp() != stamp
                or self._source_identity(_current(self.decoder, source), cached, append_steps) != signature):
            return None
        if not self._program_current(self.program, stamp):
            self.program = None
        history.program = self.program
        qualified = bool(measured.metal_keys) and self.program is not None
        _remember_device_choice(history, key, _Choice(signature, measured, self._program_id(self.program) if qualified else None))
        report.update(measured.report, qualificationReused=False)
        return (source, measured) if qualified else None

    def prefill(self, decoder, ids, cue, body):
        return self._cached_step(decoder, ids, cue, body)

    def append(self, decoder, ids, cue, cache, body, *, step):
        return self._cached_step(decoder, ids, cue, body, cache=cache, step=step)

    def _cached_step(self, decoder, ids, cue, body, *, cache=None, step=0):
        append = cache is not None
        continued = append and step > _LAST_CUDA_APPEND_STEP
        prepared = self.prepared_continuation if continued else self.prepared_appends.get(step) if append else self.prepared_prefill
        if (prepared is None or decoder is not self.decoder or self.thread != get_ident()
                or append and self.backend not in {"cuda", "metal", "accelerator", "vulkan"}
                or not acceleration_enabled() or torch.is_grad_enabled() or current_generation_invocation() is not None):
            return body()
        if append and not continued:
            del self.prepared_appends[step]
        elif not append:
            self.prepared_prefill = None
        source, measured, expected_ids, expected_cue, stamp, program_id, signature, append_steps = prepared
        continuation = measured.continuation if continued else None
        if continuation is not None:
            # Decline before the ownership walk when physical page metadata
            # work exceeded both timed representative steps.
            pager = decoder._working_pager()
            with pager._state_lock:
                same_page_work = len(pager._pages) == continuation[0][0]
            if not same_page_work:
                return body()
        try:
            matches_cache = (not append or ((step in append_steps or continuation is not None)
                and cache.length == expected_ids.shape[1] + step - 1
                and decoder._generation_signature(cue) == cache.signature))
            matches = (cue is expected_cue and tuple(ids.shape) == (1, expected_ids.shape[1] + step)
                and ids.shape[1] <= decoder.config.max_seq_len
                and torch.equal(ids[:, :expected_ids.shape[1]], expected_ids) and matches_cache
                and self._grant() == self.grant and self._artifact_stamp() == stamp
                and self._program_current(self.program, stamp) and self._program_id(self.program) == program_id)
            if matches:
                tail = append_steps == _TAIL_APPEND
                current = _current(decoder, source, retained_cache=cache, measure_demand=tail and not continued,
                    normalize=continued)
                demand = dict(measured.append_demands).get(step) if tail and not continued else None
                matches = self._source_identity(current, True, append_steps) == signature
                if continued:
                    matches = matches and continuation is not None and current.append_class == continuation[0]
                elif tail:
                    matches = matches and demand is not None and current.cache_demand == demand
        except _OPTIONAL_ERRORS as error:
            if not _optional(error):
                raise
            matches = False
        if not matches:
            return body()
        recipe = None if continuation is None else continuation[1]
        device_keys = frozenset(recipe) if continued else dict(measured.append_keys).get(step) if append else measured.metal_keys
        if not device_keys:
            return body()
        _stop(self.cancelled)
        # Each window covers one admitted native tile, not the Python forward.
        window = (lambda geometries, operation, stop: self.window(geometries, operation, stop, live=True)
            ) if self.backend == "vulkan" else self.window
        output, observed = cached_device_forward(source, self.kernel, measured.cpu_keys, window,
            body, self.cancelled, projection=self.projection, device_keys=device_keys, append_cache=cache,
            append_recipe=recipe)
        stage, name = _stage(True, append_steps), "append" if append else "prefill"
        exact = observed[0] and (not append or same_cache_append(cache, output[1]))
        report = self.report[stage]
        if continued:
            exact = exact and observed[3] == recipe
            report = report.setdefault("continuation", {})  # Bounded last outcome, not one field per token.
            report["step"] = step
        elif append_steps == _TAIL_APPEND:
            report = report.setdefault("steps", {}).setdefault(step, {})
        report.update({
            "status": f"{self.backend}-{name}" if exact and observed[2] else "cpu-retained",
            self.live_batches: observed[2]})
        return output

    def _prepare_append(self, ids, cue, steps, *, reuse_only=False):
        pending = self.choice(ids, cue, cached=True, append_steps=steps, reuse_only=reuse_only)
        if pending is not None:
            source, measured = pending
            prepared = (source, measured, ids, cue, self._artifact_stamp(), self._program_id(self.program),
                self._source_identity(source, True, steps), steps)
            self.prepared_appends.update((step, prepared) for step in steps)
            if steps == _TAIL_APPEND and measured.continuation is not None:
                self.prepared_continuation = prepared

    def _accepts_coordinates(self, ids, cue):
        width = self.decoder.config.idea_dim
        return (type(ids) is torch.Tensor and ids.device.type == "cpu" and ids.dtype == torch.long and ids.ndim == 2
            and ids.shape[0] == 1 and 2 <= ids.shape[1] <= min(_MAX_PROMPT, self.decoder.config.max_seq_len - 2)
            and (cue is None or (type(cue) is torch.Tensor and cue.device.type == "cpu" and cue.dtype == torch.float32
                and tuple(cue.shape) in ((width,), (1, width)))))

    def __call__(self, decoder, ids, cue, body):
        if (self.used or self.thread != get_ident() or decoder is not self.decoder or not acceleration_enabled()
                or torch.is_grad_enabled() or current_generation_invocation() is not None
                or not self._accepts_coordinates(ids, cue)):
            return body()
        self.used = True
        _stop(self.cancelled)
        if self.selected_replay_enabled:
            try:
                # Prioritize append qualification at the original pre-speech
                # boundary, within the existing once-per-Chat probe cap. No
                # prepared callbacks or coordinates reach the private search.
                self.choice(ids, cue, cached=True, append_steps=_FIRST_APPEND)
                self.choice(ids, cue, cached=True, append_steps=_TAIL_APPEND)
            except _OPTIONAL_ERRORS as error:
                if not _optional(error):
                    raise
        try:
            # Price a synthetic prefill BEFORE entering the actual generation
            # loop. It cannot inherit its sampler or opaque live pager callback.
            if self.cached_enabled:
                if self.backend in {"cuda", "vulkan"}:
                    self._prepare_append(ids, cue, _FIRST_APPEND)
                pending = self.choice(ids, cue, cached=True)
                if pending is not None:
                    source, measured = pending
                    self.prepared_prefill = (source, measured, ids, cue, self._artifact_stamp(),
                        self._program_id(self.program), self._source_identity(source, True), ())
            choice = self.choice(ids, cue)
        except _OPTIONAL_ERRORS as error:
            if not _optional(error):
                raise
            choice = None
        if self.cached_enabled:
            try:
                # Earlier paths keep their qualification order and at most
                # one private attempt is still admitted per original Chat.
                if self.backend == "metal":
                    self._prepare_append(ids, cue, _FIRST_APPEND)
                self._prepare_append(ids, cue, _TAIL_APPEND)
            except _OPTIONAL_ERRORS as error:
                if not _optional(error):
                    raise
        if choice is None:
            _stop(self.cancelled)
            return body()
        source, measured = choice
        output, observed = _routing_forward(source, self.kernel, measured.cpu_keys,
            lambda shapes, forward, stop: self.window(shapes, forward, stop, live=True),
            body, self.cancelled, metal_keys=measured.metal_keys, projection=self.projection)
        if observed is not None and observed[0] and observed[2]:
            self.report.update({"status": f"{self.backend}-routed", self.live_batches: observed[2]})
        else:
            self.report.update(status="cpu-retained")
        return output


class _SelectedReplayAppend:
    """One original generate call; never an ambient hook for activity callbacks."""

    def __init__(self, route, output, ids, cue):
        self.route, self.output, self.ids, self.cue = route, output, ids, cue
        self.claimed = self.closed = False

    def claim(self, decoder, ids, cue):
        if (self.closed or self.claimed or _SOLO_FORWARD.get() is not self.route
                or self.route.thread != get_ident() or current_generation_invocation() is not None
                or decoder is not self.route.decoder or ids is not self.ids or cue is not self.cue):
            raise ValueError("Mini append has another selected replay owner")
        self.output.require()
        self.claimed = True
        return self.route.append

    def close(self):
        self.closed = True
        self.route.prepared_appends.clear()
        self.route.prepared_continuation = None


def prepare_mini_solo_selected_replay_append(brain, output, ids, cue, *, turn_id):
    """Borrow only warm append choices after private Best Work has joined."""
    route = _SOLO_FORWARD.get()
    if (not acceleration_enabled() or not isinstance(route, _LiveForward) or route.backend not in {"metal", "cuda", "accelerator", "vulkan"}
            or not route.used or not route.selected_replay_enabled or route.selected_replay_entered or route.thread != get_ident()
            or current_generation_invocation() is not None or route.decoder is not brain.decoder
            or route.payer is not brain.resource_policy or getattr(brain, "_mini_connected_mount", None) is not None
            or getattr(brain, "_mini_primary_kv_owner", None) is not None or not route._accepts_coordinates(ids, cue)
            or output is None or output.brain is not brain or output.root is not brain or output.decoder is not route.decoder
            or output.policy is not route.payer or output.transport_method != "chat" or output.execution_session is not None
            or output.turn_id != turn_id):
        return None
    from .chat_output_custody import require_chat_output_request

    require_chat_output_request(output)
    route.selected_replay_entered = True
    owner = _SelectedReplayAppend(route, output, ids, cue)
    try:
        for steps in (_FIRST_APPEND, _TAIL_APPEND):
            try:
                route._prepare_append(ids, cue, steps, reuse_only=True)
            except _OPTIONAL_ERRORS as error:
                if not _optional(error):
                    raise
        if route.prepared_appends:
            return owner
    except BaseException:
        owner.close()
        raise
    owner.close()
    return None


def _solo_optional_forward_type():
    from .mini_optional_acceleration import _OptionalForward

    class _SoloOptionalForward(_OptionalForward, _LiveForward):
        pass

    return _SoloOptionalForward


@contextmanager
def mini_solo_projection_execution(brain, *, cancelled=None):
    """Entered only by this Worker’s ordinary, once-only format-8 chat."""
    from .brain import AdaptiveBrain
    from .mini_native_host import MiniNativeHost

    host = getattr(brain, "_mini_native_host", None)
    if (not acceleration_enabled() or type(brain) is not AdaptiveBrain or type(host) is not MiniNativeHost
            or (brain.config.native_architecture or {}).get("formatVersion") != 8
            or brain.decoder is not host.forest.decoder or brain.memory is not host.memory
            or brain.core_pager is not host.memory.pager or brain.resource_policy is not host.memory.policy
            or brain.device.type != "cpu" or _SOLO_FORWARD.get() is not None):
        yield None
        return
    _retire_runner(brain.decoder, _PENDING)
    _stop(cancelled)
    grant = _selected_grant(brain.resource_policy)
    forward_type = _LiveForward
    if grant is None and getattr(brain, "_mini_primary_kv_owner", None) is None:
        from .mini_cuda_chat_authority import selected_mini_cuda_chat_grant

        grant = selected_mini_cuda_chat_grant(brain.resource_policy)
        if grant is not None:
            from .mini_solo_cuda_acceleration import solo_cuda_forward_type

            forward_type = solo_cuda_forward_type()
        else:
            from .mini_optional_acceleration import selected_optional_grant

            grant = selected_optional_grant(brain.resource_policy)
            if grant is not None:
                forward_type = _solo_optional_forward_type()
            else:
                from .mini_vulkan_acceleration import selected_vulkan_grant, solo_vulkan_forward_type

                grant = selected_vulkan_grant(brain.resource_policy)
                if grant is not None:
                    forward_type = solo_vulkan_forward_type()
    kernel = installed_mini_cpu_kernel() if grant is not None else None
    if type(kernel) is not _MiniCpuKernel:
        yield None
        return
    route = forward_type(brain.decoder, brain.resource_policy, kernel, grant, cancelled)
    cached = route.backend in {"metal", "cuda", "accelerator", "vulkan"} and getattr(brain, "_mini_primary_kv_owner", None) is None
    route.cached_enabled = cached and brain.config.best_work_enabled is False
    route.selected_replay_enabled = cached and brain.config.best_work_enabled is True
    with _solo_forward(route), solo_cached_forward(route.prefill if route.cached_enabled else None,
            append=route.append if route.cached_enabled else None):
        try:
            yield route.report
        finally:
            route.used = True
            route.prepared_prefill = None
            route.prepared_appends.clear()
            route.prepared_continuation = None
            from .mini_cuda_direct import DirectCudaForward
            if isinstance(route, DirectCudaForward):
                route.close_direct()
            if route.backend == "vulkan":
                route.close_vulkan()
            if route.backend == "accelerator":
                from .mini_optional_acceleration import close_optional_graph

                close_optional_graph(brain.resource_policy, grant)
