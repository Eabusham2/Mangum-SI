"""Exact one-row device tiles on the original Connected Mini CPU cache loop."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from threading import get_ident
from time import perf_counter
from weakref import ref

import torch

from .acceleration import acceleration_enabled, acceleration_scope
from .generation_invocation import GenerationInvocation, current_generation_invocation
from .mini_connected_cpu_acceleration import _Projection, _cancel, _current_source, _private_rotary_tables, _projection
from .mini_linear_acceleration import _same_decode_values


_CACHED = ContextVar("omni_mini_connected_cached_projection", default=None)
_RESUME_APPEND = ContextVar("omni_connected_mini_resume_append", default=None)


@contextmanager
def connected_cached_hook(hook):
    token = _CACHED.set(hook)
    try:
        yield
    finally:
        _CACHED.reset(token)


def connected_cached_forward(decoder, window, cue, cache, forward):
    hook = _CACHED.get()
    return forward() if hook is None or not acceleration_enabled() else hook(decoder, window, cue, cache, forward)


def _tiles(decoder, source, kernel, cpu_keys, window, projection, forward, cancelled, rows, keys=None):
    from .mini_solo_cached_metal import _PrefillTiles

    class _Rows(projection):
        minimum_rows = maximum_rows = 1
        # Each call owns a separate admitted tile, not a growing device arena.
        max_tiles = rows * len(source.layers)

    mode = _Rows(source, kernel, cpu_keys, _PrefillTiles(window, cancelled, projection.unrepresentable),
        device_keys=keys)
    with _projection(mode):
        result = forward()
    return result, (mode.exact and not mode.refused and not mode.device_refused,
        frozenset(mode.device_seen), mode.device_calls)


@dataclass(frozen=True)
class CachedDeviceChoice:
    report: dict
    cpu_keys: frozenset
    metal_keys: frozenset
    shapes: dict


def compare_cached_device(decoder, source, kernel, window, ids, cue, cancelled, *, backend, projection):
    """Price the real two-step cached loop, including transfer and cleanup."""
    from .mini_connected_cache_proof import connected_cached_receipt
    from .mini_connected_metal_acceleration import _private_comparison, _refused
    tiles = getattr(getattr(window, "__self__", None), "cached_tiles", _tiles)

    def run(compiled, *, device=False, shapes=None, prove=False):
        steps, calls = [], {}
        frame = GenerationInvocation(source.generations, restored={name: {} for name, _ in source.generations})
        route = getattr(window, "__self__", None) if device and shapes is not None else None
        program = route.program if route is not None else None
        stamp = route._artifact_stamp() if route is not None else None

        def cached(model, history, bias, cache, forward):
            if model is not decoder or bias is not cue or history.shape != (1, ids.shape[1] + len(steps)):
                raise ValueError("Mini cached comparison lost its original consecutive frontier")
            demand = None
            if device:
                if not torch.equal(history[:, :ids.shape[1]], ids) or route is not None and (
                        route._grant() != route.grant or route.program is not program or route._artifact_stamp() != stamp
                        or not route._program_current(program, stamp)):
                    raise ValueError("Mini cached comparison lost its live dispatch identity")
                current = _current_source(decoder, source, kernel, retained_cache=cache)
                demand = current.cache_demand
                if cache is not None and (demand is None or decoder._generation_signature(cue) != cache.signature):
                    raise ValueError("Mini cached comparison cannot price this page layout")
            if device:
                keys = None if shapes is None else shapes.get(demand)
                if shapes is not None and keys is None:
                    raise ValueError("Mini cached comparison changed its admitted page work")
                result, observed = tiles(decoder, source, kernel, frozenset(compiled.tested), window, projection,
                    forward, cancelled, history.shape[1] if cache is None else 1,
                    keys=keys)
                valid, selected, count = observed
                if not valid or not count or demand in calls or shapes is not None and selected != shapes[demand]:
                    raise ValueError("Mini cached device comparison lost a qualified tile")
                calls[demand] = selected, count
            else:
                result = forward()
            logits, next_cache = result
            if next_cache is None or next_cache.length != history.shape[1] or cache is not None and cache is not next_cache:
                raise ValueError("Mini cached comparison did not use the stock retained cache")
            receipt = connected_cached_receipt(decoder, next_cache, contents=True)[1] if prove else None
            steps.append((logits, receipt))
            return result

        try:
            with frame.activate(), _private_rotary_tables(source.rotaries), torch.no_grad(), acceleration_scope(True), \
                    (_projection(compiled) if compiled is not None else nullcontext()), connected_cached_hook(cached):
                tokens, scores = decoder.generate(ids, memory_bias=cue, max_new_tokens=2, seed=431,
                    use_cache=True, cancelled=cancelled, allow_cached_execution=True)
                if tokens.shape != (1, ids.shape[1] + 2) or len(scores) != 2 or len(steps) != 2:
                    raise ValueError("Mini cached comparison did not finish both genuine forwards")
                return (tokens, scores, tuple(steps), decoder.last_generation_neural_state, decoder.last_region_activity), calls
        finally:
            frame.close_ultra_activity()

    reserve = 4 * decoder._forward_window_bytes(1, ids.shape[1] + 2) + 65536
    with source.policy.reserve_ram(reserve, "Mini exact cached device comparison", _optional_coalesced=True), \
            torch.random.fork_rng(devices=[]), _private_comparison():
        rng = torch.get_rng_state()
        expected, _ = run(None, prove=True)
        cpu = _Projection(_current_source(decoder, source, kernel), kernel)
        value, _ = run(cpu, prove=True)
        if not cpu.exact or cpu.refused or not cpu.seen or not _same_decode_values(expected, value):
            return _refused("cached-cpu-reference-refused", backend=backend)
        cpu_keys = frozenset(cpu.seen)
        value, measured = run(_Projection(source, kernel, cpu_keys), device=True, prove=True)
        if not _same_decode_values(expected, value) or not torch.equal(torch.get_rng_state(), rng):
            return _refused("cached-device-not-exact", backend=backend)
        shapes = {shape: keys for shape, (keys, _) in measured.items()}
        expected = (*expected[:2], tuple((logits, None) for logits, _ in expected[2]), *expected[3:])
        times = {name: [] for name in ("stock", "compiled", "device")}
        for order in (("stock", "compiled", "device"), ("device", "compiled", "stock")):
            for name in order:
                _cancel(cancelled)
                start = perf_counter()
                current = _current_source(decoder, source, kernel)
                mode = None if name == "stock" else _Projection(current, kernel, cpu_keys)
                value, seen = run(mode, device=name == "device", shapes=shapes)
                times[name].append(perf_counter() - start)
                if (not _same_decode_values(expected, value) or not torch.equal(torch.get_rng_state(), rng)
                        or name == "device" and set(seen) != set(shapes)
                        or mode is not None and (mode.refused or not mode.exact)):
                    return _refused("cached-device-not-exact", backend=backend)
        incumbent = tuple(map(min, times["stock"], times["compiled"]))
        if not all(0 < new < .95 * old for old, new in zip(incumbent, times["device"], strict=True)):
            return _refused("cached-cpu-retained", exact=True, backend=backend)
        return CachedDeviceChoice({"status": f"{backend}-cached-faster", "exact": True, "faster": True,
            "cpuSeconds": incumbent, f"{backend}Seconds": tuple(times["device"])}, cpu_keys,
            frozenset().union(*shapes.values()), shapes)


class OwnedCachedDevice:
    def __init__(self, route, source, plan, ids, cue, *, retained=None, window_allowed=None):
        self.route, self.source, self.plan, self.ids, self.cue = route, source, plan, ids, cue
        self.program, self.stamp = route.program, route._artifact_stamp()
        self.cache, self.length = (None, None) if retained is None else (ref(retained), retained.length)
        self.window_allowed = window_allowed
        self.done = False

    def _window(self, shapes, body, stop):
        if self.window_allowed is not None and not self.window_allowed():
            return None
        return self.route.window(shapes, body, stop, live=True)

    def __call__(self, decoder, window, cue, cache, forward):
        from .mini_connected_metal_acceleration import _OPTIONAL, _optional

        route, source = self.route, self.source
        if (self.done or decoder is not route.decoder or get_ident() != route.thread
                or torch.is_grad_enabled() or current_generation_invocation() is not None):
            return forward()
        first = self.cache is None
        if (cue is not self.cue or window.shape[0] != 1 or window.device.type != "cpu" or window.dtype != torch.long
                or (cache is not None if first else cache is None or cache is not self.cache() or cache.length != self.length)
                or window.shape[1] != (self.ids.shape[1] if first else self.length + 1)
                or not torch.equal(window[:, :self.ids.shape[1]], self.ids)):
            self.done = True
            return forward()
        keys = None
        try:
            if (route._grant() == route.grant and route.program is self.program and route._artifact_stamp() == self.stamp
                    and route._program_current(self.program, self.stamp)
                    and (first or decoder._generation_signature(cue) == cache.signature)):
                current = _current_source(decoder, source, route.kernel, retained_cache=cache)
                if first or current.cache_demand is not None:
                    keys = self.plan.shapes.get(current.cache_demand)
        except _OPTIONAL as error:
            if not _optional(error):
                raise
        if keys:
            tiles = getattr(route, "cached_tiles", _tiles)
            output, stamp = tiles(decoder, source, route.kernel, self.plan.cpu_keys, self._window, route.projection,
                forward, route.cancelled, window.shape[1] if first else 1, keys)
            if stamp[0] and stamp[2]:
                route.report["cachedDecodeLiveBatches"] = route.report.get("cachedDecodeLiveBatches", 0) + stamp[2]
        else:
            output = forward()
        next_cache = output[1]
        if next_cache is None or next_cache.length != window.shape[1] or not first and next_cache is not cache:
            self.done = True
        else:
            self.cache, self.length = ref(next_cache), next_cache.length
        return output


def connected_mini_resume_manifest_eligible(manifest):
    """Metadata-only exclusion gate; the caller first verifies the actual Root selector."""
    from .mini_connected_layout import is_mini_connected_digest
    from .mini_solo_resume_acceleration import _encoded_map

    if type(manifest) is not dict:
        return False
    binding, frontier, worker = (manifest.get(key) for key in ("binding", "frontier", "worker"))
    if (manifest.get("version") != 2 or manifest.get("status") != "suspended" or manifest.get("backend") != "cpu"
            or manifest.get("phase") != "single-pass" or type(binding) is not dict
            or not is_mini_connected_digest(binding.get("connectedMiniSourceSha256"))
            or {"basicSource", "miniSource", "trustedBackendExtensionsSha256"} & binding.keys()
            or type(frontier) is not dict or frontier.get("phase") != "native-text-token-boundary"
            or frontier.get("exactSupportedResume") is not True or type(frontier.get("sampledTokens")) is not int
            or frontier["sampledTokens"] < 1 or type(worker) is not dict or worker.get("actions") != []):
        return False
    inbox = worker.get("inbox")
    if (type(inbox) is not dict or any(inbox.get(key) != {} for key in ("expected", "receipts"))
            or any(inbox.get(key) != [] for key in ("seen", "awaiting", "pending"))):
        return False
    payload = _encoded_map(manifest.get("payload")) or {}
    cursor = payload.get("cursor")
    if type(cursor) is not dict or cursor.get("kind") != "generation":
        return False
    fields = _encoded_map(cursor.get("fields")) or {}
    options = _encoded_map(fields.get("options")) or {}
    cache = fields.get("cache")
    continuation = _encoded_map(payload.get("continuation")) or {}
    activity = _encoded_map(continuation.get("activity"))
    return (type(cache) is dict and cache.get("kind") == "connected-cache" and options.get("use_cache") is True
        and options.get("layer_loop") is None and type(fields.get("window_start")) is int and fields["window_start"] == 0
        and all(fields.get(key) is None for key in ("pending_activity", "resumed_conditioning", "exact_context_tokens", "exact_context_proof"))
        and continuation.get("format") == "omni-visible-chat-continuation" and continuation.get("version") == 1
        and continuation.get("phase") == "single-pass" and activity is not None and set(activity) == {"cue", "decisionIndex"})


def prepare_mini_connected_cached_resume(brain, manifest, *, cancelled):
    """Collect matching warm plans after Root validation, before any restored page."""
    from .mini_connected_cpu_acceleration import _source
    from .mini_connected_cuda_acceleration import _CudaChatForward, cuda_chat_forward_type
    from .mini_connected_cuda_cohort import _CohortForward
    from .mini_connected_metal_acceleration import (_ChatForward, _OPTIONAL, _ROUTING_FORWARD, _measured_source,
        _optional, _selected_grant)
    from .mini_cuda_chat_authority import selected_mini_cuda_chat_cohort, selected_mini_cuda_chat_grant
    from .mini_native_kernel import _MiniCpuKernel, installed_mini_cpu_kernel
    from .mini_optional_acceleration import _ConnectedOptionalForward, selected_optional_grant
    from .mini_vulkan_acceleration import ConnectedVulkanForward, selected_vulkan_grant

    decoder, payer = brain.decoder, brain.resource_policy
    if (not acceleration_enabled() or cancelled() or not connected_mini_resume_manifest_eligible(manifest)
            or _ROUTING_FORWARD.get() is not None or current_generation_invocation() is not None
            or decoder in _ChatForward.runners or decoder in _CudaChatForward.runners
            or decoder in _ConnectedOptionalForward.runners or decoder in ConnectedVulkanForward.runners
            or decoder in _CohortForward.runners):
        return None
    for factory, selected in ((_CohortForward, selected_mini_cuda_chat_cohort),
                              (_ChatForward, _selected_grant), (cuda_chat_forward_type(), selected_mini_cuda_chat_grant),
                              (_ConnectedOptionalForward, selected_optional_grant), (ConnectedVulkanForward, selected_vulkan_grant)):
        history = factory.histories.get(decoder)
        if history is None or history.program is None:
            continue
        try:
            grant = selected(payer)
            if grant is None:
                continue
            kernel = installed_mini_cpu_kernel()
            if type(kernel) is not _MiniCpuKernel:
                return None
            source = _source(decoder, kernel)
            if source.policy is not payer:
                return None
            route = factory(decoder, payer, kernel, grant, cancelled)
            program, stamp = history.program, route._artifact_stamp()
            if not route._program_current(program, stamp):
                return None
            program_id, signature = route._program_id(program), _measured_source(source)
            grant_key = route._grant_key()
            plans = {(width, cue_shape): choice.result for (cached, capacity, artifact, width, cue_shape), choice in history.choices.items()
                if cached is True and capacity == grant_key and artifact == stamp and choice.signature == signature
                and choice.program_identity == program_id and type(choice.result) is CachedDeviceChoice
                and choice.result.report.get("exact") is True and choice.result.report.get("faster") is True
                and any(demand is not None and keys for demand, keys in choice.result.shapes.items())}
            if plans and not cancelled():
                route.program = program
                return route, source, plans
        except _OPTIONAL as error:
            if not _optional(error):
                raise
    return None


class _OwnedConnectedResume:
    def __init__(self, prepared, retained, manifest, cursor, prompt, reader):
        self.route, self.source, self.plans = prepared
        self.retained, self.root, self.cursor, self.prompt = retained, retained.mount.checkpoint.selected_root, cursor, prompt
        self.manifest, self.reader, self.device, self.output = manifest, reader, None, None
        self.initial = True
        self.closed = False

    def current(self):
        from .mini_connected_execution_selection import _RESUMED

        owner = self.retained
        if (self.closed or not acceleration_enabled() or _RESUME_APPEND.get() is not self or _RESUMED.get() is not owner
                or get_ident() != self.route.thread or current_generation_invocation() is not None
                or owner.mount.retiring or owner.mount.root_sha256 != owner.root_sha256 or owner.mount.checkpoint.selected_root is not self.root
                or owner.brain.decoder is not self.route.decoder or owner.brain.resource_policy is not self.route.payer
                or owner.worker.brains.get(owner.brain.brain_id) is not owner.brain or self.route.cancelled()):
            return False
        with owner.worker._steering_lock:
            session = owner.session
            return (owner.worker._chat_steering.get((owner.brain.brain_id, owner.turn_id)) is session
                and session.claimed and session.generation_open and not session.requested.is_set()
                and not session.suspension_requested.is_set() and not session.self_wait_requested.is_set()
                and not session.published_action_ids and session.best_work_episode is None and session.best_work_effect_handoff is None)

    def claim(self, decoder, prompt, cursor):
        from .chat_output_custody import chat_output_finalization_origin
        from .connected_regions import _ConnectedInferenceCache
        from .mini_connected_metal_acceleration import _bounded_prompt

        if (self.device is not None or not self.current() or decoder is not self.route.decoder
                or prompt is not self.prompt or cursor is not self.cursor or not _bounded_prompt(decoder, prompt)):
            return None
        owner, cache, cue = self.retained, cursor.cache, cursor.memory_bias
        if (type(cache) is not _ConnectedInferenceCache or not any(item is cache for item in self.reader._owners)
                or cache.length + 1 != cursor.generated.shape[1] or not cache.length >= prompt.shape[1]
                or cache.signature != decoder._generation_signature(cue)):
            return None
        output = chat_output_finalization_origin(owner.brain)
        if (output is None or output.worker is not owner.worker or output.brain is not owner.brain
                or output.root is not owner.brain or output.decoder is not decoder or output.execution_session is not None
                or output.transport_method != "resume_chat" or output.transport_request_id != owner.session.request_id
                or output.turn_id != owner.turn_id or output.input_sha256 != owner.input_sha256):
            return None
        if cue is not None and (type(cue) is not torch.Tensor or cue.device.type != "cpu" or cue.dtype != torch.float32
                or tuple(cue.shape) not in ((decoder.config.idea_dim,), (1, decoder.config.idea_dim))):
            return None
        plan = self.plans.get((prompt.shape[1], None if cue is None else tuple(cue.shape)))
        if plan is None:
            return None
        self.output = output
        self.device = OwnedCachedDevice(self.route, self.source, plan, prompt, cue, retained=cache, window_allowed=self.current)
        return self.append

    def append(self, decoder, window, cue, cache, forward):
        from .mini_connected_metal_acceleration import _OPTIONAL, _optional

        try:
            allowed = (self.current() and type(window) is torch.Tensor and decoder is self.route.decoder
                and cache is not None and cue is self.device.cue and cache.signature == decoder._generation_signature(cue)
                and (not self.initial or window.data_ptr() == self.cursor.generated.data_ptr()
                    and window.stride() == self.cursor.generated.stride()))
            if allowed:
                self.output.require()
        except _OPTIONAL as error:
            if not _optional(error):
                raise
            allowed = False
        self.initial = False
        if not allowed:
            self.closed = self.device.done = True
            return forward()
        try:
            return self.device(decoder, window, cue, cache, forward)
        except InterruptedError as error:
            if self.route.cancelled() and all(getattr(error, key, None) is None for key in (
                    "retirement_owner", "connected_cache_retirement_owner", "cleanup_error")):
                from .working_attention_paging import WorkingAttentionCancelled
                raise WorkingAttentionCancelled("Connected Mini Resume stopped at its owned tile") from error
            raise


@contextmanager
def own_mini_connected_cached_resume(prepared, retained, manifest, payload, reader):
    from .generation_cursor import NativeGenerationCursor
    from .mini_connected_cursor_paging import MiniConnectedCursorReader

    cursor = payload.get("cursor")
    if (prepared is None or retained.phase != "single-pass" or retained.settled_tools is not None
            or _RESUME_APPEND.get() is not None or type(cursor) is not NativeGenerationCursor
            or type(reader) is not MiniConnectedCursorReader or reader.policy is not retained.brain.resource_policy
            or reader.directory != retained.brain.engine_path / ".execution" / manifest["checkpointId"]
            or not any(item is cursor for item in reader._owners)):
        yield
        return
    binding = _OwnedConnectedResume(prepared, retained, manifest, cursor, payload["context"]["prompt_ids"], reader)
    token = _RESUME_APPEND.set(binding)
    try:
        yield
    finally:
        binding.closed = True
        if binding.device is not None:
            binding.device.done = True
        _RESUME_APPEND.reset(token)
        from .mini_cuda_direct import DirectCudaForward
        if isinstance(binding.route, DirectCudaForward):
            binding.route.close_direct()
        if binding.route.backend == "vulkan":
            binding.route.close_vulkan()
        if binding.route.backend == "accelerator":
            from .mini_optional_acceleration import close_optional_graph

            close_optional_graph(binding.route.payer, binding.route.grant)


def claim_connected_resume_append(decoder, prompt, resume_cursor):
    from .mini_connected_metal_acceleration import _OPTIONAL, _optional

    owner = _RESUME_APPEND.get()
    if owner is None:
        return None
    try:
        return owner.claim(decoder, prompt, resume_cursor)
    except _OPTIONAL as error:
        if not _optional(error):
            raise
        owner.closed = True
        return None
