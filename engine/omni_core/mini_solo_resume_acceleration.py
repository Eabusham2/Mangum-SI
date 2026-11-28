"""Borrow a warm Mini append recipe only for an authentic ordinary Resume."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import get_ident
from weakref import ref

import torch

from .acceleration import acceleration_enabled
from .generation_invocation import current_generation_invocation


_ACTIVE = ContextVar("omni_solo_mini_resume_append", default=None)


def _encoded_map(value):
    if type(value) is not dict or value.get("kind") != "map":
        return None
    entries = value.get("entries")
    if (type(entries) is not list or len(entries) > 32
            or any(type(row) is not list or len(row) != 2 or type(row[0]) is not str for row in entries)):
        return None
    result = dict(entries)
    return result if len(result) == len(entries) else None


def solo_mini_resume_manifest_eligible(manifest):
    """Metadata-only exclusion gate, already-authenticated manifests only."""
    if type(manifest) is not dict:
        return False
    binding, frontier, worker = (manifest.get(key) for key in ("binding", "frontier", "worker"))
    if (manifest.get("version") != 2 or manifest.get("status") != "suspended" or manifest.get("backend") != "cpu"
            or manifest.get("phase") != "single-pass" or type(binding) is not dict or type(binding.get("miniSource")) is not dict
            or {"basicSource", "connectedMiniSourceSha256", "trustedBackendExtensionsSha256"} & binding.keys()
            or type(frontier) is not dict or frontier.get("phase") != "native-text-token-boundary"
            or type(frontier.get("sampledTokens")) is not int or frontier["sampledTokens"] < 1
            or type(worker) is not dict or worker.get("actions") != []):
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
    return (type(cache) is dict and cache.get("kind") == "decoder-cache" and options.get("use_cache") is True
        and options.get("layer_loop") is None and type(fields.get("window_start")) is int and fields["window_start"] == 0
        and all(fields.get(key) is None for key in ("pending_activity", "resumed_conditioning", "exact_context_tokens", "exact_context_proof"))
        and continuation.get("format") == "omni-visible-chat-continuation" and continuation.get("version") == 1
        and continuation.get("phase") == "single-pass" and activity is not None and set(activity) == {"cue", "decisionIndex"})


@dataclass(frozen=True)
class _WarmResume:
    route: object
    source: object
    recipes: dict
    artifact_stamp: object
    program: object
    program_id: tuple


def prepare_mini_solo_resume_append(brain, manifest, *, cancelled):
    """The verified Store cut before any retained page restore; never run a probe."""
    from .brain import AdaptiveBrain
    from .mini_connected_metal_acceleration import _optional, _qualification_grant_key
    from .mini_native_host import MiniNativeHost
    from .mini_solo_metal_acceleration import (_LiveForward, _OPTIONAL_ERRORS, _PENDING, _SOLO_FORWARD,
        _TAIL_APPEND, _selected_grant, _solo_optional_forward_type, _source, _stage)
    from .mini_native_kernel import _MiniCpuKernel, installed_mini_cpu_kernel

    host, decoder = getattr(brain, "_mini_native_host", None), brain.decoder
    if (not acceleration_enabled() or not solo_mini_resume_manifest_eligible(manifest) or cancelled()
            or type(brain) is not AdaptiveBrain or type(host) is not MiniNativeHost
            or (brain.config.native_architecture or {}).get("formatVersion") != 8 or brain.device.type != "cpu"
            or getattr(brain, "_mini_connected_mount", None) is not None or getattr(brain, "_mini_primary_kv_owner", None) is not None
            or getattr(brain, "_connected_execution_active", None) is not None
            or decoder is not host.forest.decoder or brain.memory is not host.memory or brain.core_pager is not host.memory.pager
            or brain.resource_policy is not host.memory.policy or decoder._working_pager() is not brain.working_attention_pager
            or decoder.__dict__.get("_mini_native_metal_route") is not True or _SOLO_FORWARD.get() is not None
            or decoder in _PENDING or current_generation_invocation() is not None):
        return None
    histories = _LiveForward.histories.get(decoder)
    if not histories:
        return None  # A cold Load is not authorization to train or reprice the restored cursor.
    try:
        grant = _selected_grant(brain.resource_policy)
        forward_type = _LiveForward
        if grant is None and "cuda" in histories:
            from .mini_cuda_chat_authority import selected_mini_cuda_chat_grant
            from .mini_solo_cuda_acceleration import solo_cuda_forward_type

            grant = selected_mini_cuda_chat_grant(brain.resource_policy)
            if grant is not None:
                forward_type = solo_cuda_forward_type()
        if grant is None and "accelerator" in histories:
            from .mini_optional_acceleration import selected_optional_grant

            grant, forward_type = selected_optional_grant(brain.resource_policy), _solo_optional_forward_type()
        if grant is None and "vulkan" in histories:
            from .mini_vulkan_acceleration import selected_vulkan_grant, solo_vulkan_forward_type

            grant, forward_type = selected_vulkan_grant(brain.resource_policy), solo_vulkan_forward_type()
        if grant is None:
            return None
        history = histories.get(forward_type.backend)
        kernel = installed_mini_cpu_kernel()
        if history is None or history.program is None or type(kernel) is not _MiniCpuKernel:
            return None
        source = _source(decoder, brain.resource_policy)
        route = forward_type(decoder, source.policy, kernel, grant, cancelled)
        stamp, program = route._artifact_stamp(), history.program
        if not route._program_current(program, stamp):
            return None
        route.program = program
        program_id, grant_key = route._program_id(program), _qualification_grant_key(decoder, grant)
        signature, stage = route._source_identity(source, True, _TAIL_APPEND), _stage(True, _TAIL_APPEND)
        recipes = {(width, cue_shape): choice.measured for (kind, capacity, artifact, width, cue_shape), choice in history.choices.items()
            if kind == stage and capacity == grant_key and artifact == stamp and choice.signature == signature
            and choice.program_identity == program_id and choice.measured.report.get("faster") is True
            and choice.measured.continuation is not None}
        return _WarmResume(route, source, recipes, stamp, program, program_id) if recipes and not cancelled() else None
    except _OPTIONAL_ERRORS as error:
        if not _optional(error):
            raise
        return None


class _ResumeAppend:
    def __init__(self, warm, brain, cursor, prompt, capture, session, manifest, reader):
        self.warm, self.brain, self.cursor, self.prompt = warm, brain, cursor, prompt
        self.capture, self.session, self.manifest, self.reader = capture, session, manifest, reader
        self.closed = False
        self.output = self.measured = None

    def _current_owner(self):
        capture, session = self.capture, self.session
        if (self.closed or _ACTIVE.get() is not self or not acceleration_enabled() or capture is None
                or get_ident() != self.warm.route.thread or self.brain.decoder is not self.warm.route.decoder
                or self.brain.resource_policy is not self.warm.route.payer
                or capture.checkpoint_id != self.manifest["checkpointId"] or capture.pending
                or current_generation_invocation() is not None):
            return False
        from .mini_live_resume_boundary import current_mini_resume_boundary

        if current_mini_resume_boundary(self.brain) is not capture:
            return False
        worker = capture.worker
        with worker._steering_lock:
            return (worker._chat_steering.get((self.brain.brain_id, capture.turn_id)) is session
                and session.claimed and session.request_id == capture.request_id and session.generation_open
                and not session.requested.is_set() and not session.suspension_requested.is_set()
                and not session.self_wait_requested.is_set() and not session.published_action_ids
                and session.best_work_episode is None and session.best_work_effect_handoff is None)

    def claim(self, decoder, prompt, cursor):
        if (self.output is not None or decoder is not self.warm.route.decoder or cursor is not self.cursor
                or prompt is not self.prompt or not self._current_owner()):
            return None
        from .chat_output_custody import chat_output_finalization_origin
        from .model import _DecoderInferenceCache

        cache, cue = cursor.cache, cursor.memory_bias
        if (type(cache) is not _DecoderInferenceCache or not any(owner is cache for owner in self.reader._owners)
                or not self.warm.route._accepts_coordinates(prompt, cue)):
            return None
        output = chat_output_finalization_origin(self.brain)
        if (output is None or output.worker is not self.capture.worker or output.brain is not self.brain
                or output.root is not self.brain or output.decoder is not decoder or output.execution_session is not None
                or output.transport_method != "resume_chat" or output.transport_request_id != self.capture.request_id
                or output.turn_id != self.capture.turn_id or output.input_sha256 != self.manifest["frontier"]["inputSha256"]):
            return None
        measured = self.warm.recipes.get((prompt.shape[1], None if cue is None else tuple(cue.shape)))
        if measured is None:
            return None
        self.output, self.measured, self.cue = output, measured, cue
        self.step = self.first_step = int(cursor.generated.shape[1] - prompt.shape[1])
        self.cache = ref(cache)
        return self.append

    def _window(self, shapes, operation, cancelled):
        # The existing runner re-checks the exact grant/epoch and program
        # inside every tile; no arena survives one stock projection.
        if not self._current_owner() or self.warm.route.program is not self.warm.program:
            return None
        if self.warm.route.backend == "vulkan":
            return self.warm.route.window(shapes, operation, cancelled, live=True)
        return self.warm.route.window(shapes, operation, cancelled)

    def append(self, decoder, window, cue, cache, forward, *, step):
        from .mini_connected_metal_acceleration import _optional
        from .mini_solo_metal_acceleration import _OPTIONAL_ERRORS, _TAIL_APPEND, _current
        from .mini_solo_cached_metal import cached_device_forward, same_cache_append

        route, source = self.warm.route, self.warm.source
        observed = None
        try:
            matched = (self._current_owner() and self.output.active and decoder is route.decoder and not torch.is_grad_enabled()
                and cue is self.cue and cache is self.cache() and step == self.step and step > 0
                and cache.length + 1 == window.shape[1] and window.shape == (1, self.prompt.shape[1] + step)
                and window.shape[1] <= decoder.config.max_seq_len and window.device.type == "cpu" and window.dtype == torch.long
                and (step != self.first_step or window.data_ptr() == self.cursor.generated.data_ptr()
                    and window.stride() == self.cursor.generated.stride())
                and torch.equal(window[:, :self.prompt.shape[1]], self.prompt))
            if not matched:
                self.closed = True
            else:
                self.output.require()
            eligible = (matched and step >= _TAIL_APPEND[0] and decoder._generation_signature(cue) == cache.signature
                and route._grant() == route.grant and route._artifact_stamp() == self.warm.artifact_stamp
                and route.program is self.warm.program and route._program_current(route.program, self.warm.artifact_stamp)
                and route._program_id(route.program) == self.warm.program_id)
            if eligible:
                cache_class, recipe = self.measured.continuation
                current = _current(decoder, source, retained_cache=cache, measure_demand=step in _TAIL_APPEND, normalize=True)
                eligible = (current.append_class == cache_class and (step not in _TAIL_APPEND
                    or current.cache_demand == dict(self.measured.append_demands).get(step)))
        except _OPTIONAL_ERRORS as error:
            if not _optional(error):
                raise
            self.closed = True
            eligible = False
        if eligible:
            try:
                output, observed = cached_device_forward(source, route.kernel, self.measured.cpu_keys, self._window,
                    forward, route.cancelled, projection=route.projection, device_keys=frozenset(recipe),
                    append_cache=cache, append_recipe=recipe)
            except InterruptedError as error:
                if route.cancelled() and getattr(error, "retirement_owner", None) is None:
                    from .working_attention_paging import WorkingAttentionCancelled
                    raise WorkingAttentionCancelled("Mini resumed append stopped at its owned tile") from error
                raise
        else:
            output = forward()  # No prefill or alternate replay/sampler is authorized.
        if not self.closed and same_cache_append(cache, output[1]) and (observed is None or (observed[0] and observed[3] == recipe)):
            self.cache, self.step = ref(output[1]), step + 1
        else:
            self.closed = True
        return output


@contextmanager
def own_mini_solo_resume_append(warm, brain, capture, session, manifest, payload, reader):
    from .execution_state_codec import ExecutionStateReader
    from .generation_cursor import NativeGenerationCursor

    cursor = payload.get("cursor")
    if (warm is None or capture is None or _ACTIVE.get() is not None or type(cursor) is not NativeGenerationCursor
            or type(reader) is not ExecutionStateReader or reader.policy is not brain.resource_policy
            or reader.pager is not brain.working_attention_pager
            or reader.directory != brain.engine_path / ".execution" / manifest["checkpointId"]
            or not any(owner is cursor for owner in reader._owners)):
        yield
        return
    owner = _ResumeAppend(warm, brain, cursor, payload["context"]["prompt_ids"], capture, session, manifest, reader)
    token = _ACTIVE.set(owner)
    try:
        yield
    finally:
        owner.closed = True
        _ACTIVE.reset(token)
        from .mini_cuda_direct import DirectCudaForward
        if isinstance(warm.route, DirectCudaForward):
            warm.route.close_direct()
        if warm.route.backend == "vulkan":
            warm.route.close_vulkan()
        if warm.route.backend == "accelerator":
            from .mini_optional_acceleration import close_optional_graph

            close_optional_graph(warm.route.payer, warm.route.grant)


def claim_mini_resume_append(decoder, prompt, cursor):
    owner = _ACTIVE.get()
    if owner is None:
        return None
    try:
        return owner.claim(decoder, prompt, cursor)
    except (RuntimeError, ValueError, TypeError) as error:
        from .mini_connected_metal_acceleration import _optional
        if not _optional(error):
            raise
        owner.closed = True
        return None
