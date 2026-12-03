"""One branch-owned pure decoder forward, separate from sampling and actions.

No worker executor is started here. The owner must admit/join a wave before
consuming these results. Production dispatch remains separately gated by the
reviewed read-only graph and exact suspension contracts.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext, ExitStack
from threading import Lock

import torch

from .generation_invocation import current_generation_invocation
from .native_core_paging import suppress_native_activity_observation
from .operation_auto_registry import PRIVATE_OPERATION
from .parameter_diagnostics import native_parameter_read_only
from .residual_loop import validate_layer_loop_policy, layer_loop_scope


@contextmanager
def _forward_completion(drain):
    try:
        yield
    finally:
        drain()


class NativeForwardRequest:
    def __init__(self, decoder, window, cue, cache, *, use_cache, layer_loop=None, prefix_coordinates=None):
        self.decoder, self.window, self.cue, self.cache = decoder, window, cue, cache
        self.use_cache = bool(use_cache)
        if (prefix_coordinates is not None and (type(prefix_coordinates) is not tuple or len(prefix_coordinates) != 3
                or any(type(value) is not int or value < 0 for value in prefix_coordinates[:2])
                or prefix_coordinates[2] is not None and type(prefix_coordinates[2]) is not str)):
            raise ValueError("private pure-prefix coordinates must be closed source metadata")
        self.prefix_coordinates = prefix_coordinates
        self.invocation = current_generation_invocation()
        if self.invocation is None:
            raise RuntimeError("private forward has no invocation activity owner")
        self.invocation.state_for(decoder)
        policy = validate_layer_loop_policy(layer_loop)
        self._layer_loop = None if policy is None else tuple(sorted(policy.items()))
        with layer_loop_scope(self.layer_loop):
            self.signature = decoder._generation_signature(cue)
        if self.signature is None:
            raise ValueError("private forward requires an immutable eval native owner")
        self.result = self.error = None
        self.running = self.done = self.taken = self.closed = False
        self._lock = Lock()
        if hasattr(decoder, "_ultra_native_cortical_registry"):
            from .ultra_best_work_source import retain_working_trial_source
            # A ready frontier already owns this reader before the wave can
            # fork/compare it. It survives run/take until actual consumption
            # or explicit request retirement, without a native compute lease.
            self._ultra_working_pin = retain_working_trial_source(decoder,
                self.invocation.state_for(decoder).get("last_generation_ultra_activity"))

    @property
    def layer_loop(self):
        return None if self._layer_loop is None else dict(self._layer_loop)

    def owner_unchanged(self):
        with layer_loop_scope(self.layer_loop):
            return self.decoder._generation_signature(self.cue) == self.signature

    def prepare_pure_delta(self, stopped, *, parent=None, token=None):
        """Prepare DATA only; never set this request's run/result frontier."""
        from .pure_generation_delta import prepare_pure_delta
        return prepare_pure_delta(self, stopped, parent=parent, token=token)

    def run(self, stopped, *, recall_wave=None, drain_before_release=None):
        """Pure complete decoder work; no sampling RNG or world callback."""
        with self._lock:
            if self.running or self.done or self.closed or vars(self).get("_pure_delta_preparation") is not None:
                raise RuntimeError("private forward cannot execute twice")
            self.running = True
        token = PRIVATE_OPERATION.set(True)
        owned_recall_stack = None
        try:
            pager = self.decoder._working_pager()
            scope = pager.activate(stopped) if pager is not None else nullcontext()
            recall_owner = nullcontext()
            from .acceleration import acceleration_enabled
            if (recall_wave is None and self.window.device.type in {"mps", "npu", "tpu", "lpu", "xpu"} and acceleration_enabled()
                    and hasattr(self.decoder, "_ultra_native_cortical_registry")):
                from .connected_regions import ConnectedOmniDecoder
                if type(self.decoder) is ConnectedOmniDecoder:
                    from .connected_recall_wave import PreparedConnectedRecallWave
                    owned_recall_stack = ExitStack()
                    recall_wave = PreparedConnectedRecallWave(self.decoder, pager.resource_policy, cancelled=stopped)
                    def close_owned_recall(wave=recall_wave):
                        try: wave.close()
                        except BaseException as error:
                            error.recall_retirement_owner = wave
                            raise
                    # Publish retirement before native scope construction or
                    # entry can fail. Close is metadata-only after its worker
                    # has joined and retired its real source/readout owners.
                    owned_recall_stack.callback(close_owned_recall)
                    recall_owner = owned_recall_stack
            recall = recall_wave.worker(stopped) if recall_wave is not None else nullcontext()
            completion = _forward_completion(drain_before_release) if drain_before_release is not None else nullcontext()
            native_activity = nullcontext()
            if hasattr(self.decoder, "_ultra_native_cortical_registry"):
                from .ultra_app_activity import native_module_activity_scope
                native_activity = native_module_activity_scope(self.decoder)
            # A side stream must retire before leaving its actual private
            # recall, activity, and working-pager resource scopes.
            with self.invocation.activate(), torch.no_grad(), native_parameter_read_only(), suppress_native_activity_observation(), recall_owner, native_activity, scope, recall, layer_loop_scope(self.layer_loop), completion:
                capture = self.__dict__.get("_native_staged_readout_capture")
                if capture is not None:
                    from .staged_readout import bind_running_readout
                    bind_running_readout(self, capture, stopped)
                if vars(self).get("_native_pure_delta_consumer") is not None:
                    from .pure_generation_delta import bind_delta_run
                    bind_delta_run(self, stopped)
                if stopped(): raise InterruptedError("private decoder wave stopped before its forward")
                if self.decoder._generation_signature(self.cue) != self.signature:
                    raise RuntimeError("native decoder owner changed before its private forward")
                from .standard_connected_runtime import connected_standard_routes
                connected_standard = bool(connected_standard_routes(self.decoder))
                direct = not (hasattr(self.decoder, "_ultra_native_cortical_registry")
                    or "standard_regional" in self.decoder._modules or connected_standard)
                if self.use_cache:
                    if not direct:
                        logits, cache = self.decoder._generation_step(self.window, self.cue, self.cache)
                    else:
                        logits, cache = self.decoder._generation_step_bounded(self.window, self.cue, self.cache)
                    state = self.decoder.last_generation_neural_state
                else:
                    # Keep the ordinary full-window admission wrapper. The
                    # private-operation scope suppresses Auto qualification,
                    # not the real forward's resource/capacity checks.
                    if not direct:
                        logits, state = self.decoder._isolated_generation_logits(self.window, self.cue)
                        cache = None
                    else:
                        output = self.decoder.forward(self.window, memory_bias=self.cue)
                        logits, cache = output["logits"][:, -1], None
                        state = output["hidden"][:, -1].detach().clone()
                self.result = (logits, cache, state)
                if direct:
                    # The direct bodies skip Auto wrappers, not Basic's
                    # genuine foreground fast-weight readouts. Match the
                    # ordinary shared-then-byte order exactly once on this
                    # branch's state/window. Own the cache above first so a
                    # failed epilogue still retires it in request.close().
                    from .basic_shared_ttt import read_logits as shared_logits
                    from .basic_ttt_memory import read_logits as memory_logits
                    from .basic_request_adaptation import read_logits as request_logits
                    logits = memory_logits(self.decoder, self.window, shared_logits(self.decoder, state, logits))
                    logits = request_logits(self.decoder, self.window, logits)
                    self.result = (logits, cache, state)
                if stopped(): raise InterruptedError("private decoder wave stopped before delivery")
                if self.decoder._generation_signature(self.cue) != self.signature:
                    raise RuntimeError("native decoder owner changed during its private forward")
                if vars(self).get("_native_pure_delta_consumer") is not None:
                    from .pure_generation_delta import record_delta_result
                    record_delta_result(self, self.result)
        except BaseException as error:
            self.error = error
        finally:
            if owned_recall_stack is not None:
                try: owned_recall_stack.close()
                except BaseException as cleanup:
                    if self.error is None: self.error = cleanup
                    else: self.error.cleanup_error = cleanup
            PRIVATE_OPERATION.reset(token)
            with self._lock:
                self.running, self.done = False, True

    def take(self):
        with self._lock:
            if self.running or not self.done or self.taken or self.closed:
                raise RuntimeError("private forward has no joined unconsumed result")
            if current_generation_invocation() is not self.invocation:
                raise RuntimeError("private forward delivery crossed invocation owners")
            if self.error is not None: raise self.error
            self.taken = True
            result, self.result = self.result, None
            return result

    def close(self):
        with self._lock:
            if self.running:
                raise RuntimeError("private forward must join before closing its activity")
            if vars(self).get("_pure_delta_preparation") is not None:
                raise RuntimeError("pure preparation must join before closing its request")
            if self.closed: return
            try:
                shared_lookup = vars(self).get("_native_standard_lookup_plan")
                if shared_lookup is not None:
                    shared_lookup.close()
                    del self._native_standard_lookup_plan
                if self.result is not None:
                    cache = self.result[1]
                    if cache is not None and cache is not self.cache: cache.close()
                    if hasattr(self.decoder, "_ultra_native_cortical_registry"):
                        trial = getattr(self.result[2], "_ultra_cortical_trial", None)
                        if trial is not None: trial.close()
                    if "standard_regional" in self.decoder._modules:
                        trial = getattr(self.result[2], "_standard_regional_trial", None)
                        if trial is not None: trial.close()
                self.result = None
                pin = vars(self).get("_ultra_working_pin")
                if pin is not None:
                    pin.close()
                    self._ultra_working_pin = None
                self.closed = True
            except BaseException as error:
                if vars(self).get("_ultra_working_pin") is not None:
                    error.ultra_request_retirement_owner = self
                raise


_NATIVE_FORWARD_RUN = NativeForwardRequest.run
_NATIVE_FORWARD_RUN_CODE = NativeForwardRequest.run.__code__
_NATIVE_PURE_DELTA_CODE = NativeForwardRequest.prepare_pure_delta.__code__
