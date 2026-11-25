"""Connected PURE leaf-stage reuse with live dependency/cache byte proofs.

Conditioning, exchanges, nested generation, experts, neural trials and their
commits are never memoized here. Only a leaf workspace or one decoder block
may reuse its exact input -> pure output/cache transition in a current wave.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading

from .acceleration import acceleration_enabled
from . import exact_prefix_reuse as common
from . import prefix_feature_bank as features


_CONNECTED = ContextVar("owned_connected_pure_prefix_wave", default=None)


def _canonical_route(root, path):
    """Every joined caller is canonical; its conditions still execute live."""
    current = root
    for index in path:
        if not all(common.canonical_pure_method(current, name)
                for name in ("_generation_signature", "_generation_step_bounded")):
            return None
        if not 0 <= index < len(current.regions): return None
        current = current.regions[index].decoder
    return current


def _routes(root):
    from .connected_regions import ConnectedOmniDecoder, NativeRegion
    result, seen, pending = {}, set(), [((), root)]
    while pending:
        path, parent = pending.pop()
        if type(parent) is not ConnectedOmniDecoder or id(parent) in seen:
            raise ValueError("connected pure-stage route is aliased or not canonical")
        seen.add(id(parent))
        for index, region in enumerate(parent.regions):
            if type(region) is not NativeRegion:
                continue  # An extension condition still runs, without reuse.
            child_path = (*path, index)
            result[id(parent), index] = child_path, parent, region, region.decoder
            if len(result) > 512:
                raise ValueError("optional connected route index exceeds its bounded envelope")
            if type(region.decoder) is ConnectedOmniDecoder:
                pending.append((child_path, region.decoder))
    return result


class _Entry:
    def __init__(self, source, before, original, output, output_guards, after, after_proof, owners,
                 compute_ns, setup_ns):
        self.source, self.before, self.original = source, before, original
        self.output, self.output_guards = output, output_guards
        self.after, self.after_proof, self.owners = after, after_proof, owners
        self.compute_ns, self.setup_ns = compute_ns, setup_ns
    def close(self):
        self.source = self.before = self.original = self.output = self.output_guards = self.after_proof = None
        self.after.close()
        while self.owners:
            self.owners[-1].release(); self.owners.pop()


class ConnectedStageWave:
    def __init__(self, brain, requests, scope):
        self.brain, self.root, self.policy, self.scope = brain, brain.decoder, brain.resource_policy, scope
        self.requests, self.thread = tuple(requests), threading.get_ident()
        self.routes, self.entries, self.refused = _routes(self.root), {}, set()
        self.lease, self.busy, self.revoked, self.closed, self._retiring = None, False, False, False, False
        self.hits, self.last_timing, self._timing_entry = 0, None, None
        self.disk_prefixes, self.disk_write_refused, self.disk_saved = {}, set(), set()
        self.disk_writes_disabled, self.disk_hits = False, 0
    def retire_entry(self, key, *, propagate_stop=False):
        entry = self.entries.pop(key, None)
        if entry is None: return 0
        started, settled = common._clock_ns(), False
        try:
            entry.close()
            settled = True
        except Exception as error:
            self.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(entry)
            if propagate_stop and isinstance(error, InterruptedError):
                raise
        elapsed = common._clock_ns() - started
        if self._timing_entry == id(entry) and self.last_timing is not None:
            self.last_timing["cleanupNs"] = max(0, elapsed)
            if (not settled or elapsed < 0 or not common._worth_reusing(entry.compute_ns,
                    entry.setup_ns + self.last_timing["restoreNs"] + elapsed)):
                self.last_timing["decision"] = "declined-observed-connected-complete-overhead"
            self._timing_entry = None
        return int(settled)
    def retire(self):
        self.revoked = True
        if self._retiring: return 0
        self._retiring = True
        retired = 0
        try:
            while self.entries:
                retired += self.retire_entry(next(iter(self.entries)))
            if self.lease is not None:
                lease, self.lease = self.lease, None
                try:
                    lease.release()
                    retired += 1
                except Exception: common._retire_holder(self.brain, None, [lease])
            self.routes.clear(); self.refused.clear()
            self.disk_prefixes.clear(); self.disk_write_refused.clear(); self.disk_saved.clear()
        finally: self._retiring = False
        return retired
    def refuse(self, key, *, propagate_stop=False):
        if propagate_stop:
            self.retire_entry(key, propagate_stop=True)
        else:
            self.retire_entry(key)
        if len(self.refused) >= 64: self.revoked = True
        else: self.refused.add(key)
    def close(self):
        self.retire()
        if self.lease is not None:
            lease, self.lease = self.lease, None
            try: lease.release()
            except Exception: common._retire_holder(self.brain, None, [lease])
        self.routes.clear(); self.refused.clear(); self.closed = True
        self.disk_prefixes.clear(); self.disk_write_refused.clear(); self.disk_saved.clear()

    def _descriptor(self, request):
        from .generation_invocation import current_generation_invocation
        from .ultra_native_cortical_runtime import UltraForwardTrial, _TRIAL
        trial = _TRIAL.get()
        if (type(trial) is UltraForwardTrial and trial.root is self.root and not trial.closed
                and trial.window is request.window and trial.activity.root() is self.root
                and trial.candidate.root() is self.root):
            fields = ("generatedLength", "windowStart", "exactCount", "exactId", "observationIds",
                "internalCycle", "batch", "tokens", "tokenSha256")
            if type(trial.receipt) is not dict or set(trial.receipt) != set(fields): return None
            return ("ultra-connected-pure-stage", tuple((name, trial.receipt[name]) for name in fields))
        from .standard_connected_runtime import ConnectedStandardActivity, ACTIVITY_FIELD
        frame = current_generation_invocation()
        cohort = None if frame is None else frame.state_for(self.root).get(ACTIVITY_FIELD)
        if type(cohort) is ConnectedStandardActivity and cohort.root() is self.root and not cohort.closed:
            cohort.require()
            values = []
            for activity in cohort.activities:
                source = activity.source
                if source is None or source.window is not request.window: return None
                source.validate()
                values.append((activity.runtime.owner_id, source.generated_length, source.window_start,
                    source.exact_count, source.internal_cycle, source.exact_binding, source.records,
                    source.cue_sha, source.window_sha))
            return "standard-connected-pure-stage", tuple(values), cohort.branch_id is not None
        from .basic_generation import basic_generation_domain
        from .basic_native_factory import basic_brain_binding
        domain = basic_generation_domain(self.root)
        if (domain is not None and domain._learning_step is None and domain.policy is self.policy
                and basic_brain_binding(domain)[0] is self.brain):
            size = request.window.numel() * request.window.element_size()
            with self.policy.reserve_ram(size * 2 + 32768, "connected Basic original token proof"):
                return "basic-connected-pure-stage", features._digest(request.window)
        return None

    @common.optional_prefix_work
    def context(self, parent, index, leaf, window, position, kind, depth, value):
        if (self.closed or self.revoked or self.thread != threading.get_ident()
                or self.brain.resource_policy is not self.policy
                or self.brain.__dict__.get("unlearningSourceFence") is not None):
            return None
        from .generation_invocation import current_generation_invocation
        frame = current_generation_invocation()
        request = next((item for item in self.requests if item.invocation is frame and item.decoder is self.root
            and item.running and not item.done), None)
        route = self.routes.get((id(parent), index))
        if request is None or route is None or route[1] is not parent or route[2] is not parent.regions[index] or route[3] is not leaf:
            return None
        current = _canonical_route(self.root, route[0])
        if current is not leaf: return None
        import torch
        from .model import OmniDecoder
        from .residual_loop import current_layer_loop_policy
        from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
        if (type(leaf) is not OmniDecoder or torch.is_grad_enabled() or leaf.training
                or value.device.type != "cpu" or window.device.type != "cpu"
                or not value.is_contiguous() or current_layer_loop_policy() is not None
                or _ADDITIONAL_EXPERT_SAMPLING.get() is not None
                or str(getattr(self.brain, "device", "cpu")) != "cpu"
                or getattr(getattr(self.brain, "_regional_execution", None), "active", False)):
            return None
        if (window.shape[0] != request.window.shape[0] or window.shape[1] > request.window.shape[1]
                or not torch.equal(window, request.window[:, :window.shape[1]])
                or self.root._generation_signature(request.cue) != request.signature):
            return None
        from .persistent_prefix_reuse import live_pure_controls
        declared, code = features._prefix_controls(leaf), common._code(leaf)
        controls = None if declared is None else (declared, live_pure_controls(leaf))
        descriptor = self._descriptor(request)
        pager = leaf._working_pager()
        if descriptor is None or controls is None or code is None or pager is None or pager.resource_policy is not self.policy:
            return None
        signature = leaf._generation_signature(None)
        source = (request.signature, signature, descriptor, route[0], kind, depth, position,
            tuple(window.shape), tuple(value.shape), tuple(value.stride()), value.storage_offset(), str(value.dtype),
            controls, code, common._execution(), id(pager), id(self.policy))
        if common._size(source) > common._METADATA_LIMIT: return None
        return StageOps(self, request, leaf, pager, source, value, kind)


class StageOps(common.NativePrefixOps):
    def __init__(self, wave, request, leaf, pager, source, value, kind):
        from .standard_regional_tensor_read import _binding
        self.wave, self.request, self.leaf, self.stage_source, self.value, self.kind = wave, request, leaf, source, value, kind
        self.input_guard = _binding(value)
        self.decoder, self.window, self.cue, self.source = wave.root, request.window, request.cue, source
        self.root_input_guard, self.persistent_chunk_tokens = _binding(request.window), 1
        # Reuse the existing admitted copies/fork routine, not its ordinary
        # prefix signature layout or any neural-state publication protocol.
        self.policy, self.pager, self.brain = wave.policy, pager, wave.brain
    def unchanged(self):
        from .standard_regional_tensor_read import _binding
        from .generation_invocation import current_generation_invocation
        from .persistent_prefix_reuse import live_pure_controls
        current = _canonical_route(self.wave.root, self.stage_source[3])
        return (not self.wave.revoked and self.brain.resource_policy is self.policy
            and current is self.leaf and current_generation_invocation() is self.request.invocation
            and self.brain.__dict__.get("unlearningSourceFence") is None
            and self.request.running and not self.request.done
            and self.request.window is self.window and self.request.cue is self.cue
            and _binding(self.window) == self.root_input_guard
            and self.wave._descriptor(self.request) == self.stage_source[2]
            and self.wave.root._generation_signature(self.request.cue) == self.stage_source[0]
            and self.leaf._generation_signature(None) == self.stage_source[1]
            and self.leaf._working_pager() is self.pager and self.pager.resource_policy is self.policy
            and _binding(self.value) == self.input_guard
            and (features._prefix_controls(self.leaf), live_pure_controls(self.leaf)) == self.stage_source[12]
            and common._code(self.leaf) == self.stage_source[13] and common._execution() == self.stage_source[14])
    def container(self, state):
        from .model import _DecoderInferenceCache
        return _DecoderInferenceCache(0, (), state if self.kind == "workspace" else [],
            [] if self.kind == "workspace" else ([] if state is None else [state]), None, None, None)
    def state(self, cache): return cache.workspace if self.kind == "workspace" else (None if not cache.attention else cache.attention[0])
    @common.optional_prefix_work
    def proof(self, cache):
        import torch
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
        values = [value for chunk in cache.workspace for value in (chunk.queries, chunk.mass, chunk.weighted_values)]
        values += [value for layer in cache.attention for value in (layer.key, layer.value)]
        amount = 32768 + sum(512 + (value.numel() * value.element_size() * 2 if type(value) is torch.Tensor
            else len(getattr(value, "pages", ())) * 512) for value in values if value is not None)
        if amount > common._METADATA_LIMIT: raise ValueError("connected stage proof exceeds optional metadata scratch")
        result = []
        with self.policy.reserve_ram(amount, "connected pure stage cache proof"):
            for value in values:
                if value is None: result.append(None)
                elif type(value) in (PagedTensorSequence, SavedActivityTensor):
                    if value.pager is not self.pager or value._closed: raise ValueError("connected stage cache lost owned pages")
                    result.append((type(value).__name__, tuple(value.shape), str(value.dtype), getattr(value, "axis", None),
                        tuple(getattr(value, "ends", ())), self.pager.content_signatures(tuple(value.pages), chunk_bytes=8192)))
                elif type(value) is torch.Tensor:
                    result.append((tuple(value.shape), tuple(value.stride()), str(value.dtype), features._digest(value)))
                else: raise ValueError("connected stage cache has an opaque component")
        return tuple(result)


@contextmanager
def connected_prefix_wave(brain, requests):
    scope = common._REQUEST.get()
    if not acceleration_enabled() or scope is None or scope.closed or scope.brain is not brain:
        yield None; return
    from .connected_regions import ConnectedOmniDecoder
    fresh = tuple(request for request in requests if request.use_cache and request.cache is None)
    config = getattr(brain, "config", None)
    settings = getattr(config, "device_resource_settings", None)
    manager = getattr(brain.resource_policy, "device_resources", None)
    from .persistent_prefix_reuse import may_have_pure_records
    single_disk = (len(fresh) == 1 and getattr(config, "disk_state_offload", False) is True
        and (settings is None or settings.get("allowStorageSpill") is True)
        and (manager is None or manager.settings.get("allowStorageSpill") is True)
        and may_have_pure_records(brain))
    if (not fresh or len(fresh) < 2 and not single_disk
            or scope.policy is not brain.resource_policy or scope.thread != threading.get_ident()
            or type(brain.decoder) is not ConnectedOmniDecoder):
        yield None; return
    from .offload import NeuralStateResourcePause
    try: wave = ConnectedStageWave(brain, fresh, scope)
    except (ValueError, NeuralStateResourcePause):
        yield None; return
    scope.connected_waves.append(wave)
    token = _CONNECTED.set(wave)
    try: yield wave
    finally:
        _CONNECTED.reset(token)
        wave.close()
        scope.connected_waves.remove(wave)


def connected_stage(parent, index, leaf, window, position, kind, depth, value, state, body):
    """One current pure operation, invoked exactly once on a miss/fallback."""
    wave = _CONNECTED.get()
    if (not acceleration_enabled() or wave is None or wave.closed or wave.revoked or wave.busy
            or wave.thread != threading.get_ident()): return body()
    if len(wave.requests) == 1:
        from .persistent_prefix_reuse import may_have_pure_records
        # A single original request has no second candidate to reuse a RAM
        # template. Directory names/cuts are only cheap rejection hints; a
        # positive hint still takes every live source and actual byte proof.
        if not may_have_pure_records(wave.brain, cut=position + 1): return body()
    from .offload import NeuralStateResourcePause
    started = common._clock_ns()
    try: ops = wave.context(parent, index, leaf, window, position, kind, depth, value)
    except NeuralStateResourcePause:
        wave.retire(); ops = None
    except (ValueError, RuntimeError): ops = None
    if ops is None or wave.revoked: return body()
    source = ops.stage_source
    key = (source[3], kind, depth, position, hash(source))
    if key in wave.refused: return body()
    wave.busy = True
    result, completed, computed, body_started, transition_started, owners, fork = None, False, False, False, False, [], None
    restored = unreturned_block_stop = operation_stop = None
    def ordinary():
        nonlocal body_started, computed, result
        body_started = True
        result = body()
        computed = True
        return result
    try:
        if wave.lease is None: wave.lease = common.optional_ram(wave.policy,
            32768 + len(wave.routes) * 1024 + len(wave.requests) * 512, "connected pure stage index")
        before = ops.proof(ops.container(state))
        entry = wave.entries.get(key)
        if entry is not None and entry.source == source and entry.before == before:
            # RAM reclamation may revoke/close the template during a quota
            # callback. Hold actual source references and verify revocation;
            # no cleared metadata attribute becomes a later authority.
            original, outputs, output_guards = entry.original, entry.output, entry.output_guards
            after_cache, after_proof = entry.after.cache, entry.after_proof
            matches = (ops.equal_values(original, value)
                and output_guards == tuple(None if item is None else features._digest(item) for item in outputs)
                and after_proof == ops.proof(after_cache) and ops.unchanged())
        else:
            matches = False
        if matches:
            fork = ops.fork(after_cache)
            output = []
            for item in outputs:
                if item is None: output.append(None)
                else:
                    copy, owner = ops.copy_tensor(item); output.append(copy); owners.append(owner)
            if ops.unchanged():
                elapsed = common._clock_ns() - started
                compute_ns, setup_ns = entry.compute_ns, entry.setup_ns
                if elapsed >= 0 and common._worth_reusing(compute_ns, setup_ns + elapsed):
                    # Only an actual verified RAM hit may probe disk capture.
                    # Do this BEFORE caller ownership changes: Stop or source
                    # invalidation must leave its existing PURE cache intact.
                    from .connected_prefix_codec import remember_stage
                    remember_stage(ops, entry, before)
                if not ops.unchanged(): return ordinary()
                # The replacement is still private, and every optional ACK
                # may Stop or invalidate the source. The old state must stay
                # usable until all pretransition work is settled.
                common._settle_prefix_delivery(wave, fork)
                common._settle_prefix_output_owners(wave.brain, owners)
                elapsed = common._clock_ns() - started
                slow = elapsed < 0 or not common._worth_reusing(compute_ns, setup_ns + elapsed)
                if slow:
                    wave.refuse(key, propagate_stop=True)
                candidate = tuple(output), ops.state(fork.cache)
                previous = ops.container(state)
                ops.pager.check_cancelled()
                if not ops.unchanged(): return ordinary()
                ops.pager.check_cancelled()
                # Only now retire the actual caller's previous PURE cache.
                # Temporal/cortical/cohort state is never passed here.
                transition_started = True
                previous.close()
                timing = {"referenceNs": compute_ns, "setupNs": setup_ns,
                    "restoreNs": 0, "extraModelForwards": 0, "decision": "observed-connected-stage-win"}
                timing_entry = id(entry)
                ops.pager.check_cancelled()
                if not ops.unchanged():
                    raise ValueError("connected pure stage source changed during prior-cache retirement")
                elapsed = common._clock_ns() - started
                timing["restoreNs"] = elapsed
                if slow or elapsed < 0 or not common._worth_reusing(compute_ns, setup_ns + elapsed):
                    timing["decision"] = "declined-observed-connected-restore-overhead"
                    # The caller's old state is gone. No further release
                    # callback may run here; leave this entry for wave close.
                    if not slow and len(wave.refused) < 64: wave.refused.add(key)
                ops.pager.check_cancelled()
                result, fork.cache, fork.closed = candidate, None, True
                fork = None
                wave.last_timing, wave._timing_entry = timing, timing_entry
                wave.hits += 1; completed = True
                return result
        if wave.revoked: return ordinary()
        from .connected_prefix_codec import restore_stage
        restored = restore_stage(ops, state, before, started=started)
        if restored is not None:
            previous = ops.container(state)
            ops.pager.check_cancelled()
            if ops.unchanged() and restored.delivery_current():
                ops.pager.check_cancelled()
                transition_started = True
                previous.close()
                timing = {"referenceNs": restored.compute_ns, "setupNs": restored.setup_ns,
                    "restoreNs": 0, "extraModelForwards": 0, "decision": "observed-connected-durable-pure-stage-win"}
                ops.pager.check_cancelled()
                current = ops.unchanged()
                timing["restoreNs"] = common._clock_ns() - started
                ops.pager.check_cancelled()
                if not current or not restored.delivery_current():
                    raise ValueError("connected disk stage lost source or signer during prior-cache retirement")
                result, restored = restored.take(), None
                completed = True
                wave.hits += 1; wave.disk_hits += 1
                wave.last_timing = timing
                return result
            rejected, restored = restored, None
            common._close_undelivered_prefix(wave.brain, (rejected,))
        if len(wave.requests) == 1:
            return ordinary()  # Durable-read-only wave: no futile RAM copies.
        original, owner = ops.copy_tensor(value); owners.append(owner)
        if not ops.equal_values(original, value) or not ops.unchanged(): return ordinary()
        compute_started = common._clock_ns()
        result = ordinary()
        compute_ns = common._clock_ns() - compute_started
        output, after_state = result
        if not ops.unchanged(): return result
        fork = ops.fork(ops.container(after_state))
        copies = []
        for item in output:
            if item is None: copies.append(None)
            else:
                copy, owner = ops.copy_tensor(item); copies.append(copy); owners.append(owner)
        after_proof = ops.proof(fork.cache)
        output_guards = tuple(None if item is None else features._digest(item) for item in copies)
        metadata = common.optional_ram(wave.policy, common._size(source) + common._size(before) + common._size(after_proof) + 8192,
            "connected pure stage reference metadata")
        owners.append(metadata)
        wave.retire_entry(key)
        setup_ns = common._clock_ns() - started - compute_ns
        if not common._worth_reusing(compute_ns, setup_ns):
            wave.refuse(key)
            return result
        wave.entries[key] = _Entry(source, before, original, tuple(copies), output_guards,
            fork, after_proof, owners, compute_ns, setup_ns)
        fork, owners = None, []
        completed = True
        return result
    except InterruptedError as stop:
        operation_stop = stop
        # The joined caller cannot publish the ordinary result until this
        # stage returns. A Stop in the optional capture can arrive after the
        # block created fresh KV, but before that caller owns it.
        if computed and kind == "block" and state is None:
            unreturned_block_stop = stop
        raise  # Stop is not an optional cache miss and never starts more work.
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
        if body_started and not computed or transition_started:
            raise  # A real failed/partially advanced operation is never replayed.
        wave.revoked = True
        if computed: return result
    finally:
        try:
            if restored is not None:
                try: common._close_undelivered_prefix(wave.brain, (restored,), operation_stop)
                except InterruptedError: raise
                except Exception: pass
            # A failed delivery ACK already moved the fork's exact remaining
            # receipt onto the retry queue; never try it again on this unwind.
            candidate_fork = fork if fork is not None and fork.cache is not None else None
            if candidate_fork is not None or owners: common._retire_holder(wave.brain, candidate_fork, owners)
            wave.busy = False
            if wave.revoked: wave.retire()
        except BaseException as cleanup:
            if operation_stop is None:
                raise
            try: operation_stop.connected_stage_cleanup_error = cleanup
            except BaseException: pass
        finally:
            if unreturned_block_stop is not None:
                wave.busy = False
                try:
                    from .model import _retire_undelivered_block_cache
                    _retire_undelivered_block_cache(result, (), {}, unreturned_block_stop)
                except BaseException as cleanup:
                    try: unreturned_block_stop.connected_block_cleanup_error = cleanup
                    except BaseException: pass
    if not completed:
        return body()
