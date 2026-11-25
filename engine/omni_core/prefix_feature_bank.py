"""Exact paged pre-regional prefix features, never a pending neural trial.

The current typed Standard/Ultra owner still consumes every source chunk,
runs experts/regions and commits normally. Only pure workspace/block work is
eligible for owner-serialized CPU reuse in a genuine current request wave.
"""
from __future__ import annotations

import hashlib
import threading
import torch as _torch

from . import exact_prefix_reuse as common
from .cached_activity_snapshot import retire_activity_siblings

# Pin native timing metadata at the model module's definition boundary, not
# when an optional MPS cache first encounters an extension's current methods.
_MPS_EVENT = getattr(_torch.mps, "Event", None)
_MPS_EVENT_CODES = {name: getattr(getattr(_MPS_EVENT, name, None), "__code__", None)
    for name in ("__init__", "__del__", "record", "query", "synchronize", "elapsed_time")}
_MPS_SYNC = getattr(_torch.mps, "synchronize", None)
_MPS_SYNC_CODE = getattr(_MPS_SYNC, "__code__", None)
_MPS_EVENT_NATIVE = {name: getattr(_torch._C, name, None) for name in (
    "_mps_acquireEvent", "_mps_releaseEvent", "_mps_recordEvent", "_mps_queryEvent",
    "_mps_synchronizeEvent", "_mps_elapsedTimeOfEvents", "_mps_deviceSynchronize")}


def _digest(value):
    import torch
    from .standard_regional_tensor_read import _binding
    original = _binding(value)
    digest = hashlib.sha256()
    flat = value.detach().reshape(-1).contiguous()
    if flat.stride(0) != 1: flat = flat.clone(memory_format=torch.contiguous_format)
    raw = flat.view(torch.uint8)
    for offset in range(0, raw.numel(), 8192):
        digest.update(raw[offset:offset + 8192].numpy().tobytes())
    if _binding(value) != original:
        raise ValueError("pure prefix feature changed during its exact value proof")
    return digest.hexdigest()


class FeatureBank:
    """Owned immutable saved pages with the original chunk boundaries."""
    @common.optional_prefix_work
    def __init__(self, pager, policy, tokens, block_tokens, *, start_position=0):
        if (type(start_position) is not int or start_position < 0 or start_position > tokens
                or start_position and (tokens != start_position + 1 or block_tokens != 1)):
            raise ValueError("nonzero feature-bank origins require one exact cached token")
        maximum_chunks = (tokens - start_position + block_tokens - 1) // block_tokens
        amount = 8192 + maximum_chunks * 2048
        if amount > common._METADATA_LIMIT:
            raise ValueError("optional prefix feature index exceeds its admitted envelope")
        self.pager, self.policy, self.tokens, self.rows, self._partial = pager, policy, tokens, [], []
        self.start_position = start_position
        self.lease = policy.reserve_ram(amount, "pure prefix feature chunk index")
        self.closed = False

    @common.optional_prefix_work
    def append(self, position, hidden, context, feedback):
        import torch
        from .working_attention_paging import SavedActivityTensor
        from .standard_regional_tensor_read import _binding
        if self.closed or position != (self.start_position if not self.rows else self.rows[-1][0] + self.rows[-1][1]):
            raise ValueError("prefix feature chunks lost their exact chronological cuts")
        values = (hidden, context, feedback)
        if (type(hidden) is not torch.Tensor or hidden.ndim != 3 or hidden.device.type != "cpu" or not hidden.is_floating_point()
                or position + hidden.shape[1] > self.tokens or any(value is not None and
                    (type(value) is not torch.Tensor or value.shape != hidden.shape or value.dtype != hidden.dtype
                        or value.device != hidden.device or not value.is_contiguous()) for value in values)):
            raise ValueError("prefix feature chunk changed native shape, dtype or device")
        before = tuple(None if value is None else _binding(value) for value in values)
        saved = self._partial = []
        try:
            for value in values:
                if value is None:
                    saved.append((None, None))
                    continue
                with self.policy.reserve_ram(32768 + value.numel() * value.element_size() * 2, "pure prefix feature capture scratch"):
                    digest = _digest(value)
                    copy = SavedActivityTensor(self.pager, value)
                    # The source owner already owns the pages if releasing
                    # the scratch grant refuses before returning from __exit__.
                    saved.append((copy, digest))
            if before != tuple(None if value is None else _binding(value) for value in values):
                raise ValueError("prefix features changed across optional capture callbacks")
            self.rows.append((position, int(hidden.shape[1]), tuple(saved)))
            self._partial = []
        finally:
            if self._partial:
                while self._partial:
                    value, _digest_value = self._partial[-1]
                    if value is not None: value.close()
                    self._partial.pop()

    def complete(self):
        return bool(self.rows) and self.rows[-1][0] + self.rows[-1][1] == self.tokens

    def signature(self):
        return tuple((position, count, tuple(None if value is None else
            (id(value), tuple(value.shape), str(value.dtype), tuple(value.pages), digest)
            for value, digest in values)) for position, count, values in self.rows)

    @common.optional_prefix_work
    def proof(self, *, ops=None):
        if self.closed: raise ValueError("pure prefix feature bank is retired")
        identifiers = []
        for _position, _count, values in self.rows:
            for value, _digest_value in values:
                if value is not None:
                    if value._closed or value.pager is not self.pager:
                        raise ValueError("pure prefix feature pages changed actual ownership")
                    identifiers.extend(value.pages)
        identifiers = tuple(dict.fromkeys(identifiers))
        size = 32768 + len(identifiers) * 512
        if size > common._METADATA_LIMIT:
            raise ValueError("pure prefix feature proof exceeds its optional envelope")
        with self.policy.reserve_ram(size, "pure prefix feature page proof"):
            return self.pager.content_signatures(identifiers, chunk_bytes=8192)

    @common.optional_prefix_work
    def materialize(self, *, ops=None):
        """Finish all fallible reads before the new regional trial consumes data."""
        import torch
        from .generation_history import _HistoryPromise
        size = sum(value.numel * value.element_size for _position, _count, values in self.rows
            for value, _digest_value in values if value is not None)
        # Both owners must exist before SQLite can issue the RAM promise.
        promise, rows = _HistoryPromise(None), []
        materialized = MaterializedFeatures(rows, promise)
        try:
            lease = self.policy.reserve_ram(65536 + len(self.rows) * 2048 + size * 2,
                "pure prefix complete CPU feature materialization")
            promise.lease = lease
            for position, count, values in self.rows:
                restored = []
                for value, expected in values:
                    if value is None:
                        restored.append(None)
                        continue
                    # Own a real independent byte-exact snapshot, not a live
                    # file mapping which could change while a trial reads it.
                    mapped = value.restore(torch.device("cpu"))
                    copied = mapped.detach().clone()
                    promise.bind(copied)
                    if _digest(copied) != expected:
                        raise ValueError("pure prefix materialization differs from captured feature bytes")
                    restored.append(copied)
                rows.append((position, count, tuple(restored)))
            lease.mark_allocated(size + len(self.rows) * 2048)
            return materialized
        except BaseException as error:
            retire_activity_siblings((materialized,), operation_error=error)
            if materialized.promise is not None:
                scope = common._REQUEST.get()
                if scope is not None:
                    try:
                        common._retain_prefix_cleanup(scope.brain, materialized,
                            getattr(error, "cleanup_error", error))
                    except BaseException:
                        pass  # The original failure still carries its exact retirement owner.
            raise

    def close(self):
        if self.closed: return
        while self._partial:
            value, _digest_value = self._partial[-1]
            if value is not None: value.close()
            self._partial.pop()
        while self.rows:
            _position, _count, values = self.rows[-1]
            for value, _digest_value in values:
                if value is not None: value.close()
            self.rows.pop()
        self.lease.release()
        self.closed = True


class MaterializedFeatures:
    def __init__(self, rows, promise): self.rows, self.promise = rows, promise
    def close(self):
        self.rows.clear()
        if self.promise is not None:
            self.promise.close()
            self.promise = None


class FeatureEntry(common._PrefixEntry):
    def __init__(self, *args, bank, bank_signature, **kwargs):
        super().__init__(*args, **kwargs)
        self.bank, self.bank_signature = bank, bank_signature
    def close(self):
        if self.bank is not None: self.bank.close(); self.bank = None
        self.bank_signature = None
        super().close()


def _descriptor(decoder, window, cue, mode):
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    if frame is None: return None
    if mode == "standard":
        from .standard_regional import standard_regional_for
        from .standard_regional_generation import StandardGenerationActivity, ACTIVITY_FIELD
        from .standard_regional_history import StandardRegionalSource
        activity = frame.state_for(decoder).get(ACTIVITY_FIELD)
        runtime = standard_regional_for(decoder)
        if (type(activity) is not StandardGenerationActivity or activity.closed or activity.root() is not decoder
                or activity.runtime is not runtime or runtime.working_pager is not decoder._working_pager()):
            return None
        source = activity.source
        if (type(source) is not StandardRegionalSource or source._closed or source.runtime is not runtime
                or source.window is not window or source.cue is not cue):
            return None
        source.validate()
        return ("standard-pure-prefix-v1", source.generated_length, source.window_start, source.exact_count,
            source.internal_cycle, source.exact_binding, source.records, source.cue_sha, source.window_sha,
            tuple(sorted(runtime.geometry.items())))
    if mode == "ultra":
        from .ultra_native_cortical_runtime import UltraForwardTrial, _TRIAL
        trial = _TRIAL.get()
        if (type(trial) is not UltraForwardTrial or trial.closed or trial.root is not decoder
                or trial.window is not window or trial.activity.root() is not decoder
                or trial.candidate.root() is not decoder):
            return None
        # The real generation_trial already owns the current execution-read
        # receipts. Read only its frozen source descriptor, never fork a trial.
        receipt = trial.receipt
        fields = ("generatedLength", "windowStart", "exactCount", "exactId", "observationIds",
            "internalCycle", "batch", "tokens", "tokenSha256")
        if type(receipt) is not dict or set(receipt) != set(fields): return None
        return ("ultra-pure-prefix-v1", tuple((name, receipt[name]) for name in fields))
    return None


def _prefix_controls(decoder):
    """Known native pure operators and their non-learned numerical controls.

    Unknown extension modules keep ordinary execution; callable identity alone
    cannot prove that an arbitrary plugin has no hidden recurrent side effect.
    """
    import torch
    from . import model
    from .packed_connections import PooledParallelConnections, PackedContactPage
    from .ultra_torch import UltraPackedEmbedding, UltraPackedLinear, UltraTorchMatrixOwner
    from .ultra_torch_ops import UltraRMSNorm, UltraPackedScalar, UltraPackedGain
    from .nap_memory import NapMemoryLevel, NapLowRankExpert
    allowed = {model.GlobalWorkspace, model.DecoderBlock, model.CausalSelfAttention, model.SwiGLU,
        model.RotaryEmbedding, model.PackedAdaptiveBitLinear, model.PackedAdaptiveTernaryEmbedding,
        model.PackedAdaptiveTernaryScalar, model.RMSNorm, PooledParallelConnections, PackedContactPage,
        UltraPackedEmbedding, UltraPackedLinear, UltraTorchMatrixOwner, UltraRMSNorm, UltraPackedScalar,
        UltraPackedGain, torch.nn.ModuleList, torch.nn.ModuleDict, torch.nn.Identity, NapMemoryLevel, NapLowRankExpert}
    roots = (("embedding", decoder.embedding), ("workspace", decoder.global_workspace),
        ("workspaceStrength", decoder.workspace_strength), ("memoryProjection", decoder.memory_projection),
        ("memoryStrength", decoder.memory_strength), ("blocks", decoder.blocks))
    fields = ("eps", "base", "scale", "dimensions", "slots", "iterations", "query_chunk_slots",
        "query_chunk_tokens", "key_chunk_tokens", "n_heads", "head_dim", "dropout", "max_seq_len",
        "max_cached_tokens", "in_features", "out_features", "padding_idx", "num_embeddings",
        "embedding_dim", "output_dtype", "has_bias", "width", "rank", "interval", "active_experts")
    result = []
    for prefix, root in roots:
        for name, module in root.named_modules():
            if type(module) not in allowed: return None
            controls = []
            for field in fields:
                if field in module.__dict__:
                    value = module.__dict__[field]
                    if type(value) in (list, dict, set): return None
                    common._size(value)
                    controls.append((field, value))
            indices = tuple((field, id(value), int(value._version), tuple(value.shape), str(value.dtype), str(value.device))
                for field, value in module._buffers.items() if field in {"_index", "_gain_index"} and value is not None)
            result.append((prefix, name, tuple(controls), indices))
    return tuple(result)


def _feature_ops(decoder, window, cue, signature, mode):
    scope = common._REQUEST.get()
    request = common.current_prefix_invocation(decoder, window, cue)
    if scope is None or request is None or getattr(request, "signature", None) != signature: return None
    if scope.policy is not scope.brain.resource_policy or scope.brain.__dict__.get("unlearningSourceFence") is not None:
        scope.retire(); return None
    if scope.thread != threading.get_ident() or decoder is not scope.brain.decoder:
        return None
    import torch
    if type(window) is torch.Tensor and window.device.type == "mps":
        from .mps_prefix_feature_bank import resolve_mps_prefix
        resolved = resolve_mps_prefix(scope, request, decoder, window, cue, signature, mode)
        if resolved is None:
            # A no-longer-qualified optional template must not consume the
            # original operation's allocation headroom. Live borrowed rows
            # remain under the existing partial-feature retirement contract.
            scope.retire()
        return resolved
    from .model import OmniDecoder
    from .residual_loop import current_layer_loop_policy
    from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
    if (type(decoder) is not OmniDecoder or signature is None or torch.is_grad_enabled() or decoder.training
            or type(window) is not torch.Tensor or window.ndim != 2 or window.device.type != "cpu"
            or window.dtype != torch.long or window.shape[1] < 32 or current_layer_loop_policy() is not None
            or _ADDITIONAL_EXPERT_SAMPLING.get() is not None
            or str(getattr(scope.brain, "device", window.device)) != "cpu"
            or getattr(getattr(scope.brain, "_regional_execution", None), "active", False)):
        return None
    pager = decoder._working_pager()
    if pager is None or pager.resource_policy is not scope.policy: return None
    if (not common._modes_clear() or not common._global_hooks_clear() or common._autocast_active()
            or not common._callbacks_clear((_feature_ops.__code__,))): return None
    descriptor = _descriptor(decoder, window, cue, mode)
    try: controls = _prefix_controls(decoder)
    except (ValueError, RuntimeError): return None
    # Known operator declarations may import native helper definitions.
    # Complete that metadata before the first immutable code inventory;
    # changed helpers are never re-blessed after a cache witness is issued.
    # Feature capture can spill through the pager's placed-lease code.
    # Resolve its original module before the code inventory, not mid-capture.
    from . import drive_pool as _drive_pool
    code = common._code(decoder)
    if descriptor is None or code is None or controls is None: return None
    source = (signature, decoder._prefill_block_tokens(window.shape[0]), code, common._execution(),
        id(pager), id(scope.policy), tuple(window.shape), str(window.dtype), str(window.device), mode,
        (descriptor, controls), id(scope.brain.__dict__.get("fresh_attention_boundary")))
    try:
        if common._size(source) > common._METADATA_LIMIT: return None
        ops = FeatureOps(decoder, window, cue, source, pager, scope.policy, brain=scope.brain, mode=mode)
        ops.request, ops.entry_overhead_ns = request, getattr(request, "overhead_ns", 0)
        return scope, ops
    except (ValueError, RuntimeError):
        return None


class FeatureOps(common.NativePrefixOps):
    def __init__(self, *args, mode, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = mode
        if common.best_work_prefix_trial_active(): self.allow_persistent = False
    def unchanged(self):
        return super().unchanged() and (_descriptor(self.decoder, self.window, self.cue, self.mode),
            _prefix_controls(self.decoder)) == self.source[-2]


class FeatureAttempt:
    def __init__(self, scope, ops, *, lookup_ns, key, cache=None, materialized=None, reference_ns=0):
        self.scope, self.ops, self.lookup_ns, self.key = scope, ops, lookup_ns, key
        self.cache, self.materialized, self.bank = cache, materialized, None
        self.compute_ns, self.capture_ns, self._started, self.disabled = 0, 0, None, False
        self._cache_delivered = False
        self.prefix_length = 0 if cache is None else int(cache.length)
        self.reference_ns, self._tail = reference_ns, False
        self._checkpoint_ns, self._skip_checkpoints = 0, False
        self.clock = getattr(ops, "clock", common._clock_ns)
    def make_bank(self, tokens):
        factory = getattr(self.ops, "make_bank", None)
        return (factory(tokens) if factory is not None else
            FeatureBank(self.ops.pager, self.ops.policy, tokens, self.ops.source[1]))
    @property
    def reused(self): return self.cache is not None
    def pure_begin(self):
        if not self.disabled and (not self.reused or self._tail): self._started = self.clock()
    def pure_end(self):
        if self._started is not None:
            elapsed = self.clock() - self._started
            self._started = None
            if elapsed < 0: self.disabled = True
            else: self.compute_ns += elapsed
    @common.optional_prefix_work
    def capture(self, position, hidden, context=None, feedback=None):
        if self.disabled or self.reused and not self._tail: return
        from .offload import NeuralStateResourcePause
        started = self.clock()
        try:
            if self.bank is None:
                self.bank = self.make_bank(int(self.ops.window.shape[1]))
            self.bank.append(position, hidden, context, feedback)
        except InterruptedError: raise
        except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
            self.scope.decline(self.key, "declined-feature-capture-admission", compute_ns=self.compute_ns,
                setup_ns=self.lookup_ns + self.capture_ns)
            self.retire_capture()
        finally:
            elapsed = self.clock() - started
            if elapsed < 0: self.disabled = True
            else: self.capture_ns += elapsed
    def replay(self):
        if not self.reused or self.materialized is None:
            raise RuntimeError("pure prefix replay requires its exact completed feature materialization")
        return iter(self.materialized.rows)
    @common.optional_prefix_work
    def start_tail(self):
        if self.disabled or not self.reused or self._tail or self.prefix_length >= self.ops.window.shape[1]: return
        self._tail = True
        self.compute_ns = self.reference_ns
        from .offload import NeuralStateResourcePause
        started = self.clock()
        try:
            self.bank = self.make_bank(int(self.ops.window.shape[1]))
            for position, _count, values in self.materialized.rows: self.bank.append(position, *values)
        except InterruptedError: raise
        except (MemoryError, NeuralStateResourcePause, ValueError, OSError): self.retire_capture()
        finally: self.capture_ns += max(0, self.clock() - started)
    def deliver_cache(self):
        """The normal result container now owns these exact COW wrappers."""
        self._cache_delivered = True
        self.cache = None
    def retire_capture(self):
        self.disabled = True
        bank, self.bank = self.bank, None
        if bank is not None:
            try:
                bank.close()
                return True
            except Exception as error:
                common._retain_prefix_cleanup(self.scope.brain, bank, error)
        return False
    @common.optional_prefix_work
    def checkpoint(self, cut, workspace, attention, hidden_sum, memory_hidden):
        """A logarithmic ladder of PURE full-cut states, not neural trials."""
        if (common.best_work_prefix_trial_active() or self.disabled or self._skip_checkpoints
                or self.bank is None or self.ops.window.shape[0] != 1
                or cut < 32 or cut >= self.ops.window.shape[1] or cut % self.ops.source[1]): return
        chunks = cut // self.ops.source[1]
        if chunks & (chunks - 1): return
        from .model import _DecoderInferenceCache
        from .offload import NeuralStateResourcePause
        started, view, fork, owners, entry = self.clock(), None, None, [], None
        try:
            view = FeatureBank(self.ops.pager, self.ops.policy, cut, self.ops.source[1])
            for position, count, values in self.bank.rows:
                view._partial = []
                for value, digest in values:
                    view._partial.append((None if value is None else value.fork(), digest))
                view.rows.append((position, count, tuple(view._partial))); view._partial = []
            if not view.complete(): raise ValueError("pure checkpoint cut has incomplete chronological features")
            owners.append(self.ops.policy.reserve_ram(common._size(self.ops.source) + 8192, "pure intermediate source metadata"))
            tokens, owner = self.ops.copy_tensor(self.ops.window[:, :cut]); owners.append(owner)
            cue_copy = None
            if self.ops.cue is not None:
                cue_copy, owner = self.ops.copy_tensor(self.ops.cue); owners.append(owner)
            fork = self.ops.fork(_DecoderInferenceCache(cut, self.ops.source[0], workspace, attention, hidden_sum, memory_hidden, None))
            proof = self.ops.proof(fork.cache), view.proof()
            if not self.ops.unchanged(): return
            setup = self.lookup_ns + self.capture_ns + self._checkpoint_ns + self.clock() - started
            if not common._worth_reusing(self.compute_ns, setup): return
            entry = FeatureEntry(self.ops.source, tokens, fork, proof,
                self.ops.raw_guards(fork.cache, tokens, cue_copy), owners, cue=self.ops.cue, cue_copy=cue_copy,
                compute_ns=self.compute_ns, setup_ns=setup, performance_key=self.key,
                bank=view, bank_signature=view.signature())
            view, fork, owners = None, None, []
            from .persistent_prefix_reuse import remember_persistent_prefix
            remember_persistent_prefix(self.ops, entry)
        except InterruptedError: raise
        except (MemoryError, NeuralStateResourcePause, ValueError, OSError): self._skip_checkpoints = True
        finally:
            if entry is not None:
                try: entry.close()
                except Exception as error: common._retain_prefix_cleanup(self.scope.brain, entry, error)
            if view is not None:
                try: view.close()
                except Exception as error: common._retain_prefix_cleanup(self.scope.brain, view, error)
            if fork is not None or owners: common._retire_holder(self.scope.brain, fork, owners)
            elapsed = self.clock() - started
            self._checkpoint_ns += max(0, elapsed)
            if elapsed < 0 or not common._worth_reusing(self.compute_ns,
                    self.lookup_ns + self.capture_ns + self._checkpoint_ns): self._skip_checkpoints = True
    @common.optional_prefix_work
    def finish(self, workspace, attention, hidden_sum, memory_hidden):
        if self.reused and not self._tail or self.disabled or self.bank is None: return
        if not self.bank.complete() or not self.ops.unchanged(): self.retire_capture(); return
        from .model import _DecoderInferenceCache
        from .offload import NeuralStateResourcePause
        fork, owners = None, []
        started = self.clock()
        try:
            owners.append(self.ops.policy.reserve_ram(common._size(self.ops.source) + 8192, "pure prefix source metadata"))
            tokens, owner = self.ops.copy_tensor(self.ops.window); owners.append(owner)
            cue_copy = None
            if self.ops.cue is not None:
                cue_copy, owner = self.ops.copy_tensor(self.ops.cue); owners.append(owner)
            private = _DecoderInferenceCache(int(self.ops.window.shape[1]), self.ops.source[0], workspace,
                attention, hidden_sum, memory_hidden, None)
            fork = self.ops.fork(private)
            proof = self.ops.proof(fork.cache), self.bank.proof(ops=self.ops)
            guards = self.ops.raw_guards(fork.cache, tokens, cue_copy)
            if not self.ops.unchanged(): return
            setup_ns = self.lookup_ns + self.capture_ns + self._checkpoint_ns + self.clock() - started
            if not common._worth_reusing(self.compute_ns, setup_ns):
                self.scope.decline(self.key, "declined-observed-feature-capture-overhead", compute_ns=self.compute_ns, setup_ns=setup_ns)
                return
            entry_type = getattr(self.ops, "entry_type", FeatureEntry)
            self.scope.entry = entry_type(self.ops.source, tokens, fork, proof, guards, owners,
                cue=self.ops.cue, cue_copy=cue_copy, compute_ns=self.compute_ns, setup_ns=setup_ns,
                performance_key=self.key, bank=self.bank, bank_signature=self.bank.signature())
            self.bank, fork, owners = None, None, []
            if getattr(self.ops, "allow_persistent", True):
                from .persistent_prefix_reuse import remember_persistent_prefix
                remember_persistent_prefix(self.ops, self.scope.entry)
        except InterruptedError: raise
        except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
            pass
        finally:
            if fork is not None or owners: common._retire_holder(self.scope.brain, fork, owners)
            if self.scope.partial_features is self: self.scope.partial_features = None
    def close(self):
        self.retire_capture()
        if self.cache is not None and not self._cache_delivered:
            cache, self.cache = self.cache, None
            try: cache.close()
            except Exception as error:
                common._retain_prefix_cleanup(self.scope.brain, cache, error)
        if self.materialized is not None:
            materialized, self.materialized = self.materialized, None
            try: materialized.close()
            except Exception as error:
                common._retain_prefix_cleanup(self.scope.brain, materialized, error)
        if self.scope.partial_features is self: self.scope.partial_features = None


@common.optional_prefix_work
def begin_feature_prefill(decoder, window, cue, signature, mode):
    scope = common._REQUEST.get()
    started = common._clock_ns() if scope is not None else 0
    resolved = _feature_ops(decoder, window, cue, signature, mode)
    if resolved is None: return None
    scope, ops = resolved
    clock = getattr(ops, "clock", common._clock_ns)
    attempt_type = getattr(ops, "attempt_type", FeatureAttempt)
    if getattr(ops, "allow_persistent", True) is False and not scope.ram_only:
        # Charge completed preflight work as setup; no host-enqueue-only GPU
        # duration becomes a neural-compute reference.
        started = min(started, clock())
    started -= getattr(ops, "entry_overhead_ns", 0)
    # The typed source descriptor already binds exact token digests and
    # chronology. A refusal may follow equivalent prefix copies without
    # retaining their input tensors. Hashes never authorize a real cache hit.
    key = (hash(ops.source), mode)
    if scope.declined_key == key: return None
    entry = scope.entry
    from .offload import NeuralStateResourcePause
    import torch
    if type(entry) is getattr(ops, "entry_type", FeatureEntry):
        fork = materialized = operation_error = None
        try:
            if (entry.source == ops.source and ops.equal_tokens(entry.tokens, window)
                    and (cue is None) == (entry.cue_copy is None)
                    and (cue is None or ops.equal_values(entry.cue_copy, cue))
                    and entry.raw_guards == ops.raw_guards(entry.fork.cache, entry.tokens, entry.cue_copy)
                    and entry.bank_signature == entry.bank.signature()
                    and entry.proof == (ops.proof(entry.fork.cache), entry.bank.proof(ops=ops)) and ops.unchanged()):
                fork = ops.fork(entry.fork.cache, restore=True)
                materialized = entry.bank.materialize(ops=ops)
                if not ops.unchanged(): raise ValueError("pure prefix owner changed during restoration")
                common._settle_prefix_delivery(scope, fork)
                ops.pager.check_cancelled()
                if not ops.unchanged(): raise ValueError("pure prefix source changed during result retirement")
                restore_ns = clock() - started
                if restore_ns < 0 or not common._worth_reusing(entry.compute_ns, entry.setup_ns + restore_ns):
                    scope.decline(key, "declined-observed-feature-restore-overhead", compute_ns=entry.compute_ns,
                        setup_ns=entry.setup_ns, restore_ns=restore_ns)
                    scope.retire(propagate_stop=True)
                    ops.pager.check_cancelled()
                    if not ops.unchanged(): raise ValueError("pure prefix source changed during template retirement")
                else:
                    scope.last_timing = {"decision": "observed-feature-prefix-win", "referencePrefixNs": entry.compute_ns,
                        "setupNs": entry.setup_ns, "restoreNs": restore_ns, "extraModelForwards": 0}
                    scope._timing_entry = id(entry)
                attempt = attempt_type(scope, ops, lookup_ns=0, key=key, cache=fork.cache, materialized=materialized)
                if not common._allow_live_prefix_delivery(scope, ops, key, entry, restore_ns):
                    return None
                fork.cache, fork.closed, materialized = None, True, None
                scope.hits += 1
                scope.partial_features = attempt
                return attempt
        except (InterruptedError, MemoryError, NeuralStateResourcePause, ValueError, OSError) as error:
            operation_error = error
            if isinstance(error, InterruptedError):
                raise
        except BaseException as error:
            operation_error = error
            raise
        finally:
            common._close_undelivered_prefix(scope.brain,
                (fork if fork is not None and fork.cache is not None else None, materialized), operation_error)
        scope.retire(propagate_stop=True)
        ops.pager.check_cancelled()
    else:
        scope.retire()
    restored = None
    if getattr(ops, "allow_persistent", True):
        from .persistent_prefix_reuse import restore_persistent_prefix
        restored = restore_persistent_prefix(ops, features=True)
    if restored is not None:
        cache, materialized, reference_ns = restored
        try:
            attempt = attempt_type(scope, ops, lookup_ns=clock() - started, key=key,
                cache=cache, materialized=materialized, reference_ns=reference_ns)
        except BaseException as error:
            common._close_undelivered_prefix(scope.brain, (cache, materialized), error)
            raise
        if not common._allow_durable_prefix_delivery(scope, ops, (cache, materialized)):
            return None
        scope.hits += 1
        scope.partial_features = attempt
        return attempt
    lookup_ns = clock() - started
    if lookup_ns < 0: return None
    attempt = attempt_type(scope, ops, lookup_ns=lookup_ns, key=key)
    scope.partial_features = attempt
    return attempt
