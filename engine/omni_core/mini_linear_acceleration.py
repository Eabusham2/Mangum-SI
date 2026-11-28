"""Measured CPU Mini linear execution decisions, never learned state.

Only immutable packed snapshots are consumed. Decisions retain no activations,
weights, expanded factors or answers, and are invalidated by publication,
layout or running operator-source changes. The loaded application's automatic
probe measures decoder work, not whole-request or non-CPU performance.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from contextvars import ContextVar
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
from statistics import median
import struct
import threading
from time import perf_counter
from time import perf_counter_ns as _clock
from weakref import WeakKeyDictionary, ref

import torch

from . import mini_littlebit_batch as _batch
from . import mini_littlebit_ops as _reference_ops
from .acceleration import acceleration_enabled, acceleration_scope
from .model import RotaryEmbedding


@dataclass(frozen=True, slots=True)
class _Trial:
    signature: tuple
    enabled: bool
    reference_ns: float
    candidate_ns: float


_QUALIFIED = WeakKeyDictionary()
_WHOLE = WeakKeyDictionary()
_LINKS = WeakKeyDictionary()
_RUNTIME = WeakKeyDictionary()
_RUNTIME_ATTEMPTS = WeakKeyDictionary()
_RUNTIME_PENDING_SOURCE = WeakKeyDictionary()
_RUNTIME_RAM_REFUSAL = WeakKeyDictionary()
_TRIAL = ContextVar("omni_mini_whole_decode_trial", default=None)
_JOINED = ContextVar("omni_mini_connected_cpu_projection", default=None)
_MAX_PROBE_WORK = 2_000_000
_MAX_RUNTIME_ATTEMPTS = 8  # A loaded mutable decoder cannot accumulate unbounded probes.
_ROTARY_METHODS = tuple((name, getattr(RotaryEmbedding, name), getattr(RotaryEmbedding, name).__code__)
                        for name in ("forward", "_ensure_cache", "configure_max_seq_len"))


@dataclass(frozen=True, slots=True)
class _DecodeTrial:
    exact: bool
    enabled: bool
    reference_seconds: tuple
    candidate_seconds: tuple
    candidate_batches: tuple
    candidate_refused: bool


@dataclass(slots=True)
class _CandidateUse:
    batches: int = 0
    refused: bool = False


def _stock_rotaries(decoder):
    """Recognize only the original decoder blocks' disposable CPU tables."""
    entries = []
    for index, block in enumerate(decoder.blocks):
        module = block.attention.rotary
        if (type(module) is not RotaryEmbedding
                or any(getattr(getattr(module, name, None), "__func__", None) is not method or method.__code__ is not code
                       for name, method, code in _ROTARY_METHODS)
                or not {"cos", "sin"} <= module._non_persistent_buffers_set
                or type(module.head_dim) is not int or module.head_dim < 2 or module.head_dim % 2
                or type(module.max_seq_len) is not int or type(module.max_cached_tokens) is not int
                or min(module.max_seq_len, module.max_cached_tokens) < 1 or type(module.base) is not float):
            return None
        fields = module._buffers
        inverse, cosine, sine = (fields.get(name) for name in ("inverse_frequency", "cos", "sin"))
        if (any(type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.float32
                or value.layout != torch.strided or value.requires_grad for value in (inverse, cosine, sine))
                or inverse.is_inference() or tuple(inverse.shape) != (module.head_dim // 2,)
                or cosine.ndim != 2 or cosine.shape != sine.shape or cosine.shape[1:] != inverse.shape
                or cosine.shape[0] > min(module.max_seq_len, module.max_cached_tokens)
                or any(not value.is_inference() and value._version != 0 for value in (cosine, sine))):
            return None
        entries.append((f"blocks.{index}.attention.rotary", module))
    if not entries or len({id(module) for _, module in entries}) != len(entries):
        return None
    return tuple(entries)


def _decoder_signature(decoder):
    from .mini_native_decoder import mini_decoder_owners

    owners = mini_decoder_owners(decoder)
    rotaries = _stock_rotaries(decoder)
    if rotaries is None:
        return None  # No previously qualified source can match an unknown rotary.
    # The shared pager's learning epoch also changes for the memory graph and
    # other cortex roots. A decoder trial owns exact revisions of its own
    # leaves; unrelated associative observation cannot revoke their timing.
    derived = {f"{name}.{field}" for name, _ in rotaries for field in ("cos", "sin")}
    controls = tuple((name, id(value), value._version, value.dtype, tuple(value.shape))
                     for name, value in decoder.named_buffers()
                     if name not in derived and not name.rsplit(".", 1)[-1].startswith("_mini_"))
    rotary_controls = tuple((name, id(module), type(module), module.head_dim, module.max_seq_len,
        module.max_cached_tokens, module.base, id(module.inverse_frequency), module.inverse_frequency._version,
        _ROTARY_METHODS) for name, module in rotaries)
    pager = decoder._working_pager()
    config = decoder.config
    geometry = (config.max_seq_len, config.d_model, config.n_layers, config.n_heads, config.d_ff, config.vocab_size,
        decoder.global_workspace.slots, decoder.global_workspace.query_chunk_slots,
        tuple((block.attention.query_chunk_tokens, block.attention.key_chunk_tokens) for block in decoder.blocks))
    activity = (id(pager), pager.resident_budget_bytes, pager.scratch_budget_bytes,
        pager.device_tile_budget_bytes, pager.page_tokens,
        tuple(tuple(sorted(pool.items())) for pool in getattr(pager, "_retained_context_pools", ())))
    return (tuple((id(owner), id(getattr(owner, "layout", None)), owner.revision, owner._publication)
                  for owner in owners), _source_stamp(),
        tuple((type(module), getattr(getattr(type(module), "forward", None), "__code__", None))
              for module in decoder.modules()),
        type(decoder).generate.__code__, type(decoder)._forward_bounded.__code__,
        geometry, activity, controls, rotary_controls, torch.get_num_threads(), torch.get_num_interop_threads())


def _whole_allowed(layer):
    joined = _JOINED.get()
    if joined is not None:
        return joined.allows(layer)
    trial = _TRIAL.get()
    if trial is not None:
        eligible = trial[0] == threading.get_ident() and layer in trial[1]
        if not eligible or len(trial) == 2:
            return eligible
        decoder, approved = trial[2](), trial[3]
        return decoder is not None and approved is not None and approved == _decoder_signature(decoder)
    linked = _LINKS.get(layer)
    decoder = None if linked is None else linked()
    approved = None if decoder is None else _WHOLE.get(decoder)
    return approved is not None and approved == _decoder_signature(decoder)


def _batch_scratch_hint(layer, samples):
    """Size optional scratch only. The tile dispatch must still check its source."""
    if samples < 1:
        return False
    joined = _JOINED.get()
    if joined is not None:
        return joined.allows(layer)  # Its existing per-owner admission is already local.
    trial = _TRIAL.get()
    if trial is not None:
        return (trial[0] == threading.get_ident() and layer in trial[1]
                and (len(trial) == 2 or trial[2]() is not None and trial[3] is not None))
    linked = _LINKS.get(layer)
    decoder = None if linked is None else linked()
    if decoder is None or _WHOLE.get(decoder) is None:
        return False
    decisions = _QUALIFIED.get(layer, {})
    return any(decision.enabled for rows in {min(samples, 32), samples % 32}
               if (decision := decisions.get(rows)) is not None)


def _same_decode_values(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.detach().contiguous().reshape(-1).view(torch.uint8),
                            right.detach().contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same_decode_values(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return struct.pack("<d", left) == struct.pack("<d", right)
    return left == right


@contextmanager
def _private_rotary_tables(rotaries):
    originals = tuple((module, module.cos, module.sin) for _, module in rotaries)
    try:
        yield
    finally:
        for module, cosine, sine in originals:
            if module.cos is not cosine:
                module.cos = cosine
            if module.sin is not sine:
                module.sin = sine


def _qualify_decoder(decoder, input_ids, *, seed=431, use_cache=False):
    """Bounded private qualification of the actual CPU decoder, not a user flag.

    Until this exact live source wins TWO >5% complete forward+decode pairs,
    normal inference remains on the original path. The private result is not
    saved, copied into learned state, or transferable to another decoder.
    """
    from .mini_native_linear import MiniNativeLinear
    from .mini_native_decoder import mini_decoder_owners

    mini_decoder_owners(decoder)  # Require the issued complete decoder, not a fixture surrogate.
    if (not acceleration_enabled() or decoder.training or input_ids.device.type != "cpu"
            or input_ids.ndim != 2 or not 1 <= input_ids.numel() <= 32):
        raise ValueError("Mini qualification requires an enabled CPU decoder and bounded prompt")
    rotaries = _stock_rotaries(decoder)
    if rotaries is None:
        raise ValueError("Mini qualification requires its original stock rotary owners")
    layers = frozenset(layer for layer in decoder.modules() if type(layer) is MiniNativeLinear)
    state_bytes = sum(value.numel() * value.element_size() for value in decoder.state_dict().values())
    if state_bytes > 8 * 1024 * 1024:
        raise ValueError("Mini automatic CPU decoder qualification exceeds its bounded fixture budget")

    def state():
        digest = sha256()
        for name, value in decoder.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().contiguous().numpy().tobytes())
        return digest.digest()

    def run(enabled):
        with _private_rotary_tables(rotaries), torch.no_grad(), acceleration_scope(enabled):
            logits = decoder(input_ids)["logits"].clone()
            tokens, scores = decoder.generate(input_ids, max_new_tokens=2, seed=seed, use_cache=use_cache)
            return logits, tokens, scores, decoder.last_generation_neural_state.clone()

    workspace = 4 * state_bytes + 32 * (input_ids.numel() + 2) * decoder.config.vocab_size + 65536
    policy = decoder.native_core_pager.shared_resource_policy
    _WHOLE.pop(decoder, None)
    with policy.reserve_ram(workspace, "Mini private complete CPU decode qualification"):
        token = _TRIAL.set((threading.get_ident(), layers))
        try:
            before = state()
            expected = run(False)
            actual = run(True)  # Cold component qualification is separately incurred.
            exact = _same_decode_values(expected, actual) and state() == before
            signature = _decoder_signature(decoder)
            if signature is None:
                raise ValueError("Mini qualification lost its original stock rotary owners")
            # Measured pairs pay the SAME live whole-source activation guard
            # as normal promoted inference; the cold warm-up alone may use
            # the cheap issuance check to discover component candidates.
            timings = {False: [], True: []}
            candidate_batches, candidate_refused = [], False
            for order in ((False, True), (True, False)):
                for enabled in order:
                    use = _CandidateUse()
                    _TRIAL.set((threading.get_ident(), layers, ref(decoder), signature, use))
                    start = perf_counter()
                    result = run(enabled)
                    timings[enabled].append(perf_counter() - start)
                    if enabled:
                        candidate_batches.append(use.batches)
                        candidate_refused |= use.refused
                    exact = exact and _same_decode_values(expected, result) and state() == before
            # Parity/timing on a pair of stock fallbacks is not a candidate
            # win. Both measured arms must really use an admitted tile.
            enabled = (exact and len(candidate_batches) == 2 and all(candidate_batches) and not candidate_refused
                and _decoder_signature(decoder) == signature and all(
                    0 < candidate < .95 * ordinary for ordinary, candidate in zip(timings[False], timings[True])))
            if enabled:
                _WHOLE[decoder] = signature
                for layer in layers:
                    _LINKS[layer] = ref(decoder)
            return _DecodeTrial(exact, enabled, tuple(timings[False]), tuple(timings[True]), tuple(candidate_batches), candidate_refused)
        finally:
            _TRIAL.reset(token)


def _selected_ram_epoch(decoder):
    """Read the live Main-reviewed grant only as a retry stamp, not as RAM authority."""
    from .mini_connected_load_authority import _ledger_identity, _open_ledger
    from .offload import ResourcePolicy
    from .shared_resource_ledger import SharedResourceLedger

    policy = decoder.native_core_pager.shared_resource_policy
    if type(policy) is not ResourcePolicy:
        return None
    owner = policy.shared_resource_owner_id
    ledger, path = policy._shared_ledger_instance, os.environ.get("OMNI_SHARED_RESOURCE_LEDGER")
    session, main_pid = os.environ.get("OMNI_MEMORY_OWNER_SESSION"), os.environ.get("OMNI_MEMORY_OWNER_PID")
    if (policy._trusted_memory_actor != owner
            or os.environ.get("OMNI_MEMORY_OWNER_SCOPE") != "brain-worker-family"
            or os.environ.get("OMNI_MEMORY_BRAIN_WORKER_PID") != str(os.getpid())
            or type(ledger) is not SharedResourceLedger or ledger.pid != os.getpid()
            or not path or ledger.path != Path(path) or not session or not main_pid):
        return None
    try:
        with _open_ledger(ledger.path, _ledger_identity(ledger.path), "ro") as db:
            row = db.execute("SELECT pid,session,epoch,budget FROM active_runtime_ram WHERE owner=?", (owner,)).fetchone()
        if (row is not None and str(row[0]) == main_pid and row[0] != os.getpid() and row[1] == session
                and type(row[2]) is int and row[2] > 0 and type(row[3]) is int and row[3] > 0):
            return owner, row[0], session, row[2], row[3]
    except (OSError, ValueError, sqlite3.Error):
        pass  # An absent or unverified grant must not open a retry window.
    return None


def _retry_after_ram_review(decoder, refused, selected):
    if refused is None or selected is None:
        return False
    previous, required = refused
    if (previous is None or selected[:3] != previous[:3] or selected[3] <= previous[3]
            or type(required) is not int or required <= 0):
        return False
    from .offload import NeuralStateResourcePause

    policy = decoder.native_core_pager.shared_resource_policy
    try:
        status = policy.status(estimated_ram_bytes=required, fresh_memory_sample=True)
    except NeuralStateResourcePause as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        return False
    except (OSError, sqlite3.Error):
        return False
    # The existing optional probe will independently take the real leases.
    return (status.get("ramAdmissionVerified") is True and status.get("memoryPressure") is False
            and _selected_ram_epoch(decoder) == selected)


def _stable_new_runtime_source(decoder, source):
    attempts = _RUNTIME_ATTEMPTS.get(decoder, ())
    if len(attempts) >= _MAX_RUNTIME_ATTEMPTS or any(source == attempted for attempted, _ in attempts):
        return False
    if _RUNTIME_PENDING_SOURCE.get(decoder) != source:
        _RUNTIME_PENDING_SOURCE[decoder] = source
        return False
    return True


def _claim_runtime_attempt(decoder, source, grant):
    attempts = _RUNTIME_ATTEMPTS.get(decoder, ())
    if len(attempts) >= _MAX_RUNTIME_ATTEMPTS or (source, grant) in attempts:
        return False
    _RUNTIME_PENDING_SOURCE.pop(decoder, None)
    _RUNTIME_ATTEMPTS[decoder] = (*attempts, (source, grant))
    return True


def _remember_runtime_ram_refusal(decoder, grant, error):
    readings = error.status
    _RUNTIME_RAM_REFUSAL[decoder] = (grant, readings.get("estimatedRamBytes") if isinstance(readings, dict) else None)


def prepare_mini_cpu_acceleration(decoder):
    """Qualify only at the existing quiescent CPU boundary, with bounded retries."""
    if not acceleration_enabled():
        return {"status": "off"}
    attempts = _RUNTIME_ATTEMPTS.get(decoder, ())
    previous = _RUNTIME.get(decoder)
    grant = None
    if previous is not None:
        status = previous["status"]
        cached = {**previous, "qualificationReused": True}
        # A completed rejection is a verdict, not a transient admission
        # failure. Keep its original cheap stock path (no source census).
        if status not in ("verified-candidate", "resource-refused"):
            return cached
        if len(attempts) >= _MAX_RUNTIME_ATTEMPTS and status == "resource-refused":
            return cached
        if status == "resource-refused":
            grant = _selected_ram_epoch(decoder)
            if not _retry_after_ram_review(decoder, _RUNTIME_RAM_REFUSAL.get(decoder), grant):
                return cached
    source = _decoder_signature(decoder)
    if previous is not None:
        approved = _WHOLE.get(decoder)
        if status == "verified-candidate" and approved is not None and source == approved:
            return cached
        _WHOLE.pop(decoder, None)
        if source is None:
            _RUNTIME_PENDING_SOURCE.pop(decoder, None)
            return {**cached, "status": "source-changed"} if status == "verified-candidate" else cached
        if status == "verified-candidate":
            if not attempts or source == attempts[-1][0]:
                return {**cached, "status": "source-changed"} if status == "verified-candidate" else cached
            # Don't spend an entire shadow decode in the first request after
            # training/geometry changes; require the same new exact source at
            # a second eligible boundary. Continuous changes stay on stock.
            fallback = {**cached, "status": "source-changed"}
            if not _stable_new_runtime_source(decoder, source):
                return fallback
    if source is None:
        return {"status": "stock-only", "qualificationReused": False}
    grant = grant if grant is not None else _selected_ram_epoch(decoder)
    if not _claim_runtime_attempt(decoder, source, grant):
        return {"status": "stock-only", "qualificationReused": True}

    from .generation_invocation import GenerationInvocation, GenerationMetadataOwner
    from .offload import NeuralStateResourcePause

    # No user prompt, live sampler or reply callbacks enter the timing probe.
    owned = tuple((name, module) for name, module in decoder.named_modules()
                  if isinstance(module, GenerationMetadataOwner))
    frame = GenerationInvocation(owned, restored={name: {} for name, _ in owned})
    try:
        with frame.activate():
            result = _qualify_decoder(decoder, torch.tensor([[3, 7, 19]], dtype=torch.long, device="cpu"), use_cache=True)
    except NeuralStateResourcePause as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        _remember_runtime_ram_refusal(decoder, grant, error)
        report = {"status": "resource-refused"}
    except ValueError:
        # Unsupported cold-probe geometry never removes the stock path.
        report = {"status": "stock-only"}
    else:
        report = {"status": ("verified-candidate" if result.enabled else "stock-faster" if result.exact else "not-exact"),
                  "exact": result.exact, "referenceSeconds": result.reference_seconds,
                  "candidateSeconds": result.candidate_seconds, "candidateBatches": result.candidate_batches,
                  "candidateRefused": result.candidate_refused}
    finally:
        frame.close_ultra_activity()
    if report["status"] != "resource-refused":
        _RUNTIME_RAM_REFUSAL.pop(decoder, None)
    _RUNTIME[decoder] = report
    return {**report, "qualificationReused": False}


def _source_stamp():
    # Include the live dependencies actually used by each algorithm, not just
    # the public entry points. No on-disk source or user-selected flag is trusted.
    functions = (_batch.batch_forward, _batch.batch_forward_snapshot, _batch._batch_forward,
        _batch._ordered_dot, _batch._validated_view,
        _batch._exact, _batch._scales, _batch._segments, _batch._sign,
        _batch.reduce, _batch.add, _batch.mul, _batch.installed_mini_cpu_kernel, _reference_ops._values,
        _reference_ops.PackedMiniProjection.forward,
        _reference_ops.PackedMiniProjection._paths,
        _reference_ops.PackedMiniProjection._forward_rows,
        _reference_ops._ordered_reference_rows, _reference_ops._reference_row_operators,
        _reference_ops._sign, _reference_ops._scales, _reference_ops._segments,
        _reference_ops._exact, _ordinary, _candidate, _selected_candidate, _bias, _same, _same_decode_values)
    native = _batch.installed_mini_cpu_kernel() if acceleration_enabled() else None
    binding = None if native is None else (native.identity, id(native.forward), type(native).project.__code__)
    return tuple((id(value), getattr(value, "__code__", None)) for value in functions), binding


def _ordinary(source, inputs):
    values = tuple(source.projection.forward(row) for row in inputs)
    return _bias(values, source.bias)


def _bias(values, bias):
    if bias is None:
        return values
    return tuple(tuple(value + offset for value, offset in zip(row, bias)) for row in values)


def _candidate(source, inputs):
    return _bias(_batch.batch_forward_snapshot(source.projection, inputs), source.bias)


def _selected_candidate(source, inputs):
    """A mapped ABI refusal cannot be timed or served as that same candidate."""
    kernel = _batch.installed_mini_cpu_kernel()
    if kernel is None:
        return _candidate(source, inputs)  # Python batching may qualify independently.
    projection = source.projection
    values = kernel.project(projection.layout, projection.payload, inputs)
    return None if values is None else _bias(values, source.bias)


def _same(left, right):
    # Numeric equality alone would hide a changed signed zero.
    return len(left) == len(right) and all(len(a) == len(b) and all(
        struct.pack("<d", x) == struct.pack("<d", y) for x, y in zip(a, b))
        for a, b in zip(left, right))


def _batch_projection(layer, source, rows):
    """Return an admitted exact candidate, or None for the unchanged fallback."""
    joined = _JOINED.get()
    if joined is not None:
        return joined.project(layer, source, rows) if acceleration_enabled() else None
    if (not acceleration_enabled() or not _whole_allowed(layer)
            or not 0 < len(rows) <= min(32, _batch.MAX_BATCH_SIZE)):
        return None
    layout = source.projection.layout
    work = len(rows) * sum(layout.ranks) * (layout.rows + layout.cols)
    if work > _MAX_PROBE_WORK:
        return None
    signature = (source.revision, id(layout), layout.rows, layout.cols, layout.ranks,
        _source_stamp(), _batch.MAX_BATCH_SIZE)
    decisions = _QUALIFIED.setdefault(layer, {})
    previous = decisions.get(len(rows))
    trial = _TRIAL.get()
    if trial is None and (previous is None or previous.signature != signature):
        # A whole-decode win does not authorize a new unseen component shape
        # or source to qualify itself on an unrelated production request.
        return None
    if previous is not None and previous.signature == signature and not previous.enabled:
        return None
    # The caller's existing activity lease admits this tile workspace before
    # allocating the result. Re-admitting every tile would add a fresh process
    # memory sample/ledger transaction to each real projection invocation.
    inputs = tuple(tuple(row.tolist()) for row in rows)
    if previous is not None and previous.signature == signature:
        use = trial[4] if trial is not None and len(trial) == 5 else None
        try:
            result = _selected_candidate(source, inputs)
        except (ValueError, TypeError, OverflowError):
            result = None
        if result is not None:
            if use is not None:
                use.batches += 1
            return result
        if use is not None:
            use.refused = True
        decisions[len(rows)] = _Trial(signature, False, previous.reference_ns, previous.candidate_ns)
        return None  # The original per-row stock path retains the tile.
    reference_times, candidate_times = [], []
    exact, reference = True, None
    try:
        # Alternate order to reduce cold/order bias. Every measured pair
        # must win, and the medians must clear a conservative 5% margin.
        for index in range(3):
            order = (False, True) if index % 2 == 0 else (True, False)
            for candidate in order:
                start = _clock()
                value = _selected_candidate(source, inputs) if candidate else _ordinary(source, inputs)
                elapsed = _clock() - start
                if candidate:
                    if value is None:
                        exact = False
                        break
                    candidate_value = value
                    candidate_times.append(elapsed)
                else:
                    reference = value
                    reference_times.append(elapsed)
            if not exact or not _same(reference, candidate_value):
                exact = False
                break
    except (ValueError, TypeError, OverflowError):
        exact = False
    ref_ns = median(reference_times) if reference_times else 0
    candidate_ns = median(candidate_times) if candidate_times else float("inf")
    enabled = (exact and len(reference_times) == len(candidate_times) == 3
        and all(0 < cand < .95 * ref for ref, cand in zip(reference_times, candidate_times))
        and candidate_ns < .95 * ref_ns)
    decisions[len(rows)] = _Trial(signature, enabled, ref_ns, candidate_ns)
    # During qualification the real reference has already been computed;
    # serve it even on rejection, rather than repeating the work.
    return reference
