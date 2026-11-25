"""Live-owner durable pure-prefix checkpoints through the existing safe Store.

Only derived pre-expert tensors and exact pageable workspace/KV values live
here. A private live index issues lookup authority; CURRENT/cache JSON alone
is never adopted. Cross-process checkpoint anchors are a separate gate.
"""
from __future__ import annotations

from collections import OrderedDict, deque
import hashlib
import json
import stat
import struct
import types
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import re
import threading
import uuid
import weakref

from . import exact_prefix_reuse as common
from . import working_page_records as page_records


_SLOT = "_live_exact_prefix_bank"
_FORMAT = "omni-derived-pure-prefix-v2"
_LIMIT = 32
_PRESSURE_MISS = object()
_CONTROL_FIELDS = ("eps", "base", "scale", "dimensions", "slots", "iterations", "query_chunk_slots",
    "query_chunk_tokens", "key_chunk_tokens", "n_heads", "head_dim", "dropout", "max_seq_len", "d_model", "d_ff",
    "max_cached_tokens", "in_features", "out_features", "padding_idx", "num_embeddings", "embedding_dim",
    "output_dtype", "has_bias", "width", "rank", "interval", "active_experts", "p", "inplace")


def _sha(value):
    from .ultra_cursor_cache import signature_source
    return hashlib.sha256(json.dumps(signature_source(value), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _constant(value):
    if type(value) is types.CodeType: return _code_fields(value)
    if type(value) is bytes: return "bytes", value.hex()
    if type(value) is float: return "float64", struct.pack("!d", value).hex()
    if type(value) is complex: return "complex128", struct.pack("!dd", value.real, value.imag).hex()
    if type(value) is tuple: return "tuple", tuple(_constant(item) for item in value)
    if type(value) is frozenset: return "frozenset", tuple(sorted((_constant(item) for item in value), key=repr))
    if value is Ellipsis: return "ellipsis",
    if value is None or type(value) in (str, bool, int): return type(value).__name__, value
    raise ValueError("durable pure callable has an opaque code constant")


def _code_fields(code):
    return (code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_nlocals,
        code.co_stacksize, code.co_flags, code.co_code.hex(), getattr(code, "co_exceptiontable", b"").hex(),
        code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
        tuple(_constant(item) for item in code.co_consts))


@lru_cache(maxsize=2048)
def _portable_code_sha(code):
    # marshal's object/reference intern flags are not a stable cross-lifetime
    # code identity. Hash exact immutable semantic bytecode/constant fields.
    return _sha(_code_fields(code))


def _position(ops):
    actual = getattr(ops, "request", None)
    request = common.current_prefix_invocation(ops.decoder, ops.window, ops.cue, actual=actual)
    position = None if request is None else getattr(request, "prefix_coordinates", None)
    if type(position) is not tuple or len(position) != 3 or position[:2] != (0, 0) or position[2] is not None:
        return None  # Shifted/exact-memory windows retain ordinary arithmetic.
    return position


def _enabled(ops):
    if common.best_work_prefix_trial_active(): return False
    brain, pager = ops.brain, ops.pager
    config = getattr(brain, "config", None)
    settings = getattr(config, "device_resource_settings", None)
    directory = getattr(brain, "_live_paging_cache_directory", None)
    manager = getattr(ops.policy, "device_resources", None)
    return (getattr(config, "disk_state_offload", False) is True
        and (settings is None or settings.get("allowStorageSpill") is True)
        and (manager is None or manager.settings.get("allowStorageSpill") is True)
        and pager.scratch_budget_bytes > 0 and callable(getattr(ops.policy, "reserve_spill", None))
        and isinstance(directory, Path) and re.fullmatch("[0-9a-f]{32}", directory.name) is not None
        and directory.is_dir() and not directory.is_symlink()
        and isinstance(getattr(brain, "brain_id", None), str) and _position(ops) is not None)


def _group(ops):
    # Complete existing signature/runtime/control identity, excluding ONLY
    # this request's total token length. The cue's original identity remains
    # conservative authority; its independent bytes are verified on restore.
    source = ops.source
    stable = persistent_cache_binding(ops)
    if stable is not None:
        return _sha(("verified-checkpoint-pure-prefix-v2", getattr(ops, "mode", "basic"),
            tuple(sorted(stable.items())), int(ops.window.shape[0]), int(source[1])))
    if getattr(ops, "mode", None) in {"standard", "ultra"}:
        # The current typed source is still validated by FeatureOps on every
        # lookup/return. PURE workspace/block values do not depend on a
        # regional trial/history: current trials consume all chunks again.
        return _sha((source[:6], (ops.window.shape[0],), source[7:10], source[10][1], source[11], _position(ops)))
    return _sha((source[:6], (ops.window.shape[0],), source[7:], getattr(ops, "controls", None), _position(ops)))


def live_pure_controls(decoder):
    """Version/scalar identity only; no learned bytes or output cache."""
    result = []
    for name, module in decoder.named_modules():
        fields = tuple((field, module.__dict__[field]) for field in _CONTROL_FIELDS if field in module.__dict__)
        indices = tuple((field, id(value), int(value._version), tuple(value.shape), tuple(value.stride()), str(value.dtype), str(value.device))
            for field, value in getattr(module, "_buffers", {}).items() if field in {"_index", "_gain_index"} and value is not None)
        result.append((name, fields, indices))
    value = tuple(result)
    if common._size(value) > common._METADATA_LIMIT: raise ValueError("optional pure numerical controls exceed metadata admission")
    return value


def _prefixes(ops):
    import torch
    count, block = int(ops.window.shape[1]), int(ops.source[1])
    scratch = block * int(ops.window.shape[0]) * ops.window.element_size() * 2 + 32768
    if scratch > common._METADATA_LIMIT: raise ValueError("optional radix scan exceeds its admitted scratch")
    digest = hashlib.sha256()
    with ops.policy.reserve_ram(scratch, "durable pure prefix radix scan"):
        for start in range(0, count, block):
            stop = min(count, start + block)
            value = ops.window[:, start:stop].detach().contiguous().view(torch.uint8)
            digest.update(value.numpy().tobytes())
            yield stop, digest.hexdigest()


def _tensor(value, chunk_bytes):
    from .ultra_host_activity_state import tensor_record
    return None if value is None else tensor_record(value, chunk_bytes)


def _encode_value(value, pager, chunk_bytes):
    import torch
    from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
    from .ultra_host_activity_state import tensor_record
    if value is None: return None
    if type(value) is torch.Tensor: return ("tensor", tensor_record(value, chunk_bytes))
    if type(value) is SavedActivityTensor:
        if value.pager is not pager or value._closed: raise ValueError("derived prefix has foreign saved pages")
        return ("saved", tensor_record(value.restore(torch.device("cpu")), chunk_bytes))
    if type(value) is PagedTensorSequence:
        if value.pager is not pager or value._closed: raise ValueError("derived prefix has foreign KV pages")
        ends, pages = page_records.sequence_page_records(value, chunk_bytes)
        record = {"kind": "sequence", "shape": tuple(value.shape), "dtype": page_records.dtype_name(value.dtype),
            "axis": value.axis, "ends": ends, "pageTokens": value._page_tokens, "pages": pages}
        # _sequence validates stored VerifiedBlob leaves, so actual page cuts
        # are checked on decode after the Store has authenticated each leaf.
        return ("sequence", record)
    raise ValueError("derived prefix refuses an opaque cache component")


def _cue_sha(ops):
    from .prefix_feature_bank import _digest
    if ops.cue is None: return _sha(None)
    size = ops.cue.numel() * ops.cue.element_size()
    if size * 2 + 32768 > common._METADATA_LIMIT: raise ValueError("optional cue proof exceeds bounded metadata scratch")
    with ops.policy.reserve_ram(size * 2 + 32768, "durable pure cue byte proof"):
        return _sha((tuple(ops.cue.shape), str(ops.cue.dtype), _digest(ops.cue)))


def _payload(entry, ops, group, prefix):
    cache, chunk = entry.fork.cache, 8192
    from .model import _DecoderInferenceCache
    if type(cache) is not _DecoderInferenceCache: raise ValueError("derived prefix needs its pure leaf cache")
    value = lambda item: _encode_value(item, ops.pager, chunk)
    bank = getattr(entry, "bank", None)
    if bank is not None and getattr(bank, "start_position", 0) != 0:
        raise ValueError("cached pure deltas are not v2 persistent prefill records")
    rows = None if bank is None else tuple((position, count, tuple(value(item) for item, _digest in items))
        for position, count, items in bank.rows)
    return dict(format=_FORMAT, group=group, cut=int(cache.length), computeNs=entry.compute_ns, features=rows,
        prefixSha256=prefix, cueSha256=_cue_sha(ops),
        workspace=tuple(tuple(value(item) for item in (row.queries, row.mass, row.weighted_values)) for row in cache.workspace),
        attention=tuple(tuple(value(item) for item in (row.key, row.value)) for row in cache.attention),
        hiddenSum=value(cache.hidden_sum), memory=value(cache.memory_hidden), last=value(cache.neural_state))


class _Decode:
    def __init__(self, ops, *, smaller_exact_cut=False):
        self.ops, self.pages, self.owners = ops, [], []
        self._closing = False
        self._smaller_exact_cut = smaller_exact_cut
    def tensor(self, record):
        from .ultra_host_activity_state import tensor_bytes, decode_tensor, _ORIGINAL_DECODE_TENSOR
        if record is None: return None
        size = tensor_bytes(record)
        # Stage custody before admission, and attach the actual destination
        # before a page read can Stop and retain it in an exception traceback.
        owner = common._StorageLease(None)
        self.owners.append(owner)
        reserve = self.ops.policy.reserve_ram
        if self._smaller_exact_cut:
            from . import offload
            optional = getattr(offload, "_optional_prefix_ladder_reserve", None)
            if optional is not None:
                reserve = optional(self.ops.policy, reserve) or reserve
        lease = reserve(size * 2 + 32768, "durable pure prefix tensor restore")
        owner.promise.lease = lease
        optional_transfer = False
        if self._smaller_exact_cut:
            from . import jsonl_span_runtime
            original, address = _ORIGINAL_DECODE_TENSOR
            optional_transfer = decode_tensor is original and jsonl_span_runtime.matches(original, address)
        value = (decode_tensor(record, _bind_destination=owner.promise.bind, _prefix_finite_check=True,
                    _prefix_transfer_ram_policy=self.ops.policy) if optional_transfer
            else decode_tensor(record, _bind_destination=owner.promise.bind, _prefix_finite_check=True))
        lease.mark_allocated(size)
        return value
    def value(self, record):
        import torch
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
        from .ultra_host_activity_state import _DTYPES
        if record is None: return None
        if type(record) is not tuple or len(record) != 2: raise ValueError("derived prefix component schema differs")
        kind, data = record
        if kind == "tensor": return self.tensor(data)
        if kind == "saved":
            value = SavedActivityTensor(self.ops.pager, self.tensor(data)); self.pages.append(value); return value
        if kind != "sequence": raise ValueError("derived prefix component is not a pure tensor/page")
        page_records.validate_sequence_record(data)
        value = PagedTensorSequence(self.ops.pager, data["shape"], _DTYPES[data["dtype"]], data["axis"])
        self.pages.append(value); value._page_tokens = data["pageTokens"]
        for record, end in zip(data["pages"], data["ends"]):
            value.pages.append(self.ops.pager.save_page(self.tensor(record), retained_context=True))
            value.ends.append(end); value._shape[value.axis] = end
        return value
    def cache(self, record, signature):
        from .model import _DecoderInferenceCache, _WorkspaceInferenceChunk, _AttentionInferenceCache
        return _DecoderInferenceCache(record["cut"], signature,
            [_WorkspaceInferenceChunk(*(self.value(item) for item in row)) for row in record["workspace"]],
            [_AttentionInferenceCache(*(self.value(item) for item in row)) for row in record["attention"]],
            self.value(record["hiddenSum"]), self.value(record["memory"]), self.value(record["last"]))
    def finish(self):
        common._retire_holder(self.ops.brain, None, self.owners); self.owners = []
        self.pages.clear()
    def close(self):
        if self._closing:
            raise RuntimeError("durable prefix scratch retirement cannot reenter its owner")
        self._closing = True
        first = None
        try:
            # Each saved activity owns a separate pager child. A refused
            # close keeps that exact child for retry but must not pin its
            # siblings, or the independent temporary tensor leases.
            for index in range(len(self.pages) - 1, -1, -1):
                try:
                    self.pages[index].close()
                except BaseException as error:
                    if first is None or (isinstance(error, InterruptedError) and not isinstance(first, InterruptedError)):
                        first = error
                else:
                    self.pages.pop(index)
            try:
                common._retire_holder(self.ops.brain, None, self.owners)
                self.owners = []
            except BaseException as error:
                if first is None or (isinstance(error, InterruptedError) and not isinstance(first, InterruptedError)):
                    first = error
            if first is not None:
                raise first
        finally:
            self._closing = False


class _DiskEntry:
    def __init__(self, store):
        self.store, self.pointer, self.setup_ns = store, None, 0
        self.persisted, self.erase_requested = False, False
        self.lineage = ()
    def close(self):
        if self.store is not None:
            if self.persisted and not self.erase_requested: self.store.close()
            else:
                self.store.discard_ephemeral()
                self.store.close()
            self.store = self.pointer = None
            self.lineage = ()


def _held_signed_record(bank, key):
    if bank is None or bank.revoked:
        return False
    entry = bank.entries.get(key)
    return type(entry) is _DiskEntry and entry.persisted is True and entry.store is not None


class LivePrefixBank:
    """Bounded index in the existing brain's actual live-cache lifetime."""
    def __init__(self, ops):
        self.brain, self.policy, self.thread = ops.brain, ops.policy, threading.get_ident()
        self.entries, self.refused, self.epoch = OrderedDict(), None, _sha(ops.brain.decoder._generation_signature(None))
        self.busy, self.revoked = 0, False
        self.lease = ops.policy.reserve_ram(32768 + _LIMIT * 4096, "durable pure prefix live radix index")
    def retire_entry(self, key, *, erase=False):
        value = self.entries.pop(key, None)
        if value is None: return 0
        value.erase_requested = value.erase_requested or erase
        try: value.close(); return 1
        except InterruptedError:
            self.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(value)
            raise
        except Exception:
            self.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(value); return 0
    def retire(self):
        self.revoked = True
        if self.busy: return 0
        count = 0
        try:
            while self.entries: count += self.retire_entry(next(iter(self.entries)))
        except InterruptedError:
            pending = self.brain.__dict__.setdefault("_exact_prefix_retirements", [])
            if not any(value is self for value in pending): pending.append(self)
            raise
        if self.lease is not None:
            lease = self.lease
            try: lease.release(); self.lease = None; count += 1
            except InterruptedError:
                pending = self.brain.__dict__.setdefault("_exact_prefix_retirements", [])
                if not any(value is self for value in pending): pending.append(self)
                raise
            except Exception:
                # No second release in the same unwind. The revoked bank is
                # already the exact retry owner of this remaining receipt.
                pending = self.brain.__dict__.setdefault("_exact_prefix_retirements", [])
                if not any(value is self for value in pending): pending.append(self)
        return count
    close = retire


def _bank(ops, *, create):
    # The ordinary disabled-policy path may retire a live bank. A private
    # calibration must not discover, borrow, create, or retire that bank.
    if common.best_work_prefix_trial_active(): return None
    if not _enabled(ops):
        retire_persistent_prefixes(ops.brain)
        return None
    bank = ops.brain.__dict__.get(_SLOT)
    epoch = _sha(ops.brain.decoder._generation_signature(None))
    if bank is not None and (type(bank) is not LivePrefixBank or bank.policy is not ops.policy
            or bank.thread != threading.get_ident() or bank.epoch != epoch or bank.lease is None or bank.revoked):
        retire_persistent_prefixes(ops.brain); bank = None
    if bank is not None and bank.busy: return None
    if bank is None and create:
        bank = LivePrefixBank(ops); ops.brain.__dict__[_SLOT] = bank
    return bank


def _portable_controls(ops):
    """Known scalar numerical controls and actual small control-buffer bits.

    Learned tensors are represented by the independently issued checkpoint
    anchor, never reread/hashed here. Unknown/large operational indices decline
    durable adoption rather than dropping an exact dependency.
    """
    from .prefix_feature_bank import _digest
    import torch
    result = []
    for name, module in ops.decoder.named_modules():
        fields = tuple((field, module.__dict__[field]) for field in _CONTROL_FIELDS if field in module.__dict__)
        common._size(fields)
        methods = []
        for field in ("forward", "forward_cached", "causal_summaries", "causal_step", "condition", "_generation_step_bounded"):
            method = getattr(type(module), field, None)
            code = getattr(method, "__code__", None)
            if code is not None: methods.append((field, _portable_code_sha(code)))
        indices = []
        for field in ("_index", "_gain_index"):
            value = getattr(module, "_buffers", {}).get(field)
            if value is None: continue
            if type(value) is not torch.Tensor or value.device.type != "cpu": raise ValueError("durable pure control is not a CPU tensor")
            size = value.numel() * value.element_size()
            if size * 2 + 32768 > common._METADATA_LIMIT: raise ValueError("durable operational-index proof is too large")
            with ops.policy.reserve_ram(size * 2 + 32768, "durable pure numerical-control proof"):
                indices.append((field, tuple(value.shape), str(value.dtype), _digest(value)))
        result.append((name, type(module).__module__, type(module).__qualname__, fields, tuple(methods), tuple(indices)))
    return _sha(tuple(result))


@common.optional_prefix_work
def persistent_cache_binding(ops):
    """Stable digest data only; never a cache/JSON-issued checkpoint handle.

    Generic connected adapters supply the original root request/window/cue;
    they fold their route and exact intermediate dependency bits into a group.
    """
    try:
        if not _enabled(ops) or not ops.unchanged(): return None
        from .checkpoint_cache_anchor import current_checkpoint_anchor
        from .persistent_cache_auth import persistent_cache_source_sha256, _binding as auth_binding
        if auth_binding(ops.brain) is None: return None
        anchor = current_checkpoint_anchor(ops.brain)
        if anchor is None: return None
        source = persistent_cache_source_sha256(ops.brain, anchor)
        if source is None: return None
        bank = _bank(ops, create=True)
        if bank is None: return None
        scope = common._REQUEST.get()
        previous = getattr(bank, "runtime_scope", None)
        law = common._execution()
        if (getattr(bank, "runtime_sha", None) is None or previous is None or previous() is not scope
                or getattr(bank, "runtime_law", None) != law):
            from .execution_compatibility import capture_execution_compatibility
            with ops.policy.reserve_ram(common._METADATA_LIMIT, "durable pure runtime fingerprint metadata"):
                if hasattr(ops.brain.decoder, "_ultra_native_owner_registry"):
                    from .ultra_execution_compatibility import capture_ultra_execution_compatibility
                    bank.runtime_sha = capture_ultra_execution_compatibility(ops.brain.decoder,
                        getattr(ops.brain, "device", "cpu"))["sha256"]
                else:
                    bank.runtime_sha = capture_execution_compatibility(getattr(ops.brain, "device", "cpu"))["sha256"]
            bank.runtime_scope = weakref.ref(scope) if scope is not None else lambda: None
            bank.runtime_law = law
        control = _portable_controls(ops)
        cue = _cue_sha(ops)
        chunk = getattr(ops, "persistent_chunk_tokens", None)
        if chunk is None: chunk = ops.source[1]
        result = dict(sourceSha256=source, runtimeSha256=_sha((bank.runtime_sha, common._execution())),
            controlsSha256=control, coordinatesSha256=_sha((_position(ops), int(chunk))), cueSha256=cue)
        return result if ops.unchanged() and current_checkpoint_anchor(ops.brain) is anchor else None
    except InterruptedError: raise
    except (OSError, ValueError, TypeError, RuntimeError, ImportError):
        return None


def retire_persistent_prefixes(brain, *, erase=False):
    if common.best_work_prefix_trial_active(): return 0
    bank = brain.__dict__.pop(_SLOT, None)
    if type(bank) is LivePrefixBank and erase:
        for entry in bank.entries.values(): entry.erase_requested = True
    return 0 if type(bank) is not LivePrefixBank else bank.retire()


class _EraseRetirement:
    """Failed DELETE-only custody; a retry can never read derived values."""
    def __init__(self, handle): self.handle = handle
    def close(self):
        if self.handle is not None:
            self.handle.discard_ephemeral(); self.handle.close(); self.handle = None


def erase_persistent_prefixes(brain, *, limit=32):
    """Retire live values and erase bounded authenticated old journals only.

    Durable revocation is owned by the explicit clear caller BEFORE this
    maintenance. Unknown/changed files remain evidence, never read authority.
    """
    if common.best_work_prefix_trial_active():
        raise RuntimeError("an isolated prefix qualification cannot erase durable data")
    retired = retire_persistent_prefixes(brain, erase=True)
    engine, policy = getattr(brain, "engine_path", None), getattr(brain, "resource_policy", None)
    if not isinstance(engine, Path) or policy is None: return retired
    root = engine / "state" / "pure-prefix-cache"
    if not root.is_dir() or root.is_symlink(): return retired
    from .authenticated_prefix_index import open_cleanup_index
    ops = SimpleNamespace(brain=brain, policy=policy)
    count = 0
    try:
        for child in root.iterdir():
            if re.fullmatch(r"p-[1-9][0-9]{0,15}-[0-9a-f]{64}", child.name) is None: continue
            if count >= limit: break
            count += 1
            handle = open_cleanup_index(ops, child.name)
            if handle is None: continue
            owner = _EraseRetirement(handle)
            try:
                owner.close(); retired += 1
            except InterruptedError:
                brain.__dict__.setdefault("_exact_prefix_retirements", []).append(owner)
                raise
            except Exception:
                brain.__dict__.setdefault("_exact_prefix_retirements", []).append(owner)
    except InterruptedError: raise
    except OSError: pass
    return retired


def _prefix_index_hint_root(brain):
    engine = getattr(brain, "engine_path", None)
    if not isinstance(engine, Path): return None
    root = engine / "state" / "pure-prefix-cache"
    # Directory metadata is only a negative-work hint, never permission to
    # open Store data. The signed reader proves its root/ancestors separately.
    try: return root if stat.S_ISDIR(root.lstat().st_mode) else None
    except InterruptedError: raise
    except OSError: return None


def may_have_pure_records(owner, cut=None):
    """Cheap untrusted performance hint; never cache/source authority."""
    if common.best_work_prefix_trial_active(): return False
    brain = getattr(owner, "brain", owner)
    bank = getattr(brain, "__dict__", {}).get(_SLOT)
    if (type(bank) is LivePrefixBank and not bank.revoked and bank.lease is not None
            and bank.policy is getattr(brain, "resource_policy", None)
            and any(cut is None or key[1] == cut for key in bank.entries)):
        return True
    root = _prefix_index_hint_root(brain)
    if root is None: return False
    try:
        # Only names hint at candidate cuts. get_pure_record independently
        # requires the private checkpoint + installation signer + blob proof.
        for index, path in enumerate(root.iterdir()):
            if index >= 256: return False
            match = re.fullmatch(r"p-([1-9][0-9]{0,15})-[0-9a-f]{64}", path.name)
            if match is not None and (cut is None or int(match[1]) == cut): return True
        return False
    except InterruptedError: raise
    except OSError: return False


def _has_exact_record_hint(ops, key):
    if common.best_work_prefix_trial_active(): return False
    # Borrow already has the complete key. Unlike the broad pre-hash hint,
    # it need not walk other prompts' index names or their arbitrary order.
    brain = ops.brain
    bank = getattr(brain, "__dict__", {}).get(_SLOT)
    if (type(bank) is LivePrefixBank and not bank.revoked and bank.lease is not None
            and bank.policy is getattr(brain, "resource_policy", None) and key in bank.entries):
        return True
    root = _prefix_index_hint_root(brain)
    if root is None: return False
    from .authenticated_prefix_index import _leaf_name
    try: return stat.S_ISDIR((root / _leaf_name(key)).lstat().st_mode)
    except InterruptedError: raise
    except OSError: return False


class _WarmPrefixRadix:
    """Advance compressed held branches on matching cumulative digests.

    Only the next edge of each signed live leaf is queued. Sharing that edge
    takes one dictionary match, and a conflicting digest drops its branch.
    The existing live index reservation covers this bounded scratch; no raw
    input or persistent tree root is needed. Edges nominate hints, not Store
    authority, and removing an entry also removes its future nominations.
    """
    def __init__(self, bank, group):
        self.pending = {}
        for key, entry in bank.entries.items():
            if key[0] == group and type(entry) is _DiskEntry and entry.lineage and _held_signed_record(bank, key):
                self._offer((*entry.lineage, key[1:]), 0)

    def _offer(self, path, index):
        cut, digest = path[index]
        self.pending.setdefault(cut, {}).setdefault(digest, []).append((path, index))

    def advance(self, cut, digest):
        matched = self.pending.pop(cut, {}).get(digest, ())
        for path, index in matched:
            if index + 1 < len(path): self._offer(path, index + 1)
        return bool(matched)


def _longest_restore_key(ops, bank, group, *, with_live_fallback=False):
    best, root, checked_disk = None, None, False
    leaf_name = None
    latest_live = prior_live = None
    radix = _WarmPrefixRadix(bank, group)
    deferred = [] if radix.pending else None

    def disk_hint(candidate):
        nonlocal root, checked_disk, leaf_name
        if not checked_disk:
            checked_disk = True
            root = _prefix_index_hint_root(ops.brain)
            if root is not None:
                from .authenticated_prefix_index import _leaf_name as leaf_name
        if root is None: return False
        # Probe only the actual exact name. An unrelated digest or symlink
        # cannot hide a shorter compatible cut. Neither a hint nor lineage
        # supplies the required independent signed Store proof.
        try: return stat.S_ISDIR((root / leaf_name(candidate)).lstat().st_mode)
        except InterruptedError: raise
        except OSError: return False

    def check_deferred():
        nonlocal best
        # A bounded window above the last reached cut also preserves longer
        # legacy leaves not known to a persisted branch. Probe its longest
        # actual prefix first; no shorter result can beat a successful hint.
        for candidate in reversed(deferred):
            if disk_hint(candidate):
                best = candidate
                break
        deferred.clear()

    for cut, digest in _prefixes(ops):
        candidate = group, cut, digest
        reached = deferred is not None and radix.advance(cut, digest)
        if bank.refused == candidate: continue
        if candidate in bank.entries:
            best = candidate
            if deferred is not None: deferred.clear()
            if with_live_fallback and _held_signed_record(bank, candidate):
                prior_live, latest_live = latest_live, candidate
            continue
        if deferred is None:
            if disk_hint(candidate): best = candidate
        elif reached and disk_hint(candidate):
            best = candidate
            deferred.clear()
        elif not reached:
            deferred.append(candidate)
            if len(deferred) == _LIMIT: check_deferred()
    if deferred: check_deferred()
    if with_live_fallback:
        return best, prior_live if best == latest_live else latest_live
    return best


class RecordRead:
    """A Store read borrow, never copied neural/history authority."""
    def __init__(self, ops, bank, disk, record, binding):
        self.ops, self.bank, self.disk, self.record = ops, bank, disk, record
        self.setup_ns, self.compute_ns = disk.setup_ns, record["computeNs"]
        self.binding = binding
    def __enter__(self):
        if self.bank.revoked: raise ValueError("derived cache read was retired")
        return self.record["body"]
    def close(self):
        if self.bank is None: return
        bank, self.bank, self.disk, self.record, self.ops = self.bank, None, None, None, None
        bank.busy -= 1
        if bank.revoked: bank.retire()
    def __exit__(self, kind, error, _trace):
        failure = error
        try:
            if kind is None:
                if self.bank.revoked or not self.ops.unchanged(): raise ValueError("derived read source retired during materialization")
                if self.disk.persisted:
                    from .authenticated_prefix_index import revalidate_index
                    key = self.record["group"], self.record["cut"], self.record["prefix"]
                    binding = self.binding
                    if binding is None or not revalidate_index(self.ops, self.disk.store, self.disk.pointer, key, binding):
                        raise ValueError("signed derived epoch/source changed during materialization")
        except BaseException as proof_error:
            failure = proof_error
            raise
        finally:
            try:
                self.close()
            except BaseException as cleanup:
                if not isinstance(failure, InterruptedError):
                    raise
                try:
                    if getattr(failure, "cleanup_error", None) is None:
                        failure.cleanup_error = cleanup
                except BaseException:
                    pass


@common.optional_prefix_work
def put_pure_record(ops, group, cut, prefix, body, *, compute_ns, setup_ns, validate_source, _lineage=()):
    """Shared live-index writer for independently validated pure leaf codecs."""
    if common.best_work_prefix_trial_active(): return False
    from .offload import NeuralStateResourcePause
    from .ultra_state_store import UltraStateStore
    bank, disk, borrowed, published, operation_stop, started = None, None, False, False, None, common._clock_ns()
    try:
        if (type(group) is not str or re.fullmatch("[0-9a-f]{64}", group) is None
                or type(prefix) is not str or re.fullmatch("[0-9a-f]{64}", prefix) is None
                or type(cut) is not int or not 0 < cut <= ops.window.shape[1]
                or type(compute_ns) is not int or compute_ns <= 0 or type(setup_ns) is not int or setup_ns < 0
                or not callable(validate_source)):
            raise ValueError("derived pure record needs a closed exact input/cut identity")
        bank = _bank(ops, create=True)
        key = group, cut, prefix
        if bank is None or bank.refused == key: return False
        if key in bank.entries: return True
        binding = persistent_cache_binding(ops)
        directory, signed = None, None
        if binding is not None:
            from . import authenticated_prefix_index as signed
            directory = signed.choose_directory(ops, key, binding)
        bank.busy += 1; borrowed = True
        if directory is None:
            directory = ops.brain._live_paging_cache_directory / ("pure-prefix-" + uuid.uuid4().hex)
            scope = "derived-prefix:" + ops.brain.brain_id + ":" + ops.brain._live_paging_cache_directory.name
        else: scope = signed.persistent_owner_scope(ops)
        disk = _DiskEntry(None)  # Return custody exists BEFORE a Store/lease can issue.
        disk.store = UltraStateStore.create_ephemeral(directory,
            scope,
            metadata_budget_bytes=32768, chunk_bytes=8192,
            reserve=ops.policy.reserve_ram, reserve_spill=ops.policy.reserve_spill)
        store = disk.store
        def validate():
            if bank.revoked or not ops.unchanged(): raise ValueError("derived pure record lost its original source")
            validate_source()
        validate()
        record = dict(format="omni-derived-pure-record-v1", group=group, cut=cut, prefix=prefix,
            computeNs=compute_ns, body=body)
        disk.pointer = store.save(record, 1, validate_source=validate)
        disk.setup_ns = setup_ns + common._clock_ns() - started
        if bank.revoked or not common._worth_reusing(compute_ns, disk.setup_ns):
            bank.refused = key; return False
        if signed is not None and store.owner_scope == signed.persistent_owner_scope(ops):
            if _lineage:
                disk.persisted = signed.publish_index(ops, store, disk.pointer, key, disk.setup_ns, binding, lineage=_lineage)
                if disk.persisted: disk.lineage = signed.issued_index_lineage(ops, store, disk.pointer, key)
            else:
                disk.persisted = signed.publish_index(ops, store, disk.pointer, key, disk.setup_ns, binding)
            validate()
            disk.setup_ns = setup_ns + common._clock_ns() - started
            if not common._worth_reusing(compute_ns, disk.setup_ns):
                disk.erase_requested = True
                bank.refused = key; return False
        # The charged private Store is ready before an old checkpoint can go.
        # Allocate/publish its index slot FIRST: insertion OOM must not erase
        # the incumbent. Only this serialized busy section may contain 33.
        bank.entries[key] = disk
        published = True
        while len(bank.entries) > _LIMIT: bank.retire_entry(next(iter(bank.entries)), erase=True)
        disk = None
        return True
    except InterruptedError as stop:
        operation_stop = stop
        raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError): return False
    finally:
        try:
            if disk is not None and bank.entries.get(key) is disk:
                if not published or len(bank.entries) > _LIMIT:
                    # Includes a lost insertion ACK or Stop before old retire.
                    # Roll back only our new slot; existing LRU order survives.
                    bank.entries.pop(key)
                else:
                    disk = None  # Old retire began; the bounded bank owns it.
            if disk is not None:
                disk.erase_requested = True
                try: disk.close()
                except InterruptedError as cleanup:
                    ops.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(disk)
                    if operation_stop is None: raise
                    operation_stop.cleanup_error = cleanup
                    operation_stop.cleanup_retirement_owner = ops.brain
                except Exception as cleanup:
                    ops.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(disk)
                    if operation_stop is not None:
                        operation_stop.cleanup_error = cleanup
                        operation_stop.cleanup_retirement_owner = ops.brain
        finally:
            if borrowed:
                bank.busy -= 1
                if bank.revoked:
                    try: bank.retire()
                    except InterruptedError as cleanup:
                        if operation_stop is None: raise
                        operation_stop.cleanup_error = cleanup
                        operation_stop.cleanup_retirement_owner = ops.brain


@common.optional_prefix_work
def get_pure_record(ops, group, cut, prefix, *, _report_pressure=False, _live_only=None):
    """Borrow one authenticated held pointer; the caller checks its pure schema."""
    if common.best_work_prefix_trial_active(): return None
    from .offload import NeuralStateResourcePause
    bank, staged, operation_stop, borrowed, published = None, None, None, False, False
    reading_signed = False
    key = group, cut, prefix
    try:
        if _live_only is None:
            exists = _has_exact_record_hint(ops, key)
        else:
            live_bank, live_entry = _live_only
            exists = ops.brain.__dict__.get(_SLOT) is live_bank and live_bank.entries.get(key) is live_entry
            if not exists: return None
        bank = _bank(ops, create=exists)
        if bank is None or bank.refused == key: return None
        if not exists and key not in bank.entries: return None
        binding = persistent_cache_binding(ops)
        if _live_only is not None and (bank is not live_bank or bank.entries.get(key) is not live_entry
                or not _held_signed_record(bank, key)):
            return None
        if key not in bank.entries:
            if binding is None: return None
            from .authenticated_prefix_index import open_index
            # Hold this bank and pre-create custody before issuing a Store.
            staged = _DiskEntry(None)
            staged.persisted = True
            bank.busy += 1; borrowed = True
            opened = open_index(ops, key, binding)
            if opened is None: return None
            staged.store, staged.pointer, staged.setup_ns = opened
            disk = staged
        else:
            disk = bank.entries[key]
        if disk.persisted and binding is None: return None
        if disk.persisted:
            from .authenticated_prefix_index import issued_index_lineage, revalidate_index
            if not revalidate_index(ops, disk.store, disk.pointer, key, binding): return None
        if not borrowed:
            bank.busy += 1; borrowed = True
        reading_signed = disk.persisted is True
        loader = disk.store.load
        optional_verification = False
        if _report_pressure and reading_signed:
            from . import jsonl_span_runtime
            from .ultra_state_store import UltraStateStore, _ORIGINAL_STORE_LOAD
            original, address = _ORIGINAL_STORE_LOAD
            optional_verification = (type(disk.store) is UltraStateStore and type(loader) is types.MethodType
                and loader.__self__ is disk.store and loader.__func__ is original
                and jsonl_span_runtime.matches(original, address))
        record = (loader(disk.pointer, lazy=True, _optional_prefix_ram_policy=ops.policy)
                  if optional_verification else loader(disk.pointer, lazy=True))
        reading_signed = False
        if (type(record) is not dict or set(record) != {"format", "group", "cut", "prefix", "computeNs", "body"}
                or record["format"] != "omni-derived-pure-record-v1" or record["group"] != group
                or record["cut"] != cut or record["prefix"] != prefix
                or type(record["computeNs"]) is not int or record["computeNs"] <= 0
                or bank.revoked or not ops.unchanged()):
            raise ValueError("derived pure record differs from its held input/source pointer")
        if disk.persisted and not revalidate_index(ops, disk.store, disk.pointer, key, binding):
            raise ValueError("derived signed record source/epoch changed during its actual read")
        if staged is not None:
            disk.lineage = issued_index_lineage(ops, disk.store, disk.pointer, key)
        result = RecordRead(ops, bank, disk, record, binding)
        if staged is not None:
            # The authenticated record and borrower are ready; an invalid
            # reopen or index insertion refusal must not displace an old cut.
            bank.entries[key] = disk
            published = True
            evicting = len(bank.entries) > _LIMIT
            while len(bank.entries) > _LIMIT: bank.retire_entry(next(iter(bank.entries)))
            staged = None
            # Closing an old Store can run its lease callbacks. Do not hand
            # out a borrower if that boundary changed the source or epoch.
            if evicting and (bank.revoked or not revalidate_index(ops, disk.store, disk.pointer, key, binding)):
                raise ValueError("derived signed record source/epoch changed during replacement")
        else:
            bank.entries.move_to_end(key)
        borrowed = False
        return result
    except InterruptedError as stop:
        operation_stop = stop
        raise
    except NeuralStateResourcePause:
        # A temporary quota denial says nothing about a live signed Store's
        # authority. Leave its verified custody available for a later retry.
        if bank is not None and staged is None and not _held_signed_record(bank, key):
            bank.retire_entry(key)
        return _PRESSURE_MISS if _report_pressure and reading_signed else None
    except (MemoryError, ValueError, OSError):
        if bank is not None and staged is None: bank.retire_entry(key)
        return None
    finally:
        try:
            if staged is not None and bank.entries.get(key) is staged:
                if not published or len(bank.entries) > _LIMIT:
                    bank.entries.pop(key)
                else:
                    staged = None  # The bounded bank owns the valid reopen.
            if staged is not None:
                try: staged.close()
                except InterruptedError as cleanup:
                    ops.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(staged)
                    if operation_stop is None: raise
                    operation_stop.cleanup_error = cleanup
                    operation_stop.cleanup_retirement_owner = ops.brain
                except Exception as cleanup:
                    ops.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(staged)
                    if operation_stop is not None:
                        operation_stop.cleanup_error = cleanup
                        operation_stop.cleanup_retirement_owner = ops.brain
        finally:
            if borrowed:
                bank.busy -= 1
                if bank.revoked:
                    try: bank.retire()
                    except InterruptedError as cleanup:
                        if operation_stop is None: raise
                        operation_stop.cleanup_error = cleanup
                        operation_stop.cleanup_retirement_owner = ops.brain


@common.optional_prefix_work
def remember_persistent_prefix(ops, entry):
    """Store only a naturally computed, admitted, winning pure checkpoint."""
    if common.best_work_prefix_trial_active(): return
    from .offload import NeuralStateResourcePause
    started = common._clock_ns()
    try:
        bank = _bank(ops, create=True)
        if bank is None: return
        group = _group(ops)
        from .authenticated_prefix_index import MAX_LINEAGE_EDGES
        # Within the admitted bank, inherit only authenticated branch links.
        # Match each one against this request's actual cumulative prefix digest
        # below; the optional edges never issue any ancestor's Store authority.
        hints = set()
        for old_key, disk in bank.entries.items():
            if old_key[0] == group and _held_signed_record(bank, old_key):
                hints.add(old_key[1:])
                hints.update(disk.lineage)
        lineage = deque(maxlen=MAX_LINEAGE_EDGES)
        target = int(entry.fork.cache.length)
        digest = None
        for cut, value in _prefixes(ops):
            if cut == target: digest = value
            elif cut < target and (cut, value) in hints: lineage.append((cut, value))
        if digest is None: return
        key = group, target, digest
        if bank.refused == key or key in bank.entries: return
        def validate():
            features = getattr(entry, "bank", None)
            proof = ops.proof(entry.fork.cache)
            if features is not None: proof = proof, features.proof()
            if (not ops.unchanged() or entry.proof != proof
                    or entry.raw_guards != ops.raw_guards(entry.fork.cache, entry.tokens, entry.cue_copy)):
                raise ValueError("derived pure prefix source changed during durable capture")
        validate()
        put_pure_record(ops, group, key[1], digest, _payload(entry, ops, group, digest), compute_ns=entry.compute_ns,
            setup_ns=entry.setup_ns + common._clock_ns() - started, validate_source=validate, _lineage=tuple(lineage))
    except InterruptedError: raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
        pass


def _close_failed_restore(brain, owners, read, original):
    first = None
    try:
        for owner in owners:
            if owner is None: continue
            try: owner.close()
            except BaseException as error:
                if first is None or (isinstance(error, InterruptedError) and not isinstance(first, InterruptedError)):
                    first = error
                pending = brain.__dict__.setdefault("_exact_prefix_retirements", [])
                if not any(value is owner for value in pending): pending.append(owner)
    finally:
        # The borrow has its own busy count. An unrelated page or lease
        # failure must never keep the Store pinned in the live index.
        if read is not None:
            try: read.close()
            except BaseException as error:
                if first is None or (isinstance(error, InterruptedError) and not isinstance(first, InterruptedError)):
                    first = error
    if first is not None:
        if original is None: raise first
        original.cleanup_error = first
        original.cleanup_retirement_owner = brain


def _can_retry_live_cut(ops, scope, bank, key, entry):
    return (key is not None and entry is not None and type(scope) is common.ExactPrefixRequest and not scope.closed
        and common._REQUEST.get() is scope and scope.brain is ops.brain and scope.policy is ops.policy
        and ops.brain.resource_policy is ops.policy and ops.brain.__dict__.get(_SLOT) is bank
        and bank.lease is not None and not bank.busy and not bank.revoked
        and bank.entries.get(key) is entry and _held_signed_record(bank, key)
        and not ops.brain.__dict__.get("_exact_prefix_retirements")
        and not common._optional_reclaim_requested(scope, common._CODE_METADATA_OWNER.get()))


@common.optional_prefix_work
def restore_persistent_prefix(ops, *, features=False):
    """Restore the longest cut, or one live shorter cut after typed pressure."""
    if common.best_work_prefix_trial_active(): return None
    from .offload import NeuralStateResourcePause
    from .model import _DecoderInferenceCache
    started, scope = common._clock_ns(), common._REQUEST.get()
    try:
        bank = _bank(ops, create=may_have_pure_records(ops.brain))
        if bank is None: return None
        group = _group(ops)
        key, shorter = _longest_restore_key(ops, bank, group, with_live_fallback=True)
        if key is None: return None
    except InterruptedError:
        raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
        return None
    entry = bank.entries.get(shorter) if shorter is not None else None
    can_retry = _can_retry_live_cut(ops, scope, bank, shorter, entry)
    result = _restore_persistent_cut(ops, bank, key, started, features=features, shorter_exact=can_retry)
    if result is not _PRESSURE_MISS:
        return result
    if not _can_retry_live_cut(ops, scope, bank, shorter, entry):
        return None
    # The first helper has settled its private data and released its Store
    # borrow. Never retry past Stop, deferred reclaim or another live owner.
    ops.pager.check_cancelled()
    if not ops.unchanged() or not _can_retry_live_cut(ops, scope, bank, shorter, entry):
        return None
    return _restore_persistent_cut(ops, bank, shorter, started, features=features, live_only=(bank, entry))


def _restore_persistent_cut(ops, bank, key, started, *, features, shorter_exact=False, live_only=None):
    from .offload import NeuralStateResourcePause
    decoder, cache, read, materialized, saved_features = None, None, None, None, None
    operation_error = None
    materializing = False
    pressure_promises = None
    group = key[0]
    try:
        if shorter_exact:
            read = get_pure_record(ops, *key, _report_pressure=True)
            if read is _PRESSURE_MISS:
                read = None
                return _PRESSURE_MISS
        elif live_only is not None:
            read = get_pure_record(ops, *key, _live_only=live_only)
        else:
            read = get_pure_record(ops, *key)
        if read is None: return None
        record = read.__enter__()
        fields = {"format", "group", "cut", "computeNs", "features", "prefixSha256", "cueSha256", "workspace", "attention", "hiddenSum", "memory", "last"}
        if (type(record) is not dict or set(record) != fields or record["format"] != _FORMAT
                or record["group"] != group or type(record["cut"]) is not int or record["cut"] != key[1]
                or not 0 < record["cut"] <= ops.window.shape[1]
                or record["cut"] != ops.window.shape[1] and record["cut"] % ops.source[1] != 0
                or type(record["computeNs"]) is not int or record["computeNs"] <= 0
                or (features and (type(record["features"]) is not tuple or not record["features"]))
                or (not features and record["features"] is not None)
                or type(record["workspace"]) is not tuple or any(type(row) is not tuple or len(row) != 3 for row in record["workspace"])
                or type(record["attention"]) is not tuple or any(type(row) is not tuple or len(row) != 2 for row in record["attention"])):
            raise ValueError("derived pure prefix record has another closed source/cache schema")
        decoder = _Decode(ops, smaller_exact_cut=shorter_exact and read.disk.persisted is True)
        if record["prefixSha256"] != key[2] or record["cueSha256"] != _cue_sha(ops):
            raise ValueError("durable pure prefix authenticated token/cue identity differs")
        materializing = True
        cache = decoder.cache(record, ops.source[0])
        if features:
            from .prefix_feature_bank import FeatureBank, _digest
            from .working_attention_paging import SavedActivityTensor
            saved_features = FeatureBank(ops.pager, ops.policy, record["cut"], ops.source[1])
            for row in record["features"]:
                if (type(row) is not tuple or len(row) != 3 or type(row[0]) is not int or type(row[1]) is not int
                        or row[0] != (0 if not saved_features.rows else saved_features.rows[-1][0] + saved_features.rows[-1][1])
                        or row[1] != min(ops.source[1], record["cut"] - row[0])
                        or type(row[2]) is not tuple or len(row[2]) != 3):
                    raise ValueError("durable pure feature cuts changed the original arithmetic path")
                page_start = len(decoder.pages)
                values = tuple(decoder.value(item) for item in row[2])
                if (type(values[0]) is not SavedActivityTensor or any(value is not None and
                        (type(value) is not SavedActivityTensor or tuple(value.shape) != tuple(values[0].shape)
                            or value.dtype != values[0].dtype) for value in values)
                        or tuple(values[0].shape) != (ops.window.shape[0], row[1], ops.decoder.config.d_model)
                        or (ops.mode == "standard" and values[1] is None) or (ops.mode == "ultra" and values[2] is None)):
                    raise ValueError("durable pure features changed native hidden/context/feedback geometry")
                saved_features.rows.append((row[0], row[1], tuple((value, None if value is None else
                    _digest(value.restore())) for value in values)))
                # The complete feature row now owns these exact saved pages;
                # only one owner should retry a failed page retirement.
                del decoder.pages[page_start:]
            if not saved_features.complete() or cache.neural_state is not None:
                raise ValueError("durable feature prefix has incomplete cuts or a copied neural trial")
            materialized = saved_features.materialize()
            materializing = False
            saved_features.close(); saved_features = None
        materializing = False
        if bank.revoked or not ops.unchanged(): raise ValueError("durable pure prefix owner changed during restoration")
        restore_setup_ns = read.setup_ns
        # Temporary decoded tensors can release their RAM leases here. Keep
        # the actual Store borrow through those callbacks so its existing
        # final source/epoch proof follows the last scratch retirement.
        decoder.finish(); decoder = None
        read.__exit__(None, None, None); read = None
        bank.entries.move_to_end(key)
        elapsed = common._clock_ns() - started
        if elapsed < 0 or not common._worth_reusing(record["computeNs"], restore_setup_ns + elapsed): bank.refused = key
        result, cache = cache, None
        if features:
            rows, materialized = materialized, None
            return result, rows, record["computeNs"]
        return result, record["computeNs"]
    except InterruptedError as stop:
        operation_error = stop
        raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError) as refusal:
        if isinstance(refusal, NeuralStateResourcePause) and _held_signed_record(bank, key):
            if (not (shorter_exact and materializing) or read is None
                    or getattr(read.disk.store, "_blob_ram_head", None) is not None):
                return None
            try:
                pressure_promises = tuple(owner.promise for owner in decoder.owners)
            except MemoryError:
                # An optional retry must itself fit before it starts.
                return None
        else:
            try: bank.retire_entry(key)
            except BaseException as error:
                operation_error = error
                raise
            return None
    except BaseException as error:
        operation_error = error
        raise
    finally:
        if not (cache is decoder is materialized is saved_features is read is None):
            # Until finish() succeeds, the decoder still owns every cache
            # page. Do not attempt the same cleanup through the cache wrapper.
            _close_failed_restore(ops.brain, (decoder if decoder is not None else cache,
                materialized, saved_features), read, operation_error)
    # A native destination view may still own a promise even when its
    # close correctly returned without throwing. Don't retry across that
    # lifetime, and never credit a surviving view to force a smaller fit.
    return (_PRESSURE_MISS if pressure_promises is not None
        and all(promise.lease is None for promise in pressure_promises) else None)
