"""Closed pure connected-leaf carrier, never temporal/cortical state.

The shared persistent-prefix Store owns authentication, bounded IO and
retirement. This codec adds route/depth/input/before-KV proofs and restores
only workspace or one decoder-block transition. All live conditioning,
exchange, neural trials and commit operations stay in connected_regions.
"""
from __future__ import annotations

import hashlib

from . import exact_prefix_reuse as common
from . import prefix_feature_bank as features
from . import persistent_prefix_reuse as disk


FORMAT = "omni-connected-pure-leaf-v2"


def canonical_cache_proof(proof):
    """Remove ephemeral page IDs, never bytes, cuts, dtype or layout proof."""
    result = []
    for item in proof:
        if item is None:
            result.append(None)
        elif type(item) is tuple and len(item) == 4:
            result.append(item)  # Exact Tensor shape/stride/dtype/byte digest.
        elif (type(item) is tuple and len(item) == 6
                and item[0] in {"PagedTensorSequence", "SavedActivityTensor"}):
            pages = []
            for page in item[5]:
                if type(page) is not tuple or len(page) != 5:
                    raise ValueError("connected leaf has an unknown page content proof")
                pages.append(page[1:])  # Existing pager verified actual bytes.
            result.append((*item[:5], tuple(pages)))
        else:
            raise ValueError("connected leaf has an opaque cache proof")
    result = tuple(result)
    if common._size(result) > common._METADATA_LIMIT:
        raise ValueError("optional connected leaf proof exceeds bounded metadata")
    return result


def coordinates(ops):
    route, kind, depth, position = ops.stage_source[3:7]
    if (type(route) is not tuple or any(type(part) is not int or part < 0 for part in route)
            or kind not in {"workspace", "block"} or type(depth) is not int
            or (depth != -1 if kind == "workspace" else not 0 <= depth < len(ops.leaf.blocks))
            or type(position) is not int or position < 0 or ops.value.ndim not in (2, 3)
            or ops.value.shape[1] != 1 or position >= ops.window.shape[1]):
        raise ValueError("connected leaf has another exact one-token route/cut")
    return route, kind, depth, position, position + 1


@common.optional_prefix_work
def root_prefix_sha(ops):
    """Incremental time-major ROOT token bytes, one bounded cursor/request."""
    import torch
    from .standard_regional_tensor_read import _binding
    cut = coordinates(ops)[4]
    root = ops.window
    if type(root) is not torch.Tensor or root.device.type != "cpu" or root.ndim != 2:
        raise ValueError("connected persistent prefix needs original CPU token bytes")
    identity = id(ops.request)
    cursor = ops.wave.disk_prefixes.get(identity)
    guard = _binding(root)
    if cursor is None:
        cursor = [guard, 0, hashlib.sha256(), None]
        ops.wave.disk_prefixes[identity] = cursor
    if cursor[0] != guard or cut < cursor[1]:
        raise ValueError("connected token-prefix cursor changed or moved backwards")
    per_token = int(root.shape[0]) * root.element_size()
    if per_token * 2 + 32768 > common._METADATA_LIMIT:
        raise ValueError("connected token proof exceeds optional transfer scratch")
    block = max(1, min(256, (common._METADATA_LIMIT - 32768) // max(1, per_token * 2)))
    with ops.policy.reserve_ram(block * per_token * 2 + 32768, "connected original root token-prefix proof"):
        for start in range(cursor[1], cut, block):
            stop = min(cut, start + block)
            value = root[:, start:stop].detach().movedim(1, 0).contiguous().reshape(-1)
            if value.numel() and value.stride(0) != 1:
                value = value.clone(memory_format=torch.contiguous_format)
            raw = value.view(torch.uint8)
            cursor[2].update(raw.numpy().tobytes())
        if _binding(root) != guard or not ops.unchanged():
            raise ValueError("connected root token bytes changed during proof")
        cursor[1], cursor[3] = cut, cursor[2].hexdigest()
    return cursor[3]


@common.optional_prefix_work
def input_proof(ops):
    """Digest-only disk identity; never persist original token/hidden bytes."""
    size = ops.value.numel() * ops.value.element_size()
    if size * 2 + 32768 > common._METADATA_LIMIT:
        raise ValueError("connected pure input exceeds optional byte-fingerprint scratch")
    with ops.policy.reserve_ram(size * 2 + 32768, "connected pure input byte fingerprint"):
        return (tuple(ops.value.shape), tuple(ops.value.stride()), str(ops.value.dtype), features._digest(ops.value))


@common.optional_prefix_work
def record_key(ops, before):
    """A lookup key is data only; Store authority and live proofs still gate."""
    if not disk._enabled(ops):
        return None
    at = coordinates(ops)
    stable = disk.persistent_cache_binding(ops)
    basis = ("verified-checkpoint", tuple(sorted(stable.items()))) if stable is not None else ("live-source", ops.stage_source)
    incoming = input_proof(ops)
    portable = canonical_cache_proof(before)
    return disk._sha((FORMAT, basis, at[:4], incoming, portable)), at[4], root_prefix_sha(ops), portable


def _encode(value, ops):
    import torch
    if value is None: return None
    encoded = disk._encode_value(value, ops.pager, 8192)
    return dict(value=encoded, stride=tuple(value.stride()) if type(value) is torch.Tensor else None)


def _decode(record, decoder):
    import torch
    if record is None: return None
    if type(record) is not dict or set(record) != {"value", "stride"}:
        raise ValueError("connected pure value has another closed schema")
    value = decoder.value(record["value"])
    stride = record["stride"]
    if type(value) is torch.Tensor:
        if (type(stride) is not tuple or len(stride) != value.ndim
                or any(type(part) is not int or part < 0 for part in stride)
                or value.numel() and sum((length - 1) * part for length, part in zip(value.shape, stride)) >= value.numel()):
            raise ValueError("connected restored Tensor has an unsupported original stride")
        view = value.as_strided(tuple(value.shape), stride)
        if not view.is_contiguous():
            raise ValueError("connected pure carrier cannot introduce a strided neural operation")
        return view
    if stride is not None:
        raise ValueError("connected paged value cannot acquire Tensor layout metadata")
    return value


@common.optional_prefix_work
def encode_stage(ops, entry, key):
    cache = entry.after.cache
    if cache.hidden_sum is not None or cache.memory_hidden is not None or cache.neural_state is not None:
        raise ValueError("connected durable leaf cannot carry neural/conditioning state")
    return dict(format=FORMAT, coordinates=coordinates(ops), group=key[0], prefix=key[2],
        before=key[3], after=canonical_cache_proof(entry.after_proof),
        input=input_proof(ops), outputs=tuple(_encode(value, ops) for value in entry.output),
        workspace=tuple(tuple(_encode(value, ops) for value in (row.queries, row.mass, row.weighted_values)) for row in cache.workspace),
        attention=tuple(tuple(_encode(value, ops) for value in (row.key, row.value)) for row in cache.attention))


class DecodedStage:
    def __init__(self, ops):
        self.ops, self.decoder, self.cache, self.outputs = ops, disk._Decode(ops), None, None
        self._delivery = self._prepared = None
    def close(self):
        self.outputs = self._prepared = self._delivery = None
        first = None
        for field in ("cache", "decoder"):
            owner = getattr(self, field)
            if owner is None:
                continue
            try:
                owner.close()
            except BaseException as error:
                if first is None or isinstance(error, InterruptedError) and not isinstance(first, InterruptedError):
                    first = error
            else:
                setattr(self, field, None)
        if first is not None:
            raise first
    def prepare_delivery(self):
        if self.decoder is None or self.cache is None or self._prepared is not None:
            raise RuntimeError("connected disk stage has no private decoded output to prepare")
        # The complete cache already owns its pages. Scratch may raise Stop
        # or lose an acknowledgement, while the signed Store is still held.
        common._settle_prefix_output_owners(self.ops.brain, self.decoder.owners)
        self.decoder = None
        self._prepared = self.outputs, self.ops.state(self.cache)
    def delivery_current(self):
        scope = common._REQUEST.get()
        return (self._prepared is not None and self._delivery is not None
            and not common._RECLAIMING.get() and self._delivery.current()
            and not common._optional_reclaim_requested(scope, common._CODE_METADATA_OWNER.get()))
    def take(self):
        if self._prepared is None or self.decoder is not None:
            raise RuntimeError("connected disk stage cannot transfer an unprepared output")
        result = self._prepared
        self._prepared = self._delivery = self.cache = self.outputs = None
        return result


class _StageReadWitness:
    """Continuity of the original read, never authority for a new Store load."""
    def __init__(self, read, key):
        if (type(read) is not disk.RecordRead or read.bank is None or read.disk is None
                or (read.record["group"], read.record["cut"], read.record["prefix"]) != key):
            raise ValueError("connected disk delivery needs its exact live Store borrow")
        self.ops, self.bank, self.entry, self.key = read.ops, read.bank, read.disk, key
        self.store, self.pointer, self.persisted = read.disk.store, read.disk.pointer, read.disk.persisted
        self.anchor = self.signer = None
        if self.persisted:
            from .checkpoint_cache_anchor import current_checkpoint_anchor
            from .persistent_cache_auth import _cache_signer_continuity
            self.anchor = current_checkpoint_anchor(self.ops.brain, _delivery_only=True)
            self.signer = _cache_signer_continuity(self.ops.brain)
            if self.anchor is None or self.signer is None:
                raise ValueError("signed connected disk stage has no stable signer or checkpoint")

    def current(self):
        if self.persisted:
            from .checkpoint_cache_anchor import current_checkpoint_anchor
            from .persistent_cache_auth import _cache_signer_continuity
            if (current_checkpoint_anchor(self.ops.brain, _delivery_only=True) is not self.anchor
                    or _cache_signer_continuity(self.ops.brain) != self.signer):
                return False
        return (self.ops.brain.resource_policy is self.ops.policy and not self.bank.revoked
            and self.ops.brain.__dict__.get(disk._SLOT) is self.bank
            and self.bank.entries.get(self.key) is self.entry and self.entry.persisted is self.persisted
            and self.entry.store is self.store and self.entry.pointer is self.pointer and not self.store._closed)


@common.optional_prefix_work
def decode_stage(ops, record, key):
    import torch
    from .model import _DecoderInferenceCache, _WorkspaceInferenceChunk, _AttentionInferenceCache
    from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
    fields = {"format", "coordinates", "group", "prefix", "before", "after", "input", "outputs", "workspace", "attention"}
    at = coordinates(ops)
    if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT
            or record["coordinates"] != at or record["group"] != key[0] or record["prefix"] != key[2]
            or record["before"] != key[3] or type(record["outputs"]) is not tuple
            or type(record["input"]) is not tuple or len(record["input"]) != 4
            or len(record["outputs"]) != (2 if ops.kind == "workspace" else 1)
            or type(record["workspace"]) is not tuple or type(record["attention"]) is not tuple
            or any(type(row) is not tuple or len(row) != 3 for row in record["workspace"])
            or any(type(row) is not tuple or len(row) != 2 for row in record["attention"])
            or (bool(record["attention"]) if ops.kind == "workspace" else bool(record["workspace"]) or len(record["attention"]) != 1)):
        raise ValueError("connected durable record is not the exact pure route/cache schema")
    if record["input"] != input_proof(ops):
        raise ValueError("connected durable record has different actual intermediate input bytes")
    result = DecodedStage(ops)
    try:
        result.outputs = tuple(_decode(value, result.decoder) for value in record["outputs"])
        expected = (ops.value.shape[0], 1, ops.leaf.config.d_model)
        if any(value is not None and (type(value) is not torch.Tensor or tuple(value.shape) != expected
                or value.device.type != "cpu" or not value.is_contiguous()) for value in result.outputs):
            raise ValueError("connected pure output changed its actual hidden geometry")
        if result.outputs[0] is None or (ops.kind == "block" and result.outputs[0].dtype != ops.value.dtype):
            raise ValueError("connected pure output changed its numerical dtype")
        if (not result.outputs[0].is_floating_point() or (ops.kind == "workspace" and
                ((result.outputs[1] is None) == hasattr(ops.leaf, "_ultra_cortical_region")
                or result.outputs[1] is not None and result.outputs[1].dtype != result.outputs[0].dtype))):
            raise ValueError("connected pure output changed its original feedback/dtype role")
        result.cache = _DecoderInferenceCache(0, (),
            [_WorkspaceInferenceChunk(*(_decode(value, result.decoder) for value in row)) for row in record["workspace"]],
            [_AttentionInferenceCache(*(_decode(value, result.decoder) for value in row)) for row in record["attention"]],
            None, None, None)
        result.decoder.pages.clear()  # Only the completed cache retires these wrappers.
        if ops.kind == "workspace":
            workspace = ops.leaf.global_workspace
            expected_chunks = (int(workspace.slots) + int(workspace.query_chunk_slots) - 1) // int(workspace.query_chunk_slots)
            if (len(result.cache.workspace) != expected_chunks or any(type(value) not in (torch.Tensor, SavedActivityTensor)
                    for row in result.cache.workspace for value in (row.queries, row.mass, row.weighted_values))):
                raise ValueError("connected pure workspace changed its owned chunk roles")
        else:
            layer = result.cache.attention[0]
            if (any(type(value) not in (torch.Tensor, PagedTensorSequence) for value in (layer.key, layer.value))
                    or tuple(layer.key.shape) != tuple(layer.value.shape) or len(layer.key.shape) != 4
                    or layer.key.shape[0] != ops.value.shape[0] or layer.key.shape[-2] != at[4]
                    or layer.key.shape[1] * layer.key.shape[-1] != ops.leaf.config.d_model
                    or layer.key.dtype != ops.value.dtype or layer.value.dtype != ops.value.dtype):
                raise ValueError("connected pure attention changed its exact KV frontier")
        if (record["input"] != input_proof(ops)
                or canonical_cache_proof(ops.proof(result.cache)) != record["after"] or not ops.unchanged()):
            raise ValueError("connected pure restored KV/output source proof differs")
        return result
    except BaseException:
        try: result.close()
        except Exception: ops.brain.__dict__.setdefault("_exact_prefix_retirements", []).append(result)
        raise


def _write_family(ops):
    return hash(ops.stage_source[0]), ops.stage_source[3], ops.kind, ops.stage_source[5], ops.stage_source[8], ops.stage_source[11]


@common.optional_prefix_work
def remember_stage(ops, entry, before):
    """Persist only a naturally proven RAM hit; one failed probe/family/wave."""
    from .offload import NeuralStateResourcePause
    from .reply_execution_planner import inference_thread_stopped
    if inference_thread_stopped(): raise InterruptedError("connected pure cache write stopped")
    family, wave = _write_family(ops), ops.wave
    if wave.disk_writes_disabled or family in wave.disk_write_refused:
        return False
    started = common._clock_ns()
    success = False
    try:
        key = record_key(ops, before)
        if key is None: return False
        if key[:3] in wave.disk_saved: return True
        body = encode_stage(ops, entry, key)
        def validate():
            if (not ops.unchanged() or entry.source != ops.stage_source
                    or not ops.equal_values(entry.original, ops.value)
                    or entry.output_guards != tuple(None if value is None else features._digest(value) for value in entry.output)
                    or entry.after_proof != ops.proof(entry.after.cache)):
                raise ValueError("connected durable pure source changed during capture")
        validate()
        setup = entry.setup_ns + common._clock_ns() - started
        success = disk.put_pure_record(ops, *key[:3], body, compute_ns=entry.compute_ns,
            setup_ns=setup, validate_source=validate)
        if success and len(wave.disk_saved) < 64:
            wave.disk_saved.add(key[:3])
        return success
    except InterruptedError:
        raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
        return False
    finally:
        if not success:
            if len(wave.disk_write_refused) >= 64: wave.disk_writes_disabled = True
            else: wave.disk_write_refused.add(family)


@common.optional_prefix_work
def restore_stage(ops, state, before, *, started):
    """Materialize before any caller state is retired; no neural replay here."""
    from .offload import NeuralStateResourcePause
    from .reply_execution_planner import inference_thread_stopped
    if inference_thread_stopped(): raise InterruptedError("connected pure cache read stopped")
    result = operation_stop = None
    try:
        if not disk.may_have_pure_records(ops, cut=coordinates(ops)[4]):
            return None
        key = record_key(ops, before)
        if key is None: return None
        read = disk.get_pure_record(ops, *key[:3])
        if read is None: return None
        with read as record:
            result = decode_stage(ops, record, key)
            current_before = canonical_cache_proof(ops.proof(ops.container(state)))
            elapsed = common._clock_ns() - started
            if (current_before != key[3] or not ops.unchanged()
                    or not common._worth_reusing(read.compute_ns, read.setup_ns + elapsed)):
                result.close(); result = None
                return None
            result.compute_ns, result.setup_ns = read.compute_ns, read.setup_ns
            result.prepare_delivery()
            # The actual borrow exit still verifies the full proof. Capture
            # signer identity before that check so its quota ACK is covered.
            result._delivery = _StageReadWitness(read, key[:3])
        # Include Store-borrow exit/retirement, not just materialization, in
        # the optional win decision before touching caller-owned KV state.
        if (not ops.unchanged() or not common._worth_reusing(read.compute_ns,
                read.setup_ns + common._clock_ns() - started)):
            result.close(); result = None
            return None
        scope = common._REQUEST.get()
        if scope is not None and not common._prepare_prefix_delivery(scope, ops, durable=True):
            return None
        ops.pager.check_cancelled()
        if not result.delivery_current():
            return None
        answer, result = result, None
        return answer
    except InterruptedError as stop:
        operation_stop = stop
        raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
        return None
    finally:
        if result is not None:
            try: common._close_undelivered_prefix(ops.brain, (result,), operation_stop)
            except InterruptedError: raise
            except Exception: pass  # The exact failed holder is already queued.
