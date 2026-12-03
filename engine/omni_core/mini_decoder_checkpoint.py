"""Closed decoder checkpoint: packed factors, FP32 masters, ordinary controls."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import re
import struct

import torch

from .basic_brain_factory import BasicBrainPlan, require_basic_brain_plan
from .bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded, load_module_bounded
from .chat_finalization import _ReadOnlyOriginals
from .mini_native_decoder import _ISSUED, construct_mini_decoder, mini_decoder_owners
from .mini_paged_owner import MiniPagedProjection, _Publication, _bytes_view, _verify_pair
from .mini_paged_vector import MiniPagedVector
from .native_core_paging import NativeCorePager, current_native_core_pager
from .offload import ResourcePolicy


_FORMAT = "omni-mini-native-decoder-1"
_CHECKPOINT_KEY = object()
_HASH = re.compile(r"[a-f0-9]{64}\Z")


def _digest(tensor):
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        raise ValueError("Mini decoder checkpoint authority must be contiguous CPU data")
    raw = tensor.detach().reshape(-1).view(torch.uint8)
    view = _bytes_view(raw)
    result = hashlib.sha256()
    for index in range(0, len(view), 65536):
        result.update(view[index:index + 65536])
    return result.hexdigest()


def _owner_prefixes(decoder, owners):
    sources = set(owners)
    return tuple(name + "." for name, child in decoder.named_modules() if child in sources)


def _controls(state, prefixes):
    return {name: value for name, value in state.items() if not name.startswith(prefixes)}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def save_mini_decoder(decoder, path):
    binding = _ISSUED.get(decoder)
    if binding is None:
        raise ValueError("Mini checkpoint requires an issued decoder")
    with binding.weights._lock:
        _save_module_checkpoint(decoder, mini_decoder_owners(decoder), binding.weights, path,
                                format_name=_FORMAT, plan_hash=binding.plan_hash)


def _save_module_checkpoint(module, owners, pager, path, *, format_name, plan_hash):
    path = Path(path)
    policy = pager.shared_resource_policy
    with pager._lock, ExitStack() as custody:
        for owner in owners:
            custody.enter_context(owner._exclusive(pager))
        pins = {owner: custody.enter_context(owner._pin(pager)) for owner in owners}
        state = module.state_dict(keep_vars=True)
        controls = _controls(state, _owner_prefixes(module, owners))
        custody.enter_context(_ReadOnlyOriginals(state.values()))
        budget = 65536 + len(state) * 2048
        custody.enter_context(policy.reserve_ram(budget * 3, "Mini checkpoint index and byte windows"))
        seals = {}
        for owner, pin in pins.items():
            pin.require()
            publication = owner._publication
            owner._verify_digests(dict(pin.buffers), publication)
            seals[owner._name] = [publication.revision, list(publication.digests)]
        metadata = {"format": format_name, "plan": plan_hash, "owners": _json(seals),
                    "controls": _json({name: _digest(value) for name, value in controls.items()})}
        count = sum(value.numel() * value.element_size() for value in state.values())
        disk = custody.enter_context(policy.reserve_spill(count + budget, "Mini checkpoint data"))
        atomic_save_tensors_bounded(path, state, metadata=metadata,
            chunk_bytes=min(65536, pager.chunk_bytes), spill_lease=disk)


class _ModuleCheckpointSource:
    def __init__(self, key, plan, weights, reader, *, format_name):
        if key is not _CHECKPOINT_KEY:
            raise TypeError("Mini checkpoint source must be issued by its reader")
        meta = reader.metadata
        if (set(meta) != {"format", "plan", "owners", "controls"} or meta["format"] != format_name
                or meta["plan"] != plan.record_sha256):
            raise ValueError("Mini checkpoint has another module format or shape")
        self.plan, self.weights, self.reader = plan, weights, reader
        self.owners, self.controls = json.loads(meta["owners"]), json.loads(meta["controls"])
        if (type(self.owners) is not dict or type(self.controls) is not dict
                or any(type(item) is not list or len(item) != 2 or type(item[0]) is not int
                       or not 0 <= item[0] < (1 << 63) or type(item[1]) is not list
                       or any(type(value) is not str or not _HASH.fullmatch(value) for value in item[1])
                       for item in self.owners.values())
                or any(type(value) is not str or not _HASH.fullmatch(value) for value in self.controls.values())):
            raise ValueError("Mini checkpoint has invalid owner revisions or digests")
        self.finished = False

    def require(self, plan, weights):
        if self.finished or self.plan is not plan or self.weights is not weights:
            raise RuntimeError("Mini decoder checkpoint cannot be reused on another graph")

    def install(self, decoder, owners):
        if current_native_core_pager() is not self.weights or self.finished:
            raise RuntimeError("Mini checkpoint lost its actual unpublished pager")
        if (set(self.owners) != {owner._name for owner in owners} or
                any(not owner._native_loading_checkpoint or owner._publication is not None for owner in owners)):
            raise ValueError("Mini checkpoint has another learned owner census")
        from .mini_nap_recycling import restore_mini_nap_controls
        restore_mini_nap_controls(decoder, self)
        initial = decoder.state_dict(keep_vars=True)
        prefixes = _owner_prefixes(decoder, owners)
        if (set(initial) != set(self.reader.specs) or set(_controls(initial, prefixes)) != set(self.controls)):
            raise ValueError("Mini checkpoint has missing or unexpected state")
        control_bytes = sum(self.reader.specs[name].byte_count for name in self.controls)
        policy = self.weights.shared_resource_policy
        with policy.reserve_ram(3 * control_bytes + 4 * 65536, "Mini checkpoint restore and bounded verification") as lease:
            load_module_bounded(decoder, self.reader, "")
            seals = []
            for owner in owners:
                revision, digests = self.owners[owner._name]
                if len(digests) != len(owner._sizes):
                    raise ValueError("Mini checkpoint owner stream coverage changed")
                publication = _Publication(revision, tuple(digests))
                owner._verify_digests(owner._buffers, publication)
                streams = {key: _bytes_view(owner._buffers[key]) for key in owner._sizes}
                if type(owner) is MiniPagedProjection:
                    _verify_pair(owner.layout, streams)
                elif type(owner) is MiniPagedVector:
                    owner._verify_pair(streams)
                seals.append((owner, publication))
            for name, value in _controls(decoder.state_dict(keep_vars=True), prefixes).items():
                if _digest(value) != self.controls[name]:
                    raise ValueError("Mini checkpoint controls changed")
            lease.mark_allocated(control_bytes)
        # No deferred matrix becomes readable before the full graph verifies.
        for owner, publication in seals:
            owner._publication = publication
            owner._native_loading_checkpoint = False
            self.weights.attach(owner, loaded=True)
        self.finished = True


class _DecoderSource(_ModuleCheckpointSource):
    def __init__(self, key, plan, weights, reader):
        super().__init__(key, plan, weights, reader, format_name=_FORMAT)


@contextmanager
def _checkpoint_reader(plan, weights, path, *, sparse=False):
    if (type(plan) is not BasicBrainPlan or type(weights) is not NativeCorePager
            or type(weights.shared_resource_policy) is not ResourcePolicy):
        raise TypeError("Mini checkpoint load needs its exact plan and native pager")
    require_basic_brain_plan(plan)
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Mini checkpoint cannot be a symlink")
    with path.open("rb") as stream:
        prefix = stream.read(8)
    if len(prefix) != 8:
        raise ValueError("Mini checkpoint has no complete header")
    amount = struct.unpack("<Q", prefix)[0]
    # Sparse routers may add sanctioned tiles, so account actual header bytes
    # up to the existing safetensors format ceiling, not the fresh tile count.
    limit = min(path.stat().st_size - 8, 100_000_000 if sparse else 65536 + 8192 * len(plan.requests))
    if not 0 < amount <= limit:
        raise ValueError("Mini checkpoint header exceeds its admitted geometry")
    with weights.shared_resource_policy.reserve_ram(3 * amount + 65536, "Mini checkpoint index admission"):
        reader = BoundedTensorFile(path, chunk_bytes=min(65536, weights.chunk_bytes))
        yield reader


def load_mini_decoder(plan, weights, working, path, *, runtime_profile=None):
    from .mini_checkpoint_context import _mini_checkpoint_scope
    from .mini_decoder_growth import checkpoint_mini_expert_cohorts, restore_mini_checkpoint_experts

    with _checkpoint_reader(plan, weights, path) as reader:
        source = _DecoderSource(_CHECKPOINT_KEY, plan, weights, reader)
        cohorts = checkpoint_mini_expert_cohorts(source, runtime_profile, tensor_root=None)
        if not cohorts:
            return construct_mini_decoder(plan, weights, working, runtime_profile=runtime_profile, _checkpoint=source)
        with weights._lock, _mini_checkpoint_scope(weights):
            if weights._owners or weights._closed:
                raise ValueError("Mini grown decoder restore needs an empty staged weight pager")
            try:
                decoder = construct_mini_decoder(plan, weights, working, runtime_profile=runtime_profile)
                restore_mini_checkpoint_experts(decoder, source, cohorts)
                with weights.construction(from_checkpoint=True):
                    source.install(decoder, mini_decoder_owners(decoder))
                return decoder
            except BaseException as error:
                try:
                    weights.close()
                except BaseException as cleanup:
                    error.mini_cleanup_error = cleanup
                raise
