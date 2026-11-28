"""Temporary packed CPU matrix reads for one private, two-row Mini round.

This owns neither a reply review nor a sampler. It receives the issued
decoder only after a portable round has been chosen for trial; the normal
portable code, timing, cancellation and delivery gates remain authoritative.
"""
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import sys
import threading
from types import MappingProxyType

import torch

from .acceleration import acceleration_enabled
from .chat_finalization import _ReadOnlyOriginals
from .generation_invocation import current_generation_invocation
from .offload import NeuralStateResourcePause
from .operation_auto_registry import PRIVATE_OPERATION


_CURRENT = ContextVar("mini_private_lookahead_sources", default=None)
_MAX_SOURCE_BYTES = 1024 * 1024
_MAX_SOURCE_VIEWS = 128
_SOURCE_ADMISSION = "Mini private two-row packed source admission"
_MAX_CONNECTED_CENSUS_OWNERS = 4 * _MAX_SOURCE_VIEWS
_CENSUS_ADMISSION = "Mini private connected packed owner census"
_MAX_BEST_WORK_OWNERS = 4096
_MAX_BEST_WORK_BYTES = 8 * 1024 * 1024


def active_mini_projection_sources(owner, pager):
    pair = _CURRENT.get()
    if pair is None:
        return None
    sources, frame = pair
    joined = type(sources) is _BestWorkPackedReader
    if not joined and (not PRIVATE_OPERATION.get() or owner not in sources.owners):
        return None
    if (not PRIVATE_OPERATION.get() or owner not in sources.owners or not sources.open
            or sources.thread != threading.get_ident() or sources.owner_pagers[owner] is not pager
            or current_generation_invocation() is not frame or not acceleration_enabled() or torch.is_grad_enabled()):
        raise ValueError("Mini private packed read lost its original forward scope")
    return sources


class _RoundSources:
    def __init__(self, pager, owners, pins, stopped, *, require_graph=None):
        self.pager, self.owner_pagers, self.pins, self.stopped = pager, MappingProxyType(dict(owners)), pins, stopped
        self.owners, self.require_graph = self.owner_pagers.keys(), require_graph
        self.thread, self.open = threading.get_ident(), True
        self.records, self.reading, self.rows = {}, set(), 0

    @contextmanager
    def row(self, frame):
        if _CURRENT.get() is not None or self.rows >= 2 or current_generation_invocation() is not frame:
            raise ValueError("Mini packed sources need their two original private rows")
        if self.require_graph is not None:
            self.require_graph()
        self.rows += 1
        scope = _CURRENT.set((self, frame))
        try:
            yield
        finally:
            _CURRENT.reset(scope)

    @staticmethod
    def _require(owner, pin, buffers, publication, snapshot):
        if owner._publication is not publication:
            raise ValueError("Mini private packed source changed its publication")
        try:
            pin.require()
        except RuntimeError as error:
            if getattr(error, "retirement_owner", None) is not None:
                raise
            raise ValueError("Mini private packed source lost its original buffers") from error
        owner._require_inference_snapshot(buffers, publication, snapshot)

    @contextmanager
    def borrow(self, owner):
        if self.stopped():
            raise InterruptedError("Mini private packed read stopped")
        if owner in self.reading:
            raise ValueError("Mini private packed source cannot borrow the same leaf recursively")
        self.reading.add(owner)
        try:
            record = self.records.get(owner)
            if record is None:
                pin = self.pins.enter_context(owner._scope(self.owner_pagers[owner]))
                buffers, publication = dict(pin.buffers), owner._publication
                guard = _ReadOnlyOriginals(buffers.values())
                with guard:
                    snapshot = owner._make_inference_snapshot(buffers, publication)
                    pin.require()
                    self.records[owner] = (pin, buffers, publication, snapshot, guard)
                    yield snapshot
            else:
                pin, buffers, publication, snapshot, guard = record
                with guard:
                    self._require(owner, pin, buffers, publication, snapshot)
                    yield snapshot
        finally:
            self.reading.remove(owner)

    def settle(self):
        if self.stopped():
            raise InterruptedError("Mini private packed round stopped before settlement")
        if self.require_graph is not None:
            self.require_graph()
        for owner, (pin, buffers, publication, snapshot, _guard) in self.records.items():
            self._require(owner, pin, buffers, publication, snapshot)


@contextmanager
def _connected_owner_scope(decoder, module, stopped, *, joined=False):
    """Census only issued CPU graph owners; foreign or large cohorts cannot join."""
    from .mini_connected_links import _BANKS, _require_link_bank_graph
    from .mini_native_forest import _ISSUED as FORESTS
    from .mini_paged_owner import MiniPagedProjection
    from .native_core_paging import NativeCorePager
    from .offload import ResourcePolicy

    owner_limit = _MAX_BEST_WORK_OWNERS if joined else _MAX_SOURCE_VIEWS
    census_limit = _MAX_BEST_WORK_OWNERS if joined else _MAX_CONNECTED_CENSUS_OWNERS
    types = (MiniPagedProjection,)
    if joined:
        from .mini_paged_vector import MiniPagedVector

        types += (MiniPagedVector,)

    issued = module._REGIONAL_HOSTS.get(decoder)
    if issued is None:
        yield None
        return
    digest, links, hosts = issued
    bank = _BANKS.get(links)
    if bank is None or not 0 < len(bank.views) <= owner_limit or not 2 <= len(hosts) <= _MAX_SOURCE_VIEWS:
        yield None
        return
    pager, regions = bank.pager, tuple(decoder.regions)
    if len(regions) != len(hosts) or len(links.recall) != len(hosts):
        raise ValueError("Mini private packed sources changed their original regional census")
    policy = pager.shared_resource_policy
    weights = (pager, *(host.memory.pager for host in hosts))
    working = (decoder.working_attention_pager, *(region.decoder.working_attention_pager for region in regions))
    forests = tuple(FORESTS.get(host.forest) for host in hosts)

    def require_graph():
        if (module._REGIONAL_HOSTS.get(decoder) is not issued or _BANKS.get(links) is not bank
                or decoder.mini_descriptor_sha256 != digest or bank.descriptor_sha256 != digest
                or decoder.native_core_pager is not pager or tuple(decoder.regions) != regions or decoder.widths != bank.widths
                or decoder.workspace_exchange is not links.workspace_exchange or decoder.global_workspace.exchange is not links.workspace_exchange
                or decoder.cortical_exchange is not links.cortical_exchange
                or decoder.action_argument_head.transition.exchange is not links.argument_exchange
                or len(links.recall) != len(regions)
                or any(region.recall_projection is not recall for region, recall in zip(regions, links.recall, strict=True))
                or decoder.training or decoder.working_attention_pager is not working[0]
                or module.require_mini_connected_hosts(decoder, links, {"sha256": digest}) is not hosts):
            raise ValueError("Mini private packed sources lost their original connected graph and link bank")
        if (any(weight._closed or weight.shared_resource_policy is not policy or weight.accelerator_hot_bytes for weight in weights)
                or any(activity._closed or activity.resource_policy is not policy or activity.compute_device.type != "cpu" for activity in working)
                or any(FORESTS.get(host.forest) is not forest or host.forest._closed or host.memory.pager is not weight
                       or forest.weights is not weight or forest.working is not activity
                       or region.decoder.native_core_pager is not weight or region.decoder.working_attention_pager is not activity
                       for host, forest, region, weight, activity in zip(hosts, forests, regions, weights[1:], working[1:], strict=True))):
            raise ValueError("Mini private packed sources lost their original CPU regional pagers")

    if (type(policy) is not ResourcePolicy or policy.execution_device not in (None, "cpu", "cpu:0")
            or len(set(weights)) != len(weights) or len(set(working)) != len(working)
            or any(type(weight) is not NativeCorePager for weight in weights)
            or any(activity is None for activity in working) or any(forest is None for forest in forests)):
        yield None
        return
    require_graph()
    count = sum(len(weight._owners) for weight in weights)
    if not 0 < count <= census_limit:
        yield None
        return
    if stopped():
        raise InterruptedError("Mini private packed round stopped before connected census")
    try:
        lease = policy.reserve_ram(8192 + 1536 * count, _CENSUS_ADMISSION, _optional_coalesced=True)
    except NeuralStateResourcePause as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        yield None
        return

    def census():
        with ExitStack() as locks:
            for weight in weights:
                if not weight._lock.acquire(blocking=False):
                    return None
                locks.callback(weight._lock.release)
            require_graph()
            if sum(len(weight._owners) for weight in weights) != count:
                return None
            selected = dict.fromkeys(_require_link_bank_graph(links, bank), pager)
            for host, weight in zip(hosts, weights[1:], strict=True):
                # Text generation has no media objective, and associative
                # recall exposes its own streamed row/workspace reads.
                for owner in host.forest.owners():
                    if type(owner) in types and not owner._name.startswith("modalities."):
                        if owner in selected:
                            raise ValueError("Mini private packed sources repeated a regional owner")
                        selected[owner] = weight
            if not 0 < len(selected) <= owner_limit:
                return None
            for owner, weight in selected.items():
                actual = weight._owners.get(owner)
                if (actual is None or not actual.loaded or actual.name != owner._name or owner._pager is not weight
                        or owner._native_core_pager is not weight or owner._policy is not policy):
                    raise ValueError("Mini private packed sources found a foreign or unloaded projection")
                if (actual.device is not None or actual.pins or owner._active_update is not None
                        or owner._poisoned or owner._publication is None):
                    return None
            return selected

    with lease:
        owners = census()
        yield (pager, owners, require_graph) if owners is not None else None


class _BestWorkPackedReader:
    """One private invocation reads immutable data, never the owner's pins."""

    def __init__(self, wave, frame, stopped):
        self.owner_pagers, self.records = wave.owner_pagers, wave.snapshots
        self.owners, self.frame, self.stopped = self.owner_pagers.keys(), frame, stopped
        self.thread, self.open = threading.get_ident(), True

    @contextmanager
    def borrow(self, owner):
        if self.stopped():
            raise InterruptedError("Mini Best Work packed read stopped")
        if (not self.open or self.thread != threading.get_ident() or owner not in self.records
                or current_generation_invocation() is not self.frame or not PRIVATE_OPERATION.get()):
            raise RuntimeError("Mini Best Work packed reader lost its original projection")
        publication, snapshot = self.records[owner]
        if owner._publication is not publication or owner._active_update is not None or owner._poisoned:
            raise RuntimeError("Mini Best Work packed projection publication changed")
        yield snapshot


class _BestWorkPackedWave:
    def __init__(self, decoder, owners, proofs, snapshots, require_graph, stopped):
        self.decoder, self._snapshots = decoder, snapshots
        self.owner_pagers = MappingProxyType(owners)
        self.proofs, self.snapshots = proofs, MappingProxyType(snapshots)
        self.require_graph, self.stopped = require_graph, stopped
        self.thread, self.open = threading.get_ident(), True
        self._lock, self._active = threading.Lock(), 0

    @contextmanager
    def worker(self, stopped):
        frame = current_generation_invocation()
        with self._lock:
            if (not self.open or self.thread == threading.get_ident() or frame is None or _CURRENT.get() is not None
                    or not PRIVATE_OPERATION.get() or not acceleration_enabled() or torch.is_grad_enabled()):
                raise ValueError("Mini Best Work packed sources need their admitted private forward thread")
            frame.state_for(self.decoder)
            self._active += 1
        reader = token = None
        try:
            reader = _BestWorkPackedReader(self, frame, stopped)
            token = _CURRENT.set((reader, frame))
            yield
        finally:
            if reader is not None:
                reader.open = False
                reader.records = None
            if token is not None:
                _CURRENT.reset(token)
            with self._lock:
                self._active -= 1

    def validate(self):
        with self._lock:
            if not self.open or self.thread != threading.get_ident() or self._active:
                raise RuntimeError("Mini Best Work packed sources must settle on their joined owner")
            self.require_graph()
            for owner, (pin, buffers, publication, snapshot) in self.proofs.items():
                if self.stopped():
                    raise InterruptedError("Mini Best Work packed sources stopped before verification")
                _RoundSources._require(owner, pin, buffers, publication, snapshot)

    def close(self):
        with self._lock:
            if self.thread != threading.get_ident() or self._active:
                raise RuntimeError("Mini Best Work packed sources cannot retire before join")
            self.open = False
            self.proofs.clear()
            self._snapshots.clear()


@contextmanager
def best_work_mini_projection_sources(decoder, policy, stopped):
    """Admit and pin exact format-9 inference streams on the serialized owner."""
    connected = sys.modules.get(__package__ + ".mini_connected_decoder")
    if (connected is None or type(decoder) is not connected.MiniConnectedDecoder or not acceleration_enabled()
            or _CURRENT.get() is not None or PRIVATE_OPERATION.get() or current_generation_invocation() is not None):
        yield None
        return
    with _connected_owner_scope(decoder, connected, stopped, joined=True) as selected:
        if selected is None or selected[0].shared_resource_policy is not policy:
            yield None
            return
        _pager, owners, require_graph = selected
        costs = tuple(owner._inference_snapshot_sizes() for owner in owners)
        amount = 8192 + sum(size + 2048 for size, _ in costs) + max(packed for _, packed in costs)
        if amount > _MAX_BEST_WORK_BYTES:
            yield None
            return
        with policy.reserve_ram(amount, "Mini Best Work immutable packed source admission", _optional_coalesced=True) as lease, \
                ExitStack() as pins:
            proofs, snapshots = {}, {}
            require_graph()
            with torch.no_grad():
                for owner, pager in owners.items():
                    if stopped():
                        raise InterruptedError("Mini Best Work packed sources stopped before capture")
                    pin = pins.enter_context(owner._scope(pager))
                    buffers, publication = dict(pin.buffers), owner._publication
                    with _ReadOnlyOriginals(buffers.values()):
                        snapshot = owner._make_inference_snapshot(buffers, publication)
                        pin.require()
                    proofs[owner] = pin, buffers, publication, snapshot
                    snapshots[owner] = publication, snapshot
            wave = _BestWorkPackedWave(decoder, owners, proofs, snapshots, require_graph, stopped)
            pins.callback(wave.close)
            wave.validate()
            lease.mark_allocated(amount)
            yield wave


@contextmanager
def _packed_sources(pager, owners, stopped, require_graph=None):
    if not owners:
        yield None
        return
    costs = tuple(owner._inference_snapshot_sizes() for owner in owners)
    amount = 8192 + sum(snapshot + 2048 for snapshot, _packed in costs) + max(packed for _snapshot, packed in costs)
    if amount > _MAX_SOURCE_BYTES:
        yield None
        return
    if stopped():
        raise InterruptedError("Mini private packed round stopped before admission")
    try:
        lease = pager.shared_resource_policy.reserve_ram(amount, _SOURCE_ADMISSION, _optional_coalesced=True)
    except NeuralStateResourcePause as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        yield None
        return

    with lease, ExitStack() as pins:
        sources = _RoundSources(pager, owners, pins, stopped, require_graph=require_graph)
        try:
            yield sources
            sources.settle()
        finally:
            sources.open = False
            sources.records.clear()


@contextmanager
def mini_lookahead_projection_sources(decoder, stopped):
    """Admit bounded immutable CPU copies from the exact decoder(s), never masters."""
    module = sys.modules.get(__package__ + ".mini_native_decoder")
    if (module is None or not acceleration_enabled()
            or torch.is_grad_enabled() or PRIVATE_OPERATION.get() or _CURRENT.get() is not None):
        yield None
        return
    connected = sys.modules.get(__package__ + ".mini_connected_decoder")
    if connected is not None and type(decoder) is connected.MiniConnectedDecoder:
        with _connected_owner_scope(decoder, connected, stopped) as selected:
            if selected is None:
                yield None
            else:
                pager, owners, require_graph = selected
                with _packed_sources(pager, owners, stopped, require_graph) as sources:
                    yield sources
        return
    binding = module._ISSUED.get(decoder)
    if binding is None or not 0 < len(binding.views) <= _MAX_SOURCE_VIEWS:
        yield None
        return
    from .mini_paged_owner import MiniPagedProjection

    pager = decoder.native_core_pager
    owners = {owner: pager for owner in module.mini_decoder_owners(decoder) if type(owner) is MiniPagedProjection}
    with _packed_sources(pager, owners, stopped) as sources:
        yield sources
