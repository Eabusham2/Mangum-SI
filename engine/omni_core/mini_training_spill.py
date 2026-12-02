"""Private, quota-owned Mini QAT storage; never a different learning rule.

The ordinary resident transaction remains the default.  Only an authenticated
Main/Worker overflow budget can select this path.  Parameters and accumulated
gradients keep their original CPU F32 shapes, and the caller still performs the
same complete forward, backward, clipping and update before one publication.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
import threading
from types import SimpleNamespace
import uuid
import weakref

import torch

from .native_core_paging import NativeCorePager, release_native_tensor_chunk
from .offload import NeuralStateResourcePause, ResourcePolicy


_ACTIVE = ContextVar("mini_private_training_spill", default=())
_WORKING_FRAMES = ContextVar("mini_private_training_working_frames", default=())
_MASTER = "_mini_fp32_masters"
_WINDOW = 65536
_HEADER = 4096
_FIELDS = {"workingRamBytes", "privateStorageBytes", "activationStorageBytes", "allocationUnitBytes"}


def current_mini_training_spill(pager=None, policy=None):
    for scope in reversed(_ACTIVE.get()):
        if (pager is None or scope.original is pager) and (policy is None or scope.policy is policy):
            scope.require_current()
            return scope
    return None


def mini_training_spill_if_needed(pager, bindings):
    """Choose before entering a transaction; never retry failed learning on disk."""
    policy = pager.shared_resource_policy
    budget = getattr(policy, "_mini_training_spill_budget", None)
    if budget is None:
        return None
    if (type(pager) is not NativeCorePager or type(policy) is not ResourcePolicy
            or type(budget) is not dict or set(budget) != _FIELDS
            or any(type(n) is not int or not 0 < n < (1 << 53) for n in budget.values())
            or budget["allocationUnitBytes"] < _WINDOW
            or not callable(getattr(policy, "_mini_training_spill_require_current", None))):
        raise ValueError("Mini training overflow needs its original authenticated allocation")
    policy._mini_training_spill_require_current()
    retired = getattr(policy, "_mini_training_spill_retirements", [])
    for store in tuple(retired):
        if not store.close().get("osHeldFiles", 0):
            retired.remove(store)
    resident = sum(owner._io_bytes() + 8 * sum(owner._sizes.values()) for owner, _ in bindings)
    try:
        with policy.reserve_ram(resident, "Mini complete resident group admission", _optional_coalesced=True):
            pass
    except NeuralStateResourcePause:
        pass
    else:
        return None
    return _MiniTrainingSpill(pager, bindings, budget)


@contextmanager
def mini_qat_operation(pager, reservations, byte_count, purpose):
    """Keep resident graph escrow, or admit one op whose saves are disk-owned."""
    scope = current_mini_training_spill(pager)
    if scope is None:
        reservations.enter_context(pager.shared_resource_policy.reserve_ram(byte_count, purpose))
        yield
        return
    scope.require_current()
    with scope.policy.reserve_ram(byte_count, purpose):
        try:
            yield
        finally:
            scope.release_maps()


class _TrainingWorkingFrame:
    """One same-payer maximum, retained until its original outer scope exits."""

    def __init__(self, policy, budget):
        self.policy, self.budget = policy, dict(budget)
        self.guard = policy._mini_training_spill_require_current
        self.leases, self.admitted = ExitStack(), 0

    def admit(self, budget, amount):
        if (budget != self.budget or getattr(self.policy, "_mini_training_spill_budget", None) != self.budget
                or getattr(self.policy, "_mini_training_spill_require_current", None) is not self.guard):
            raise RuntimeError("Nested Mini QAT cannot borrow another training allocation")
        self.guard()
        if not 0 < amount <= self.budget["workingRamBytes"]:
            raise ValueError("Mini QAT owner frame exceeds its original reviewed working allowance")
        if amount > self.admitted:
            # The original reservation remains live. Only the positive delta
            # is admitted, before the larger child's first staging allocation.
            self.leases.enter_context(self.policy.reserve_ram(amount - self.admitted,
                "Mini shared bounded private QAT owner"))
            self.admitted = amount


class _MiniTrainingSpill:
    def __init__(self, original, bindings, budget):
        self.original, self.bindings, self.policy = original, bindings, original.shared_resource_policy
        self.budget, self.thread, self.open = dict(budget), threading.get_ident(), True
        self.maximum_owner = max(sum(owner._sizes.values()) for owner, _ in bindings)
        self.owner_working_bytes = _HEADER + 4 * _WINDOW + 9 * self.maximum_owner
        unit = budget["allocationUnitBytes"]
        rounded = lambda n: ((n + unit - 1) // unit) * unit
        # One before and candidate for each registered stream, plus one F32
        # parameter stream and one accumulated-gradient stream per owner.
        private = sum(2 * sum(rounded(n) for n in owner._sizes.values())
                      + 2 * rounded(owner._sizes[_MASTER]) for owner, _ in bindings)
        if self.owner_working_bytes > budget["workingRamBytes"] or private > budget["privateStorageBytes"]:
            raise NeuralStateResourcePause("Mini overflow cannot fit its exact private owner working set", {
                "recoverable": True, "paused": True, "minimumOwnerWorkingBytes": self.owner_working_bytes,
                "privateStorageBytes": private})
        self.store = NativeCorePager(Path(original.directory) / ("mini-training-" + uuid.uuid4().hex),
            cpu_hot_bytes=0, accelerator_hot_bytes=0, reserve_disk=self.policy.require_disk, resource_policy=self.policy,
            chunk_bytes=min(_WINDOW, original.chunk_bytes))
        from .working_attention_paging import WorkingAttentionPager
        self.activations = WorkingAttentionPager(self.store.directory / "graph", resident_budget_bytes=0,
            scratch_budget_bytes=budget["activationStorageBytes"], device_tile_budget_bytes=max(_WINDOW, min(
                budget["workingRamBytes"] // 8, 4 * _WINDOW)), page_tokens=256, resource_policy=self.policy)
        self.holders, self.hooks, self.parameters = [], [], []
        self.saved = weakref.WeakSet()
        self.members, self.candidates, self.gradient_maps = [], {}, {}
        self.allocated, self.token = 0, None
        self._working_depth = 0

    def require_current(self):
        if (not self.open or threading.get_ident() != self.thread
                or getattr(self.policy, "_mini_training_spill_budget", None) != self.budget):
            raise RuntimeError("Mini private training lost its original allocation scope")
        self.policy._mini_training_spill_require_current()

    @contextmanager
    def owner_working(self):
        self.require_current()
        if self._working_depth:
            self._working_depth += 1
            try:
                yield
            finally:
                self._working_depth -= 1
            return
        parent = next((frame for frame in reversed(_WORKING_FRAMES.get()) if frame.policy is self.policy), None)
        if parent is not None:
            parent.admit(self.budget, self.owner_working_bytes)
            self._working_depth = 1
            try:
                yield
            finally:
                self._working_depth = 0
            return
        frame = _TrainingWorkingFrame(self.policy, self.budget)
        token = _WORKING_FRAMES.set((*_WORKING_FRAMES.get(), frame))
        try:
            with frame.leases:
                frame.admit(self.budget, self.owner_working_bytes)
                self._working_depth = 1
                try:
                    yield
                finally:
                    self._working_depth = 0
        finally:
            _WORKING_FRAMES.reset(token)

    def _allocate(self, size):
        self.require_current()
        unit = self.budget["allocationUnitBytes"]
        charge = ((size + unit - 1) // unit) * unit
        if self.allocated + charge > self.budget["privateStorageBytes"]:
            raise NeuralStateResourcePause("Mini private training reached its reviewed disk ceiling", {
                "recoverable": True, "paused": True, "privateStorageBytes": self.budget["privateStorageBytes"]})
        holder = torch.nn.Module()
        value = self.store.allocate(holder, "bytes", (size,))
        holder.register_buffer("bytes", value)
        self.store.attach(holder, loaded=True)
        self.holders.append(holder)
        self.allocated += charge
        return value

    def _copy(self, target, source):
        from .mini_paged_owner import _bytes_view
        destination = _bytes_view(target)
        source = _bytes_view(source) if type(source) is torch.Tensor else memoryview(source)
        if len(destination) != len(source):
            raise ValueError("Mini private copy changed its exact byte extent")
        byte_offset = target.storage_offset() * target.element_size()
        for start in range(0, len(source), _WINDOW):
            destination[start:start + _WINDOW] = source[start:start + _WINDOW]
            release_native_tensor_chunk(target, byte_offset + start, min(_WINDOW, len(source) - start))
        torch.autograd.graph.increment_version(target)

    def _map_streams(self, values):
        from .mini_paged_owner import _bytes_view
        result = {}
        for key, value in values.items():
            target = self._allocate(value.numel() if type(value) is torch.Tensor else len(value))
            self._copy(target, value)
            result[key] = _bytes_view(target)
        return result

    def _map_state(self, owner, state):
        from .mini_littlebit_learning import MiniQATPath
        from .mini_paged_owner import _bytes_view
        source = (state,) if type(state) is torch.Tensor else tuple(state.parameters())
        storage = self._allocate(owner._sizes[_MASTER])
        values, offset = [], 0
        with torch.inference_mode(False), torch.no_grad():
            flat = storage.view(torch.float32)
            for parameter in source:
                count = parameter.numel()
                target = flat[offset:offset + count].reshape(parameter.shape)
                self._copy(target.view(torch.uint8).reshape(-1), parameter.detach().view(torch.uint8).reshape(-1))
                # Separate Torch storages/version counters, as in the resident
                # restore, while the actual bytes share one charged file.
                leaf = torch.frombuffer(_bytes_view(storage), dtype=torch.float32,
                    count=count, offset=4 * offset).reshape(parameter.shape).requires_grad_()
                self.hooks.append(leaf.register_post_accumulate_grad_hook(self._gradient_hook(owner, offset, count)))
                self.parameters.append(leaf)
                values.append(leaf)
                offset += count
        if offset * 4 != owner._sizes[_MASTER]:
            raise ValueError("Mini private FP32 leaves differ from their exact master stream")
        if type(state) is torch.Tensor:
            return values[0]
        return replace(state, primary=MiniQATPath(*values[:5]),
            residual=MiniQATPath(*values[5:10]) if state.residual is not None else None,
            bias=values[-1] if state.bias is not None else None)

    def _gradient_hook(self, owner, offset, count):
        def accumulated(parameter):
            self.require_current()
            gradient = parameter.grad
            if (type(gradient) is not torch.Tensor or gradient.dtype != torch.float32
                    or gradient.device.type != "cpu" or tuple(gradient.shape) != tuple(parameter.shape)
                    or not gradient.is_contiguous()):
                raise ValueError("Mini overflow requires its original contiguous CPU F32 accumulated gradient")
            storage = self.gradient_maps.get(owner)
            if storage is None:
                storage = self._allocate(owner._sizes[_MASTER])
                self.gradient_maps[owner] = storage
            target = storage.view(torch.float32)[offset:offset + count].reshape(parameter.shape)
            with torch.no_grad():
                if gradient.data_ptr() != target.data_ptr():
                    self._copy(target.view(torch.uint8).reshape(-1), gradient.view(torch.uint8).reshape(-1))
                    parameter.grad = target
            # Keep .grad bound to the same accumulated values. A later exact
            # target window adds in the original order, not a second reduction.
            release_native_tensor_chunk(storage, 4 * offset, 4 * count)
        return accumulated

    def release_maps(self, *, physical_refresh=True):
        for holder in self.holders:
            owner = self.store._owners.get(holder)
            if owner is not None:
                for page in owner.maps.values():
                    page.dirty = True
                    if physical_refresh:
                        self.store._release_page(page)
                    else:
                        # Inside the publication barrier, flush/advice must
                        # not invoke a quota-refresh callback on partial bytes.
                        value = holder._buffers["bytes"]
                        self.store.release_chunk(value, 0, value.numel())

    def _release_original(self, owner):
        for page in self.original._owners[owner].maps.values():
            self.original._release_page(page)

    def stage_candidate(self, owner, candidate):
        from .mini_paged_owner import MiniPagedProjection
        values = owner._validate_streams(candidate)
        mapped = self._map_streams(values)
        publication = owner._seal(values, revision=owner._publication.revision + 1)
        self.candidates[owner] = mapped, publication
        self.release_maps()
        if type(owner) is MiniPagedProjection:
            return replace(candidate, packed_weights=mapped["_mini_packed_weights"],
                packed_bias=mapped.get("_mini_packed_bias"), masters=mapped[_MASTER])
        return mapped

    @contextmanager
    def saved_hooks(self):
        from .working_attention_paging import SavedActivityTensor
        self.require_current()
        def pack(tensor):
            self.require_current()
            if not (tensor.is_floating_point() or tensor.is_complex()) or tensor.numel() < 64:
                return tensor.detach()
            saved = self.activations.save_activation(tensor)
            self.saved.add(saved)
            return saved
        def unpack(value):
            self.require_current()
            return value.restore() if isinstance(value, SavedActivityTensor) else value
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield

    def _stage(self):
        from .chat_finalization import _ReadOnlyOriginals
        from .mini_littlebit_state import MiniTrainingStreams
        from .mini_paged_owner import MiniPagedProjection, _MiniUpdate
        # All owner operation locks are already held. Cold originals remain
        # disk-owned even while private before/candidate images are staged.
        self.original.cool_to_budget(0)
        for owner, revision in self.bindings:
            with owner._pin(self.original) as pin, self.owner_working():
                if owner._publication.revision != revision:
                    raise RuntimeError("Mini update has a stale expected revision")
                buffers, base = dict(pin.buffers), owner._publication
                with _ReadOnlyOriginals(buffers.values()):
                    pin.require()
                    owner._verify_digests(buffers, base)
                    before = self._map_streams(buffers)
                    raw = {key: owner._snapshot_bytes(buffers, key, base) for key in owner._sizes}
                    if type(owner) is MiniPagedProjection:
                        streams = MiniTrainingStreams(owner.layout, raw["_mini_packed_weights"], raw.get("_mini_packed_bias"),
                            raw[_MASTER], base.digests[1])
                        update = _MiniUpdate(owner, base, streams)
                        retained = replace(streams, packed_weights=before["_mini_packed_weights"],
                            packed_bias=before.get("_mini_packed_bias"), masters=before[_MASTER])
                    else:
                        update, retained = owner._issue_update(base, raw), before
                    update._training_state = self._map_state(owner, update._training_state)
                    update._before, update._spill = retained, self
                    pin.require()
                    owner._verify_digests(buffers, base)
                    owner._active_update = update
                    self.members.append(SimpleNamespace(owner=owner, base=base, before=before, update=update,
                        candidate=None, publication=None, buffers=buffers))
                    del raw, update, retained
                    if type(owner) is MiniPagedProjection:
                        del streams
            self.release_maps()
            self._release_original(owner)

    def _authenticate(self, member):
        owner = member.owner
        if owner._publication is not member.base:
            raise RuntimeError("Mini update lost its original revision")
        with owner._pin(self.original) as pin:
            if pin._owner.pins != 1:
                raise RuntimeError("Mini group requires exclusive native owner pins")
            member.buffers = dict(pin.buffers)
            owner._verify_digests(member.buffers, member.base)
            pin.require()
            self._release_original(owner)

    @staticmethod
    def _require_image(owner, values, publication):
        from .mini_paged_owner import _digest
        if (values.keys() != owner._sizes.keys() or any(_digest(values[key]) != digest
                for key, digest in zip(owner._sizes, publication.digests, strict=True))):
            raise ValueError("Mini private publication image changed after its authenticated copy")

    def _commit(self):
        from .chat_finalization import _ReadOnlyOriginals
        from .parameter_diagnostics import record_mini_group_before
        changed = []
        for member in self.members:
            if member.owner in self.candidates:
                member.candidate, member.publication = self.candidates[member.owner]
                changed.append(member)
        if not changed:
            return
        self.require_current()
        pager = self.original
        # Admission precedes the callback-free publication barrier. Source
        # pins are short, sequential receipts, never full-group RAM custody.
        with self.owner_working(), pager._lock:
            for member in self.members:
                self._authenticate(member)
                self._require_image(member.owner, member.before, member.base)
                if member.candidate is not None:
                    self._require_image(member.owner, member.candidate, member.publication)
                self.release_maps()
            with _ReadOnlyOriginals(value for member in self.members for value in member.buffers.values()):
                record_mini_group_before(changed)
                for member in self.members:
                    self._authenticate(member)
                    self._require_image(member.owner, member.before, member.base)
                    if member.candidate is not None:
                        self._require_image(member.owner, member.candidate, member.publication)
                    self.release_maps()
                attempted, native_before = [], ()
                try:
                    for member in self.members:
                        pager._owners[member.owner].loaded = False
                    for member in changed:
                        attempted.append(member)
                        for key, value in member.candidate.items():
                            target = member.buffers[key]
                            from .mini_paged_owner import _bytes_view
                            alias = torch.frombuffer(_bytes_view(target), dtype=torch.uint8)
                            member.owner._copy_stream(key, alias, value)
                            release_native_tensor_chunk(target, 0, target.numel())
                        self.release_maps(physical_refresh=False)
                    for member in self.members:
                        member.owner._verify_digests(member.buffers, member.publication or member.base)
                        self._release_original(member.owner)
                    epochs = pager._revision, pager._learning_revision
                    native_before = tuple((member, entry, entry.learned_tokens.copy(), entry.scoped_learning_revision,
                        tuple((page, page.dirty) for page in entry.maps.values())) for member in changed
                        for entry in (pager._owners[member.owner],))
                    for member in changed:
                        torch.autograd.graph.increment_version(tuple(member.buffers.values()))
                        pager._observe_mutations(member.owner, pager._owners[member.owner])
                    for member in changed:
                        member.owner._publication = member.publication
                except BaseException as failure:
                    rollback_failure = None
                    for member in reversed(attempted):
                        member.owner._publication = member.base
                        try:
                            for key, value in member.before.items():
                                from .mini_paged_owner import _bytes_view
                                target = member.buffers[key]
                                alias = torch.frombuffer(_bytes_view(target), dtype=torch.uint8)
                                member.owner._copy_stream(key, alias, value)
                                release_native_tensor_chunk(target, 0, target.numel())
                            member.owner._verify_digests(member.buffers, member.base)
                            self.release_maps(physical_refresh=False)
                        except BaseException as error:
                            member.owner._poisoned, rollback_failure = True, error
                    if native_before:
                        pager._revision, pager._learning_revision = epochs
                        for member, entry, learned, scoped, dirty in native_before:
                            entry.versions = {key: int(value._version) for key, value in member.buffers.items()}
                            entry.learned_tokens = {key: (id(member.buffers[key]), int(member.buffers[key]._version)) for key in learned}
                            entry.scoped_learning_revision = scoped
                            for page, was_dirty in dirty:
                                page.dirty = was_dirty
                    if rollback_failure is not None:
                        raise rollback_failure from failure
                    raise
                finally:
                    for member in self.members:
                        pager._owners[member.owner].loaded = not member.owner._poisoned

    @contextmanager
    def activate(self):
        prior_hot = self.original.cpu_hot_bytes
        failure = None
        try:
            with ExitStack() as operations:
                for owner, _ in self.bindings:
                    operations.enter_context(owner._exclusive(self.original))
                self._stage()
                self.token = _ACTIVE.set((*_ACTIVE.get(), self))
                try:
                    # Backward's first real F32 adjoints are allocated before
                    # post-accumulate hooks run. Keep the largest-owner frame
                    # admitted across the complete unchanged learning call.
                    # Nested publication/freeze borrows this same frame.
                    with self.owner_working():
                        with self.saved_hooks():
                            yield tuple(member.update for member in self.members)
                        self._commit()
                finally:
                    _ACTIVE.reset(self.token)
        except BaseException as error:
            failure = error
            raise
        finally:
            self.original.cpu_hot_bytes = prior_hot
            for member in self.members:
                member.owner._active_update = None
                member.update._training_state = member.update._before = member.update._candidate = None
            if self.members:
                del member
            for hook in self.hooks:
                hook.remove()
            self.hooks.clear()
            # A caller-retained leaf/gradient remains real exported storage,
            # just as on the resident path. Retire only our references; the
            # native mapping owner keeps its disk charge until actual close.
            self.parameters.clear()
            for saved in tuple(self.saved):
                saved.close()
            self.saved.clear()
            self.members.clear()
            self.candidates.clear()
            self.gradient_maps.clear()
            self.holders.clear()
            try:
                self.activations.close()
            finally:
                try:
                    report = self.store.close()
                    if report.get("osHeldFiles", 0):
                        retired = getattr(self.policy, "_mini_training_spill_retirements", None)
                        if retired is None:
                            retired = self.policy._mini_training_spill_retirements = []
                        retired.append(self.store)
                        if failure is not None:
                            failure.retirement_owner = self.store
                finally:
                    self.open = False
