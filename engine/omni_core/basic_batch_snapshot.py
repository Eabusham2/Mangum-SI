"""Privately owned Basic byte/RNG beforeimages across their actual batch fate.

Local group publications are not root commits. Only this pre-issued enclosing
snapshot may restore its own uncommitted children; public group rollback is
unchanged. The existing bounded safe-tensor/packed-rollback facility supplies
disk beforeimages. No decoded weight matrix or floating master is retained.

Whole-brain callers additionally need the actual root-publication participant.
The matrix and private-namespace exits are explicitly different authorities.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes
import hashlib
import os
from pathlib import Path
import stat
import tempfile
import threading
import weakref

import torch
from torch.autograd.graph import increment_version

from .basic_native_factory import require_basic_component, require_basic_domain
from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _Fence, _safe_bytes, _tensor_binding
from .basic_group_update import BasicGroupUpdate, require_basic_group_update
from .bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded, _begin_owned_tensor_publication
from .native_core_paging import BoundedPackedRollback
from .offload import NeuralStateResourcePause, ResourcePolicy, _PolicyResourceLease


_KEY = object()
_SNAPSHOTS, _PROPOSALS, _RESTORES, _PUBLICATIONS = (weakref.WeakSet() for _ in range(4))
_RETIREMENTS = weakref.WeakSet()
_CUSTODY = set()
_WINDOWS = weakref.WeakKeyDictionary()
_RAM = ResourcePolicy.reserve_ram
_CHUNK = 65536


def _rng_sha(value,domain=None):
    maximum=_CHUNK
    if domain is not None and domain._connected_rng_bank is not None:
        from .basic_connected_rng import basic_connected_rng_bank
        maximum=sum(basic_connected_rng_bank(domain).extents)
    if (type(value) is not torch.Tensor or value.dtype != torch.uint8 or value.device.type != "cpu"
            or value.ndim != 1 or not value.is_contiguous() or not 1 <= value.numel() <= maximum):
        raise BasicSourceIntegrityError("Basic RNG control is not its bounded original CPU byte state")
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _file_identity(value):
    return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _file_sha(handle, scratch):
    digest = hashlib.sha256(); handle.seek(0)
    while True:
        count = handle.readinto(scratch)
        if not count: return digest.hexdigest()
        digest.update(memoryview(scratch)[:count])


def _known_ram_refusal(error, policy):
    if type(error) is not NeuralStateResourcePause: return False
    trace = error.__traceback__
    while trace is not None:
        frame = trace.tb_frame
        if frame.f_code is _RAM.__code__ and frame.f_locals.get("self") is policy:
            status = frame.f_locals.get("status")
            return ("lease" not in frame.f_locals and type(status) is dict and type(error.status) is dict
                and status == error.status and status.get("memoryPressure") is True)
        trace = trace.tb_next
    return False


def require_basic_batch_snapshot(value, domain):
    if (type(value) is not BasicBatchSnapshot or value not in _SNAPSHOTS or value.domain is not domain
            or domain._batch_snapshot is not value or value._closed):
        raise TypeError("Basic beforeimage has no same issued original-domain custody")
    return value


def basic_learning_head_record(domain):
    """Closed checkpoint DATA; no publication, learning or restore permission."""
    domain = require_basic_domain(domain)
    domain._inventory(); domain._require_rng()
    head = domain._learning_head
    if type(head) is not tuple or not head or type(head[0]) is not int or not 0 <= head[0] < 1 << 53:
        raise BasicSourceIntegrityError("Basic local learning head has another exact sequence")
    pairs = tuple((name, owner._canonical_state) for name, owner in domain._owners.items())
    rng_sha = _rng_sha(domain._rng_state(),domain)
    if head[0] == 0:
        if head != (0, None): raise BasicSourceIntegrityError("Basic initial learning head changed")
    elif (len(head) != 3 or head[2] != rng_sha or len(head[1]) != len(pairs)
            or any(name != expected or state is not original
                for (name, state), (expected, original) in zip(head[1], pairs))):
        raise BasicSourceIntegrityError("Basic local head does not bind its actual canonical owner/RNG pairs")
    if domain._connected_rng_bank is not None:
        from .basic_connected_rng import basic_connected_rng_bank
        saved_rng_sha=_rng_sha(basic_connected_rng_bank(domain).root_state())
    else:saved_rng_sha=rng_sha
    return {"format": "omni-basic-learning-head", "version": 1, "sourceId": domain.source_id,
        "sequence": head[0], "rngSha256": saved_rng_sha,
        "owners": [{"name": name, "epoch": state[0], "streams": {key: digest.hex() for key, digest in state[1]}}
            for name, state in pairs]}


class _Proposal:
    def __init__(self, key, snapshot, step, tx):
        if key is not _KEY: raise TypeError("Basic child restoration has no public issuer")
        self.snapshot, self.step, self.tx, self.owner = snapshot, step, tx, tx._owner
        self.before, self.after = tx._before_state, tx._after_state
        self.before_bindings, self.after_bindings = tx._bindings, tx._after_bindings
        self.recorded = False
        _PROPOSALS.add(self)

    def record_local_pair(self):
        source = self.snapshot
        source._require_host()
        source._require_step_identity(self.step)
        if self not in _PROPOSALS or source._proposals.get(self.owner) is not self:
            raise RuntimeError("Basic local child has another enclosing beforeimage")
        tx = require_basic_group_update(self.tx, self.owner)
        if (not tx._pair_ready or self.owner._canonical_state is not self.after
                or tx._before_state is not self.before or tx._after_state is not self.after
                or self.owner._digests() != self.after[1]
                or tuple((name, _tensor_binding(value)) for name, value in self.owner._canonical()) != self.after_bindings):
            raise BasicSourceIntegrityError("Basic child did not reach its actual original/after publication pair")
        source._expected_states[self.owner] = self.after
        source._expected_bindings[self.owner] = self.after_bindings
        self.recorded = True
        return self


class _Restoration:
    """Same already-authorized partial write, not a fresh rollback grant."""
    def __init__(self, key, source):
        if key is not _KEY: raise TypeError("Basic restoration has no public issuer")
        self.source, self.target, self.owner_transition, self.rng_transition = source, None, None, False
        _RESTORES.add(self)

    def require(self):
        source = self.source
        if (self not in _RESTORES or source._restoration is not self or source._fate is not None
                or source.phase != "restoring" or source._closed):
            raise RuntimeError("Basic partial restoration lost its exact original actor")
        # Reconcile only a pre-recorded actual version/pointer transition whose
        # post-call ACK may have been interrupted. No counter is decremented.
        if self.target is not None:
            owner, key, target, before, digest = self.target
            current = _tensor_binding(target)
            if current[:-1] != before[:-1] or current[-1] not in (before[-1], before[-1] + 1):
                raise BasicSourceIntegrityError("Basic partial restoration changed its original target")
            if current[-1] == before[-1] + 1:
                if owner._digest(target) != digest:
                    raise BasicSourceIntegrityError("Basic interrupted version ACK has no restored original bytes")
                if not any(participant.note_restored_activity(owner,key,target,digest)
                        for participant in source._activity_participants()):
                    source._expected_bindings[owner] = tuple((name, current if name == key else binding)
                        for name, binding in source._expected_bindings[owner])
            self.target = None
        if self.owner_transition is not None:
            owner, before, after = self.owner_transition
            if owner._canonical_state is before:
                if owner._digests() != before[1]: raise BasicSourceIntegrityError("Basic interrupted restore head has another raw source")
                source._expected_states[owner] = before
                source._expected_bindings[owner] = tuple((name, _tensor_binding(value)) for name, value in owner._canonical())
                from .basic_parameter_diagnostics import acknowledge_basic_parameter_restoration
                acknowledge_basic_parameter_restoration(source,owner)
            elif owner._canonical_state is not after:
                raise BasicSourceIntegrityError("Basic interrupted restore head belongs to another writer")
            self.owner_transition = None
        if self.rng_transition:
            if source.domain._connected_rng_bank is not None:
                from .basic_connected_rng import reconcile_basic_connected_rng_install
                reconcile_basic_connected_rng_install(self)
            before = source._before_expected_rng
            after = source._rng_after
            if source.domain._expected_rng is not before and source.domain._expected_rng is not after:
                raise BasicSourceIntegrityError("Basic partial RNG restore has another actual frontier token")
            current = _rng_sha(source.domain._rng_state(),source.domain)
            allowed = {source._rng_binding[1]}
            if after is not None: allowed.add(source._rng_after_binding[1])
            if current not in allowed: raise BasicSourceIntegrityError("Basic partial RNG restore left its exact owned pair")
            if current == source._rng_binding[1] and source.domain._expected_rng is before:
                source._rng_after, source._rng_after_binding = None, None
        source._require_current(walk=True)


class _Publication:
    """Own RNG/head transition, issued BEFORE either publication can start."""
    def __init__(self, key, source, step, after):
        if key is not _KEY: raise TypeError("Basic local publication has no public issuer")
        self.source, self.step, self.token = source, step, source.source_token
        self.after = self.after_binding = self.after_sha = None
        self.head, self.closed, self.fence, self.phase = None, False, None, "preparing"
        self.before_head,self.before_token=source._before_head,source._before_expected_rng
        self.before_after,self.before_after_binding=None,None
        self.participant=source._publication_participant(step)
        if self.participant is not None:
            (self.before_head,self.before_token,self.before_after,self.before_after_binding)=self.participant.publication_before(step)
        self.before_sha=_rng_sha(self.before_token,source.domain)
        self.router_receipt=self.memory_receipt=self.growth_receipt=None
        _PUBLICATIONS.add(self)
        source._publication = self  # Strong source custody BEFORE the clone callback boundary.
        original_binding, original_sha = _tensor_binding(after), _rng_sha(after,source.domain)
        original = _Fence((after,)); original.enter()
        try:
            candidate = after.clone()
            if (_tensor_binding(after) != original_binding or _rng_sha(after,source.domain) != original_sha
                    or _rng_sha(candidate,source.domain) != original_sha or tuple(candidate.shape) != tuple(after.shape)):
                raise BasicSourceIntegrityError("Basic RNG candidate differs from its pre-clone original bytes")
        except BaseException as error:
            self.phase = "failed"
            error.retirement_owner = source
            raise
        finally: original.close()
        self.after, self.after_binding, self.after_sha = candidate, _tensor_binding(candidate), original_sha
        self.fence = _Fence((candidate,)); self.fence.enter()
        self.phase = "prepared"

    def require(self):
        source = self.source
        source._require_host(); source._identity()
        if (self not in _PUBLICATIONS or self.closed or source._publication is not self
                or source._step is not self.step or self.step.source_token is not self.token
                or self.phase == "prepared" and (_tensor_binding(self.after) != self.after_binding or _rng_sha(self.after,source.domain) != self.after_sha)):
            raise BasicSourceIntegrityError("Basic publication lost its original issued byte/RNG transition")

    def reconcile(self):
        self.require()
        source, domain = self.source, self.source.domain
        if source._restoration is not None:
            raise RuntimeError("Basic publication cannot replace its actual partial restoration")
        if self.phase in ("preparing", "failed"):
            if (domain._expected_rng is not self.before_token
                    or _rng_sha(domain._rng_state(),domain) != self.before_sha
                    or domain._learning_head is not self.before_head
                    or source._local_head is not(None if self.before_head is source._before_head else self.before_head)):
                raise BasicSourceIntegrityError("unprepared Basic publication changed its original private state")
            return False  # No RNG/head write was issued; enclosing rollback remains distinct.
        expected = domain._expected_rng
        if expected is not self.before_token and expected is not self.after:
            raise BasicSourceIntegrityError("Basic publication has another actual RNG frontier token")
        if domain._connected_rng_bank is not None:
            from .basic_connected_rng import reconcile_basic_connected_rng_install
            reconcile_basic_connected_rng_install(self)
        actual = _rng_sha(domain._rng_state(),domain)
        if actual == self.after_sha:
            # Genuine set_state readback (including the value-equivalent
            # no-draw case), not a caller's acknowledgement. Complete only
            # this already-issued frontier-token store after a lost ACK.
            source._rng_after, source._rng_after_binding = self.after, (self.after_binding, self.after_sha)
            domain._expected_rng = self.after
        elif actual == self.before_sha and expected is self.before_token:
            source._rng_after, source._rng_after_binding = self.before_after,self.before_after_binding
        else:
            raise BasicSourceIntegrityError("Basic private RNG publication has neither its original nor actual candidate state")
        if self.head is None:
            if (source._local_head is not(None if self.before_head is source._before_head else self.before_head)
                    or domain._learning_head is not self.before_head):
                raise BasicSourceIntegrityError("Basic publication has an unissued local head")
        elif domain._learning_head is self.head:
            source._local_head = self.head
            if source.phase != "detached": source.phase = "local-published"
            if self.participant is not None:
                receipt=(self.growth_receipt if self.participant is source._growth else
                    self.memory_receipt if self.participant is source._memory else self.router_receipt)
                self.participant.acknowledge_head(self,receipt)
        elif domain._learning_head is self.before_head and source.phase == "learning":
            # The marker store happened, but the actual head pointer did not.
            source._local_head = None if self.before_head is source._before_head else self.before_head
        else:
            raise BasicSourceIntegrityError("Basic head publication left its exact original/candidate pair")
        return source._rng_after is self.after

    def install_rng(self):
        if self.phase != "prepared": raise RuntimeError("Basic RNG candidate has no qualified original clone")
        if self.reconcile(): return
        source = self.source
        source._rng_after, source._rng_after_binding = self.after, (self.after_binding, self.after_sha)
        source.domain._install_rng_state(self.after,actor=self)
        source.domain._expected_rng = self.after
        self.reconcile()

    def publish_head(self, head):
        self.reconcile()
        if self.head is not None and self.head is not head:
            raise RuntimeError("Basic publication cannot select another preallocated local head")
        if self.participant is self.source._growth and self.participant is not None and self.growth_receipt is None:
            self.growth_receipt=self.participant.prepare_head(self,head)
        elif self.participant is self.source._memory and self.participant is not None and self.memory_receipt is None:
            self.memory_receipt=self.participant.prepare_head(self,head)
        elif self.participant is self.source._router and self.participant is not None and self.router_receipt is None:
            self.router_receipt=self.participant.prepare_head(self,head)
        self.head = head  # Private transition record exists BEFORE the marker/pointer writes.
        source = self.source
        source._local_head = head
        source.domain._learning_head = head
        self.reconcile()

    def close_router_prefix(self,receipt):
        source=self.source
        if source._router is None or self.participant is not source._router:raise TypeError("Basic publication has no actual router prefix lifetime")
        source._router.require_prefix(self,receipt)
        if self.closed:return
        if self.fence is not None:self.fence.close()
        if source.domain._connected_rng_bank is not None:
            from .basic_connected_rng import retire_basic_connected_rng_install
            retire_basic_connected_rng_install(self)
        self.closed=True

    def close_memory_prefix(self,receipt):
        source=self.source
        if source._memory is None or self.participant is not source._memory:
            raise TypeError("Basic publication has no actual memory prefix lifetime")
        source._memory.require_prefix(self,receipt)
        if self.closed:return
        if self.fence is not None:self.fence.close()
        if source.domain._connected_rng_bank is not None:
            from .basic_connected_rng import retire_basic_connected_rng_install
            retire_basic_connected_rng_install(self)
        self.closed=True

    def close_growth_prefix(self,receipt):
        source=self.source
        if source._growth is None or self.participant is not source._growth:
            raise TypeError("Basic publication has no actual same-Root growth prefix")
        source._growth.require_prefix(self,receipt)
        if self.closed:return
        if self.fence is not None:self.fence.close()
        if source.domain._connected_rng_bank is not None:
            from .basic_connected_rng import retire_basic_connected_rng_install
            retire_basic_connected_rng_install(self)
        self.closed=True

    def close_operation_prefix(self,operation):
        from .basic_learning import _current_brain_operation
        if(_current_brain_operation()is not operation or operation.snapshot is not self.source
                or operation.step is not self.step or self.source._local_head is not self.head
                or any(not tx._closed for tx,_token in self.step._proposals)):
            raise RuntimeError("Basic prefix has no actual same-operation completed child custody")
        self.source._require_current(verify_bytes=True)
        self.source._require_prefix_frontier()
        if self.closed:return
        if self.fence is not None:self.fence.close()
        if self.source.domain._connected_rng_bank is not None:
            from .basic_connected_rng import retire_basic_connected_rng_install
            retire_basic_connected_rng_install(self)
        self.closed=True

    def close(self):
        if self.closed: return
        self.require()
        if self.source._fate is None and self.source.phase != "restored":
            raise RuntimeError("Basic publication still owns its enclosing unsettled byte/RNG fate")
        if self.fence is not None: self.fence.close()
        if self.source.domain._connected_rng_bank is not None:
            from .basic_connected_rng import retire_basic_connected_rng_install
            retire_basic_connected_rng_install(self)
        self.closed = True


class _Retirement:
    """Cleanup ACK witness, never a neural or durable-root publication."""
    def __init__(self, key, source, step):
        if key is not _KEY: raise TypeError("Basic cleanup receipts have no public issuer")
        self.source, self.step, self.token = source, step, source.source_token
        _RETIREMENTS.add(self)


class BasicBatchSnapshot:
    def __init__(self, key, domain, outer_owner, namespace):
        if key is not _KEY: raise TypeError("Basic snapshots require the actual source capture issuer")
        self.domain, self.policy, self.pager = domain, domain.policy, domain.pager
        self.outer_owner, self.private_namespace = outer_owner, namespace
        self.source_token, self._thread = object(), threading.get_ident()
        self.owners = tuple(domain._owners.items())
        self._before_head, self._generator = domain._learning_head, domain._generator
        self._origin = (domain._root, domain._owners, domain._declarations, domain._nodes, self.pager._owners)
        self._before_expected_rng = domain._expected_rng
        self.rng_before, self._rng_binding = None, None
        self._states, self._metadata, self._expected_states, self._expected_bindings = {}, {}, {}, {}
        self._pins, self._fence, self._claims, self._proposals = {}, None, [], {}
        self._before_fence, self._image_records = None, ()
        self._lease, self._disk_lease, self._placed, self._disk = None, None, None, None
        self._disk_path, self._private_directory, self._file, self._file_witness = None, None, None, None
        self._disk_publication = None
        self._before, self._window, self._window_address = {}, None, None
        self._step, self._rng_after, self._local_head, self._fate = None, None, None, None
        self._step_owners = None
        self._rng_after_binding = None
        self._restoration = None
        self._publication = None
        self._retiring_step, self._retirement = None, None
        self._detach_step, self._detach_owners = None, set()
        self._pending_reserve, self._busy, self._closed = False, False, False
        self._pin_closing = False
        self._router = self._memory = self._growth = self._controls = self._regional_activity = self._prefix_receipt = self._host = None
        self.phase, self.storage_mode, self.byte_count = "capturing", "unallocated", 0
        _SNAPSHOTS.add(self); _CUSTODY.add(self)

    @classmethod
    def capture(cls, domain, *, outer_owner=None, reserve=None, disk_directory=None,
                disk_reserve=None, disk_allocate=None, disk_chunk_bytes=65536, include_all_uint8=True):
        del reserve, disk_reserve, disk_allocate, include_all_uint8
        from .basic_preview import require_basic_preview_write
        require_basic_preview_write(domain)
        if type(disk_chunk_bytes) is not int or disk_chunk_bytes < 8:
            raise ValueError("Basic snapshot needs a bounded positive transfer window")
        require_basic_domain(domain).require_ready()
        if domain._batch_snapshot is not None or domain._learning_step is not None:
            raise RuntimeError("Basic source already belongs to a real batch")
        from .basic_training_namespace import private_namespace_for_domain, require_basic_private_namespace
        namespace = private_namespace_for_domain(domain)
        if namespace is not None: require_basic_private_namespace(namespace, domain)
        if outer_owner is None:
            from .basic_outer_fate import basic_outer_owner_for_domain
            outer_owner = basic_outer_owner_for_domain(domain)
        if outer_owner is not None:
            from .basic_outer_fate import require_basic_outer_owner
            require_basic_outer_owner(outer_owner, domain)
            if namespace is not None: raise RuntimeError("a private Basic trial cannot borrow an original root fate")
        elif namespace is None:
            # Actual private constructor/inventory provenance, not a saved
            # coverage tuple or a caller's claimed matrix/table role.
            require_basic_component(domain)
        source = cls(_KEY, domain, outer_owner, namespace)
        domain._batch_snapshot, domain._phase = source, "basic-batch"
        try:
            from .basic_router_batch import prepare_router_batch
            prepare_router_batch(source)
            from .basic_substrate import prepare_basic_substrate_batch
            prepare_basic_substrate_batch(source)
            from .basic_brain_growth import prepare_basic_brain_growth_batch
            prepare_basic_brain_growth_batch(source)
            if domain._connected_rng_bank is not None:
                from .basic_connected_activity import prepare_basic_connected_activity_batch
                prepare_basic_connected_activity_batch(source)
            from .basic_native_factory import _COMPONENT_ORIGINS
            if _COMPONENT_ORIGINS.get(domain,(None,))[0]=="brain-v1":
                from .basic_control_batch import prepare_basic_control_batch
                prepare_basic_control_batch(source)
            from .basic_host_phase import prepare_basic_host_phase
            prepare_basic_host_phase(source)
            source._prepare(disk_directory)
            if outer_owner is not None: outer_owner.bind_snapshot(source)
            source.phase = "ready"
            return source
        except BaseException as error:
            source.phase = "capture-failed"
            error.retirement_owner = source
            raise

    def _activity_participants(self):
        # Closed actual family participants, never a callback/JSON registry.
        return tuple(value for value in (self._router,self._memory,self._growth,self._controls,self._regional_activity)if value is not None)

    def _current_owners(self):
        participants=self._activity_participants()
        expected=self.owners if not participants else participants[0].current_inventory()
        if any(value.current_inventory()!=expected for value in participants[1:]):
            raise BasicSourceIntegrityError("Basic router/memory participants disagree on actual owner frontier")
        return expected

    def _image_digest(self,owner,key):
        canonical=dict(self._states[owner][1])
        if key in canonical:return canonical[key]
        matches=[digest for participant in self._activity_participants()
            for actual,name,_alias,digest in participant.image_entries()if actual is owner and name==key]
        if len(matches)!=1:raise BasicSourceIntegrityError("Basic activity beforeimage has no unique original family source")
        return matches[0]

    def _require_prefix_frontier(self):
        receipt=self._prefix_receipt
        if receipt is None:
            if self._local_head is not None or self.domain._learning_head is not self._before_head:
                raise BasicSourceIntegrityError("Basic original frontier acquired an unissued local head")
            return
        from .basic_router_batch import BasicRouterTickReceipt,require_router_tick_receipt
        from .basic_substrate import BasicSubstrateReceipt,require_basic_substrate_receipt
        from .basic_brain_growth import BasicBrainGrowthReceipt,require_basic_brain_growth_receipt
        if type(receipt)is BasicRouterTickReceipt:require_router_tick_receipt(receipt,self)
        elif type(receipt)is BasicSubstrateReceipt:require_basic_substrate_receipt(receipt,self)
        elif type(receipt)is BasicBrainGrowthReceipt:require_basic_brain_growth_receipt(receipt,self)
        else:raise BasicSourceIntegrityError("Basic current frontier has no actual router/memory receipt")

    def _publication_participant(self,step):
        from .basic_brain_growth import current_basic_brain_growth_batch
        growth=current_basic_brain_growth_batch(step)
        if growth is not None:
            if growth is not self._growth:raise TypeError("Basic publication borrowed another actual growth Root participant")
            return growth
        from .basic_substrate import current_basic_substrate_batch
        memory=current_basic_substrate_batch(step)
        if memory is not None:
            if memory is not self._memory:
                from .basic_connected_memory import basic_connected_memory_batch_member
                if not basic_connected_memory_batch_member(self._memory,memory):
                    raise TypeError("Basic publication borrowed another actual memory batch")
            return self._memory
        return self._router if self._router is not None else self._memory

    @contextmanager
    def _activity_callback(self):
        with ExitStack()as callbacks:
            if self._host is not None:callbacks.enter_context(self._host.callback())
            for participant in self._activity_participants():callbacks.enter_context(participant.callback())
            yield

    def _reserve_ram(self, count, purpose):
        self._pending_reserve = self._busy = True
        try:
            with self._activity_callback():value = self.policy.reserve_ram(_safe_bytes(count), purpose)
            if type(value) is not _PolicyResourceLease or value._lease.ledger is not self.policy.shared_ledger or value._lease.kind != "ram":
                raise BasicSourceIntegrityError("Basic beforeimage did not receive its actual policy RAM lease")
            self._pending_reserve = False
            return value
        except BaseException as error:
            if _known_ram_refusal(error, self.policy): self._pending_reserve = False
            raise
        finally: self._busy = False

    def _prepare(self, disk_directory):
        domain = self.domain
        with self.pager._lock, ExitStack() as locks:
            for _name, owner in self.owners: locks.enter_context(owner._claim_lock)
            for _name, owner in self.owners:
                if (owner._closed or owner._phase != "idle" or owner._active_source is not None
                        or owner._active_update is not None or owner._load_source is not None or owner._closing_call):
                    raise RuntimeError("Basic beforeimage cannot replace an active owner")
                owner._phase = "basic-batch"; self._claims.append(owner)
                self._states[owner] = owner._canonical_state
                self._expected_states[owner] = owner._canonical_state
                self._metadata[owner] = owner._metadata()[:-2]
                self._expected_bindings[owner] = tuple((key, _tensor_binding(value)) for key, value in owner._canonical())
                self._pins[owner] = self.pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=self.policy)
        domain._require_rng()
        self.rng_before = domain._rng_state()
        self._rng_binding = _tensor_binding(self.rng_before), _rng_sha(self.rng_before,domain)
        self._expected_rng_binding = _tensor_binding(self._before_expected_rng)
        values = tuple(value for _name, owner in self.owners for _key, value in owner._canonical())
        self._fence = _Fence(values + (self.rng_before, self._before_expected_rng)); self._fence.enter()
        self._require_current(verify_bytes=True)
        payload = sum(value.numel() for value in values)+sum(value.byte_count for value in self._activity_participants())
        metadata = 262144 + len(self.owners) * 16384
        self.byte_count = payload + self.rng_before.numel()
        try:
            self._lease = self._reserve_ram(metadata + payload, "Basic complete compressed-byte/RNG beforeimage")
            payload_admitted = True
        except NeuralStateResourcePause:
            if self._pending_reserve: raise
            self._lease = self._reserve_ram(metadata, "Basic bounded disk-beforeimage transfer/control")
            payload_admitted = False
        self._require_current(verify_bytes=True)
        self._window = bytearray(_CHUNK)
        self._window_address = ctypes.addressof(ctypes.c_ubyte.from_buffer(self._window))
        _WINDOWS[self] = self._window, self._window_address
        # The successful actual admission branch, not a mutable lease status
        # label/caller preference, decides which payload may be allocated.
        if payload_admitted:
            with torch.no_grad():
                for _name, owner in self.owners:
                    self._before[owner] = tuple((key, value.clone()) for key, value in owner._canonical())
                for participant in self._activity_participants():participant.add_ram_images()
            self._image_records = tuple((owner, key, value, _tensor_binding(value),
                self._image_digest(owner,key))
                for owner, values in self._before.items() for key, value in values)
            self._verify_beforeimages()
            self._before_fence = _Fence(tuple(value for _owner, _key, value, _binding, _sha in self._image_records))
            self._before_fence.enter()
            self.storage_mode = "reserved-cpu-basic-uint8-beforeimage"
        else:
            size = _safe_bytes(self.byte_count + 65536 + len(values) * 512)
            with self._activity_callback():
                self._placed = self.policy.allocate_spill_file(size, "Basic complete packed beforeimage", ".packed-rollback")
            if self._placed is not None:
                self._disk_path = Path(self._placed.path)
            else:
                if self.policy.device_resources is not None:
                    raise NeuralStateResourcePause("Basic beforeimage awaits an enabled selected storage pool",
                        {"paused": True, "recoverable": True, "diskPressure": True})
                with self._activity_callback():self._disk_lease = self.policy.reserve_spill(size, "Basic complete packed beforeimage")
                base = Path(disk_directory) if disk_directory is not None else self.pager.directory.parent / "basic-batch-beforeimages"
                base.mkdir(parents=True, exist_ok=True)
                self._private_directory = Path(tempfile.mkdtemp(prefix="basic-packed-", dir=str(base)))
                self._disk_path = self._private_directory / "packed.safetensors"
            self._disk_publication = _begin_owned_tensor_publication(self._disk_path,
                private_directory=self._private_directory)
            self._require_current()
            entries, tensors = [], {"rng": self.rng_before}
            for participant in self._activity_participants():tensors.update(participant.disk_tensors())
            for index, (_name, owner) in enumerate(self.owners):
                names = []
                for key, value in owner._canonical():
                    alias = str(index) + "." + key; tensors[alias] = value; names.append((key, alias))
                entries.append((owner, names, 0))
            atomic_save_tensors_bounded(self._disk_path, tensors, chunk_bytes=_CHUNK,
                metadata={"format": "omni-packed-rollback", "representation": "basic-radix3-private-beforeimage"},
                spill_lease=self._placed if self._placed is not None else self._disk_lease,
                on_chunk=lambda *_args: self._require_current(), _publication=self._disk_publication)
            self._disk = BoundedPackedRollback(self._disk_path.parent, self._disk_path, entries,
                self.byte_count, chunk_bytes=_CHUNK, placed_lease=self._placed, _publication=self._disk_publication)
            descriptor = os.open(self._disk_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            try: self._file = os.fdopen(descriptor, "rb", buffering=0)
            except BaseException: os.close(descriptor); raise
            identity = _file_identity(os.fstat(self._file.fileno()))
            reader = BoundedTensorFile(self._disk_path, chunk_bytes=_CHUNK)
            expected = {"rng": (self.rng_before, bytes.fromhex(self._rng_binding[1]))}
            expected.update({str(index) + "." + key: (value, dict(self._states[owner][1])[key])
                for index, (_name, owner) in enumerate(self.owners) for key, value in owner._canonical()})
            for prefix,participant in(("router.",self._router),("memory.",self._memory),("controls.",self._controls),("regional_activity.",self._regional_activity)):
                if participant is not None:
                    expected.update({prefix+key:(alias,digest)
                        for _owner,key,_value,alias,_binding,digest in participant.images})
            if set(reader.specs) != set(expected): raise BasicSourceIntegrityError("Basic beforeimage file has another exact inventory")
            for key, (value, digest) in expected.items():
                spec = reader.specs[key]
                if spec.dtype != torch.uint8 or spec.shape != tuple(value.shape):
                    raise BasicSourceIntegrityError("Basic saved beforeimage has another exact byte geometry")
                self._file.seek(spec.offset); remaining, actual = spec.byte_count, hashlib.sha256()
                while remaining:
                    count = min(remaining, _CHUNK)
                    if self._file.readinto(memoryview(self._window)[:count]) != count:
                        raise BasicSourceIntegrityError("Basic beforeimage file is truncated")
                    actual.update(memoryview(self._window)[:count]); remaining -= count
                if actual.digest() != digest: raise BasicSourceIntegrityError("Basic saved beforeimage differs from its original canonical bytes")
            checksum = _file_sha(self._file, self._window)
            if (_file_identity(os.fstat(self._file.fileno())) != identity
                    or _file_identity(self._disk_path.stat(follow_symlinks=False)) != identity):
                raise BasicSourceIntegrityError("Basic beforeimage file changed during original-source verification")
            self._file_witness = identity, checksum
            self.storage_mode = "private-disk-basic-uint8-beforeimage"
        self._require_current(verify_bytes=True)

    def _identity(self, *, deep=False):
        require_basic_batch_snapshot(self, self.domain)
        if threading.get_ident() != self._thread:
            if deep: raise RuntimeError("complete Basic source verification belongs to the original host thread")
            from .basic_learning import current_basic_backward_binding
            from .basic_autograd import require_basic_backward_binding
            binding = require_basic_backward_binding(current_basic_backward_binding())
            if (self.phase != "learning" or self._step is None or binding.step is not self._step
                    or binding.source is not self.source_token or binding.owner_state is not self._expected_states.get(binding.owner)
                    or binding.owner._canonical_state is not binding.owner_state or self._step.phase != "collecting"
                    or self._step._admitting or self._step._closing or self._step._failed
                    or (self._proposals or self._local_head is not None or self._rng_after is not None)
                        and(self._router is None or not self._router.allow_projection_callback(binding))):
                raise RuntimeError("foreign Basic thread has no exact read-only unchanged-forward callback")
        if (self.policy is not self.domain.policy
                or self.pager is not self.domain.pager or self._generator is not self.domain._generator
                or any(current is not original for current, original in zip(
                    (self.domain._root, self.domain._owners, self.domain._declarations, self.domain._nodes, self.pager._owners), self._origin))):
            raise BasicSourceIntegrityError("Basic beforeimage lost its original complete domain binding")
        self.domain._require_origin()
        if self._window is not None:
            original = _WINDOWS.get(self)
            if (original is None or self._window is not original[0] or type(self._window) is not bytearray
                    or len(self._window) != _CHUNK or self._window_address != original[1]
                    or ctypes.addressof(ctypes.c_ubyte.from_buffer(self._window)) != original[1]):
                raise BasicSourceIntegrityError("Basic beforeimage lost its original bounded transfer allocation")
        if deep:
            self.domain._inventory()
            expected=self._current_owners()
            if tuple(self.domain._owners.items()) != expected:
                raise BasicSourceIntegrityError("Basic complete source owner inventory changed")

    def _require_host(self):
        if threading.get_ident() != self._thread:
            raise RuntimeError("Basic publication/restoration/retirement belongs to its original host thread")

    def _require_current(self, *, verify_bytes=False, walk=False):
        self._identity(deep=verify_bytes or walk)
        host=threading.get_ident()==self._thread
        owners=self._current_owners()
        for _name, owner in owners if verify_bytes or walk else ():
            pin = self._pins.get(owner)
            if pin is None: raise RuntimeError("Basic source has no original CPU residency receipt")
            # Residency survives this enclosing actor's authenticated native
            # writes. The public pin.require version fence remains unchanged.
            pin._registered()
            registered = self.pager._owners.get(owner)
            if (registered is None or not registered.loaded or registered.device is not None
                    or registered.name != owner.owner_id or owner._metadata()[:-2] != self._metadata[owner]
                    or owner._canonical_state is not self._expected_states[owner]
                    or tuple((key, _tensor_binding(value)) for key, value in owner._canonical()) != self._expected_bindings[owner]
                    or verify_bytes and owner._digests() != self._expected_states[owner][1]):
                raise BasicSourceIntegrityError("Basic beforeimage current source/known after-pair changed")
        # A foreign thread reached here ONLY through _identity's exact real
        # forward-issued backward binding + callback lock. Complete mutable
        # host/activity checks stay at host callback/publication boundaries;
        # this does not turn a worker into a Root mutation/readback actor.
        for participant in self._activity_participants()if host else ():
            if participant.closed:participant.require_cleanup_current(verify_bytes=verify_bytes)
            else:participant.require(verify_bytes=verify_bytes)
        if self._host is not None and host:
            if self._host.closed:self._host.require_cleanup_current(verify_bytes=verify_bytes)
            else:self._host.require(verify_bytes=verify_bytes)
        if self.rng_before is not None:
            if (_tensor_binding(self.rng_before) != self._rng_binding[0]
                    or _tensor_binding(self._before_expected_rng) != self._expected_rng_binding
                    or verify_bytes and (_rng_sha(self.rng_before,self.domain) != self._rng_binding[1]
                        or _rng_sha(self._before_expected_rng,self.domain) != self._rng_binding[1])):
                raise BasicSourceIntegrityError("Basic original RNG beforeimage changed")
            expected = self.rng_before if self._rng_after is None else self._rng_after
            expected_token = self._before_expected_rng if self._rng_after is None else self._rng_after
            if self.domain._expected_rng is not expected_token:
                raise BasicSourceIntegrityError("Basic original private RNG frontier token changed")
            if self._rng_after is not None and _tensor_binding(self._rng_after) != self._rng_after_binding[0]:
                raise BasicSourceIntegrityError("Basic private RNG afterimage storage changed")
            if verify_bytes and (_rng_sha(self.domain._rng_state(),self.domain) != _rng_sha(expected,self.domain)
                    or self._rng_after is not None and _rng_sha(self._rng_after,self.domain) != self._rng_after_binding[1]):
                raise BasicSourceIntegrityError("Basic current owned RNG is outside its original/after pair")

    def _verify_beforeimages(self):
        for owner, key, value, binding, digest in self._image_records:
            if (dict(self._before.get(owner, ())).get(key) is not value or _tensor_binding(value) != binding
                    or owner._digest(value) != digest):
                raise BasicSourceIntegrityError("Basic original byte beforeimage changed")

    def _require_step_identity(self, step):
        from .basic_learning import require_basic_learning_step
        require_basic_learning_step(step)
        self._identity()
        if (self._step is not step or step.snapshot is not self or step.source_token is not self.source_token
                or step.domain is not self.domain or step.policy is not self.policy or step.pager is not self.pager
                or step.owners is not self._step_owners):
            raise RuntimeError("Basic step has another actual enclosing beforeimage")

    def bind_step(self, step):
        self._require_host()
        if self._busy or self._fate is not None or self.phase not in ("ready", "restored"):
            raise RuntimeError("Basic beforeimage cannot replace an unresolved step")
        if self._step is not None and not self._step._closed: raise RuntimeError("Basic source still has a live old step")
        if tuple(step.owners.items()) != self.owners: raise RuntimeError("Basic step has another original owner closure")
        self._step, self._step_owners = step, step.owners
        self._detach_step, self._detach_owners = None, set()
        self._require_step_identity(step); self._require_current(verify_bytes=True)
        for _name, owner in self.owners:
            with owner._claim_lock:
                if owner._phase != "basic-batch": raise RuntimeError("Basic source lost its exclusive batch claim")
                owner._basic_learning_step, owner._phase = step, "basic-learning"
        self.phase = "learning"

    def require_step(self, step, *, verify_bytes=False):
        self._require_step_identity(step); self._require_current(verify_bytes=verify_bytes)
        owners=self._current_owners()
        if verify_bytes and tuple(step.owners.items()) != owners:
            raise BasicSourceIntegrityError("Basic step changed its complete original owner mapping")
        return self

    def require_original(self, step, *, verify_bytes=False):
        self.require_step(step, verify_bytes=verify_bytes)
        if self._activity_participants():
            for participant in self._activity_participants():participant.require_original(step)
            self._require_prefix_frontier()
            return self
        if (self._local_head is not None or self._rng_after is not None or self.domain._learning_head is not self._before_head
                or self._proposals):
            raise RuntimeError("Basic causal work no longer owns its unchanged forward state")
        return self

    def authorize_proposal(self, step, tx):
        self._require_host()
        self.require_step(step)
        require_basic_group_update(tx, tx._owner)
        owner = tx._owner
        if (step.phase != "applying" or step._admitting or owner not in self._expected_states or owner in self._proposals
                or tx._before_state is not self._expected_states[owner] or tx._bindings != self._expected_bindings[owner]):
            raise RuntimeError("Basic group publication has no original single-owner batch beforeimage")
        tx.validate()
        proposal = _Proposal(_KEY, self, step, tx)
        self._proposals[owner] = proposal
        return proposal

    def install_rng_after(self, step, state):
        self._require_host()
        if self._publication is not None: self._publication.reconcile()
        self.require_step(step)
        if step.phase != "applying" or any(not proposal.recorded for proposal in self._proposals.values()):
            raise RuntimeError("Basic RNG cannot overtake an unrecorded canonical child")
        _rng_sha(state,self.domain)
        if not torch.equal(state, step.trial_rng_state()):
            raise BasicSourceIntegrityError("Basic RNG afterimage is not the actual owned trial frontier")
        if self._publication is None:
            self._publication = _Publication(_KEY, self, step, state)
        elif self._publication.phase != "prepared":
            raise RuntimeError("Basic failed original RNG candidate requires its enclosing rollback, not reselection")
        elif not torch.equal(self._publication.after, state):
            raise BasicSourceIntegrityError("Basic original RNG candidate changed")
        if not torch.equal(self._publication.after, step.trial_rng_state()):
            raise BasicSourceIntegrityError("Basic actual trial RNG changed while its original candidate was cloned")
        self._publication.install_rng()
        self._require_current(verify_bytes=True)

    def publish_local(self, step, head):
        self._require_host()
        if self._publication is not None: self._publication.reconcile()
        self.require_step(step, verify_bytes=True)
        owners=self._current_owners()
        pairs = tuple((name, owner._canonical_state) for name, owner in owners)
        before=self._before_head if self._publication is None else self._publication.before_head
        if (self._rng_after is None or type(head) is not tuple or len(head) != 3
                or type(head[0]) is not int or head[0] != before[0] + 1
                or head[1] != pairs or any(state is not original for (_name, state), (_other, original) in zip(head[1], pairs))
                or head[2] != _rng_sha(self._rng_after,self.domain)):
            raise BasicSourceIntegrityError("Basic local head does not bind its actual complete byte/RNG pair")
        if self._local_head is not None and(not self._activity_participants()or self._local_head is head):
            if head is not self._local_head or self.domain._learning_head is not head: raise RuntimeError("Basic local head cannot be republished")
            return head
        if self.domain._learning_head is not before: raise BasicSourceIntegrityError("Basic original/private predecessor head changed")
        if self._publication is None: raise RuntimeError("Basic local head has no issued RNG publication")
        self._publication.publish_head(head)  # ONE local pointer, never a durable root receipt.
        return head

    def _reconcile_children(self):
        # ALL prepared children own lexical fences, not just those whose
        # authorization returned successfully. Resolve the actual step list
        # in reverse creation order; a missing Root token never grants undo
        # authority for a locally committed child.
        children = () if self._step is None else tuple(self._step._proposals)
        seen = set()
        for tx, returned in reversed(children):
            owner = tx._owner
            require_basic_group_update(tx, owner)
            proposal = self._proposals.get(owner)
            before=self._expected_states.get(owner)if proposal is None else proposal.before
            if (owner not in self._states or tx._basic_parent is not self._step or id(tx) in seen
                    or tx._before_state is not before):
                raise BasicSourceIntegrityError("Basic cleanup has a foreign/duplicate prepared child")
            seen.add(id(tx))
            if proposal is not None:
                if proposal.tx is not tx or proposal.snapshot is not self or returned not in (None, proposal):
                    raise BasicSourceIntegrityError("Basic child changed its original enclosing authorization")
            elif returned is not None or tx._pair_ready or tx._fate == "committed":
                raise RuntimeError("Basic locally committed child has no actual pre-issued Root proposal")
            elif before is not self._expected_states[owner]:
                raise BasicSourceIntegrityError("Basic uncommitted child has another recorded current frontier")
            if proposal is not None and owner._canonical_state is proposal.after and tx._pair_ready:
                if not proposal.recorded: proposal.record_local_pair()
                tx.close()  # The enclosing actor, not child staging, now owns rollback bytes.
            elif owner._active_update is tx:
                if (owner._canonical_state is not before or tx._fate == "committed"):
                    raise BasicSourceIntegrityError("Basic uncommitted cleanup has another canonical source")
                if tx._phase in ("preparing", "prepared") and owner._digests() != before[1]:
                    raise BasicSourceIntegrityError("Basic prepared child changed bytes before its publication")
                if tx._phase != "preparing":
                    tx.rollback()  # Only its own still-uncommitted partial union.
                tx.close()
                if owner._canonical_state is not before or owner._digests() != before[1]:
                    raise BasicSourceIntegrityError("Basic partial child did not restore its original pair")
                self._expected_bindings[owner] = tuple((key, _tensor_binding(value)) for key, value in owner._canonical())
            elif not tx._closed:
                raise RuntimeError("Basic child lost its original active claim before cleanup")
        if any(id(proposal.tx) not in seen for proposal in self._proposals.values()):
            raise RuntimeError("Basic Root proposal is missing from its actual source step custody")

    def _require_disk(self):
        if self._file is None or self._file.closed or self._file_witness is None:
            raise RuntimeError("Basic disk beforeimage has no original held descriptor")
        identity, digest = self._file_witness
        if (not stat.S_ISREG(os.fstat(self._file.fileno()).st_mode)
                or _file_identity(os.fstat(self._file.fileno())) != identity
                or _file_identity(self._disk_path.stat(follow_symlinks=False)) != identity
                or _file_sha(self._file, self._window) != digest):
            raise BasicSourceIntegrityError("Basic immutable byte beforeimage changed")

    def restore_step(self, step):
        self._require_step_identity(step)
        return self.restore()

    def restore(self):
        self._require_host()
        self._identity()
        if self._busy or self._pending_reserve or self._fate == "accepted":
            raise RuntimeError("Basic restoration has no unsettled original batch authority")
        if self._publication is not None and self._restoration is None:
            if self._publication.closed:self._require_prefix_frontier()
            else:self._publication.reconcile()
        if self.outer_owner is not None:
            fate = self.outer_owner.reconcile_publication()
            if fate is not None: raise RuntimeError("the real Basic root committed; it cannot be Stop-undone")
        if self.phase == "restored" and self._restoration is None:
            self._require_current(verify_bytes=True)
            return
        if (self._activity_participants()or self._host is not None)and self._restoration is None:
            self._reconcile_children()
            self.phase="restoring";self._restoration=_Restoration(_KEY,self)
            for participant in self._activity_participants():participant.abort_partial_appends(self._restoration)
        if self._restoration is None:
            self._reconcile_children(); self._require_current(verify_bytes=True)
            self._verify_beforeimages()
            if (self._rng_after is None and self._local_head is None
                    and all(self._expected_states[owner] is self._states[owner] for _name, owner in self.owners)
                    and all(participant.is_original()for participant in self._activity_participants())):
                if self._router is not None and self._router.pending is not None:
                    self.phase="restoring";self._restoration=_Restoration(_KEY,self)
                    self._router.finish_restore(self._restoration);self._restoration=None
                self._proposals.clear(); self.phase = "restored"
                return
            if self._disk is not None: self._require_disk()
            self.phase = "restoring"
            self._restoration = _Restoration(_KEY, self)
        else:
            self._restoration.require()
            self._verify_beforeimages()
        self._busy = True
        try:
            for participant in self._activity_participants():participant.abort_partial_appends(self._restoration)
            reader = None
            if self._disk is not None:
                self._require_disk(); reader = BoundedTensorFile(self._disk_path, chunk_bytes=_CHUNK)
            with self.pager._lock:
                for index, (_name, owner) in enumerate(self.owners):
                    values = dict(owner._canonical())
                    for key, target in values.items():
                        self._restoration.target = (owner, key, target, _tensor_binding(target), dict(self._states[owner][1])[key])
                        if reader is None:
                            before = dict(self._before[owner])[key]
                            chunks = ((start, bytes(owner._read_bytes(before, start, min(_CHUNK, before.numel() - start))))
                                for start in range(0, before.numel(), _CHUNK))
                        else:
                            spec = reader.specs[str(index) + "." + key]
                            if spec.dtype != torch.uint8 or spec.shape != tuple(target.shape):
                                raise BasicSourceIntegrityError("Basic beforeimage target geometry changed")
                            def disk_chunks(spec=spec):
                                self._file.seek(spec.offset)
                                for start in range(0, spec.byte_count, _CHUNK):
                                    count = min(_CHUNK, spec.byte_count - start)
                                    if self._file.readinto(memoryview(self._window)[:count]) != count:
                                        raise BasicSourceIntegrityError("Basic beforeimage truncated during exact restore")
                                    yield start, bytes(memoryview(self._window)[:count])
                            chunks = disk_chunks()
                        for start, block in chunks:
                            ctypes.memmove(target.data_ptr() + start, block, len(block))
                        increment_version(target)
                        self._expected_bindings[owner] = tuple((name, _tensor_binding(target) if name == key else binding)
                            for name, binding in self._expected_bindings[owner])
                        self._restoration.target = None
                    if owner._digests() != self._states[owner][1]:
                        raise BasicSourceIntegrityError("Basic restored canonical bytes failed original raw readback")
                    self._restoration.owner_transition = owner, self._states[owner], self._expected_states[owner]
                    owner._canonical_state = self._states[owner]
                    self._expected_states[owner] = self._states[owner]
                    self._expected_bindings[owner] = tuple((key, _tensor_binding(value)) for key, value in owner._canonical())
                    from .basic_parameter_diagnostics import acknowledge_basic_parameter_restoration
                    acknowledge_basic_parameter_restoration(self,owner)
                    self._restoration.owner_transition = None
            if self._host is not None:self._host.restore(self._restoration)
            for participant in self._activity_participants():participant.restore_activity(reader)
            for participant in self._activity_participants():participant.restore_appended(self._restoration)
            if self._disk is not None: self._require_disk()
            self._restoration.rng_transition = True
            self.domain._install_rng_state(self.rng_before,actor=self._restoration)
            self.domain._expected_rng = self._before_expected_rng
            self._rng_after, self._rng_after_binding, self._local_head = None, None, None
            self.domain._learning_head = self._before_head
            self._prefix_receipt=None
            self._require_current(verify_bytes=True)
            self._proposals.clear()
            for participant in self._activity_participants():participant.finish_restore(self._restoration)
            if self._step is not None and self._step._slow_subphase is not None:
                from .basic_slow_subphase import retire_basic_slow_root_old
                retire_basic_slow_root_old(self,self._restoration)
            if self.domain._connected_rng_bank is not None:
                from .basic_connected_rng import retire_basic_connected_rng_install
                retire_basic_connected_rng_install(self._restoration)
            self._restoration = None
            self.phase = "restored"
            if self._publication is not None:
                self._publication.close(); self._publication = None
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._busy = False

    def _accept_local(self, step):
        self._require_host()
        self.require_step(step, verify_bytes=True)
        if step.phase != "published" or self._local_head is None or self.domain._learning_head is not self._local_head:
            raise RuntimeError("Basic local disposal has no actual completed local byte/RNG head")
        self._fate, self.phase = "accepted", "accepted"

    def accept_component(self, step):
        if self.outer_owner is not None or self.private_namespace is not None:
            raise RuntimeError("component disposal cannot accept a whole-brain/private/root fate")
        require_basic_component(self.domain)
        self._accept_local(step)

    def accept_private_trial(self, step, namespace):
        from .basic_training_namespace import require_basic_private_namespace
        if self.outer_owner is not None or self.private_namespace is not namespace:
            raise RuntimeError("private trial disposal cannot accept original/root state")
        require_basic_private_namespace(namespace, self.domain)
        self._accept_local(step)

    def accept(self, fate):
        self._require_host()
        from .basic_outer_fate import require_basic_outer_fate
        require_basic_outer_fate(fate, self)
        self._require_current(verify_bytes=True)
        self._fate, self.phase = "accepted", "accepted"

    def require_journal_retirement(self, step):
        self.require_step(step)
        if (step.phase not in ("published", "restoring", "closing")
                or self.phase not in ("local-published", "restored", "accepted")
                    and not (self.phase == "closing" and self._retiring_step is step and self._fate is not None)
                or any(owner._active_source is not None or owner._active_update is not None for _name, owner in self._current_owners())):
            raise RuntimeError("Basic journal cannot discard an unresolved computation/publication")

    def detach_step(self, step):
        self._require_host()
        step.require_snapshot_retirement(self)
        if self.outer_owner is None: raise RuntimeError("only a real root owner can retain a detached Basic batch")
        owners=self._current_owners()
        if (self._detach_step is step and len(self._detach_owners) == len(owners)
                and all(owner.__dict__.get("_basic_learning_step") is None and owner._phase == "basic-batch"
                    for _name, owner in owners)):
            self.phase = "detached" if self._local_head is not None else "restored"
            return
        self.require_journal_retirement(step)
        if self._detach_step not in (None, step): raise RuntimeError("Basic batch has another actual detaching step")
        self._detach_step = step
        for _name, owner in owners:
            with owner._claim_lock:
                current = owner.__dict__.get("_basic_learning_step")
                if current is not step and not (owner in self._detach_owners and current is None):
                    raise RuntimeError("Basic detached a foreign step")
                self._detach_owners.add(owner)  # Own metadata transition exists BEFORE marker removal.
                owner.__dict__.pop("_basic_learning_step", None); owner._phase = "basic-batch"
        self.phase = "detached" if self._local_head is not None else "restored"

    def _finish_retirement_point(self):
        receipt = self._retirement
        if (receipt is None or receipt not in _RETIREMENTS or receipt.source is not self
                or receipt.token is not self.source_token or self.domain._batch_snapshot is not None): return False
        self.domain._phase = "ready"
        self._window, self._window_address = None, None
        _WINDOWS.pop(self, None)
        self._closed, self.phase = True, "closed"
        _CUSTODY.discard(self)
        return True

    def close_for_step(self, step):
        self._require_host()
        if self._closed:
            receipt = self._retirement
            if (receipt not in _RETIREMENTS or receipt.source is not self or receipt.step is not step
                    or receipt.token is not self.source_token):
                raise RuntimeError("Basic closed snapshot belongs to another actual retirement context")
            return
        step.require_snapshot_retirement(self)
        self._close(retiring_step=step)

    def close(self):
        self._require_host()
        if self._closed: return
        self._close()

    def _close(self, *, retiring_step=None):
        if self._finish_retirement_point(): return
        self._identity()
        if self._step is not None and not self._step._closed:
            if retiring_step is not self._step:
                raise RuntimeError("live Basic step still owns snapshot retirement")
            retiring_step.require_snapshot_retirement(self)
        if self._retiring_step is not None and self._retiring_step is not retiring_step:
            raise RuntimeError("Basic cleanup belongs to its original actual final-step context")
        if self._busy or self._pending_reserve: raise BasicOwnerCleanupPending(self, RuntimeError("Basic beforeimage admission/cleanup remains unresolved"))
        if self._fate is None:
            if self.phase == "restored": self._fate = "aborted"
            elif self._step is None and self.phase in ("capturing", "capture-failed"):
                self._require_current(verify_bytes=True); self._fate = "aborted"
            else: raise BasicOwnerCleanupPending(self, RuntimeError("Basic beforeimages await their actual enclosing fate"))
        if not self._pin_closing: self._require_current(verify_bytes=True)
        self._retiring_step = retiring_step
        self._busy = True
        try:
            self.phase = "closing"
            if self._publication is not None:
                self._publication.close(); self._publication = None
            if self._before_fence is not None: self._before_fence.close(); self._before_fence = None
            for participant in reversed(self._activity_participants()):participant.close()
            if self._host is not None:self._host.close()
            self._before.clear()
            self._image_records = ()
            if self._file is not None: self._file.close(); self._file = None
            if self._disk is not None:
                self._disk.close(); self._disk = None
                self._disk_publication = None
                self._placed = None  # Its genuine file-retirement owner ACKed.
            elif self._disk_publication is not None:
                self._disk_publication.close()
                if self._placed is not None:
                    self._placed.backing_closed(); self._placed.release(); self._placed = None
                self._disk_publication = None
            if self._disk_lease is not None:
                self._disk_lease.backing_closed(); self._disk_lease.release(); self._disk_lease = None
            if self._lease is not None:
                self._lease.release(); self._lease = None
            if not self._pin_closing: self._require_current(verify_bytes=True)
            self._pin_closing = True  # Only receipt/fence retirement remains; no new source grant.
            for pin in self._pins.values(): pin.close()
            self._pins.clear()
            if self._fence is not None: self._fence.close(); self._fence = None
            for owner in self._claims:
                with owner._claim_lock:
                    bound = owner.__dict__.get("_basic_learning_step")
                    if bound is not None and bound is not self._step: raise RuntimeError("Basic cleanup refuses a foreign learning claim")
                    owner.__dict__.pop("_basic_learning_step", None); owner._phase = "idle"
            self._claims.clear()
            self._retirement = _Retirement(_KEY, self, retiring_step)
            self.domain._batch_snapshot = None  # Actual final cleanup point; remaining ACK stores may be retried.
            self._finish_retirement_point()
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._busy = False

    def retry_cleanup(self): self.close()


def prepare_basic_outer_owner(brain, domain):
    from .basic_outer_fate import prepare_basic_outer_owner as prepare
    return prepare(brain, domain)


def basic_outer_owner_for_brain(brain):
    from .basic_outer_fate import basic_outer_owner_for_brain as lookup
    return lookup(brain)


__all__ = ["BasicBatchSnapshot", "require_basic_batch_snapshot", "basic_learning_head_record", "prepare_basic_outer_owner", "basic_outer_owner_for_brain"]
