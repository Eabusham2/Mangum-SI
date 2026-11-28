"""Typed causal Basic learner adapter over the existing packed journal.

This is a distinct packed-only rule, not BitNet floating-master training or a
quality claim. The actual domain owns RNG; process RNG is never read/reset or
committed here. Full brain use additionally requires the real complete factory
and outer owner: matrix-component coverage cannot issue that authority.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
import ctypes
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
from typing import NamedTuple
import uuid
import weakref

import torch

from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain
from .basic_packed_owner import BasicPackedOwner, BasicOwnerCleanupPending, BasicSourceIntegrityError, _Fence, _BasicOutputStorage
from .basic_packed_owner import _safe_bytes
from .basic_group_update import BasicGroupReplacement, prepare_basic_learning_group_update
from .basic_ternary_layout import group_bit_span
from .packed_collective_hooks import packed_derivative_sink
from .training_randomness import _RANDOM, learning_rand
from .offload import NeuralStateResourcePause


_KEY = object()
_STEPS, _ACCESS, _CUSTODY = weakref.WeakSet(), weakref.WeakSet(), set()
_PROPOSALS = weakref.WeakSet()
_WINDOWS = weakref.WeakKeyDictionary()
_TRIAL_GENERATORS = weakref.WeakKeyDictionary()
_WHOLE_SCOPES = weakref.WeakKeyDictionary()
_ACTIVE = ContextVar("omni_actual_basic_learning_step", default=None)
_CALLBACK = ContextVar("omni_actual_basic_learning_callback", default=None)
_REQUEST = ContextVar("omni_actual_basic_learning_request", default=None)
_REQUEST_BINDINGS = {}
_RETIREMENT = ContextVar("omni_actual_basic_final_snapshot_retirement", default=None)
_WHOLE_ACTIVE = ContextVar("omni_actual_basic_whole_rng_verifier", default=None)
_BRAIN_OPERATION = ContextVar("omni_actual_basic_brain_operation", default=None)
_OPERATIONS=weakref.WeakKeyDictionary()
_OPERATION_CUSTODY=set()
_INPUT_RETIREMENT=ContextVar("omni_actual_basic_completed_derivative_input_retirement",default=None)
_SESSION=ContextVar("omni_actual_basic_operation_session",default=None)
_SESSIONS=weakref.WeakKeyDictionary()
_SESSION_CUSTODY=set()
_OPERATION_RETIRED,_SESSION_RETIRED=weakref.WeakSet(),weakref.WeakSet()
_OPERATIONAL_READS=weakref.WeakKeyDictionary()
_CLIPPED_DERIVATIVES=weakref.WeakKeyDictionary()
_SLOW_FRONTIERS=weakref.WeakKeyDictionary()
_SLOW_FRONTIER_ORIGINS=weakref.WeakKeyDictionary()
_SLOW_INVERSE_ACKS=weakref.WeakKeyDictionary()
_SLOW_CLOSED_FRONTIERS=weakref.WeakKeyDictionary()
_SLOW_INVERSE_SOURCE=ContextVar("omni_actual_basic_slow_inverse_source",default=None)
_GROWTH_RESOURCES, _GROWTH_RESOURCE_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_GROWTH_RESOURCE_STATE = weakref.WeakKeyDictionary()
_GROWTH_RESOURCE_READY, _GROWTH_RESOURCE_CLOSED = weakref.WeakSet(), weakref.WeakSet()
_INITIAL_RESOURCE_OWNERS, _ADDED_RESOURCE_OWNERS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_JOURNAL_ORIGINS, _JOURNAL_BACKINGS, _JOURNAL_TRANSITIONS = (weakref.WeakKeyDictionary() for _ in range(3))
_JOURNAL_CLOSED = weakref.WeakSet()
_RESOURCE_RETIREMENT=ContextVar("omni_actual_basic_resource_retirement",default=None)
_PARAMETER_PARTITIONS = weakref.WeakKeyDictionary()
_DEFAULT_PARAMETER_PARTITIONS = weakref.WeakSet()
_ORDINARY_NAP_FROZEN = weakref.WeakKeyDictionary()
_CAPTURE_ONLY_STEPS = weakref.WeakSet()
_NAP_RESETS = weakref.WeakKeyDictionary()
_NAP_APPEND_RESOURCES = weakref.WeakSet()


class _ParameterPartition(NamedTuple):
    """Actual one-wave owner identities, never saved DATA or a model grant."""
    domain: object
    snapshot: object
    source_token: object
    owner_dictionary: object
    owners: tuple
    writable: frozenset
    frozen_states: tuple


class _BasicSlowFrontier:
    """Privately retained current-prefix DATA; original Root S0 is untouched."""
    pass


class _BasicSlowFrontierOrigin(NamedTuple):
    frontier: object
    actor: object
    step: object
    snapshot: object
    token: object
    s0: tuple
    owners: tuple
    states: tuple
    metadata: tuple
    head: object
    rng: object
    rng_binding: tuple
    rng_sha: str


def capture_basic_slow_frontier(actor):
    from .basic_slow_subphase import require_basic_slow_capture
    from .basic_packed_owner import _tensor_binding
    source,step=actor.snapshot,actor.step
    require_basic_slow_capture(actor,source)
    if actor in _SLOW_FRONTIERS:raise RuntimeError("Basic slow frontier cannot be recaptured/rebased")
    frontier=_BasicSlowFrontier()
    frontier.actor,frontier.step,frontier.snapshot=weakref.ref(actor),weakref.ref(step),weakref.ref(source)
    frontier.token=source.source_token
    frontier.s0=(source._before_head,source.rng_before,source._before_expected_rng,source._origin)
    frontier.rng=frontier.rng_binding=frontier.rng_sha=None
    frontier.owners,frontier.states,frontier.metadata=(),(),()
    frontier.head,frontier.inverse_head,frontier.inverse_receipt=None,None,None
    frontier.ready,frontier.restored=False,False
    _SLOW_FRONTIERS[actor]=frontier;actor.frontier=frontier # BEFORE any fallible fill.
    actor.operation.require();source.require_original(step,verify_bytes=True)
    if(step.phase!="collecting"or step._bindings or step._proposals or source._proposals
            or source._publication is not None or actor.operation.trainer
            or actor.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0]):
        raise RuntimeError("Basic slow capture must precede all slow work at a completed real prefix")
    frontier.owners=source._current_owners()
    if frontier.owners!=actor.owners:raise BasicSourceIntegrityError("Basic slow entry has another actual owner frontier")
    frontier.states=tuple((name,owner,owner._canonical_state)for name,owner in frontier.owners)
    frontier.metadata=tuple((owner,owner._metadata()[:-2])for _name,owner in frontier.owners)
    frontier.head=actor.domain._learning_head
    # The actor has already admitted this bounded metadata/RNG payload. No
    # model/weight copy or additional generator is constructed here.
    if actor.admission is None or actor.admission.lease is None or actor.admission.policy is not step.policy:
        raise RuntimeError("Basic slow RNG capture lacks its actual held metadata admission")
    frontier.rng=step.trial_rng_state()
    frontier.rng_binding=_tensor_binding(frontier.rng)
    frontier.rng_sha=hashlib.sha256(frontier.rng.numpy().tobytes()).hexdigest()
    maximum=65536
    if actor.domain._connected_rng_bank is not None:
        from .basic_connected_rng import basic_connected_rng_bank
        maximum=sum(basic_connected_rng_bank(actor.domain).extents)
    if (frontier.rng.dtype!=torch.uint8 or frontier.rng.device.type!="cpu"or frontier.rng.ndim!=1
            or not 0<frontier.rng.numel()<=maximum):
        raise BasicSourceIntegrityError("Basic slow frontier has another bounded private RNG representation")
    source.require_original(step,verify_bytes=True)
    _SLOW_FRONTIER_ORIGINS[actor]=_BasicSlowFrontierOrigin(frontier,frontier.actor,frontier.step,
        frontier.snapshot,frontier.token,frontier.s0,frontier.owners,frontier.states,frontier.metadata,
        frontier.head,frontier.rng,frontier.rng_binding,frontier.rng_sha)
    frontier.ready=True
    return frontier


def _require_slow_frontier(actor):
    from .basic_slow_subphase import require_basic_slow_subphase
    from .basic_packed_owner import _tensor_binding
    require_basic_slow_subphase(actor,step=actor.step,snapshot=actor.snapshot)
    frontier=_SLOW_FRONTIERS.get(actor)
    origin=_SLOW_FRONTIER_ORIGINS.get(actor)
    source=actor.snapshot
    if(frontier is None or origin is None or origin.frontier is not frontier or actor.frontier is not frontier
            or origin.actor()is not actor or origin.step()is not actor.step or origin.snapshot()is not source
            or frontier.actor is not origin.actor or frontier.step is not origin.step or frontier.snapshot is not origin.snapshot
            or frontier.token is not origin.token or origin.token is not source.source_token or not frontier.ready
            or any(actual is not expected for actual,expected in zip(
                (frontier.s0,frontier.owners,frontier.states,frontier.metadata,frontier.head,frontier.rng,
                    frontier.rng_binding,frontier.rng_sha),
                (origin.s0,origin.owners,origin.states,origin.metadata,origin.head,origin.rng,origin.rng_binding,origin.rng_sha)))
            or any(actual is not expected for actual,expected in zip(
                (source._before_head,source.rng_before,source._before_expected_rng,source._origin),origin.s0))
            or _tensor_binding(origin.rng)!=origin.rng_binding
            or hashlib.sha256(origin.rng.numpy().tobytes()).hexdigest()!=origin.rng_sha):
        raise BasicSourceIntegrityError("Basic slow frontier lost its original Root S0/entry RNG witness")
    return frontier


def accept_basic_slow_frontier(actor):
    from .basic_slow_subphase import require_basic_slow_accept
    require_basic_slow_accept(actor,actor.snapshot)
    _require_slow_frontier(actor)
    actor.operation.require();actor.snapshot.require_original(actor.step,verify_bytes=True)
    if actor.step.phase!="collecting"or actor.step._proposals or actor.snapshot._publication is not None:
        raise RuntimeError("Basic slow acceptance still owns an unfinished local prefix")


def restore_basic_slow_frontier(actor):
    """Real inverse CAS/new local head, never a rewind of published receipts."""
    from .basic_slow_subphase import require_basic_slow_restore,require_basic_slow_proposal
    require_basic_slow_restore(actor,actor.snapshot)
    frontier=_require_slow_frontier(actor)
    origin=_SLOW_FRONTIER_ORIGINS[actor]
    source,step,operation=actor.snapshot,actor.step,actor.operation
    before_seals={owner:state[1]for _name,owner,state in origin.states}
    operation.require()
    if source.outer_owner is not None and source.outer_owner.reconcile_publication()is not None:
        raise RuntimeError("Basic slow rejection cannot undo a durable committed Root")
    if source._current_owners()!=origin.owners or tuple(step.owners.items())!=origin.owners:
        raise BasicSourceIntegrityError("Basic slow rejection must first retire ONLY its genuine post-entry growth suffix")
    source.require_original(step,verify_bytes=True)
    acknowledged=_SLOW_INVERSE_ACKS.get(actor)
    if acknowledged is not None:
        original,head,receipt,states=acknowledged
        if(original is not origin or source.domain._learning_head is not head or source._local_head is not head
                or source._prefix_receipt is not receipt or frontier.inverse_head is not head
                or frontier.inverse_receipt is not receipt or not frontier.restored
                or any(owner._canonical_state is not state for owner,state in states)
                or not torch.equal(step.trial_rng_state(),origin.rng)
                or any(owner._digests()!=before_seals[owner]for _name,owner in origin.owners)):
            raise BasicSourceIntegrityError("Basic slow inverse retry lost its actual already-published frontier")
        return
    if frontier.restored or frontier.inverse_head is not None or frontier.inverse_receipt is not None:
        raise BasicSourceIntegrityError("Basic slow rollback has no actual private inverse-prefix ACK")
    if(step.phase!="collecting"or step._bindings or step._proposals or source._proposals
            or source._publication is not None or operation.trainer or step._failed
            or actor.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0]):
        raise RuntimeError("Basic slow inverse requires its actual completed current derivative prefix")
    for owner,metadata in origin.metadata:
        if owner._metadata()[:-2]!=metadata:
            raise BasicSourceIntegrityError("Basic slow rejection changed an original owner/layout/policy binding")
    step.phase="planning"
    try:
        proposed=[]
        with torch.no_grad():
            for proposal in actor.restore_sources():
                require_basic_slow_proposal(proposal,proposal.owner)
                index=len(proposed)
                if(index>=len(origin.owners)or proposal.owner is not origin.owners[index][1]
                        or proposal.owner not in step.owners.values()):
                    raise TypeError("Basic inverse proposal changed its complete original ordered owner closure")
                proposed.append(proposal.owner)
                if proposal.group_count:
                    token=_SLOW_INVERSE_SOURCE.set(proposal)
                    try:tx=prepare_basic_learning_group_update(proposal.owner,proposal)
                    finally:_SLOW_INVERSE_SOURCE.reset(token)
                    if tx._after_seal!=before_seals[proposal.owner]:
                        raise BasicSourceIntegrityError("Basic complete inverse candidate differs from its authentic pre-slow owner bytes")
                elif proposal.owner._digests()!=before_seals[proposal.owner]:
                    raise BasicSourceIntegrityError("Basic slow inverse lacks a first-before group for changed original bytes")
        if len(proposed)!=len(origin.owners):
            raise BasicSourceIntegrityError("Basic slow inverse omitted an original owner before publication")
        source.require_original(step,verify_bytes=True)
        step.phase="applying"
        for index,(tx,_old)in enumerate(step._proposals):
            step._proposals[index]=(tx,source.authorize_proposal(step,tx))
        with torch.no_grad():
            for tx,token in step._proposals:tx.apply();token.record_local_pair()
            for tx,_token in reversed(step._proposals):tx.close()
        for _name,owner in origin.owners:
            if owner._digests()!=before_seals[owner]:
                raise BasicSourceIntegrityError("Basic inverse publication failed authentic pre-slow raw readback")
        # No random draw belongs to inverse proposals. This genuine lexical
        # rejection restores ONLY the privately held pre-slow trial state.
        step.install_trial_rng_state(origin.rng)
        source.install_rng_after(step,origin.rng)
        head=(actor.domain._learning_head[0]+1,tuple((name,owner._canonical_state)for name,owner in origin.owners),origin.rng_sha)
        source.publish_local(step,head)
        step._head,step.phase=head,"published"
        operation._finish_published_prefix()
        _SLOW_INVERSE_ACKS[actor]=(origin,head,source._prefix_receipt,
            tuple((owner,owner._canonical_state)for _name,owner in origin.owners))
        frontier.inverse_head,frontier.inverse_receipt=head,source._prefix_receipt
        frontier.restored=True
    except BaseException:
        step.mark_failed()
        raise # The original whole-Root beforeimage still owns actual errors.


def close_basic_slow_frontier(actor):
    from .basic_slow_subphase import require_basic_slow_close
    require_basic_slow_close(actor)
    frontier=_SLOW_FRONTIERS.get(actor)
    if frontier is None:
        previous=_SLOW_CLOSED_FRONTIERS.get(actor)
        if previous is not None and previous()is actor.frontier:return
        raise BasicSourceIntegrityError("Basic slow cleanup lost its exact original frontier custody")
    if actor.frontier is not frontier or frontier.actor()is not actor:
        raise BasicSourceIntegrityError("Basic slow cleanup refuses another actor's metadata")
    frontier.rng=frontier.rng_binding=frontier.rng_sha=None
    frontier.owners=frontier.states=frontier.metadata=()
    frontier.s0=();frontier.head=frontier.inverse_head=frontier.inverse_receipt=None
    _SLOW_CLOSED_FRONTIERS[actor]=weakref.ref(frontier)
    _SLOW_FRONTIER_ORIGINS.pop(actor,None);_SLOW_INVERSE_ACKS.pop(actor,None)
    _SLOW_FRONTIERS.pop(actor,None)


def require_basic_learning_step(step, owner=None):
    if (type(step) is not BasicLearningStep or step not in _STEPS or step._closed
            or step.domain._learning_step is not step
            or owner is not None and step.owners.get(owner.owner_id) is not owner):
        raise TypeError("Basic learning requires its actual privately issued original-domain step")
    return step


def current_basic_learning_step(owner):
    from .basic_connected_factory import basic_connected_projection_entry
    basic_connected_projection_entry(owner)
    from .basic_connected_brain import basic_connected_host_projection_entry
    basic_connected_host_projection_entry(owner)
    from .basic_overlay import basic_overlay_projection_entry
    basic_overlay_projection_entry(owner)
    from .basic_preview import basic_preview_projection_entry
    basic_preview_projection_entry(owner)
    from .basic_host_phase import basic_host_projection_entry
    basic_host_projection_entry(owner)
    from .basic_connected_activity import basic_connected_activity_projection_entry
    basic_connected_activity_projection_entry(owner)
    step = _ACTIVE.get()
    if step is None: return None
    require_basic_learning_step(step, owner)
    return step


def issue_basic_operational_read(step,source,owner):
    """Same actual Step, genuine Source, deliberately NO backward binding."""
    step.require_compute_entry(owner)
    if torch.is_grad_enabled()or _CALLBACK.get()is not None or source in _OPERATIONAL_READS:
        raise RuntimeError("Basic operational read needs its actual no-grad source entry")
    _OPERATIONAL_READS[source]=weakref.ref(step),weakref.ref(owner),owner._canonical_state,step.source_token
    return source


def require_basic_operational_read(source):
    original=_OPERATIONAL_READS.get(source)
    if original is None:return
    step,owner,state,token=original[0](),original[1](),original[2],original[3]
    require_basic_learning_step(step,owner)
    from .basic_packed_owner import BasicReadSource
    from .basic_tables import BasicTableReadSource
    from .basic_gains import BasicGainReadSource
    from .basic_convolutions import BasicConvolutionReadSource
    if type(source)is BasicReadSource:
        actual,actual_step,closing=source._owner,source._learning_step,source._closing_call
    elif type(source)in(BasicTableReadSource,BasicGainReadSource,BasicConvolutionReadSource):
        actual,actual_step,closing=source.owner,source.step,source._closing
    else:raise TypeError("Basic operational read has another closed Source family")
    if(actual is not owner or actual_step is not step or source._thread!=threading.get_ident()
            or owner._active_source is not source or owner._canonical_state is not state
            or step.source_token is not token or step.snapshot.source_token is not token):
        raise BasicSourceIntegrityError("Basic operational Source changed its actual Step/owner/original bytes")
    if not closing:
        if(_ACTIVE.get()is not step or _CALLBACK.get()is not None or torch.is_grad_enabled()
                or step.phase!="collecting"or step._closing or step._failed):
            raise RuntimeError("Basic operational Source cannot outlive/reenter its original collecting phase")
        step.snapshot.require_original(step)


def retire_basic_operational_read(source):
    _OPERATIONAL_READS.pop(source,None)


@contextmanager
def basic_operational_read_barrier(source):
    original=_OPERATIONAL_READS.get(source)
    if original is None:yield;return
    step=original[0]();require_basic_learning_step(step,original[1]())
    before=step._admitting;step._admitting=True
    try:yield
    finally:step._admitting=before


def current_basic_backward_binding():
    value = _CALLBACK.get()
    if value is None: return None
    from .basic_autograd import require_basic_backward_binding
    require_basic_backward_binding(value)
    if (_ACTIVE.get() is not value.step or value._active_thread != threading.get_ident()
            or not value.step.callback_lock._is_owned()):
        raise RuntimeError("Basic callback has no exact active original backward context")
    return value


def basic_domain_for_roots(roots):
    roots = tuple(roots)
    owners = {}
    for root in roots:
        if not isinstance(root, torch.nn.Module): raise TypeError("Basic learning roots must be actual native modules")
        for module in root.modules():
            if type(module) is BasicPackedOwner: owners[id(module)] = module
    if not owners: return None
    domains = {_OWNER_DOMAINS.get(owner) for owner in owners.values()}
    if None in domains or len(domains) != 1: raise RuntimeError("Basic learning has a foreign/unregistered domain forest")
    domain = require_basic_domain(next(iter(domains)))
    actual_nodes = set(domain._nodes.values())
    if any(root not in actual_nodes for root in roots):
        raise RuntimeError("Basic learning roots include a module outside the actual registered domain tree")
    from .basic_substrate import basic_substrate_owners
    memory={owner for _name,owner in basic_substrate_owners(domain)}
    actual=set(owners.values());all_owners=set(domain._owners.values())
    if actual!=all_owners-memory and actual!=all_owners:
        raise RuntimeError("Basic learning requires the complete original declared owner closure")
    for root in roots:
        for module in root.modules():
            if any(value is not None for value in module._parameters.values()):
                raise RuntimeError("Basic packed learning cannot hide floating learned parameters")
    return domain


def basic_domain_for_brain(brain):
    """Actual full source only; a component/marker cannot borrow Brain APIs."""
    from .brain import AdaptiveBrain
    if type(brain) is not AdaptiveBrain: return None
    connected_mini = getattr(brain, "_mini_connected_mount", None)
    if connected_mini is not None:
        from .mini_connected_adoption import _Mount
        from .mini_connected_decoder import MiniConnectedDecoder
        if (type(connected_mini) is not _Mount or connected_mini.retiring or connected_mini.checkpoint is None
                or type(brain.decoder) is not MiniConnectedDecoder or connected_mini.checkpoint.decoder is not brain.decoder):
            raise ValueError("Connected Mini is not the original live LittleBit graph")
        connected_mini.require_owner()
        return None  # Its cortex callables are not a Basic packed module forest.
    domain = basic_domain_for_roots(tuple(AdaptiveBrain._trainable_modules(brain)))
    if domain is not None:
        from .basic_native_factory import require_basic_host_ready
        require_basic_host_ready(domain)
        domain.require_brain_coverage()
        if domain.policy is not brain.resource_policy or domain.pager is not brain.core_pager:
            raise RuntimeError("Basic actual Brain changed its original domain/policy/pager")
    return domain


def basic_learning_metadata(brain):
    domain = basic_domain_for_brain(brain)
    if domain is None: return {}
    from .basic_batch_snapshot import basic_learning_head_record
    return {"basicLearning": basic_learning_head_record(domain)}


def restore_basic_saved_learning_state(brain, plastic, metadata):
    domain = basic_domain_for_brain(brain)
    if domain is None: return False
    generation = brain.state_store._generation(brain.mutable_state_manifest)
    record = metadata.get("basicLearning")
    if (type(record) is not dict or set(record) != {"format", "version", "sourceId", "sequence", "rngSha256", "owners"}
            or record != generation.get("metadata", {}).get("basicLearning")
            or generation.get("brainId") != brain.brain_id or record["sourceId"] != domain.source_id
            or record["format"] != "omni-basic-learning-head" or type(record["version"]) is not int or record["version"] != 1
            or type(record["sequence"]) is not int or not 0 <= record["sequence"] < 1 << 53
            or "state.rng_cpu" in plastic or "state.rng_accelerator" in plastic):
        raise RuntimeError("Basic load has no same verified closed owned-RNG/learning source")
    state = plastic.get("state.basic_private_rng")
    if (type(state) is not torch.Tensor or state.dtype != torch.uint8 or state.device.type != "cpu"
            or state.ndim != 1 or not state.is_contiguous() or not 1 <= state.numel() <= 65536
            or hashlib.sha256(state.numpy().tobytes()).hexdigest() != record["rngSha256"]):
        raise RuntimeError("Basic loaded private generator differs from its actual selected source")
    if type(record["owners"]) is not list or len(record["owners"]) != len(domain._owners):
        raise RuntimeError("Basic loaded head omits an actual canonical owner")
    staged = []
    for item, (name, owner) in zip(record["owners"], domain._owners.items()):
        actual = owner._digests()
        if (type(item) is not dict or set(item) != {"name", "epoch", "streams"} or item["name"] != name
                or type(item["epoch"]) is not int or not 0 <= item["epoch"] < 1 << 53
                or item["streams"] != {key: digest.hex() for key, digest in actual}):
            raise RuntimeError("Basic loaded canonical head differs from its verified packed sources")
        staged.append((owner, (item["epoch"], actual)))
    domain._generator.set_state(state)
    if not torch.equal(domain._rng_state(), state): raise RuntimeError("Basic loaded private generator failed actual readback")
    for owner, pair in staged: owner._canonical_state = pair
    domain._expected_rng = domain._rng_state()
    domain._learning_head = ((0, None) if record["sequence"] == 0 else
        (record["sequence"], tuple((name, owner._canonical_state) for name, owner in domain._owners.items()), record["rngSha256"]))
    return True


class BasicWholeRandomScope:
    """Existing whole-operation protocol, with NO process-RNG publication.

    Actual Basic steps own all draws and their original-domain generator
    beforeimages. This protocol merely observes their joint private/genuine
    head; it cannot draw outside a step or settle a root fate.
    """
    def __init__(self, key, brain, before):
        if key is not _KEY: raise TypeError("Basic whole RNG verifier requires its actual source issuer")
        domain = basic_domain_for_brain(brain)
        if domain is None: raise TypeError("Basic whole RNG has no actual full source")
        self.brain, self.before = brain, before
        _WHOLE_SCOPES[self] = brain, domain, domain.policy, threading.get_ident()
    def require_domain(self, domain, *, active=True):
        origin = _WHOLE_SCOPES.get(self)
        if (type(self) is not BasicWholeRandomScope or origin is None or self.brain is not origin[0]
                or domain is None or threading.get_ident() != origin[3] or domain.policy is not origin[2]
                or basic_domain_for_brain(self.brain) is not domain
                or active and (_WHOLE_ACTIVE.get() is not self or _RANDOM.get() is not self)):
            raise RuntimeError("Basic whole RNG verifier lost its exact actual active source")
        original = origin[1]
        original._require_origin()
        if domain is not original:
            from .basic_training_namespace import private_namespace_for_domain
            namespace = private_namespace_for_domain(domain)
            if namespace is None or namespace.original is not original or namespace.brain is not self.brain:
                raise RuntimeError("Basic whole verifier cannot overlay a foreign private-domain source")
            namespace.require_original()
        return domain
    @contextmanager
    def activate(self):
        if _RANDOM.get() is not None or _WHOLE_ACTIVE.get() is not None:
            raise RuntimeError("Basic whole operation cannot replace a foreign random scope")
        self.require_domain(basic_domain_for_brain(self.brain), active=False)
        random, active = _RANDOM.set(self), _WHOLE_ACTIVE.set(self)
        try: yield self
        finally: _WHOLE_ACTIVE.reset(active); _RANDOM.reset(random)
    def draw(self, *_args, **_kwargs):
        self.require_domain(basic_domain_for_brain(self.brain))
        raise RuntimeError("Basic learner randomness requires its actual privately issued causal step")
    def transfer(self, value, device):
        self.require_domain(basic_domain_for_brain(self.brain))
        if type(value) is not torch.Tensor or value.device.type != "cpu" or torch.device(device).type != "cpu":
            raise RuntimeError("Basic whole verifier grants no accelerator transfer or CPU fallback")
        return value
    def reserve_conversion(self, _size):
        raise RuntimeError("Basic whole verifier grants no unbound dtype conversion")
    def summary(self):
        domain = self.require_domain(basic_domain_for_brain(self.brain), active=False)
        state = domain._rng_state()
        return {"home": "owned-basic-cpu", "learningHead": domain._learning_head[0],
            "stateSha256": hashlib.sha256(state.numpy().tobytes()).hexdigest()}
    def commit(self):
        domain = self.require_domain(basic_domain_for_brain(self.brain))
        domain._require_rng()  # Verification only; never global set_rng_state/root acceptance.


def actual_training_rng_state(brain):
    domain = basic_domain_for_brain(brain)
    if domain is not None: return domain._rng_state()
    from .training_randomness import current_rng_state
    return current_rng_state(brain.device)


def actual_training_random_scope(brain, state, *, transfer, cancelled, reserve_conversion):
    if basic_domain_for_brain(brain) is not None: return BasicWholeRandomScope(_KEY, brain, state)
    from .training_randomness import TrainingRandomScope
    return TrainingRandomScope(brain.device, state, transfer=transfer, cancelled=cancelled, reserve_conversion=reserve_conversion)


def reconcile_basic_publication(brain):
    """Only actual save mark/recovery callsites invoke this fate inspection."""
    domain = basic_domain_for_brain(brain)
    if domain is None: return None
    from .basic_batch_snapshot import basic_outer_owner_for_brain
    parent = basic_outer_owner_for_brain(brain)
    if parent is None: return None
    fate = parent.reconcile_publication()
    if fate is not None:
        snapshot = parent.snapshot
        if snapshot is None: raise RuntimeError("Basic real root fate lost its original strong beforeimage owner")
        if not snapshot._closed:
            snapshot.accept(fate)
            snapshot.close()
        parent.close()
        session=_SESSION.get()
        if session is not None:session.finish_phase(parent)
    return fate


def _actual_request(request, brain=None):
    original = _REQUEST_BINDINGS.get(id(request))
    return (type(request) is tuple and len(request) == 5 and original is not None
        and original[0] is request and (brain is None or original[1] is brain)
        and request[4] == threading.get_ident())


def _retired_outer_parent(parent, brain, domain):
    """A fixed cleanup acknowledgement only; never a new batch grant."""
    from .basic_outer_fate import require_basic_outer_retired
    try: require_basic_outer_retired(parent, brain, domain)
    except (TypeError, RuntimeError): return False
    return True


def _current_brain_operation(brain=None,domain=None):
    value=_BRAIN_OPERATION.get()
    if value is None:return None
    value.require()
    if brain is not None and value.brain is not brain or domain is not None and value.domain is not domain:
        raise RuntimeError("Basic operation borrowed another actual Brain/domain")
    return value


def basic_operation_snapshot(domain):
    """Only an actual live operation may borrow its original Root image."""
    operation=_current_brain_operation(domain=domain)
    if operation is None:return None
    if operation.sealed:raise RuntimeError("Basic operation already ended compute for its actual save")
    return operation.snapshot


class _BasicBrainOperation:
    """One real Step from fast admission through nested native training.

    This does not publish an MSS root. Final preparation ends compute while
    the same parent keeps every original byte/RNG/topology beforeimage.
    """
    def __init__(self,key,brain,domain,request,scratch):
        if key is not _KEY or not _actual_request(request,brain)or _REQUEST.get()is not request or request[0]is not domain:
            raise TypeError("Basic operation needs its actual original Brain request")
        if domain._learning_step is not None:raise RuntimeError("Basic operation cannot replace an actual Step")
        from .basic_batch_snapshot import BasicBatchSnapshot
        self.brain,self.domain,self.request=brain,domain,request
        self.thread,self.step,self.snapshot=threading.get_ident(),None,None
        self.sealed,self.trainer,self.closing,self.closed=False,False,False,False
        _OPERATIONS[self]=brain,domain,request,self.thread
        _OPERATION_CUSTODY.add(self)
        self.snapshot=BasicBatchSnapshot.capture(domain,outer_owner=request[2])
        self.step=BasicLearningStep(_KEY,domain,self.snapshot,learning_rate=request[1],scratch=scratch)
        self.step.prepare()

    def require(self):
        origin=_OPERATIONS.get(self)
        if(origin is None or self.closed or self.brain is not origin[0]or self.domain is not origin[1]
                or self.request is not origin[2]or self.thread!=origin[3]or threading.get_ident()!=origin[3]
                or _BRAIN_OPERATION.get()is not self or _REQUEST.get()is not self.request
                or not _actual_request(self.request,self.brain)):
            raise RuntimeError("Basic operation lost its actual original request/host custody")
        if self.step is not None and not self.sealed:
            require_basic_learning_step(self.step)
            if(_ACTIVE.get()is not self.step or self.step.snapshot is not self.snapshot
                    or self.step.source_token is not self.snapshot.source_token or self.step._admitting or self.step._failed):
                raise RuntimeError("Basic operation cannot borrow a foreign/failed/callback Step")
        return self

    def prefix(self):
        self.require()
        if self.sealed or self.trainer or self.closing:raise RuntimeError("Basic operation cannot recursively publish a derivative prefix")
        step=self.step
        if step.phase!="collecting":raise RuntimeError("Basic operation still retains its original unfinished derivative phase")
        step.controller.commit(retain_rollback=True)
        self._finish_published_prefix()

    def _finish_published_prefix(self):
        self.require()
        step=self.step
        if(self.sealed or self.trainer or self.closing or step.phase!="published"
                or step._head is not self.snapshot._local_head or step._head is not self.domain._learning_head):
            raise RuntimeError("Basic prefix cleanup has no actual same-Step published local head")
        publication=self.snapshot._publication
        if publication is None:raise BasicSourceIntegrityError("Basic operation prefix has no actual local pair publication")
        publication.close_operation_prefix(self)
        if step._slow_subphase is not None:
            from .basic_slow_subphase import note_basic_slow_prefix
            note_basic_slow_prefix(self)
        # Keep the SAME controller, Step, generator and Root image. A failed
        # DELETE/commit retains the exact local publication for cleanup; it
        # never begins a new journal or republishes the canonical pairs.
        step.controller.database.execute("DELETE FROM basic_derivatives")
        step.controller.database.commit()
        step.retire_completed_derivative_inputs()
        step._proposals.clear();self.snapshot._proposals.clear()
        self.snapshot._publication=None
        step._head=None;step._backward_ready=False
        step.gradient_scale=step._gradient_clip_scale=step._post_clip_update_scale=1.
        _CLIPPED_DERIVATIVES.pop(step,None)
        step.phase,self.snapshot.phase="collecting","learning"

    def prepare_publication(self):
        self.require()
        if self.sealed:return
        if self.trainer or self.closing:raise RuntimeError("Basic save cannot enter an active native trainer/prefix")
        step=self.step
        if step._slow_subphase is not None:
            from .basic_slow_subphase import require_basic_slow_entry
            require_basic_slow_entry(step,"save")
        if step.phase=="collecting":step.controller.commit(retain_rollback=True)
        if step.phase!="published":raise RuntimeError("Basic save has unresolved original causal work")
        if self.snapshot.outer_owner is None:
            if self.snapshot.private_namespace is None:raise RuntimeError("Basic Brain operation has neither original parent nor actual private namespace")
            self.snapshot.accept_private_trial(step,self.snapshot.private_namespace)
        step.close() # Only detach for original Root; never accepts its fate.
        self.sealed=True

    def retry_cleanup(self):
        origin=_OPERATIONS.get(self)
        if origin is None:
            if self in _OPERATION_RETIRED:return
            raise RuntimeError("Basic operation cleanup lost its exact original issued actor")
        if(self.brain is not origin[0]or self.domain is not origin[1]or self.request is not origin[2]
                or threading.get_ident()!=origin[3]or self.closing):
            raise RuntimeError("Basic operation cleanup cannot replace/reenter its original host frame")
        self.closing=True
        try:
            snapshot=self.snapshot
            if snapshot is None:
                from .basic_batch_snapshot import BasicBatchSnapshot,_SNAPSHOTS
                retained=self.domain._batch_snapshot
                if(type(retained)is BasicBatchSnapshot and retained in _SNAPSHOTS
                        and retained.domain is self.domain and retained.outer_owner is self.request[2]):
                    self.snapshot=snapshot=retained # Cleanup-only original pre-return custody.
            step=self.step
            if step is None:
                candidate=self.domain._learning_step
                if(type(candidate)is BasicLearningStep and candidate in _STEPS and candidate.snapshot is snapshot):
                    self.step=step=candidate
            parent=self.request[2]
            retired=parent is not None and _retired_outer_parent(parent,self.brain,self.domain)
            if retired:
                # Save may have acknowledged the SAME original parent before
                # its final FILE observer/fsync RETURN raises. Only finish
                # this operation's metadata retirement; never reconcile a
                # closed parent or rewind its already selected Root.
                if(snapshot is not parent.snapshot or not snapshot._closed
                        or step is not None and(not step._closed or step.snapshot is not snapshot)):
                    raise RuntimeError("Basic retired-parent cleanup lost its exact closed snapshot/Step")
                fate=None
            else:
                fate=None if parent is None else parent.reconcile_publication()
            if snapshot is not None and not snapshot._closed:
                if fate is not None:snapshot.accept(fate)
                else:snapshot.restore()
                if step is not None and not step._closed:step.close()
                if parent is None and not snapshot._closed:snapshot.close()
            self.closed=True;_OPERATION_RETIRED.add(self);_OPERATION_CUSTODY.discard(self);_OPERATIONS.pop(self,None)
        finally:self.closing=False


class _BasicOperationSession:
    """Lexically issued ingest session, retaining one real phase at a time."""
    def __init__(self,key,brain,domain,scratch):
        if key is not _KEY:raise TypeError("Basic session has no caller/serialized constructor")
        self.brain,self.domain,self.scratch=brain,domain,scratch
        self.thread,self.opening,self.closed=threading.get_ident(),False,False
        self.stack,self.parent,self.previous,self.operation=None,None,None,None
        _SESSIONS[self]=brain,domain,self.thread
        _SESSION_CUSTODY.add(self)
    def require(self):
        original=_SESSIONS.get(self)
        if(original is None or self.closed or _SESSION.get()is not self or self.brain is not original[0]
                or self.domain is not original[1]or threading.get_ident()!=original[2]):
            raise RuntimeError("Basic session lost its actual lexical Brain/domain/host proof")
        return self
    def begin_phase(self,*,learning_rate=None):
        self.require()
        rate=_explicit_basic_learning_rate(learning_rate)
        if self.opening:raise RuntimeError("Basic phase creation cannot reenter its own source admission")
        if self.stack is not None:
            operation=_current_brain_operation(self.brain,self.domain)
            if operation is None or operation.sealed:raise RuntimeError("Basic retained phase awaits its actual root fate")
            if rate is not None and operation.step.rate!=rate:
                raise RuntimeError("Basic retained phase cannot replace its original learning rate")
            return operation
        if self.previous is not None and not _retired_outer_parent(self.previous,self.brain,self.domain):
            raise RuntimeError("Basic next phase has no previous actual parent retirement receipt")
        self.opening=True
        self.stack=ExitStack() # Retain the SAME request/Step contexts before entering them.
        try:
            self.stack.enter_context(_basic_request_scope(self.brain,learning_rate=rate))
            self.parent=_REQUEST.get()[2]
            self.stack.enter_context(basic_brain_operation(self.brain,max_scratch_synapses=self.scratch))
            self.operation=_current_brain_operation(self.brain,self.domain)
            return self.operation
        finally:self.opening=False
    def finish_phase(self,parent):
        self.require()
        if self.stack is None or self.parent is not parent or not _retired_outer_parent(parent,self.brain,self.domain):
            raise RuntimeError("Basic session phase has no exact actual saved-root retirement ACK")
        operation=_current_brain_operation(self.brain,self.domain)
        if operation is None or not operation.sealed or operation.snapshot is not parent.snapshot or not parent.snapshot._closed:
            raise RuntimeError("Basic saved phase has not actually retired its original computation/resources")
        self.stack.close()
        self.stack=None;self.previous=parent;self.parent=None;self.operation=None

    def retry_cleanup(self):
        original=_SESSIONS.get(self)
        if original is None:
            if self in _SESSION_RETIRED:return
            raise RuntimeError("Basic session cleanup lost its actual issued host actor")
        if self.brain is not original[0]or self.domain is not original[1]or threading.get_ident()!=original[2]:
            raise RuntimeError("Basic session cleanup cannot replace its original source/host")
        operation=self.operation
        if operation is None:
            candidates=[value for value,origin in tuple(_OPERATIONS.items())
                if origin[0]is self.brain and origin[1]is self.domain and origin[2][2]is self.parent]
            if len(candidates)>1:raise RuntimeError("Basic session retained multiple unresolved original operations")
            if candidates:self.operation=operation=candidates[0]
        if operation is not None:operation.retry_cleanup()
        parent=self.parent
        if parent is not None and not _retired_outer_parent(parent,self.brain,self.domain):
            fate=parent.reconcile_publication();snapshot=parent.snapshot
            if snapshot is not None and not snapshot._closed:
                if fate is not None:snapshot.accept(fate)
                else:snapshot.restore()
                snapshot.close()
            parent.close()
        if self.stack is not None:self.stack.close();self.stack=None
        self.closed=True;_SESSION_RETIRED.add(self);_SESSION_CUSTODY.discard(self);_SESSIONS.pop(self,None)


@contextmanager
def basic_operation_session(brain,*,max_scratch_synapses=1048576):
    """Actual multi-save ingress boundary; each save settles its own phase."""
    domain=basic_domain_for_brain(brain)
    if domain is None:yield None;return
    if domain._connected_rng_bank is not None:
        from .basic_connected_factory import require_basic_connected_operation_entry
        require_basic_connected_operation_entry(domain)
    existing=_SESSION.get()
    if existing is not None:
        existing.require()
        if existing.brain is not brain or existing.domain is not domain:raise RuntimeError("Basic session cannot borrow a foreign source")
        yield existing
        return
    session=_BasicOperationSession(_KEY,brain,domain,max_scratch_synapses)
    token=_SESSION.set(session)
    try:
        yield session
        if session.stack is not None:
            if session.parent is not None and not _retired_outer_parent(session.parent,brain,domain):
                raise BasicOwnerCleanupPending(session,RuntimeError("Basic ingress phase must reach its actual final save or original rollback"))
            session.stack.close();session.stack=None
        session.closed=True;_SESSION_RETIRED.add(session);_SESSION_CUSTODY.discard(session);_SESSIONS.pop(session,None)
    except BaseException as error:
        try:
            if session.stack is not None:session.stack.__exit__(type(error),error,error.__traceback__);session.stack=None
            session.closed=True;_SESSION_RETIRED.add(session);_SESSION_CUSTODY.discard(session);_SESSIONS.pop(session,None)
        except BaseException as cleanup:
            cleanup.retirement_owner,cleanup.operation_error=session,error
            raise cleanup from error
        raise
    finally:_SESSION.reset(token)


@contextmanager
def basic_brain_operation(brain,*,max_scratch_synapses=1048576):
    domain=basic_domain_for_brain(brain)
    if domain is None:yield None;return
    if domain._connected_rng_bank is not None:
        from .basic_connected_factory import require_basic_connected_operation_entry
        require_basic_connected_operation_entry(domain)
    existing=_current_brain_operation(brain,domain)
    if existing is not None:
        if existing.sealed:raise RuntimeError("Basic operation cannot resume neural mutation after preparing its save")
        yield existing.step
        return
    request=_REQUEST.get()
    operation=None;token=None
    try:
        operation=object.__new__(_BasicBrainOperation)
        operation.__init__(_KEY,brain,domain,request,max_scratch_synapses)
        token=_BRAIN_OPERATION.set(operation)
        with operation.step.activate():
            yield operation.step
            operation.prepare_publication()
        operation.closed=True;_OPERATION_RETIRED.add(operation);_OPERATION_CUSTODY.discard(operation);_OPERATIONS.pop(operation,None)
    except BaseException as error:
        if operation is not None and operation in _OPERATIONS:
            try:
                if operation.step is not None:operation.step.mark_failed()
                operation.retry_cleanup()
            except BaseException as cleanup:
                cleanup.retirement_owner,cleanup.operation_error=operation,error
                raise cleanup from error
        raise
    finally:
        if token is not None:_BRAIN_OPERATION.reset(token)


def prepare_basic_brain_publication(brain):
    from .basic_preview import require_basic_preview_write
    domain=basic_domain_for_brain(brain)
    if domain is not None:require_basic_preview_write(domain)
    operation=_current_brain_operation(brain)
    if operation is not None:operation.prepare_publication()


def basic_operation_lifetime(method):
    @functools.wraps(method)
    def invoke(brain,*args,**kwargs):
        with basic_operation_scope(brain):return method(brain,*args,**kwargs)
    return invoke


def basic_fast_activity(method):
    """Operational Basic cues/dynamics are not an invented scalar objective.

    A genuine slow Basic objective may explicitly enable gradients inside;
    all ordinary/Standard/Ultra bodies keep their original grad behavior.
    """
    @functools.wraps(method)
    def invoke(brain,*args,**kwargs):
        if basic_domain_for_brain(brain)is None:return method(brain,*args,**kwargs)
        with torch.no_grad():return method(brain,*args,**kwargs)
    return invoke


def basic_operation_session_lifetime(method):
    @functools.wraps(method)
    def invoke(brain,*args,**kwargs):
        with basic_operation_session(brain):return method(brain,*args,**kwargs)
    return invoke


@contextmanager
def basic_operation_scope(brain,*,max_scratch_synapses=1048576,learning_rate=None):
    """One actual durable phase, not an entire multi-publication chat.

    A later phase can start only after the previous actual parent has its
    private retirement receipt. Unknown/unpublished roots never rebaseline.
    """
    with _basic_request_scope(brain,learning_rate=learning_rate):
        with basic_brain_operation(brain,max_scratch_synapses=max_scratch_synapses)as step:yield step


def basic_batch_lifetime(method):
    """Actual Brain method boundary; no proxy object/saved flag authority."""
    @functools.wraps(method)
    def invoke(brain, *args, **kwargs):
        with _basic_request_scope(brain):return method(brain,*args,**kwargs)
    return invoke


def _explicit_basic_learning_rate(value):
    if value is None:return None
    if type(value)not in(int,float)or not math.isfinite(value)or value<0:
        raise ValueError("actual Basic source learning-rate override must be finite and nonnegative")
    return float(value)


@contextmanager
def _basic_request_scope(brain,*,learning_rate=None):
    domain=basic_domain_for_brain(brain)
    if domain is not None and domain._connected_rng_bank is not None:
        from .basic_connected_factory import require_basic_connected_operation_entry
        require_basic_connected_operation_entry(domain)
    if domain is None:yield;return
    explicit_rate=_explicit_basic_learning_rate(learning_rate)
    from .basic_preview import require_basic_preview_write
    require_basic_preview_write(domain)
    from .basic_training_namespace import private_namespace_for_domain
    namespace=private_namespace_for_domain(domain)
    operation=_current_brain_operation(brain,domain)
    if operation is not None:
        if operation.sealed:raise RuntimeError("Basic nested phase cannot mutate after publication preparation")
        if explicit_rate is not None and operation.step.rate!=explicit_rate:
            raise RuntimeError("Basic nested phase cannot replace its original learning rate")
        yield
        return
    session=_SESSION.get()
    if session is not None and not session.opening:
        session.require()
        if session.brain is not brain or session.domain is not domain:raise RuntimeError("Basic request borrowed another actual ingress session")
        session.begin_phase(learning_rate=explicit_rate)
        yield
        return
    domain.bind_working_pager(brain.working_attention_pager)
    rate=float(brain.config.learning_rate)if explicit_rate is None else explicit_rate
    if not math.isfinite(rate)or rate<0:raise ValueError("actual Basic learning rate is invalid")
    previous=_REQUEST.get()
    if namespace is None:
        from .basic_batch_snapshot import prepare_basic_outer_owner,basic_outer_owner_for_brain
        parent=basic_outer_owner_for_brain(brain)
        if parent is not None:
            if(not _actual_request(previous,brain)or previous[0]is not domain or previous[2]is not parent
                    or previous[3]is not None or previous[1]!=rate or parent.brain is not brain
                    or parent.domain is not domain or domain._learning_step is not None):
                raise RuntimeError("Basic nested phase lacks the exact original parent/request")
        else:
            if(_actual_request(previous,brain)and previous[0]is domain and previous[2]is not None
                    and not _retired_outer_parent(previous[2],brain,domain)):
                raise RuntimeError("Basic next phase still retains an unacknowledged original root")
            parent=prepare_basic_outer_owner(brain,domain)
    else:parent=None
    request=(domain,rate,parent,namespace,threading.get_ident())
    _REQUEST_BINDINGS[id(request)]=request,brain
    token=_REQUEST.set(request)
    try:
        yield
        if parent is not None and not _retired_outer_parent(parent,brain,domain)and parent.snapshot is None:
            if parent.reconcile_publication()is not None:raise RuntimeError("Basic preflight-only phase unexpectedly published a root")
            parent.close()
    except BaseException as error:
        if parent is not None and not _retired_outer_parent(parent,brain,domain):
            try:
                fate=parent.reconcile_publication();snapshot=parent.snapshot
                if fate is not None:
                    if snapshot is None:raise RuntimeError("Basic root publication lost its actual beforeimage")
                    if not snapshot._closed:
                        snapshot.accept(fate)
                        step=domain._learning_step
                        if step is not None:require_basic_learning_step(step).close()
                        snapshot.close()
                elif snapshot is not None and not snapshot._closed:
                    snapshot.restore()
                    step=domain._learning_step
                    if step is not None:require_basic_learning_step(step).close()
                    snapshot.close()
                parent.close()
            except BaseException as cleanup:
                cleanup.retirement_owner,cleanup.operation_error=parent,error
                raise cleanup from error
        raise
    finally:
        _REQUEST.reset(token)
        original=_REQUEST_BINDINGS.get(id(request))
        if original is not None and original[0]is request:_REQUEST_BINDINGS.pop(id(request))


def require_basic_proposal_source(value, owner):
    if type(value) is BasicNapResetProposalSource:
        selected = _NAP_RESETS.get(value.step)
        if (value not in _PROPOSALS or value.owner is not owner or selected is None
                or not any(actual is owner and mode == value.initial_level for actual, mode in selected)):
            raise TypeError("Basic reset proposal lost its actual private selected-owner request")
        require_basic_learning_step(value.step, owner)
        value.step.require_update_preparation(owner)
        return value
    from .basic_overlay import BasicOverlayProposalSource, require_basic_overlay_proposal
    if type(value) is BasicOverlayProposalSource:
        require_basic_overlay_proposal(value, owner)
        require_basic_learning_step(value.step, owner)
        value.step.require_update_preparation(owner)
        return value
    from .basic_router_batch import BasicRouterProposalSource,require_router_proposal
    if type(value)is BasicRouterProposalSource:
        require_router_proposal(value,owner)
        require_basic_learning_step(value.step,owner)
        value.step.require_update_preparation(owner)
        return value
    from .basic_substrate import BasicSubstrateProposalSource,require_basic_substrate_proposal
    if type(value)is BasicSubstrateProposalSource:
        require_basic_substrate_proposal(value,owner)
        require_basic_learning_step(value.step,owner)
        value.step.require_update_preparation(owner)
        return value
    if type(value)is not BasicLearningProposalSource:
        from .basic_slow_subphase import BasicSlowRestoreSource,require_basic_slow_proposal
        if type(value)is BasicSlowRestoreSource:
            require_basic_slow_proposal(value,owner)
            require_basic_learning_step(value.step,owner)
            value.step.require_update_preparation(owner)
            return value
    if type(value) is not BasicLearningProposalSource or value not in _PROPOSALS or value.owner is not owner:
        raise TypeError("Basic compressed proposal has no actual privately issued derivative source")
    require_basic_learning_step(value.step, owner)
    value.step.require_update_preparation(owner)
    return value


class BasicLearningProposalSource:
    """No list of decoded weights: replacement trits exist for one group."""
    def __init__(self, key, step, owner):
        if key is not _KEY: raise TypeError("Basic proposal source requires its actual logical step")
        self.step, self.owner = step, owner
        self._seen = set()
        row = step.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives WHERE owner=?", (owner.owner_id,)).fetchone()
        self.group_count = row[0]
        _PROPOSALS.add(self)
    def descriptors(self):
        require_basic_proposal_source(self, self.owner)
        for stream, group, trits in self.step.controller.basic_groups.group_specs(self.owner):
            spec = self.owner.layout.weights if stream == "weights" else self.owner.layout.bias_stream
            if spec is None or group_bit_span(spec, group).trits != trits:
                raise RuntimeError("Basic compressed proposal changed its exact gradient geometry")
            yield BasicGroupReplacement(stream, group, None)
    def replacement(self, stream, group, spec, span, covering):
        require_basic_proposal_source(self, self.owner)
        key = stream, group
        if key in self._seen: raise RuntimeError("Basic stochastic group cannot be planned twice")
        self._seen.add(key)
        gradient = self.step.controller.basic_groups.group_gradient(self.owner, stream, group, span.trits)
        scale_factor=self.step.gradient_scale*self.step._gradient_clip_scale*self.step._post_clip_update_scale
        if scale_factor != 1.: gradient.mul_(scale_factor)
        if not math.isfinite(scale_factor)or not bool(torch.isfinite(gradient).all()):
            raise ValueError("Basic post-clip update scale exceeds finite logical derivative arithmetic")
        from .basic_ternary_codec import _group_rank
        import struct
        rank, old = _group_rank(covering, span), []
        for _index in range(span.trits): rank, digit = divmod(rank, 3); old.append(digit - 1)
        scales = self.owner._basic_scales_le if stream == "weights" else self.owner._basic_bias_scales_le
        scale = struct.unpack("<e", self.owner._read_bytes(scales, group * 2, 2))[0]
        probability = -torch.expm1(-gradient.abs() * (self.step.rate / scale))
        if self.step._planning_source is not None:
            raise RuntimeError("Basic stochastic source cannot recursively replace its original group")
        self.step._planning_source = self
        try:
            draws = learning_rand((span.trits,), device="cpu", dtype=torch.float32, generator=self.step.domain._generator)
        finally:
            self.step._planning_source = None
        return tuple(max(-1, min(1, value + (1 if float(gradient[index]) < 0 else -1 if float(gradient[index]) > 0 else 0)))
            if bool(draws[index] < probability[index]) else value for index, value in enumerate(old))


class BasicNapResetProposalSource:
    """Native constructor-distribution reset, one real <=128-trit group.

    No loss gradient, invented optimizer credit or floating learned authority
    is involved. The same original Step publishes the selected canonical
    pairs and its actual advanced private RNG or restores both on failure.
    """
    def __init__(self, key, step, owner, initial_level):
        if key is not _KEY: raise TypeError("Basic native reset needs its actual private Step issuer")
        self.step, self.owner, self.initial_level = step, owner, initial_level
        self.group_count = owner.layout.weights.groups
        self._seen = set()
        _PROPOSALS.add(self)

    def descriptors(self):
        require_basic_proposal_source(self, self.owner)
        for group in range(self.group_count): yield BasicGroupReplacement("weights", group, None)

    def replacement(self, stream, group, spec, span, covering):
        require_basic_proposal_source(self, self.owner)
        if stream != "weights" or group in self._seen or not 0 <= group < self.group_count:
            raise RuntimeError("Basic reset cannot plan a foreign or repeated native group")
        self._seen.add(group)
        if self.initial_level == 0: return (0,) * span.trits
        if self.step._planning_source is not None: raise RuntimeError("Basic reset RNG source cannot reenter")
        self.step._planning_source = self
        try:
            values = self.step._random.draw((span.trits,), dtype=torch.int8, device="cpu", trits=True)
            return tuple(int(value) for value in values.tolist())
        finally: self.step._planning_source = None


class _Cursor:
    def __init__(self, value, access, controller): self.value, self.access, self.controller = value, access, controller
    def fetchone(self):
        with self.access.step.callback_lock:
            self.access.require("sql-read", self.controller)
            return self.value.fetchone()
    def __iter__(self): return self
    def __next__(self):
        value = self.fetchone()
        if value is None: raise StopIteration
        return value


class _Connection:
    def __init__(self, value, access, controller): self.value, self.access, self.controller = value, access, controller
    def execute(self, *args):
        with self.access.step.callback_lock:
            self.access.require("sql", self.controller)
            return _Cursor(self.value.execute(*args), self.access, self.controller)
    def executescript(self, *args):
        with self.access.step.callback_lock:
            self.access.require("sql", self.controller)
            return _Cursor(self.value.executescript(*args), self.access, self.controller)
    def commit(self):
        with self.access.step.callback_lock:
            self.access.require("sql", self.controller)
            return self.value.commit()
    def close(self):
        with self.access.step.callback_lock:
            self.access.require("close", self.controller)
            return self.value.close()


class BasicControllerAccess:
    def __init__(self, key, step):
        if key is not _KEY: raise TypeError("Basic controller access has no public issuer")
        self.step, self.controller = step, None
        _ACCESS.add(self)
    def open(self, controller, path):
        if self not in _ACCESS or self.controller is not None or not self.step._opening or self.step._admitting:
            raise RuntimeError("Basic controller connection has no actual prepaid opening scope")
        self.controller = controller
        self.step.controller = controller
        with self.step.callback_lock:
            return _Connection(sqlite3.connect(path, check_same_thread=False), self, controller)
    def require(self, action, controller, owner=None):
        require_basic_learning_step(self.step, owner)
        if self not in _ACCESS or self.controller is not controller or self.step._admitting:
            raise RuntimeError("Basic journal callback has no same-source authority during admission")
        if self.step in _JOURNAL_ORIGINS: _require_journal_backing(self.step)
        if owner is not None: require_basic_owner_resource_coverage(self.step, owner)
        if threading.get_ident() != self.step._thread:
            binding = current_basic_backward_binding()
            if (binding is None or binding.step is not self.step or self.step.phase != "collecting"
                    or not self.step.callback_lock._is_owned()):
                raise RuntimeError("Basic SQL worker has no exact original forward-issued callback")
        self.step.snapshot.require_step(self.step)
        if action == "stage-basic-group":
            if owner is None: raise RuntimeError("Basic derivative staging omitted its exact canonical owner")
            self.step.require_parameter_write(owner)
        if self.step.phase not in ("preparing", "collecting", "planning", "applying", "published", "restoring", "closing"):
            raise RuntimeError("Basic journal is outside its exact live step phase")


def _growth_resource_layouts(step, source):
    """Only the three existing real append issuers, never callbacks/JSON."""
    if step in _PARAMETER_PARTITIONS or step in _CAPTURE_ONLY_STEPS:
        raise RuntimeError("Basic frozen learning must finish before a new topology append")
    from .basic_brain_growth import BasicBrainGrowthScope, require_basic_brain_growth
    from .basic_substrate import BasicSubstrateBirth, _BIRTH_ORIGINS, _BIRTHS, _CURRENT as memory_current
    from .basic_router_batch import BasicRouterBlockBirth, _BLOCK_BIRTHS, _APPEND_ORIGINS
    if type(source) is BasicBrainGrowthScope:
        require_basic_brain_growth(source).require_active()
        if source.step is not step or source.restore_source is not None or source.phase != "preparing":
            raise TypeError("Basic growth resources lost their actual live decoder append")
        layouts = tuple((recipe.declaration.qualified_name, recipe.declaration.layout) for recipe in source.recipes)
    elif type(source) is BasicSubstrateBirth:
        original = _BIRTH_ORIGINS.get(source)
        if (source not in _BIRTHS or original is None or source.batch is not original[0]
                or source.domain is not original[1] or source.declaration is not original[2]
                or source.codes is not original[3] or source.scales is not original[4]
                or source.role != original[5] or source.index != original[6]
                or threading.get_ident() != original[7] or memory_current.get() is not source.batch
                or source.batch.step is not step or source not in source.batch.appended):
            raise TypeError("Basic memory resource extension has no original actual birth")
        source.batch.ensure()
        layouts = ((source.declaration.qualified_name, source.declaration.layout),)
    elif type(source) is BasicRouterBlockBirth:
        append = source.append; original = _APPEND_ORIGINS.get(append)
        if (source not in _BLOCK_BIRTHS or original is None or append.source is not source
                or original[0] is not append.tick or original[1] is not append.topology
                or original[2] != append.key or original[3] is not append.recipe or original[4] is not source
                or append.tick.step is not step or source.domain is not step.domain
                or source.declaration.layout is not append.recipe.layout
                or source.declaration.qualified_name != append.recipe.qualified_name):
            raise TypeError("Basic router resource extension has no original actual zero birth")
        append.tick.require()
        layouts = ((source.declaration.qualified_name, source.declaration.layout),)
    else:
        raise TypeError("Basic resource extension requires an actual decoder/router/memory append issuer")
    if not layouts or any(name in step.owners for name, _layout in layouts):
        raise RuntimeError("Basic appended resources must precede their actual child registration")
    return layouts


def _journal_fingerprint(connection):
    """Bounded row streaming of the SAME two existing derivative tables."""
    schema = tuple(connection.execute("SELECT name,sql FROM sqlite_master WHERE type='table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"))
    allowed = {"basic_derivatives": "owner,stream,group_index,trits,gradient",
        "basic_slow_before": "owner,stream,group_index,trits,packed,sha256"}
    if any(name not in allowed for name, _sql in schema):
        raise BasicSourceIntegrityError("Basic journal backing changed its closed existing table schema")
    digest = hashlib.sha256(json.dumps(schema, separators=(",", ":")).encode("utf-8"))
    for name, _sql in schema:
        for row in connection.execute("SELECT " + allowed[name] + " FROM " + name + " ORDER BY owner,stream,group_index"):
            for value in row:
                if type(value) is bytes: tag, data = b"B", value
                elif type(value) is str: tag, data = b"S", value.encode("utf-8")
                elif type(value) is int: tag, data = b"I", str(value).encode("ascii")
                else: raise TypeError("Basic journal contains a foreign non-group value")
                digest.update(tag); digest.update(len(data).to_bytes(8, "little")); digest.update(data)
    return digest.digest()


def _require_journal_backing(step):
    origin, current = _JOURNAL_ORIGINS.get(step), _JOURNAL_BACKINGS.get(step)
    if (origin is None or current is None or origin[2] is not step.source_token
            or origin[0]() is None or origin[1]() is None):
        raise BasicSourceIntegrityError("Basic journal lost its actual original proxy/controller binding")
    proxy, controller = origin[0](), origin[1]()
    if proxy.controller is not controller or proxy.access.step is not step:
        raise BasicSourceIntegrityError("Basic journal proxy/controller identity changed")
    if (type(proxy.access) is not BasicControllerAccess or proxy.access not in _ACCESS
            or proxy.access is not origin[3]()):
        raise BasicSourceIntegrityError("Basic journal replaced its original actual SQL access guard")
    pending = _JOURNAL_TRANSITIONS.get(step)
    if pending is not None:
        state = _GROWTH_RESOURCE_STATE.get(pending)
        if (state is None or pending.step is not step or
                not (step._admitting or _RESOURCE_RETIREMENT.get() is step and step._closing)
                or proxy.value not in (current[0], state["new_raw"])
                or step._spill not in (current[1], state["new_spill"])
                or controller.database_path not in (current[2], str(state["spill_path"]))
                or controller.directory not in (current[3], None if state["spill_path"] is None else state["spill_path"].parent)):
            raise BasicOwnerCleanupPending(pending, RuntimeError("Basic same-journal physical transition remains unsettled"))
    elif (proxy.value is not current[0] or step._spill is not current[1]
            or controller.database_path != current[2] or controller.directory != current[3]
            or current[1] is not None and current[1].path != Path(current[2])):
        raise BasicSourceIntegrityError("Basic journal backing changed without its actual physical-copy issuer")
    return proxy


class _GrowthResourceReservation:
    """Additional real grants for ONE original same-Step append source."""
    def __init__(self, key, step, source, layouts):
        if key is not _KEY: raise TypeError("Basic growth resource custody has no external issuer")
        from .basic_substrate import _Admission
        self.step, self.source, self.layouts, self.snapshot = step, source, layouts, step.snapshot
        self.policy, self.thread, self.token = step.policy, threading.get_ident(), step.source_token
        self.controller, self.proxy = step.controller, step.controller.database
        if type(self.proxy) is not _Connection or self.proxy.access not in _ACCESS or self.proxy.access.step is not step:
            raise TypeError("Basic journal extension lost its actual guarded controller connection")
        self.original_raw, self.new_raw, self.new_spill = self.proxy.value, None, None
        self.control, self.journal = None, None
        self.journal_delta = sum(12 * layout.logical_parameters + 2 * layout.payload_bytes for _name, layout in layouts)
        self.target_journal_bytes = 1048576 + sum(12 * owner.layout.logical_parameters + 2 * owner.layout.payload_bytes
            for owner in step.owners.values()) + self.journal_delta
        _GROWTH_RESOURCE_ORIGINS[self] = (step, source, layouts, self.snapshot, self.policy, self.token,
            self.thread, self.controller, self.proxy, self.original_raw, self.journal_delta, self.target_journal_bytes)
        _GROWTH_RESOURCES[source] = self; step._growth_resources.append(self)
        _GROWTH_RESOURCE_STATE[self] = {"control": None, "journal": None,
            "new_raw": None, "new_spill": None, "spill_path": None, "spill_identity": None}
        self.control = _Admission(self.policy); _GROWTH_RESOURCE_STATE[self]["control"] = self.control
        self.journal = _Admission(self.policy); _GROWTH_RESOURCE_STATE[self]["journal"] = self.journal

    def require(self, *, binding=None):
        origin = _GROWTH_RESOURCE_ORIGINS.get(self)
        state = _GROWTH_RESOURCE_STATE.get(self)
        if (type(self) is not _GrowthResourceReservation or origin is None or state is None
                or any(current is not expected for current, expected in zip((self.step,self.source,self.layouts,
                    self.snapshot,self.policy,self.token,self.controller,self.proxy,self.original_raw),
                    (*origin[:6],*origin[7:10]))) or self.thread != origin[6]
                or self.journal_delta != origin[10] or self.target_journal_bytes != origin[11]
                or _GROWTH_RESOURCES.get(self.source) is not self or self not in self.step._growth_resources
                or self.step.snapshot is not self.snapshot or self.snapshot.source_token is not self.token
                or self.proxy.access.step is not self.step
                or self.proxy.controller is not self.controller
                or any(getattr(self,name) is not state[name] for name in ("control","journal","new_raw","new_spill"))):
            raise BasicSourceIntegrityError("Basic growth resources lost their exact original Step/proxy/source custody")
        if threading.get_ident() != self.thread:
            from .basic_autograd import require_basic_backward_binding
            require_basic_backward_binding(binding)
            if (_CALLBACK.get() is not binding or binding.step is not self.step
                    or not self.step.callback_lock._is_owned()):
                raise RuntimeError("Basic resource metadata has no original forward-issued worker callback")
        if self.new_spill is not None:
            if self.new_spill.path != state["spill_path"]:
                raise BasicSourceIntegrityError("Basic copied journal changed its original selected path")
            if state["spill_identity"] is not None and self.new_spill.path.exists():
                value = self.new_spill.path.lstat()
                if self.new_spill.path.is_symlink() or (value.st_dev, value.st_ino) != state["spill_identity"]:
                    raise BasicSourceIntegrityError("Basic copied journal changed its original actual inode")
        require_basic_learning_step(self.step)
        if self.step not in _JOURNAL_CLOSED: _require_journal_backing(self.step)
        return self

    @contextmanager
    def callback(self):
        self.require()
        step = self.step
        if step._admitting: raise RuntimeError("Basic growth journal admission cannot reenter")
        before = step.trial_rng_state()
        self.snapshot._require_current(verify_bytes=True)
        step._admitting = True
        error = None
        try:
            with self.snapshot._activity_callback(): yield
        except BaseException as failure:
            error = failure
            raise
        finally:
            step._admitting = False
            try:
                self.require(); self.snapshot._require_current(verify_bytes=True)
                if not torch.equal(step.trial_rng_state(), before):
                    raise BasicSourceIntegrityError("Basic growth resource callback changed its owned trial RNG")
            except BaseException as cleanup:
                if error is not None: cleanup.operation_error = error
                cleanup.retirement_owner = step
                raise

    def _allocate_spill(self):
        from .drive_pool import DrivePoolManager, PlacedSpillLease
        try:
            self.new_spill = self.policy.allocate_spill_file(_safe_bytes(self.target_journal_bytes),
                "Basic same-controller grown derivative journal", ".activity")
            _GROWTH_RESOURCE_STATE[self]["new_spill"] = self.new_spill
            if self.new_spill is not None: _GROWTH_RESOURCE_STATE[self]["spill_path"] = self.new_spill.path
        except BaseException as error:
            # Retain the allocator's actual original object on a lost RETURN;
            # never manufacture a replacement lease from a token/JSON flag.
            trace = error.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                if frame.f_code is DrivePoolManager.allocate.__code__ and frame.f_locals.get("self").policy is self.policy:
                    value = frame.f_locals.get("lease")
                    if type(value) is PlacedSpillLease:
                        self.new_spill = value; _GROWTH_RESOURCE_STATE[self]["new_spill"] = value
                        _GROWTH_RESOURCE_STATE[self]["spill_path"] = value.path
                trace = trace.tb_next
            raise
        if self.new_spill is None:
            raise RuntimeError("Basic grown derivative journal requires its enabled selected-drive allocator")

    def _migrate(self):
        step = self.step
        if step._spill is not None: raise RuntimeError("Basic RAM journal migration cannot replace an existing backing")
        if self.original_raw.in_transaction: raise RuntimeError("Basic journal cannot migrate an uncommitted SQL transaction")
        before = _journal_fingerprint(self.original_raw)
        self._allocate_spill()
        descriptor = self.new_spill.open()
        try:
            observed = os.fstat(descriptor)
            _GROWTH_RESOURCE_STATE[self]["spill_identity"] = observed.st_dev, observed.st_ino
            self.new_raw = sqlite3.connect(str(self.new_spill.path), check_same_thread=False)
            _GROWTH_RESOURCE_STATE[self]["new_raw"] = self.new_raw
        finally: os.close(descriptor)
        for statement in ("PRAGMA journal_mode=MEMORY", "PRAGMA mmap_size=0", "PRAGMA temp_store=MEMORY",
                          "PRAGMA cache_size=-256", "PRAGMA synchronous=FULL"):
            self.new_raw.execute(statement)
        # Bounded backup transfer plus the existing <=512KiB journal window. No
        # decoded weights/new controller/Step or persistent parallel store.
        page_bytes = int(self.original_raw.execute("PRAGMA page_size").fetchone()[0])
        if not 512 <= page_bytes <= 65536: raise BasicSourceIntegrityError("Basic journal has an unsupported actual SQLite page extent")
        from .basic_native_factory import _COMPONENT_ORIGINS, basic_brain_binding
        component = _COMPONENT_ORIGINS.get(step.domain)
        brain = basic_brain_binding(step.domain)[0] if component is not None and component[0] == "brain-v1" else None
        def progress(*_args):
            # Whole raw bytes are sealed before/after this one copy, not
            # rescanned once per SQLite page of a potentially large journal.
            self.snapshot._require_current()
            cancellation = None if brain is None else getattr(brain, "_learning_cancel_check", None)
            if cancellation is not None and cancellation():
                from .brain import ChatGenerationCancelled
                raise ChatGenerationCancelled("same-journal growth offload was cancelled before child admission")
        self.original_raw.backup(self.new_raw, pages=max(1, min(16, 262144 // page_bytes)), progress=progress)
        if _journal_fingerprint(self.original_raw) != before or _journal_fingerprint(self.new_raw) != before:
            raise BasicSourceIntegrityError("Basic grown journal copy changed existing derivatives/slow-before rows")
        self.new_spill.commit(path=self.new_spill.path,
            promised_bytes=max(self.target_journal_bytes, self.new_spill.promised_bytes), retain_open_backing=True)
        _JOURNAL_TRANSITIONS[step] = self  # BEFORE either actual backing pointer may change.
        step._spill = self.new_spill  # Same actor retains backing BEFORE proxy adoption.
        if self.proxy.value is not self.original_raw: raise BasicSourceIntegrityError("Basic original journal proxy changed before backing adoption")
        self.proxy.value = self.new_raw
        self.controller.database_path = str(self.new_spill.path)
        self.controller.directory = self.new_spill.path.parent
        self.original_raw.close()  # Actual old allocation retires BEFORE its RAM promise shrinks.
        step._journal_ram.shrink_pending(524288)
        for value in step._growth_resources:
            if value.journal is not None:
                value.journal.close(); value.journal = None
                _GROWTH_RESOURCE_STATE[value]["journal"] = None
        _JOURNAL_BACKINGS[step] = (self.new_raw, self.new_spill,
            str(self.new_spill.path), self.new_spill.path.parent)
        _JOURNAL_TRANSITIONS.pop(step, None)

    def prepare(self):
        from .basic_tables import _known_table_ram_refusal
        from .shared_resource_ledger import SharedQuotaPause
        with self.callback(): self.control.reserve(_safe_bytes(len(self.layouts) * 16384), "Basic appended same-Step control custody")
        if self.step._spill is not None:
            try:
                with self.callback(): self.step._spill.extend_promise(self.target_journal_bytes,
                    "Basic appended same-journal derivative capacity")
            except SharedQuotaPause as error:
                raise NeuralStateResourcePause(str(error), {**error.status, "paused": True, "recoverable": True}) from error
            with self.callback(): self.journal.close()
            self.journal = None; _GROWTH_RESOURCE_STATE[self]["journal"] = None
        else:
            amount, purpose = _safe_bytes(self.journal_delta), "Basic appended RAM-first derivative capacity"
            try:
                with self.callback(): self.journal.reserve(amount, purpose)
            except NeuralStateResourcePause as error:
                if not _known_table_ram_refusal(error, self.policy, amount, purpose): raise
                with self.callback():
                    self.journal.close(); self.journal = None
                    _GROWTH_RESOURCE_STATE[self]["journal"] = None
                    self._migrate()
        self.require()
        if _growth_resource_layouts(self.step, self.source) != self.layouts:
            raise BasicSourceIntegrityError("Basic actual append layouts changed during resource extension")
        _GROWTH_RESOURCE_READY.add(self)
        return self

    def close(self):
        if self in _GROWTH_RESOURCE_CLOSED:
            _finish_growth_resource_close(self)
            return
        self.require()
        if (_RESOURCE_RETIREMENT.get() is not self.step or not self.step._closing
                or self.step.phase != "closing" or self.step.controller is not None):
            raise TypeError("Basic appended grants retire only after actual same-controller close ACK")
        if self.new_raw is not None: self.new_raw.close()
        if self.proxy.value is not self.original_raw: self.original_raw.close()
        if self.new_spill is not None and self.step._spill is not self.new_spill:
            if self.new_spill.path.exists() and not self.new_spill.owns_path(self.new_spill.path):
                raise BasicSourceIntegrityError("Basic unadopted journal backing changed")
            self.new_spill.path.unlink(missing_ok=True)
            self.new_spill.backing_closed(); self.new_spill.release(); self.new_spill = None
            _GROWTH_RESOURCE_STATE[self]["new_spill"] = None
        for field in ("journal", "control"):
            value = getattr(self, field)
            if value is not None:
                # Known Step retirement is cleanup-only; no source grant.
                self.step._admitting = True
                try:
                    with self.snapshot._activity_callback(): value.close()
                finally: self.step._admitting = False
                setattr(self, field, None)
                _GROWTH_RESOURCE_STATE[self][field] = None
        _GROWTH_RESOURCE_READY.discard(self); _GROWTH_RESOURCE_CLOSED.add(self)
        _finish_growth_resource_close(self)


def _finish_growth_resource_close(value):
    if value not in _GROWTH_RESOURCE_CLOSED:
        raise TypeError("Basic appended grant cleanup has no original completed retirement receipt")
    if value.source is not None:
        if _GROWTH_RESOURCES.get(value.source) is value: _GROWTH_RESOURCES.pop(value.source, None)
    _GROWTH_RESOURCE_ORIGINS.pop(value, None); _GROWTH_RESOURCE_STATE.pop(value, None)
    value.step = value.source = value.snapshot = value.policy = value.controller = value.proxy = None
    value.original_raw = value.new_raw = value.new_spill = None; value.layouts = ()


def reserve_basic_owner_append(step, source):
    """Budget consistency only; does not issue any owner/compute/Root grant."""
    require_basic_learning_step(step)
    if (_ACTIVE.get() is not step or _CALLBACK.get() is not None or step.phase != "collecting"
            or step._admitting or step._closing or step._failed or step._bindings):
        raise RuntimeError("Basic append reservation needs its original collecting Step")
    previous = _GROWTH_RESOURCES.get(source)
    if previous is not None:
        if previous.step is not step: raise BasicSourceIntegrityError("Basic append borrowed another actual Step's resource grants")
        previous.require()
        if previous not in _GROWTH_RESOURCE_READY: raise BasicOwnerCleanupPending(previous, RuntimeError("Basic append resource fate remains unknown"))
        return previous
    layouts = _growth_resource_layouts(step, source)
    reservation = _GrowthResourceReservation(_KEY, step, source, layouts)
    try: reservation.prepare()
    except BaseException as error:
        step.mark_failed(); error.retirement_owner = step
        raise
    from .basic_brain_growth import BasicBrainGrowthScope
    if type(source) is BasicBrainGrowthScope and source.entry.kind == "nap-expert":
        # Classification follows the exact validated birth issuer above. It
        # is read later by actual autograd workers without borrowing the
        # construction thread's private mutation capability.
        _NAP_APPEND_RESOURCES.add(reservation)
    coverage = _ADDED_RESOURCE_OWNERS.setdefault(step, {})
    for name, layout in layouts: coverage[(name, id(layout))] = reservation
    return reservation


def require_basic_owner_resource_coverage(step, owner):
    original = _INITIAL_RESOURCE_OWNERS.get(step, {})
    if original.get(owner.owner_id) is owner: return
    value = _ADDED_RESOURCE_OWNERS.get(step, {}).get((owner.owner_id, id(owner.layout)))
    if value is None or value not in _GROWTH_RESOURCE_READY:
        raise BasicSourceIntegrityError("Basic added-owner derivatives lack their actual same-Step journal reservation")
    binding = None if threading.get_ident() == value.thread else current_basic_backward_binding()
    if binding is not None and binding.owner is not owner:
        raise BasicSourceIntegrityError("Basic resource metadata borrowed another owner's actual backward callback")
    value.require(binding=binding)


def basic_learning_growth_resource_leases(step):
    require_basic_learning_step(step)
    control, journal = [], []
    for value in step._growth_resources:
        value.require()
        if value not in _GROWTH_RESOURCE_READY:
            raise BasicOwnerCleanupPending(value, RuntimeError("Basic appended resource admission is unsettled"))
        if value.control is not None and value.control.lease is not None: control.append(value.control.lease)
        if value.journal is not None and value.journal.lease is not None: journal.append(value.journal.lease)
    return tuple(control), tuple(journal)


class _OwnedRandom:
    """Phase-guarded learning_rand delegate over ONE private trial generator."""
    def __init__(self, step): self.step, self.drawing = step, False
    def transfer(self, value, device):
        step = require_basic_learning_step(self.step)
        if (type(value) is not torch.Tensor or value.device.type != "cpu" or torch.device(device).type != "cpu"
                or _ACTIVE.get() is not step or step._admitting or step.phase != "collecting"
                or threading.get_ident() != step._thread or _CALLBACK.get() is not None):
            raise RuntimeError("Basic learner transfer has no exact original CPU activity route")
        step.snapshot.require_original(step)
        return value  # Same actual CPU storage; no hidden copy/device fallback.
    def reserve_conversion(self, _size):
        raise RuntimeError("Basic learner dtype conversion needs an actual source-bound conversion adapter")
    def draw(self, shape, *, dtype, device, normal=False, generator=None, trits=False):
        step = require_basic_learning_step(self.step)
        step._require_activity_retired()
        actual_generator = step.require_trial_generator()
        if (self.drawing or step._admitting or step._failed or step.phase not in ("collecting", "planning")
                or threading.get_ident() != step._thread or _ACTIVE.get() is not step or _CALLBACK.get() is not None
                or torch.device(device).type != "cpu" or dtype != (torch.int8 if trits else torch.float32)
                or type(trits) is not bool or trits and (normal or step.phase != "planning")
                or generator not in (None, step.domain._generator, actual_generator)
                or type(shape) not in (tuple, torch.Size) or any(type(value) is not int or value < 0 for value in shape)
                or step.phase == "planning" and (normal or len(shape) != 1 or not 1 <= shape[0] <= 128)):
            raise RuntimeError("Basic learner draw has no actual bounded owned-RNG planning scope")
        if step.phase == "planning":
            source = step._planning_source
            from .basic_router_batch import BasicRouterProposalSource
            if type(source)not in(BasicLearningProposalSource,BasicRouterProposalSource,BasicNapResetProposalSource):
                raise RuntimeError("Basic packed draw has no exact private source type")
            if trits != (type(source) is BasicNapResetProposalSource):
                raise RuntimeError("Basic native reset and stochastic-gradient RNG policies cannot be interchanged")
            require_basic_proposal_source(source,source.owner)
            if (source.step is not step or step.owners.get(source.owner.owner_id) is not source.owner
                    or source.owner._active_update is None
                    or source.owner._active_update._learning_source is not source
                    or source.owner._active_update._busy):
                raise RuntimeError("Basic packed draw has no exact current original proposal group")
        step.snapshot.require_original(step)
        self.drawing = True
        promise = None
        try:
            if step.phase == "planning":
                # The actual step's original control lease prepays these
                # <=128 F32 draws and simultaneous logical group temporaries.
                # There is no per-group quota callback or all-owner scan.
                if trits:
                    return torch.randint(0, 3, shape, dtype=torch.int8, device="cpu", generator=actual_generator) - 1
                return torch.rand(shape, dtype=torch.float32, device="cpu", generator=actual_generator)
            promise = _BasicOutputStorage(next(iter(step.owners.values())))
            trial_before=None if step.domain._connected_rng_bank is None else step.trial_rng_state()
            step._admitting = True
            try:
                promise.lease = step.policy.reserve_ram(math.prod(shape) * 4 + 4096,
                    "Basic actual owned learner random activity")
            finally: step._admitting = False
            step.snapshot.require_original(step)
            if trial_before is not None and not torch.equal(step.trial_rng_state(),trial_before):
                raise BasicSourceIntegrityError("Basic actual random admission changed another original regional trial stream")
            method = torch.randn if normal else torch.rand
            if step.require_trial_generator() is not actual_generator:
                raise BasicSourceIntegrityError("Basic random admission replaced its original owned trial generator")
            value = method(shape, dtype=torch.float32, device="cpu", generator=actual_generator)
            promise.bind(value)
            return value
        finally:
            self.drawing = False
            if promise is not None: promise.close()


class BasicLearningStep:
    def __init__(self, key, domain, snapshot, *, learning_rate, scratch, capture_only=False):
        if key is not _KEY: raise TypeError("Basic learning step has no public/serialized issuer")
        if type(capture_only) is not bool: raise ValueError("Basic derivative capture policy must be boolean")
        if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("Basic rate must be finite/nonnegative")
        if domain._learning_step is not None:
            raise RuntimeError("Basic original domain still owns another retained learning step")
        self.domain, self.policy, self.pager, self.snapshot = domain, domain.policy, domain.pager, snapshot
        self.owners, self.source_token = dict(snapshot.owners), snapshot.source_token
        self.step_id, self.rate = uuid.uuid4().hex, float(learning_rate)
        self.gradient_scale = 1.0
        self._gradient_clip_scale = 1.0
        self._post_clip_update_scale = 1.0
        self.phase, self._thread = "preparing", threading.get_ident()
        self.callback_lock = threading.RLock()
        self._admitting = self._opening = self._closing = self._failed = self._closed = False
        self.controller, self._journal_ram, self._spill, self._directory = None, None, None, None
        self._lease, self._trial_generator, self.autograd_trigger = None, None, None
        self._bindings, self._proposals, self._activities = [], [], ()
        self._planning_source, self._backward_ready = None, False
        self._slow_subphase=None
        self._growth_resources=[]
        self._snapshot_retiring = False
        self._retained_activity_lease = None
        self._retained_activity_error = None
        self._random, self._head, self._own_snapshot = _OwnedRandom(self), None, False
        self._scratch = max(128, int(scratch))
        self.working_pager = domain._working_pager
        if self.working_pager is None or self.working_pager.resource_policy is not self.policy:
            raise RuntimeError("Basic learning has no actual same-policy working-activity pager")
        _STEPS.add(self); _CUSTODY.add(self)
        if capture_only: _CAPTURE_ONLY_STEPS.add(self)
        domain._learning_step = self
        snapshot.bind_step(self)

    def freeze_parameters_except(self, writable_owners):
        """Bind an immutable write partition before this wave's first forward.

        Frozen owners remain genuine participants: their unchanged native
        contacts still compute forward values and input adjoints. Only the
        selected exact owner objects may submit canonical derivatives or
        update proposals. Nap must supply its genuinely grown A/B owners;
        this internal primitive does not claim that arbitrary selected owners
        are new capacity. Ordinary post-Nap waves install the complete slow
        contact exclusion first; this explicit selection may replace that
        default once, before any causal work. Never-Nap waves have no default.
        """
        require_basic_learning_step(self)
        if (type(writable_owners) is not tuple or self in _PARAMETER_PARTITIONS
                or self in _ORDINARY_NAP_FROZEN and self not in _DEFAULT_PARAMETER_PARTITIONS
                or self.phase != "collecting" or _ACTIVE.get() is not self
                or threading.get_ident() != self._thread or _CALLBACK.get() is not None
                or self._admitting or self._closing or self._failed or self._bindings
                or self._proposals or self._backward_ready or self._slow_subphase is not None):
            raise RuntimeError("Basic parameter partition must be issued once before any causal work")
        if (len(set(map(id, writable_owners))) != len(writable_owners)
                or any(type(owner) is not BasicPackedOwner
                    or self.owners.get(owner.owner_id) is not owner for owner in writable_owners)):
            raise ValueError("Basic writable selection must contain distinct actual same-step owners")
        if self.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0]:
            raise RuntimeError("Basic parameter partition cannot hide already staged derivatives")
        self.snapshot.require_original(self, verify_bytes=True)
        selected = frozenset(writable_owners)
        _PARAMETER_PARTITIONS[self] = _ParameterPartition(self.domain, self.snapshot,
            self.source_token, self.owners, tuple(self.owners.items()), selected,
            tuple((owner, owner._canonical_state) for owner in self.owners.values() if owner not in selected))
        _DEFAULT_PARAMETER_PARTITIONS.discard(self)
        _ORDINARY_NAP_FROZEN.pop(self, None)

    def _install_ordinary_nap_partition(self):
        decoder = self.domain._root._modules.get("decoder")
        if decoder is None or decoder.__dict__.get("_nap_memory_present") is not True:
            return
        from .nap_state import ordinary_frozen_nap_modules
        modules = ordinary_frozen_nap_modules(decoder)
        frozen = frozenset(module for module in modules if type(module) is BasicPackedOwner)
        if not frozen or any(self.owners.get(owner.owner_id) is not owner for owner in frozen):
            raise BasicSourceIntegrityError("Basic ordinary Nap exclusion lacks its actual complete registered contacts")
        # This is an exclusion, not a consolidation allowlist. Native ordinary
        # decoder/router/memory growth can still append its real admitted fast
        # owners to this Step. Explicit Nap partitions remain immutable.
        _ORDINARY_NAP_FROZEN[self] = (self.domain, self.snapshot, self.source_token, frozen,
            tuple((owner, owner._canonical_state) for owner in frozen))
        _DEFAULT_PARAMETER_PARTITIONS.add(self)

    def reset_contact_owners(self, requests):
        """Select a reset-only wave: tuples of (actual bias-free owner, None/0).

        None uses the genuine Basic uniform ternary birth distribution; zero
        clears B. The Nap caller validates the receiving expert identity and
        owns the enclosing candidate fate. This is not a training workaround.
        """
        require_basic_learning_step(self)
        if (self in _CAPTURE_ONLY_STEPS or self in _NAP_RESETS or type(requests) is not tuple or not requests
                or any(type(row) is not tuple or len(row) != 2 for row in requests)):
            raise ValueError("Basic reset requires one nonempty exact reset-only native request")
        for owner, mode in requests:
            if (type(owner) is not BasicPackedOwner or self.owners.get(owner.owner_id) is not owner
                    or owner.layout.bias_stream is not None or not (mode is None or type(mode) is int and mode == 0)):
                raise ValueError("Basic Nap reset needs actual bias-free contacts and original random-A or zero-B recipes")
        self.freeze_parameters_except(tuple(owner for owner, _mode in requests))
        _NAP_RESETS[self] = requests

    def _parameter_partition(self, *, complete=False):
        partition = _PARAMETER_PARTITIONS.get(self)
        if partition is None: return None
        if (partition.domain is not self.domain or partition.snapshot is not self.snapshot
                or partition.source_token is not self.source_token or partition.owner_dictionary is not self.owners
                or len(partition.owners) != len(self.owners)
                or complete and tuple(self.owners.items()) != partition.owners):
            raise BasicSourceIntegrityError("Basic frozen partition lost its original complete owner/source boundary")
        return partition

    def parameter_updates_enabled(self, owner):
        require_basic_learning_step(self, owner)
        partition = self._parameter_partition()
        if partition is not None: return owner in partition.writable
        ordinary = _ORDINARY_NAP_FROZEN.get(self)
        if ordinary is None: return True
        if ordinary[:3] != (self.domain, self.snapshot, self.source_token):
            raise BasicSourceIntegrityError("Basic ordinary slow-memory policy lost its actual Step/source")
        if owner in ordinary[3]: return False
        appended = _ADDED_RESOURCE_OWNERS.get(self, {}).get((owner.owner_id, id(owner.layout)))
        if appended in _NAP_APPEND_RESOURCES: return False
        return True

    def require_parameter_write(self, owner):
        if not self.parameter_updates_enabled(owner):
            raise RuntimeError("Basic frozen owner cannot submit derivatives or canonical updates")

    def _verify_frozen_parameter_states(self):
        partition = self._parameter_partition(complete=True)
        if partition is not None and any(owner._canonical_state is not state
                for owner, state in partition.frozen_states):
            raise BasicSourceIntegrityError("Basic frozen canonical owner changed during selective learning")
        ordinary = _ORDINARY_NAP_FROZEN.get(self)
        if ordinary is not None and (ordinary[:3] != (self.domain, self.snapshot, self.source_token)
                or any(self.owners.get(owner.owner_id) is not owner or owner._canonical_state is not state
                    for owner, state in ordinary[4])):
            raise BasicSourceIntegrityError("Basic ordinary slow-memory contact changed during fast learning")

    def prepare(self):
        from .basic_parameter_accounting import basic_learning_reservation_costs
        costs = basic_learning_reservation_costs(self.owners.items())
        self._admitting = True
        try:
            self._lease = self.policy.reserve_ram(costs["stepControlRamBytes"],
                "Basic causal learner bounded activity/RNG/control")
        finally: self._admitting = False
        self.snapshot.require_original(self)
        self._window = bytearray(65536)
        self._window_address = ctypes.addressof(ctypes.c_ubyte.from_buffer(self._window))
        _WINDOWS[self] = self._window, self._window_address
        if self.domain._connected_rng_bank is None:
            self._trial_generator = torch.Generator(device="cpu")
            self._trial_generator.set_state(self.snapshot.rng_before)
        else:
            from .basic_connected_rng import basic_connected_rng_bank
            self._trial_generator=basic_connected_rng_bank(self.domain).prepare_trial(self)
        _TRIAL_GENERATORS[self] = self._trial_generator
        self.autograd_trigger = torch.zeros((), dtype=torch.float32, requires_grad=True)
        estimate = costs["ramFirstJournalBytes"]
        self._admitting = True
        try:
            try:
                self._journal_ram = self.policy.reserve_ram(estimate, "Basic existing collective RAM-first derivative journal")
                path = ":memory:"
                directory = self.pager.directory
            except NeuralStateResourcePause as error:
                from .basic_batch_snapshot import _known_ram_refusal
                if not _known_ram_refusal(error, self.policy): raise
                self._journal_ram = self.policy.reserve_ram(costs["boundedJournalRamBytes"], "Basic bounded selected-drive derivative journal window")
                # Existing private activity spill namespace; the contents
                # remain this SAME SQLite derivative controller, not a store.
                self._spill = self.policy.allocate_spill_file(estimate, "Basic existing collective derivatives", ".activity")
                if self._spill is None:
                    raise RuntimeError("Basic derivative spill requires its actual selected-drive allocator; no unowned parallel store")
                path, directory = str(self._spill.path), self._spill.path.parent
        finally: self._admitting = False
        self.snapshot.require_original(self)
        from .packed_collective import PackedCollectiveController
        self._opening = True
        try:
            context = SimpleNamespace(distributed=False, world_size=1, device=torch.device("cpu"), backend="local", is_rank_zero=True)
            access = BasicControllerAccess(_KEY, self)
            self.controller = PackedCollectiveController(self.owners, context, directory, None, reserve=self._reserve,
                database_path=path, journal_mode="MEMORY", basic_access=access)
            if self._spill is not None:
                self._spill.commit(path=Path(path), promised_bytes=max(estimate, self._spill.promised_bytes), retain_open_backing=True)
            _JOURNAL_ORIGINS[self] = (weakref.ref(self.controller.database), weakref.ref(self.controller),
                self.source_token, weakref.ref(access))
            _JOURNAL_BACKINGS[self] = (self.controller.database.value, self._spill,
                self.controller.database_path, self.controller.directory)
        finally: self._opening = False
        self.phase = "collecting"
        self.controller.begin(self.step_id)
        _INITIAL_RESOURCE_OWNERS[self] = dict(self.owners)
        return self

    def require_compute_entry(self, owner):
        from .basic_overlay import basic_overlay_projection_entry
        basic_overlay_projection_entry(owner, self)
        require_basic_learning_step(self, owner)
        if self._slow_subphase is not None:
            from .basic_slow_subphase import require_basic_slow_entry
            require_basic_slow_entry(self,"forward",owner)
        from .basic_brain_growth import basic_brain_growth_projection_entry
        basic_brain_growth_projection_entry(owner,self)
        from .basic_brain_factory import basic_brain_projection_entry
        basic_brain_projection_entry(owner,self)
        from .basic_liquid import cfc_projection_entry
        cfc_projection_entry(owner,self)
        from .basic_ltc import ltc_projection_entry
        ltc_projection_entry(owner, self)
        from .basic_router_runtime import router_projection_entry
        router_projection_entry(owner,self)
        self._require_activity_retired()
        if (self.phase != "collecting" or _ACTIVE.get() is not self or _CALLBACK.get() is not None
                or threading.get_ident() != self._thread or self._admitting or self._closing or self._failed):
            raise RuntimeError("Basic forward has no actual collecting source step")
        self.snapshot.require_original(self)

    def require_trial_generator(self,owner=None):
        require_basic_learning_step(self)
        value = _TRIAL_GENERATORS.get(self)
        if (value is None or self._trial_generator is not value or type(value) is not torch.Generator
                or value.device.type != "cpu"):
            raise BasicSourceIntegrityError("Basic step lost its privately witnessed original trial CPU generator")
        if self.domain._connected_rng_bank is not None:
            from .basic_connected_rng import basic_connected_rng_bank
            return basic_connected_rng_bank(self.domain).trial_generator(self,owner)
        return value

    def trial_rng_state(self):
        if self.domain._connected_rng_bank is None:return self.require_trial_generator().get_state()
        from .basic_connected_rng import basic_connected_rng_bank
        return basic_connected_rng_bank(self.domain).trial_state(self)

    def install_trial_rng_state(self,value):
        # Only the existing privately issued slow-rejection seam uses this
        # setter; no caller flag creates publication or rollback authority.
        from .basic_slow_subphase import require_basic_slow_restore
        actor=self._slow_subphase
        require_basic_slow_restore(actor,self.snapshot)
        if self.domain._connected_rng_bank is None:self.require_trial_generator().set_state(value)
        else:
            from .basic_connected_rng import basic_connected_rng_bank
            basic_connected_rng_bank(self.domain).install_trial(self,value)

    def require_binding(self, binding):
        require_basic_learning_step(self, binding.owner)
        self._require_activity_retired()
        if (binding.step is not self or binding not in self._bindings or self.phase != "collecting"
                or self._admitting or self._closing or self._failed or binding.backward_complete):
            raise RuntimeError("Basic callback lost its actual once-only forward/gradient source")
        self.snapshot.require_original(self)

    def retain_binding(self, binding):
        self.require_compute_entry(binding.owner)
        _CLIPPED_DERIVATIVES.pop(self,None)
        self._bindings.append(binding)
        _DEFAULT_PARAMETER_PARTITIONS.discard(self)
        from .basic_liquid import retain_cfc_projection_binding
        retain_cfc_projection_binding(self,binding)
        from .basic_router_runtime import enroll_router_binding
        enroll_router_binding(self,binding)

    def mark_failed(self): self._failed = True

    def set_gradient_scale(self, value):
        if self.phase != "collecting" or type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("Basic logical loss normalization needs its actual finite source-window scale")
        self.gradient_scale = float(value)
        _CLIPPED_DERIVATIVES.pop(self,None)

    def clip_grad_norm(self,max_norm):
        """Bounded logical F64 norm over the SAME flat128 journal.

        Only a scalar activity factor is retained. No floating learned
        weights, dense gradient matrix or optimizer moment is constructed.
        """
        require_basic_learning_step(self)
        if(type(max_norm)not in(int,float)or not math.isfinite(max_norm)or max_norm<0
                or _ACTIVE.get()is not self or _CALLBACK.get()is not None
                or threading.get_ident()!=self._thread or self.phase!="collecting"
                or self._admitting or self._closing or self._failed
                or any(not binding.backward_complete for binding in self._bindings)):
            raise RuntimeError("Basic logical clip requires all actual completed causal derivatives")
        _CLIPPED_DERIVATIVES.pop(self,None)
        self._post_clip_update_scale=1.
        self.snapshot.require_original(self,verify_bytes=True)
        with self.callback_lock,torch.no_grad():
            squared=0.
            for _owner,_stream,_group,gradient in self.controller.basic_groups.gradients():
                # <=128 F64 activity values, prepaid by the Step window.
                logical=gradient.to(dtype=torch.float64)*self.gradient_scale
                squared+=float(torch.sum(logical*logical).item())
                if not math.isfinite(squared):raise ValueError("Basic logical gradient norm overflowed")
            norm=math.sqrt(squared)
            self._gradient_clip_scale=min(1.,float(max_norm)/(norm+1e-6))
        self.snapshot.require_original(self,verify_bytes=True)
        _CLIPPED_DERIVATIVES[self]=(tuple(weakref.ref(binding)for binding in self._bindings),
            self.gradient_scale,self._gradient_clip_scale,weakref.ref(self.controller),self.source_token)
        return norm

    def set_post_clip_update_scale(self,value):
        """Actual objective rate multiplier AFTER the unscaled logical clip.

        This scalar activity is neither a new optimizer nor a learning-rate
        replacement. In particular, a configured zero rate remains zero.
        """
        require_basic_learning_step(self)
        clipped=_CLIPPED_DERIVATIVES.get(self)
        if(type(value)not in(int,float)or not math.isfinite(value)or value<=0
                or _ACTIVE.get()is not self or _CALLBACK.get()is not None
                or threading.get_ident()!=self._thread or self.phase!="collecting"
                or self._admitting or self._closing or self._failed or clipped is None
                or tuple(reference()for reference in clipped[0])!=tuple(self._bindings)
                or self.gradient_scale!=clipped[1]or self._gradient_clip_scale!=clipped[2]
                or clipped[3]()is not self.controller or clipped[4]is not self.source_token
                or any(not binding.backward_complete for binding in self._bindings)):
            raise RuntimeError("Basic objective update scale requires its same actually clipped derivative prefix")
        if not math.isfinite(self.rate*float(value)):
            raise ValueError("Basic objective update rate exceeds finite source arithmetic")
        self.snapshot.require_original(self)
        self._post_clip_update_scale=1. if self.rate==0 else float(value)

    def require_derivative_input_retirement(self,binding):
        require_basic_learning_step(self)
        if(_INPUT_RETIREMENT.get()!=(self,binding)or _ACTIVE.get()is not self
                or threading.get_ident()!=self._thread or not self._admitting
                or self._closing or self._failed or self.phase not in("collecting","published")
                or binding not in self._bindings or not binding.backward_complete
                or binding.owner._active_source is not None or binding.owner._active_update is not None):
            raise RuntimeError("Basic saved input has no actual completed derivative retirement actor")
        return self

    def retire_completed_derivative_inputs(self):
        """Release saved inputs after real backward, keep SAME SQL/RNG/head.

        Every binding remains strongly held until its own cleanup ACK; an
        exception blocks further work rather than dropping earlier custody.
        """
        require_basic_learning_step(self)
        if(_ACTIVE.get()is not self or _CALLBACK.get()is not None or self._admitting or self._closing or self._failed
                or threading.get_ident()!=self._thread or self.phase not in("collecting","published")
                or any(not value.backward_complete for value in self._bindings)):
            raise RuntimeError("Basic saved input retirement cannot overtake any original causal backward")
        self.snapshot.require_step(self,verify_bytes=True)
        self._admitting=True
        try:
            for binding in reversed(self._bindings):
                token=_INPUT_RETIREMENT.set((self,binding))
                try:binding.close()
                finally:_INPUT_RETIREMENT.reset(token)
            self._bindings.clear()
            for owner in self.owners.values():owner._cleanup_learning_outputs(self)
        except BaseException:
            self._failed=True
            raise
        finally:self._admitting=False
        self.snapshot.require_step(self,verify_bytes=True)

    @contextmanager
    def backward_callback(self, binding):
        from .basic_autograd import require_basic_backward_binding
        require_basic_backward_binding(binding)
        require_basic_learning_step(self, binding.owner)
        if binding.step is not self: raise RuntimeError("Basic callback has another actual source step")
        if _CALLBACK.get() is not None: raise RuntimeError("Basic backward cannot recursively replace another callback")
        active, callback = _ACTIVE.set(self), _CALLBACK.set(binding)
        try:
            self.require_binding(binding)
            yield
        except BaseException:
            self._failed = True
            raise
        finally: _CALLBACK.reset(callback); _ACTIVE.reset(active)

    def require_read(self, binding, owner, operation):
        self.require_binding(binding)
        if binding.owner is not owner or operation not in ("forward", "input-adjoint"):
            raise RuntimeError("Basic projection borrowed another original learning source")
        if operation == "forward" and _CALLBACK.get() is not None:
            raise RuntimeError("Basic backward callback cannot replay forward cognition")
        if operation == "input-adjoint" and _CALLBACK.get() is not binding:
            raise RuntimeError("Basic input adjoint has no original callback binding")

    def activity_digest(self, value):
        window = _WINDOWS.get(self)
        if (window is None or self._window is not window[0] or type(self._window) is not bytearray
                or len(self._window) != 65536 or self._window_address != window[1]
                or ctypes.addressof(ctypes.c_ubyte.from_buffer(self._window)) != window[1]):
            raise BasicSourceIntegrityError("Basic learner lost its actual prepaid logical-byte window")
        from .basic_activity import logical_digest, indices_digest
        reader = indices_digest if value.dtype in (torch.int32, torch.int64) else logical_digest
        return reader(value, self._window, window[1])

    @contextmanager
    def forward_source(self, binding, inputs):
        before = self.activity_digest(inputs)
        with _FenceScope((inputs,) + tuple(value for _name, value in binding.owner._canonical())):
            yield
            if self.activity_digest(inputs) != before:
                raise BasicSourceIntegrityError("Basic forward source changed across saved-activity callbacks")
            self.snapshot.require_original(self)

    def _callback_tensors(self):
        """Only the exact current operand, not an all-owner hot-path scan."""
        binding = current_basic_backward_binding()
        if binding is None: return ()
        if binding.step is not self: raise RuntimeError("Basic resource callback has another actual source step")
        return tuple(value for _name, value in binding.owner._canonical())

    def native_forward(self, binding, inputs):
        with torch.no_grad(), binding.owner._read_for_learning(self, binding, inputs, operation="forward") as source:
            return source.forward()

    @contextmanager
    def _contiguous(self, value):
        self._require_activity_retired()
        if value.is_contiguous():
            yield value
            return
        from .basic_activity import activity_binding
        source_binding, before = activity_binding(value, allow_grad=True), self.activity_digest(value)
        self._admitting = True
        lease, result, operation_error = None, None, None
        try:
            with _FenceScope((value,) + self._callback_tensors()):
                lease = self.policy.reserve_ram(value.numel() * 4 + 4096, "Basic actual noncontiguous derivative activity")
                if activity_binding(value, allow_grad=True) != source_binding or self.activity_digest(value) != before:
                    raise BasicSourceIntegrityError("Basic original derivative shape/storage/bytes changed during admission")
                result = torch.empty(source_binding[3], dtype=torch.float32)
                for start in range(0, value.shape[0], 32): result[start:start + 32].copy_(value[start:start + 32])
                if self.activity_digest(value) != before or self.activity_digest(result) != before:
                    raise BasicSourceIntegrityError("Basic derivative copy differs from actual original logical bytes")
                with _FenceScope((result,)):
                    self._admitting = False
                    yield result
                    if (activity_binding(value, allow_grad=True) != source_binding or self.activity_digest(value) != before
                            or tuple(result.shape) != source_binding[3] or self.activity_digest(result) != before):
                        raise BasicSourceIntegrityError("Basic original/copy logical derivative changed before retirement")
                result = None
                self._admitting = True
                lease.release(); lease = None
        except BaseException as error:
            operation_error = error
            self._failed = True
            raise
        finally:
            self._admitting = False
            result = None
            if lease is not None:
                if self._retained_activity_lease is not None and self._retained_activity_lease is not lease:
                    # Entry and all derivative callbacks are serialized by
                    # the actual binding lock. Never replace prior custody,
                    # even if a future caller violates that contract.
                    raise BasicOwnerCleanupPending(self, RuntimeError("Basic refuses to overwrite an earlier retained activity promise")) from operation_error
                self._retained_activity_lease = lease
                cause = operation_error or RuntimeError("Basic derivative activity retains its exact cleanup lease")
                self._retained_activity_error = cause
                raise BasicOwnerCleanupPending(self, cause) from cause

    def _require_activity_retired(self):
        if self._retained_activity_lease is not None:
            cause = self._retained_activity_error or RuntimeError("Basic retains its earlier exact activity-copy promise")
            raise BasicOwnerCleanupPending(self, cause) from cause

    def input_adjoint(self, binding, grad_output):
        self.require_binding(binding)
        with self._contiguous(grad_output) as actual, torch.no_grad():
            with binding.owner._read_for_learning(self, binding, actual, operation="input-adjoint") as source:
                return source.input_gradient()

    @contextmanager
    def downstream_source(self, binding, value):
        """One admitted logical dy copy shared by input adjoint and staging."""
        self.require_binding(binding)
        from .basic_activity import activity_geometry
        leading, _samples = activity_geometry(value, binding.owner.layout.rows, allow_grad=True)
        if leading != binding.input_identity[3][:-1]:
            raise ValueError("Basic downstream gradient changed its original leading logical axes")
        with self._contiguous(value) as actual:
            yield actual

    def stage_derivatives(self, binding, inputs, grad_output):
        self.require_binding(binding)
        owner = binding.owner
        self.require_parameter_write(owner)
        from .basic_activity import activity_geometry
        leading, samples = activity_geometry(inputs, owner.layout.columns, allow_grad=True)
        downstream_leading, downstream_samples = activity_geometry(grad_output, owner.layout.rows, allow_grad=True)
        if (leading != downstream_leading or samples != downstream_samples or not inputs.is_contiguous()
                or not grad_output.is_contiguous()):
            raise ValueError("Basic actual forward/downstream derivative samples are misaligned")
        previous, self._activities = self._activities, (inputs, grad_output)
        source_before = tuple(self.activity_digest(value) for value in self._activities)
        try:
            with _FenceScope(self._activities + tuple(value for _name, value in owner._canonical())), torch.no_grad():
                flat_inputs = inputs.view(samples, owner.layout.columns)
                flat_downstream = grad_output.view(samples, owner.layout.rows)
                for stream, spec in (("weights", owner.layout.weights), ("bias", owner.layout.bias_stream)):
                    if spec is None: continue
                    for group in range(spec.groups):
                        span = group_bit_span(spec, group)
                        self._reserve(ram_bytes=16384, disk_bytes=0)
                        gradient = torch.zeros((span.trits,), dtype=torch.float32)
                        for index in range(span.trits):
                            logical = span.logical_start + index
                            row, column = divmod(logical, owner.layout.columns) if stream == "weights" else (logical, 0)
                            for sample in range(0, samples, 32):
                                part = flat_downstream[sample:sample + 32, row]
                                gradient[index].add_((part * flat_inputs[sample:sample + 32, column]).sum() if stream == "weights" else part.sum())
                        self.controller.basic_groups.stage_group(owner, stream, group, gradient)
                if tuple(self.activity_digest(value) for value in self._activities) != source_before:
                    raise BasicSourceIntegrityError("Basic actual backward activity changed while derivatives were staged")
                self.snapshot.require_original(self)
        finally: self._activities = previous

    def _reserve(self, *, ram_bytes=0, disk_bytes=0):
        self._require_activity_retired()
        if self._admitting: raise RuntimeError("Basic resource callback cannot inherit derivative authority")
        # RAM journal/tile allocations are already prepaid: no quota callback
        # occurs here. Do not rehash BxD/BxR sources for every128-weight group.
        # Full source bytes are sealed at actual backward boundaries; real
        # selected-drive callbacks retain their before/after source guard.
        callback = self._spill is not None and bool(disk_bytes)
        self.snapshot.require_original(self)
        if ram_bytes > 524288:
            raise NeuralStateResourcePause("Basic derivative exceeds held bounded journal window", {"paused": True, "recoverable": True})
        if not callback:
            return
        before = tuple(self.activity_digest(value) for value in self._activities) if callback else None
        self._admitting = True
        try:
            with _FenceScope(self._callback_tensors() + self._activities):
                self.snapshot.require_original(self)
                if self._spill is not None and disk_bytes:
                    from .basic_gains import gain_spill_boundary
                    from .basic_liquid import cfc_quota_boundary
                    from .basic_router_batch import router_quota_boundary
                    from .basic_ltc import ltc_quota_boundary
                    # Separate guards: a later callback cannot restore a
                    # tampered emitted tile/stats before we inspect it.
                    with gain_spill_boundary(self),cfc_quota_boundary(self),ltc_quota_boundary(self),router_quota_boundary(self):
                        self.policy.require_disk(disk_bytes, "Basic next existing derivative journal write")
                    with gain_spill_boundary(self),cfc_quota_boundary(self),ltc_quota_boundary(self),router_quota_boundary(self): self._spill.refresh_physical()
                if callback and tuple(self.activity_digest(value) for value in self._activities) != before:
                    raise BasicSourceIntegrityError("Basic derivative source changed in resource callback")
                self.snapshot.require_original(self)
        finally: self._admitting = False

    def capture_backward_binding(self, owner):
        raise RuntimeError("Basic binding must capture the actual input, not a native16 owner-only surrogate")

    def require_update_preparation(self, owner):
        require_basic_learning_step(self, owner)
        if self in _CAPTURE_ONLY_STEPS:
            raise RuntimeError("Basic capture-only wave cannot prepare canonical parameter updates")
        self._require_activity_retired()
        inverse=_SLOW_INVERSE_SOURCE.get()
        if inverse is not None:
            from .basic_slow_subphase import require_basic_slow_proposal
            require_basic_slow_proposal(inverse,owner)
            if(inverse.step is not self or self._slow_subphase is not inverse.actor or _ACTIVE.get()is not self
                    or threading.get_ident()!=self._thread or self.phase not in("planning","applying")
                    or self._admitting or self._closing or self._failed):
                raise RuntimeError("Basic inverse update lost its actual lexical slow-rejection Source")
            self.snapshot.require_step(self)
            return
        self.require_parameter_write(owner)
        if self._slow_subphase is not None:
            from .basic_slow_subphase import require_basic_slow_entry
            require_basic_slow_entry(self,"update",owner)
        from .basic_substrate import current_basic_substrate_batch
        memory=current_basic_substrate_batch(self)
        if memory is not None:
            if memory is not self.snapshot._memory:
                from .basic_connected_memory import basic_connected_memory_batch_member
                if not basic_connected_memory_batch_member(self.snapshot._memory,memory):
                    raise RuntimeError("memory mutation borrowed another actual batch")
            memory.require();memory.require_owner(owner)
            if memory.phase not in("planning","applying")or self.phase not in("planning","applying")or self._admitting or self._failed:
                raise RuntimeError("memory mutation has no exact current local publication phase")
            self.snapshot.require_step(self)
            return
        from .basic_router_batch import current_router_tick
        tick=current_router_tick(self)
        if tick is not None:
            tick.require()
            tick.require_owner(owner)
            if tick.phase not in("planning","applying")or self.phase not in("planning","applying"):
                raise RuntimeError("plain timing mutation has no actual local planning/publication phase")
            self.snapshot.require_step(self)
            return
        if (threading.get_ident() != self._thread or self.phase not in ("planning", "applying")
                or self._admitting or self._failed or not self._backward_ready):
            raise RuntimeError("Basic mutation cannot precede every unchanged-weight input adjoint/derivative")
        self.snapshot.require_step(self)

    def canonical_identity(self):
        self.snapshot.require_original(self, verify_bytes=True)
        digest = hashlib.sha256()
        for name, owner in self.owners.items():
            digest.update(name.encode())
            for key, value in owner._digests(): digest.update(key.encode()); digest.update(value)
        return digest.hexdigest()

    def retain_preparing_proposal(self, tx):
        """Custody BEFORE the child's first admission, not a mutation grant."""
        from .basic_group_update import require_basic_group_update
        require_basic_group_update(tx, tx._owner)
        self.require_update_preparation(tx._owner)
        if (self.phase != "planning" or tx._basic_parent is not self
                or tx._owner._active_update is not tx or any(previous is tx for previous, _token in self._proposals)):
            raise RuntimeError("Basic proposal retention has another original owner/step")
        self._proposals.append((tx, None))

    def commit_from_controller(self, controller, *, retain_rollback=False):
        if self in _CAPTURE_ONLY_STEPS:
            raise RuntimeError("Basic capture-only wave cannot publish canonical parameters or RNG")
        if controller is not self.controller or self.phase != "collecting" or self._failed:
            raise RuntimeError("Basic learner has no same-source completed derivative phase")
        if any(not binding.backward_complete for binding in self._bindings):
            raise RuntimeError("Basic canonical mutation cannot overtake an unfinished causal backward")
        _DEFAULT_PARAMETER_PARTITIONS.discard(self)
        self._verify_frozen_parameter_states()
        if self._parameter_partition() is not None or self in _ORDINARY_NAP_FROZEN:
            # Independently inspect the actual journal before planning ANY
            # mutation. A bypassed derivative wrapper or unexpected row cannot
            # turn a frozen participant into a writable one at publication.
            for (name,) in self.controller.database.execute("SELECT DISTINCT owner FROM basic_derivatives"):
                owner = self.owners.get(name)
                if owner is None: raise BasicSourceIntegrityError("Basic derivative journal names a foreign owner")
                self.require_parameter_write(owner)
        if type(self.domain._learning_head[0]) is not int or not 0 <= self.domain._learning_head[0] < (1 << 53) - 1:
            raise RuntimeError("Basic local DATA learning sequence has no exact next head")
        self.snapshot.require_original(self, verify_bytes=True)
        reset_requests = _NAP_RESETS.get(self)
        if reset_requests is not None and (self._bindings or self.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0]):
            raise RuntimeError("Basic reset-only wave cannot mix native derivatives or forwards")
        self._backward_ready = True
        self.phase = "planning"
        random_token = _RANDOM.set(self._random)
        try:
            with torch.no_grad():
                for owner in self.owners.values():
                    reset = None if reset_requests is None else next((row for row in reset_requests if row[0] is owner), None)
                    source = (BasicLearningProposalSource(_KEY, self, owner) if reset is None
                        else BasicNapResetProposalSource(_KEY, self, owner, reset[1]))
                    if not source.group_count: continue
                    prepare_basic_learning_group_update(owner, source)
        finally: _RANDOM.reset(random_token)
        self.snapshot.require_original(self, verify_bytes=True)
        after_rng = self.trial_rng_state()
        self.phase = "applying"
        for index, (tx, _token) in enumerate(self._proposals):
            token = self.snapshot.authorize_proposal(self, tx)
            self._proposals[index] = tx, token
        with torch.no_grad():
            for tx, token in self._proposals:
                tx.apply()
                token.record_local_pair()
            # Every prepared child owns a nested TorchDispatchMode fence.
            # Publish all unchanged-source candidates first, then unwind the
            # actual fences strictly LIFO, including partial-close retries.
            for tx, _token in reversed(self._proposals):
                tx.close()
        self._verify_frozen_parameter_states()
        self.snapshot.install_rng_after(self, after_rng)
        head = (self.domain._learning_head[0] + 1, tuple((name, owner._canonical_state) for name, owner in self.owners.items()),
            hashlib.sha256(after_rng.numpy().tobytes()).hexdigest())
        self.snapshot.publish_local(self, head)
        self._head, self.phase = head, "published"
        return len(self._proposals)

    def restore_from_controller(self, controller):
        if controller is not self.controller: raise RuntimeError("Basic restore received another journal")
        self.phase = "restoring"
        self.snapshot.restore_step(self)

    def require_journal_retirement(self):
        self.snapshot.require_step(self)
        if self.phase not in ("published", "restoring", "closing"):
            raise RuntimeError("Basic journal cannot retire an unresolved source/fate")

    def require_snapshot_retirement(self, snapshot):
        """Cleanup-only lexical proof, never a source/write/commit grant."""
        require_basic_learning_step(self)
        if (snapshot is not self.snapshot or snapshot._step is not self
                or _RETIREMENT.get() is not self or threading.get_ident() != self._thread
                or not self._closing or self.phase != "closing" or self._admitting
                or self.controller is not None or self._spill is not None or self._journal_ram is not None
                or self._lease is not None or self._retained_activity_lease is not None
                or self._trial_generator is not None or self.autograd_trigger is not None
                or self._bindings or self._growth_resources or any(not tx._closed for tx, _token in self._proposals)):
            raise RuntimeError("Basic snapshot retirement has no actual final same-step cleanup scope")
        return self

    @contextmanager
    def activate(self):
        if _ACTIVE.get() is not None: raise RuntimeError("Basic learning cannot replace another active step")
        previous = _RANDOM.get()
        if previous is not None:
            if type(previous) is not BasicWholeRandomScope:
                raise RuntimeError("Basic owned RNG cannot borrow an unqualified process/foreign learner scope")
            previous.require_domain(self.domain)
        active = _ACTIVE.set(self)
        random = _RANDOM.set(self._random)
        try:
            if self not in _PARAMETER_PARTITIONS and self not in _ORDINARY_NAP_FROZEN:
                self._install_ordinary_nap_partition()
            with packed_derivative_sink(self): yield self
        except BaseException:
            self._failed = True
            raise
        finally: _RANDOM.reset(random); _ACTIVE.reset(active)

    def close(self):
        if self._closed: return
        if self._admitting or self._closing: raise RuntimeError("Basic learner cleanup cannot reenter admission/close")
        if self._slow_subphase is not None:
            raise BasicOwnerCleanupPending(self._slow_subphase,RuntimeError("Basic slow disposition/Root OLD must settle before Step cleanup"))
        self._closing = True
        try:
            if self.snapshot._step is not self:
                # __init__ may have registered this exact strong owner before
                # bind_step refused, but no admission/compute followed. This
                # cleanup-only branch cannot dispose the snapshot or touch
                # another step's original owner claims.
                if (self._lease is not None or self.controller is not None or self._proposals or self._bindings
                        or self._journal_ram is not None or self._spill is not None):
                    raise RuntimeError("Basic unbound step unexpectedly retains admitted work")
                require_basic_learning_step(self)
                self.domain._learning_step = None
                self._closed = True
                _CUSTODY.discard(self)
                return
            if self._snapshot_retiring:
                self._finish_snapshot_retirement()
                return
            self.phase = "closing"
            for tx, _token in reversed(self._proposals): tx.close()
            for binding in self._bindings: binding.close()
            self._bindings.clear()
            for owner in self.owners.values(): owner._cleanup_learning_outputs(self)
            if self._retained_activity_lease is not None:
                self._retained_activity_lease.release()
                self._retained_activity_lease = None
            self._retained_activity_error = None
            self.snapshot.require_journal_retirement(self)
            token = _RESOURCE_RETIREMENT.set(self)
            try:
                if self.controller is not None:
                    for value in self._growth_resources: value.require()
                    self.controller.close(); self.controller = None
                    _JOURNAL_CLOSED.add(self)  # Actual close RETURN before dropping transition custody.
                for value in reversed(self._growth_resources): value.close()
            finally: _RESOURCE_RETIREMENT.reset(token)
            self._growth_resources.clear()
            _INITIAL_RESOURCE_OWNERS.pop(self, None); _ADDED_RESOURCE_OWNERS.pop(self, None)
            _JOURNAL_ORIGINS.pop(self,None);_JOURNAL_BACKINGS.pop(self,None);_JOURNAL_TRANSITIONS.pop(self,None)
            if self._spill is not None:
                self._spill.path.unlink(missing_ok=True)
                self._spill.backing_closed(); self._spill.release(); self._spill = None
            if self.domain._connected_rng_bank is not None:
                from .basic_connected_rng import retire_basic_connected_trial
                retire_basic_connected_trial(self)
            self._trial_generator, self.autograd_trigger, self._window = None, None, None
            _TRIAL_GENERATORS.pop(self, None)
            _WINDOWS.pop(self, None)
            if self._journal_ram is not None: self._journal_ram.release(); self._journal_ram = None
            if self._lease is not None: self._lease.release(); self._lease = None
            self._snapshot_retiring = True
            self._finish_snapshot_retirement()
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._closing = False

    def _finish_snapshot_retirement(self):
        retirement = _RETIREMENT.set(self)
        try:
            if self.snapshot.outer_owner is None:
                self.snapshot.close_for_step(self)
            else:
                # End compute; retain actual beforeimages/pins/RNG on the
                # outer owner until a REAL later checkpoint settles fate.
                self.snapshot.detach_step(self)
        finally: _RETIREMENT.reset(retirement)
        self.domain._learning_step = None
        _PARAMETER_PARTITIONS.pop(self, None)
        _DEFAULT_PARAMETER_PARTITIONS.discard(self)
        _ORDINARY_NAP_FROZEN.pop(self, None)
        _CAPTURE_ONLY_STEPS.discard(self)
        _NAP_RESETS.pop(self, None)
        self._closed = True
        _CLIPPED_DERIVATIVES.pop(self,None)
        _CUSTODY.discard(self)

    def retry_cleanup(self): self.close()


class _FenceScope:
    def __init__(self, values): self.fence = _Fence(values)
    def __enter__(self): self.fence.enter(); return self
    def __exit__(self, *_error): self.fence.close()


@contextmanager
def basic_packed_online_step(roots, *, max_scratch_synapses=1048576, learning_rate=None, capture_only=False):
    if type(capture_only) is not bool: raise ValueError("Basic derivative capture policy must be boolean")
    domain = basic_domain_for_roots(tuple(roots))
    if domain is None: raise RuntimeError("Basic packed step has no original domain")
    request = _REQUEST.get()
    if learning_rate is None:
        if not _actual_request(request) or request[0] is not domain:
            raise RuntimeError("Basic training requires its actual explicit source learning rate, not a default rule")
        rate = request[1]
    else: rate = learning_rate
    operation=_current_brain_operation(domain=domain)
    if capture_only and (operation is not None or domain._batch_snapshot is not None):
        raise RuntimeError("Basic capture-only wave requires its own fresh source snapshot, never a borrowed operation")
    if operation is not None:
        if(operation.sealed or operation.trainer or rate!=operation.step.rate
                or operation.step.phase!="collecting"):
            raise RuntimeError("Basic nested trainer lacks its exact collecting original operation Step")
        operation.trainer=True
        try:yield operation.step
        except BaseException:
            operation.step.mark_failed()
            raise
        finally:operation.trainer=False
        operation.prefix()
        return
    if domain._working_pager is None:
        raise RuntimeError("Basic packed learning requires its original admitted activity pager")
    from .basic_batch_snapshot import BasicBatchSnapshot
    snapshot = domain._batch_snapshot
    own = snapshot is None
    if own: snapshot = BasicBatchSnapshot.capture(domain)
    step = None
    try:
        step = BasicLearningStep(_KEY, domain, snapshot, learning_rate=rate, scratch=max_scratch_synapses, capture_only=capture_only)
        step.prepare()
        with step.activate():
            yield step
            if capture_only:
                if any(not binding.backward_complete for binding in step._bindings):
                    raise RuntimeError("Basic derivative capture cannot finish before every exact input adjoint")
                snapshot.restore_step(step)
            else:
                step.controller.commit(retain_rollback=True)
        if not capture_only and snapshot.outer_owner is None:
            if snapshot.private_namespace is not None:
                snapshot.accept_private_trial(step, snapshot.private_namespace)
            else:
                snapshot.accept_component(step)
    except BaseException as error:
        if step is None:
            retained = domain._learning_step
            if type(retained) is BasicLearningStep and retained in _STEPS and retained.snapshot is snapshot:
                step = require_basic_learning_step(retained)
        if step is not None:
            step._failed = True
            try:
                if snapshot._step is step: snapshot.restore_step(step)
                else: snapshot.restore()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = step, error
                raise cleanup from error
        else:
            try: snapshot.restore()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = snapshot, error
                raise cleanup from error
        raise
    finally:
        if step is not None:
            step.close()
            if own and snapshot.outer_owner is None and not snapshot._closed: snapshot.close()
        elif own: snapshot.close()


__all__ = ["BasicLearningStep", "BasicControllerAccess", "basic_domain_for_roots", "basic_packed_online_step",
    "require_basic_learning_step", "current_basic_learning_step"]


# The inert inference entry is part of the exact Basic operator closure when
# an earlier request warmed these definitions. Seal the original bindings at
# import, never while examining a live prefix or a learning step.
from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
