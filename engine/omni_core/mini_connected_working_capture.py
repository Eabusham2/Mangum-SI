"""Transient native recurrent carry for a registered format-9 capture only."""
import math

import torch
from torch.nn import functional as F

from .parameter_diagnostics import native_parameter_read_only


class _ActiveChatCapture:
    """Borrow the existing serialized writer, never its resumed cursor values."""

    def __init__(self, worker, brain, inbox, item, session, step, resumed, ordinary_snapshot):
        self.worker, self.brain, self.inbox, self.item, self.session, self.step = worker, brain, inbox, item, session, step
        self.resumed = resumed
        self.ordinary_snapshot = ordinary_snapshot

    def require(self):
        worker, brain, inbox, session, item = self.worker, self.brain, self.inbox, self.session, self.item
        from .mini_connected_learning import _mounted_graph

        mount, _ = _mounted_graph(brain)
        if (mount.request.worker is not worker or ("connectedExecution" in mount.checkpoint.selected_root) != (self.resumed is not None)
                or item.ordinary_snapshot is not self.ordinary_snapshot
                or item.operation not in (("observe_packet", "resolve_observation_control") if self.ordinary_snapshot else ("observe_packet",))
                or self.ordinary_snapshot and (self.resumed is not None or session.modalities != ("video",)
                    or session.permission["source"] not in ("camera", "screen"))
                or item.terminal or item.allocation is None
                or item.session_id != session.session_id or inbox.owner[0] != session.brain_id or session.retention != "working"
                or not set(session.modalities) <= {"image", "video", "audio"}
                or session.permission["source"] not in ("camera", "screen", "microphone", "mixed")
                or type(self.step) is not int or not 0 <= self.step < (1 << 53)):
            raise ValueError("Connected Mini in-chat capture requires its exact working-only ownership")
        with worker._active_request_lock:
            active = worker._active_request == ("chat" if self.resumed is None else "resume_chat", inbox.owner[2])
        with worker._live_sensory_lock:
            issued = worker._live_sensory.get(inbox.owner[:2]) is inbox
        with worker._observation_lock:
            still_owned = worker._observation_sessions.get(session.session_id) is session and not session.retired.is_set()
        if not active or not issued or not still_owned or not inbox.current():
            raise InterruptedError("Connected Mini working capture's ordinary reply or session retired")
        if self.resumed is None:
            # The user input was selected before this media reader may see a turn.
            accepted = [row for row in brain.accepted_chat_inputs if row.get("turnId") == inbox.owner[1] and row.get("committed") is True]
            if len(accepted) != 1:
                raise ValueError("Connected Mini in-chat capture has no accepted original human turn")
        else:
            from .mini_connected_execution_selection import mini_connected_resumed_capture_owner
            if mini_connected_resumed_capture_owner(worker, brain, inbox.owner[1], inbox.owner[2]) is not self.resumed:
                raise ValueError("Connected Mini working capture cannot substitute another selected Resume cursor")
        return mount

    def require_root(self):
        """Read the physical selected Root without claiming a writer boundary.

        The active decoder can own live KV pages. Do not grant checkpoint
        authority or drain, recreate, or serialize any of them here.
        """
        from .mini_connected_sources import _record
        from .unlearning_fence import require_snapshot_source_fence

        mount = self.require()
        request, selected = mount.request, mount.checkpoint.selected_root
        request.plan.require(request.storage)
        engine = request.storage / "engine"
        with _record(engine, "brain.json", request.plan.policy) as (root, digest):
            if root != selected or digest != mount.root_sha256:
                raise ValueError("Connected Mini working capture lost the original reply's selected Root")
            require_snapshot_source_fence(self.brain.brain_id, root, engine)
        self.require()
        return digest

    def receipt(self):
        resumed = self.resumed
        return {"turnId": self.inbox.owner[1], "requestId": self.inbox.owner[2], "generationStep": self.step,
            "replyConditioned": False, "cursorChanged": False,
            **({"checkpointId": resumed.selector[0], "manifestSha256": resumed.selector[1],
                "selectedRootSha256": resumed.root_sha256} if resumed is not None else {})}


def issue_active_working_capture(worker, brain, inbox, item, session, step, *, ordinary_snapshot=False):
    with worker._active_request_lock:
        resuming = worker._active_request == ("resume_chat", inbox.owner[2])
    resumed = None
    if resuming:
        from .mini_connected_execution_selection import mini_connected_resumed_capture_owner
        resumed = mini_connected_resumed_capture_owner(worker, brain, inbox.owner[1], inbox.owner[2])
    scope = _ActiveChatCapture(worker, brain, inbox, item, session, step, resumed, ordinary_snapshot)
    scope.require()
    return scope


class _Carry:
    def __init__(self, lease, sequence):
        self.lease, self.sequence = lease, sequence
        self.cue = self.frontiers = None

    def close(self):
        self.cue = self.frontiers = None
        if self.lease is not None:
            self.lease.release()
            self.lease = None


def close_working_capture(owner):
    if owner.working_carry is not None:
        owner.working_retirements.append(owner.working_carry)
        owner.working_carry = None
    while owner.working_retirements:
        owner.working_retirements[-1].close()
        owner.working_retirements.pop()


def advance_working_capture(brain, owner, session, embedding, sequence, operation, *, stopped, active_scope=None):
    """Advance the actual regional liquid/LIF/sparse recurrence without publishing it.

    Saved regional state seeds a new live capture once. Only this session's
    own private recurrence feeds later packets; it never enters chat cursors,
    workspace SQLite, replay, a region overlay, or any other learned owner.
    """
    from .mini_connected_cortex import MiniConnectedCortex

    previous, cortex = owner.working_carry, brain._mini_connected_cortex
    if (session.retention != "working" or owner.working_retirements or owner.session is not session or owner.busy is not session
            or type(sequence) is not int or sequence <= session.last_sequence
            or type(cortex) is not MiniConnectedCortex or (previous is None) != (session.last_sequence == -1) or
            previous is not None and (type(previous) is not _Carry or previous.lease is None or previous.sequence != session.last_sequence)):
        raise ValueError("Connected Mini working capture lost its original ordered recurrent owner")
    width, neurons = sum(cortex.widths), sum(cortex.current_router_widths())
    # One resident float32 cue, liquid row per region, and two router rows.
    # Admission covers the separate output copies during native readback too.
    resident = 4096 + 4 * (2 * width + 2 * neurons)
    candidate = _Carry(brain.resource_policy.reserve_ram(resident * 2, "Connected Mini private live working carry"), sequence)
    prior_positions = None if previous is None else previous.frontiers
    try:
        if stopped():
            raise InterruptedError("Connected Mini working capture stopped before conditioning")
        with (torch.no_grad(), native_parameter_read_only(), brain.working_attention_pager.activate(stopped)):
            signal, frontiers = cortex.condition(embedding.reshape(1, 1, width), recurrent_state=prior_positions, return_state=True)
            candidate.cue = signal[:, 0, :].detach().clone()
            candidate.frontiers = tuple(tuple(value.detach().clone() for value in region) for region in frontiers)
            if not all(bool(torch.isfinite(value).all()) for value in (
                    candidate.cue, *(member for region in candidate.frontiers for member in region))):
                raise ValueError("Connected Mini working recurrence produced nonfinite activity")
            novelty = 0. if previous is None else float((1. - F.cosine_similarity(candidate.cue, previous.cue)).clamp(0, 1)[0])
            spike_rate = sum(float(row[2].sum()) for row in candidate.frontiers) / neurons
            norm = float(candidate.cue.norm())
            if not all(math.isfinite(value) for value in (novelty, spike_rate, norm)):
                raise ValueError("Connected Mini working capture lost its measured native activity")
        # Drop intermediate locals before converting the escrow to the exact
        # retained private carry. Live graph buffers were never replaced.
        del signal, frontiers, prior_positions
        candidate.lease.mark_allocated(resident)
        if active_scope is None:
            owner.mount.require_checkpoint_authority(owner.worker, brain, operation)
        else:
            if type(active_scope) is not _ActiveChatCapture or active_scope.brain is not brain or active_scope.session is not session:
                raise ValueError("Connected Mini working carry cannot borrow an unrelated ordinary Chat")
            active_scope.require_root()
        with owner.worker._observation_lock:
            if stopped():
                raise InterruptedError("Connected Mini working capture stopped before its next live carry")
            close_working_capture(owner)
            owner.working_carry, candidate = candidate, None
        return {"previousSequence": session.last_sequence, "regions": len(cortex.widths), "width": width,
            "activityNorm": norm, "learnedStateChanged": False, "serialized": False}, spike_rate, novelty
    finally:
        if candidate is not None:
            # A failed ledger release remains owned and can be retried on
            # Stop/Unload. Do not admit a second carry while it is unsettled.
            owner.working_retirements.append(candidate)
            candidate.close()
            owner.working_retirements.pop()
