"""Lease-owned regional Mini growth candidates and their exact Root selection."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import threading
from uuid import uuid4

import torch

from .mini_connected_learning import _mounted_graph
from .mini_connected_depth_growth_state import (
    FIELD as DEPTH_FIELD, advance_mini_connected_depth_growth, mini_connected_depth_frontier,
)
from .mini_connected_expert_growth_state import (
    FIELD, MiniConnectedExpertGrowth, advance_mini_connected_expert_growth, append_grouped_mini_connected_expert, checked_mini_connected_expert_growth,
    empty_mini_connected_expert_growth, mini_connected_expert_growth_witness_bytes,
    mini_connected_expert_replay_evidence,
)
from .mini_decoder_growth import (_grow_mini_host_depth, _grow_mini_host_expert, mini_expert_attachments,
    retire_mini_depth_suffix, retire_mini_expert_suffix)


@dataclass(frozen=True, slots=True)
class MiniConnectedExpertCandidate:
    region_index: int
    region_id: str
    parent_root_sha256: str
    selected_root_sha256: str
    base_expert_count: int
    current_expert_count: int
    added_owner_ids: tuple[str, ...]
    packed_bytes: int
    training_master_bytes: int


@dataclass(slots=True)
class _StagedRegionalExpert:
    selected_sha256: str | None = None


@dataclass(slots=True)
class _ReplayPublication:
    brain: object
    mount: object
    job_id: str
    previous_sha256: str
    before: MiniConnectedExpertGrowth
    after: MiniConnectedExpertGrowth
    stage: _StagedRegionalExpert | None
    thread: int
    selected_sha256: str | None = None


@dataclass(slots=True)
class _DepthPublication:
    brain: object
    mount: object
    job_id: str
    previous_sha256: str
    before: dict | None
    after: dict
    stage: _StagedRegionalExpert
    thread: int
    selected_sha256: str | None = None


_GROWTH_PUBLICATION = ContextVar("mini_connected_growth_publication", default=None)


def has_pending_mini_connected_expert_selection():
    return isinstance(_GROWTH_PUBLICATION.get(), _ReplayPublication)


def _current_growth(decoder, links, descriptor, root, *, stage=None):
    from .mini_connected_decoder import retained_mini_connected_expert_counts

    parents = tuple(region["rootSha256"] for region in descriptor["regions"])
    retained = retained_mini_connected_expert_counts(decoder, links, descriptor, _growth_token=stage)
    if root is not None and FIELD in root:
        return checked_mini_connected_expert_growth(root[FIELD], parent_roots=parents, retained_counts=retained)
    return empty_mini_connected_expert_growth(parents, retained)


def prepare_mini_connected_growth_selection(decoder, links, descriptor, previous, stamp, expected_sha256,
                                            application_stores, *, operation_id=None, execution_staging=False):
    """Check both original frontiers before any native checkpoint files are staged."""
    from .mini_connected_decoder import retained_mini_connected_depths

    permit = _GROWTH_PUBLICATION.get()
    depth_wire = None if previous is None else previous.get(DEPTH_FIELD)
    if decoder is None:
        if permit is not None:
            raise ValueError("Connected Mini growth cannot publish without its warm issued decoder")
        return None if previous is None else previous.get(FIELD), depth_wire, None
    stage = None if permit is None else permit.stage
    old = _current_growth(decoder, links, descriptor, previous, stage=stage)
    selected = old
    wire = None if previous is None else previous.get(FIELD)
    if permit is not None:
        brain, mount = permit.brain, permit.mount
        if (permit.thread != threading.get_ident() or permit.selected_sha256 is not None or execution_staging
                or operation_id != permit.job_id
                or brain.decoder is not decoder or brain._mini_connected_mount is not mount
                or mount.retiring or mount.checkpoint.decoder is not decoder or mount.checkpoint.links is not links
                or mount.request.worker.brains.get(brain.brain_id) is not brain or application_stores is not mount.application_stores
                or stamp != permit.previous_sha256 or expected_sha256 != stamp or mount.root_sha256 != stamp
                or previous != mount.checkpoint.selected_root):
            raise ValueError("Connected Mini growth lost its exact selected checkpoint authority")
        mount.require_owner()
    if type(permit) is _ReplayPublication:
        jobs = brain.completed_chat_slow_learning
        if (old != permit.before
                or not jobs or jobs[-1] != permit.job_id
                or any(item["jobId"] == permit.job_id for item in brain.pending_chat_slow_learning)):
            raise ValueError("Connected Mini expert growth lost its exact selected replay checkpoint authority")
        selected = permit.after
        additions = selected.births[len(old.births):]
        if (selected.births[:len(old.births)] != old.births or len(additions) != int(stage is not None)
                or selected.parent_roots != old.parent_roots or selected.retained_counts != old.retained_counts):
            raise ValueError("Connected Mini expert growth needs one actual appended replay cohort")
        wire = selected.to_wire()
    elif type(permit) is _DepthPublication:
        if depth_wire != permit.before or "connectedExecution" in previous:
            raise ValueError("Connected Mini depth growth lost its exact quiet selected Root")
        depth_wire = permit.after
    current = tuple(region.decoder.expert_count for region in decoder.regions)
    if current != selected.current_counts:
        raise ValueError("Connected Mini live region disagrees with its exact selected expert frontier")
    parents = tuple(row["rootSha256"] for row in descriptor["regions"])
    retained = retained_mini_connected_depths(decoder, links, descriptor, _growth_token=stage)
    if tuple(len(region.decoder.blocks) for region in decoder.regions) != mini_connected_depth_frontier(depth_wire, parents, retained,
            grouped=bool(descriptor.get("inheritedModalitySelectors"))):
        raise ValueError("Connected Mini live region disagrees with its exact selected depth frontier")
    return wire, depth_wire, permit


def confirm_mini_connected_growth_selection(permit, root, root_sha256):
    if permit is not None:
        field, expected = ((DEPTH_FIELD, permit.after) if type(permit) is _DepthPublication else (FIELD, permit.after.to_wire()))
        if (_GROWTH_PUBLICATION.get() is not permit or permit.selected_sha256 is not None
                or root.get(field) != expected or root_sha256 == permit.previous_sha256):
            raise RuntimeError("Connected Mini selected an unexpected growth Root")
        permit.selected_sha256 = root_sha256
        if permit.stage is not None:
            permit.stage.selected_sha256 = root_sha256


@contextmanager
def _publish_replay_growth(brain, mount, operation, old, selected, stage=None):
    if _GROWTH_PUBLICATION.get() is not None:
        raise RuntimeError("Connected Mini replay growth needs a fresh exact publication scope")
    permit = _ReplayPublication(brain, mount, operation, mount.root_sha256, old, selected, stage, threading.get_ident())
    token = _GROWTH_PUBLICATION.set(permit)
    try:
        yield
        if (permit.selected_sha256 is None or mount.root_sha256 != permit.selected_sha256
                or mount.checkpoint.selected_root.get(FIELD) != selected.to_wire()):
            mount.retiring = True
            raise RuntimeError("Connected Mini replay did not select its exact staged growth Root")
    finally:
        _GROWTH_PUBLICATION.reset(token)


def grow_mounted_mini_connected_depth(brain, add_layers):
    """Implement the native Connected grow_depth boundary on the original leased Root."""
    from .mini_connected_decoder import retained_mini_connected_depths
    from .connected_execution import require_joint_mutation_allowed

    mount, hosts = _mounted_graph(brain)
    decoder, worker = brain.decoder, mount.request.worker
    operation = uuid4().hex
    architecture = mount.require_checkpoint_authority(worker, brain, operation)
    require_joint_mutation_allowed(brain, operation="Connected Mini depth growth")
    if (_GROWTH_PUBLICATION.get() is not None or getattr(brain, "_native_execution_restore_required", False)
            or "connectedExecution" in mount.checkpoint.selected_root
            or brain.working_attention_pager.status()["livePages"]
            or any(host.forest.decoder.working_attention_pager.status()["livePages"] for host in hosts)):
        raise ValueError("Connected Mini depth growth needs the original quiescent mounted graph")
    links = mount.checkpoint.links
    parents = tuple(row["rootSha256"] for row in architecture["regions"])
    retained = retained_mini_connected_depths(decoder, links, architecture)
    before = mount.checkpoint.selected_root.get(DEPTH_FIELD)
    grouped = bool(architecture.get("inheritedModalitySelectors"))
    old_depths = mini_connected_depth_frontier(before, parents, retained, grouped=grouped)
    after = advance_mini_connected_depth_growth(before, parents, retained, add_layers, grouped=grouped)
    new_depths = mini_connected_depth_frontier(after, parents, retained, grouped=grouped)
    if old_depths != tuple(len(region.decoder.blocks) for region in decoder.regions):
        raise ValueError("Connected Mini cannot grow from an unselected depth frontier")
    index, = (i for i, depth in enumerate(old_depths) if depth != new_depths[i])
    host, leaf, first = hosts[index], decoder.regions[index].decoder, old_depths[index]
    selected_root, original_layout = mount.root_sha256, decoder.layout()

    def stopped():
        return worker._cooperative_cancel.is_set()

    def boundary(purpose):
        if stopped():
            raise InterruptedError(purpose + " stopped before connected publication")
        mount.require_owner()
        brain._check_neural_learning_boundary(purpose)

    boundary("Connected Mini regional depth staging")
    witness = 65536 + 512 * sum(len(host.memory.pager._owners) for host in hosts)
    with brain.resource_policy.reserve_ram(witness, "Connected Mini owned regional depth candidate"):
        baseline = _original_census(hosts)
        stage = _StagedRegionalExpert()
        permit = _DepthPublication(brain, mount, operation, selected_root, before, after, stage, threading.get_ident())
        decoder._unpublished_regional_growth = stage
        pressure_names = ("growth_pause", "resource_pause", "_developmental_allocation_lock")
        prior_pressure = {name: brain.__dict__[name] for name in pressure_names if name in brain.__dict__}
        added = []
        try:
            added = _grow_mini_host_depth(brain, host, add_layers, boundary=boundary)
            if not added:
                return []
            decoder._refresh_views()
            if (added != list(range(first, new_depths[index]))
                    or tuple(len(region.decoder.blocks) for region in decoder.regions) != new_depths):
                raise RuntimeError("Connected Mini depth candidate changed another regional frontier")
            token = _GROWTH_PUBLICATION.set(permit)
            try:
                mount.commit_checkpoint(worker, brain, operation, cancelled=stopped)
            finally:
                _GROWTH_PUBLICATION.reset(token)
            if (stage.selected_sha256 is None or mount.root_sha256 != stage.selected_sha256
                    or mount.checkpoint.selected_root.get(DEPTH_FIELD) != after):
                mount.retiring = True
                raise RuntimeError("Connected Mini depth candidate lacked its exact Root acknowledgement")
            return added
        finally:
            try:
                if getattr(decoder, "_unpublished_regional_growth", None) is not stage:
                    raise RuntimeError("Connected Mini lost its staged depth retirement fence")
                if stage.selected_sha256 is not None:
                    if mount.root_sha256 != stage.selected_sha256:
                        raise RuntimeError("Connected Mini selected depth without its reusable warm Root acknowledgement")
                    mount.require_owner()
                elif not mount.retiring:
                    mount.require_checkpoint_authority(worker, brain, operation)
                    if len(leaf.blocks) != first:
                        retire_mini_depth_suffix(leaf, first)
                        decoder._refresh_views()
                    if (decoder.layout() != original_layout or not _same_census(baseline, _original_census(hosts))
                            or mount.root_sha256 != selected_root or getattr(brain, "_native_execution_restore_required", False)):
                        raise RuntimeError("Connected Mini depth retirement did not restore its exact selected owner census")
                    if added:
                        for name in pressure_names:
                            brain.__dict__.pop(name, None)
                        brain.__dict__.update(prior_pressure)
            except BaseException:
                decoder._failed_regional_growth_retirement = True
                mount.retiring = True
                raise
            finally:
                if getattr(decoder, "_unpublished_regional_growth", None) is stage:
                    del decoder._unpublished_regional_growth


@contextmanager
def connected_mini_completed_replay_growth(brain, record, cue, replay_strength, *, cancelled, replay_scope=None):
    """Only the complete, already-applied selected job advances this streak."""
    mount, _hosts = _mounted_graph(brain)
    operation = record["jobId"]
    architecture = mount.require_checkpoint_authority(mount.request.worker, brain, operation)
    if sum(item == record for item in brain.pending_chat_slow_learning) != 1:
        raise ValueError("Connected Mini expert replay needs its original still-pending work")
    budget = mini_connected_expert_growth_witness_bytes(mount.checkpoint.selected_root, len(architecture["regions"]))
    candidate = (_completed_replay_growth(brain, mount, architecture, record, cue, replay_strength, cancelled) if replay_scope is None else
        _completed_inherited_replay_growth(brain, mount, architecture, record, cue, replay_strength, replay_scope, cancelled))
    with (brain.resource_policy.reserve_ram(budget, "Connected Mini expert replay witness"),
          candidate as grew):
        yield grew


@contextmanager
def _completed_replay_growth(brain, mount, architecture, record, cue, replay_strength, cancelled):
    operation = record["jobId"]
    root, links = mount.checkpoint.selected_root, mount.checkpoint.links
    old = _current_growth(brain.decoder, links, architecture, root)
    threshold, patience = brain.config.growth_novelty_threshold, brain.config.growth_patience
    novelty = float(record["novelty"]) * replay_strength
    if (type(patience) is not int or not 0 <= old.novelty_streak < patience or not math.isfinite(novelty)
            or not math.isfinite(threshold)):
        raise ValueError("Connected Mini replay has invalid growth settings or a stale novelty streak")
    next_streak = old.novelty_streak + 1 if novelty >= threshold else max(0, old.novelty_streak - 1)
    if next_streak < patience:
        if next_streak == old.novelty_streak:
            yield False
        else:
            selected = advance_mini_connected_expert_growth(old, novelty_streak=next_streak)
            with _publish_replay_growth(brain, mount, operation, old, selected):
                yield False
        return
    evidence = mini_connected_expert_replay_evidence(record)
    with stage_mini_connected_regional_expert(brain, operation, cue, cancelled=cancelled) as candidate:
        if candidate is not None:
            stage = brain.decoder._unpublished_regional_growth
            if (type(stage) is not _StagedRegionalExpert or candidate.base_expert_count != old.current_counts[candidate.region_index]
                    or candidate.selected_root_sha256 != mount.root_sha256):
                raise RuntimeError("Connected Mini staged cohort lost its selected replay base")
            selected = advance_mini_connected_expert_growth(old, novelty_streak=0, birth=(candidate.region_index, evidence))
            with _publish_replay_growth(brain, mount, operation, old, selected, stage):
                yield True
            return
    # The ordinary growth guard may decline without changing topology. Keep
    # the selected streak, as Standard does, and still commit learned replay.
    yield False


@contextmanager
def _completed_inherited_replay_growth(brain, mount, architecture, record, cue, strength, scope, cancelled):
    from .mini_connected_inherited_replay import FIELD as ORIGIN, inherited_growth_evidence, inherited_novelty_progress

    origin, state = record.get(ORIGIN), brain._mini_connected_replay_origins
    if type(origin) is not dict or origin.get("sourceGraphId") != scope.graph_id or origin.get("sourceRootSha256") != scope.root_sha256:
        raise ValueError("Connected Mini group growth does not belong to this completed replay")
    original, novelty = state["streaks"], float(record["novelty"]) * strength
    streaks, may_grow = inherited_novelty_progress(original, scope, novelty, grew=None)
    if not may_grow:
        state["streaks"] = streaks
        yield False
        return
    root, links = mount.checkpoint.selected_root, mount.checkpoint.links
    old = _current_growth(brain.decoder, links, architecture, root)
    operation = record["jobId"]
    with stage_mini_connected_regional_expert(brain, operation, cue, cancelled=cancelled, replay_scope=scope) as candidate:
        if candidate is None:
            yield False  # The same native resource guard declined; keep the original scoped streak.
            return
        stage = brain.decoder._unpublished_regional_growth
        index = candidate.region_index
        if (type(stage) is not _StagedRegionalExpert or index not in scope.indices or candidate.base_expert_count != old.current_counts[index]
                or candidate.selected_root_sha256 != mount.root_sha256):
            raise RuntimeError("Connected Mini staged cohort left its original replay scope")
        selected = append_grouped_mini_connected_expert(old, index, inherited_growth_evidence(origin))
        state["streaks"], _ = inherited_novelty_progress(original, scope, novelty, grew=True)
        with _publish_replay_growth(brain, mount, operation, old, selected, stage):
            yield True


def _original_census(hosts):
    return tuple(tuple((owner, owner._publication) for owner in host.owners()) for host in hosts)


def _same_census(before, after):
    return len(before) == len(after) and all(len(old) == len(new) and all(
        owner is found and seal is current for (owner, seal), (found, current) in zip(old, new, strict=True))
        for old, new in zip(before, after, strict=True))


@contextmanager
def stage_mini_connected_regional_expert(brain, operation_id, cue, *, cancelled=None, replay_scope=None):
    """Stage through Standard's regional choice and Mini's original append.

    A standalone probe can only inspect and retire it. A verified completed
    replay may keep it solely after observing its own issued Root publication.
    """
    mount, hosts = _mounted_graph(brain)
    worker, decoder = mount.request.worker, brain.decoder
    architecture = mount.require_checkpoint_authority(worker, brain, operation_id)
    indices = tuple(range(len(hosts)))
    if replay_scope is not None:
        from .mini_connected_inherited_replay import InheritedMiniReplayScope, inherited_scope_settings
        if (type(replay_scope) is not InheritedMiniReplayScope or replay_scope != inherited_scope_settings(architecture,
                replay_scope.graph_id, tuple(region.config for region in decoder.regions))):
            raise ValueError("Connected Mini expert candidate cannot borrow another replay scope")
        indices = replay_scope.indices
    if (getattr(brain, "_native_execution_restore_required", False)
            or type(cue) is not torch.Tensor or cue.device.type != "cpu" or cue.dtype is not torch.float32
            or cue.layout is not torch.strided or cue.requires_grad or not cue.is_contiguous()
            or tuple(cue.shape) != (brain.memory.dimensions,) or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini expert choice needs the original admitted CPU cue")

    def boundary(purpose):
        if worker._cooperative_cancel.is_set() or cancelled is not None and cancelled():
            raise InterruptedError(purpose + " stopped before connected publication")
        mount.require_owner()
        brain._check_neural_learning_boundary(purpose)

    selected_root = mount.root_sha256
    source_layout = decoder.layout()
    frontiers = tuple(region.decoder.expert_count for region in decoder.regions)
    available = 65536 + 16 * cue.numel() + 64 * sum(decoder.widths) + 8192 * len(hosts)
    available += 512 * sum(len(host.memory.pager._owners) for host in hosts)
    boundary("Connected Mini regional expert staging")
    with brain.resource_policy.reserve_ram(available, "Connected Mini owned regional expert candidate"):
        baseline = _original_census(hosts)
        with torch.inference_mode(False), torch.no_grad():
            source = cue.detach().clone()
            if not bool(torch.isfinite(source).all()):
                raise ValueError("Connected Mini regional expert cue is not finite")
            vectors = {}
            parts = source.split(brain._mini_connected_cortex.vsa_widths)
            for index in indices:
                region, part = decoder.regions[index], parts[index]
                boundary("Connected Mini regional expert prototype")
                prototype = torch.tanh(region.memory_bridge(part.reshape(1, -1)))[0]
                if tuple(prototype.shape) != (region.config.d_model,) or not bool(torch.isfinite(prototype).all()):
                    raise ValueError("Connected Mini prototype changed its original regional projection")
                vectors[index] = prototype
            # This is the existing ConnectedOmniDecoder rule with a real
            # prototype; ties retain the first original regional ordinal.
            index = max(indices, key=lambda i: float(vectors[i].abs().mean()))
        region, host, base = decoder.regions[index], hosts[index], frontiers[index]
        descriptor = region.config.native_architecture
        retained = architecture["regions"][index]
        if type(descriptor) is not dict or descriptor.get("sha256") != retained["nativeArchitectureSha256"]:
            raise ValueError("Connected Mini expert candidate lost its retained format-8 region")
        token = _StagedRegionalExpert()
        scope = ("growth_pause", "resource_pause", "_developmental_allocation_lock")
        prior_pressure = {name: brain.__dict__[name] for name in scope if name in brain.__dict__}
        decoder._unpublished_regional_growth = token
        grew = False
        try:
            grew = _grow_mini_host_expert(brain, host, descriptor, vectors[index], boundary=boundary)
            if not grew:
                yield None
                return
            decoder._refresh_views()
            attached = mini_expert_attachments(region.decoder)
            if len(attached) != base + 1:
                raise RuntimeError("Connected Mini candidate changed more than its selected expert frontier")
            cohort = attached[-1].cohort
            if tuple(item.decoder.expert_count for item in decoder.regions) != tuple(
                    current + int(i == index) for i, current in enumerate(frontiers)):
                raise RuntimeError("Connected Mini candidate changed another region")
            yield MiniConnectedExpertCandidate(index, region.identity.region_id, retained["rootSha256"], selected_root,
                base, base + 1, tuple(owner._name for _, _, owner in attached[-1].views),
                cohort.artifact_payload_bytes, cohort.training_master_bytes)
            if token.selected_sha256 is None:
                boundary("Connected Mini regional expert candidate")
        finally:
            try:
                if getattr(decoder, "_unpublished_regional_growth", None) is not token:
                    raise RuntimeError("Connected Mini lost its staged expert retirement fence")
                if token.selected_sha256 is not None:
                    if mount.root_sha256 != token.selected_sha256:
                        raise RuntimeError("Connected Mini selected a cohort without a reusable warm Root acknowledgement")
                    mount.require_owner()
                elif not mount.retiring:
                    # Check custody before discarding any live candidate: a
                    # selected but unacknowledged Root must reopen cold.
                    mount.require_checkpoint_authority(worker, brain, operation_id)
                    if grew or region.decoder.expert_count != base:
                        retire_mini_expert_suffix(region.decoder, base)
                        decoder._refresh_views()
                    if (decoder.layout() != source_layout or not _same_census(baseline, _original_census(hosts))
                            or mount.root_sha256 != selected_root or getattr(brain, "_native_execution_restore_required", False)):
                        raise RuntimeError("Connected Mini expert retirement did not restore its exact selected owner census")
                    if grew:
                        for name in scope:
                            brain.__dict__.pop(name, None)
                        brain.__dict__.update(prior_pressure)
            except BaseException:
                decoder._failed_regional_growth_retirement = True
                mount.retiring = True
                raise
            finally:
                # A failed candidate must still allow the mount to unload.
                # Its separate failure fence keeps every save path closed.
                if getattr(decoder, "_unpublished_regional_growth", None) is token:
                    del decoder._unpublished_regional_growth
