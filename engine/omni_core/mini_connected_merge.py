"""Assemble a private, reviewed Mini merge through the existing Worker boundary."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
import tempfile
import threading
import os
from shutil import rmtree

from .mini_connected_adoption import _require_mini_connected_cpu_plan, _retire_empty_scratch, _retire_weights
from .mini_connected_application import (
    _STAGE, _current, _regional_file, _verify_regional_overlays, open_mini_connected_checkpoint, save_mini_connected_checkpoint,
)
from .mini_connected_application_state import _open_mini_connected_genesis_stores, verify_application_state
from .mini_connected_conversation import adopt_mini_connected_conversation
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id, validate_mini_connected_architecture
from .mini_connected_links import construct_mini_connected_links
from .mini_connected_sources import _MANIFEST, _check, _record, stage_mini_connected_sources, verify_mini_connected_sources
from .native_core_paging import NativeCorePager
from .working_attention_paging import WorkingAttentionPager


_ASSEMBLY = ContextVar("mini_connected_worker_assembly", default=None)


@dataclass(frozen=True)
class MiniConnectedParentSource:
    brain_id: str
    engine_path: str
    generation_sha256: str
    root_sha256: str


@dataclass(frozen=True)
class MiniConnectedAssemblyPlan:
    policy: object
    parents: tuple[MiniConnectedParentSource, ...]
    cpu_hot_bytes: int
    resident_bytes: int
    scratch_bytes: int
    tile_bytes: int
    page_tokens: int

    def require(self, storage):
        _require_mini_connected_cpu_plan(self, storage)
        if type(self.parents) is not tuple or len(self.parents) < 2:
            raise ValueError("Connected Mini needs at least two approved private parents")
        identities = {storage.name}
        for source in self.parents:
            if (type(source) is not MiniConnectedParentSource or not is_mini_connected_id(source.brain_id)
                    or source.brain_id in identities or not is_mini_connected_digest(source.generation_sha256)
                    or not is_mini_connected_digest(source.root_sha256) or type(source.engine_path) is not str
                    or "\\" in source.engine_path or any(part in {"", ".", ".."} for part in source.engine_path.split("/"))):
                raise ValueError("Connected Mini approved private parent identities are invalid")
            identities.add(source.brain_id)


@dataclass(frozen=True)
class _Request:
    worker: object
    storage: Path
    plan: MiniConnectedAssemblyPlan
    thread: int


@contextmanager
def admit_mini_connected_assembly(worker, storage, plan):
    """Process-private, not a renderer/JSON flag or a public Merge release."""
    from worker import Worker

    storage = Path(storage).absolute()
    if (type(worker) is not Worker or type(plan) is not MiniConnectedAssemblyPlan or _ASSEMBLY.get() is not None
            or storage.is_symlink() or not storage.is_dir() or (storage / "engine").is_symlink()
            or not (storage / "engine").is_dir() or not is_mini_connected_id(storage.name)):
        raise ValueError("Connected Mini assembly requires its owned unpublished storage")
    plan.require(storage)
    token = _ASSEMBLY.set(_Request(worker, storage, plan, threading.get_ident()))
    try:
        yield
    finally:
        _ASSEMBLY.reset(token)


def connected_mini_assembly_request(worker, storage, *, declarations=None, config=None):
    request = _ASSEMBLY.get()
    if request is None:
        return None
    if (request.worker is not worker or request.thread != threading.get_ident() or request.storage != storage):
        raise ValueError("Connected Mini assembly cannot borrow a different Worker or output root")
    request.plan.require(storage)
    if declarations is not None:
        expected = [{"brainId": source.brain_id, "enginePath": source.engine_path, "generationSha256": source.generation_sha256}
                    for source in request.plan.parents]
        if declarations != expected:
            raise ValueError("Connected Mini request differs from its approved private parents")
        if type(config) is not dict or config != {"architectureChoice": "mini"}:
            raise ValueError("Connected Mini assembly uses its reviewed CPU policy rather than supplied overrides")
    return request


def _require_lease(request, lease):
    if request.worker._brain_leases.get(request.storage.name) is not lease or lease.storage_path != request.storage:
        raise RuntimeError("Connected Mini assembly lost its owned Worker lease")
    lease.assert_exclusive()


class _Retirement:
    def __init__(self, request, lease):
        self.request, self.lease = request, lease
        self.retirements = []

    def close(self):
        _require_lease(self.request, self.lease)
        while self.retirements:
            self.retirements[-1]()
            self.retirements.pop()


@contextmanager
def _pagers(request, lease, *, working=False):
    plan = request.plan
    payer = plan.policy
    scratch = Path(tempfile.mkdtemp(prefix=".mini-assembly-", dir=request.storage / "engine"))
    info = scratch.lstat()
    owner = _Retirement(request, lease)
    owner.retirements.append(lambda: _retire_empty_scratch(scratch, (info.st_dev, info.st_ino)))
    try:
        weights = NativeCorePager(scratch / "weights", cpu_hot_bytes=plan.cpu_hot_bytes,
            accelerator_hot_bytes=0, resource_policy=payer, reserve_disk=payer.require_disk)
        owner.retirements.append(lambda: _retire_weights(weights))
        activity = None
        if working:
            activity = WorkingAttentionPager(scratch / "context", resident_budget_bytes=plan.resident_bytes,
                scratch_budget_bytes=plan.scratch_bytes, device_tile_budget_bytes=plan.tile_bytes,
                page_tokens=plan.page_tokens, resource_policy=payer)
            owner.retirements.append(activity.close)
        yield weights, activity, scratch
    finally:
        try:
            owner.close()
        except BaseException:
            request.worker._mini_connected_retirements[request.storage.name] = owner
            raise


def _retained_merge_parents(descriptor):
    groups = descriptor.get("inheritedModalitySelectors", ())
    if groups:
        direct = [group for group in groups if not any(other is not group and other["firstRegion"] <= group["firstRegion"]
            and other["firstRegion"] + other["regionCount"] >= group["firstRegion"] + group["regionCount"] for other in groups)]
        starts = {group["firstRegion"]: group for group in direct}
        parents, index = [], 0
        while index < len(descriptor["regions"]):
            group = starts.get(index)
            if group is None:
                region = descriptor["regions"][index]
                parents.append((region["sourceId"], region["rootSha256"]))
                index += 1
            else:
                parents.append((group["sourceGraphId"], group["sourceRootSha256"]))
                index += group["regionCount"]
        return tuple(parents)
    return tuple((region["sourceId"], region["rootSha256"]) for region in descriptor["regions"])


def _expected_stage(request, *, cancelled=None):
    stage = request.storage / "engine" / _STAGE
    payer = request.plan.policy
    with _record(stage, _MANIFEST, payer) as (value, _):
        descriptor = validate_mini_connected_architecture(value)
    actual = _retained_merge_parents(descriptor)
    expected = tuple((item.brain_id, item.root_sha256) for item in request.plan.parents)
    if descriptor["graphId"] != request.storage.name or actual != expected:
        raise ValueError("Connected Mini retained stage differs from its approved parents")
    verify_mini_connected_sources(stage, descriptor["sha256"], policy=payer, cancelled=cancelled)
    return descriptor


@dataclass(frozen=True, eq=False)
class _NestedMergeBirth:
    request: _Request
    plan: object
    selected_link_bank: dict
    selected_overlays: list
    application_state: dict
    original_application_inputs: Path
    inherited_expert_growth: dict | None
    inherited_depth_growth: dict | None
    inherited_router_growth: dict | None
    latent_replay_proof: dict
    working_page_proof: dict
    saved_afterimage_proof: dict
    lifecycle_proof: dict
    resident_archive_proof: dict
    resident_sources: dict
    app_observation_proof: dict
    working_slots: int
    dialogue_proof: dict
    dialogue_capacities: tuple[tuple[str, int], ...]
    training_steps: int
    replay_queue_proof: dict
    outputs: object


class _NestedStageFiles:
    """Retire only freshly acquired private paths, never parents or a Root."""
    def __init__(self, engine, can_discard=lambda: True):
        from .mini_connected_identity_rebind import _directory
        self.engine, self.can_discard = Path(engine), can_discard
        self.identity = _directory(self.engine)
        self.owned = {}
        self.eligible = {self.engine / name for name in (_STAGE, "mini-connected-live", "mini-connected-banks", "mini-connected-state")}
        self.eligible.add(self.engine.parent / "merge" / "nested-application-inputs")

    def __enter__(self):
        return self

    def __exit__(self, kind, reason, traceback):
        if kind is not None:
            self.discard_if_unpublished()

    def track(self, path):
        from .mini_connected_identity_rebind import _directory
        if path not in self.eligible or path in self.owned or _directory(self.engine) != self.identity:
            raise ValueError("Connected Mini cannot claim a nested stage outside its exact unpublished output")
        self.owned[path] = _directory(path)
        return path

    def mkdir(self, path):
        if path not in self.eligible:
            raise ValueError("Connected Mini cannot create a foreign nested stage")
        path.mkdir(mode=0o700)
        return self.track(path)

    def discard_if_unpublished(self):
        from .mini_connected_identity_rebind import _directory
        if not self.can_discard() or os.path.lexists(self.engine / "brain.json"):
            return
        try:
            if _directory(self.engine) != self.identity:
                return
        except (OSError, ValueError):
            return
        for path, identity in reversed(tuple(self.owned.items())):
            try:
                if _directory(path) == identity and not os.path.lexists(self.engine / "brain.json"):
                    rmtree(path)
            except (OSError, ValueError):
                continue


def stage_private_mini_connected_nested_birth(request, lease, *, cancelled=None):
    """Stage the native payloads; the caller still owes application adoption.

    This is only callable from the original private Merge actor. There is no
    renderer/Worker dispatch opt-in or Ready receipt for this partial stage.
    """
    from contextlib import ExitStack
    import uuid
    from .full_merge import _inside
    from .mini_connected_application import _BANKS_DIR
    from .mini_connected_application_state import save_application_state
    from .mini_connected_conversation import adopt_nested_mini_connected_conversation
    from .mini_connected_link_checkpoint import save_mini_connected_links
    from .mini_connected_merge_afterimages import stage_nested_mini_saved_afterimages
    from .mini_connected_merge_app import stage_nested_mini_app_observations
    from .mini_connected_merge_dialogue import adopt_nested_mini_dialogue, nested_mini_dialogue_capacities, nested_mini_dialogue_proof
    from .mini_connected_merge_lifecycles import mini_merge_lifecycle_proof, stage_mini_merge_lifecycles
    from .mini_connected_merge_replay import (_idle_queue, adopt_nested_mini_latent_replay, require_nested_mini_latent_replay_inputs,
        stage_nested_mini_replay_queue)
    from .mini_connected_merge_resident import (nested_mini_active_resident_count, nested_mini_resident_archive_proof,
        stage_nested_mini_active_residents, stage_nested_mini_resident_archive)
    from .mini_connected_merge_solo import stage_frozen_solo_mini_leaf
    from .mini_connected_merge_working import adopt_nested_mini_cold_working, nested_mini_working_slots, require_nested_mini_working_inputs
    from .mini_connected_merge_sources import (FrozenMiniConnectedMergeInput, _held_flatten_input, combine_mini_connected_nested_router_growth,
        flatten_parent_region_count, plan_mini_connected_flatten, prepare_mini_connected_nested_growth, require_nested_mini_parent_application,
        stage_exact_mini_connected_nested_links,
        stage_mini_connected_nested_application_inputs, stage_mini_connected_nested_birth_overlays,
        stage_mini_connected_nested_retained_regions)

    if _ASSEMBLY.get() is not request or request.thread != threading.get_ident():
        raise ValueError("Connected Mini nested birth needs its original managed private Merge actor")
    _require_lease(request, lease)
    payer, storage = request.plan.policy, request.storage
    engine = storage / "engine"
    outputs = _NestedStageFiles(engine, lambda: storage.name not in request.worker._mini_connected_retirements)
    with payer.active_operation("connected-mini-nested-birth-staging"), outputs, ExitStack() as held:
        frozen, solo_area = [], None
        for source in request.plan.parents:
            original = _inside(storage, source.engine_path)
            with _record(original, "brain.json", payer) as (root, digest):
                if digest != source.root_sha256:
                    raise ValueError("Connected Mini nested birth changed its original frozen parent Root")
                is_connected = root.get("format") == "omni-mini-connected-engine"
            if is_connected:
                frozen.append(FrozenMiniConnectedMergeInput(original, source.brain_id, source.root_sha256))
            else:
                if solo_area is None:
                    solo_area = Path(held.enter_context(tempfile.TemporaryDirectory(prefix=".mini-solo-lift-", dir=storage / "merge")))
                lifted = solo_area / source.brain_id / "engine"
                solo = stage_frozen_solo_mini_leaf(original, lifted, source.brain_id, source.root_sha256,
                    policy=payer, cancelled=cancelled)
                frozen.append(FrozenMiniConnectedMergeInput(lifted, source.brain_id, source.root_sha256, solo))
        frozen = tuple(frozen)
        parents = {source.brain_id: source.engine for source in frozen}
        originals = tuple(held.enter_context(_held_flatten_input(source, payer, cancelled)) for source in frozen)
        count = sum(flatten_parent_region_count(descriptor) for descriptor, _, _ in originals)
        held.enter_context(payer.reserve_ram(65536 + 8192 * count + 2048 * 3 * count * (count - 1),
            "Connected Mini exact nested birth topology"))
        plan = plan_mini_connected_flatten(storage.name, originals)
        training_steps = sum(require_nested_mini_parent_application(source, parents[source.brain_id], policy=payer, cancelled=cancelled)
            for source in plan.parents)
        _idle_queue(storage.name, training_steps)  # Check the joint count before staging any output.
        lifecycle_proof = mini_merge_lifecycle_proof(plan, parents, policy=payer, cancelled=cancelled)
        resident_proof, resident_sources = nested_mini_resident_archive_proof(plan, parents, policy=payer, cancelled=cancelled)
        dialogue_caps = nested_mini_dialogue_capacities(plan, parents, policy=payer, cancelled=cancelled)
        dialogue_proof = nested_mini_dialogue_proof(plan, parents, dialogue_caps, policy=payer, cancelled=cancelled,
            resident_sources=resident_sources, activate_residents=True, lifecycle_proof=lifecycle_proof)
        require_nested_mini_latent_replay_inputs(plan, parents, policy=payer, cancelled=cancelled)
        working_slots = nested_mini_working_slots(plan, parents, policy=payer, cancelled=cancelled)
        cold_slots = working_slots - nested_mini_active_resident_count(plan, resident_sources)
        require_nested_mini_working_inputs(plan, parents, cold_slots, policy=payer, cancelled=cancelled, resident_sources=resident_sources)
        stage = outputs.track(stage_mini_connected_nested_retained_regions(engine, plan, parents, policy=payer, cancelled=cancelled))
        expert_growth, depth_growth = prepare_mini_connected_nested_growth(stage, plan, policy=payer, cancelled=cancelled)
        router_growth = combine_mini_connected_nested_router_growth(plan)
        if any(region.overlay is not None for region in plan.regions):
            outputs.mkdir(engine / "mini-connected-live")
        overlays = stage_mini_connected_nested_birth_overlays(engine, plan, parents, policy=payer, cancelled=cancelled)
        application_inputs = outputs.track(stage_mini_connected_nested_application_inputs(storage / "merge", plan, parents,
            policy=payer, cancelled=cancelled))
        with _pagers(request, lease) as (weights, _, scratch):
            template = construct_mini_connected_links(stage, plan.architecture, weights, cancelled=cancelled)
            bank_dir = outputs.mkdir(engine / _BANKS_DIR)
            filename = f"{uuid.uuid4().hex}.safetensors"
            location = bank_dir / filename
            prepared = {**save_mini_connected_links(template, location), "path": f"{_BANKS_DIR}/{filename}"}
            template_stamp = location.lstat()
            try:
                unchanged, linked = stage_exact_mini_connected_nested_links(engine, storage.name, prepared, frozen,
                    policy=payer, cancelled=cancelled)
                if unchanged.architecture != plan.architecture:
                    raise ValueError("Connected Mini nested birth changed its original staged graph")
            finally:
                if location.exists() and not location.is_symlink():
                    current = location.lstat()
                    if (current.st_dev, current.st_ino) == (template_stamp.st_dev, template_stamp.st_ino):
                        location.unlink()
            # Keep passive history and exact application payloads. Only
            # proven pending text replay may continue in its original group.
            with _open_mini_connected_genesis_stores(storage, scratch / "application", payer, cancelled=cancelled) as stores:
                adopt_nested_mini_connected_conversation(stores.conversation_ledger, plan, parents, payer=payer, cancelled=cancelled)
                if stage_nested_mini_resident_archive(stores.paged_working_memory, plan, parents, policy=payer,
                        cancelled=cancelled) != (resident_proof, resident_sources):
                    raise ValueError("Connected Mini nested resident archive changed its exact original selected payload")
                stage_nested_mini_active_residents(stores.paged_working_memory, plan, parents, resident_sources,
                    policy=payer, cancelled=cancelled)
                if stage_mini_merge_lifecycles(stores.paged_working_memory, plan, parents, policy=payer,
                        cancelled=cancelled) != lifecycle_proof:
                    raise ValueError("Connected Mini nested lifecycle changed its exact selected source state")
                if adopt_nested_mini_dialogue(stores.conversation_ledger, plan, parents, dialogue_caps, policy=payer,
                        cancelled=cancelled, resident_sources=resident_sources, activate_residents=True,
                        lifecycle_proof=lifecycle_proof) != dialogue_proof:
                    raise ValueError("Connected Mini nested dialogue changed from its exact reviewed windows")
                app_proof = stage_nested_mini_app_observations(stores.conversation_ledger, plan, parents, policy=payer, cancelled=cancelled)
                queue_proof = stage_nested_mini_replay_queue(stores.conversation_ledger, plan, parents, training_steps,
                    policy=payer, cancelled=cancelled, lifecycle_episodes=lifecycle_proof["content"]["episodes"])
                replay_proof = adopt_nested_mini_latent_replay(stores.replay, plan, parents, policy=payer, cancelled=cancelled)
                working_proof = adopt_nested_mini_cold_working(stores.paged_working_memory, plan, parents, cold_slots,
                    policy=payer, cancelled=cancelled, resident_sources=resident_sources)
                afterimage_proof = stage_nested_mini_saved_afterimages(stores.paged_working_memory, plan, parents,
                    policy=payer, cancelled=cancelled, lifecycle_proof=lifecycle_proof)
                outputs.mkdir(engine / "mini-connected-state")
                application_state = save_application_state(engine, stores, payer, cancelled)
        _require_lease(request, lease)
        if _current(engine, payer)[0] is not None:
            raise ValueError("Connected Mini nested birth cannot overwrite an installed or selected Root")
    return _NestedMergeBirth(request, plan, linked, overlays, application_state, application_inputs, expert_growth, depth_growth, router_growth,
        replay_proof, working_proof, afterimage_proof, lifecycle_proof, resident_proof, resident_sources, app_proof, working_slots,
        dialogue_proof, dialogue_caps, training_steps, queue_proof, outputs)


def _publish_private_nested_birth(request, lease, birth, *, cancelled=None):
    from .full_merge import _inside
    from .mini_connected_application import _FORMAT, _observed_commit, _validate_root
    from .mini_connected_merge_afterimages import verify_nested_mini_saved_afterimages
    from .mini_connected_merge_app import verify_nested_mini_app_observations
    from .mini_connected_merge_dialogue import nested_mini_dialogue_capacities, nested_mini_dialogue_proof, verify_nested_mini_dialogue
    from .mini_connected_merge_lifecycles import mini_merge_lifecycle_proof, verify_mini_merge_lifecycles
    from .mini_connected_merge_replay import (_allow_live_payload, require_nested_mini_latent_replay_inputs, verify_nested_mini_latent_replay,
        verify_nested_mini_replay_queue)
    from .mini_connected_merge_resident import (nested_mini_active_resident_count, nested_mini_active_resident_sensory_slots,
        nested_mini_resident_archive_proof, verify_nested_mini_active_residents, verify_nested_mini_resident_archive)
    from .mini_connected_merge_working import nested_mini_working_slots, require_nested_mini_working_inputs, verify_nested_mini_cold_working
    from .mini_connected_merge_sources import require_nested_mini_parent_application
    from .persistence import atomic_write_json
    from .unlearning_fence import require_snapshot_source_fence
    from hashlib import sha256
    import json

    if type(birth) is not _NestedMergeBirth or birth.request is not request or _ASSEMBLY.get() is not request:
        raise ValueError("Connected Mini nested birth cannot borrow another private Merge actor")
    _require_lease(request, lease)
    payer, engine = request.plan.policy, request.storage / "engine"
    descriptor = _expected_stage(request, cancelled=cancelled)
    if descriptor != birth.plan.architecture or not descriptor.get("inheritedModalitySelectors") or _current(engine, payer)[0] is not None:
        raise ValueError("Connected Mini nested birth needs its exact unpublished grouped Root")
    parent_paths, training_steps = {}, 0
    for source, original in zip(request.plan.parents, birth.plan.parents, strict=True):
        parent = _inside(request.storage, source.engine_path)
        parent_paths[source.brain_id] = parent
        with _record(parent, "brain.json", payer) as (root, digest):
            if digest != original.root_sha256 or root != original.selected_root:
                raise ValueError("Connected Mini nested birth source changed before final publication")
            require_snapshot_source_fence(source.brain_id, root, parent, policy=payer)
            training_steps += require_nested_mini_parent_application(original, parent, policy=payer, cancelled=cancelled)
    if training_steps != birth.training_steps:
        raise ValueError("Connected Mini nested birth changed its exact completed training count")
    lifecycle_proof = mini_merge_lifecycle_proof(birth.plan, parent_paths, policy=payer, cancelled=cancelled)
    if lifecycle_proof != birth.lifecycle_proof:
        raise ValueError("Connected Mini nested birth changed its exact selected lifecycle clocks or bytes")
    resident_proof, resident_sources = nested_mini_resident_archive_proof(birth.plan, parent_paths, policy=payer, cancelled=cancelled)
    if (resident_proof, resident_sources) != (birth.resident_archive_proof, birth.resident_sources):
        raise ValueError("Connected Mini nested birth changed its exact selected parent resident workspaces")
    dialogue_caps = nested_mini_dialogue_capacities(birth.plan, parent_paths, policy=payer, cancelled=cancelled)
    if (dialogue_caps != birth.dialogue_capacities or nested_mini_dialogue_proof(birth.plan, parent_paths, dialogue_caps,
            policy=payer, cancelled=cancelled, resident_sources=resident_sources, activate_residents=True,
            lifecycle_proof=lifecycle_proof) != birth.dialogue_proof):
        raise ValueError("Connected Mini nested birth changed its exact selected parent dialogue")
    require_nested_mini_latent_replay_inputs(birth.plan, parent_paths, policy=payer, cancelled=cancelled)
    if nested_mini_working_slots(birth.plan, parent_paths, policy=payer, cancelled=cancelled) != birth.working_slots:
        raise ValueError("Connected Mini nested birth changed its exact workspace capacity")
    cold_slots = birth.working_slots - nested_mini_active_resident_count(birth.plan, resident_sources)
    require_nested_mini_working_inputs(birth.plan, parent_paths, cold_slots,
        policy=payer, cancelled=cancelled, resident_sources=resident_sources)
    verify_application_state(engine, birth.application_state, payer, cancelled)
    verify_nested_mini_dialogue(engine, request.storage.name, birth.application_state["conversation"],
        min(capacity for _, capacity in dialogue_caps), birth.dialogue_proof, policy=payer, cancelled=cancelled,
        sensory_slots=nested_mini_active_resident_sensory_slots(birth.plan, resident_sources), lifecycle_proof=lifecycle_proof)
    verify_mini_merge_lifecycles(engine, descriptor, birth.application_state["working"], lifecycle_proof, policy=payer, cancelled=cancelled)
    if (birth.app_observation_proof["rows"] or birth.replay_queue_proof["pending"] or birth.saved_afterimage_proof["owners"]) and not _allow_live_payload(birth.plan, payer):
        raise ValueError("Connected Mini inherited App, replay, or afterimage source policy changed before selected publication")
    verify_nested_mini_app_observations(engine, descriptor, birth.application_state["conversation"],
        birth.app_observation_proof, policy=payer, cancelled=cancelled)
    completed_replay_sources = verify_nested_mini_replay_queue(engine, descriptor, birth.application_state["conversation"],
        birth.replay_queue_proof, policy=payer, cancelled=cancelled, lifecycle_episodes=lifecycle_proof["content"]["episodes"])
    witnessed_completions = any(parent.brain_id in completed_replay_sources for parent in birth.plan.parents)
    verify_nested_mini_latent_replay(engine, request.storage.name, birth.application_state["replay"],
        descriptor["shape"]["dModel"], birth.latent_replay_proof, policy=payer, cancelled=cancelled)
    verify_nested_mini_active_residents(engine, birth.application_state["working"], birth.plan, parent_paths, resident_sources,
        policy=payer, cancelled=cancelled)
    verify_nested_mini_cold_working(engine, request.storage.name, birth.application_state["working"], descriptor["shape"]["dModel"],
        len(descriptor["regions"]), birth.working_page_proof, policy=payer, cancelled=cancelled, proved_resident=bool(resident_sources))
    verify_nested_mini_saved_afterimages(engine, descriptor, birth.application_state["working"], birth.saved_afterimage_proof,
        policy=payer, cancelled=cancelled)
    verify_nested_mini_resident_archive(engine, descriptor, birth.application_state["working"], resident_proof,
        policy=payer, cancelled=cancelled)
    _verify_regional_overlays(engine, descriptor, birth.selected_overlays, payer, cancelled)
    bank = birth.selected_link_bank
    if _regional_file(engine, bank["path"], payer, cancelled) != {key: bank[key] for key in ("path", "bytes", "sha256")}:
        raise ValueError("Connected Mini nested birth lost the exact inherited bank")
    selected = {"format": _FORMAT, "formatVersion": 1, "brain_id": request.storage.name,
        "architectureSha256": descriptor["sha256"], "selectedLinkBank": bank,
        "selectedRegions": birth.selected_overlays, "applicationState": birth.application_state}
    if birth.inherited_expert_growth is not None:
        selected["expertGrowth"] = birth.inherited_expert_growth
    if birth.inherited_depth_growth is not None:
        selected["depthGrowth"] = birth.inherited_depth_growth
    if birth.inherited_router_growth is not None:
        selected["routerGrowth"] = birth.inherited_router_growth
    _validate_root(selected, request.storage.name)
    raw = json.dumps(selected, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    stamp = sha256(raw).hexdigest()
    payer.require_disk(len(raw), "Connected Mini grouped Root-last publication")
    _require_lease(request, lease)
    _check(cancelled)
    if _current(engine, payer)[0] is not None:
        raise ValueError("Connected Mini nested birth cannot overwrite a selected Root")
    if (resident_proof["owners"] or lifecycle_proof["content"]["owners"] or witnessed_completions
            or birth.replay_queue_proof["pending"]) and not _allow_live_payload(birth.plan, payer):
        raise ValueError("Connected Mini resident, lifecycle, or replay source exclusions changed during Root selection")
    from .unlearning_fence import read_source_fence

    if any(read_source_fence(owner, policy=payer) is not None
           for owner in birth.replay_queue_proof.get("appSourceOwners", ())):
        raise ValueError("Connected Mini replay's original App source was excluded before Root selection")
    try:
        atomic_write_json(engine / "brain.json", selected)
    except BaseException:
        observed = _observed_commit(engine, payer, stamp, None)
        if observed is None:
            raise
    else:
        observed = _observed_commit(engine, payer, stamp, None)
    if observed is None or observed.root != selected:
        raise ValueError("Connected Mini nested birth did not select its original exact staged Root")
    return _receipt(request, descriptor, stamp)


def _receipt(request, descriptor, root_sha):
    return {"format": "omni-mini-connected-assembly", "formatVersion": 1, "brainId": request.storage.name,
        "architectureVersion": 9, "architectureSha256": descriptor["sha256"], "selectedRootSha256": root_sha,
        "regionCount": len(descriptor["regions"]), "executionDevice": "cpu", "applicationReady": False}


def assemble_private_mini_connected(request, lease, *, cancelled=None, progress=None):
    _require_lease(request, lease)
    _check(cancelled)
    storage, payer = request.storage, request.plan.policy
    engine = storage / "engine"
    stage = engine / _STAGE
    with payer.active_operation("connected-mini-assembly"):
        root, stamp = _current(engine, payer)
        if root is None and not stage.exists() and not stage.is_symlink():
            from .full_merge import _inside
            modes = []
            for source in request.plan.parents:
                with _record(_inside(storage, source.engine_path), "brain.json", payer) as (parent, digest):
                    if digest != source.root_sha256:
                        raise ValueError("Connected Mini assembly changed its original parent Root")
                    modes.append(parent.get("format") == "omni-mini-connected-engine")
            if any(modes):
                if progress is not None:
                    progress("retaining", {"parents": len(modes)})
                birth = stage_private_mini_connected_nested_birth(request, lease, cancelled=cancelled)
                try:
                    return _publish_private_nested_birth(request, lease, birth, cancelled=cancelled)
                except BaseException:
                    birth.outputs.discard_if_unpublished()
                    raise
        if stage.exists() or stage.is_symlink() or root is not None:
            descriptor = _expected_stage(request, cancelled=cancelled)
        else:
            from .full_merge import _inside
            parents = tuple({"brainId": source.brain_id, "enginePath": _inside(storage, source.engine_path),
                "rootSha256": source.root_sha256} for source in request.plan.parents)
            if progress is not None:
                progress("retaining", {"parents": len(parents)})
            descriptor = stage_mini_connected_sources(stage, storage.name, parents, policy=payer, cancelled=cancelled)
        if root is None:
            if descriptor.get("inheritedModalitySelectors"):
                raise ValueError("Connected Mini nested state is staged; ordinary assembly cannot overwrite inherited selector or application state")
            from .full_merge import _inside
            from .mini_connected_merge_replay import verify_nested_mini_latent_replay, verify_nested_mini_replay_queue
            from .mini_connected_merge_solo import stage_initial_mini_cold_state
            from .mini_connected_merge_working import verify_nested_mini_cold_working
            from .unlearning_fence import read_source_fence

            parent_paths = {source.brain_id: _inside(storage, source.engine_path) for source in request.plan.parents}
            with _pagers(request, lease) as (weights, _, scratch):
                if progress is not None:
                    progress("linking", {"regions": len(descriptor["regions"])})
                bank = construct_mini_connected_links(stage, descriptor, weights, cancelled=cancelled)
                _require_lease(request, lease)
                with _open_mini_connected_genesis_stores(storage, scratch / "application", payer, cancelled=cancelled) as stores:
                    adopted = adopt_mini_connected_conversation(
                        stores.conversation_ledger, descriptor, stage, payer=payer, cancelled=cancelled)
                    if progress is not None:
                        progress("history-staged", adopted["counts"])
                    proof = stage_initial_mini_cold_state(stores, descriptor, parent_paths, policy=payer, cancelled=cancelled)
                    _check(cancelled)
                    _require_lease(request, lease)
                    if _current(engine, payer)[1] is not None:
                        raise ValueError("Connected Mini output Root appeared during new graph assembly")

                    def verify_genesis(selected):
                        width = descriptor["shape"]["dModel"]
                        resident = proof.get("resident")
                        lifecycle = proof.get("lifecycle")
                        verify_nested_mini_latent_replay(engine, storage.name, selected["replay"], width, proof["replay"],
                                                        policy=payer, cancelled=cancelled)
                        if "queue" in proof:
                            verify_nested_mini_replay_queue(engine, descriptor, selected["conversation"], proof["queue"],
                                policy=payer, cancelled=cancelled,
                                lifecycle_episodes=None if lifecycle is None else lifecycle["proof"]["content"]["episodes"])
                        verify_nested_mini_cold_working(engine, storage.name, selected["working"], width,
                            len(descriptor["regions"]), proof["working"], policy=payer, cancelled=cancelled,
                            proved_resident=resident is not None)
                        if resident is not None:
                            from .mini_connected_merge_dialogue import verify_nested_mini_dialogue
                            from .mini_connected_merge_resident import (nested_mini_active_resident_sensory_slots,
                                nested_mini_resident_archive_proof, verify_nested_mini_active_residents, verify_nested_mini_resident_archive)

                            plan, sources = resident["plan"], resident["sources"]
                            if nested_mini_resident_archive_proof(plan, parent_paths, policy=payer,
                                    cancelled=cancelled) != (resident["archive"], sources):
                                raise ValueError("Initial Mini resident source changed before publication")
                            verify_nested_mini_resident_archive(engine, descriptor, selected["working"], resident["archive"],
                                policy=payer, cancelled=cancelled)
                            verify_nested_mini_active_residents(engine, selected["working"], plan, parent_paths, sources,
                                policy=payer, cancelled=cancelled)
                            verify_nested_mini_dialogue(engine, storage.name, selected["conversation"], min(item[1] for item in resident["caps"]),
                                resident["dialogue"], policy=payer, cancelled=cancelled,
                                sensory_slots=nested_mini_active_resident_sensory_slots(plan, sources),
                                lifecycle_proof=None if lifecycle is None else lifecycle["proof"])
                        if lifecycle is not None:
                            from .mini_connected_merge_dialogue import verify_nested_mini_dialogue
                            from .mini_connected_merge_lifecycles import mini_merge_lifecycle_proof, verify_mini_merge_lifecycles

                            expected = lifecycle["proof"]
                            if mini_merge_lifecycle_proof(lifecycle["plan"], parent_paths, policy=payer, cancelled=cancelled) != expected:
                                raise ValueError("Initial Mini lifecycle source changed before publication")
                            verify_mini_merge_lifecycles(engine, descriptor, selected["working"], expected, policy=payer, cancelled=cancelled)
                            if resident is None:
                                verify_nested_mini_dialogue(engine, storage.name, selected["conversation"],
                                    min(item[1] for item in lifecycle["caps"]), lifecycle["dialogue"], policy=payer,
                                    cancelled=cancelled, lifecycle_proof=expected)
                        source_owners = set(parent_paths) | set(proof.get("queue", {}).get("appSourceOwners", ()))
                        if (proof["replay"]["rows"] or proof["working"]["rows"] or "queue" in proof) and any(
                                read_source_fence(owner, policy=payer) is not None for owner in source_owners):
                            raise ValueError("Initial Mini cold source exclusions changed before publication")
                        _require_lease(request, lease)

                    save_mini_connected_checkpoint(storage, descriptor, bank, cancelled=cancelled,
                                                   application_stores=stores, _verify_genesis_application=verify_genesis)
                root, stamp = _current(engine, payer)
        if root is None or root["architectureSha256"] != descriptor["sha256"]:
            raise ValueError("Connected Mini output Root selected another graph")
        bank_receipt = root["selectedLinkBank"]
        if _regional_file(engine, bank_receipt["path"], payer, cancelled) != {
                key: bank_receipt[key] for key in ("path", "bytes", "sha256")}:
            raise ValueError("Connected Mini selected link bank checksum differs")
        _verify_regional_overlays(engine, descriptor, root.get("selectedRegions", []), payer, cancelled)
        if "applicationState" in root:
            verify_application_state(engine, root["applicationState"], payer, cancelled)
        if _current(engine, payer)[1] != stamp:
            raise ValueError("Connected Mini assembly lost its observed output Root")
        if progress is not None:
            progress("assembled", {"regions": len(descriptor["regions"]), "applicationReady": False})
        return _receipt(request, descriptor, stamp)


def verify_private_mini_connected(request, lease, *, cancelled=None):
    _require_lease(request, lease)
    payer = request.plan.policy
    storage = request.storage
    with payer.active_operation("connected-mini-verification"):
        descriptor = _expected_stage(request, cancelled=cancelled)
        root, stamp = _current(storage / "engine", payer)
        if root is None or root["architectureSha256"] != descriptor["sha256"]:
            raise ValueError("Connected Mini verification needs its actual selected assembled graph")
        plan = request.plan
        with payer.reserve_ram(2 * (plan.cpu_hot_bytes + plan.resident_bytes) + plan.tile_bytes,
                               "Connected Mini reviewed verification pager admission"):
            pass
        with _pagers(request, lease, working=True) as (weights, working, scratch):
            with open_mini_connected_checkpoint(storage, weights, working, scratch / "regions", cancelled=cancelled) as opened:
                if opened.selected_root != root or len(opened.decoder.regions) != len(descriptor["regions"]):
                    raise ValueError("Connected Mini verification reopened another graph")
        _require_lease(request, lease)
        if _current(storage / "engine", payer)[1] != stamp:
            raise ValueError("Connected Mini verification lost the original selected Root")
        return {**_receipt(request, descriptor, stamp), "exactNativeReopen": True}
