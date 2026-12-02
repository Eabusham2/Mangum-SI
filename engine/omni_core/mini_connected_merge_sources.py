"""Closed saved-state topology for a flattened Connected Mini merge.

This plan keeps the immediate-parent selections separate from the immutable
solo leaves. It does not stage files, grant a Worker, or imply that a larger
joint selector can replace a parent's learned selector or application state.
"""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import rmtree
import sqlite3
import struct
from types import SimpleNamespace
import uuid

from .mini_connected_application import _LIVE_DIR, _STAGE, _checked_regional_overlay_receipts, _validate_root, _verify_regional_overlays
from .mini_connected_identity_rebind import _candidate_file, _directory, _padded_header
from .mini_connected_layout import (
    is_mini_connected_digest, is_mini_connected_id, make_mini_connected_architecture,
    mini_connected_selector_sources, mini_region_engine_path, validate_mini_connected_architecture,
)
from .mini_connected_merge_banks import MiniConnectedBankSelection, stage_mini_connected_directed_bank
from .mini_connected_pair_rebind import _copy_member
from .mini_connected_sources import (_MANIFEST, _check, _record, _retained_expert_count, _retained_region,
    _tree_seal, _unique_json, verify_mini_connected_sources)
from .mini_creation_origin import _owned_file
from .offload import ResourcePolicy
from .persistence import atomic_write_json
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import require_snapshot_source_fence


_WINDOW = 65536


@dataclass(frozen=True, slots=True)
class FrozenMiniConnectedMergeInput:
    engine: Path
    brain_id: str
    root_sha256: str
    solo: MiniConnectedSoloLift | None = None


@dataclass(frozen=True, slots=True)
class MiniConnectedSoloLift:
    region: dict
    application_state: dict


@dataclass(frozen=True, slots=True)
class MiniConnectedFlattenedParent:
    brain_id: str
    root_sha256: str
    first_region: int
    region_count: int
    architecture_sha256: str
    selector: dict | None
    selected_root: dict
    grouped: bool
    solo: MiniConnectedSoloLift | None = None

    @property
    def application_state(self):
        return self.selected_root["applicationState"] if self.solo is None else self.solo.application_state

    @property
    def selected_bank(self):
        return self.selected_root["selectedLinkBank"]


@dataclass(frozen=True, slots=True)
class MiniConnectedFlattenedRegion:
    source_brain_id: str
    source_index: int
    target_index: int
    ancestor: dict
    overlay: dict | None


@dataclass(frozen=True, slots=True)
class MiniConnectedFlattenedPlan:
    architecture: dict
    parents: tuple[MiniConnectedFlattenedParent, ...]
    regions: tuple[MiniConnectedFlattenedRegion, ...]


def plan_mini_connected_flatten(graph_id, parents):
    """Bind ordered `(architecture, exact Root bytes, approved SHA)` inputs.

    The caller holds admitted immutable metadata. This is a file-role plan;
    every receipt still needs verification against its actual frozen payload.
    """
    if not is_mini_connected_id(graph_id) or type(parents) is not tuple or len(parents) < 2:
        raise ValueError("A nested Connected Mini merge needs distinct ordered checked parent Roots")
    direct, leaves = {graph_id.upper()}, set()
    groups, regions, selector_sources = [], [], []
    for candidate in parents:
        if type(candidate) is not tuple or len(candidate) != 3:
            raise ValueError("Connected Mini flattening lost a reviewed parent Root selection")
        architecture, raw_root, expected_digest = candidate
        if type(raw_root) is not bytes or not is_mini_connected_digest(expected_digest) or sha256(raw_root).hexdigest() != expected_digest:
            raise ValueError("Connected Mini flattening changed an original approved Root")
        selected = json.loads(raw_root, object_pairs_hook=_unique_json)
        if type(architecture) is MiniConnectedSoloLift:
            ancestor = architecture.region
            owner, target = ancestor["sourceId"], len(regions)
            if (owner.upper() in direct or owner.upper() in leaves or not isinstance(selected, dict)
                    or selected.get("brain_id") != owner or selected.get("format") != "omni-cortex-engine"
                    or selected.get("release_format") != "stable-1.0" or ancestor["rootSha256"] != expected_digest):
                raise ValueError("Connected Mini flattening needs a distinct exact original solo leaf")
            direct.add(owner.upper()); leaves.add(owner.upper())
            groups.append(MiniConnectedFlattenedParent(owner, expected_digest, target, 1, ancestor["nativeArchitectureSha256"],
                None, selected, False, architecture))
            regions.append(MiniConnectedFlattenedRegion(owner, 0, target, {**ancestor, "path": mini_region_engine_path(target)}, None))
            continue
        descriptor = validate_mini_connected_architecture(architecture)
        owner = descriptor["graphId"]
        if owner.upper() in direct or owner.upper() in leaves:
            raise ValueError("Connected Mini flattening needs distinct immediate and regional owners")
        direct.add(owner.upper())
        if type(selected) is dict and "connectedExecution" in selected:
            raise ValueError("A format-9 merge parent cannot transfer or reissue its retained execution")
        _validate_root(selected, owner)
        if selected["architectureSha256"] != descriptor["sha256"] or "applicationState" not in selected:
            raise ValueError("Connected Mini flattening lost the parent's actual graph or selected application state")
        overlays = _checked_regional_overlay_receipts(descriptor, selected.get("selectedRegions", []))
        first = len(regions)
        selector_sources.append({"sourceGraphId": owner, "sourceArchitectureSha256": descriptor["sha256"],
            "sourceRootSha256": expected_digest, "firstRegion": first, "regionCount": len(descriptor["regions"]),
            "zeroInitialization": descriptor["modalitySelector"]["initialization"] == "littlebit-zero-v1"})
        for inherited in mini_connected_selector_sources(descriptor):
            selector_sources.append({**inherited, "firstRegion": first + inherited["firstRegion"]})
        groups.append(MiniConnectedFlattenedParent(owner, expected_digest, first, len(descriptor["regions"]),
            descriptor["sha256"], descriptor["modalitySelector"], selected, bool(descriptor.get("inheritedModalitySelectors"))))
        for index, ancestor in enumerate(descriptor["regions"]):
            leaf = ancestor["sourceId"].upper()
            if leaf in direct or leaf in leaves:
                raise ValueError("Connected Mini flattening has overlapping retained region owners")
            leaves.add(leaf)
            target = first + index
            regions.append(MiniConnectedFlattenedRegion(owner, index, target, {**ancestor, "path": mini_region_engine_path(target)},
                overlays[index] if overlays else None))
    if not selector_sources:
        raise ValueError("Connected Mini nested flattening needs an actual connected parent group")
    result = make_mini_connected_architecture(graph_id, [region.ancestor for region in regions], inherited_selector_sources=tuple(selector_sources))
    return MiniConnectedFlattenedPlan(result, tuple(groups), tuple(regions))


@contextmanager
def _held_flatten_input(selection, policy, cancelled):
    engine = Path(selection.engine)
    if (not is_mini_connected_id(selection.brain_id) or not is_mini_connected_digest(selection.root_sha256)
            or engine.name != "engine" or engine.parent.name != selection.brain_id):
        raise ValueError("Connected Mini nested staging needs its ordered private parent owner")
    _directory(engine)
    stage = engine / _STAGE
    size = _owned_file(engine, "brain.json").stat(follow_symlinks=False).st_size
    with (policy.reserve_ram(16 * size + _WINDOW, "Connected Mini exact original merge Root"),
          _owned_fd(engine, "brain.json", size) as fd, os.fdopen(os.dup(fd), "rb") as stream):
        _check(cancelled)
        raw = stream.read(size + 1)
        if len(raw) != size or sha256(raw).hexdigest() != selection.root_sha256:
            raise ValueError("Connected Mini nested staging changed an original approved Root or descriptor owner")
        if type(selection.solo) is MiniConnectedSoloLift:
            yield selection.solo, raw, selection.root_sha256
        else:
            _directory(stage)
            with _record(stage, _MANIFEST, policy) as (descriptor, _):
                if descriptor.get("graphId") != selection.brain_id:
                    raise ValueError("Connected Mini nested staging changed an original approved descriptor owner")
                yield descriptor, raw, selection.root_sha256


def flatten_parent_region_count(descriptor):
    return 1 if type(descriptor) is MiniConnectedSoloLift else len(descriptor["regions"])


def nested_original_region_engine(plan, parents, entry):
    parent = next(source for source in plan.parents if source.brain_id == entry.source_brain_id)
    engine = Path(parents[parent.brain_id])
    return engine if parent.solo is not None else engine / _STAGE / mini_region_engine_path(entry.source_index)


def stage_exact_mini_connected_nested_links(engine, graph_id, template, parents, *, policy, cancelled=None):
    """Price and stage links against real held parent Roots; do not select a Root.

    The remaining consumer must stage exact regional and application payloads
    before the candidate can be runnable.
    """
    if (type(policy) is not ResourcePolicy or type(parents) is not tuple or len(parents) < 2
            or any(type(item) is not FrozenMiniConnectedMergeInput for item in parents)
            or not is_mini_connected_id(graph_id) or cancelled is not None and not callable(cancelled)):
        raise ValueError("Connected Mini nested staging needs owned parent declarations and resource policy")
    engine = Path(engine)
    target = _directory(engine)
    banks = _directory(engine / "mini-connected-banks")

    def require_unpublished():
        _check(cancelled)
        if (engine.name != "engine" or engine.parent.name != graph_id or _directory(engine) != target
                or _directory(engine / "mini-connected-banks") != banks
                or any(os.path.lexists(engine / member) for member in ("brain.json", "mini-connected-origin.json"))):
            raise ValueError("Connected Mini nested staging needs a distinct unpublished Root owner")

    require_unpublished()
    output = identity = None
    try:
        with ExitStack() as held:
            original = tuple(held.enter_context(_held_flatten_input(parent, policy, cancelled)) for parent in parents)
            count = sum(flatten_parent_region_count(descriptor) for descriptor, _, _ in original)
            held.enter_context(policy.reserve_ram(_WINDOW + 8192 * count + 2048 * 3 * count * (count - 1),
                "Connected Mini flattened merge topology"))
            plan = plan_mini_connected_flatten(graph_id, original)
            sources = []
            for source, derived, (descriptor, _, _) in zip(parents, plan.parents, original, strict=True):
                require_snapshot_source_fence(source.brain_id, derived.selected_root, source.engine, policy=policy)
                if derived.solo is None:
                    sources.append(MiniConnectedBankSelection(source.engine, descriptor, derived.selected_bank))
            require_unpublished()
            receipt = stage_mini_connected_directed_bank(engine, plan.architecture, template, tuple(sources), policy=policy, cancelled=cancelled)
            output = engine / receipt["path"]
            info = output.lstat()
            identity = info.st_dev, info.st_ino
            for source, derived in zip(parents, plan.parents, strict=True):
                require_snapshot_source_fence(source.brain_id, derived.selected_root, source.engine, policy=policy)
            require_unpublished()
        return plan, receipt
    except BaseException:
        if output is not None and identity is not None:
            try:
                info = output.lstat()
                if (info.st_dev, info.st_ino) == identity and _directory(output.parent) == banks:
                    output.unlink()
            except FileNotFoundError:
                pass
        raise


def _require_region_stage(engine, plan, parents, policy):
    if (type(policy) is not ResourcePolicy or type(plan) is not MiniConnectedFlattenedPlan or type(parents) is not dict
            or set(parents) != {item.brain_id for item in plan.parents}):
        raise ValueError("Connected Mini regional birth needs its original ordered private parents")
    engine = Path(engine)
    target = _directory(engine)
    if (engine.name != "engine" or engine.parent.name != plan.architecture["graphId"]
            or os.path.lexists(engine / "brain.json") or os.path.lexists(engine / "mini-connected-origin.json")):
        raise ValueError("Connected Mini regional birth needs its unpublished target Root")
    for owner, original in parents.items():
        source = Path(original)
        if (source.name != "engine" or source.parent.name != owner or _directory(source)[0] != target[0]
                or source == engine or source.is_relative_to(engine) or engine.is_relative_to(source)):
            raise ValueError("Connected Mini regional birth cannot use another owned or foreign-volume source")
    return engine, target


def stage_mini_connected_baseline_liquid(leaf, receipt, output, width, *, policy, cancelled=None):
    """Transfer one native F32 liquid tensor from an exact retained MSS file."""
    import torch
    from .bounded_tensor_io import BoundedTensorFile
    from .mini_connected_link_checkpoint import _digest

    if (type(policy) is not ResourcePolicy or type(width) is not int or width < 1
            or type(receipt) is not dict or set(receipt) != {"path", "bytes", "sha256", "tensorCount"}
            or type(receipt["tensorCount"]) is not int or receipt["tensorCount"] < 1
            or type(receipt["bytes"]) is not int or receipt["bytes"] < 8 or not is_mini_connected_digest(receipt["sha256"])):
        raise ValueError("Connected Mini mixed birth requires its original typed liquid receipt")
    leaf, output = Path(leaf), Path(output)
    _directory(leaf); _directory(output.parent)
    source_path = _owned_file(leaf, receipt["path"])
    created = []
    try:
        with _owned_fd(leaf, receipt["path"], receipt["bytes"]) as fd, os.fdopen(os.dup(fd), "rb") as source:
            prefix = source.read(8)
            size = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
            if not 0 < size <= min(receipt["bytes"] - 8, 100_000_000):
                raise ValueError("Connected Mini retained baseline plasticity has no bounded header")
            with policy.reserve_ram(8 * size + 3 * _WINDOW, "Connected Mini mixed birth exact activity extraction"):
                if _digest(source, cancelled) != receipt["sha256"]:
                    raise ValueError("Connected Mini retained baseline plasticity checksum changed")
                reader = BoundedTensorFile(source_path)
                spec = reader.specs.get("state.liquid")
                extent = width * 4
                if (reader._identity != BoundedTensorFile._source_identity(os.fstat(fd)) or len(reader.specs) != receipt["tensorCount"]
                        or spec is None or spec.dtype is not torch.float32 or spec.shape != (1, width) or spec.byte_count != extent):
                    raise ValueError("Connected Mini retained baseline liquid lost its exact regional geometry")
                header = _padded_header({"state.liquid": {"dtype": "F32", "shape": [1, width], "data_offsets": [0, extent]}})
                prefix = struct.pack("<Q", len(header))
                total = len(prefix) + len(header) + extent
                policy.require_disk(total, "Connected Mini selected baseline regional activity")
                source.seek(spec.offset)
                digest = sha256(prefix + header)
                with _candidate_file(output, created) as stream:
                    stream.write(prefix); stream.write(header)
                    remaining = extent
                    while remaining:
                        _check(cancelled)
                        data = source.read(min(remaining, _WINDOW))
                        if not data:
                            raise ValueError("Connected Mini retained baseline liquid ended before its extent")
                        stream.write(data); digest.update(data)
                        remaining -= len(data)
                    stream.flush(); os.fsync(stream.fileno())
        return {"bytes": total, "sha256": digest.hexdigest()}
    except BaseException:
        for path, (device, inode) in created:
            if path.exists() and not path.is_symlink():
                info = path.lstat()
                if (info.st_dev, info.st_ino) == (device, inode):
                    path.unlink()
        raise


def stage_mini_connected_nested_birth_overlays(engine, plan, parents, *, policy, cancelled=None):
    """Copy packed native hosts and liquid activity, changing only cohort paths."""
    engine, target = _require_region_stage(engine, plan, parents, policy)
    original = tuple(region.overlay for region in plan.regions)
    if not any(original):
        return []
    relative = f"{_LIVE_DIR}/{uuid.uuid4().hex}"
    target_parent = engine / _LIVE_DIR
    target_parent.mkdir(exist_ok=True, mode=0o700)
    parent_identity = _directory(target_parent)
    cohort = engine / relative
    cohort.mkdir(mode=0o700)
    identity = _directory(cohort)
    selected = []
    try:
        for region, overlay in zip(plan.regions, original, strict=True):
            _check(cancelled)
            if _directory(engine) != target or _directory(target_parent) != parent_identity or _directory(cohort) != identity:
                raise ValueError("Connected Mini regional birth lost its private overlay destination")
            index = region.target_index
            entry = {"index": index, "parentRootSha256": region.ancestor["rootSha256"]}
            if overlay is not None:
                for role in ("core", "activity"):
                    source = overlay[role]
                    destination = f"{relative}/{index}-{role}.safetensors"
                    _copy_member(Path(parents[region.source_brain_id]), engine, source, policy, cancelled, as_name=destination)
                    entry[role] = {**source, "path": destination}
            else:
                # A birth-only parent's actual format-8 leaf was already
                # sealed into this candidate. Keep its packed host and exact
                # baseline liquid in the same complete remapped cohort.
                ancestor = region.ancestor
                leaf = engine / _STAGE / ancestor["path"]
                if _retained_region(leaf, index, ancestor["sourceId"], ancestor["rootSha256"], policy, cancelled) != ancestor:
                    raise ValueError("Connected Mini mixed birth lost its exact baseline regional source")
                baseline = ancestor["roles"]["core"]
                selected_core = {"path": "state/" + baseline["path"], "bytes": baseline["bytes"], "sha256": baseline["sha256"]}
                core = f"{relative}/{index}-core.safetensors"
                _copy_member(leaf, engine, selected_core, policy, cancelled, as_name=core)
                entry["core"] = {**selected_core, "path": core}
                activity = f"{relative}/{index}-activity.safetensors"
                baseline = ancestor["roles"]["plasticity"]
                entry["activity"] = {**stage_mini_connected_baseline_liquid(leaf / "state", baseline,
                    engine / activity, ancestor["dModel"], policy=policy, cancelled=cancelled), "path": activity}
            selected.append(entry)
        _verify_regional_overlays(engine, plan.architecture, selected, policy, cancelled)
        _require_region_stage(engine, plan, parents, policy)
        if _directory(engine) != target or _directory(cohort) != identity:
            raise ValueError("Connected Mini regional birth lost its exact staged overlay cohort")
        return selected
    except BaseException:
        if cohort.exists() and not cohort.is_symlink() and _directory(cohort) == identity:
            rmtree(cohort)
        raise


def stage_mini_connected_nested_retained_regions(engine, plan, parents, *, policy, cancelled=None):
    """Copy the original format-8 leaf trees, including their immutable origin."""
    engine, target = _require_region_stage(engine, plan, parents, policy)
    sources = {}
    for original in plan.parents:
        _check(cancelled)
        root = Path(parents[original.brain_id])
        require_snapshot_source_fence(original.brain_id, original.selected_root, root, policy=policy)
        sources[original.brain_id] = ((root,) if original.solo is not None else
            verify_mini_connected_sources(root / _STAGE, original.architecture_sha256, policy=policy, cancelled=cancelled))
    stage = engine / _STAGE
    if _directory(engine) != target:
        raise ValueError("Connected Mini regional birth lost its private retained source owner")
    stage.mkdir(mode=0o700)
    identity = _directory(stage)
    try:
        for item in plan.regions:
            _check(cancelled)
            output = stage / item.ancestor["path"]
            if _directory(stage) != identity:
                raise ValueError("Connected Mini regional birth lost its private retained source directory")
            output.parent.mkdir(parents=True, mode=0o700)
            tree = _tree_seal(sources[item.source_brain_id][item.source_index], policy, cancelled, destination=output)
            if any(tree[key] != item.ancestor[key] for key in ("fileCount", "closureSha256")):
                raise ValueError("Connected Mini regional birth lost the original immutable source tree")
        _check(cancelled)
        atomic_write_json(stage / _MANIFEST, plan.architecture)
        verify_mini_connected_sources(stage, plan.architecture["sha256"], policy=policy, cancelled=cancelled)
        if _directory(engine) != target or _directory(stage) != identity:
            raise ValueError("Connected Mini regional birth changed its exact retained source closure")
        return stage
    except BaseException:
        if stage.exists() and not stage.is_symlink() and _directory(stage) == identity:
            rmtree(stage)
        raise


def combine_mini_connected_nested_expert_growth(plan, retained_counts):
    """Keep actual learned owner counts and original birth evidence coordinates."""
    from .mini_connected_expert_growth_state import checked_mini_connected_expert_growth, empty_mini_connected_expert_growth

    if type(plan) is not MiniConnectedFlattenedPlan or type(retained_counts) is not tuple or len(retained_counts) != len(plan.regions):
        raise ValueError("Connected Mini expert merge needs the exact new retained ancestor counts")
    if not any("expertGrowth" in group.selected_root for group in plan.parents):
        return None
    parents = tuple(item.ancestor["rootSha256"] for item in plan.regions)
    combined = empty_mini_connected_expert_growth(parents, retained_counts).to_wire()
    for group in plan.parents:
        if "expertGrowth" not in group.selected_root:
            continue
        start, stop = group.first_region, group.first_region + group.region_count
        source = checked_mini_connected_expert_growth(group.selected_root["expertGrowth"],
            parent_roots=parents[start:stop], retained_counts=retained_counts[start:stop])
        combined["births"].extend({"regionIndex": start + region, "expertIndex": index, "evidenceSha256": digest}
            for region, index, digest in source.births)
    # The original novelty counters remain in the selected parent Roots.
    # A new mixed owner must accumulate its own later scheduling decisions.
    return checked_mini_connected_expert_growth(combined, parent_roots=parents, retained_counts=retained_counts).to_wire()


def combine_mini_connected_nested_depth_growth(plan, retained_depths):
    """Keep every existing append-only regional block at its remapped index."""
    from .mini_connected_depth_growth_state import FORMAT, checked_mini_connected_depth_growth, mini_connected_depth_frontier

    if type(plan) is not MiniConnectedFlattenedPlan or type(retained_depths) is not tuple or len(retained_depths) != len(plan.regions):
        raise ValueError("Connected Mini depth merge needs the exact new retained ancestor depths")
    parents = tuple(item.ancestor["rootSha256"] for item in plan.regions)
    records = []
    for group in plan.parents:
        previous = group.selected_root.get("depthGrowth")
        if previous is None:
            continue
        start, stop = group.first_region, group.first_region + group.region_count
        before = retained_depths[start:stop]
        selected = mini_connected_depth_frontier(previous, parents[start:stop], before, grouped=group.grouped)
        for index, (retained, current) in enumerate(zip(before, selected, strict=True), start):
            if retained != current:
                records.append({"regionIndex": index, "parentRootSha256": parents[index], "retainedLayers": retained,
                    "currentLayers": current})
    return checked_mini_connected_depth_growth({"format": FORMAT, "version": 2, "regions": records}) if records else None


def prepare_mini_connected_nested_growth(stage, plan, *, policy, cancelled=None):
    """Bind inherited expert and depth frontiers to actual retained format-8 Roots."""
    if not any("expertGrowth" in group.selected_root or "depthGrowth" in group.selected_root for group in plan.parents):
        return None, None
    retained, depths = [], []
    for item in plan.regions:
        _check(cancelled)
        with _record(Path(stage) / item.ancestor["path"], "brain.json", policy) as (root, digest):
            if digest != item.ancestor["rootSha256"] or root.get("brain_id") != item.ancestor["sourceId"]:
                raise ValueError("Connected Mini nested growth frontier changed an original retained ancestor")
            retained.append(_retained_expert_count(root))
            layers = root["config"].get("n_layers")
            if type(layers) is not int or layers < 1:
                raise ValueError("Connected Mini nested growth needs its exact retained layer count")
            depths.append(layers)
    return (combine_mini_connected_nested_expert_growth(plan, tuple(retained)),
        combine_mini_connected_nested_depth_growth(plan, tuple(depths)))


def combine_mini_connected_nested_router_growth(plan):
    """Router plan digests are leaf-local, so only the enclosing order moves."""
    from .mini_router_growth import FIELD, checked_mini_connected_router_growth, router_growth_root_record

    if type(plan) is not MiniConnectedFlattenedPlan:
        raise ValueError("Connected Mini router Merge needs the exact grouped source graph")
    roots = tuple(item.ancestor["rootSha256"] for item in plan.regions)
    populations = []
    for source in plan.parents:
        selected = source.selected_root.get(FIELD)
        if selected is None:
            populations.extend(((),) * source.region_count)
        else:
            start, stop = source.first_region, source.first_region + source.region_count
            populations.extend(checked_mini_connected_router_growth(selected, parent_roots=roots[start:stop]))
    return router_growth_root_record(roots, tuple(populations)) if any(populations) else None


def stage_mini_connected_nested_application_inputs(private, plan, parents, *, policy, cancelled=None):
    """Retain complete original application images, separate from active state."""
    from .mini_connected_application_state import verify_application_state

    private = Path(private)
    if private.name != "merge":
        raise ValueError("Connected Mini original application inputs need private Merge custody")
    engine, target = _require_region_stage(private.parent / "engine", plan, parents, policy)
    parent_identity = _directory(private)
    if parent_identity[0] != target[0]:
        raise ValueError("Connected Mini original application inputs need their selected primary volume")
    stage = private / "nested-application-inputs"
    stage.mkdir(mode=0o700)
    identity = _directory(stage)
    try:
        declarations = []
        for source in plan.parents:
            if source.solo is not None:
                continue  # The whole original solo app already lives in its exact retained leaf.
            original = Path(parents[source.brain_id])
            with _record(original, "brain.json", policy) as (root, digest):
                if root != source.selected_root or digest != source.root_sha256:
                    raise ValueError("Connected Mini original application input changed its selected Root")
                require_snapshot_source_fence(source.brain_id, root, original, policy=policy)
                verify_application_state(original, source.application_state, policy, cancelled)
                copied = {}
                root_relative = f"{source.brain_id}/brain.json"
                root_bytes = _owned_file(original, "brain.json").stat(follow_symlinks=False).st_size
                _copy_member(original, stage, {"path": "brain.json", "bytes": root_bytes, "sha256": digest},
                    policy, cancelled, as_name=root_relative)
                for role, receipt in source.application_state.items():
                    _check(cancelled)
                    if _directory(private) != parent_identity or _directory(stage) != identity or _directory(engine) != target:
                        raise ValueError("Connected Mini original application inputs lost their private target scope")
                    relative = f"{source.brain_id}/{role}.sqlite3"
                    _copy_member(original, stage, receipt, policy, cancelled, as_name=relative)
                    copied[role] = {**receipt, "path": relative}
                require_snapshot_source_fence(source.brain_id, root, original, policy=policy)
                declarations.append({"brainId": source.brain_id, "architectureSha256": source.architecture_sha256,
                    "sourceRootSha256": digest, "historicalRoot": {"path": root_relative, "bytes": root_bytes, "sha256": digest},
                    "sourceApplicationState": source.application_state, "historicalImages": copied})
        _check(cancelled)
        atomic_write_json(stage / "manifest.json", {"format": "omni-mini-nested-application-inputs", "version": 1,
            "targetGraphSha256": plan.architecture["sha256"], "authority": "dormant-original-images", "sources": declarations})
        return stage
    except BaseException:
        if stage.exists() and not stage.is_symlink() and _directory(stage) == identity:
            rmtree(stage)
        raise


def require_nested_mini_empty_application(engine, root, *, policy, cancelled=None, allow_owned_latent_replay=False,
        allow_owned_working=False, allow_owned_dialogue=False, allow_owned_pending=False, allow_owned_app_observations=False):
    """Check application boundaries and price the selected training count."""
    from .mini_connected_application_rebind import _held_image, _role, _stream
    from .mini_connected_application_state import validate_application_state
    from .mini_connected_app_observation import APP_HISTORY_TABLE, APP_STATE_TABLE
    from .mini_connected_controller_state import capture_mini_connected_controller_state
    from .mini_connected_replay_rekey import _queue, _request_jobs
    from .mini_connected_resident_working import _schema as _resident_working_schema

    engine = Path(engine)
    _directory(engine)
    owner = engine.parent.name
    _validate_root(root, owner)
    if "connectedExecution" in root or "applicationState" not in root:
        raise ValueError("Connected Mini nested Merge requires a quiet, fully selected parent; no retained execution can transfer")
    training_steps = 0
    for role, receipt in validate_application_state(root["applicationState"]).items():
        _check(cancelled)
        with _held_image(engine, receipt) as image:
            _stream(image, policy, cancelled)
            _role(image, role, owner, policy, cancelled)
            with policy.reserve_ram(2 * 1024 * 1024, "Connected Mini nested Merge empty application proof"), \
                    closing(sqlite3.connect(image.path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                db.executescript("PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA cache_size=-256; PRAGMA mmap_size=0;")
                if role == "replay" and allow_owned_latent_replay is not True and db.execute("SELECT 1 FROM replay LIMIT 1").fetchone() is not None:
                    raise ValueError("Connected Mini nested Merge cannot yet adopt active replay tensors")
                if role == "working" and allow_owned_working is not True and (_resident_working_schema(db)
                        or db.execute("SELECT 1 FROM working_pages LIMIT 1").fetchone() is not None):
                    raise ValueError("Connected Mini nested Merge cannot yet adopt active working-memory pages or resident activity")
                if role != "conversation":
                    continue
                if allow_owned_app_observations is not True and db.execute(
                        "SELECT 1 FROM sqlite_schema WHERE lower(name) IN (?,?)", (APP_STATE_TABLE, APP_HISTORY_TABLE)).fetchone():
                    raise ValueError("Connected Mini nested Merge requires an exact passive App observation adoption plan")
                selected = None if allow_owned_dialogue is True else capture_mini_connected_controller_state(db, owner, policy, receipt["bytes"])
                if selected is not None:
                    _, _, _, tokens, activity, context = selected.row
                    spans = json.loads(activity, object_pairs_hook=_unique_json)
                    context = json.loads(context, object_pairs_hook=_unique_json)
                    if (tokens or type(spans) is not dict or spans.get("spans", []) != [] or type(context) is not dict
                            or any(type(saved) is not int or saved != 0 for saved in
                                   (context.get("tokenCount"), context.get("recentTokenCount", 0), context.get("sensorySlots")))):
                        raise ValueError("Connected Mini nested Merge cannot yet adopt an active controller context")
                with _queue(SimpleNamespace(connection=db), receipt["bytes"], policy) as queue:
                    if queue is not None:
                        if queue.get("pending") != [] and allow_owned_pending is not True:
                            raise ValueError("Connected Mini nested Merge cannot yet adopt active replay jobs")
                        if queue.get("version") == 2:
                            with _record(engine / _STAGE, _MANIFEST, policy) as (saved, _):
                                descriptor = validate_mini_connected_architecture(saved)
                                if descriptor["graphId"] != owner or descriptor["sha256"] != root["architectureSha256"]:
                                    raise ValueError("Connected Mini nested replay changed its exact original source graph")
                                _request_jobs(owner, queue, descriptor)
                        else:
                            _request_jobs(owner, queue)
                        training_steps = queue.get("trainingSteps", 0)
    return training_steps


def require_nested_mini_parent_application(source, engine, *, policy, cancelled=None):
    if source.solo is not None:
        from .mini_connected_merge_solo import verify_frozen_solo_mini_application
        _, images = verify_frozen_solo_mini_application(engine, source.selected_root, policy=policy, cancelled=cancelled)
        if images != source.application_state:
            raise ValueError("Mixed Mini Merge changed its selected exact solo SQLite images")
        return source.selected_root["counters"]["training_steps"]
    return require_nested_mini_empty_application(engine, source.selected_root, policy=policy, cancelled=cancelled,
        allow_owned_latent_replay=True, allow_owned_working=True, allow_owned_dialogue=True, allow_owned_pending=True,
        allow_owned_app_observations=True)
