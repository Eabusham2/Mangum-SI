"""Stage a connected Mini's selected and immutable birth checkpoints under one fresh ID."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

from .mini_connected_application import _STAGE, _regional_file, _storage, _validate_root, _verify_regional_overlays
from .mini_connected_application_rebind import stage_mini_connected_application_rebind
from .mini_connected_application_state import verify_application_state
from .mini_connected_conversation_rekey import stage_mini_connected_rekey_conversation
from .mini_connected_identity_rebind import rebind_mini_connected_descriptor_and_bank
from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id, validate_mini_connected_architecture
from .mini_connected_sources import _MANIFEST, _check, _record, _tree_seal, verify_mini_connected_sources
from .offload import ResourcePolicy
from .persistence import atomic_write_json
from .ultra_whole_brain_catalog import _owned_fd
from .unlearning_fence import read_source_fence, require_snapshot_source_fence


_WINDOW = 65536


@dataclass(frozen=True, slots=True)
class MiniConnectedPairRebind:
    source_brain_id: str
    target_brain_id: str
    architecture_sha256: str
    current_root_sha256: str
    origin_root_sha256: str


def _copy_member(source, target, receipt, payer, cancelled, *, as_name=None):
    relative, extent, expected = receipt["path"], receipt["bytes"], receipt["sha256"]
    output = target / (relative if as_name is None else as_name)
    payer.require_disk(extent, "Connected Mini fresh-ID selected immutable payload")
    _check(cancelled)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    with payer.reserve_ram(2 * _WINDOW, "Connected Mini fresh-ID selected transfer"), _owned_fd(source, relative, extent) as fd, \
            output.open("xb") as stream:
        for data in iter(lambda: os.read(fd, _WINDOW), b""):
            _check(cancelled)
            digest.update(data)
            stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if digest.hexdigest() != expected or output.stat().st_size != extent:
        raise ValueError("Connected Mini fresh-ID selected payload checksum differs")


def _stage_selection(source, target, original, descriptor, root_sha, payer, cancelled):
    engine = target / "engine"
    engine.mkdir(parents=True, mode=0o700)
    old_regions = verify_mini_connected_sources(source / _STAGE, descriptor["sha256"], policy=payer, cancelled=cancelled)
    for region, old in zip(descriptor["regions"], old_regions, strict=True):
        output = engine / _STAGE / region["path"]
        output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if _tree_seal(old, payer, cancelled, destination=output) != {key: region[key] for key in ("fileCount", "closureSha256")}:
            raise ValueError("Connected Mini fresh-ID copy changed its original regional tree")
    links = rebind_mini_connected_descriptor_and_bank(source.parent, target,
        expected_root_sha256=root_sha, policy=payer, cancelled=cancelled)
    selected = original.get("selectedRegions", [])
    _verify_regional_overlays(source, descriptor, selected, payer, cancelled)
    for region in selected:
        for role in ("core", "activity"):
            _copy_member(source, engine, region[role], payer, cancelled)
    rebound = {**{key: value for key, value in original.items() if key != "connectedExecution"},
        "brain_id": target.name, "architectureSha256": links.architecture["sha256"],
        "selectedLinkBank": links.selected_link_bank}
    if "applicationState" in original:
        conversation = stage_mini_connected_rekey_conversation(source.parent, target,
            expected_root_sha256=root_sha, policy=payer, cancelled=cancelled)
        if (conversation is None or conversation.source_root_sha256 != root_sha or conversation.target_brain_id != target.name):
            raise ValueError("Connected Mini fresh-ID graph lost its exact re-keyed conversation")
        application = stage_mini_connected_application_rebind(source.parent, target, conversation.path,
            expected_root_sha256=root_sha, expected_conversation_sha256=conversation.sha256, policy=payer, cancelled=cancelled)
        if application.source_root_sha256 != root_sha or application.target_brain_id != target.name:
            raise ValueError("Connected Mini fresh-ID graph selected another application cohort")
        rebound["applicationState"] = application.application_state
        rmtree(conversation.path.parent)
    if "connectedExecution" in original:
        from .mini_connected_paused_identity import stage_rebound_mini_pause
        rebound = stage_rebound_mini_pause(source, engine, original, rebound, payer, cancelled)
    _validate_root(rebound, target.name)
    _verify_regional_overlays(engine, links.architecture, selected, payer, cancelled)
    if "applicationState" in rebound:
        verify_application_state(engine, rebound["applicationState"], payer, cancelled)
    _check(cancelled)
    atomic_write_json(engine / "brain.json", rebound)
    return rebound


def stage_mini_connected_pair_rebind(current_storage: Path, origin_storage: Path, destination: Path, *,
    expected_current_root_sha256: str, expected_origin_root_sha256: str, policy: ResourcePolicy,
    cancelled: Callable[[], bool] | None = None) -> MiniConnectedPairRebind:
    """Prepare exact candidate bytes only. The caller still owns installation and all runtime admission."""
    if (type(policy) is not ResourcePolicy or not is_mini_connected_digest(expected_current_root_sha256)
            or not is_mini_connected_digest(expected_origin_root_sha256)):
        raise ValueError("Connected Mini fresh-ID stage needs its exact original Root receipts and resource scope")
    current, origin = _storage(current_storage), _storage(origin_storage)
    requested = Path(destination).absolute()
    parent = requested.parent.resolve(strict=True)
    target, old = parent / requested.name, current.parent.name
    if (not is_mini_connected_id(target.name) or old != origin.parent.name or old == target.name or current == origin
            or target.is_relative_to(current.parent) or target.is_relative_to(origin.parent)
            or not parent.is_dir() or parent.stat().st_dev != current.stat().st_dev or parent.stat().st_dev != origin.stat().st_dev
            or os.path.lexists(target)):
        raise ValueError("Connected Mini fresh-ID stage needs an absent same-volume owner and distinct exact source scopes")
    _check(cancelled)
    with TemporaryDirectory(prefix=".mini-pair-rebind-", dir=parent) as workspace:
        temporary = Path(workspace)
        with _record(current, "brain.json", policy) as (live, current_sha), _record(origin, "brain.json", policy) as (born, origin_sha), \
                _record(current / _STAGE, _MANIFEST, policy) as (live_manifest, _), \
                _record(origin / _STAGE, _MANIFEST, policy) as (born_manifest, _):
            if (current_sha, origin_sha) != (expected_current_root_sha256, expected_origin_root_sha256):
                raise ValueError("Connected Mini fresh-ID stage selected stale original Roots")
            _validate_root(live, old)
            _validate_root(born, old)
            from .mini_connected_nap_evaluation import FIELD as nap_evaluation
            if nap_evaluation in live or nap_evaluation in born:
                raise ValueError("Connected Mini fresh identity cannot discard or adopt another owner's selected Nap registrations")
            require_snapshot_source_fence(old, live)
            require_snapshot_source_fence(old, born)
            if read_source_fence(target.name, policy=policy) is not None:
                raise ValueError("Connected Mini fresh-ID target has an installed source exclusion")
            descriptor = validate_mini_connected_architecture(live_manifest)
            if (descriptor != validate_mini_connected_architecture(born_manifest) or descriptor["graphId"] != old
                    or live["architectureSha256"] != descriptor["sha256"] or born["architectureSha256"] != descriptor["sha256"]
                    or born.get("selectedRegions") and not descriptor.get("inheritedModalitySelectors")
                    or "applicationState" not in born):
                raise ValueError("Connected Mini fresh-ID stage needs the same actual original graph and first application selection")
            selected_target, origin_target = temporary / "current" / target.name, temporary / "origin" / target.name
            rebound_current = _stage_selection(current, selected_target, live, descriptor, current_sha, policy, cancelled)
            rebound_origin = _stage_selection(origin, origin_target, born, descriptor, origin_sha, policy, cancelled)
            if rebound_current["architectureSha256"] != rebound_origin["architectureSha256"]:
                raise ValueError("Connected Mini current and original rebinding produced different graphs")
            staged_engine, born_engine = selected_target / "engine", origin_target / "engine"
            birth_members = [rebound_origin["selectedLinkBank"], *rebound_origin["applicationState"].values()]
            birth_members.extend(region[role] for region in rebound_origin.get("selectedRegions", []) for role in ("core", "activity"))
            for receipt in birth_members:
                # A grouped generation can still select the same inherited
                # overlay cohort as its immutable birth. Keep one exact copy.
                if os.path.lexists(staged_engine / receipt["path"]):
                    if _regional_file(staged_engine, receipt["path"], policy, cancelled) != {
                            key: receipt[key] for key in ("path", "bytes", "sha256")}:
                        raise ValueError("Connected Mini grouped birth collides with another selected payload generation")
                else:
                    _copy_member(born_engine, staged_engine, receipt, policy, cancelled)
            with _record(born_engine, "brain.json", policy) as (_, rebound_birth_sha):
                _copy_member(born_engine, staged_engine, {"path": "brain.json", "bytes": (born_engine / "brain.json").stat().st_size,
                    "sha256": rebound_birth_sha}, policy, cancelled, as_name="mini-connected-origin.json")
            with _record(staged_engine, "brain.json", policy) as (_, rebound_current_sha):
                pass
            require_snapshot_source_fence(old, live)
            require_snapshot_source_fence(old, born)
        _check(cancelled)
        if requested.parent.resolve(strict=True) != parent or read_source_fence(target.name, policy=policy) is not None:
            raise ValueError("Connected Mini fresh-ID stage lost its private destination authority")
        target.mkdir(mode=0o700)
        identity = target.stat(follow_symlinks=False)
        try:
            os.rename(staged_engine, target / "engine")
        except BaseException:
            now = target.stat(follow_symlinks=False)
            if not target.is_symlink() and (now.st_dev, now.st_ino) == (identity.st_dev, identity.st_ino):
                rmtree(target)
            raise
        return MiniConnectedPairRebind(old, target.name, rebound_current["architectureSha256"], rebound_current_sha, rebound_birth_sha)
