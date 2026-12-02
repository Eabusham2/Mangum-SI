"""Root-last checkpoint selection for the connected Mini engine.

This is the on-disk native selection, not a public Merge admission. Its caller
owns the selected storage directory and the Worker/RCC lifecycle authority.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import uuid

import torch

from .bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded
from .mini_connected_application_state import (
    open_mini_connected_application_stores, save_application_state, validate_application_state, verify_application_state,
)
from .mini_connected_decoder import (
    MiniConnectedDecoder, _RegionalOverlay, load_mini_connected_decoder, require_mini_connected_hosts,
    require_mini_connected_selected_router_growth,
)
from .mini_connected_depth_growth_state import FIELD as _DEPTH, checked_mini_connected_depth_growth
from .mini_connected_execution_selection import (FIELD as _EXECUTION, mini_connected_execution_source,
    require_mini_connected_execution_selection, select_mini_connected_execution_manifest)
from .mini_connected_layout import is_mini_connected_digest, validate_mini_connected_architecture
from .mini_connected_link_checkpoint import _FORMAT as _BANK_FORMAT, load_mini_connected_links, save_mini_connected_links
from .mini_connected_links import MiniConnectedLinks, _BANKS, _require_link_bank_graph
from .mini_connected_sources import _MANIFEST, _check, _record, verify_mini_connected_sources
from .mini_creation_origin import _owned_file
from .mini_native_host_checkpoint import save_mini_host
from .mini_router_growth import FIELD as _ROUTER, checked_mini_connected_router_growth
from .native_core_paging import NativeCorePager
from .offload import ResourcePolicy
from .persistence import atomic_write_json
from .ultra_whole_brain_catalog import _owned_fd
from .working_attention_paging import WorkingAttentionPager


_FORMAT = "omni-mini-connected-engine"
_ATTENTION = "fresh_attention_boundary"
_SOURCE_FENCE = "unlearningSourceFence"
_STAGE = "mini-connected-sources"
_BANKS_DIR = "mini-connected-banks"
_BANK_PATH = re.compile(r"mini-connected-banks/[a-f0-9]{32}\.safetensors")
_LIVE_DIR = "mini-connected-live"
_REGIONAL_FILE = re.compile(r"mini-connected-live/([a-f0-9]{32})/(\d+)-(core|activity)\.safetensors")
_WINDOW = 65536


def _storage(storage):
    path = Path(storage)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("Connected Mini needs its actual owned storage directory")
    engine = path.resolve() / "engine"
    if engine.is_symlink() or not engine.is_dir():
        raise ValueError("Connected Mini needs its actual owned engine directory")
    return engine


def _validate_root(value, brain_id):
    from .mini_connected_expert_growth_state import FIELD as _GROWTH, checked_mini_connected_expert_growth
    from .mini_connected_nap_evaluation import FIELD as _NAP_EVALUATION, checked_mini_connected_nap_evaluation

    fields = {"format", "formatVersion", "brain_id", "architectureSha256", "selectedLinkBank"}
    if (type(value) is not dict or not fields <= set(value) <= fields | {"selectedRegions", "applicationState", _EXECUTION, _GROWTH, _DEPTH, _ROUTER, _ATTENTION, _NAP_EVALUATION, _SOURCE_FENCE}
            or value["format"] != _FORMAT or type(value["formatVersion"]) is not int or value["formatVersion"] != 1
            or value["brain_id"] != brain_id or not is_mini_connected_digest(value["architectureSha256"])):
        raise ValueError("Connected Mini Root lost its exact selected identity or architecture")
    link = value["selectedLinkBank"]
    if (type(link) is not dict or set(link) != {"format", "descriptorSha256", "path", "sha256", "bytes"}
            or link["format"] != _BANK_FORMAT or link["descriptorSha256"] != value["architectureSha256"]
            or not is_mini_connected_digest(link["sha256"]) or type(link["path"]) is not str
            or not _BANK_PATH.fullmatch(link["path"]) or type(link["bytes"]) is not int or link["bytes"] < 1):
        raise ValueError("Connected Mini Root lacks its exact selected link bank")
    if type(value.get("selectedRegions", [])) is not list:
        raise ValueError("Connected Mini Root has an invalid live region selection")
    if "applicationState" in value:
        validate_application_state(value["applicationState"])
    if _NAP_EVALUATION in value:
        if "applicationState" not in value:
            raise ValueError("Connected Mini Nap registration needs its actual selected application owner")
        checked_mini_connected_nap_evaluation(value[_NAP_EVALUATION], brain_id, value["architectureSha256"])
    if _GROWTH in value:
        checked_mini_connected_expert_growth(value[_GROWTH])
        if not value.get("selectedRegions") or "applicationState" not in value:
            raise ValueError("Connected Mini expert growth needs the joint selected regional and replay state")
    if _DEPTH in value:
        checked_mini_connected_depth_growth(value[_DEPTH])
        if not value.get("selectedRegions") or "applicationState" not in value:
            raise ValueError("Connected Mini depth growth needs the exact selected regional and application state")
    if _ROUTER in value:
        checked_mini_connected_router_growth(value[_ROUTER])
        if not value.get("selectedRegions") or "applicationState" not in value:
            raise ValueError("Connected Mini router growth needs its exact selected regional and application state")
    if _ATTENTION in value:
        from .brain import AdaptiveBrain
        if (AdaptiveBrain._validated_fresh_attention_boundary(value[_ATTENTION]) is None
                or not value.get("selectedRegions") or "applicationState" not in value):
            raise ValueError("Connected Mini Fresh Attention requires its selected regional and application state")
    if _SOURCE_FENCE in value:
        from .unlearning_fence import validate_source_fence_marker
        validate_source_fence_marker(value[_SOURCE_FENCE])
        if _ATTENTION not in value or "applicationState" not in value:
            raise ValueError("Connected Mini source exclusions require their selected attention and application state")
    if _EXECUTION in value:
        require_mini_connected_execution_selection(value)
    return link


def _current(engine, policy):
    root = engine / "brain.json"
    if not root.exists() and not root.is_symlink():
        return None, None
    with _record(engine, "brain.json", policy) as (value, digest):
        _validate_root(value, engine.parent.name)
        return value, digest


def _regional_file(engine, relative, payer, cancelled, *, with_identity=False):
    path = _owned_file(engine, relative)
    size = path.stat(follow_symlinks=False).st_size
    checksum = sha256()
    with payer.reserve_ram(2 * _WINDOW, "Mini connected regional file verification"), _owned_fd(engine, relative, size) as raw:
        identity = BoundedTensorFile._source_identity(os.fstat(raw))
        with os.fdopen(os.dup(raw), "rb") as source:
            for chunk in iter(lambda: source.read(_WINDOW), b""):
                _check(cancelled)
                checksum.update(chunk)
    receipt = {"path": relative, "bytes": size, "sha256": checksum.hexdigest()}
    return (receipt, identity) if with_identity else receipt


def _checked_regional_overlay_receipts(descriptor, selections):
    if not selections:
        return ()
    roles = descriptor["regions"]
    if len(selections) != len(roles):
        raise ValueError("Connected Mini Root omitted a live regional bank")
    cohort = None
    for index, (source, selected) in enumerate(zip(roles, selections, strict=True)):
        if (type(selected) is not dict or set(selected) != {"index", "parentRootSha256", "core", "activity"}
                or type(selected["index"]) is not int or selected["index"] != index
                or selected["parentRootSha256"] != source["rootSha256"]):
            raise ValueError("Connected Mini live bank lost its exact regional ancestor")
        for kind in ("core", "activity"):
            value = selected[kind]
            if (type(value) is not dict or set(value) != {"path", "bytes", "sha256"}
                    or type(value["path"]) is not str or not is_mini_connected_digest(value["sha256"])
                    or type(value["bytes"]) is not int or value["bytes"] < 1):
                raise ValueError("Connected Mini live regional file receipt is invalid")
            matched = _REGIONAL_FILE.fullmatch(value["path"])
            if not matched or matched.groups()[1:] != (str(index), kind) or cohort is not None and matched[1] != cohort:
                raise ValueError("Connected Mini Root mixed different regional save cohorts")
            cohort = matched[1]
            if kind == "activity" and value["bytes"] > _WINDOW + source["dModel"] * 4:
                raise ValueError("Connected Mini live regional control exceeds its fixed geometry")
    return tuple(selections)


def _verify_regional_overlays(engine, descriptor, selections, payer, cancelled):
    result = []
    for selected in _checked_regional_overlay_receipts(descriptor, selections):
        identities = {}
        for kind in ("core", "activity"):
            value = selected[kind]
            actual, identities[kind] = _regional_file(engine, value["path"], payer, cancelled, with_identity=True)
            if actual != value:
                raise ValueError("Connected Mini selected regional file checksum differs")
        result.append(_RegionalOverlay(selected["parentRootSha256"], engine / selected["core"]["path"], engine / selected["activity"]["path"],
            identities["core"], identities["activity"]))
    return tuple(result)


def _save_regional_overlays(engine, descriptor, links, decoder, payer, cancelled, *, growth_stage=None):
    hosts = require_mini_connected_hosts(decoder, links, descriptor, _growth_token=growth_stage)
    root = engine / _LIVE_DIR
    if root.is_symlink():
        raise ValueError("Connected Mini cannot write to a linked live regional directory")
    root.mkdir(exist_ok=True)
    cohort = uuid.uuid4().hex
    (root / cohort).mkdir(mode=0o700)
    selected = []
    # One caller-owned quiescent Root transition; keep all real owner roles
    # stable across the two-component publication. An active memory writer
    # is refused by save_mini_host's nonblocking memory operation fence.
    with ExitStack() as owners:
        for host in hosts:
            if host.memory.pager.shared_resource_policy is not payer:
                raise ValueError("Connected Mini regional save lost its admitted owner policy")
            owners.enter_context(host.memory.pager._lock)
        for i, (region, host, source) in enumerate(zip(decoder.regions, hosts, descriptor["regions"], strict=True)):
            _check(cancelled)
            paths = {kind: f"{_LIVE_DIR}/{cohort}/{i}-{kind}.safetensors" for kind in ("core", "activity")}
            save_mini_host(host, engine / paths["core"])
            liquid = region.liquid_state
            if (liquid.dtype != torch.float32 or liquid.device.type != "cpu" or tuple(liquid.shape) != (1, source["dModel"])
                    or not bool(torch.isfinite(liquid).all())):
                raise ValueError("Connected Mini cannot persist invalid regional liquid activity")
            payer.require_disk(liquid.numel() * liquid.element_size() + 4096, "Connected Mini regional activity")
            atomic_save_tensors_bounded(engine / paths["activity"], {"state.liquid": liquid.detach()}, cancelled=cancelled)
            selected.append({"index": i, "parentRootSha256": source["rootSha256"], **{
                kind: _regional_file(engine, path, payer, cancelled) for kind, path in paths.items()}})
    return selected


class MiniConnectedPublicationUncertain(RuntimeError):
    """An owner must not guess which native Root survived the write."""


@dataclass(frozen=True)
class MiniConnectedCommit:
    root: dict
    root_sha256: str


def _observed_commit(engine, payer, proposed_sha, previous_sha):
    try:
        observed, stamp = _current(engine, payer)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise MiniConnectedPublicationUncertain("Cannot establish the selected Connected Mini Root after write") from error
    if proposed_sha == stamp:
        return MiniConnectedCommit(observed, stamp)
    if previous_sha == stamp:
        return None
    raise MiniConnectedPublicationUncertain("The selected Connected Mini Root is neither the old nor the proposed generation")


def _commit_checkpoint(storage, architecture, links, decoder, expected_root_sha256, cancelled, application_stores,
                       stage_execution=None, growth_operation_id=None, replace_execution=None, fresh_attention_boundary=None,
                       source_cleanup=None, verify_genesis_application=None):
    from .mini_connected_expert_growth_state import FIELD as _GROWTH, mini_connected_expert_growth_witness_bytes
    from .mini_connected_growth import (confirm_mini_connected_growth_selection,
                                        has_pending_mini_connected_expert_selection,
                                        prepare_mini_connected_growth_selection)
    from .mini_connected_nap_evaluation import FIELD as _NAP_EVALUATION

    engine = _storage(storage)
    descriptor = validate_mini_connected_architecture(architecture)
    binding = _BANKS.get(links) if type(links) is MiniConnectedLinks else None
    stage = engine / _STAGE
    if (binding is None or descriptor["graphId"] != engine.parent.name or binding.stage != stage
            or stage.is_symlink() or binding.descriptor_sha256 != descriptor["sha256"]):
        raise ValueError("Connected Mini cannot save an unowned link bank or retained stage")
    payer = binding.pager.shared_resource_policy
    with binding.pager._lock, ExitStack() as custody:
        _require_link_bank_graph(links, binding)
        previous, stamp = _current(engine, payer)
        if verify_genesis_application is not None and (not callable(verify_genesis_application) or previous is not None
                or decoder is not None or application_stores is None or not application_stores.genesis):
            raise ValueError("Connected Mini initial application verifier requires an unpublished genesis")
        if previous is None and descriptor.get("inheritedModalitySelectors"):
            raise ValueError("Connected Mini grouped birth needs its dedicated inherited-state publication; ordinary genesis cannot replace it")
        if expected_root_sha256 is not None and stamp != expected_root_sha256:
            raise ValueError("The mounted Connected Mini Root changed before checkpoint staging")
        if previous is not None and previous["architectureSha256"] != descriptor["sha256"]:
            raise ValueError("Connected Mini save cannot replace another selected graph")
        prior_execution = None if previous is None else previous.get(_EXECUTION)
        prior_selector = None if prior_execution is None else (prior_execution["checkpointId"], prior_execution["manifestSha256"])
        if replace_execution != prior_selector or (replace_execution is not None and
                (decoder is None or application_stores is None or expected_root_sha256 is None)):
            raise ValueError("Connected Mini save cannot discard or substitute a Root-selected execution")
        if stage_execution is not None and (decoder is None or application_stores is None or expected_root_sha256 is None):
            raise ValueError("Connected Mini execution may stage only with its exact live checkpoint and application writer")
        attention = None if previous is None else previous.get(_ATTENTION)
        source_fence = None if previous is None else previous.get(_SOURCE_FENCE)
        if fresh_attention_boundary is not None:
            from .brain import AdaptiveBrain
            checked = AdaptiveBrain._validated_fresh_attention_boundary(fresh_attention_boundary)
            if (checked is None or checked["epoch"] != (0 if attention is None else attention["epoch"]) + 1
                    or checked["operationId"] != growth_operation_id or expected_root_sha256 is None
                    or decoder is None or application_stores is None or stage_execution is not None or prior_execution is not None):
                raise ValueError("Connected Mini cannot publish an unrelated Fresh Attention boundary")
            attention = checked
        if source_cleanup is not None:
            from .unlearning_fence import validate_source_fence_marker
            marker, require_cleanup_current = source_cleanup
            marker = validate_source_fence_marker(marker)
            if (fresh_attention_boundary is None or not callable(require_cleanup_current)
                    or (source_fence is not None and marker["revision"] <= source_fence["revision"])):
                raise ValueError("Connected Mini source exclusions need a new private selection and native attention boundary")
            require_cleanup_current()
            source_fence = marker
        if (previous is not None and _GROWTH in previous) or has_pending_mini_connected_expert_selection():
            custody.enter_context(payer.reserve_ram(mini_connected_expert_growth_witness_bytes(previous, len(descriptor["regions"])),
                "Connected Mini selected expert Root witness"))
        growth, depth, growth_permit = prepare_mini_connected_growth_selection(decoder, links, descriptor,
            previous, stamp, expected_root_sha256, application_stores, operation_id=growth_operation_id,
            execution_staging=stage_execution is not None)
        router = None if previous is None else previous.get(_ROUTER)
        if decoder is not None:
            require_mini_connected_selected_router_growth(decoder, links, descriptor, router,
                _growth_token=growth_permit.stage if growth_permit is not None else None)
        verify_mini_connected_sources(stage, descriptor["sha256"], policy=payer, cancelled=cancelled)
        banks = engine / _BANKS_DIR
        if banks.is_symlink():
            raise ValueError("Connected Mini cannot use a linked bank directory")
        banks.mkdir(exist_ok=True)
        relative = f"{_BANKS_DIR}/{uuid.uuid4().hex}.safetensors"
        _check(cancelled)
        receipt = save_mini_connected_links(links, engine / relative)
        regions = previous.get("selectedRegions", []) if previous is not None else []
        if decoder is not None:
            regions = _save_regional_overlays(engine, descriptor, links, decoder, payer, cancelled,
                growth_stage=growth_permit.stage if growth_permit is not None else None)
        else:
            _verify_regional_overlays(engine, descriptor, regions, payer, cancelled)
        selected = {"format": _FORMAT, "formatVersion": 1, "brain_id": engine.parent.name,
                    "architectureSha256": descriptor["sha256"], "selectedLinkBank": {**receipt, "path": relative},
                    "selectedRegions": regions}
        if growth is not None:
            selected[_GROWTH] = growth
        if depth is not None:
            selected[_DEPTH] = depth
        if router is not None:
            selected[_ROUTER] = router
        if attention is not None:
            selected[_ATTENTION] = attention
        if source_fence is not None:
            selected[_SOURCE_FENCE] = source_fence
        if previous is not None and _NAP_EVALUATION in previous:
            # Registration is independent owned data. The ordinary save
            # preserves its exact selection without rereading the corpus.
            selected[_NAP_EVALUATION] = previous[_NAP_EVALUATION]
        if application_stores is not None:
            selected["applicationState"] = save_application_state(engine, application_stores, payer, cancelled)
            if verify_genesis_application is not None:
                verify_genesis_application(selected["applicationState"])
        elif previous is not None and "applicationState" in previous:
            verify_application_state(engine, previous["applicationState"], payer, cancelled)
            selected["applicationState"] = previous["applicationState"]
        _validate_root(selected, engine.parent.name)
        if stage_execution is not None:
            _check(cancelled)
            source_sha = mini_connected_execution_source(selected)
            staged = stage_execution(selected)
            if mini_connected_execution_source(selected) != source_sha:
                raise ValueError("Connected Mini execution staging changed the actual learned Root")
            selected = select_mini_connected_execution_manifest(engine, selected, staged, payer)
            _validate_root(selected, engine.parent.name)
        wire = json.dumps(selected, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        proposed_sha = sha256(wire).hexdigest()
        payer.require_disk(len(wire), "Connected Mini Root publication")
        _check(cancelled)
        if _current(engine, payer)[1] != stamp:
            raise ValueError("Connected Mini Root changed before publication")
        if source_cleanup is not None:
            require_cleanup_current()
        _check(cancelled)
        try:
            atomic_write_json(engine / "brain.json", selected)
        except BaseException:
            observed = _observed_commit(engine, payer, proposed_sha, stamp)
            if observed is not None:
                confirm_mini_connected_growth_selection(growth_permit, observed.root, observed.root_sha256)
                return observed
            raise
        observed = _observed_commit(engine, payer, proposed_sha, stamp)
        if observed is None:
            raise RuntimeError("Connected Mini checkpoint did not select its staged generation")
        confirm_mini_connected_growth_selection(growth_permit, observed.root, observed.root_sha256)
        return observed


def save_mini_connected_checkpoint(storage, architecture, links, *, decoder=None, cancelled=None, application_stores=None,
                                   _verify_genesis_application=None):
    """Select a new issued link bank without replacing an earlier selected file."""
    return _commit_checkpoint(storage, architecture, links, decoder, None, cancelled, application_stores,
                              verify_genesis_application=_verify_genesis_application).root


def commit_mini_connected_checkpoint(storage, architecture, links, decoder, *, expected_root_sha256, cancelled=None,
                                    application_stores=None, _stage_execution=None, _growth_operation_id=None,
                                    _replace_execution=None, _fresh_attention_boundary=None, _source_cleanup=None):
    """Commit the caller's mounted generation, or refuse a stale owner before staging."""
    if not is_mini_connected_digest(expected_root_sha256) or type(decoder) is not MiniConnectedDecoder:
        raise ValueError("Connected Mini checkpoint requires its exact mounted decoder and Root seal")
    return _commit_checkpoint(storage, architecture, links, decoder, expected_root_sha256, cancelled, application_stores,
                              _stage_execution, _growth_operation_id, _replace_execution, _fresh_attention_boundary, _source_cleanup)


@dataclass(frozen=True)
class MiniConnectedCheckpoint:
    selected_root: dict
    decoder: MiniConnectedDecoder
    links: MiniConnectedLinks
    suspended_clock: tuple[int, int, dict] | None = None


@contextmanager
def open_mini_connected_checkpoint(storage, weights, working, scratch_directory, *, cancelled=None, _resume_checkpoint=None,
                                   _region_scratch_bytes=(), _region_cpu_hot_bytes=(), _region_resident_bytes=()):
    """Open only the retained sources and bank selected by this actual Root."""
    if (type(weights) is not NativeCorePager or type(working) is not WorkingAttentionPager
            or type(weights.shared_resource_policy) is not ResourcePolicy
            or working.resource_policy is not weights.shared_resource_policy):
        raise ValueError("Connected Mini load needs one actual native resource policy")
    payer = weights.shared_resource_policy
    engine = _storage(storage)
    with ExitStack() as lifetime:
        with _record(engine, "brain.json", payer) as (root, root_sha):
            receipt = _validate_root(root, engine.parent.name)
            suspended_clock = None
            if _EXECUTION in root:
                selector = root[_EXECUTION]
                if _resume_checkpoint != (selector["checkpointId"], selector["manifestSha256"]):
                    raise ValueError("Connected Mini has a retained execution; a normal Load cannot bypass its cursor")
                from .execution_compatibility import require_execution_compatibility
                from .mini_connected_execution_selection import (mini_connected_execution_runtime_sha256,
                    mini_connected_suspension_clock, read_mini_connected_execution_manifest)
                suspended_execution = read_mini_connected_execution_manifest(engine, root, payer)
                if suspended_execution["binding"]["connectedMiniRuntimeSha256"] != mini_connected_execution_runtime_sha256():
                    raise ValueError("Connected Mini retained execution was saved with different runtime sources")
                require_execution_compatibility(suspended_execution["runtimeCompatibility"], "cpu")
                suspended_clock = (suspended_execution["minimumContextTokens"], suspended_execution["binding"]["attentionEpoch"],
                    mini_connected_suspension_clock(suspended_execution).snapshot())
                del suspended_execution  # Keep only bound scalar coordinates in the warm mount.
            elif _resume_checkpoint is not None:
                raise ValueError("Connected Mini Load lost its reviewed suspended cursor")
            stage = engine / _STAGE
            with _record(stage, _MANIFEST, payer) as (manifest, _):
                descriptor = validate_mini_connected_architecture(manifest)
            if descriptor["sha256"] != root["architectureSha256"] or descriptor["graphId"] != engine.parent.name:
                raise ValueError("Connected Mini Root selected another retained native source set")
            bank_file = _owned_file(engine, receipt["path"])
            if bank_file.stat(follow_symlinks=False).st_size != receipt["bytes"]:
                raise ValueError("Connected Mini selected link bank extent changed")
            overlays = _verify_regional_overlays(engine, descriptor, root.get("selectedRegions", []), payer, cancelled)
            if "applicationState" in root:
                verify_application_state(engine, root["applicationState"], payer, cancelled)
            links = load_mini_connected_links(stage, descriptor, weights, bank_file,
                expected_sha256=receipt["sha256"], cancelled=cancelled)
            decoder = load_mini_connected_decoder(stage, descriptor, links, working, scratch_directory,
                cancelled=cancelled, _overlays=overlays, _expert_growth=root.get("expertGrowth"), _depth_growth=root.get(_DEPTH),
                _router_growth=root.get(_ROUTER), _region_scratch_bytes=_region_scratch_bytes,
                _region_cpu_hot_bytes=_region_cpu_hot_bytes, _region_resident_bytes=_region_resident_bytes)
            lifetime.callback(decoder.close)
            if _current(engine, payer)[1] != root_sha:
                raise ValueError("Connected Mini Root changed while opening its native generation")
        # Release the held Root descriptor before transferring runtime
        # custody. Checkpointing an open graph can replace that Root normally.
        yield MiniConnectedCheckpoint(root, decoder, links, suspended_clock)
