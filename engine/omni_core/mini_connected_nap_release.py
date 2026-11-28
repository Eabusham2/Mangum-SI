"""Prove the original warm v9 owner is safe to retire without a Save."""
from contextlib import ExitStack
import os
from pathlib import Path
import stat
import struct

import torch

from .basic_evolution_checkpoint import _sqlite_digest
from .brain_lease import BrainOwnerLease
from .chat_finalization import _ReadOnlyOriginals
from .generation_invocation import current_generation_invocation
from .mini_connected_application_state import _open_selected_completed_turn_ledger, validate_application_state
from .mini_connected_controller_state import capture_mini_connected_controller_state, _json, _validate_state
from .mini_connected_learning import _mounted_graph
from .mini_connected_link_checkpoint import _FORMAT as _BANK
from .mini_connected_links import _BANKS, _require_link_bank_graph
from .mini_connected_nap import _require_nap_source
from .mini_connected_nap_candidate import _activity_sha, _original_role_metadata
from .mini_connected_nap_installation import (_FACTOR_SELECTION, _check, _checked,
    prepare_mini_connected_nap_selection, prepare_mini_connected_factor_selection)
from .mini_connected_replay_queue import _live_inherited_replay, _read as _read_replay, _validate as _validate_replay
from .mini_connected_inherited_replay import FIELD as _INHERITED_REPLAY, empty_inherited_replay
from .mini_creation_origin import _owned_file
from .mini_decoder_checkpoint import _controls, _digest, _owner_prefixes
from .mini_native_host_checkpoint import _FORMAT as _HOST, _image
from .mini_substrate_checkpoint import encode_mini_memory_topology
from .root_metadata_publication import _PENDING


def _file_stamp(path):
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, "st_file_attributes", 0) & 0x400
            or path.resolve(strict=True) != path):
        raise ValueError("Connected Mini Nap no-save proof found a non-owned SQLite file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _application_matches(brain, mount, root, checked):
    stores, engine, policy = mount.application_stores, brain.engine_path, brain.resource_policy
    paths = {"conversation": stores.conversation_ledger.path, "replay": stores.replay.path, "working": stores.paged_working_memory.path}
    app = validate_application_state(root["applicationState"])
    if (stores.conversation_ledger.connection.in_transaction or stores.events.connection.in_transaction
            or stores.policy is not policy or stores.engine != engine):
        raise ValueError("Connected Mini Nap cannot retire active SQLite/controller writers")
    for role, live in paths.items():
        checked()
        source = _owned_file(engine, app[role]["path"])
        if live != stores.directory / (role + ".sqlite3") or live == source:
            raise ValueError("Connected Mini Nap is not comparing its actual mutable and selected SQLite roles")
        wal, journal = Path(str(live) + "-wal"), Path(str(live) + "-journal")
        live_stamp, source_stamp = _file_stamp(live), _file_stamp(source)
        wal_stamp = _file_stamp(wal) if os.path.lexists(wal) else None
        if live_stamp[0] != source_stamp[0] or os.path.lexists(journal) or wal_stamp is not None and wal_stamp[0] != source_stamp[0]:
            raise ValueError("Connected Mini Nap found another volume or an active rollback journal")
        # iterdump uses SQL literals, so pre-admit the worst-case live row
        # from the proved extents before the stock logical (not WAL-byte)
        # comparison. Existing bounded temp/page and per-row holds still apply.
        extent = max(source_stamp[2], live_stamp[2] + (0 if wal_stamp is None else wal_stamp[2]))
        with policy.reserve_ram(2 * 1024 * 1024 + 8 * extent, "Connected Mini Nap exact no-save SQLite comparison"):
            if _sqlite_digest(source, policy) != _sqlite_digest(live, policy):
                raise ValueError("Connected Mini Nap cannot discard unsaved application state; save and repropose")
        if (_file_stamp(live) != live_stamp or _file_stamp(source) != source_stamp or os.path.lexists(journal)
                or (None if not os.path.lexists(wal) else _file_stamp(wal)) != wal_stamp):
            raise ValueError("Connected Mini Nap application state changed during the no-save proof")

    # Volatile mirrors only count if they still equal the original sealed
    # controller rings/replay queue, not merely the writable SQLite bytes.
    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        if ledger is None:
            raise ValueError("Connected Mini Nap no-save proof lost its selected conversation")
        selected = capture_mini_connected_controller_state(ledger.connection, brain.brain_id, policy, extent)
        if selected is None or selected.row is None:
            raise ValueError("Connected Mini Nap cannot infer unsaved controller activity")
        owner, capacity, count, raw, activity, setting = selected.row
        tokens = brain.recent_token_context
        with policy.reserve_ram(65536 + 384 * len(tokens) + 4 * (len(raw) + len(activity) + len(setting)),
                "Connected Mini Nap unchanged volatile controller projection"):
            actual = brain.recent_token_activity.metadata(tokens)
            _validate_state(brain, tokens, actual, brain.current_context, brain.counters["inference_count"])
            if (owner != brain.brain_id or capacity != brain.config.max_seq_len or count != brain.counters["inference_count"]
                    or raw != struct.pack("<" + "H" * len(tokens), *tokens) or activity != _json(actual)
                    or setting != _json(brain.current_context)):
                raise ValueError("Connected Mini Nap would discard unsaved current attention state")
        queue = _read_replay(ledger.connection, policy)
        queued = _validate_replay(brain, queue, ledger=ledger) if queue is not None else {"pending": [], "completed": [], "trainingSteps": 0}
        if ((queued["pending"], queued["completed"], queued.get("trainingSteps", 0), queued.get(_INHERITED_REPLAY, empty_inherited_replay())) !=
                (brain.pending_chat_slow_learning, brain.completed_chat_slow_learning, brain.counters["training_steps"], _live_inherited_replay(brain))):
            raise ValueError("Connected Mini Nap cannot discard unsaved replay or learning progress")


def _controls_match(brain, descriptor, root, hosts, checked):
    policy, engine = brain.resource_policy, brain.engine_path
    links = brain._mini_connected_mount.checkpoint.links
    bank = _BANKS[links]
    _plan, selected_bank, bank_controls = _original_role_metadata(engine, descriptor, root, None, policy, checked, _BANK)
    with bank.pager._lock:
        bank_owners = _require_link_bank_graph(links, bank)
        if bank_controls or selected_bank != {owner._name: [owner._publication.revision, list(owner._publication.digests)]
                for owner in bank_owners}:
            raise ValueError("Connected Mini Nap cannot discard a different link-bank publication")
    for index, (host, region) in enumerate(zip(hosts, brain.decoder.regions, strict=True)):
        checked()
        _plan, previous, expected = _original_role_metadata(engine, descriptor, root, index, policy, checked, _HOST)
        if not host.memory._operation.acquire(blocking=False):
            raise ValueError("Connected Mini Nap cannot release active associative memory")
        try:
            with host.memory.pager._lock, ExitStack() as owned:
                owners = host.owners()
                for owner in owners:
                    owned.enter_context(owner._exclusive(host.memory.pager))
                pins = [owned.enter_context(owner._pin(host.memory.pager)) for owner in owners]
                if (host.memory._pending is not None or previous != {
                        owner._name: [owner._publication.revision, list(owner._publication.digests)] for owner in owners}):
                    raise ValueError("Connected Mini Nap original native owner control census changed")
                topology = encode_mini_memory_topology(host.memory)
                owned.enter_context(policy.reserve_ram(131072 + 4 * len(topology) + 2048 * len(expected),
                    "Connected Mini Nap unchanged native regional controls"))
                image = _image(host, torch.frombuffer(bytearray(topology), dtype=torch.uint8))
                controls = _controls(image.state_dict(keep_vars=True), _owner_prefixes(image, owners))
                owned.enter_context(_ReadOnlyOriginals(controls.values()))
                if set(controls) != set(expected):
                    raise ValueError("Connected Mini Nap original native control geometry changed")
                for name, value in controls.items():
                    checked()
                    if _digest(value) != expected[name]:
                        raise ValueError("Connected Mini Nap would discard unsaved native controls or associative topology")
                for pin in pins:
                    pin.require()
                liquid = region.liquid_state
                if (liquid.dtype != torch.float32 or liquid.device.type != "cpu"
                        or tuple(liquid.shape) != (1, descriptor["regions"][index]["dModel"])
                        or _digest(liquid) != _activity_sha(engine, descriptor, root, index, policy, checked)):
                    raise ValueError("Connected Mini Nap would discard unselected regional liquid activity")
        finally:
            host.memory._operation.release()


def require_mini_connected_nap_release(brain, lease, selection, *, cancelled=None):
    """Read-only live comparison; the caller still owns actual retirement/ACK."""
    selected = _checked(selection)
    mount, hosts = _mounted_graph(brain)
    request = mount.request
    if (type(lease) is not BrainOwnerLease or lease is not request.lease or lease.storage_path != brain.storage_path
            or selected["brainId"] != brain.brain_id or selected["before"]["rootSha256"] != mount.root_sha256
            or cancelled is not None and not callable(cancelled) or current_generation_invocation() is not None
            or brain.__dict__.get(_PENDING) or brain.__dict__.get("_native_execution_restore_required")
            or brain.__dict__.get("_fresh_attention_paged_clear_pending") or brain.__dict__.get("_best_work_retirements")
            or brain.working_attention_pager.status()["livePages"]):
        raise ValueError("Connected Mini Nap no-save release needs its original idle CPU runtime and lease")
    worker = request.worker
    with worker._observation_lock:
        visual = getattr(brain, "_mini_connected_visual_owner", None)
        if (any(session.brain_id == brain.brain_id for session in worker._observation_sessions.values())
                or visual is not None and (visual.mount is not mount or visual.worker is not worker
                    or visual.session is not None or visual.busy is not None or visual.video is not None
                    or visual.working_carry is not None or visual.working_retirements)):
            raise ValueError("Connected Mini Nap cannot retire an active or unsettled original capture owner")

    def stopped():
        return request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def checked():
        _check(stopped)
        return False

    lease.assert_exclusive()
    descriptor = _require_nap_source(brain, mount, hosts, mount.root_sha256, selected["operationId"], stopped)
    prepare = prepare_mini_connected_factor_selection if selected["format"] == _FACTOR_SELECTION else prepare_mini_connected_nap_selection
    planned = prepare(brain.storage_path, brain.brain_id, selected["candidateId"],
        selected["manifestSha256"], selected["operationId"], selected["operation"], policy=brain.resource_policy, cancelled=stopped)
    root = mount.checkpoint.selected_root
    before = selected["before"]["parameterSha256"]
    if (planned != selected or descriptor["sha256"] != selected["architectureSha256"]
            or brain.parameter_checksum() != before or brain.fresh_attention_boundary != root.get("fresh_attention_boundary")):
        raise ValueError("Connected Mini Nap live state differs from its exact reviewed original side")
    _controls_match(brain, descriptor, root, hosts, checked)
    _application_matches(brain, mount, root, checked)
    if (brain.parameter_checksum() != before or descriptor["sha256"] != _require_nap_source(
            brain, mount, hosts, mount.root_sha256, selected["operationId"], stopped)["sha256"]):
        raise ValueError("Connected Mini Nap lost its original unchanged runtime before retirement")
    lease.assert_exclusive()
    checked()
    return selected
