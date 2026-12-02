"""Private Mini ingress for the actual AdaptiveBrain constructor."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
import threading
import uuid

from .brain_lease import BrainOwnerLease
from .mini_native_architecture import require_mini_runtime, validate_mini_native_architecture
from .ultra_state_store import _Directory, _unsafe_link


_BIRTH = ContextVar("omni_mini_adaptive_constructor", default=None)
_BUILD_LEASE = ContextVar("omni_mini_build_lease", default=None)
_BUILD_GUARD = threading.Lock()
_BUILD_RUNNING = set()
_BUILD_RETIREMENTS = {}
_BUILD_ATTEMPT = ".mini-build-attempt.json"
_BUILD_CLOSED = ".mini-build-closed.json"
_MAX_BUILD_RECEIPT_BYTES = 4096
MINI_INITIALIZATION = "mini-littlebit-dual-svid-f16-v1"


@contextmanager
def mini_application_build_lease(lease):
    """Use the real normal Worker lease; the Worker still owns its release."""
    if type(lease) is not BrainOwnerLease or _BUILD_LEASE.get() is not None:
        raise RuntimeError("Mini Build requires its exact, unnested brain owner lease")
    lease.assert_exclusive()
    token = _BUILD_LEASE.set((lease, threading.get_ident()))
    try:
        yield
    finally:
        _BUILD_LEASE.reset(token)


def mini_application_build_retirement_pending(lease):
    if type(lease) is not BrainOwnerLease:
        return False
    with _BUILD_GUARD:
        pending = _BUILD_RETIREMENTS.get(lease.storage_path)
        return pending is not None and pending.lease is lease


def _build_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _build_selection(brain_id, config):
    descriptor = _validate_mini_application_config(brain_id, config)
    if "\0" in brain_id or len(_build_bytes(brain_id)) > 1024:
        raise ValueError("Mini Build identity is not bounded")
    # Match the normalizations applied by the actual AdaptiveBrain constructor.
    selected = replace(config, ternary_weights=True, spiking_dynamics=True, stdp_plasticity=True,
                       liquid_dynamics=True, vector_symbolic_memory=True, memory_injection="working-memory")
    selected._validate_contents(_selected_mini_build=True)
    values = {key: value for key, value in vars(selected).items() if key != "native_architecture"}
    return {"format": "omni-mini-build-attempt-1", "nativeFormatVersion": 8, "brainId": brain_id,
            "nativeArchitectureSha256": descriptor["sha256"], "configSha256": hashlib.sha256(_build_bytes(values)).hexdigest(),
            "host": socket.gethostname()}


def _identity(info):
    return info.st_dev, info.st_ino


def _file_version(info):
    return (*_identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def _directory_identity(directory):
    opened, named = directory.stat(), directory.path.lstat()
    if (_unsafe_link(named) or not stat.S_ISDIR(named.st_mode) or named.st_ino <= 0
            or _identity(opened) != _identity(named) or directory.path.resolve() != directory.path):
        raise FileExistsError("Mini Build directory custody has changed")
    return list(_identity(named))


def _stat_optional(directory, name):
    try:
        return directory.stat(name)
    except FileNotFoundError:
        return None


def _build_root_exists(engine):
    root = _stat_optional(engine, "brain.json")
    if root is None:
        return False
    if _unsafe_link(root) or not stat.S_ISREG(root.st_mode) or root.st_nlink != 1:
        raise FileExistsError("Mini cannot resume a linked or nonregular engine checkpoint")
    return True


def _read_build_receipt(directory, name):
    try:
        descriptor = directory.open(name)
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as source:
        before = _file_version(os.fstat(descriptor))
        payload = source.read(_MAX_BUILD_RECEIPT_BYTES + 1)
        if (len(payload) > _MAX_BUILD_RECEIPT_BYTES or before != _file_version(os.fstat(descriptor))
                or before != _file_version(directory.stat(name))):
            raise FileExistsError("Mini Build custody receipt is too large or changed while reading")
    return payload


def _publish_build_receipt(directory, name, payload):
    if len(payload) > _MAX_BUILD_RECEIPT_BYTES:
        raise ValueError("Mini Build custody receipt exceeds its envelope")
    descriptor = directory.open(name, create=True, writable=True)
    with os.fdopen(descriptor, "wb") as target:
        target.write(payload)
        target.flush()
        os.fsync(descriptor)
    directory.fsync()


def _build_lease_identity(lease):
    lease.assert_exclusive()
    # BrainOwnerLease compares its live descriptor with this original inode.
    return list(_identity(lease.path.lstat()))


def _checked_build_receipt(payload, selection, storage, engine, lease):
    try:
        value = json.loads(payload)
        nonce, pid = value["attemptId"], value["pid"]
        if not (type(nonce) is str and re.fullmatch("[0-9a-f]{32}", nonce)
                and type(pid) is int and 1 <= pid <= (1 << 31) - 1):
            raise ValueError("invalid Mini Build attempt identity")
        # Exact canonical bytes also reject duplicate keys and extra fields.
        expected = {**selection, "attemptId": nonce, "pid": pid, "storage": _directory_identity(storage),
                    "engine": _directory_identity(engine), "lease": _build_lease_identity(lease)}
        if payload != _build_bytes(expected):
            raise ValueError("different Mini Build selection or directory")
        return expected
    except (AttributeError, TypeError, ValueError, KeyError, RecursionError) as error:
        raise FileExistsError("Mini cannot restart unproven engine state or a different Build selection") from error


def _build_quarantine_name(payload):
    try:
        nonce = json.loads(payload)["attemptId"]
    except (TypeError, ValueError, KeyError, RecursionError) as error:
        raise FileExistsError("Mini Build has no valid previous quarantine identity") from error
    if type(nonce) is not str or re.fullmatch("[0-9a-f]{32}", nonce) is None:
        raise FileExistsError("Mini Build has no valid previous quarantine identity")
    return ".mini-build-failed-" + nonce


def _rename_build_evidence(storage, destination):
    """Atomically refuse any target, including a raced empty directory."""
    if os.name == "nt":
        # Windows os.rename never replaces an existing path.
        os.rename(storage.path / "engine", destination.path / "engine")
        return
    import ctypes

    if sys.platform == "darwin":
        function, no_replace = "renameatx_np", 0x00000004  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        function, no_replace = "renameat2", 1  # RENAME_NOREPLACE
    else:
        raise FileExistsError("Mini Build quarantine requires atomic no-replace rename")
    rename = getattr(ctypes.CDLL(None, use_errno=True), function, None)
    if rename is None:
        raise FileExistsError("Mini Build quarantine requires atomic no-replace rename")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(storage.fd, b"engine", destination.fd, b"engine", no_replace) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination.path / "engine"))


@dataclass
class _MiniBuildAttempt:
    lease: BrainOwnerLease
    storage: _Directory
    engine: _Directory
    registry: _Directory
    receipt: dict

    @property
    def current(self):
        return self.lease.path.stem + ".mini-build.json"

    @property
    def payload(self):
        return _build_bytes(self.receipt)

    def assert_scope(self):
        if (self.receipt["storage"] != _directory_identity(self.storage)
                or self.receipt["engine"] != _directory_identity(self.engine)
                or self.receipt["lease"] != _build_lease_identity(self.lease)):
            raise FileExistsError("Mini Build lost its exact storage, engine or lease inode")
        _directory_identity(self.registry)

    def assert_proof(self):
        self.assert_scope()
        if (_read_build_receipt(self.engine, _BUILD_ATTEMPT) != self.payload
                or _read_build_receipt(self.registry, self.current) != self.payload):
            raise FileExistsError("Mini engine has no matching original Build custody receipt")

    def publish_closed(self):
        self.assert_proof()
        if not _build_root_exists(self.engine):
            _publish_build_receipt(self.engine, _BUILD_CLOSED, self.payload)

    def require_released(self):
        self.assert_proof()
        closed = _read_build_receipt(self.engine, _BUILD_CLOSED)
        if closed == self.payload:
            return
        if closed is None:
            # A same-host PID still present is deliberately inconclusive, even
            # if the PID was recycled. The actual path lease is also required.
            import psutil
            if not psutil.pid_exists(self.receipt["pid"]):
                return
        raise FileExistsError("Mini engine has no acknowledged close or proven original process exit")

    def replace_current(self, previous):
        self.assert_scope()
        if _read_build_receipt(self.registry, self.current) != previous:
            raise FileExistsError("Mini Build custody changed before reserving its engine")
        if previous is None:
            _publish_build_receipt(self.registry, self.current, self.payload)
        else:
            staged = self.current + "." + self.receipt["attemptId"]
            _publish_build_receipt(self.registry, staged, self.payload)
            if _read_build_receipt(self.registry, self.current) != previous:
                raise FileExistsError("Mini Build original receipt changed before replacement")
            self.registry.replace(staged, self.current)
            self.registry.fsync()

    def quarantine(self):
        self.require_released()
        name = _build_quarantine_name(self.payload)
        with closing(self.storage.child(name, create=True)) as retained:
            self.assert_proof()
            if _build_root_exists(self.engine) or _stat_optional(retained, "engine") is not None:
                raise FileExistsError("Mini Build checkpoint or quarantine name changed before retirement")
            _directory_identity(retained)
            self.assert_scope()
            _rename_build_evidence(self.storage, retained)
            with closing(retained.child("engine")) as moved:
                if (_directory_identity(moved) != self.receipt["engine"] or _build_root_exists(moved)
                        or _stat_optional(self.storage, "engine") is not None):
                    raise FileExistsError("Mini Build cannot restart after a raced engine quarantine")
            retained.fsync()
            self.storage.fsync()


@dataclass
class _MiniBuildRetirement:
    brain: object
    lease: BrainOwnerLease
    receipt: bytes
    direct: bool


def _close_failed_mini_build(brain, attempt, error):
    try:
        attempt.assert_scope()
        brain.close()
    except BaseException as cleanup:
        error.retirement_owner = brain
        error.mini_cleanup_error = cleanup
        with _BUILD_GUARD:
            _BUILD_RETIREMENTS[attempt.lease.storage_path] = _MiniBuildRetirement(
                brain, attempt.lease, attempt.payload, _BUILD_LEASE.get() is None)
        return
    try:
        attempt.publish_closed()
    except BaseException as custody:
        # Close completed, but the original failure still owns the outcome.
        # Do not certify the engine unless all original custody checks survive.
        error.mini_build_custody_error = custody


def mini_application_config_admitted(config):
    value = _BIRTH.get()
    return value is not None and value[0] is config and value[3] == threading.get_ident() and value[4]


def require_mini_application_birth(config, brain_id, storage_path, *, brain, loading_checkpoint=False, enter=False):
    value = _BIRTH.get()
    if (not mini_application_config_admitted(config) or value[1] != brain_id
            or value[2] != Path(storage_path).resolve() or bool(value[5] is not None) != bool(loading_checkpoint)
            or value[6] is not brain or value[7] is bool(enter)):
        require_mini_runtime()
    if enter:
        value[7] = True


def construct_mini_application(brain_id, storage_path, config):
    """Build the private native Mini host, without claiming app availability."""
    return _construct_mini_application(brain_id, storage_path, config, core_path=None)


def _validate_mini_application_config(brain_id, config, *, restoring=False, _primary_kv=False, _model_spill=False):
    from .config import OmniConfig
    from .mini_native_architecture import require_mini_working_memory_selection

    if type(config) is not OmniConfig or type(brain_id) is not str or not brain_id:
        raise ValueError("Mini application needs its exact selected configuration and identity")
    descriptor = validate_mini_native_architecture(config.native_architecture)
    if config.device.lower() not in {"auto", "cpu", "cpu:0"}:
        raise ValueError("Mini needs its CPU resource policy and fixed learned working memory")
    from .mini_build_training_spill_authority import mini_build_training_spill_config_allowed
    _model_spill = _model_spill or mini_build_training_spill_config_allowed(config)
    require_mini_working_memory_selection(config.working_memory_mode, config.extended_working_memory,
        memory_offload_bytes=config.memory_offload_bytes, context_offload_bytes=config.working_attention_scratch_budget_bytes,
        device_resources=config.device_resource_settings, allow_primary_kv=_primary_kv, allow_model_spill=_model_spill)
    if not restoring and config.max_seq_len != descriptor["shape"]["maxSequenceLength"]:
        raise ValueError("Fresh Mini must use the selected born context geometry")
    return descriptor


def mini_born_plan(config):
    from .basic_brain_factory import basic_brain_plan_record, build_basic_brain_plan
    from .mini_native_architecture import RUNTIME_PROFILE

    descriptor = validate_mini_native_architecture(config.native_architecture)
    plan = build_basic_brain_plan(replace(config, native_architecture=None,
        max_seq_len=descriptor["shape"]["maxSequenceLength"]))
    if descriptor["runtimeProfile"] != RUNTIME_PROFILE and basic_brain_plan_record(plan) != descriptor["constructorPlan"]:
        raise ValueError("Mini selected profile disagrees with the exact descriptor constructor plan")
    return plan


def configure_mini_decoder_context(decoder, tokens):
    if decoder.config.max_seq_len == tokens:
        return
    for block in decoder.blocks:
        block.attention.rotary.configure_max_seq_len(tokens)
    # The decoder initially borrows the original constructor's config.
    # Replace the runtime view; never mutate that recipe or saved hash.
    decoder.config = replace(decoder.config, max_seq_len=tokens)


def _construct_mini_application(brain_id, storage_path, config, *, core_path, attempt=None):
    from .brain import AdaptiveBrain

    path = Path(storage_path).resolve()
    from .mini_build_training_spill_authority import mini_build_training_spill_config_allowed, bind_mini_build_training_spill
    build_spill = mini_build_training_spill_config_allowed(config)
    primary_kv = None
    if not build_spill and core_path is not None and (getattr(config, "working_attention_scratch_budget_bytes", None) not in (None, 0)
            or getattr(config, "memory_offload_bytes", None) not in (None, 0)
            or (config.device_resource_settings or {}).get("allowStorageSpill") is True):
        from .mini_primary_kv_load_authority import primary_kv_constructor_owner

        primary_kv = primary_kv_constructor_owner(brain_id, path, config)
    _validate_mini_application_config(brain_id, config, restoring=core_path is not None,
        _primary_kv=primary_kv is not None, _model_spill=primary_kv is not None or build_spill)
    if config.extended_working_memory and config.working_attention_scratch_budget_bytes is None:
        config = replace(config, working_attention_scratch_budget_bytes=0)
    if _BIRTH.get() is not None:
        raise RuntimeError("Mini native brain construction cannot overlap")
    if attempt is not None:
        if (type(attempt) is not _MiniBuildAttempt or core_path is not None or attempt.storage.path != path
                or attempt.receipt["brainId"] != brain_id or attempt.engine.path != path / "engine"):
            raise ValueError("Mini Build constructor has another attempt scope")
        attempt.assert_proof()
        if attempt.engine.names(1) != {_BUILD_ATTEMPT}:
            raise FileExistsError("Mini Build requires an empty, exactly claimed engine")
    elif core_path is None:
        engine_path = path / "engine"
        if engine_path.exists() or engine_path.is_symlink() or path.exists():
            raise FileExistsError("Mini fresh construction cannot replace existing engine state")
    brain = AdaptiveBrain.__new__(AdaptiveBrain)
    if build_spill:
        bind_mini_build_training_spill(brain_id, path, config, brain, attempt, core_path=core_path)
    if primary_kv is not None:
        from .mini_primary_kv_load_authority import bind_primary_kv_constructor

        bind_primary_kv_constructor(primary_kv, brain)
    frame = [config, brain_id, path, threading.get_ident(), True, core_path, brain, False]
    token = _BIRTH.set(frame)
    try:
        AdaptiveBrain.__init__(brain, brain_id, path, config, _loading_checkpoint=core_path is not None)
        host = brain._mini_native_host
        if brain.memory is not host.memory or brain.decoder is not host.forest.decoder or not host.owners():
            raise RuntimeError("Mini application failed to install its actual owned graph")
        return brain
    except BaseException as error:
        if hasattr(brain, "resource_policy"):
            if attempt is not None:
                _close_failed_mini_build(brain, attempt, error)
            else:
                try:
                    brain.close()
                except BaseException as cleanup:
                    error.retirement_owner = brain
                    error.mini_cleanup_error = cleanup
        raise
    finally:
        frame[4] = False
        _BIRTH.reset(token)


def birth_mini_application_host(brain):
    from .mini_native_host import construct_mini_host

    frame = _BIRTH.get()
    source = frame[5] if frame is not None else None
    require_mini_application_birth(brain.config, brain.brain_id, brain.storage_path, brain=brain,
                                   loading_checkpoint=source is not None)
    # Mini borrows the exact topology recipe, never the Basic learned codec.
    plan = mini_born_plan(brain.config)
    profile = brain.config.native_architecture["runtimeProfile"]
    if source is None:
        host = construct_mini_host(plan, brain.core_pager, brain.working_attention_pager,
                                   growth_guard=brain._allow_substrate_growth, runtime_profile=profile)
    else:
        from .mini_native_host_checkpoint import load_mini_host
        host = load_mini_host(plan, brain.core_pager, brain.working_attention_pager, source,
                              growth_guard=brain._allow_substrate_growth, runtime_profile=profile)
    brain._mini_native_host = host
    for name, root in host.forest.named_children():
        setattr(brain, name, root)
    brain.memory = host.memory
    configure_mini_decoder_context(brain.decoder, brain.config.max_seq_len)


def _resume_mini_build(brain_id, path, config, progress):
    from .brain import AdaptiveBrain

    brain = AdaptiveBrain.load(path, expected_brain_id=brain_id)
    try:
        if (getattr(brain, "_mini_native_host", None) is None
                or brain.config.native_architecture != config.native_architecture):
            raise ValueError("Resume cannot substitute another native Mini architecture")
        brain.prepare_native_execution(operation="ground-up-create-resume", quiescent=True)
        # Load already authenticates the immutable origin. On subsequent
        # teaching the live weights no longer match that original hash;
        # re-finalization applies only to a genuinely incomplete origin.
        if not brain._ground_up_action_origin_verified:
            brain._finalize_ground_up_creation(progress=progress)
            brain._ground_up_action_origin_verified = brain._verify_ground_up_action_origin()
            if not brain._ground_up_action_origin_verified:
                raise RuntimeError("Mini ground-up capability origin verification failed")
        return brain
    except BaseException:
        brain.close()
        raise


def _train_mini_build(brain_id, path, config, progress, attempt):
    brain = _construct_mini_application(brain_id, path, config, core_path=None, attempt=attempt)
    if progress is not None:
        notify = progress

        def progress(*args):
            attempt.assert_scope()
            notify(*args)
            attempt.assert_scope()

    try:
        attempt.assert_scope()
        brain.prepare_native_execution(operation="ground-up-create", quiescent=True)
        if progress is not None:
            progress("allocating", .05, "Allocating the LittleBit cortex and working memory", brain._build_progress_metrics())
        brain.ground_up_training_manifest = brain._train_ground_up_curriculum(progress=progress)
        attempt.assert_proof()
        if _build_root_exists(attempt.engine):
            raise FileExistsError("Mini Build cannot replace a checkpoint that appeared before its first Save")
        brain.save()
        attempt.assert_scope()
        packed, _ = brain._finalize_ground_up_creation(progress=progress)
        brain._ground_up_action_origin_verified = brain._verify_ground_up_action_origin()
        if not brain._ground_up_action_origin_verified:
            raise RuntimeError("Mini ground-up capability origin verification failed")
        brain.events.append("brain-created", {"origin": "ground-up-random-initialization",
            "coreChecksum": brain.parameter_checksum(), "pretrained": False,
            "groundUpManifest": brain.ground_up_training_manifest, "littleBit": packed["summary"]})
        return brain
    except BaseException as error:
        _close_failed_mini_build(brain, attempt, error)
        raise


def _create_mini_build_under_lease(brain_id, path, config, progress, selection, lease, pending):
    lease.assert_exclusive()
    path.mkdir(parents=True, exist_ok=True)
    with ExitStack() as directories:
        def hold(directory):
            return directories.enter_context(closing(directory))

        storage = hold(_Directory.root(path))
        info = _stat_optional(storage, "engine")
        if info is not None and (_unsafe_link(info) or not stat.S_ISDIR(info.st_mode)):
            raise FileExistsError("Mini cannot create over a linked or non-directory engine path")
        engine = hold(storage.child("engine")) if info is not None else None
        if engine is not None and _build_root_exists(engine) and pending is None:
            _directory_identity(engine)
            return _resume_mini_build(brain_id, path, config, progress)

        registry = hold(_Directory.root(lease.directory))
        current = lease.path.stem + ".mini-build.json"
        previous = _read_build_receipt(registry, current)
        if previous is None and (engine is not None or pending is not None):
            raise FileExistsError("Mini cannot restart engine state without its previous Build receipt")
        if previous is not None:
            if engine is None:
                if pending is not None:
                    raise FileExistsError("Mini Build retirement lost its original engine")
                # A stop after retiring the old directory but before reserving
                # a new one may continue ONLY from its exact retained evidence.
                retained = hold(storage.child(_build_quarantine_name(previous)))
                old_engine = hold(retained.child("engine"))
            else:
                old_engine = engine
            old_body = _checked_build_receipt(previous, selection, storage, old_engine, lease)
            old = _MiniBuildAttempt(lease, storage, old_engine, registry, old_body)
            old.assert_proof()
            if pending is not None:
                if pending.lease is not lease or pending.receipt != previous:
                    raise FileExistsError("Mini Build cannot substitute another retired owner")
                pending.brain.close()
                with _BUILD_GUARD:
                    del _BUILD_RETIREMENTS[path]
                old.publish_closed()
                if _build_root_exists(old_engine):
                    return _resume_mini_build(brain_id, path, config, progress)
            if engine is not None:
                old.quarantine()
            else:
                old.require_released()
                if _build_root_exists(old_engine):
                    raise FileExistsError("Mini Build cannot substitute for a retained committed checkpoint")

        _directory_identity(storage)
        _build_lease_identity(lease)
        engine = hold(storage.child("engine", create=True))
        body = {**selection, "attemptId": uuid.uuid4().hex, "pid": os.getpid(),
                "storage": _directory_identity(storage), "engine": _directory_identity(engine),
                "lease": _build_lease_identity(lease)}
        attempt = _MiniBuildAttempt(lease, storage, engine, registry, body)
        _publish_build_receipt(engine, _BUILD_ATTEMPT, attempt.payload)
        storage.fsync()
        attempt.replace_current(previous)
        return _train_mini_build(brain_id, path, config, progress, attempt)


def create_mini_trained_application(brain_id, storage_path, config, *, progress=None):
    """Build under exact custody, or honor a previously committed engine root."""
    path = Path(storage_path).resolve()
    if path == path.parent:
        raise ValueError("Mini Build needs a dedicated brain directory")
    binding = _BUILD_LEASE.get()
    direct = binding is None
    with _BUILD_GUARD:
        if path in _BUILD_RUNNING:
            raise RuntimeError("Mini Build already owns this storage path")
        _BUILD_RUNNING.add(path)
        pending = _BUILD_RETIREMENTS.get(path)
    lease = None
    try:
        if direct:
            lease = pending.lease if pending is not None and pending.direct else BrainOwnerLease(path).acquire()
        else:
            lease, thread = binding
            if lease.storage_path != path or thread != threading.get_ident():
                raise RuntimeError("Mini Build lease has another storage path or writer thread")
        selection = _build_selection(brain_id, config)
        return _create_mini_build_under_lease(brain_id, path, config, progress, selection, lease, pending)
    except BaseException as error:
        if mini_application_build_retirement_pending(lease):
            error.mini_build_retirement_lease = lease
        raise
    finally:
        try:
            if direct and lease is not None and not mini_application_build_retirement_pending(lease):
                lease.release()
        finally:
            with _BUILD_GUARD:
                _BUILD_RUNNING.remove(path)


def optimize_mini_application_experience(brain, text, vector, steps, *, learning_rate=None, window_source=None):
    """Keep AdaptiveBrain's genuine streamed byte source and counters."""
    from .basic_brain_factory import BASIC_ROOT_NAMES
    from .brain import AdaptiveBrain
    from .mini_experience_learning import train_mini_text_window
    from .mini_native_host import MiniNativeHost

    host = getattr(brain, "_mini_native_host", None)
    if (type(brain) is not AdaptiveBrain or type(host) is not MiniNativeHost
            or brain.memory is not host.memory or brain.core_pager is not host.memory.pager
            or any(getattr(brain, name) is not getattr(host.forest, name) for name in BASIC_ROOT_NAMES)):
        raise RuntimeError("Mini learning cannot borrow another application or graph")
    keys = ("loss", "language_loss", "idea_loss", "temporal_loss", "workspace_loss", "stability_loss")
    totals, count = dict.fromkeys(keys, 0.0), 0
    identity = hashlib.sha256(text.encode("utf-8")).digest()
    for _ in range(max(1, int(steps))):
        rows = window_source() if window_source is not None else brain.tokenizer.window_tensors(text, brain.device,
            max_length=min(brain.config.max_seq_len, brain._runtime_training_max_seq_len), add_bos=True, add_eos=True)
        for ids in rows:
            AdaptiveBrain._check_neural_learning_boundary(brain, "Mini experience learning")
            if ids.shape[1] < 2:
                continue
            counter = brain.counters["training_steps"]
            seed = int.from_bytes(hashlib.sha256(f"mini:{brain.config.seed}:{counter}:".encode("ascii") + identity).digest()[:8], "little")
            measured = train_mini_text_window(host, ids, vector, seed=seed, learning_rate=learning_rate,
                liquid_state=brain.liquid_state, cancelled=getattr(brain, "_learning_cancel_check", None))
            for key in keys:
                totals[key] += measured[key]
            brain.counters["training_steps"] += 1
            count += 1
    return {key: value / max(1, count) for key, value in totals.items()}
