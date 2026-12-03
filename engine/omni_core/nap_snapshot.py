"""Owned same-brain snapshots for Nap teachers and isolated dream trials.

Uses the existing exact snapshot/restore paths, never deepcopy or a foreign
model. Only freshly created destinations are accepted. Copied checkpoints,
including failed attempts, remain candidate evidence; this helper never
recursively deletes a path or changes the live parent's execution device.
The parent must own its quiescent writer while constructing the snapshot.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import threading
import uuid
import weakref


_ROLES = {"teacher", "dream-trial", "prospective-student"}
_LIVE = weakref.WeakKeyDictionary()
_RETIREMENTS = {}


class NapCloneError(RuntimeError):
    pass


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Nap private snapshot cancelled; copied evidence retained")


def _json_sha(value):
    from .text_spool import bounded_json_sha256
    return bounded_json_sha256(value)


def _file_sha(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise NapCloneError("Nap source metadata is not a regular owned file")
    before = path.stat(follow_symlinks=False)
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            result.update(block)
    after = path.stat(follow_symlinks=False)
    stamp = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    if stamp(before) != stamp(after):
        raise NapCloneError("Nap source metadata changed during hashing")
    return result.hexdigest()


def _identity(brain):
    """Actual learned bytes plus graph geometry and current Nap DATA masks."""
    from .nap_state import capture_nap_state
    roots = tuple(brain._trainable_modules())
    count = sum(1 for root in roots for _ in root.modules())
    with brain.resource_policy.reserve_ram(65536 + count * 8192, "Nap exact private-source graph metadata"):
        graph = []
        for root_index, root in enumerate(roots):
            for path, node in root.named_modules():
                fields = set(getattr(node, "_packed_structural_fields", ()))
                # These DATA controls have a canonical representation in
                # capture_nap_state (None/all-active restores as explicit
                # indices). Comparing their raw Python spelling here would
                # reject a correct unchanged snapshot.
                fields.difference_update({"active_experts", "observed_tokens", "last_update_tokens", "reset_count", "temporary_experts"})
                fields.update(("in_features", "out_features", "width", "rank", "interval", "n_heads", "head_dim"))
                shape = {}
                for name in sorted(fields):
                    value = vars(node).get(name)
                    if value is None:
                        continue
                    if type(value) not in (bool, int, float, str, tuple, list):
                        raise NapCloneError("Nap graph has an unsupported structural field: " + name)
                    shape[name] = value
                graph.append({"root": root_index, "path": path,
                    "type": type(node).__module__ + "." + type(node).__qualname__, "geometry": shape})
        state = capture_nap_state(brain)
        from .mini_nap_recycling import mini_nap_slot_data
        mini_slots = mini_nap_slot_data(brain.decoder)
        parameter = brain.parameter_checksum()
        if type(parameter) is not str or len(parameter) != 64 or any(c not in "0123456789abcdef" for c in parameter):
            raise NapCloneError("Nap private source lacks its actual learned checksum")
        return {"parentBrainId": brain.brain_id, "parameterSha256": parameter,
            "napStateSha256": _json_sha(state), "miniNapSlotsSha256": _json_sha(mini_slots),
            "graphSha256": _json_sha(graph)}


def _destination(brain, destination):
    requested = Path(destination)
    if not requested.is_absolute() or requested.is_symlink() or requested.exists():
        raise NapCloneError("Nap private destination must be a fresh absolute owned path")
    engine = Path(brain.engine_path).resolve(strict=True)
    target = requested.resolve(strict=False)
    if target == engine or engine in target.parents or target in engine.parents:
        raise NapCloneError("Nap private destination cannot contain or enter its source engine")
    # Canonical platform aliases are resolved first; no symlink is traversed
    # within the actual candidate-owned destination tree.
    cursor = target.parent
    while not cursor.exists():
        cursor = cursor.parent
    if cursor.is_symlink() or not cursor.is_dir():
        raise NapCloneError("Nap private destination has an unsafe parent")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    target.mkdir(mode=0o700, exist_ok=False)
    value = target.stat(follow_symlinks=False)
    return target, (value.st_dev, value.st_ino)


def _resident_bytes(engine):
    from .basic_evolution_checkpoint import is_basic_checkpoint, evolution_tensor_files
    from .bounded_tensor_io import BoundedTensorFile
    import torch
    if is_basic_checkpoint(engine):
        nonweight = sum(spec.byte_count for path, _prefix in evolution_tensor_files(engine)
            for spec in BoundedTensorFile(path).specs.values() if spec.dtype != torch.uint8)
        return 2 * nonweight + 4 * (Path(engine) / "brain.json").stat().st_size + 2 * 1024 * 1024
    from .architecture_migration import isolated_checkpoint_resident_bytes
    return isolated_checkpoint_resident_bytes(Path(engine))


def _same_pool(parent, clone):
    original, copied = parent.resource_policy, clone.resource_policy
    if copied is original:
        return
    if (getattr(original, "shared_resource_owner_id", None) != getattr(copied, "shared_resource_owner_id", None)
            or getattr(original, "shared_resource_owner_id", None) is None
            or Path(original.shared_ledger.path).resolve() != Path(copied.shared_ledger.path).resolve()):
        raise NapCloneError("Nap private restore obtained a separate resource owner or quota ledger")


@dataclass(eq=False)
class _CloneCustody:
    root: Path
    root_identity: tuple
    role: str
    identity: dict
    clone: object = None
    stage: object = None
    checkpoint: object = None
    ram: object = None
    immutable_engine: Path = None
    immutable_metadata_sha256: str = ""
    active: bool = True
    thread: int = 0
    retirement_key: str = ""

    def require(self):
        if not self.active or self.thread != threading.get_ident() or self.clone is None:
            raise NapCloneError("Nap private clone is closed or belongs to another writer")
        value = self.root.stat(follow_symlinks=False)
        if self.root.is_symlink() or (value.st_dev, value.st_ino) != self.root_identity:
            raise NapCloneError("Nap private clone lost its exact owned destination")
        if _file_sha(self.immutable_engine / "brain.json") != self.immutable_metadata_sha256:
            raise NapCloneError("Nap immutable teacher source metadata changed")
        if self.checkpoint is not None:
            self.checkpoint.validate()
        return self

    def verify_teacher(self):
        self.require()
        if self.role == "teacher" and _identity(self.clone) != self.identity:
            raise NapCloneError("Nap immutable teacher changed learned weights, graph, or memory masks")

    def close(self):
        if self.thread != threading.get_ident():
            raise NapCloneError("Nap private clone retirement belongs to its original writer")
        self.active = False
        if self.clone is not None:
            _LIVE.pop(self.clone, None)
        try:
            if self.stage is not None:
                self.stage.close()
                self.stage, self.clone = None, None
            elif self.clone is not None:
                self.clone.close()
                self.clone = None
            if self.checkpoint is not None:
                self.checkpoint.close()
                self.checkpoint = None
            if self.ram is not None:
                self.ram.release()
                self.ram = None
        except BaseException as error:
            if not self.retirement_key:
                self.retirement_key = uuid.uuid4().hex
            _RETIREMENTS[self.retirement_key] = self
            error.retirement_owner = self
            raise
        _RETIREMENTS.pop(self.retirement_key, None)


def nap_clone_source_identity(clone):
    """Observational copy from live issued custody, never a DATA write grant."""
    custody = _LIVE.get(clone)
    if type(custody) is not _CloneCustody or custody.clone is not clone:
        raise NapCloneError("Nap source identity needs an actual issued private clone")
    custody.verify_teacher()
    return {"format": "omni-nap-private-clone-source", "version": 1, "role": custody.role,
        **custody.identity, "metadataSha256": custody.immutable_metadata_sha256}


@contextmanager
def nap_private_clone(brain, destination, *, role, cancelled=None):
    """Yield one owned immutable teacher or independent writable inner trial.

    Checkpoints are retained as normal candidate evidence on success/failure;
    runtime leases and handles are closed. Ultra currently requires the same
    supported CPU private-restore boundary as native evolution: no implicit
    migration of a live accelerator brain is performed.
    """
    if type(role) is not str or role not in _ROLES or cancelled is not None and not callable(cancelled):
        raise ValueError("Nap private clone needs an explicit supported role/cancellation policy")
    from .architecture_migration import assert_architecture_quiescent
    assert_architecture_quiescent(brain)
    native = brain.__dict__.get("_ultra_native_host") is not None
    original_device = str(brain.device)
    if native and original_device != "cpu":
        raise NapCloneError("Native Ultra Nap clones require the supported CPU boundary; the live device remains unchanged")
    _check(cancelled)
    before = _identity(brain)
    brain.save()
    if _identity(brain) != before:
        raise NapCloneError("Nap source changed while saving its exact private-clone baseline")
    root, root_identity = _destination(brain, destination)
    custody = _CloneCustody(root, root_identity, role, before, thread=threading.get_ident())
    operation_error = None
    try:
        _check(cancelled)
        original, working = root / "original", root / "working"
        if native:
            from .ultra_evolution_checkpoint import UltraEvolutionCheckpointSource
            from .ultra_evolution_custody import UltraEvolutionPrivateStage
            region = "nap:" + uuid.uuid4().hex
            custody.checkpoint = UltraEvolutionCheckpointSource.stage(brain.engine_path, original, region,
                policy=brain.resource_policy)
            custody.immutable_engine = Path(custody.checkpoint.engine)
            custody.immutable_metadata_sha256 = _file_sha(custody.immutable_engine / "brain.json")
            _check(cancelled)
            custody.stage = UltraEvolutionPrivateStage.restore(custody.immutable_engine, working, region,
                policy=brain.resource_policy)
            custody.clone = custody.stage.brain if role == "teacher" else custody.stage.begin_mutation()
        else:
            from .persistence import snapshot_files, snapshot_required_bytes
            from .architecture_migration import preserve_runtime_rng
            from .brain import AdaptiveBrain
            original.mkdir(mode=0o700)
            custody.immutable_engine = original / "engine"
            brain.resource_policy.require_disk(snapshot_required_bytes(Path(brain.engine_path)), "Nap immutable source snapshot")
            snapshot_files(Path(brain.engine_path), custody.immutable_engine, resource_policy=brain.resource_policy)
            custody.immutable_metadata_sha256 = _file_sha(custody.immutable_engine / "brain.json")
            _check(cancelled)
            working.mkdir(mode=0o700)
            brain.resource_policy.require_disk(snapshot_required_bytes(custody.immutable_engine), "Nap isolated working snapshot")
            snapshot_files(custody.immutable_engine, working / "engine", resource_policy=brain.resource_policy)
            custody.ram = brain.resource_policy.reserve_ram(_resident_bytes(custody.immutable_engine),
                "Nap isolated checkpoint control-state load")
            # Construction only: never rewind the parent's later training RNG
            # when the private teacher context eventually exits.
            with preserve_runtime_rng(brain.device):
                custody.clone = AdaptiveBrain.load(working, expected_brain_id=brain.brain_id)
        _check(cancelled)
        clone = custody.clone
        if (clone is brain or Path(clone.engine_path).resolve() != (working / "engine").resolve()
                or Path(clone.storage_path).resolve() != working.resolve() or clone.brain_id != brain.brain_id):
            raise NapCloneError("Nap loader did not return its exact isolated same-brain destination")
        _same_pool(brain, clone)
        if _identity(clone) != before or _identity(brain) != before or str(brain.device) != original_device:
            raise NapCloneError("Nap private restore changed source parameters, graph, masks or live device")
        custody.require()
        _LIVE[clone] = custody
        with ExitStack() as scopes:
            if role == "teacher":
                from .parameter_diagnostics import native_parameter_read_only
                roots = tuple(clone._trainable_modules())
                count = sum(1 for root_module in roots for _ in root_module.modules())
                scopes.enter_context(brain.resource_policy.reserve_ram(65536 + count * 128,
                    "Nap immutable teacher mode and write-boundary custody"))
                teacher_modules = {id(module) for root_module in roots for module in root_module.modules()}
                for root_module in roots:
                    root_module.eval()
                    for parameter in root_module.parameters():
                        parameter.requires_grad_(False)
                scopes.enter_context(native_parameter_read_only(owner_predicate=lambda owner: id(owner) in teacher_modules))
            try:
                yield clone
            except BaseException as error:
                operation_error = error
                raise
            finally:
                try:
                    custody.verify_teacher()
                except BaseException as error:
                    if operation_error is not None:
                        error.operation_error = operation_error
                    raise
    except BaseException as error:
        operation_error = error
        raise
    finally:
        try:
            custody.close()
        except BaseException as cleanup:
            if operation_error is not None:
                cleanup.operation_error = operation_error
            raise


__all__ = ["NapCloneError", "nap_private_clone", "nap_clone_source_identity"]
