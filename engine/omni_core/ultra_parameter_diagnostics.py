"""Native packed26 net-delta baseline for the existing declared module scope.

Immutable resident authorities are retained under their own RAM lease; paged
authorities acquire independent COW reader pins. No legacy tensor getter,
floating weight mirror or full model copy is made. Metrics compare independent
contact sign/strength codes (and resistance only for include_state), plus actual
signed26 neuronal controls. The whole-brain checkpoint is a separate protocol.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
from pathlib import Path
import re
import threading

import numpy as np

from .ultra_connections import UltraConnectionMatrix
from .ultra_paged_connections import UltraPagedConnectionMatrix, release_snapshot_readers
from .ultra_native_neural_state import _roots, _inspect, _execution, _locked, _available, _fenced
from .ultra_native_rollback import _stream_matrix, _stream_paged_leaves
from .ultra_state_store import (UltraStateStore, StatePointer, VerifiedBlob,
    _safe_ancestors, _regular, _json as decode_closed_json)
from .ultra_host_activity_state import canonical, metadata_bound
from .ultra_temporal import ResourceHooks


FORMAT = "omni-ultra-core-delta-resume"
VERSION = 1
_MAX = (1 << 53) - 1
_ROLES = ("signs", "strengths", "resistance")
_BITS = {"signs": 2, "strengths": 5, "resistance": 4}
_FILE = re.compile(r"state/(?:OWNER\.json|LOCK|CURRENT|gen-[a-f0-9]{32}/(?:generation\.json|manifest\.json|blobs/[a-f0-9]{64}\.bin))\Z")


class UltraDiagnosticError(ValueError): pass


def _scope(value):
    fields = {"format", "modules", "packedUnit", "neuronControlUnit", "substrateDeltaMeasured", "wholeBrainDelta", "includeResistance"}
    if (type(value) is not dict or set(value) != fields or value["format"] != "ultra-module-net-delta-v1"
            or type(value["modules"]) is not list or not value["modules"]
            or any(type(name) is not str or not name or "\0" in name for name in value["modules"])
            or len(set(value["modules"])) != len(value["modules"])
            or value["packedUnit"] != "independent-contact-sign-and-26-strength-code"
            or value["neuronControlUnit"] != "signed26-learned-control-code"
            or value["substrateDeltaMeasured"] is not False or value["wholeBrainDelta"] is not False
            or type(value["includeResistance"]) is not bool):
        raise UltraDiagnosticError("Ultra diagnostic scope overstates or changes its declared learned owners")
    return value


@contextmanager
def verified_resume_source(source, *, binding_id, expected_manifest_sha256, reserve=None):
    """Validate the complete immutable native baseline before any model load.

    This inventory is also used by connected/export copies. Only the exact
    Store generation and byte leaves referenced by its pointer are accepted;
    neither a directory glob nor the old diagnostic tensor aliases are used.
    """
    from .execution_state_codec import file_digest
    source = _safe_ancestors(source)
    manifest_path = source / "manifest.json"
    _regular(manifest_path.lstat())
    if manifest_path.stat().st_size > 8 * 1024 * 1024 or file_digest(manifest_path) != expected_manifest_sha256:
        raise UltraDiagnosticError("Ultra diagnostic baseline manifest seal changed")
    body = decode_closed_json(manifest_path.read_bytes(), 96)
    if (type(body) is not dict or set(body) != {"format", "version", "bindingId", "pointer", "scope", "files"}
            or body["format"] != FORMAT or type(body["version"]) is not int or body["version"] != VERSION
            or body["bindingId"] != binding_id or type(binding_id) is not str
            or re.fullmatch(r"[a-f0-9]{64}", binding_id) is None or type(body["files"]) is not dict):
        raise UltraDiagnosticError("Ultra diagnostic baseline has a different exact scope/binding")
    scope, pointer = _scope(body["scope"]), StatePointer.from_record(body["pointer"])
    for name, descriptor in body["files"].items():
        if type(name) is not str or _FILE.fullmatch(name) is None:
            raise UltraDiagnosticError("Ultra diagnostic baseline has an unsafe native state path")
        path = source / name
        _safe_ancestors(path.parent)
        info = path.lstat(); _regular(info)
        if (type(descriptor) is not dict or set(descriptor) != {"bytes", "sha256"}
                or type(descriptor["bytes"]) is not int or not 0 <= descriptor["bytes"] <= _MAX
                or type(descriptor["sha256"]) is not str or re.fullmatch(r"[a-f0-9]{64}", descriptor["sha256"]) is None
                or info.st_size != descriptor["bytes"] or file_digest(path) != descriptor["sha256"]):
            raise UltraDiagnosticError("Ultra diagnostic baseline bytes lost their exact seal")
    base = "state/" + pointer.generation + "/"
    required = {"state/OWNER.json", "state/LOCK", "state/CURRENT", base + "generation.json", base + "manifest.json"}
    if not required <= body["files"].keys():
        raise UltraDiagnosticError("Ultra diagnostic baseline omits a required native owner/pointer file")
    state_manifest = source / (base + "manifest.json")
    if state_manifest.stat().st_size > 8 * 1024 * 1024:
        raise UltraDiagnosticError("Ultra diagnostic native metadata exceeds its explicit byte admission")
    raw_manifest = decode_closed_json(state_manifest.read_bytes(), 128)
    if type(raw_manifest) is not dict or type(raw_manifest.get("blobs")) is not list:
        raise UltraDiagnosticError("Ultra diagnostic baseline has no closed native byte inventory")
    for blob in raw_manifest["blobs"]:
        if (type(blob) is not dict or set(blob) != {"sha256", "size"} or type(blob["sha256"]) is not str
                or re.fullmatch(r"[a-f0-9]{64}", blob["sha256"]) is None):
            raise UltraDiagnosticError("Ultra diagnostic baseline blob inventory is invalid")
        required.add(base + "blobs/" + blob["sha256"] + ".bin")
    if set(body["files"]) != required:
        raise UltraDiagnosticError("Ultra diagnostic inventory is not the exact selected native Store closure")
    store = UltraStateStore(source / "state", pointer.owner_scope, payload_budget_bytes=_MAX, reserve=reserve)
    interrupted = None
    try:
        if store.current_pointer() != pointer:
            raise UltraDiagnosticError("Ultra diagnostic baseline CURRENT differs from its exact immutable pointer")
        state = store.load(pointer, lazy=True)
        if (type(state) is not dict or set(state) != {"format", "version", "scope", "rootNames", "matrices", "controls"}
                or state["format"] != FORMAT or type(state["version"]) is not int or state["version"] != VERSION
                or state["scope"] != scope or state["rootNames"] != tuple(scope["modules"])
                or type(state["matrices"]) is not tuple or type(state["controls"]) is not tuple):
            raise UltraDiagnosticError("Ultra diagnostic native state changes its declared root scope")
        yield body, store, state
    except InterruptedError as stop:
        interrupted = stop
        raise
    finally:
        try:
            store.close()
        except BaseException as cleanup:
            if interrupted is None: raise
            try:
                if hasattr(interrupted, "cleanup_error"):
                    interrupted.store_close_error = cleanup
                else:
                    interrupted.cleanup_error = cleanup
                interrupted.cleanup_retirement_owner = store
            except BaseException:
                pass  # Never replace the original Stop with secondary cleanup.


def native_roots(roots):
    return any(any(key in root.__dict__ for key in ("_ultra_native_owner_registry",
        "_ultra_native_recurrence_registry", "_ultra_native_cortical_registry")) for _name, root in roots)


def _pin(matrix):
    if matrix is None: return None
    if type(matrix) is UltraPagedConnectionMatrix: return matrix.pin()
    if type(matrix) is UltraConnectionMatrix: return matrix
    raise UltraDiagnosticError("Ultra diagnostics encountered an unmapped learned matrix authority")


def _retained_ram(matrix):
    return 0 if matrix is None or type(matrix) is UltraPagedConnectionMatrix else matrix.packed_authoritative_bytes


def _close(matrix):
    if type(matrix) is UltraPagedConnectionMatrix: matrix.close()


def _identity(matrix):
    if matrix is None: return None
    if type(matrix) is UltraConnectionMatrix:
        return matrix.shape, matrix.signs, matrix.strengths, matrix.resistance, matrix.parallel
    if type(matrix) is UltraPagedConnectionMatrix:
        return matrix.shape, tuple((key, stream.length, tuple(page.digest for page in stream.pages))
            for key, stream in matrix._streams.items()), matrix.parallel.slots, len(matrix.parallel), matrix.parallel.next_id
    raise UltraDiagnosticError("Ultra diagnostic matrix identity is unsupported")


def _part(matrix, role, row, column, count):
    bits = _BITS[role]
    if matrix is None:
        return np.full(count, 1 if role == "signs" else 0, dtype=np.int16)
    stride = (matrix.columns * bits + 7) // 8
    first, shift = divmod(column * bits, 8)
    size = (shift + count * bits + 7) // 8
    offset = row * stride + first
    raw = (getattr(matrix, role)[offset:offset + size] if type(matrix) is UltraConnectionMatrix
        else matrix._streams[role].read(offset, size))
    data = np.frombuffer(raw, dtype=np.uint8)
    # One sentinel permits the same vectorized cross-byte extraction for
    # every bit lane. This is an explicitly admitted bounded numeric tile.
    padded = np.zeros(len(data) + 1, dtype=np.uint16); padded[:-1] = data
    positions = shift + np.arange(count, dtype=np.int64) * bits
    indices, shifts = positions // 8, positions % 8
    return (((padded[indices] | padded[indices + 1] << 8) >> shifts) & ((1 << bits) - 1)).astype(np.int16)


def _contact_square(before, after, include_state):
    if before is not None and after is not None and (before.row, before.column) != (after.row, after.column):
        raise UltraDiagnosticError("a stable Ultra contact ID changed endpoints")
    old = (0, 1, 0) if before is None else (before.sign, before.strength, before.resistance)
    new = (0, 1, 0) if after is None else (after.sign, after.strength, after.resistance)
    return sum((a - b) ** 2 for a, b in zip(old[:3 if include_state else 2], new[:3 if include_state else 2]))


def matrix_square(before, after, *, include_state=False):
    if before is None and after is None: return 0
    shape = after.shape if after is not None else before.shape
    if before is not None and after is not None:
        if before.shape != after.shape: raise UltraDiagnosticError("Ultra learned projection geometry changed without a source migration")
        if _identity(before) == _identity(after): return 0
    total = 0
    for row in range(shape[0]):
        for column in range(0, shape[1], 256):
            count = min(256, shape[1] - column)
            for role in _ROLES[:3 if include_state else 2]:
                delta = (_part(after, role, row, column, count) - _part(before, role, row, column, count)).astype(np.int64)
                total += int((delta * delta).sum(dtype=np.int64))
    old = iter(()) if before is None else iter(before.parallel.iter_contacts())
    new = iter(()) if after is None else iter(after.parallel.iter_contacts())
    left, right = next(old, None), next(new, None)
    while left is not None or right is not None:
        if right is None or left is not None and left.contact_id < right.contact_id:
            total += _contact_square(left, None, include_state); left = next(old, None)
        elif left is None or right.contact_id < left.contact_id:
            total += _contact_square(None, right, include_state); right = next(new, None)
        else:
            total += _contact_square(left, right, include_state)
            left, right = next(old, None), next(new, None)
    return total


def _current(closure):
    matrices, controls = {}, {}
    for owner in closure.projections:
        identifier = closure.owner_key(owner)
        matrices[("projection", identifier, "weight")] = owner.matrix
        if owner.bias_matrix is not None: matrices[("projection", identifier, "bias")] = owner.bias_matrix
    for owner in closure.recurrences:
        for key, block in owner._blocks.items(): matrices[("recurrence", closure.owner_key(owner), tuple(key))] = block.matrix
    for owner in closure.cortical:
        for role, families in owner.codes.items():
            for name, values in families.items(): controls[(closure.owner_key(owner), role, name)] = values
    return matrices, controls


def _signature(closure):
    matrices, controls = _current(closure)
    return (tuple((key, id(matrix), _identity(matrix)) for key, matrix in matrices.items()),
        tuple((key, id(values), hashlib.sha256(memoryview(values).cast("B")).digest()) for key, values in controls.items()),
        tuple((id(domain), domain.mutation_revision) for domain in closure.domains))


class UltraParameterDeltaJournal:
    def __init__(self, roots, *, directory, reserve_ram, reserve_disk, include_state=False, resource_policy=None,
                 _restored=None, _inherited_binding=None):
        self.roots, self.directory = tuple(roots), Path(directory)
        self.reserve_ram, self.reserve_disk, self.resource_policy = reserve_ram, reserve_disk, resource_policy
        self.include_state, self.closed, self._closing = bool(include_state), False, False
        self._lock, self._busy, self._retired, self._baseline_leases = threading.RLock(), False, [], []
        self.matrices, self.controls, self._metadata, self._resident = {}, {}, None, None
        self._inherited_binding = _inherited_binding
        self.root, _modules = _roots(tuple(module for _name, module in self.roots))
        closure = _inspect(self.root)
        owners = (*closure.projections, *closure.recurrences, *closure.cortical)
        if not owners: raise UltraDiagnosticError("Ultra diagnostic scope contains no actual learned owner")
        self.resources = ResourceHooks(resource_policy.reserve_ram) if resource_policy is not None else owners[0].resources
        self.pool = next((owner.paged_state_pool for owner in closure.projections if owner._paged_activity_state), None)
        self.scope = {"format": "ultra-module-net-delta-v1", "modules": [name for name, _root in self.roots],
            "packedUnit": "independent-contact-sign-and-26-strength-code", "neuronControlUnit": "signed26-learned-control-code",
            "substrateDeltaMeasured": False, "wholeBrainDelta": False, "includeResistance": self.include_state}
        try:
            if _restored is None: self._capture(closure)
            else:
                with self._boundary(): self._restore_baseline(_restored, closure)
        except BaseException:
            self.close(); raise
        finally: self._inherited_binding = None

    def _retain(self, value, method="release"):
        if value is not None: self._retired.append((value, method))

    def _release(self, value):
        try: value.release()
        except BaseException as error:
            self._retain(value)
            error.retirement_owner = self
            raise

    @contextmanager
    def _reserve(self, size, label):
        lease = self.resources.acquire(size, label)
        try: yield
        finally: self._release(lease)

    def retry_cleanup(self):
        while self._retired:
            value, method = self._retired[0]
            try: getattr(value, method)()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self._retired.pop(0)

    @contextmanager
    def _boundary(self):
        with self._lock:
            if self.closed or self._closing or self._busy: raise RuntimeError("Ultra diagnostic owner is closed or active")
            self.retry_cleanup(); self._busy = True
            try:
                closure = _inspect(self.root)
                inherited = self._inherited_binding
                if inherited is not None:
                    from .ultra_inherited_binding import UltraInheritedCursorBinding
                    if type(inherited) is not UltraInheritedCursorBinding:
                        raise UltraDiagnosticError("native inherited diagnostics need their exact typed source read capability")
                    inherited.require_diagnostic(self.roots, closure)
                    before = _signature(closure)
                    yield closure
                    inherited.require_diagnostic(self.roots, closure)
                    if _signature(closure) != before:
                        raise UltraDiagnosticError("inherited native diagnostic source changed under its held read capability")
                else:
                    with _execution(closure, "snapshot"), _locked(closure):
                        _available(closure)
                        before = _signature(closure)
                        with _fenced(closure):
                            yield closure
                            if _signature(closure) != before: raise UltraDiagnosticError("Ultra learned source changed during diagnostic observation")
            finally: self._busy = False

    def _capture(self, closure):
        with self._boundary():
            matrices, controls = _current(closure)
            metadata = 65536 + len(matrices) * 4096 + sum(len(value) for value in controls.values()) * 4
            self._metadata = self.resources.acquire(metadata, "Ultra packed26 diagnostic owner/index and compact control baseline")
            self._resident = self.resources.acquire(sum(_retained_ram(value) for value in matrices.values()),
                "Ultra retained immutable resident diagnostic byte authority")
            for key, matrix in matrices.items(): self.matrices[key] = _pin(matrix)
            self.controls = {key: value.tobytes() for key, value in controls.items()}

    def inventory(self):
        return {"format": FORMAT, "version": VERSION, "scope": self.scope,
            "matrixCount": len(self.matrices), "neuronalControlArrays": len(self.controls),
            "legacyTensorGetterUsed": False, "floatingWeightMaster": False}

    def delta_norm(self):
        with self._boundary() as closure:
            matrices, controls = _current(closure)
            if set(self.matrices) - set(matrices) or set(self.controls) - set(controls):
                raise UltraDiagnosticError("Ultra diagnostic scope lost an original learned owner")
            scratch = self.resources.acquire(256 * 1024, "Ultra bounded packed26 net-delta numeric tiles")
            try:
                total = 0
                for key, matrix in matrices.items(): total += matrix_square(self.matrices.get(key), matrix, include_state=self.include_state)
                for key, values in controls.items():
                    current = memoryview(values).cast("B")
                    previous = self.controls.get(key)
                    if previous is not None and len(current) != len(previous):
                        raise UltraDiagnosticError("Ultra neuronal control geometry changed")
                    for start in range(0, len(current), 4096):
                        now = np.frombuffer(current[start:start + 4096], dtype=np.int8).astype(np.int64)
                        old = np.zeros(len(now), dtype=np.int64) if previous is None else np.frombuffer(previous[start:start + len(now)], dtype=np.int8).astype(np.int64)
                        delta = now - old; total += int((delta * delta).sum(dtype=np.int64))
                return math.sqrt(total)
            finally: self._release(scratch)

    def restore(self):
        raise UltraDiagnosticError("a read-only Ultra net-delta journal is not a rollback; use the actual joint native neural/slow snapshot")

    def export_resume_state(self, destination, *, binding_id):
        with self._lock:
            if self.closed or self._closing or self._busy: raise RuntimeError("Ultra diagnostic export is closed or active")
            self.retry_cleanup(); self._busy = True
            try: return self._export_resume_state(destination, binding_id=binding_id)
            finally: self._busy = False

    def _export_resume_state(self, destination, *, binding_id):
        if type(binding_id) is not str or len(binding_id) != 64 or any(c not in "0123456789abcdef" for c in binding_id):
            raise UltraDiagnosticError("Ultra diagnostic resume binding is invalid")
        destination = Path(destination)
        if destination.exists() or destination.is_symlink(): raise FileExistsError("Ultra diagnostic destination already exists")
        destination.mkdir(mode=0o700)
        scope = self.pool.owner_scope if self.pool is not None else "ultra-diagnostic:" + hashlib.sha256(binding_id.encode()).hexdigest()
        reserve = None if self.resource_policy is None else self.resource_policy.reserve_spill
        store = UltraStateStore(destination / "state", scope, metadata_budget_bytes=8 * 1024 * 1024,
            payload_budget_bytes=_MAX, reserve=self._reserve,
            reserve_spill=reserve)
        snapshots, pointer = [], None
        try:
            with self._lock:
                if self.closed or self._closing: raise RuntimeError("Ultra diagnostic export is closed or active")
                state = {"format": FORMAT, "version": VERSION, "scope": self.scope,
                    "rootNames": tuple(name for name, _root in self.roots), "matrices": [], "controls": tuple(self.controls.items())}
                for key, matrix in self.matrices.items():
                    snapshot = matrix.snapshot() if type(matrix) is UltraPagedConnectionMatrix else _stream_matrix(matrix, store.chunk_bytes)
                    snapshots.append(snapshot); state["matrices"].append((key, snapshot))
                state["matrices"] = tuple(state["matrices"])
                pointer = store.save(_stream_paged_leaves(state, store.chunk_bytes), 0)
            # Closed immutable inventory: no recursive glob or unrelated files.
            files = {}
            generation = store.root / pointer.generation
            paths = [store.root / "OWNER.json", store.root / "LOCK", store.root / "CURRENT",
                generation / "generation.json", generation / "manifest.json"]
            manifest = store.load(pointer, lazy=True)  # verifies every baseline blob before authorizing export
            del manifest
            raw_manifest = json.loads((generation / "manifest.json").read_text())
            paths.extend(generation / "blobs" / (blob["sha256"] + ".bin") for blob in raw_manifest["blobs"])
            from .execution_state_codec import file_digest
            for path in paths: files[path.relative_to(destination).as_posix()] = {"sha256": file_digest(path), "bytes": path.stat().st_size}
            body = {"format": FORMAT, "version": VERSION, "bindingId": binding_id,
                "pointer": pointer.record(), "scope": self.scope, "files": files}
            data = canonical(body)
            lease = None if reserve is None else reserve(len(data) + 65536, "Ultra diagnostic resume manifest")
            try:
                if lease is not None: lease.bind_path(destination / "manifest.json")
                with (destination / "manifest.json").open("xb") as handle:
                    handle.write(data); handle.flush(); __import__("os").fsync(handle.fileno())
                if lease is not None: lease.commit(path=destination / "manifest.json")
            finally:
                if lease is not None: self._retain(lease)
            return {"format": FORMAT, "version": VERSION, "bindingId": binding_id,
                "manifestSha256": hashlib.sha256(data).hexdigest(), "ownerCount": len(self.matrices) + len(self.controls),
                "bytes": len(data) + sum(value["bytes"] for value in files.values())}
        finally:
            for snapshot in snapshots: release_snapshot_readers(snapshot)
            store.close()

    @classmethod
    def from_resume_state(cls, roots, source, *, binding_id, expected_manifest_sha256, directory,
                          reserve_ram, reserve_disk, resource_policy=None, _inherited_binding=None):
        wrapper, _modules = _roots(tuple(module for _name, module in roots))
        closure = _inspect(wrapper)
        learned = (*closure.projections, *closure.recurrences, *closure.cortical)
        resources = ResourceHooks(resource_policy.reserve_ram) if resource_policy is not None else learned[0].resources
        @contextmanager
        def admitted(size, label):
            lease = resources.acquire(size, label)
            try: yield
            finally:
                try: lease.release()
                except BaseException as error: error.retirement_owner = lease; raise
        with verified_resume_source(source, binding_id=binding_id,
                expected_manifest_sha256=expected_manifest_sha256, reserve=admitted) as (body, _store, state):
            result = cls(roots, directory=directory, reserve_ram=reserve_ram, reserve_disk=reserve_disk,
                include_state=body["scope"].get("includeResistance", False), resource_policy=resource_policy,
                _restored=state, _inherited_binding=_inherited_binding)
            if result.scope != body["scope"]: result.close(); raise UltraDiagnosticError("Ultra restored diagnostic scope differs")
            return result

    def _restore_baseline(self, state, closure):
        if (type(state) is not dict or set(state) != {"format", "version", "scope", "rootNames", "matrices", "controls"}
                or state["format"] != FORMAT or state["version"] != VERSION
                or state["rootNames"] != tuple(name for name, _root in self.roots) or state["scope"] != self.scope):
            raise UltraDiagnosticError("Ultra diagnostic baseline root/encoding scope is invalid")
        matrices, controls = _current(closure)
        def byte_length(value):
            if type(value) is VerifiedBlob: return value.size
            if type(value) is bytes: return len(value)
            raise UltraDiagnosticError("Ultra diagnostic baseline contains a non-byte lane")
        metadata = 65536 + len(state["matrices"]) * 4096 + sum(byte_length(value) for _key, value in state["controls"]) * 4
        self._metadata = self.resources.acquire(metadata, "Ultra resumed native diagnostic baseline metadata")
        self._resident = self.resources.acquire(0, "Ultra resumed native diagnostic resident byte authority")
        for key, record in state["matrices"]:
            if key in self.matrices or key not in matrices: raise UltraDiagnosticError("Ultra diagnostic baseline has a foreign/duplicate owner")
            current = matrices[key]
            if record.get("format") == "omni-ultra-paged-connections":
                if type(current) is not UltraPagedConnectionMatrix: raise UltraDiagnosticError("Ultra diagnostic paging mode changed")
                value = UltraPagedConnectionMatrix.from_snapshot(current.pool, record)
            else:
                def length(value):
                    if type(value) is VerifiedBlob: return value.size
                    if type(value) is bytes: return len(value)
                    raise UltraDiagnosticError("resident diagnostic baseline contains a non-byte lane")
                size = sum(length(record[name]) for name in _ROLES) + sum(length(record["parallel"][name]) for name in ("endpoints", *_ROLES))
                lease = self.resources.acquire(size, "Ultra resumed immutable resident diagnostic authority")
                self._baseline_leases.append(lease)
                def materialize(item):
                    if type(item) is VerifiedBlob: return item.materialize(reserve=self.resources.reserve if isinstance(self.resources, ResourceHooks) else None)
                    if type(item) is dict: return {name: materialize(part) for name, part in item.items()}
                    return item
                candidate = materialize(record)
                value = UltraConnectionMatrix.from_snapshot(candidate)
            if value.shape != current.shape:
                _close(value); raise UltraDiagnosticError("Ultra diagnostic baseline matrix geometry changed")
            self.matrices[key] = value
        restored_controls = dict(state["controls"])
        if len(restored_controls) != len(state["controls"]) or set(restored_controls) - set(controls):
            raise UltraDiagnosticError("Ultra diagnostic baseline has foreign/duplicate neuronal controls")
        for key, raw in restored_controls.items():
            if byte_length(raw) != len(controls[key]): raise UltraDiagnosticError("Ultra neuronal baseline codes are invalid")
            if type(raw) is VerifiedBlob:
                raw = raw.materialize(reserve=self.resources.reserve if isinstance(self.resources, ResourceHooks) else None)
            if any(not -26 <= (value if value < 128 else value - 256) <= 26 for value in raw):
                raise UltraDiagnosticError("Ultra neuronal baseline contains a reserved signed26 code")
            self.controls[key] = raw

    def close(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot close active Ultra diagnostics")
            if self.closed: return
            self.retry_cleanup()
            self._closing = True
            for key in list(self.matrices):
                _close(self.matrices[key]); self.matrices.pop(key)
            self.controls.clear()
            while self._baseline_leases: self._retain(self._baseline_leases.pop())
            for name in ("_resident", "_metadata"):
                value = getattr(self, name)
                if value is not None: self._retain(value); setattr(self, name, None)
            self.retry_cleanup()
            self.roots, self.root, self.closed = (), None, True
