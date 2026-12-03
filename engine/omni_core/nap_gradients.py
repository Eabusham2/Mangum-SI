"""Actual selected native projection derivatives for explicit Nap trials.

This is not autograd.grad over named_parameters: native learned weights are
packed buffers/owners. Standard uses the existing raw collective derivative
journal, Ultra its real deferred owner transaction, and Basic its real full
root step with a selected write partition. Capture-only steps retire without
publication. Ordinary chat/training never enters this module.

The caller supplies its isolated candidate, actual existing native projections,
and source-grounded loss callback. No Nap/LoRA module or newly grown capacity
is required or created. This helper cannot certify that a loss uses development
rather than final evaluation data. Records bind the decoder's process-local
native generation identity and coordinate layout, NOT an archival whole-brain
checksum; GREATS comparisons refuse different source states. Separate bounded
selected-contact byte hashes attest whether an applied native step changed them.
Raw physical-projection derivatives are retained independently of the native
update rate. Independent parallel contacts contribute separate coordinates.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
import uuid
import weakref

import torch
from torch import nn


_GROUP = 128
_WINDOW = 1024 * 1024
_CAPTURE_ORIGINS = weakref.WeakKeyDictionary()


class _HashFanout:
    def __init__(self, *digests): self.digests = digests
    def update(self, value):
        for digest in self.digests: digest.update(value)


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Nap native gradient step cancelled")


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + " must be finite")
    return float(value)


class _Storage:
    """One RAM-first SQLite record with explicit selected-drive spill only."""
    def __init__(self, policy, directory, allowance, purpose):
        from .offload import NeuralStateResourcePause
        from .shared_resource_ledger import SharedQuotaPause
        self.policy, self.allowance = policy, allowance
        self.ram = self.spill = self.path = self.identity = self.database = None
        self.thread = threading.get_ident()
        self.closed = False
        self._sealed_file = None
        try:
            try:
                self.ram = policy.reserve_ram(allowance, purpose + " RAM journal")
                self.database_path = ":memory:"
                self.directory = Path(directory)
            except (NeuralStateResourcePause, SharedQuotaPause) as refusal:
                self.ram = policy.reserve_ram(_WINDOW, purpose + " bounded journal window")
                allocate = getattr(policy, "allocate_spill_file", None)
                self.spill = allocate(allowance, purpose, ".nap-gradient") if callable(allocate) else None
                if self.spill is None:
                    raise refusal
                self.path = Path(self.spill.path)
                descriptor = self.spill.open()
                try:
                    value = os.fstat(descriptor)
                    self.identity = (value.st_dev, value.st_ino)
                finally:
                    os.close(descriptor)
                self.database_path, self.directory = str(self.path), self.path.parent
        except BaseException:
            self.close()
            raise

    def connect(self):
        if self.database is not None:
            raise RuntimeError("Nap derivative journal is already open")
        self.check()
        self.database = sqlite3.connect(self.database_path)
        self.database.execute("PRAGMA journal_mode=MEMORY")
        self.database.execute("PRAGMA temp_store=MEMORY")
        self.database.execute("PRAGMA mmap_size=0")
        self.database.execute("PRAGMA cache_size=-256")
        return self.database

    def check(self, *, ram_bytes=0, disk_bytes=0):
        if self.closed or self.thread != threading.get_ident():
            raise RuntimeError("Nap derivative storage lost its owning thread/lifetime")
        if ram_bytes > (self.allowance if self.path is None else _WINDOW) or disk_bytes > self.allowance:
            raise RuntimeError("Nap derivative tile exceeds its admitted journal window")
        if self.path is not None:
            value = self.path.stat(follow_symlinks=False)
            if self.path.is_symlink() or (value.st_dev, value.st_ino) != self.identity:
                raise RuntimeError("Nap derivative journal file identity changed")
            if value.st_size > self.allowance or not self.spill.owns_path(self.path):
                raise RuntimeError("Nap derivative journal exceeded or lost its selected-drive grant")
            if self._sealed_file is not None and self._sealed_file != (value.st_size, value.st_mtime_ns, value.st_ctime_ns):
                raise RuntimeError("Nap completed derivative journal changed")

    def retained(self):
        self.check()
        if self.spill is not None:
            physical = self.path.stat().st_size
            self.spill.commit(path=self.path, promised_bytes=max(0, self.allowance - physical), retain_open_backing=True)
            value = self.path.stat(follow_symlinks=False)
            self._sealed_file = value.st_size, value.st_mtime_ns, value.st_ctime_ns

    def close(self):
        if self.closed:
            return
        if self.database is not None:
            self.database.close()
            self.database = None
        if self.path is not None and self.path.exists():
            self.check()
            self.path.unlink()
        if self.spill is not None:
            self.spill.backing_closed()
            self.spill = None
        if self.ram is not None:
            self.ram.release()
            self.ram = None
        self.closed = True


class NapGradientRecord:
    """Owned finite derivative groups, not learned model state or a receipt."""
    def __init__(self, policy, directory, schema, source_sha256, allowance, *, selected_owners=()):
        self._schema, self._source = tuple(schema), source_sha256
        self._selected_owners = tuple(selected_owners)
        self._storage = _Storage(policy, directory, allowance, "Nap retained native derivatives")
        self._shapes = {(name, stream): count for name, stream, count in schema}
        self.loss, self.terms, self.applied, self._sealed = 0., 0, False, False
        self.before_selected_sha256 = self.after_selected_sha256 = ""
        self.changed = False
        try:
            self._db = self._storage.connect()
            self._db.execute("CREATE TABLE gradients (owner TEXT, stream TEXT, group_id INTEGER, size INTEGER, value BLOB, "
                "PRIMARY KEY(owner,stream,group_id)) WITHOUT ROWID")
        except BaseException:
            self.close()
            raise

    @property
    def source_sha256(self): return self._source

    @property
    def schema(self): return self._schema

    @property
    def selected_owners(self):
        """Fresh receipt values; never a mutable grant to native ownership."""
        return tuple({"name": name, "shape": [rows, columns], "bias": bias, "family": family}
            for name, rows, columns, bias, family in self._selected_owners)

    def _add(self, name, stream, start, values):
        self._storage.check()
        count = self._shapes.get((name, stream))
        if self._sealed or count is None or type(start) is not int or start < 0:
            raise ValueError("Nap derivative has a foreign or closed coordinate source")
        if (type(values) is not torch.Tensor or values.layout != torch.strided or values.ndim != 1
                or not values.is_floating_point() or values.numel() < 1 or start + values.numel() > count):
            raise ValueError("Nap derivative tile has invalid finite-vector geometry")
        for offset in range(0, values.numel(), _GROUP):
            # A source tile may begin in the middle of a canonical group.
            cursor = start + offset
            # Handle arbitrary source alignment without dropping a partial tail.
            while cursor < min(start + offset + _GROUP, start + values.numel()):
                group = cursor // _GROUP
                end = min(start + offset + _GROUP, start + values.numel(), (group + 1) * _GROUP)
                size = min(_GROUP, count - group * _GROUP)
                raw = self._db.execute("SELECT size,value FROM gradients WHERE owner=? AND stream=? AND group_id=?",
                    (name, stream, group)).fetchone()
                data = torch.zeros(size, dtype=torch.float64) if raw is None else torch.frombuffer(bytearray(raw[1]), dtype=torch.float64)
                if raw is not None and (raw[0] != size or len(raw[1]) != size * 8):
                    raise RuntimeError("Nap derivative record geometry changed")
                incoming = values[cursor - start:end - start].detach().to(device="cpu", dtype=torch.float64)
                if not bool(torch.isfinite(incoming).all()):
                    raise ValueError("Nap native derivative is nonfinite")
                data[cursor - group * _GROUP:end - group * _GROUP].add_(incoming)
                if not bool(torch.isfinite(data).all()):
                    raise ValueError("Nap accumulated derivative is nonfinite")
                self._db.execute("INSERT OR REPLACE INTO gradients VALUES(?,?,?,?,?)",
                    (name, stream, group, size, data.numpy().tobytes()))
                cursor = end

    def _point(self, name, stream, position):
        self._storage.check()
        row = self._db.execute("SELECT size,value FROM gradients WHERE owner=? AND stream=? AND group_id=?",
            (name, stream, position // _GROUP)).fetchone()
        return 0. if row is None else float(torch.frombuffer(bytearray(row[1]), dtype=torch.float64)[position % _GROUP])

    def _seal(self, *, loss, terms, applied):
        self.loss, self.terms, self.applied = loss, terms, applied
        self._db.commit()
        self._storage.retained()
        self._sealed = True
        return self

    def tiles(self):
        self._storage.check()
        if not self._sealed:
            raise RuntimeError("Nap derivative record is not complete")
        cursor = None
        while True:
            self._storage.check()
            query = "SELECT owner,stream,group_id,size,value FROM gradients"
            row = self._db.execute(query + (" ORDER BY owner,stream,group_id LIMIT 1" if cursor is None else
                " WHERE (owner,stream,group_id)>(?,?,?) ORDER BY owner,stream,group_id LIMIT 1"),
                () if cursor is None else cursor).fetchone()
            if row is None:
                return
            name, stream, group, count, payload = row
            expected = min(_GROUP, self._shapes[(name, stream)] - group * _GROUP)
            if count != expected or not 1 <= count <= _GROUP or len(payload) != count * 8:
                raise RuntimeError("Nap native derivative record was altered")
            values = torch.frombuffer(bytearray(payload), dtype=torch.float64)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("Nap retained derivative is nonfinite")
            yield name, stream, group * _GROUP, values
            cursor = name, stream, group

    def dot(self, other, *, cancelled=None):
        if (type(other) is not NapGradientRecord or self._schema != other._schema or self._source != other._source):
            raise ValueError("Nap gradient comparison requires identical actual source weights and coordinates")
        self._storage.check(); other._storage.check()
        if not self._sealed or not other._sealed:
            raise RuntimeError("Nap gradient comparison needs completed captures")
        total = 0.
        for name, stream, start, values in self.tiles():
            _check(cancelled); other._storage.check()
            row = other._db.execute("SELECT size,value FROM gradients WHERE owner=? AND stream=? AND group_id=?",
                (name, stream, start // _GROUP)).fetchone()
            if row is None:
                continue
            if row[0] != values.numel() or len(row[1]) != values.numel() * 8:
                raise RuntimeError("Nap paired gradient coordinates changed")
            right = torch.frombuffer(bytearray(row[1]), dtype=torch.float64)
            term = float(torch.dot(values, right))
            total = math.fsum((total, _finite(term, "Nap gradient inner product")))
            _finite(total, "Nap accumulated gradient inner product")
        return total

    def close(self):
        self._storage.close()
        _CAPTURE_ORIGINS.pop(self, None)

    def __enter__(self): self._storage.check(); return self

    def __exit__(self, *_): self.close()


def _inventory(brain, projections):
    from .mini_native_linear import MiniNativeLinear
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector
    if projections and all(type(value) in (MiniNativeLinear, MiniPagedProjection, MiniPagedVector) for value in projections):
        from .mini_nap_recycling import mini_nap_inventory
        return mini_nap_inventory(brain, projections)
    from .model import PackedAdaptiveBitLinear
    from .ultra_torch import UltraPackedEmbedding, UltraPackedLinear, UltraTorchMatrixOwner
    from .basic_packed_owner import BasicPackedOwner
    if type(projections) is not tuple or not projections:
        raise ValueError("Nap needs an explicit tuple of actual native projections")
    roots = tuple(brain._trainable_modules())
    if not roots or any(not isinstance(root, nn.Module) for root in roots):
        raise ValueError("Nap needs its actual same-brain module roots")
    modules, paths = {}, {}
    for root_index, root in enumerate(roots):
        for path, module in root.named_modules():
            modules[id(module)] = module
            paths.setdefault(id(module), str(root_index) + "." + path)
    entries, family, seen, schema, parallels = [], None, set(), [], []
    for projection in projections:
        if id(projection) not in modules:
            raise ValueError("Nap projection is not an actual member of this brain")
        kind = ("standard" if type(projection) is PackedAdaptiveBitLinear else "basic" if type(projection) is BasicPackedOwner
            else "ultra" if type(projection) in (UltraPackedEmbedding, UltraPackedLinear, UltraTorchMatrixOwner) else None)
        if kind is None or family is not None and kind != family:
            raise ValueError("Nap projections cannot mix or invent native authority families")
        family = kind
        owner = projection.owner if type(projection) in (UltraPackedEmbedding, UltraPackedLinear) else projection
        if id(owner) in seen:
            raise ValueError("Nap selected projections alias the same native authority")
        seen.add(id(owner))
        if kind == "ultra":
            from .ultra_connected_ownership import encoded_identity, scope_for_roots
            name = encoded_identity(scope_for_roots(roots), owner)
        else:
            name = paths[id(owner)]
        if kind == "standard":
            rows, columns, bias = owner.out_features, owner.in_features, owner.has_bias
            for is_bias in (False, True):
                for key, row, column, _sign, _state in owner.iter_parallel_connection_records(bias=is_bias):
                    stream = "parallel-bias:" if is_bias else "parallel-weight:"
                    schema.append((name, stream + str(key), 1))
                    parallels.append((name, stream + str(key), "bias" if is_bias else "weight",
                        column if is_bias else row * columns + column))
        elif kind == "ultra":
            rows, columns, bias = owner.matrix.rows, owner.matrix.columns, owner.bias_matrix is not None
            for field, matrix in (("weight", owner.matrix), ("bias", owner.bias_matrix)):
                if matrix is not None:
                    for contact in matrix.parallel.iter_contacts():
                        stream = "parallel-" + field + ":" + str(contact.contact_id)
                        schema.append((name, stream, 1))
                        parallels.append((name, stream, field, contact.row * matrix.columns + contact.column))
        else:
            rows, columns, bias = owner.layout.rows, owner.layout.columns, owner.layout.bias_stream is not None
        schema.append((name, "weight", rows * columns))
        if bias: schema.append((name, "bias", rows))
        entries.append((name, owner, rows, columns, bias))
    if len({(name, stream) for name, stream, _ in schema}) != len(schema):
        raise ValueError("Nap selected native coordinates have duplicate stable names")
    return roots, tuple(modules.values()), family, tuple(entries), tuple(sorted(schema)), tuple(parallels)


@contextmanager
def _training_modes(modules, entries):
    from .ultra_torch import UltraPackedEmbedding, UltraPackedLinear, UltraTorchMatrixOwner
    from .basic_packed_owner import BasicPackedOwner
    selected = {id(child) for _, owner, *_ in entries for child in owner.modules()}
    modes = tuple((module, module.training) for module in modules)
    parameters = {id(parameter): (parameter, parameter.requires_grad) for module in modules for parameter in module.parameters(recurse=False)}
    def set_mode(module, training):
        if type(module) is UltraTorchMatrixOwner:
            module.train(training)
        elif type(module) is BasicPackedOwner:
            if training:
                raise ValueError("Basic learning must use its native step, not a training flag")
            module.train(False)
        else:
            # Set each explicitly inventoried module once; recursive .train()
            # on a container must not turn a Basic read-only owner train=True.
            module.training = training
    try:
        for module, _ in modes: set_mode(module, False)
        for parameter, _ in parameters.values(): parameter.requires_grad_(False)
        for module, _ in modes:
            if type(module) is not BasicPackedOwner and (id(module) in selected
                    or type(module) in (UltraPackedEmbedding, UltraPackedLinear) and id(module.owner) in selected):
                set_mode(module, True)
        yield
    finally:
        for parameter, required in parameters.values(): parameter.requires_grad_(required)
        for module, training in modes: set_mode(module, training)


def _backward(loss_fn, cancelled):
    value = loss_fn()
    try:
        source = iter((value,)) if isinstance(value, torch.Tensor) else iter(value)
    except TypeError as error:
        raise ValueError("Nap loss callback must return a Tensor or scalar-term iterator") from error
    value = None
    total, terms = 0., 0
    sentinel = object()
    try:
        while True:
            _check(cancelled)
            term = next(source, sentinel)
            if term is sentinel:
                break
            _check(cancelled)
            if (type(term) is not torch.Tensor or term.ndim != 0 or not term.is_floating_point()
                    or not term.requires_grad or not bool(torch.isfinite(term))):
                raise ValueError("Nap loss callback must supply finite differentiable scalar terms")
            observed = float(term.detach().item())
            term.backward()
            total = math.fsum((total, observed))
            _finite(total, "Nap total loss")
            terms += 1
            del term
        if not terms:
            raise ValueError("Nap loss callback supplied no actual objective")
    finally:
        close = getattr(source, "close", None)
        if callable(close): close()
    return total, terms


def _standard(brain, entries, loss_fn, record, apply, rate, cancelled):
    from .model import _apply_packed_gradient_rows
    from .packed_collective import PackedCollectiveController
    from .packed_collective_hooks import current_packed_derivative_sink, packed_derivative_sink
    if current_packed_derivative_sink() is not None:
        raise RuntimeError("Nap cannot replace another live packed derivative transaction")
    owners = {name: owner for name, owner, *_ in entries}
    if any(owner.online_learning_rate <= 0 for owner in owners.values()):
        raise ValueError("Nap Standard selected owners require a positive native rate")
    costs = sum(rows * columns + (rows if bias else 0) for _, _, rows, columns, bias in entries)
    storage = _Storage(brain.resource_policy, brain._live_paging_cache_directory, _WINDOW + costs * 96,
        "Nap Standard native collective")
    controller = None
    def apply_rows(packed, width, row_start, gradient, _recorded_rate, *args, **kwargs):
        # A raw derivative is independent of the update rate. Supply the
        # requested rate only at genuine publication, without changing native
        # control buffers (or their generation versions) during capture.
        return _apply_packed_gradient_rows(packed, width, row_start, gradient, rate, *args, **kwargs)
    try:
        device = next(iter(owners.values()))._packed_forward_weight.device
        context = SimpleNamespace(device=device, distributed=False, world_size=1, rank=0, is_rank_zero=True, backend="local")
        controller = PackedCollectiveController(owners, context, storage.directory, apply_rows,
            reserve=storage.check, database_path=storage.database_path, journal_mode="MEMORY")
        controller.begin("nap-" + uuid.uuid4().hex)
        with packed_derivative_sink(controller):
            loss, terms = _backward(loss_fn, cancelled)
        if not controller.database.execute("SELECT COUNT(*) FROM derivatives").fetchone()[0]:
            raise ValueError("Nap loss produced no actual selected native derivatives")
        for name, role, row, width, rows, payload in controller.database.execute(
                "SELECT owner,role,row_start,width,rows,gradient FROM derivatives ORDER BY owner,role,row_start"):
            _check(cancelled)
            gradient = torch.frombuffer(bytearray(payload), dtype=torch.float32)
            if gradient.numel() != width * rows:
                raise RuntimeError("Nap Standard native derivative geometry changed")
            record._add(name, role, row * width, gradient)
        if controller.database.execute("SELECT COUNT(*) FROM column_derivatives").fetchone()[0]:
            raise RuntimeError("Nap linear capture received an unsupported column-table derivative")
        _check(cancelled)
        if apply:
            controller.commit()
            record.applied = True
        else: controller.finalize()
        return loss, terms
    except BaseException:
        if controller is not None and controller.step_id: controller.rollback()
        raise
    finally:
        if controller is not None: controller.close()
        # Controller owns SQLite and removes its file; storage still retires
        # the exact admitted quota/window rather than deleting another path.
        storage.close()


def _rescale_ultra_derivatives(step, rate, cancelled):
    """Apply an operation rate without rewriting distinct native defaults.

    Raw GREATS derivatives were already retained. Reuse the real transaction's
    admitted staging grids for publication, including paged grids; no dense
    parameter mirror or learned/control mutation is introduced.
    """
    from .ultra_native_learning import _gradient_tiles
    from .ultra_paged_gradients import UltraPagedGradientGrid
    step.phase = "scaling-for-publication"
    try:
        for entry in step.entries:
            _check(cancelled)
            step._check(entry)
            if not entry.calls:
                continue
            factor = _finite(rate / entry.owner.learning_rate, "Nap Ultra owner rate scale")
            if factor == 1.:
                continue
            for field, staging_field in (("weight", "staging_weight"), ("bias", "staging_bias")):
                source, target = getattr(entry, field), getattr(entry, staging_field)
                if source is None or field == "bias" and not entry.bias_used:
                    continue
                target.clear() if isinstance(target, UltraPagedGradientGrid) else target.zero_()
                def tiles(source=source):
                    for row, column, tile in _gradient_tiles(source, factor):
                        _check(cancelled)
                        yield row, column, tile
                step._collect_stream(target, tiles())
                step._check(entry)
                setattr(entry, field, target)
                setattr(entry, staging_field, source)
        if step.failed:
            raise RuntimeError("Nap Ultra derivative rescaling was reentered")
    finally:
        step.phase = "collecting"


def _ultra(brain, entries, loss_fn, record, apply, rate, cancelled):
    from .ultra_native_learning import _DeferredStep, _gradient_tiles, _owners
    owners = tuple(owner for _, owner, *_ in entries)
    registered = {id(owner) for owner in _owners(tuple(brain._trainable_modules()))}
    if any(id(owner) not in registered for owner in owners):
        raise ValueError("Nap Ultra selected contacts are missing from the actual native registry")
    rates = {owner.learning_rate for owner in owners}
    if any(value <= 0 for value in rates):
        raise ValueError("Nap Ultra selected owners require positive native rates")
    step = _DeferredStep(owners, sum(owner.logical_ternary_parameter_count for owner in owners)).begin()
    names = {id(owner): name for name, owner, *_ in entries}
    try:
        loss, terms = _backward(loss_fn, cancelled)
        if not any(entry.calls for entry in step.entries):
            raise ValueError("Nap loss produced no actual selected native derivatives")
        for entry in step.entries:
            if not entry.calls:
                continue
            for field, grid, width in (("weight", entry.weight, entry.owner.matrix.columns),
                    ("bias", entry.bias if entry.bias_used else None, entry.owner.matrix.rows)):
                if grid is None: continue
                for row, column, tile in _gradient_tiles(grid):
                    _check(cancelled)
                    for offset in range(tile.shape[0]):
                        record._add(names[id(entry.owner)], field, (row + offset) * width + column, tile[offset])
        _check(cancelled)
        if apply:
            if len(rates) == 1:
                step.gradient_scale = rate / next(iter(rates))
                _finite(step.gradient_scale, "Nap Ultra native rate scale")
            else:
                _rescale_ultra_derivatives(step, rate, cancelled)
            step.commit()
            record.applied = True
        else:
            step.finish_without_update()
        return loss, terms
    except BaseException:
        if not step.committed and step.phase != "finished": step.discard()
        raise


def _basic(brain, roots, entries, loss_fn, record, apply, rate, cancelled):
    from .basic_learning import basic_packed_online_step
    owners = tuple(owner for _, owner, *_ in entries)
    names = {id(owner): name for name, owner, *_ in entries}
    with basic_packed_online_step(roots, learning_rate=rate, capture_only=not apply) as step:
        step.freeze_parameters_except(owners)
        loss, terms = _backward(loss_fn, cancelled)
        if not step.controller.database.execute("SELECT COUNT(*) FROM basic_derivatives").fetchone()[0]:
            raise ValueError("Nap loss produced no actual selected native derivatives")
        for owner, stream, group, values in step.controller.basic_groups.gradients():
            _check(cancelled)
            if id(owner) not in names:
                raise RuntimeError("Nap Basic collector contains a frozen/foreign derivative")
            record._add(names[id(owner)], "weight" if stream == "weights" else "bias", group * 128, values)
        _check(cancelled)
    record.applied = apply
    return loss, terms


def _selected_sha256(brain, family, entries, cancelled, *, _owner_sha256=None):
    """Hash only the genuine selected learned contacts in bounded windows."""
    if family == "mini":
        from .mini_nap_recycling import mini_selected_checksum
        return mini_selected_checksum(entries, cancelled, _owner_sha256)
    aggregate = hashlib.sha256(b"omni-nap-selected-native-contacts-v1\0")
    with brain.resource_policy.reserve_ram(_WINDOW * 3, "Nap selected native contact fingerprint"):
        for name, owner, rows, columns, bias in entries:
            owner_digest = hashlib.sha256(b"omni-nap-selected-native-contacts-v1\0")
            digest = _HashFanout(aggregate, owner_digest)
            _check(cancelled)
            digest.update(json.dumps((family, name, rows, columns, bias), separators=(",", ":")).encode())
            if family == "standard":
                with owner._packed_residency_scope(owner._packed_forward_weight.device):
                    for value in owner.authoritative_packed_tensors():
                        if value.dtype != torch.uint8 or not value.is_contiguous():
                            raise ValueError("Nap selected packed authority must expose contiguous native bytes")
                        digest.update(json.dumps(tuple(value.shape)).encode())
                        flat = value.detach().view(-1)
                        for start in range(0, flat.numel(), _WINDOW):
                            _check(cancelled)
                            digest.update(flat[start:start + _WINDOW].to(device="cpu").numpy().tobytes())
                    for is_bias in (False, True):
                        digest.update(b"bias-parallel\0" if is_bias else b"weight-parallel\0")
                        for contact in owner.iter_parallel_connection_records(bias=is_bias):
                            _check(cancelled)
                            digest.update(json.dumps(contact, separators=(",", ":")).encode())
            elif family == "ultra":
                from .ultra_native_fingerprint import _matrix_records
                with owner._lock:
                    owner._open()
                    if owner._mutation_phase is not None or owner.pending_retirements:
                        raise ValueError("Nap selected Ultra fingerprint requires quiescent native owners")
                    with owner._mutation("nap-selected-contact-fingerprint"):
                        before = owner.generation_signature()
                        for matrix in (owner.matrix, owner.bias_matrix):
                            digest.update(b"none\0" if matrix is None else b"matrix\0")
                            if matrix is not None:
                                for payload in _matrix_records(matrix):
                                    view = memoryview(payload)
                                    for start in range(0, len(view), _WINDOW):
                                        _check(cancelled)
                                        digest.update(view[start:start + _WINDOW])
                        if owner.generation_signature() != before:
                            raise RuntimeError("Nap selected Ultra contacts changed while fingerprinting")
            else:
                from .basic_packed_owner import READ_WINDOW_BYTES
                pin = owner._pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=owner._policy)
                try:
                    with owner._pager._lock, owner._claim_lock:
                        pin.require()
                        if owner._phase != "idle" or owner._active_source is not None or owner._active_update is not None:
                            raise RuntimeError("Nap Basic fingerprint requires the actual idle owner")
                        state = owner._canonical_state
                        observed = []
                        for field, value in owner._canonical():
                            digest.update(field.encode())
                            size = value.numel() * value.element_size()
                            digest.update(str(size).encode())
                            stream = hashlib.sha256()
                            for start in range(0, size, READ_WINDOW_BYTES):
                                _check(cancelled)
                                block = owner._read_bytes(value, start, min(READ_WINDOW_BYTES, size - start))
                                digest.update(block)
                                stream.update(block)
                            observed.append((field, stream.digest()))
                        pin.require()
                        if owner._canonical_state is not state or tuple(observed) != state[1]:
                            raise ValueError("Nap Basic selected learned source integrity changed")
                finally:
                    pin.close()
            if _owner_sha256 is not None:
                _owner_sha256[name] = owner_digest.hexdigest()
    return aggregate.hexdigest()


def _record_sha256(record, cancelled=None):
    digest = hashlib.sha256(json.dumps((record.schema, record.source_sha256, record.loss, record.terms),
        separators=(",", ":"), allow_nan=False).encode())
    for name, stream, start, values in record.tiles():
        _check(cancelled)
        digest.update(json.dumps((name, stream, start), separators=(",", ":")).encode())
        digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def _local_controls(family, entries):
    """Group-local compute/update controls, independent of other groups."""
    rows = []
    for name, owner, *_ in entries:
        if family == "ultra":
            # Training flags are deliberately temporary native write policy;
            # the same exact group source remains valid inside that writer.
            value = owner.generation_signature()[:-1]
        elif family == "basic":
            value = (id(owner._canonical_state), owner.mutation_epoch, id(owner.layout), id(owner._policy))
        else:
            with owner._packed_residency_scope(owner._packed_forward_weight.device):
                resistance = hashlib.sha256()
                for field in ("_row_stability", "_bias_row_stability"):
                    tensor = getattr(owner, field, None)
                    if tensor is not None:
                        flat = tensor.detach().view(-1)
                        for offset in range(0, flat.numel(), _WINDOW):
                            resistance.update(flat[offset:offset + _WINDOW].cpu().numpy().tobytes())
                value = (float(owner._packed_forward_scale.item()), owner.online_learning_rate,
                    float(owner._packed_stability_strength), resistance.hexdigest())
        rows.append((name, value))
    return tuple(rows)


def _require_issued_capture(record, brain, cancelled=None):
    """Only genuine successful dry native calls issue reusable derivatives."""
    origin = _CAPTURE_ORIGINS.get(record) if type(record) is NapGradientRecord else None
    if (origin is None or origin[0] is not brain or origin[1] != threading.get_ident()
            or record.applied or record.changed or record._db is not origin[2]
            or (record.schema, record.source_sha256, record.before_selected_sha256,
                record.after_selected_sha256, record.loss, record.terms) != origin[3]
            or _record_sha256(record, cancelled) != origin[6]):
        raise ValueError("Nap delayed learning requires an unchanged live issued native capture")
    record._storage.check()
    return origin


def nap_gradient_step(brain, projections, loss_fn, *, apply, learning_rate, cancelled=None):
    """Capture actual existing native gradients; optionally update only them.

    loss_fn returns one scalar Tensor or a finite iterator of already-weighted
    scalar terms. Each graph is backpropagated/freed before the next term while
    the SAME collector keeps all forward contacts unchanged. The returned
    record must be closed; its storage remains charged until that happens.
    No clipping, loss normalization, extra sample cap or global RNG draw is
    introduced. Native runtime ownership and Stop remain authoritative.
    """
    from .mini_native_linear import MiniNativeLinear
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector
    if projections and all(type(value) in (MiniNativeLinear, MiniPagedProjection, MiniPagedVector) for value in projections):
        from .mini_nap_recycling import mini_nap_gradient_step
        return mini_nap_gradient_step(brain, projections, loss_fn, apply=apply, learning_rate=learning_rate, cancelled=cancelled)
    if type(apply) is not bool or not callable(loss_fn) or cancelled is not None and not callable(cancelled):
        raise ValueError("Nap gradient step needs explicit apply/loss/cancellation policies")
    rate = _finite(learning_rate, "Nap native learning rate")
    if rate <= 0:
        raise ValueError("Nap native learning rate must be positive")
    _check(cancelled)
    roots, modules, family, entries, schema, parallels = _inventory(brain, projections)
    from .nap_sampling import policy_source_identity
    source = policy_source_identity(brain)
    if type(source) is not str or len(source) != 64 or any(char not in "0123456789abcdef" for char in source):
        raise ValueError("Nap requires its actual native policy source identity")
    owner_hashes = {} if not apply else None
    before_selected = _selected_sha256(brain, family, entries, cancelled, _owner_sha256=owner_hashes)
    local_controls = _local_controls(family, entries) if not apply else None
    if policy_source_identity(brain) != source:
        raise RuntimeError("Nap gradient source changed before native capture")
    allowance = _WINDOW + sum((count + _GROUP - 1) // _GROUP * 4096 for _, _, count in schema)
    record = NapGradientRecord(brain.resource_policy, brain._live_paging_cache_directory, schema, source, allowance,
        selected_owners=tuple((name, rows, columns, bias, family) for name, _owner, rows, columns, bias in entries))
    record.before_selected_sha256 = before_selected
    from .parameter_diagnostics import native_parameter_read_only
    selected = {id(child) for _, owner, *_ in entries for child in owner.modules()}
    from .packed_connections import PackedContactPage
    selected_pools = tuple(owner.parallel_connections for _, owner, *_ in entries) if family == "standard" else ()
    def frozen(owner):
        if id(owner) in selected:
            return False
        # Saturation plasticity may create native contact pages inside the
        # SAME selected projection. Do not mistake those actual new pages for
        # an unselected model owner, nor allow arbitrary new module types.
        return not (type(owner) is PackedContactPage and
            any(any(page is owner for page in pool.pages.values()) for pool in selected_pools))
    try:
        with _training_modes(modules, entries), native_parameter_read_only(owner_predicate=frozen):
            if family == "standard": result = _standard(brain, entries, loss_fn, record, apply, rate, cancelled)
            elif family == "ultra": result = _ultra(brain, entries, loss_fn, record, apply, rate, cancelled)
            else: result = _basic(brain, roots, entries, loss_fn, record, apply, rate, cancelled)
        for name, stream, parent, position in parallels:
            record._add(name, stream, 0, torch.tensor([record._point(name, parent, position)], dtype=torch.float64))
        record.after_selected_sha256 = _selected_sha256(brain, family, entries, cancelled)
        record.changed = record.before_selected_sha256 != record.after_selected_sha256
        if not apply and (record.changed or policy_source_identity(brain) != source
                or _local_controls(family, entries) != local_controls):
            raise RuntimeError("Nap capture-only step changed its learned or native policy source")
        record._seal(loss=result[0], terms=result[1], applied=apply)
        if not apply:
            _CAPTURE_ORIGINS[record] = (brain, threading.get_ident(), record._db,
                (record.schema, record.source_sha256, record.before_selected_sha256,
                    record.after_selected_sha256, record.loss, record.terms),
                entries, tuple(sorted(owner_hashes.items())), _record_sha256(record, cancelled), object(),
                uuid.uuid4().hex, local_controls)
        return record
    except BaseException as error:
        if record.applied:
            error.nap_native_update_committed = True
        try:
            record.close()
        except BaseException as cleanup:
            cleanup.retirement_owner = record
            cleanup.operation_error = error
            cleanup.nap_native_update_committed = record.applied
            raise cleanup from error
        raise


__all__ = ["NapGradientRecord", "nap_gradient_step"]
