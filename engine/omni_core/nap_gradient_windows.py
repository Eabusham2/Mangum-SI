"""Operation-local delayed native gradients for explicit Nap timescales.

Only live derivative records issued by an actual dry native backward can enter
a window. A slow group's own contacts and controls must remain unchanged;
other groups may learn between observations. No model/layer, ordinary-learning
hook, persistent replay source, or user-supplied gradient grant is created.
At a due boundary the sum enters a fresh real native transaction, not a fake
forward or an invented adjoint trace. Final partial windows are the scheduler's
explicit responsibility; closing a window does not silently publish it.
"""
from __future__ import annotations

import hashlib
import math
import threading
from contextlib import contextmanager
from types import SimpleNamespace
import uuid

import torch

from . import nap_gradients as G


def _read(record, name, stream, start, count, *, dtype, cancelled):
    """One bounded contiguous slice of the real flat128 derivative journal."""
    record._storage.check()
    total = record._shapes.get((name, stream))
    if total is None or start < 0 or count < 1 or start + count > total:
        raise ValueError("Nap delayed derivative requested a foreign coordinate")
    if count * 16 + 4096 > G._WINDOW:
        raise ValueError("Nap native derivative transfer exceeds its admitted bounded window")
    result = torch.zeros(count, dtype=dtype)
    cursor = start
    while cursor < start + count:
        G._check(cancelled)
        group, end = cursor // G._GROUP, min(start + count, (cursor // G._GROUP + 1) * G._GROUP)
        row = record._db.execute("SELECT size,value FROM gradients WHERE owner=? AND stream=? AND group_id=?",
            (name, stream, group)).fetchone()
        if row is not None:
            expected = min(G._GROUP, total - group * G._GROUP)
            if row[0] != expected or len(row[1]) != expected * 8:
                raise RuntimeError("Nap delayed derivative group geometry changed")
            values = torch.frombuffer(bytearray(row[1]), dtype=torch.float64)
            result[cursor - start:end - start] = values[cursor - group * G._GROUP:end - group * G._GROUP].to(dtype)
        cursor = end
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Nap accumulated derivative exceeds the native finite dtype")
    return result


@contextmanager
def _standard_row(brain, record, name, stream, start, width, cancelled):
    """Native rows may be wide; only each transfer has a fixed window."""
    count = max(1, (G._WINDOW - 4096) // 16)
    with brain.resource_policy.reserve_ram(width * 4 + G._WINDOW + 4096,
            "Nap delayed Standard admitted full-row staging"):
        row = torch.empty(width, dtype=torch.float32)
        for offset in range(0, width, count):
            G._check(cancelled)
            take = min(count, width - offset)
            row[offset:offset + take] = _read(record, name, stream, start + offset, take,
                dtype=torch.float32, cancelled=cancelled)
        yield row.reshape(1, width)


def _standard_publish(brain, entries, record, rate, cancelled, verify_source):
    from .model import _apply_packed_gradient_rows
    from .packed_collective import PackedCollectiveController, ROW_BLOCK, CONTACT_BATCH
    from .packed_collective_hooks import current_packed_derivative_sink
    if current_packed_derivative_sink() is not None:
        raise RuntimeError("Nap delayed publication cannot borrow an active native derivative writer")
    owners = {name: owner for name, owner, *_ in entries}
    if any(owner.online_learning_rate <= 0 for owner in owners.values()):
        raise ValueError("Nap delayed Standard owners require positive native rates")
    costs = sum(rows * columns + (rows if bias else 0) for _, _, rows, columns, bias in entries)
    storage = G._Storage(brain.resource_policy, brain._live_paging_cache_directory,
        G._WINDOW + costs * 96, "Nap delayed Standard native collective")
    controller = None
    native_scratch = max(CONTACT_BATCH * 1024 * 3, 65536 + max(
        max(min(ROW_BLOCK, rows) * columns, rows if bias else 0)
        for _name, _owner, rows, columns, bias in entries) * 16)
    native_lease = None
    def reserve(*, ram_bytes=0, disk_bytes=0):
        if ram_bytes > native_scratch:
            raise RuntimeError("Nap native collective exceeded its admitted row geometry")
        storage.check(disk_bytes=disk_bytes)
    try:
        native_lease = brain.resource_policy.reserve_ram(native_scratch, "Nap delayed Standard native collective row buffers")
        device = next(iter(owners.values()))._packed_forward_weight.device
        context = SimpleNamespace(device=device, distributed=False, world_size=1, rank=0,
            is_rank_zero=True, backend="local")
        controller = PackedCollectiveController(owners, context, storage.directory, _apply_packed_gradient_rows,
            reserve=reserve, database_path=storage.database_path, journal_mode="MEMORY")
        controller.begin("nap-delayed-" + uuid.uuid4().hex)
        verify_source()
        for name, owner, rows, columns, bias in entries:
            with owner._packed_residency_scope(device):
                for stream, packed, height, width, stability in (
                        ("weight", owner._packed_forward_weight, rows, columns, owner._row_stability),
                        ("bias", owner._packed_forward_bias, 1 if bias else 0, rows, owner._bias_row_stability)):
                    for row in range(height):
                        G._check(cancelled)
                        with _standard_row(brain, record, name, stream, row * width, width, cancelled) as gradient:
                            controller.stage(owner, packed, width, row, gradient, rate,
                                owner._packed_forward_scale, stability, owner._packed_stability_strength)
        G._check(cancelled)
        verify_source()
        controller.commit()
        record.applied = True
    except BaseException:
        if controller is not None and controller.step_id:
            controller.rollback()
        raise
    finally:
        if controller is not None:
            controller.close()
        if native_lease is not None:
            native_lease.release()
        storage.close()


def _ultra_publish(brain, entries, record, rate, cancelled, verify_source):
    from .ultra_native_learning import _DeferredStep, _owners
    owners = tuple(owner for _name, owner, *_ in entries)
    registered = {id(owner) for owner in _owners(tuple(brain._trainable_modules()))}
    if any(id(owner) not in registered or owner.learning_rate <= 0 for owner in owners):
        raise ValueError("Nap delayed Ultra publication needs actual registered positive-rate owners")
    names = {id(owner): name for name, owner, *_ in entries}
    step = _DeferredStep(owners, sum(owner.logical_ternary_parameter_count for owner in owners)).begin()
    def tiles(name, stream, rows, columns):
        for row in range(rows):
            for column in range(0, columns, 256):
                G._check(cancelled)
                count = min(256, columns - column)
                yield row, column, _read(record, name, stream, row * columns + column, count,
                    dtype=torch.float64, cancelled=cancelled).reshape(1, count)
    try:
        verify_source()
        for entry in step.entries:
            G._check(cancelled)
            owner, name = entry.owner, names[id(entry.owner)]
            # This is an actual current-source native pin, separate from the
            # transaction's publication pin. Historical derivatives were
            # authenticated by the window; no causal forward is fabricated.
            snapshot = owner.capture_projection(pinned_activity_bytes=0)
            try:
                step.collect(entry, snapshot, tiles(name, "weight", owner.matrix.rows, owner.matrix.columns),
                    bias_tiles=tiles(name, "bias", 1, owner.matrix.rows) if owner.bias_matrix is not None else None)
            finally:
                snapshot.close()
        G._rescale_ultra_derivatives(step, rate, cancelled)
        G._check(cancelled)
        verify_source()
        step.commit()
        record.applied = True
    except BaseException:
        if step.committed:
            record.applied = True
        elif step.phase != "finished":
            step.discard()
        raise


def _basic_publish(brain, roots, entries, record, rate, cancelled, verify_source):
    from .basic_learning import basic_packed_online_step
    by_name = {name: owner for name, owner, *_ in entries}
    step = None
    try:
        with basic_packed_online_step(roots, learning_rate=rate) as step:
            step.freeze_parameters_except(tuple(by_name.values()))
            verify_source(native_basic_step=step)
            for name, stream, start, values in record.tiles():
                G._check(cancelled)
                if stream not in ("weight", "bias") or start % 128:
                    raise ValueError("Nap delayed Basic derivatives lost their native flat128 coordinates")
                native = values.to(torch.float32)
                if not bool(torch.isfinite(native).all()):
                    raise ValueError("Nap accumulated Basic derivative overflows F32")
                step.controller.basic_groups.stage_group(by_name[name],
                    "weights" if stream == "weight" else "bias", start // 128, native)
            G._check(cancelled)
            verify_source(native_basic_step=step)
        record.applied = True
    except BaseException:
        if step is not None and getattr(step, "_head", None) is not None:
            record.applied = True
        raise


class NapGradientWindow:
    """One same-brain group/window, with live native-capture-only admission."""
    def __init__(self, brain, projections, *, learning_rate, cancelled=None):
        self._brain, self._projections = brain, projections
        self._rate = G._finite(learning_rate, "Nap delayed native learning rate")
        if self._rate <= 0 or cancelled is not None and not callable(cancelled):
            raise ValueError("Nap delayed learning requires a positive rate and callable Stop")
        self._cancelled, self._thread = cancelled, threading.get_ident()
        roots, modules, family, entries, schema, _parallels = G._inventory(brain, projections)
        self._family, self._entries, self._schema = family, entries, schema
        self._owner_hashes = {}
        self._before = G._selected_sha256(brain, family, entries, cancelled, _owner_sha256=self._owner_hashes)
        self._controls = G._local_controls(family, entries)
        self._seen, self._metadata = set(), []
        self._source_chain = hashlib.sha256(b"omni-nap-issued-observation-chain-v1\0").hexdigest()
        self._observations, self._terms, self._loss = 0, 0, 0.
        self._sealed = self._published = self._closed = False
        allowance = G._WINDOW + sum((count + G._GROUP - 1) // G._GROUP * 4096 for _, _, count in schema)
        self._record = G.NapGradientRecord(brain.resource_policy, brain._live_paging_cache_directory,
            schema, "", allowance, selected_owners=tuple(
                (name, rows, columns, bias, family) for name, _owner, rows, columns, bias in entries))

    def _require(self):
        if self._closed or self._published or threading.get_ident() != self._thread:
            raise RuntimeError("Nap delayed gradient window lost its live owning lifetime")
        G._check(self._cancelled)
        self._record._storage.check()
        roots, modules, family, entries, schema, _parallels = G._inventory(self._brain, self._projections)
        if family != self._family or entries != self._entries or schema != self._schema:
            raise ValueError("Nap delayed gradient group changed its own source contacts, geometry or controls")
        self._require_source()
        return roots, modules

    def _require_source(self, *, native_basic_step=None):
        """Check held owner sources without reentering a live Basic root API."""
        G._check(self._cancelled)
        self._record._storage.check()
        for _name, owner, rows, columns, bias in self._entries:
            actual = ((owner.out_features, owner.in_features, owner.has_bias) if self._family == "standard" else
                (owner.matrix.rows, owner.matrix.columns, owner.bias_matrix is not None) if self._family == "ultra" else
                (owner.layout.rows, owner.layout.columns, owner.layout.bias_stream is not None))
            if actual != (rows, columns, bias):
                raise ValueError("Nap delayed gradient group changed its original native geometry")
        if G._local_controls(self._family, self._entries) != self._controls:
            raise ValueError("Nap delayed gradient group changed its own source contacts, geometry or controls")
        if native_basic_step is not None:
            from .basic_learning import require_basic_learning_step
            require_basic_learning_step(native_basic_step)
            if self._family != "basic" or any(native_basic_step.owners.get(owner.owner_id) is not owner
                    for _name, owner, *_ in self._entries):
                raise ValueError("Nap delayed source check borrowed a foreign Basic writer")
            # The actual step already pins/owns these sources. Its immutable
            # canonical-state identities above bind them to the window; its
            # original-source verifier checks custody without opening a second
            # idle-only reader. The native commit itself performs its existing
            # full byte check; this adapter adds no whole-brain scan per tick.
            native_basic_step.snapshot.require_original(native_basic_step)
        elif G._selected_sha256(self._brain, self._family, self._entries, self._cancelled) != self._before:
            raise ValueError("Nap delayed gradient group changed its own source contacts, geometry or controls")

    @property
    def observations(self): return self._observations

    def add(self, capture):
        self._require()
        if self._sealed:
            raise RuntimeError("Nap delayed window cannot accept observations after publication started")
        origin = G._require_issued_capture(capture, self._brain, self._cancelled)
        if origin[7] in self._seen:
            raise ValueError("Nap delayed window cannot count the same issued observation twice")
        captured = {entry[0]: entry for entry in origin[4]}
        hashes, controls = dict(origin[5]), dict(origin[9])
        if any(captured.get(entry[0]) != entry or hashes.get(entry[0]) != self._owner_hashes[entry[0]]
               or controls.get(entry[0]) != dict(self._controls)[entry[0]] for entry in self._entries):
            raise ValueError("Nap captured derivative does not belong to this unchanged native group")
        loss = G._finite(math.fsum((self._loss, capture.loss)), "Nap accumulated objective")
        terms = self._terms + capture.terms
        metadata = self._brain.resource_policy.reserve_ram(1024, "Nap issued gradient observation provenance")
        accepted = False
        try:
            self._record._db.execute("SAVEPOINT nap_observation")
            try:
                wanted = set(self._record._shapes)
                for name, stream, start, values in capture.tiles():
                    G._check(self._cancelled)
                    if (name, stream) in wanted:
                        self._record._add(name, stream, start, values)
                self._require()
                self._record._db.execute("RELEASE nap_observation")
            except BaseException:
                self._record._db.execute("ROLLBACK TO nap_observation")
                self._record._db.execute("RELEASE nap_observation")
                raise
            self._seen.add(origin[7]); self._metadata.append(metadata)
            self._source_chain = hashlib.sha256((self._source_chain + origin[8] + origin[6]).encode()).hexdigest()
            self._observations += 1
            self._loss, self._terms = loss, terms
            accepted = True
            return {"captureId": origin[8], "captureDigestSha256": origin[6], "captureSourceSha256": capture.source_sha256,
                "selectedSourceSha256": self._before, "observationCount": self._observations,
                "accumulatedSourcesSha256": self._source_chain}
        finally:
            if not accepted:
                metadata.release()

    def apply(self):
        roots, modules = self._require()
        if not self._observations:
            raise ValueError("Nap delayed native publication requires actual captured observations")
        from .nap_sampling import policy_source_identity
        from .parameter_diagnostics import native_parameter_read_only
        from .packed_connections import PackedContactPage
        record = self._record
        record._source = policy_source_identity(self._brain)
        if not self._sealed:
            record.before_selected_sha256 = self._before
            record._seal(loss=self._loss, terms=self._terms, applied=False)
            self._sealed = True
        record.accumulated_gradient_sha256 = G._record_sha256(record, self._cancelled)
        selected = {id(child) for _name, owner, *_ in self._entries for child in owner.modules()}
        pools = tuple(owner.parallel_connections for _name, owner, *_ in self._entries) if self._family == "standard" else ()
        def frozen(owner):
            return id(owner) not in selected and not (type(owner) is PackedContactPage and
                any(any(page is owner for page in pool.pages.values()) for pool in pools))
        try:
            with G._training_modes(modules, self._entries), native_parameter_read_only(owner_predicate=frozen):
                if self._family == "standard": _standard_publish(self._brain, self._entries, record, self._rate, self._cancelled, self._require_source)
                elif self._family == "ultra": _ultra_publish(self._brain, self._entries, record, self._rate, self._cancelled, self._require_source)
                else: _basic_publish(self._brain, roots, self._entries, record, self._rate, self._cancelled, self._require_source)
            self._published = True
            record.after_selected_sha256 = G._selected_sha256(self._brain, self._family, self._entries, self._cancelled)
            record.changed = record.after_selected_sha256 != record.before_selected_sha256
            record.observations = self._observations
            record.accumulated_sources_sha256 = self._source_chain
            return record
        except BaseException as error:
            if record.applied:
                self._published = True
                error.nap_native_update_committed = True
            raise

    def close(self):
        if self._closed: return
        if threading.get_ident() != self._thread:
            raise RuntimeError("Nap delayed window retirement belongs to its original thread")
        self._record.close()
        while self._metadata:
            self._metadata[-1].release(); self._metadata.pop()
        self._closed = True

    def __enter__(self): self._require(); return self
    def __exit__(self, *_): self.close()


__all__ = ["NapGradientWindow"]
