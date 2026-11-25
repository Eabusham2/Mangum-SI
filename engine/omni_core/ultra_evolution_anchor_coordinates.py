"""Exact old-coordinate retention for isolated native26 geometry candidates.

The original safetensors file is never rewritten or padded on disk. A source-
issued ORIGINAL checkpoint and the actual candidate journal explain every old
coordinate. Newly added axes are inputs, not invented retention targets or
extra denominator entries. This helper does not authorize a candidate install.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import threading

import torch
from torch.nn import functional as F

from . import ultra_geometry_journal as journal
from .evolution_anchors import RetentionAnchorFile
from .generation_history import _HistoryPromise
from .ultra_host_activity_state import metadata_bound
from .ultra_native_geometry import _history
from .ultra_parent_rebind import _file


_KEY = object()


class UltraAnchorCoordinateError(ValueError): pass


class UltraAnchorRetirementError(RuntimeError):
    def __init__(self, owner):
        self.retirement_owner = owner
        super().__init__("native retention still owns live anchor storage or derivative graphs")


@dataclass(frozen=True)
class AnchorCoordinatePlan:
    original: tuple
    current: tuple
    segments: tuple
    current_history: tuple
    source_timeline_sha: str | None


def _coordinate_plan(metadata, domain, config, *, scope):
    """Geometry-only internal seam; the public issuer verifies source custody."""
    from .ultra_native_identity import native_namespace
    old = journal.geometry({name: metadata["config"][name] for name in journal.GEOMETRY_FIELDS}, scope=scope)
    current = journal.geometry({name: getattr(config, name) for name in journal.GEOMETRY_FIELDS}, scope=scope)
    events, source = _history(domain), metadata.get("ultra_geometry_timeline")
    if (domain.lifetime._receipt["owner"] != native_namespace(metadata["nativeIdentity"])
            or (scope == "bridge") != (metadata.get("ultra_connected") is not None)
            or config.native_architecture != metadata["config"].get("native_architecture")):
        raise UltraAnchorCoordinateError("retention source differs from its actual immutable native construction")
    if current[0] < old[0] or current[1] < old[1]:
        raise UltraAnchorCoordinateError("native retention cannot discard original receiving coordinates")
    source_sha = None
    if source is not None:
        journal.validate_timeline(source)
        original_events = tuple(journal.decode_event(value, index) for index, value in enumerate(source["events"]))
        if (source["scope"] != scope or source["domainOwner"] != domain.lifetime._receipt["owner"]
                or journal.geometry(source["currentGeometry"], scope=scope) != old
                or journal.history_signature(events[:len(original_events)]) != journal.history_signature(original_events)):
            raise UltraAnchorCoordinateError("retention lost the protected ORIGINAL geometry journal prefix")
        source_sha = source["sha256"]
    widths = tuple(event.record for event in events if event.kind == "width")
    if widths:
        segments = journal.width_embedding(widths, current[0], old[0], current[0])
    elif old != current:
        raise UltraAnchorCoordinateError("changed native retention coordinates have no actual journal")
    else:
        segments = ((0, 0, old[0]),)
    segments = journal.canonical_axis_embedding(old[0], current[0], segments)
    return AnchorCoordinatePlan(old, current, segments, journal.history_signature(events), source_sha)


def _current(brain):
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_evolution_random import actual_native_host
    from .ultra_native_factory import UltraRegistryDomain, REGISTRY_DOMAIN
    try:
        host = actual_native_host(brain)
    except (AttributeError, ValueError) as error:
        raise UltraAnchorCoordinateError("retention needs its actual open same-policy CPU native candidate") from error
    if host is None or torch.device(getattr(brain, "device", "cpu")).type != "cpu":
        raise UltraAnchorCoordinateError("retention needs its actual open same-policy CPU native candidate")
    domain = brain.router.__dict__.get(REGISTRY_DOMAIN)
    if type(domain) is not UltraRegistryDomain:
        raise UltraAnchorCoordinateError("retention lost the real local native geometry domain")
    bridge = type(host) is UltraConnectedBrainHost
    expected = host.bridge_host.result.registry_domain if bridge else host.result.registry_domain
    if domain is not expected:
        raise UltraAnchorCoordinateError("retention geometry belongs to another actual native parent")
    boundary = host.result.domain if bridge else domain
    return host, domain, boundary, "bridge" if bridge else "single"


def _anchor_signature(anchors):
    if type(anchors) is not RetentionAnchorFile or set(anchors.reader.specs) != {"retention_anchors"}:
        raise UltraAnchorCoordinateError("retention must preserve its exact original streamed anchor file")
    spec = anchors.reader.specs["retention_anchors"]
    return id(anchors), id(anchors.reader), anchors.path, anchors.reader.path, anchors.shape, spec


class _GraphHold:
    def __init__(self, owner): self.owner = owner; owner.graphs += 1
    def __del__(self):
        owner, self.owner = self.owner, None
        if owner is not None:
            owner.graphs -= 1
            try: owner.settle()
            except BaseException: pass  # The exact promise remains retained by the mapper.


class _GraphAnchor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, owner): ctx.hold = _GraphHold(owner); return value
    @staticmethod
    def backward(ctx, gradient): return gradient, None


class _BatchOwner:
    def __init__(self, mapper, lease, budget):
        self.mapper, self.promise, self.budget = mapper, _HistoryPromise(lease), budget
        self.open, self.graphs, self.storages, self.bytes = True, 0, set(), 0
    def retain(self, value):
        if not self.open or type(value) is not torch.Tensor or value.device.type != "cpu":
            raise UltraAnchorCoordinateError("retention output escaped its exact admitted CPU batch")
        storage = value.untyped_storage()
        if storage._cdata not in self.storages:
            size = storage.nbytes()
            if self.bytes + size > self.budget:
                raise UltraAnchorCoordinateError("retention batch output exceeds its actual retained-storage admission")
            self.storages.add(storage._cdata); self.bytes += size
        self.promise.bind(value)
        return _GraphAnchor.apply(value, self) if torch.is_grad_enabled() and value.requires_grad else value
    def settle(self):
        if not self.open and not self.graphs: self.promise.close()
    def close(self): self.open = False; self.settle()


class _AnchorBatch:
    def __init__(self, mapper, owner, original, inputs):
        self.mapper, self.owner, self.original, self.inputs = mapper, owner, original, inputs
        self.digest = hashlib.sha256(memoryview(original.numpy())).digest()
    def loss(self, output):
        self.mapper._require(held=True)
        if (self.original is None or type(output) is not torch.Tensor or output.dtype != torch.float32
                or output.device.type != "cpu" or output.shape != self.inputs.shape
                or hashlib.sha256(memoryview(self.original.numpy())).digest() != self.digest):
            raise UltraAnchorCoordinateError("retention output or immutable original anchor row changed")
        output, total = self.owner.retain(output), None
        for old, current, count in self.mapper.plan.segments:
            part = F.mse_loss(output[:, current:current + count], self.original[:, old:old + count], reduction="sum")
            total = part if total is None else total + part
        # Every original coordinate is counted once; newly added axes cannot
        # dilute the denominator or acquire an invented zero-valued target.
        return self.owner.retain(total / self.original.numel())
    def close(self): self.original = self.inputs = None; self.owner.close()


class UltraAnchorCoordinates:
    def __init__(self, key, brain, source, anchors, expected_sha, lease, plan, stamp):
        if key is not _KEY: raise UltraAnchorCoordinateError("retention coordinates require actual source-issued custody")
        self._key, self.brain, self.source, self.anchors = key, brain, source, anchors
        self.host, self.domain, self.boundary, self.scope = _current(brain)
        self.resources, self.plan, self._stamp = self.host.resources.hooks(), plan, stamp
        self.expected_sha, self._lease, self._thread = expected_sha, lease, threading.get_ident()
        self._anchors, self._source_sha, self._owners, self._busy = _anchor_signature(anchors), source.source.metadata_sha256, [], False

    def _require(self, *, held=False):
        if self._key is not _KEY or self._lease is None or self._thread != threading.get_ident():
            raise UltraAnchorCoordinateError("retention mapper is closed or belongs to another writer")
        self.source.require()
        if (_current(self.brain) != (self.host, self.domain, self.boundary, self.scope)
                or _anchor_signature(self.anchors) != self._anchors
                or self.source.source.metadata_sha256 != self._source_sha
                or journal.history_signature(_history(self.domain)) != self.plan.current_history
                or journal.geometry({name: getattr(self.brain.config, name) for name in journal.GEOMETRY_FIELDS}, scope=self.scope) != self.plan.current):
            raise UltraAnchorCoordinateError("retention source, actual geometry frontier or anchor inventory changed")
        value = self.anchors.path.lstat()
        if (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns) != self._stamp:
            raise UltraAnchorCoordinateError("immutable retention anchor file changed")
        if held:
            domains = self.boundary.domains if hasattr(self.boundary, "domains") else (self.domain,)
            if any(not (domain._execution_gate.owns("slow") or domain._execution_gate.owns("snapshot")) for domain in domains):
                # A writer name alone is not native learning authority. The
                # real all-six transaction must own every exact held receipt
                # and be collecting under its source-issued random scope.
                from .ultra_native_training import native_training_random_scope
                from .ultra_native_brain_host import MODULE_NAMES
                scope = native_training_random_scope()
                step = scope.step
                if (tuple(map(id, step.roots)) != tuple(id(getattr(self.brain, name)) for name in MODULE_NAMES)
                        or {id(domain) for domain in step.execution_domains} != {id(domain) for domain in domains}
                        or set(step.execution_receipts) != {id(domain) for domain in domains}):
                    raise UltraAnchorCoordinateError("retention training lost its exact all-six native source closure")
                for domain in domains:
                    domain._execution_gate.validate_receipt(step.execution_receipts[id(domain)], "learning")

    def _reap(self):
        for owner in self._owners:
            owner.settle(); owner.promise.retry_cleanup()
        self._owners = [owner for owner in self._owners if owner.promise.lease is not None or owner.open or owner.graphs]

    @contextmanager
    def batch(self, start, rows):
        self._require(held=True)
        if (self._busy or type(start) is not int or type(rows) is not int or rows < 1
                or start < 0 or start + rows > self.anchors.shape[0]):
            raise UltraAnchorCoordinateError("retention batch has an invalid exact original row interval")
        self._busy = True
        owner = batch = None
        try:
            self._reap()
            budget = 65536 + rows * (self.plan.original[0] + self.plan.current[0]) * 4 * 64
            owner = _BatchOwner(self, self.resources.acquire(budget, "Ultra exact native retention batch and graph/storage lifetime"), budget)
            self._owners.append(owner); self._require(held=True)
            spec = self.anchors.reader.specs["retention_anchors"]
            payload = bytearray(rows * self.plan.original[0] * 4)
            with self.anchors.path.open("rb") as handle:
                info = os.fstat(handle.fileno())
                if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != self._stamp:
                    raise UltraAnchorCoordinateError("retention file changed before its admitted read")
                handle.seek(spec.offset + start * self.plan.original[0] * 4)
                if handle.readinto(payload) != len(payload): raise UltraAnchorCoordinateError("retention anchor rows were truncated")
            self._require(held=True)
            original = owner.retain(torch.frombuffer(payload, dtype=torch.float32).reshape(rows, self.plan.original[0]))
            if not bool(torch.isfinite(original).all()): raise UltraAnchorCoordinateError("retention anchors contain nonfinite values")
            inputs = torch.zeros((rows, self.plan.current[0]), dtype=torch.float32)
            for old, current, count in self.plan.segments: inputs[:, current:current + count].copy_(original[:, old:old + count])
            inputs = owner.retain(inputs)
            batch = _AnchorBatch(self, owner, original, inputs)
            yield batch
            self._require(held=True)
        finally:
            self._busy = False
            if batch is not None: batch.close()
            elif owner is not None: owner.close()

    def validate(self):
        self._require()
        self.source.validate()
        if _file(self.anchors.path, expected=self.expected_sha)[0] != self._stamp:
            raise UltraAnchorCoordinateError("retention anchors changed after use")
        return True

    def close(self):
        if self._lease is None: return
        if self._busy or self._thread != threading.get_ident(): raise UltraAnchorRetirementError(self)
        try:
            for owner in self._owners: owner.close()
            self._reap()
            if self._owners: raise UltraAnchorRetirementError(self)
            self._lease.release(); self._lease = None
        except BaseException as error:
            if type(error) is UltraAnchorRetirementError and error.retirement_owner is self: raise
            retained = UltraAnchorRetirementError(self); retained.operation_error = error
            raise retained from error


def issue_private_anchor_coordinates(custody, original_source, anchors, *, expected_anchor_sha, expected_source_receipt):
    from .ultra_evolution_custody import UltraEvolutionPrivateStage
    from .ultra_evolution_checkpoint import UltraEvolutionCheckpointSource, validate_checkpoint_receipt
    if type(custody) is not UltraEvolutionPrivateStage or type(original_source) is not UltraEvolutionCheckpointSource:
        raise UltraAnchorCoordinateError("native anchors require issued private candidate and ORIGINAL checkpoint custody")
    custody.validate(); original_source.validate()
    if original_source.receipt() != validate_checkpoint_receipt(expected_source_receipt):
        raise UltraAnchorCoordinateError("retention ORIGINAL source differs from its protected baseline receipt")
    brain = custody.brain
    host, domain, boundary, scope = _current(brain)
    if (original_source.policy is not custody.policy or host.resources.policy is not custody.policy
            or original_source.source.parent_id != brain.brain_id or type(expected_anchor_sha) is not str
            or len(expected_anchor_sha) != 64 or any(char not in "0123456789abcdef" for char in expected_anchor_sha)
            or type(anchors) is not RetentionAnchorFile):
        raise UltraAnchorCoordinateError("retention source/file lost its exact same-brain shared-policy binding")
    if any(value._execution_gate.owns("topology") for value in getattr(boundary, "domains", (domain,))):
        raise UltraAnchorCoordinateError("retention issuer cannot open execution reads inside a topology writer")
    lease = mapper = None
    with boundary.execution_read(kind="evolution-anchor-source"):
        before = journal.history_signature(_history(domain)), _anchor_signature(anchors)
        metadata = original_source.source.metadata
        size = 1048576 + metadata_bound(metadata.get("ultra_geometry_timeline")) * 8 + journal.history_reserve(_history(domain)) * 4
        try:
            lease = host.resources.hooks().acquire(size, "Ultra protected ORIGINAL anchor coordinate metadata and verification")
            custody.validate(); original_source.require()
            if before != (journal.history_signature(_history(domain)), _anchor_signature(anchors)):
                raise UltraAnchorCoordinateError("retention coordinates changed during first admission")
            stamp, _sha = _file(anchors.path, expected=expected_anchor_sha)
            plan = _coordinate_plan(metadata, domain, brain.config, scope=scope)
            if anchors.shape[1] != plan.original[0]: raise UltraAnchorCoordinateError("retention file has another ORIGINAL idea width")
            mapper = UltraAnchorCoordinates(_KEY, brain, original_source, anchors, expected_anchor_sha, lease, plan, stamp)
            lease = None
            mapper.validate(); custody.validate()
            return mapper
        except BaseException as error:
            if mapper is not None:
                try: mapper.close()
                except BaseException as cleanup: cleanup.operation_error = error; raise
            raise
        finally:
            if lease is not None:
                try: lease.release()
                except BaseException as error:
                    error.retirement_owner = lease
                    raise


def _batch_rows(mapper):
    if type(mapper) is not UltraAnchorCoordinates or mapper.__dict__.get("_key") is not _KEY:
        raise UltraAnchorCoordinateError("native retention evaluation needs its exact issued coordinate mapper")
    pager = getattr(mapper.brain.decoder, "working_attention_pager", None)
    allowance = getattr(pager, "device_tile_budget_bytes", None)
    row_bytes = (mapper.plan.original[0] + mapper.plan.current[0]) * 4 * 64
    if type(allowance) is not int or allowance < 65536 + row_bytes:
        raise UltraAnchorCoordinateError("one native retention row exceeds its actual compute allowance")
    return (allowance - 65536) // row_bytes


def measure_private_anchor_retention(mapper, *, cancel_check=None):
    """Original-axis mean error under the caller's real read-only writer.

    This is an internal evaluation join, not a source/candidate issuer. Every
    original row participates; batch size derives from the actual candidate's
    compute allowance and includes the mapper's admitted storage envelope.
    """
    if type(mapper) is not UltraAnchorCoordinates or mapper.__dict__.get("_key") is not _KEY:
        raise UltraAnchorCoordinateError("native retention evaluation needs its exact issued coordinate mapper")
    mapper._require(held=True)
    if torch.is_grad_enabled() or mapper.brain.idea_adapter.training:
        raise UltraAnchorCoordinateError("native retention evaluation needs its held no-grad evaluation mode")
    rows = _batch_rows(mapper)
    total, elements = 0., 0
    for start in range(0, mapper.anchors.shape[0], rows):
        if cancel_check is not None and cancel_check():
            raise InterruptedError("native retention evaluation cancelled; ORIGINAL anchors remain unchanged")
        count = min(rows, mapper.anchors.shape[0] - start)
        with mapper.batch(start, count) as batch:
            output = mapper.brain.idea_adapter(batch.inputs)
            loss = batch.loss(output)
            value = float(loss.item())
            if not torch.isfinite(loss).item() or value < 0:
                raise UltraAnchorCoordinateError("native original-coordinate retention loss is invalid")
            amount = batch.original.numel()
            total += value * amount; elements += amount
            # Close the actual batch only after dropping its ephemeral output
            # references; external aliases, if any, remain independently billed.
            del loss, output
    mapper.validate()
    return total / elements if elements else 0.


__all__ = ["UltraAnchorCoordinateError", "UltraAnchorRetirementError", "UltraAnchorCoordinates", "issue_private_anchor_coordinates",
    "measure_private_anchor_retention"]
