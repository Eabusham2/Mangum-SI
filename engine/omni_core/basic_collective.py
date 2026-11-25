"""CLOSED flat128 Basic arm of the EXISTING packed derivative journal.

No independent store/optimizer and no native16 row/strength/resistance alias.
Only an actual BasicControllerAccess, owned by the same live source step, can
use these tables. Canonical mutation/RNG/fate stay with that actual step.
"""
from __future__ import annotations

import torch

from .basic_packed_owner import BasicPackedOwner
from .basic_ternary_layout import group_bit_span


class BasicGroupCollective:
    def __init__(self, controller, access):
        self.controller, self.access, self.database = controller, access, controller.database
        if controller.context.distributed:
            raise RuntimeError("Basic distributed derivatives require a separately qualified real collective source")
        self.database.executescript('''
            CREATE TABLE IF NOT EXISTS basic_derivatives (
              owner TEXT NOT NULL,stream TEXT NOT NULL,group_index INTEGER NOT NULL,
              trits INTEGER NOT NULL,gradient BLOB NOT NULL,
              PRIMARY KEY(owner,stream,group_index)) WITHOUT ROWID;
        ''')
        self.database.commit()

    def begin(self, step_id):
        c = self.controller
        c._check_access("begin")
        if c.step_id: raise RuntimeError("Basic derivative journal already has an actual source step")
        if step_id != self.access.step.step_id:
            raise RuntimeError("Basic derivative journal cannot choose another source/step identity")
        c.step_id = step_id

    def identity(self):
        self.controller._check_access("identity")
        return self.access.step.canonical_identity()

    def stage_group(self, owner, stream, group, gradient):
        c = self.controller
        c._check_access("stage-basic-group", owner)
        from .basic_router_batch import current_router_tick
        tick=current_router_tick(self.access.step)
        if tick is not None:tick.require_timing_group(owner,stream,group,gradient)
        if not c.step_id or type(owner) is not BasicPackedOwner or id(owner) not in c.names:
            raise RuntimeError("Basic derivative has another original canonical owner/source")
        if stream not in ("weights", "bias") or type(group) is not int:
            raise ValueError("Basic derivative has another closed logical stream/group")
        spec = owner.layout.weights if stream == "weights" else owner.layout.bias_stream
        if spec is None: raise ValueError("Basic bias derivative has no actual bias stream")
        span = group_bit_span(spec, group)
        if (type(gradient) is not torch.Tensor or gradient.dtype != torch.float32 or gradient.device.type != "cpu"
                or not gradient.is_contiguous() or tuple(gradient.shape) != (span.trits,)
                or not bool(torch.isfinite(gradient).all())):
            raise ValueError("Basic derivative is not its exact bounded finite F32 logical group")
        c.reserve(ram_bytes=span.trits * 16 + 4096, disk_bytes=span.trits * 4 + 4096)
        c._check_access("stage-basic-group", owner)
        if tick is not None:tick.require_timing_group(owner,stream,group,gradient)
        key = c.names[id(owner)], stream, group
        found = self.database.execute("SELECT trits,gradient FROM basic_derivatives WHERE owner=? AND stream=? AND group_index=?", key).fetchone()
        if found is None:
            accumulated = torch.zeros((span.trits,), dtype=torch.float32)
        else:
            if found[0] != span.trits or len(found[1]) != span.trits * 4:
                raise ValueError("Basic logical derivative group changed geometry within one source step")
            accumulated = torch.frombuffer(bytearray(found[1]), dtype=torch.float32)
        accumulated.add_(gradient.detach())
        if not bool(torch.isfinite(accumulated).all()):
            raise ValueError("Basic accumulated derivative overflowed before any draw/mutation")
        self.database.execute("INSERT OR REPLACE INTO basic_derivatives VALUES(?,?,?,?,?)",
            (*key, span.trits, accumulated.numpy().tobytes()))
        self.database.commit()
        return 0

    def gradients(self):
        c = self.controller
        last = None
        while True:
            c._check_access("read-basic-gradient")
            if last is None:
                row = self.database.execute("SELECT owner,stream,group_index,trits,gradient FROM basic_derivatives ORDER BY owner,stream,group_index LIMIT 1").fetchone()
            else:
                row = self.database.execute("SELECT owner,stream,group_index,trits,gradient FROM basic_derivatives WHERE (owner,stream,group_index)>(?,?,?) ORDER BY owner,stream,group_index LIMIT 1", last).fetchone()
            if row is None: return
            name, stream, group, trits, payload = row
            if trits < 1 or trits > 128 or len(payload) != trits * 4:
                raise ValueError("Basic journal record exceeds its exact logical derivative bound")
            c.reserve(ram_bytes=trits * 16 + 4096, disk_bytes=0)
            yield c.owners[name], stream, group, torch.frombuffer(bytearray(payload), dtype=torch.float32)
            last = name, stream, group

    def group_specs(self, owner):
        """Metadata only; never keep all logical trits/derivatives resident."""
        c = self.controller
        c._check_access("read-basic-gradient", owner)
        name, last = c.names[id(owner)], None
        while True:
            if last is None:
                row = self.database.execute("SELECT stream,group_index,trits FROM basic_derivatives WHERE owner=? ORDER BY stream,group_index LIMIT 1", (name,)).fetchone()
            else:
                row = self.database.execute("SELECT stream,group_index,trits FROM basic_derivatives WHERE owner=? AND (stream,group_index)>(?,?) ORDER BY stream,group_index LIMIT 1", (name, *last)).fetchone()
            if row is None: return
            stream, group, trits = row
            yield stream, group, trits
            last = stream, group

    def group_gradient(self, owner, stream, group, trits):
        c = self.controller
        c._check_access("read-basic-gradient", owner)
        c.reserve(ram_bytes=trits * 16 + 4096, disk_bytes=0)
        row = self.database.execute("SELECT trits,gradient FROM basic_derivatives WHERE owner=? AND stream=? AND group_index=?",
            (c.names[id(owner)], stream, group)).fetchone()
        if row is None or row[0] != trits or not 1 <= trits <= 128 or len(row[1]) != trits * 4:
            raise RuntimeError("Basic original logical derivative group disappeared/changed")
        return torch.frombuffer(bytearray(row[1]), dtype=torch.float32)

    def commit(self, *, retain_rollback=False):
        self.controller._check_access("commit")
        return self.access.step.commit_from_controller(self.controller, retain_rollback=retain_rollback)

    def rollback(self):
        self.controller._check_access("rollback")
        return self.access.step.restore_from_controller(self.controller)

    def finalize(self):
        self.controller._check_access("finalize")
        self.access.step.require_journal_retirement()
        self.database.execute("DELETE FROM basic_derivatives")
        self.database.commit()
        self.controller.step_id = ""


__all__ = ["BasicGroupCollective"]
