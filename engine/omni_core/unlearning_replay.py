"""Eligible replay reads without changing the canonical physical sequence.

Old untraceable rows remain in their original SQLite/MSS checkpoints. A
policy-bound floor excludes them only from learning; newer rows keep their
normal native decode/geometry path. Rollback lengths and integrity counts must
continue to use the actual DurableReplayBuffer, never this view.
"""
from collections.abc import Sequence
from contextlib import nullcontext
import hashlib

from .offload import DurableReplayBuffer


def validate_replay_cutoff(owner, cutoff):
    """Validate the immutable physical prefix using IDs/digests, not values."""
    from .unlearning_fence import canonical_sha256
    digest, count, maximum = hashlib.sha256(), 0, 0
    with owner._connect() as connection:
        for sequence, checksum in connection.execute("SELECT sequence,sha256 FROM replay WHERE sequence<=? ORDER BY sequence", (cutoff["maxSequence"],)):
            digest.update(str(sequence).encode("ascii") + b"\0" + checksum.encode("ascii") + b"\n")
            count += 1; maximum = sequence
    if count != cutoff["count"] or maximum != cutoff["maxSequence"] or digest.hexdigest() != cutoff["checkpointSha256"]:
        raise RuntimeError("native replay prefix differs from its installation-private source cutoff")
    return canonical_sha256(cutoff)


def learning_replay(brain):
    from .unlearning_fence import require_brain_source_fence
    owner = brain.replay
    fence = require_brain_source_fence(brain)
    if fence is None: return owner
    if type(owner) is not DurableReplayBuffer:
        raise RuntimeError("excluded replay requires its actual durable owner, not an untracked view")
    cutoff = fence["cutoffs"].get("nativeReplay")
    if cutoff is None:
        if len(owner): raise RuntimeError("old opaque replay needs an exact source cutoff before automatic learning")
        cutoff = {"maxSequence": 0, "count": 0, "checkpointSha256": hashlib.sha256().hexdigest()}
    validate_replay_cutoff(owner, cutoff)
    marker = (fence["revision"], fence["selectionSha256"])
    def validate():
        current = require_brain_source_fence(brain)
        if current is None or (current["revision"], current["selectionSha256"]) != marker:
            raise RuntimeError("native replay policy changed before its learning read")
    return ReplayLearningView(owner, cutoff["maxSequence"], validate=validate)


def parent_replay_floor(brain, source_id, *, source_engine=None):
    from .unlearning_fence import require_brain_source_fence, read_source_fence, marker_for
    fence = require_brain_source_fence(brain)
    floor = 0
    if fence is not None:
        row = next((row for row in fence["cutoffs"].get("nativeReplaySources", ()) if row["sourceId"] == source_id), None)
        if row is None:
            raise RuntimeError("retained parent replay has unresolved source provenance; its old rows were preserved, not imported or deleted")
        floor = row["maxSequence"]
    if source_engine is not None:
        from .persistence import read_json
        metadata = read_json(source_engine / "brain.json")
        source = read_source_fence(str(metadata["brain_id"]), marker=metadata.get("unlearningSourceFence"))
        if source is not None:
            if (source["state"] != "complete" or not source["hostClean"] or not source["nativeClean"]
                    or metadata.get("unlearningSourceFence") != marker_for(source)):
                raise RuntimeError("retained replay source predates its own committed unlearning fence")
            row = source["cutoffs"].get("nativeReplay")
            if row is None: raise RuntimeError("retained source replay has no traceable unlearning cutoff")
            floor = max(floor, row["maxSequence"])
    return floor


class ReplayLearningView(Sequence):
    def __init__(self, owner, floor, *, validate=lambda: None):
        if type(owner) is not DurableReplayBuffer or type(floor) is not int or not 0 <= floor <= (1 << 53) - 1:
            raise ValueError("eligible replay requires its actual durable owner and exact policy floor")
        if not callable(validate): raise TypeError("eligible replay guard must remain callable")
        self.owner, self.floor, self.validate = owner, floor, validate

    def __len__(self):
        self.validate()
        with self.owner._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM replay WHERE sequence>?", (self.floor,)).fetchone()[0])

    def _read(self, *, position=None, after=None):
        self.validate()
        offset = " OFFSET ?" if position is not None else ""
        arguments = (self.floor, position) if position is not None else (max(self.floor, after or 0),)
        with self.owner._connect() as connection:
            item = connection.execute("SELECT sequence,shape_json,length(payload) FROM replay WHERE sequence>? ORDER BY sequence LIMIT 1" + offset,
                arguments).fetchone()
            if item is None: return None
            geometry = self.owner.__dict__.get("_ultra_history_geometry")
            if geometry is not None:
                from .ultra_history_geometry import UltraHistoryGeometry
                if type(geometry) is not UltraHistoryGeometry:
                    raise ValueError("eligible replay cannot substitute a native geometry owner")
                self.validate()
                return int(item[0]), self.owner._read_native_geometry_row(connection, item, geometry)
            reserve = getattr(self.owner.policy, "reserve_ram", None)
            with reserve(65536 + int(item[2]) * 4, "One eligible native replay row") if callable(reserve) else nullcontext():
                self.validate()
                row = connection.execute("SELECT sequence,sha256,dtype,shape_json,payload FROM replay WHERE sequence=? AND shape_json=? AND length(payload)=?", item).fetchone()
                if row is None: raise RuntimeError("eligible native replay changed after its row admission")
                return int(item[0]), self.owner._decode(row)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[position] for position in range(*index.indices(len(self)))]
        if type(index) is not int: raise TypeError("eligible replay indexes must be exact integers")
        length = len(self)
        position = index + length if index < 0 else index
        if not 0 <= position < length: raise IndexError("eligible replay index out of range")
        item = self._read(position=position)
        if item is None: raise IndexError("eligible replay changed before its indexed read")
        return item[1]

    def __iter__(self):
        after = self.floor
        while True:
            item = self._read(after=after)
            if item is None: return
            after, value = item
            yield value


__all__ = ["ReplayLearningView", "learning_replay", "validate_replay_cutoff", "parent_replay_floor"]
