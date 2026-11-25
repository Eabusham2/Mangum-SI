"""Live Ultra sparse graph with actual packed sign/strength authority.

Native substrate algorithms use record mappings. Here those learned fields
are derived record views over immutable bounded codec blocks, not independent
unpacked dictionary masters. IDs have monotonic non-reused slots; deleting a
contact clears its packed lane without renumbering any other contact. Native
float timing/plasticity/stability controls remain metadata, not float weights.
No native16 graph class or default serialization is changed.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
import math
import struct
import sys
import threading
from types import MappingProxyType

from .ultra_connections import UltraConnectionMatrix, UltraConnectionUpdate
from .ultra_paged_connections import UltraPagePool, UltraPagedConnectionMatrix
from .ultra_temporal import ResourceHooks


_LEARNED = frozenset(("effective_weight", "connection_strength"))
_FORWARD = _LEARNED | {"source_id", "target_id"}
_MAX_SLOT = (1 << 63) - 1


class UltraGraphCleanupError(RuntimeError):
    def __init__(self, owner, *, committed):
        self.retirement_owner, self.committed = owner, committed
        self.pending_retirements = len(owner._retired)
        super().__init__(f"Ultra packed graph retains {self.pending_retirements} cleanup actions; committed={committed}")


@dataclass(frozen=True)
class _Block:
    matrix: object
    records: Mapping
    lease: object


class _Retirement:
    def __init__(self, value, method="release"): self.value, self.method = value, method
    def release(self): getattr(self.value, self.method)()


class _ChargedLease:
    def __init__(self, lease, size): self.lease, self.size = lease, size
    def release(self): self.lease.release()


def _sign(value):
    if type(value) not in (int, float) or value not in (-1, 0, 1): raise ValueError("Ultra graph sign must be exact ternary")
    return int(value)


def _strength(value):
    if type(value) is not int or not 1 <= value <= 26: raise ValueError("Ultra graph strength must be an integer1..26")
    return value


def _metadata(record, identifier):
    if not isinstance(record, Mapping): raise ValueError("Ultra graph contact must be a record")
    metadata = {key: value for key, value in record.items() if key not in _LEARNED}
    if any(type(key) is not str for key in metadata) or metadata.get("id") != identifier or "latent_weight" in metadata:
        raise ValueError("Ultra graph metadata has a different ID or learned shadow")
    for name in ("source_id", "target_id"):
        if type(metadata.get(name)) is not str or not metadata[name]: raise ValueError("Ultra graph endpoint is invalid")
    for name in ("eligibility", "plasticity", "stability", "last_updated_at"):
        value = metadata.get(name, 0)
        if type(value) not in (int, float) or not math.isfinite(value): raise ValueError("Ultra graph control must be finite")
    if type(metadata.get("uses", 0)) is not int or metadata.get("uses", 0) < 0: raise ValueError("Ultra graph use counter invalid")
    if "parallel_count" in metadata and (type(metadata["parallel_count"]) is not int or metadata["parallel_count"] < 0):
        raise ValueError("Ultra graph parallel identity count invalid")
    return metadata


class UltraSynapseRecord(MutableMapping):
    """A live endpoint-checked view; no learned sign/strength fields cached."""
    def __init__(self, owner, identifier, slot): self._owner, self._id, self._slot = owner, identifier, slot
    def _entry(self): return self._owner._record(self._id, self._slot)
    def __getitem__(self, key):
        owner = self._owner
        with owner._lock:
            block, position = self._entry()
            if key in _LEARNED:
                contact = block.matrix.contact(0, position)
                return contact.sign if key == "effective_weight" else contact.strength
            return block.records[position][key]
    def __iter__(self):
        with self._owner._lock:
            block, position = self._entry()
            return iter((*block.records[position], "effective_weight", "connection_strength"))
    def __len__(self):
        with self._owner._lock:
            block, position = self._entry()
            return len(block.records[position]) + 2
    def __setitem__(self, key, value): self._owner._edit(self._id, self._slot, key, value)
    def __delitem__(self, key):
        if key in _LEARNED or key in ("id", "source_id", "target_id"):
            raise ValueError("cannot remove an authoritative Ultra contact field")
        self._owner._edit(self._id, self._slot, key, None, delete=True)
    def __copy__(self): return dict(self)
    def __deepcopy__(self, memo):
        import copy
        value = copy.deepcopy(dict(self), memo); memo[id(self)] = value; return value


class UltraPackedSynapses(MutableMapping):
    packed_authoritative = True
    strength_levels = 26
    def __init__(self, *, resources=None, pool=None, block_contacts=256):
        if type(block_contacts) is not int or not 4 <= block_contacts <= 4096:
            raise ValueError("Ultra graph block geometry is outside its bounded window")
        if pool is not None and type(pool) is not UltraPagePool: raise ValueError("Ultra graph pool must be explicit/owned")
        self.resources, self.pool, self.block_contacts = resources or ResourceHooks(), pool, block_contacts
        self._blocks, self._slots, self._next_slot = {}, {}, 0
        self._lock, self._busy, self._closed, self._retired = threading.RLock(), False, False, deque()
        self.graph_revision = self.state_revision = 0
        self._recall_graph_observer = None

    @property
    def next_slot(self): return self._next_slot
    def slot(self, identifier): return self._slots[identifier]
    def allocated_blocks(self): return tuple(sorted(self._blocks))
    def __len__(self): return len(self._slots)
    def __iter__(self): return iter(self._slots)
    def __contains__(self, key): return key in self._slots
    def _open(self):
        if self._closed: raise RuntimeError("Ultra graph is closed")
    @contextmanager
    def _phase(self):
        with self._lock:
            self._open()
            if self._busy or self._retired: raise RuntimeError("Ultra graph mutation reentered or awaits cleanup")
            self._busy = True
            try: yield
            finally: self._busy = False
    def _record(self, identifier, slot):
        self._open()
        if self._slots.get(identifier) != slot: raise KeyError("Ultra contact view was removed/replaced")
        block, position = divmod(slot, self.block_contacts)
        return self._blocks[block], position
    def __getitem__(self, identifier):
        with self._lock:
            self._open(); slot = self._slots[identifier]
            return UltraSynapseRecord(self, identifier, slot)
    def _cleanup(self, *, committed):
        while self._retired:
            try: self._retired[0].release()
            except BaseException as cause: raise UltraGraphCleanupError(self, committed=committed) from cause
            self._retired.popleft()
    def retry_cleanup(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot retry an active graph mutation")
            self._busy = True
            try:
                self._cleanup(committed=True)
                if self.pool is not None: self.pool.retry_cleanup()
            finally: self._busy = False
    def _retire_block(self, block, *, matrix=True):
        if matrix and callable(getattr(block.matrix, "close", None)): self._retired.append(_Retirement(block.matrix, "close"))
        self._retired.append(_Retirement(block.lease))
    def _new_matrix(self):
        if self.pool is not None:
            try: return UltraPagedConnectionMatrix.from_values(self.pool, 1, self.block_contacts, (0 for _ in range(self.block_contacts)))
            except BaseException as error:
                candidate = getattr(error, "result_owner", None)
                if type(candidate) is UltraPagedConnectionMatrix: self._retired.append(_Retirement(candidate, "close"))
                raise
        return UltraConnectionMatrix.from_values(1, self.block_contacts, (0 for _ in range(self.block_contacts)))
    def _updated(self, matrix, position, sign=None, strength=None):
        try: return matrix.apply_local_updates([UltraConnectionUpdate(0, position, sign, strength)])
        except BaseException as error:
            candidate = getattr(error, "result_owner", None)
            if type(candidate) is UltraPagedConnectionMatrix and candidate is not matrix:
                self._retired.append(_Retirement(candidate, "close"))
                self._cleanup(committed=False)
            raise
    def _reserve_block(self, records):
        # Per-block record tables are bounded. String/control records are
        # native metadata, admitted conservatively, not claimed exact OS bytes.
        estimate = 8192 + self.block_contacts * 256
        for record in records.values():
            estimate += sum(sys.getsizeof(key) + sys.getsizeof(value) for key, value in record.items()) * 2
        if self.pool is None: estimate += sum((self.block_contacts * bits + 7) // 8 for bits in (2, 5, 4))
        return _ChargedLease(self.resources.acquire(estimate, "Ultra packed graph block authority and bounded record table"), estimate)
    def _copy_records(self, block):
        return dict(block.records)
    def _changed(self, identifier, forward):
        self.state_revision += 1
        if forward:
            self.graph_revision += 1
            observer = self._recall_graph_observer
            if callable(observer):
                # Like the native derived graph, an expendable observer cannot
                # roll back already committed neural state.
                try: observer(identifier, self.graph_revision)
                except BaseException:
                    self._recall_graph_observer = None
                    # A missed revision causes refresh() to reject this
                    # expendable index and rebuild it on the next read.
                    target = getattr(observer, "__self__", None)
                    if hasattr(target, "invalid"): target.invalid = True
    def _publish_block(self, index, candidate, old, *, identifier=None, slot=None, next_slot=None, forward=True):
        created = identifier is not None and identifier not in self._slots
        try:
            self._blocks[index] = candidate
            if created: self._slots[identifier] = slot
            if next_slot is not None: self._next_slot = next_slot
        except BaseException:
            if old is None: self._blocks.pop(index, None)
            else: self._blocks[index] = old
            if created: self._slots.pop(identifier, None)
            self._retire_block(candidate, matrix=old is None or candidate.matrix is not old.matrix)
            self._cleanup(committed=False)
            raise
        if old is not None: self._retire_block(old, matrix=old.matrix is not candidate.matrix)
        try: self._changed(identifier, forward)
        finally: self._cleanup(committed=True)

    def __setitem__(self, identifier, record):
        self.set_at_slot(identifier, record, slot=self._slots.get(identifier, self._next_slot))
    def set_at_slot(self, identifier, record, *, slot):
        if type(identifier) is not str or not identifier or type(slot) is not int or not 0 <= slot <= _MAX_SLOT:
            raise ValueError("Ultra graph identity/slot invalid")
        with self._phase():
            existing = self._slots.get(identifier)
            if existing is not None and existing != slot or existing is None and slot < self._next_slot:
                raise ValueError("Ultra graph stable slots cannot be recycled/rewound")
            sign, strength = _sign(record.get("effective_weight", 0)), _strength(record.get("connection_strength", 1))
            metadata = _metadata(record, identifier)
            index, position = divmod(slot, self.block_contacts)
            old = self._blocks.get(index)
            records = self._copy_records(old) if old is not None else {}
            if existing is None and position in records: raise ValueError("Ultra graph slot already occupied")
            records[position] = MappingProxyType(metadata)
            lease, original, matrix = self._reserve_block(records), None, None
            try:
                original = old.matrix if old is not None else self._new_matrix()
                matrix = self._updated(original, position, sign, strength)
                candidate = _Block(matrix, MappingProxyType(records), lease)
            except BaseException:
                if matrix is not None and matrix is not original and callable(getattr(matrix, "close", None)): self._retired.append(_Retirement(matrix, "close"))
                self._retired.append(_Retirement(lease)); self._cleanup(committed=False); raise
            finally:
                if old is None and original is not None and original is not matrix and callable(getattr(original, "close", None)):
                    self._retired.append(_Retirement(original, "close"))
            self._publish_block(index, candidate, old, identifier=identifier, slot=slot, next_slot=max(self._next_slot, slot + 1))

    def _edit(self, identifier, slot, key, value, *, delete=False):
        if type(key) is not str or key == "latent_weight": raise ValueError("Ultra contact field invalid/shadowed")
        with self._phase():
            old, position = self._record(identifier, slot)
            records = self._copy_records(old)
            if key in _LEARNED:
                sign, strength = (_sign(value), None) if key == "effective_weight" else (None, _strength(value))
                contact = old.matrix.contact(0, position)
                if (sign is None or sign == contact.sign) and (strength is None or strength == contact.strength): return
            else:
                metadata = dict(records[position])
                if delete: del metadata[key]
                else:
                    if metadata.get(key, object()) == value: return
                    metadata[key] = value
                records[position] = MappingProxyType(_metadata(metadata, identifier))
            lease, matrix = self._reserve_block(records), old.matrix
            try:
                if key in _LEARNED: matrix = self._updated(old.matrix, position, sign, strength)
                candidate = _Block(matrix, MappingProxyType(records), lease)
            except BaseException:
                if matrix is not old.matrix and callable(getattr(matrix, "close", None)): self._retired.append(_Retirement(matrix, "close"))
                self._retired.append(_Retirement(lease)); self._cleanup(committed=False); raise
            self._publish_block(slot // self.block_contacts, candidate, old, identifier=identifier, forward=key in _FORWARD)

    def __delitem__(self, identifier):
        with self._phase():
            slot = self._slots[identifier]; old, position = self._record(identifier, slot)
            records = self._copy_records(old); del records[position]
            lease, matrix = self._reserve_block(records), None
            try:
                matrix = self._updated(old.matrix, position, 0, 1)
                candidate = _Block(matrix, MappingProxyType(records), lease)
            except BaseException:
                self._retired.append(_Retirement(lease)); self._cleanup(committed=False); raise
            # Deletion is callback-free through both structural publications.
            self._blocks[slot // self.block_contacts] = candidate
            del self._slots[identifier]
            self._retire_block(old)
            try: self._changed(identifier, True)
            finally: self._cleanup(committed=True)

    def restore_geometry(self, *, next_slot, allocated_blocks):
        """Finish a verified candidate restore without reusing tombstone IDs."""
        if (type(next_slot) is not int or not self._next_slot <= next_slot <= _MAX_SLOT + 1 or type(allocated_blocks) is not list
                or allocated_blocks != sorted(set(allocated_blocks)) or any(type(index) is not int or not 0 <= index < (next_slot + self.block_contacts - 1) // self.block_contacts for index in allocated_blocks)
                or not set(self._blocks) <= set(allocated_blocks)):
            raise ValueError("Ultra packed graph allocation geometry differs")
        with self._phase():
            staged, published = [], []
            previous_next = self._next_slot
            try:
                for index in allocated_blocks:
                    if index in self._blocks: continue
                    lease, matrix = self._reserve_block({}), None
                    try:
                        matrix = self._new_matrix(); staged.append((index, _Block(matrix, MappingProxyType({}), lease)))
                    except BaseException:
                        if matrix is not None and callable(getattr(matrix, "close", None)): self._retired.append(_Retirement(matrix, "close"))
                        self._retired.append(_Retirement(lease)); raise
                # All callbacks/admission occur before changing live geometry.
                for index, block in staged:
                    self._blocks[index] = block; published.append(index)
                self._next_slot = next_slot
                if staged or next_slot != previous_next: self.state_revision += 1
            except BaseException:
                for index in published: self._blocks.pop(index, None)
                for _index, block in staged: self._retire_block(block)
                self._cleanup(committed=False); raise

    def restore_packed_block(self, index, matrix):
        """Candidate restore of exact lanes, including dormant/tombstone bits.

        The structural contact stream is an independent closure proof: every
        live contact's sign/strength must match before replacing its packed
        block. Resistance and unoccupied lane state are supplied only by the
        strict packed stream; no float/metadata shadow is manufactured.
        """
        if (type(index) is not int or type(matrix) is not UltraConnectionMatrix
                or matrix.shape != (1, self.block_contacts) or len(matrix.parallel)):
            raise ValueError("Ultra graph packed restore geometry/profile differs")
        with self._phase():
            old = self._blocks.get(index)
            if old is None: raise ValueError("Ultra packed restore has an unallocated graph block")
            records = self._copy_records(old)
            for position in records:
                before, restored = old.matrix.contact(0, position), matrix.contact(0, position)
                if (before.sign, before.strength) != (restored.sign, restored.strength):
                    raise ValueError("Ultra packed graph disagrees with independent active contact state")
            lease, held = self._reserve_block(records), None
            try:
                held = matrix if self.pool is None else UltraPagedConnectionMatrix.from_resident(self.pool, matrix)
            except BaseException as error:
                candidate = getattr(error, "result_owner", None)
                if type(candidate) is UltraPagedConnectionMatrix: self._retired.append(_Retirement(candidate, "close"))
                self._retired.append(_Retirement(lease)); self._cleanup(committed=False); raise
            self._publish_block(index, _Block(held, records, lease), old)

    def inventory(self):
        learned = {"packedSignBytes": 0, "packedStrengthBytes": 0, "packedResistanceBytes": 0}
        for block in self._blocks.values():
            values = block.matrix.accounting()
            for key in learned: learned[key] += values[key]
        return dict(**learned, packedLearnedBytes=sum(learned.values()), activeContacts=len(self),
            allocatedContacts=len(self._blocks) * self.block_contacts, allocatedBlocks=len(self._blocks),
            nextSlot=self._next_slot, strengthLevels=26, strengthBits=5, resistanceBits=4,
            storage="paged" if self.pool is not None else "resident", unpackedLearnedMaster=False,
            metadataReserveBytes=sum(block.lease.size for block in self._blocks.values()),
            conservativeMetadataReservations=True, processRssMeasured=False)

    def iter_packed_chunks(self, *, chunk_bytes=65536):
        if type(chunk_bytes) is not int or chunk_bytes < 1: raise ValueError("Ultra graph chunk geometry invalid")
        for index in sorted(self._blocks):
            matrix = self._blocks[index].matrix
            if type(matrix) is UltraPagedConnectionMatrix: matrix = matrix.resident_tile(0, 1, 0, self.block_contacts)
            for raw in (struct.pack("<QQ", index, self.block_contacts), matrix.signs, matrix.strengths, matrix.resistance):
                for offset in range(0, len(raw), chunk_bytes): yield raw[offset:offset + chunk_bytes]

    def clear(self):
        # Native clear deletes every live contact, preserving monotonic IDs.
        while self._slots: del self[next(iter(self._slots))]
    def close(self):
        with self._lock:
            if self._busy: raise RuntimeError("cannot close active Ultra packed graph")
            self._busy, self._closed = True, True
            try:
                blocks, self._blocks = self._blocks, {}
                self._slots.clear()
                for block in blocks.values(): self._retire_block(block)
                self._cleanup(committed=True)
            finally: self._busy = False
