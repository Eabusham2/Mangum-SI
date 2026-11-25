"""Admitted private resident generations for saturation-created contacts.

Resident owner2 serialization is unchanged. A larger immutable packed/contact
and int16 generation receives its complete future resident charge before it is
allocated. Additional COW learning scratch is admitted as the staged topology
grows; neither the initial owner lease nor the original scratch is stretched
silently. The Torch owner alone publishes the final generation and lease.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass

from . import ultra_torch as base
from .ultra_temporal import UltraTemporalCleanupError


class LeaseGroup:
    """Ordered retryable release; every unretired lease remains reachable."""
    def __init__(self, leases):
        self.leases, self.position = tuple(lease for lease in leases if lease is not None), 0

    def release(self):
        while self.position < len(self.leases):
            self.leases[self.position].release()
            self.position += 1


@dataclass(eq=False)
class PreparedGrowth:
    matrix: object
    credits: array
    lease: object
    resident_bytes: int
    adopted: bool = False


def _parallel_bytes(count, *, flags):
    return count * (24 + int(flags)) + sum((count * bits + 7) // 8 for bits in (2, 5, 4))


class ResidentGrowthAdmission:
    """One explicit owner-capability-scoped private replacement boundary."""
    def __init__(self, owner, capability):
        owner._require_capability(capability)
        if owner._paged_activity_state:
            raise ValueError("resident growth admission cannot charge paged activity as RAM")
        self.owner, self.capability = owner, capability
        self.state = list(owner._owned_payload())
        self.initial_packed = sum(value.packed_authoritative_bytes for value in self.state[:2] if value is not None)
        self.initial_credits = len(self.state[2]) + len(self.state[3])
        self.lease, self.resident_bytes = None, 0
        self.scratch, self.scratch_bytes = [], 0
        self.prepared = []

    def _check(self):
        self.owner._require_capability(self.capability)

    def sync(self, *, bias, matrix, credits, rows):
        self._check()
        matrix_index, credit_index, row_index = (1, 3, 5) if bias else (0, 2, 4)
        previous = self.state[matrix_index]
        self.state[matrix_index], self.state[credit_index], self.state[row_index] = matrix, credits, rows
        canonical = self.owner.bias_matrix if bias else self.owner.matrix
        if previous is not None and previous is not canonical and previous is not matrix:
            readers = base._matrix_readers(previous)
            if readers:
                self.owner._retire(base._PackedOwnerResources(None, readers), previous, 0,
                    capability=self.capability, committed=False)

    def prepare(self, *, bias, matrix, credits, rows, contacts):
        self._check()
        self.sync(bias=bias, matrix=matrix, credits=credits, rows=rows)
        count = len(contacts)
        if not count:
            raise ValueError("resident growth requires an admitted nonempty contact batch")
        slots = getattr(matrix.parallel, "slots", len(matrix.parallel))
        predicted = (matrix.packed_authoritative_bytes - matrix.parallel.packed_authoritative_bytes +
                     _parallel_bytes(slots + count, flags=hasattr(matrix.parallel, "slots")))
        other_matrix = self.state[0 if bias else 1]
        other_credits = self.state[2 if bias else 3]
        all_packed = predicted + (0 if other_matrix is None else other_matrix.packed_authoritative_bytes)
        all_credits = len(credits) + count + len(other_credits)
        resident_bytes = all_packed + all_credits * 2 + len(self.state[4]) + len(self.state[5]) + 4112
        # Match the existing resident COW copy envelope as it expands. This is
        # temporary admission, released at this logical learning boundary.
        needed = max(0, all_packed - self.initial_packed) * 3 + max(0, all_credits - self.initial_credits) * 2
        if needed > self.scratch_bytes:
            delta = needed - self.scratch_bytes
            lease = self.owner.resources.acquire(delta + 256, "Ultra incremental saturation COW learning scratch")
            self.scratch.append((lease, delta + 256))
            self.scratch_bytes = needed
        lease = self.owner.resources.acquire(resident_bytes, "Ultra persistent saturation-grown packed generation")
        appended = None
        try:
            appended = matrix.with_parallel_contacts(contacts)
            if appended.packed_authoritative_bytes != predicted:
                raise ValueError("resident parallel growth codec does not match admitted byte geometry")
            extended = array("h", credits)
            extended.extend(array("h", [0]) * count)
            prepared = PreparedGrowth(appended, extended, lease, resident_bytes)
            self.prepared.append(prepared)
            return prepared
        except BaseException as error:
            result = getattr(error, "result_owner", None)
            readers = base._matrix_readers(appended, result)
            self.owner._retire(base._PackedOwnerResources(lease, readers), (appended, result), resident_bytes,
                capability=self.capability, committed=False)
            if isinstance(error, UltraTemporalCleanupError):
                error.committed = False
                error.operation = "resident-saturation-staging"
            raise

    def adopt(self, prepared, *, bias, matrix, credits, rows):
        self._check()
        if (not any(value is prepared for value in self.prepared) or prepared.adopted or
                matrix is not prepared.matrix or credits is not prepared.credits):
            raise ValueError("resident saturation candidate is not owned by this boundary")
        old_lease, old_bytes = self.lease, self.resident_bytes
        old_state = tuple(self.state)
        # Keep the new charge reachable before retiring any previous private
        # generation; a cleanup fault cannot strand the adopted staged bytes.
        self.lease, self.resident_bytes = prepared.lease, prepared.resident_bytes
        prepared.adopted = True
        self.sync(bias=bias, matrix=matrix, credits=credits, rows=rows)
        self.prepared = [value for value in self.prepared if value is not prepared]
        if old_lease is not None:
            self.owner._retire(old_lease, old_state, old_bytes, capability=self.capability, committed=False)

    def take_resident_lease(self):
        self._check()
        lease, self.lease = self.lease, None
        return lease

    def drain_retirements(self, *, abort):
        """Transfer all private charges/resources to the containing boundary."""
        self._check()
        leases = [lease for lease, _size in self.scratch]
        sizes = sum(size for _lease, size in self.scratch)
        self.scratch.clear()
        if abort and self.lease is not None:
            leases.append(self.lease)
            sizes += self.resident_bytes
            self.lease = None
        for prepared in self.prepared:
            if not prepared.adopted:
                leases.append(prepared.lease)
                sizes += prepared.resident_bytes
        resources = tuple(self.state) + tuple(prepared.matrix for prepared in self.prepared if not prepared.adopted)
        self.prepared.clear()
        return leases, sizes, resources
