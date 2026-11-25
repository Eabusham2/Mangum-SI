"""Typed reuse of actual held checkpoint phases by the canonical checksum.

This does not define a second learned-byte digest. It only supplies the exact
already-active family capabilities to ultra_native_fingerprint's unchanged
framing/stream algorithm beneath a complete2 source boundary.
"""
from __future__ import annotations
import threading


class UltraHeldFingerprintSources:
    def __init__(self, neural_boundaries, memory_boundaries):
        from .ultra_native_neural_state import _StreamedNeuralSaveBoundary
        from .ultra_substrate_checkpoint import UltraSubstrateSaveBoundary
        self.neural, self.memory = tuple(neural_boundaries), tuple(memory_boundaries)
        if (not self.neural or any(type(value) is not _StreamedNeuralSaveBoundary for value in self.neural)
                or any(type(value) is not UltraSubstrateSaveBoundary for value in self.memory)
                or len({id(value) for value in (*self.neural, *self.memory)}) != len(self.neural) + len(self.memory)):
            raise ValueError("held learned fingerprint requires exact distinct live family source boundaries")
        self.thread = threading.get_ident()

    def validate(self):
        if threading.get_ident() != self.thread: raise RuntimeError("held fingerprint sources belong to another thread")
        for value in (*self.neural, *self.memory): value.validate()

    def capabilities(self, owners):
        self.validate()
        actual = {}
        for boundary in self.neural:
            for owner in (*boundary._closure.projections, *boundary._closure.recurrences, *boundary._closure.cortical):
                capability = boundary._capabilities.get(id(owner))
                if capability is None or id(owner) in actual:
                    raise ValueError("held fingerprint source omits or repeats an actual learned family capability")
                actual[id(owner)] = capability
        for boundary in self.memory:
            owner, capability = boundary.source, boundary.source._parameter_capability
            if capability is None or id(owner) in actual: raise ValueError("held memory fingerprint has another exact phase owner")
            actual[id(owner)] = capability
        if set(actual) != {id(owner) for owner in owners}:
            raise ValueError("held fingerprint does not close every actual global learned owner exactly once")
        return actual


__all__ = ["UltraHeldFingerprintSources"]
