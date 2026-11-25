"""Exact active Store2 read proof retained through a composing final CAS."""
from __future__ import annotations

from pathlib import Path
from contextlib import ExitStack
import hashlib
import os

from .ultra_state_store import UltraStateStore, StatePointer, VerifiedBlob, ByteSource, _OWNER_FORMAT, _GENERATION_FORMAT, VERSION
from .ultra_whole_brain_catalog import _SourceGuard, _identity
from .whole_brain_catalog import read_owned_json


class _GuardResources:
    def __init__(self, hooks): self.hooks = hooks
    def reserve_ram(self, size, purpose): return self.hooks.acquire(size, purpose)


class UltraVerifiedStoreSource:
    """Not serializable authority: exact Store, pointer, thread and live phase."""
    def __init__(self, store, *, resources, retain):
        if type(store) is not UltraStateStore or store._closed:
            raise TypeError("verified composed source needs an actual open StateStore")
        self.store, self._scope, self._store_root = store, store.owner_scope, Path(store.root)
        self.pointer, self.manifest, self._inventory, self._verified, self._used = None, None, {}, {}, False
        self._guard = _SourceGuard(store.root, _GuardResources(resources), retain)

    def __enter__(self): self._guard.__enter__(); return self
    def __exit__(self, *_): self.close()

    def _store_owned(self, store, pointer):
        self._guard._owned()
        if (store is not self.store or store._closed or store.owner_scope != self._scope
                or Path(store.root) != self._store_root or type(pointer) is not StatePointer
                or pointer.owner_scope != self._scope):
            raise ValueError("verified composed source lost its exact Store/pointer owner")

    def begin(self, store, pointer):
        self._store_owned(store, pointer)
        if self._used: raise RuntimeError("verified composed source is single-use")
        self._used, self.pointer = True, pointer
        def metadata(relative, expected_sha=None):
            self._guard.prepare(relative)
            return read_owned_json(self._guard.engine, relative, admit=self._guard.admit,
                expected_sha=expected_sha, _verified_source=self._guard)[0]
        if metadata("OWNER.json") != {"format": _OWNER_FORMAT, "version": VERSION, "owner": self._scope}:
            raise ValueError("verified composed source owner marker differs")
        prefix = pointer.generation + "/"
        if metadata(prefix + "generation.json") != {"format": _GENERATION_FORMAT, "version": VERSION,
                "owner": self._scope, "generation": pointer.generation, "revision": pointer.revision}:
            raise ValueError("verified composed source generation marker differs")
        self.manifest = metadata(prefix + "manifest.json", pointer.manifest_sha256)
        self._inventory = {item["sha256"]: item["size"] for item in self.manifest["blobs"]}

    def prepare_blob(self, store, pointer, digest, size):
        self._store_owned(store, pointer)
        if pointer != self.pointer or self.manifest is None or self._inventory.get(digest) != size:
            raise ValueError("verified composed byte source is outside its exact saved inventory")
        self._guard.prepare(pointer.generation + "/blobs/" + digest + ".bin")

    def record_blob(self, store, pointer, digest, descriptor, before, verified):
        self._store_owned(store, pointer)
        if pointer != self.pointer: raise ValueError("verified composed byte source changed pointer")
        self._guard.record(pointer.generation + "/blobs/" + digest + ".bin", descriptor, before, digest)
        if type(verified) is not VerifiedBlob or verified.store is not store or verified.pointer != pointer or verified.sha256 != digest:
            raise ValueError("verified composed source has a foreign byte reference")
        self._verified[digest] = verified

    def seal(self): return self._guard.seal()

    def validate(self):
        if self.pointer is None: raise RuntimeError("verified composed source has no completed read")
        self._store_owned(self.store, self.pointer)
        return self._guard.validate()

    def byte_source(self, blob, chunk_bytes):
        self._store_owned(self.store, self.pointer)
        if self._guard._building or type(blob) is not VerifiedBlob or self._verified.get(blob.sha256) is not blob:
            raise ValueError("composed stream requires its actual held verified byte leaf")
        def chunks():
            self._store_owned(self.store, self.pointer)
            relative = self.pointer.generation + "/blobs/" + blob.sha256 + ".bin"
            signature, checksum = self._guard.records[relative]
            with ExitStack() as scopes:
                generation = scopes.enter_context(self._guard.directory.child(self.pointer.generation))
                directory = scopes.enter_context(generation.child("blobs"))
                descriptor = directory.open(blob.sha256 + ".bin")
                try:
                    if _identity(os.fstat(descriptor)) != signature or checksum != blob.sha256:
                        raise ValueError("composed verified byte source changed after its exact read")
                    digest, remaining = hashlib.sha256(), blob.size
                    for expected in blob.chunk_hashes:
                        block = self.store._read_exact(descriptor, min(remaining, self.store.chunk_bytes))
                        if hashlib.sha256(block).hexdigest() != expected: raise ValueError("composed verified byte page checksum changed")
                        digest.update(block); remaining -= len(block)
                        for start in range(0, len(block), chunk_bytes): yield block[start:start + chunk_bytes]
                    if remaining or os.read(descriptor, 1) or digest.hexdigest() != blob.sha256 or _identity(os.fstat(descriptor)) != signature:
                        raise ValueError("composed verified byte source digest or identity changed")
                finally: os.close(descriptor)
        return ByteSource(blob.size, chunks)

    def close(self):
        self.manifest = None; self._inventory.clear(); self._verified.clear()
        return self._guard.close()


__all__ = ["UltraVerifiedStoreSource"]
