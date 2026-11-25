"""Exact immutable ORIGINAL custody plus a writable private native candidate.

A writable candidate may advance its own complete parent. That does not make
its original copied brain.json unchanged: only the separately held immutable
source continues to assert the old source hash. Both stages share the actual
parent RCC policy and remain distinct owned lifetimes, not caller booleans.
"""
from __future__ import annotations

from pathlib import Path
import threading

from .ultra_private_parent import UltraPrivateParentSource, stage_private_parent_source
from .ultra_evolution_checkpoint import UltraEvolutionCheckpointSource
from .ultra_parent_rebind import _Stage, _close_stage

_KEY = object()


class UltraEvolutionCustodyError(ValueError): pass


class UltraEvolutionPrivateStage:
    def __init__(self, key, checkpoint, writable, transfer, policy):
        if key is not _KEY or type(checkpoint) is not UltraEvolutionCheckpointSource or type(writable) is not UltraPrivateParentSource:
            raise UltraEvolutionCustodyError("native evolution needs issued exact private source custody")
        original = checkpoint.source
        self._key, self.original, self.writable, self.policy = key, original, writable, policy
        self.checkpoint, self.transfer = checkpoint, transfer
        self._thread, self._closed, self._mutating = threading.get_ident(), False, False
        self._brain, self._host = writable.brain, writable.host
        self._identity = (id(original), id(writable), id(checkpoint), id(transfer), id(policy), id(self._brain), id(self._host),
            original.metadata_sha256, original.complete_pointer, writable.storage_path, writable.region_id)

    @classmethod
    def restore(cls, original_engine, writable_storage, region_id, *, policy):
        checkpoint = writable = transfer = None
        try:
            checkpoint = UltraEvolutionCheckpointSource.open(original_engine, region_id, policy=policy)
            writable = stage_private_parent_source(checkpoint.engine, writable_storage, region_id, policy=policy)
            transfer = _Stage(checkpoint.engine, writable.engine, policy)
            for relative, path, _identity, digest in checkpoint.holdouts._files:
                target = writable.engine / relative
                if target.exists():
                    from .ultra_parent_rebind import _file
                    _file(target, expected=digest)
                else: transfer.copy(path, relative, expected=digest)
            transfer.validate_sources(); checkpoint.validate()
            writable.restore()
            result = cls(_KEY, checkpoint, writable, transfer, policy)
            result.validate()
            return result
        except BaseException as error:
            # Retain exact cleanup custody if a constructor already created a
            # component or a file lease refuses retirement. No source bytes
            # are deleted as a way of manufacturing successful cleanup.
            pending = []
            for source in (writable, transfer, checkpoint):
                if source is not None:
                    try: source.close()
                    except BaseException: pending.append(source)
            if pending:
                retirement = _StageRetirement(pending)
                error.retirement_owner = retirement
            raise

    def validate(self):
        if self._key is not _KEY or self._closed or self._thread != threading.get_ident():
            raise UltraEvolutionCustodyError("native evolution source is closed or belongs to another writer")
        original, writable = self.original, self.writable
        if (type(original) is not UltraPrivateParentSource or type(writable) is not UltraPrivateParentSource or
                (id(original), id(writable), id(self.checkpoint), id(self.transfer), id(self.policy), id(self._brain), id(self._host),
                    original.metadata_sha256, original.complete_pointer, writable.storage_path, writable.region_id) != self._identity):
            raise UltraEvolutionCustodyError("native evolution source/host custody changed")
        self.checkpoint.validate(); self.transfer.validate_sources()
        writable._require()
        from .ultra_native_brain_host import UltraNativeBrainHost
        from .ultra_connected_host import UltraConnectedBrainHost
        if (writable.brain is not self._brain or writable.host is not self._host or
                type(self._host) not in (UltraNativeBrainHost, UltraConnectedBrainHost) or
                self._brain.__dict__.get("_ultra_private_parent_source") is not writable or
                self._brain.resource_policy is not self.policy or self._host.resources.policy is not self.policy or
                Path(self._brain.engine_path) != writable.engine or Path(self._brain.storage_path) != writable.storage_path or
                writable.source_engine != original.engine or writable.parent_id != original.parent_id or
                writable.metadata_sha256 != original.metadata_sha256):
            raise UltraEvolutionCustodyError("native candidate no longer owns its exact isolated shared-policy host")
        if not self._mutating: writable.validate()
        return True

    def begin_mutation(self):
        self.validate()
        self._mutating = True
        return self._brain

    @property
    def brain(self):
        self.validate()
        return self._brain

    @property
    def original_metadata(self):
        self.validate()
        return self.original.metadata

    def snapshot_current(self, destination_storage, region_id):
        """Issue a NEW exact saved source, never relabel the old frozen copy."""
        self.validate()
        source = UltraEvolutionCheckpointSource.stage(self.writable.engine, destination_storage, region_id, policy=self.policy)
        try:
            source.validate()
            self.validate()
            return source
        except BaseException as error:
            try: source.close()
            except BaseException as cleanup:
                error.retirement_owner = _StageRetirement((source,))
                error.cleanup_error = cleanup
            raise

    def close(self):
        if self._closed: return
        if self._thread != threading.get_ident():
            raise UltraEvolutionCustodyError("native evolution retirement belongs to its original writer")
        try:
            self.writable.close()
            _close_stage(self.transfer)
            self.checkpoint.close()
            self._closed = True
        except BaseException as error:
            error.retirement_owner = self
            raise


class _StageRetirement:
    def __init__(self, sources): self.sources = list(sources)

    def close(self):
        try:
            while self.sources:
                self.sources[0].close()
                self.sources.pop(0)
        except BaseException as error:
            error.retirement_owner = self
            raise
