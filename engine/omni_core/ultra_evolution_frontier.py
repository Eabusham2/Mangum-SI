"""Read-only exact native evolution baseline over all retained component state.

This is a logical SHA, not a newly saved parent or an estimate from UI sizing.
The complete owner's real all-domain gates, neural streams, native memory,
accepted working state, host activity/private RNG and SQL rows participate.
Event-log append history is intentionally not rolled back by evolution.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import math
import struct

from .ultra_state_store import ByteSource, VerifiedBlob
from .ultra_host_activity_state import host_activity_boundary, metadata_bound, canonical
from .ultra_complete_state import owned_complete_state, _SOURCE_FIELDS, _source_view
from .ultra_complete_group import UltraCompleteStateGroup
from .ultra_substrate_mutation_group import UltraMemoryMutationGroup
from .ultra_sqlite_state import sqlite_source_boundary


def _hash_value(digest, value, *, chunk_bytes=65536, depth=0):
    if depth > 128: raise ValueError("native evolution state nesting exceeds its closed typed format")
    kind = type(value)
    if kind is ByteSource or kind is VerifiedBlob:
        digest.update(b"b" + struct.pack("<Q", value.size))
        total = 0
        source = value._chunks(chunk_bytes) if kind is ByteSource else value.iter_chunks()
        for block in source:
            if type(block) is not bytes or not block or len(block) > chunk_bytes:
                raise ValueError("native evolution byte source violated its admitted window")
            total += len(block)
            if total > value.size: raise ValueError("native evolution byte source grew")
            digest.update(block)
        if total != value.size: raise ValueError("native evolution byte source ended early")
        return
    if kind is bytes:
        digest.update(b"b" + struct.pack("<Q", len(value)))
        for offset in range(0, len(value), chunk_bytes): digest.update(value[offset:offset + chunk_bytes])
        return
    if kind is str:
        size = sum(len(value[offset:offset + 4096].encode("utf-8")) for offset in range(0, len(value), 4096))
        digest.update(b"s" + struct.pack("<Q", size))
        for offset in range(0, len(value), 4096): digest.update(value[offset:offset + 4096].encode("utf-8"))
        return
    if value is None: digest.update(b"n"); return
    if kind is bool: digest.update(b"t" if value else b"f"); return
    if kind is int:
        if value.bit_length() > 4096: raise ValueError("native evolution integer exceeds its exact typed field")
        raw = str(value).encode(); digest.update(b"i" + struct.pack("<Q", len(raw)) + raw); return
    if kind is float:
        if not math.isfinite(value): raise ValueError("native evolution activity is nonfinite")
        digest.update(b"d" + struct.pack("<d", value)); return
    if kind is dict:
        if any(type(key) is not str for key in value): raise ValueError("native evolution field names must be exact strings")
        digest.update(b"m" + struct.pack("<Q", len(value)))
        for key in sorted(value):
            _hash_value(digest, key, chunk_bytes=chunk_bytes, depth=depth + 1)
            _hash_value(digest, value[key], chunk_bytes=chunk_bytes, depth=depth + 1)
        return
    if kind in (tuple, list):
        digest.update((b"u" if kind is tuple else b"l") + struct.pack("<Q", len(value)))
        for item in value: _hash_value(digest, item, chunk_bytes=chunk_bytes, depth=depth + 1)
        return
    raise ValueError("native evolution cannot hash an arbitrary executable state object")


def native_evolution_frontier(brain):
    """Hash one actual complete logical frontier without writing a generation."""
    owner = owned_complete_state(brain)
    owners = owner.all_owners() if callable(getattr(owner, "all_owners", None)) else (owner,)
    memories = tuple({id(value.brain.memory): value.brain.memory for value in owners}.values())
    group = UltraCompleteStateGroup(owners)
    memory = UltraMemoryMutationGroup(memories, brain.engine_path / "evolution-frontier-unused")
    digest = hashlib.sha256()
    with group, ExitStack() as scopes:
        # This collective setup has no callbacks. Every memory root is denied
        # mutation before the neural adapter's first metadata admission.
        scopes.enter_context(memory.fence("evolution-readonly-frontier"))
        neural = scopes.enter_context(owner.neural.save_boundary(_execution_receipts=group.receipts))
        _hash_value(digest, ("native-neural", neural.read_only_state(revision=0)))
        validators = [neural.validate]
        for ordinal, component in enumerate(owners):
            current, host = component.brain, component.host
            # The complete2 host has an actual fresh bridge plus the original
            # parent domains. Its host activity belongs to that bridge, while
            # all preserved child activity is visited independently below.
            actual_host = getattr(host, "bridge_host", host)
            size = 16 * 1024 * 1024 + sum(metadata_bound(current.__dict__.get(name)) for name in _SOURCE_FIELDS) * 4
            lease = component.resources.hooks().acquire(size, "Ultra exact evolution retained source frontier")
            scopes.callback(lease.release)
            activity = scopes.enter_context(host_activity_boundary(current, actual_host, resources=component.resources.hooks()))
            replay = scopes.enter_context(sqlite_source_boundary(current.replay, "replay", resources=component.resources.hooks()))
            working = scopes.enter_context(sqlite_source_boundary(current.paged_working_memory, "working", resources=component.resources.hooks()))
            from .ultra_checkpoint_noop import source_boundary_sha256
            source_digest = source_boundary_sha256(_source_view(current))
            _hash_value(digest, ("component", ordinal, current.brain_id, source_digest,
                activity.capture(), replay.capture(), working.capture(), current.memory._capture(65536),
                group.accepted[id(component)][2], current.conversation.integrity(),
                bool(current._fresh_attention_paged_clear_pending)))
            validators.extend((activity.validate, replay.validate, working.validate))
            def validate_metadata(current=current, expected=source_digest):
                if source_boundary_sha256(_source_view(current)) != expected:
                    raise ValueError("native evolution source/context changed during baseline capture")
            validators.append(validate_metadata)
        for validate in validators: validate()
        value = {"format": "omni-ultra-evolution-live-frontier", "version": 1, "brainId": brain.brain_id,
            "sha256": digest.hexdigest(), "componentCount": len(owners), "logicalNativeStateIncluded": True,
            "eventLogRolledBack": False}
        # Return only a scalar receipt. Borrowed streams and reader pins never
        # escape their exact actual writer/fence/retirement lifetimes.
        return value


__all__ = ["native_evolution_frontier"]
