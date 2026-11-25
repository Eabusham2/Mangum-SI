"""Source-bound episodes in the actual Ultra VSA/contact authorities.

Context binding adds distributed neural assemblies and real learned links to
the existing memory substrate. It neither stores duplicate conversation text
nor retrieves text as an answer. The original content assembly remains intact;
partial cues compete/spread through the same native recall implementation.
Resident and paged metadata carry one explicitly validated source reference.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import hashlib
import json
import math

import torch
from torch.nn import functional as F


FORMAT = "omni-ultra-contextual-episode"
VERSION = 1
FIELDS = {"format", "version", "sourceRef", "sourceDigest", "contextId", "streamId",
    "sequence", "recordedAt", "sourceAssemblyId", "contextAssemblyId", "observedEntry"}


def _text(value, name):
    if type(value) is not str or not value or len(value.encode("utf-8")) > 4096 or any(ord(c) < 32 for c in value):
        raise ValueError("Ultra episode " + name + " must be a bounded identifier")
    return value


def _digest(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Ultra episode source needs an exact SHA256 digest")
    return value


def validate_episode_metadata(value):
    if not isinstance(value, Mapping) or set(value) != FIELDS:
        raise ValueError("Ultra episode metadata fields are invalid")
    data = dict(value)
    if data["format"] != FORMAT or type(data["version"]) is not int or data["version"] != VERSION:
        raise ValueError("Ultra episode format is unsupported")
    for field in ("sourceRef", "contextId", "streamId", "sourceAssemblyId", "contextAssemblyId"):
        _text(data[field], field)
    _digest(data["sourceDigest"])
    if type(data["sequence"]) is not int or not 0 <= data["sequence"] <= (1 << 53) - 1:
        raise ValueError("Ultra episode sequence must be an exact nonnegative ordinal")
    recorded = _text(data["recordedAt"], "recorded time")
    stamp = datetime.fromisoformat(recorded.replace("Z", "+00:00"))
    if stamp.tzinfo is None or not math.isfinite(stamp.timestamp()):
        raise ValueError("Ultra episode time requires its actual timezone")
    if data["observedEntry"] is not True:
        raise ValueError("imagined/predicted data cannot claim an observed source entry")
    return data


def _key(prefix, value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return prefix + hashlib.sha256(payload.encode()).hexdigest()


def _identity(fingerprint):
    return hashlib.sha256(("assembly:" + hashlib.sha256(fingerprint.encode()).hexdigest()).encode("ascii")).hexdigest()[:24]


def context_identity(context_id):
    return _identity(_key("ultra-context:", _text(context_id, "context")))


def _source_check(memory, source_check, reference, digest):
    if not callable(source_check):
        raise ValueError("Ultra episode admission needs an authenticated source resolver")
    # The callback may read its source ledger, not reenter neural mutation.
    memory._admitting = True
    try:
        if source_check(reference, digest) is not True:
            raise ValueError("Ultra episode source address/digest is unavailable or changed")
    finally:
        memory._admitting = False


def _bound(memory, content, context):
    dimensions = memory.space.dimensions
    content = content.detach().cpu().float().reshape(-1)
    context = context.detach().cpu().float().reshape(-1)
    if content.numel() != dimensions or context.numel() != dimensions:
        raise ValueError("Ultra contextual cue geometry differs from its substrate")
    if not bool(torch.isfinite(content).all()) or not bool(torch.isfinite(context).all()):
        raise ValueError("Ultra contextual cue contains nonfinite activity")
    content = F.normalize(content.reshape(1, -1), dim=-1)[0]
    context = F.normalize(context.reshape(1, -1), dim=-1)[0]
    binding = memory.space.bind(content, context) * math.sqrt(dimensions)
    return F.normalize((content + binding + context * .5).reshape(1, -1), dim=-1)[0]


def admit_contextual_episode(memory, *, source_ref, source_digest, context_id,
        stream_id, sequence, recorded_at, source_assembly_id, source_check):
    """Called under the real substrate activity boundary and source commit.

    A failed partial native write requires reload of the last atomic source
    boundary. It is never mistaken for a completed idempotent episode.
    """
    if getattr(memory, "_ultra_episode_recovery_required", False):
        raise RuntimeError("Ultra episode admission requires reloading its last committed source boundary")
    context_fingerprint = _key("ultra-context:", _text(context_id, "context"))
    context_assembly = _identity(context_fingerprint)
    metadata = validate_episode_metadata(dict(format=FORMAT, version=VERSION,
        sourceRef=source_ref, sourceDigest=source_digest, contextId=context_id, streamId=stream_id,
        sequence=sequence, recordedAt=recorded_at, sourceAssemblyId=source_assembly_id,
        contextAssemblyId=context_assembly, observedEntry=True))
    fingerprint = _key("ultra-episode:", [source_ref, context_id, stream_id, sequence])
    identifier = _identity(fingerprint)
    _source_check(memory, source_check, source_ref, source_digest)
    previous = memory.assembly_by_id.get(identifier)
    if previous is not None:
        if validate_episode_metadata(previous.get("ultra_episode")) != metadata:
            raise ValueError("Ultra episode identity conflicts with retained source/context")
        return {"assemblyId": identifier, "contextAssemblyId": context_assembly,
            "duplicate": True, "sourceRef": source_ref, "sourceDigest": source_digest}
    source = memory.assembly_by_id.get(source_assembly_id)
    if source is None or source_assembly_id not in memory.assembly_vectors:
        raise ValueError("Ultra episode must reference an existing learned content assembly")
    scratch = memory._internal_resources.acquire(32768 + 64 * memory.space.dimensions,
        "Ultra contextual episode source/cue workspace")
    mutated = committed = False
    try:
        timestamp = datetime.fromisoformat(recorded_at.replace("Z", "+00:00")).timestamp()
        source_vector = memory.assembly_vectors[source_assembly_id]
        if context_assembly not in memory.assembly_vectors:
            context_vector = memory.space.symbol(context_fingerprint)
            mutated = True
            memory._store_assembly(context_fingerprint, kind="ultra-context", source="episodic-index",
                source_label="context", retain_source_text=False, importance=.5,
                labels_override=("context-binding",), vector_override=context_vector, timestamp=timestamp)
        context_vector = memory.assembly_vectors[context_assembly]
        bound = _bound(memory, source_vector, context_vector)
        mutated = True
        record, _vector, _created = memory._store_assembly(fingerprint,
            kind="ultra-episode", source="episodic-index", source_label="contextual experience",
            retain_source_text=False, importance=float(source.get("importance", .5)),
            child_ids=(source_assembly_id, context_assembly), labels_override=("episodic-experience",),
            vector_override=bound, timestamp=timestamp)
        if record["id"] != identifier:
            raise ValueError("Ultra episode native assembly identity differs")
        memory._edit_assembly_by_id(identifier, lambda value: value.update(ultra_episode=metadata))
        committed = True
        return {"assemblyId": identifier, "contextAssemblyId": context_assembly,
            "duplicate": False, "sourceRef": source_ref, "sourceDigest": source_digest}
    except BaseException:
        if mutated:
            memory._ultra_episode_recovery_required = True
        raise
    finally:
        memory._retired.append(scratch)
        memory._cleanup(committed=committed)


def recall_contextual_episode(memory, cue, *, context_id, workspace_slots=None,
        record_activity=True, cancelled=None):
    if getattr(memory, "_ultra_episode_recovery_required", False):
        raise RuntimeError("Ultra contextual recall requires its last committed source boundary")
    identifier = context_identity(context_id)
    if identifier not in memory.assembly_vectors:
        return memory.recall_vector(cue, workspace_slots=workspace_slots,
            record_activity=record_activity, cancelled=cancelled)
    scratch = memory._internal_resources.acquire(16384 + 64 * memory.space.dimensions,
        "Ultra contextual partial-cue workspace")
    try:
        query = _bound(memory, cue, memory.assembly_vectors[identifier])
        # Same native recurrent competition/completion, not a source-text or
        # exact-key answer lookup. No top-k cap is introduced here.
        return memory.recall_vector(query, workspace_slots=workspace_slots,
            record_activity=record_activity, cancelled=cancelled)
    finally:
        memory._retired.append(scratch)
        memory._cleanup(committed=False)
