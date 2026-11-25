"""Contrast real image views against existing committed native afterimages.

There is no new permanent memory bank or external encoder. Frozen negatives
are temporary activity from the current brain's authenticated saved generation.
Their lifetime, transfer scratch and extra view work use its resource policy.
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import struct
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
from torch.nn import functional as F


METHOD = "native-image-afterimage-contrastive-v1"
_SHA = re.compile(r"[a-f0-9]{64}")
_LIFETIME = ContextVar("native_image_contrastive_lifetime", default=None)
_BLOB_PROOFS = OrderedDict()  # Bounded immutable-file verification cache, not learned state.


def _stamp(path):
    value = Path(path).stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _hash_file(path, boundary):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            boundary()
            block = handle.read(1024 * 1024)
            if not block: break
            digest.update(block)
    return digest.hexdigest()


def verified_image_source(path, expected, policy, boundary):
    resolved = Path(path).resolve(strict=True)
    before = _stamp(resolved)
    with policy.reserve_ram(2 * 1024 * 1024 + 4096, "image source identity transfer"):
        digest = _hash_file(resolved, boundary)
    if before != _stamp(resolved):
        raise ValueError("image source changed while its identity was read")
    if expected and (not _SHA.fullmatch(expected) or expected != digest):
        raise ValueError("image bytes do not match the declared source identity")
    return {"path": resolved, "sha256": digest, "stamp": before}


def require_image_source(source):
    if source["stamp"] != _stamp(source["path"]):
        raise ValueError("image source changed before its native view was decoded")


def image_assembly_identity(source_sha256, suffix):
    fingerprint = hashlib.sha256(("sensory:image:" + source_sha256 + ":" + suffix).encode()).hexdigest()
    return hashlib.sha256(("assembly:" + fingerprint).encode("ascii")).hexdigest()[:24]


def _eligible_image(item, current_sha256, excluded_assemblies):
    if (not isinstance(item, dict) or item.get("source") != "media-image"
            or type(item.get("imageSourceIdentityVersion")) is not int or item["imageSourceIdentityVersion"] != 1):
        return False
    source, assembly, identifier = item.get("imageSourceSha256"), item.get("assemblyId"), item.get("id")
    return (isinstance(source, str) and bool(_SHA.fullmatch(source)) and source != current_sha256
        and isinstance(assembly, str) and bool(assembly) and assembly not in excluded_assemblies
        and isinstance(identifier, str) and bool(identifier))


def select_image_afterimages(items, current_sha256, excluded_assemblies, maximum):
    """Newest distinct committed images, never the current source or episode."""
    if not _SHA.fullmatch(current_sha256) or type(maximum) is not int or maximum < 0:
        raise ValueError("contrastive source identity or cohort capacity is invalid")
    chosen, seen_sources, seen_assemblies = [], set(), set()
    for index in range(len(items) - 1, -1, -1):
        item = items[index]
        if not _eligible_image(item, current_sha256, excluded_assemblies): continue
        source, assembly, identifier = item.get("imageSourceSha256"), item.get("assemblyId"), item.get("id")
        if source in seen_sources or assembly in seen_assemblies: continue
        seen_sources.add(source); seen_assemblies.add(assembly)
        if len(chosen) < maximum:
            chosen.append({"row": index, "id": identifier, "assemblyId": assembly, "sourceSha256": source})
    return chosen, len(seen_sources)


def tag_image_afterimage(lifecycle, sensory, source_sha256):
    if not _SHA.fullmatch(source_sha256): raise ValueError("image afterimage lacks an exact source identity")
    identifier = (sensory.get("memorySettling") or {}).get("afterimageId")
    if not identifier: return False  # Settling did not retain a transient afterimage.
    for item in lifecycle.afterimage_items:
        if item.get("id") == identifier:
            if item.get("assemblyId") != sensory["assemblyId"] or item.get("source") != "media-image":
                raise ValueError("image afterimage attribution changed")
            item.update(imageSourceIdentityVersion=1, imageSourceSha256=source_sha256)
            return True
    raise ValueError("retained image afterimage is missing its native activity owner")


def mild_image_view(target, perturbation):
    if (target.shape != perturbation.shape or not bool(torch.isfinite(target).all())
            or not bool(torch.isfinite(perturbation).all())):
        raise ValueError("image view perturbation does not match the real source")
    # Preserve all pixels/orientation. No labels, mirrored text or large crop.
    return (target + 0.02 * perturbation).clamp(-1.0, 1.0)


def image_contrastive_loss(anchor, positive, negatives, *, temperature=0.2):
    if (anchor.ndim != 2 or not anchor.shape[0] or not anchor.shape[1]
            or positive.shape != anchor.shape or negatives.ndim != 2
            or negatives.shape[1] != anchor.shape[1] or not 0 < temperature < float("inf")
            or any(not bool(torch.isfinite(value).all()) for value in (anchor, positive, negatives))):
        raise ValueError("image contrastive activity shape or value is invalid")
    if negatives.shape[0] == 0: return None
    first, second = F.normalize(anchor, dim=-1), F.normalize(positive, dim=-1)
    recalled = F.normalize(negatives.detach(), dim=-1)
    positive_score = (first * second).sum(dim=-1, keepdim=True) / temperature
    targets = torch.zeros(anchor.shape[0], dtype=torch.long, device=anchor.device)
    return 0.5 * (F.cross_entropy(torch.cat((positive_score, first @ recalled.T / temperature), dim=1), targets)
        + F.cross_entropy(torch.cat((positive_score, second @ recalled.T / temperature), dim=1), targets))


def safe_contrastive_receipt(value):
    """Optional additive coverage fields; old media receipts stay unchanged."""
    if not isinstance(value, dict) or value.get("method") != METHOD:
        raise ValueError("image contrastive receipt method is invalid")
    result = {"method": METHOD}
    for key in ("appliedSteps", "skippedSteps", "negativePairs", "zeroNegativeRecords"):
        count = value.get(key)
        if type(count) is not int or not 0 <= count <= (1 << 63) - 1:
            raise ValueError("image contrastive receipt counter is invalid")
        result[key] = count
    for key in ("selectedImages", "eligibleImages"):
        if key in value:
            if type(value[key]) is not int or value[key] < 0:
                raise ValueError("image contrastive cohort count is invalid")
            result[key] = value[key]
    if "selectedImages" in result:
        selected = result["selectedImages"]
        if (result["negativePairs"] != 2 * selected * result["appliedSteps"]
                or selected == 0 and result["appliedSteps"] != 0
                or result["zeroNegativeRecords"] != int(selected == 0)
                or selected > 0 and result["skippedSteps"] != 0
                or selected > result.get("eligibleImages", selected)):
            raise ValueError("image contrastive receipt claims nonexistent comparisons")
    if "cohortSha256" in value:
        identity = value["cohortSha256"]
        if not isinstance(identity, str) or identity and not _SHA.fullmatch(identity):
            raise ValueError("image contrastive cohort identity is invalid")
        result["cohortSha256"] = identity
    if "reason" in value:
        if value["reason"] not in {"no-distinct-committed-image-afterimages", "contrastive-episode-ready"}:
            raise ValueError("image contrastive receipt reason is invalid")
        result["reason"] = value["reason"]
    if "selectedImages" in result:
        ready = result["selectedImages"] > 0
        if (bool(result.get("cohortSha256")) != ready
                or result.get("reason") != ("contrastive-episode-ready" if ready else "no-distinct-committed-image-afterimages")):
            raise ValueError("image contrastive receipt lacks its exact cohort disposition")
    result["learnedQualityVerified"] = False
    return result


def accumulate_contrastive_receipt(previous, record):
    value = safe_contrastive_receipt(record)
    total = safe_contrastive_receipt(previous) if previous is not None else {
        "method": METHOD, "appliedSteps": 0, "skippedSteps": 0, "negativePairs": 0, "zeroNegativeRecords": 0}
    return {"method": METHOD, "learnedQualityVerified": False, **{key: min((1 << 63) - 1, total[key] + value[key])
        for key in ("appliedSteps", "skippedSteps", "negativePairs", "zeroNegativeRecords")}}


def image_contrastive_lifetime(method):
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        owners = []
        token = _LIFETIME.set(owners)
        try: return method(*args, **kwargs)
        finally:
            try:
                for owner in reversed(owners): owner.close()
            finally: _LIFETIME.reset(token)
    return wrapped


class ImageCohort:
    def __init__(self):
        self.negatives = None
        self.stack = ExitStack()
        self.count = self.applied_steps = self.skipped_steps = 0
        self.eligible = 0
        self.cohort_sha256 = ""
        self.reason = "no-distinct-committed-image-afterimages"
        owners = _LIFETIME.get()
        if owners is None: raise RuntimeError("image cohort requires the owned media lifetime")
        owners.append(self)

    def receipt(self):
        return {"method": METHOD, "appliedSteps": self.applied_steps, "skippedSteps": self.skipped_steps,
            "negativePairs": 2 * self.count * self.applied_steps,
            "zeroNegativeRecords": int(self.count == 0), "selectedImages": self.count,
            "eligibleImages": self.eligible, "cohortSha256": self.cohort_sha256,
            "reason": self.reason, "learnedQualityVerified": False}

    def close(self):
        self.negatives = None
        self.stack.close()


@contextmanager
def _admitted_json(path, policy):
    before = _stamp(path)
    with policy.reserve_ram(before[2] * 32 + 65536, "committed image activity metadata"):
        raw = Path(path).read_bytes()
        value = json.loads(raw)
        if _stamp(path) != before: raise ValueError("committed image metadata changed during read")
        yield value, hashlib.sha256(raw).hexdigest()
        if _stamp(path) != before: raise ValueError("committed image metadata changed before cohort freeze")


def prepare_image_cohort(brain, target, source_sha256):
    """Freeze existing saved activity before any current image gradient step."""
    from .bounded_tensor_io import BoundedTensorFile

    cohort = ImageCohort()
    if target.ndim != 4 or target.shape[0] != 1:
        raise ValueError("image contrastive provenance requires one real source image")
    metadata_path = brain.engine_path / "brain.json"
    if not metadata_path.is_file(): return cohort
    policy = brain.resource_policy
    boundary = lambda: brain._check_neural_learning_boundary("image-contrastive-cohort")
    excluded = {image_assembly_identity(source_sha256, "window:1"), image_assembly_identity(source_sha256, "record")}
    live_items = brain.memory_lifecycle.afterimage_items
    if not any(_eligible_image(item, source_sha256, excluded) for item in live_items): return cohort
    with policy.reserve_ram(len(live_items) * 384 + 65536, "image activity selection"), _admitted_json(metadata_path, policy) as (saved, _metadata_sha):
        live_ids = {(item.get("id"), item.get("assemblyId"), item.get("imageSourceSha256"))
            for item in live_items if _eligible_image(item, source_sha256, excluded)}
        if saved.get("brain_id") != brain.brain_id: raise ValueError("image activity belongs to another native brain")
        items = (saved.get("memory_lifecycle") or {}).get("afterimageItems", [])
        if not isinstance(items, list): raise ValueError("committed image afterimage metadata is malformed")
        # Keep original row ordinals while refusing to resurrect expired live
        # afterimages merely because an older saved generation still has them.
        eligible_items = [item if isinstance(item, dict)
            and (item.get("id"), item.get("assemblyId"), item.get("imageSourceSha256")) in live_ids else None for item in items]
        _, eligible = select_image_afterimages(eligible_items, source_sha256, excluded, 0)
        cohort.eligible = eligible
        if not eligible: return cohort
        pager = brain.working_attention_pager
        dimensions = int(brain.config.idea_dim)
        extra_view_bytes = int(target.shape[0] * target.shape[-2] * target.shape[-1] * brain.config.modality_channels * 32)
        row_budget = dimensions * 16 + 512
        minimum = extra_view_bytes + row_budget + 65536
        pager.admit_compute(minimum, "one contrastive image episode", device=target.device)
        maximum = max(1, (int(pager.device_tile_budget_bytes) - extra_view_bytes - 65536) // row_budget)
        selected, _ = select_image_afterimages(eligible_items, source_sha256, excluded, maximum)
        pointer = saved.get("mutable_state") or {}
        if pointer != brain.mutable_state_manifest:
            raise ValueError("committed image activity pointer no longer matches the live native owner")
        generation_id = pointer.get("activeGeneration", "")
        relative = pointer.get("generationManifest")
        if (pointer.get("format") != "omni-mutable-state" or pointer.get("formatVersion") != 1
                or not isinstance(generation_id, str) or not _SHA.fullmatch(generation_id)
                or relative != "generations/%s/manifest.json" % generation_id):
            raise ValueError("image activity has no committed native generation")
        with _admitted_json(brain.engine_path / "state" / relative, policy) as (generation, manifest_sha):
            body = {key: value for key, value in generation.items() if key != "contentSha256"}
            content_sha = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            if (generation.get("format") != "omni-mutable-state" or generation.get("formatVersion") != 1
                    or not isinstance(generation.get("brainId"), str) or not generation["brainId"]
                    or manifest_sha != pointer.get("generationManifestSha256") or content_sha != generation_id
                    or generation.get("contentSha256") != generation_id or pointer.get("contentSha256") != generation_id):
                raise ValueError("image activity generation identity changed")
            role = (generation.get("roles") or {}).get("plasticity") or {}
            checksum = role.get("sha256", "")
            if not isinstance(checksum, str) or not _SHA.fullmatch(checksum) or role.get("path") != "blobs/%s.safetensors" % checksum:
                raise ValueError("image activity plasticity reference is invalid")
            blob = brain.engine_path / "state" / role["path"]
            before = _stamp(blob)
            if before[2] != role.get("bytes"): raise ValueError("image activity blob size changed")
            proof = (str(blob), checksum, before)
            with policy.reserve_ram(2 * 1024 * 1024 + 4096, "committed image activity verification"):
                if proof not in _BLOB_PROOFS:
                    if _hash_file(blob, boundary) != checksum: raise ValueError("committed image activity blob checksum mismatch")
                    _BLOB_PROOFS[proof] = True
                    while len(_BLOB_PROOFS) > 16: _BLOB_PROOFS.popitem(last=False)
            with blob.open("rb") as handle:
                prefix = handle.read(8)
                if len(prefix) != 8: raise ValueError("committed image activity header is incomplete")
                header_bytes = struct.unpack("<Q", prefix)[0]
            if header_bytes > before[2] - 8: raise ValueError("committed image activity header exceeds its file")
            with policy.reserve_ram(header_bytes * 32 + dimensions * 8 + 65536, "committed image activity row reader"):
                reader = BoundedTensorFile(blob)
                spec = reader.specs.get("memory_lifecycle.afterimage_vectors")
                if spec is None or spec.dtype != torch.float32 or spec.shape != (len(items), dimensions):
                    raise ValueError("committed image afterimages lost their exact row binding")
                required = extra_view_bytes + len(selected) * row_budget + 65536
                cohort.stack.enter_context(policy.reserve_ram(required, "frozen contrastive image activity and extra view"))
                policy.require_device(target.device, required, "contrastive image activity and extra view")
                negatives = torch.empty((len(selected), dimensions), dtype=torch.float32, device=target.device)
                with blob.open("rb") as handle:
                    for ordinal, item in enumerate(selected):
                        boundary()
                        handle.seek(spec.offset + item["row"] * dimensions * 4)
                        raw = bytearray(handle.read(dimensions * 4))
                        if len(raw) != dimensions * 4: raise ValueError("committed image activity row was truncated")
                        value = torch.frombuffer(raw, dtype=torch.float32)
                        if not bool(torch.isfinite(value).all()) or not bool(value.ne(0).any()):
                            raise ValueError("committed image activity is nonfinite or empty")
                        negatives[ordinal].copy_(value)
                if _stamp(blob) != before: raise ValueError("committed image activity changed before cohort freeze")
                cohort.negatives = negatives.detach()
                cohort.count = len(selected)
                cohort.reason = "contrastive-episode-ready"
                cohort.cohort_sha256 = hashlib.sha256(json.dumps({"generation": generation_id, "source": source_sha256, "images": selected}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return cohort
