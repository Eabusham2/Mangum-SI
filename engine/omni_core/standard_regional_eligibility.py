"""Compact actual-call eligibility for the existing Standard regional owners.

These are factorized, quantized earlier activities, not weights, a second
learner or historical backpropagation. No activity is invented for a quiet
branch. The original native storages retain their real resource custody even
when a private snapshot or detached view outlives its history root.
"""
from __future__ import annotations

import torch
import weakref
import hashlib
import json
import re

from .generation_history import _HistoryPromise
from .standard_regional_layout import standard_regional_inventory, validate_standard_regional_geometry
from .standard_regional_tensor_read import standard_source_read_fence, standard_runtime_source_fence


FORMAT = "omni-standard-regional-contribution"
VERSION = 1
SNAPSHOT_FORMAT = "omni-standard-regional-eligibility-source"
RESULT_FIELD = "_standard_regional_contribution"


def executed_calls(regions, revisits, best_pick):
    for region in range(regions): yield "input.r%d" % region
    for region in range(regions):
        yield "dynamics.r%d" % region
        if best_pick:
            yield "branches.r%d" % region
            yield "query"
            yield "key"; yield "key"
    for _round in range(revisits):
        for _region in range(regions): yield "query"
        for _region in range(regions): yield "key"
        for target in range(regions):
            for source in range(regions):
                if source != target: yield "bridge.r%d_to_r%d" % (source, target)
    yield "query"
    for _region in range(regions): yield "key"
    yield "output"


def contribution_values(record):
    return tuple(value for factor in record["factors"] for value in (factor["pre"], factor["post"], factor["scale"]))


def copy_contribution(record):
    return dict(record, geometry=dict(record["geometry"]), factors=[dict(factor) for factor in record["factors"]])


def validate_contribution(record, *, geometry=None, best_pick=None, batch=None, device=None):
    fields = {"format", "version", "owner", "geometry", "bestPick", "batch", "factors"}
    if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT
            or type(record["version"]) is not int or record["version"] != VERSION
            or type(record["owner"]) is not str or not record["owner"] or "\0" in record["owner"]
            or len(record["owner"].encode()) > 4096 or type(record["bestPick"]) is not bool
            or type(record["batch"]) is not int or record["batch"] < 1 or type(record["factors"]) is not list):
        raise ValueError("Standard contribution has another closed activity protocol")
    actual = validate_standard_regional_geometry(record["geometry"])
    if (geometry is not None and geometry != actual or best_pick is not None and best_pick != record["bestPick"]
            or batch is not None and batch != record["batch"]):
        raise ValueError("Standard contribution lost its original execution geometry")
    expected = tuple(executed_calls(actual["regions"], actual["revisits"], record["bestPick"]))
    if len(record["factors"]) != len(expected):
        raise ValueError("Standard contribution omitted or invented an executed projection")
    selected_device = device
    for name, factor in zip(expected, record["factors"]):
        outputs = actual["width"] * (2 if name.startswith(("dynamics.", "branches.")) else 1)
        if (type(factor) is not dict or set(factor) != {"owner", "pre", "post", "scale"} or factor["owner"] != name):
            raise ValueError("Standard contribution changed an actual projection's stable owner/order")
        for key, width in (("pre", actual["width"]), ("post", outputs), ("scale", 2)):
            value = factor[key]
            if (type(value) is not torch.Tensor or tuple(value.shape) != (record["batch"], width)
                    or value.dtype != (torch.float32 if key == "scale" else torch.int16)
                    or value.requires_grad
                    or value.device.type not in ("cpu", "mps") or selected_device is not None and value.device != selected_device):
                raise ValueError("Standard contribution has another exact factor storage")
            selected_device = value.device
            if key == "scale" and (not bool(torch.isfinite(value).all()) or bool(value.lt(0).any())):
                raise ValueError("Standard contribution has invalid numerical quantization scales")
            if key != "scale" and bool(value.eq(-32768).any()):
                raise ValueError("Standard contribution has an unissued quantization level")
        for index, key in enumerate(("pre", "post")):
            if bool((factor["scale"][:, index].eq(0) & factor[key].ne(0).any(dim=-1)).any()):
                raise ValueError("Standard contribution invents activity for a zero source")
    return record


class _ContributionLease:
    def __init__(self, custody): self.custody = custody
    def release(self):
        if self.custody is not None:
            with standard_runtime_source_fence(self.custody.runtime): self.custody.close()
            self.custody = None


class StandardRegionalContribution:
    def __init__(self, runtime, batch, device, *, best_pick, source_tokens=1):
        self.runtime, self.owner, self.geometry = runtime, runtime.owner_id, dict(runtime.geometry)
        self.batch, self.device, self.best_pick = batch, torch.device(device), best_pick
        counts = standard_regional_inventory(runtime.width, runtime.regions, runtime.revisits,
            batch=batch, best_pick=best_pick, sequence_tokens=source_tokens)
        self.source_tokens, self.snapshot = source_tokens, None
        self.calls = tuple(executed_calls(runtime.regions, runtime.revisits, best_pick))
        self.factors, self.closed, self.promise = [], False, None
        self.valid = None
        held = None
        try:
            with runtime._operation("actual-contribution-admission"), standard_runtime_source_fence(runtime):
                runtime._admit_device(counts["contributionTensorBytes"], self.device)
                held = runtime._acquire(counts["contributionHistoryReserveBytes"], "Standard actual factorized contribution history and prepaid completion source")
                self.promise = _HistoryPromise(_ContributionLease(held)); held = None
                runtime.__dict__.setdefault("_contribution_promises", weakref.WeakSet()).add(self.promise)
        finally:
            if held is not None: held.close()

    @staticmethod
    def _factor(value):
        source = value.detach().float()
        maximum = source.abs().amax(dim=-1, keepdim=True)
        scale = maximum / 32767.
        if not bool(torch.isfinite(scale).all()) or bool((maximum.gt(0) & scale.eq(0)).any()):
            raise ValueError("Standard contribution cannot represent its actual finite activity")
        denominator = torch.where(scale.gt(0), scale, torch.ones_like(scale))
        quantized = (source / denominator).round().clamp(-32767, 32767).to(torch.int16)
        return quantized, scale

    def capture(self, name, module, before, after):
        if (self.closed or self.promise is None or len(self.factors) >= len(self.calls)
                or self.calls[len(self.factors)] != name or self.runtime.get_submodule(name) is not module
                or torch.is_grad_enabled() or before.device != self.device or after.device != self.device
                or tuple(before.shape) != (self.batch, module.in_features)
                or tuple(after.shape) != (self.batch, module.out_features)):
            raise ValueError("Standard contribution needs its exact actual executed projection")
        with standard_source_read_fence((before, after)):
            if self.valid is not None:
                before = torch.where(self.valid[:, None], before, torch.zeros_like(before))
                after = torch.where(self.valid[:, None], after, torch.zeros_like(after))
            pre, a = self._factor(before)
            post, b = self._factor(after)
            scale = torch.cat((a, b), dim=-1)
            for value in (pre, post, scale): self.promise.bind(value)
            self.factors.append({"owner": name, "pre": pre, "post": post, "scale": scale})

    def require_step(self, runtime, inputs, best_pick, valid):
        if (self.closed or self.runtime is not runtime or self.owner != runtime.owner_id
                or self.geometry != runtime.geometry or self.device != inputs.device
                or self.batch != inputs.shape[0] or self.best_pick != best_pick or self.factors):
            raise ValueError("Standard contribution cannot be reused across another transition")
        self.valid = valid

    def record(self):
        if self.closed: raise ValueError("Standard contribution is closed")
        return validate_contribution({"format": FORMAT, "version": VERSION, "owner": self.owner,
            "geometry": dict(self.geometry), "bestPick": self.best_pick, "batch": self.batch,
            "factors": [dict(factor) for factor in self.factors]})

    @classmethod
    def restore(cls, runtime, record, *, source_tokens=1):
        validate_contribution(record, geometry=runtime.geometry)
        if record["owner"] != runtime.owner_id:
            raise ValueError("Standard contribution belongs to another exact regional owner")
        originals = contribution_values(record)
        with standard_source_read_fence(originals), standard_runtime_source_fence(runtime):
            before = tuple(runtime.source_digest(value) for value in originals)
            result = cls(runtime, record["batch"], originals[0].device, best_pick=record["bestPick"], source_tokens=source_tokens)
            try:
                if tuple(runtime.source_digest(value) for value in originals) != before:
                    raise ValueError("Standard contribution changed during fork/restore admission")
                for factor in record["factors"]:
                    copied = {key: value.clone() if type(value) is torch.Tensor else value for key, value in factor.items()}
                    for key in ("pre", "post", "scale"): result.promise.bind(copied[key])
                    result.factors.append(copied)
                result.record()
                return result
            except BaseException: result.close(); raise

    def fork(self): return self.restore(self.runtime, self.record(), source_tokens=self.source_tokens)

    def close(self):
        self.closed = True
        self.valid = self.snapshot = None
        self.factors.clear()
        if self.promise is not None: self.promise.close()


def _json(value): return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def contribution_digest(record, reader):
    validate_contribution(record)
    metadata = {key: value for key, value in record.items() if key != "factors"}
    metadata["factors"] = [{"owner": factor["owner"], **{key: reader.digest(factor[key])
        for key in ("pre", "post", "scale")}} for factor in record["factors"]]
    return hashlib.sha256(_json(metadata).encode()).hexdigest()


def validate_snapshot(snapshot, runtime, *, brain_id=None, generated=None):
    fields = {"format", "version", "brainId", "source", "contribution", "sha256"}
    if (type(snapshot) is not dict or set(snapshot) != fields or snapshot["format"] != SNAPSHOT_FORMAT
            or type(snapshot["version"]) is not int or snapshot["version"] != 1
            or type(snapshot["brainId"]) is not str or not snapshot["brainId"] or "\0" in snapshot["brainId"] or len(snapshot["brainId"].encode()) > 4096
            or brain_id is not None and snapshot["brainId"] != brain_id):
        raise ValueError("Standard eligibility source has another closed same-brain protocol")
    record = validate_contribution(snapshot["contribution"], geometry=runtime.geometry)
    source = snapshot["source"]
    names = {"owner", "branchId", "sourceFrontier", "exactBinding", "records", "cueSha256", "cycle", "revision",
        "generatedSha256", "contributionSha256"}
    if (record["owner"] != runtime.owner_id or type(source) is not dict or set(source) != names
            or source["owner"] != runtime.owner_id or source["branchId"] is not None and
                (type(source["branchId"]) is not str or not source["branchId"] or "\0" in source["branchId"] or len(source["branchId"].encode()) > 4096)
            or record["bestPick"] != (source["branchId"] is not None)
            or any(type(source[key]) is not int or source[key] < (0 if key == "cycle" else 1)
                for key in ("sourceFrontier", "cycle", "revision"))
            or type(source["records"]) is not list or not source["records"]):
        raise ValueError("Standard eligibility lost its exact earlier computation source")
    binding = source["exactBinding"]
    if binding is not None and (type(binding) is not str or re.fullmatch("[a-f0-9]{64}", binding) is None):
        raise ValueError("Standard eligibility exact side source binding changed")
    seen, text, exact = set(), [], []
    for entry in source["records"]:
        if (type(entry) is not list or len(entry) != 2 or type(entry[0]) is not str or entry[0] in seen
                or type(entry[1]) is not str or re.fullmatch("[a-f0-9]{64}", entry[1]) is None):
            raise ValueError("Standard eligibility has malformed/repeated earlier source positions")
        seen.add(entry[0])
        if re.fullmatch("text:[0-9]+", entry[0]): text.append(int(entry[0][5:]))
        elif binding is not None and re.fullmatch("exact:" + binding + ":[0-9]+", entry[0]): exact.append(int(entry[0][71:]))
        else: raise ValueError("Standard eligibility source namespace changed")
    if (not text or text[-1] + 1 != source["sourceFrontier"] or any(number != text[0] + index for index, number in enumerate(text))
            or any(number != index for index, number in enumerate(exact))):
        raise ValueError("Standard eligibility earlier source chronology changed")
    for name in ("cueSha256", "generatedSha256", "contributionSha256"):
        if type(source[name]) is not str or re.fullmatch("[a-f0-9]{64}", source[name]) is None:
            raise ValueError("Standard eligibility lost its actual source digest")
    if (snapshot["sha256"] != hashlib.sha256(_json({"brainId": snapshot["brainId"], "source": source}).encode()).hexdigest()
            or source["contributionSha256"] != contribution_digest(record, runtime._source_reader)
            or generated is not None and source["generatedSha256"] != runtime.source_digest(generated)):
        raise ValueError("Standard eligibility activity differs from its exact original source seal")
    return snapshot


def snapshot_standard_contribution(frame, decoder, generated, *, brain=None, _connected_route=None, _connected_activity=None):
    """Freeze actual earlier activity, never a private branch's durable effect.

    Candidate cargo stays an inert closed dictionary with ordinary Tensor
    leaves. Only later selected-message publication can issue a ledger ref.
    """
    from .standard_regional import standard_regional_for
    runtime = standard_regional_for(decoder)
    if runtime is None:
        from .standard_connected_learning import snapshot_connected_contribution
        return snapshot_connected_contribution(frame, decoder, generated, brain=brain)
    from .standard_regional_generation import StandardGenerationActivity, ACTIVITY_FIELD
    from .generation_invocation import GenerationInvocation
    if type(frame) is not GenerationInvocation:
        raise ValueError("Standard contribution needs its actual invocation owner")
    activity = (frame.state_for(decoder).get(ACTIVITY_FIELD) if _connected_route is None else _connected_activity)
    if activity is None: return None
    if type(activity) is not StandardGenerationActivity or activity.root() is not decoder or activity.closed:
        raise ValueError("Standard contribution cannot borrow another private history")
    if activity.history._root is None: return None
    if brain is None:
        reference = getattr(runtime._modules.get("sensory"), "_brain", None)
        brain = reference() if type(reference) is weakref.ReferenceType else None
        if brain is None:
            from .connected_execution_owner import current_standard_source
            original = current_standard_source(decoder)
            if original is not None: brain = original.require_live().brain
    if _connected_route is not None:
        from .standard_connected_runtime import StandardConnectedRoute, ACTIVITY_FIELD as CONNECTED_FIELD, ConnectedStandardActivity
        if type(_connected_route) is not StandardConnectedRoute or brain is None:
            raise ValueError("connected contribution requires its actual qualified root route")
        leaf, actual = _connected_route.require(brain.decoder)
        cohort = frame.state_for(brain.decoder).get(CONNECTED_FIELD)
        if (leaf is not decoder or actual is not runtime or _connected_route.author_brain() is not brain
                or type(cohort) is not ConnectedStandardActivity or activity not in cohort.activities):
            raise ValueError("connected contribution belongs to another invocation/root")
    if brain is None: return None  # A standalone numerical component is not a born brain.
    if ((_connected_route is None and brain.decoder is not decoder) or type(brain.brain_id) is not str or not brain.brain_id
            or getattr(runtime.working_pager, "resource_policy", None) is not brain.resource_policy):
        raise ValueError("Standard contribution lost its actual same-brain factory/source binding")
    root = activity.history._root
    from .standard_regional_history import _root_values, _root_record
    originals = _root_values(_root_record(root)) + (generated,)
    if activity.source is not None:
        originals += (activity.source.window,) + (() if activity.source.cue is None else (activity.source.cue,))
    with standard_source_read_fence(originals), standard_runtime_source_fence(runtime):
        signature = activity.proof_signature()
        existing = ((getattr(generated, RESULT_FIELD, None) if _connected_route is None else None) or root.contribution.snapshot)
        if existing is not None:
            validate_snapshot(existing, runtime, brain_id=brain.brain_id, generated=generated)
            if (existing["source"]["sourceFrontier"] != root.source_frontier
                    or existing["source"]["revision"] != root.revision
                    or existing["source"]["records"] != [list(item) for item in root.records]):
                raise ValueError("Standard completed output changed its original contribution frontier")
            return existing
        if root.contribution.source_tokens != len(root.records):
            raise ValueError("Standard completion source metadata was not prepaid for its original context")
        with runtime._operation("prepaid-contribution-source-capture"):
            if signature != activity.proof_signature():
                raise ValueError("Standard private contribution source changed before its prepaid snapshot")
            record = root.contribution.record()
            source = {"owner": runtime.owner_id, "branchId": None if activity.binding is None else activity.binding.require(decoder),
                "sourceFrontier": root.source_frontier, "exactBinding": root.exact_binding,
                "records": [list(item) for item in root.records], "cueSha256": root.cue_sha,
                "cycle": root.cycle, "revision": root.revision, "generatedSha256": runtime.source_digest(generated),
                "contributionSha256": contribution_digest(record, runtime._source_reader)}
            snapshot = {"format": SNAPSHOT_FORMAT, "version": 1, "brainId": brain.brain_id,
                "source": source, "contribution": record,
                "sha256": hashlib.sha256(_json({"brainId": brain.brain_id, "source": source}).encode()).hexdigest()}
            validate_snapshot(snapshot, runtime, brain_id=brain.brain_id, generated=generated)
            root.contribution.snapshot = snapshot
            return snapshot


def take_standard_contribution(tensor):
    result = getattr(tensor, RESULT_FIELD, None)
    if result is not None: delattr(tensor, RESULT_FIELD)
    return result


__all__ = ["StandardRegionalContribution", "validate_contribution", "contribution_values", "copy_contribution", "executed_calls",
    "snapshot_standard_contribution", "take_standard_contribution", "contribution_digest", "validate_snapshot"]
