"""Capture the genuine Connected Mini part of an explicit Nap objective.

This operates on the already mounted LittleBit core, never a replay window,
dense equivalent, second trainable module, or persistent cadence. Captures
are read-only and bounded by the original resource policy. A future Nap
clock needs Mini factor-coordinate accumulation/publication and the normal
protected development/teacher/held-out promotion flow; none is granted here.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from threading import get_ident
from weakref import WeakKeyDictionary

import torch

from .generation_invocation import GenerationInvocation, GenerationMetadataOwner, current_generation_invocation
from .mini_connected_learning import _joined_qat, _mounted_graph
from .mini_curriculum_heads import _iteration
from .mini_littlebit_learning import MiniQATLinear
from .mini_native_linear import MiniNativeLinear
from .mini_paged_owner import MiniPagedProjection
from .mini_paged_vector import MiniPagedVector
from .nap_gradients import NapGradientRecord, _GROUP, _WINDOW, _backward, _record_sha256
from .nap_sampling import _policy_source_in_eval
from .parameter_diagnostics import native_parameter_read_only
from .unlearning_fence import require_brain_source_fence, require_snapshot_source_fence


_DIGEST = re.compile(r"[a-f0-9]{64}")
_FAMILY = "mini-connected-factor"
_LIVE_CAPTURES = WeakKeyDictionary()
_LIVE_TEXT_CAPTURES = WeakKeyDictionary()


@dataclass(frozen=True, slots=True)
class ConnectedMiniNapCapture:
    """A scoped receipt and real native factor journal, not a write permit."""
    brain_id: str
    root_sha256: str
    architecture_sha256: str
    parameter_sha256: str
    policy_source_sha256: str
    record: NapGradientRecord


@contextmanager
def _private_activity(brain):
    if current_generation_invocation() is not None:
        raise ValueError("Connected Mini Nap capture cannot borrow another turn's activity")
    nodes = tuple(("decoder" + ("." + path if path else ""), node) for path, node in brain.decoder.named_modules())
    generation = tuple((path, node) for path, node in nodes if isinstance(node, GenerationMetadataOwner))
    if not generation:
        raise ValueError("Connected Mini Nap needs its actual generation metadata owners")
    with brain.resource_policy.reserve_ram(65536 + 4096 * len(nodes), "Connected Mini private Nap objective metadata"):
        modes = tuple((node, node.training) for _path, node in nodes)
        flags = {id(value): (value, value.requires_grad) for _path, node in nodes for value in node.parameters(recurse=False)}
        frame = GenerationInvocation(generation, restored={path: {} for path, _node in generation})
        try:
            # The native scope below attaches only scratch master tensors to
            # autograd. Do not attach gradients to live registered Parameters.
            for node, _mode in modes:
                node.training = False
            for value, _flag in flags.values():
                value.requires_grad_(False)
            with frame.activate(), native_parameter_read_only():
                yield {id(node): path for path, node in nodes}
        finally:
            try:
                frame.close_ultra_activity()
            finally:
                for value, flag in flags.values():
                    value.requires_grad_(flag)
                for node, mode in modes:
                    node.training = mode


def _factor_streams(owner, state):
    if type(owner) is MiniPagedVector and type(state) is torch.Tensor and tuple(state.shape) == (owner.length,):
        yield "master", state
    elif type(owner) is MiniPagedProjection and type(state) is MiniQATLinear:
        for index, part in enumerate((state.primary, state.residual)):
            if part is not None:
                for field in ("h", "g", "l", "u", "v"):
                    yield f"factor-{index}:{field}", getattr(part, field)
        if state.bias is not None:
            yield "bias", state.bias
    else:
        raise ValueError("Connected Mini Nap found an unsupported native master owner")


def _targets(decoder, paths, updates):
    """Use the actual joined-QAT core/link cohort, not declared user paths."""
    from .model import SwiGLU

    owners, identities, streams, seals = {}, set(), [], []
    for update in updates:
        owner = update._owner
        path = paths.get(id(owner))
        if path is None or path in owners or ".nap_levels." in path:
            raise ValueError("Connected Mini Nap found an aliased, added-memory or foreign owner")
        state = update.training_state
        if type(owner) is MiniPagedProjection and type(state) is MiniQATLinear:
            shape = owner.layout.rows, owner.layout.cols, state.bias is not None
        elif type(owner) is MiniPagedVector:
            shape = 1, owner.length, False
        else:
            raise ValueError("Connected Mini Nap can capture only actual LittleBit factors or FP16 masters")
        owners[path] = (*shape, _FAMILY if hasattr(decoder, "regions") else "mini")
        identities.add(id(owner))
        # The joined native owner scope has already authenticated these
        # actual packed/master streams under its original pins.
        seals.append((path, shape, update._base.digests))
        for role, value in _factor_streams(owner, state):
            if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype is not torch.float32
                    or not value.requires_grad or not value.is_leaf or not value.is_contiguous() or not value.numel()):
                raise ValueError("Connected Mini Nap found a replaced or unowned master coordinate")
            streams.append((path, role, value))
    if not owners or not streams or len({(path, role) for path, role, _ in streams}) != len(streams):
        raise ValueError("Connected Mini Nap has no complete unaliased native factor cohort")
    regional_decoders = tuple(region.decoder for region in decoder.regions) if hasattr(decoder, "regions") else (decoder,)
    for regional in regional_decoders:
        if not regional.blocks:
            raise ValueError("Connected Mini Nap needs each original regional FFN stack")
        for block in regional.blocks:
            ffn = block.feed_forward
            if type(ffn) is not SwiGLU or any(type(value) is not MiniNativeLinear or id(value.owner) not in identities
                    for value in (ffn.up, ffn.down)):
                raise ValueError("Connected Mini Nap cannot omit an original regional FFN pair")
    selected = sha256(b"omni-connected-mini-nap-selected-factors-1\0")
    for item in sorted(seals):
        selected.update(json.dumps(item, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return owners, tuple(sorted(streams, key=lambda row: row[:2])), selected.hexdigest()


def _bounded_objective(brain, loss_fn, stopped):
    """Retire each real objective graph's pager hold before building its next term."""
    source = None
    working = brain.working_attention_pager
    view = brain.decoder.regions[0].memory_bridge if hasattr(brain.decoder, "regions") else brain.memory_bridge
    sentinel = object()
    try:
        while True:
            if stopped():
                raise InterruptedError("Connected Mini Nap stopped before capturing the next objective term")
            with _iteration(view), working.activate(), working.saved_activation_hooks():
                if source is None:
                    value = loss_fn()
                    source = iter((value,)) if type(value) is torch.Tensor else iter(value)
                    del value
                term = next(source, sentinel)
                if term is sentinel:
                    break
                yield term
                del term
    finally:
        if source is not None and callable(getattr(source, "close", None)):
            source.close()


def _record_derivatives(record, streams, stopped):
    found = False
    for path, role, value in streams:
        gradient = value.grad
        if gradient is None:
            continue
        if (gradient.shape != value.shape or gradient.dtype != value.dtype or gradient.device != value.device
                or not gradient.is_contiguous()):
            raise ValueError("Connected Mini Nap lost an exact native derivative extent")
        values = gradient.view(-1)
        for start in range(0, values.numel(), _GROUP):
            if stopped():
                raise InterruptedError("Connected Mini Nap stopped while sealing native derivatives")
            record._add(path, role, start, values[start:start + _GROUP])
        found = True
    if not found:
        raise ValueError("Connected Mini Nap objective produced no actual native factor derivative")


def _require_original_sources(mount, architecture):
    # Bind current installation-private source exclusions, not only the old
    # copied parent Root receipts. No regional learned file is reopened here.
    from .mini_connected_sources import _record

    stage = mount.request.storage / "engine" / "mini-connected-sources"
    for region in architecture["regions"]:
        directory = stage / region["path"]
        for engine, expected in ((directory, region["rootSha256"]),
                                 (directory / "origin", region["originRootSha256"])):
            if expected is None:
                continue
            with _record(engine, "brain.json", mount.request.plan.policy) as (root, stamp):
                if root.get("brain_id") != region["sourceId"] or stamp != expected:
                    raise ValueError("Connected Mini Nap lost an original retained source Root")
                require_snapshot_source_fence(region["sourceId"], root, engine)


def _require_nap_source(brain, mount, hosts, root_sha, operation_id, stopped):
    if stopped():
        raise InterruptedError("Connected Mini Nap stopped before its read-only boundary")
    actual, actual_hosts = _mounted_graph(brain)
    if (actual is not mount or mount.root_sha256 != root_sha or len(actual_hosts) != len(hosts)
            or any(actual is not original for actual, original in zip(actual_hosts, hosts, strict=True))
            or mount.checkpoint.selected_root.get("connectedExecution") is not None):
        raise ValueError("Connected Mini Nap cannot borrow a changed owner, Root or retained execution")
    require_brain_source_fence(brain)
    architecture = mount.require_checkpoint_authority(mount.request.worker, brain, operation_id)
    _require_original_sources(mount, architecture)
    if stopped():
        raise InterruptedError("Connected Mini Nap stopped after its source verification")
    return architecture


def _require_issued_capture(brain, operation_id, capture, cancelled):
    if type(capture) is not ConnectedMiniNapCapture or type(capture.record) is not NapGradientRecord:
        raise ValueError("Connected Mini Nap staging requires an issued live capture")
    origin = _LIVE_CAPTURES.get(capture.record)
    if (origin is None or origin[:2] != (get_ident(), operation_id) or origin[2] is not brain or origin[3] is not capture
            or origin[4] is not capture.record._db or capture.record.applied or capture.record.changed
            or capture.record.before_selected_sha256 != origin[5] or capture.record.after_selected_sha256 != origin[5]
            or _record_sha256(capture.record, cancelled) != origin[6]):
        raise ValueError("Connected Mini Nap staging lost its exact original native derivative receipt")
    return origin[6]


def _text_hashes(brain, texts, cancelled=None):
    from .nap import _sha
    from .unlearning_fence import reject_source, require_brain_source_fence
    from .unlearning_replay import literal_span_matcher

    if type(texts) is not tuple or not texts:
        raise ValueError("Connected Mini Nap needs explicit nonempty literal text targets")
    allows = literal_span_matcher(brain, require_brain_source_fence(brain), cancelled=cancelled)
    result = []
    for text in texts:
        if cancelled is not None and cancelled():
            raise InterruptedError("Connected Mini Nap stopped before literal data review")
        if type(text) is not str or not text.strip() or "\0" in text:
            raise ValueError("Connected Mini Nap requires nonempty NUL-free native text")
        digest = _sha(text)
        reject_source(brain, hashes=(digest,))
        if allows is not None and not allows(text):
            raise ValueError("Connected Mini Nap material is excluded by an active forgetting request")
        result.append(digest)
    if len(set(result)) != len(result):
        raise ValueError("Connected Mini Nap literal text targets cannot be reweighted by duplication")
    return tuple(result)


def _capture_text_hashes(capture):
    bound = _LIVE_TEXT_CAPTURES.get(capture.record)
    return None if bound is None or bound[0] is not capture else bound[1]


@contextmanager
def capture_connected_mini_nap_gradients(brain, operation_id, loss_fn, *, expected_policy_source_sha256=None,
                                        cancelled=None):
    """Capture real raw LittleBit derivatives without publishing changes.

    As in the ordinary Nap collector, the caller supplies genuine stock Nap
    loss terms and owns the development/final-holdout split. A teacher-transfer
    caller additionally supplies its sampled policy digest. The journal does
    not register with the stock dense-coordinate publication machinery.
    """
    if (type(operation_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id)
            or not callable(loss_fn) or cancelled is not None and not callable(cancelled)
            or expected_policy_source_sha256 is not None and (type(expected_policy_source_sha256) is not str
                or _DIGEST.fullmatch(expected_policy_source_sha256) is None)):
        raise ValueError("Connected Mini Nap needs an explicit operation, finite loss callback and original policy digest")
    mount, hosts = _mounted_graph(brain)
    worker, root_sha = mount.request.worker, mount.root_sha256

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    architecture = _require_nap_source(brain, mount, hosts, root_sha, operation_id, stopped)
    brain._check_neural_learning_boundary("Connected Mini Nap native derivative admission")
    learned = brain.parameter_checksum()
    record = None
    try:
        with torch.inference_mode(False), torch.enable_grad(), _private_activity(brain) as paths:
            policy_source = _policy_source_in_eval(brain)
            if expected_policy_source_sha256 is not None and policy_source != expected_policy_source_sha256:
                raise ValueError("Connected Mini Nap sample predates this exact mounted policy")
            rekey = sha256(b"omni-connected-mini-nap-original-source-1\0")
            for stamp in (root_sha, architecture["sha256"], learned, policy_source):
                if type(stamp) is not str or _DIGEST.fullmatch(stamp) is None:
                    raise ValueError("Connected Mini Nap lost an exact native source digest")
                rekey.update(stamp.encode("ascii"))
            with _joined_qat(brain, hosts, mount.checkpoint.links) as updates:
                owners, streams, selected_sha = _targets(brain.decoder, paths, updates)
                schema = tuple((path, role, value.numel()) for path, role, value in streams)
                allowance = _WINDOW + sum((count + _GROUP - 1) // _GROUP * 4096 for _path, _role, count in schema)
                record = NapGradientRecord(brain.resource_policy, brain._live_paging_cache_directory, schema,
                    rekey.hexdigest(), allowance, selected_owners=tuple((path, *geometry) for path, geometry in sorted(owners.items())))
                loss, terms = _backward(lambda: _bounded_objective(brain, loss_fn, stopped), stopped)
                _record_derivatives(record, streams, stopped)
                # No update.publish(), clipping, replay, or ordinary optimizer
                # entry. Leaving joined QAT releases every temporary master.
                del updates, streams
            if _policy_source_in_eval(brain) != policy_source:
                raise RuntimeError("Connected Mini read-only Nap capture changed its native policy")
        if (_require_nap_source(brain, mount, hosts, root_sha, operation_id, stopped)["sha256"] != architecture["sha256"]
                or brain.parameter_checksum() != learned):
            raise RuntimeError("Connected Mini read-only Nap capture changed its actual learned source")
        record.before_selected_sha256 = record.after_selected_sha256 = selected_sha
        record._seal(loss=loss, terms=terms, applied=False)
        if stopped():
            raise InterruptedError("Connected Mini Nap stopped before issuing its read-only capture")
        capture = ConnectedMiniNapCapture(brain.brain_id, root_sha, architecture["sha256"], learned, policy_source, record)
        with brain.resource_policy.reserve_ram(2 * 65536 + len(record.schema) * 512, "Connected Mini Nap capture evidence"):
            capture_sha = _record_sha256(record, stopped)
        _LIVE_CAPTURES[record] = (get_ident(), operation_id, brain, capture, record._db, selected_sha, capture_sha)
        yield capture
    finally:
        if record is not None:
            _LIVE_CAPTURES.pop(record, None)
            record.close()


@contextmanager
def capture_connected_mini_nap_text_gradients(brain, operation_id, texts, *, cancelled=None):
    """Bind objective-derived training fingerprints for explicit comparison.

    The supplied texts really enter stock Nap exact token/EOS loss. This
    is not a registered development/final-holdout authorization.
    """
    from .nap import _text_terms

    if type(texts) is not tuple or not texts or cancelled is not None and not callable(cancelled):
        raise ValueError("Connected Mini Nap text capture requires explicit literal targets and Stop")
    mount, _hosts = _mounted_graph(brain)

    def stopped():
        return mount.request.worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    with brain.resource_policy.reserve_ram(8 * 65536 + len(texts) * 1024, "Connected Mini Nap literal source fingerprints"):
        hashes = _text_hashes(brain, texts, stopped)
        with capture_connected_mini_nap_gradients(brain, operation_id,
                lambda: _text_terms(brain, texts, cancelled=stopped), cancelled=stopped) as capture:
            _LIVE_TEXT_CAPTURES[capture.record] = (capture, hashes)
            try:
                yield capture
            finally:
                _LIVE_TEXT_CAPTURES.pop(capture.record, None)
