"""Native read-only evaluation over explicitly registered real data.

No model construction, training/backward, tool execution, generated benchmark,
or chat readiness quiz. Every registered record/window is consumed or the
evaluation fails closed. Large JSON tool records require physical admission.
"""

import json
import hashlib
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F

from .architecture_migration import preserve_runtime_rng
from .registered_geometry_holdouts import load_registered_geometry_holdouts, _registered_file
from .paired_geometry_statistics import PairedLossWriter


def _rows(path, policy, *, hold_ram=False):
    with path.open("rb") as source:
        while True:
            begin, size = source.tell(), 0
            while True:
                piece = source.readline(65536)
                size += len(piece)
                if not piece or piece.endswith(b"\n"): break
            if not size: return
            if policy.status(estimated_ram_bytes=size * 16).get("memoryPressure"):
                raise RuntimeError("geometry JSON record decoding paused at the physical memory reserve")
            with (policy.reserve_ram(16 * size + 65536, "owned paired geometry source record") if hold_ram else nullcontext()):
                source.seek(begin); payload = source.read(size)
                if payload.strip(): yield json.loads(payload)


def _token_loss_windows(brain, text, vector, check):
    """Unchanged stock conditioned token targets; both paired arms reuse this."""
    for ids in brain.tokenizer.window_tensors(text, brain.device,
            max_length=min(brain.config.max_seq_len, brain._runtime_training_max_seq_len), add_bos=True, add_eos=True):
        check()
        loss = brain.decoder(ids, memory_bias=brain.idea_adapter(vector), labels=ids)["loss"]
        yield float(loss.item()), int(ids.shape[1]) - 1


@torch.no_grad()
def evaluate_isolated_geometry_holdouts(brain, *, excluded_text_sha256, expected_benchmark_sha256=None,
    registered_manifest=None, cancelled=None, score_path=None, _source_owner=None, _writer_factory=None):
    from .native_action_protocol import validate_structural_value
    from .evolution import _utf8_fingerprint
    from .unlearning_fence import reject_source

    if _source_owner is not None and (_source_owner.brain_id != brain.brain_id
            or _source_owner.resource_policy is not brain.resource_policy):
        raise ValueError("native holdout source fence belongs to another installed owner")
    manifest = registered_manifest or load_registered_geometry_holdouts(brain.engine_path, cancelled=cancelled)
    if expected_benchmark_sha256 is not None and manifest["benchmarkSha256"] != expected_benchmark_sha256:
        raise ValueError("native holdout benchmark changed")
    excluded = set(excluded_text_sha256)
    before = brain.parameter_checksum()
    native = brain.__dict__.get("_ultra_native_host") is not None
    if native:
        from .ultra_evolution_random import actual_native_host, native_holdout_randomness
        actual_native_host(brain)
    roots = tuple(brain._trainable_modules())
    modes = [root.training for root in roots]
    metrics, peak, accelerator_peak = {}, 0, 0
    if score_path is None: raise ValueError("statistical geometry evaluation requires protected paired-loss storage")
    writer_factory = PairedLossWriter if _writer_factory is None else _writer_factory
    observations = writer_factory(score_path, brain.resource_policy,
        sum(value["examples"] for value in manifest["categories"].values()))
    def check():
        nonlocal peak, accelerator_peak
        if cancelled is not None and cancelled(): raise InterruptedError("native geometry evaluation cancelled")
        state = brain.resource_policy.status()
        peak = max(peak, int(state.get("admissionResidentMemoryBytes", state.get("processMemoryBytes", 0)) or 0))
        accelerator_peak = max(accelerator_peak, int(state.get("acceleratorAllocatedMemoryBytes", 0) or 0))
        if state.get("memoryPressure") or state.get("diskPressure"):
            raise RuntimeError("native geometry evaluation paused at the selected resource envelope")
    def idea(text):
        if not isinstance(text, str) or not text.strip() or "\x00" in text: raise ValueError("holdout needs literal valid text")
        digest = _utf8_fingerprint(text)["sha256"]
        if digest in excluded: raise ValueError("held-out input overlaps candidate training")
        if _source_owner is not None: reject_source(_source_owner, hashes=(digest,))
        return brain._idea_model_vector(brain.memory.vector_for_text(text)).detach().reshape(1, -1).to(brain.device)
    try:
        for root in roots: root.eval()
        with (nullcontext() if native else preserve_runtime_rng(brain.device)):
            for category, data in manifest["categories"].items():
                total, elements, records = 0., 0, 0
                for file_index, item in enumerate(data["files"]):
                    check(); path = _registered_file(Path(manifest["root"]), item["path"])
                    if _source_owner is not None: reject_source(_source_owner, hashes=(item["sha256"],))
                    def record_key(ordinal):
                        return hashlib.sha256((category + "\0" + item["sha256"] + "\0" + str(file_index) + "\0" + str(ordinal)).encode()).hexdigest()
                    if category in {"token", "tool"}:
                        for record_index, row in enumerate(_rows(path, brain.resource_policy, hold_ram=_source_owner is not None)):
                            check()
                            record_total, record_elements = 0., 0
                            if category == "token":
                                if not isinstance(row, dict) or set(row) != {"text"}: raise ValueError("token holdout must contain exact text records")
                                text = row["text"]; vector = idea(text)
                                for loss, count in _token_loss_windows(brain, text, vector, check):
                                    total += loss * count; elements += count
                                    record_total += loss * count; record_elements += count
                            else:
                                if not isinstance(row, dict) or set(row) != {"context", "schemas", "expectedIndex", "arguments"}: raise ValueError("tool holdout schema is invalid")
                                schemas, index = row["schemas"], row["expectedIndex"]
                                if not isinstance(schemas, list) or not schemas or type(index) is not int or not 0 <= index < len(schemas): raise ValueError("tool holdout target is invalid")
                                if any(not isinstance(schema, dict) or len(schema.get("actions", [])) != 1 for schema in schemas): raise ValueError("holdout candidate schemas need exactly one typed action")
                                head, arguments = brain.decoder.tool_route_head, brain.decoder.action_argument_head
                                hold = (brain.resource_policy.reserve_ram(65536 + 16 * head.feature_width * (len(schemas) + 1),
                                    "owned paired typed tool feature rows") if _source_owner is not None else nullcontext())
                                with hold:
                                    state = idea(row["context"])
                                    features = torch.stack([head.encode(schema["id"] + " " + schema["actions"][0]) for schema in schemas]).to(brain.device)
                                    logits = head.forward_internal(state, candidate_features=features)
                                    selected = schemas[index]; action = selected["actions"][0]
                                    structural = brain._tool_action_input_schema(selected, action)
                                    if structural is None or not validate_structural_value(row["arguments"], structural): raise ValueError("heldout arguments violate the typed schema")
                                    encoded = arguments.schema_features(selected["id"], action, selected)
                                    if encoded is None: raise ValueError("heldout action is disabled or unavailable")
                                    loss = F.cross_entropy(logits, torch.tensor([index + 1], device=brain.device)) + arguments.supervised_loss(state, encoded[None].to(brain.device), row["arguments"])
                                    total += float(loss.item()); elements += 1
                                    record_total, record_elements = float(loss.item()), 1
                            if record_elements < 1: raise ValueError("heldout record produced no scored targets")
                            observations.add(category, record_key(record_index), record_total / record_elements, record_elements)
                            records += 1
                    else:
                        kind = item.get("kind")
                        if kind not in {"image", "audio", "video"} or not getattr(brain.config, kind + "_enabled", False): raise ValueError("registered modality pack/data is unavailable")
                        state = idea(item["conditionText"])
                        windows = [(brain._decode_image(str(path)), 1)] if kind == "image" else (
                            brain._iter_audio_windows(str(path)) if kind == "audio" else brain._iter_video_windows(str(path)))
                        consumed = 0
                        record_total, record_elements = 0., 0
                        try:
                            for target, units in windows:
                                check()
                                seed = int(item["sha256"][:8], 16) + consumed
                                if not native:
                                    torch.random.default_generator.manual_seed(seed)
                                    if brain.device.type == "cuda": torch.cuda.default_generators[brain.device.index or 0].manual_seed(seed)
                                with (native_holdout_randomness(brain, seed % (1 << 63)) if native else nullcontext()):
                                    output = getattr(brain.modalities, kind)(target, state)["reconstruction"]
                                if kind == "audio": output, target = output[..., :units], target[..., :units]
                                if kind == "video": output, target = output[:, :, :units], target[:, :, :units]
                                error_sum = float(F.mse_loss(output, target, reduction="sum").item())
                                total += error_sum; elements += target.numel(); consumed += units
                                record_total += error_sum; record_elements += target.numel()
                        finally:
                            if hasattr(windows, "close"): windows.close()
                        if consumed < 1: raise ValueError("registered media contained no valid decoded units")
                        observations.add(category, record_key(0), record_total / record_elements, record_elements)
                        records += 1
                if records != data["examples"] or elements < 1 or not math.isfinite(total):
                    raise ValueError("native heldout traversal was incomplete/empty/nonfinite")
                metrics[category] = {"sourceSha256": data["sourceSha256"], "loss": total / elements,
                    "examples": records, "heldOut": True, "trainingOverlapCount": 0}
        check()
        if brain.parameter_checksum() != before: raise RuntimeError("read-only heldout evaluator mutated native parameters")
        if peak < 1: raise RuntimeError("native heldout resource measurement is unavailable")
        paired = observations.finish()
        return {"format": "omni-native-geometry-holdouts", "formatVersion": 1, "benchmarkSha256": manifest["benchmarkSha256"],
            **metrics, "pairedScores": paired, "resources": {"withinSelectedEnvelope": True, "peakManagedMemoryBytes": peak, "peakAcceleratorMemoryBytes": accelerator_peak}}
    except BaseException:
        observations.abort()
        raise
    finally:
        for root, mode in zip(roots, modes): root.train(mode)
