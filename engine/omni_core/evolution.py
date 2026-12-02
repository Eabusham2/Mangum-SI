"""Transactional neural evolution candidates for OmniCortex.

Candidates never train against the live ``AdaptiveBrain`` object.  A complete
safe-tensor checkpoint is copied into an isolated model directory, trained
there, and evaluated against anchors stored outside that writable overlay.
Promotion is a recoverable three-file transaction guarded by both parameter
and complete neural-state checksums.
"""

import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch.nn import functional as F

from .offload import copy_mutable_state_snapshot
from .architecture_migration import (
    architecture_mutation_policy,
    assert_architecture_quiescent,
    file_tensor_inventory,
    growth_dimensions,
    geometry_candidate_config,
    geometry_candidate_manifest,
    isolated_checkpoint_resident_bytes,
    normalize_architecture_change,
    preserve_runtime_rng,
    reseal_native_descriptor,
    validate_geometry_candidate_manifest,
    verify_geometry_checkpoint_migration,
    verify_preserved_tensor_prefixes,
)
from .native_architecture import packed_learning_scratch_bytes, packed_owner_metadata_reserve, validate_native_architecture
from .registered_geometry_holdouts import load_registered_geometry_holdouts, register_geometry_holdouts
from .paired_geometry_statistics import paired_improvement_statistics, file_sha as paired_file_sha
from .bounded_tensor_io import BoundedTensorFile
from .evolution_anchors import RetentionAnchorFile, save_retention_anchors
from .outer_learning_pipeline import learning_pipeline
from .persistence import (
    atomic_write_json,
    copy_substrate_snapshot,
    read_json,
    snapshot_files,
    snapshot_required_bytes,
)


EVALUATOR_VERSION = "omni-neural-evaluator-1.0"
CAPABILITY_PROBES: Tuple[str, ...] = (
    "A cause can precede an effect while evidence can revise a hypothesis.",
    "A tool action has typed arguments, a visible result, and a recoverable error.",
    "An image, a sound, and a moving scene can share one internal idea.",
    "An improvement is accepted only after capability and retention checks.",
)
UNSAFE_TENSOR_SUFFIXES = {
    ".ckpt",
    ".joblib",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
}


def _native_growth_reserve(config, mutation, router=None):
    """Account weighted owners before allocation; fresh contacts are zero.

    Growth can retain old and replacement projections while publishing an
    isolated candidate, so three new-owner copies remain a conservative
    admission allowance. Recurrent state charges only allocated block shapes,
    including expanded border blocks, rather than an invented dense N×N map.
    """
    d, ff = int(config.d_model), int(config.d_ff)
    old_neurons = int(config.router_neurons)
    _, new_neurons = growth_dimensions(config, mutation)
    kind = mutation["mutation"]
    packed_bytes = connection_bytes = owner_controls = owners = 0
    maximum_scratch = 0

    def projection(width, rows, bias=0, repeat=1):
        nonlocal packed_bytes, connection_bytes, owner_controls, maximum_scratch, owners
        packed_bytes += repeat * (rows * ((width + 3) // 4) + (bias + 3) // 4)
        connection_bytes += repeat * (rows * width + bias)
        owner_controls += repeat * (rows + bool(bias) + 20)
        owners += repeat
        maximum_scratch = max(maximum_scratch, packed_learning_scratch_bytes(rows, width), packed_learning_scratch_bytes(1, bias))

    if kind == "grow-experts":
        additions = int(mutation["addExperts"])
        hidden = max(16, ff // 2)
        projection(d, 1, repeat=2 * additions)  # norm and prototype
        projection(d, 2 * hidden, repeat=additions)
        projection(hidden, d, repeat=additions)
        nonweight_transient = 0
    elif kind == "grow-depth":
        additions = int(mutation["addLayers"])
        projection(d, 1, repeat=2 * additions)
        projection(d, 3 * d, repeat=additions)
        projection(d, d, repeat=additions)
        projection(d, 2 * ff, repeat=additions)
        projection(ff, d, repeat=additions)
        nonweight_transient = 0
    elif kind in {"grow-router", "grow-regions"}:
        additions = new_neurons - old_neurons
        # Both complete new projections coexist with their previous versions.
        projection(d, new_neurons, new_neurons)
        projection(new_neurons, d, d)
        from .sparse_router_state import BLOCK_ROWS, BLOCK_COLUMNS, BLOCK_METADATA_BYTES, parse_block_key
        blocks = getattr(getattr(router, "synapses", None), "blocks", {})
        allocated_replacement_bytes = 0
        for key in blocks:
            row, column = parse_block_key(key)
            rows = min(BLOCK_ROWS, new_neurons - row * BLOCK_ROWS)
            columns = min(BLOCK_COLUMNS, new_neurons - column * BLOCK_COLUMNS)
            # Packed sign + strength/resistance + int16 eligibility + two FP32 counters.
            allocated_replacement_bytes += rows * ((columns + 3) // 4) + 11 * rows * columns + BLOCK_METADATA_BYTES
        regions = len(getattr(router, "region_ends", ())) + (int(mutation["addRegions"]) if kind == "grow-regions" else 1)
        nonweight_transient = 2 * (allocated_replacement_bytes + 16 * new_neurons + 72 + 8 * regions)
    else:
        raise ValueError("unsupported native growth memory estimate")
    nonweight_transient += packed_owner_metadata_reserve(owners)
    scratch = max(1_048_576, maximum_scratch)
    return {"additions": additions, "packedWeightBytes": packed_bytes,
            "connectionStateBytes": connection_bytes, "packedLearnedStateBytes": packed_bytes + connection_bytes,
            "ownerControlBytes": owner_controls, "nonweightTransientBytes": nonweight_transient,
            "packedUpdateScratchBytes": scratch,
            "estimatedBytes": 3 * (packed_bytes + connection_bytes + owner_controls) + nonweight_transient + scratch}


def _iso_now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _benchmark_payload(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    payload = {
        "evaluator": EVALUATOR_VERSION,
        "capabilityProbes": list(CAPABILITY_PROBES),
        "parentStateChecksum": manifest["parentStateChecksum"],
        "anchorTensorSha256": manifest["anchorTensorSha256"],
        "architecture": manifest["architecture"],
        "architectureMutation": manifest.get("architectureMutation"),
    }
    # Old immutable baselines keep their exact original hash; new candidates
    # additionally bind complete metadata/context/lineage against tampering.
    if "parentMetadataSha256" in manifest:
        payload["parentMetadataSha256"] = manifest["parentMetadataSha256"]
    for key in ("geometryRetentionPolicy", "geometryMigration", "geometryHoldouts", "weightPatchSha256", "weightPatchAdmission",
                "napBefore", "napRecipe", "napDevelopmentSha256", "napHoldoutBenchmarkSha256",
                "practiceManifest", "practiceBefore", "practiceHoldouts"):
        if key in manifest:
            payload[key] = manifest[key]
    return payload


def _nap_candidate(record: Mapping[str, Any], baseline: Mapping[str, Any]) -> bool:
    """Do not let an edited proposal silently demote a Nap to legacy training."""
    requested = "napBefore" in baseline or any(key in record for key in ("napRequested", "nap", "napTrainingProofSha256"))
    if requested and (record.get("napRequested") is not True or "napBefore" not in baseline
        or record.get("nap") != record.get("training", {}).get("nap")):
        raise ValueError("Nap candidate lost its protected method identity")
    return requested


def _nap_non_regression(value: float, baseline: float) -> bool:
    return math.isfinite(value) and math.isfinite(baseline) and value <= baseline + 1e-12


PRACTICE_CHECKS = ("practiceCompleted", "practiceUnchangedNonTargets", "practiceHeldOut", "practiceSourcesIndependent",
    "practicePolicyBound", "practicePreservedSuccesses", "practiceStrictImprovement")


def _practice_candidate(record: Mapping[str, Any], baseline: Mapping[str, Any]) -> bool:
    requested = "practiceBefore" in baseline or any(key in record for key in ("practiceRequested", "practice", "practiceTrainingProofSha256"))
    if requested and (record.get("practiceRequested") is not True or "practiceBefore" not in baseline
            or "practiceManifest" not in baseline or record.get("practice") != record.get("training", {}).get("practice")
            or "napBefore" in baseline or record.get("napRequested") is True):
        raise ValueError("Autonomous practice lost its separate protected candidate identity")
    return requested


def _practice_request(*, practice, nap, nap_development, texts, source_ids, epochs, latent_replay,
        architecture_change, weight_patch, geometry_holdouts):
    if type(practice) is not bool: raise ValueError("practice must be boolean")
    if practice and (nap or nap_development is not None or texts or source_ids or type(epochs) is not int or epochs != 1
            or latent_replay or architecture_change is not None or weight_patch is not None or geometry_holdouts is not None):
        raise ValueError("Autonomous practice uses its own frozen generated tasks; it cannot combine another training, Nap, patch or holdout request")


def _practice_evaluation_receipt(prepared, value):
    from .autonomous_practice import validate_prepared
    from .autonomous_practice_tasks import practice_contract_for_task
    validate_prepared(prepared)
    def digest(item): return type(item) is str and len(item) == 64 and all(char in "0123456789abcdef" for char in item)
    if (type(value) is not dict or value.get("complete") is not True or value.get("manifestSha256") != prepared["manifestSha256"]
            or not digest(value.get("policySha256")) or type(value.get("episodes")) is not list
            or len(value["episodes"]) != len(prepared["holdoutTasks"])):
        raise ValueError("Practice evaluation omitted its frozen independently generated whole-task contracts")
    train_fixtures = {practice_contract_for_task(row).fixture_sha256 for row in prepared["trainingTasks"]}
    attempts, fixtures = set(), set()
    for task, episode in zip(prepared["holdoutTasks"], value["episodes"]):
        contract = practice_contract_for_task(task)
        if (type(episode) is not dict or episode.get("task") != task or episode.get("contractSha256") != contract.digest
                or episode.get("fixtureSha256") != contract.fixture_sha256 or episode.get("verifierSha256") != contract.verifier_sha256
                or episode.get("policyBound") is not True or episode.get("policySha256") != value["policySha256"]
                or type(episode.get("strictSuccess")) is not bool or type(episode.get("passedChecks")) is not int
                or type(episode.get("totalChecks")) is not int or not 0 <= episode["passedChecks"] <= episode["totalChecks"]
                or episode["totalChecks"] < 1 or episode["strictSuccess"] and episode["passedChecks"] != episode["totalChecks"]
                or type(episode.get("samplingSeed")) is not int or not 0 <= episode["samplingSeed"] < (1 << 63)
                or episode["samplingSeed"] != int(_json_sha256([contract.digest, "holdout"])[:13], 16)
                or type(episode.get("attemptId")) is not str or not episode["attemptId"] or episode["attemptId"] in attempts
                or type(episode.get("attemptPath")) is not str or not episode["attemptPath"].startswith("practice/holdout-")
                or len(episode["attemptPath"][len("practice/holdout-"):]) != 32
                or any(char not in "0123456789abcdef" for char in episode["attemptPath"][len("practice/holdout-"):])
                or episode.get("terminalReason") not in {"actor-finish", "task-turn-budget"}
                or episode["strictSuccess"] and episode["terminalReason"] != "actor-finish"
                or not digest(episode.get("trajectorySha256")) or not digest(episode.get("outputSha256"))):
            raise ValueError("Practice evaluation lost actual policy-bound whole-task verification evidence")
        if contract.fixture_sha256 in train_fixtures or contract.fixture_sha256 in fixtures:
            raise ValueError("Practice held-out fixtures overlap training or another held-out case")
        attempts.add(episode["attemptId"]); fixtures.add(contract.fixture_sha256)
    if type(value.get("strictSuccesses")) is not int or value["strictSuccesses"] != sum(row["strictSuccess"] for row in value["episodes"]):
        raise ValueError("Practice strict-success count differs from its actual verified tasks")
    return value


def _practice_evaluation_checks(prepared, baseline, candidate):
    before, after = _practice_evaluation_receipt(prepared, baseline), _practice_evaluation_receipt(prepared, candidate)
    if (any(left["samplingSeed"] != right["samplingSeed"] for left, right in zip(before["episodes"], after["episodes"]))
            or {row["attemptId"] for row in before["episodes"]} & {row["attemptId"] for row in after["episodes"]}):
        raise ValueError("Practice comparison did not independently replay the same frozen tasks and sampling seeds")
    return {"practiceHeldOut": True, "practiceSourcesIndependent": True, "practicePolicyBound": True,
        "practicePreservedSuccesses": all(not left["strictSuccess"] or right["strictSuccess"]
            for left, right in zip(before["episodes"], after["episodes"])),
        "practiceStrictImprovement": after["strictSuccesses"] > before["strictSuccesses"]}


def _practice_evaluation_metrics(candidate, directory, prepared, *, cancel_check=None):
    from .autonomous_practice import evaluate_practice
    from .autonomous_practice_proof import verify_practice_evaluation_files
    before = candidate.parameter_checksum()
    value = _practice_evaluation_receipt(prepared, evaluate_practice(candidate, directory, prepared, cancelled=cancel_check))
    verify_practice_evaluation_files(prepared, value, evidence_directory=directory,
        resource_policy=candidate.resource_policy, cancelled=cancel_check)
    if candidate.parameter_checksum() != before:
        raise ValueError("Practice whole-task evaluation altered learned native parameters")
    return value


def _validate_json(value: Any, label: str) -> Any:
    try:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("%s must contain JSON-safe finite values" % label) from error
    return json.loads(serialized)


def _utf8_fingerprint(text: str) -> Dict[str, Any]:
    digest, count = hashlib.sha256(), 0
    for start in range(0, len(text), 65536):
        block = text[start:start + 65536].encode("utf-8")
        digest.update(block); count += len(block)
    return {"sha256": digest.hexdigest(), "utf8Bytes": count}


def _geometry_training_complete(training, *, epochs, fingerprints, latent_replay,
    insertion_parameter_checksum, candidate_parameter_checksum):
    """A migration/receipt alone is never evidence of completed native learning."""
    if not isinstance(training, Mapping) or training.get("promoted") is not True:
        return False
    if (type(training.get("steps")) is not int or training["steps"] < 1
        or any(training.get(flag) for flag in ("disabled", "cancelled", "canceled", "paused", "incomplete", "resourcePaused"))
        or training.get("status") in {"paused", "cancelled", "canceled", "partial", "failed"}
        or training.get("mode") == "function-preserving-architecture-insertion"):
        return False
    if fingerprints:
        sequence = training.get("trainingSequenceTokens")
        if (type(sequence) is not int or sequence < 2 or type(training.get("epochs")) is not int or training["epochs"] != epochs
            or type(training.get("samples")) is not int or training["samples"] != len(fingerprints)
            or training["steps"] != epochs * sum(item["utf8Bytes"] // (sequence - 1) + 1 for item in fingerprints)):
            return False
    elif not latent_replay or training["steps"] != epochs or type(training.get("replayExamples")) is not int or training["replayExamples"] < 1:
        return False
    loss = training.get("meanLoss")
    if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
        return False
    for checksum in (insertion_parameter_checksum, candidate_parameter_checksum):
        if not isinstance(checksum, str) or len(checksum) != 64 or any(character not in "0123456789abcdef" for character in checksum):
            return False
    return (training.get("parameterChecksumBefore") == insertion_parameter_checksum
        and training.get("parameterChecksumAfter") == candidate_parameter_checksum
        and insertion_parameter_checksum != candidate_parameter_checksum)


def _geometry_holdout_metrics(candidate, fingerprints, expected_benchmark_sha256=None, cancel_check=None, score_path=None):
    registered = load_registered_geometry_holdouts(candidate.engine_path, cancelled=cancel_check)
    measure = getattr(candidate, "evaluate_isolated_geometry_holdouts", None)
    if not callable(measure):
        from .geometry_holdout_evaluation import evaluate_isolated_geometry_holdouts
        measure = lambda **kwargs: evaluate_isolated_geometry_holdouts(candidate, **kwargs)
    value = _validate_json(measure(excluded_text_sha256=[item["sha256"] for item in fingerprints],
        expected_benchmark_sha256=expected_benchmark_sha256, registered_manifest=registered,
        cancelled=cancel_check, score_path=score_path), "native geometry holdouts")
    if (not isinstance(value, Mapping) or set(value) != {"format", "formatVersion", "benchmarkSha256", "token", "modality", "tool", "resources", "pairedScores"}
        or value["format"] != "omni-native-geometry-holdouts" or type(value["formatVersion"]) is not int or value["formatVersion"] != 1):
        raise ValueError("native geometry held-out measurement schema is invalid")
    digest = value["benchmarkSha256"]
    if (not isinstance(digest, str) or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)
        or digest != registered["benchmarkSha256"]
        or expected_benchmark_sha256 is not None and digest != expected_benchmark_sha256):
        raise ValueError("native geometry held-out benchmark identity changed")
    for category in ("token", "modality", "tool"):
        metric = value[category]
        if (not isinstance(metric, Mapping) or set(metric) != {"sourceSha256", "loss", "examples", "heldOut", "trainingOverlapCount"}
            or metric["heldOut"] is not True or type(metric["trainingOverlapCount"]) is not int or metric["trainingOverlapCount"] != 0
            or type(metric["examples"]) is not int or metric["examples"] < 1
            or isinstance(metric["loss"], bool) or not isinstance(metric["loss"], (int, float))
            or not math.isfinite(metric["loss"]) or metric["loss"] < 0):
            raise ValueError("geometry " + category + " holdout is missing, overlapped, empty or nonfinite")
        source_sha = metric["sourceSha256"]
        if (not isinstance(source_sha, str) or len(source_sha) != 64 or any(character not in "0123456789abcdef" for character in source_sha)
            or source_sha in {item["sha256"] for item in fingerprints}):
            raise ValueError("geometry " + category + " holdout source identity is invalid or part of training")
        if (source_sha != registered["categories"][category]["sourceSha256"]
            or metric["examples"] != registered["categories"][category]["examples"]):
            raise ValueError("geometry " + category + " holdout did not traverse every registered record")
    after = load_registered_geometry_holdouts(candidate.engine_path, cancelled=cancel_check)
    if after != registered:
        raise ValueError("registered geometry holdout data changed during native evaluation")
    resources = value["resources"]
    if (not isinstance(resources, Mapping) or set(resources) != {"withinSelectedEnvelope", "peakManagedMemoryBytes", "peakAcceleratorMemoryBytes"}
        or type(resources["withinSelectedEnvelope"]) is not bool
        or type(resources["peakManagedMemoryBytes"]) is not int or resources["peakManagedMemoryBytes"] < 1
        or type(resources["peakAcceleratorMemoryBytes"]) is not int or resources["peakAcceleratorMemoryBytes"] < 0):
        raise ValueError("geometry holdout lacks measured resource-envelope evidence")
    paired = value["pairedScores"]
    if (score_path is None or not isinstance(paired, Mapping) or paired.get("path") != Path(score_path).name
        or paired.get("sha256") != paired_file_sha(score_path)
        or paired.get("records") != sum(value[key]["examples"] for key in ("token", "modality", "tool"))):
        raise ValueError("geometry heldout lacks protected complete paired native-loss observations")
    return value


def _geometry_holdout_checks(baseline, candidate, *, statistics=None):
    checks = {}
    for category in ("token", "modality", "tool"):
        old, new = baseline[category], candidate[category]
        checks["heldOut" + category.title()] = (old["sourceSha256"] == new["sourceSha256"]
            and old["examples"] == new["examples"] and new["loss"] <= old["loss"] + 1e-12 * max(1., abs(old["loss"])))
    checks["heldOutResources"] = candidate["resources"]["withinSelectedEnvelope"] is True
    checks["statisticallySupportedImprovement"] = isinstance(statistics, Mapping) and statistics.get("passed") is True
    return checks


def _geometry_promotion_authorized(authorization, candidate_id, evaluation, state_checksum):
    return (isinstance(authorization, Mapping)
        and set(authorization) == {"mode", "approved", "candidateId", "evaluationSha256", "candidateStateChecksum"}
        and authorization["mode"] in {"ask", "full-authority"} and authorization["approved"] is True
        and authorization["candidateId"] == candidate_id
        and authorization["evaluationSha256"] == evaluation.get("evaluationSha256")
        and authorization["candidateStateChecksum"] == state_checksum)


def measured_process_comparison(*, passed, wall_seconds, statistics=None, parent=None):
    """Actual evaluator outcome/cost, never a prose or synthetic meta gain."""
    gain = max((statistics["domains"][name]["relativeGain"]
        for name in statistics["supportedObjectiveDomains"]), default=0.) if statistics is not None else None
    value = {"format": "omni-measured-improvement-process", "formatVersion": 1,
        "completedCandidates": 1, "evaluatorSuccesses": int(passed), "wallSeconds": wall_seconds,
        "nativeQualityGainMeasured": gain is not None, "nativeRelativeGain": gain,
        "gainPerWallSecond": gain / wall_seconds if gain is not None and wall_seconds > 0 else None,
        "metaImprovementEstablished": False, "reason": "one candidate does not establish a better improvement process"}
    if isinstance(parent, Mapping) and parent.get("format") == value["format"]:
        previous = parent.get("gainPerWallSecond")
        current = value["gainPerWallSecond"]
        value.update(previousEvaluatorSuccessRate=parent["evaluatorSuccesses"] / max(1, parent["completedCandidates"]),
            currentEvaluatorSuccessRate=float(passed), previousWallSeconds=parent["wallSeconds"],
            wallCostRatio=wall_seconds / parent["wallSeconds"] if parent["wallSeconds"] > 0 else None,
            gainPerCostImproved=current > previous if isinstance(previous, (int, float)) and isinstance(current, (int, float)) else None,
            completedCandidates=parent["completedCandidates"] + 1,
            evaluatorSuccesses=parent["evaluatorSuccesses"] + int(passed),
            reason="actual parent/child success and cost compared; statistical process benefit remains unestablished")
    return value


def _selected_evolution_tensor_files(engine_path):
    from .basic_evolution_checkpoint import evolution_tensor_files
    from .mini_evolution_checkpoint import is_mini_evolution_checkpoint, selected_mini_evolution_state
    return selected_mini_evolution_state(engine_path)[0] if is_mini_evolution_checkpoint(engine_path) else evolution_tensor_files(engine_path)


def _bundle_checksum(engine_path: Path) -> str:
    from .basic_evolution_checkpoint import is_basic_checkpoint, basic_bundle_checksum
    from .mini_evolution_checkpoint import is_mini_evolution_checkpoint, selected_mini_evolution_state
    if is_basic_checkpoint(engine_path):
        return basic_bundle_checksum(engine_path)
    if is_mini_evolution_checkpoint(engine_path):
        return selected_mini_evolution_state(engine_path)[1]
    digest = hashlib.sha256()
    for tensor_path, prefix in _selected_evolution_tensor_files(engine_path):
        reader = BoundedTensorFile(tensor_path)
        for key, spec in reader.specs.items():
            digest.update((prefix + key).encode("utf-8"))
            digest.update(str(spec.shape).encode("ascii"))
            digest.update(str(spec.dtype).encode("ascii"))
            for chunk in reader.chunks(key):
                digest.update(chunk.reshape(-1).view(torch.uint8).numpy().tobytes())
    digest.update(b"substrate:")
    digest.update(_substrate_content_checksum(engine_path).encode("ascii"))
    return digest.hexdigest()


def _substrate_content_checksum(engine_path: Path) -> str:
    metadata = read_json(engine_path / "brain.json")
    substrate = metadata.get("substrate", {})
    if not isinstance(substrate, Mapping):
        return ""
    persistence = substrate.get("persistence", {})
    if not isinstance(persistence, Mapping):
        # Early internal stable-v1 checkpoints are represented in the
        # plasticity tensor checksum above.
        return ""
    checksum = str(persistence.get("contentSha256", ""))
    if checksum and (
        len(checksum) != 64
        or any(character not in "0123456789abcdef" for character in checksum)
    ):
        raise ValueError("substrate content checksum is invalid")
    return checksum


def _architecture_signature(engine_path: Path) -> Dict[str, Any]:
    from .basic_evolution_checkpoint import is_basic_checkpoint
    from .mini_evolution_checkpoint import is_mini_evolution_checkpoint
    metadata = read_json(engine_path / "brain.json")
    basic, mini = is_basic_checkpoint(engine_path), is_mini_evolution_checkpoint(engine_path)
    tensors = {
        prefix + name: spec
        for tensor_path, prefix in _selected_evolution_tensor_files(engine_path)
        for name, spec in file_tensor_inventory(tensor_path).items()
    }
    return {
        **({"nativeFormat": "basic-ternary", "nativeArchitecture": metadata["config"]["native_architecture"]} if basic else {}),
        **({"nativeFormat": "mini-littlebit", "nativeArchitecture": metadata["config"]["native_architecture"]} if mini else {}),
        "fixedTensors": {
            name: {
                "shape": tensor["shape"],
                "dtype": tensor["dtype"],
            }
            for name, tensor in sorted(tensors.items())
            # Expert inventories are counted separately. All decoder blocks
            # and router controls have exact declared migration geometries.
            if (
                (
                    name.startswith("core:")
                    and not name.startswith("core:decoder.experts.")
                    and not name.startswith(
                        "core:decoder.expert_prototypes."
                    )
                )
                or name.startswith("plasticity:router.")
            )
        },
        "tensorInventory": {name: {"shape": tensor["shape"], "dtype": tensor["dtype"]} for name, tensor in sorted(tensors.items())},
        "expertCount": int(metadata.get("expert_count", 0)),
        "expertFormat": "basic-native-regions-v1" if basic else "mini-littlebit" if mini else "ternary-residual-expert-v1",
        "layers": int(metadata.get("config", {}).get("n_layers", 0)),
        "routerNeurons": int(metadata.get("config", {}).get("router_neurons", 0)),
        "expertRoutingBaselineCount": int(metadata.get("config", {}).get("expert_routing_baseline_count", -1)),
        "headGeometry": {
            key: metadata.get("config", {}).get(key)
            for key in ("d_model", "d_ff", "n_heads", "idea_dim", "vsa_dim")
        },
        "protectedGeometry": {
            key: metadata.get("config", {}).get(key)
            for key in (
                "vocab_size", "dropout", "modality_channels", "image_size",
                "audio_samples", "video_frames", "liquid_mode",
                "working_memory_slots", "ternary_weights", "spiking_dynamics",
                "stdp_plasticity", "liquid_dynamics", "vector_symbolic_memory",
            )
        },
    }


def _normalize_architecture_change(
    value: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    return normalize_architecture_change(value)


def _architecture_compatible(
    baseline: Mapping[str, Any],
    candidate: Mapping[str, Any],
    mutation: Optional[Mapping[str, Any]],
    geometry_inventory: Optional[Mapping[str, Any]] = None,
) -> bool:
    if {baseline.get("nativeFormat"), candidate.get("nativeFormat")} & {"basic-ternary", "mini-littlebit"}:
        # Direct edits preserve the complete Basic6/7 declaration and tensor
        # layout. No implicit conversion or geometry migration is admitted.
        return mutation is None and baseline == candidate
    if mutation is not None and mutation.get("mutation") in {"resize-width", "repartition-heads"}:
        try:
            before_geometry = {key: baseline["headGeometry"][key] for key in ("d_model", "d_ff", "n_heads", "idea_dim")}
            proposed = geometry_candidate_config(before_geometry, mutation)
        except (KeyError, TypeError, ValueError):
            return False
        if (any(candidate.get("headGeometry", {}).get(key) != proposed[key] for key in proposed)
            or baseline.get("headGeometry", {}).get("vsa_dim") != candidate.get("headGeometry", {}).get("vsa_dim")
            or baseline.get("protectedGeometry") != candidate.get("protectedGeometry")
            or any(baseline.get(key) != candidate.get(key) for key in ("expertCount", "expertFormat", "layers", "routerNeurons", "expertRoutingBaselineCount"))
            or not isinstance(geometry_inventory, Mapping)):
            return False
        old, new = baseline.get("tensorInventory"), candidate.get("tensorInventory")
        if not isinstance(old, Mapping) or not isinstance(new, Mapping) or set(old) != set(new) or set(geometry_inventory) - set(old):
            return False
        for name, source in old.items():
            owner = geometry_inventory.get(name)
            if owner is None:
                if source != new[name]: return False
            elif (not isinstance(owner, Mapping) or source != {"shape": owner.get("oldShape"), "dtype": owner.get("dtype")}
                or new[name] != {"shape": owner.get("newShape"), "dtype": owner.get("dtype")}):
                return False
        return True
    if baseline.get("headGeometry") != candidate.get("headGeometry"):
        return False
    if baseline.get("protectedGeometry") != candidate.get("protectedGeometry"):
        return False
    if (
        baseline.get("expertFormat") != "ternary-residual-expert-v1"
        or candidate.get("expertFormat") != "ternary-residual-expert-v1"
    ):
        return False
    before = int(baseline.get("expertCount", -1))
    after = int(candidate.get("expertCount", -1))
    old_routing = int(baseline.get("expertRoutingBaselineCount", -1))
    new_routing = int(candidate.get("expertRoutingBaselineCount", -1))
    if mutation is None:
        return after == before and old_routing == new_routing and baseline.get("fixedTensors") == candidate.get("fixedTensors")
    kind = mutation.get("mutation")
    old, new = dict(baseline.get("fixedTensors", {})), dict(candidate.get("fixedTensors", {}))
    if kind == "grow-experts":
        expected_routing = before if old_routing < 0 else old_routing
        return old == new and new_routing == expected_routing and after == before + int(mutation.get("addExperts", 0))
    if after != before or old_routing != new_routing:
        return False
    if kind == "grow-depth":
        old_layers = int(baseline.get("layers", 0))
        count = int(mutation.get("addLayers", 0))
        template = {name[len("core:decoder.blocks.0."):]: value for name, value in old.items() if name.startswith("core:decoder.blocks.0.")}
        if not template or int(candidate.get("layers", 0)) != old_layers + count or baseline.get("routerNeurons") != candidate.get("routerNeurons"):
            return False
        expected = dict(old)
        for index in range(old_layers, old_layers + count):
            expected.update({"core:decoder.blocks.%d.%s" % (index, name): value for name, value in template.items()})
        return expected == new
    if kind in {"grow-router", "grow-regions"}:
        old_count = int(baseline.get("routerNeurons", 0))
        addition = int(mutation.get("addNeurons", 0)) if kind == "grow-router" else int(mutation.get("addRegions", 0)) * int(mutation.get("neuronsPerRegion", 0))
        new_count = old_count + addition
        if int(candidate.get("routerNeurons", 0)) != new_count or baseline.get("layers") != candidate.get("layers") or set(old) != set(new):
            return False
        for name, value in old.items():
            if not name.startswith("plasticity:router."):
                if new[name] != value:
                    return False
                continue
            if new[name]["dtype"] != value["dtype"]:
                return False
            shape = list(value["shape"])
            if name.endswith("input_projection._packed_forward_weight"):
                shape[0] = new_count
            elif name.endswith("input_projection._packed_forward_bias"):
                shape[1] = (new_count + 3) // 4
            elif name.endswith("output_projection._packed_forward_weight") or name.endswith("synapses._packed_weights"):
                shape[1] = (new_count + 3) // 4
                if name.endswith("synapses._packed_weights"):
                    shape[0] = new_count
            elif name.endswith("region_ends"):
                regions = int(mutation.get("addRegions", 1))
                if new[name]["shape"] != [shape[0] + regions]:
                    return False
                continue
            elif name.endswith(("synapses.eligibility_accumulator", "synapses.stability", "synapses.uses")):
                shape = [new_count, new_count]
            elif name.endswith(("input_projection._row_stability", "population.membrane", "population.spike_count", "synapses.pre_trace", "synapses.post_trace")):
                shape = [new_count]
            if new[name]["shape"] != shape:
                return False
        return True
    return False


def _tensor_resources(engine_path: Path) -> Dict[str, int]:
    from .basic_evolution_checkpoint import is_basic_checkpoint
    from .mini_evolution_checkpoint import is_mini_evolution_checkpoint
    tensor_files = _selected_evolution_tensor_files(engine_path)
    specs = [spec for path, _prefix in tensor_files for spec in BoundedTensorFile(path).specs.values()]
    if is_basic_checkpoint(engine_path) or is_mini_evolution_checkpoint(engine_path):
        return {"tensorCount": len(specs), "elementCount": sum(spec.numel for spec in specs),
            "tensorBytes": sum(spec.byte_count for spec in specs),
            "checkpointBytes": snapshot_required_bytes(engine_path), "substrateShardFiles": 0, "substrateShardBytes": 0}
    shard_count, shard_bytes = 0, 0
    if (engine_path / "substrate").is_dir():
        for path in (engine_path / "substrate").rglob("*"):
            if path.is_file():
                shard_count += 1
                shard_bytes += int(path.stat().st_size)
    return {
        "tensorCount": len(specs),
        "elementCount": sum(spec.numel for spec in specs),
        "tensorBytes": sum(spec.byte_count for spec in specs),
        "checkpointBytes": sum(
            int((engine_path / filename).stat().st_size)
            for filename in ("core.safetensors", "plasticity.safetensors")
        )
        + shard_bytes,
        "substrateShardFiles": shard_count,
        "substrateShardBytes": shard_bytes,
    }


def _diff_checksum(baseline_path: Path, candidate_path: Path) -> Tuple[str, float]:
    from .basic_evolution_checkpoint import is_basic_checkpoint
    from .mini_evolution_checkpoint import is_mini_evolution_checkpoint
    if (is_basic_checkpoint(baseline_path), is_mini_evolution_checkpoint(baseline_path)) != (
            is_basic_checkpoint(candidate_path), is_mini_evolution_checkpoint(candidate_path)):
        raise ValueError("Evolution cannot compare different native weight formats")
    digest = hashlib.sha256()
    squared_norm = 0.0
    for (left_path, prefix), (right_path, other_prefix) in zip(_selected_evolution_tensor_files(baseline_path), _selected_evolution_tensor_files(candidate_path), strict=True):
        if prefix != other_prefix: raise ValueError("Evolution tensor role order changed")
        left_reader, right_reader = BoundedTensorFile(left_path), BoundedTensorFile(right_path)
        for key in sorted(set(left_reader.specs).union(right_reader.specs)):
            left, right = left_reader.specs.get(key), right_reader.specs.get(key)
            digest.update((prefix + key).encode("utf-8"))
            if left is None or right is None:
                reader, tag = (right_reader, b"added") if left is None else (left_reader, b"removed")
                digest.update(tag)
                for chunk in reader.chunks(key):
                    digest.update(chunk.reshape(-1).view(torch.uint8).numpy().tobytes())
                    squared_norm += float(chunk.float().pow(2).sum().item())
            elif left.shape != right.shape or left.dtype != right.dtype:
                digest.update(b"reshaped")
                digest.update(str(left.shape).encode("ascii"))
                digest.update(str(right.shape).encode("ascii"))
                for chunk in right_reader.chunks(key):
                    digest.update(chunk.reshape(-1).view(torch.uint8).numpy().tobytes())
                    squared_norm += float(chunk.float().pow(2).sum().item())
                for chunk in left_reader.chunks(key):
                    squared_norm += float(chunk.float().pow(2).sum().item())
            else:
                for left_chunk, right_chunk in zip(left_reader.chunks(key), right_reader.chunks(key)):
                    delta = right_chunk.float() - left_chunk.float()
                    digest.update(delta.numpy().tobytes())
                    squared_norm += float(delta.pow(2).sum().item())
    baseline_substrate = _substrate_content_checksum(baseline_path)
    candidate_substrate = _substrate_content_checksum(candidate_path)
    digest.update(b"substrate:")
    digest.update(baseline_substrate.encode("ascii"))
    digest.update(candidate_substrate.encode("ascii"))
    if baseline_substrate != candidate_substrate:
        squared_norm += 1.0
    return digest.hexdigest(), math.sqrt(max(0.0, squared_norm))


def _copy_atomic(source: Path, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".evolution.tmp")
    shutil.copy2(str(source), str(temporary))
    os.replace(str(temporary), str(destination))


class NeuralEvolutionManager:
    """Create, evaluate, promote, reject, and roll back neural candidates."""

    def __init__(self, brain: Any):
        self.brain = brain
        self.engine_path = brain.engine_path
        self.candidates_path = self.engine_path / "candidates"
        self.baselines_path = self.engine_path / "evolution-baselines"

    def _candidate_dir(self, candidate_id: str) -> Path:
        candidate_id = str(candidate_id)
        if (
            not candidate_id
            or candidate_id in {".", ".."}
            or any(character not in "0123456789abcdef" for character in candidate_id)
        ):
            raise ValueError("candidateId is invalid")
        path = (self.candidates_path / candidate_id).resolve()
        try:
            path.relative_to(self.candidates_path.resolve())
        except ValueError as error:
            raise ValueError("candidateId escapes the candidates directory") from error
        if not path.is_dir():
            raise ValueError("neural candidate does not exist")
        return path

    def _record(self, candidate_id: str) -> Tuple[Path, Dict[str, Any]]:
        directory = self._candidate_dir(candidate_id)
        record = read_json(directory / "candidate.json")
        if record.get("kind") != "neural-evolution":
            raise ValueError("candidate is not a neural evolution candidate")
        return directory, record

    def _model_path(self, candidate_dir: Path) -> Path:
        model = candidate_dir / "model"
        engine = model / "engine"
        if not (engine / "brain.json").is_file(): raise ValueError("candidate model is missing brain.json")
        for path, _prefix in _selected_evolution_tensor_files(engine):
            if not path.is_file(): raise ValueError("candidate model is missing its selected neural role")
        return model

    def _admit_isolated_load(self, engine_path: Path) -> int:
        from .basic_evolution_checkpoint import is_basic_checkpoint
        from .mini_evolution_checkpoint import is_mini_evolution_checkpoint
        mini = is_mini_evolution_checkpoint(engine_path)
        if is_basic_checkpoint(engine_path) or mini:
            # Solo resident Mini duplicates its actual packed and master
            # allocations as well as the control state. A uint8 container is
            # not evidence that those bytes will live on disk during Load.
            nonweight = sum(spec.byte_count for path, _prefix in _selected_evolution_tensor_files(engine_path)
                for spec in BoundedTensorFile(path).specs.values() if mini or spec.dtype != torch.uint8)
            resident = 2 * nonweight + 4 * (engine_path / "brain.json").stat().st_size + 2 * 1024 * 1024
        else:
            resident = isolated_checkpoint_resident_bytes(engine_path)
        reading = self.brain.resource_policy.status(estimated_ram_bytes=resident)
        if reading.get("memoryPressure"):
            self.brain.core_pager.cool_to_budget(max(0, int(self.brain.core_pager.status()["cpuHeapBytes"]) - resident))
            reading = self.brain.resource_policy.status(estimated_ram_bytes=resident)
        if reading.get("memoryPressure"):
            raise RuntimeError("isolated evolution checkpoint load paused at the shared control-state reserve")
        return resident

    @staticmethod
    def _objective_loss(brain: Any, texts: Sequence[str]) -> float:
        if not texts:
            return 0.0
        losses = [
            brain._evaluate_experience(text, brain.memory.vector_for_text(text))
            for text in texts
        ]
        return sum(losses) / float(len(losses))

    @staticmethod
    def _latent_loss(brain: Any, anchors: RetentionAnchorFile, common_width: Optional[int] = None) -> float:
        if anchors.numel() == 0:
            return 0.0
        width = int(anchors.shape[1])
        target_width = int(getattr(getattr(brain, "config", None), "idea_dim", width))
        if common_width is None and target_width != width:
            raise ValueError("retention geometry changed without a declared coordinate comparison policy")
        declared_common = width if common_width is None else int(common_width)
        if not 1 <= declared_common <= min(width, target_width):
            raise ValueError("retention comparison exceeds the shared idea coordinate geometry")
        reference_width = min(width, target_width)
        resident_width = max(width, target_width)
        pager = getattr(brain.decoder, "working_attention_pager", None)
        compute = int(getattr(pager, "device_tile_budget_bytes", 1_048_576))
        # Include hidden/normalization/output and transfer lifetimes, not just
        # the input row. Admission never cuts the corpus to fit a reservation.
        batch_rows = min(32, compute // max(1, resident_width * 4 * 32))
        if batch_rows < 1:
            raise RuntimeError("retention evaluation paused: one idea row exceeds compute reservation")
        brain.idea_adapter.eval()
        total, elements = 0.0, 0
        with torch.no_grad():
            for batch in anchors.batches(max_rows=batch_rows, byte_budget=max(width * 4, min(1_048_576, compute // 32)), policy=getattr(brain, "resource_policy", None)):
                values = batch.to(brain.device)
                inputs = values
                if target_width != width:
                    inputs = torch.zeros((values.shape[0], target_width), dtype=values.dtype, device=values.device)
                    inputs[:, :min(width, target_width)].copy_(values[:, :min(width, target_width)])
                output = brain.idea_adapter(inputs)
                # Score every original parent coordinate. Narrowed-away axes
                # reconstruct as zero and contribute their full residual;
                # newly added zero coordinates never dilute the denominator.
                total += float(F.mse_loss(output[:, :reference_width], values[:, :reference_width], reduction="sum").item())
                if reference_width < width:
                    total += float(values[:, reference_width:].square().sum().item())
                elements += values.numel()
        return total / elements

    @classmethod
    def _capability_loss(cls, brain: Any) -> float:
        return cls._objective_loss(brain, CAPABILITY_PROBES)

    @staticmethod
    def _latent_anchors(brain: Any, texts: Sequence[str], path: Path, candidate_id: str) -> RetentionAnchorFile:
        from .unlearning_replay import learning_replay
        eligible_replay = learning_replay(brain)
        def rows():
            yield from eligible_replay
            for text in texts:
                yield brain._idea_model_vector(brain.memory.vector_for_text(text))
        return save_retention_anchors(
            path, rows(), count=len(eligible_replay) + len(texts),
            width=int(brain.config.idea_dim), candidate_id=candidate_id,
            policy=getattr(brain, "resource_policy", None),
        )

    def _baseline_paths(self, candidate_id: str) -> Tuple[Path, Path]:
        return (
            self.baselines_path / (candidate_id + ".json"),
            self.baselines_path / (candidate_id + ".safetensors"),
        )

    def _load_baseline(
        self, candidate_id: str, record: Mapping[str, Any]
    ) -> Tuple[Dict[str, Any], RetentionAnchorFile]:
        manifest_path, tensors_path = self._baseline_paths(candidate_id)
        if not manifest_path.is_file() or not tensors_path.is_file():
            raise ValueError("candidate immutable evaluation baseline is missing")
        if _file_sha256(manifest_path) != record.get("baselineManifestSha256"):
            raise ValueError("candidate immutable baseline manifest failed verification")
        manifest = read_json(manifest_path)
        if _file_sha256(tensors_path) != manifest.get("anchorTensorSha256"):
            raise ValueError("candidate immutable baseline tensors failed verification")
        anchor_width = manifest.get("architecture", {}).get("headGeometry", {}).get("idea_dim", self.brain.config.idea_dim)
        anchors = RetentionAnchorFile(tensors_path, expected_width=int(anchor_width))
        expected_benchmark = _json_sha256(_benchmark_payload(manifest))
        if expected_benchmark != manifest.get("benchmarkSha256"):
            raise ValueError("candidate immutable benchmark hash failed verification")
        return manifest, anchors

    def _require_isolated_candidate(self, candidate, model_engine):
        if (candidate is self.brain or Path(candidate.engine_path).resolve() != Path(model_engine).resolve()
            or Path(model_engine).resolve() == Path(self.engine_path).resolve()):
            raise RuntimeError("geometry/evolution operations require an isolated loaded candidate, never the live parent")

    def _prepare_geometry_candidate(self, candidate, candidate_id, candidate_dir, model_engine,
        mutation, baseline_manifest, baseline_manifest_path, cancel_check=None):
        self._require_isolated_candidate(candidate, model_engine)
        assert_architecture_quiescent(candidate)
        apply = getattr(candidate, "apply_isolated_geometry_candidate", None)
        if not callable(apply):
            raise RuntimeError("isolated native geometry migration is unavailable; no candidate success was recorded")
        canonical = {key: value for key, value in mutation.items() if key != "compatibilityBoundary"}
        result = apply(canonical, candidate_id, cancelled=cancel_check)
        if (not isinstance(result, Mapping) or result.get("mutation") != canonical
            or result.get("functionPreserved") is not False
            or any(not isinstance(result.get(key), Mapping) for key in ("oldGeometry", "newGeometry", "tensorProofs", "ownerInventory"))):
            raise ValueError("isolated geometry callback lacks exact mutation/owner migration evidence")
        candidate.save()
        stable = candidate_dir / "stable"
        old_metadata, new_metadata = read_json(stable / "brain.json"), read_json(model_engine / "brain.json")
        old_config, new_config = old_metadata["config"], new_metadata["config"]
        old_geometry = {key: old_config[key] for key in ("d_model", "d_ff", "n_heads", "idea_dim")}
        new_geometry = {key: new_config[key] for key in old_geometry}
        if dict(result["oldGeometry"]) != old_geometry or dict(result["newGeometry"]) != new_geometry:
            raise ValueError("geometry callback geometry does not match the actual parent/candidate metadata")
        parent_descriptor = validate_native_architecture(old_config.get("native_architecture"))
        candidate_descriptor = validate_native_architecture(new_config.get("native_architecture"))
        root_sha = parent_descriptor.get("evolutionLineage", {}).get("rootArchitectureSha256", parent_descriptor["sha256"])
        manifest = geometry_candidate_manifest(candidate_id=candidate_id,
            parent_metadata_sha256=baseline_manifest["parentMetadataSha256"],
            parent_architecture_sha256=parent_descriptor["sha256"], root_architecture_sha256=root_sha,
            candidate_architecture_sha256=candidate_descriptor["sha256"], mutation=canonical,
            old_geometry=old_geometry, new_geometry=new_geometry, tensor_proofs=result["tensorProofs"],
            owner_inventory=result["ownerInventory"])
        if not _architecture_compatible(baseline_manifest["architecture"], _architecture_signature(model_engine),
            canonical, manifest["ownerInventory"]):
            raise ValueError("geometry candidate changed unavailable or undeclared architecture owners")
        insertion = candidate_dir / "geometry-insertion"
        self.brain.resource_policy.require_disk(snapshot_required_bytes(model_engine), "immutable geometry insertion evidence")
        snapshot_files(model_engine, insertion, resource_policy=self.brain.resource_policy)
        proof = verify_geometry_checkpoint_migration(stable, insertion, manifest)
        manifest_path = candidate_dir / "geometry-migration.json"
        atomic_write_json(manifest_path, manifest)
        seal = {"manifestSha256": _file_sha256(manifest_path),
            "insertionStateChecksum": _bundle_checksum(insertion),
            "insertionMetadataSha256": _file_sha256(insertion / "brain.json"),
            "insertionParameterChecksum": candidate.parameter_checksum()}
        baseline_manifest["geometryMigration"] = seal
        baseline_manifest["benchmarkSha256"] = _json_sha256(_benchmark_payload(baseline_manifest))
        atomic_write_json(baseline_manifest_path, baseline_manifest)
        architecture_result = {**mutation, "functionPreserved": False,
            "normalizationAndHeadGeometryChanged": True, "qualityVerified": False,
            "preservedBeforeTraining": proof, "geometryMigration": seal,
            "geometryMigrationManifest": "geometry-migration.json",
            "geometryInsertionCheckpoint": "geometry-insertion/",
            "geometryRetentionPolicy": baseline_manifest["geometryRetentionPolicy"]}
        self.brain._record_candidate(candidate_dir,
            architectureMutation=architecture_result, baselineManifestSha256=_file_sha256(baseline_manifest_path),
            benchmarkSha256=baseline_manifest["benchmarkSha256"], geometryMigration=seal)
        return architecture_result

    def _load_geometry_migration(self, candidate_dir, record, baseline):
        seal = baseline.get("geometryMigration")
        if (not isinstance(seal, Mapping) or set(seal) != {"manifestSha256", "insertionStateChecksum", "insertionMetadataSha256", "insertionParameterChecksum"}
            or record.get("geometryMigration") != seal):
            raise ValueError("geometry candidate lost its independently bound insertion/training seal")
        manifest_path, insertion = candidate_dir / "geometry-migration.json", candidate_dir / "geometry-insertion"
        if _file_sha256(manifest_path) != seal["manifestSha256"]:
            raise ValueError("geometry migration manifest failed immutable verification")
        parent = read_json(candidate_dir / "stable" / "brain.json")
        if (_file_sha256(candidate_dir / "stable" / "brain.json") != baseline["parentMetadataSha256"]
            or _bundle_checksum(candidate_dir / "stable") != baseline["parentStateChecksum"]):
            raise ValueError("geometry immutable parent snapshot changed")
        parent_descriptor = validate_native_architecture(parent["config"].get("native_architecture"))
        root_sha = parent_descriptor.get("evolutionLineage", {}).get("rootArchitectureSha256", parent_descriptor["sha256"])
        manifest = validate_geometry_candidate_manifest(read_json(manifest_path),
            parent_metadata_sha256=baseline["parentMetadataSha256"], root_architecture_sha256=root_sha)
        if (manifest["candidateId"] != record["id"] or manifest["parentArchitectureSha256"] != parent_descriptor["sha256"]
            or manifest["mutation"] != {key: item for key, item in baseline["architectureMutation"].items() if key != "compatibilityBoundary"}
            or _file_sha256(insertion / "brain.json") != seal["insertionMetadataSha256"]
            or _bundle_checksum(insertion) != seal["insertionStateChecksum"]):
            raise ValueError("geometry insertion checkpoint does not bind its exact native parent/candidate")
        descriptor = validate_native_architecture(read_json(insertion / "brain.json")["config"].get("native_architecture"))
        if descriptor["sha256"] != manifest["candidateArchitectureSha256"]:
            raise ValueError("geometry insertion architecture identity changed")
        verify_geometry_checkpoint_migration(candidate_dir / "stable", insertion, manifest)
        return manifest

    def _load_geometry_training(self, candidate_id, candidate_dir, record, baseline):
        path = self.baselines_path / (candidate_id + ".trained.json")
        if not path.is_file() or _file_sha256(path) != record.get("geometryTrainingMeasurementSha256"):
            raise ValueError("geometry candidate lacks independently bound completed training measurements")
        value = read_json(path)
        body = {key: item for key, item in value.items() if key != "contentSha256"}
        if (value.get("format") != "omni-isolated-geometry-trained-measurement" or value.get("formatVersion") != 1
            or value.get("candidateId") != candidate_id or _json_sha256(body) != value.get("contentSha256")
            or value.get("benchmarkSha256") != baseline["benchmarkSha256"]
            or value.get("geometryManifestSha256") != baseline["geometryMigration"]["manifestSha256"]
            or value.get("functionPreserved") is not False or value.get("training") != record.get("training")):
            raise ValueError("geometry training measurement identity or receipt was altered")
        model_engine = self._model_path(candidate_dir) / "engine"
        if (value.get("candidateStateChecksum") != _bundle_checksum(model_engine)
            or value.get("candidateMetadataSha256") != _file_sha256(model_engine / "brain.json")
            or value.get("candidateParameterChecksum") != record.get("candidateParameterChecksum")):
            raise ValueError("geometry trained measurement no longer binds the actual checkpoint")
        if not _geometry_training_complete(value["training"], epochs=record["epochs"],
            fingerprints=baseline["objectiveTextFingerprints"], latent_replay=record.get("latentReplay", False),
            insertion_parameter_checksum=baseline["geometryMigration"]["insertionParameterChecksum"],
            candidate_parameter_checksum=value["candidateParameterChecksum"]):
            raise ValueError("geometry candidate did not finish real requested native training")
        return value

    def _load_native_evaluation(self, candidate_id, record):
        path = self.baselines_path / (candidate_id + ".evaluation.json")
        if not path.is_file() or _file_sha256(path) != record.get("evaluationFileSha256"):
            raise ValueError("native promotion requires independently recorded actual evaluation evidence")
        evaluation = read_json(path)
        native_integrity = "miniPackedIntegrity" if record.get("nativeFormat") == "mini-littlebit" else "ternaryCoverage"
        if (evaluation != record.get("evaluation") or evaluation.get("passed") is not True
            or _json_sha256({key: value for key, value in evaluation.items() if key != "evaluationSha256"}) != evaluation.get("evaluationSha256")
            or any(evaluation.get("checks", {}).get(key) is not True for key in (
                "integrity", "architectureCompatible",
                "resources", native_integrity, "objectiveNonRegression", "capabilityRetention", "neuralRetention", "changed"))):
            raise ValueError("native evaluation/promotion gates are incomplete or were altered")
        practice = any(key in record for key in ("practiceRequested", "practice", "practiceTrainingProofSha256"))
        if practice and (record.get("practiceRequested") is not True or evaluation.get("practiceTrainingProofSha256") != record.get("practiceTrainingProofSha256")
                or any(evaluation.get("checks", {}).get(key) is not True for key in PRACTICE_CHECKS)
                or any(value is not True for value in evaluation.get("checks", {}).values())):
            raise ValueError("autonomous practice lacks its exact completed whole-task preservation/improvement proof")
        if not practice and any(evaluation.get("checks", {}).get(key) is not True for key in ("heldOutToken", "heldOutModality", "heldOutTool", "heldOutResources", "statisticallySupportedImprovement")):
            raise ValueError("native evaluation lacks statistically supported held-out benefit and preservation")
        return evaluation

    def _seal_practice_training(self, candidate_id, candidate, signature, training, baseline,
            *, state_checksum, metadata_sha256, metrics):
        from .autonomous_practice_proof import seal_practice_training
        proof = seal_practice_training(candidate, signature, training, baseline["practiceBefore"],
            candidate_id=candidate_id, state_checksum=state_checksum, metadata_sha256=metadata_sha256,
            evidence_directory=self.candidates_path / candidate_id)
        value = {"format": "omni-autonomous-practice-training-measurement", "version": 1,
            "candidateId": candidate_id, "benchmarkSha256": baseline["benchmarkSha256"], "proof": proof,
            "candidateObjectiveLoss": metrics["objectiveLoss"], "candidateCapabilityLoss": metrics["capabilityLoss"],
            "candidateRetentionLoss": metrics["retentionLoss"]}
        path = self.baselines_path / (candidate_id + ".practice.json")
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            from .ultra_native_evolution import _write_json
            _write_json(self.brain, path, value, "Ultra protected autonomous practice training proof")
        else:
            atomic_write_json(path, value)
        return _file_sha256(path)

    def _load_practice_training(self, candidate_id, record, baseline, *, state_checksum,
            metadata_sha256, candidate=None, signature=None, evaluation=None, cancel_check=None):
        if not _practice_candidate(record, baseline):
            raise ValueError("Practice verification requires its independently protected candidate identity")
        path = self.baselines_path / (candidate_id + ".practice.json")
        expected = record.get("practiceTrainingProofSha256")
        if not path.is_file() or _file_sha256(path) != expected:
            raise ValueError("Practice candidate lost its independently recorded native training proof")
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            from .ultra_native_evolution import _read_json
            value = _read_json(self.brain, path, expected)
        else:
            value = read_json(path)
        if (value.get("format") != "omni-autonomous-practice-training-measurement"
                or type(value.get("version")) is not int or value["version"] != 1 or value.get("candidateId") != candidate_id
                or value.get("benchmarkSha256") != baseline["benchmarkSha256"]
                or any(type(value.get(key)) not in (int, float) or not math.isfinite(value[key])
                       for key in ("candidateObjectiveLoss", "candidateCapabilityLoss", "candidateRetentionLoss"))):
            raise ValueError("Practice training measurement identity or actual losses changed")
        if evaluation is not None and (evaluation.get("practiceTrainingProofSha256") != expected
                or any(evaluation.get("checks", {}).get(key) is not True for key in PRACTICE_CHECKS)):
            raise ValueError("Practice promotion requires the exact independently evaluated native/whole-task proof")
        if "geometryHoldouts" in baseline:
            from .autonomous_practice import require_practice_geometry_independence

            engine = candidate.engine_path if candidate is not None else self._model_path(self.candidates_path / candidate_id) / "engine"
            geometry = load_registered_geometry_holdouts(engine, cancelled=cancel_check)
            if geometry["benchmarkSha256"] != baseline["geometryHoldouts"]["benchmarkSha256"]:
                raise ValueError("Practice lost its exact registered evaluation")
            require_practice_geometry_independence(baseline["practiceManifest"], geometry,
                self.brain.resource_policy, cancelled=cancel_check)
        from .autonomous_practice_proof import verify_practice_training, verify_practice_proof_bindings
        bindings = dict(candidate_id=candidate_id, state_checksum=state_checksum, metadata_sha256=metadata_sha256,
            evidence_directory=self.candidates_path / candidate_id)
        if candidate is None:
            verify_practice_proof_bindings(record["training"], baseline["practiceBefore"], value["proof"],
                resource_policy=self.brain.resource_policy, **bindings)
        else:
            verify_practice_training(candidate, signature, record["training"], baseline["practiceBefore"], value["proof"], **bindings)
        return value

    def _seal_nap_training(self, candidate_id, candidate, signature, training, baseline,
            *, state_checksum, metadata_sha256, metrics):
        from .nap_evolution_proof import seal_nap_training
        proof = seal_nap_training(candidate, signature, training, baseline["napBefore"],
            candidate_id=candidate_id, state_checksum=state_checksum, metadata_sha256=metadata_sha256)
        value = {"format": "omni-nap-training-measurement", "version": 1, "candidateId": candidate_id,
            "benchmarkSha256": baseline["benchmarkSha256"], "proof": proof,
            "candidateObjectiveLoss": metrics["objectiveLoss"],
            "candidateCapabilityLoss": metrics["capabilityLoss"],
            "candidateRetentionLoss": metrics["retentionLoss"]}
        path = self.baselines_path / (candidate_id + ".nap.json")
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            from .ultra_native_evolution import _write_json
            _write_json(self.brain, path, value, "Ultra protected Nap training measurement")
        else:
            atomic_write_json(path, value)
        return _file_sha256(path)

    def _load_nap_training(self, candidate_id, record, baseline, *, state_checksum,
            metadata_sha256, candidate=None, signature=None, evaluation=None):
        if not _nap_candidate(record, baseline):
            raise ValueError("Nap verification requires its explicit protected candidate")
        path = self.baselines_path / (candidate_id + ".nap.json")
        expected_sha = record.get("napTrainingProofSha256")
        if not path.is_file() or _file_sha256(path) != expected_sha:
            raise ValueError("Nap candidate lost its independently recorded completed-method proof")
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            from .ultra_native_evolution import _read_json
            value = _read_json(self.brain, path, expected_sha)
        else:
            value = read_json(path)
        if (value.get("format") != "omni-nap-training-measurement" or type(value.get("version")) is not int
            or value["version"] != 1 or value.get("candidateId") != candidate_id
            or value.get("benchmarkSha256") != baseline["benchmarkSha256"]
            or any(type(value.get(key)) not in (float, int) or not math.isfinite(value[key])
                for key in ("candidateObjectiveLoss", "candidateCapabilityLoss", "candidateRetentionLoss"))):
            raise ValueError("Nap training measurement identity or actual measured losses changed")
        if evaluation is not None and (evaluation.get("napTrainingProofSha256") != expected_sha
            or evaluation.get("checks", {}).get("napCompleted") is not True):
            raise ValueError("Nap publication requires the exact independently evaluated training proof")
        from .nap_evolution_proof import verify_nap_proof_bindings, verify_nap_training
        bindings = dict(candidate_id=candidate_id, state_checksum=state_checksum, metadata_sha256=metadata_sha256)
        if candidate is None:
            verify_nap_proof_bindings(record["training"], baseline["napBefore"], value["proof"], **bindings)
        else:
            verify_nap_training(candidate, signature, record["training"], baseline["napBefore"], value["proof"], **bindings)
        return value

    def _load_geometry_evaluation(self, candidate_id, record):
        evaluation = self._load_native_evaluation(candidate_id, record)
        if any(evaluation["checks"].get(key) is not True for key in ("geometryMigrationVerified", "trainingCompleted")):
            raise ValueError("geometry evaluation/promotion migration or training gates are incomplete")
        return evaluation

    def _verify_native_promotion_evidence(self, candidate_id, candidate_dir, record, baseline):
        evaluation = self._load_native_evaluation(candidate_id, record)
        if _practice_candidate(record, baseline):
            if (evaluation.get("benchmarkSha256") != baseline["benchmarkSha256"]
                    or evaluation.get("candidateStateChecksum") != record.get("candidateStateChecksum")
                    or evaluation.get("candidateMetadataSha256") != record.get("candidateMetadataSha256")):
                raise ValueError("Practice evaluation lost its exact baseline/candidate checkpoint binding")
            checks = _practice_evaluation_checks(baseline["practiceManifest"], baseline["practiceHoldouts"], evaluation.get("practiceHoldouts"))
            if checks != evaluation.get("practiceChecks") or not all(checks.values()):
                raise ValueError("Practice promotion lacks independently verified whole-task improvement and preservation")
            from .autonomous_practice_proof import verify_practice_evaluation_files
            for result in (baseline["practiceHoldouts"], evaluation["practiceHoldouts"]):
                verify_practice_evaluation_files(baseline["practiceManifest"], result, evidence_directory=candidate_dir,
                    resource_policy=self.brain.resource_policy)
            if ("geometryHoldouts" in baseline) != ("geometryHoldouts" in evaluation):
                raise ValueError("Practice promotion omitted or substituted existing registered retention data")
            if "geometryHoldouts" in baseline:
                registered = load_registered_geometry_holdouts(self._model_path(candidate_dir) / "engine")
                if registered["benchmarkSha256"] != baseline["geometryHoldouts"]["benchmarkSha256"]:
                    raise ValueError("Practice registered retention benchmark changed before promotion")
                observed = paired_improvement_statistics(
                    self.baselines_path / (candidate_id + ".paired-baseline.jsonl"),
                    self.baselines_path / (candidate_id + ".paired-candidate.jsonl"),
                    baseline["geometryHoldouts"]["pairedScores"], evaluation["geometryHoldouts"]["pairedScores"], objectives=baseline["objectives"])
                retention = _geometry_holdout_checks(baseline["geometryHoldouts"], evaluation["geometryHoldouts"], statistics=observed)
                retention.pop("statisticallySupportedImprovement")
                if (observed != evaluation.get("pairedStatistics") or not all(retention.values())
                        or evaluation.get("checks", {}).get("practiceRegisteredHoldoutsPreserved") is not True
                        or any(evaluation.get("checks", {}).get(key) is not value for key, value in retention.items())):
                    raise ValueError("Practice promotion lost preserved registered task/token/modality evidence")
            self._load_practice_training(candidate_id, record, baseline, state_checksum=record["candidateStateChecksum"],
                metadata_sha256=record["candidateMetadataSha256"], evaluation=evaluation)
            return evaluation
        if ("geometryHoldouts" not in baseline or "geometryHoldouts" not in evaluation
            or evaluation.get("benchmarkSha256") != baseline["benchmarkSha256"]
            or evaluation.get("candidateStateChecksum") != record.get("candidateStateChecksum")
            or evaluation.get("candidateMetadataSha256") != record.get("candidateMetadataSha256")):
            raise ValueError("native evaluation does not bind its exact baseline and candidate identity")
        registered = load_registered_geometry_holdouts(self._model_path(candidate_dir) / "engine")
        if registered["benchmarkSha256"] != baseline["geometryHoldouts"]["benchmarkSha256"]:
            raise ValueError("registered native evaluation data changed before promotion")
        observed = paired_improvement_statistics(
            self.baselines_path / (candidate_id + ".paired-baseline.jsonl"),
            self.baselines_path / (candidate_id + ".paired-candidate.jsonl"),
            baseline["geometryHoldouts"]["pairedScores"], evaluation["geometryHoldouts"]["pairedScores"],
            objectives=baseline["objectives"])
        if observed != evaluation.get("pairedStatistics") or observed["passed"] is not True:
            raise ValueError("native promotion lost its exact statistically supported paired observations")
        if not all(_geometry_holdout_checks(baseline["geometryHoldouts"], evaluation["geometryHoldouts"], statistics=observed).values()):
            raise ValueError("native promotion lacks held-out benefit, retention or resource preservation")
        return evaluation

    def propose(
        self, *, texts=None, source_ids=None, epochs=1, learning_rate=None,
        latent_replay=False, objectives=None, provenance=None, architecture_change=None,
        progress=None, cancel_check=None, geometry_holdouts=None,
        recursive_parent_candidate_id=None, weight_patch=None, nap=False, nap_development=None, practice=False,
    ) -> Dict[str, Any]:
        """Nap is explicit; ordinary evolution imports no Nap implementation."""
        if type(nap) is not bool:
            raise ValueError("nap must be boolean")
        if nap_development is not None and not nap:
            raise ValueError("Nap practice checks require an explicit Nap operation")
        _practice_request(practice=practice, nap=nap, nap_development=nap_development, texts=texts, source_ids=source_ids,
            epochs=epochs, latent_replay=latent_replay, architecture_change=architecture_change, weight_patch=weight_patch,
            geometry_holdouts=geometry_holdouts)
        options = dict(texts=texts, source_ids=source_ids, epochs=epochs, learning_rate=learning_rate,
            latent_replay=latent_replay, objectives=objectives, provenance=provenance,
            architecture_change=architecture_change, progress=progress, cancel_check=cancel_check,
            geometry_holdouts=geometry_holdouts, recursive_parent_candidate_id=recursive_parent_candidate_id,
            weight_patch=weight_patch)
        if practice:
            from .autonomous_practice import prepare_practice
            assert_architecture_quiescent(self.brain)
            return self._propose_impl(**options, practice_prepared=prepare_practice(self.brain, cancelled=cancel_check))
        if not nap:
            return self._propose_impl(**options)
        from .nap import validate_request, prepare_nap, close_prepared_nap, NapRecipe
        validate_request(nap=nap, nap_development=nap_development,
            architecture_change=architecture_change, weight_patch=weight_patch, latent_replay=latent_replay)
        assert_architecture_quiescent(self.brain)
        if geometry_holdouts is not None:
            register_geometry_holdouts(self.brain, geometry_holdouts, cancelled=cancel_check)
        load_registered_geometry_holdouts(self.engine_path, cancelled=cancel_check)
        prepared = prepare_nap(self.brain, texts=texts, source_ids=source_ids,
            development=nap_development, cancelled=cancel_check)
        try:
            prepared["napRecipe"] = NapRecipe().validate().evidence()
            options["geometry_holdouts"] = None
            return self._propose_impl(**options, nap_prepared=prepared)
        finally:
            close_prepared_nap(prepared)

    def _propose_impl(
        self,
        *,
        texts: Optional[Sequence[str]] = None,
        source_ids: Optional[Sequence[str]] = None,
        epochs: int = 1,
        learning_rate: Optional[float] = None,
        latent_replay: bool = False,
        objectives: Optional[Sequence[str]] = None,
        provenance: Optional[Mapping[str, Any]] = None,
        architecture_change: Optional[Mapping[str, Any]] = None,
        progress: Optional[Any] = None,
        cancel_check: Optional[Any] = None,
        geometry_holdouts: Optional[Mapping[str, Any]] = None,
        recursive_parent_candidate_id: Optional[str] = None,
        weight_patch: Optional[Mapping[str, Any]] = None,
        nap_prepared=None,
        practice_prepared=None,
    ) -> Dict[str, Any]:
        from .mini_factor_candidate import is_mini_factor_patch
        mini_factor = is_mini_factor_patch(weight_patch)
        mini_practice = practice_prepared is not None and self.brain.__dict__.get("_mini_native_host") is not None
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            if mini_factor:
                raise ValueError("A Mini factor patch cannot edit or convert an Ultra candidate")
            from .ultra_native_evolution import propose
            return propose(self, texts=texts, source_ids=source_ids, epochs=epochs, learning_rate=learning_rate,
                latent_replay=latent_replay, objectives=objectives, provenance=provenance,
                architecture_change=architecture_change, progress=progress, cancel_check=cancel_check,
                geometry_holdouts=geometry_holdouts, recursive_parent_candidate_id=recursive_parent_candidate_id,
                weight_patch=weight_patch, nap_prepared=nap_prepared, practice_prepared=practice_prepared)
        from .unlearning_replay import require_eligible_evolution_texts

        proposal_started = time.monotonic()
        assert_architecture_quiescent(self.brain)
        clean_texts = list(nap_prepared["texts"]) if nap_prepared is not None else [
            text.replace("\x00", "")
            for text in (texts or [])
            if isinstance(text, str) and text.strip()
        ]
        if nap_prepared is None:
            require_eligible_evolution_texts(self.brain, clean_texts, cancelled=cancel_check)
        weight_admission = weight_admission_record = None
        if mini_practice:
            from .mini_factor_candidate import _solo
            from .mini_practice_credit import mini_practice_inventory

            _solo(self.brain)
            mini_practice_inventory(self.brain)
        if mini_factor:
            from .mini_factor_candidate import admit_mini_factor_patch
            if (texts or source_ids or type(epochs) is not int or epochs != 1 or learning_rate is not None or latent_replay
                    or architecture_change is not None or geometry_holdouts is not None or recursive_parent_candidate_id is not None
                    or nap_prepared is not None or practice_prepared is not None):
                raise ValueError("A Mini factor candidate uses its existing saved benchmark; do not mix training, replay or geometry")
            weight_patch, weight_admission_record = admit_mini_factor_patch(self.brain, weight_patch, cancelled=cancel_check)
        elif weight_patch is not None:
            from .weight_space import validate_weight_patch, admit_weight_patch, weight_patch_admission_record
            weight_patch = validate_weight_patch(weight_patch, self.brain.brain_id, detach=False)
            if architecture_change is not None or latent_replay or learning_rate is not None:
                raise ValueError("Direct weight editing cannot silently combine architecture changes, replay or training")
            weight_admission = admit_weight_patch(self.brain, weight_patch, cancelled=cancel_check)
            weight_admission_record = weight_patch_admission_record(weight_admission)
        architecture_mutation = _normalize_architecture_change(
            architecture_change
        )
        if architecture_mutation is not None and "regionPath" in architecture_mutation:
            raise ValueError("qualified region geometry requires an actual connected Ultra private candidate")
        geometry_change = architecture_mutation is not None and architecture_mutation_policy(architecture_mutation)["geometryChanges"]
        if geometry_holdouts is not None:
            register_geometry_holdouts(self.brain, geometry_holdouts, cancelled=cancel_check)
        # Ordinary/Nap candidates retain their registered geometry benchmark.
        # Autonomous practice instead freezes independent generated whole-task
        # contracts and must pass its separate protected evaluator below.
        if practice_prepared is None or getattr(self.brain, "geometry_holdout_registration", None) is not None:
            geometry = load_registered_geometry_holdouts(self.engine_path, cancelled=cancel_check)
            if practice_prepared is not None:
                from .autonomous_practice import require_practice_geometry_independence

                require_practice_geometry_independence(practice_prepared, geometry, self.brain.resource_policy, cancelled=cancel_check)
        candidate_type = (
            "weights" if weight_patch is not None else "architecture" if architecture_mutation is not None else "neural"
        )
        epochs = int(epochs)
        if epochs < 1:
            raise ValueError("epochs must be positive")
        selected_sources = [
            str(value) for value in (source_ids or []) if str(value)
        ]
        objective_names = [
            str(value)
            for value in (
                objectives
                or ["language-prediction", "modality-reconstruction", "typed-tool-prediction", "retention", "capability"]
            )
        ]
        safe_provenance = _validate_json(dict(provenance or {}), "provenance")
        if recursive_parent_candidate_id is not None:
            _directory, recursive_parent = self._record(recursive_parent_candidate_id)
            if recursive_parent.get("status") != "promoted":
                raise ValueError("recursive process comparison requires a promoted recorded parent")

        # Save first so the parent checksum and rollback point describe the
        # complete live neural state, including fast synapses and replay.
        if not mini_factor:
            self.brain.save()
        from .basic_evolution_checkpoint import is_basic_checkpoint
        basic_native_candidate = (weight_patch is not None or nap_prepared is not None or practice_prepared is not None) and is_basic_checkpoint(self.engine_path)
        parent_parameter_checksum = self.brain.parameter_checksum()
        if weight_admission_record is not None and parent_parameter_checksum != weight_admission_record[
                "parameterChecksum" if mini_factor else "appliedParentParameterChecksum"]:
            raise ValueError("Current native parent changed after inspected-page admission")
        parent_state_checksum = _bundle_checksum(self.engine_path)
        parent_metadata_sha256 = _file_sha256(self.engine_path / "brain.json")
        if mini_factor and parent_metadata_sha256 != weight_admission_record["parentRootSha256"]:
            raise ValueError("The Mini factor candidate's original Root changed before snapshot")
        candidate_id, candidate_dir = self.brain._begin_candidate(
            "neural-evolution"
        )
        self.brain._record_candidate(
            candidate_dir,
            status="editing" if weight_patch is not None else "training",
            candidateType=candidate_type,
            **({"nativeFormat": "basic-ternary"} if basic_native_candidate else {}),
            **({"nativeFormat": "mini-littlebit", "promotionAvailable": False} if mini_factor or mini_practice else {}),
            parentParameterChecksum=parent_parameter_checksum,
            parentStateChecksum=parent_state_checksum,
            parentMetadataSha256=parent_metadata_sha256,
            objectives=objective_names,
            provenance=safe_provenance,
            sourceIds=selected_sources,
            epochs=epochs,
            learningRate=learning_rate,
            latentReplay=bool(latent_replay),
            **({"napRequested": True} if nap_prepared is not None else {}),
            **({"practiceRequested": True} if practice_prepared is not None else {}),
            recursiveParentCandidateId=recursive_parent_candidate_id,
            architectureCandidate={
                "supported": architecture_mutation is not None,
                "mutation": architecture_mutation,
                "reason": (
                    architecture_mutation["compatibilityBoundary"]
                    if architecture_mutation is not None
                    else "Only declared native Nap A/B and route capacity may be added; original owner geometry is preserved."
                    if nap_prepared is not None
                    else (
                        "No architecture mutation requested; all architecture "
                        "shapes must match the immutable baseline."
                    )
                ),
            },
        )

        model_path = candidate_dir / "model"
        model_engine = model_path / "engine"
        candidate = None
        candidate_rng = preserve_runtime_rng(self.brain.device)
        candidate_rng.__enter__()
        try:
            stable = candidate_dir / "stable"
            self.brain.resource_policy.require_disk(snapshot_required_bytes(stable), "isolated evolution working copy")
            resident_admission = self._admit_isolated_load(stable)
            self.brain._record_candidate(candidate_dir, isolatedResidentAdmissionBytes=resident_admission)
            snapshot_files(stable, model_engine, resource_policy=self.brain.resource_policy)
            # Late import avoids an AdaptiveBrain/evolution import cycle.
            from .brain import AdaptiveBrain

            candidate = AdaptiveBrain.load(
                model_path, expected_brain_id=self.brain.brain_id
            )
            self._require_isolated_candidate(candidate, model_engine)
            if mini_practice:
                from .mini_factor_candidate import _isolated

                _isolated(self.brain, candidate, candidate_dir, candidate_id)
                if (_file_sha256(model_engine / "brain.json") != parent_metadata_sha256
                        or _file_sha256(stable / "brain.json") != parent_metadata_sha256):
                    raise ValueError("Mini practice did not clone its exact original saved Root")
            source_lookup = {
                str(source.get("id")): source
                for source in candidate.training_sources
                if isinstance(source, Mapping)
            }
            retained_start = len(clean_texts)
            unavailable_sources: List[str] = []
            for source_id in (() if nap_prepared is not None else selected_sources):
                source = source_lookup.get(source_id)
                retained = source.get("raw_text") if source else None
                if isinstance(retained, str) and retained.strip():
                    clean_texts.append(retained)
                else:
                    unavailable_sources.append(source_id)
            if unavailable_sources and not latent_replay:
                raise ValueError(
                    "selected sources have no retained text; enable latentReplay: %s"
                    % ", ".join(unavailable_sources)
                )
            # The isolated copy supplies bytes, never another forgetting authority.
            require_eligible_evolution_texts(self.brain, clean_texts[retained_start:], cancelled=cancel_check)
            # Stable de-duplication preserves caller order.
            clean_texts = list(dict.fromkeys(clean_texts))
            if geometry_change and not clean_texts and not latent_replay:
                raise ValueError("geometry candidates require real text training or nonempty native latent replay")
            if (
                not clean_texts
                and not latent_replay
                and architecture_mutation is None
                and weight_patch is None
                and nap_prepared is None
                and practice_prepared is None
            ):
                raise ValueError(
                    "candidate requires texts, retained sourceIds, or latentReplay"
                )
            self.baselines_path.mkdir(parents=True, exist_ok=True)
            baseline_manifest_path, baseline_tensor_path = self._baseline_paths(candidate_id)
            anchors = self._latent_anchors(candidate, clean_texts, baseline_tensor_path, candidate_id)
            if (
                latent_replay
                and anchors.numel() == 0
                and (architecture_mutation is None or geometry_change)
            ):
                raise ValueError("latent replay is unavailable because replay is empty")

            common_width, geometry_retention = None, None
            if geometry_change:
                old_geometry = {key: getattr(candidate.config, key) for key in ("d_model", "d_ff", "n_heads", "idea_dim")}
                new_geometry = geometry_candidate_config(old_geometry, architecture_mutation)
                old_width, new_width = int(old_geometry["idea_dim"]), int(new_geometry["idea_dim"])
                common_width = min(old_width, new_width)
                geometry_retention = {"basis": "all-parent-idea-coordinates-with-explicit-missing-axis-residual", "parentWidth": old_width,
                    "candidateWidth": new_width, "comparedWidth": common_width,
                    "unmappedParentCoordinates": old_width - common_width, "newCoordinates": new_width - common_width,
                    "newInputCoordinates": "zero", "missingCoordinateResidual": "squared-reference-against-zero",
                    "scoredParentCoordinates": old_width, "allAnchorRowsCompared": True, "functionPreserved": False}

            baseline_objective = (
                self._objective_loss(candidate, clean_texts)
                if clean_texts
                else self._latent_loss(candidate, anchors, common_width)
            )
            baseline_capability = self._capability_loss(candidate)
            baseline_retention = self._latent_loss(candidate, anchors, common_width)
            baseline_resources = _tensor_resources(candidate_dir / "stable")
            architecture = _architecture_signature(candidate_dir / "stable")
            anchor_sha = _file_sha256(baseline_tensor_path)
            baseline_manifest = {
                "format": "omni-neural-evolution-baseline",
                "version": 1,
                "candidateId": candidate_id,
                "brainId": self.brain.brain_id,
                "createdAt": _iso_now(),
                "evaluator": EVALUATOR_VERSION,
                "parentParameterChecksum": parent_parameter_checksum,
                "parentStateChecksum": parent_state_checksum,
                "parentMetadataSha256": parent_metadata_sha256,
                "objectives": objective_names,
                "objectiveTextFingerprints": [_utf8_fingerprint(text) for text in clean_texts],
                "sourceIds": selected_sources,
                "baselineObjectiveLoss": baseline_objective,
                "baselineCapabilityLoss": baseline_capability,
                "baselineRetentionLoss": baseline_retention,
                "retentionAnchors": int(anchors.shape[0]),
                "resources": baseline_resources,
                "architecture": architecture,
                "architectureMutation": architecture_mutation,
                "anchorTensorSha256": anchor_sha,
                "provenanceSha256": _json_sha256(safe_provenance),
            }
            if nap_prepared is not None:
                baseline_manifest.update(napRecipe=nap_prepared["napRecipe"],
                    napDevelopmentSha256=nap_prepared["development"]["developmentSha256"],
                    napHoldoutBenchmarkSha256=nap_prepared["holdoutBenchmarkSha256"])
            if geometry_retention is not None:
                baseline_manifest["geometryRetentionPolicy"] = geometry_retention
            if weight_patch is not None:
                from .weight_space import patch_sha256
                baseline_manifest["weightPatch"] = weight_patch
                baseline_manifest["weightPatchSha256"] = weight_admission_record["patchSha256"] if mini_factor else patch_sha256(weight_patch)
                baseline_manifest["weightPatchAdmission"] = weight_admission_record
            if practice_prepared is not None:
                from .autonomous_practice_proof import capture_practice_baseline
                baseline_manifest["practiceManifest"] = _validate_json(practice_prepared, "frozen autonomous practice manifest")
                baseline_manifest["practiceHoldouts"] = _practice_evaluation_metrics(candidate, candidate_dir, practice_prepared, cancel_check=cancel_check)
                baseline_manifest["practiceBefore"] = capture_practice_baseline(candidate, architecture, practice_prepared)
            if practice_prepared is None or getattr(candidate, "geometry_holdout_registration", None) is not None:
                baseline_manifest["geometryHoldouts"] = _geometry_holdout_metrics(candidate, baseline_manifest["objectiveTextFingerprints"], cancel_check=cancel_check,
                    score_path=self.baselines_path / (candidate_id + ".paired-baseline.jsonl"))
            if candidate.parameter_checksum() != parent_parameter_checksum:
                raise ValueError("native baseline evaluator mutated authoritative neural parameters")
            if nap_prepared is not None:
                from .nap_evolution_proof import capture_nap_baseline
                baseline_manifest["napBefore"] = capture_nap_baseline(candidate, architecture, nap_prepared,
                    recipe=nap_prepared["napRecipe"])
            baseline_manifest["benchmarkSha256"] = _json_sha256(_benchmark_payload(baseline_manifest))
            atomic_write_json(baseline_manifest_path, baseline_manifest)
            baseline_manifest_sha = _file_sha256(baseline_manifest_path)
            self.brain._record_candidate(
                candidate_dir,
                baselineManifestSha256=baseline_manifest_sha,
                benchmarkSha256=baseline_manifest["benchmarkSha256"],
            )

            if progress is not None:
                progress(0.15, "Immutable neural baseline captured")
            architecture_result = None
            if geometry_change:
                architecture_result = self._prepare_geometry_candidate(candidate, candidate_id, candidate_dir, model_engine,
                    architecture_mutation, baseline_manifest, baseline_manifest_path, cancel_check=cancel_check)
                if progress is not None:
                    progress(0.2, "Isolated geometry migrated exactly; training and evaluation remain required")
            elif architecture_mutation is not None:
                assert_architecture_quiescent(candidate)
                candidate.core_pager.flush()
                kind = architecture_mutation["mutation"]
                d, ff, old_neurons = int(candidate.config.d_model), int(candidate.config.d_ff), int(candidate.config.router_neurons)
                old_layers = int(candidate.config.n_layers)
                new_layers, new_neurons = growth_dimensions(candidate.config, architecture_mutation)
                growth_reserve = _native_growth_reserve(candidate.config, architecture_mutation, candidate.router)
                additions = growth_reserve["additions"]
                nonweight_transient = growth_reserve["nonweightTransientBytes"]
                estimated_bytes = growth_reserve["estimatedBytes"]
                if not candidate._allow_substrate_growth(estimated_bytes):
                    raise ValueError(
                        "architecture growth paused at the host resource reserve"
                    )
                # Packed owner paging does not cover STDP timing/activity or
                # other ordinary controls. Admit their complete simultaneous
                # transfer before allocating a larger accelerator population.
                admission = getattr(candidate.core_pager, "reserve_admission", None)
                if candidate.device.type != "cpu" and callable(admission):
                    admission(max(4096, nonweight_transient), candidate.device)
                expert_count_before = int(candidate.decoder.expert_count)
                with preserve_runtime_rng(candidate.device):
                    if kind == "grow-experts":
                        if int(candidate.config.expert_routing_baseline_count) < 0:
                            candidate.config.expert_routing_baseline_count = expert_count_before
                        for _ in range(additions):
                            index = candidate.decoder.grow_expert()
                            candidate.decoder.experts[index].network.down.fill_ternary_(0)
                    elif kind == "grow-depth":
                        candidate.decoder.grow_depth(additions)
                    else:
                        region_sizes = (int(architecture_mutation["neuronsPerRegion"]),) * int(architecture_mutation["addRegions"]) if kind == "grow-regions" else None
                        candidate.router.grow_neurons(additions, region_sizes=region_sizes)
                candidate.config.n_layers = new_layers
                candidate.config.router_neurons = new_neurons
                candidate.config.native_architecture = reseal_native_descriptor(candidate.config, architecture_mutation)
                candidate.config.validate()
                candidate.core_pager.bind_names((("decoder.", candidate.decoder), ("router.", candidate.router)))
                runtime = candidate._resource_readings()
                activity = candidate._working_attention_status()
                heap = candidate.core_pager.status().get("cpuHeapBytes", 0)
                candidate._native_residency_baseline_bytes = max(
                    int(candidate._native_residency_baseline_bytes),
                    max(0, int(runtime.get("processMemoryBytes") or 0) - int(heap) - int(activity.get("residentBytes", 0))),
                )
                candidate.core_pager.refresh_budget(force=True)
                candidate._configure_working_attention_resources()
                candidate._replace_optimizer(learning_rate)
                candidate._sync_stability_state()
                candidate.save()
                preservation = {
                    filename: verify_preserved_tensor_prefixes(candidate_dir / "stable" / filename, model_engine / filename)
                    for filename in ("core.safetensors", "plasticity.safetensors")
                }
                architecture_result = {
                    **architecture_mutation,
                    "expertCountBefore": expert_count_before,
                    "expertCountAfter": int(candidate.decoder.expert_count),
                    "estimatedGrowthBytes": estimated_bytes,
                    "layersBefore": old_layers, "layersAfter": new_layers,
                    "routerNeuronsBefore": old_neurons, "routerNeuronsAfter": new_neurons,
                    "preservedBeforeTraining": preservation,
                    "normalizationAndHeadGeometryChanged": False,
                    "qualityVerified": False,
                    "resourceReadings": candidate._resource_readings(),
                }
                if progress is not None:
                    progress(
                        0.2,
                        "Compatible native architecture inserted with old-state byte proof",
                    )
            weight_patch_receipt = None
            if practice_prepared is not None:
                from .autonomous_practice import run_practice
                training = run_practice(candidate, candidate_dir, practice_prepared,
                    learning_rate=learning_rate, progress=progress, cancelled=cancel_check)
            elif nap_prepared is not None:
                from .nap import run_nap
                training = run_nap(candidate, candidate_dir, nap_prepared,
                    learning_rate=learning_rate, progress=progress, cancelled=cancel_check)
            elif weight_patch is not None:
                if mini_factor:
                    from .mini_factor_candidate import apply_mini_factor_patch
                    weight_patch_receipt = apply_mini_factor_patch(self.brain, candidate, candidate_dir, candidate_id,
                        weight_patch, weight_admission_record, cancelled=cancel_check)
                else:
                    from .weight_space import apply_weight_patch
                    weight_patch_receipt = apply_weight_patch(candidate, weight_patch, cancelled=cancel_check, admission=weight_admission)
                training = {"mode": "direct-weight-edit", "trainingPerformed": False, "steps": 0,
                    "promoted": False, "reason": "Direct patch completed; evaluation is still required"}
            elif clean_texts:
                def scaled_progress(
                    value: float,
                    message: str,
                    data: Optional[Dict[str, Any]] = None,
                ) -> None:
                    assert progress is not None
                    progress(
                        0.15 + 0.7 * float(value),
                        message,
                        dict(data) if isinstance(data, Mapping) else None,
                    )

                with learning_pipeline(candidate, "isolated-evolution-training", cancelled=cancel_check,
                        cancel_error=getattr(self.brain, "_outer_learning_cancel_error", None)):
                    training = candidate.train(
                        texts=clean_texts,
                        epochs=epochs,
                        learning_rate=learning_rate,
                        progress=(
                            (
                                scaled_progress
                            )
                            if progress is not None
                            else None
                        ),
                    )
            elif latent_replay and anchors.numel() > 0:
                def scaled_replay_progress(
                    value: float,
                    message: str,
                    data: Optional[Dict[str, Any]] = None,
                ) -> None:
                    assert progress is not None
                    progress(
                        0.15 + 0.7 * float(value),
                        message,
                        dict(data) if isinstance(data, Mapping) else None,
                    )

                with learning_pipeline(candidate, "isolated-evolution-replay", cancelled=cancel_check,
                        cancel_error=getattr(self.brain, "_outer_learning_cancel_error", None)):
                    training = candidate._train_evolution_replay_candidate(
                        steps=epochs,
                        progress=(
                            (
                                scaled_replay_progress
                            )
                            if progress is not None
                            else None
                        ),
                    )
            else:
                if geometry_change:
                    raise ValueError("geometry insertion is not training; the requested native learner is unavailable")
                training = {
                    "promoted": True,
                    "mode": "function-preserving-architecture-insertion",
                    "steps": 0,
                    "reason": (
                        "Compatible zero-residual/dormant-region capacity inserted "
                        "with old-state byte preservation; useful improvement remains unverified."
                    ),
                }
            candidate.save()
            final_objective = (
                self._objective_loss(candidate, clean_texts)
                if clean_texts
                else self._latent_loss(candidate, anchors, common_width)
            )
            final_capability = self._capability_loss(candidate)
            final_retention = self._latent_loss(candidate, anchors, common_width)
            candidate_state_checksum = _bundle_checksum(model_engine)
            candidate_metadata_sha256 = _file_sha256(model_engine / "brain.json")
            candidate_parameter_checksum = candidate.parameter_checksum()
            diff_sha, diff_norm = _diff_checksum(
                candidate_dir / "stable", model_engine
            )
            resources = _tensor_resources(model_engine)
            unsafe_files = [
                str(path.relative_to(candidate_dir))
                for path in candidate_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in UNSAFE_TENSOR_SUFFIXES
            ]
            changed = candidate_state_checksum != parent_state_checksum
            training_promoted = bool(training.get("promoted", False))
            if weight_patch_receipt is not None:
                training_promoted = weight_patch_receipt["completed"] and weight_patch_receipt["changedFactors" if mini_factor else "changedContacts"] > 0
                changed = candidate_parameter_checksum != parent_parameter_checksum
            if mini_factor:
                from .mini_factor_candidate import verify_mini_factor_candidate
                mini_record = {"nativeFormat": "mini-littlebit", "promotionAvailable": False,
                    "candidateParameterChecksum": candidate_parameter_checksum, "weightPatchReceipt": weight_patch_receipt}
                verify_mini_factor_candidate(self.brain, candidate, candidate_dir, candidate_id, mini_record,
                    baseline_manifest, cancelled=cancel_check)
                if (_file_sha256(self.engine_path / "brain.json") != parent_metadata_sha256
                        or self.brain.parameter_checksum() != parent_parameter_checksum):
                    raise ValueError("The original Mini owner changed during private factor staging")
            if geometry_change:
                training_promoted = _geometry_training_complete(training, epochs=epochs,
                    fingerprints=baseline_manifest["objectiveTextFingerprints"], latent_replay=bool(latent_replay),
                    insertion_parameter_checksum=baseline_manifest["geometryMigration"]["insertionParameterChecksum"],
                    candidate_parameter_checksum=candidate_parameter_checksum)
            training_measurement_sha = None
            nap_measurement_sha = None
            practice_measurement_sha = None
            if practice_prepared is not None:
                changed = candidate_parameter_checksum != parent_parameter_checksum
                if mini_practice and (_file_sha256(self.engine_path / "brain.json") != parent_metadata_sha256
                        or self.brain.parameter_checksum() != parent_parameter_checksum):
                    raise ValueError("The original Mini changed during its private autonomous practice")
                if training.get("practice", {}).get("completed") is True:
                    practice_measurement_sha = self._seal_practice_training(candidate_id, candidate,
                        _architecture_signature(model_engine), training, baseline_manifest,
                        state_checksum=candidate_state_checksum, metadata_sha256=candidate_metadata_sha256,
                        metrics={"objectiveLoss": final_objective, "capabilityLoss": final_capability, "retentionLoss": final_retention})
                training_promoted = training_promoted and practice_measurement_sha is not None
            if nap_prepared is not None:
                changed = candidate_parameter_checksum != parent_parameter_checksum
                if training.get("nap", {}).get("completed") is True:
                    nap_measurement_sha = self._seal_nap_training(candidate_id, candidate,
                        _architecture_signature(model_engine), training, baseline_manifest,
                        state_checksum=candidate_state_checksum, metadata_sha256=candidate_metadata_sha256,
                        metrics={"objectiveLoss": final_objective, "capabilityLoss": final_capability,
                            "retentionLoss": final_retention})
                else:
                    training_promoted = False
            if geometry_change and training_promoted:
                measurement = {"format": "omni-isolated-geometry-trained-measurement", "formatVersion": 1,
                    "candidateId": candidate_id, "benchmarkSha256": baseline_manifest["benchmarkSha256"],
                    "geometryManifestSha256": baseline_manifest["geometryMigration"]["manifestSha256"],
                    "candidateStateChecksum": candidate_state_checksum, "candidateMetadataSha256": candidate_metadata_sha256,
                    "candidateParameterChecksum": candidate_parameter_checksum, "training": training,
                    "candidateObjectiveLoss": final_objective, "candidateCapabilityLoss": final_capability,
                    "candidateRetentionLoss": final_retention, "functionPreserved": False}
                measurement["contentSha256"] = _json_sha256(measurement)
                measurement_path = self.baselines_path / (candidate_id + ".trained.json")
                atomic_write_json(measurement_path, measurement)
                training_measurement_sha = _file_sha256(measurement_path)
            status = "ready" if training_promoted and changed and not unsafe_files else "rejected"
            rejection = ""
            if not training_promoted:
                rejection = str(
                    training.get("rejection") or (training.get("practice", {}).get("reason") if practice_prepared is not None else None)
                    or (training.get("nap", {}).get("reason") if nap_prepared is not None else None)
                    or ("geometry candidate did not complete the requested native learning/parameter update"
                        if geometry_change else "isolated training did not pass")
                )
            elif not changed:
                rejection = "candidate produced no neural-state change"
            elif unsafe_files:
                rejection = "candidate contains unsafe executable tensor files"
            self.brain._record_candidate(
                candidate_dir,
                status=status,
                reason=rejection,
                readyAt=_iso_now() if status == "ready" else None,
                rejectedAt=_iso_now() if status == "rejected" else None,
                candidateParameterChecksum=candidate_parameter_checksum,
                candidateStateChecksum=candidate_state_checksum,
                candidateMetadataSha256=candidate_metadata_sha256,
                candidateDiffSha256=diff_sha,
                candidateDeltaNorm=diff_norm,
                candidateDeltaNormBasis="encoded-checkpoint-state-diff-not-learning-magnitude",
                training=training,
                **({"nap": training["nap"]} if nap_prepared is not None else {}),
                **({"napTrainingProofSha256": nap_measurement_sha} if nap_measurement_sha is not None else {}),
                **({"practice": training["practice"]} if practice_prepared is not None else {}),
                **({"practiceTrainingProofSha256": practice_measurement_sha} if practice_measurement_sha is not None else {}),
                **({"weightPatchReceipt": weight_patch_receipt} if weight_patch_receipt is not None else {}),
                **({"directPatchCompleted": True, "promotionAvailable": False} if mini_factor else {}),
                proposalWallSeconds=time.monotonic() - proposal_started,
                **({"geometryTrainingMeasurementSha256": training_measurement_sha} if geometry_change else {}),
                preliminaryMetrics={
                    "baselineObjectiveLoss": baseline_objective,
                    "candidateObjectiveLoss": final_objective,
                    "baselineCapabilityLoss": baseline_capability,
                    "candidateCapabilityLoss": final_capability,
                    "baselineRetentionLoss": baseline_retention,
                    "candidateRetentionLoss": final_retention,
                },
                resources=resources,
                architectureMutation=architecture_result,
                unsafeTensorFiles=unsafe_files,
                modelFiles=({"metadata": "model/engine/brain.json", "nativeState": "Root-selected immutable MSS roles",
                            **({"factorEditJournal": "mini-factor-edit.json"} if mini_factor else {})}
                    if basic_native_candidate or mini_factor or mini_practice else {
                    "metadata": "model/engine/brain.json",
                    "core": "model/engine/core.safetensors",
                    "plasticity": "model/engine/plasticity.safetensors",
                }),
                completedAt=_iso_now(),
            )
            result = read_json(candidate_dir / "candidate.json")
            self.brain.events.append(
                (
                    "architecture-evolution-candidate"
                    if candidate_type == "architecture"
                    else "neural-evolution-candidate"
                ),
                {
                    "candidateId": candidate_id,
                    "candidateType": candidate_type,
                    "status": status,
                    "parentStateChecksum": parent_state_checksum,
                    "candidateStateChecksum": candidate_state_checksum,
                    "candidateDiffSha256": diff_sha,
                    "objectives": objective_names,
                    "resources": resources,
                    "architectureMutation": architecture_result,
                    "reason": rejection,
                },
            )
            if progress is not None:
                progress(1.0 if status == "ready" else 0.85,
                    "Isolated neural candidate ready" if status == "ready" else "Isolated candidate rejected: " + rejection)
            return result
        except Exception as error:
            self.brain._record_candidate(
                candidate_dir,
                status="rejected",
                reason="candidate proposal failed: %s" % error,
                rejectedAt=_iso_now(),
            )
            raise
        finally:
            try:
                if (candidate is not None and candidate is not self.brain
                    and Path(candidate.engine_path).resolve() == model_engine.resolve()):
                    candidate.close()
            finally:
                candidate_rng.__exit__(None, None, None)

    def evaluate(self, candidate_id: str, *, cancel_check=None) -> Dict[str, Any]:
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            from .ultra_native_evolution import evaluate
            return evaluate(self, candidate_id, cancel_check=cancel_check)
        evaluation_started = time.monotonic()
        candidate_dir, record = self._record(candidate_id)
        if record.get("status") not in {"ready", "evaluated"}:
            raise ValueError(
                "candidate cannot be evaluated from status %s"
                % record.get("status")
            )
        baseline, anchors = self._load_baseline(candidate_id, record)
        nap_candidate = _nap_candidate(record, baseline)
        practice_candidate = _practice_candidate(record, baseline)
        architecture_mutation = baseline.get("architectureMutation")
        geometry_change = architecture_mutation is not None and architecture_mutation_policy(architecture_mutation)["geometryChanges"]
        model_path = self._model_path(candidate_dir)
        from .brain import AdaptiveBrain
        self._admit_isolated_load(model_path / "engine")
        candidate = None
        candidate_rng = preserve_runtime_rng(self.brain.device)
        candidate_rng.__enter__()
        try:
            candidate = AdaptiveBrain.load(model_path, expected_brain_id=self.brain.brain_id)
            model_engine = model_path / "engine"
            self._require_isolated_candidate(candidate, model_engine)
            state_checksum = _bundle_checksum(model_engine)
            integrity_passed = state_checksum == record.get(
                "candidateStateChecksum"
            )
            if record.get("candidateMetadataSha256") is not None:
                integrity_passed = integrity_passed and _file_sha256(model_engine / "brain.json") == record["candidateMetadataSha256"]
            candidate_architecture = _architecture_signature(model_engine)
            from .mini_factor_candidate import is_mini_factor_patch, verify_mini_factor_candidate
            mini_factor = is_mini_factor_patch(baseline.get("weightPatch"))
            mini_practice = practice_candidate and candidate.__dict__.get("_mini_native_host") is not None
            if (record.get("nativeFormat") == "mini-littlebit") != (mini_factor or mini_practice):
                raise ValueError("Mini candidate lost its exact paired evaluation method")
            mini_audit = (verify_mini_factor_candidate(self.brain, candidate, candidate_dir, candidate_id,
                record, baseline, cancelled=cancel_check) if mini_factor else None)
            nap_training = None
            practice_training = None
            if nap_candidate:
                nap_training = self._load_nap_training(candidate_id, record, baseline,
                    state_checksum=state_checksum, metadata_sha256=_file_sha256(model_engine / "brain.json"),
                    candidate=candidate, signature=candidate_architecture)
            if practice_candidate:
                practice_training = self._load_practice_training(candidate_id, record, baseline,
                    state_checksum=state_checksum, metadata_sha256=_file_sha256(model_engine / "brain.json"),
                    candidate=candidate, signature=candidate_architecture, cancel_check=cancel_check)
                if mini_practice:
                    from .autonomous_practice_proof import audit_mini_practice_packed_owners
                    from .mini_factor_candidate import _isolated

                    _isolated(self.brain, candidate, candidate_dir, candidate_id)
                    mini_audit = audit_mini_practice_packed_owners(candidate)
            geometry_manifest, geometry_training = None, None
            if geometry_change:
                geometry_manifest = self._load_geometry_migration(candidate_dir, record, baseline)
                geometry_training = self._load_geometry_training(candidate_id, candidate_dir, record, baseline)
                descriptor = validate_native_architecture(read_json(model_engine / "brain.json")["config"].get("native_architecture"))
                if (descriptor["sha256"] != geometry_manifest["candidateArchitectureSha256"]
                    or candidate.parameter_checksum() != geometry_training["candidateParameterChecksum"]):
                    raise ValueError("geometry trained neural/architecture identity changed before evaluation")
            if "geometryHoldouts" not in baseline and not practice_candidate:
                raise ValueError("archived native candidate lacks protected paired baseline evidence; propose a new candidate")
            geometry_holdouts = paired_statistics = practice_holdouts = practice_checks = None
            if "geometryHoldouts" in baseline:
                geometry_holdouts = _geometry_holdout_metrics(candidate, baseline["objectiveTextFingerprints"],
                    expected_benchmark_sha256=baseline["geometryHoldouts"]["benchmarkSha256"],
                    score_path=self.baselines_path / (candidate_id + ".paired-candidate.jsonl"))
                paired_statistics = paired_improvement_statistics(
                    self.baselines_path / (candidate_id + ".paired-baseline.jsonl"),
                    self.baselines_path / (candidate_id + ".paired-candidate.jsonl"),
                    baseline["geometryHoldouts"]["pairedScores"], geometry_holdouts["pairedScores"],
                    objectives=baseline["objectives"])
            if practice_candidate:
                from .autonomous_practice_proof import verify_practice_evaluation_files
                verify_practice_evaluation_files(baseline["practiceManifest"], baseline["practiceHoldouts"],
                    evidence_directory=candidate_dir, resource_policy=candidate.resource_policy, cancelled=cancel_check)
                practice_holdouts = _practice_evaluation_metrics(candidate, candidate_dir, baseline["practiceManifest"], cancel_check=cancel_check)
                practice_checks = _practice_evaluation_checks(baseline["practiceManifest"], baseline["practiceHoldouts"], practice_holdouts)
            architecture_passed = practice_training is not None if practice_candidate else nap_training is not None if nap_candidate else _architecture_compatible(
                baseline["architecture"],
                candidate_architecture,
                architecture_mutation,
                geometry_manifest["ownerInventory"] if geometry_manifest is not None else None,
            )
            resources = _tensor_resources(model_engine)
            baseline_bytes = int(baseline["resources"]["tensorBytes"])
            growth_bytes = max(0, resources["tensorBytes"] - baseline_bytes)
            resource_readings = candidate._resource_readings()
            disk_free = resource_readings.get("diskFreeBytes")
            memory_free = resource_readings.get("availableMemoryBytes")
            resource_passed = not (
                (
                    isinstance(disk_free, int)
                    and disk_free < max(512 * 1024 * 1024, growth_bytes * 8)
                )
                or (
                    isinstance(memory_free, int)
                    and memory_free < max(384 * 1024 * 1024, growth_bytes * 4)
                )
            )
            if geometry_change:
                admission = candidate.resource_policy.status()
                resource_passed = not admission.get("memoryPressure", True) and not admission.get("diskPressure", True)
            resources["growthBytes"] = growth_bytes
            resources["host"] = resource_readings
            audit = mini_audit if mini_factor or mini_practice else candidate._ternary_audit()
            native_integrity_passed = (
                float(audit.get("coverage", 0.0)) == 1.0
                and not audit.get("violations")
            )
            capability_loss = self._capability_loss(candidate)
            common_width = baseline.get("geometryRetentionPolicy", {}).get("comparedWidth")
            retention_loss = self._latent_loss(candidate, anchors, common_width)
            if geometry_change and candidate.parameter_checksum() != geometry_training["candidateParameterChecksum"]:
                raise ValueError("geometry evaluator mutated authoritative neural parameters")
            preliminary = record.get("preliminaryMetrics", {})
            baseline_objective = float(baseline["baselineObjectiveLoss"])
            objective_loss = float(
                retention_loss if mini_factor else practice_training["candidateObjectiveLoss"] if practice_training is not None else
                nap_training["candidateObjectiveLoss"] if nap_training is not None else
                geometry_training["candidateObjectiveLoss"] if geometry_training is not None else preliminary.get("candidateObjectiveLoss", math.inf)
            )
            objective_passed = (
                math.isfinite(objective_loss)
                and objective_loss <= baseline_objective * 1.05 + 1e-6
            )
            capability_passed = (
                math.isfinite(capability_loss)
                and capability_loss
                <= float(baseline["baselineCapabilityLoss"]) * 1.25 + 1e-6
            )
            retention_passed = (
                math.isfinite(retention_loss)
                and retention_loss
                <= float(baseline["baselineRetentionLoss"]) * 1.10 + 1e-6
            )
            if nap_candidate:
                objective_passed = _nap_non_regression(objective_loss, baseline_objective)
                capability_passed = _nap_non_regression(capability_loss, float(baseline["baselineCapabilityLoss"]))
                retention_passed = _nap_non_regression(retention_loss, float(baseline["baselineRetentionLoss"]))
                if candidate.parameter_checksum() != record["candidateParameterChecksum"]:
                    raise ValueError("Nap evaluation altered authoritative learned parameters")
            if practice_candidate:
                objective_passed = math.isfinite(objective_loss) and objective_loss <= baseline_objective + 1e-12
                capability_passed = math.isfinite(capability_loss) and capability_loss <= float(baseline["baselineCapabilityLoss"]) + 1e-12
                retention_passed = math.isfinite(retention_loss) and retention_loss <= float(baseline["baselineRetentionLoss"]) + 1e-12
                if candidate.parameter_checksum() != record["candidateParameterChecksum"]:
                    raise ValueError("Practice evaluation altered authoritative learned parameters")
            if mini_factor and candidate.parameter_checksum() != record["candidateParameterChecksum"]:
                raise ValueError("Mini paired evaluation altered authoritative factors")
            changed = state_checksum != baseline["parentStateChecksum"]
            if nap_candidate or practice_candidate:
                changed = candidate.parameter_checksum() != baseline["parentParameterChecksum"]
            checks = {
                "integrity": integrity_passed,
                "architectureCompatible": architecture_passed,
                "resources": resource_passed,
                "miniPackedIntegrity" if mini_factor or mini_practice else "ternaryCoverage": native_integrity_passed,
                "objectiveNonRegression": objective_passed,
                "capabilityRetention": capability_passed,
                "neuralRetention": retention_passed,
                "changed": changed,
            }
            if mini_factor:
                checks["directPatchCompleted"] = mini_audit is not None
            elif "weightPatch" in baseline:
                from .weight_space import valid_patch_receipt
                checks["directPatchCompleted"] = valid_patch_receipt(record, baseline, candidate.parameter_checksum())
            if nap_candidate:
                checks["napCompleted"] = nap_training is not None
            if practice_candidate:
                checks.update(practiceCompleted=practice_training is not None, practiceUnchangedNonTargets=practice_training is not None)
                checks.update(practice_checks)
            if geometry_change:
                checks["geometryMigrationVerified"] = geometry_manifest is not None
                checks["trainingCompleted"] = geometry_training is not None
            if geometry_holdouts is not None:
                geometry_checks = _geometry_holdout_checks(baseline["geometryHoldouts"], geometry_holdouts, statistics=paired_statistics)
                if practice_candidate:
                    geometry_checks.pop("statisticallySupportedImprovement")
                    checks["practiceRegisteredHoldoutsPreserved"] = all(geometry_checks.values())
                checks.update(geometry_checks)
            passed = all(checks.values())
            failures = [name for name, value in checks.items() if not value]
            metrics = {
                "baselineObjectiveLoss": baseline_objective,
                "candidateObjectiveLoss": objective_loss,
                "baselineCapabilityLoss": float(
                    baseline["baselineCapabilityLoss"]
                ),
                "candidateCapabilityLoss": capability_loss,
                "baselineRetentionLoss": float(
                    baseline["baselineRetentionLoss"]
                ),
                "candidateRetentionLoss": retention_loss,
                "candidateDeltaNorm": float(
                    record.get("candidateDeltaNorm", 0.0)
                ),
                "expertCountBefore": int(
                    baseline["architecture"].get("expertCount", 0)
                ),
                "expertCountAfter": int(
                    candidate_architecture.get("expertCount", 0)
                ),
            }
            evaluation = {
                "evaluator": EVALUATOR_VERSION,
                "evaluatedAt": _iso_now(),
                "benchmarkSha256": baseline["benchmarkSha256"],
                "passed": passed,
                "checks": checks,
                "failures": failures,
                "metrics": metrics,
                "resources": resources,
                **({"miniPackedAudit": audit, "promotionAvailable": False} if mini_factor or mini_practice else {"ternaryAudit": audit}),
                "architectureMutation": record.get(
                    "architectureMutation"
                ),
                "architecture": candidate_architecture,
                "candidateDeltaNormBasis": record.get("candidateDeltaNormBasis", "legacy-checkpoint-state-diff"),
                **({"geometryHoldouts": geometry_holdouts, "pairedStatistics": paired_statistics} if geometry_holdouts is not None else {}),
                "candidateStateChecksum": state_checksum,
                "candidateMetadataSha256": _file_sha256(model_engine / "brain.json"),
            }
            if nap_candidate:
                evaluation["napTrainingProofSha256"] = record["napTrainingProofSha256"]
            if practice_candidate:
                evaluation.update(practiceTrainingProofSha256=record["practiceTrainingProofSha256"],
                    practiceHoldouts=practice_holdouts, practiceChecks=practice_checks,
                    practiceRetentionCoverage={"basis": "fixed-generated-whole-task-families-and-unchanged-non-target-owners",
                        "registeredHoldoutsAlsoUsed": geometry_holdouts is not None, "generalOldToolRetentionEstablished": False,
                        "statisticalConfidenceEstablished": False})
            if geometry_change:
                evaluation.update(functionPreserved=False, geometryRetentionPolicy=baseline["geometryRetentionPolicy"],
                    geometryManifestSha256=baseline["geometryMigration"]["manifestSha256"],
                    geometryTrainingMeasurementSha256=record["geometryTrainingMeasurementSha256"])
            parent_process = None
            parent_id = record.get("recursiveParentCandidateId")
            if isinstance(parent_id, str):
                _parent_directory, parent_record = self._record(parent_id)
                parent_evaluation = self._load_native_evaluation(parent_id, parent_record) if parent_record.get("evaluationFileSha256") else {}
                parent_process = parent_evaluation.get("processMeasurement")
            evaluation["processMeasurement"] = measured_process_comparison(passed=passed,
                wall_seconds=float(record.get("proposalWallSeconds", 0.)) + time.monotonic() - evaluation_started,
                statistics=None if practice_candidate else paired_statistics, parent=parent_process)
            if practice_candidate:
                evaluation["processMeasurement"].update(practiceBasis="paired-frozen-whole-task-contracts",
                    strictSuccessGain=practice_holdouts["strictSuccesses"] - baseline["practiceHoldouts"]["strictSuccesses"],
                    statisticalConfidenceEstablished=False)
            evaluation["evaluationSha256"] = _json_sha256(evaluation)
            evaluation_path = self.baselines_path / (candidate_id + ".evaluation.json")
            atomic_write_json(evaluation_path, evaluation)
            evaluation_file_sha = _file_sha256(evaluation_path)
            status = "evaluated" if passed else "rejected"
            self.brain._record_candidate(
                candidate_dir,
                status=status,
                evaluation=evaluation,
                evaluationFileSha256=evaluation_file_sha,
                reason=(
                    ""
                    if passed
                    else "candidate failed: %s" % ", ".join(failures)
                ),
                evaluatedAt=_iso_now(),
                rejectedAt=_iso_now() if not passed else None,
            )
            self.brain.events.append(
                "neural-evolution-evaluated",
                {
                    "candidateId": candidate_id,
                    "passed": passed,
                    "checks": checks,
                    "evaluationSha256": evaluation["evaluationSha256"],
                },
            )
            return {
                "brainId": self.brain.brain_id,
                "candidateId": candidate_id,
                **evaluation,
                "status": status,
            }
        except Exception as error:
            self.brain._record_candidate(candidate_dir, status="rejected",
                reason="native evaluation failed: %s" % error, rejectedAt=_iso_now())
            raise
        finally:
            try:
                if (candidate is not None and candidate is not self.brain
                    and Path(candidate.engine_path).resolve() == (model_path / "engine").resolve()):
                    candidate.close()
            finally:
                candidate_rng.__exit__(None, None, None)

    def list(self) -> Dict[str, Any]:
        candidates: List[Dict[str, Any]] = []
        if self.candidates_path.is_dir():
            for path in self.candidates_path.iterdir():
                record_path = path / "candidate.json"
                if not path.is_dir() or not record_path.is_file():
                    continue
                try:
                    record = read_json(record_path)
                except (OSError, ValueError, json.JSONDecodeError):
                    continue
                if record.get("kind") == "neural-evolution":
                    candidates.append(record)
        candidates.sort(
            key=lambda value: str(value.get("createdAt", "")), reverse=True
        )
        return {"brainId": self.brain.brain_id, "candidates": candidates}

    def reject(self, candidate_id: str, reason: str = "") -> Dict[str, Any]:
        candidate_dir, record = self._record(candidate_id)
        if record.get("status") == "promoted":
            raise ValueError("promoted candidates must be rolled back")
        if record.get("status") == "rolled-back":
            raise ValueError("rolled-back candidate is already terminal")
        final_reason = str(reason).strip() or "rejected by operator"
        self.brain._record_candidate(
            candidate_dir,
            status="rejected",
            reason=final_reason,
            rejectedAt=_iso_now(),
        )
        self.brain.events.append(
            "neural-evolution-rejected",
            {"candidateId": candidate_id, "reason": final_reason},
        )
        return {
            "brainId": self.brain.brain_id,
            "candidateId": candidate_id,
            "status": "rejected",
            "reason": final_reason,
        }

    def promote(self, candidate_id: str, *, geometry_authorization: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        if self.brain.__dict__.get("_mini_native_host") is not None or self.brain.__dict__.get("_mini_connected_mount") is not None:
            raise ValueError("Mini candidate promotion requires a native installation protocol; no live checkpoint was replaced")
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            from .ultra_native_evolution import UltraNativeEvolutionIncomplete
            raise UltraNativeEvolutionIncomplete("native promotion requires main's permission-checked complete snapshot installation; no live engine file was replaced")
        assert_architecture_quiescent(self.brain)
        candidate_dir, record = self._record(candidate_id)
        if record.get("status") == "ready":
            self.evaluate(candidate_id)
            candidate_dir, record = self._record(candidate_id)
        if record.get("status") != "evaluated":
            raise ValueError(
                "candidate must pass evaluation before promotion"
            )
        evaluation = record.get("evaluation", {})
        if not evaluation.get("passed"):
            raise ValueError("candidate evaluation did not pass")
        mutation = record.get("architectureMutation")
        geometry_change = isinstance(mutation, Mapping) and mutation.get("mutation") in {"resize-width", "repartition-heads"}
        baseline, _ = self._load_baseline(candidate_id, record)
        evaluation = self._verify_native_promotion_evidence(candidate_id, candidate_dir, record, baseline)
        if geometry_change:
            self._load_geometry_migration(candidate_dir, record, baseline)
            self._load_geometry_training(candidate_id, candidate_dir, record, baseline)
            evaluation = self._load_geometry_evaluation(candidate_id, record)
            if (evaluation.get("benchmarkSha256") != baseline["benchmarkSha256"]
                or evaluation.get("geometryManifestSha256") != baseline["geometryMigration"]["manifestSha256"]
                or evaluation.get("geometryTrainingMeasurementSha256") != record["geometryTrainingMeasurementSha256"]):
                raise ValueError("geometry evaluation does not bind its exact benchmark/migration/training identity")
            if not _geometry_promotion_authorized(geometry_authorization, candidate_id, evaluation, record["candidateStateChecksum"]):
                raise PermissionError("geometry promotion requires Ask approval or Full Authority bound to this passing evaluated candidate")
        live_parameter_checksum = self.brain.parameter_checksum()
        live_state_checksum = _bundle_checksum(self.engine_path)
        if (
            live_parameter_checksum != record.get("parentParameterChecksum")
            or live_state_checksum != record.get("parentStateChecksum")
            or (record.get("parentMetadataSha256") is not None
                and _file_sha256(self.engine_path / "brain.json") != record["parentMetadataSha256"])
        ):
            self.brain._record_candidate(
                candidate_dir,
                status="stale",
                reason="live baseline checksum changed after proposal",
                staleAt=_iso_now(),
                observedLiveParameterChecksum=live_parameter_checksum,
                observedLiveStateChecksum=live_state_checksum,
            )
            raise ValueError("candidate baseline is stale; live brain has changed")
        model_engine = self._model_path(candidate_dir) / "engine"
        from .unlearning_fence import require_snapshot_source_fence
        model_metadata = read_json(model_engine / "brain.json")
        require_snapshot_source_fence(self.brain.brain_id, model_metadata, model_engine)
        candidate_state_checksum = _bundle_checksum(model_engine)
        if candidate_state_checksum != record.get("candidateStateChecksum"):
            raise ValueError("candidate checkpoint failed checksum verification")
        if record.get("candidateMetadataSha256") is not None and _file_sha256(model_engine / "brain.json") != record["candidateMetadataSha256"]:
            raise ValueError("candidate metadata/context/lineage failed checksum verification")
        if _architecture_signature(model_engine) != evaluation.get("architecture"):
            raise ValueError("candidate architecture changed after immutable evaluation")
        if _nap_candidate(record, baseline):
            self._load_nap_training(candidate_id, record, baseline,
                state_checksum=candidate_state_checksum, metadata_sha256=_file_sha256(model_engine / "brain.json"),
                evaluation=evaluation)
        if _practice_candidate(record, baseline):
            self._load_practice_training(candidate_id, record, baseline,
                state_checksum=candidate_state_checksum, metadata_sha256=_file_sha256(model_engine / "brain.json"), evaluation=evaluation)
        self.brain._record_candidate(
            candidate_dir,
            status="promoting",
            operation="promote",
            promotionStartedAt=_iso_now(),
            rollbackPoint="stable/",
        )
        try:
            from .basic_evolution_checkpoint import is_basic_checkpoint, install_basic_checkpoint
            if is_basic_checkpoint(model_engine):
                install_basic_checkpoint(model_engine, self.engine_path, policy=self.brain.resource_policy)
            else:
                for filename in ("core.safetensors", "plasticity.safetensors"):
                    _copy_atomic(model_engine / filename, self.engine_path / filename)
                copy_substrate_snapshot(model_engine, self.engine_path)
                copy_mutable_state_snapshot(model_engine, self.engine_path)
                _copy_atomic(
                    model_engine / "brain.json",
                    self.engine_path / "brain.json",
                )
            promoted_checksum = _bundle_checksum(self.engine_path)
            if promoted_checksum != candidate_state_checksum:
                raise RuntimeError("promoted checkpoint checksum mismatch")
        except Exception:
            self.brain._restore_candidate_checkpoint(candidate_dir)
            self.brain._record_candidate(
                candidate_dir,
                status="rejected",
                reason="promotion failed; rollback point restored",
                rejectedAt=_iso_now(),
            )
            raise
        self.brain._record_candidate(
            candidate_dir,
            status="promoted",
            promotedAt=_iso_now(),
            promotedStateChecksum=promoted_checksum,
            promotedMetadataSha256=_file_sha256(self.engine_path / "brain.json"),
            rollbackAvailable=True,
        )
        candidate_type = str(record.get("candidateType", "neural"))
        self.brain.events.append(
            (
                "architecture-evolution-promoted"
                if candidate_type == "architecture"
                else "neural-evolution-promoted"
            ),
            {
                "candidateId": candidate_id,
                "candidateType": candidate_type,
                "parentStateChecksum": record["parentStateChecksum"],
                "promotedStateChecksum": promoted_checksum,
                "candidateDiffSha256": record["candidateDiffSha256"],
                "evaluationSha256": evaluation.get("evaluationSha256"),
                "rollbackPoint": "stable/",
                "architectureMutation": record.get(
                    "architectureMutation"
                ),
            },
        )
        return {
            "brainId": self.brain.brain_id,
            "candidateId": candidate_id,
            "promoted": True,
            "parameterChecksumBefore": record["parentParameterChecksum"],
            "stateChecksumBefore": record["parentStateChecksum"],
            "stateChecksumAfter": promoted_checksum,
            "rollbackAvailable": True,
            "reloadRequired": True,
            "candidateType": candidate_type,
            "architectureMutation": record.get(
                "architectureMutation"
            ),
        }

    def rollback(self, candidate_id: str, force: bool = False) -> Dict[str, Any]:
        if self.brain.__dict__.get("_mini_native_host") is not None or self.brain.__dict__.get("_mini_connected_mount") is not None:
            raise ValueError("Mini candidate rollback requires native installation custody; no live checkpoint was replaced")
        if self.brain.__dict__.get("_ultra_native_host") is not None:
            from .ultra_native_evolution import UltraNativeEvolutionIncomplete
            raise UltraNativeEvolutionIncomplete("native rollback requires main's exact complete snapshot recovery path; no legacy16 files were accessed")
        assert_architecture_quiescent(self.brain)
        candidate_dir, record = self._record(candidate_id)
        if record.get("status") != "promoted":
            raise ValueError("only a promoted candidate can be rolled back")
        current_checksum = _bundle_checksum(self.engine_path)
        expected = str(record.get("promotedStateChecksum", ""))
        metadata_changed = record.get("promotedMetadataSha256") is not None and _file_sha256(self.engine_path / "brain.json") != record["promotedMetadataSha256"]
        if (current_checksum != expected or metadata_changed) and not force:
            raise ValueError(
                "live brain changed after promotion; explicit force is required"
            )
        self.brain._record_candidate(
            candidate_dir,
            # Existing crash recovery treats this phase as a recoverable
            # checkpoint transaction and restores ``stable/``.
            status="promoting",
            operation="rollback",
            rollbackStartedAt=_iso_now(),
        )
        self.brain._restore_candidate_checkpoint(candidate_dir)
        restored_checksum = _bundle_checksum(self.engine_path)
        if restored_checksum != record.get("parentStateChecksum"):
            raise RuntimeError("rollback point checksum mismatch")
        if record.get("parentMetadataSha256") is not None and _file_sha256(self.engine_path / "brain.json") != record["parentMetadataSha256"]:
            raise RuntimeError("rollback point metadata/context/lineage checksum mismatch")
        self.brain._record_candidate(
            candidate_dir,
            status="rolled-back",
            rolledBackAt=_iso_now(),
            rollbackForced=bool(force),
            restoredStateChecksum=restored_checksum,
            rollbackAvailable=False,
        )
        self.brain.events.append(
            (
                "architecture-evolution-rolled-back"
                if record.get("candidateType") == "architecture"
                else "neural-evolution-rolled-back"
            ),
            {
                "candidateId": candidate_id,
                "candidateType": record.get("candidateType", "neural"),
                "forced": bool(force),
                "stateChecksumBefore": current_checksum,
                "stateChecksumAfter": restored_checksum,
            },
        )
        return {
            "brainId": self.brain.brain_id,
            "candidateId": candidate_id,
            "rolledBack": True,
            "stateChecksumBefore": current_checksum,
            "stateChecksumAfter": restored_checksum,
            "reloadRequired": True,
        }
