"""Actual native26 evolution over isolated, complete, shared-RCC checkpoints.

No legacy16 export, process RNG reset, float weight master, or in-place live
engine publication is used. Candidate insertion/training and real registered
paired evaluation are separate from main's permission-checked snapshot install.
The original construction descriptor is provenance, not a fresh estimate of a
grown forest. Unsupported coordinate migrations fail before a source mutation.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import math
from pathlib import Path
import time
import uuid

import torch
from torch.nn import functional as F

from .architecture_migration import assert_architecture_quiescent, normalize_architecture_change
from .evolution_anchors import RetentionAnchorFile
from .persistence import atomic_write_json, read_json
from .registered_geometry_holdouts import load_registered_geometry_holdouts, register_geometry_holdouts
from .ultra_evolution_checkpoint import UltraEvolutionCheckpointSource, validate_checkpoint_receipt
from .ultra_evolution_custody import UltraEvolutionPrivateStage
from .ultra_evolution_frontier import native_evolution_frontier
from .ultra_evolution_random import actual_native_host
from .ultra_host_activity_state import canonical, metadata_bound
from .ultra_native_factory import REGISTRY_DOMAIN
from .ultra_parent_rebind import _file
from .ultra_state_store import _safe_ancestors


FORMAT = "omni-ultra-native-evolution"
VERSION = 1
_RETIREMENTS = {}


class UltraNativeEvolutionIncomplete(ValueError): pass


class _Retirement:
    def __init__(self, owners):
        self.owners = list(owners)
        self.key = uuid.uuid4().hex

    def close(self):
        while self.owners:
            self.owners[0].close()
            self.owners.pop(0)
        _RETIREMENTS.pop(self.key, None)


def _close_owners(owners):
    pending = _Retirement(value for value in owners if value is not None)
    try: pending.close()
    except BaseException as error:
        _RETIREMENTS[pending.key] = pending
        error.retirement_owner = pending
        raise


def _digest(value): return hashlib.sha256(canonical(value)).hexdigest()


def _cancel(cancelled):
    if cancelled is not None and cancelled(): raise InterruptedError("native evolution cancelled; its source/evidence is retained")


def _write_json(brain, path, value, purpose):
    """Use the existing atomic JSON writer with actual shared RAM/disk escrow."""
    path = Path(path)
    _safe_ancestors(path.parent)
    bound = metadata_bound(value) * 8 + 65536
    with brain.resource_policy.reserve_ram(bound, purpose + " metadata"):
        payload = canonical(value)
        lease = brain.resource_policy.reserve_spill(len(payload) + 65536, purpose)
        try:
            lease.bind_path(path)
            atomic_write_json(path, value)
            lease.commit(path=path)
        finally:
            try: lease.release()
            except BaseException as error:
                host = actual_native_host(brain)
                host._retire(lease)
                error.retirement_owner = host
                raise


def _read_json(brain, path, expected):
    path = Path(path)
    identity, _sha = _file(path, expected=expected)
    with brain.resource_policy.reserve_ram(identity[2] * 40 + 65536, "Ultra protected evolution JSON proof"):
        value = read_json(path)
        if _file(path, expected=expected)[0] != identity:
            raise ValueError("protected native evolution proof changed while reading")
        return value


def _record(manager, directory, **updates):
    path = directory / "candidate.json"
    value = read_json(path) if path.is_file() else {}
    value.update(updates)
    _write_json(manager.brain, path, value, "Ultra native evolution candidate record")
    return value


def _paths(manager, candidate_id):
    if type(candidate_id) is not str or len(candidate_id) != 32 or any(c not in "0123456789abcdef" for c in candidate_id):
        raise ValueError("native evolution candidate ID must be its exact generated identifier")
    storage = Path(manager.brain.storage_path).resolve()
    root = storage / "ultra-evolution" / candidate_id
    _safe_ancestors(root.parent)
    return root, {name: root / name for name in ("stable", "working", "model", "evaluation")}


def _require_native(manager):
    host = actual_native_host(manager.brain)
    if host is None: raise ValueError("native evolution cannot replace an ordinary saved architecture")
    # Current coordinate/recurrence staging deliberately has no implicit CPU
    # fallback. Device migration is a separate authenticated complete restore.
    if torch.device(manager.brain.device).type != "cpu":
        raise UltraNativeEvolutionIncomplete("native candidate evaluation requires its supported CPU boundary; live device state is unchanged")
    return host


@contextmanager
def _read_only_measurement(candidate):
    """Hold every real neural writer while changing evaluation modes."""
    host = actual_native_host(candidate)
    boundary = _neural_boundary(host)
    domains = getattr(boundary, "domains", (boundary,))
    with ExitStack() as scopes:
        for domain in domains: scopes.enter_context(domain.slow_transaction())
        bound = 65536 + sum(128 for _node in host.result.module.modules())
        scopes.enter_context(host.resources.reserve_ram(bound, "Ultra actual all-domain evaluator mode custody"))
        modes = tuple((node, node.training) for node in host.result.module.modules())
        with torch.no_grad():
            try:
                for node, _mode in modes: node.training = False
                yield
            finally:
                for node, mode in modes: node.training = mode


def _neural_boundary(host):
    from .ultra_connected_host import UltraConnectedBrainHost
    return host.result.domain if type(host) is UltraConnectedBrainHost else host.result.registry_domain


def _geometry(candidate):
    """Actual source aliases/geometries, never fresh inventory(sum(width))."""
    host = actual_native_host(candidate)
    from .ultra_torch import UltraTorchMatrixOwner
    from .ultra_spiking import UltraSTDPSynapses
    from .ultra_torch_cortex import UltraTorchCorticalRegion
    rows, seen = [], {}
    boundary = _neural_boundary(host)
    with boundary.execution_read(kind="evolution-actual-geometry"):
        bound = 65536 + sum(4096 + len(path.encode("utf-8")) * 8
            for path, _node in host.result.module.named_modules(remove_duplicate=False))
        bound += _qualified_head_geometry_bound(host.result)
        with host.resources.reserve_ram(bound, "Ultra retained actual evolution geometry"), boundary.registry_read():
            return _geometry_locked(candidate, host, rows, seen, UltraTorchMatrixOwner, UltraSTDPSynapses, UltraTorchCorticalRegion)


def _qualified_head_geometry_bound(result):
    from .ultra_connected_native import UltraNativeConnectedForest
    from .ultra_native_factory import UltraNativeFactoryResult
    if type(result) is not UltraNativeConnectedForest: return 0
    seen, cost = set(), 0
    def visit(current, depth, path_bytes):
        nonlocal cost
        if (type(current) not in (UltraNativeConnectedForest, UltraNativeFactoryResult) or depth > 128
                or id(current) in seen or current._closed or current._closing):
            raise ValueError("qualified evolution geometry requires distinct actual native forest nodes")
        seen.add(id(current)); cost += 8192 + path_bytes * 8
        if type(current) is UltraNativeConnectedForest:
            for parent in current.parents:
                visit(parent.component.result, depth + 1, path_bytes + len(parent.component.region_id.encode()))
    visit(result, 0, 0)
    return cost


def _qualified_head_geometries(result):
    """Internal proof of actual per-node heads, not a new brain-map inventory."""
    from .ultra_connected_native import UltraNativeConnectedForest
    from .ultra_native_factory import UltraNativeFactoryResult
    _qualified_head_geometry_bound(result)
    if type(result) is not UltraNativeConnectedForest: return ()
    records = []
    def visit(current, path):
        config = current.module.decoder.config
        records.append({"regionPath": list(path), "scope": "bridge" if type(current) is UltraNativeConnectedForest else "single",
            "headGeometry": {name: int(getattr(config, name)) for name in ("d_model", "d_ff", "n_heads", "idea_dim")}})
        if type(current) is UltraNativeConnectedForest:
            for parent in current.parents: visit(parent.component.result, (*path, parent.component.region_id))
    visit(result, ())
    return records


def _geometry_locked(candidate, host, rows, seen, UltraTorchMatrixOwner, UltraSTDPSynapses, UltraTorchCorticalRegion):
    for path, node in host.result.module.named_modules(remove_duplicate=False):
        if type(node) is UltraTorchMatrixOwner:
            address = seen.get(id(node))
            if address is None:
                address = {"ownerId": node.owner_id, "paths": [], "shape": list(node.matrix.shape),
                    "biasShape": None if node.bias_matrix is None else list(node.bias_matrix.shape),
                    "activityStateFormat": node.activity_state_format}
                rows.append(address); seen[id(node)] = address
            address["paths"].append(path)
    recurrence = [{"ownerId": node.owner_id, "path": path, "preNeurons": node.pre_neurons,
        "postNeurons": node.post_neurons} for path, node in host.result.module.named_modules()
        if type(node) is UltraSTDPSynapses]
    cortical = [{"ownerId": node.owner_id, "path": path, "width": node.width}
        for path, node in host.result.module.named_modules() if type(node) is UltraTorchCorticalRegion]
    # The exact factory lifetime must not let an unobserved learned family
    # silently disappear from this independently sealed geometry proof.
    if (len(rows) != len(host.result.owners) or len(recurrence) != len(host.result.recurrence_owners) or
            len(cortical) != len(host.result.cortical_regions)):
        raise ValueError("native evolution geometry omitted a registered learned family")
    value = {"format": "omni-ultra-evolution-actual-geometry", "version": 1,
        "constructionArchitectureSha256": candidate.config.native_architecture["sha256"],
        "headGeometry": {name: int(getattr(candidate.config, name)) for name in ("d_model", "d_ff", "n_heads", "idea_dim")},
        "projections": rows, "recurrences": recurrence, "cortical": cortical}
    regions = _qualified_head_geometries(host.result)
    if regions: value["qualifiedHeadGeometries"] = regions
    return value


def _metrics(manager, candidate, texts, anchors, *, coordinates=None):
    # Width/head migration may use only source-issued ORIGINAL coordinates,
    # never a guessed shared prefix. Public proposals use this same protected
    # private-candidate path; availability does not imply lifecycle verification.
    if coordinates is not None:
        from .ultra_evolution_anchor_coordinates import UltraAnchorCoordinates, measure_private_anchor_retention
        if type(coordinates) is not UltraAnchorCoordinates or coordinates.brain is not candidate or coordinates.anchors is not anchors:
            raise ValueError("native metrics received another private anchor/candidate lifetime")
    before = candidate.parameter_checksum()
    with _read_only_measurement(candidate):
        if coordinates is not None:
            retention = measure_private_anchor_retention(coordinates)
            objective = manager._objective_loss(candidate, texts) if texts else retention
            capability = manager._capability_loss(candidate)
        else:
            objective = manager._objective_loss(candidate, texts) if texts else manager._latent_loss(candidate, anchors)
            capability = manager._capability_loss(candidate)
            retention = manager._latent_loss(candidate, anchors)
    if before != candidate.parameter_checksum(): raise ValueError("native read-only evolution evaluator changed learned authority")
    if any(not math.isfinite(value) or value < 0 for value in (objective, capability, retention)):
        raise ValueError("native evolution metrics are nonfinite or negative")
    return {"objectiveLoss": objective, "capabilityLoss": capability, "retentionLoss": retention}


def _insert(custody, mutation, cancelled):
    brain = custody.brain
    if mutation is None:
        custody.begin_mutation()
        return None
    assert_architecture_quiescent(brain)
    before = _geometry(brain)
    kind = mutation["mutation"]
    width_migration = None
    if kind in ("resize-width", "repartition-heads"):
        from .ultra_native_width import grow_private_width
        width_migration = grow_private_width(custody, mutation, cancelled=cancelled)
    elif kind in ("grow-router", "grow-regions"):
        from .ultra_native_router_geometry import grow_private_router
        sizes = (mutation["neuronsPerRegion"],) * mutation["addRegions"] if kind == "grow-regions" else None
        amount = sum(sizes) if sizes is not None else mutation["addNeurons"]
        grow_private_router(custody, amount, region_sizes=sizes, cancelled=cancelled)
    else:
        custody.begin_mutation()
        domain = brain.decoder.__dict__[REGISTRY_DOMAIN]
        with domain.quiescent_growth(cancelled=cancelled):
            if kind == "grow-experts":
                for _ in range(mutation["addExperts"]):
                    _cancel(cancelled); brain.decoder.grow_expert()
            elif kind == "grow-depth": brain.decoder.grow_depth(mutation["addLayers"])
            else: raise UltraNativeEvolutionIncomplete("native width/head coordinate migration has not been integrated; no legacy16 reseal is permitted")
    after = _geometry(brain)
    if before == after: raise ValueError("requested native architecture insertion produced no actual geometry change")
    return {**mutation, "before": before, "after": after, "functionPreserved": width_migration is None,
        "normalizationAndHeadGeometryChanged": width_migration is not None, "qualityVerified": False,
        "originalConstructionDescriptorRetained": True, "actualGrowthJournalRequired": True,
        **({"nativeCoordinateMigration": width_migration} if width_migration is not None else {})}


def _train(candidate, texts, anchors, epochs, learning_rate, progress, cancelled, *, coordinates=None):
    """Use the existing real all-six logical learner, not legacy train()."""
    from .ultra_native_training import native_training_batch, native_training_random_scope
    if coordinates is not None:
        from .ultra_evolution_anchor_coordinates import UltraAnchorCoordinates
        if type(coordinates) is not UltraAnchorCoordinates or coordinates.brain is not candidate or coordinates.anchors is not anchors:
            raise ValueError("native training received another private anchor/candidate lifetime")
        coordinates.validate()
    before, steps_before = candidate.parameter_checksum(), int(candidate.counters["training_steps"])
    losses, windows, records = [], 0, 0
    if texts:
        for ordinal, text in enumerate(texts):
            def source(text=text):
                nonlocal windows
                for value in candidate.tokenizer.window_tensors(text, candidate.device,
                        max_length=min(candidate.config.max_seq_len, candidate._runtime_training_max_seq_len),
                        add_bos=True, add_eos=True):
                    _cancel(cancelled)
                    if value.shape[1] >= 2: windows += 1
                    yield value
            _cancel(cancelled)
            value = candidate._optimize_experience(text, candidate.memory.vector_for_text(text), epochs,
                learning_rate=learning_rate, window_source=source)
            losses.append(float(value["loss"]))
            records += 1
            if progress is not None: progress(.25 + .6 * (ordinal + 1) / len(texts), "Learning isolated native source windows")
    else:
        if not bool(candidate.config.consolidation_enabled) or not anchors.numel():
            raise ValueError("native replay evolution requires enabled consolidation and retained real replay")
        organic = candidate._organic_state()
        noise = max(.01, min(.12, .015 + .045 * float(organic["predictionError"]) +
            .030 * float(organic["uncertainty"]) + .020 * float(organic["novelty"]) + .010 * float(organic["tension"])))
        # The batching derives from the declared live compute allowance; every
        # retained row is trained on every requested pass, not a fixed prefix.
        if coordinates is not None:
            from .ultra_evolution_anchor_coordinates import _batch_rows
            rows = _batch_rows(coordinates)
            for epoch in range(epochs):
                for start in range(0, anchors.shape[0], rows):
                    _cancel(cancelled)
                    count = min(rows, anchors.shape[0] - start)
                    with native_training_batch(candidate):
                        with coordinates.batch(start, count) as batch:
                            random = native_training_random_scope().draw(tuple(batch.inputs.shape), dtype=batch.inputs.dtype,
                                device=batch.inputs.device, normal=True)
                            noisy = batch.inputs + random * noise
                            output = candidate.idea_adapter(noisy)
                            loss = batch.loss(output)
                            if not bool(torch.isfinite(loss)): raise ValueError("native mapped replay loss is nonfinite")
                            loss.backward()
                            value = float(loss.detach().item())
                            del loss, output, noisy, random
                    losses.append(value); windows += 1; records += count
                    candidate.counters["training_steps"] += 1
        else:
            width = int(anchors.shape[1])
            budget = max(width * 4, int(candidate.decoder.working_attention_pager.device_tile_budget_bytes) // 32)
            for epoch in range(epochs):
                for values in anchors.batches(max_rows=max(1, budget // (width * 4)), byte_budget=budget,
                        policy=candidate.resource_policy):
                    _cancel(cancelled)
                    with native_training_batch(candidate):
                        target = values.to(candidate.device)
                        random = native_training_random_scope().draw(tuple(target.shape), dtype=target.dtype,
                            device=target.device, normal=True)
                        loss = F.mse_loss(candidate.idea_adapter(target + random * noise), target.detach())
                        if not bool(torch.isfinite(loss)): raise ValueError("native replay loss is nonfinite")
                        loss.backward()
                    losses.append(float(loss.detach().item())); windows += 1; records += values.shape[0]
                    candidate.counters["training_steps"] += 1
    if coordinates is not None: coordinates.validate()
    steps = int(candidate.counters["training_steps"]) - steps_before
    after = candidate.parameter_checksum()
    if not losses or steps != windows or steps < 1 or any(not math.isfinite(value) for value in losses):
        raise ValueError("native candidate did not complete every requested logical window")
    return {"promoted": before != after, "mode": "isolated-native26-logical-learning", "steps": steps,
        "epochs": epochs, "samples": len(texts), "replayExamples": records if not texts else 0,
        "sourceWindows": windows, "allRequestedWindowsCompleted": True, "meanLoss": sum(losses) / len(losses),
        "parameterChecksumBefore": before, "parameterChecksumAfter": after,
        "trainingSequenceTokens": min(candidate.config.max_seq_len, candidate._runtime_training_max_seq_len)}


def _load_record(manager, candidate_id):
    _require_native(manager)
    directory, record = manager._record(candidate_id)
    _root, paths = _paths(manager, candidate_id)
    if (record.get("nativeFormat") != "ultra26" or record.get("nativeEvolutionVersion") != VERSION or
            record.get("brainId") != manager.brain.brain_id or record.get("modelEngine") !=
                str((paths["model"] / "engine").relative_to(Path(manager.brain.storage_path).resolve()))):
        raise ValueError("native candidate record does not bind its exact owned evolution namespace")
    return directory, record, paths


def propose(manager, **options):
    from . import evolution as common
    from .unlearning_replay import require_eligible_evolution_texts

    _require_native(manager)
    assert_architecture_quiescent(manager.brain)
    started = time.monotonic()
    nap_prepared = options.get("nap_prepared")
    practice_prepared = options.get("practice_prepared")
    if practice_prepared is not None:
        from .autonomous_practice import validate_prepared
        validate_prepared(practice_prepared)
        common._practice_request(practice=True, nap=nap_prepared is not None, nap_development=None,
            texts=options.get("texts"), source_ids=options.get("source_ids"), epochs=options.get("epochs", 1),
            latent_replay=options.get("latent_replay", False), architecture_change=options.get("architecture_change"),
            weight_patch=options.get("weight_patch"), geometry_holdouts=options.get("geometry_holdouts"))
    cancelled, progress = options.get("cancel_check"), options.get("progress")
    _cancel(cancelled)
    texts = list(nap_prepared["texts"]) if nap_prepared is not None else list(dict.fromkeys(
        value.replace("\0", "") for value in options.get("texts") or () if isinstance(value, str) and value.strip()))
    selected = list(dict.fromkeys(str(value) for value in options.get("source_ids") or () if str(value)))
    source_lookup = {str(row.get("id")): row for row in manager.brain.training_sources if isinstance(row, dict)}
    for source_id in (() if nap_prepared is not None else selected):
        raw = source_lookup.get(source_id, {}).get("raw_text")
        if isinstance(raw, str) and raw.strip(): texts.append(raw.replace("\0", ""))
        elif not options.get("latent_replay", False): raise ValueError("selected native source has no retained literal text: " + source_id)
    texts = list(dict.fromkeys(texts))
    if nap_prepared is None:
        require_eligible_evolution_texts(manager.brain, texts, cancelled=cancelled)
    mutation = normalize_architecture_change(options.get("architecture_change"))
    weight_patch = options.get("weight_patch")
    weight_admission = weight_admission_record = None
    if weight_patch is not None:
        from .weight_space import validate_weight_patch, admit_weight_patch, weight_patch_admission_record
        weight_patch = validate_weight_patch(weight_patch, manager.brain.brain_id, detach=False)
        if mutation is not None or options.get("latent_replay") or options.get("learning_rate") is not None:
            raise ValueError("Direct weight editing cannot combine geometry, replay or training")
        weight_admission = admit_weight_patch(manager.brain, weight_patch, cancelled=options.get("cancel_check"))
        weight_admission_record = weight_patch_admission_record(weight_admission)
    coordinate_migration = mutation is not None and mutation["mutation"] in ("resize-width", "repartition-heads")
    epochs = options.get("epochs", 1)
    if type(epochs) is not int or epochs < 1: raise ValueError("native evolution epochs must be a positive integer")
    objectives = list(options.get("objectives") or ["language-prediction", "modality-reconstruction", "typed-tool-prediction", "retention", "capability"])
    provenance = common._validate_json(dict(options.get("provenance") or {}), "native provenance")
    recursive = options.get("recursive_parent_candidate_id")
    if recursive is not None:
        _d, parent, _p = _load_record(manager, recursive)
        if parent.get("status") != "promoted": raise ValueError("recursive native process comparison requires its promoted recorded parent")
    if options.get("geometry_holdouts") is not None:
        register_geometry_holdouts(manager.brain, options["geometry_holdouts"], cancelled=cancelled)
    if practice_prepared is None or getattr(manager.brain, "geometry_holdout_registration", None) is not None:
        geometry = load_registered_geometry_holdouts(manager.engine_path, cancelled=cancelled)
        if practice_prepared is not None:
            from .autonomous_practice import require_practice_geometry_independence

            require_practice_geometry_independence(practice_prepared, geometry, manager.brain.resource_policy, cancelled=cancelled)
    if not texts and not options.get("latent_replay", False) and weight_patch is None and nap_prepared is None and practice_prepared is None:
        raise ValueError("native evolution needs real selected text or retained replay; insertion alone is not useful learning")
    manager.brain.save()
    parent_parameter = manager.brain.parameter_checksum()
    if weight_admission_record is not None and parent_parameter != weight_admission_record["appliedParentParameterChecksum"]:
        raise ValueError("Current native parent changed after inspected-page admission")
    parent_frontier = native_evolution_frontier(manager.brain)
    candidate_id = uuid.uuid4().hex
    root, paths = _paths(manager, candidate_id)
    directory = Path(manager.candidates_path) / candidate_id
    directory.mkdir(parents=True, exist_ok=False); root.mkdir(parents=True, exist_ok=False)
    manager.baselines_path.mkdir(parents=True, exist_ok=True)
    manifest_path, anchor_path = manager._baseline_paths(candidate_id)
    stable = custody = model = coordinates = None
    _record(manager, directory, id=candidate_id, kind="neural-evolution", nativeFormat="ultra26",
        nativeEvolutionVersion=VERSION, brainId=manager.brain.brain_id, status="editing" if weight_patch is not None else "training", createdAt=common._iso_now(),
        candidateType="weights" if weight_patch is not None else "architecture" if mutation is not None else "neural", parentParameterChecksum=parent_parameter,
        parentStateChecksum=parent_frontier["sha256"], parentFrontier=parent_frontier,
        objectives=objectives, provenance=provenance, sourceIds=selected, epochs=epochs,
        learningRate=options.get("learning_rate"), latentReplay=bool(options.get("latent_replay", False)),
        recursiveParentCandidateId=recursive, architectureMutation=mutation,
        **({"napRequested": True} if nap_prepared is not None else {}),
        **({"practiceRequested": True} if practice_prepared is not None else {}),
        modelEngine=str((paths["model"] / "engine").relative_to(Path(manager.brain.storage_path).resolve())))
    try:
        stable = UltraEvolutionCheckpointSource.stage(manager.engine_path, paths["stable"], "evolution:" + candidate_id,
            policy=manager.brain.resource_policy)
        stable_receipt = stable.receipt()
        custody = UltraEvolutionPrivateStage.restore(stable.engine, paths["working"], "evolution:" + candidate_id,
            policy=manager.brain.resource_policy)
        candidate = custody.brain
        if candidate.parameter_checksum() != parent_parameter: raise ValueError("native private restore changed the learned baseline")
        with _read_only_measurement(candidate): anchors = manager._latent_anchors(candidate, texts, anchor_path, candidate_id)
        anchor_sha = common._file_sha256(anchor_path)
        if coordinate_migration:
            from .ultra_evolution_anchor_coordinates import issue_private_anchor_coordinates
            coordinates = issue_private_anchor_coordinates(custody, stable, anchors,
                expected_anchor_sha=anchor_sha, expected_source_receipt=stable_receipt)
        metrics = _metrics(manager, candidate, texts, anchors, coordinates=coordinates)
        baseline = {"format": "omni-neural-evolution-baseline", "version": 1, "nativeFormat": "ultra26",
            "candidateId": candidate_id, "brainId": manager.brain.brain_id, "createdAt": common._iso_now(),
            "evaluator": common.EVALUATOR_VERSION, "parentParameterChecksum": parent_parameter,
            "parentStateChecksum": parent_frontier["sha256"], "parentMetadataSha256": stable_receipt["metadataSha256"],
            "parentCheckpoint": stable_receipt, "objectives": objectives, "objectiveTexts": texts,
            "objectiveTextFingerprints": [common._utf8_fingerprint(value) for value in texts], "sourceIds": selected,
            "baselineObjectiveLoss": metrics["objectiveLoss"], "baselineCapabilityLoss": metrics["capabilityLoss"],
            "baselineRetentionLoss": metrics["retentionLoss"], "retentionAnchors": anchors.shape[0],
            "architecture": _geometry(candidate), "architectureMutation": mutation,
            "anchorTensorSha256": anchor_sha, "provenanceSha256": common._json_sha256(provenance)}
        if weight_patch is not None:
            from .weight_space import patch_sha256
            baseline["weightPatch"], baseline["weightPatchSha256"] = weight_patch, patch_sha256(weight_patch)
            baseline["weightPatchAdmission"] = weight_admission_record
        with _read_only_measurement(candidate):
            if practice_prepared is not None:
                from .autonomous_practice_proof import capture_practice_baseline
                baseline["practiceManifest"] = common._validate_json(practice_prepared, "frozen autonomous practice manifest")
                baseline["practiceHoldouts"] = common._practice_evaluation_metrics(candidate, directory, practice_prepared, cancel_check=cancelled)
                baseline["practiceBefore"] = capture_practice_baseline(candidate, baseline["architecture"], practice_prepared)
            if practice_prepared is None or getattr(candidate, "geometry_holdout_registration", None) is not None:
                baseline["geometryHoldouts"] = common._geometry_holdout_metrics(candidate, baseline["objectiveTextFingerprints"],
                    cancel_check=cancelled, score_path=manager.baselines_path / (candidate_id + ".paired-baseline.jsonl"))
        if candidate.parameter_checksum() != parent_parameter:
            raise ValueError("native baseline anchor/holdout traversal changed learned authority")
        if nap_prepared is not None:
            from .nap_evolution_proof import capture_nap_baseline
            baseline.update(napBefore=capture_nap_baseline(candidate, baseline["architecture"], nap_prepared,
                    recipe=nap_prepared["napRecipe"]), napRecipe=nap_prepared["napRecipe"],
                napDevelopmentSha256=nap_prepared["development"]["developmentSha256"],
                napHoldoutBenchmarkSha256=nap_prepared["holdoutBenchmarkSha256"])
        baseline["benchmarkSha256"] = common._json_sha256(common._benchmark_payload(baseline))
        _write_json(manager.brain, manifest_path, baseline, "Ultra protected native evolution baseline")
        if coordinates is not None:
            coordinates.validate(); coordinates.close(); coordinates = None
        insertion = _insert(custody, mutation, cancelled)
        if insertion is not None:
            # The independently sealed insertion proof is not a training or
            # quality receipt. Final geometry must still match at evaluation.
            baseline["nativeInsertion"] = insertion
            _write_json(manager.brain, manifest_path, baseline, "Ultra protected native insertion evidence")
        if coordinate_migration:
            # A new source-issued mapper explains the now-current axes. The
            # pre-insertion mapper cannot be reused across a journal change.
            coordinates = issue_private_anchor_coordinates(custody, stable, anchors,
                expected_anchor_sha=anchor_sha, expected_source_receipt=stable_receipt)
        weight_patch_receipt = None
        if practice_prepared is not None:
            from .autonomous_practice import run_practice
            training = run_practice(candidate, directory, practice_prepared,
                learning_rate=options.get("learning_rate"), progress=progress, cancelled=cancelled)
        elif nap_prepared is not None:
            from .nap import run_nap
            training = run_nap(candidate, directory, nap_prepared,
                learning_rate=options.get("learning_rate"), progress=progress, cancelled=cancelled)
        elif weight_patch is not None:
            from .weight_space import apply_weight_patch
            weight_patch_receipt = apply_weight_patch(candidate, weight_patch, cancelled=cancelled, admission=weight_admission)
            training = {"mode": "direct-weight-edit", "trainingPerformed": False, "steps": 0,
                "promoted": False, "reason": "Direct patch completed; evaluation is still required"}
        else:
            training = _train(candidate, texts, anchors, epochs, options.get("learning_rate"), progress, cancelled,
                coordinates=coordinates)
        final = _metrics(manager, candidate, texts, anchors, coordinates=coordinates)
        if coordinates is not None:
            coordinates.validate(); coordinates.close(); coordinates = None
        candidate.save()
        frontier, parameter = native_evolution_frontier(candidate), candidate.parameter_checksum()
        model = custody.snapshot_current(paths["model"], "evolution:" + candidate_id)
        receipt = model.receipt()
        final_geometry = _geometry(candidate)
        expected_geometry = insertion["after"] if insertion is not None else baseline["architecture"]
        nap_measurement_sha = None
        practice_measurement_sha = None
        if practice_prepared is not None and training.get("practice", {}).get("completed") is True:
            practice_measurement_sha = manager._seal_practice_training(candidate_id, candidate, final_geometry, training, baseline,
                state_checksum=frontier["sha256"], metadata_sha256=receipt["metadataSha256"], metrics=final)
        elif nap_prepared is not None and training.get("nap", {}).get("completed") is True:
            nap_measurement_sha = manager._seal_nap_training(candidate_id, candidate, final_geometry, training, baseline,
                state_checksum=frontier["sha256"], metadata_sha256=receipt["metadataSha256"], metrics=final)
        elif final_geometry != expected_geometry:
            raise ValueError("native learning changed undeclared architecture geometry")
        completed = (weight_patch_receipt["completed"] and weight_patch_receipt["changedContacts"] > 0
            if weight_patch_receipt is not None else training["promoted"])
        if nap_prepared is not None:
            completed = completed and nap_measurement_sha is not None
        if practice_prepared is not None:
            completed = completed and practice_measurement_sha is not None
        status = "ready" if completed and parameter != parent_parameter else "rejected"
        delta = _digest({"before": parent_parameter, "after": parameter,
            "beforeGeometry": baseline["architecture"], "afterGeometry": final_geometry})
        result = _record(manager, directory, status=status, reason="" if status == "ready" else
                str(training.get("practice", {}).get("reason") or training.get("nap", {}).get("reason") or "native candidate produced no learned change"),
            readyAt=common._iso_now() if status == "ready" else None, completedAt=common._iso_now(),
            parentMetadataSha256=stable_receipt["metadataSha256"], parentCheckpoint=stable_receipt,
            baselineManifestSha256=common._file_sha256(manifest_path), benchmarkSha256=baseline["benchmarkSha256"],
            candidateParameterChecksum=parameter, candidateStateChecksum=frontier["sha256"], candidateFrontier=frontier,
            candidateMetadataSha256=receipt["metadataSha256"], candidateCheckpoint=receipt, candidateDiffSha256=delta,
            candidateDeltaNorm=None, candidateDeltaNormBasis="not-a-fabricated-float-weight-distance; exact-packed-before-after-digest",
            training=training, architectureMutation=insertion or mutation, actualGeometry=final_geometry,
            **({"nap": training["nap"]} if nap_prepared is not None else {}),
            **({"napTrainingProofSha256": nap_measurement_sha} if nap_measurement_sha is not None else {}),
            **({"practice": training["practice"]} if practice_prepared is not None else {}),
            **({"practiceTrainingProofSha256": practice_measurement_sha} if practice_measurement_sha is not None else {}),
            **({"weightPatchReceipt": weight_patch_receipt} if weight_patch_receipt is not None else {}),
            preliminaryMetrics={"baselineObjectiveLoss": metrics["objectiveLoss"], "candidateObjectiveLoss": final["objectiveLoss"],
                "baselineCapabilityLoss": metrics["capabilityLoss"], "candidateCapabilityLoss": final["capabilityLoss"],
                "baselineRetentionLoss": metrics["retentionLoss"], "candidateRetentionLoss": final["retentionLoss"]},
            resources={"physicalCheckpointBytes": receipt["physicalCheckpointBytes"], "source": "actual-complete-selected-closure"},
            proposalWallSeconds=time.monotonic() - started)
        stable.validate(); model.validate(); custody.validate()
        manager.brain.events.append("neural-evolution-candidate", {"candidateId": candidate_id, "nativeFormat": "ultra26", "status": status})
        if progress is not None: progress(1., "Native candidate saved; real paired evaluation is still required")
        return result
    except BaseException as error:
        _record(manager, directory, status="rejected", reason="native proposal failed: " + str(error), rejectedAt=common._iso_now())
        raise
    finally:
        # Complete copied evidence is retained. Only owned in-memory readers,
        # model lifetimes and temporary reservations are retired.
        _close_owners((coordinates, model, custody, stable))


def evaluate(manager, candidate_id, *, cancel_check=None):
    from . import evolution as common
    from .paired_geometry_statistics import paired_improvement_statistics
    started = time.monotonic()
    directory, record, paths = _load_record(manager, candidate_id)
    if record.get("status") not in ("ready", "evaluated"):
        raise ValueError("native candidate must finish isolated learning before evaluation")
    baseline_path, anchors_path = manager._baseline_paths(candidate_id)
    baseline = _read_json(manager.brain, baseline_path, record["baselineManifestSha256"])
    if (baseline.get("nativeFormat") != "ultra26" or baseline.get("candidateId") != candidate_id or
            common._json_sha256(common._benchmark_payload(baseline)) != record["benchmarkSha256"] or
            common._file_sha256(anchors_path) != baseline["anchorTensorSha256"]):
        raise ValueError("native candidate lost its independently protected baseline")
    nap_candidate = common._nap_candidate(record, baseline)
    practice_candidate = common._practice_candidate(record, baseline)
    anchors = RetentionAnchorFile(anchors_path, expected_width=baseline["architecture"]["headGeometry"]["idea_dim"])
    source = custody = original_source = coordinates = None
    try:
        mutation = baseline.get("architectureMutation")
        coordinate_migration = type(mutation) is dict and mutation.get("mutation") in ("resize-width", "repartition-heads")
        if coordinate_migration:
            # Evaluation's writable custody comes from candidate CURRENT,
            # not the original pre-insertion baseline. Reopen that protected
            # ORIGINAL explicitly rather than treating new axes as targets.
            original_receipt = validate_checkpoint_receipt(record["parentCheckpoint"])
            if validate_checkpoint_receipt(baseline["parentCheckpoint"]) != original_receipt:
                raise ValueError("native width evaluation lost its protected ORIGINAL checkpoint receipt")
            original_source = UltraEvolutionCheckpointSource.open(paths["stable"] / "engine", "evaluation-original:" + candidate_id,
                policy=manager.brain.resource_policy)
            if original_source.receipt() != original_receipt:
                raise ValueError("native width evaluation ORIGINAL source changed before candidate restore")
        source = UltraEvolutionCheckpointSource.open(paths["model"] / "engine", "evaluation:" + candidate_id,
            policy=manager.brain.resource_policy)
        if source.receipt() != validate_checkpoint_receipt(record["candidateCheckpoint"]):
            raise ValueError("native candidate selected Complete checkpoint changed before evaluation")
        destination = paths["evaluation"] / uuid.uuid4().hex
        destination.parent.mkdir(parents=True, exist_ok=True)
        custody = UltraEvolutionPrivateStage.restore(source.engine, destination, "evaluation:" + candidate_id,
            policy=manager.brain.resource_policy)
        candidate = custody.brain
        parameter = candidate.parameter_checksum()
        if coordinate_migration:
            from .ultra_evolution_anchor_coordinates import issue_private_anchor_coordinates
            coordinates = issue_private_anchor_coordinates(custody, original_source, anchors,
                expected_anchor_sha=baseline["anchorTensorSha256"], expected_source_receipt=original_receipt)
        metrics = _metrics(manager, candidate, baseline["objectiveTexts"], anchors, coordinates=coordinates)
        if coordinates is not None:
            coordinates.validate(); coordinates.close(); coordinates = None
        holdouts = statistics = practice_holdouts = practice_checks = None
        with _read_only_measurement(candidate):
            if "geometryHoldouts" in baseline:
                holdouts = common._geometry_holdout_metrics(candidate, baseline["objectiveTextFingerprints"],
                    expected_benchmark_sha256=baseline["geometryHoldouts"]["benchmarkSha256"],
                    score_path=manager.baselines_path / (candidate_id + ".paired-candidate.jsonl"))
            elif not practice_candidate:
                raise ValueError("native candidate lacks registered protected baseline evidence")
            if practice_candidate:
                from .autonomous_practice_proof import verify_practice_evaluation_files
                verify_practice_evaluation_files(baseline["practiceManifest"], baseline["practiceHoldouts"],
                    evidence_directory=directory, resource_policy=candidate.resource_policy, cancelled=cancel_check)
                practice_holdouts = common._practice_evaluation_metrics(candidate, directory, baseline["practiceManifest"], cancel_check=cancel_check)
                practice_checks = common._practice_evaluation_checks(baseline["practiceManifest"], baseline["practiceHoldouts"], practice_holdouts)
        if holdouts is not None:
            statistics = paired_improvement_statistics(manager.baselines_path / (candidate_id + ".paired-baseline.jsonl"),
                manager.baselines_path / (candidate_id + ".paired-candidate.jsonl"),
                baseline["geometryHoldouts"]["pairedScores"], holdouts["pairedScores"], objectives=baseline["objectives"])
        expected_geometry = baseline.get("nativeInsertion", {}).get("after", baseline["architecture"])
        geometry = _geometry(candidate)
        nap_training = None
        practice_training = None
        if nap_candidate:
            nap_training = manager._load_nap_training(candidate_id, record, baseline,
                state_checksum=record["candidateStateChecksum"], metadata_sha256=source.source.metadata_sha256,
                candidate=candidate, signature=geometry)
        if practice_candidate:
            practice_training = manager._load_practice_training(candidate_id, record, baseline,
                state_checksum=record["candidateStateChecksum"], metadata_sha256=source.source.metadata_sha256,
                candidate=candidate, signature=geometry, cancel_check=cancel_check)
        from .ultra_native_runtime import ultra_native_runtime_audit
        audit = ultra_native_runtime_audit(actual_native_host(candidate).result.module)
        readings = candidate.resource_policy.status()
        checks = {"integrity": parameter == record["candidateParameterChecksum"],
            "architectureCompatible": practice_training is not None if practice_candidate else nap_training is not None if nap_candidate else geometry == expected_geometry,
            "resources": not readings.get("memoryPressure", True) and not readings.get("diskPressure", True),
            # Retain the controller's gate name, not the legacy16 audit or a
            # fabricated sign-only coverage over native weighted contacts.
            "ternaryCoverage": audit.get("complete") is True and audit.get("connectionStrengthLevels") == 26,
            "objectiveNonRegression": metrics["objectiveLoss"] <= baseline["baselineObjectiveLoss"] * 1.05 + 1e-6,
            "capabilityRetention": metrics["capabilityLoss"] <= baseline["baselineCapabilityLoss"] * 1.25 + 1e-6,
            "neuralRetention": metrics["retentionLoss"] <= baseline["baselineRetentionLoss"] * 1.10 + 1e-6,
            "changed": parameter != baseline["parentParameterChecksum"]}
        if nap_candidate:
            checks.update(napCompleted=nap_training is not None,
                objectiveNonRegression=common._nap_non_regression(metrics["objectiveLoss"], baseline["baselineObjectiveLoss"]),
                capabilityRetention=common._nap_non_regression(metrics["capabilityLoss"], baseline["baselineCapabilityLoss"]),
                neuralRetention=common._nap_non_regression(metrics["retentionLoss"], baseline["baselineRetentionLoss"]))
        if practice_candidate:
            checks.update(practiceCompleted=practice_training is not None, practiceUnchangedNonTargets=practice_training is not None,
                objectiveNonRegression=metrics["objectiveLoss"] <= baseline["baselineObjectiveLoss"] + 1e-12,
                capabilityRetention=metrics["capabilityLoss"] <= baseline["baselineCapabilityLoss"] + 1e-12,
                neuralRetention=metrics["retentionLoss"] <= baseline["baselineRetentionLoss"] + 1e-12)
            checks.update(practice_checks)
        if "weightPatch" in baseline:
            from .weight_space import valid_patch_receipt
            checks["directPatchCompleted"] = valid_patch_receipt(record, baseline, parameter)
        else:
            checks["trainingCompleted"] = record.get("training", {}).get("allRequestedWindowsCompleted") is True
        if holdouts is not None:
            geometry_checks = common._geometry_holdout_checks(baseline["geometryHoldouts"], holdouts, statistics=statistics)
            if practice_candidate:
                geometry_checks.pop("statisticallySupportedImprovement")
                checks["practiceRegisteredHoldoutsPreserved"] = all(geometry_checks.values())
            checks.update(geometry_checks)
        if parameter != candidate.parameter_checksum(): raise ValueError("native evaluation altered learned authority")
        source.validate(); custody.validate()
        if original_source is not None: original_source.validate()
        passed = all(checks.values())
        evaluation = {"nativeFormat": "ultra26", "candidateId": candidate_id, "brainId": manager.brain.brain_id,
            "evaluator": common.EVALUATOR_VERSION, "evaluatedAt": common._iso_now(),
            "benchmarkSha256": baseline["benchmarkSha256"], "passed": passed, "checks": checks,
            "failures": [key for key, result in checks.items() if not result], "metrics": metrics,
            "resources": {"withinSelectedEnvelope": checks["resources"], "physicalCheckpointBytes": source.receipt()["physicalCheckpointBytes"]},
            "ternaryAudit": audit, "architecture": geometry,
            **({"geometryHoldouts": holdouts, "pairedStatistics": statistics} if holdouts is not None else {}),
            "candidateStateChecksum": record["candidateStateChecksum"], "candidateMetadataSha256": source.source.metadata_sha256,
            "processMeasurement": common.measured_process_comparison(passed=passed,
                wall_seconds=record["proposalWallSeconds"] + time.monotonic() - started, statistics=None if practice_candidate else statistics)}
        if nap_candidate:
            evaluation["napTrainingProofSha256"] = record["napTrainingProofSha256"]
        if practice_candidate:
            evaluation.update(practiceTrainingProofSha256=record["practiceTrainingProofSha256"], practiceHoldouts=practice_holdouts,
                practiceChecks=practice_checks, practiceRetentionCoverage={"basis": "fixed-generated-whole-task-families-and-unchanged-non-target-owners",
                    "registeredHoldoutsAlsoUsed": holdouts is not None, "generalOldToolRetentionEstablished": False,
                    "statisticalConfidenceEstablished": False})
            evaluation["processMeasurement"].update(practiceBasis="paired-frozen-whole-task-contracts",
                strictSuccessGain=practice_holdouts["strictSuccesses"] - baseline["practiceHoldouts"]["strictSuccesses"], statisticalConfidenceEstablished=False)
        evaluation["evaluationSha256"] = _digest(evaluation)
        path = manager.baselines_path / (candidate_id + ".evaluation.json")
        _write_json(manager.brain, path, evaluation, "Ultra protected paired native evaluation")
        status = "evaluated" if passed else "rejected"
        _record(manager, directory, status=status, evaluation=evaluation, evaluationFileSha256=common._file_sha256(path),
            evaluatedAt=common._iso_now(), reason="" if passed else "native evaluation failed: " + ", ".join(evaluation["failures"]))
        manager.brain.events.append("neural-evolution-evaluated", {"candidateId": candidate_id, "nativeFormat": "ultra26", "passed": passed})
        return {"brainId": manager.brain.brain_id, "candidateId": candidate_id, "status": status, **evaluation}
    except BaseException as error:
        _record(manager, directory, status="rejected", reason="native evaluation failed: " + str(error))
        raise
    finally:
        _close_owners((coordinates, custody, source, original_source))


def prepare_runtime_selection(manager, candidate_id, operation, operation_id):
    """Read-only prepare. The main host owns actual snapshot installation."""
    from . import evolution as common
    if operation not in ("promote", "rollback") or type(operation_id) is not str or not operation_id or len(operation_id) > 128:
        raise ValueError("native installation requires its exact main operation identity")
    _directory, record, paths = _load_record(manager, candidate_id)
    if record.get("status") != ("evaluated" if operation == "promote" else "promoted"):
        raise ValueError("native installation requires completed protected evaluation/current promotion")
    evaluation = manager._load_native_evaluation(candidate_id, record)
    before_state = record["parentStateChecksum" if operation == "promote" else "candidateStateChecksum"]
    after_state = record["candidateStateChecksum" if operation == "promote" else "parentStateChecksum"]
    before_parameter = record["parentParameterChecksum" if operation == "promote" else "candidateParameterChecksum"]
    after_parameter = record["candidateParameterChecksum" if operation == "promote" else "parentParameterChecksum"]
    expected_metadata = record["parentMetadataSha256" if operation == "promote" else "promotedMetadataSha256"]
    _file(Path(manager.engine_path) / "brain.json", expected=expected_metadata)
    if manager.brain.parameter_checksum() != before_parameter:
        raise ValueError("native learned state changed after candidate preparation; original state is retained")
    frontier = native_evolution_frontier(manager.brain)
    if frontier["sha256"] != before_state:
        raise ValueError("native context/activity/source changed after candidate preparation; no cursor will be rebound or dropped")
    role, checkpoint_key = ("model", "candidateCheckpoint") if operation == "promote" else ("stable", "parentCheckpoint")
    from .unlearning_fence import require_snapshot_source_fence
    from .persistence import read_json
    source_engine = paths[role] / "engine"
    require_snapshot_source_fence(manager.brain.brain_id, read_json(source_engine / "brain.json"), source_engine)
    source = UltraEvolutionCheckpointSource.open(paths[role] / "engine", "installation:" + candidate_id,
        policy=manager.brain.resource_policy)
    try:
        receipt = source.receipt()
        if receipt != validate_checkpoint_receipt(record[checkpoint_key]):
            raise ValueError("native installation lost its exact immutable selected source")
        if operation == "promote" and ("napTrainingProofSha256" in evaluation
                or any(key in record for key in ("napRequested", "nap", "napTrainingProofSha256"))):
            baseline_path, _anchors_path = manager._baseline_paths(candidate_id)
            baseline = _read_json(manager.brain, baseline_path, record["baselineManifestSha256"])
            if common._json_sha256(common._benchmark_payload(baseline)) != evaluation.get("benchmarkSha256"):
                raise ValueError("native installation lost its independently evaluated baseline")
            if common._nap_candidate(record, baseline):
                manager._load_nap_training(candidate_id, record, baseline,
                    state_checksum=after_state, metadata_sha256=receipt["metadataSha256"], evaluation=evaluation)
        if operation == "promote" and ("practiceTrainingProofSha256" in evaluation
                or any(key in record for key in ("practiceRequested", "practice", "practiceTrainingProofSha256"))):
            baseline_path, _anchors_path = manager._baseline_paths(candidate_id)
            baseline = _read_json(manager.brain, baseline_path, record["baselineManifestSha256"])
            if common._json_sha256(common._benchmark_payload(baseline)) != evaluation.get("benchmarkSha256"):
                raise ValueError("Practice native installation lost its immutable independently evaluated baseline")
            if not common._practice_candidate(record, baseline):
                raise ValueError("Practice native installation cannot drop its protected operation identity")
            manager._verify_native_promotion_evidence(candidate_id, Path(manager.candidates_path) / candidate_id, record, baseline)
            manager._load_practice_training(candidate_id, record, baseline,
                state_checksum=after_state, metadata_sha256=receipt["metadataSha256"], evaluation=evaluation)
        return {"format": "omni-ultra-evolution-runtime-selection", "version": 1,
            "brainId": manager.brain.brain_id, "candidateId": candidate_id, "operation": operation,
            "operationId": operation_id, "expectedCurrentMetadataSha256": expected_metadata,
            "sourceMetadataSha256": receipt["metadataSha256"], "sourceParent": receipt["completeParent"],
            "beforeStateChecksum": before_state, "afterStateChecksum": after_state,
            "beforeParameterChecksum": before_parameter, "afterParameterChecksum": after_parameter,
            "liveFrontierSha256": frontier["sha256"]}
    finally: source.close()


def validate_suspend_boundary(brain, expected, current):
    """Must run on the existing serial dispatcher BEFORE pause/save/close."""
    fields = {"format", "version", "brainId", "candidateId", "operation", "operationId", "beforeStateChecksum",
        "beforeParameterChecksum", "priorMetadataSha256"}
    if (type(expected) is not dict or set(expected) != fields or expected["format"] != "omni-ultra-evolution-suspend-request" or
            type(expected["version"]) is not int or expected["version"] != 1 or brain is None or
            expected["brainId"] != brain.brain_id or actual_native_host(brain) is None):
        raise ValueError("native replacement suspension requires its actual complete live owner")
    if current is not None and current.get("status") == "suspended":
        raise ValueError("native replacement cannot reinterpret an old pending decoder cursor")
    from .connected_execution import connected_execution_status
    if connected_execution_status(brain)["rootMutationHeld"] or brain.__dict__.get("_ultra_pending_execution_publication") is not None:
        raise ValueError("native replacement waits for retained inherited/speech execution without dropping it")
    from .evolution import NeuralEvolutionManager
    selected = prepare_runtime_selection(NeuralEvolutionManager(brain), expected["candidateId"], expected["operation"], expected["operationId"])
    for request_name, selected_name in (("beforeStateChecksum", "beforeStateChecksum"),
            ("beforeParameterChecksum", "beforeParameterChecksum"), ("priorMetadataSha256", "expectedCurrentMetadataSha256")):
        if expected[request_name] != selected[selected_name]: raise ValueError("native source changed before its measured suspension boundary")
    return dict(expected)


def saved_suspend_boundary(brain, expected):
    """Close the actual committed post-pause parent before releasing RAM."""
    from .ultra_complete_state import validate_parent
    path = Path(brain.engine_path) / "brain.json"
    identity, metadata_sha = _file(path)
    with brain.resource_policy.reserve_ram(identity[2] * 40 + 65536, "Ultra actual replacement suspension parent"):
        metadata = read_json(path)
        validate_parent(metadata, brain.brain_id)
        if _file(path, expected=metadata_sha)[0] != identity or brain.parameter_checksum() != expected["beforeParameterChecksum"]:
            raise ValueError("native suspension changed learned authority or its actual saved parent")
        return {"format": "omni-ultra-evolution-suspend-boundary", "version": 1,
            **{key: expected[key] for key in ("brainId", "candidateId", "operation", "operationId",
                "beforeStateChecksum", "beforeParameterChecksum", "priorMetadataSha256")},
            "savedMetadataSha256": metadata_sha, "savedParent": metadata["ultra_state"]}


__all__ = ["propose", "evaluate", "prepare_runtime_selection", "validate_suspend_boundary", "saved_suspend_boundary", "UltraNativeEvolutionIncomplete"]
