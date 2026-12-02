"""Non-Nap Evolution on detached format-9 native owners."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import math
from pathlib import Path
import re
import uuid

import torch

from .mini_connected_learning import _mounted_graph, _text_objective
from .mini_connected_nap_candidate import _wire, stage_mini_connected_explicit_candidate
from .mini_connected_nap_final import (
    _ExistingCodec, _Format9GeometryReadout, _OBJECTIVES, _OwnedPairedScores, _require_positive_geometry,
    _score, MiniConnectedNapEvaluationNotImproved,
)
from .mini_connected_nap_teacher import _OriginalNapBinding, _all_owner_seals
from .mini_connected_factor_candidate import _evaluation_reports, _private_arm

KINDS = ("neural", "data", "substrate", "architecture")


def propose_mini_connected_practice(brain, operation_id, *, learning_rate=None, cancelled, progress):
    """Practice on the unchanged joined policy of a detached format-9 copy."""
    from .acceleration import acceleration_scope
    from .autonomous_practice import prepare_practice, require_practice_geometry_independence, run_practice
    from .evolution import _practice_evaluation_checks, _practice_evaluation_metrics
    from .mini_connected_nap_candidate import _NAMESPACE, _PRACTICE_LEARNER, _directory
    from .mini_connected_nap_evaluation import _open_nap_evidence
    from .mini_connected_practice_credit import connected_mini_practice_scope
    from .mini_connected_practice_proof import MiniConnectedPracticePackedUnchanged, verify_practice_owner_change
    from .mini_connected_links import _BANKS, _require_link_bank_graph
    from .paired_geometry_statistics import paired_improvement_statistics

    if (type(operation_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id)
            or not callable(cancelled) or not callable(progress)
            or learning_rate is not None and (type(learning_rate) not in (int, float)
                or not math.isfinite(learning_rate) or learning_rate <= 0)):
        raise ValueError("Connected Mini practice requires its exact loaded owner and positive learning rate")
    mount, hosts = _mounted_graph(brain)
    worker, payer, root_sha = mount.request.worker, brain.resource_policy, mount.root_sha256
    stopped = lambda: worker._cooperative_cancel.is_set() or cancelled()
    worker._require_connected_mini_nap_quiet(brain.brain_id)
    descriptor = mount.require_checkpoint_authority(worker, brain, operation_id)
    old_sha = brain.parameter_checksum()
    binding = _OriginalNapBinding(root_sha, old_sha, descriptor["sha256"])
    prepared = prepare_practice(brain, cancelled=stopped)
    source_sha = prepared["manifestSha256"]

    def ledgers(candidate):
        seals = _all_owner_seals(candidate.checkpoint, candidate.cortex)
        bank = _BANKS[candidate.checkpoint.links]
        with bank.pager._lock:
            links = _require_link_bank_graph(candidate.checkpoint.links, bank)
        scopes = {"links": links, **{scope: host.owners() for scope, host in
            zip(candidate.cortex.region_ids, candidate.cortex._hosts, strict=True)}}
        return {scope: {owner._name: [seals[owner].revision, list(seals[owner].digests)] for owner in owners}
            for scope, owners in scopes.items()}

    artifact = None
    with _open_nap_evidence(mount.request.storage, brain.brain_id, payer, expected_root_sha256=root_sha,
            cancelled=stopped, brain=brain) as evidence:
        if evidence is None:
            raise ValueError("Connected Mini practice requires the original registered retention evaluation")
        geometry = evidence.geometry
        require_practice_geometry_independence(prepared, geometry, payer, cancelled=stopped)
        benchmark, development = geometry["benchmarkSha256"], evidence.development["developmentSha256"]
        scores = _OwnedPairedScores(brain.engine_path, payer)
        left, right = scores.root / "original.jsonl", scores.root / "teacher.jsonl"
        codec = _ExistingCodec(brain.brain_id, stopped)
        try:
            with _private_arm(brain, mount, hosts, operation_id, binding, stopped, "evolution-candidate") as candidate:
                checkpoint, cortex = candidate.checkpoint, candidate.cortex
                if cortex.learned_checksum() != old_sha:
                    raise RuntimeError("Connected Mini practice borrowed another policy source")
                region = max(range(len(cortex._hosts)), key=lambda index: len(checkpoint.decoder.regions[index].decoder.blocks))
                native_before = ledgers(candidate)
                engine = mount.request.storage / "engine"
                bucket = engine / _NAMESPACE
                payer.require_disk(0, "Connected Mini private practice outcomes")
                bucket.mkdir(mode=0o700, exist_ok=True)
                device = engine.lstat().st_dev
                _directory(bucket, device)
                folder = bucket / uuid.uuid4().hex
                folder.mkdir(mode=0o700)
                _directory(folder, device)
                arm = _Format9GeometryReadout(brain, checkpoint.decoder, cortex, candidate.training_window, stopped, codec)
                before = _score(arm, original=brain, manifest=geometry, excluded=frozenset(), stopped=stopped,
                    path=left, writer=scores.create)
                with acceleration_scope(False), connected_mini_practice_scope(candidate, region, can_learn=True) as readout:
                    original = _practice_evaluation_metrics(readout, folder, prepared, cancel_check=stopped)
                    training = run_practice(readout, folder, prepared, learning_rate=learning_rate, progress=progress, cancelled=stopped)
                new_sha = cortex.learned_checksum()
                if training["promoted"] is True:
                    try:
                        change = verify_practice_owner_change(region, native_before, ledgers(candidate))
                    except MiniConnectedPracticePackedUnchanged:
                        # An FP32-only QAT update is not a usable packed-policy
                        # improvement. No saved Root was touched.
                        change = None
                else:
                    change = None
                with acceleration_scope(False), connected_mini_practice_scope(candidate, region) as readout:
                    evaluated = _practice_evaluation_metrics(readout, folder, prepared, cancel_check=stopped)
                after = _score(arm, original=brain, manifest=geometry, excluded=frozenset(), stopped=stopped,
                    path=right, writer=scores.create)
                receipts = before.pop("pairedScores"), after.pop("pairedScores")
                _evaluation_reports(before, after, geometry)
                with payer.reserve_ram(4 * 1024 * 1024, "Connected Mini practice protected paired statistics"):
                    statistics = paired_improvement_statistics(left, right, *receipts, objectives=_OBJECTIVES)
                if cortex.learned_checksum() != new_sha:
                    raise RuntimeError("Connected Mini practice evaluation changed the candidate's learned bytes")
                evaluation = {"root_sha256": root_sha, "architecture_sha256": descriptor["sha256"], "benchmark_sha256": benchmark,
                    "development_sha256": development, "original_parameter_sha256": old_sha, "teacher_parameter_sha256": new_sha,
                    "capture_sha256": source_sha, "original": before, "teacher": after, "statistics": statistics,
                    "original_paired_score_sha256": receipts[0]["sha256"], "teacher_paired_score_sha256": receipts[1]["sha256"],
                    "practiceOriginal": original, "practiceCandidate": evaluated, "promotion_authorized": False}
                evaluation_sha = sha256(_wire(evaluation)).hexdigest()
                if change is not None and all(_practice_evaluation_checks(prepared, original, evaluated).values()):
                    try:
                        _require_positive_geometry(before, after, statistics)
                    except MiniConnectedNapEvaluationNotImproved:
                        pass
                    else:
                        learner = {"format": _PRACTICE_LEARNER, "version": 1, "prepared": prepared,
                            "training": training, "ownerChange": change}
                        artifact = stage_mini_connected_explicit_candidate(candidate, evaluation, learner,
                            private_practice_folder=folder)
        finally:
            scores.close()
    mount.require_checkpoint_authority(worker, brain, operation_id)
    if mount.root_sha256 != root_sha or brain.parameter_checksum() != old_sha:
        raise RuntimeError("Connected Mini practice changed its live Root or parameters")
    return {"format": "omni-mini-connected-evolution", "version": 1, "brainId": brain.brain_id, "operationId": operation_id,
        "candidateKind": "neural", "originalRootSha256": root_sha, "architectureSha256": descriptor["sha256"],
        "originalParameterSha256": old_sha, "candidateParameterSha256": new_sha, "promotionAuthorized": False,
        "source": {"mode": "whole-task-practice", "sha256": source_sha, "examples": len(prepared["trainingTasks"]),
                   "epochs": 1, "optimizerSteps": training["steps"]},
        "status": "candidate-staged" if artifact else "holdouts-rejected",
        "evaluation": {"sha256": evaluation_sha, "benchmarkSha256": benchmark, "passed": artifact is not None},
        "candidate": None if artifact is None else {"candidateId": artifact.candidate_id,
            "manifestSha256": artifact.candidate_manifest_sha256, "prospectiveRootSha256": artifact.prospective_root_sha256}}


def explicit_evolution_source_sha256(kind, epochs, hashes, retained=(), depth_layers=None, expert_count=None, router_neurons=None):
    proofs = tuple(value for source in retained for value in (source["id"], source["contentSha256"], source["textSha256"]))
    return sha256("\0".join(("omni-mini-connected-evolution-text-v1", kind, str(epochs), *hashes,
        *(("retained-sources", *proofs) if proofs else ()),
        *(("grow-depth", str(depth_layers)) if depth_layers is not None else ()),
        *(("grow-experts", str(expert_count)) if expert_count is not None else ()),
        *(("grow-router", str(router_neurons)) if router_neurons is not None else ()))).encode("ascii")).hexdigest()


def checked_retained_evolution_sources(value, text_hashes):
    from .mini_connected_layout import is_mini_connected_digest

    if type(value) is not list or not value:
        raise ValueError("Connected Mini Evolution requires its exact retained source evidence")
    ids, hashes = set(), set(text_hashes)
    for item in value:
        if (type(item) is not dict or item.keys() != {"id", "contentSha256", "textSha256"}
                or type(item["id"]) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", item["id"])
                or item["id"] in ids or not is_mini_connected_digest(item["contentSha256"])
                or not is_mini_connected_digest(item["textSha256"]) or item["textSha256"] not in hashes):
            raise ValueError("Connected Mini Evolution retained source evidence differs from its exact reviewed text")
        ids.add(item["id"])
    return [dict(item) for item in value]


def latent_evolution_source_sha256(kind, steps, snapshot, floor, records, depth_layers=None, expert_count=None, router_neurons=None):
    return sha256("\0".join(("omni-mini-connected-evolution-latent-v1", kind, str(steps), snapshot,
        str(floor), str(records), *(("grow-depth", str(depth_layers)) if depth_layers is not None else ()),
        *(("grow-experts", str(expert_count)) if expert_count is not None else ()),
        *(("grow-router", str(router_neurons)) if router_neurons is not None else ()))).encode("ascii")).hexdigest()


def _grow_private_evolution_router(candidate, descriptor, neurons, stopped):
    from .mini_connected_decoder import require_mini_connected_selected_router_growth
    from .mini_native_router import _binding, append_mini_router_population, mini_router_populations
    from .mini_router_growth import FIELD, advance_mini_connected_router_growth

    checkpoint, cortex = candidate.checkpoint, candidate.cortex
    before = _all_owner_seals(checkpoint, cortex)
    routers = tuple(host.forest.router for host in cortex._hosts)
    parents = tuple(row["rootSha256"] for row in descriptor["regions"])
    original = candidate.mount.checkpoint.selected_root.get(FIELD)
    require_mini_connected_selected_router_growth(checkpoint.decoder, checkpoint.links, descriptor, original)
    selected, index = advance_mini_connected_router_growth(original, parents, tuple(_binding(router).plan for router in routers), neurons)
    if stopped():
        raise InterruptedError("Connected Mini Evolution router append stopped before staging")
    candidate.require_parent(verify_parameters=True)
    receipt = append_mini_router_population(routers[index], neurons)
    if receipt != selected["regions"][index]["populations"][-1]:
        raise ValueError("Connected Mini Evolution appended another issued router population")
    after = _all_owner_seals(checkpoint, cortex)
    if len(after.keys() - before.keys()) != 2 or any(after.get(identity) != seal for identity, seal in before.items()):
        raise ValueError("Connected Mini Evolution router birth changed an original native owner")
    require_mini_connected_selected_router_growth(checkpoint.decoder, checkpoint.links, descriptor, selected)
    candidate.require_parent(verify_parameters=True)
    tail = mini_router_populations(routers[index])[-1]
    return selected, (index, tail)


def _grow_private_evolution_depth(candidate, brain, descriptor, add_layers, stopped):
    from .mini_connected_decoder import retained_mini_connected_depths
    from .mini_connected_depth_growth_state import FIELD, advance_mini_connected_depth_growth, mini_connected_depth_frontier
    from .mini_decoder_growth import _grow_mini_host_depth

    checkpoint, cortex = candidate.checkpoint, candidate.cortex
    decoder, links = checkpoint.decoder, checkpoint.links
    parents = tuple(item["rootSha256"] for item in descriptor["regions"])
    retained = retained_mini_connected_depths(decoder, links, descriptor)
    grouped = bool(descriptor.get("inheritedModalitySelectors"))
    previous = candidate.mount.checkpoint.selected_root.get(FIELD)
    old_depth = mini_connected_depth_frontier(previous, parents, retained, grouped=grouped)
    next_selection = advance_mini_connected_depth_growth(previous, parents, retained, add_layers, grouped=grouped)
    new_depth = mini_connected_depth_frontier(next_selection, parents, retained, grouped=grouped)
    index, = (ordinal for ordinal, (old, new) in enumerate(zip(old_depth, new_depth, strict=True)) if old != new)
    if old_depth != tuple(len(region.decoder.blocks) for region in decoder.regions):
        raise ValueError("Connected Mini Evolution depth append needs its exact selected private regional frontier")
    old_seals = _all_owner_seals(checkpoint, cortex)
    def boundary(_label):
        if stopped():
            raise InterruptedError("Connected Mini Evolution depth append stopped before staging")
        candidate.require_parent()
    fields = ("growth_pause", "resource_pause", "_developmental_allocation_lock")
    previous_pressure = {field: brain.__dict__[field] for field in fields if field in brain.__dict__}
    try:
        added = _grow_mini_host_depth(brain, cortex._hosts[index], add_layers, boundary=boundary)
    finally:
        for field in fields:
            if field in previous_pressure:
                brain.__dict__[field] = previous_pressure[field]
            else:
                brain.__dict__.pop(field, None)
    decoder._refresh_views()
    new_seals = _all_owner_seals(checkpoint, cortex)
    if (added != list(range(old_depth[index], new_depth[index]))
            or new_depth != tuple(len(region.decoder.blocks) for region in decoder.regions)
            or len(new_seals.keys() - old_seals.keys()) != 6 * add_layers
            or any(new_seals.get(owner) != seal for owner, seal in old_seals.items())):
        raise ValueError("Connected Mini Evolution depth append did not preserve every original native owner before training")
    candidate.require_parent(verify_parameters=True)
    return next_selection


def planned_evolution_expert_growth(old, operation_id, original_sha, source_sha, additions):
    from .mini_connected_expert_growth_state import MiniConnectedExpertGrowth, checked_mini_connected_expert_growth
    from .mini_connected_layout import is_mini_connected_digest

    if (type(old) is not MiniConnectedExpertGrowth or type(operation_id) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id)
            or not is_mini_connected_digest(original_sha) or not is_mini_connected_digest(source_sha)
            or type(additions) is not int or not 0 < additions < (1 << 53)):
        raise ValueError("Connected Mini Evolution expert append needs its exact prior regional frontier")
    value = old.to_wire()
    counts = list(old.current_counts)
    for number in range(additions):
        # ConnectedOmniDecoder.grow_expert with no user prototype balances
        # existing regions, preserving the first ordinal for equal counts.
        index = min(range(len(counts)), key=counts.__getitem__)
        ordinal = counts[index]
        evidence = sha256("\0".join(("omni-mini-connected-evolution-expert-v1", operation_id, original_sha,
            source_sha, str(number), str(index), str(ordinal))).encode("ascii")).hexdigest()
        value["births"].append({"regionIndex": index, "expertIndex": ordinal, "evidenceSha256": evidence})
        counts[index] += 1
    # An explicit approved layout change isn't a consumed replay job.
    return checked_mini_connected_expert_growth(value, parent_roots=old.parent_roots, retained_counts=old.retained_counts)


def _grow_private_evolution_experts(candidate, brain, descriptor, expert_count, source_sha, stopped):
    from .mini_connected_expert_growth_state import FIELD
    from .mini_connected_growth import _current_growth
    from .mini_decoder_growth import _grow_mini_host_expert

    checkpoint, cortex = candidate.checkpoint, candidate.cortex
    decoder, links = checkpoint.decoder, checkpoint.links
    previous_root = candidate.mount.checkpoint.selected_root
    with brain.resource_policy.reserve_ram(65536 + 4096 * (expert_count + len(previous_root.get(FIELD, {}).get("births", ()))),
                                          "Connected Mini Evolution expert frontier"):
        prior = _current_growth(decoder, links, descriptor, previous_root)
        expected = planned_evolution_expert_growth(prior, candidate.operation_id, candidate.root_sha256, source_sha, expert_count)
        if prior.current_counts != tuple(region.decoder.expert_count for region in decoder.regions):
            raise ValueError("Connected Mini Evolution expert append needs its exact detached selected topology")
        original_seals = _all_owner_seals(checkpoint, cortex)
        def boundary(_label):
            if stopped():
                raise InterruptedError("Connected Mini Evolution expert append stopped before staging")
            candidate.require_parent()
        pressure = ("growth_pause", "resource_pause", "_developmental_allocation_lock")
        old_pressure = {field: brain.__dict__[field] for field in pressure if field in brain.__dict__}
        try:
            for index, ordinal, evidence in expected.births[len(prior.births):]:
                boundary("expert birth")
                region, host = decoder.regions[index], cortex._hosts[index]
                source = region.config.native_architecture
                if (type(source) is not dict or source.get("sha256") != descriptor["regions"][index]["nativeArchitectureSha256"]
                        or region.decoder.expert_count != ordinal):
                    raise ValueError("Connected Mini Evolution expert append changed its original region owner")
                # The stock expert birth has a zero outward residual and a
                # trainable prototype; keep randomness private to this birth.
                rng = torch.Generator(device="cpu").manual_seed(int(evidence[:16], 16))
                prototype = torch.randn(region.config.d_model, generator=rng, dtype=torch.float32, device="cpu")
                if not _grow_mini_host_expert(brain, host, source, prototype, boundary=boundary):
                    raise ValueError("Connected Mini private expert growth paused at the original allocation")
        finally:
            for field in pressure:
                if field in old_pressure:
                    brain.__dict__[field] = old_pressure[field]
                else:
                    brain.__dict__.pop(field, None)
        decoder._refresh_views()
        after = _all_owner_seals(checkpoint, cortex)
        if (expected.current_counts != tuple(region.decoder.expert_count for region in decoder.regions)
                or len(after.keys() - original_seals.keys()) != 4 * expert_count
                or any(after.get(owner) != seal for owner, seal in original_seals.items())):
            raise ValueError("Connected Mini Evolution expert layout did not preserve every original owner before training")
        candidate.require_parent(verify_parameters=True)
        return expected.to_wire()


@contextmanager
def _selected_latent_replay(brain, mount, payer, stopped):
    from .mini_connected_application_state import _process_image, validate_application_state
    from .mini_creation_origin import _owned_file
    from .offload import DurableReplayBuffer
    from .ultra_whole_brain_catalog import _owned_fd
    from .unlearning_fence import require_brain_source_fence
    from .unlearning_replay import ReplayLearningView, validate_replay_cutoff

    if not brain.config.consolidation_enabled:
        raise ValueError("Connected Mini latent Evolution is disabled by its original consolidation setting")
    engine = mount.request.storage / "engine"
    record = validate_application_state(mount.checkpoint.selected_root.get("applicationState"))["replay"]
    path = _owned_file(engine, record["path"])
    fence = require_brain_source_fence(brain)
    def require_current():
        if stopped():
            raise InterruptedError("Connected Mini latent Evolution stopped before its source was retired")
        if require_brain_source_fence(brain) != fence:
            raise PermissionError("Connected Mini latent Evolution source policy changed")
    with _owned_fd(engine, record["path"], record["bytes"]):
        _process_image(engine, "replay", record, payer, stopped)
        replay = DurableReplayBuffer(path, payer, read_only=True)
        floor = 0
        if fence is not None:
            cutoff = fence["cutoffs"].get("nativeReplay")
            if cutoff is None and len(replay):
                raise PermissionError("Connected Mini latent Evolution cannot train an unattributed replay prefix")
            if cutoff is not None:
                validate_replay_cutoff(replay, cutoff)
                floor = cutoff["maxSequence"]
        selected = ReplayLearningView(replay, floor, validate=require_current)
        records = len(selected)
        if not 0 < records < (1 << 53):
            raise ValueError("Connected Mini latent Evolution needs eligible Root-selected retained vectors, not chat replay text")
        yield selected, {"replay_state_sha256": record["sha256"], "replay_floor": floor, "replay_records": records}
        require_current()
        _process_image(engine, "replay", record, payer, stopped)


def _latent_row(replay, index, widths):
    value = replay[index]
    if (type(value) is not torch.Tensor or value.device.type != "cpu" or value.dtype != torch.float32 or
            value.shape != (sum(widths),) or not bool(torch.isfinite(value).all())):
        raise ValueError("Connected Mini latent Evolution cannot substitute another original idea geometry")
    return value.reshape(1, -1)


def _latent_loss(cortex, replay, records, payer, *, router=False):
    from torch.nn.functional import mse_loss
    from .mini_connected_cortex import _route_private

    count = min(32, records)  # The stock reconstruction validation census.
    loss = 0.
    with torch.no_grad(), payer.reserve_ram(65536 + 96 * sum(cortex.widths), "Connected Mini retained idea validation"):
        for index in range(count):
            target = _latent_row(replay, index, cortex.widths)
            prediction = cortex.idea_adapter(target)
            if router:
                prediction = torch.cat([_route_private(host.forest.router, adapted, 4, 0., host.memory.pager)[0]
                    for host, adapted in zip(cortex._hosts, prediction.split(cortex.widths, -1), strict=True)], -1)
            loss += float(mse_loss(prediction, target).item())
    result = loss / count
    if not math.isfinite(result):
        raise ValueError("Connected Mini retained idea validation was non-finite")
    return result


def _train_latent_reconstruction(candidate, replay, records, steps, rate, noise, seed_sha, payer, stopped, progress, *, router_target=None):
    from torch.nn.functional import mse_loss
    from .mini_connected_cortex import _route_private
    from .mini_native_linear import mini_owner_learning
    from .mini_native_router import train_mini_router_population_residual

    cortex = candidate.cortex
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(noise) or not .01 <= noise <= .12:
        raise ValueError("Connected Mini latent Evolution lost its original rehearsal controls")
    with payer.reserve_ram(65536 + 128 * sum(cortex.widths), "Connected Mini retained latent reconstruction"):
        for index in range(steps):
            if stopped():
                raise InterruptedError("Connected Mini latent Evolution stopped before staging")
            payer.require_disk(0, "Connected Mini private latent Evolution")
            target = _latent_row(replay, index % records, cortex.widths)
            for ordinal, (host, original) in enumerate(zip(cortex._hosts, target.split(cortex.widths, -1), strict=True)):
                if router_target is not None and ordinal != router_target[0]:
                    continue
                forest = host.forest
                tail = None if router_target is None else router_target[1]
                adapters = (tuple(owner for owner in host.owners() if owner._name in ("idea_adapter.0", "idea_adapter.2")) if tail is None
                            else (tail.input_projection.owner, tail.output_projection.owner))
                if len(adapters) != 2:
                    raise ValueError("Connected Mini latent Evolution needs both original regional adapter owners")
                seed = int.from_bytes(sha256(f"{seed_sha}:{index}:{ordinal}".encode("ascii")).digest()[:8], "little")
                generator = torch.Generator(device="cpu").manual_seed(seed)
                source = original + noise * torch.randn(original.shape, generator=generator, dtype=torch.float32)
                if tail is not None:
                    with torch.no_grad(), payer.reserve_ram(65536 + 128 * forest.router.total_neurons, "Connected Mini frozen router replay"):
                        adapted = forest.idea_adapter(source)
                        frozen, _ = _route_private(forest.router, adapted, 4, 0., host.memory.pager, exclude=tail)
                with mini_owner_learning(forest.decoder.native_core_pager, tuple((owner, owner.revision) for owner in adapters)) as updates:
                    prediction = (forest.idea_adapter(source) if tail is None else
                                  frozen + train_mini_router_population_residual(forest.router, tail, adapted))
                    loss = mse_loss(prediction, original)
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Connected Mini latent Evolution reconstruction was non-finite")
                    loss.backward()
                    gradients = [(update, tuple(parameter for parameter in update.training_state.parameters() if parameter.grad is not None))
                                 for update in updates]
                    torch.nn.utils.clip_grad_norm_((parameter for _, parameters in gradients for parameter in parameters),
                        float(forest.decoder.config.grad_clip), error_if_nonfinite=True)
                    if stopped():
                        raise InterruptedError("Connected Mini latent Evolution stopped before publishing detached adapter factors")
                    with torch.no_grad():
                        for update, parameters in gradients:
                            if any(torch.count_nonzero(parameter.grad) for parameter in parameters):
                                for parameter in parameters:
                                    parameter.add_(parameter.grad, alpha=-rate)
                                update.publish()
            progress(.20 + .55 * (index + 1) / steps, f"Finished isolated latent reconstruction {index + 1}/{steps}")
    return steps


def _train_explicit_texts(arm, payer, texts, hashes, epochs, rate, stopped, progress, *, router_target=None):
    readout, cortex = arm.readout, arm.cortex
    readout._mini_connected_cortex = cortex
    if not hasattr(readout, "memory"):
        readout.memory = readout.decoder.mini_memory
    limit = min(arm.training_window, readout.config.max_seq_len,
                *(region.decoder.maximum_forward_tokens(1) for region in readout.decoder.regions))
    if limit < 2:
        raise ValueError("Connected Mini Evolution has no admitted private training token window")

    def boundary(_label):
        if stopped():
            raise InterruptedError("Connected Mini explicit Evolution stopped before candidate staging")

    total = 0
    for epoch in range(epochs):
        for text, fingerprint in zip(texts, hashes, strict=True):
            boundary("source")
            text_bytes = len(text.encode("utf-8"))
            with payer.reserve_ram(65536 + 16 * text_bytes + 256 * limit, "Connected Mini explicit Evolution source window"):
                cue = readout.memory.vector_for_text(text)
                if not bool(torch.isfinite(cue).all()):
                    raise ValueError("Connected Mini Evolution requires a finite native text cue")
                if router_target is None:
                    measured, count = _text_objective(readout, cortex._hosts, text, cue, limit, 1, stopped, boundary,
                                                       bytes.fromhex(fingerprint), learning_rate=rate)
                else:
                    from .mini_experience_learning import train_mini_text_window

                    index, tail = router_target
                    host, region = cortex._hosts[index], readout.decoder.regions[index]
                    vector = cue.split(cortex.vsa_widths)[index]
                    count, measured = 0, {"loss": 0.}
                    for ids in readout.tokenizer.window_tensors(text, readout.device, max_length=limit, add_bos=True, add_eos=True):
                        if ids.shape[1] < 2:
                            continue
                        boundary("router text")
                        seed = int.from_bytes(sha256(f"{fingerprint}:{region.config.seed}:{index}:{epoch}:{count}".encode("ascii")).digest()[:8], "little")
                        value = train_mini_text_window(host, ids, vector, seed=seed, learning_rate=rate,
                            liquid_state=region.liquid_state, cancelled=stopped, _router_population=tail)
                        measured["loss"] += value["loss"]
                        count += 1
                if count != 1 + text_bytes // (limit - 1) or not math.isfinite(measured["loss"]):
                    raise ValueError("Connected Mini Evolution lost an original literal optimizer window")
                total += count
                if total >= (1 << 53):
                    raise ValueError("Connected Mini Evolution exceeds its durable text window counter")
        progress(.20 + .55 * (epoch + 1) / epochs, f"Finished isolated text pass {epoch + 1}/{epochs}")
    arm.require_parent(verify_parameters=True)
    return total


def propose_mini_connected_explicit_evolution(brain, operation_id, kind, texts, epochs, *, learning_rate=None,
                                              latent_replay=False, retained_sources=None, depth_layers=None, expert_count=None, router_neurons=None,
                                              cancelled=None, progress=None):
    """Train explicit text or retained latent reconstruction on privately owned factors."""
    from .acceleration import acceleration_scope
    from .mini_connected_file_media import _file_media_saved_activations
    from .mini_connected_nap_evaluation import _open_nap_evidence
    from .nap_development import _protected
    from .paired_geometry_statistics import paired_improvement_statistics
    from .unlearning_fence import reject_source
    from .unlearning_replay import require_eligible_evolution_texts
    from .working_attention_paging import _scoped_resident_saved_activation_hooks

    if (type(operation_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", operation_id)
            or kind not in KINDS or type(texts) is not list or type(latent_replay) is not bool or bool(texts) == latent_replay
            or latent_replay and (learning_rate is not None or retained_sources is not None)
            or sum(value is not None for value in (depth_layers, expert_count, router_neurons)) != int(kind == "architecture")
            or any(type(value) is not int or not 0 < value < (1 << 53) for value in (depth_layers, expert_count, router_neurons) if value is not None)
            or any(type(text) is not str or not text.strip() or "\0" in text for text in texts)
            or len(set(texts)) != len(texts) or type(epochs) is not int or not 0 < epochs < (1 << 53)
            or learning_rate is not None and (type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0)
            or not callable(cancelled) or not callable(progress)):
        raise ValueError("Connected Mini Evolution requires its exact explicit text source and positive training request")
    mount, hosts = _mounted_graph(brain)
    worker, payer, root_sha = mount.request.worker, brain.resource_policy, mount.root_sha256
    stopped = lambda: worker._cooperative_cancel.is_set() or cancelled()
    worker._require_connected_mini_nap_quiet(brain.brain_id)
    descriptor = mount.require_checkpoint_authority(worker, brain, operation_id)
    old_sha = brain.parameter_checksum()
    original = _OriginalNapBinding(root_sha, old_sha, descriptor["sha256"])
    rate = float(brain.config.learning_rate if learning_rate is None else learning_rate)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Connected Mini Evolution lost its native learning-rate authority")
    # Hold the literal training input, never place it into an application or
    # candidate checkpoint. The artifact only needs its exact hash census.
    selection = _selected_latent_replay(brain, mount, payer, stopped) if latent_replay else nullcontext((None, None))
    with payer.reserve_ram(65536 + 24 * sum(map(len, texts)), "Connected Mini exact Evolution source"), selection as (replay, replay_receipt):
        texts = tuple(texts)
        require_eligible_evolution_texts(brain, texts, cancelled=stopped)
        hashes = tuple(sha256(text.encode("utf-8")).hexdigest() for text in texts)
        retained = checked_retained_evolution_sources(retained_sources, hashes) if retained_sources is not None else []
        for item in retained:
            reject_source(brain, logical_ids=(item["id"], "training-source:" + item["id"]),
                          hashes=(item["contentSha256"], item["textSha256"]))
        examples = replay_receipt["replay_records"] if latent_replay else len(hashes)
        source_sha = (latent_evolution_source_sha256(kind, epochs, replay_receipt["replay_state_sha256"], replay_receipt["replay_floor"],
                       examples, depth_layers, expert_count, router_neurons)
                      if latent_replay else explicit_evolution_source_sha256(kind, epochs, hashes, retained, depth_layers, expert_count, router_neurons))
        excluded = frozenset(hashes)
        with _open_nap_evidence(mount.request.storage, brain.brain_id, payer, expected_root_sha256=root_sha,
                cancelled=stopped, brain=brain, excluded_text_sha256=excluded) as evidence:
            if evidence is None:
                raise ValueError("Connected Mini Evolution requires the original registered protected evaluation")
            geometry = evidence.geometry
            benchmark, development = geometry["benchmarkSha256"], evidence.development["developmentSha256"]
            with _protected(Path(geometry["root"]), payer, stopped, registered_geometry=geometry) as (held, protected):
                if held != benchmark or excluded.intersection(protected):
                    raise ValueError("Connected Mini Evolution training source overlaps protected holdouts")
            scores = _OwnedPairedScores(brain.engine_path, payer)
            left, right = scores.root / "original.jsonl", scores.root / "teacher.jsonl"
            codec = _ExistingCodec(brain.brain_id, stopped)
            try:
                if latent_replay:
                    rate *= max(.05, float(brain.config.consolidation_rate) / .06)
                    organic = brain._organic_state(cancel_check=stopped)
                    noise = max(.01, min(.12, .015 + .045 * float(organic["predictionError"]) + .030 * float(organic["uncertainty"])
                                          + .020 * float(organic["novelty"]) + .010 * float(organic["tension"])))
                else:
                    noise = None
                with _private_arm(brain, mount, hosts, operation_id, original, stopped, "evolution-baseline") as baseline:
                    arm = _Format9GeometryReadout(brain, baseline.checkpoint.decoder, baseline.cortex, baseline.training_window, stopped, codec)
                    before = _score(arm, original=brain, manifest=geometry, excluded=excluded, stopped=stopped, path=left, writer=scores.create)
                    if arm.parameter_checksum() != old_sha:
                        raise RuntimeError("Connected Mini explicit baseline changed its original factors")
                    retention_before = _latent_loss(baseline.cortex, replay, examples, payer, router=router_neurons is not None) if latent_replay else None
                    del arm
                with _private_arm(brain, mount, hosts, operation_id, original, stopped, "evolution-candidate") as candidate:
                    graph, checkpoint = candidate.cortex, candidate.checkpoint
                    if graph.learned_checksum() != old_sha or any(private is original_host
                            for private, original_host in zip(graph._hosts, hosts, strict=True)):
                        raise RuntimeError("Connected Mini Evolution borrowed its live owner")
                    depth_growth = _grow_private_evolution_depth(candidate, brain, descriptor, depth_layers, stopped) if depth_layers is not None else None
                    expert_growth = (_grow_private_evolution_experts(candidate, brain, descriptor, expert_count, source_sha, stopped)
                                     if expert_count is not None else None)
                    router_growth, router_target = (_grow_private_evolution_router(candidate, descriptor, router_neurons, stopped)
                                                    if router_neurons is not None else (None, None))
                    owners_before = _all_owner_seals(checkpoint, graph)
                    regional = tuple(region.decoder.working_attention_pager for region in checkpoint.decoder.regions)
                    saved_activation = nullcontext() if latent_replay else _scoped_resident_saved_activation_hooks(
                        regional, payer, lambda pager: _file_media_saved_activations(pager, "text", _relay_nested=True))
                    with acceleration_scope(False), torch.inference_mode(False), torch.enable_grad(), saved_activation:
                        steps = (_train_latent_reconstruction(candidate, replay, examples, epochs, rate, noise, source_sha, payer, stopped, progress,
                                                              router_target=router_target)
                                 if latent_replay else _train_explicit_texts(candidate, payer, texts, hashes, epochs, rate, stopped, progress,
                                                                             router_target=router_target))
                    retention_after = _latent_loss(graph, replay, examples, payer, router=router_neurons is not None) if latent_replay else None
                    new_sha = graph.learned_checksum()
                    owners_after = _all_owner_seals(checkpoint, graph)
                    if owners_after.keys() != owners_before.keys():
                        raise RuntimeError("Connected Mini Evolution changed the original native owner inventory")
                    router_learned = True
                    if router_target is not None:
                        from .mini_native_router import mini_router_population_outward_effect

                        index, tail = router_target
                        selected_owners = (tail.input_projection.owner, tail.output_projection.owner)
                        if any(seal != owners_before[owner] for owner, seal in owners_after.items() if owner not in selected_owners):
                            raise RuntimeError("Connected Mini Evolution router append changed an original learned owner")
                        router_learned = (owners_after[selected_owners[1]].revision > 0
                            and mini_router_population_outward_effect(graph._hosts[index].forest.router, tail))
                    arm = _Format9GeometryReadout(brain, checkpoint.decoder, graph, candidate.training_window, stopped, codec)
                    after = _score(arm, original=brain, manifest=geometry, excluded=excluded, stopped=stopped, path=right, writer=scores.create)
                    receipts = before.pop("pairedScores"), after.pop("pairedScores")
                    _evaluation_reports(before, after, geometry)
                    with payer.reserve_ram(4 * 1024 * 1024, "Connected Mini exact explicit Evolution paired statistics"):
                        statistics = paired_improvement_statistics(left, right, *receipts, objectives=_OBJECTIVES)
                    if graph.learned_checksum() != new_sha or _all_owner_seals(checkpoint, graph) != owners_after:
                        raise RuntimeError("Connected Mini Evolution evaluation changed the detached learned banks")
                    evaluation = {"root_sha256": root_sha, "architecture_sha256": descriptor["sha256"], "benchmark_sha256": benchmark,
                        "development_sha256": development, "original_parameter_sha256": old_sha, "teacher_parameter_sha256": new_sha,
                        "capture_sha256": source_sha, "original": before, "teacher": after, "statistics": statistics,
                        "original_paired_score_sha256": receipts[0]["sha256"], "teacher_paired_score_sha256": receipts[1]["sha256"],
                        "promotion_authorized": False}
                    evaluation_sha = sha256(_wire(evaluation)).hexdigest()
                    artifact = None
                    try:
                        _require_positive_geometry(before, after, statistics)
                    except MiniConnectedNapEvaluationNotImproved:
                        pass
                    else:
                        retained = not latent_replay or retention_after <= retention_before * 1.05 + 1e-6
                        if new_sha != old_sha and retained and router_learned:
                            learner = {"format": "omni-mini-connected-latent-learner" if latent_replay else "omni-mini-connected-explicit-learner",
                                "version": 1, "brain_id": brain.brain_id,
                                "operation_id": operation_id, "candidate_kind": kind, "root_sha256": root_sha,
                                "architecture_sha256": descriptor["sha256"], "original_parameter_sha256": old_sha,
                                "candidate_parameter_sha256": new_sha, "benchmark_sha256": benchmark, "development_sha256": development,
                                "source_sha256": source_sha, "epochs": epochs, "optimizer_steps": steps,
                                **({**replay_receipt, "retention_before": retention_before, "retention_after": retention_after}
                                   if latent_replay else {"text_sha256": list(hashes), **({"retained_sources": retained} if retained else {})}),
                                **({"depth_additions": depth_layers} if depth_layers is not None else {}),
                                **({"expert_additions": expert_count} if expert_count is not None else {}),
                                **({"router_additions": router_neurons} if router_neurons is not None else {}),
                                "promotion_authorized": False}
                            artifact = stage_mini_connected_explicit_candidate(candidate, evaluation, learner,
                                depth_growth=depth_growth, expert_growth=expert_growth, router_growth=router_growth)
                    del arm
            finally:
                scores.close()
        mount.require_checkpoint_authority(worker, brain, operation_id)
        if mount.root_sha256 != root_sha or brain.parameter_checksum() != old_sha:
            raise RuntimeError("Connected Mini explicit Evolution changed the live Root or factors")
        return {"format": "omni-mini-connected-evolution", "version": 1, "brainId": brain.brain_id, "operationId": operation_id,
            "candidateKind": kind, "originalRootSha256": root_sha, "architectureSha256": descriptor["sha256"],
            "originalParameterSha256": old_sha, "candidateParameterSha256": new_sha, "promotionAuthorized": False,
            "source": {"sha256": source_sha, "examples": examples, "epochs": epochs, "optimizerSteps": steps,
                       **({"mode": "retained-latent-replay"} if latent_replay else {}),
                       **({"depthLayers": depth_layers} if depth_layers is not None else {}),
                       **({"expertCount": expert_count} if expert_count is not None else {}),
                       **({"routerNeurons": router_neurons} if router_neurons is not None else {})},
            "status": "candidate-staged" if artifact else "holdouts-rejected",
            "evaluation": {"sha256": evaluation_sha, "benchmarkSha256": benchmark, "passed": artifact is not None},
            "candidate": None if artifact is None else {"candidateId": artifact.candidate_id,
                "manifestSha256": artifact.candidate_manifest_sha256, "prospectiveRootSha256": artifact.prospective_root_sha256}}
