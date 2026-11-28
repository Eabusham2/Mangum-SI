"""One native prompt-free Connected Mini rehearsal of a retained eligible cue."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import math

import torch
from torch.nn import functional as F

from .mini_connected_application_state import (_open_completed_turn_image, _open_selected_completed_turn_ledger,
    _selected_turn_payload)
from .mini_connected_learning import _mounted_graph
from .mini_connected_sources import _record
from .mini_dialogue_learning import _stage_gradients
from .mini_native_linear import mini_owner_learning
from .nap import _nap_attention_rows, _sha
from .unlearning_fence import source_blocked


def _latent_cue_sha256(cue):
    if (type(cue) is not torch.Tensor or cue.dtype != torch.float32 or cue.device.type != "cpu"
            or cue.ndim != 1 or not cue.numel() or not bool(torch.isfinite(cue).all())):
        raise ValueError("Connected Mini idle requires an actual finite native latent cue")
    return sha256(memoryview(cue.detach().contiguous().numpy())).hexdigest()


def _source_cue(brain, epoch, stopped):
    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        if ledger is None:
            return None
        with closing(_nap_attention_rows(brain, ledger, epoch, stopped, maximum_extent=extent)) as rows:
            for key, identifier, row in rows:
                text = row.get("content")
                if type(text) is not str or not text.strip() or "\0" in text:
                    continue
                digest = _sha(text)
                turn = str(row.get("turn_id", ""))
                if source_blocked(brain, logical_ids=(key,), hashes=(digest,), turn_ids=(turn,)):
                    continue
                reference = ledger.entry_reference("message", identifier)
                if reference is None or reference["sourceRef"] != key or reference["attentionEpoch"] != epoch:
                    raise ValueError("Connected Mini idle rehearsal lost its selected attention source")
                if source_blocked(brain, logical_ids=(key,), hashes=(digest, reference["sourceDigest"]), turn_ids=(turn,)):
                    continue
                operation = sha256(f"{brain.brain_id}\0{epoch}\0{digest}\0mini-latent-idle-v1".encode()).hexdigest()
                if ledger.entry_reference("trace", operation) is not None:
                    continue  # A committed cue is not trained again on refresh or reopen.
                with torch.no_grad():
                    cue = brain.memory.vector_for_text(text)
                return operation, cue, key, reference["rowDigest"], reference["sourceDigest"], digest, turn
    return None


def _owners(host):
    return tuple(owner for owner in host.forest.owners()
                if owner._name == "memory_bridge" or owner._name.startswith(("idea_adapter.", "liquid.")))


def _signatures(groups):
    return tuple(tuple(owner._publication.digests for owner in owners) for owners in groups)


def _rehearse_region(host, region, vector, owners, seed, boundary):
    forest, config = host.forest, region.config
    working = region.decoder.working_attention_pager
    rate, clip = float(config.learning_rate), float(config.grad_clip)
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(clip) or clip < 0:
        raise ValueError("Connected Mini idle rehearsal needs its original finite learning settings")
    # Same reconstruction and temporal objectives as stock latent rehearsal.
    # Mini uses its own factor QAT step rather than a dense optimizer/anchor.
    with (working.activate(), torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[]),
          mini_owner_learning(host.memory.pager, tuple((owner, owner.revision) for owner in owners)) as updates):
        if vector.is_inference():
            vector = vector.clone()
        previous = region.liquid_state.detach()
        if previous.is_inference():
            previous = previous.clone()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        idea = torch.tanh(forest.memory_bridge(vector.reshape(1, -1)))
        noise = torch.randn(idea.shape, dtype=idea.dtype, device="cpu", generator=generator) * .025
        reconstructed = forest.idea_adapter(idea + noise)
        temporal, _ = forest.liquid(idea, state=previous, elapsed=1.0)
        reconstruction = F.mse_loss(reconstructed, idea.detach())
        temporal_loss = F.mse_loss(temporal, idea.detach())
        loss = reconstruction + .15 * temporal_loss
        measured = {"loss": float(loss.detach()), "reconstructionLoss": float(reconstruction.detach()),
                    "temporalLoss": float(temporal_loss.detach())}
        if not all(map(math.isfinite, measured.values())):
            raise ValueError("Connected Mini idle rehearsal has a nonfinite objective")
        loss.backward()
        boundary()
        _stage_gradients(updates, rate, clip)
    return measured


def rehearse_connected_mini_idle(brain, cancelled):
    from .brain import _iso_now

    mount, hosts = _mounted_graph(brain)
    payer, initial, epoch = brain.resource_policy, mount.root_sha256, brain._attention_epoch()
    if getattr(brain, "_mini_idle_rehearsal_empty_root", None) == initial:
        return None

    def check():
        if cancelled():
            raise InterruptedError("Connected Mini idle rehearsal stopped")

    with payer.reserve_ram(65536 + 32 * brain.memory.dimensions, "Connected Mini exact idle cue"):
        selected = _source_cue(brain, epoch, cancelled)
        if selected is None:
            brain._mini_idle_rehearsal_empty_root = initial
            return None
        operation, cue, key, row_digest, source_digest, text_sha, turn = selected
        cue_sha = _latent_cue_sha256(cue)
        mount.require_checkpoint_authority(mount.request.worker, brain, operation)
        regions = tuple(brain.decoder.regions)
        groups = tuple(_owners(host) for host in hosts)
        if not all(groups):
            raise ValueError("Connected Mini idle rehearsal lost its original native adapter owners")
        before = _signatures(groups)

        def boundary():
            check()
            if (mount.root_sha256 != initial or brain._attention_epoch() != epoch or
                    source_blocked(brain, logical_ids=(key,), hashes=(text_sha, source_digest), turn_ids=(turn,))):
                raise ValueError("Connected Mini idle rehearsal source changed before commit")
            brain._check_neural_learning_boundary("Connected Mini native idle rehearsal")

        trace_started = False
        try:
            measured = []
            for index, (host, region, vector, owners) in enumerate(zip(hosts, regions,
                    cue.split(brain._mini_connected_cortex.vsa_widths), groups, strict=True)):
                boundary()
                seed = int.from_bytes(sha256(f"{operation}:{index}:{region.config.seed}".encode()).digest()[:8], "little")
                with payer.reserve_ram(65536 + 512 * (region.config.idea_dim + vector.numel()), "Connected Mini idle autograd workspace"):
                    measured.append(_rehearse_region(host, region, vector, owners, seed, boundary))
            boundary()
            after = _signatures(groups)
            changed = before != after
            packed_changed = any(old[0] != new[0] or old[2:] != new[2:]
                for left, right in zip(before, after, strict=True) for old, new in zip(left, right, strict=True))
            if changed:
                brain.counters["training_steps"] += 1
            result = {"format": "omni-mini-connected-idle-rehearsal", "version": 1, "beforeRootSha256": initial,
                "operationId": operation, "attentionEpoch": epoch, "sourceRowSha256": row_digest, "promptFree": True,
                "trained": changed, "packedParametersChanged": packed_changed,
                **{name: math.fsum(row[name] for row in measured) / len(measured) for name in measured[0]}}
            trace = {"id": operation, "kind": "connected-mini-idle-rehearsal", "created_at": _iso_now(),
                "attention_epoch": epoch, "turn_id": turn, "cueSha256": cue_sha, "rehearsal": result}
            trace_started = True
            brain.conversation.append("trace", [trace])
            boundary(); mount.commit_checkpoint(mount.request.worker, brain, operation, cancelled=cancelled)
            with _record(brain.engine_path, "brain.json", payer) as (root, stamp):
                if stamp != mount.root_sha256 or root != mount.checkpoint.selected_root:
                    raise RuntimeError("Connected Mini idle rehearsal lost its committed Root")
                with _open_completed_turn_image(brain.engine_path, brain.brain_id, root, payer, None) as (ledger, extent):
                    if ledger is None or _selected_turn_payload(ledger, payer, extent, "trace", operation) != trace:
                        raise RuntimeError("Connected Mini idle rehearsal lost its sealed receipt")
            return {**result, "afterRootSha256": mount.root_sha256}
        except BaseException:
            try:
                changed_during_failure = _signatures(groups) != before
            except BaseException:
                changed_during_failure = True
            if trace_started or changed_during_failure:
                mount.retiring = True
            raise
