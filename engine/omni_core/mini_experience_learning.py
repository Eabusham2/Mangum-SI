"""Mini execution of the standard Basic text experience objective."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .mini_native_host import MiniNativeHost
from .mini_native_linear import mini_owner_learning


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini text learning stopped before publication")


def _backward(forest, ids, vector, liquid_state, generator, router_population=None):
    decoder = forest.decoder
    working = decoder.working_attention_pager
    with working.activate(), working.saved_activation_hooks():
        idea = torch.tanh(forest.memory_bridge(vector.reshape(1, -1)))
        noise = torch.randn(idea.shape, dtype=idea.dtype, device="cpu", generator=generator) * .06
        reconstructed = forest.idea_adapter(idea + noise)
        idea_loss = F.mse_loss(reconstructed, idea.detach())
        temporal, _ = forest.liquid(idea, state=liquid_state, elapsed=1.0)
        temporal_loss = F.mse_loss(temporal, idea.detach())
        whole = decoder.global_workspace._ordered_summary(decoder.embedding(ids), None)
        workspace_loss = F.mse_loss(F.normalize(whole, dim=-1), F.normalize(idea.detach(), dim=-1))
        if router_population is not None:
            from .mini_native_router import train_mini_router_population_residual

            reconstructed = reconstructed + train_mini_router_population_residual(forest.router, router_population, reconstructed)
        language = decoder(ids, memory_bias=reconstructed, labels=ids)["loss"]
        loss = language + .2 * idea_loss + .05 * temporal_loss + .1 * workspace_loss
        terms = {"loss": loss, "language_loss": language, "idea_loss": idea_loss,
                 "temporal_loss": temporal_loss, "workspace_loss": workspace_loss}
        measured = {key: float(value.detach()) for key, value in terms.items()}
        if not all(map(math.isfinite, measured.values())):
            raise ValueError("Mini experience produced a nonfinite objective")
        loss.backward()
        return dict(measured, stability_loss=0.0)


def train_mini_text_window(host, ids, vector, *, seed, learning_rate=None, liquid_state=None, cancelled=None, _router_population=None):
    """Train a token window and publish all affected masters/packed weights together."""
    if type(host) is not MiniNativeHost or type(seed) is not int or not 0 <= seed < (1 << 64):
        raise TypeError("Mini experience requires its actual host and private seed")
    forest = host.forest
    decoder = forest.decoder
    config = decoder.config
    if (type(ids) is not torch.Tensor or ids.device.type != "cpu" or ids.dtype != torch.long
            or ids.ndim != 2 or ids.shape[0] != 1 or not 2 <= ids.shape[1] <= config.max_seq_len
            or type(vector) is not torch.Tensor or vector.device.type != "cpu" or vector.dtype != torch.float32
            or vector.numel() != config.vsa_dim):
        raise ValueError("Mini learning needs one real byte token row and its native idea vector")
    if liquid_state is not None:
        if (type(liquid_state) is not torch.Tensor or liquid_state.device.type != "cpu"
                or liquid_state.dtype != torch.float32 or liquid_state.shape != (1, config.idea_dim)):
            raise ValueError("Mini learning received another liquid-state geometry")
        liquid_state = liquid_state.detach()
    rate = config.learning_rate if learning_rate is None else learning_rate
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("Mini learning requires a positive finite learning rate")
    owners = tuple(owner for owner in host.owners() if owner._name == "memory_bridge"
                   or owner._name.startswith(("decoder.", "idea_adapter.", "liquid.")))
    router_owners = ()
    if _router_population is not None:
        from .mini_native_router import mini_router_populations

        if not any(_router_population is population for population in mini_router_populations(forest.router)[1:]):
            raise ValueError("Mini router experience requires an actual appended population in this host")
        router_owners = (_router_population.input_projection.owner, _router_population.output_projection.owner)
        owners += router_owners
    pager, working = decoder.native_core_pager, decoder.working_attention_pager
    if ids.shape[1] > decoder.maximum_forward_tokens(1):
        working._pause("Mini text objective requires its bounded source window", maximumForwardTokens=decoder.maximum_forward_tokens(1))
    _check_cancelled(cancelled)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    revisions = tuple((owner, owner.revision) for owner in owners)
    working.admit_compute(decoder._forward_window_bytes(1, ids.shape[1]), "Mini text experience workspace", device=ids.device)
    with torch.inference_mode(False), torch.enable_grad(), mini_owner_learning(pager, revisions) as updates:
        metrics = _backward(forest, ids, vector.detach(), liquid_state, generator, _router_population)
        _check_cancelled(cancelled)
        gradients = []
        for owner, update in zip(owners, updates, strict=True):
            if router_owners and owner not in router_owners:
                continue  # Other operators are frozen dependencies for the append objective.
            state = update.training_state
            parameters = (state,) if type(state) is torch.Tensor else tuple(state.parameters())
            entries = tuple(parameter for parameter in parameters if parameter.grad is not None)
            gradients.append((update, entries))
        torch.nn.utils.clip_grad_norm_((parameter for _, entries in gradients for parameter in entries),
                                      float(config.grad_clip), error_if_nonfinite=True)
        with torch.no_grad():
            for update, entries in gradients:
                if not any(torch.count_nonzero(parameter.grad) for parameter in entries):
                    continue
                for parameter in entries:
                    parameter.add_(parameter.grad, alpha=-rate)
                update.publish()
        _check_cancelled(cancelled)
    return metrics
