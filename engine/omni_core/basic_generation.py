"""Actual Basic decoder callers; no model, Source or placement issuer.

The existing decoder/cache/search graph keeps its arithmetic. These helpers
resolve only registered plain owners and keep its verified CPU home unchanged;
they never adopt legacy packed16 fields, move learned streams or publish RNG.
"""
from __future__ import annotations

from contextlib import contextmanager
import threading

import torch

from .basic_best_work_reads import host_read
from .basic_packed_owner import BasicPackedOwner, BasicSourceIntegrityError


def basic_generation_domain(module):
    from .basic_native_factory import basic_domain_for_module, require_basic_host_ready
    domain = basic_domain_for_module(module)
    if domain is None: return None
    require_basic_host_ready(domain); domain._require_origin()
    if threading.get_ident() != domain._thread:
        raise RuntimeError("Basic decoder execution belongs to its original serialized host")
    if domain._learning_step is None:
        domain.require_ready()
    else:
        from .basic_learning import current_basic_learning_step, require_basic_learning_step
        owner = next(value for value in module.modules() if type(value) is BasicPackedOwner)
        step = require_basic_learning_step(domain._learning_step, owner)
        if current_basic_learning_step(owner) is not step:
            raise RuntimeError("Basic decoder cannot borrow an ambient/pending learning phase")
        step.require_compute_entry(owner)
    return domain


def basic_generation_forward_entry(decoder):
    """Boolean full-forward entry; never lend the actual host domain.

    Only an admitted original uncached Best Work request can receive the
    private read-lane answer. Ordinary inference and all learning still enter
    through the unchanged original domain/Step checks.
    """
    borrowed = host_read("forward-entry", decoder)
    return basic_generation_domain(decoder) is not None if borrowed is NotImplemented else borrowed


def basic_generation_signature(decoder):
    """Metadata/version identity, NOT a per-token whole-weight checksum."""
    borrowed = host_read("signature", decoder)
    if borrowed is not NotImplemented: return borrowed
    domain = basic_generation_domain(decoder)
    if domain is None: return None
    from .basic_native_factory import basic_brain_binding
    from .basic_brain_controls import require_basic_brain_control_fields
    brain, plan = basic_brain_binding(domain)
    path = _generation_decoder_path(domain, brain, decoder)
    require_basic_brain_control_fields(domain)
    modules = {id(module): module for module in decoder.modules()}
    owners, controls = [], []
    for name, owner in domain._owners.items():
        if id(owner) not in modules: continue
        # A genuine cold->CPU pager visit may replace physical tensors while
        # preserving these SAME canonical bytes/pair. Each native Source owns
        # its actual pin/fence/storage versions AFTER that materialization;
        # cached neural activity binds the logical pair, never disposable maps.
        streams = tuple((key, seal.hex()) for key, seal in owner._canonical_state[1])
        owners.append((name, id(owner), id(owner.layout), id(owner._policy), id(owner._pager),
            id(owner._canonical_state), owner.mutation_epoch, owner.training, streams))
    for name, module in decoder.named_modules():
        if type(module) is BasicPackedOwner: continue
        if any(value is not None for value in module._parameters.values()):
            raise BasicSourceIntegrityError("Basic decoder cannot hide a floating learned master")
        for key, value in module._buffers.items():
            if not isinstance(value, torch.Tensor) or key in module._non_persistent_buffers_set and key != "inverse_frequency":
                continue
            controls.append((name, key, id(value), value.untyped_storage()._cdata, tuple(value.shape),
                tuple(value.stride()), int(value.storage_offset()), str(value.dtype), str(value.device), int(value._version)))
    from .basic_query_memory import generation_binding
    adaptation = generation_binding()
    signature = ("basic-cpu-radix3-generation-v1", id(domain), id(plan), id(domain.policy), id(domain.pager),
        id(domain._learning_head), domain._learning_head[0], tuple(owners), tuple(controls))
    if adaptation is not None:
        signature += (adaptation,)
    from .basic_shared_ttt import generation_binding as shared_memory_binding
    shared_memory = shared_memory_binding(brain)
    if shared_memory is not None:
        signature += (shared_memory,)
    from .basic_request_adaptation import generation_binding as request_adaptation_binding
    request_adaptation = request_adaptation_binding(brain)
    if request_adaptation is not None:
        signature += (request_adaptation,)
    # Retained nested decoders share ONE domain/head/bank, but their caches
    # must still belong to their actual original regional decoder object.
    return signature if domain._connected_rng_bank is None else (
        "basic-connected-cpu-radix3-generation-v1", path, id(decoder), id(domain._connected_rng_bank), signature)


def _generation_decoder_path(domain, brain, decoder):
    """Only genuine decoder references inside the registered current forest.

    A node name or caller's type/attribute is not regional authority. Nested
    generation follows the same actual NativeRegion decoder references that
    the real connected constructor returned; no parent model is recreated.
    """
    root = brain.decoder
    if domain._nodes.get("decoder") is not root:
        raise BasicSourceIntegrityError("Basic generation lost its actual six-root decoder binding")
    if domain._connected_rng_bank is None:
        if decoder is not root:
            raise BasicSourceIntegrityError("Solo Basic generation cannot borrow another decoder")
        return "decoder"
    from .basic_connected_plan import require_basic_connected_forest
    from .connected_regions import ConnectedOmniDecoder
    from .model import OmniDecoder
    roots = require_basic_connected_forest(domain)
    if roots["decoder"] is not root:
        raise BasicSourceIntegrityError("Basic generation replaced its actual connected root")
    pending = [("decoder", root)]
    while pending:
        path, current = pending.pop()
        if current is decoder:
            if type(current) not in (OmniDecoder, ConnectedOmniDecoder) or domain._nodes.get(path) is not current:
                raise BasicSourceIntegrityError("Basic generation lost an actual registered regional decoder")
            return path
        if type(current) is ConnectedOmniDecoder:
            pending.extend((path + ".regions." + str(index) + ".decoder", region.decoder)
                for index, region in enumerate(current.regions))
    raise BasicSourceIntegrityError("Basic generation cannot use a decoder outside its actual connected forest")


@contextmanager
def basic_cpu_generation(brain, target):
    """Same actual home execution, without generic placement/dictionary swaps."""
    domain = basic_generation_domain(brain.decoder)
    if domain is None: raise TypeError("Basic CPU execution requires actual registered plain owners")
    from .basic_native_factory import basic_brain_binding
    if (basic_brain_binding(domain)[0] is not brain or brain.core_pager is not domain.pager
            or brain.resource_policy is not domain.policy or torch.device(target).type != "cpu"
            or torch.device(brain.device).type != "cpu" or torch.is_grad_enabled()):
        raise RuntimeError("Basic execution retains its original no-grad CPU home")
    before = basic_generation_signature(brain.decoder)
    working = brain.working_attention_pager
    error = None
    try:
        yield domain
    except BaseException as operation_error:
        error = operation_error
        raise
    finally:
        try:
            if (brain.working_attention_pager is not working or brain.core_pager is not domain.pager
                    or brain.resource_policy is not domain.policy or torch.device(brain.device).type != "cpu"
                    or basic_generation_signature(brain.decoder) != before):
                raise BasicSourceIntegrityError("Basic CPU decoder changed its original learned/control frontier")
        except BaseException as integrity:
            if error is not None:
                integrity.operation_error = error
                raise integrity from error
            raise


__all__ = ["basic_generation_domain", "basic_generation_forward_entry", "basic_generation_signature", "basic_cpu_generation"]


from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
_register_pure_helpers(globals())
