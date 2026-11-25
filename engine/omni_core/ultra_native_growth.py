"""Native expert/depth growth over opt-in packed26 owners.

The caller must enter its factory result's actual exclusive quiescent_growth
execution lease. This module also rejects applicable retained-operation arms
and generation frames. Native-core paging, host architecture/record guards and
the complete brain checkpoint remain explicit host responsibilities, not fake
legacy Tensor interfaces supplied here.
"""
from __future__ import annotations

import importlib
import math
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from . import model as native
from .ultra_native_factory import (REGISTRY_DOMAIN, UltraRegistryDomain,
                                   UltraNativeFactoryResult, _check)
from .ultra_torch import UltraPackedEmbedding
from .ultra_native_growth_journal import (FORMAT as HISTORY_FORMAT, VERSION as HISTORY_VERSION,
    GrowthRecord, validate_record, history_reserve, encode_record, decode_record, wire_record_reserve, MAX_RNG_BYTES,
    nap_history_layout)


class _ConstructionRetirement:
    def __init__(self, backend): self.backend = backend
    def release(self):
        self.backend.retry_cleanup()
        self.backend.close()
        if self.backend.page_pool is not None: self.backend.page_pool.collect()


def _backend(domain, namespace, **kwargs):
    from .ultra_native_construction import UltraNativeConstruction
    try: return UltraNativeConstruction(namespace, resources=domain.resources, executor=domain.executor, **kwargs)
    except BaseException as error:
        abandoned = getattr(error, "retirement_owner", None)
        if type(abandoned) is UltraNativeConstruction:
            domain._retired.append((_ConstructionRetirement(abandoned), abandoned, 16384))
        raise


def _published_failure(backend, error):
    result = getattr(error, "result_owner", None)
    return result if type(result) is UltraNativeFactoryResult and getattr(backend, "_result", None) is result else None


class UltraNativeGrowthError(ValueError):
    """The native Ultra owner is not at a supported growth boundary."""


def _target(decoder):
    if not isinstance(decoder, native.OmniDecoder):
        raise UltraNativeGrowthError("Ultra native growth needs an actual native decoder owner")
    domain = decoder.__dict__.get(REGISTRY_DOMAIN)
    if not isinstance(domain, UltraRegistryDomain):
        raise UltraNativeGrowthError("Ultra decoder growth has no owned factory registry domain")
    if getattr(decoder, "native_core_pager", None) is not None:
        raise UltraNativeGrowthError("legacy NativeCorePager cannot own packed26 growth; an Ultra paging lifecycle is required")
    if type(getattr(decoder, "embedding", None)) is not UltraPackedEmbedding:
        raise UltraNativeGrowthError("Ultra decoder growth needs its real packed embedding view")
    modes = {owner.activity_state_format for owner in domain.lifetime.owners}
    if not modes <= {"resident-int16-v2", "paged-integer-v3"} or len(modes) != 1:
        raise UltraNativeGrowthError("Ultra growth requires one explicit packed activity storage mode")
    if "paged-integer-v3" in modes and len({id(owner.paged_state_pool) for owner in domain.lifetime.owners}) != 1:
        raise UltraNativeGrowthError("Ultra growth cannot mix foreign allocation page pools")
    config = decoder.config
    for name in ("d_model", "d_ff"):
        if type(getattr(config, name, None)) is not int or getattr(config, name) < 1:
            raise UltraNativeGrowthError("Ultra decoder growth geometry is invalid")
    return domain


def _operation_arms(decoder):
    checks = (("cached_decoder_execution", "_CONSUMERS"), ("decoder_path_execution", "_CONSUMERS"),
              ("cached_whole_operation_auto", "_DECODERS"), ("prefill_whole_operation_auto", "_DECODERS"),
              ("forward_whole_operation_auto", "_DECODERS"))
    idle = {"idle", "completed", "cancelled", "failed-fallback", "unsupported", "closed", "stopped", "disabled"}
    for module_name, field in checks:
        module = importlib.import_module("." + module_name, __package__)
        reference = getattr(module, field).get(decoder)
        controller = None if reference is None else reference()
        if controller is not None:
            with controller._lock:
                if getattr(controller, "_active", False) or getattr(controller, "_phase", "idle") not in idle:
                    raise UltraNativeGrowthError("stop the retained-operation arm before changing Ultra decoder topology")


def _cancel(domain, cancelled):
    candidate = cancelled if cancelled is not None else getattr(domain, "_boundary_cancelled", None)
    if candidate is not None and not callable(candidate):
        raise TypeError("Ultra growth cancellation must be callable")
    return candidate


def _append_map(container, additions):
    if type(container) is not nn.ModuleList:
        raise UltraNativeGrowthError("Ultra native growth requires actual module-list containers")
    result = dict(container._modules)
    if tuple(result) != tuple(str(index) for index in range(len(result))):
        raise UltraNativeGrowthError("Ultra module-list indices are not canonical")
    for item in additions:
        result[str(len(result))] = item
    return result


def _rng_bytes(generator):
    value = generator.get_state()
    if value.dtype != torch.uint8 or value.ndim != 1 or not 1 <= value.numel() <= MAX_RNG_BYTES:
        raise UltraNativeGrowthError("Ultra growth private RNG needs its bounded byte protocol")
    return value.numpy().tobytes()


def _rng_tensor(value):
    return torch.frombuffer(bytearray(value), dtype=torch.uint8)


def _path(domain, decoder):
    for name, module in domain.root.named_modules():
        if module is decoder: return name
    raise UltraNativeGrowthError("growth decoder is not in its actual native domain")


def _geometry(decoder):
    config = decoder.config
    return (config.d_model, config.d_ff, config.n_heads, config.max_seq_len, config.dropout)


@dataclass(frozen=True)
class _GrowthReplay:
    plan: object
    decoder: object
    record: GrowthRecord

    def require(self, decoder, domain):
        from .ultra_private_restore import UltraCompleteRestorePlan
        if type(self.plan) is not UltraCompleteRestorePlan or self.decoder is not decoder:
            raise UltraNativeGrowthError("growth replay requires its exact unpublished complete-restore custody")
        self.plan.require_growth_restore(decoder, domain)


def _entry(decoder, domain, ticket, kind, count, replay):
    if replay is None: return None
    if type(replay) is not _GrowthReplay:
        raise UltraNativeGrowthError("growth replay cannot accept a caller flag or arbitrary record")
    replay.require(decoder, domain)
    record = validate_record(replay.record)
    if (record.ordinal != ticket.growth_counter or record.target != _path(domain, decoder)
            or record.kind != kind or record.count != count
            or (record.experts_before, record.depth_before) != (len(decoder.experts), len(decoder.blocks))
            or record.geometry[:3] != _geometry(decoder)[:3]):
        raise UltraNativeGrowthError("growth replay has a different source geometry or construction order")
    ticket.namespace = record.namespace
    ticket.generator.set_state(_rng_tensor(record.rng_construction))
    return record


def _construction_record(decoder, domain, ticket, kind, count, constructor_counter,
                         construction_rng, prototype_levels=b"", prototype_random=False, replay=None, nap_memory=()):
    record = GrowthRecord(ticket.growth_counter, _path(domain, decoder), kind, count,
        len(decoder.experts), len(decoder.blocks), ticket.namespace, _geometry(decoder), constructor_counter,
        ticket.source_rng, construction_rng, _rng_bytes(ticket.generator), prototype_levels, prototype_random, nap_memory)
    if replay is not None:
        replay.require(decoder, domain)
        expected = replay.record
        if (record.constructor_counter != expected.constructor_counter or record.rng_after != expected.rng_after
                or record.prototype_levels != expected.prototype_levels or record.nap_memory != expected.nap_memory):
            raise UltraNativeGrowthError("source constructors no longer reproduce the recorded private frontier")
        record = expected
    ticket.journal_record = validate_record(record)


def grow_ultra_expert(decoder, prototype=None, *, cancelled=None, _restore=None):
    domain = _target(decoder)
    cancelled = _cancel(domain, cancelled)
    with domain.stage() as ticket:
        entry = _entry(decoder, domain, ticket, "expert", 1, _restore)
        _check(cancelled)
        _operation_arms(decoder)
        if type(decoder.experts) is not nn.ModuleList or type(decoder.expert_prototypes) is not nn.ModuleList:
            raise UltraNativeGrowthError("Ultra expert containers differ from native decoder structure")
        if len(decoder.experts) != len(decoder.expert_prototypes):
            raise UltraNativeGrowthError("Ultra experts and learned routes have different lengths")
        width, hidden = decoder.config.d_model, max(16, decoder.config.d_ff // 2)
        size = width * 256 + 131072
        lease = domain.resources.acquire(size, "Ultra staged native expert source and prototype")
        source, built, backend = None, None, None
        try:
            if prototype is not None and (not isinstance(prototype, torch.Tensor) or prototype.numel() != width
                                          or not prototype.is_floating_point()):
                raise UltraNativeGrowthError("expert prototype must be a finite decoder-width vector")
            if entry is not None:
                levels = torch.frombuffer(bytearray(entry.prototype_levels), dtype=torch.int8)
            else:
                value = (torch.randn(width, generator=ticket.generator) if prototype is None else
                         prototype.detach().reshape(-1).to(device="cpu", dtype=torch.float32))
                if not bool(torch.isfinite(value).all()):
                    raise UltraNativeGrowthError("expert prototype must be a finite decoder-width vector")
                threshold = value.abs().mean() * 0.5
                levels = torch.where(value.abs() >= threshold, value.sign(), torch.zeros_like(value)).to(torch.int8)
            construction_rng = _rng_bytes(ticket.generator)
            _check(cancelled)
            pool = decoder.embedding.owner.paged_state_pool
            backend = _backend(domain, ticket.namespace,
                page_pool=pool, private_rng_state=ticket.generator.get_state(), cancelled=cancelled)
            def construct():
                nonlocal source
                source = nn.Module()
                source.expert = native.TernaryExpert(width, hidden)
                backend.initialize_fresh_projection(source.expert.network.down, level=0)
                source.route = native.PackedAdaptiveBitLinear(width, 1, scale=math.sqrt(3.0 / (2.0 * width)))
                backend.initialize_fresh_projection(source.route, row_values=levels.unsqueeze(0))
                return source
            try: built = backend.build(construct)
            except BaseException as error:
                built = _published_failure(backend, error)
                raise
            ticket.generator.set_state(backend.private_rng_state())
            device = decoder.embedding.owner._autograd_trigger.device
            built.module.to(device=device)
            built.module.train(decoder.training)
            index = len(decoder.experts)
            replacements = ((decoder.experts, _append_map(decoder.experts, (built.module.expert,))),
                            (decoder.expert_prototypes, _append_map(decoder.expert_prototypes, (built.module.route,))))
            _operation_arms(decoder)
            _construction_record(decoder, domain, ticket, "expert", 1, backend.committed_counter,
                construction_rng, levels.numpy().tobytes(), prototype is None, replay=_restore)
            domain.adopt(ticket, (built,), replacements, cancelled=cancelled)
            return index
        finally:
            if built is not None and not built._transferred:
                domain._retired.append((built, built, size))
            if backend is not None:
                domain._retired.append((_ConstructionRetirement(backend), backend, 16384))
            domain._retired.append((lease, source, size))


def grow_ultra_depth(decoder, add_layers, *, cancelled=None, _restore=None):
    if type(add_layers) is not int or add_layers < 1:
        raise ValueError("depth additions must be a positive integer")
    domain = _target(decoder)
    cancelled = _cancel(domain, cancelled)
    with domain.stage() as ticket:
        entry = _entry(decoder, domain, ticket, "depth", add_layers, _restore)
        _check(cancelled)
        _operation_arms(decoder)
        if type(decoder.blocks) is not nn.ModuleList:
            raise UltraNativeGrowthError("Ultra decoder depth needs its actual module-list container")
        width, hidden = decoder.config.d_model, decoder.config.d_ff
        size = add_layers * (131072 + width * 256)
        lease = domain.resources.acquire(size, "Ultra staged native depth source and auxiliary buffers")
        source, built, backend = None, None, None
        try:
            construction_rng = _rng_bytes(ticket.generator)
            block_config = (decoder.config if entry is None else SimpleNamespace(**dict(zip(
                ("d_model", "d_ff", "n_heads", "max_seq_len", "dropout"), entry.geometry))))
            pool = decoder.embedding.owner.paged_state_pool
            backend = _backend(domain, ticket.namespace,
                page_pool=pool, private_rng_state=ticket.generator.get_state(),
                auxiliary_budget_bytes=add_layers * (width * 4 + 1024), cancelled=cancelled)
            def construct():
                nonlocal source
                source = nn.Module(); source.blocks = nn.ModuleList()
                for _index in range(add_layers):
                    _check(cancelled)
                    block = native.DecoderBlock(block_config)
                    backend.initialize_fresh_projection(block.attention.output, level=0)
                    backend.initialize_fresh_projection(block.feed_forward.down, level=0)
                    source.blocks.append(block)
                return source
            try: built = backend.build(construct)
            except BaseException as error:
                built = _published_failure(backend, error)
                raise
            ticket.generator.set_state(backend.private_rng_state())
            built.module.to(device=decoder.embedding.owner._autograd_trigger.device)
            built.module.train(decoder.training)
            first = len(decoder.blocks)
            replacements = ((decoder.blocks, _append_map(decoder.blocks, tuple(built.module.blocks))),)
            _operation_arms(decoder)
            _construction_record(decoder, domain, ticket, "depth", add_layers, backend.committed_counter,
                construction_rng, replay=_restore)
            domain.adopt(ticket, (built,), replacements, cancelled=cancelled)
            return list(range(first, first + add_layers))
        finally:
            if built is not None and not built._transferred:
                domain._retired.append((built, built, size))
            if backend is not None:
                domain._retired.append((_ConstructionRetirement(backend), backend, 16384))
            domain._retired.append((lease, source, size))


def _history_chain(records, path, experts, depth):
    namespaces = set()
    for ordinal, record in enumerate(records):
        validate_record(record)
        if (record.ordinal != ordinal or record.target != path or record.namespace in namespaces
                or (record.experts_before, record.depth_before) != (experts, depth)):
            raise UltraNativeGrowthError("growth journal has a broken order, target or source-count frontier")
        namespaces.add(record.namespace)
        if record.kind == "expert": experts += 1
        elif record.kind == "depth": depth += record.count
    nap_history_layout(records)
    return experts, depth


def _nap_layout(decoder):
    from .nap_memory import NapMemoryLevel, validate_update_intervals
    result = {}
    for index, block in enumerate(decoder.blocks):
        levels = block.feed_forward._modules.get("nap_levels")
        if levels is None: continue
        if type(levels) is not nn.ModuleList or not levels:
            raise UltraNativeGrowthError("native FFN has an incomplete receiving-memory attachment")
        if any(type(level) is not NapMemoryLevel or level.width != decoder.config.d_model for level in levels):
            raise UltraNativeGrowthError("native receiving memory has a foreign level or width")
        validate_update_intervals(tuple(level.interval for level in levels))
        for level in levels:
            level._check_layout()
            if not level.experts:
                raise UltraNativeGrowthError("native receiving-memory level has no actual constructed capacity")
        result[index] = tuple((level.interval, level.rank, len(level.experts)) for level in levels)
    return result


def grow_ultra_nap_expert(decoder, feed_forward, level, *, interval, rank, cancelled=None, _restore=None):
    """Append genuine native26 A/B/route owners to one existing FFN memory.

    First attachment preserves the original SwiGLU and its up/down owners.
    Every later append uses its already owned ModuleLists. New B and route
    contacts are initialized to zero by the actual native constructor; no
    floating intermediate weights or unregistered child are installed.
    """
    from .nap_memory import NapLowRankExpert, NapMemoryLevel, validate_update_intervals
    from .ultra_torch import UltraPackedLinear
    domain = _target(decoder)
    if (type(feed_forward) is not int or not 0 <= feed_forward < len(decoder.blocks)
            or type(level) is not int or level < 0 or type(rank) is not int or not 1 <= rank <= decoder.config.d_model):
        raise UltraNativeGrowthError("Nap growth needs an exact existing FFN and valid receiving rank/level")
    validate_update_intervals((interval,))
    ffn = decoder.blocks[feed_forward].feed_forward
    if type(ffn) is not native.SwiGLU:
        raise UltraNativeGrowthError("Nap cannot replace a foreign feed-forward implementation")
    cancelled = _cancel(domain, cancelled)
    with domain.stage() as ticket:
        entry = _entry(decoder, domain, ticket, "nap-expert", 1, _restore)
        _check(cancelled); _operation_arms(decoder)
        before = _nap_layout(decoder)
        if nap_history_layout(domain._growth_history) != before:
            raise UltraNativeGrowthError("Nap live contacts differ from their exact construction history")
        levels = ffn._modules.get("nap_levels")
        count = 0 if levels is None else len(levels)
        if level > count:
            raise UltraNativeGrowthError("Nap growth cannot skip a receiving-memory level")
        if level == count:
            validate_update_intervals((*(() if levels is None else tuple(item.interval for item in levels)), interval))
            expert_index = 0
        else:
            current = levels[level]
            if (current.interval, current.rank) != (interval, rank):
                raise UltraNativeGrowthError("Nap cannot silently change an existing level's cadence or factor rank")
            expert_index = len(current.experts)
            current.active_indices()
            previous_mask = current.active_experts
            ticket.nap_activation = (current, previous_mask,
                None if previous_mask is None else (*previous_mask, expert_index))
        frontier = (feed_forward, level, interval, rank, expert_index)
        if entry is not None and entry.nap_memory != frontier:
            raise UltraNativeGrowthError("Nap restoration has another actual receiving-memory frontier")
        size = decoder.config.d_model * 256 + 131072
        lease = domain.resources.acquire(size, "Ultra actual Nap A/B construction and receiving-memory metadata")
        source = built = backend = None
        try:
            construction_rng = _rng_bytes(ticket.generator)
            backend = _backend(domain, ticket.namespace, page_pool=decoder.embedding.owner.paged_state_pool,
                private_rng_state=ticket.generator.get_state(), cancelled=cancelled)
            def construct():
                nonlocal source
                source = nn.Module()
                if levels is None:
                    source.levels = nn.ModuleList([NapMemoryLevel(decoder.config.d_model, rank, interval)])
                    receiving = source.levels[0]
                elif level == count:
                    source.level = NapMemoryLevel(decoder.config.d_model, rank, interval)
                    receiving = source.level
                else:
                    receiving = None
                expert = NapLowRankExpert(decoder.config.d_model, rank)
                route = native.PackedAdaptiveBitLinear(decoder.config.d_model, 1, bias=False)
                backend.initialize_fresh_projection(expert.b, level=0)
                backend.initialize_fresh_projection(route, level=0)
                if receiving is None:
                    source.expert, source.route = expert, route
                else:
                    receiving.experts.append(expert); receiving.routes.append(route)
                return source
            try: built = backend.build(construct)
            except BaseException as error:
                built = _published_failure(backend, error)
                raise
            ticket.generator.set_state(backend.private_rng_state())
            built.module.to(device=decoder.embedding.owner._autograd_trigger.device)
            built.module.train(decoder.training)
            if levels is None:
                replacements = ((ffn, {**ffn._modules, "nap_levels": built.module.levels}),)
                actual = built.module.levels[0].experts[0]
            elif level == count:
                replacements = ((levels, _append_map(levels, (built.module.level,))),)
                actual = built.module.level.experts[0]
            else:
                replacements = ((levels[level].experts, _append_map(levels[level].experts, (built.module.expert,))),
                    (levels[level].routes, _append_map(levels[level].routes, (built.module.route,))))
                actual = built.module.expert
            if type(actual.a) is not UltraPackedLinear or type(actual.b) is not UltraPackedLinear:
                raise UltraNativeGrowthError("Nap source did not construct actual native26 A/B owners")
            _operation_arms(decoder)
            _construction_record(decoder, domain, ticket, "nap-expert", 1, backend.committed_counter,
                construction_rng, replay=_restore, nap_memory=frontier)
            domain.adopt(ticket, (built,), replacements, cancelled=cancelled)
            decoder.__dict__["_nap_memory_present"] = True
            return {"feedForward": feed_forward, "level": level, "expert": expert_index,
                "rank": rank, "updateInterval": interval, "nativeFormat": "ultra26",
                "a": actual.a.owner, "b": actual.b.owner, "record": ticket.journal_record}
        finally:
            if built is not None and not built._transferred: domain._retired.append((built, built, size))
            if backend is not None: domain._retired.append((_ConstructionRetirement(backend), backend, 16384))
            domain._retired.append((lease, source, size))


def capture_growth_history(decoder):
    """Immutable exact construction journal, separate from learned checkpoints."""
    domain = _target(decoder)
    gate = domain._execution_gate
    context = nullcontext() if gate.owns("snapshot") or gate.owns("slow") else gate.exclusive("snapshot")
    with context, domain.registry_read():
        domain._current()
        if domain._active or domain._retired or domain._growth_counter != len(domain._growth_history):
            raise UltraNativeGrowthError("growth journal is active or awaiting owned cleanup")
        records, path = domain._growth_history, _path(domain, decoder)
        base_experts = records[0].experts_before if records else len(decoder.experts)
        base_depth = records[0].depth_before if records else len(decoder.blocks)
        if _history_chain(records, path, base_experts, base_depth) != (len(decoder.experts), len(decoder.blocks)):
            raise UltraNativeGrowthError("actual decoder topology and its construction journal disagree")
        if nap_history_layout(records) != _nap_layout(decoder):
            raise UltraNativeGrowthError("actual Nap memory contacts and their construction journal disagree")
        lease = domain.resources.acquire(history_reserve(records) * 4, "Ultra closed growth construction journal emission")
        try:
            if domain._growth_history is not records:
                raise UltraNativeGrowthError("growth journal changed during capture admission")
            return {"format": HISTORY_FORMAT, "version": HISTORY_VERSION, "ownerId": domain.lifetime._receipt["owner"],
                "targetPath": path, "baseExperts": base_experts, "baseDepth": base_depth,
                "constructionCounter": domain._growth_counter, "records": [encode_record(record) for record in records]}
        finally: lease.release()


def restore_growth_history(decoder, history, *, restore_plan):
    """Reconstruct exact recorded fresh modules under verified loader custody.

    A failed replay abandons the private, unpublished host. It never exposes a
    partially reconstructed live brain, changes process RNG or learns a source.
    """
    from .ultra_private_restore import UltraCompleteRestorePlan
    domain = _target(decoder)
    if type(restore_plan) is not UltraCompleteRestorePlan:
        raise UltraNativeGrowthError("growth restore needs the actual verified complete-restore plan")
    restore_plan.require_growth_restore(decoder, domain)
    fields = {"format", "version", "ownerId", "targetPath", "baseExperts", "baseDepth", "constructionCounter", "records"}
    if (type(history) is not dict or set(history) != fields or history["format"] != HISTORY_FORMAT
            or type(history["version"]) is not int or history["version"] != HISTORY_VERSION
            or history["ownerId"] != domain.lifetime._receipt["owner"] or history["targetPath"] != _path(domain, decoder)
            or type(history["records"]) is not list or type(history["constructionCounter"]) is not int
            or history["constructionCounter"] != len(history["records"])
            or type(history["baseExperts"]) is not int or type(history["baseDepth"]) is not int
            or (history["baseExperts"], history["baseDepth"]) != (len(decoder.experts), len(decoder.blocks))
            or domain._growth_history or domain._growth_counter):
        raise UltraNativeGrowthError("complete restore has no matching fresh growth-journal boundary")
    # Bound/validate every closed field and every generator before the FIRST
    # topology mutation, not after replaying a valid prefix of corrupt input.
    reserve = 32768 + 4 * MAX_RNG_BYTES
    for value in history["records"]:
        reserve += wire_record_reserve(value)
        if tuple(value["geometry"][:3]) != _geometry(decoder)[:3]:
            raise UltraNativeGrowthError("growth history has different native architecture geometry")
    lease = domain.resources.acquire(reserve,
        "Ultra private growth journal validation and reconstruction")
    try:
        records = tuple(decode_record(value) for value in history["records"])
        _history_chain(records, history["targetPath"], history["baseExperts"], history["baseDepth"])
        check = torch.Generator(device="cpu")
        for record in records:
            if record.geometry[:3] != _geometry(decoder)[:3]:
                raise UltraNativeGrowthError("growth history has different native architecture geometry")
            for state in (record.rng_before, record.rng_construction, record.rng_after): check.set_state(_rng_tensor(state))
        restore_plan.require_growth_restore(decoder, domain)
        with domain.quiescent_growth():
            for record in records:
                replay = _GrowthReplay(restore_plan, decoder, record)
                if record.kind == "expert": grow_ultra_expert(decoder, _restore=replay)
                elif record.kind == "depth": grow_ultra_depth(decoder, record.count, _restore=replay)
                else:
                    ffn, level, interval, rank, _expert = record.nap_memory
                    grow_ultra_nap_expert(decoder, ffn, level, interval=interval, rank=rank, _restore=replay)
        restore_plan.mark_growth_restored(decoder, domain)
        return {"growthEntriesRestored": len(records), "exactNamespacesReplayed": True,
            "learnedNeuralStateRestored": False, "sourceLearningReplayed": False}
    finally: lease.release()


__all__ = ["UltraNativeGrowthError", "grow_ultra_expert", "grow_ultra_depth", "grow_ultra_nap_expert",
    "capture_growth_history", "restore_growth_history"]
