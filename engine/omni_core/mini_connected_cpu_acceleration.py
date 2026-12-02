"""Optional whole-decoder CPU qualification on the original joined Mini host.

No stage, checkpoint, sampler, weights, or user activity is replaced. Only
the existing LittleBit ABI may substitute an already borrowed linear tile.
"""
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from threading import get_ident
from time import perf_counter
from weakref import WeakKeyDictionary

import torch

from .acceleration import acceleration_enabled, acceleration_scope
from .generation_invocation import GenerationInvocation, GenerationMetadataOwner, current_generation_invocation
from .mini_connected_decoder import MiniConnectedDecoder, _REGIONAL_HOSTS, require_mini_connected_hosts
from .mini_connected_links import _BANKS, _require_link_bank_graph
from .mini_linear_acceleration import (_JOINED, _MAX_PROBE_WORK, _MAX_RUNTIME_ATTEMPTS,
    _RUNTIME_ATTEMPTS, _RUNTIME_PENDING_SOURCE, _RUNTIME_RAM_REFUSAL, _bias, _claim_runtime_attempt,
    _remember_runtime_ram_refusal, _retry_after_ram_review, _same, _same_decode_values,
    _selected_ram_epoch, _stable_new_runtime_source)
from .mini_native_kernel import _MiniCpuKernel, installed_mini_cpu_kernel
from .mini_native_linear import MiniNativeLinear
from .model import RotaryEmbedding
from .offload import MIB, NeuralStateResourcePause, ResourcePolicy


_RUNTIME = WeakKeyDictionary()
_MAX_REGIONS = 8
_MAX_OWNERS = 4096
_MAX_PACKED_WORK = 8 * MIB


@dataclass(frozen=True)
class _Source:
    signature: tuple
    policy: ResourcePolicy
    layers: dict
    generations: tuple
    rotaries: tuple
    workspace_bytes: int
    cache_demand: tuple | None = None
    device_layer_ids: frozenset[int] | None = None


@dataclass(frozen=True)
class _Decision:
    signature: tuple
    report: dict
    tested: frozenset


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Connected Mini CPU qualification was cancelled")


def _regional_projection_layers(decoder, layers, scope):
    if scope is None:
        return None
    _, selected = scope
    exact = {region.identity.region_id: region.decoder for region in decoder.regions}
    if len(exact) != len(decoder.regions) or not set(selected).issubset(exact):
        raise ValueError("Connected Mini projection scope lost an original live region")
    # Deliberately walk each selected region's own decoder, not the whole
    # registered graph. The shared bridges/heads and every unrouted region
    # keep normal CPU projection ownership.
    owned, all_regions = set(), set()
    for region, local in exact.items():
        members = {id(layer) for layer in local.modules() if layer in layers}
        if members.intersection(all_regions):
            raise ValueError("Connected Mini projection cannot route a decoder leaf shared by multiple regions")
        all_regions.update(members)
        if region in selected:
            if not members:
                raise ValueError("Connected Mini projection scope has no original LittleBit decoder owners")
            owned.update(members)
    return frozenset(owned)


def _source(decoder, kernel, *, retained_reader=None, retained_cache=None):
    binding = _REGIONAL_HOSTS.get(decoder) if type(decoder) is MiniConnectedDecoder else None
    if (binding is None or decoder.mini_descriptor_sha256 != binding[0] or decoder.training
            or not 2 <= len(decoder.regions) <= _MAX_REGIONS or decoder.config.max_seq_len < 5
            or decoder.config.device != "cpu"):
        raise ValueError("CPU qualification needs the original bounded format-9 Mini decoder")
    descriptor, links, _hosts = binding
    hosts = require_mini_connected_hosts(decoder, links, {"sha256": descriptor})
    bank = _BANKS.get(links)
    if bank is None or decoder.native_core_pager is not bank.pager or decoder.workspace_exchange is not links.workspace_exchange or (
            decoder.cortical_exchange is not links.cortical_exchange or decoder.action_argument_head.transition.exchange is not links.argument_exchange
            or any(region.recall_projection is not recall for region, recall in zip(decoder.regions, links.recall, strict=True))):
        raise ValueError("CPU qualification cannot borrow another Mini directed link bank")
    weights = (bank.pager, *(host.memory.pager for host in hosts))
    working = (decoder._working_pager(), *(region.decoder._working_pager() for region in decoder.regions))
    policy = bank.pager.shared_resource_policy
    if (type(policy) is not ResourcePolicy or policy.execution_device not in (None, "cpu")
            or len(set(weights)) != len(weights) or len(set(working)) != len(working)
            or sum(len(pager._owners) for pager in weights) > _MAX_OWNERS
            or any(pager._closed or pager.shared_resource_policy is not policy or pager.accelerator_hot_bytes
                or any(record.pins or record.scoped_learning_observers for record in pager._owners.values()) for pager in weights)
            or any(pager is None or pager._closed or pager._closing or pager.resource_policy is not policy
                or pager._retained_context_pools for pager in working)):
        raise ValueError("CPU qualification needs its one CPU payer and original pagers")
    demand = None
    if retained_cache is not None:
        if retained_reader is not None:
            raise ValueError("Mini qualification cannot combine retained sources")
        from .mini_connected_cache_proof import connected_cached_receipt

        demand, _ = connected_cached_receipt(decoder, retained_cache)
    elif retained_reader is None:
        if any(pager.status()["livePages"] for pager in working):
            raise ValueError("CPU qualification cannot run beside live working activity")
    else:
        from .mini_connected_cursor_paging import MiniConnectedCursorReader

        if (type(retained_reader) is not MiniConnectedCursorReader or retained_reader.pagers != working
                or retained_reader.policy is not policy):
            raise ValueError("CPU Resume can only serve the original cursor reader and its exact pagers")
    with bank.pager._lock:
        bank_owners = _require_link_bank_graph(links, bank)
    owners = (*bank_owners, *(owner for host in hosts for owner in host.owners()))
    if (not 1 <= len(owners) <= _MAX_OWNERS or len(set(owners)) != len(owners)
            or any(owner._active_update is not None or owner._publication is None or owner._poisoned for owner in owners)):
        raise ValueError("CPU qualification requires an immutable regional learned closure")
    packed_bytes = sum(sum(owner._sizes.values()) for owner in owners)
    modules = tuple(decoder.named_modules())
    if packed_bytes > _MAX_PACKED_WORK or any(module.training for _, module in modules):
        raise ValueError("CPU qualification exceeds the bounded Mini execution window")
    generations = tuple((name, module) for name, module in modules if isinstance(module, GenerationMetadataOwner))
    layers = {layer: (layer.owner, layer.owner.layout, layer.owner._publication, layer._pager)
        for _, layer in modules if type(layer) is MiniNativeLinear}
    if not layers or not {record[0] for record in layers.values()} <= set(owners):
        raise ValueError("CPU qualification found a foreign or absent Mini linear owner")
    scope = getattr(policy, "_mini_regional_projection", None)
    device_layer_ids = _regional_projection_layers(decoder, layers, scope)
    rotary_modules = tuple((name, module) for name, module in modules if type(module) is RotaryEmbedding)
    rotaries = tuple(module for _, module in rotary_modules)
    if len(rotaries) != sum(len(region.decoder.blocks) for region in decoder.regions):
        raise ValueError("CPU qualification needs its original regional rotary geometry")
    derived = {f"{name}.{field}" for name, _ in rotary_modules for field in ("cos", "sin")}
    controls = tuple((name, id(value), value._version, value.dtype, tuple(value.shape)) for name, value in decoder.named_buffers()
        if name not in derived and not name.rsplit(".", 1)[-1].startswith("_mini_"))
    geometry = tuple((region.identity, region.config.d_model, region.config.vsa_dim,
        region.decoder.config.max_seq_len, region.decoder.config.vocab_size,
        region.decoder.global_workspace.slots, region.decoder.global_workspace.query_chunk_slots,
        tuple((block.attention.query_chunk_tokens, block.attention.key_chunk_tokens) for block in region.decoder.blocks))
        for region in decoder.regions)
    signature = (descriptor, id(links), tuple(id(host) for host in hosts), tuple(decoder.widths), decoder.config.max_seq_len,
        tuple((id(owner), id(getattr(owner, "layout", None)), owner._publication) for owner in owners),
        tuple((id(layer), id(owner), id(layout), id(pager)) for layer, (owner, layout, _seal, pager) in layers.items()),
        tuple((name, id(module), getattr(getattr(type(module), "forward", None), "__code__", None)) for name, module in modules),
        tuple((id(pager), pager.cpu_hot_bytes) for pager in weights),
        tuple((id(pager), pager.resident_budget_bytes, pager.scratch_budget_bytes, pager.device_tile_budget_bytes, pager.page_tokens,
               pager.retained_kv_storage_placement)
              for pager in working), geometry, controls,
        tuple((id(module), module.head_dim, module.max_seq_len, module.max_cached_tokens, module.base) for module in rotaries),
        type(decoder)._forward_bounded.__code__,
        type(decoder)._generation_step_bounded.__code__, type(decoder)._forward_cached_region.__code__, type(decoder).generate.__code__,
        kernel.identity, id(kernel.forward), type(kernel).project.__code__, torch.get_num_threads(), torch.get_num_interop_threads(),
        scope, device_layer_ids, getattr(policy, "_mini_regional_cuda_projection_cohort", None),
        getattr(policy, "_mini_projection_reviewed_kv_drives", None))
    return _Source(signature, policy, layers, generations, rotaries, 4 * decoder._forward_window_bytes(1, 5) + 65536, demand, device_layer_ids)


class _Projection:
    def __init__(self, source, kernel, tested=None):
        self.layers, self.kernel, self.tested = source.layers, kernel, tested
        self.eligible = None if tested is None else frozenset(layer_id for layer_id, _rows in tested)
        self.thread = get_ident()
        self.seen = set()
        self.calls = 0
        self.refused = False
        self.exact = True
        self.closed = False

    def allows(self, layer):
        if self.closed or self.refused or not self.exact or self.thread != get_ident() or (self.eligible is not None and id(layer) not in self.eligible):
            return False
        current = self.layers.get(layer)
        if current is None:
            return False
        owner, layout, publication, pager = current
        return (not layer.training and layer.owner is owner and layer._pager is pager and owner.layout is layout
                and owner._publication is publication and owner._active_update is None and not owner._poisoned and not pager._closed)

    def project(self, layer, source, rows):
        n = len(rows)
        key = id(layer), n
        if not self.allows(layer) or not 1 <= n <= 32 or self.tested is not None and key not in self.tested:
            return None
        _, layout, publication, _ = self.layers[layer]
        if (source.revision != publication.revision or source.projection.layout is not layout
                or n * sum(layout.ranks) * (layout.rows + layout.cols) > _MAX_PROBE_WORK):
            return None
        # The real MiniNativeLinear already admits Python/ABI buffers and
        # owns this exact immutable packed snapshot for the current tile.
        # No Python batch or unrelated accelerator can count as an ABI win.
        inputs = tuple(tuple(row.tolist()) for row in rows)
        try:
            projected = self.kernel.project(layout, source.projection.payload, inputs)
        except (ValueError, TypeError, OverflowError):
            projected = None
        if projected is None:
            self.refused = True
            return None
        self.calls += 1
        if self.tested is None and not _same(tuple(source.projection.forward(row) for row in inputs), projected):
            # F32 outputs can mask a changed F64 ABI bit. Test each actual
            # cold tile before measuring or authorizing any live substitute.
            self.exact = False
            return None
        self.seen.add(key)
        return _bias(projected, source.bias)


@contextmanager
def _projection(mode):
    token = _JOINED.set(mode)
    try:
        yield
    finally:
        mode.closed = True
        _JOINED.reset(token)


@contextmanager
def _private_rotary_tables(rotaries):
    # Rotary's stock cache grows by replacing its two disposable buffers.
    # Borrow any already admitted residue, but never leave a synthetic table
    # in the real decoder, or give just one timing arm a warmer cache.
    originals = tuple((module, module.cos, module.sin) for module in rotaries)
    try:
        yield
    finally:
        for module, cosine, sine in originals:
            if module.cos is not cosine:
                module.cos = cosine
            if module.sin is not sine:
                module.sin = sine


def _decode(decoder, source, ids, cancelled, mode=None, *, route=None, cue=None, workspace=None, stock_acceleration=False):
    _cancel(cancelled)
    frame = GenerationInvocation(source.generations, restored={name: {} for name, _ in source.generations})
    try:
        with frame.activate(), _private_rotary_tables(source.rotaries), torch.no_grad(), \
                acceleration_scope(mode is not None or stock_acceleration):
            with (_projection(mode) if mode is not None else nullcontext()):
                with (route() if route is not None else nullcontext()):
                    forward = decoder(ids, memory_bias=cue, use_global_workspace=workspace)
                return _finish_decode(decoder, ids, cancelled, forward, cue)
    finally:
        frame.close_ultra_activity()


def _finish_decode(decoder, ids, cancelled, forward, cue):
    first = decoder.last_region_activity
    _cancel(cancelled)
    tokens, scores = decoder.generate(ids, memory_bias=cue, max_new_tokens=2, seed=431, use_cache=True, cancelled=cancelled)
    _cancel(cancelled)
    if tokens.shape != (1, ids.shape[1] + 2) or len(scores) != 2:
        raise ValueError("Connected Mini qualification requires the complete two-token native decode window")
    return (tuple(forward[field] for field in ("logits", "hidden", "action_logits")), forward.get("workspace"), first,
        tokens, scores, decoder.last_generation_neural_state, decoder.last_region_activity,
        decoder.last_generation_cache_mode, decoder.last_generation_stop_reason)


def _current_source(decoder, source, kernel, *, retained_cache=None):
    current = _source(decoder, kernel, retained_cache=retained_cache)
    if current.signature != source.signature:
        raise ValueError("Connected Mini CPU probe lost its exact saved owners or controls")
    return current


def _qualify(decoder, source, kernel, cancelled):
    _cancel(cancelled)
    with source.policy.reserve_ram(source.workspace_bytes, "Mini private bounded whole joined CPU decode", _optional_coalesced=True), \
            torch.random.fork_rng(devices=[]):
        ids = torch.tensor([[3, 7, 19]], dtype=torch.long, device="cpu")
        rng = torch.get_rng_state()
        expected = _decode(decoder, source, ids, cancelled)
        warm = _Projection(_current_source(decoder, source, kernel), kernel)
        candidate = _decode(decoder, source, ids, cancelled, warm)
        _current_source(decoder, source, kernel)
        exact = warm.exact and _same_decode_values(expected, candidate) and torch.equal(torch.get_rng_state(), rng)
        tested = frozenset(warm.seen)
        if not exact or not tested or warm.refused:
            return _Decision(source.signature, {"status": "not-exact" if not exact else "abi-refused", "exact": exact,
                "nativeBatches": warm.calls, "referenceSeconds": (), "candidateSeconds": ()}, frozenset())

        timings = {False: [], True: []}
        native_calls = warm.calls
        for order in ((False, True), (True, False)):
            for enabled in order:
                _cancel(cancelled)
                start = perf_counter()
                # The candidate pays the real per-operation activation check
                # plus all original tile and decode/pager work in its timer.
                mode = _Projection(_current_source(decoder, source, kernel), kernel, tested) if enabled else None
                result = _decode(decoder, source, ids, cancelled, mode)
                timings[enabled].append(perf_counter() - start)
                _current_source(decoder, source, kernel)
                exact = exact and _same_decode_values(expected, result) and torch.equal(torch.get_rng_state(), rng)
                if mode is not None:
                    exact = exact and mode.calls > 0 and not mode.refused
                    native_calls += mode.calls
        enabled = exact and all(0 < new < .95 * old for old, new in zip(timings[False], timings[True], strict=True))
        status = "verified-candidate" if enabled else "stock-faster" if exact else "not-exact"
        return _Decision(source.signature, {"status": status, "exact": exact, "nativeBatches": native_calls,
            "referenceSeconds": tuple(timings[False]), "candidateSeconds": tuple(timings[True])}, tested if enabled else frozenset())


def _runtime_decision(decoder, source, kernel, cancelled):
    prior = _RUNTIME.get(decoder)
    grant = None
    if prior is not None:
        status = prior.report["status"]
        if status == "resource-refused":
            if len(_RUNTIME_ATTEMPTS.get(decoder, ())) >= _MAX_RUNTIME_ATTEMPTS:
                return prior, True
            grant = _selected_ram_epoch(decoder)
            if not _retry_after_ram_review(decoder, _RUNTIME_RAM_REFUSAL.get(decoder), grant):
                return prior, True
        elif prior.signature == source.signature:
            _RUNTIME_PENDING_SOURCE.pop(decoder, None)
            return prior, True
        else:
            # The old tested tile set cannot survive a changed joined source.
            stale = _Decision(prior.signature, {"status": "source-changed"}, frozenset())
            if status not in ("verified-candidate", "source-changed"):
                return stale, True  # A completed refusal is not a new probe grant.
            _RUNTIME[decoder] = stale
            if not _stable_new_runtime_source(decoder, source.signature):
                return stale, True
    grant = grant if grant is not None else _selected_ram_epoch(decoder)
    _cancel(cancelled)
    if not _claim_runtime_attempt(decoder, source.signature, grant):
        return _Decision(source.signature, {"status": "stock-only"}, frozenset()), True
    try:
        decision = _qualify(decoder, source, kernel, cancelled)
    except NeuralStateResourcePause as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        _remember_runtime_ram_refusal(decoder, grant, error)
        decision = _Decision(source.signature, {"status": "resource-refused"}, frozenset())
    else:
        _RUNTIME_RAM_REFUSAL.pop(decoder, None)
    _RUNTIME[decoder] = decision
    return decision, False


@dataclass(frozen=True)
class _ResumeProjection:
    decoder: MiniConnectedDecoder
    source: _Source
    kernel: _MiniCpuKernel
    decision: _Decision

    @contextmanager
    def execution(self, decoder, reader):
        """Borrow the proved tiles without probing again or touching restored pages."""
        if (decoder is not self.decoder or reader is None or not acceleration_enabled() or _JOINED.get() is not None
                or current_generation_invocation() is not None):
            yield
            return
        try:
            current = _source(decoder, self.kernel, retained_reader=reader)
        except (ValueError, TypeError, OverflowError):
            current = None
        if (current is None or current.signature != self.source.signature or current.policy is not self.source.policy):
            yield
            return
        mode = _Projection(current, self.kernel, self.decision.tested)
        with _projection(mode):
            try:
                yield
            finally:
                if mode.refused and _RUNTIME.get(decoder) is self.decision:
                    _RUNTIME[decoder] = _Decision(current.signature,
                        {**self.decision.report, "status": "abi-refused"}, frozenset())


def prepare_mini_connected_cpu_resume(decoder, payer, *, cancelled):
    """Called only after the Store verifies the selected binding, before loading KV pages."""
    if (not acceleration_enabled() or _JOINED.get() is not None or current_generation_invocation() is not None
            or type(decoder) is not MiniConnectedDecoder):
        return None
    _cancel(cancelled)
    kernel = installed_mini_cpu_kernel()
    if type(kernel) is not _MiniCpuKernel:
        return None
    try:
        source = _source(decoder, kernel)
        if source.policy is not payer:
            return None
        decision, _ = _runtime_decision(decoder, source, kernel, cancelled)
    except NeuralStateResourcePause as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        return None
    except (ValueError, TypeError, OverflowError):
        return None
    _cancel(cancelled)
    if decision.signature == source.signature and decision.tested:
        return _ResumeProjection(decoder, source, kernel, decision)
    return None


@contextmanager
def mini_connected_cpu_execution(decoder, *, cancelled=None):
    """Worker's quiescent exact-owner Chat scope; no mutable checkpoint data.

    Off is untouched. Stop during qualification is InterruptedError and all
    private probes retire before the real request may enter. A positive plan
    is process-local and only covers tested tile shapes on these live owners.
    """
    if not acceleration_enabled():
        yield {"status": "off"}
        return
    _cancel(cancelled)
    if _JOINED.get() is not None or current_generation_invocation() is not None or type(decoder) is not MiniConnectedDecoder:
        yield {"status": "stock-only"}
        return
    kernel = installed_mini_cpu_kernel()
    if type(kernel) is not _MiniCpuKernel:
        yield {"status": "abi-unavailable"}
        return
    source = None
    try:
        source = _source(decoder, kernel)
        decision, reused = _runtime_decision(decoder, source, kernel, cancelled)
        report = {**decision.report, "qualificationReused": reused}
        mode = _Projection(source, kernel, decision.tested) if decision.tested else None
    except NeuralStateResourcePause as error:
        if getattr(error, "retirement_owner", None) is not None:
            raise
        _RUNTIME_PENDING_SOURCE.pop(decoder, None)
        report, mode = {"status": "resource-refused"}, None
    except (ValueError, TypeError, OverflowError):
        _RUNTIME_PENDING_SOURCE.pop(decoder, None)
        report, mode = {"status": "stock-only"}, None
    _cancel(cancelled)
    from .mini_connected_cuda_acceleration import mini_connected_cuda_execution
    from .mini_connected_metal_acceleration import mini_connected_metal_execution
    from .mini_optional_acceleration import mini_connected_optional_execution
    from .mini_vulkan_acceleration import mini_connected_vulkan_execution
    with ExitStack() as device_scopes:
        if source is not None:
            metal = device_scopes.enter_context(mini_connected_metal_execution(decoder, source, kernel, cancelled=cancelled))
            cuda = device_scopes.enter_context(mini_connected_cuda_execution(decoder, source, kernel, cancelled=cancelled))
            optional = device_scopes.enter_context(mini_connected_optional_execution(decoder, source, kernel, cancelled=cancelled))
            vulkan = device_scopes.enter_context(mini_connected_vulkan_execution(decoder, source, kernel, cancelled=cancelled))
            if metal is not None:
                report["metal"] = metal
            if cuda is not None:
                report["cuda"] = cuda
            if optional is not None:
                report["accelerator"] = optional
            if vulkan is not None:
                report["vulkan"] = vulkan
        with (_projection(mode) if mode is not None else nullcontext()):
            try:
                yield report
            finally:
                if mode is not None and mode.refused:
                    _RUNTIME[decoder] = _Decision(source.signature, {**decision.report, "status": "abi-refused"}, frozenset())
