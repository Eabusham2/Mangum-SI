"""Format-9 source/RCC adapter for Best Work's existing exact wave proof."""
import torch

from .cached_whole_operation_native import NativeCachedWholeOperationOps
from .decoder_execution_native import NativeDecoderExecutionOps, _tensor_guard
from .mini_linear_acceleration import _selected_ram_epoch
from .whole_path_execution import digest


class MiniBestWorkHost(NativeDecoderExecutionOps):
    cuda_lanes = None

    def _budgets(self):
        selected = _selected_ram_epoch(self.brain.decoder)
        reading = self.brain.resource_policy.status()
        limit = reading.get("systemRamBudgetBytes")
        if (selected is None or selected[0] != self.brain.brain_id or reading.get("ramAdmissionVerified") is not True
                or type(limit) is not int or not 0 < limit <= selected[4]):
            raise ValueError("Mini Best Work needs its current reviewed CPU RAM envelope")
        return [{"deviceId": "ram:system", "memoryGroupId": "ram:system", "kind": "ram", "enabled": True,
            "ceilingBytes": limit, "selection": selected, "autoIncrease": False},
            *(self.cuda_lanes.budgets() if self.cuda_lanes is not None else ())]

    def topology_sha(self):
        return digest(["mini-format-9-owned-cpu", self._budgets()[0]["selection"], torch.get_num_threads(),
                       None if self.cuda_lanes is None else self.cuda_lanes.identity])

    def _observed_device_budget(self, name, reading):
        if name != "cpu":
            return None if self.cuda_lanes is None else self.cuda_lanes.observe(name, reading)
        return {"deviceId": "ram:system", "enabled": True,
            "capacityMeasured": reading.get("ramAdmissionVerified") is True,
            "allocatedBytes": reading.get("admissionResidentMemoryBytes")}

    def counters(self):
        reading = super().counters()
        for region in self.brain.decoder.regions:
            for key, value in region.decoder.native_core_pager.execution_counters().items():
                reading[key] += value
        return reading


class MiniBestWorkOps(NativeCachedWholeOperationOps):
    def _closure(self):
        from .mini_connected_adoption import _Mount
        from .mini_connected_decoder import MiniConnectedDecoder, _REGIONAL_HOSTS, require_mini_connected_hosts
        from .mini_connected_links import _BANKS, _require_link_bank_graph
        from .mini_connected_memory import MiniConnectedMemory
        from .model import RotaryEmbedding
        from .trusted_backend_extensions import current_backend_fingerprint

        brain, decoder = self.brain, self.brain.decoder
        mount = getattr(brain, "_mini_connected_mount", None)
        if (type(decoder) is not MiniConnectedDecoder or type(mount) is not _Mount or mount.retiring
                or mount.checkpoint.decoder is not decoder or mount.request.worker.brains.get(brain.brain_id) is not brain
                or mount.request.plan.policy is not brain.resource_policy or brain.device.type != "cpu"
                or getattr(brain, "_native_execution_restore_required", False)
                or brain.__dict__.get("unlearningSourceFence") is not None or current_backend_fingerprint() is not None
                or any(getattr(torch.nn.modules.module, name, {}) for name in
                    ("_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks", "_global_backward_pre_hooks"))):
            raise ValueError("Mini Best Work needs the original unextended format-9 Worker mount")
        mount.require_owner()
        memory = decoder.mini_memory
        if type(memory) is not MiniConnectedMemory or memory._policy is not brain.resource_policy:
            raise ValueError("Mini Best Work has another regional memory owner")
        memory._require()
        issued = _REGIONAL_HOSTS.get(decoder)
        if issued is None:
            raise ValueError("Mini Best Work decoder is not an issued regional graph")
        descriptor, links, _hosts = issued
        hosts = require_mini_connected_hosts(decoder, links, {"sha256": descriptor})
        bank = _BANKS.get(links)
        pager = decoder._working_pager()
        if (bank is None or bank.pager is not brain.core_pager or pager is not brain.working_attention_pager
                or pager.resource_policy is not brain.resource_policy or pager.compute_device.type != "cpu"
                or pager._retained_context_pools or pager._closed or pager._closing):
            raise ValueError("Mini Best Work needs the actual joint CPU working pager")
        with bank.pager._lock:
            root = tuple(_require_link_bank_graph(links, bank))
        owners = tuple((bank.pager, owner) for owner in root) + tuple(
            (host.memory.pager, owner) for host in hosts for owner in host.owners())
        if not 0 < len(owners) <= 4096:
            raise ValueError("Mini Best Work proof exceeds its bounded exact owner census")
        modules = tuple(decoder.named_modules())
        if (tuple(decoder.parameters()) or any(module.training or any(getattr(module, name, {}) for name in
                ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"))
                or any(name in vars(module) for name in ("forward", "forward_cached", "_forward_bounded", "condition",
                    "_ensure_cache", "_generation_step_bounded", "_generation_signature", "_apply_experts"))
                for _, module in modules)):
            raise ValueError("Mini Best Work cannot replay unknown code or a live callback")
        return {"mount": mount, "regions": tuple((str(i), region) for i, region in enumerate(decoder.regions)),
            "modules": modules, "issued": issued, "memory": memory, "owners": owners,
            "rotaries": tuple(module for _, module in modules if type(module) is RotaryEmbedding)}

    def _scope(self, closure):
        # The executor already owns the bounded comparison metadata. The
        # packed/read views acquire their own admitted leases per real wave.
        return None

    def _state(self, closure, scope, session):
        current = self._closure()
        if (current["mount"] is not closure["mount"] or current["issued"] is not closure["issued"]
                or current["memory"] is not closure["memory"] or current["modules"] != closure["modules"]
                or current["owners"] != closure["owners"]):
            raise RuntimeError("Mini Best Work lost its current format-9 closure")
        policy, versions, packed, controls = self.brain.resource_policy, {}, [], []
        owned = {id(owner) for _, owner in closure["owners"]}
        for pager, owner in closure["owners"]:
            record, publication = pager._owners.get(owner), owner._publication
            if (pager._closed or pager.shared_resource_policy is not policy or record is None or not record.loaded
                    or record.device is not None or owner._active_update is not None or owner._poisoned or publication is None):
                raise ValueError("Mini Best Work cannot compare an unsettled original factor")
            name = str(id(pager)) + ":" + record.name
            versions[name] = publication.revision
            packed.append([name, id(owner), id(publication), publication.digests])
        for path, module in closure["modules"]:
            if id(module) in owned:
                continue
            buffers = [[name, _tensor_guard(value)] for name, value in module._buffers.items() if isinstance(value, torch.Tensor)]
            controls.append([path, type(module).__module__, type(module).__name__, id(module), buffers])
        for member in closure["memory"]._members:
            if member.memory._pending is not None:
                raise ValueError("Mini Best Work cannot replay a tentative recall graph")
            name = "recall:" + member.identity.region_id
            versions[name] = member.memory.state_revision
            controls.append([name, member.memory.neurons.graph_revision, member.config.working_memory_slots,
                id(member.region._recall), member.config.to_dict()])
        binding = digest([closure["mount"].root_sha256, self.brain.decoder.config.to_dict(), packed, controls, versions])
        return {"kind": "live-owner-epochs", "bindingSha256": binding,
            "ownerSessionId": session, "complete": True, "ownerVersions": versions}

    def ready(self, closure, requests):
        from .generation_forward import NativeForwardRequest, _NATIVE_FORWARD_RUN
        from .model import RotaryEmbedding

        # Don't let two workers grow a shared RoPE table or call an uncached
        # full-forward hook. Stock owner work may warm a later frontier.
        if any(type(request) is not NativeForwardRequest or getattr(request.run, "__func__", None) is not _NATIVE_FORWARD_RUN
                or not request.use_cache or request.window.ndim != 2 or request.window.shape[0] != 1
                or request.window.dtype != torch.long for request in requests):
            return False
        end = max(request.window.shape[1] for request in requests)
        return bool(closure["rotaries"]) and all(type(rotary) is RotaryEmbedding
            and min(end, rotary.max_cached_tokens) <= rotary.cached_seq_len
            and rotary.cos.device.type == rotary.sin.device.type == "cpu"
            and rotary.cos.shape == rotary.sin.shape for rotary in closure["rotaries"])

    def _cache_nodes(self, decoder, cache, prefix="decoder"):
        from .mini_connected_decoder import MiniConnectedDecoder
        if type(decoder) is not MiniConnectedDecoder or self._kind(cache) != "connected":
            raise ValueError("Mini Best Work requires its exact format-9 retained cache")
        count = len(decoder.regions)
        if (not count == len(cache.workspace) == len(cache.attention) == len(cache.temporal) == len(cache.hidden_sum) == len(cache.nested)
                or any(node is not None for node in cache.nested)
                or any(type(state) is not tuple or len(state) != 3 or any(not isinstance(value, torch.Tensor) for value in state)
                    for state in cache.temporal)):
            raise ValueError("Mini Best Work cache lost its original regions or temporal state")
        yield prefix, decoder, cache
