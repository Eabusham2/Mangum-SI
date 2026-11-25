"""Activity-only fresh boundaries over the existing native storage families.

No model, learned source, history ledger or backup is replaced here. Basic
joins its actual Root beforeimages; Ultra uses its existing activity/writer
slices, then releases the writer before the canonical complete checkpoint.
"""
from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import json

import torch


def native_fresh_attention(method):
    @wraps(method)
    def invoke(brain, *args, **kwargs):
        from .basic_learning import basic_operation_scope
        from .ultra_app_activity import native_activity_scope
        with native_activity_scope(brain):
            operation_id = args[0] if args else kwargs.get("operation_id")
            existing = getattr(brain, "fresh_attention_boundary", None)
            if existing is not None and existing.get("operationId") == operation_id:
                # A receipt-only idempotent read must not manufacture another
                # unsaved Basic Root merely to confirm its previous save.
                return method(brain, *args, **kwargs)
            with basic_operation_scope(brain):
                return method(brain, *args, **kwargs)
    return invoke


def substrate_content_checksum(brain):
    """Hash actual learned substrate content, excluding disposable activity."""
    from .basic_substrate import BasicNeuralSubstrate, require_basic_substrate
    memory = brain.memory
    if type(memory) is BasicNeuralSubstrate:
        from .basic_parameter_accounting import basic_parameter_checksum
        require_basic_substrate(memory)
        memory._require_sealed_metadata()
        amount = 65536 + len(memory.neurons) * 1024 + len(memory.synapses) * 1024 + len(memory.assemblies) * 2048
        with brain.resource_policy.reserve_ram(amount, "Basic fresh-attention content proof"):
            data = memory._metadata_data()
            for field in ("attentionEpoch", "legacyRawActive", "activeNeuronIds", "recalledAssemblyIds", "eligibleSynapseIds"):
                data.pop(field)
            packed = basic_parameter_checksum((memory._module_root,))
            digest = hashlib.sha256(b"omni-basic-substrate-attention-content-v1\0")
            for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(data):
                digest.update(part.encode("utf-8"))
            digest.update((packed or "no-allocated-learned-owners").encode("ascii"))
            return digest.hexdigest()
    if getattr(memory, "_ultra_native_substrate", False):
        from .ultra_native_fingerprint import ultra_native_checksum
        return ultra_native_checksum((memory,), reserve=brain._reserve_core_diagnostic_state)
    return str((memory.persistence_manifest or {}).get("contentSha256", ""))


@contextmanager
def _ultra_writer(brain):
    with ExitStack() as stack:
        if getattr(brain.config, "hardware_tier", None) == "ultra-workstation":
            from .ultra_native_factory import UltraRegistryDomain
            from .ultra_connected_ownership import UltraCompositeDomain
            domain = brain.decoder.__dict__.get("_ultra_native_registry_domain")
            if type(domain) not in (UltraRegistryDomain, UltraCompositeDomain):
                raise RuntimeError("Ultra attention clearing requires its actual native execution domain")
            stack.enter_context(domain.execution_write(kind="learning"))
        yield


def clear_neural_attention_activity(brain, epoch):
    """Clear real active substrate/liquid/LIF DATA, never learned contacts."""
    from .basic_learning import basic_domain_for_brain
    basic = basic_domain_for_brain(brain)
    connected = getattr(brain, "_connected_regions", None)
    memories = [brain.memory]
    if connected is not None:
        memories.extend(memory for _name, memory in connected.iter_memories())
    # These owners contain only derived recall frontiers/temporary pages, not
    # learned records or the append-only visible conversation ledger.
    for memory in memories:
        memory.release_paged_recall_scratch()
    if basic is not None:
        from .basic_learning import require_basic_learning_step
        step = require_basic_learning_step(basic._learning_step)
        step.require_compute_entry(next(iter(step.owners.values())))
        snapshot = step.snapshot
        if snapshot._router is None:
            raise RuntimeError("Basic fresh attention requires its original router beforeimage")
        # The existing memory mutator seals only changed attention metadata in
        # the same Root, with its original OLD retained through brain.save().
        result = brain.memory.clear_attention_activity(epoch)
        snapshot._router.clear_attention_activity(step)
        if snapshot._regional_activity is not None:
            snapshot._regional_activity.clear_attention_activity(step)
        if connected is not None:
            for _name, memory in connected.iter_memories():
                memory.clear_attention_activity(epoch)
        brain.liquid_state.zero_()
        return result
    with _ultra_writer(brain):
        result = brain.memory.clear_attention_activity(epoch)
        brain.liquid_state.zero_()
        brain.router.reset_activity()
        if connected is not None:
            if getattr(brain.config, "hardware_tier", None) == "ultra-workstation":
                connected._clear_under_writer(epoch)
            else:
                connected.clear_attention(epoch)
        return result


__all__ = ["native_fresh_attention", "substrate_content_checksum", "clear_neural_attention_activity"]
