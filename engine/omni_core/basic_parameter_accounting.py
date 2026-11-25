"""Counts and bounded raw-byte fingerprints for actual Basic owners.

These are diagnostics, not a Source, learning or restore issuer. They never
decode a weight matrix or count shared scales as additional parameters.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack

import torch

from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain, require_basic_host_ready
from .basic_packed_owner import BasicPackedOwner, BasicSourceIntegrityError, _Fence


def basic_module_owners(roots):
    roots = tuple(roots)
    found = {}
    for root in roots:
        if not isinstance(root, torch.nn.Module):
            raise TypeError("parameter diagnostics require actual module roots")
        for module in root.modules():
            if type(module) is BasicPackedOwner:
                found[id(module)] = module
    if not found:
        return None
    domains = {_OWNER_DOMAINS.get(owner) for owner in found.values()}
    if None in domains or len(domains) != 1:
        raise BasicSourceIntegrityError("Basic parameter diagnostics crossed original owner domains")
    domain = require_basic_domain(next(iter(domains)))
    require_basic_host_ready(domain)
    actual = domain._inventory()
    nodes = set(domain._nodes.values())
    if any(root not in nodes for root in roots):
        raise BasicSourceIntegrityError("Basic diagnostic root is outside its registered module forest")
    for root in roots:
        for module in root.modules():
            if any(value is not None for value in module._parameters.values()):
                raise BasicSourceIntegrityError("Basic diagnostics cannot omit a floating learned parameter")
    selected = tuple((name, owner) for name, owner in actual if id(owner) in found)
    if len(selected) != len(found):
        raise BasicSourceIntegrityError("Basic diagnostics lost a registered canonical owner")
    return domain, selected


def basic_parameter_checksum(roots, *, include_memory=False, reserve=None):
    selection = basic_module_owners(roots)
    if selection is None:
        return None
    domain, owners = selection
    if include_memory:
        from .basic_substrate import basic_substrate_owners
        wanted = {id(owner) for _name, owner in owners}
        wanted.update(id(owner) for _name, owner in basic_substrate_owners(domain))
        owners = tuple((name, owner) for name, owner in domain._inventory() if id(owner) in wanted)
    # Pin original CPU storage before the optional diagnostic admission can
    # reclaim anything. Raw streaming uses the prepaid per-owner <=64KiB
    # window, not a decoded or full-sized clone.
    with ExitStack() as held:
        original = tuple((name, owner, owner._metadata(), owner._canonical_state) for name, owner in owners)
        pins = []
        for name, owner, _metadata, _state in original:
            if owner._closed or owner._active_source is not None or owner._active_update is not None:
                raise RuntimeError("Basic parameter checksum requires quiescent original owners")
            pin = domain.pager.pin_cpu_source(owner, expected_name=name, expected_policy=domain.policy)
            held.callback(pin.close)
            pins.append(pin)
        fence = _Fence(tuple(value for _name, owner in owners for _key, value in owner._canonical()))
        fence.enter()
        held.callback(fence.close)
        if reserve is not None:
            reserve(65536)
        current = dict(domain._inventory())
        digest = hashlib.sha256(b"omni-basic-parameter-checksum-v1\0")
        for (name, owner, before, state), pin in zip(original, pins):
            # Match the pager's existing lock order; diagnostics must not
            # deadlock a pager visit by taking the owner lock first.
            with domain.pager._lock, owner._claim_lock:
                pin.require()
                if current.get(name) is not owner or owner._metadata() != before or owner._canonical_state is not state:
                    raise BasicSourceIntegrityError("Basic diagnostic admission changed its original parameter source")
                raw = owner._digests()
                pin.require()
                if owner._metadata() != before or owner._canonical_state is not state or raw != state[1]:
                    raise BasicSourceIntegrityError("Basic parameter bytes changed outside their actual publication")
                address = json.dumps([name, owner.layout.rows, owner.layout.columns, owner.layout.bias],
                    separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                digest.update(len(address).to_bytes(8, "little")); digest.update(address)
                for key, checksum in raw:
                    encoded = key.encode("utf-8")
                    digest.update(len(encoded).to_bytes(8, "little")); digest.update(encoded); digest.update(checksum)
        return digest.hexdigest()


def basic_parameter_accounting(brain):
    from .basic_learning import basic_domain_for_brain
    domain = basic_domain_for_brain(brain)
    if domain is None:
        return None
    from .basic_connected_memory import basic_connected_memory_collection
    if basic_connected_memory_collection(domain) is not None:
        return _connected_parameter_accounting(brain, domain)
    from .basic_substrate import basic_substrate_for_domain, basic_substrate_record
    memory = basic_substrate_for_domain(domain)
    if memory is not brain.memory:
        raise BasicSourceIntegrityError("Basic accounting cannot substitute another memory owner")
    _domain, core = basic_module_owners(brain._trainable_modules())
    record = basic_substrate_record(domain)
    core_parameters = sum(owner.layout.logical_parameters for _name, owner in core)
    core_bytes = sum(owner.layout.payload_bytes for _name, owner in core)
    vector_counts = memory.neuron_vectors.parameter_accounting()
    vector_parameters = vector_counts["logicalParameters"]
    active_edges = len(memory.synapses)
    all_owners = domain._inventory()
    vector_names = {item["name"] for item in record["owners"] if item["role"] == "vector"}
    vector_bytes = sum(owner.layout.payload_bytes for name, owner in all_owners if name in vector_names)
    edge_bytes = record["learnedPayloadBytes"] - vector_bytes
    structural = record["topologyBytes"]
    total_bytes = core_bytes + vector_bytes + edge_bytes
    return {
        "mutableDenseParameters": core_parameters, "floatingTrainableParameters": 0,
        "packedTernaryParameters": core_parameters, "substrateVectorParameters": vector_parameters,
        "substrateDynamicSparseSynapses": active_edges, "dynamicSparseSynapses": active_edges,
        "totalNeuralParameters": core_parameters + vector_parameters + active_edges,
        "nativeRepeatedConnections": 0, "substrateBaseVectorParameters": vector_counts["baseContacts"],
        "substrateRepeatedVectorContacts": 0, "corePackedLearnedStateBytes": core_bytes,
        "corePackedStructuralStateBytes": 0, "substrateVectorLearnedStateBytes": vector_bytes,
        "substrateVectorStructuralStateBytes": structural,
        "substrateVectorAllocatedStateBytes": vector_bytes, "substrateVectorRowEnvelopeBytes": 0,
        "substrateSynapseLearnedStateBytes": edge_bytes,
        "packedLearnedStateBytes": total_bytes, "packedStructuralStateBytes": structural,
        "packedAllocatedStateBytes": total_bytes + structural, "connectionStateBytes": 0,
        "basicSharedScaleBytes": sum(sum(spec.scale_bytes for spec in
            ((owner.layout.weights,) if owner.layout.bias_stream is None else (owner.layout.weights, owner.layout.bias_stream)))
            for _name, owner in all_owners),
        "basicAllocatedNeuralParameters": sum(owner.layout.logical_parameters for _name, owner in all_owners),
        "packedByteAccountingScope": "actual-basic-code-and-shared-scale-streams-plus-memory-structure-excluding-host-overhead",
        "countingRule": "unique cortical trits plus allocated vector entries and active sparse memory contacts; aliases, scales and activity are not extra parameters; allocated edge padding is reported separately",
    }


def _connected_parameter_accounting(brain, domain):
    """All actual retained memories, not a new aggregate/estimated model."""
    from .basic_connected_memory import basic_connected_memory_roots
    from .basic_substrate import basic_substrate_for_domain
    if basic_substrate_for_domain(domain) is not brain.memory:
        raise BasicSourceIntegrityError("Connected Basic accounting replaced its actual root memory")
    roots = (brain.decoder, brain.memory_bridge, brain.idea_adapter, brain.router, brain.liquid, brain.modalities)
    selected, module_owners = basic_module_owners(roots)
    if selected is not domain:
        raise BasicSourceIntegrityError("Connected Basic accounting crossed its original domain")
    memories = basic_connected_memory_roots(domain)
    memory_ids, memory_names, seen_memories = set(), set(), set()
    vector_parameters = base_contacts = active_edges = vector_bytes = edge_bytes = structural = 0
    for _path, memory in memories:
        if id(memory) in seen_memories:
            raise BasicSourceIntegrityError("Connected Basic accounting aliases a retained plain memory")
        seen_memories.add(id(memory))
        memory._require_sealed_metadata()
        record = memory._record()
        vectors = memory.neuron_vectors.parameter_accounting()
        vector_parameters += vectors["logicalParameters"]
        base_contacts += vectors["baseContacts"]
        active_edges += len(memory.synapses)
        vector_names = {item["name"] for item in record["owners"] if item["role"] == "vector"}
        payload = 0
        for owner in memory._ordered_owners():
            if id(owner) in memory_ids or owner.owner_id in memory_names:
                raise BasicSourceIntegrityError("Connected Basic memories duplicate canonical owner storage")
            memory_ids.add(id(owner)); memory_names.add(owner.owner_id)
            payload += owner.layout.payload_bytes
            if owner.owner_id in vector_names:
                vector_bytes += owner.layout.payload_bytes
            else:
                edge_bytes += owner.layout.payload_bytes
        if payload != record["learnedPayloadBytes"]:
            raise BasicSourceIntegrityError("Connected Basic memory count differs from its actual allocated streams")
        structural += record["topologyBytes"]
    actual = domain._inventory()
    owned = {id(owner) for _name, owner in actual}
    core = tuple((name, owner) for name, owner in actual if id(owner) not in memory_ids)
    if (not memory_ids <= owned or {id(owner) for _name, owner in module_owners} - memory_ids
            != {id(owner) for _name, owner in core}):
        raise BasicSourceIntegrityError("Connected Basic accounting omits a real cortical or memory owner")
    core_parameters = sum(owner.layout.logical_parameters for _name, owner in core)
    core_bytes = sum(owner.layout.payload_bytes for _name, owner in core)
    total_bytes = core_bytes + vector_bytes + edge_bytes
    return {
        "mutableDenseParameters": core_parameters, "floatingTrainableParameters": 0,
        "packedTernaryParameters": core_parameters, "substrateVectorParameters": vector_parameters,
        "substrateDynamicSparseSynapses": active_edges, "dynamicSparseSynapses": active_edges,
        "totalNeuralParameters": core_parameters + vector_parameters + active_edges,
        "nativeRepeatedConnections": 0, "substrateBaseVectorParameters": base_contacts,
        "substrateRepeatedVectorContacts": 0, "corePackedLearnedStateBytes": core_bytes,
        "corePackedStructuralStateBytes": 0, "substrateVectorLearnedStateBytes": vector_bytes,
        "substrateVectorStructuralStateBytes": structural, "substrateVectorAllocatedStateBytes": vector_bytes,
        "substrateVectorRowEnvelopeBytes": 0, "substrateSynapseLearnedStateBytes": edge_bytes,
        "packedLearnedStateBytes": total_bytes, "packedStructuralStateBytes": structural,
        "packedAllocatedStateBytes": total_bytes + structural, "connectionStateBytes": 0,
        "basicSharedScaleBytes": sum(sum(spec.scale_bytes for spec in
            ((owner.layout.weights,) if owner.layout.bias_stream is None else (owner.layout.weights, owner.layout.bias_stream)))
            for _name, owner in actual),
        "basicAllocatedNeuralParameters": sum(owner.layout.logical_parameters for _name, owner in actual),
        "packedByteAccountingScope": "actual-basic-code-and-shared-scale-streams-plus-all-retained-memory-structure-excluding-host-overhead",
        "countingRule": "unique cortical trits plus allocated vector entries and active sparse memory contacts across all retained regions; aliases, scales and activity are not extra parameters; allocated edge padding is reported separately",
    }


def basic_training_reservation_totals(owner_count, logical, payload, groups):
    """Pure byte arithmetic DATA; neither an owner nor a resource grant."""
    if any(type(value) is not int or not 0 <= value <= (1 << 53) - 1
            for value in (owner_count, logical, payload, groups)) or owner_count < 1:
        raise ValueError("Basic reservation totals need exact nonnegative safe counts")
    control, journal = 1048576 + owner_count * 16384, 1048576 + logical * 12 + payload * 2
    union = owner_count * 65536 + groups * (1024 + 5 * 27)
    result = {"ownerCount": owner_count, "logicalTrits": logical, "canonicalPayloadBytes": payload,
        "logicalGroups": groups, "stepControlRamBytes": control, "ramFirstJournalBytes": journal,
        "boundedJournalRamBytes": 524288, "selectedDriveJournalBytes": journal,
        "simultaneousUnionStagingBytes": union, "rootBeforeimageControlRamBytes": 262144 + owner_count * 16384,
        "ramFirstNativeUpdateBytes": control + journal + union}
    if any(value > (1 << 53) - 1 for value in result.values()):
        raise ValueError("Basic reservation totals exceed exact safe byte arithmetic")
    return result


def basic_learning_reservation_costs(owners):
    """Exact current reservation formulas over actual private packed owners.

    The whole derivative database is transient F32 activity, NOT a learned
    floating master. Commit prepares all affected owners before any apply;
    every union/control promise is consequently simultaneous, not max(owner).
    Canonical payload is reported but never recharged as resident scratch.
    """
    from .basic_packed_owner import _OWNERS
    from .basic_group_update import basic_group_update_scratch_bytes
    owners = tuple(owners)
    if (not owners or len({id(owner) for _name, owner in owners}) != len(owners)
            or any(type(owner) is not BasicPackedOwner or owner not in _OWNERS for _name, owner in owners)):
        raise TypeError("Basic training costs need their actual unique canonical owner inventory")
    count = len(owners)
    logical = sum(owner.layout.logical_parameters for _name, owner in owners)
    payload = sum(owner.layout.payload_bytes for _name, owner in owners)
    groups = sum(owner.layout.weights.groups + (0 if owner.layout.bias_stream is None else owner.layout.bias_stream.groups)
        for _name, owner in owners)
    union = sum(basic_group_update_scratch_bytes(owner.layout.weights.groups
        + (0 if owner.layout.bias_stream is None else owner.layout.bias_stream.groups)) for _name, owner in owners)
    result = basic_training_reservation_totals(count, logical, payload, groups)
    if result["simultaneousUnionStagingBytes"] != union:
        raise BasicSourceIntegrityError("Basic resource totals differ from actual group-union reservations")
    return result


def basic_training_resource_costs(brain):
    """Incremental next-step DATA, not prospective fresh-core/RSS authority."""
    from .basic_learning import (basic_domain_for_brain, require_basic_learning_step,
        basic_learning_growth_resource_leases)
    from .basic_batch_snapshot import require_basic_batch_snapshot
    from .offload import _PolicyResourceLease
    from .shared_resource_ledger import SharedAllocationLease
    from .basic_packed_owner import _safe_bytes
    domain = basic_domain_for_brain(brain)
    if domain is None: return None
    owners = domain._inventory()
    costs = basic_learning_reservation_costs(owners)
    step, snapshot = domain._learning_step, domain._batch_snapshot
    from .basic_host_phase import _BY_BRAIN as hosts, require_basic_host_phase
    host = hosts.get(brain)
    if host is not None: require_basic_host_phase(host, domain)
    if step is not None:
        require_basic_learning_step(step)
        if step.snapshot is not snapshot or step.policy is not domain.policy:
            raise BasicSourceIntegrityError("Basic resource plan borrowed another actual live Step")
    extra_control, extra_journal = ((), ()) if step is None else basic_learning_growth_resource_leases(step)
    if snapshot is not None: require_basic_batch_snapshot(snapshot, domain)
    ledger = domain.policy.shared_ledger
    def held_bytes(lease, database):
        # Observe the actual private receiver AND its original ledger row.
        # In-place growth may need more than a pre-growth journal promise;
        # a non-None wrapper is not proof that the larger amount is held.
        if lease is None: return 0
        if (type(lease) is not _PolicyResourceLease or type(lease._lease) is not SharedAllocationLease
                or lease._lease.ledger is not ledger or lease._lease.kind != "ram"):
            raise BasicSourceIntegrityError("Basic planner encountered a foreign actual RAM receiver")
        row = database.execute("SELECT bytes,owner,kind,pid,session FROM leases WHERE token=?", (lease._lease.token,)).fetchone()
        if (row is None or row[1] != domain.policy.shared_resource_owner_id or row[2] != "ram"
                or row[3] != ledger.pid or row[4] != ledger.session or type(row[0]) is not int or row[0] < 0):
            raise BasicSourceIntegrityError("Basic planner lost the original held RAM row/owner")
        return row[0]
    with ledger._transaction() as database:
        step_held_bytes = 0 if step is None else held_bytes(step._lease, database)
        journal_held_bytes = 0 if step is None else held_bytes(step._journal_ram, database)
        step_held_bytes += sum(held_bytes(value, database) for value in extra_control)
        journal_held_bytes += sum(held_bytes(value, database) for value in extra_journal)
        image_held_bytes = 0 if snapshot is None else held_bytes(snapshot._lease, database)
        host_held_bytes = 0 if host is None or host._ram is None else held_bytes(host._ram.lease, database)
    step_held, journal_held, image_held = step_held_bytes > 0, journal_held_bytes > 0, image_held_bytes > 0
    participant_bytes = 0
    if snapshot is not None:
        participant_bytes = sum(value.byte_count for value in snapshot._activity_participants())
    else:
        from .basic_router import router_views, require_basic_router_view
        from .basic_substrate import basic_substrate_for_domain
        from . import basic_brain_controls as C
        for view in router_views(domain):
            activity = require_basic_router_view(view).activity; activity.require()
            participant_bytes += sum(value.numel() * value.element_size() for value in activity.values.values())
        memory = basic_substrate_for_domain(domain)
        if memory is not None and memory._metadata_tensor is not None:
            participant_bytes += memory._metadata_tensor.numel() * memory._metadata_tensor.element_size()
        for module, original in tuple(C._MODULES.items()):
            if original[0]() not in domain._children: continue
            for name in C._COUNTER_FIELDS.get(original[2], ()):
                value = module._buffers[name]
                participant_bytes += value.numel() * value.element_size()
    image_bytes = _safe_bytes(costs["rootBeforeimageControlRamBytes"] + costs["canonicalPayloadBytes"] + participant_bytes)
    host_tensors = (brain.liquid_state, *brain.working_memory, *brain.memory_lifecycle.afterimage_vectors,
        *(getattr(brain, name, None) for name in ("_starter_action_language_cache",
            "_starter_action_internal_cache", "_starter_action_target_cache")))
    host_tensor_bytes = sum(value.numel() * value.element_size() for value in host_tensors if value is not None)
    host_image_minimum = _safe_bytes(4 * 1024 * 1024 + 2 * host_tensor_bytes)
    selected_drive = journal_held and step._spill is not None
    needed_journal_ram = costs["boundedJournalRamBytes"] if selected_drive else costs["ramFirstJournalBytes"]
    incremental_step = max(0, costs["stepControlRamBytes"] - step_held_bytes)
    incremental_journal = max(0, needed_journal_ram - journal_held_bytes)
    incremental = _safe_bytes(incremental_step + incremental_journal
        + (0 if image_held else image_bytes) + (0 if host_held_bytes else host_image_minimum)
        + costs["simultaneousUnionStagingBytes"])
    pager = brain.working_attention_pager
    if domain._working_pager not in (None, pager) or pager.resource_policy is not domain.policy:
        raise BasicSourceIntegrityError("Basic training planner lost its actual saved-activation working pager")
    # This is the very SAME full-output/first-order activity envelope used by
    # decoder.forward and maximum_forward_tokens. Basic deliberately bypasses
    # legacy checkpoint recomputation; a configuration tick cannot halve it.
    per_token = int(brain.decoder._forward_window_bytes(1, 1))
    if per_token < 1: raise ValueError("Basic decoder has no actual finite forward activity envelope")
    return {**costs, "rootBeforeimageActivityBytes": int(participant_bytes),
        "ramFirstRootBeforeimageBytes": image_bytes, "incrementalTrainingScratchBytes": incremental,
        "stepControlAlreadyHeld": step_held, "journalAlreadyHeld": journal_held,
        "rootBeforeimageAlreadyHeld": image_held, "canonicalResidentBytesChargedAgain": 0,
        "stepControlHeldRamBytes": int(step_held_bytes), "journalHeldRamBytes": int(journal_held_bytes),
        "rootBeforeimageHeldRamBytes": int(image_held_bytes),
        "hostBeforeimageMinimumRamBytes": host_image_minimum, "hostBeforeimageHeldRamBytes": int(host_held_bytes),
        "hostBeforeimageTensorBytes": int(host_tensor_bytes),
        "incrementalStepControlRamBytes": incremental_step, "incrementalJournalRamBytes": incremental_journal,
        "activeJournalPlacement": ("selected-drive" if selected_drive else "ram") if journal_held else None,
        "journalFallbackAssumed": False, "activationBytesPerToken": per_token,
        "gradientCheckpointRecomputationApplied": False, "savedActivationBacking": "actual-working-attention-pager",
        "savedActivationResidentBudgetBytes": int(pager.resident_budget_bytes),
        "savedActivationResidentBytes": int(pager._resident_bytes),
        "savedActivationScratchBudgetBytes": int(pager.scratch_budget_bytes),
        "savedActivationPageTokens": int(pager.page_tokens), "workingComputeTileBytes": int(pager.device_tile_budget_bytes),
        "scope": "actual-private-owner-layouts-native-reservations-and-paged-forward-envelope-not-os-rss-proof",
        "variableHostMetadataRequiresLiveAdmission": True}


__all__ = ["basic_module_owners", "basic_parameter_checksum", "basic_parameter_accounting",
    "basic_learning_reservation_costs", "basic_training_resource_costs", "basic_training_reservation_totals"]
