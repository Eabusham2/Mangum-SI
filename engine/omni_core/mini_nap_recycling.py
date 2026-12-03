"""Nap-owned reusable LittleBit expert slots on the existing regional decoders.

Only a newly issued expert can acquire this ownership. Existing experts and
base FFNs are never relabelled or reset. Packed factors and masters publish
together through the original pagers; the small slot control is checkpointed.
"""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace

import torch


CONTROL = "_mini_nap_slot"


def _slot(expert):
    value = expert._buffers.get(CONTROL)
    if value is None:
        return None
    if (type(value) is not torch.Tensor or value.dtype is not torch.int64 or value.device.type != "cpu"
            or tuple(value.shape) != (2,) or int(value[0]) not in (1, 2) or not 0 <= int(value[1]) <= (1 << 53) - 1):
        raise ValueError("Mini Nap temporary ownership control is invalid")
    return value


def mini_nap_temporary_owner_ids(decoder):
    from .mini_decoder_growth import mini_expert_attachments
    result = set()
    for node in decoder.modules():
        for item in mini_expert_attachments(node):
            if _slot(item.expert) is not None:
                result.update(id(owner) for _, _, owner in item.views)
    return result


def mini_nap_slot_data(decoder):
    from .mini_decoder_growth import mini_expert_attachments
    paths = {id(node): "decoder" + ("." + path if path else "") for path, node in decoder.named_modules()}
    rows = []
    for node in decoder.modules():
        for item in mini_expert_attachments(node):
            control = _slot(item.expert)
            if control is not None:
                rows.append({"modulePath": paths[id(item.expert)], "state": int(control[0]),
                    "resetCount": int(control[1]), "ownerPaths": sorted(paths[id(owner)] for _, _, owner in item.views)})
    return sorted(rows, key=lambda row: row["modulePath"])


def mini_unselected_checksum(brain, selected):
    from .mini_paged_owner import MiniPagedProjection
    from .mini_paged_vector import MiniPagedVector
    excluded = {id(owner) for owner in selected} | mini_nap_temporary_owner_ids(brain.decoder)
    digest, seen = sha256(b"omni-mini-nap-protected-native-owners-v1\0"), set()
    roots = tuple(brain._trainable_modules())
    for ordinal, root in enumerate(roots):
        for path, owner in root.named_modules():
            if type(owner) not in (MiniPagedProjection, MiniPagedVector) or id(owner) in excluded or id(owner) in seen:
                continue
            seen.add(id(owner))
            with owner._exclusive(owner._pager), owner._pin(owner._pager) as pin:
                owner._verify_digests(dict(pin.buffers), owner._publication)
                digest.update(repr((ordinal, path, owner._name, owner._publication.digests)).encode())
    return digest.hexdigest()


def mini_nap_inventory(brain, projections):
    from math import prod
    from .mini_native_linear import MiniNativeLinear
    from .mini_paged_owner import MiniPagedProjection, _BIAS
    from .mini_paged_vector import MiniPagedVector
    from .mini_littlebit_state import _shapes
    roots = tuple(brain._trainable_modules())
    modules = tuple(node for root in roots for node in root.modules())
    paths = {id(node): "decoder" + ("." + path if path else "") for path, node in brain.decoder.named_modules()}
    entries, schema, seen = [], [], set()
    for projection in projections:
        owner = projection.owner if type(projection) is MiniNativeLinear else projection
        if id(owner) not in paths or id(owner) in seen:
            raise ValueError("Mini Nap proof needs exact unaliased original decoder owners")
        seen.add(id(owner))
        path = paths[id(owner)]
        if type(owner) is MiniPagedProjection:
            rows, columns, bias = owner.layout.rows, owner.layout.cols, _BIAS in owner._sizes
            shapes = tuple(_shapes(owner.layout, bias))
            roles = [f"factor-{part}:{field}" for part in range(len(owner.layout.ranks)) for field in ("h", "g", "l", "u", "v")]
            if bias:
                roles.append("bias")
            schema.extend((path, role, prod(shape)) for role, shape in zip(roles, shapes, strict=True))
        elif type(owner) is MiniPagedVector:
            rows, columns, bias = 1, owner.length, False
            schema.append((path, "master", owner.length))
        else:
            raise ValueError("Mini Nap inventory refuses a foreign native owner")
        entries.append((path, owner, rows, columns, bias))
    return roots, modules, "mini", tuple(entries), tuple(sorted(schema)), ()


def mini_selected_checksum(entries, cancelled=None, owner_sha256=None):
    digest = sha256(b"omni-mini-nap-selected-native-v1\0")
    for path, owner, rows, columns, bias in entries:
        if cancelled is not None and cancelled():
            raise InterruptedError("Mini Nap fingerprint stopped")
        with owner._exclusive(owner._pager), owner._pin(owner._pager) as pin:
            owner._verify_digests(dict(pin.buffers), owner._publication)
            row = repr((path, rows, columns, bias, owner._publication.digests)).encode()
            digest.update(row)
            if owner_sha256 is not None:
                owner_sha256[path] = sha256(row).hexdigest()
    return digest.hexdigest()


def mini_nap_available_indices(decoder):
    """No route evaluation or extra-expert RNG draw for recycled capacity."""
    return tuple(index for index, expert in enumerate(decoder.experts)
        if _slot(expert) is None or int(_slot(expert)[0]) == 1)


def connected_mini_nap_growth(lifetime, capacity):
    """Keep the existing Root expert-birth census exact, including Nap slots."""
    from .mini_connected_decoder import retained_mini_connected_expert_counts
    from .mini_connected_expert_growth_state import (checked_mini_connected_expert_growth,
        empty_mini_connected_expert_growth, append_grouped_mini_connected_expert)
    root, descriptor = lifetime.checkpoint.selected_root, lifetime.cortex._descriptor
    parents = tuple(row["rootSha256"] for row in descriptor["regions"])
    retained = retained_mini_connected_expert_counts(lifetime.checkpoint.decoder, lifetime.checkpoint.links, descriptor)
    current = (checked_mini_connected_expert_growth(root["expertGrowth"], parent_roots=parents, retained_counts=retained)
        if "expertGrowth" in root else empty_mini_connected_expert_growth(parents, retained))
    for index, (_host, item, born) in enumerate(capacity.rows):
        if born:
            evidence = sha256(("omni-mini-nap-temporary-birth-v1\0" + lifetime.root_sha256 + "\0" +
                lifetime.operation_id + "\0" + str(index) + "\0" + str(item.cohort.index)).encode()).hexdigest()
            current = append_grouped_mini_connected_expert(current, index, evidence)
    expected = tuple(region.decoder.expert_count for region in lifetime.checkpoint.decoder.regions)
    if current.current_counts != expected:
        raise ValueError("Connected Mini Nap slot census differs from its original expert ledger")
    return current.to_wire()


@contextmanager
def prepare_connected_mini_temporary_teacher(lifetime, architecture, texts, recipe, rate, training):
    """Adapt the candidate's temporary native slots, then freeze that exact brain."""
    from .mini_connected_nap_teacher import (_open_teacher, ConnectedMiniNapTeacher,
        ConnectedMiniNapTeacherReceipt)
    from .mini_connected_nap_trial_source import _NapDreamTrialSource
    _open_teacher(lifetime, architecture, role="consolidation")
    student = lifetime.readout
    student._mini_nap_lifetime = lifetime
    student.counters = {"training_steps": 0}
    seed = int(sha256((lifetime.before + ":nap:temporary").encode()).hexdigest()[:15], 16)
    capacity = MiniNapCapacity(student, lifetime.cortex._hosts, growth_brain=lifetime.brain,
        boundary=lambda purpose: lifetime.brain._check_neural_learning_boundary(purpose),
        seed=seed, cancelled=lifetime.stopped)
    growth = connected_mini_nap_growth(lifetime, capacity)
    # This remains private DATA. Only the ordinary evaluated Root CAS may
    # publish it; the live mount/source Root is never changed here.
    lifetime.checkpoint = type(lifetime.checkpoint)({**lifetime.checkpoint.selected_root,
        "expertGrowth": growth}, lifetime.checkpoint.decoder, lifetime.checkpoint.links)
    adapted = capacity.adapt(texts, recipe.teacher_steps, rate)
    # This readout's clock counts only subsequent transfer/Dream journals;
    # teacher adaptation is retained separately in its native update receipt.
    student.counters["training_steps"] = 0
    teacher_hash = lifetime.cortex.learned_checksum()
    source = _NapDreamTrialSource(lifetime, architecture, teacher_hash)
    frozen = None
    try:
        source.prepare()
        frozen = lifetime.peer()
        _open_teacher(frozen, architecture, role="dream-trial", trial_source=source)
        paths = tuple(path for path, _ in capacity.targets())
        frozen.receipt = ConnectedMiniNapTeacherReceipt(lifetime.brain.brain_id, lifetime.root_sha256,
            lifetime.before, teacher_hash, sha256(repr(adapted).encode()).hexdigest(),
            sum(row["loss"] for row in adapted["nativeUpdates"]),
            sum(row["terms"] for row in adapted["nativeUpdates"]), paths, paths)
        frozen.training_hashes = training
        frozen.require_frozen()
        yield capacity, ConnectedMiniNapTeacher(frozen), growth
        frozen.require_frozen()
    finally:
        if frozen is not None:
            frozen.close()
        source.close()


def restore_mini_nap_controls(module, source):
    """Restore only typed controls attached to genuine restored expert owners."""
    import re
    for name in source.controls:
        if not name.endswith("." + CONTROL):
            continue
        if re.fullmatch(r"(?:forest\.)?decoder\.experts\.(?:0|[1-9][0-9]*)\." + CONTROL, name) is None and \
                re.fullmatch(r"experts\.(?:0|[1-9][0-9]*)\." + CONTROL, name) is None:
            raise ValueError("Mini Nap checkpoint has foreign temporary ownership")
        path = name.rsplit(".", 1)[0]
        expert = module.get_submodule(path)
        spec = source.reader.specs.get(name)
        if spec is None or spec.dtype is not torch.int64 or spec.shape != (2,) or spec.byte_count != 16:
            raise ValueError("Mini Nap checkpoint ownership has another exact extent")
        with torch.inference_mode(False), torch.no_grad():
            value = source.reader.tensor(name)
            expert.register_buffer(CONTROL, value.clone())
        _slot(expert)


class _SoloCortex:
    def __init__(self, brain, host):
        self.brain, self._hosts = brain, (host,)

    def _require(self):
        self._hosts[0].owners()


class _SoloLifetime:
    _solo = True

    def __init__(self, brain, cancelled):
        from .mini_curriculum_heads import _host
        self.brain = self.readout = brain
        self.stopped = cancelled or (lambda: False)
        self.checkpoint = SimpleNamespace(decoder=brain.decoder, links=None)
        self.cortex = _SoloCortex(brain, _host(brain))
        self.work_directory = brain._live_paging_cache_directory

    def require_parent(self, **_kwargs):
        from .unlearning_fence import require_brain_source_fence
        if self.stopped():
            raise InterruptedError("Mini Nap stopped at its original owner boundary")
        require_brain_source_fence(self.brain)
        self.cortex._require()


def mini_nap_clock(brain, targets, groups, **kwargs):
    from .mini_connected_nap_clock import _MiniNapClock
    lifetime = getattr(brain, "_mini_nap_lifetime", None) or _SoloLifetime(brain, kwargs.get("cancelled"))
    return _MiniNapClock(lifetime, tuple(group["period"] for group in groups), kwargs["learning_rate"],
        role=kwargs.get("role", "candidate"), clock_id=kwargs.get("clock_id", "candidate"),
        targets=targets, groups=groups)


class MiniNapCapacity:
    def __init__(self, brain, hosts, *, growth_brain, boundary, seed, cancelled=None):
        from .mini_decoder_growth import _grow_mini_host_expert, mini_expert_attachments
        self.brain, self.rows, self.cancelled = brain, [], cancelled or (lambda: False)
        self.seed, self.masked, self.transferred, self.recycled = seed, False, False, False

        def checked_boundary(purpose):
            if self.cancelled():
                raise InterruptedError(purpose + " stopped before temporary ownership publication")
            boundary(purpose)

        for host in hosts:
            checked_boundary("Mini Nap temporary expert acquisition")
            decoder = host.forest.decoder
            attachments = mini_expert_attachments(decoder)
            available = next((item for item in attachments if _slot(item.expert) is not None
                              and int(_slot(item.expert)[0]) == 2), None)
            if available is None:
                # The existing append gives a zero-outward LittleBit FFN and
                # charges its exact chosen ranks/masters through RCC.
                with growth_brain.resource_policy.reserve_ram(65536 + 8 * decoder.config.d_model,
                        "Mini Nap issued expert prototype"):
                    prototype = torch.ones(decoder.config.d_model, dtype=torch.float32, device="cpu")
                    if not _grow_mini_host_expert(growth_brain, host, decoder.config.native_architecture,
                            prototype, boundary=checked_boundary):
                        raise RuntimeError("Mini Nap temporary capacity is paused by its existing RCC growth guard")
                available = mini_expert_attachments(decoder)[-1]
                with torch.inference_mode(False), torch.no_grad():
                    available.expert.register_buffer(CONTROL, torch.tensor([1, 0], dtype=torch.int64))
                born = True
            else:
                checked_boundary("Mini Nap existing temporary slot reuse")
                _slot(available.expert)[0] = 1
                born = False
            self.rows.append((host, available, born))
        if hasattr(brain.decoder, "_refresh_views"):
            brain.decoder._refresh_views()
        self.added_levels = 0
        self.added_experts = sum(int(born) for _host, _item, born in self.rows)

    def targets(self):
        wanted = {id(owner) for _host, item, _born in self.rows for _, _, owner in item.views}
        return tuple(sorted(("decoder" + ("." + name if name else ""), owner)
            for name, owner in self.brain.decoder.named_modules() if id(owner) in wanted))

    def clock(self, targets, groups, **kwargs):
        return mini_nap_clock(self.brain, targets, groups, **kwargs)

    def adapt(self, texts, steps, rate):
        from .mini_connected_nap_clock import _MiniDomain, _FactorWindow
        from .nap import _text_terms
        from .nap_timescales import native_update_receipt
        lifetime = getattr(self.brain, "_mini_nap_lifetime", None) or _SoloLifetime(self.brain, self.cancelled)
        domain = _MiniDomain(lifetime, (1, 4, 20), targets=self.targets(), temporary=True)
        before = self.brain.parameter_checksum() if hasattr(self.brain, "parameter_checksum") else lifetime.cortex.learned_checksum()
        updates, selected = [], None
        for _ in range(steps):
            with domain.capture(domain.targets, lambda: _text_terms(self.brain, texts,
                    cancelled=self.cancelled, source_owner=lifetime.brain)) as record:
                selected = list(record.selected_owners)
                window = _FactorWindow(domain, domain.targets, rate)
                try:
                    window.add(record)
                    updated = window.apply()
                    updates.append(native_update_receipt(updated, domain.targets))
                    if hasattr(self.brain, "counters"):
                        self.brain.counters["training_steps"] = int(self.brain.counters.get("training_steps", 0)) + 1
                finally:
                    window.close()
        after = self.brain.parameter_checksum() if hasattr(self.brain, "parameter_checksum") else lifetime.cortex.learned_checksum()
        if not any(row["changed"] for row in updates):
            raise ValueError("Mini Nap source adaptation produced no temporary native expert update")
        return {"completed": True, "steps": steps, "placement": "explicitly-temporary-native-FFN-sender",
            "targetPaths": [path for path, _ in domain.targets], "sourceParameterSha256": before,
            "frozenSourceSha256": after, "nativeUpdates": updates, "selectedOwners": selected}

    @contextmanager
    def prospective_student(self):
        if self.masked or self.transferred:
            raise RuntimeError("Mini Nap temporary transfer cannot be reused or nested")
        self.masked = True
        for _host, item, _born in self.rows:
            _slot(item.expert)[0] = 2
        try:
            yield
            if not self.recycled:
                self.transferred = True
        finally:
            if not self.recycled:
                for _host, item, _born in self.rows:
                    _slot(item.expert)[0] = 1
            self.masked = False

    def transfer_completed(self):
        if not self.masked or self.transferred or self.recycled:
            raise RuntimeError("Mini Nap transfer completion needs its actual masked candidate boundary")
        self.transferred = True

    def recycle(self):
        from .mini_decoder_growth import _ISSUED, _recipe_records
        from .mini_littlebit_state import restore_mini_training_state
        from .mini_paged_owner import MiniPagedProjection, mini_group_update
        from .mini_projection_birth import MiniProjectionBirthRecipe, initialize_mini_projection
        if not self.transferred or self.recycled:
            raise RuntimeError("Mini Nap resets only its completed temporary-expert transfer")
        receipts = []
        for host, item, born in self.rows:
            if self.cancelled():
                raise InterruptedError("Mini Nap stopped before recycling its owned expert")
            control = _slot(item.expert)
            if int(control[0]) != (2 if self.masked else 1):
                raise RuntimeError("Mini Nap temporary ownership changed before native reset")
            if int(control[1]) == (1 << 53) - 1:
                raise OverflowError("Mini Nap reusable-slot reset counter exhausted exact accounting")
            binding, recipes = _ISSUED[host.forest.decoder], _recipe_records(item.cohort)
            owners = tuple(owner for _, _, owner in item.views)
            before = sha256(repr(tuple(owner._publication.digests for owner in owners)).encode()).hexdigest()
            with torch.inference_mode(False), torch.no_grad(), mini_group_update(host.memory.pager,
                    tuple((owner, owner.revision) for owner in owners)) as updates:
                for update, row in zip(updates, item.cohort.owners, strict=True):
                    owner, state = update._owner, update.training_state
                    if type(owner) is MiniPagedProjection:
                        recipe = MiniProjectionBirthRecipe.from_basic_owner(recipes[owner._name], seed=binding.plan.seed)
                        with initialize_mini_projection(recipe, reserve_ram=self.brain.resource_policy.reserve_ram,
                                layout=owner.layout) as streams:
                            fresh = restore_mini_training_state(streams)
                            for old, new in zip(state.parameters(), fresh.parameters(), strict=True):
                                old.copy_(new)
                    else:
                        state.zero_()  # Only this newly issued expert's RMS correction.
                    update.publish()
            control[0] = 2
            control[1] += 1
            path = next(path.rsplit(".norm.", 1)[0] for path, owner in self.targets() if owner is owners[0])
            receipts.append({"format": "omni-mini-nap-reset", "modulePath": path,
                "expertIndex": item.cohort.index, "newAllocation": born,
                "beforeSlotSha256": before,
                "afterSlotSha256": sha256(repr(tuple(owner._publication.digests for owner in owners)).encode()).hexdigest(),
                "resetCount": int(control[1]), "owners": [owner._name for owner in owners],
                "packedBytes": item.cohort.artifact_payload_bytes, "masterBytes": item.cohort.training_master_bytes,
                "transferCompleted": True, "reusable": True, "establishedConnectionsReset": False})
        self.recycled = True
        return {"completed": True, "temporaryExpertsReset": len(receipts), "records": receipts,
            "permanentBaseReset": False, "existingActiveExpertsReset": False,
            "capacityRetainedForReuse": True, "extraRetentionGate": False}


def create_mini_nap_capacity(brain, leaves=None, interval=None, seed=0, cancelled=None):
    from .mini_curriculum_heads import _host, _boundary
    host = _host(brain)
    return MiniNapCapacity(brain, (host,), growth_brain=brain,
        boundary=lambda purpose: _boundary(brain, purpose), seed=seed, cancelled=cancelled)


@contextmanager
def mini_nap_gradient_step(brain, projections, loss_fn, *, apply, learning_rate, cancelled=None):
    """The ordinary Nap/GREATS capture surface over original Mini factors."""
    import math
    if (type(apply) is not bool or not callable(loss_fn) or cancelled is not None and not callable(cancelled)
            or type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("Mini Nap needs an explicit finite positive native update policy")
    from .mini_connected_nap_clock import _MiniDomain, _FactorWindow
    from .mini_native_linear import MiniNativeLinear
    lifetime = getattr(brain, "_mini_nap_lifetime", None) or _SoloLifetime(brain, cancelled)
    wanted = {id(value.owner if type(value) is MiniNativeLinear else value) for value in projections}
    targets = tuple(sorted(("decoder" + ("." + path if path else ""), owner)
        for path, owner in brain.decoder.named_modules() if id(owner) in wanted))
    if len(targets) != len(wanted):
        raise ValueError("Mini Nap derivative cannot borrow a foreign owner")
    domain = _MiniDomain(lifetime, (1, 4, 20), targets=targets)
    with domain.capture(targets, loss_fn) as record:
        if not apply:
            yield record
        else:
            window = _FactorWindow(domain, targets, learning_rate)
            try:
                window.add(record)
                yield window.apply()
            finally:
                window.close()
