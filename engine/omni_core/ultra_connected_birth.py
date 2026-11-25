"""Private one-use constructor plan for actual preserved Ultra parents.

Only complete source snapshots selected by descriptor4 enter this path. It
constructs no replacement decoder: selected privately restored parent forests
and their exact activity remain intact; only native packed26 bridges are new.
The existing AdaptiveBrain shell initializes the global services as usual.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading

from .ultra_connected_architecture import validate_connected_native_architecture
from .ultra_connected_layout import connected_bridge_inventory


_KEY = object()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def construct_connected_source_forest(brain, sources, *, bridge_owner_id, source_descriptor=None, parent_aliases=None, cancelled=None,
        _geometry_restore_plan=None,_canonical_device_source=None):
    """Trusted common fresh bridge constructor over exact restored sources.

    Original source custody supplies immutable provenance; CURRENT child
    shells supply actual preserved learned/activity destinations. The caller
    remains responsible for retaining the returned lifetime until its complete
    birth/restore publication succeeds.
    """
    from .ultra_private_parent import UltraPrivateParentSource
    from .ultra_connected_ownership import UltraConnectedComponent
    from .ultra_connected_native import UltraNativeConnectedForest, UltraNativeParent
    from .ultra_connected_host import UltraConnectedBrainHost
    from .ultra_connected_regions import UltraConnectedRegions
    from .ultra_native_brain_host import UltraNativeBrainHost
    from .ultra_substrate_paging import migrate_ultra_substrate_to_paged
    sources, parents, parent_hosts, bridge, forest, host, wrapper = tuple(sources), [], [], None, None, None, None
    if not sources or any(type(source) is not UltraPrivateParentSource or source.policy is not brain.resource_policy for source in sources):
        raise ValueError("native connected construction needs every exact restored same-policy source")
    if source_descriptor is not None:
        parent_aliases = {row["regionId"]: tuple(row["parentIds"]) for row in source_descriptor["regions"]}
    try:
        for source in sources:
            source.validate()
            original = source._immutable_source_custody or source
            original.validate()
            if source.brain is None or source.parent_id != original.parent_id:
                raise ValueError("native source/current restoration changed the original child identity")
            # This is immutable component BIRTH provenance. CURRENT child
            # checkpoints may advance independently underneath complete2.
            metadata = original.metadata
            runtime_sha = hashlib.sha256(_canonical({key: metadata.get(key) for key in (
                "ultra_state", "connected_executions", "ingestion_checkpoints", "pending_chat_slow_learning", "conversation")})).hexdigest()
            aliases = tuple((parent_aliases or {}).get(source.region_id, (source.parent_id,)))
            component = UltraConnectedComponent(source.region_id, aliases, source.host.result, original.metadata_sha256, runtime_sha)
            parents.append(UltraNativeParent(component, source.brain.config, source.brain.liquid_state))
            parent_hosts.append(source.host)
        budget = brain._native_core_budget_for_device({})
        config = brain.config
        inventory_parents = parents
        if _geometry_restore_plan is not None:
            from .ultra_connected_restore import UltraConnectedRestorePlan
            if type(_geometry_restore_plan) is not UltraConnectedRestorePlan:
                raise ValueError("bridge birth inventory requires its exact current Complete2 restore plan")
            inventory_parents = _geometry_restore_plan.bridge_constructor_parents(brain, config, parents)
        shape = {"ideaDimensions": config.idea_dim, "vsaDimensions": config.vsa_dim,
            "routerNeurons": config.router_neurons, "modalityChannels": config.modality_channels, "liquidMode": config.liquid_mode}
        inventory = connected_bridge_inventory(tuple({"dModel": parent.config.d_model, "vsaDimensions": parent.config.vsa_dim} for parent in inventory_parents), shape)
        count = inventory["projectionOwners"]
        from .ultra_fresh_device import fresh_native_construction_source,bind_fresh_native_birth
        fresh_source=fresh_native_construction_source(brain)
        if _canonical_device_source is not None and fresh_source is not None:
            raise ValueError("native bridge cannot borrow both fresh and saved device custody")
        bridge = UltraNativeBrainHost(brain.resource_policy, brain._live_paging_cache_directory / "ultra-connected-bridge",
            bridge_owner_id, seed=config.seed, cpu_hot_bytes=budget["liveCoreHotBytes"],
            budget_provider=brain._native_core_budget_for_device, cancelled=cancelled,
            envelopes={"metadata_budget_bytes": 131072 + count * 16384, "auxiliary_budget_bytes":
                65536 + count * 128 + config.router_neurons * 32, "build_scratch_bytes": 256 * 1024},
            _canonical_restore_custody=_canonical_device_source or fresh_source)
        forest = UltraNativeConnectedForest(config, tuple(parents), backend=bridge.backend,
            _geometry_restore_plan=_geometry_restore_plan, _restoring_brain=brain if _geometry_restore_plan is not None else None)
        bridge.result = forest.bridge_result
        for owner in forest.bridge_result.owners:
            owner.configure_packed_stability(enabled=config.metaplasticity, strength=config.slow_stability_strength)
        migrate_ultra_substrate_to_paged(forest.root.memory, brain._live_paging_cache_directory / "ultra-connected-memory",
            reserve_spill=bridge.resources.reserve_spill, cancelled=cancelled)
        host = UltraConnectedBrainHost(forest, parent_hosts=tuple(parent_hosts), bridge_host=bridge,
            cpu_hot_bytes=budget["liveCoreHotBytes"], budget_provider=brain._native_core_budget_for_device)
        wrapper = UltraConnectedRegions(host, sources, descriptor=source_descriptor)
        if any(source.brain.decoder.__dict__.get("_nap_memory_present") is True for source in sources):
            from .nap_state import capture_nap_state, prefix_nap_states
            expected_nap = prefix_nap_states(tuple(capture_nap_state(source.brain) for source in sources))
            if capture_nap_state(forest.root) != expected_nap:
                raise ValueError("native connected birth changed preserved Nap active masks or cadence state")
            forest.root.decoder.__dict__["_nap_memory_present"] = True
        bind_fresh_native_birth(brain,host,forest.root)
        return host, forest.root, wrapper
    except BaseException as error:
        try:
            if wrapper is not None: wrapper.close()
            if host is not None: host.close()
            elif forest is not None: forest.close(adopted=False)
            if bridge is not None: bridge.close()
        except BaseException as cleanup:
            cleanup.operation_error = error
            raise cleanup from error
        raise


@dataclass(frozen=True)
class UltraParentSnapshot:
    parent_id: str
    region_id: str
    engine_relative_path: str
    generation_sha256: str
    metadata_sha256: str
    config: dict
    neural_sha256: str


class UltraConnectedBirthPlan:
    def __init__(self, key, *, brain_id, storage_path, config, declarations, cancelled=None):
        if key is not _KEY: raise ValueError("Ultra connected constructor needs selected complete-parent custody")
        descriptor = validate_connected_native_architecture(config.native_architecture)
        if type(declarations) is not list or len(declarations) < 2:
            raise ValueError("native connected birth requires every selected original source declaration")
        expected = {identifier for row in descriptor["connected"]["parents"] for identifier in row["parentIds"]}
        by_id = {}
        from .full_merge import _inside, _HASH, _ID
        root = Path(storage_path).resolve()
        for declaration in declarations:
            if (type(declaration) is not dict or set(declaration) != {"brainId", "enginePath", "generationSha256"}
                    or type(declaration["brainId"]) is not str or _ID.fullmatch(declaration["brainId"]) is None
                    or declaration["brainId"] in by_id or not isinstance(declaration["generationSha256"], str)
                    or _HASH.fullmatch(declaration["generationSha256"]) is None):
                raise ValueError("native merge source declaration is repeated or malformed")
            _inside(root, declaration["enginePath"])
            by_id[declaration["brainId"]] = dict(declaration)
        if set(by_id) != expected or brain_id in expected:
            raise ValueError("native selected descriptor and original complete source declarations differ")
        self._key, self.brain_id, self.storage_path, self.config = key, brain_id, root, config
        self.descriptor, self.declarations, self.cancelled = copy.deepcopy(descriptor), by_id, cancelled
        self.thread, self.brain, self.host, self.wrapper = threading.get_ident(), None, None, None
        self.bridge, self.forest = None, None
        self.sources, self.snapshots, self._constructed, self._finished = [], [], False, False

    def require_constructor(self, brain_id, storage_path, config):
        if (self._key is not _KEY or self._constructed or self._finished or self.thread != threading.get_ident()
                or brain_id != self.brain_id or Path(storage_path).resolve() != self.storage_path or config is not self.config
                or config.hardware_tier != "ultra-workstation" or config.native_architecture != self.descriptor):
            raise ValueError("Ultra connected constructor has no exact unused selected-source plan")

    def construct_for(self, brain):
        self.require_constructor(brain.brain_id, brain.storage_path, brain.config)
        self._constructed, self.brain = True, brain
        from .full_merge import _inside
        from .ultra_private_parent import stage_connected_parent_source
        try:
            for selected in self.descriptor["connected"]["parents"]:
                if self.cancelled is not None and self.cancelled(): raise InterruptedError("native merge stopped before parent ownership admission")
                declaration = self.declarations[selected["sourceBrainId"]]
                source = stage_connected_parent_source(_inside(self.storage_path, declaration["enginePath"]), brain.engine_path,
                    selected["regionId"], policy=brain.resource_policy)
                self.sources.append(source)
                metadata = source.metadata
                if (source.parent_id != selected["sourceBrainId"] or source.metadata_sha256 != selected["sourceMetadataSha256"]
                        or metadata["ultra_state"] != selected["sourceComplete"]
                        or metadata["config"].get("native_architecture") != selected["architecture"]
                        or (metadata.get("whole_brain_catalog") or {}).get("bindingSha256") != selected["sourceCatalogSha256"]):
                    raise ValueError("native merge selected source proof changed before actual construction")
                from .ultra_connected_architecture import require_connected_parent_geometry
                expected_geometry = require_connected_parent_geometry(selected, metadata)
                # Alias dedup is never trusted merely because main supplied a
                # shared region label. Verify its original metadata bytes too;
                # divergent aliases require distinct selected parent regions.
                source.restore()
                child = source.brain
                if any(getattr(child.config, name) != value for name, value in expected_geometry.items()):
                    raise ValueError("restored native parent differs from its selected current geometry")
                checksum = child.parameter_checksum()
                for alias in selected["parentIds"]:
                    entry = self.declarations[alias]
                    path = _inside(self.storage_path, entry["enginePath"])
                    if alias != source.parent_id:
                        from .full_merge import _file_hash
                        if _file_hash(path / "brain.json", cancelled=self.cancelled) != source.metadata_sha256:
                            raise ValueError("native parent aliases are not identical complete source bytes; retain them as distinct regions")
                    self.snapshots.append(UltraParentSnapshot(alias, selected["regionId"],
                        source.source_engine.relative_to(self.storage_path).as_posix(), entry["generationSha256"],
                        source.metadata_sha256, copy.deepcopy(metadata["config"]), checksum))
            self.host, root, self.wrapper = construct_connected_source_forest(brain, tuple(self.sources), bridge_owner_id=brain.brain_id,
                parent_aliases={row["regionId"]: tuple(row["parentIds"]) for row in self.descriptor["connected"]["parents"]}, cancelled=self.cancelled)
            self.bridge, self.forest = self.host.bridge_host, self.host.result
            brain._connected_regions, brain._connected_graph_states = self.wrapper, None
            brain._ultra_connected_birth_plan = self
            return self.host, root
        except BaseException as error:
            try: self.close()
            except BaseException as cleanup:
                cleanup.retirement_owner = self
                raise cleanup from error
            raise

    def adopt_runtime(self):
        if (not self._constructed or self._finished or self.host is None or self.brain._ultra_native_host is not self.host
                or self.thread != threading.get_ident()):
            raise ValueError("native merge runtime adoption has no actual constructor-produced source lifetime")
        from .connected_runtime import adopt_connected_runtime
        from .ultra_private_parent import adopt_private_parent_shells
        receipt = adopt_connected_runtime(self.brain, tuple(self.snapshots), cancelled=self.cancelled, _ultra_sources=tuple(self.sources))
        from .ultra_inherited_execution import issue_inherited_execution_delegations
        issue_inherited_execution_delegations(self.brain, tuple(self.sources))
        adopt_private_parent_shells(self.host, tuple(self.sources))
        self._finished = True
        return receipt

    def close(self):
        """Retryable failed-birth custody; never remove source evidence."""
        if self.wrapper is not None: self.wrapper.close()
        if self.host is not None: self.host.close()
        elif self.forest is not None: self.forest.close(adopted=False)
        if self.bridge is not None: self.bridge.close()
        for source in reversed(self.sources): source.close()

    retry_cleanup = close


def selected_connected_birth_plan(brain_id, storage_path, config, declarations, *, cancelled=None):
    return UltraConnectedBirthPlan(_KEY, brain_id=brain_id, storage_path=storage_path, config=config,
        declarations=declarations, cancelled=cancelled)


def require_connected_constructor(plan, brain_id, storage_path, config, *, loading_checkpoint=False):
    if type(plan) is UltraConnectedBirthPlan:
        if loading_checkpoint: raise ValueError("native connected birth cannot masquerade as a saved-source restore")
    else:
        if not loading_checkpoint:
            raise ValueError("native connected birth needs an exact selected-source constructor plan")
        from .ultra_connected_restore import UltraConnectedRestorePlan
        if type(plan) is not UltraConnectedRestorePlan:
            raise ValueError("native connected birth needs an exact selected-source constructor plan")
    plan.require_constructor(brain_id, storage_path, config)


__all__ = ["UltraConnectedBirthPlan", "UltraParentSnapshot", "selected_connected_birth_plan", "require_connected_constructor", "construct_connected_source_forest"]
