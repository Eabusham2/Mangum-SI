"""Invocation-local decoder result/activity metadata; no model or weights.

Known fields use descriptors instead of swapping shared module attributes.
Unscoped/public inference retains the existing attribute API. A frame holds
ordinary activity references only and is entered separately for each advance
or joined worker operation, never left active across a generator yield.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar


GENERATION_FIELDS = (
    "last_generation_cache_mode", "last_generation_stop_reason", "last_generation_self_wait_id",
    "last_generation_tool_observations", "last_generation_sensory_observations",
    "last_generation_observations", "last_generation_neural_state", "last_generation_exact_memory_context",
    "last_region_activity", "last_expert_activation", "last_expert_execution", "last_generation_layer_loop",
    "last_generation_ultra_activity",
    "last_generation_standard_activity",
    "last_generation_connected_standard_activity",
)
_FRAME = ContextVar("omni_native_generation_invocation", default=None)


def current_generation_invocation():
    return _FRAME.get()


def copy_metadata(value, *, clone_activity=True):
    """Own containers, not a second copy of immutable activity/learned tensors."""
    if type(value) is dict: return {key: copy_metadata(item, clone_activity=clone_activity) for key, item in value.items()}
    if type(value) is list: return [copy_metadata(item, clone_activity=clone_activity) for item in value]
    if type(value) is tuple: return tuple(copy_metadata(item, clone_activity=clone_activity) for item in value)
    if type(value) is set: return set(value)
    if type(value).__name__ in ("UltraGenerationActivity", "UltraGenerationActivityState"):
        from .ultra_native_cortical_runtime import UltraGenerationActivity, UltraGenerationActivityState
        if type(value) in (UltraGenerationActivity, UltraGenerationActivityState):
            return value.fork() if clone_activity else value
    if type(value).__name__ in ("StandardGenerationActivity", "StandardGenerationActivityImage"):
        from .standard_regional_generation import StandardGenerationActivity, StandardGenerationActivityImage
        if type(value) in (StandardGenerationActivity, StandardGenerationActivityImage):
            return value.fork() if clone_activity else value
    if type(value).__name__ in ("ConnectedStandardActivity", "ConnectedStandardActivityImage"):
        from .standard_connected_runtime import ConnectedStandardActivity, ConnectedStandardActivityImage
        if type(value) in (ConnectedStandardActivity, ConnectedStandardActivityImage):
            return value.fork() if clone_activity else value
    return value


def close_generation_snapshot(snapshot):
    """Retire only the declared activity fields, never arbitrary closables."""
    for state in snapshot.values():
        for name in ("last_generation_ultra_activity", "last_generation_standard_activity", "last_generation_connected_standard_activity"):
            value = state.get(name)
            if value is not None:
                if name == "last_generation_connected_standard_activity":
                    from .standard_connected_runtime import ConnectedStandardActivity, ConnectedStandardActivityImage
                    if type(value) not in (ConnectedStandardActivity, ConnectedStandardActivityImage):
                        raise ValueError("connected Standard snapshot has foreign activity retirement")
                elif name == "last_generation_standard_activity":
                    from .standard_regional_generation import StandardGenerationActivity, StandardGenerationActivityImage
                    if type(value) not in (StandardGenerationActivity, StandardGenerationActivityImage):
                        raise ValueError("Standard snapshot contains an untyped activity retirement")
                else:
                    from .ultra_native_cortical_runtime import UltraGenerationActivity, UltraGenerationActivityState
                    if type(value) not in (UltraGenerationActivity, UltraGenerationActivityState):
                        raise ValueError("Ultra snapshot contains an untyped activity retirement")
                value.close()
                del state[name]


_ACTIVITY_FIELDS = ("last_generation_ultra_activity", "last_generation_standard_activity",
                    "last_generation_connected_standard_activity")


def _declared_activity_field(value):
    kind = type(value)
    if kind.__name__ in ("UltraGenerationActivity", "UltraGenerationActivityState"):
        from .ultra_native_cortical_runtime import UltraGenerationActivity, UltraGenerationActivityState
        if kind in (UltraGenerationActivity, UltraGenerationActivityState):
            return _ACTIVITY_FIELDS[0]
    if kind.__name__ in ("StandardGenerationActivity", "StandardGenerationActivityImage"):
        from .standard_regional_generation import StandardGenerationActivity, StandardGenerationActivityImage
        if kind in (StandardGenerationActivity, StandardGenerationActivityImage):
            return _ACTIVITY_FIELDS[1]
    if kind.__name__ in ("ConnectedStandardActivity", "ConnectedStandardActivityImage"):
        from .standard_connected_runtime import ConnectedStandardActivity, ConnectedStandardActivityImage
        if kind in (ConnectedStandardActivity, ConnectedStandardActivityImage):
            return _ACTIVITY_FIELDS[2]
    return None


def _copy_staged_data(value):
    if type(value) is dict: return {key: _copy_staged_data(item) for key, item in value.items()}
    if type(value) is list: return [_copy_staged_data(item) for item in value]
    if type(value) is tuple: return tuple(_copy_staged_data(item) for item in value)
    if type(value) is set: return set(value)
    if _declared_activity_field(value) is not None:
        raise ValueError("native generation activity requires its declared owner field")
    return value


def _stage_owner_metadata(target, name, values):
    if (type(name) is not str or type(values) is not dict or
            any(type(field) is not str or field not in GENERATION_FIELDS for field in values)):
        raise ValueError("generation metadata contains an unsupported state field")
    # Publish all plain slots before a typed fork can acquire custody. A
    # returned activity can then be bound without growing either dictionary.
    row = dict.fromkeys(values)
    target[name] = row
    for field, value in values.items():
        if field in _ACTIVITY_FIELDS:
            if value is not None:
                if _declared_activity_field(value) != field:
                    raise ValueError("generation activity has another declared owner field")
                row[field] = value.fork()
        else:
            row[field] = _copy_staged_data(value)


class _InvocationField:
    def __init__(self, name): self.name = name
    def _state(self, owner):
        frame = _FRAME.get()
        return owner.__dict__ if frame is None else frame.state_for(owner)
    def __get__(self, owner, _type=None):
        if owner is None: return self
        state = self._state(owner)
        if self.name not in state: raise AttributeError(self.name)
        return state[self.name]
    def __set__(self, owner, value): self._state(owner)[self.name] = value
    def __delete__(self, owner):
        state = self._state(owner)
        if self.name not in state: raise AttributeError(self.name)
        del state[self.name]


class GenerationMetadataOwner:
    # nn.Module's ordinary metadata assignment delegates to these descriptors;
    # learned parameters and registered buffers are not routed through them.
    for _field in GENERATION_FIELDS:
        locals()[_field] = _InvocationField(_field)
    del _field


class GenerationInvocation:
    def __init__(self, named_owners, *, restored=None):
        self.owners, self.names, self.metadata = {}, {}, {}
        named_owners = tuple(named_owners)
        if any(not isinstance(owner, GenerationMetadataOwner) for _name, owner in named_owners):
            raise ValueError("generation frame contains an unscoped metadata owner")
        if len({name for name, _owner in named_owners}) != len(named_owners):
            raise ValueError("generation frame contains duplicate owner paths")
        if restored is not None and (type(restored) is not dict or set(restored) != {name for name, _owner in named_owners}):
            raise ValueError("generation metadata belongs to a different owner topology")
        for name, owner in named_owners:
            if type(name) is not str or id(owner) in self.owners:
                raise ValueError("generation frame owner identity is ambiguous")
            values = (restored[name] if restored is not None else
                {field: getattr(owner, field) for field in GENERATION_FIELDS if hasattr(owner, field)})
            if type(values) is not dict or any(key not in GENERATION_FIELDS for key in values):
                raise ValueError("generation metadata contains an unsupported state field")
            self.owners[id(owner)] = owner
            self.names[id(owner)] = name
            self.metadata[name] = copy_metadata(values)

    @classmethod
    def retained_for_best_work(cls, session, named_owners, *, restored=None):
        """Attach the actual partial frame before reading/forking its owners."""
        from .cooperative_generation import CooperativeNativeGeneration
        if (cls is not GenerationInvocation or type(session) is not CooperativeNativeGeneration
                or vars(session).get("invocation", session) is not None
                or vars(session).get("closed") is not False):
            raise ValueError("retained generation frame needs its original starting session")
        frame = object.__new__(GenerationInvocation)
        frame.owners, frame.names, frame.metadata = {}, {}, {}
        session.invocation = frame
        named_owners = tuple(named_owners)
        if any(not isinstance(owner, GenerationMetadataOwner) for _name, owner in named_owners):
            raise ValueError("generation frame contains an unscoped metadata owner")
        if len({name for name, _owner in named_owners}) != len(named_owners):
            raise ValueError("generation frame contains duplicate owner paths")
        if restored is not None and (type(restored) is not dict or set(restored) != {name for name, _owner in named_owners}):
            raise ValueError("generation metadata belongs to a different owner topology")
        for name, owner in named_owners:
            if type(name) is not str or id(owner) in frame.owners:
                raise ValueError("generation frame owner identity is ambiguous")
            values = (restored[name] if restored is not None else
                {field: getattr(owner, field) for field in GENERATION_FIELDS if hasattr(owner, field)})
            frame.owners[id(owner)] = owner
            frame.names[id(owner)] = name
            _stage_owner_metadata(frame.metadata, name, values)
        return frame

    def state_for(self, owner):
        if self.owners.get(id(owner)) is not owner:
            raise RuntimeError("native generation accessed an unowned decoder activity frame")
        return self.metadata[self.names[id(owner)]]

    @contextmanager
    def activate(self):
        token = _FRAME.set(self)
        try: yield self
        finally: _FRAME.reset(token)

    def snapshot(self):
        return copy_metadata(self.metadata)

    def snapshot_into(self, target):
        """Stage copies in the caller's owned empty snapshot even on failure."""
        if type(target) is not dict or target or target is self.metadata:
            raise ValueError("staged generation snapshot needs its own empty dictionary")
        for name, values in self.metadata.items():
            _stage_owner_metadata(target, name, values)
        return target

    def inherit_best_work_branch_from(self, original, decoder):
        """Bind a private timing fork to its original live branch, not saved DATA."""
        if (type(self) is not GenerationInvocation or type(original) is not GenerationInvocation
                or self is original or self.names != original.names
                or len(self.owners) != len(original.owners)
                or any(self.owners.get(key) is not owner for key, owner in original.owners.items())):
            raise ValueError("Best Work timing fork needs its original invocation owners")
        standard_field = "standard_best_pick_binding"
        connected_field = "connected_standard_best_pick_binding"
        ultra_field = "ultra_best_pick_branch_id"
        if any(name in vars(self) for name in (standard_field, connected_field, ultra_field,
                "ultra_working_source", "ultra_working_wave_source")):
            raise ValueError("Best Work timing fork cannot replace or borrow a separate working-source owner")
        original_state, cloned_state = original.state_for(decoder), self.state_for(decoder)
        standard, connected, branch = (vars(original).get(name) for name in (standard_field, connected_field, ultra_field))
        if standard is not None and connected is not None:
            raise ValueError("Best Work timing fork has incompatible branch bindings")
        if branch is not None and (type(branch) is not str or not branch or len(branch.encode("utf-8")) > 4096):
            raise ValueError("Best Work timing fork needs the bounded original branch identity")
        for activity_field, selector in (("last_generation_standard_activity", standard),
                                         ("last_generation_connected_standard_activity", connected)):
            original_activity, cloned_activity = original_state.get(activity_field), cloned_state.get(activity_field)
            if ((original_activity is None) != (cloned_activity is None)
                    or original_activity is not None and original_activity is cloned_activity):
                raise ValueError("Best Work timing fork needs an independent copy of the original branch activity")
            if selector is None and original_activity is None and cloned_activity is None:
                continue
            if activity_field == "last_generation_standard_activity":
                from .standard_regional_generation import StandardBestPickBinding, StandardGenerationActivity
                binding_type, activity_type = StandardBestPickBinding, StandardGenerationActivity
            else:
                from .standard_connected_runtime import ConnectedStandardBestPickBinding, ConnectedStandardActivity
                binding_type, activity_type = ConnectedStandardBestPickBinding, ConnectedStandardActivity
            if selector is not None and type(selector) is not binding_type:
                raise ValueError("Best Work timing fork requires the exact typed branch binding")
            selected = None if selector is None else selector.require(decoder)
            if selector is not None and branch is not None and selected != branch:
                raise ValueError("Best Work timing fork changed its original branch identity")
            for activity in (original_activity, cloned_activity):
                if activity is None: continue
                if type(activity) is not activity_type or activity.root() is not decoder or activity.closed:
                    raise ValueError("Best Work timing fork has foreign or retired branch activity")
                if activity_field == "last_generation_standard_activity":
                    owned = activity.binding
                    if owned is not None and type(owned) is not binding_type:
                        raise ValueError("Best Work timing fork has untyped Standard activity")
                    actual = None if owned is None else owned.require(decoder)
                else:
                    actual = activity.branch_id
                if actual != selected:
                    raise ValueError("Best Work timing fork changed a live branch activity's identity")
        ultra_activities = (original_state.get("last_generation_ultra_activity"), cloned_state.get("last_generation_ultra_activity"))
        if any(activity is not None for activity in ultra_activities):
            if ultra_activities[0] is ultra_activities[1]:
                raise ValueError("Best Work timing fork needs independent Ultra branch activity")
            from .ultra_native_cortical_runtime import UltraGenerationActivity
            for activity in ultra_activities:
                if (type(activity) is not UltraGenerationActivity or activity.root() is not decoder
                        or activity._closed or activity.branch_id != branch):
                    raise ValueError("Best Work timing fork has another Ultra invocation's activity")
        for name, value in ((standard_field, standard), (connected_field, connected), (ultra_field, branch)):
            if value is not None: setattr(self, name, value)
        if any(vars(original).get(name) is not None for name in ("ultra_working_source", "ultra_working_wave_source")):
            if not hasattr(decoder, "_ultra_native_cortical_registry"):
                raise ValueError("only actual Ultra activity may inherit an issued working-source reader")
            from .ultra_best_work_source import inherit_working_wave_source
            inherit_working_wave_source(self, original, decoder)

    def metadata_view(self):
        """Proof-only owned containers; activity stays original and read-only."""
        return copy_metadata(self.metadata, clone_activity=False)

    def close_ultra_activity(self):
        """Explicit activity lifetime only; ordinary metadata/schema unchanged."""
        try:
            close_generation_snapshot(self.metadata)
            capsule = vars(self).get("ultra_working_wave_source")
            if capsule is not None:
                from .ultra_best_work_source import UltraWorkingWaveSource
                if type(capsule) is not UltraWorkingWaveSource:
                    raise ValueError("Ultra frame has an unissued working-source retirement")
                capsule.close()
                del self.ultra_working_wave_source
        except BaseException as error:
            if vars(self).get("ultra_working_wave_source") is not None:
                error.ultra_frame_retirement_owner = self
            raise

    def __del__(self):
        try: self.close_ultra_activity()
        except BaseException: pass


if __package__:
    from .exact_prefix_reuse import register_native_pure_helpers as _register_pure_helpers
    _register_pure_helpers(globals())
