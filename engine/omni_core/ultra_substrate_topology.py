"""Owned resident assembly metadata; composition arrays cannot mutate in place."""
from collections.abc import Mapping
from types import MappingProxyType


COMPOSITION_FIELDS = ("neuron_ids", "concept_ids", "child_assembly_ids", "statistical_anchor_ids")


def _value(key, value):
    if key == "ultra_episode":
        from .ultra_contextual_episodes import validate_episode_metadata
        return MappingProxyType(validate_episode_metadata(value))
    if key in COMPOSITION_FIELDS:
        if not isinstance(value, (list, tuple)) or any(type(item) is not str for item in value):
            raise ValueError("Ultra assembly composition must be an ordered identifier sequence")
        return tuple(value)
    return value


class UltraAssemblyRecord(dict):
    def __init__(self, owner, record):
        if not isinstance(record, Mapping): raise ValueError("Ultra assembly must be metadata")
        self._owner = owner
        super().__init__((key, _value(key, value)) for key, value in record.items())
    def _check(self):
        if getattr(self._owner, "_parameter_capability", None) is not None or self._owner._closed:
            raise RuntimeError("Ultra assembly topology is fenced/closed")
    def __setitem__(self, key, value): self._check(); super().__setitem__(key, _value(key, value))
    def __delitem__(self, key): self._check(); super().__delitem__(key)
    def update(self, *args, **kwargs):
        self._check()
        staged = {key: _value(key, value) for key, value in dict(*args, **kwargs).items()}
        super().update(staged)
    def clear(self): self._check(); super().clear()
    def pop(self, *args): self._check(); return super().pop(*args)
    def popitem(self): self._check(); return super().popitem()
    def setdefault(self, key, default=None):
        if key not in self: self[key] = default
        return self[key]
    def __ior__(self, other): self.update(other); return self


class UltraAssemblyRecords(list):
    def __init__(self, owner): self._owner = owner; super().__init__()
    def _check(self):
        if getattr(self._owner, "_parameter_capability", None) is not None or self._owner._closed:
            raise RuntimeError("Ultra assembly chronology is fenced/closed")
    def append(self, value): self._check(); super().append(UltraAssemblyRecord(self._owner, value))
    def extend(self, values):
        self._check(); staged = [UltraAssemblyRecord(self._owner, value) for value in values]; super().extend(staged)
    def insert(self, index, value): self._check(); super().insert(index, UltraAssemblyRecord(self._owner, value))
    def __setitem__(self, index, value):
        self._check()
        super().__setitem__(index, [UltraAssemblyRecord(self._owner, item) for item in value] if isinstance(index, slice) else UltraAssemblyRecord(self._owner, value))
    def __delitem__(self, index): self._check(); super().__delitem__(index)
    def clear(self): self._check(); super().clear()
    def pop(self, *args): self._check(); return super().pop(*args)
    def remove(self, value): self._check(); super().remove(value)
    def sort(self, *args, **kwargs): self._check(); super().sort(*args, **kwargs)
    def reverse(self): self._check(); super().reverse()
    def __iadd__(self, values): self.extend(values); return self
    def __imul__(self, count): self._check(); super().__imul__(count); return self
