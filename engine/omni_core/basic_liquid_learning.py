"""Closed CfC input/state completion guard; projection gradients stay native."""
from __future__ import annotations

import weakref

from .basic_autograd import BasicBackwardBinding,_KEY as _BINDING_KEY

_ISSUED=weakref.WeakSet()


def require_cfc_binding(value):
    from .basic_liquid import _FRAMES
    if type(value) is not BasicCfCBinding or value not in _ISSUED or value.frame not in _FRAMES or value.frame.guard is not value:
        raise TypeError("CfC backward has no actual private input/state gate binding")
    return value


class BasicCfCBinding(BasicBackwardBinding):
    def __init__(self,step,frame,joined):
        self.frame=frame;frame.guard=self;_ISSUED.add(self)
        super().__init__(_BINDING_KEY,step,frame.owner,joined)
    def require(self,owner):
        require_cfc_binding(self)
        if owner is not self.owner:raise RuntimeError("CfC completion gate has another actual owner")
        self.step.require_binding(self)
        if self.owner._canonical_state is not self.owner_state or self.step.source_token is not self.source:
            raise RuntimeError("CfC completion gate lost unchanged original projection source")
    def activity_identity(self,value):
        from .basic_autograd import _identity
        return _identity(value)
    def close(self):
        if not self._closed:self.frame.end_producer(self.step)
        return super().close()


def capture_cfc_guard(step,frame,joined):
    binding=BasicCfCBinding(step,frame,joined);step.retain_binding(binding);binding.prepare(joined)
    return binding
