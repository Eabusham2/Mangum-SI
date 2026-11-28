"""Keep a suspended Connected Mini cache on its original root/region pagers."""
from __future__ import annotations

from .execution_state_codec import ExecutionStateReader, ExecutionStateWriter
from .working_attention_paging import PagedTensorSequence, SavedActivityTensor, WorkingAttentionPager


_OWNER = "mini-connected-page-owner-v1"
_PAGE_KINDS = {"paged-sequence", "saved-activity"}


def _pagers(brain):
    from .mini_connected_decoder import require_mini_connected_hosts
    from .mini_native_forest import _ISSUED

    mount = getattr(brain, "_mini_connected_mount", None)
    if mount is None or mount.retiring or mount.checkpoint is None or mount.checkpoint.decoder is not brain.decoder:
        raise ValueError("Connected Mini cursor paging needs its original admitted mounted graph")
    mount.require_owner()
    hosted = require_mini_connected_hosts(brain.decoder, mount.checkpoint.links,
        {"sha256": mount.checkpoint.selected_root["architectureSha256"]})
    forests = tuple(_ISSUED.get(host.forest) for host in hosted)
    if any(forest is None or host.forest._closed or forest.weights is not host.memory.pager
            for forest, host in zip(forests, hosted, strict=True)):
        raise ValueError("Connected Mini cursor paging lost an original regional forest")
    pagers = (brain.working_attention_pager, *(forest.working for forest in forests))
    if (len(set(pagers)) != len(pagers) or brain.decoder.working_attention_pager is not pagers[0]
            or any(region.decoder.working_attention_pager is not pager
                for region, pager in zip(brain.decoder.regions, pagers[1:], strict=True))
            or any(type(pager) is not WorkingAttentionPager
                or pager.resource_policy is not brain.resource_policy or pager._closed or pager._closing for pager in pagers)):
        raise ValueError("Connected Mini cursor paging lost the original split resource owners")
    return pagers


class MiniConnectedCursorWriter(ExecutionStateWriter):
    def __init__(self, directory, brain, *, cancelled=None):
        super().__init__(directory, policy=brain.resource_policy, cancelled=cancelled)
        self.pagers = _pagers(brain)
        self.captured = {pager: set() for pager in self.pagers}

    def encode(self, value):
        if not isinstance(value, (PagedTensorSequence, SavedActivityTensor)):
            return super().encode(value)
        pager = value.pager
        if pager not in self.captured:
            raise ValueError("Connected Mini cursor cannot capture a foreign paging owner")
        with pager._state_lock:
            if any(page not in pager._pages for page in value.pages):
                raise ValueError("Connected Mini cursor lost one of its owned pages")
            self.captured[pager].update(value.pages)
        data = super().encode(value)
        return {"kind": _OWNER, "slot": self.pagers.index(pager), "value": data}

    def require_captured_pages(self):
        # No checkpoint can drop extra live pages belonging to a different
        # continuation, speculative sibling, or unrelated activity session.
        for pager, pages in self.captured.items():
            with pager._state_lock:
                if len(pages) != len(pager._pages) or any(page not in pager._pages for page in pages):
                    raise ValueError("Connected Mini suspension has uncaptured live working pages")


class MiniConnectedCursorReader(ExecutionStateReader):
    def __init__(self, directory, files, brain):
        self.pagers = _pagers(brain)
        super().__init__(directory, files, pager=self.pagers[0], device=brain.device, policy=brain.resource_policy)

    def decode(self, value):
        if type(value) is not dict or value.get("kind") != _OWNER:
            if type(value) is dict and value.get("kind") in _PAGE_KINDS:
                raise ValueError("Connected Mini cursor page lost its original paging slot")
            return super().decode(value)
        if set(value) != {"kind", "slot", "value"} or type(value["slot"]) is not int or not 0 <= value["slot"] < len(self.pagers):
            raise ValueError("Connected Mini cursor page names an unknown paging slot")
        selected = value["value"]
        if type(selected) is not dict or selected.get("kind") not in _PAGE_KINDS:
            raise ValueError("Connected Mini paging slot may own only exact paged activity")
        original, self.pager = self.pager, self.pagers[value["slot"]]
        try:
            return super().decode(selected)
        finally:
            self.pager = original
