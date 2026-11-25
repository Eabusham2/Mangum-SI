"""Application-facing views of real privately owned Ultra parent regions.

The descriptor records selected birth/source provenance. CURRENT learned
ownership and recursive checkpoint pointers belong to complete2, not to the
legacy sixteen-level shard protocol. This wrapper never reloads a parent or
owns a second model and closes only its own metadata lease.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from .ultra_connected_host import UltraConnectedBrainHost
from .ultra_private_parent import UltraPrivateParentSource


FORMAT = "omni-ultra-connected-regions"
VERSION = 1


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def validate_native_connected_regions(value):
    if (type(value) is not dict or set(value) != {"format", "formatVersion", "nativeOwnership", "regions", "sha256"}
            or value["format"] != FORMAT or type(value["formatVersion"]) is not int or value["formatVersion"] != VERSION
            or type(value["regions"]) not in (list, tuple) or not value["regions"]):
        raise ValueError("Ultra regions require their explicit complete-parent source descriptor")
    from .ultra_connected_complete_header import validate_connected_ownership
    ownership = validate_connected_ownership(value["nativeOwnership"])
    selected = tuple(component for component in ownership["components"] if component["regionId"] != ownership["bridgeRegionId"])
    if len(selected) != len(value["regions"]): raise ValueError("Ultra regions omitted a preserved parent component")
    for row, component in zip(value["regions"], selected):
        if (type(row) is not dict or set(row) != {"regionId", "parentId", "parentIds", "config", "sourceMetadataSha256", "sourceComplete"}
                or type(row["parentIds"]) not in (list, tuple)
                or row["regionId"] != component["regionId"] or tuple(row["parentIds"]) != tuple(component["parentIds"])
                or row["parentId"] not in row["parentIds"] or row["sourceMetadataSha256"] != component["completeSha256"]
                or type(row["config"]) is not dict or row["config"].get("hardware_tier") != "ultra-workstation"):
            raise ValueError("Ultra regions changed original component/source identity")
        source = row["sourceComplete"]
        if (type(source) is not dict or set(source) != {"format", "version", "pointer", "metadataSha256"}
                or source["format"] != "omni-ultra-complete-brain-state" or type(source["version"]) is not int or source["version"] != 1
                or type(source["metadataSha256"]) is not str or len(source["metadataSha256"]) != 64
                or any(char not in "0123456789abcdef" for char in source["metadataSha256"])):
            raise ValueError("Ultra regions require the selected original complete parent header")
        from .ultra_state_store import StatePointer
        pointer = StatePointer.from_record(source["pointer"])
        if pointer.owner_scope != "brain-ultra-complete:" + hashlib.sha256(row["parentId"].encode()).hexdigest():
            raise ValueError("Ultra regions selected another original complete owner")
    body = {key: item for key, item in value.items() if key != "sha256"}
    if hashlib.sha256(_canonical(body)).hexdigest() != value["sha256"]:
        raise ValueError("Ultra source region descriptor hash mismatch")
    return value


class UltraConnectedRegions:
    def __init__(self, host, sources, *, descriptor=None):
        sources = tuple(sources)
        if (type(host) is not UltraConnectedBrainHost or host._closed or len(sources) != len(host.result.parents)
                or any(type(source) is not UltraPrivateParentSource for source in sources)):
            raise ValueError("Ultra connected application views require actual private complete-source lifetimes")
        for source, parent, parent_host in zip(sources, host.result.parents, host.parent_hosts):
            original = source._immutable_source_custody or source
            if (source.region_id != parent.component.region_id or source.host is not parent_host
                    or source.policy is not host.resources.policy or original.metadata_sha256 != parent.component.complete_sha256):
                raise ValueError("Ultra application region is not its preserved same-RCC native source")
        self.host, self.sources, self.decoder, self.modalities = host, sources, host.result.decoder, host.result.modalities
        self.memories = {source.region_id: source.brain.memory for source in sources}
        self.nested = {source.region_id: source.brain._connected_regions for source in sources if source.brain._connected_regions is not None}
        originals = tuple(source._immutable_source_custody or source for source in sources)
        self.snapshot_metadata = {source.region_id: original.metadata for source, original in zip(sources, originals)}
        self.graph_sources = {source.region_id: Path(original.engine) for source, original in zip(sources, originals)}
        self.index_owners, self.attention_epoch, self._lease, self._closed = [], 0, None, False
        if descriptor is None:
            body = {"format": FORMAT, "formatVersion": VERSION, "nativeOwnership": host.result.domain.descriptor(),
                "regions": [{"regionId": source.region_id, "parentId": source.parent_id,
                    "parentIds": parent.component.parent_ids, "config": copy.deepcopy(original.metadata["config"]),
                    "sourceMetadataSha256": original.metadata_sha256, "sourceComplete": copy.deepcopy(original.metadata["ultra_state"])}
                    for source, original, parent in zip(sources, originals, host.result.parents)]}
            descriptor = {**body, "sha256": hashlib.sha256(_canonical(body)).hexdigest()}
        validate_native_connected_regions(descriptor)
        rows = descriptor["regions"]
        if any(row["regionId"] != source.region_id or row["parentId"] != source.parent_id
                or row["sourceMetadataSha256"] != original.metadata_sha256 or row["sourceComplete"] != original.metadata["ultra_state"]
                for row, source, original in zip(rows, sources, originals)):
            raise ValueError("restored Ultra source descriptor changed its selected immutable parent")
        size = 32768 + len(_canonical(descriptor)) * 4
        with host.result.domain.execution_read(kind="snapshot"):
            self._lease = host.resources.hooks().acquire(size, "Ultra connected application source descriptor")
            try: self._descriptor = copy.deepcopy(descriptor)
            except BaseException as error:
                try: self.close()
                except BaseException as cleanup:
                    cleanup.retirement_owner = self
                    raise cleanup from error
                raise

    @property
    def descriptor(self):
        if self._closed: raise RuntimeError("Ultra connected source views are closed")
        return copy.deepcopy(self._descriptor)

    def iter_memories(self, prefix=""):
        for region_id, memory in self.memories.items():
            key = prefix + region_id
            yield key, memory
            nested = self.nested.get(region_id)
            if nested is not None: yield from nested.iter_memories(key + "/")

    def graph_pointers(self):
        return {name: copy.deepcopy(memory.persistence_manifest) for name, memory in self.iter_memories()}

    def pointer_snapshot(self):
        return {"format": "omni-ultra-connected-pointer-convenience", "version": 1, "regions": self.graph_pointers()}

    def restore_pointers(self, snapshot):
        memories = dict(self.iter_memories())
        if (type(snapshot) is not dict or set(snapshot) != {"format", "version", "regions"}
                or snapshot["format"] != "omni-ultra-connected-pointer-convenience" or snapshot["version"] != 1
                or type(snapshot["regions"]) is not dict or set(snapshot["regions"]) != set(memories)):
            raise ValueError("Ultra pointer rollback lost an actual preserved memory owner")
        staged = {name: copy.deepcopy(value) for name, value in snapshot["regions"].items()}
        for name, memory in memories.items(): memory.persistence_manifest = staged[name]

    def stage_graphs(self, *args, **kwargs):
        raise ValueError("Ultra graphs must publish through recursive complete2, never native16 graph shards")

    def clear_attention(self, epoch):
        if type(epoch) is not int or epoch < 0: raise ValueError("Ultra attention epoch must be an exact nonnegative integer")
        with self.host.result.domain.execution_write(kind="learning"):
            return self._clear_under_writer(epoch)

    def _clear_under_writer(self, epoch):
        if any(not domain._execution_gate.owns("learning") for domain in self.host.result.domain.domains):
            raise RuntimeError("connected attention clear requires every actual held writer")
        result = {}
        for region in self.decoder.regions:
            region.liquid_state.zero_()
            region.router.reset_activity()
            key = region.identity.region_id
            result[key] = self.memories[key].clear_attention_activity(epoch)
            if key in self.nested: result[key]["nestedRegions"] = self.nested[key]._clear_under_writer(epoch)
        self.attention_epoch = epoch
        return result

    def close(self):
        if self._closed: return
        if self._lease is not None:
            try: self._lease.release()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self._lease = None
        self._closed = True


__all__ = ["UltraConnectedRegions", "validate_native_connected_regions"]
