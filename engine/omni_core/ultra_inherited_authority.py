"""Exact source-custody authority for already recorded inherited tool timing.

This capability authenticates a selected complete parent and its immutable
capsule/alias table. It grants no tool execution, model mutation or receipt
reauthoring. A warm session separately owns genuinely newly emitted effects.
"""
from __future__ import annotations

import copy
import threading


_KEY = object()


class UltraInheritedObservationAuthority:
    def __init__(self, key, root, source, selected, entry, manifest, original_manifest):
        if key is not _KEY:
            raise ValueError("inherited observation authority requires exact selected native source custody")
        from .ultra_inherited_binding import actual_inherited_source
        from .ultra_private_parent import UltraPrivateParentSource
        from .connected_execution import _inside, _digest
        from .ultra_connected_execution_files import capsule_action_receipts, validate_alias_receipts
        if (actual_inherited_source(root, entry) is not source or type(selected) is not UltraPrivateParentSource
                or not selected._read_only_original or selected.source_engine != selected.engine
                or selected.policy is not root.resource_policy or selected.parent_id != entry["parentId"]):
            raise ValueError("inherited observation authority has no actual original/current private source proof")
        resumed = "resumeEnginePath" in entry
        if (selected.engine != _inside(root.storage_path, entry["resumeEnginePath" if resumed else "sourceEnginePath"])
                or _digest(manifest) != entry["resumeManifestSha256" if resumed else "sourceManifestSha256"]
                or manifest["brainId"] != entry["parentId"] or manifest["frontier"]["turnId"] != entry["originalTurnId"]):
            raise ValueError("inherited observation authority selected another exact source frontier")
        selected.validate()
        aliases = []
        if resumed:
            proof = entry["ultraNativeResume"]
            if selected.metadata_sha256 != proof["currentMetadataSha256"] or selected.metadata["ultra_state"] != proof["currentParent"]:
                raise ValueError("inherited observations lost their selected complete CURRENT parent")
            validate_alias_receipts(proof, manifest, original_manifest, executing=True)
            aliases = proof.get("actionAliases", [])
        inline_protocols = {}
        routes = capsule_action_receipts(manifest, inline_protocols=inline_protocols)
        for action in manifest["worker"]["actions"]:
            identifier = action.get("actionId", action.get("id"))
            if routes.get(identifier) != tuple(action.get(key) for key in ("kind", "toolId", "action")):
                raise ValueError("inherited observation action differs from its original encoded ledger")
        inbox = manifest["worker"].get("inbox")
        receipts = {} if inbox is None else inbox.get("receipts")
        if type(receipts) is not dict:
            raise ValueError("inherited observations need their exact recorded inbox receipt table")
        self._key, self.thread, self.closed = key, threading.get_ident(), False
        self.root, self.source, self.selected = root, source, selected
        self.entry, self.manifest_sha = copy.deepcopy(entry), _digest(manifest)
        self.routes, self.aliases = routes, {row["sourceActionId"]: copy.deepcopy(row) for row in aliases}
        self.inline_protocols = inline_protocols
        self.receipts = copy.deepcopy(receipts)
        self.original_action_ids = frozenset(action.get("actionId", action.get("id"))
            for action in original_manifest["worker"]["actions"])

    def require_observation_authority(self, observation, *, brain_id, turn_id, brain=None):
        from .ultra_inherited_binding import actual_inherited_source
        from .chat_tool_observation import _tool
        if (self._key is not _KEY or self.closed or self.thread != threading.get_ident()
                or brain_id != self.entry["parentId"] or turn_id != self.entry["originalTurnId"]
                or brain is not None and brain is not self.source.brain
                or actual_inherited_source(self.root, self.entry) is not self.source
                or type(observation) is not dict or observation.get("brainId") != brain_id or observation.get("turnId") != turn_id):
            raise ValueError("inherited timing authority is foreign, expired or outside the actual source turn")
        self.selected.validate()
        prior = self.receipts.get(observation.get("observationId"))
        closed = {key: value for key, value in observation.items() if key != "payloadJson"}
        if prior != closed:
            raise ValueError("inherited timing is not the exact selected capsule's recorded observation receipt")
        action_id = observation.get("neuralActionId")
        route = self.routes.get(action_id)
        imagined = route is not None and route == ("imagine", "modality.imagine", "generate")
        saved_best_work = self.inline_protocols.get(action_id)
        expected = None if saved_best_work is None else saved_best_work[1]
        if expected is None and route is not None and (route[0] == "tool" or imagined):
            expected = (_tool(route[1]), route[2])
        if expected is None or expected != (_tool(observation.get("toolId")), observation.get("action")):
            raise ValueError("inherited timing no longer matches its exact encoded source action route")
        if imagined:
            proof = self.entry.get("ultraNativeResume")
            if (proof is None or proof["version"] < 4
                    or not any(row["sourceActionId"] == action_id for row in proof["imaginationIntents"])):
                raise ValueError("inherited media timing has no exact authenticated source intent receipt")
        timing = observation.get("ultraTiming")
        if type(timing) is not dict:
            raise ValueError("inherited timing authority cannot invent missing original timing")
        author = timing.get("brainId")
        if author != brain_id:
            alias = self.aliases.get(action_id)
            if alias is None or alias["rootBrainId"] != author:
                raise ValueError("foreign inherited timing has no exact original root-effect alias proof")
        return author, observation["executionId"]

    def close(self):
        if self.closed: return
        self.selected.close()
        self.closed = True


def selected_observation_authority(root, source, selected, entry, manifest, original_manifest):
    """Repository-only issuer; all current ownership/provenance is rechecked."""
    return UltraInheritedObservationAuthority(_KEY, root, source, selected, entry, manifest, original_manifest)


__all__ = ["UltraInheritedObservationAuthority", "selected_observation_authority"]
