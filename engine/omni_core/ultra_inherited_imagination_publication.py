"""One preallocated actual Root-file observation, never a Group replay.

The real publisher keeps its FD/RAM until this exact observer acknowledges
the prepared consumer handoffs. Recovery only completes those handoffs; it
does not regenerate media, reselect an action, append SQL or repeat a Save.
"""
from __future__ import annotations

import copy
import threading
import weakref

from .ultra_inherited_imagination_files import digest


_KEY, _ISSUED = object(), weakref.WeakSet()


class InheritedImaginationPublication:
    def __init__(self, key, session, group, root_owner, intents):
        if key is not _KEY: raise TypeError("inherited publication requires its actual prepared source")
        from .ultra_complete_group import UltraCompleteStateGroup
        from .ultra_inherited_imagination import require_inherited_imagination_intent
        if type(group) is not UltraCompleteStateGroup or root_owner.brain is not session.root:
            raise TypeError("inherited publication needs its actual Root group owner")
        group.require_owner(root_owner)
        self.session, self.root, self.group, self.root_owner = session, session.root, group, root_owner
        self.thread, self.observation, self.parent, self.proof = threading.get_ident(), None, None, None
        self.phase, self.known, self.busy = "prepared", False, False
        self.file_selected_pending = False
        self.selected_file_parent = None
        self.intents, self.sources, self.completed = tuple(intents), {}, set()
        for intent in self.intents:
            require_inherited_imagination_intent(intent, session).require_selected(intent.action)
            if intent.phase != "intent-staged" or intent.child_parent is None:
                raise ValueError("inherited publication precedes its actual child stage")
            self.sources[intent] = (digest(intent.record), copy.deepcopy(intent.child_parent),
                copy.deepcopy(intent.source_ref), copy.deepcopy(intent.root_ref))
        _ISSUED.add(self)

    def mark_known(self):
        """Actual post-replace callback; NO fallible file/tensor/row reads."""
        if (self not in _ISSUED or threading.get_ident() != self.thread
                or self.session._imagination_commit_scope != (self.group, self.root_owner)
                or not self.session._committed or self.observation is None):
            raise ValueError("inherited publication lost its actual lexical Root callback")
        candidate = self.observation.proof()
        if candidate is None or self.observation.fate() != "selected":
            raise ValueError("inherited publication has no actual selected publisher candidate")
        parent = self.root.__dict__.get("ultra_state_manifest")
        if self.known and self.parent is not parent:
            raise ValueError("inherited publication cannot replace its original Root parent")
        self.parent, self.known = parent, True

    def commit(self, proof):
        """Original observer hook; fixed partial handoffs survive lost ACK."""
        from .root_metadata_publication import RootMetadataPublication
        if (self not in _ISSUED or threading.get_ident() != self.thread or self.busy
                or self.observation is None or self.observation.proof() is not proof
                or type(proof) is not RootMetadataPublication):
            raise ValueError("inherited observer changed its original prepared publisher")
        if self.proof is not None and self.proof is not proof:
            raise ValueError("inherited observer cannot adopt another Root Save")
        self.proof, self.busy = proof, True
        try:
            proof.require(self.root.engine_path)
            if not self.known:
                # Rename may have committed before its return ACK. Actual
                # FILE proof is not permission to replay the expired Complete
                # callback (memory/clock/model acknowledgement also lived
                # there). Preserve this distinct unresolved consumer fate.
                self.file_selected_pending = True
                self.selected_file_parent = proof.metadata.get("ultra_state")
                self.phase = "file-selected-unreconciled"
                from .offload import NeuralStateResourcePause
                error = NeuralStateResourcePause("selected inherited Root file awaits its actual original Complete-component acknowledgement",
                    {"paused": True, "recoverable": True, "inheritedPublicationPending": True,
                        "rootFileSelected": True, "completeAcknowledgementUnresolved": True})
                error.retirement_owner = self
                raise error
            proof.require_original_parent(self.parent)
            self.phase = "verifying"
            for intent in self.intents:
                if intent in self.completed: continue
                intent.acknowledge_root_publication(self)
                self.completed.add(intent)  # Fate before a later consumer/return ACK can fail.
            self.phase = "acknowledged"
        finally: self.busy = False

    def retry(self):
        if self not in _ISSUED or self.observation is None or threading.get_ident() != self.thread:
            raise ValueError("inherited publication has no actual retained observer")
        if self.observation.acknowledged: return
        fate = self.observation.resolve_fate()
        if fate != "selected":
            from .offload import NeuralStateResourcePause
            error = NeuralStateResourcePause("the original inherited Root publication retains unknown/unsettled file fate",
                {"paused": True, "recoverable": True, "inheritedPublicationPending": True})
            error.retirement_owner = self
            raise error
        self.observation.retry_notification()

    def reconcile_complete_disposition(self, receipt, component):
        """Only fixed known-fate latches from the SAME actual Complete actor."""
        from .ultra_complete_commit import require_complete_publication_disposition
        from .ultra_connected_execution import _RootPublicationLifetime
        resolution = self.session._complete_resolution
        if (self not in _ISSUED or type(resolution) is not _RootPublicationLifetime or resolution.state is not component
                or resolution.owner is not self.root_owner or resolution.group is not self.group
                or self.observation is None or threading.get_ident() != self.thread):
            raise ValueError("inherited publication cannot reconcile another actual Root/component lifetime")
        resolution.require_resolution(self.session)
        require_complete_publication_disposition(receipt, self.root_owner, global_root=True, settled=False, durable=True)
        if receipt.outcome != "selected" or component.receipt is not receipt:
            raise ValueError("inherited data handoff has no actual selected Root receiver receipt")
        if self.known and self.parent is not receipt.parent:
            raise ValueError("inherited publication cannot change its original selected Root parent")
        self.parent, self.known = receipt.parent, True
        self.file_selected_pending = False


def prepare_imagination_publication(session, group, root_owner, intents):
    value = InheritedImaginationPublication(_KEY, session, group, root_owner, intents)
    session._imagination_publications.append(value)  # Before observer admission/publication.
    return value


def require_imagination_publication(value, root, intent):
    if (type(value) is not InheritedImaginationPublication or value not in _ISSUED or value.root is not root
            or value.phase not in ("verifying", "acknowledged") or not value.busy or intent not in value.sources
            or value.observation is None or value.observation.proof() is not value.proof):
        raise TypeError("inherited handoff has no actual retained publication observer")
    value.proof.require(root.engine_path)
    value.proof.require_original_parent(value.parent)
    original = value.sources[intent]
    from .ultra_inherited_imagination import _INTENT_RECORDS, _ISSUED as intents
    issued = _INTENT_RECORDS.get(intent)
    if (intent not in intents or issued is None or intent.record is not issued[0] or issued[1] != original[0]
            or digest(intent.record) != original[0] or intent.source_ref != original[2] or intent.root_ref != original[3]):
        raise ValueError("inherited handoff changed its original prepared child/intent provenance")
    return original


def settle_imagination_publications(session):
    for value in tuple(session._imagination_publications):
        if value.observation is None:
            raise RuntimeError("inherited publication registration still owns its unfinished preparation")
        fate = value.observation.resolve_fate()
        if fate in ("old", "not-attempted"):
            session._imagination_publications.remove(value)
            continue
        value.retry()
        if value.observation.acknowledged:
            session._imagination_publications.remove(value)


__all__ = ["prepare_imagination_publication", "require_imagination_publication", "settle_imagination_publications"]
