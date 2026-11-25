"""Closed native pending-source union, never an extension callback protocol.

Visible chat and autonomous idle speech have different source/continuation
schemas. Only their exact repository-owned publication classes may join the
same complete-parent CAS; neither is relabelled as the other.
"""
from __future__ import annotations


CHAT_SLOT = "_ultra_pending_execution_publication"
IDLE_SLOT = "_ultra_pending_idle_speech_publication"
IDLE_FIELD = "ultra_idle_speech"
IDLE_MANIFEST = "_ultra_idle_speech_manifest"


def pending_field(publication):
    from .ultra_execution_checkpoint import UltraExecutionPublication
    if type(publication) is UltraExecutionPublication: return "ultra_execution"
    from .idle_speech import UltraIdleSpeechPublication
    if type(publication) is UltraIdleSpeechPublication: return IDLE_FIELD
    raise ValueError("complete native pending state needs its exact chat or idle-speech publication owner")


def pending_source(brain):
    chat, idle = brain.__dict__.get(CHAT_SLOT), brain.__dict__.get(IDLE_SLOT)
    if chat is not None and idle is not None:
        raise ValueError("one brain cannot publish ambiguous chat and idle-speech continuations together")
    source = chat if chat is not None else idle
    if source is None: return None
    field = pending_field(source)
    if (source.brain is not brain or not source.active
            or (field == "ultra_execution") != (chat is not None)):
        raise ValueError("complete native pending source changed its actual brain or typed slot")
    return source


def pending_tensor_leaves(publication):
    field = pending_field(publication)
    if field == "ultra_execution":
        from .ultra_execution_checkpoint import execution_tensor_leaves
        return execution_tensor_leaves(publication)
    return publication.tensor_leaves()


def guard_idle_source(brain, publication):
    if brain.__dict__.get(IDLE_MANIFEST) is None and (publication is None or pending_field(publication) != IDLE_FIELD):
        return
    from .idle_speech import guard_complete_idle_speech
    guard_complete_idle_speech(brain, pending=publication)


def bind_pending_metadata(publication, brain, binding, metadata):
    field = pending_field(publication)
    other = IDLE_FIELD if field == "ultra_execution" else "ultra_execution"
    if metadata.get(other) is not None:
        raise ValueError("a complete parent cannot silently replace another durable native continuation kind")
    metadata[field] = publication.bound_record(brain, binding)
    if field == IDLE_FIELD:
        from .idle_speech import validate_idle_speech_record
        validate_idle_speech_record(metadata[field], brain_id=brain.brain_id)
        metadata["files"]["idleSpeech"] = "idle-speech/"


def adopt_idle_metadata(brain, metadata):
    from .idle_speech import adopt_idle_speech_metadata
    adopt_idle_speech_metadata(brain, metadata)
    if not brain.__dict__.get("_completed_idle_speech"): brain.__dict__.pop("_completed_idle_speech", None)
    from .idle_steering import adopt_idle_cognition_metadata
    adopt_idle_cognition_metadata(brain, metadata)


def idle_completion_source(brain):
    from .idle_speech import IdleSpeechCompletion, COMPLETION_SLOT
    from .idle_steering import IdleCognitionCompletion, COGNITION_SLOT
    speech, cognition = brain.__dict__.get(COMPLETION_SLOT), brain.__dict__.get(COGNITION_SLOT)
    if speech is not None and cognition is not None:
        raise ValueError("native checkpoint cannot acknowledge ambiguous idle completion kinds")
    source = speech if speech is not None else cognition
    if source is not None:
        if type(source) is not (IdleSpeechCompletion if speech is not None else IdleCognitionCompletion) or source.brain is not brain:
            raise ValueError("native idle completion has another exact live source owner")
        source.validate()
    return source


def validate_idle_completion_source(brain, source, metadata):
    if idle_completion_source(brain) is not source:
        raise ValueError("native idle completion changed before actual complete-parent CAS")
    if source is not None:
        from .idle_steering import IdleCognitionCompletion
        field = "completed_idle_handoffs" if type(source) is IdleCognitionCompletion else "completed_idle_speech"
        if source.receipt not in metadata.get(field, []):
            raise ValueError("native idle completion is absent from its actual complete metadata")


def publish_idle_reference(brain, metadata):
    """Callback-free adoption AFTER the real complete parent was replaced."""
    brain.__dict__[IDLE_MANIFEST] = metadata.get(IDLE_FIELD)
    if brain.__dict__.get("_idle_speech_completion") is not None:
        from .idle_speech import acknowledge_idle_completion
        acknowledge_idle_completion(brain, metadata)
    if brain.__dict__.get("_idle_cognition_handoff_completion") is not None:
        from .idle_steering import acknowledge_idle_cognition_completion
        acknowledge_idle_cognition_completion(brain, metadata)


__all__ = ["pending_source", "pending_field", "pending_tensor_leaves", "guard_idle_source",
    "bind_pending_metadata", "adopt_idle_metadata", "publish_idle_reference", "idle_completion_source", "validate_idle_completion_source",
    "CHAT_SLOT", "IDLE_SLOT", "IDLE_FIELD", "IDLE_MANIFEST"]
