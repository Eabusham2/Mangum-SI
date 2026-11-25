"""Actual prepared-media boundary and private, typed effect routing.

An absent/unarmed controller executes the original prepared producer once.
Renderer/server data cannot install a scope or choose a private output path.
No neural work, filesystem access or model initialization occurs on import.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_SCOPE = ContextVar("native_whole_media_artifact_scope", default=None)


@contextmanager
def media_artifact_scope(scope):
    token = _SCOPE.set(scope)
    try: yield scope
    finally: _SCOPE.reset(token)


def measured_media_artifact(brain, prepared, producer, preview, directory, cancelled, started_at):
    current = _SCOPE.get()
    if current is not None: raise RuntimeError("nested whole-media publication boundary is unsupported")
    controller = getattr(brain, "_native_operation_auto", None)
    if controller is None or getattr(controller, "consume_media", None) is None:
        return producer(prepared["idea"], preview, directory, cancelled, started_at)
    return controller.consume_media(brain, prepared, producer, preview, directory, cancelled, started_at)


def media_artifact_directory(brain, owned):
    scope = _SCOPE.get()
    if scope is not None and scope.brain() is brain and scope.private:
        return scope.artifact_directory()
    from spontaneous_output import checked_output_directory
    return checked_output_directory(brain.engine_path, owned)


def observe_media_preview(brain, progress, neural, mime_type, payload, details):
    scope = _SCOPE.get()
    if scope is not None and scope.brain() is brain: scope.preview(progress, neural, mime_type, payload, details)


def observe_media_output(brain, role, neural):
    scope = _SCOPE.get()
    if scope is not None and scope.brain() is brain: scope.output(role, neural)


def media_resource_pause(brain, value):
    scope = _SCOPE.get()
    if scope is not None and scope.brain() is brain and scope.private:
        scope.resource_paused = True
    else:
        brain.resource_pause = value


def inherited_media_storage(owner, byte_count, role):
    """Only the actual inherited issuer may retain a storage constructor."""
    scope = _SCOPE.get()
    if scope is None: return None
    from .ultra_inherited_imagination_job import _ArtifactEffects, _EFFECTS
    if type(scope) is not _ArtifactEffects or scope not in _EFFECTS: return None
    return scope.register_storage(owner, byte_count, role)


def close_inherited_media_storage(owner):
    value = owner.__dict__.get("_inherited_storage")
    if value is None: return False
    from .ultra_inherited_imagination_job import require_native_media_storage_registration
    return require_native_media_storage_registration(value).retain_close(owner)


def require_inherited_media_storage_write(owner):
    """Original live producer + fresh local drive selection, not DATA flags."""
    value = owner.__dict__.get("_inherited_storage")
    if value is None: return
    from .ultra_inherited_imagination_job import require_native_media_storage_registration
    require_native_media_storage_registration(value).require_write(owner)


def retain_inherited_media_artifact(brain, path):
    """Stop keeps only this actual original producer's private output bytes."""
    scope = _SCOPE.get()
    if scope is None: return False
    from .ultra_inherited_imagination_job import _ArtifactEffects, _EFFECTS
    if type(scope) is not _ArtifactEffects or scope not in _EFFECTS or scope.brain() is not brain: return False
    scope.require_storage_context()
    return scope.owns_pending_artifact(path)


@contextmanager
def media_payload_write(path, byte_count):
    scope = _SCOPE.get()
    if scope is None or not scope.private:
        yield None
    else:
        with scope.payload_write(path, byte_count) as writer: yield writer
