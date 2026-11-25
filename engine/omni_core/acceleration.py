"""Installation execution policy, kept out of learned and persisted brain state."""

from contextlib import contextmanager
from contextvars import ContextVar


_ENABLED = ContextVar("omni_acceleration_enabled", default=True)


# Use the exact C getter. Runtime purity proofs can retain this stable binding
# without following a new Python callback in every caller's code graph.
acceleration_enabled = _ENABLED.get


@contextmanager
def acceleration_scope(enabled: bool):
    if type(enabled) is not bool:
        raise TypeError("acceleration policy must be a boolean")
    # Nested work may narrow the installation choice, never override Off.
    token = _ENABLED.set(_ENABLED.get() and enabled)
    try:
        yield
    finally:
        _ENABLED.reset(token)
