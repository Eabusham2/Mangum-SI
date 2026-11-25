"""Paired native holdout noise, without touching any process/brain RNG.

The scope accepts only the actual published six-root Ultra host closure. Its
CPU generator is transient admitted probe activity, never learned authority or
a substitute model. Each registered window gets the same seed before/after a
candidate change, even when private training advanced the brain's own RNG.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import threading

import torch


_ACTIVE = ContextVar("ultra_evolution_paired_probe", default=None)
_ADMITTING = object()


def actual_native_host(brain):
    host = brain.__dict__.get("_ultra_native_host")
    if host is None: return None
    from .ultra_native_brain_host import UltraNativeBrainHost, MODULE_NAMES
    from .ultra_connected_host import UltraConnectedBrainHost
    if (type(host) not in (UltraNativeBrainHost, UltraConnectedBrainHost) or host._closed or
            host.result is None or host.resources.policy is not brain.resource_policy or
            brain.core_pager is not host.core_pager or brain.memory is not host.result.module.memory or
            any(getattr(brain, name) is not getattr(host.result.module, name) for name in MODULE_NAMES)):
        raise ValueError("native probe requires its actual open same-policy six-root host")
    return host


class _Probe:
    def __init__(self, brain, host, domain, generator):
        self.brain, self.host, self.domain, self.generator = brain, host, domain, generator
        self.thread, self.busy, self.closed = threading.get_ident(), False, False

    def require(self, domain):
        if (self.closed or self.busy or self.thread != threading.get_ident() or
                _ACTIVE.get() is not self or domain is not self.domain or
                actual_native_host(self.brain) is not self.host):
            raise RuntimeError("paired native probe RNG is foreign, busy or no longer active")

    @contextmanager
    def draw(self, domain):
        self.require(domain)
        self.busy = True
        try: yield self.generator
        finally: self.busy = False


@contextmanager
def native_holdout_randomness(brain, seed):
    """One real registered media window; no global RNG snapshot/reset."""
    if type(seed) is not int or not 0 <= seed < (1 << 63):
        raise ValueError("native holdout seed must be a nonnegative int63")
    if torch.is_grad_enabled():
        raise RuntimeError("paired native holdout noise is read-only activity")
    if _ACTIVE.get() is not None:
        raise RuntimeError("paired native holdout scopes cannot reenter")
    host = actual_native_host(brain)
    if host is None: raise ValueError("paired native holdout noise needs a published native host")
    from .ultra_native_factory import REGISTRY_DOMAIN
    domain = brain.decoder.__dict__.get(REGISTRY_DOMAIN)
    expected = getattr(host.result, "registry_domain", getattr(host.result, "domain", None))
    if domain is not expected: raise ValueError("native holdout domain differs from its exact host closure")
    lease = token = scope = None
    with domain.execution_read(kind="paired-holdout-randomness"):
        try:
            token = _ACTIVE.set(_ADMITTING)
            # The generator's small state and the guard are retained for the
            # whole window. Every produced tensor has its own real admission.
            lease = host.resources.hooks().acquire(65536, "Ultra paired native holdout private RNG")
            generator = torch.Generator(device="cpu").manual_seed(seed)
            scope = _Probe(brain, host, domain, generator)
            _ACTIVE.set(scope)
            yield scope
        finally:
            if scope is not None: scope.closed = True
            if token is not None: _ACTIVE.reset(token)
            if lease is not None:
                try: lease.release()
                except BaseException as error:
                    host._retire(lease)
                    error.retirement_owner = host
                    raise


def current_probe(domain):
    probe = _ACTIVE.get()
    if probe is not None:
        if type(probe) is not _Probe: raise RuntimeError("paired native probe admission cannot reenter")
        probe.require(domain)
    return probe


__all__ = ["actual_native_host", "native_holdout_randomness"]
