"""Bind explicit Ultra owners to the app's existing shared RCC authority.

No second percentage, process-wide limit or alternate allowance is invented.
The real ResourcePolicy performs fresh measured-family admission and shared
ledger escrow. This is cooperative accounting, not an OS-enforced RSS cap or
physical page pin. Ordinary tiers never use this adapter.

RAM reservations remain conservative until their owner releases them; a file
owner must bind and commit each actual spill file with the returned native
lease. Merely obtaining a spill lease is not proof of durable file accounting.
"""
from __future__ import annotations

import threading
import weakref

from .offload import ResourcePolicy
from .ultra_temporal import ResourceHooks


_MAX_BYTES = (1 << 53) - 1
_DEVICE_KEY = object()
_DEVICE_CONTROLLERS = weakref.WeakKeyDictionary()
_DEVICE_ORIGINS = weakref.WeakKeyDictionary()
_DEVICE_CLIENTS = weakref.WeakKeyDictionary()
_DEVICE_CLIENT_CLOSED = weakref.WeakSet()
_DEVICE_CONTROLLER_CLOSED = weakref.WeakSet()
_DEVICE_CONTROLLER_LOCK = threading.RLock()
_DEVICE_SLOT = "_ultra_shared_device_controller"


class _SharedDeviceController:
    """The exact policy owns one allocator; hosts own explicit clients.

    Global witnesses contain only weak policy/controller/allocator references.
    In particular a WeakKeyDictionary value never owns its policy key through
    the allocator. A failed last close keeps the real policy slot and client,
    including every outstanding native storage/RAM lease, until explicit retry.
    """
    def __init__(self, key, policy):
        if key is not _DEVICE_KEY: raise TypeError("Ultra device controller has no caller issuer")
        from .ultra_device_resources import UltraDeviceResources
        self._policy = weakref.ref(policy)
        self.allocator = UltraDeviceResources(policy)
        self.clients, self.phase = {}, "open"
        _DEVICE_ORIGINS[self] = (self._policy, weakref.ref(self.allocator), self.clients, UltraDeviceResources.close)

    def require(self, *, retirement=False):
        origin = _DEVICE_ORIGINS.get(self)
        policy = self._policy()
        witness = None if policy is None else _DEVICE_CONTROLLERS.get(policy)
        if (origin is None or policy is None or origin[0] is not self._policy
                or origin[1]() is not self.allocator or origin[2] is not self.clients
                or witness is None or witness() is not self or policy.__dict__.get(_DEVICE_SLOT) is not self
                or self.allocator.policy is not policy or self.allocator.manager is not policy.device_resources
                or self.phase not in (("open", "retiring", "closed") if retirement else ("open",))
                or self.phase == "closed" and self not in _DEVICE_CONTROLLER_CLOSED):
            raise RuntimeError("Ultra shared allocator lost its exact original policy/controller custody")
        return policy


def _device_client(resources, *, retirement=False):
    origin = _DEVICE_CLIENTS.get(resources)
    if origin is None: return None
    reference, token, policy_ref = origin
    controller = reference()
    if controller is None or policy_ref() is not resources.policy:
        raise RuntimeError("Ultra allocator client lost its original policy/controller")
    controller.require(retirement=retirement)
    client = controller.clients.get(token)
    if client is None and resources not in _DEVICE_CLIENT_CLOSED and controller.phase == "open":
        # The private original client was published BEFORE its dictionary
        # mirror. Reconcile only that metadata-only constructor prefix.
        controller.clients[token] = weakref.ref(resources)
        client = controller.clients[token]
    if client is None or client() is not resources:
        raise RuntimeError("Ultra shared allocator client is not its actual issued lifetime")
    if resources._devices not in (None, controller.allocator):
        raise RuntimeError("Ultra allocator client cannot substitute foreign storage custody")
    return controller, token


def _join_device_client(resources):
    with _DEVICE_CONTROLLER_LOCK:
        if resources in _DEVICE_CLIENT_CLOSED:
            raise RuntimeError("Ultra device client has already explicitly retired")
        previous = _device_client(resources)
        if previous is not None:
            resources._devices = previous[0].allocator
            return resources._devices
        policy = resources.policy
        witness = _DEVICE_CONTROLLERS.get(policy)
        controller = None if witness is None else witness()
        slot = policy.__dict__.get(_DEVICE_SLOT)
        if controller is None:
            if slot is not None:
                origin = _DEVICE_ORIGINS.get(slot)
                if (origin is None or origin[0]() is not policy or origin[1]() is not slot.allocator
                        or origin[2] is not slot.clients or slot.clients or slot.phase != "open"):
                    raise RuntimeError("Ultra policy retains unresolved original device-controller custody")
                controller = slot  # Actual pre-client association lost only its mirror ACK.
                _DEVICE_CONTROLLERS[policy] = weakref.ref(controller)
            else:
                if witness is not None: _DEVICE_CONTROLLERS.pop(policy)
                controller = _SharedDeviceController(_DEVICE_KEY, policy)
                # No device/RCC callback runs during this metadata association.
                # Publish the original policy witness before issuing any client.
                policy.__dict__[_DEVICE_SLOT] = controller
                _DEVICE_CONTROLLERS[policy] = weakref.ref(controller)
        else:
            controller.require()
        token = object()
        _DEVICE_CLIENTS[resources] = (weakref.ref(controller), token, weakref.ref(policy))
        controller.clients[token] = weakref.ref(resources)
        resources._devices = controller.allocator
        return resources._devices


def _finish_device_client(resources):
    """Reconcile only an actual completed client/last-allocator close ACK."""
    if resources not in _DEVICE_CLIENT_CLOSED:
        raise RuntimeError("Ultra device client has no actual close acknowledgement")
    origin = _DEVICE_CLIENTS.get(resources)
    if origin is not None:
        controller = origin[0]()
        if origin[2]() is not resources.policy:
            raise RuntimeError("Ultra closed client lost its original metadata retirement witness")
        if controller is None:
            # The actual close ACK predates unlink. Once the policy slot was
            # removed its old controller may die before this client's final
            # weak metadata pop; retire only that already-closed mirror.
            _DEVICE_CLIENTS.pop(resources, None)
            resources._devices = None
            return
        actual = controller.clients.get(origin[1])
        if actual is not None and actual() is not resources:
            raise RuntimeError("Ultra client close refuses another constituent lifetime")
        controller.clients.pop(origin[1], None)
        if controller.phase == "closed":
            policy = resources.policy
            if controller.clients:
                raise RuntimeError("Ultra final allocator ACK still has an unretired client")
            slot = policy.__dict__.get(_DEVICE_SLOT)
            if slot is not None and slot is not controller:
                raise RuntimeError("Ultra final allocator ACK refuses another policy controller")
            witness = _DEVICE_CONTROLLERS.get(policy)
            if witness is not None and witness() is not controller:
                raise RuntimeError("Ultra final allocator ACK refuses a foreign controller witness")
            if slot is controller: policy.__dict__.pop(_DEVICE_SLOT)
            if witness is not None: _DEVICE_CONTROLLERS.pop(policy)
            _DEVICE_ORIGINS.pop(controller, None)
        _DEVICE_CLIENTS.pop(resources, None)
    resources._devices = None


def _close_device_client(resources):
    with _DEVICE_CONTROLLER_LOCK:
        if resources in _DEVICE_CLIENT_CLOSED:
            _finish_device_client(resources)
            return
        current = _device_client(resources, retirement=True)
        if current is None:
            if resources._devices is not None:
                raise RuntimeError("Ultra resources cannot close an unissued device allocator")
            _DEVICE_CLIENT_CLOSED.add(resources)
            return
        controller, _token = current
        if controller in _DEVICE_CONTROLLER_CLOSED:
            controller.phase = "closed"
        elif len(controller.clients) == 1:
            controller.phase = "retiring"  # Refuse new clients BEFORE fallible native/RCC cleanup.
            try:
                _DEVICE_ORIGINS[controller][3](controller.allocator)
            except BaseException as error:
                error.retirement_owner = resources
                raise
            _DEVICE_CONTROLLER_CLOSED.add(controller)
            controller.phase = "closed"
        elif controller.phase != "open":
            raise RuntimeError("Ultra retiring allocator cannot detach an unrelated constituent")
        # This private ACK follows real allocator.close on the last client;
        # earlier clients retire ONLY their own metadata, never shared leases.
        _DEVICE_CLIENT_CLOSED.add(resources)
        _finish_device_client(resources)


def _request(byte_count, purpose):
    if type(byte_count) is not int or not 0 <= byte_count <= _MAX_BYTES:
        raise ValueError("Ultra RCC requires a nonnegative safe integer byte count")
    if not isinstance(purpose, str) or not purpose or len(purpose) > 512 or any(ord(c) < 32 for c in purpose):
        raise ValueError("Ultra RCC requires a bounded allocation purpose")


class UltraHostResources:
    """One brain's real allocation policy, reused by all native Ultra owners."""

    def __init__(self, policy: ResourcePolicy):
        if not isinstance(policy, ResourcePolicy) or policy.hardware_tier != "ultra-workstation":
            raise ValueError("Ultra host resources require an explicit Ultra ResourcePolicy")
        self.policy = policy
        self._device_lock, self._devices = threading.RLock(), None
        self._operator_routing = None
        self._closed, self._closing = False, False

    def device_allocator(self):
        """Resolve the same brain's admitted device owner only when requested."""
        with self._device_lock:
            if self._closed or self._closing: raise RuntimeError("Ultra host resource lifetime is closed or retiring")
            return _join_device_client(self)

    def operator_router(self):
        """Metadata and transient operators owned by this existing host."""
        with self._device_lock:
            if self._closed or self._closing: raise RuntimeError("Ultra operator resource lifetime is closed or retiring")
            from .ultra_cpu_projection import UltraOperatorRouter
            current = self._operator_routing
            if current is None or current.closed:
                current = self._operator_routing = UltraOperatorRouter(self)
            if type(current) is not UltraOperatorRouter or current.host is not self or current.policy is not self.policy:
                raise RuntimeError("Ultra operator router lost its actual resource owner")
            return current

    def reserve_ram(self, byte_count: int, purpose: str):
        _request(byte_count, purpose)
        if self._closed or self._closing: raise RuntimeError("Ultra host resource lifetime is closed or retiring")
        from .ultra_source_initialization import source_resource_reservation
        return source_resource_reservation(self, "ram", byte_count, purpose)

    def hooks(self) -> ResourceHooks:
        """Owner-scoped leases for packed/activity/queue/scratch components."""
        return ResourceHooks(self.reserve_ram, device_allocator=self.device_allocator)

    def retry_device_cleanup(self):
        with self._device_lock:
            if self._devices is not None: self._devices.retry_cleanup()

    def close(self):
        with self._device_lock:
            if self._closed: return
            self._closing = True
            if self._operator_routing is not None:
                self._operator_routing.close()
                self._operator_routing = None
            _close_device_client(self)
            self._closed = True

    def temporary(self, byte_count: int, purpose: str):
        """A native RAM lease/context for bounded snapshot and I/O scratch."""
        return self.reserve_ram(byte_count, purpose)

    def reserve_spill(self, byte_count: int, purpose: str):
        """Return the native bind/commit/release lease; never write a file."""
        _request(byte_count, purpose)
        if self._closed or self._closing: raise RuntimeError("Ultra host resource lifetime is closed or retiring")
        from .ultra_source_initialization import source_resource_reservation
        return source_resource_reservation(self, "spill", byte_count, purpose)

    def status(self):
        """Report the existing measured policy, not synthesized free capacity."""
        return self.policy.status(fresh_memory_sample=True)


# Optional pure-prefix timing may use only these original same-host resource
# callbacks; pin definitions rather than trusting a first cache encounter.
from .exact_prefix_reuse import _register_canonical_pure as _register_prefix_resources
_register_prefix_resources(ResourceHooks, fields=("acquire",))
_register_prefix_resources(UltraHostResources, fields=("reserve_ram", "device_allocator"))
from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())
