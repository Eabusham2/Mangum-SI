"""Owned CPU-input/CPU-I64 Vulkan projection on the selected Metal GPU.

This does not register a Torch device or create another memory pool. The
existing MPS physical grant, driver counter, RAM escrow and measured operation
selection own the optional native session. No compile/download occurs here.
The Linux verification seam is separate; ordinary Linux dispatch remains off.
"""
from __future__ import annotations

from contextvars import ContextVar
import ctypes
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from typing import NamedTuple

import torch


SOURCES = ("packed_vulkan_integer.h", "packed_vulkan_integer.comp", "packed_vulkan_integer.cpp")
LIBRARY, SHADER, RUNTIME, LICENSE = ("omni_vulkan_packed_integer.dylib", "packed_vulkan_integer.spv",
    "libMoltenVK.dylib", "MoltenVK-LICENSE.txt")
BUFFER_BYTES, METADATA_BYTES = 2097152 + 65536, 65536
_LOADING_SCOPE = ContextVar("owned_vulkan_integer_loader", default=None)
_KEY, _CANCEL = object(), ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
_EXPORTS = ("omni_vulkan_integer_metal_registry_id", "omni_vulkan_integer_create",
    "omni_vulkan_integer_project", "omni_vulkan_integer_poll", "omni_vulkan_integer_destroy",
    "omni_vulkan_integer_allocated_bytes", "omni_vulkan_integer_registry_id")
_UNAVAILABLE = False


class VulkanUnavailable(RuntimeError):
    pass


class _Kernel(NamedTuple):
    library: object
    bindings: object
    shader: bytes
    runtime: bytes
    fingerprint: tuple


class _LinuxBinding(NamedTuple):
    kernel: _Kernel
    physical_uuid: bytes
    loader_identity: tuple


def load_owned_linux_vulkan(module_owner):
    """Map the checked shim under a real window; never start GPU work.

    A future separately qualified dispatcher must still recheck the system
    loader, create with this UUID, and verify the returned native identity
    and resource receipts. Returning a binding is not device qualification.
    """
    from .native_device_residency import NativeModuleResidency, require_native_module_scope
    scope = require_native_module_scope(module_owner)
    if (sys.platform != "linux" or type(scope.observer) is not NativeModuleResidency
            or getattr(torch.version, "hip", None) is not None):
        return None  # No proven non-NVML/shared-memory Vulkan observer yet.
    from .linux_vulkan_artifacts import file_identity, selected_discrete_uuid, verify_linux_bundle
    runner = scope.window.owner
    uuid = selected_discrete_uuid(scope.grant, runner.row)
    if uuid is None or scope.grant["execution_device"] != runner.device:
        return None
    try:
        bundle = verify_linux_bundle(Path(__file__).resolve().parent, platform.machine().lower(),
            source_identity=source_identity)
    except (OSError, ValueError, TypeError, RuntimeError):
        return None  # Missing/changed/unverified artifacts leave the real target route alone.
    scope.library_loading()  # Admission precedes mapping even when no driver is started.
    try:
        if file_identity(bundle.binary) != bundle.binary_identity or file_identity(bundle.loader) != bundle.loader_identity:
            return None
        library = ctypes.CDLL(str(bundle.binary))
        library.omni_vulkan_integer_abi.argtypes = []
        library.omni_vulkan_integer_abi.restype = ctypes.c_int
        if library.omni_vulkan_integer_abi() != 1:
            return None
        exports = ("omni_vulkan_integer_create_linux_uuid", "omni_vulkan_integer_linux_uuid",
            "omni_vulkan_integer_project", "omni_vulkan_integer_poll", "omni_vulkan_integer_destroy",
            "omni_vulkan_integer_allocated_bytes")
        pointer, length = ctypes.c_void_p, ctypes.c_uint64
        prototypes = ([pointer, pointer, length, pointer, length, pointer], [pointer, pointer, length],
            [pointer] * 4 + [ctypes.c_int64] * 3 + [pointer] * 3, [pointer], [pointer], [pointer, pointer])
        for name, prototype in zip(exports, prototypes):
            function = getattr(library, name)
            function.argtypes, function.restype = prototype, ctypes.c_int
        if file_identity(bundle.binary) != bundle.binary_identity or file_identity(bundle.loader) != bundle.loader_identity:
            return None
        from .basic_kernel_bindings import capture_basic_kernel_bindings
        kernel = _Kernel(library, capture_basic_kernel_bindings(library, exports), bundle.shader,
            os.fsencode(bundle.loader), bundle.fingerprint)
    except (OSError, AttributeError, TypeError, ValueError):
        return None
    scope.loaded(kernel)
    return _LinuxBinding(kernel, uuid, bundle.loader_identity)


def _bound(kernel):
    from .basic_kernel_bindings import require_basic_kernel_bindings
    if type(kernel) is not _Kernel:
        raise TypeError("Vulkan projection requires its original verified native binding")
    return require_basic_kernel_bindings(kernel.bindings, kernel.library)


class _LinuxSession:
    """The original runner/window owns this context, including unresolved acknowledgements."""
    def __init__(self, binding, key):
        if key is not _KEY or type(binding) is not _LinuxBinding:
            raise TypeError("Linux Vulkan requires its original admitted binding")
        self.binding, self.kernel = binding, binding.kernel
        self.context, self.pid = ctypes.c_void_p(), os.getpid()
        self.creating = self.destroy_unknown = self.ready = False
        self.allocated = 0

    @property
    def settled(self):
        return not self.context.value and not self.creating and not self.destroy_unknown

    def _require_current(self, scope):
        from .linux_vulkan_artifacts import file_identity, selected_discrete_uuid
        scope.require()
        runner = scope.window.owner
        if (self.pid != os.getpid() or scope.kernel is not self.kernel
                or scope.window.vulkan_session is not self or runner._vulkan_session is not self
                or selected_discrete_uuid(scope.grant, runner.row) != self.binding.physical_uuid
                or file_identity(Path(os.fsdecode(self.kernel.runtime))) != self.binding.loader_identity):
            raise VulkanUnavailable("Linux Vulkan lost its original GPU/loader/session identity")
        if scope.cancelled is not None and scope.cancelled():
            raise InterruptedError("Linux Vulkan initialization cancelled")

    def initialize(self, scope):
        self._require_current(scope)
        request = (ctypes.c_uint8 * 16).from_buffer_copy(self.binding.physical_uuid)
        shader = (ctypes.c_uint32 * (len(self.kernel.shader) // 4)).from_buffer_copy(self.kernel.shader)
        loader = ctypes.create_string_buffer(self.kernel.runtime)
        create = _bound(self.kernel)[0]
        scope.begin_independent_driver_work()
        self.creating = True  # Before entering native code, not just on return.
        status = create(loader, shader, len(self.kernel.shader), request, len(request), ctypes.byref(self.context))
        if status in (1, 2) and not self.context.value:
            self.creating = False  # Native create acknowledged cleanup and returned no context.
            return False
        if status != 0 or not self.context.value:
            raise VulkanUnavailable("Linux Vulkan session creation acknowledgement remains unknown")
        self.creating = False
        try:
            actual, allocated = (ctypes.c_uint8 * 16)(), ctypes.c_uint64()
            functions = _bound(self.kernel)
            matches = (not functions[1](self.context, actual, len(actual)) and bytes(actual) == bytes(request)
                and not functions[5](self.context, ctypes.byref(allocated)) and 0 < allocated.value <= BUFFER_BYTES)
            self._require_current(scope)
        except BaseException as operation:
            try: self.close()  # Initialization submitted no compute.
            except BaseException as cleanup:
                operation.cleanup_error, operation.retirement_owner = cleanup, self
            raise
        if not matches:
            self.close()
            return False
        self.allocated, self.ready = allocated.value, True
        return True

    def retire(self):
        if self.pid != os.getpid() or self.destroy_unknown or self.creating and not self.context.value:
            raise VulkanUnavailable("Linux Vulkan has unknown native custody; original promises stay held")
        if not self.context.value: return
        if _bound(self.kernel)[3](self.context):
            raise VulkanUnavailable("Linux Vulkan fence completion remains unknown; original promises stay held")
        if not self.ready:
            self.close()  # An unpublished context cannot become persistent residency.

    def close(self):
        if self.pid != os.getpid() or self.destroy_unknown or self.creating and not self.context.value:
            raise VulkanUnavailable("Linux Vulkan destruction cannot be acknowledged")
        if not self.context.value: return
        destroy = _bound(self.kernel)[4]
        self.destroy_unknown = True
        result = destroy(self.context)
        if result == 0:
            self.context.value = None
            self.creating = self.ready = self.destroy_unknown = False
        elif result == 5:
            self.destroy_unknown = False  # C explicitly kept the still-fenced context.
            raise VulkanUnavailable("Linux Vulkan context still owns its pending fence")
        else:
            # An unknown/lost destroy acknowledgement cannot safely repeat a
            # native call on a possibly freed pointer. Retain original custody.
            raise VulkanUnavailable("Linux Vulkan destruction acknowledgement remains unknown")


def open_owned_linux_vulkan(module_owner):
    """Initialize exactly one scoped Linux context, without enabling dispatch."""
    from .native_device_residency import (MODULE_INITIALIZATION_BYTES, NativeModuleResidency,
        require_native_module_scope)
    scope = require_native_module_scope(module_owner)
    window, runner = scope.window, scope.window.owner
    if (sys.platform != "linux" or type(scope.observer) is not NativeModuleResidency
            or window.native_module_scope is not scope or window.touched is not True
            or window.native_module_initialization is not True
            or scope.lease.allocator_envelope_bytes < MODULE_INITIALIZATION_BYTES + BUFFER_BYTES):
        return None
    prior = runner._vulkan_session
    if window.vulkan_session is not None or (prior is not None and (type(prior) is not _LinuxSession or not prior.settled)):
        raise VulkanUnavailable("Linux Vulkan already has an owned session to settle")
    binding = load_owned_linux_vulkan(scope)
    if binding is None or scope.observer.reading().get("grant") != scope.grant:
        return None
    session = _LinuxSession(binding, _KEY)
    window.vulkan_session = runner._vulkan_session = session  # Attach both real cleanup owners first.
    try:
        if not session.initialize(scope):
            return None
        return session
    except BaseException as error:
        if not session.settled: error.retirement_owner = session
        raise
    finally:
        if session.settled:
            window.vulkan_session = runner._vulkan_session = None


def maybe_linux_vulkan_packed_i8(activity, signs, states, width, rows, *, cancelled, module_owner):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    """One actual Standard16 primitive under the existing Linux device scope."""
    from .native_device_residency import NativeModuleResidency, require_native_module_scope
    scope = require_native_module_scope(module_owner)
    if sys.platform != "linux" or type(scope.observer) is not NativeModuleResidency:
        return None
    from .linux_vulkan_artifacts import selected_discrete_uuid
    from .optional_packed_kernels import _geometry
    runner = scope.window.owner
    if (getattr(torch.version, "hip", None) is not None or activity.device.type != "cpu"
            or selected_discrete_uuid(scope.grant, runner.row) is None):
        return None
    _geometry(activity, signs, states, codec="standard16", width=width, rows=rows)
    if (activity.dtype != torch.int8 or not activity.is_contiguous() or not signs.is_contiguous()
            or states is not None and not states.is_contiguous() or activity.shape[0] < 1 or width < 1 or rows < 1):
        return None
    if width > ((1 << 63) - 1) // (128 * 16):
        raise ValueError("Linux Vulkan projection needs exact nonwrapping I8 geometry")
    session = runner._vulkan_session
    if session is None or type(session) is _LinuxSession and session.settled:
        session = open_owned_linux_vulkan(scope)
        if session is None: return None
    if type(session) is not _LinuxSession or not session.ready or session.destroy_unknown:
        raise VulkanUnavailable("Linux Vulkan cannot replay an unsettled native session")
    scope.window.vulkan_session = session
    scope.loaded(session.kernel)
    session._require_current(scope)
    output = torch.empty((activity.shape[0], rows), dtype=torch.int64, device="cpu")
    callback_error = []
    def check(_context):
        try:
            scope.require()
            return int(bool(cancelled()))
        except BaseException as error:
            callback_error.append(error)
            return 1
    callback = _CANCEL(check)
    scope.begin_independent_driver_work()
    status = _bound(session.kernel)[2](session.context, activity.data_ptr(), signs.data_ptr(),
        None if states is None else states.data_ptr(), activity.shape[0], width, rows,
        output.data_ptr(), ctypes.cast(callback, ctypes.c_void_p), None)
    if callback_error: raise callback_error[0]
    if status == 4: raise InterruptedError("Linux Vulkan projection cancelled after proven completion")
    if status == 3: raise ValueError("reserved packed Standard sign")
    if status: raise VulkanUnavailable("Linux Vulkan projection returned native status " + str(status))
    session._require_current(scope)
    scope.launched_independently_fenced()
    return output


def source_identity(directory):
    value, count = hashlib.sha256(), 0
    for name in SOURCES:
        value.update(name.encode("ascii") + b"\0")
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(16384), b""):
                count += len(block)
                if count > 131072: raise VulkanUnavailable("Vulkan source metadata exceeds its admitted envelope")
                value.update(block)
    return value.hexdigest()


def _hash(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16384), b""): value.update(block)
    return value.hexdigest()


@lru_cache(maxsize=1)
def _artifact_files_present():
    directory = Path(__file__).parent / "native"
    return all((directory / name).is_file() for name in
        (LIBRARY, SHADER, RUNTIME, LICENSE, "vulkan-integer-manifest.json"))


def artifact_present():
    return sys.platform == "darwin" and not _UNAVAILABLE and _artifact_files_present()


def linux_artifact_present():
    if sys.platform != "linux" or getattr(torch.version, "hip", None) is not None:
        return False
    from .linux_vulkan_artifacts import LINUX_LIBRARY, LINUX_MANIFEST, LINUX_SHADER
    native = Path(__file__).parent / "native"
    return all((native / name).is_file() for name in (LINUX_LIBRARY, LINUX_MANIFEST, LINUX_SHADER))


def offer_linux_vulkan(row):
    if not linux_artifact_present(): return False
    from .linux_vulkan_artifacts import selected_discrete_uuid
    # A shape offer only: a real window must independently prove the current
    # Main-issued UUID through the device ledger before loading anything.
    return selected_discrete_uuid(dict(device_id=row.get("id"), execution_device=row.get("executionDevice"),
        memory_group_id=row.get("memoryGroupId")), row) is not None


@lru_cache(maxsize=1)
def _library():
    global _UNAVAILABLE
    if not artifact_present(): return None
    root, directory = Path(__file__).parent, Path(__file__).parent / "native"
    with (directory / "vulkan-integer-manifest.json").open("rb") as stream: raw = stream.read(8193)
    if len(raw) > 8192: raise VulkanUnavailable("Vulkan manifest exceeds its admitted metadata envelope")
    try: manifest = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise VulkanUnavailable("Vulkan integer manifest is invalid") from error
    expected = {"format": "omni-vulkan-packed-integer", "version": 1, "abi": 1,
        "backend": "vulkan", "physicalBinding": "mps-single-metal-registry-id",
        "platform": sys.platform, "architecture": platform.machine().lower(), "file": LIBRARY,
        "shader": SHADER, "runtime": RUNTIME, "license": LICENSE,
        "operations": ["standard16-i8-to-cpu-i64"], "fixedBufferBytes": 2097152,
        "deviceQualificationPerformed": False, "machoPayloadVersion": 1}
    hashes = {"sourceSha256", "sha256", "shaderSha256", "runtimeSha256", "licenseSha256",
        "machoPayloadSha256", "runtimeMachOPayloadSha256"}
    if (type(manifest) is not dict or set(manifest) != set(expected) | hashes | {"compiler", "shaderCompiler"}
            or any(type(manifest.get(key)) is not type(value) or manifest.get(key) != value for key, value in expected.items())
            or any(type(manifest.get(key)) is not str or len(manifest[key]) != 64
                or any(c not in "0123456789abcdef" for c in manifest[key]) for key in hashes)
            or any(type(manifest.get(key)) is not str or len(manifest[key]) > 2048 for key in ("compiler", "shaderCompiler"))):
        raise VulkanUnavailable("Vulkan artifact has a foreign platform/ABI/closed operation contract")
    if manifest["sourceSha256"] != source_identity(root / "kernels"):
        raise VulkanUnavailable("Vulkan source integrity changed")
    for name, key in ((LIBRARY, "sha256"), (SHADER, "shaderSha256"), (RUNTIME, "runtimeSha256"), (LICENSE, "licenseSha256")):
        if _hash(directory / name) != manifest[key]: raise VulkanUnavailable("Vulkan artifact integrity changed")
    with (directory / SHADER).open("rb") as stream: shader = stream.read(65537)
    if not 20 <= len(shader) <= 65536 or len(shader) % 4 or shader[:4] != b"\x03\x02\x23\x07":
        raise VulkanUnavailable("Vulkan shader has another bounded SPIR-V format")
    from .native_device_residency import require_native_module_scope
    scope = require_native_module_scope(_LOADING_SCOPE.get())
    scope.library_loading()
    try: library = ctypes.CDLL(str(directory / LIBRARY))
    except OSError:
        _UNAVAILABLE = True
        return None
    library.omni_vulkan_integer_abi.argtypes = []
    library.omni_vulkan_integer_abi.restype = ctypes.c_int
    if library.omni_vulkan_integer_abi() != 1: raise VulkanUnavailable("Vulkan library exported another ABI")
    arguments = ([ctypes.c_void_p],
        [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p],
        [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 3 + [ctypes.c_void_p] * 3,
        [ctypes.c_void_p], [ctypes.c_void_p], [ctypes.c_void_p] * 2, [ctypes.c_void_p] * 2)
    for name, prototype in zip(_EXPORTS, arguments):
        function = getattr(library, name)
        function.argtypes, function.restype = prototype, ctypes.c_int
    from .basic_kernel_bindings import capture_basic_kernel_bindings
    fingerprint = tuple(manifest[key] for key in ("sourceSha256", "sha256", "shaderSha256", "runtimeSha256"))
    return _Kernel(library, capture_basic_kernel_bindings(library, _EXPORTS), shader,
        os.fsencode(directory / RUNTIME), fingerprint)


class _Session:
    def __init__(self, kernel, scope, key):
        if key is not _KEY: raise TypeError("Vulkan session requires its original owned factory")
        self.kernel, self.context, self.pid = kernel, ctypes.c_void_p(), os.getpid()
        self.registry = ctypes.c_uint64()
        scope.window.vulkan_session = self
        scope.require()
        # The session's compiler/driver caches need the same admitted mapping
        # envelope even if the process already mapped the small CABI library.
        scope.library_loading()
        functions = _bound(kernel)
        if functions[0](ctypes.byref(self.registry)) or not self.registry.value:
            raise VulkanUnavailable("the selected Metal GPU has no unique current registry identity")
        shader = (ctypes.c_uint32 * (len(kernel.shader) // 4)).from_buffer_copy(kernel.shader)
        if functions[1](kernel.runtime, shader, len(kernel.shader), self.registry.value, ctypes.byref(self.context)):
            raise VulkanUnavailable("Vulkan cannot bind its native session to the selected Metal GPU")
        allocated, actual_registry = ctypes.c_uint64(), ctypes.c_uint64()
        if (_bound(kernel)[5](self.context, ctypes.byref(allocated)) or not 0 < allocated.value <= BUFFER_BYTES
                or _bound(kernel)[6](self.context, ctypes.byref(actual_registry)) or actual_registry.value != self.registry.value):
            # Creation submitted no work; still destroy only via the real ABI.
            self.close()
            raise VulkanUnavailable("Vulkan session lost its exact physical identity/buffer inventory")
        self.allocated = allocated.value

    def retire(self):
        if self.pid != os.getpid():
            raise VulkanUnavailable("Vulkan session no longer belongs to this actual process")
        if not self.context.value: return  # Creation failed before any submit.
        if _bound(self.kernel)[3](self.context):
            raise VulkanUnavailable("Vulkan fence completion remains unknown; original promises stay owned")

    def close(self):
        if not self.context.value: return
        if self.pid != os.getpid() or _bound(self.kernel)[4](self.context):
            raise VulkanUnavailable("Vulkan session still owns its driver storage/fence")
        self.context = ctypes.c_void_p()


def needs_initialization(runner):
    session = getattr(runner, "_vulkan_session", None)
    return session is None or not session.context.value


def maybe_vulkan_packed_i8(activity, signs, states, width, rows, *, cancelled, module_owner):
    from .acceleration import acceleration_enabled
    if not acceleration_enabled():
        return None
    from .native_device_residency import require_native_module_scope
    scope = require_native_module_scope(module_owner)
    runner = scope.window.owner
    if runner.device != "mps" or runner.row.get("backend") != "mps" or activity.device.type != "cpu": return None
    from .optional_packed_kernels import _geometry
    _geometry(activity, signs, states, codec="standard16", width=width, rows=rows)
    if (activity.dtype != torch.int8 or not activity.is_contiguous() or not signs.is_contiguous()
            or states is not None and not states.is_contiguous() or activity.shape[0] < 1 or width < 1 or rows < 1): return None
    if width > ((1 << 63) - 1) // (128 * 16): raise ValueError("Vulkan projection needs exact nonwrapping I8 geometry")
    token = _LOADING_SCOPE.set(scope)
    try: kernel = _library()
    finally: _LOADING_SCOPE.reset(token)
    if kernel is None: return None
    scope.loaded(kernel)
    if needs_initialization(runner): runner._vulkan_session = _Session(kernel, scope, _KEY)
    session = runner._vulkan_session
    scope.window.vulkan_session = session
    if session.pid != os.getpid() or session.kernel is not kernel:
        raise VulkanUnavailable("Vulkan session binding changed")
    current = ctypes.c_uint64()
    if _bound(kernel)[0](ctypes.byref(current)) or current.value != session.registry.value:
        raise VulkanUnavailable("the selected Metal physical identity changed before Vulkan submission")
    output = torch.empty((activity.shape[0], rows), dtype=torch.int64, device="cpu")
    callback_error = []
    def check(_context):
        try:
            scope.require()
            return int(bool(cancelled()))
        except BaseException as error:
            callback_error.append(error)
            return 1
    callback = _CANCEL(check)
    status = _bound(kernel)[2](session.context, activity.data_ptr(), signs.data_ptr(),
        None if states is None else states.data_ptr(), activity.shape[0], width, rows,
        output.data_ptr(), ctypes.cast(callback, ctypes.c_void_p), None)
    if callback_error: raise callback_error[0]
    if status == 4: raise InterruptedError("Vulkan projection cancelled after its owned tile completed")
    if status == 3: raise ValueError("reserved packed Standard sign")
    if status: raise VulkanUnavailable("Vulkan projection returned native status " + str(status))
    scope.launched_independently_fenced()
    return output
