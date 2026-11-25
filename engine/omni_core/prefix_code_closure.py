"""Bounded, code-only instrumentation proof for skipped native prefix work.

This is metadata, not a cached callback-clear decision or neural authority.
Weak lookup witnesses invalidate a closure when Python helpers are replaced;
no prompt, Tensor, learned owner, default value or closure cell is retained.
"""
from __future__ import annotations

import sys
import math
import os
from pathlib import Path
import types
import weakref
import threading
from contextvars import ContextVar


_LIMIT = 2048
_LOOKUP_LIMIT = 8192
METADATA_BYTES = 2 * 1024 * 1024
MAX_METADATA_BYTES = 4 * 1024 * 1024
_CALL_METHODS = ("__call__", "_call_impl", "_wrapped_call_impl", "forward", "forward_cached",
    "causal_summaries", "causal_step")
_WRAPPER_MODULES = ("torch", "torch.nn.functional", "torch.nn.modules.module", "torch.overrides",
    "torch.nn._reduction", "torch._C._nn")
_WRAPPER_PINS = {}
_LOCK_TYPE, _RLOCK_TYPE = type(threading.Lock()), type(threading.RLock())
_WEAK_TYPE_ID = "prefix-code-weak-type-id-v1"
_HELPER_REGISTRY = sys.modules.get(__package__ + ".exact_prefix_reuse") if __package__ else None
_HELPER_ORIGINAL = None if _HELPER_REGISTRY is None else vars(_HELPER_REGISTRY).get("canonical_pure_function")
_HELPER_GLOBAL = None if _HELPER_REGISTRY is None else vars(_HELPER_REGISTRY).get("canonical_pure_global")
_TUPLE_ORIGIN = None if _HELPER_REGISTRY is None else vars(_HELPER_REGISTRY).get("canonical_tuple_constructor_origin")
_FROZEN_ABC_MODULE = sys.modules.get("_collections_abc")
_FROZEN_ABC_ORIGIN = (weakref.ref(_FROZEN_ABC_MODULE) if type(_FROZEN_ABC_MODULE) is types.ModuleType else None)
del _FROZEN_ABC_MODULE
_BASIC_BRAIN_DOMAIN_ORIGIN = None
_BASIC_BRAIN_ROOTS = ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")
_BASIC_BRAIN_IMPORT = __import__
_BASIC_BRAIN_ABSENT = object()


def _original_native_helper(function):
    namespace = function.__globals__
    if type(namespace) is not dict: raise ValueError("prefix helper has an opaque globals mapping")
    package, module, name = namespace.get("__package__"), function.__module__, namespace.get("__name__")
    if (package is not None and type(package) is not str
            or module is not None and type(module) is not str or name is not None and type(name) is not str):
        raise ValueError("prefix helper has opaque module metadata")
    if _HELPER_REGISTRY is None:
        if __package__: raise ValueError("native helper definition registry was not loaded at the source boundary")
        return False  # Standalone code-inventory components issue no native authority.
    registered = _HELPER_GLOBAL(namespace, "", None)
    native = registered is not None or package == __package__ or module is not None and module.startswith(__package__ + ".")
    if native and not _HELPER_ORIGINAL(function):
        raise ValueError("prefix math helper lacks its original native definition: " + (module or "?") + "." + function.__qualname__)
    if package == __package__ and registered is None:
        raise ValueError("prefix helper module has no definition-boundary witnesses: " + (name or "?"))
    return native


def _native_mac_sample(function, name, value):
    """One native volatile observation, not generic mutable-global reuse."""
    module = sys.modules.get(__package__ + ".offload")
    if type(module) is not types.ModuleType or function.__globals__ is not vars(module): return False
    pins = vars(module).get("_MAC_PROCESS_SAMPLE_PINS")
    if type(pins) is not tuple or len(pins) != 3 or function is not pins[0][1]: return False
    for field, original, code, defaults, keywords in pins:
        current = vars(module).get(field)
        if (current is not original or type(current) is not types.FunctionType or current.__code__ is not code
                or current.__globals__ is not vars(module) or current.__defaults__ is not defaults): return False
        kw = current.__kwdefaults__
        if kw is None: actual_keywords = ()
        elif type(kw) is dict and all(type(key) is str for key in kw):
            actual_keywords = tuple((key, id(item)) for key, item in kw.items())
        else: return False
        if actual_keywords != keywords: return False
    return (name == "_mac_footprint_cache" and type(value) is tuple and len(value) == 3
        and type(value[0]) is float and math.isfinite(value[0]) and value[0] >= 0
        and all(item is None or type(item) is int and item >= 0 for item in value[1:]))


def _native_mac_sampler_binding(namespace, name, value):
    module = sys.modules.get(__package__ + ".offload")
    if type(module) is not types.ModuleType or namespace is not vars(module) or name != "_mac_process_memory": return True
    return type(value) is types.FunctionType and _native_mac_sample(value, "_mac_footprint_cache", namespace.get("_mac_footprint_cache"))


def _identity(value, *, charge_weak_type=None):
    try: return weakref.ref(value)
    except TypeError:
        # The value cannot be retained, and retaining its custom type could
        # itself keep a learned owner/default alive. This is the SAME exact
        # value-id/type-is witness, with weak type ownership only.
        if charge_weak_type is not None: charge_weak_type(96)
        try: kind = weakref.ref(type(value))
        except TypeError: return None
        return _WEAK_TYPE_ID, kind, id(value)


def _same(value, expected):
    if type(expected) is weakref.ReferenceType: return value is expected()
    if type(expected) is not tuple: return False
    if len(expected) == 3:
        if (expected[0] is not _WEAK_TYPE_ID or type(expected[1]) is not weakref.ReferenceType
                or type(expected[2]) is not int): return False
        kind = expected[1]()
        return kind is not None and type(value) is kind and id(value) == expected[2]
    # Existing transient inert fixtures may supply the prior representation;
    # parking still refuses its unsafe strong-type cases below.
    return len(expected) == 2 and type(value) is expected[0] and id(value) == expected[1]


def _class_namespace(cls):
    return type.__dict__["__dict__"].__get__(cls, type(cls))


def _class_mro(cls):
    return type.__dict__["__mro__"].__get__(cls, type(cls))


def _class_module(cls):
    value = _class_namespace(cls).get("__module__")
    return value if type(value) is str else ""


def _member(cls, name):
    for base in _class_mro(cls):
        namespace = _class_namespace(base)
        if name in namespace: return namespace[name]
    return None


def _pin_basic_brain_domain(namespace):
    """Pin the one Brain member reached through Basic's domain type check."""
    global _BASIC_BRAIN_DOMAIN_ORIGIN
    module = sys.modules.get(__package__ + ".brain")
    frame = sys._getframe(1)
    if (type(module) is not types.ModuleType or vars(module) is not namespace
            or frame.f_globals is not namespace or frame.f_code.co_name != "<module>"
            or _BASIC_BRAIN_DOMAIN_ORIGIN is not None):
        return
    cls = namespace.get("AdaptiveBrain")
    method = _member(cls, "_trainable_modules") if type(cls) is type else None
    if (type(method) is not types.FunctionType or method.__globals__ is not namespace
            or method.__qualname__ != "AdaptiveBrain._trainable_modules"
            or method.__code__.co_names != (*_BASIC_BRAIN_ROOTS, "tuple")):
        return
    _BASIC_BRAIN_DOMAIN_ORIGIN = tuple(map(weakref.ref, (module, cls, method, method.__code__)))


def _basic_brain_domain_binding(function):
    namespace, bindings = function.__globals__, function.__builtins__
    package = namespace.get("__package__")
    if (namespace.get("basic_domain_for_brain") is not function
            or _HELPER_GLOBAL(namespace, "basic_domain_for_brain", function) is not True
            or type(package) is not str or package != __package__ or type(bindings) is not dict
            or bindings.get("__import__") is not _BASIC_BRAIN_IMPORT
            or namespace.get("type", type) is not type or bindings.get("type") is not type
            or namespace.get("tuple", tuple) is not tuple or bindings.get("tuple") is not tuple):
        raise ValueError("Basic Brain domain import changed")
    current = sys.modules.get(package + ".brain", _BASIC_BRAIN_ABSENT)
    if current is _BASIC_BRAIN_ABSENT: return None, None
    origin = _BASIC_BRAIN_DOMAIN_ORIGIN
    if origin is None: raise ValueError("Basic Brain domain has no original type binding")
    module, cls, method, code = (reference() for reference in origin)
    mro = () if cls is None else _class_mro(cls)
    if (type(module) is not types.ModuleType or module is not current
            or len(mro) != 2 or mro[0] is not cls or mro[1] is not object
            or method is None or code is None
            or vars(module).get("AdaptiveBrain") is not cls
            or _member(cls, "_trainable_modules") is not method or method.__code__ is not code
            or method.__defaults__ is not None or method.__kwdefaults__ is not None
            or method.__closure__ is not None or "__wrapped__" in vars(method)
            or vars(module).get("tuple", tuple) is not tuple or type(method.__builtins__) is not dict
            or method.__builtins__.get("tuple") is not tuple):
        raise ValueError("Basic Brain domain type or root-list code changed")
    fields = _class_namespace(cls)
    if any(name in fields for name in (*_BASIC_BRAIN_ROOTS,
            "resource_policy", "core_pager", "__getattr__", "__getattribute__")):
        raise ValueError("Basic Brain domain class gained an opaque field")
    return cls, method


def _default_identity(function):
    defaults, keywords = function.__defaults__, function.__kwdefaults__
    if defaults is not None and type(defaults) is not tuple: return None
    if keywords is not None and (type(keywords) is not dict or any(type(key) is not str for key in keywords)):
        return None
    return (tuple(id(item) for item in (() if defaults is None else defaults)),
        tuple((key, id(item)) for key, item in (() if keywords is None else keywords.items())))


def _function_identity(value):
    if type(value) is not types.FunctionType: return None
    defaults = _default_identity(value)
    if defaults is None: return None
    return (value.__code__, *defaults,
        tuple(id(cell.cell_contents) for cell in value.__closure__ or ()))


def _loaded_module(name):
    value = sys.modules.get(name)
    if value is not None: return value
    parent, _, field = name.rpartition(".")
    module = sys.modules.get(parent)
    return None if type(module) is not types.ModuleType else vars(module).get(field)


def pin_external_wrappers():
    """Called at the native-definition boundary, before plugin activation.

    This does not authenticate arbitrary SDK monkeypatches installed before
    Omni imports. Ordinary frozen Worker startup imports these modules first.
    """
    for name in _WRAPPER_MODULES:
        if name in _WRAPPER_PINS: continue
        module = _loaded_module(name)
        if type(module) is not types.ModuleType: continue
        values = tuple((field, _identity(value), _function_identity(value))
            for field, value in vars(module).items() if not field.startswith("__"))
        _WRAPPER_PINS[name] = weakref.ref(module), values


def external_wrappers_current():
    if set(_WRAPPER_PINS) != set(_WRAPPER_MODULES): return False
    for name, (reference, values) in _WRAPPER_PINS.items():
        module = reference()
        if module is None or _loaded_module(name) is not module: return False
        namespace = vars(module)
        for field, expected, function in values:
            value = namespace.get(field)
            current = _function_identity(value)
            if type(value) is types.FunctionType and current is None: return False
            if not _same(value, expected): return False
            if function is None:
                if current is not None: return False
            elif current is None or current[0] is not function[0] or current[1:] != function[1:]: return False
    return True


class _Closure:
    def __init__(self, native_packages=(), control_type=None, *, metadata_limit=None, expand=None):
        self.codes, self.functions, self.lookups = {}, [], []
        self.weak_codes = False
        self.names, self.classes, self.class_fields, self.modules = set(), {}, set(), set()
        self.seen, self.pending = {}, []
        self.native_packages = set(native_packages)
        self.lookup_keys, self.catalogs = {}, set()
        self.absent_imports = {}
        self.deep_classes = set()
        self.control_type = control_type
        self.metadata_limit = METADATA_BYTES if metadata_limit is None else metadata_limit
        self.remaining, self.expand = self.metadata_limit, expand

    def charge(self, amount):
        while amount > self.remaining:
            increment = 1024 * 1024
            if (self.metadata_limit + increment > MAX_METADATA_BYTES or self.expand is None
                    or not self.expand(increment)):
                raise ValueError("prefix instrumentation metadata exceeds its admitted envelope")
            self.metadata_limit += increment
            self.remaining += increment
        self.remaining -= amount

    def lookup(self, owner, kind, name, value):
        # Python functions sharing the exact globals dictionary read the
        # same slot. Their individual code/default/cell witnesses still
        # stay in functions; one weak function anchors that namespace.
        identity = id(owner.__globals__) if kind == "global" else id(owner)
        key = identity, kind, name
        if kind == "import" and name in self.absent_imports: return
        if key in self.lookup_keys:
            if kind == "global" and not _same(value, self.lookup_keys[key]):
                raise ValueError("prefix shared global changed during code closure capture")
            return
        if len(self.lookups) + len(self.absent_imports) >= _LOOKUP_LIMIT:
            raise ValueError("prefix code lookup closure is too large")
        if kind == "import" and value is None:
            # None is a singleton. Keep the exact qualified string and
            # check the same sys.modules value, without a tuple/key/ref
            # identity for every miss. Charge the fresh string plus space
            # for the index, growth slack and its compact tuple reference.
            self.charge(sys.getsizeof(name) + 128)
            self.absent_imports[name] = None
            return
        self.charge(320)
        expected = _identity(value, charge_weak_type=self.charge)
        self.lookup_keys[key] = expected
        self.lookups.append((weakref.ref(owner) if owner is not None else None, kind, name, expected))

    def add_code(self, code):
        if type(code) is not types.CodeType or id(code) in self.codes: return
        if len(self.codes) >= _LIMIT: raise ValueError("prefix code closure is too large")
        self.charge(80)
        self.codes[id(code)] = code
        for value in code.co_consts:
            if type(value) is types.CodeType: self.add_code(value)

    def add(self, value, *, deep=True):
        if type(value) is staticmethod or type(value) is classmethod: value = value.__func__
        if type(value) is types.MethodType: value = value.__func__
        if type(value) is property:
            for function in (value.fget, value.fset, value.fdel): self.add(function, deep=deep)
        elif type(value) is types.FunctionType:
            key = id(value), deep
            if key not in self.seen:
                self.charge(128)
                self.seen[key] = None
                self.pending.append((value, deep))
        elif issubclass(type(value), type):
            if id(value) not in self.classes:
                self.charge(128)
                self.classes[id(value)] = weakref.ref(value)
                # Include local events on every helper in the concrete class,
                # without claiming every branch/helper is called. Only names
                # reached from the actual math roots expand dependencies.
                if _class_module(value).rpartition(".")[0] in self.native_packages:
                    for name, member in _class_namespace(value).items():
                        if (type(member) is staticmethod or type(member) is classmethod or type(member) is property
                                or type(member) is types.FunctionType):
                            self.lookup(value, "member", name, member)
                            self.add(member, deep=False)
            if deep and id(value) not in self.deep_classes and any(
                    _class_module(base) == "torch.autograd.function"
                    and type.__dict__["__name__"].__get__(base, type(base)) == "Function"
                    for base in _class_mro(value)):
                self.deep_classes.add(id(value))
                # Function.apply is a Python/C bridge: its concrete native
                # forward, not the generic base apply method, runs the math.
                self.add(_member(value, "forward"), deep=True)
        # A C callable has no Python code. Its caller's code is still checked
        # for PEP669 CALL callbacks (e.g. Tensor methods and str.encode).

    def module(self, module, names, depth=0):
        if type(module) is not types.ModuleType: return
        # Borrow the original immutable co_names tuple rather than storing
        # a sorted copy per visit. Keep the same recursion-depth-specific
        # traversal, including a separate visit at a different depth.
        key = id(module), names, depth
        if key in self.modules: return
        if len(self.modules) >= _LOOKUP_LIMIT - 1: raise ValueError("prefix module lookup closure is too large")
        self.charge(160)
        self.modules.add(key)
        namespace = vars(module)
        for name in names:
            if name not in namespace: continue
            value = namespace[name]
            self.lookup(module, "namespace", name, value)
            if type(value) is types.ModuleType:
                if depth < 3: self.module(value, names, depth + 1)
            else: self.add(value)

    def record_function(self, function, deep):
        code = function.__code__
        defaults = _default_identity(function)
        if defaults is None: raise ValueError("prefix helper has opaque default containers")
        cells = tuple(id(cell.cell_contents) for cell in function.__closure__ or ())
        identity = id(function)
        previous = self.seen.get((identity, not deep))
        if previous is None:
            self.charge(384 + (len(defaults[0]) + len(defaults[1]) + len(cells)) * 80)
            record = weakref.ref(function), code, *defaults, cells
            self.functions.append(record)
        else:
            # Both traversal modes still run. Reuse only an identical
            # code/default/cell snapshot; never replace a prior witness.
            if (previous[0]() is not function or previous[1] is not code
                    or previous[2:] != (*defaults, cells)):
                raise ValueError("prefix function changed between closure visits")
            record = previous
        self.seen[identity, deep] = record
        self.add_code(code)
        return code

    def function(self, function, deep):
        native = _original_native_helper(function)
        code = self.record_function(function, deep)
        wrapped = function.__dict__.get("__wrapped__")
        self.lookup(function, "wrapped", "__wrapped__", wrapped)
        self.add(wrapped, deep=deep)
        for cell in function.__closure__ or ():
            value = cell.cell_contents
            self.add(value, deep=deep)
        # Module._call_impl's no-hook branch only invokes the actual forward;
        # its generic hook/JIT/compiler branches are excluded by the caller's
        # existing proof. Retain every wrapper/nested code without recursively
        # expanding unrelated compiler and hook implementations.
        namespace = function.__globals__
        if not deep or namespace.get("__package__") not in self.native_packages:
            if function.__module__ in {"torch.nn.functional", "torch.nn.modules.module", "torch.overrides"}:
                self.catalog(sys.modules.get(function.__module__))
            return
        names = code.co_names
        self.charge(len(set(names).difference(self.names)) * 80)
        self.names.update(names)
        package = namespace.get("__package__", "")
        for name in names:
            if (native and name == "brain"
                    and namespace.get("__name__") == __package__ + ".basic_learning"
                    and function.__qualname__ == "basic_domain_for_brain"):
                # This original caller uses the imported class only as a
                # type and calls its root-list method. Watch even an absent
                # lazy import; once present, also watch its dispatch/code.
                edge = __package__ + ".brain"
                self.lookup(None, "import", edge, sys.modules.get(edge))
                cls, roots = _basic_brain_domain_binding(function)
                self.lookup(function, "basic-brain-domain", "AdaptiveBrain", cls)
                if roots is not None:
                    # Keep this function in the ordinary weak-code/packaged
                    # provenance set as well as in the callback inventory.
                    self.record_function(roots, False)
                continue
            if name in namespace:
                value = namespace[name]
                if native and _HELPER_GLOBAL(namespace, name, value) is False:
                    raise ValueError("native math helper alias changed after definition")
                if not _native_mac_sampler_binding(namespace, name, value):
                    raise ValueError("native OS sampler code/helper provenance changed")
                if name == "_mac_footprint_cache" and function.__name__ == "_mac_process_memory":
                    if not _native_mac_sample(function, name, value):
                        raise ValueError("native OS sample has opaque provenance or shape")
                    self.lookup(function, "native-os-sample", name, None)
                    continue
                self.lookup(function, "global", name, value)
                if type(value) is types.ModuleType: self.module(value, names)
                else: self.add(value)
            elif type(package) is str and package:
                # Relative function-local imports are not function globals.
                # Missing conditional imports remain a miss witness: if they
                # load during a real forward, its old closure declines reuse
                # without importing code or blessing a new helper in lookup.
                candidate = package + "." + name
                value = sys.modules.get(candidate)
                self.lookup(None, "import", candidate, value)
                if value is not None: self.module(value, names)

    def catalog(self, module):
        """Code-only external wrapper module, never traverse compiler branches.

        Exact Tensor/mode/hook eligibility already excludes Python dispatch
        overrides. This also covers local CALL events on the Python wrappers
        immediately before their C/Tensor operations and helper wrappers.
        """
        if type(module) is not types.ModuleType or id(module) in self.catalogs: return
        self.catalogs.add(id(module))
        for name, value in vars(module).items():
            if type(value) is types.FunctionType:
                if type(value.__module__) is not str: raise ValueError("prefix wrapper has opaque module metadata")
                if value.__module__ != vars(module).get("__name__"): continue
                self.lookup(module, "namespace", name, value)
                self.add(value, deep=False)

    def build(self):
        while True:
            while self.pending: self.function(*self.pending.pop())
            before = len(self.class_fields)
            for reference in tuple(self.classes.values()):
                cls = reference()
                if cls is None: raise ValueError("prefix class retired during code closure capture")
                native = _class_module(cls).rpartition(".")[0] in self.native_packages
                if not native or cls is self.control_type: continue  # Caller/external catalogs are code-only.
                members = set().union(*(_class_namespace(base) for base in _class_mro(cls)))
                for name in self.names.intersection(members):
                    key = id(cls), name
                    if key in self.class_fields: continue
                    if len(self.class_fields) >= _LOOKUP_LIMIT: raise ValueError("prefix class helper closure is too large")
                    self.charge(80)
                    self.class_fields.add(key)
                    value = _member(cls, name)
                    if value is None: continue
                    self.lookup(cls, "member", name, value)
                    self.add(value, deep=native)
            if not self.pending and before == len(self.class_fields): break
        return self

    def compact(self):
        # Drop construction-only sets and root/class maps before retaining
        # the witness under the existing request's metadata reservation.
        self.names = self.classes = self.class_fields = self.modules = None
        self.seen = self.pending = self.lookup_keys = self.catalogs = self.deep_classes = None
        self.native_packages = self.control_type = None
        self.expand = None  # No resource owner/caller closure is retained.
        self.codes = tuple(self.codes.values())
        self.functions, self.lookups = tuple(self.functions), tuple(self.lookups)
        self.absent_imports = tuple(self.absent_imports)
        return self

    def metadata_bytes(self):
        """Diagnostic-only footprint, never called by production capture.

        Native code objects already belong to the runtime. This iterative
        walk avoids a recursive function/seen-set reference cycle; diagnostic
        scratch is released immediately instead of awaiting cyclic GC.
        """
        seen, pending, total = set(), [vars(self)], 0
        while pending:
            value = pending.pop()
            kind = type(value)
            if kind not in (dict, tuple, list, set, frozenset, str, int, bool, float, weakref.ReferenceType, type(None)):
                continue
            identity = id(value)
            if identity in seen: continue
            seen.add(identity)
            total += sys.getsizeof(value)
            if kind is dict:
                for key, item in value.items(): pending.append(key); pending.append(item)
            elif kind in (tuple, list, set, frozenset): pending.extend(value)
        return total

    def current(self):
        try:
            origins = self.__dict__.get("_parking_tuple_origins", ())
            if origins and (_TUPLE_ORIGIN is None
                    or any(_TUPLE_ORIGIN(reference()) is None for reference in origins)): return False
            frozen_abc = self.__dict__.get("_parking_frozen_abc")
            if frozen_abc is not None:
                module, source = frozen_abc[0](), frozen_abc[1]
                if (module is None or sys.modules.get("_collections_abc") is not module
                        or vars(module).get("__file__") is not source): return False
            if self.weak_codes and any(reference() is None for reference in self.codes): return False
            for reference, code_identity, defaults, keywords, cells in self.functions:
                code = code_identity() if self.weak_codes else code_identity
                function = reference()
                if (code is None or function is None or function.__code__ is not code
                        or _default_identity(function) != (defaults, keywords)
                        or tuple(id(cell.cell_contents) for cell in function.__closure__ or ()) != cells): return False
            for reference, kind, name, expected in self.lookups:
                owner = None if reference is None else reference()
                if reference is not None and owner is None: return False
                if kind == "global": value = owner.__globals__.get(name)
                elif kind == "native-os-sample":
                    if not _native_mac_sample(owner, name, owner.__globals__.get(name)): return False
                    continue
                elif kind == "wrapped": value = owner.__dict__.get(name)
                elif kind == "member": value = _member(owner, name)
                elif kind == "namespace": value = vars(owner).get(name)
                elif kind == "basic-brain-domain": value, _roots = _basic_brain_domain_binding(owner)
                elif kind == "import": value = sys.modules.get(name)
                else: return False
                if not _same(value, expected): return False
            for name in self.absent_imports:
                if type(name) is not str or sys.modules.get(name) is not None: return False
            return True
        except (AttributeError, TypeError, ValueError, RuntimeError): return False

    def borrowed_codes(self):
        """Resolve weak parked identities only into the current query's locals."""
        if not self.weak_codes: return self.codes
        codes = tuple(reference() for reference in self.codes)
        return codes if all(type(code) is types.CodeType for code in codes) else None

    def weaken_for_parking(self):
        """Keep all witnesses, but let restored/unloaded helper code die.

        A canonical file/loader is not proof of every transitive helper's
        pre-plugin constants.  Parking must therefore not retain CodeType or
        function-state code slots strongly.  Allocate the bounded replacement
        metadata before publishing it; an allocation refusal leaves the
        original transient owner responsible for normal retirement.
        """
        if self.weak_codes: return self.current()
        reference_bytes = sys.getsizeof(weakref.ref(self))
        scratch = (len(self.codes) * (reference_bytes + 8)
            + len(self.functions) * (reference_bytes + sys.getsizeof((None,) * 5) + 8)
            + sys.getsizeof((None,) * 3) + 2 * sys.getsizeof(()))
        # This is extra conversion scratch, not free memory obtained by
        # dropping the old proof. It must fit the already-admitted envelope.
        self.charge(scratch)
        codes = tuple(weakref.ref(code) for code in self.codes)
        functions = tuple((reference, weakref.ref(code), defaults, keywords, cells)
            for reference, code, defaults, keywords, cells in self.functions)
        previous = self.__dict__.get("_parking_audited")
        audited = ((codes, functions, self.lookups, self.absent_imports)
            if type(previous) is tuple and len(previous) == 4 and previous[0] is self.codes
            and previous[1] is self.functions and previous[2] is self.lookups
            and previous[3] is self.absent_imports else None)
        self.codes, self.functions = codes, functions
        self.weak_codes = True
        self._parking_audited = audited
        return self.current()

    def parking_safe(self):
        """Only compact native code/weak identity metadata can outlive a call.

        Refuse unsafe entries rather than dropping any existing witness.
        No default/cell value or function globals dictionary is retained.
        """
        if (type(self.codes) is not tuple or type(self.absent_imports) is not tuple
                or self.expand is not None or not self.current()
                or any(getattr(self, name) is not None for name in ("names", "classes", "class_fields", "modules",
                    "seen", "pending", "lookup_keys", "catalogs", "deep_classes", "native_packages", "control_type"))): return False
        audited = self.__dict__.get("_parking_audited")
        if (type(audited) is tuple and len(audited) == 4 and audited[0] is self.codes
                and audited[1] is self.functions and audited[2] is self.lookups
                and audited[3] is self.absent_imports): return True
        import torch
        try:
            engine = Path(__file__).parent.resolve(strict=False)
            library = Path(torch.__file__).parent.resolve(strict=False)
            standard = Path(os.__file__).parent.resolve(strict=False)
        except InterruptedError: raise
        except (OSError, TypeError, ValueError, RuntimeError): return False
        def trusted(path):
            if type(path) is not str: return False
            value = Path(path)
            if not value.is_absolute() or ".." in value.parts: return False
            try: value = value.resolve(strict=False)
            except InterruptedError: raise
            except (OSError, ValueError, RuntimeError): return False
            return (value.is_relative_to(engine) or value.is_relative_to(library)
                or value.is_relative_to(standard) and "site-packages" not in value.parts and "dist-packages" not in value.parts)
        packaged, tuple_origins, abc_origin = [], [], None
        for reference, code_identity, _defaults, _keywords, _cells in self.functions:
            code = code_identity() if self.weak_codes else code_identity
            function = reference()
            if function is None or code is None: return False
            name = function.__globals__.get("__name__")
            module = sys.modules.get(name)
            frozen_abc = False
            if (_FROZEN_ABC_ORIGIN is not None and name == "collections.abc"
                    and code.co_filename == "<frozen _collections_abc>"):
                # The original frozen module presents its public name while
                # its functions still own the private module's globals.
                original = sys.modules.get("_collections_abc")
                if type(original) is types.ModuleType and original is _FROZEN_ABC_ORIGIN() and vars(original) is function.__globals__:
                    module, frozen_abc = original, True
            if type(module) is not types.ModuleType or vars(module) is not function.__globals__:
                # NamedTuple generates a tiny constructor in a synthetic
                # namespace. Its original defining module, not that name,
                # must be witnessed at the native definition boundary.
                origin = None if _TUPLE_ORIGIN is None else _TUPLE_ORIGIN(function)
                if origin is None or not trusted(vars(origin).get("__file__")) or len(tuple_origins) == 32:
                    return False
                tuple_origins.append(reference)
                continue
            source = vars(module).get("__file__")
            if not trusted(source): return False
            if frozen_abc:
                if sys.modules.get("_collections_abc") is not module or vars(module).get("__file__") is not source:
                    return False
                if abc_origin is None: abc_origin = weakref.ref(module), source
                elif abc_origin[0]() is not module or abc_origin[1] is not source: return False
            frozen = frozen_abc or code.co_filename == "<frozen " + vars(module).get("__name__", "") + ">"
            if not trusted(code.co_filename) and not frozen and not (code.co_filename == "<string>"
                    and code.co_name in {"__init__", "__repr__", "__eq__", "__hash__", "__setattr__", "__delattr__"}):
                packaged.append((module, code))
        if packaged:
            from .frozen_runtime_code import frozen_module_code_origins
            try:
                if not frozen_module_code_origins(tuple(packaged)): return False
            except InterruptedError: raise
            except (AttributeError, OSError, TypeError, ValueError): return False
        safe_types = (type(None), bool, int, float, complex, str, bytes, tuple, list, dict, set, frozenset,
            property, staticmethod, classmethod,
            types.GetSetDescriptorType, types.MethodDescriptorType,
            _LOCK_TYPE, _RLOCK_TYPE, ContextVar, torch.dtype, torch.device, torch.layout)
        for _reference, _kind, _name, expected in self.lookups:
            if type(expected) is weakref.ReferenceType: continue
            if (type(expected) is tuple and len(expected) == 3 and expected[0] is _WEAK_TYPE_ID
                    and type(expected[1]) is weakref.ReferenceType and expected[1]() is not None
                    and type(expected[2]) is int): continue
            if (type(expected) is not tuple or len(expected) != 2 or not any(expected[0] is kind for kind in safe_types)
                    or type(expected[1]) is not int): return False
        # A replaced CodeType can carry arbitrary objects in co_consts.
        # Native immutable literals/code are safe; opaque constants are not.
        codes = self.borrowed_codes()
        if codes is None: return False
        pending, seen = list(codes), set()
        while pending:
            value = pending.pop()
            if id(value) in seen: continue
            if len(seen) >= 32768: return False
            seen.add(id(value)); kind = type(value)
            if kind is types.CodeType: pending.extend(value.co_consts)
            elif kind is tuple or kind is frozenset: pending.extend(value)
            elif not any(kind is allowed for allowed in (type(None), bool, int, float, complex, str, bytes, type(Ellipsis))):
                return False
        if tuple_origins:
            if any(_TUPLE_ORIGIN(reference()) is None for reference in tuple_origins): return False
            try: self.charge(sys.getsizeof(tuple_origins) + sys.getsizeof(()))
            except (ValueError, MemoryError): return False
            self._parking_tuple_origins = tuple(tuple_origins)
        if abc_origin is not None:
            try: self.charge(sys.getsizeof(abc_origin) + sys.getsizeof(abc_origin[0]))
            except (ValueError, MemoryError): return False
            self._parking_frozen_abc = abc_origin
        self._parking_audited = self.codes, self.functions, self.lookups, self.absent_imports
        return True


def prefix_code_closure(nodes, *, callers=(), cache=None, admit_graph=None, expand_graph=None, metadata_limit=None):
    """Return actual skipped code + helper closure, or conservative None.

    Input is the already canonical-checked pure node list, never a serialized
    declaration. The bounded cache stores immutable code and weak witnesses,
    and is revalidated; instrumentation state is deliberately NOT cached.
    """
    try:
        if metadata_limit is not None and (type(metadata_limit) is not int
                or not 1 <= metadata_limit <= MAX_METADATA_BYTES): return None
        if not external_wrappers_current(): return None
        classes = tuple({id(type(node)): type(node) for _name, node in nodes}.values())
        functions = tuple(_member(cls, name) for cls in classes for name in _CALL_METHODS)
        functions += tuple(callers)
        key = tuple((id(value), id(value.__code__ if type(value) is types.FunctionType else None))
            for value in functions), tuple(map(id, classes))
        if cache is not None and key in cache:
            entry = cache[key]
            # A changed callable/global/default can add effects. Do not
            # bless that change as a newly pure helper within this request.
            return entry.borrowed_codes() if entry is not None and entry.current() else None
        if cache is not None:
            if len(cache) >= 4 or any(entry is not None and not entry.current() for entry in cache.values()): return None
            first = not cache
            cache[key] = None  # Refused/unknown graphs are not rebuilt on every stage.
            if not first and admit_graph is not None and not admit_graph(): return None
        packages = set()
        for function in functions:
            if type(function) is not types.FunctionType: continue
            package, module = function.__globals__.get("__package__"), function.__module__
            if (package is not None and type(package) is not str
                    or module is not None and type(module) is not str): return None
            if module != "torch.nn.modules.module": packages.add(package)
        control_type = type(nodes[0][1]) if nodes and nodes[0][0] == "" else None
        entry = _Closure(packages, control_type, metadata_limit=metadata_limit, expand=expand_graph)
        for cls in classes: entry.add(cls)
        for cls in classes:
            for name in _CALL_METHODS:
                entry.add(_member(cls, name), deep=cls is not control_type)
        for function in callers: entry.add(function, deep=False)
        entry.build()
        if not entry.codes or not entry.current(): return None
        entry.compact()
        if cache is not None: cache[key] = entry
        return entry.codes
    except (AttributeError, TypeError, ValueError, RuntimeError, RecursionError, MemoryError): return None
