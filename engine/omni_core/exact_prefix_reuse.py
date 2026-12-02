"""Request-local COW reuse of exact native pure prefix work.

No saved answers, token choices, sampler, source lookup or persistent cache.
Only actual owner-serialized forwards enable this seam. Standard/Ultra regional
trials and connected temporal/cortical transitions still run normally.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from collections import OrderedDict
import threading
import time
import sys
import types
import weakref
import struct
import pathlib as _PATHLIB

from .acceleration import acceleration_enabled

_THREAD_CURRENT, _THREAD_IDENT = threading.current_thread, threading.get_ident
_THREAD_CURRENT_CODE = _THREAD_CURRENT.__code__
_POLICY_LOCK_TYPE = type(threading.RLock())


_REQUEST = ContextVar("owned_exact_prefix_request", default=None)
_WAVE = ContextVar("owned_exact_basic_prefix_wave", default=None)
_ORDINARY = ContextVar("owned_ordinary_pure_prefix_forward", default=None)
_CODE_METADATA_OWNER = ContextVar("owned_prefix_code_metadata_only", default=None)
_ORDINARY_ISSUED = weakref.WeakSet()
_OPTIONAL_WORK = ContextVar("owned_optional_prefix_allocation", default=0)
_RECLAIMING = ContextVar("owned_optional_prefix_retirement", default=False)
_METADATA_LIMIT = 1024 * 1024
_PURE_METHODS = ("__call__", "_call_impl", "_wrapped_call_impl", "forward", "forward_cached",
    "causal_summaries", "causal_step", "_generation_step_bounded", "_generation_signature", "_prefill_block_tokens",
    "_working_pager", "_prefill_block_bytes",
    "generate", "_generate_scoped_iter", "_generate_scoped_iter_impl", "check_cancelled", "digest",
    "__torch_dispatch__", "__torch_function__", "_admit_device")
_CANONICAL_PURE = weakref.WeakKeyDictionary()
_CANONICAL_LOCK = threading.RLock()
_CANONICAL_HELPERS = weakref.WeakKeyDictionary()
_NATIVE_HELPER_MODULES = weakref.WeakKeyDictionary()
_NATIVE_HELPER_NAMESPACES = {}
_NATIVE_TUPLE_ORIGINS = weakref.WeakKeyDictionary()
_TUPLE_CODE_READERS = None
_TYPE_NAMESPACE = type.__dict__["__dict__"]
_LRU_WRAPPER = vars(sys.modules["functools"]).get("_lru_cache_wrapper")
_NATIVE_PATH_LAYOUTS = ()
_NATIVE_PATH_BASE = _PATHLIB.PurePath
_EVENT_TYPE, _EVENT_IS_SET = threading.Event, threading.Event.is_set
_EVENT_IS_SET_CODE = _EVENT_IS_SET.__code__
_EVENT_GETATTRIBUTE = threading.Event.__getattribute__


@contextmanager
def without_exact_prefix_authority():
    """Do not lend an owner-thread prefix request to copied worker contexts.

    This neither closes the owner's entries nor grants another cache. A
    private lane runs its original forward without publishing into shared
    request hints, counters, pending deliveries or ordinary-prefix state.
    """
    request = _REQUEST.set(None)
    wave = _WAVE.set(None)
    ordinary = _ORDINARY.set(None)
    try:
        yield
    finally:
        _ORDINARY.reset(ordinary)
        _WAVE.reset(wave)
        _REQUEST.reset(request)


def _instance_method(cls, field):
    # getattr(Class, '__call__') can manufacture a metaclass-bound wrapper
    # even when instances are not callable. Observe the actual instance MRO.
    for base in cls.__mro__:
        if field in vars(base):
            value = vars(base)[field]
            return value.__func__ if isinstance(value, (staticmethod, classmethod)) else value
    return None


def _default_state(value):
    if type(value) is float: return float, struct.pack("!d", value)
    if value is None or type(value) in (str, bool, int): return type(value), value
    if type(value) is tuple: return tuple(_default_state(item) for item in value)
    # Native default dtype/device atoms are immutable; arbitrary Tensor/list
    # defaults could hide changed values outside the model source epoch.
    if type(value).__module__ == "torch" and type(value).__name__ in {"dtype", "device"}: return type(value), str(value)
    raise ValueError("pure callable has an opaque mutable default")


def _reference(value):
    try: return weakref.ref(value)
    except TypeError: return lambda: value


def _callable_state(function, seen=None):
    seen = set() if seen is None else seen
    if id(function) in seen: return ()
    seen.add(id(function))
    code = getattr(function, "__code__", None)
    cells = tuple(cell.cell_contents for cell in getattr(function, "__closure__", None) or ())
    bindings = tuple(("literal", _default_state(value)) if value is None or type(value) in (str, bool, int, float, tuple)
        else ("reference", _reference(value)) for value in cells)
    result = [(_reference(function), code,
        _default_state(getattr(function, "__defaults__", None)),
        tuple((key, _default_state(value)) for key, value in sorted((getattr(function, "__kwdefaults__", None) or {}).items())), bindings)]
    wrapped = getattr(function, "__wrapped__", None)
    if wrapped is not None: result.extend(_callable_state(wrapped, seen))
    for value in cells:
        if isinstance(value, types.FunctionType): result.extend(_callable_state(value, seen))
    return tuple(result)


def _helper_state(function):
    """Original callable metadata only, never a first-use purity decision."""
    if type(function) is types.FunctionType:
        defaults, keywords, cells = function.__defaults__, function.__kwdefaults__, function.__closure__
        metadata = vars(function)
        if (defaults is not None and type(defaults) is not tuple
                or keywords is not None and (type(keywords) is not dict or any(type(key) is not str for key in keywords))
                or type(metadata) is not dict):
            raise ValueError("native helper has opaque default metadata")
        return (function, function.__code__, defaults, keywords,
            () if keywords is None else tuple((key, id(value)) for key, value in keywords.items()),
            tuple((cell, id(cell.cell_contents)) for cell in cells or ()), metadata.get("__wrapped__"))
    if type(function) is _LRU_WRAPPER:
        metadata = vars(function)
        if type(metadata) is not dict: raise ValueError("native helper has opaque wrapper metadata")
        return function, None, None, None, (), (), metadata.get("__wrapped__")
    raise ValueError("native helper is not an original Python callable")


def _helper_current(row):
    if type(row) is not tuple or len(row) != 7: return False
    compact = type(row[0]) is weakref.ReferenceType
    function = row[0]() if compact else row[0]
    if type(function) is types.FunctionType and function.__code__ is not row[1]: return False
    if compact and type(function) is types.FunctionType and (
            not _helper_definition_value_matches(function.__defaults__, row[2])
            or not _helper_definition_value_matches(function.__kwdefaults__, row[3])): return False
    try: actual = _helper_state(function)
    except (TypeError, ValueError): return False
    if compact:
        return (actual[1] is row[1] and all(_helper_definition_value_matches(actual[index], row[index]) for index in (2, 3))
            and _helper_atom_matches(actual[6], row[6]) and actual[4] == row[4]
            and len(actual[5]) == len(row[5]) and all(id(cell) == old[0]
                and _helper_definition_value_matches(cell.cell_contents, old[1]) for (cell, _value), old in zip(actual[5], row[5])))
    return (all(actual[index] is row[index] for index in (0, 1, 2, 3, 6))
        and actual[4] == row[4] and len(actual[5]) == len(row[5])
        and all(current[0] is old[0] and current[1] == old[1] for current, old in zip(actual[5], row[5])))


def _helper_atom(value):
    try: return weakref.ref(value)
    except TypeError: return type(value), id(value)


def _helper_atom_matches(value, atom):
    if type(atom) is weakref.ReferenceType: return atom() is not None and atom() is value
    return type(value) is atom[0] and id(value) == atom[1]


def _helper_native_path_layouts():
    """Original stdlib layouts, recorded before any input/helper lookup."""
    result = []
    for kind in (_PATHLIB.PosixPath, _PATHLIB.WindowsPath):
        if type(kind) is not type: continue
        mro = type.__dict__["__mro__"].__get__(kind, type(kind))
        logical = []
        for name in ("_raw_paths", "_parts", "_drv", "_root"):
            descriptor = next((_TYPE_NAMESPACE.__get__(base, type(base))[name] for base in mro
                if name in _TYPE_NAMESPACE.__get__(base, type(base))), None)
            if type(descriptor) is types.MemberDescriptorType: logical.append((name, descriptor))
        names = tuple(name for name, _descriptor in logical)
        if "_raw_paths" in names: logical = [(name, descriptor) for name, descriptor in logical if name == "_raw_paths"]
        elif any(name not in names for name in ("_parts", "_drv", "_root")): continue
        metadata = []
        for name in ("__getattribute__", "__getattr__", "__fspath__", "__str__", "__eq__", "__hash__", "__truediv__"):
            value = next((_TYPE_NAMESPACE.__get__(base, type(base))[name] for base in mro
                if name in _TYPE_NAMESPACE.__get__(base, type(base))), None)
            state = _compact_helper_row(_helper_state(value)) if type(value) is types.FunctionType else None
            metadata.append((name, _helper_atom(value), state))
        result.append((kind, mro, tuple(logical), tuple(metadata)))
    return tuple(result)


def _helper_native_path_state(value):
    """Only exact original paths: no parsing, getters, fspath, str or equality."""
    kind = type(value)
    for original_kind, original_mro, logical, metadata in _NATIVE_PATH_LAYOUTS:
        if kind is not original_kind: continue
        if type(kind) is not type: return None
        mro = type.__dict__["__mro__"].__get__(kind, type(kind))
        if len(mro) != len(original_mro) or any(left is not right for left, right in zip(mro, original_mro)): return None
        for name, atom, state in metadata:
            current = next((_TYPE_NAMESPACE.__get__(base, type(base))[name] for base in mro
                if name in _TYPE_NAMESPACE.__get__(base, type(base))), None)
            if not _helper_atom_matches(current, atom) or state is not None and not _helper_current(state): return None
        result, count = [], 0
        for name, descriptor in logical:
            current = next((_TYPE_NAMESPACE.__get__(base, type(base))[name] for base in mro
                if name in _TYPE_NAMESPACE.__get__(base, type(base))), None)
            if current is not descriptor: return None
            try: raw = descriptor.__get__(value, kind)
            except (AttributeError, TypeError): return None
            if name == "_raw_paths" or name == "_parts":
                if type(raw) is not list or len(raw) > 256 or any(type(part) is not str for part in raw): return None
                count += sum(len(part) for part in raw)
                item = name, id(raw), tuple(raw)
            else:
                if type(raw) is not str: return None
                count += len(raw)
                item = name, raw
            if count > 32768: return None
            result.append(item)
        return tuple(result)
    return None


def _helper_definition_value(value, depth=0):
    """No retained defaults/cells; include values as well as container IDs.

    Original immutable atoms and weak objects resist allocation-ID ABA.
    Opaque non-weak values are metadata-only: they never qualify math reuse.
    """
    kind = type(value)
    if depth >= 16: raise ValueError("native helper defaults are too deeply nested")
    if value is None or kind is bool or kind is int or kind is str or kind is bytes:
        return "literal", kind, value
    if kind is float: return "literal", kind, struct.pack("!d", value)
    if kind is complex: return "literal", kind, struct.pack("!dd", value.real, value.imag)
    if kind is tuple:
        return "tuple", id(value), tuple(_helper_definition_value(item, depth + 1) for item in value)
    if kind is dict:
        if any(type(key) is not str for key in value): raise ValueError("native helper has opaque keyword names")
        return "dict", id(value), tuple((key, _helper_definition_value(item, depth + 1)) for key, item in value.items())
    path = _helper_native_path_state(value)
    if path is not None: return "native-path", kind, id(value), path
    mro = type.__dict__["__mro__"].__get__(kind, type(kind))
    if any(base is _NATIVE_PATH_BASE for base in mro): return "opaque", kind, id(value)
    library = sys.modules.get("torch")
    if type(library) is types.ModuleType and (kind is vars(library).get("dtype") or kind is vars(library).get("device")):
        return "literal", kind, str(value)
    try: return "weak", weakref.ref(value), id(value)
    except TypeError: return "opaque", kind, id(value)


def _helper_definition_values_provable(value):
    if value[0] == "opaque": return False
    if value[0] == "tuple": return all(_helper_definition_values_provable(item) for item in value[2])
    if value[0] == "dict": return all(_helper_definition_values_provable(item) for _key, item in value[2])
    return True


def _helper_definition_value_matches(value, expected):
    tag = expected[0]
    if tag == "native-path":
        return (type(value) is expected[1] and id(value) == expected[2]
            and _helper_native_path_state(value) == expected[3])
    if tag == "weak": return expected[1]() is not None and expected[1]() is value
    if tag == "opaque": return type(value) is expected[1] and id(value) == expected[2]
    if tag == "tuple":
        return (type(value) is tuple and id(value) == expected[1] and len(value) == len(expected[2])
            and all(_helper_definition_value_matches(item, old) for item, old in zip(value, expected[2])))
    if tag == "dict":
        return (type(value) is dict and id(value) == expected[1] and len(value) == len(expected[2])
            and all(type(key) is str for key in value)
            and all(key in value and _helper_definition_value_matches(value[key], old) for key, old in expected[2]))
    if tag != "literal" or type(value) is not expected[1]: return False
    if type(value) is float: return struct.pack("!d", value) == expected[2]
    if type(value) is complex: return struct.pack("!dd", value.real, value.imag) == expected[2]
    if value is None or type(value) is bool or type(value) is int or type(value) is str or type(value) is bytes:
        return value == expected[2]
    library = sys.modules.get("torch")
    return (type(library) is types.ModuleType and (type(value) is vars(library).get("dtype")
        or type(value) is vars(library).get("device")) and str(value) == expected[2])


def _compact_helper_row(row):
    return (weakref.ref(row[0]), row[1], _helper_definition_value(row[2]), _helper_definition_value(row[3]), row[4],
        tuple((id(cell), _helper_definition_value(cell.cell_contents)) for cell, _value in row[5]), _helper_atom(row[6]))


def _compact_helper_definitions(definitions):
    symbols, members, attributes, functions = definitions
    return (tuple((name, _helper_atom(value)) for name, value in symbols),
        tuple((weakref.ref(owner), name, _helper_atom(value)) for owner, name, value in members),
        tuple((weakref.ref(owner), name, _helper_atom(value)) for owner, name, value in attributes),
        tuple(_compact_helper_row(row) for row in functions))


def _helper_class_namespace(value):
    if value is None: return None
    try: result = _TYPE_NAMESPACE.__get__(value, type(value))
    except TypeError: return None
    return result if type(result) is types.MappingProxyType else None


def _helper_functions(values):
    pending, result, seen = list(values), [], set()
    while pending:
        value = pending.pop()
        kind = type(value)
        if kind is staticmethod or kind is classmethod: pending.append(value.__func__); continue
        if kind is property:
            pending.extend(item for item in (value.fget, value.fset, value.fdel) if item is not None); continue
        if kind is not types.FunctionType and kind is not _LRU_WRAPPER: continue
        if id(value) in seen: continue
        if len(seen) >= 8192: raise ValueError("native helper definition inventory is too large")
        seen.add(id(value)); row = _helper_state(value); result.append(row)
        pending.append(row[6])
        pending.extend(cell.cell_contents for cell, _identity in row[5])
        pending.extend(row[2] or ())
        pending.extend(() if row[3] is None else row[3].values())
    return tuple(result)


def _helper_definitions(namespace):
    name, package = namespace.get("__name__"), namespace.get("__package__")
    if type(name) is not str or package is not None and type(package) is not str:
        raise ValueError("native helper module has opaque names")
    symbols, members, attributes, functions = [], [], [], []
    for field, value in tuple(namespace.items()):
        if type(field) is not str or field.startswith(("_DIRECT_ACTIVITY", "_register_direct", "_direct_")): continue
        kind = type(value)
        if kind is types.FunctionType or kind is _LRU_WRAPPER:
            owner = value.__module__
            if type(owner) is str and (owner == name or package and owner.startswith(package + ".")):
                symbols.append((field, value)); functions.append(value)
            continue
        fields = _helper_class_namespace(value)
        if fields is None: continue
        owner = fields.get("__module__")
        if type(owner) is not str: continue
        if owner != name:
            if package and owner.startswith(package + "."): symbols.append((field, value))
            continue
        symbols.append((field, value))
        for member, item in tuple(fields.items()):
            if (type(item) is types.FunctionType or type(item) is staticmethod or type(item) is classmethod
                    or type(item) is property):
                members.append((value, member, item)); functions.append(item)
        attributes.extend((value, member, fields.get(member))
            for member in ("__init__", "__new__", "__getattribute__", "__getattr__", "__dict__"))
    return tuple(symbols), tuple(members), tuple(attributes), _helper_functions(functions)


def _helper_definitions_current(namespace, definitions, *, compact=False):
    if type(namespace) is not dict or type(definitions) is not tuple or len(definitions) != 4: return False
    symbols, members, attributes, functions = definitions
    if any(type(value) is not tuple for value in definitions): return False
    if any(type(field) is not str or (not _helper_atom_matches(namespace.get(field), value) if compact
            else namespace.get(field) is not value) for field, value in symbols): return False
    known = {}
    for owner, field, expected in members:
        owner = owner() if compact else owner
        fields = _helper_class_namespace(owner)
        if fields is None or (not _helper_atom_matches(fields.get(field), expected) if compact
                else fields.get(field) is not expected): return False
        known.setdefault(id(owner), set()).add(field)
    for owner, field, expected in attributes:
        owner = owner() if compact else owner
        fields = _helper_class_namespace(owner)
        if fields is None or (not _helper_atom_matches(fields.get(field), expected) if compact
                else fields.get(field) is not expected): return False
        for name, value in fields.items():
            if type(name) is not str: return False
            if ((type(value) is types.FunctionType or type(value) is staticmethod or type(value) is classmethod
                    or type(value) is property) and name not in known.get(id(owner), ())): return False
    return all(_helper_current(row) for row in functions)


def _install_helper_definitions(namespace, definitions):
    global _TUPLE_CODE_READERS
    name = namespace.get("__name__")
    if type(name) is not str: return False
    module = sys.modules.get(name)
    if type(module) is not types.ModuleType or vars(module) is not namespace: return False
    with _CANONICAL_LOCK:
        existing = _NATIVE_HELPER_MODULES.get(module)
        if existing is not None: return _helper_definitions_current(namespace, existing[0], compact=True)
        if not _helper_definitions_current(namespace, definitions): return False
        try: compact = _compact_helper_definitions(definitions)
        except (TypeError, ValueError): return False
        if not _helper_definitions_current(namespace, definitions): return False
        _NATIVE_HELPER_MODULES[module] = compact, dict(compact[0])
        _NATIVE_HELPER_NAMESPACES[id(namespace)] = weakref.ref(module)
        if name == __package__ + ".jsonl_span_runtime" and _TUPLE_CODE_READERS is None:
            readers = tuple(namespace.get(key) for key in ("matches", "matches_defaults", "matches_kwdefaults"))
            if all(type(reader) is types.FunctionType for reader in readers):
                _TUPLE_CODE_READERS = (weakref.ref(module), *readers)
        tuple_constructors = {}
        for owner, field, descriptor in definitions[1]:
            if field != "__new__" or type(owner) is not type or owner.__bases__ != (tuple,) or type(descriptor) is not staticmethod:
                continue
            name, constructor = owner.__name__, descriptor.__func__
            if (namespace.get(name) is owner and type(constructor) is types.FunctionType
                    and constructor.__name__ == "__new__" and constructor.__code__.co_filename == "<string>"
                    and constructor.__code__.co_name in ("<lambda>", "__new__")
                    and constructor.__code__.co_names == ("_tuple_new",)
                    and constructor.__globals__.get("__name__") == "namedtuple_" + name
                    and constructor.__globals__.get("_tuple_new") is tuple.__new__):
                defaults = constructor.__defaults__
                if (not constructor.__code__.co_freevars and constructor.__kwdefaults__ is None
                        and (defaults is None or type(defaults) is tuple and all(type(value) in
                            (type(None), bool, int, float, str, bytes) for value in defaults))):
                    tuple_constructors[constructor] = (weakref.ref(owner), name, id(constructor.__code__),
                        None if defaults is None else id(defaults), defaults)
        for row, saved in zip(definitions[3], compact[3]):
            function = row[0]
            if (type(function) is types.FunctionType and (function.__globals__ is namespace
                    or type(function.__module__) is str and function.__module__ == namespace.get("__name__"))
                    and function not in _CANONICAL_HELPERS):
                _CANONICAL_HELPERS[function] = saved[1:]
            if function in tuple_constructors and function not in _NATIVE_TUPLE_ORIGINS:
                _NATIVE_TUPLE_ORIGINS[function] = weakref.ref(module), namespace.get("__file__"), tuple_constructors[function]
    return True


def register_native_pure_helpers(namespace, *, definitions=None):
    """Definition-time code witnesses; this grants no callback-skip authority.

    Packaged modules call directly at their source footer. Early standalone
    modules may supply their original immutable seven-field function rows;
    an absent record is never reconstructed later in the neural context.
    """
    from pathlib import Path
    if type(namespace) is not dict: return False
    source, caller = namespace.get("__file__"), sys._getframe(1)
    if type(source) is not str: return False
    path, root = Path(source).resolve(), Path(__file__).resolve().parent
    if definitions is None:
        if caller.f_globals is not namespace or path.parent != root: return False
        try: definitions = _helper_definitions(namespace)
        except (TypeError, ValueError): return False
    elif (definitions is not namespace.get("_DIRECT_ACTIVITY_DEFINITIONS")
            or path not in (root / "shared_resource_ledger.py", root.parent / "managed_memory_inventory.py",
                root.parent / "device_usage_scope.py", root.parent / "accelerator_bootstrap.py",
                root / "metal_compile_mode.py")):
        return False
    return _install_helper_definitions(namespace, definitions)


def canonical_pure_function(function):
    if type(function) is not types.FunctionType: return False
    with _CANONICAL_LOCK: expected = _CANONICAL_HELPERS.get(function)
    return (expected is not None and all(_helper_definition_values_provable(expected[index]) for index in (1, 2))
        and all(_helper_definition_values_provable(value) for _cell, value in expected[4])
        and _helper_current((weakref.ref(function), *expected)))


def canonical_tuple_constructor_origin(function):
    """Containing source for an original native declaration's generated constructor."""
    if type(function) is not types.FunctionType: return None
    with _CANONICAL_LOCK: witness = _NATIVE_TUPLE_ORIGINS.get(function)
    if witness is None: return None
    # Keep only the immutable definition defaults recorded above, so a
    # replaced tuple cannot recycle the original address between checks.
    reference, source, (class_reference, name, code, defaults, _original_defaults) = witness
    module, owner = reference(), class_reference()
    if type(module) is not types.ModuleType or type(owner) is not type: return None
    fields = vars(module)
    name_in_runtime = fields.get("__name__")
    descriptor = vars(owner).get("__new__")
    readers = _TUPLE_CODE_READERS
    if readers is None: return None
    origin_reader = readers[0]()
    if type(origin_reader) is not types.ModuleType or sys.modules.get(__package__ + ".jsonl_span_runtime") is not origin_reader:
        return None
    reader_fields = vars(origin_reader)
    if (type(name_in_runtime) is not str or sys.modules.get(name_in_runtime) is not module
            or fields.get("__file__") is not source or fields.get(name) is not owner or owner.__bases__ != (tuple,)
            or type(descriptor) is not staticmethod or descriptor.__func__ is not function
            or function.__globals__.get("_tuple_new") is not tuple.__new__
            or reader_fields.get("matches") is not readers[1] or reader_fields.get("matches_defaults") is not readers[2]
            or reader_fields.get("matches_kwdefaults") is not readers[3]
            or not readers[1](function, code) or not readers[2](function, defaults) or not readers[3](function, None)):
        return None
    return module


def canonical_pure_global(namespace, name, value):
    """Preserve the original alias, including aliases to another native helper."""
    if type(namespace) is not dict or type(name) is not str: return None
    with _CANONICAL_LOCK:
        reference = _NATIVE_HELPER_NAMESPACES.get(id(namespace))
        module = None if reference is None else reference()
        if type(module) is not types.ModuleType or vars(module) is not namespace: return None
        record = _NATIVE_HELPER_MODULES.get(module)
        if record is None: return None
        expected = record[1]
        return _helper_atom_matches(value, expected[name]) if name in expected else True


def native_pure_helper_codes(namespace):
    """Current original definition code only; never observations or grants."""
    if type(namespace) is not dict: return None
    name = namespace.get("__name__")
    if type(name) is not str: return None
    module = sys.modules.get(name)
    with _CANONICAL_LOCK: record = _NATIVE_HELPER_MODULES.get(module) if type(module) is types.ModuleType else None
    if (record is None or vars(module) is not namespace
            or not _helper_definitions_current(namespace, record[0], compact=True)): return None
    pending, codes = [row[1] for row in record[0][3]], {}
    while pending:
        code = pending.pop()
        if type(code) is not types.CodeType or id(code) in codes: continue
        if len(codes) >= 8192: return None
        codes[id(code)] = code
        pending.extend(item for item in code.co_consts if type(item) is types.CodeType)
    return tuple(codes.values())


def native_pure_helper_api_codes():
    """Original registry-helper code for preflighting extra metadata calls.

    The immutable tuple is assembled at this module's definition boundary,
    not while processing a model input. Consumers must preflight the original
    tuple before calling this validator; it never grants callback-skip rights.
    """
    if _NATIVE_HELPER_API_CODES is None: return None
    # Check every original code/alias with raw native metadata BEFORE invoking
    # a helper that might itself have been replaced or modified.
    for reference, code, aliases in _NATIVE_HELPER_API_FUNCTIONS:
        function = reference()
        if type(function) is not types.FunctionType or function.__code__ is not code: return None
        namespace = function.__globals__
        if type(namespace) is not dict or any(namespace.get(name) is not function for name in aliases): return None
    for reference, code, _aliases in _NATIVE_HELPER_API_FUNCTIONS:
        function = reference()
        if not canonical_pure_function(function): return None
        namespace = function.__globals__
        for name in code.co_names:
            if name in namespace and canonical_pure_global(namespace, name, namespace[name]) is False: return None
    return _NATIVE_HELPER_API_CODES


def _build_native_helper_api_codes():
    """Only existing app-owned registry callees; no neural module traversal."""
    names = {"_instance_method", "_default_state", "_reference", "_callable_state", "_register_canonical_pure",
        "register_native_pure_helpers", "native_pure_helper_codes", "native_pure_helper_api_codes",
        "canonical_pure_function", "canonical_pure_global", "canonical_pure_type", "canonical_pure_method"}
    pending = [value for name, value in tuple(globals().items()) if type(value) is types.FunctionType
        and value.__globals__ is globals() and (name in names or name.startswith(("_helper_", "_compact_helper_", "_install_helper_")))]
    functions, codes = {}, {}
    while pending:
        function = pending.pop()
        if id(function) in functions: continue
        if len(functions) >= 256 or not canonical_pure_function(function): return (), None
        functions[id(function)] = (weakref.ref(function), function.__code__,
            tuple(name for name, value in function.__globals__.items() if value is function))
        nested = [function.__code__]
        while nested:
            code = nested.pop()
            if id(code) in codes: continue
            if len(codes) >= 2048: return (), None
            codes[id(code)] = code
            nested.extend(item for item in code.co_consts if type(item) is types.CodeType)
        namespace = function.__globals__
        for name in function.__code__.co_names:
            value = namespace.get(name)
            if type(value) is types.FunctionType and value.__globals__.get("__package__") == __package__:
                pending.append(value)
    return tuple(functions.values()), tuple(codes.values())


# This module's stdlib definition-witness API must exist before the early
# instrumentation module records its own originals at its source footer.
from . import execution_instrumentation as _INSTRUMENTATION
_PYTHON_CALLBACKS_CLEAR = _INSTRUMENTATION.python_callbacks_clear
_PYTHON_CALLBACKS_CLEAR_CODE = _PYTHON_CALLBACKS_CLEAR.__code__


def _register_canonical_pure(*classes, fields=None):
    """Native definition-boundary registration, never first-capture learning.

    This private hook is also used by tiny inert test operators. Plugins do
    not receive it as a permission or a serialized cache capability.
    """
    with _CANONICAL_LOCK:
        for cls in classes:
            if cls in _CANONICAL_PURE: continue
            try:
                values = {field: _callable_state(_instance_method(cls, field)) for field in (_PURE_METHODS if fields is None else fields)}
            except (ValueError, TypeError): continue
            _CANONICAL_PURE[cls] = values
            namespace = _helper_class_namespace(cls)
            if namespace is not None:
                try: helpers = _helper_functions(tuple(namespace.values()))
                except (TypeError, ValueError): continue
                for row in helpers:
                    if type(row[0]) is types.FunctionType and row[0] not in _CANONICAL_HELPERS:
                        try: state = _compact_helper_row(row)[1:]
                        except (TypeError, ValueError): continue
                        _CANONICAL_HELPERS[row[0]] = state


def register_native_pure_module(namespace):
    """Called at the end of known native operator source modules only."""
    import torch
    from pathlib import Path
    caller = sys._getframe(1)
    source = namespace.get("__file__")
    if (caller.f_globals is not namespace or not isinstance(source, str)
            or Path(source).resolve().parent != Path(__file__).resolve().parent):
        return False
    from .prefix_code_closure import pin_external_wrappers
    pin_external_wrappers()
    if not _install_helper_definitions(namespace, _helper_definitions(namespace)): return False
    _register_canonical_pure(*(value for value in tuple(namespace.values()) if isinstance(value, type)
        and value.__module__ == namespace.get("__name__") and issubclass(value, torch.nn.Module)))
    return True


def canonical_pure_type(cls, field):
    with _CANONICAL_LOCK: expected = _CANONICAL_PURE.get(cls, {}).get(field)
    if expected is None: return False
    current = _instance_method(cls, field)
    try: actual = _callable_state(current)
    except (ValueError, TypeError): return False
    def bindings_match(left, right):
        return len(left) == len(right) and all(a[0] == b[0] and
            (a[1] == b[1] if a[0] == "literal" else a[1]() is not None and a[1]() is b[1]())
            for a, b in zip(left, right))
    return (len(actual) == len(expected) and all(old[0]() is new[0]() and old[1] is new[1]
        and old[2:4] == new[2:4] and bindings_match(old[4], new[4]) for old, new in zip(expected, actual)))


def canonical_pure_method(owner, field):
    return canonical_pure_type(type(owner), field)


def _global_hooks_clear():
    from torch.nn.modules import module
    names = ("_global_forward_pre_hooks", "_global_forward_hooks", "_global_forward_hooks_always_called",
        "_global_forward_hooks_with_kwargs", "_global_backward_pre_hooks", "_global_backward_hooks",
        "_global_buffer_registration_hooks", "_global_module_registration_hooks", "_global_parameter_registration_hooks")
    known = set(names) | {"_global_is_full_backward_hook"}
    if {name for name in vars(module) if name.startswith("_global_") and "hook" in name} != known: return False
    if type(getattr(module, "_global_is_full_backward_hook", None)) not in (type(None), bool): return False
    return all(type(getattr(module, name, None)) in (dict, OrderedDict) and not getattr(module, name)
        for name in names)


def _autocast_active():
    import torch
    try:
        cpu, other = torch.is_autocast_enabled("cpu"), torch.is_autocast_enabled()
    except (TypeError, RuntimeError):
        legacy = getattr(torch, "is_autocast_cpu_enabled", None)
        if not callable(legacy): return True
        cpu, other = legacy(), torch.is_autocast_enabled()
    return type(cpu) is not bool or type(other) is not bool or cpu or other


def _modes_clear():
    import torch
    for name in ("_len_torch_dispatch_stack", "_len_torch_function_stack"):
        count = getattr(torch._C, name, None)
        if not callable(count): return False
        value = count()
        if type(value) is not int or value != 0: return False
    dispatch = sys.modules.get("torch.utils._python_dispatch")
    if dispatch is not None:
        active = getattr(dispatch, "is_in_torch_dispatch_mode", None)
        if not callable(active) or active() is not False: return False
    transforms = getattr(torch._C, "_are_functorch_transforms_active", None)
    return callable(transforms) and transforms() is False


def _observers_clear(decoder):
    # Default viewport recording is intentionally suppressed by the actual
    # private forward wrapper. A custom observer may ignore that context, so
    # it always retains ordinary dispatch, including under suppression.
    module = sys.modules.get(__package__ + ".native_core_paging")
    if module is None: return True
    from .native_core_paging import NativeCorePager, _ACTIVITY_OBSERVATION, _DEFAULT_OUTPUT_OBSERVER, _DEFAULT_OUTPUT_OBSERVER_CODE
    for _name, node in _prefix_nodes(decoder):
        pagers = [getattr(node, "_native_core_pager", None)]
        # Native Basic owners bind their actual output observer as _pager,
        # rather than the legacy module mixin's _native_core_pager field.
        basic_pager = getattr(node, "_pager", None)
        if isinstance(basic_pager, NativeCorePager): pagers.append(basic_pager)
        for pager in pagers:
            if pager is None: continue
            if (type(pager) is not NativeCorePager or "observe_output" in vars(pager)
                    or NativeCorePager.observe_output is not _DEFAULT_OUTPUT_OBSERVER
                    or NativeCorePager.observe_output.__code__ is not _DEFAULT_OUTPUT_OBSERVER_CODE): return False
            requests = vars(pager).get("_observation_requests")
            if type(requests) is not dict or requests and _ACTIVITY_OBSERVATION.get(): return False
    basic = sys.modules.get(__package__ + ".basic_cortical_inspection")
    if basic is not None:
        original = getattr(basic, "_DEFAULT_BASIC_OUTPUT_OBSERVER", None)
        if (original is None or basic.observe_basic_output is not original
                or original.__code__ is not getattr(basic, "_DEFAULT_BASIC_OUTPUT_OBSERVER_CODE", None)): return False
    return True


def _prefix_nodes(decoder):
    """Only skipped native roots; stateful regions/experts/heads still run."""
    import torch
    if not isinstance(decoder, torch.nn.Module):
        # Explicitly registered inert component fixtures have a closed manual
        # iterator. Actual production roots are always native Module owners.
        return tuple(decoder.named_modules())
    result = [("", decoder)]
    for field in ("embedding", "global_workspace", "workspace_strength", "memory_projection", "memory_strength", "blocks"):
        node = getattr(decoder, field, None)
        if not isinstance(node, torch.nn.Module): return (("", decoder), (field, node))
        result.extend((field + ("." + name if name else ""), child) for name, child in node.named_modules())
    return tuple(result)


def _clock_ns(): return time.perf_counter_ns()


def best_work_prefix_trial_active():
    """A closed receipt still fences global admission until its context exits."""
    scope = _REQUEST.get()
    return type(scope) is ExactPrefixRequest and scope.ram_only


def _retain_prefix_cleanup(brain, owner, error):
    scope = _REQUEST.get()
    if type(scope) is ExactPrefixRequest and scope.ram_only and scope.brain is brain:
        scope._trial_retirement.hold(owner, None)
        if scope._trial_cleanup_error is None: scope._trial_cleanup_error = error
    else:
        brain.__dict__.setdefault("_exact_prefix_retirements", []).append(owner)


def _preserve_trial_cleanup(error, cleanup):
    try:
        if getattr(error, "best_work_cleanup_error", None) is None: error.best_work_cleanup_error = cleanup
        owner = getattr(cleanup, "best_work_retirement_owner", None)
        if owner is not None and getattr(error, "best_work_retirement_owner", None) is None:
            error.best_work_retirement_owner = owner
    except BaseException:
        pass  # Do not replace the operation error, especially an observed Stop.


def _optional_reclaim_requested(scope, metadata):
    return ((scope is not None and scope.reclaim_requested)
        or (metadata is not None and metadata.reclaim_requested))


def _drain_optional_prefix_reclaim(scope, metadata, *, stop=None):
    if _RECLAIMING.get() or not _optional_reclaim_requested(scope, metadata):
        return
    token = _RECLAIMING.set(True)
    failure = stop

    def attempt(settle, **kwargs):
        nonlocal failure
        try:
            settle(**kwargs)
        except BaseException as cleanup:
            if failure is None:
                failure = cleanup
            elif isinstance(cleanup, InterruptedError) and not isinstance(failure, InterruptedError):
                _preserve_trial_cleanup(cleanup, failure)
                failure = cleanup
            elif cleanup is not failure:
                try:
                    if getattr(failure, "cleanup_error", None) is None:
                        failure.cleanup_error = cleanup
                except BaseException:
                    pass
                _preserve_trial_cleanup(failure, cleanup)

    try:
        if scope is not None and scope.reclaim_requested:
            scope.reclaim_requested = False
            attempt(scope.retire, propagate_stop=True)
            if not scope.ram_only:
                persistent = sys.modules.get(__package__ + ".persistent_prefix_reuse")
                if persistent is not None:
                    attempt(persistent.retire_persistent_prefixes, brain=scope.brain)
        if metadata is not None and metadata.reclaim_requested:
            metadata.reclaim_requested = False
            attempt(metadata.retire_code_metadata)
    finally:
        _RECLAIMING.reset(token)
    if failure is not None and failure is not stop:
        raise failure


def optional_prefix_work(method):
    """Do not retire a template midway through its own optional read/clone.

    A refused optional allocation unwinds normally, then retirement happens
    before the ordinary operation resumes. No live regional trial is closed.
    """
    @wraps(method)
    def guarded(*args, **kwargs):
        token = _OPTIONAL_WORK.set(_OPTIONAL_WORK.get() + 1)
        stop = None
        try: return method(*args, **kwargs)
        except InterruptedError as error:
            stop = error
            raise
        finally:
            _OPTIONAL_WORK.reset(token)
            if not _OPTIONAL_WORK.get():
                _drain_optional_prefix_reclaim(_REQUEST.get(), _CODE_METADATA_OWNER.get(), stop=stop)
    return guarded


@optional_prefix_work
def optional_ram(policy, amount, operation):
    return policy.reserve_ram(amount, operation)


def reclaim_optional_prefixes(policy):
    """Pressure-only pre-admission retirement for this exact owner/request.

    Called outside the ledger transaction. During an optional snapshot read,
    decline admission rather than invalidating its borrowed source wrappers.
    The optional caller unwinds, retires, then performs the ordinary path once.
    """
    scope = _REQUEST.get()
    if best_work_prefix_trial_active():
        if (scope.closed or scope.policy is not policy or scope.brain.resource_policy is not policy
                or scope.thread != threading.get_ident() or scope._thread_owner() is not _THREAD_CURRENT()
                or _RECLAIMING.get()): return False
        if _OPTIONAL_WORK.get():
            scope.reclaim_requested = True
            return False
        token = _RECLAIMING.set(True)
        try:
            retired = scope.retire()
            return bool(retired + int(scope.retire_code_metadata()))
        finally: _RECLAIMING.reset(token)
    if not _RECLAIMING.get() and not _OPTIONAL_WORK.get() and retire_policy_code_metadata(policy): return True
    if scope is None:
        metadata = _CODE_METADATA_OWNER.get()
        if (metadata is None or type(metadata) is not PrefixCodeMetadataOwner or metadata.closed
                or metadata.policy is not policy or metadata.thread != threading.get_ident() or _RECLAIMING.get()):
            return False
        if _OPTIONAL_WORK.get():
            metadata.reclaim_requested = True
            return False
        token = _RECLAIMING.set(True)
        try: return metadata.retire_code_metadata()
        finally: _RECLAIMING.reset(token)
    if (scope is None or scope.closed or scope.policy is not policy
            or scope.brain.resource_policy is not policy or scope.thread != threading.get_ident()
            or _RECLAIMING.get()):
        return False
    if _OPTIONAL_WORK.get():
        scope.reclaim_requested = True
        return False
    token = _RECLAIMING.set(True)
    try:
        retired = scope.retire()
        retired += int(scope.retire_code_metadata())
        persistent = sys.modules.get(__package__ + ".persistent_prefix_reuse")
        if persistent is not None: retired += persistent.retire_persistent_prefixes(scope.brain)
        return bool(retired)
    finally: _RECLAIMING.reset(token)


def _performance_key(decoder, window, signature, policy):
    """Hash-only refusal hint; never sufficient authority for a cache hit."""
    from .standard_regional_tensor_read import _binding
    try:
        return (id(decoder), hash(signature), id(policy), _binding(window)[1:], _execution())
    except (ValueError, RuntimeError, TypeError):
        return None


def _worth_reusing(compute_ns, overhead_ns):
    # Same complete prefix, one natural reference observation, no replay or
    # claim of statistical confidence. Decline ties and a small noise margin.
    return compute_ns > 0 and overhead_ns >= 0 and overhead_ns * 100 < compute_ns * 97


def _size(value, depth=0):
    if depth > 32: raise ValueError("prefix source metadata is too deep")
    if value is None or type(value) in (int, bool, float): return 64
    if type(value) is str: return 128 + len(value) * 4
    if type(value) in (tuple, list): return 128 + sum(_size(item, depth + 1) for item in value)
    # torch.dtype/device in the current signature are immutable identities,
    # never arbitrary Tensor/extension state or a serialized authority.
    import torch
    if type(value) in (torch.dtype, torch.device): return 128
    raise ValueError("prefix source metadata contains an opaque state")


class _StorageLease:
    """Reuse the existing native-storage proof, including surviving views."""
    def __init__(self, lease, value=None):
        from .generation_history import _HistoryPromise
        self.promise = _HistoryPromise(lease)
        if value is not None: self.promise.bind(value)
    def release(self): self.promise.close()

    def retire_after_failure(self, error):
        try:
            self.release()
        except BaseException as cleanup:
            try:
                if getattr(error, "cleanup_error", None) is None: error.cleanup_error = cleanup
            except BaseException:
                pass
        finally:
            # The native-storage retirement queue still holds this exact
            # lease while a view survives or the release awaits an ACK.
            if self.promise.lease is not None:
                try:
                    error.prefix_copy_retirement_owner = self.promise
                    if getattr(error, "retirement_owner", None) is None: error.retirement_owner = self.promise
                except BaseException:
                    pass


class _PrefixEntry:
    def __init__(self, source, tokens, fork, proof, raw_guards, owners, *, cue=None, cue_copy=None,
                 compute_ns=0, setup_ns=0, performance_key=None, controls=None):
        self.source, self.tokens, self.fork, self.proof = source, tokens, fork, proof
        self.raw_guards, self.owners = raw_guards, owners
        # Keep the original cue storage alive so its pointer cannot be reused
        # for another value; compare an independent value proof as well.
        self.cue, self.cue_copy = cue, cue_copy
        self.compute_ns, self.setup_ns, self.performance_key = compute_ns, setup_ns, performance_key
        self.controls = controls
    def close(self):
        self.tokens = self.source = self.proof = self.raw_guards = None
        self.cue = self.cue_copy = None
        self.controls = None
        if self.fork is not None: self.fork.close()
        while self.owners:
            self.owners[-1].release()
            self.owners.pop()


def _retire_holder(brain, fork, owners):
    retirement = _PrefixEntry(None, None, fork, None, None, owners)
    try: retirement.close()
    except Exception as error:
        _retain_prefix_cleanup(brain, retirement, error)


def _close_undelivered_prefix(brain, owners, operation_error=None):
    first = None
    for owner in owners:
        if owner is None:
            continue
        try:
            owner.close()
        except BaseException as cleanup:
            _retain_prefix_cleanup(brain, owner, cleanup)
            if first is None or (isinstance(cleanup, InterruptedError) and not isinstance(first, InterruptedError)):
                first = cleanup
    if first is None:
        return
    if operation_error is None:
        raise first
    if isinstance(first, InterruptedError) and not isinstance(operation_error, InterruptedError):
        raise first from operation_error
    try:
        if getattr(operation_error, "cleanup_error", None) is None:
            operation_error.cleanup_error = first
    except BaseException:
        pass


def _settle_prefix_delivery(scope, fork):
    try:
        fork.settle_delivery_admission()
    except BaseException as error:
        # The release may have taken effect without returning an ACK. Retain
        # its exact outstanding receipts, without a same-unwind retry. Retire
        # the separate unpublished cache even if that acknowledgement failed.
        data, fork.cache = fork.cache, None
        _retain_prefix_cleanup(scope.brain, fork, error)
        _close_undelivered_prefix(scope.brain, (data,), error)
        raise


def _settle_prefix_output_owners(brain, owners):
    if not owners:
        return
    retirement = _PrefixEntry(None, None, None, None, None, list(owners))
    owners.clear()  # A failed release belongs only to the retry holder.
    try:
        retirement.close()
    except BaseException as error:
        _retain_prefix_cleanup(brain, retirement, error)
        from .generation_history import GenerationHistoryCustodyError
        if type(error) is GenerationHistoryCustodyError and isinstance(error.operation_error, InterruptedError):
            stop = error.operation_error
            try:
                if getattr(stop, "retirement_owner", None) is None:
                    stop.retirement_owner = error.retirement_owner
            except BaseException:
                pass
            raise stop from error
        raise


def _prepare_prefix_delivery(scope, ops, *, durable=False):
    if _RECLAIMING.get():
        return False
    metadata = _CODE_METADATA_OWNER.get()
    if not _optional_reclaim_requested(scope, metadata):
        return True
    # Only the outer publisher has finished borrowing the source. Do not
    # drain inside a surrounding preparation or its own reclaim callbacks.
    if _OPTIONAL_WORK.get() != 1 or _REQUEST.get() is not scope:
        return False
    token = _OPTIONAL_WORK.set(0)
    try:
        _drain_optional_prefix_reclaim(scope, metadata)
    finally:
        _OPTIONAL_WORK.reset(token)
    ops.pager.check_cancelled()
    # Persistent restore has already exited its signed RecordRead. A reclaim
    # can revoke that authority independently of the live decoder controls.
    if durable or _REQUEST.get() is not scope or scope.closed:
        return False
    current = ops.unchanged()
    ops.pager.check_cancelled()
    return (current and _REQUEST.get() is scope and not scope.closed
        and not _optional_reclaim_requested(scope, _CODE_METADATA_OWNER.get()))


def _decline_pressure_delivery(scope, key, entry, restore_ns):
    scope.decline(key, "declined-prefix-delivery-after-pressure", compute_ns=entry.compute_ns,
        setup_ns=entry.setup_ns, restore_ns=restore_ns)


def _allow_live_prefix_delivery(scope, ops, key, entry, restore_ns):
    try:
        if _prepare_prefix_delivery(scope, ops):
            return True
    except BaseException as error:
        try:
            _decline_pressure_delivery(scope, key, entry, restore_ns)
        except BaseException as diagnostic:
            _preserve_trial_cleanup(error, diagnostic)
        raise
    _decline_pressure_delivery(scope, key, entry, restore_ns)
    return False


def _allow_durable_prefix_delivery(scope, ops, owners):
    try:
        if _prepare_prefix_delivery(scope, ops, durable=True):
            return True
    except BaseException as error:
        _close_undelivered_prefix(scope.brain, owners, error)
        raise
    _close_undelivered_prefix(scope.brain, owners)
    return False


class _PrefixCodeMetadata:
    def __init__(self, lease):
        self.lease, self.extra_lease, self.cache, self.children = lease, None, {}, []
        self.graph_attempts = 1
        self.total_admitted_bytes = 0
        self.policy = None
        self.thread = threading.get_ident()
        self.thread_owner = weakref.ref(threading.current_thread())
        self.borrower = None
        self.parked = False
        self.retire_pending = False
    def admit(self, policy, amount):
        if amount > 2 * _METADATA_LIMIT: raise ValueError("optional code graph metadata is too large")
        self.policy, self.total_admitted_bytes = policy, amount
        size = min(amount, _METADATA_LIMIT)
        self.lease = policy.reserve_ram(size, "exact prefix instrumentation code metadata")
        self.lease.mark_allocated(size)
        if amount > size:
            remaining = amount - size
            self.extra_lease = policy.reserve_ram(remaining, "exact prefix instrumentation code metadata")
            self.extra_lease.mark_allocated(remaining)
    def close(self):
        self.cache.clear()
        while self.children:
            self.children[-1].close()
            self.children.pop()
        if self.extra_lease is not None:
            self.extra_lease.release()
            self.extra_lease = None
        if self.lease is not None:
            self.lease.release()
            self.lease = None

    def parking_safe(self):
        from .prefix_code_closure import _Closure
        from .offload import _POLICY_RESOURCE_LEASE_NATIVE_CLASS
        from .shared_resource_ledger import _SHARED_ALLOCATION_LEASE_NATIVE_CLASS
        fields = _owner_dictionary(self.policy)
        ledger = None if fields is None else fields.get("_shared_ledger_instance")
        if ledger is None: return False
        if not self.cache or any(type(entry) is not _Closure or not entry.parking_safe() for entry in self.cache.values()): return False

        pending, seen, count = [self], set(), 0
        while pending:
            owner = pending.pop()
            if id(owner) in seen: return False
            seen.add(id(owner))
            if owner.policy is not self.policy: return False
            pending.extend(owner.children)
            for lease in (owner.lease, owner.extra_lease):
                if lease is None: continue
                if (type(lease) is not _POLICY_RESOURCE_LEASE_NATIVE_CLASS or type(lease._lease) is not _SHARED_ALLOCATION_LEASE_NATIVE_CLASS
                        or lease._lease.ledger is not ledger or type(lease._lease.kind) is not str
                        or lease._lease.kind != "ram"
                        or lease._lease._path is not None or lease._lease._publication is not None
                        or type(lease.operation) is not str or lease.operation != "exact prefix instrumentation code metadata"
                        or not _code_status_atoms(lease.status)): return False
                count += 1
        return 1 <= count <= 8 and all(entry.weaken_for_parking() for entry in self.cache.values())


def _code_status_atoms(value):
    pending, seen = [value], set()
    while pending:
        item = pending.pop(); kind = type(item)
        if any(kind is allowed for allowed in (type(None), bool, int, float, str)): continue
        if not any(kind is allowed for allowed in (dict, tuple, list)) or id(item) in seen: return False
        if len(seen) >= 4096: return False
        seen.add(id(item))
        if kind is dict:
            if any(type(key) is not str for key in item): return False
            pending.extend(item.values())
        else: pending.extend(item)
    return True


def _policy_code_fields(policy):
    module = sys.modules.get(__package__ + ".offload")
    if module is None or type(policy) is not vars(module).get("_RESOURCE_POLICY_NATIVE_CLASS"): return None
    fields = _owner_dictionary(policy)
    if fields is None or type(fields.get("_shared_ledger_lock")) is not _POLICY_LOCK_TYPE: return None
    return fields


def _code_thread_current(owner):
    return (threading.current_thread is _THREAD_CURRENT and threading.get_ident is _THREAD_IDENT
        and _THREAD_CURRENT.__code__ is _THREAD_CURRENT_CODE and owner.thread == _THREAD_IDENT()
        and owner.thread_owner() is _THREAD_CURRENT())


def _checkout_policy_code(holder):
    """One same-policy admitted owner; never a request or input capability."""
    fields = _policy_code_fields(holder.policy)
    if fields is None: return None, False
    if (threading.current_thread is not _THREAD_CURRENT or threading.get_ident is not _THREAD_IDENT
            or _THREAD_CURRENT.__code__ is not _THREAD_CURRENT_CODE): return None, True
    with fields["_shared_ledger_lock"]:
        if fields.get("_exact_prefix_code_catalog_poisoned") is True: return None, True
        owner = fields.get("_exact_prefix_code_catalog")
        if owner is not None:
            if type(owner) is not _PrefixCodeMetadata or owner.policy is not holder.policy or not _code_thread_current(owner): return None, True
            if owner.retire_pending: return None, True
            borrower = None if owner.borrower is None else owner.borrower()
            if borrower is not None and borrower is not holder: return None, True
            if borrower is None and owner.borrower is not None and not owner.parked: return None, True
            if any(entry is not None and not entry.current() for entry in owner.cache.values()):
                fields["_exact_prefix_code_catalog_poisoned"] = True
                return None, True
        else:
            if fields.get("_exact_prefix_code_retirements"): return None, True
            owner = _PrefixCodeMetadata(None)
            owner.policy = holder.policy
            fields["_exact_prefix_code_catalog"] = owner
        owner.borrower = weakref.ref(holder)
        owner.parked = False
        return owner, True


def _park_policy_code(holder):
    owner = holder.code_metadata
    fields = _policy_code_fields(holder.policy)
    if (owner is None or fields is None or not _code_thread_current(owner)
            or owner.borrower is None or owner.borrower() is not holder or owner.retire_pending): return False
    if any(entry is not None and not entry.current() for entry in owner.cache.values()):
        fields["_exact_prefix_code_catalog_poisoned"] = True
        return False
    try:
        if not owner.parking_safe(): return False
    except InterruptedError: raise
    except (AttributeError, TypeError, ValueError, OSError, MemoryError, RuntimeError): return False
    with fields["_shared_ledger_lock"]:
        if (fields.get("_exact_prefix_code_catalog") is not owner or holder.code_metadata is not owner
                or owner.borrower is None or owner.borrower() is not holder or owner.retire_pending): return False
        owner.borrower = None
        owner.parked = True
        holder.code_metadata = None
    return True


def _detach_policy_code(policy, owner):
    fields = _policy_code_fields(policy)
    if fields is not None:
        with fields["_shared_ledger_lock"]:
            if fields.get("_exact_prefix_code_catalog") is owner:
                fields["_exact_prefix_code_catalog"] = None
    owner.borrower = None
    owner.parked = False


def retire_policy_code_metadata(policy, *, require_retired=False):
    """Retire idle original code custody; no model work or new admission."""
    if best_work_prefix_trial_active(): return False
    fields = _policy_code_fields(policy)
    if fields is None: return False
    retired = fields.get("_exact_prefix_code_retirements", [])
    if type(retired) is not list or len(retired) > 4: return False
    released = False
    for pending in tuple(retired):
        if type(pending) is not _PrefixCodeMetadata or pending.policy is not policy: return False
        pending.close()
        retired.remove(pending)
        released = True
    with fields["_shared_ledger_lock"]:
        owner = fields.get("_exact_prefix_code_catalog")
        if owner is None: return released
        if type(owner) is not _PrefixCodeMetadata or owner.policy is not policy: return False
        borrower = None if owner.borrower is None else owner.borrower()
        if borrower is None: fields["_exact_prefix_code_catalog"] = None
    if borrower is not None:
        if (_code_thread_current(owner) and not _OPTIONAL_WORK.get() and borrower.policy is policy
                and borrower.code_metadata is owner): return borrower.retire_code_metadata()
        if require_retired: owner.retire_pending = True
        return False
    token = _RECLAIMING.set(True)
    try: owner.close()
    except BaseException as error:
        fields.setdefault("_exact_prefix_code_retirements", []).append(owner)
        error.retirement_owner = owner
        raise
    finally: _RECLAIMING.reset(token)
    return True


def _admit_code_metadata(owner, policy, amount, *, graph=False):
    if (owner is None or owner.policy is not policy or owner.thread != threading.get_ident()
            or type(amount) is not int or amount <= 0
            or owner.total_admitted_bytes + amount > 8 * _METADATA_LIMIT
            or graph and owner.graph_attempts >= 4): return False
    if graph: owner.graph_attempts += 1
    # Count the whole attempt even if its release later needs an ACK retry.
    owner.total_admitted_bytes += amount
    child = _PrefixCodeMetadata(None)
    owner.children.append(child)
    try:
        child.admit(policy, amount)
        return True
    except InterruptedError:
        raise
    except (ValueError, RuntimeError, OSError, MemoryError):
        try: child.close()
        except InterruptedError: raise
        except Exception: pass
        else: owner.children.remove(child)
        return False


def _retire_code_metadata_preserving_stop(holder, stop):
    try: holder.retire_code_metadata()
    except BaseException as cleanup:
        # The holder already retains the actual failed-release owner. A
        # cleanup/ACK error is evidence, never a replacement for Stop which
        # an optional caller could otherwise mistake for an ordinary miss.
        try:
            stop.cleanup_error = cleanup
            owner = getattr(cleanup, "retirement_owner", None)
            if owner is not None: stop.retirement_owner = owner
        except BaseException:
            pass  # Even annotation failure must not mask the original Stop.


def _metadata_callbacks_clear(holder, nodes, callers, active_codes):
    from .prefix_code_closure import METADATA_BYTES, prefix_code_closure
    if holder.closed or holder.thread != threading.get_ident(): return False
    if holder.code_metadata is None:
        try:
            owner, managed = (None, False) if best_work_prefix_trial_active() else _checkout_policy_code(holder)
            if managed and owner is None: return False
            holder.code_metadata = owner if managed else _PrefixCodeMetadata(None)
            if holder.code_metadata.lease is None:
                holder.code_metadata.admit(holder.policy, METADATA_BYTES)
        except InterruptedError as stop:
            _retire_code_metadata_preserving_stop(holder, stop)
            raise
        except (ValueError, RuntimeError, OSError, MemoryError):
            holder.retire_code_metadata()
            return False
    owner = holder.code_metadata
    if owner.policy is not holder.policy or owner.thread != holder.thread: return False
    try:
        codes = prefix_code_closure(nodes, callers=callers, cache=owner.cache,
            admit_graph=lambda: _admit_code_metadata(owner, holder.policy, METADATA_BYTES, graph=True),
            expand_graph=lambda amount: _admit_code_metadata(owner, holder.policy, amount))
    except InterruptedError as stop:
        _retire_code_metadata_preserving_stop(holder, stop)
        raise
    if owner.retire_pending:
        holder.retire_code_metadata()
        return False
    return codes is not None and _callbacks_clear(codes + active_codes)


class ExactPrefixRequest:
    """One owner/request, one exact whole-prefix checkpoint, bounded DATA."""
    def __init__(self, brain, *, ram_only=False):
        self.brain, self.policy, self.thread = brain, brain.resource_policy, threading.get_ident()
        self._thread_owner = weakref.ref(_THREAD_CURRENT())
        self.entry, self.closed, self.hits, self.misses = None, False, 0, 0
        self.pending = None
        self.partial_features = None
        self.connected_waves = []
        self.reclaim_requested = False
        self.declined_key, self.last_timing = None, None
        self._timing_entry = None
        self.code_metadata = None
        self._ram_only = ram_only
        if ram_only:
            from .best_work import BestWorkRetirement
            self._trial_retirement = BestWorkRetirement()
            self._trial_cleanup_error = None

    @property
    def ram_only(self): return self._ram_only

    @optional_prefix_work
    def instrumentation_clear(self, nodes, callers, active_codes):
        return _metadata_callbacks_clear(self, nodes, callers, active_codes)

    def admit_code_graph(self, amount):
        return _admit_code_metadata(self.code_metadata, self.policy, amount, graph=True)

    def retire_code_metadata(self):
        owner, self.code_metadata = self.code_metadata, None
        if owner is None: return False
        if not self.ram_only: _detach_policy_code(self.policy, owner)
        started, settled = _clock_ns(), False
        try:
            owner.close()
            settled = True
        except InterruptedError as error:
            _retain_prefix_cleanup(self.brain, owner, error)
            raise
        except Exception as error:
            _retain_prefix_cleanup(self.brain, owner, error)
        finally:
            elapsed = _clock_ns() - started
            charge = max(0, elapsed)
            entries = ([] if self.entry is None else [self.entry]) + [entry
                for wave in self.connected_waves for entry in wave.entries.values()]
            for entry in entries:
                if hasattr(entry, "setup_ns"): entry.setup_ns += charge
            records = [(self.last_timing, "referencePrefixNs")] + [
                (wave.last_timing, "referenceNs") for wave in self.connected_waves]
            for record, reference in records:
                if record is None: continue
                record["setupNs"] = record.get("setupNs", 0) + charge
                record["codeMetadataCleanupNs"] = record.get("codeMetadataCleanupNs", 0) + charge
                record["codeMetadataRetirementSettled"] = settled
                if (str(record.get("decision", "")).startswith("observed-") and
                        (not settled or elapsed < 0 or not _worth_reusing(record.get(reference, 0),
                            record["setupNs"] + record.get("restoreNs", 0) + record.get("cleanupNs", 0)))):
                    record["decision"] = "declined-observed-code-metadata-complete-overhead"
        return True

    def decline(self, key, reason, *, compute_ns=0, setup_ns=0, restore_ns=0):
        self.declined_key = key
        self.last_timing = {"decision": reason, "referencePrefixNs": compute_ns,
            "setupNs": setup_ns, "restoreNs": restore_ns, "extraModelForwards": 0}
        self._timing_entry = None

    def retire(self, *, propagate_stop=False):
        retired = 0
        self.pending = None
        partial, self.partial_features = self.partial_features, None
        if partial is not None:
            try: retired += int(bool(partial.close() if self.closed else partial.retire_capture()))
            except BaseException as error:
                if self.ram_only: _retain_prefix_cleanup(self.brain, partial, error)
                raise
            if not self.closed and (partial.cache is not None or partial.materialized is not None):
                # A current typed trial may already be reading these private
                # rows. Keep final-cleanup custody without retiring live data.
                self.partial_features = partial
        for wave in tuple(self.connected_waves): retired += wave.retire()
        entry, self.entry = self.entry, None
        if entry is not None:
            cleanup_started = _clock_ns()
            try:
                entry.close()
                retired += 1
            except Exception as error:
                # Never reuse a partially retired checkpoint or pretend its
                # pages/quota were released. Only cleanup can read this owner.
                _retain_prefix_cleanup(self.brain, entry, error)
                if propagate_stop and isinstance(error, InterruptedError):
                    raise
            cleanup_ns = _clock_ns() - cleanup_started
            if self.last_timing is not None and self._timing_entry == id(entry):
                self.last_timing["cleanupNs"] = max(0, cleanup_ns)
                if (self.last_timing["decision"] in {"observed-prefix-reuse-win", "observed-feature-prefix-win"} and
                        (cleanup_ns < 0 or not _worth_reusing(entry.compute_ns,
                            entry.setup_ns + self.last_timing["restoreNs"] + cleanup_ns))):
                    restore_ns = self.last_timing["restoreNs"]
                    self.decline(entry.performance_key, "declined-observed-complete-overhead",
                        compute_ns=entry.compute_ns, setup_ns=entry.setup_ns, restore_ns=restore_ns)
                    self.last_timing["cleanupNs"] = max(0, cleanup_ns)
            self._timing_entry = None
        return retired

    def close(self):
        if self.closed: return
        self.closed = True
        self.pending = None
        if self.ram_only:
            # Both independent siblings must settle. A failed local release
            # cannot be treated as a successful measured trial or handed to
            # the parent's input-capable bank. Keep only authentic cleanup
            # holders in Best Work's existing separately retried custody.
            failure = None
            for settle in (self.retire_code_metadata, self.retire):
                try: settle()
                except BaseException as error:
                    if failure is None or (isinstance(error, InterruptedError)
                            and not isinstance(failure, InterruptedError)): failure = error
            if self._trial_retirement.pending:
                from .best_work_cleanup import keep_best_work_retirement
                keep_best_work_retirement(self.brain, self._trial_retirement)
            if failure is None: failure = self._trial_cleanup_error
            if failure is not None:
                try:
                    if self._trial_retirement.pending: failure.best_work_retirement_owner = self._trial_retirement
                except BaseException: pass
                raise failure
            return
        # Metadata is no longer borrowed here. Settle and charge its actual
        # cleanup before the existing final template benefit check.
        started = _clock_ns()
        active = sys.exc_info()[1]
        try:
            try: parked = active is None and _park_policy_code(self)
            except InterruptedError as stop:
                _retire_code_metadata_preserving_stop(self, stop)
                raise
            if parked:
                elapsed = max(0, _clock_ns() - started)
                if self.entry is not None: self.entry.setup_ns += elapsed
                for wave in self.connected_waves:
                    for entry in wave.entries.values(): entry.setup_ns += elapsed
                if self.last_timing is not None:
                    self.last_timing["codeMetadataParkNs"] = elapsed
                    self.last_timing["setupNs"] += elapsed
            elif isinstance(active, InterruptedError): _retire_code_metadata_preserving_stop(self, active)
            else: self.retire_code_metadata()
        finally: self.retire()


class PrefixCodeMetadataOwner:
    """Policy/thread-bound CODE inventory only, never neural authority.

    An original data-only producer can retain this owner across its own
    live steps, activate it while checking canonical code, and close it with
    its existing cleanup. No Brain/request/cursor/input is manufactured.
    """
    def __init__(self, policy):
        self.policy, self.thread = policy, threading.get_ident()
        self.code_metadata, self.closed, self.reclaim_requested = None, False, False
        self.last_query_ns, self.last_cleanup_ns, self.last_cleanup_settled = 0, 0, True
        fields = _owner_dictionary(policy)
        self.usable = fields is not None
        self.retirements = None
        if fields is not None:
            retired = fields.setdefault("_exact_prefix_code_retirements", [])
            if type(retired) is not list or len(retired) > 4:
                self.usable = False
            else:
                self.retirements = retired
                for owner in tuple(retired):
                    if type(owner) is not _PrefixCodeMetadata:
                        self.usable = False; break
                    try: owner.close()
                    except InterruptedError: raise
                    except Exception:
                        self.usable = False; break
                    else: retired.remove(owner)

    @contextmanager
    def activate(self):
        token = _CODE_METADATA_OWNER.set(self)
        try: yield self
        finally: _CODE_METADATA_OWNER.reset(token)

    @optional_prefix_work
    def instrumentation_clear(self, nodes, callers, active_codes):
        if not self.usable or self.closed or self.thread != threading.get_ident(): return False
        started = _clock_ns()
        try: return _metadata_callbacks_clear(self, nodes, callers, active_codes)
        finally: self.last_query_ns = max(0, _clock_ns() - started)

    def retire_code_metadata(self):
        owner, self.code_metadata = self.code_metadata, None
        if owner is None: return False
        _detach_policy_code(self.policy, owner)
        started, self.last_cleanup_settled = _clock_ns(), False
        try:
            owner.close()
            self.last_cleanup_settled = True
        except BaseException as error:
            self.usable = False
            if self.retirements is not None and not any(entry is owner for entry in self.retirements):
                self.retirements.append(owner)
            error.retirement_owner = owner
            raise
        finally: self.last_cleanup_ns += max(0, _clock_ns() - started)
        return True

    def close(self):
        if self.closed: return
        if self.thread != threading.get_ident():
            raise RuntimeError("code metadata cleanup belongs to its original policy thread")
        self.closed = True
        started = _clock_ns()
        active = sys.exc_info()[1]
        try: parked = active is None and _park_policy_code(self)
        except InterruptedError as stop:
            _retire_code_metadata_preserving_stop(self, stop)
            raise
        if parked:
            self.last_cleanup_ns += max(0, _clock_ns() - started)
        elif isinstance(active, InterruptedError): _retire_code_metadata_preserving_stop(self, active)
        else: self.retire_code_metadata()


@contextmanager
def prefix_code_metadata(policy):
    """Convenience lifetime for the same data-only code owner."""
    owner = PrefixCodeMetadataOwner(policy)
    try:
        with owner.activate(): yield owner
    finally: owner.close()


def retire_exact_prefixes(brain, *, persistent=True, forget=False, code_metadata=True):
    """Drop optional checkpoints before genuine pressure/fresh-state work."""
    scope = _REQUEST.get()
    if best_work_prefix_trial_active():
        if scope.brain is not brain or forget:
            raise RuntimeError("an isolated prefix qualification cannot retire another cache or forget data")
        if not scope.closed:
            scope.retire()
            if code_metadata: scope.retire_code_metadata()
        return
    if scope is not None and scope.brain is brain:
        scope.retire()
        if code_metadata: scope.retire_code_metadata()
    policy = getattr(brain, "resource_policy", None)
    if policy is not None and code_metadata: retire_policy_code_metadata(policy)
    module = sys.modules.get(__package__ + ".persistent_prefix_reuse")
    if forget:
        try:
            from .persistent_cache_auth import revoke_persistent_cache
            revoke_persistent_cache(brain)
        finally:
            if module is None:
                from . import persistent_prefix_reuse as module
            module.erase_persistent_prefixes(brain)
    elif persistent and module is not None: module.retire_persistent_prefixes(brain)
    retired = brain.__dict__.get("_exact_prefix_retirements", [])
    for entry in tuple(retired):
        try: entry.close()
        except Exception: continue
        retired.remove(entry)


def request_prefix_reuse(method):
    @wraps(method)
    def wrapped(brain, *args, **kwargs):
        if not callable(getattr(getattr(brain, "resource_policy", None), "reserve_ram", None)):
            return method(brain, *args, **kwargs)
        current = _REQUEST.get()
        if not acceleration_enabled():
            if current is None:
                # Settle any idle leases from earlier enabled turns without
                # reading or erasing their authenticated on-disk records.
                retire_exact_prefixes(brain)
            return method(brain, *args, **kwargs)
        if current is not None and current.brain is brain and not current.closed:
            return method(brain, *args, **kwargs)
        retire_exact_prefixes(brain, persistent=False, code_metadata=False)
        scope = ExactPrefixRequest(brain)
        token = _REQUEST.set(scope)
        try: return method(brain, *args, **kwargs)
        finally:
            _REQUEST.reset(token)
            scope.close()
    return wrapped


def best_work_prefix_scope_available(brain):
    """Read-only gate: a real live request and its existing RAM-only policy."""
    if not acceleration_enabled():
        return False
    parent = _REQUEST.get()
    if (type(parent) is not ExactPrefixRequest or parent.closed or parent.brain is not brain
            or parent.thread != threading.get_ident() or parent.policy is not brain.resource_policy
            or threading.current_thread is not _THREAD_CURRENT or threading.get_ident is not _THREAD_IDENT
            or _THREAD_CURRENT.__code__ is not _THREAD_CURRENT_CODE or parent._thread_owner() is not _THREAD_CURRENT()
            or _ORDINARY.get() is not None or _OPTIONAL_WORK.get() or _RECLAIMING.get()
            or _CODE_METADATA_OWNER.get() is not None or brain.__dict__.get("unlearningSourceFence") is not None
            or str(getattr(brain, "device", "")) != "cpu"):
        return False
    from .device_resources import DeviceResourceManager
    from .working_attention_paging import WorkingAttentionPager
    policy = parent.policy
    fields = _policy_code_fields(policy)
    if fields is None or fields.get("execution_device") != "cpu": return False
    manager, pager = fields.get("device_resources"), getattr(brain, "working_attention_pager", None)
    if (type(manager) is not DeviceResourceManager or manager.policy is not policy
            or type(pager) is not WorkingAttentionPager or pager.resource_policy is not policy
            or pager.compute_device.type != "cpu" or getattr(pager, "reclaim_packed", None) is not None):
        return False
    settings = manager.settings
    allocations = settings.get("allocations") if type(settings) is dict else None
    # A trial does not propose a change to even an opted-in live RAM budget.
    return (type(allocations) is list and settings.get("allowStorageSpill") is False
        and all(type(row) is dict and (row.get("deviceId") != "ram:system"
            or row.get("enabled") is False or row.get("autoIncrease") is False) for row in allocations))


@contextmanager
def isolated_best_work_prefix_scope(brain):
    """No live entries, durable data, or borrowed catalog; no trial issued here."""
    if not best_work_prefix_scope_available(brain):
        yield None
        return
    scope = ExactPrefixRequest(brain, ram_only=True)
    request = _REQUEST.set(scope)
    try:
        wave = _WAVE.set(None)
        operation = None
        try: yield scope
        except BaseException as error:
            operation = error
            raise
        finally:
            try:
                scope.close()
            except BaseException as cleanup:
                if operation is None: raise
                _preserve_trial_cleanup(operation, cleanup)
            finally: _WAVE.reset(wave)
    finally: _REQUEST.reset(request)


@contextmanager
def native_prefix_wave(brain, requests):
    """Only real owner-serialized work, never copied calibration/trial frames."""
    scope = _REQUEST.get()
    if not acceleration_enabled() or scope is None or scope.closed or scope.brain is not brain:
        yield
        return
    fresh = tuple(request for request in requests if request.use_cache and request.cache is None)
    config = getattr(brain, "config", None)
    settings = getattr(config, "device_resource_settings", None)
    persistent = (getattr(config, "disk_state_offload", False) is True
        and (settings is None or settings.get("allowStorageSpill") is True))
    enabled = (scope is not None and not scope.closed and scope.brain is brain
        and scope.policy is brain.resource_policy and (len(fresh) > 1 or len(fresh) == 1 and persistent)
        and scope.thread == threading.get_ident())
    token = _WAVE.set((brain, fresh) if enabled else None)
    try: yield
    finally: _WAVE.reset(token)


basic_prefix_wave = native_prefix_wave


class _OrdinaryPrefixInvocation:
    """Live generator-owned authority, not a serialized/private wave request."""
    def __init__(self, scope, decoder, window, cue, loop, caller, invocation, signature):
        self.scope, self.brain, self.policy = scope, scope.brain, scope.policy
        self.decoder, self.window, self.cue = decoder, window, cue
        self.loop, self.caller, self.invocation, self.signature = loop, caller, invocation, signature
        self.thread, self.closed, self.overhead_ns = threading.get_ident(), False, 0
        self.cache, self.use_cache, self.prefix_coordinates = None, True, (0, 0, None)
    @property
    def running(self): return self.current()
    @property
    def done(self): return self.closed
    def current(self):
        if (self.closed or self not in _ORDINARY_ISSUED or _ORDINARY.get() is not self
                or _REQUEST.get() is not self.scope or self.scope.closed
                or self.scope.policy is not self.policy or self.brain.resource_policy is not self.policy
                or self.brain.decoder is not self.decoder or self.thread != threading.get_ident()):
            return False
        from .generation_invocation import current_generation_invocation
        if current_generation_invocation() is not self.invocation: return False
        return _ordinary_source(self.decoder, self.window, self.cue, self.loop, self.caller)
    def close(self):
        self.closed = True
        _ORDINARY_ISSUED.discard(self)
        # The live loop already owns these inputs. Do not retain its frames
        # or their text/callback locals after this one original forward.
        self.loop = self.caller = None
        self.window = self.cue = self.decoder = self.signature = self.invocation = None
        self.scope = self.brain = self.policy = None


def _ordinary_source(decoder, window, cue, loop, caller):
    if (loop is None or caller is None or not canonical_pure_method(decoder, "_generate_scoped_iter_impl")
            or not canonical_pure_method(decoder, "_generate_scoped_iter")):
        return False
    function = _instance_method(type(decoder), "_generate_scoped_iter_impl")
    while getattr(function, "__wrapped__", None) is not None: function = function.__wrapped__
    code = getattr(function, "__code__", None)
    if (loop.f_code is not code or caller.f_code.co_name != "ordinary_cached"
            or not any(value is caller.f_code for value in code.co_consts)
            or caller.f_locals.get("serve_boundary") is not True):
        return False
    values = loop.f_locals
    ordinary = values.get("ordinary_cached")
    if (getattr(ordinary, "__code__", None) is not caller.f_code
            or values.get("self") is not decoder or values.get("window") is not window
            or values.get("memory_bias") is not cue or values.get("original_cache") is not None
            or values.get("inference_cache") is not None or values.get("generated") is not values.get("input_ids")
            or values.get("use_cache") is not True or values.get("_defer_forward") is not False
            or values.get("resume_cursor") is not None or values.get("layer_loop") is not None
            or values.get("exact_context_tokens") is not None or values.get("exact_context_proof") is not None
            or values.get("pending_activity") is not None or values.get("pending_observation_bindings")
            or any(type(values.get(field)) is not int or values[field] != 0 for field in ("step", "window_start", "exact_count"))
            or not _ordinary_controls_read_only(decoder, code, values.get("cancelled"))):
        return False
    current = sys._getframe(1)
    wrapper = _instance_method(type(decoder), "_generate_scoped_iter")
    while getattr(wrapper, "__wrapped__", None) is not None: wrapper = wrapper.__wrapped__
    wrapper_code, seen_loop = getattr(wrapper, "__code__", None), False
    for _ in range(48):
        if current is loop: seen_loop = True
        if (seen_loop and current.f_code is wrapper_code and current.f_locals.get("self") is decoder):
            return True
        current = current.f_back
        if current is None: break
    return False


def _ordinary_controls_read_only(decoder, loop_code, cancelled):
    """Never omit opaque control/tool/pressure callbacks with cached math."""
    from .reply_execution_planner import _WorldCallback
    from .working_attention_paging import WorkingAttentionPager, _ACTIVE_CANCELLATION
    if (not canonical_pure_type(_WorldCallback, "__call__") or "callback" in vars(_WorldCallback)
            or _WorldCallback.__getattribute__ is not object.__getattribute__): return False
    generate = _instance_method(type(decoder), "generate")
    if not canonical_pure_method(decoder, "generate"): return False
    while getattr(generate, "__wrapped__", None) is not None: generate = generate.__wrapped__
    generate_code = getattr(generate, "__code__", None)
    def pure(callback, depth=0):
        if callback is None: return True
        if depth > 4: return False
        if type(callback) is _WorldCallback:
            return pure(vars(callback).get("callback"), depth + 1)
        if isinstance(callback, types.MethodType):
            event = callback.__self__
            return (type(event) is _EVENT_TYPE and callback.__func__ is _EVENT_IS_SET
                and _EVENT_IS_SET.__code__ is _EVENT_IS_SET_CODE and type(vars(event).get("_flag")) is bool
                and _EVENT_TYPE.__getattribute__ is _EVENT_GETATTRIBUTE and "_flag" not in vars(_EVENT_TYPE))
        if type(callback) is not types.FunctionType: return False
        code, cells = callback.__code__, callback.__closure__
        if (any(code is item for item in loop_code.co_consts) and code.co_name == "<lambda>"
                and code.co_consts == (None, False) and not cells and not code.co_argcount): return True
        if (generate_code is not None and any(code is item for item in generate_code.co_consts)
                and code.co_name == "<lambda>" and code.co_freevars == ("cancelled",)
                and cells is not None and len(cells) == 1):
            return pure(cells[0].cell_contents, depth + 1)
        return False
    pager = decoder._working_pager()
    if (type(pager) is not WorkingAttentionPager or "check_cancelled" in vars(pager)
            or not canonical_pure_type(WorkingAttentionPager, "check_cancelled")):
        return False
    active = _ACTIVE_CANCELLATION.get()
    if active is not None and (type(active) is not tuple or len(active) != 2 or active[0] is not pager): return False
    callback = pager._cancelled if active is None else active[1]
    return pure(cancelled) and pure(callback)


@contextmanager
def _activate_ordinary_prefix(scope, decoder, window, cue, loop, caller, started):
    from .generation_invocation import GenerationInvocation, current_generation_invocation
    from .offload import NeuralStateResourcePause
    invocation = current_generation_invocation()
    if invocation is not None:
        if type(invocation) is not GenerationInvocation:
            yield; return
        try: invocation.state_for(decoder)
        except RuntimeError:
            yield; return
    try: signature = decoder._generation_signature(cue)
    except InterruptedError: raise
    except (ValueError, NeuralStateResourcePause):
        yield; return
    if signature is None:
        yield; return
    value = _OrdinaryPrefixInvocation(scope, decoder, window, cue, loop, caller,
        invocation, signature)
    _ORDINARY_ISSUED.add(value)
    token = _ORDINARY.set(value)
    try:
        from .connected_prefix_bank import connected_prefix_wave
        with connected_prefix_wave(scope.brain, (value,)):
            value.overhead_ns = max(0, _clock_ns() - started)
            yield
    finally:
        _ORDINARY.reset(token)
        value.close()


def ordinary_prefix_forward(decoder, window, cue, cache):
    """Enter only from the real loop's own fresh ordinary-forward closure.

    No kwarg, copied request, imported context manager or resumed cursor can
    issue this authority. It is inactive during Auto trials, samples, world
    callbacks and generator yields. Unsupported calls keep original math.
    """
    scope = _REQUEST.get()
    if (not acceleration_enabled() or scope is None or scope.closed or scope.brain.decoder is not decoder or scope.policy is not scope.brain.resource_policy
            or scope.thread != threading.get_ident() or cache is not None or _WAVE.get() is not None
            or _ORDINARY.get() is not None or scope.brain.__dict__.get("unlearningSourceFence") is not None):
        return nullcontext()
    from .operation_auto_registry import PRIVATE_OPERATION
    if PRIVATE_OPERATION.get(): return nullcontext()
    config = getattr(scope.brain, "config", None)
    settings = getattr(config, "device_resource_settings", None)
    manager = getattr(scope.policy, "device_resources", None)
    if (getattr(config, "disk_state_offload", False) is not True
            or settings is not None and (type(settings) is not dict or settings.get("allowStorageSpill") is not True)
            or manager is not None and manager.settings.get("allowStorageSpill") is not True
            or not callable(getattr(scope.policy, "reserve_spill", None))):
        return nullcontext()
    import torch
    if (type(window) is not torch.Tensor or window.device.type != "cpu" or window.dtype != torch.long
            or window.ndim != 2 or window.shape[1] < 1):
        return nullcontext()
    if window.shape[1] < 32:
        from .connected_regions import ConnectedOmniDecoder
        if type(decoder) is not ConnectedOmniDecoder: return nullcontext()
    started, caller, loop = _clock_ns(), sys._getframe(1), None
    current = caller.f_back
    for _ in range(32):
        if current is None: break
        if current.f_locals.get("self") is decoder and current.f_locals.get("window") is window:
            if _ordinary_source(decoder, window, cue, current, caller):
                loop = current; break
        current = current.f_back
    if loop is None: return nullcontext()
    return _activate_ordinary_prefix(scope, decoder, window, cue, loop, caller, started)


def current_prefix_invocation(decoder, window, cue, *, actual=None):
    """Resolve either kind of original live forward; never synthesize one."""
    scope = _REQUEST.get()
    if not acceleration_enabled() or scope is None or scope.closed or scope.brain.decoder is not decoder: return None
    direct = _ORDINARY.get()
    if (type(direct) is _OrdinaryPrefixInvocation and (actual is None or actual is direct)
            and direct.decoder is decoder and direct.window is window and direct.cue is cue and direct.current()):
        return direct
    wave = _WAVE.get()
    if wave is None or wave[0] is not scope.brain: return None
    from .generation_invocation import current_generation_invocation
    frame = current_generation_invocation()
    return next((request for request in wave[1] if (actual is None or request is actual)
        and request.decoder is decoder and request.window is window and request.cue is cue
        and request.running and not request.done and request.invocation is frame), None)


def _ops(decoder, window, cue, signature):
    scope = _REQUEST.get()
    request = current_prefix_invocation(decoder, window, cue)
    if scope is None or request is None or getattr(request, "signature", None) != signature: return None
    if (scope.policy is not scope.brain.resource_policy
            or scope.brain.__dict__.get("unlearningSourceFence") is not None):
        scope.retire()
        return None
    if (scope.thread != threading.get_ident() or scope.policy is not scope.brain.resource_policy
            or decoder is not scope.brain.decoder):
        return None
    import torch
    from .model import OmniDecoder
    from .basic_generation import basic_generation_domain
    from .basic_native_factory import basic_brain_binding
    from .residual_loop import current_layer_loop_policy
    from .expert_activation import _ADDITIONAL_EXPERT_SAMPLING
    if (type(decoder) is not OmniDecoder or signature is None or torch.is_grad_enabled()
            or decoder.training or type(window) is not torch.Tensor or window.device.type != "cpu"
            or window.dtype != torch.long or window.ndim != 2 or window.shape[1] < 32
            or "standard_regional" in decoder._modules or hasattr(decoder, "_ultra_native_cortical_registry")
            or current_layer_loop_policy() is not None or _ADDITIONAL_EXPERT_SAMPLING.get() is not None):
        return None
    domain = basic_generation_domain(decoder)
    if (domain is None or getattr(domain, "_learning_step", None) is not None
            or domain.policy is not scope.policy or basic_brain_binding(domain)[0] is not scope.brain):
        return None
    pager = decoder._working_pager()
    if pager is None or pager.resource_policy is not scope.policy: return None
    # Extension hooks/overrides may add effects beyond the closed pure prefix.
    # Retain ordinary execution instead of treating them as immutable kernels.
    code = _code(decoder)
    if code is None: return None
    source = (signature, decoder._prefill_block_tokens(window.shape[0]), code, _execution(),
        id(pager), id(scope.policy), tuple(window.shape), str(window.dtype), str(window.device),
        id(scope.brain.__dict__.get("fresh_attention_boundary")))
    try:
        if _size(source) > _METADATA_LIMIT: return None
        ops = NativePrefixOps(decoder, window, cue, source, pager, scope.policy, brain=scope.brain)
        ops.request, ops.entry_overhead_ns = request, getattr(request, "overhead_ns", 0)
        return scope, ops
    except (ValueError, RuntimeError):
        return None  # Unknown/inference-mode input versions retain ordinary work.


def _code(decoder, *, device_modes=None):
    methods = _PURE_METHODS
    if not _callbacks_clear((_code.__code__,)): return None
    modes_clear = _modes_clear() if device_modes is None else device_modes()
    if not _global_hooks_clear() or _autocast_active() or not modes_clear or not _observers_clear(decoder): return None
    backend = sys.modules.get(__package__ + ".trusted_backend_extensions")
    if backend is not None:
        if type(backend) is not types.ModuleType: return None
        namespace = vars(backend)
        fingerprint = namespace.get("current_backend_fingerprint")
        if (canonical_pure_global(namespace, "current_backend_fingerprint", fingerprint) is not True
                or not canonical_pure_function(fingerprint)
                or not _callbacks_clear((fingerprint.__code__,))
                or fingerprint() is not None): return None
    result = []
    nodes = _prefix_nodes(decoder)
    for name, module in nodes:
        if (module is None or getattr(module, "training", None) is not False or any(getattr(module, field, {}) for field in
                ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks"))
                or any(field in module.__dict__ for field in methods)
                or getattr(module, "_compiled_call_impl", None) is not None
                or any(not canonical_pure_method(module, field) for field in methods)):
            return None
        result.append((name, id(type(module)), tuple((field, id(_instance_method(type(module), field)),
            id(getattr(_instance_method(type(module), field), "__code__", None))) for field in methods)))
    return tuple(result) if _instrumentation_clear(decoder, nodes=nodes) else None


def _owner_dictionary(owner):
    for cls in type(owner).__mro__:
        descriptor = vars(cls).get("__dict__")
        if descriptor is None: continue
        if type(descriptor) not in (types.GetSetDescriptorType, types.MemberDescriptorType): return None
        try: namespace = descriptor.__get__(owner, type(owner))
        except (AttributeError, TypeError): return None
        return namespace if type(namespace) is dict else None
    return {}  # A closed slots-only owner has no callable instance overrides.


def _owner_callback_codes(owners):
    """Actual admission/observer helper code, without calling owner getters."""
    functions, codes, seen = [], {}, set()
    for owner in owners:
        if owner is None: continue
        owner_type = type(owner)
        for cls in type.__dict__["__mro__"].__get__(owner_type, type(owner_type)):
            functions.extend(type.__dict__["__dict__"].__get__(cls, type(cls)).values())
        namespace = _owner_dictionary(owner)
        if namespace is None: return None
        functions.extend(value for value in namespace.values()
            if type(value) is types.FunctionType or type(value) is types.MethodType)
    while functions:
        value = functions.pop()
        if type(value) is staticmethod or type(value) is classmethod: value = value.__func__
        if type(value) is types.MethodType: value = value.__func__
        if type(value) is property:
            functions.extend((value.fget, value.fset, value.fdel)); continue
        if type(value) is not types.FunctionType or id(value) in seen: continue
        if len(seen) >= 2048: return None
        seen.add(id(value)); pending = [value.__code__]
        wrapped = vars(value).get("__wrapped__")
        if wrapped is not None: functions.append(wrapped)
        try: cells = tuple(cell.cell_contents for cell in value.__closure__ or ())
        except ValueError: return None  # Retired/opaque helper closure keeps original work.
        functions.extend(cell for cell in cells if type(cell) is types.FunctionType)
        # Follow directly referenced helper functions, not arbitrary object
        # attributes or module __getattr__ hooks. Runtime class helpers are
        # already inventoried from the actual policy/pager/manager above.
        functions.extend(value.__globals__.get(name) for name in value.__code__.co_names
            if type(value.__globals__.get(name)) is types.FunctionType)
        while pending:
            code = pending.pop()
            if id(code) in codes: continue
            if len(codes) >= 2048: return None
            codes[id(code)] = code
            pending.extend(item for item in code.co_consts if type(item) is types.CodeType)
    return tuple(codes.values())


def _instrumentation_clear(decoder, *, nodes=None):
    # Reject unknown global callbacks before inspecting any custom owner.
    if not _callbacks_clear((_instrumentation_clear.__code__,)): return False
    active, pending, frame = {}, [], sys._getframe()
    for _ in range(96):
        if frame is None: break
        pending.append(frame.f_code)
        frame = frame.f_back
    if frame is not None: return False
    while pending:
        code = pending.pop()
        if id(code) in active: continue
        if len(active) >= 2048: return False
        active[id(code)] = code
        # Joined workspace/block bodies are actual skipped nested closures,
        # not leaf class methods or running frames before a cache lookup.
        pending.extend(item for item in code.co_consts if type(item) is types.CodeType)
    active = tuple(active.values())
    if not _callbacks_clear(active): return False
    nodes = _prefix_nodes(decoder) if nodes is None else nodes
    callers = [_instance_method(type(decoder), "_generation_step_bounded")]
    standard = sys.modules.get(__package__ + ".standard_regional_generation")
    if standard is not None: callers.append(vars(standard).get("generation_step"))
    scope = _REQUEST.get()
    pager = decoder._working_pager()
    pager_fields = {} if pager is None else _owner_dictionary(pager)
    if pager_fields is None: return False
    policy = pager_fields.get("resource_policy")
    if scope is not None and scope.policy is not policy: return False
    policy_fields = {} if policy is None else _owner_dictionary(policy)
    if policy_fields is None: return False
    manager = policy_fields.get("device_resources")
    resources = _owner_callback_codes((pager, policy, manager))
    if resources is None or not _callbacks_clear(resources + active): return False
    active += resources
    if scope is not None and not scope.closed:
        return scope.instrumentation_clear(nodes, tuple(callers), active)
    metadata = _CODE_METADATA_OWNER.get()
    if metadata is not None:
        if (type(metadata) is not PrefixCodeMetadataOwner or metadata.closed or not metadata.usable
                or metadata.policy is not policy or metadata.thread != threading.get_ident()): return False
        return metadata.instrumentation_clear(nodes, tuple(callers), active)
    from .prefix_code_closure import prefix_code_closure
    codes = prefix_code_closure(nodes, callers=tuple(callers))
    return codes is not None and _callbacks_clear(codes + active)


def _callbacks_clear(codes, *, include_future_threads=False):
    if (_INSTRUMENTATION.python_callbacks_clear is not _PYTHON_CALLBACKS_CLEAR
            or _PYTHON_CALLBACKS_CLEAR.__code__ is not _PYTHON_CALLBACKS_CLEAR_CODE): return False
    return _PYTHON_CALLBACKS_CLEAR(codes, include_future_threads=include_future_threads)


def _execution():
    import torch
    return (torch.get_num_threads(), torch.get_num_interop_threads(), str(torch.get_default_dtype()),
        torch.get_float32_matmul_precision(), bool(torch.backends.mkldnn.enabled),
        bool(torch.are_deterministic_algorithms_enabled()), bool(torch.is_deterministic_algorithms_warn_only_enabled()))


class NativePrefixOps:
    def __init__(self, decoder, window, cue, source, pager, policy, *, brain):
        from .standard_regional_tensor_read import _binding
        self.decoder, self.window, self.cue, self.source = decoder, window, cue, source
        self.pager, self.policy = pager, policy
        self.brain = brain
        self.input_guards = (_binding(window), None if cue is None else _binding(cue))
        from .persistent_prefix_reuse import live_pure_controls
        self.controls = live_pure_controls(decoder)

    def code(self): return _code(self.decoder)

    @staticmethod
    def equal_tokens(left, right):
        import torch
        return torch.equal(left, right)

    def unchanged(self):
        from .standard_regional_tensor_read import _binding
        from .persistent_prefix_reuse import live_pure_controls
        request = getattr(self, "request", None)
        return ((request is None or current_prefix_invocation(self.decoder, self.window, self.cue, actual=request) is request)
            and self.decoder._generation_signature(self.cue) == self.source[0]
            and self.decoder._prefill_block_tokens(self.window.shape[0]) == self.source[1]
            and self.decoder._working_pager() is self.pager and self.pager.resource_policy is self.policy
            and self.input_guards == (_binding(self.window), None if self.cue is None else _binding(self.cue))
            and self.brain.resource_policy is self.policy and self.code() == self.source[2]
            and _execution() == self.source[3]
            and self.controls == live_pure_controls(self.decoder)
            and self.brain.__dict__.get("unlearningSourceFence") is None
            and id(self.brain.__dict__.get("fresh_attention_boundary")) == self.source[-1])

    @optional_prefix_work
    def copy_tensor(self, value):
        import torch
        if type(value) is not torch.Tensor or value.device.type != "cpu" or not value.is_contiguous():
            raise ValueError("exact Basic prefix copies require original CPU tensors")
        size = value.numel() * value.element_size()
        owner = _StorageLease(None)
        lease = self.policy.reserve_ram(size, "exact prefix owned small tensor")
        owner.promise.lease = lease
        try:
            copied = value.detach().clone()
            owner.promise.bind(copied)
            lease.mark_allocated(size)
            return copied, owner
        except BaseException as error:
            owner.retire_after_failure(error)
            raise

    @optional_prefix_work
    def equal_values(self, left, right):
        """Exact CPU value proof, including signed zero and NaN payload bits."""
        import torch
        if left.shape != right.shape or left.dtype != right.dtype or left.device != right.device:
            return False
        size = left.numel() * left.element_size()
        if size * 2 > _METADATA_LIMIT:
            raise ValueError("optional prefix value comparison exceeds its bounded scratch")
        with self.policy.reserve_ram(size * 2 + 1024, "exact prefix byte-value proof"):
            return torch.equal(left.detach().contiguous().view(torch.uint8), right.detach().contiguous().view(torch.uint8))

    @optional_prefix_work
    def fork(self, cache, *, restore=False):
        from .model import _DecoderInferenceCache, _WorkspaceInferenceChunk, _AttentionInferenceCache
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
        from .cached_activity_snapshot import fork_decoder_cache
        if (type(cache) is not _DecoderInferenceCache
                or any(type(chunk) is not _WorkspaceInferenceChunk for chunk in cache.workspace)
                or any(type(layer) is not _AttentionInferenceCache for layer in cache.attention)):
            raise ValueError("exact prefix has an unknown cache structure")
        return fork_decoder_cache(cache,
            activity=lambda value: value.fork() if type(value) in (PagedTensorSequence, SavedActivityTensor) else None,
            tensor=self.copy_tensor, workspace=_WorkspaceInferenceChunk, attention=_AttentionInferenceCache,
            decoder=_DecoderInferenceCache,
            reserve_metadata=lambda size: self.policy.reserve_ram(size, "exact prefix COW cache containers"))

    def pages(self, cache):
        from .working_attention_paging import PagedTensorSequence, SavedActivityTensor
        identifiers = []
        for chunk in cache.workspace:
            for value in (chunk.queries, chunk.mass, chunk.weighted_values):
                if type(value) in (PagedTensorSequence, SavedActivityTensor):
                    if value.pager is not self.pager or value._closed: raise ValueError("prefix has foreign/closed workspace pages")
                    identifiers.extend(value.pages)
        for layer in cache.attention:
            for value in (layer.key, layer.value):
                if type(value) in (PagedTensorSequence, SavedActivityTensor):
                    if value.pager is not self.pager or value._closed: raise ValueError("prefix has foreign/closed KV pages")
                    identifiers.extend(value.pages)
        return tuple(dict.fromkeys(identifiers))

    @optional_prefix_work
    def proof(self, cache):
        identifiers = self.pages(cache)
        amount = 32768 + len(identifiers) * 512
        if amount > _METADATA_LIMIT: raise ValueError("prefix proof exceeds its optional metadata envelope")
        with self.policy.reserve_ram(amount, "exact prefix immutable page proof"):
            return self.pager.content_signatures(identifiers, chunk_bytes=8192)

    @staticmethod
    def raw_guards(cache, tokens, cue_copy=None):
        from .standard_regional_tensor_read import _binding
        return tuple(_binding(value) for value in (tokens, cue_copy, cache.hidden_sum, cache.memory_hidden, cache.neural_state) if value is not None)


@optional_prefix_work
def restore_exact_prefill(decoder, window, cue, signature):
    scope = _REQUEST.get()
    # A cheap, bounded refusal hint does not retain inputs or authorize reuse.
    # Code/owner/state validation below remains mandatory for every real hit.
    if scope is not None and scope.declined_key is not None:
        key = _performance_key(decoder, window, signature, scope.policy)
        if key == scope.declined_key:
            scope.pending = None
            return None
    started_ns = _clock_ns() if scope is not None else 0
    resolved = _ops(decoder, window, cue, signature)
    if resolved is None: return None
    scope, ops = resolved
    started_ns -= getattr(ops, "entry_overhead_ns", 0)
    key = _performance_key(decoder, window, signature, scope.policy)
    ops.performance_key = key
    scope.pending = ops
    entry = scope.entry
    def durable_miss():
        from .persistent_prefix_reuse import restore_persistent_prefix
        restored = restore_persistent_prefix(ops)
        if restored is None: return None
        value, reference_ns = restored
        if not _allow_durable_prefix_delivery(scope, ops, (value,)):
            return None
        scope.hits += 1
        if value.length == window.shape[1]: scope.pending = None
        else:
            ops.prior_compute_ns = reference_ns
            ops.lookup_ns = _clock_ns() - started_ns
            ops.compute_started_ns = _clock_ns()
            scope.pending = ops
        return value
    if entry is None:
        durable = durable_miss()
        if durable is not None: return durable
        scope.misses += 1
        ops.lookup_ns = _clock_ns() - started_ns
        if ops.lookup_ns < 0:
            scope.pending = None
            scope.decline(key, "declined-invalid-prefix-timing")
            return None
        ops.compute_started_ns = _clock_ns()
        return None
    import torch
    from .offload import NeuralStateResourcePause
    try:
        if (entry.source != ops.source or not torch.equal(entry.tokens, window)
                or entry.controls != ops.controls
                or (cue is None) != (entry.cue_copy is None)
                or cue is not None and not ops.equal_values(entry.cue_copy, cue)
                or entry.raw_guards != ops.raw_guards(entry.fork.cache, entry.tokens, entry.cue_copy)
                or entry.proof != ops.proof(entry.fork.cache) or not ops.unchanged()):
            scope.retire(propagate_stop=True)
            ops.pager.check_cancelled()
            scope.pending = ops
            durable = durable_miss()
            if durable is not None: return durable
            scope.misses += 1
            ops.lookup_ns = _clock_ns() - started_ns
            if ops.lookup_ns < 0:
                scope.pending = None
                scope.decline(key, "declined-invalid-prefix-timing")
                return None
            ops.compute_started_ns = _clock_ns()
            return None
        fork = ops.fork(entry.fork.cache)
        operation_error = None
        try:
            if not ops.unchanged():
                scope.retire(propagate_stop=True)
                return None
            _settle_prefix_delivery(scope, fork)
            ops.pager.check_cancelled()
            if not ops.unchanged():
                scope.retire(propagate_stop=True)
                ops.pager.check_cancelled()
                return None
            restore_ns = _clock_ns() - started_ns
            if restore_ns < 0 or not _worth_reusing(entry.compute_ns, entry.setup_ns + restore_ns):
                scope.decline(key, "declined-observed-restore-overhead", compute_ns=entry.compute_ns,
                    setup_ns=entry.setup_ns, restore_ns=restore_ns)
                scope.retire(propagate_stop=True)
                ops.pager.check_cancelled()
                if not ops.unchanged():
                    return None
            else:
                scope.last_timing = {"decision": "observed-prefix-reuse-win", "referencePrefixNs": entry.compute_ns,
                    "setupNs": entry.setup_ns, "restoreNs": restore_ns, "extraModelForwards": 0}
                scope._timing_entry = id(entry)
            if not _allow_live_prefix_delivery(scope, ops, key, entry, restore_ns):
                return None
            result, fork.cache = fork.cache, None
            fork.closed = True
            scope.pending = None
            scope.hits += 1
            return result
        except BaseException as error:
            operation_error = error
            raise
        finally:
            if fork.cache is not None:
                _close_undelivered_prefix(scope.brain, (fork,), operation_error)
    except InterruptedError: raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
        scope.retire(propagate_stop=True)
        ops.pager.check_cancelled()
        return None


@optional_prefix_work
def remember_exact_prefill(decoder, window, cue, signature, workspace, attention, hidden_sum, memory_hidden, hidden, *, _cut=None):
    scope = _REQUEST.get()
    if scope is None or scope.pending is None: return
    completed_ns = _clock_ns()
    resolved = _ops(decoder, window, cue, signature)
    if resolved is None: return
    scope, ops = resolved
    pending, scope.pending = scope.pending, None
    if (pending is None or pending.decoder is not decoder or pending.window is not window or pending.cue is not cue
            or pending.source != ops.source or not pending.unchanged()):
        return
    compute_ns = (completed_ns - pending.compute_started_ns - getattr(pending, "intermediate_ns", 0)
        + getattr(pending, "prior_compute_ns", 0))
    if compute_ns <= 0:
        scope.decline(pending.performance_key, "declined-invalid-prefix-timing")
        return
    from .offload import NeuralStateResourcePause
    from .model import _DecoderInferenceCache
    fork, owners = None, []
    try:
        scope.retire()
        metadata = ops.policy.reserve_ram(_size(ops.source) + 8192, "exact prefix source identity metadata")
        owners.append(metadata)
        cut = int(window.shape[1]) if _cut is None else int(_cut)
        tokens, owner = ops.copy_tensor(window[:, :cut])
        owners.append(owner)
        cue_copy = None
        if cue is not None:
            cue_copy, owner = ops.copy_tensor(cue)
            owners.append(owner)
        private = _DecoderInferenceCache(cut, signature, workspace, attention, hidden_sum, memory_hidden, hidden[:, -1:])
        fork = ops.fork(private)
        proof = ops.proof(fork.cache)
        guards = ops.raw_guards(fork.cache, tokens, cue_copy)
        if not ops.unchanged(): return
        scope.entry = _PrefixEntry(ops.source, tokens, fork, proof, guards, owners, cue=cue, cue_copy=cue_copy,
            compute_ns=compute_ns, performance_key=pending.performance_key, controls=ops.controls)
        fork, owners = None, []
        capture_ns = _clock_ns() - completed_ns
        setup_ns = pending.lookup_ns + getattr(pending, "intermediate_ns", 0) + capture_ns
        scope.entry.setup_ns = setup_ns
        if capture_ns < 0 or not _worth_reusing(compute_ns, setup_ns):
            if _cut is None:
                scope.decline(pending.performance_key, "declined-observed-snapshot-overhead",
                    compute_ns=compute_ns, setup_ns=setup_ns)
            else: pending.stop_intermediate = True
            scope._timing_entry = id(scope.entry)
            scope.retire()
        elif scope.entry is not None:
            from .persistent_prefix_reuse import remember_persistent_prefix
            remember_persistent_prefix(ops, scope.entry)
    except InterruptedError: raise
    except (MemoryError, NeuralStateResourcePause, ValueError, OSError):
        pass  # Optional retention cannot block the original completed prefix.
    finally:
        if fork is not None or owners:
            _retire_holder(scope.brain, fork, owners)


def remember_intermediate_prefill(decoder, window, cue, signature, workspace, attention, hidden_sum, memory_hidden, hidden, cut):
    """Logarithmic checkpoint ladder at already executed complete chunks."""
    scope = _REQUEST.get()
    pending = None if scope is None else scope.pending
    if (pending is None or getattr(pending, "stop_intermediate", False) or window.shape[0] != 1
            or cut < 32 or cut >= window.shape[1] or cut % pending.source[1]): return
    chunks = cut // pending.source[1]
    if chunks & (chunks - 1): return
    started = _clock_ns()
    try:
        remember_exact_prefill(decoder, window, cue, signature, workspace, attention,
            hidden_sum, memory_hidden, hidden, _cut=cut)
    finally:
        elapsed = _clock_ns() - started
        if elapsed < 0: pending.stop_intermediate = True
        pending.intermediate_ns = getattr(pending, "intermediate_ns", 0) + max(0, elapsed)
        scope.pending = pending


# Helpers are witnessed once, before any plugin or input-dependent lookup.
_NATIVE_PATH_LAYOUTS = _helper_native_path_layouts()
register_native_pure_helpers(globals())
_NATIVE_HELPER_API_FUNCTIONS, _NATIVE_HELPER_API_CODES = _build_native_helper_api_codes()
