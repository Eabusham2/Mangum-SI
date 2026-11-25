"""Existing-MSS lifetime for Basic's explicitly limited MATRIX COMPONENT.

These helpers do not create a second store, a brain.json/root-CAS receipt or
whole-brain adoption authority. Only this helper's verified actual MSS path
can issue its fresh deferred component restore. Saved JSON is DATA, never a
live domain, private generator, source scope or readiness capability.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys
import threading
import weakref

import torch

from .basic_native_factory import (BasicMatrixDeclaration, BasicNativeDomain, COVERAGE,
    _RESTORE_KEY, _declarations, require_basic_domain, require_basic_component, _COMPONENT_ORIGINS, CONVOLUTION_COVERAGE)
from .basic_packed_owner import BasicOwnerCleanupPending, BasicSourceIntegrityError, _Fence, _safe_bytes, _tensor_binding
from .basic_ternary_layout import BasicOwnerLayout
from .bounded_tensor_io import BoundedTensorFile, TRANSFER_BYTES
from .offload import DurableReplayBuffer, MutableStateStore
from .native_core_paging import NativeCorePager
from .persistence import read_json


_KEY = object()
_ISSUED, _CUSTODY = weakref.WeakSet(), set()
_GUARD_KEY = object()
_GUARDS, _GUARD_CUSTODY = weakref.WeakSet(), set()
_CORE = "component."
_RNG = "basic.private_rng_cpu"


def _identity(value):
    return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns


class _RestoreSources:
    """Genuine recovered role hashes pinned BEFORE first domain admission."""
    def __init__(self, key, store, generation, record, pager, directory):
        if key is not _GUARD_KEY: raise TypeError("Basic restore source has no caller-issued authority")
        self.store, self.policy, self.pager, self.source_id = store, store.policy, pager, record["sourceId"]
        self.record, self.record_json = record, json.dumps(record, sort_keys=True, separators=(",", ":"))
        self.domain, self.thread, self.handles, self.buffer, self.closed = None, threading.get_ident(), [], None, False
        _GUARDS.add(self); _GUARD_CUSTODY.add(self)
        try:
            for role, name in (("core", "core.safetensors"), ("plasticity", "plasticity.safetensors")):
                expected = generation["roles"][role]
                path = Path(directory) / name
                descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                try: handle = os.fdopen(descriptor, "rb", buffering=0)
                except BaseException:
                    os.close(descriptor)
                    raise
                self.handles.append((path, handle, expected["sha256"], expected["bytes"], _identity(os.fstat(handle.fileno()))))
                current = os.fstat(handle.fileno())
                if not stat.S_ISREG(current.st_mode) or current.st_size != expected["bytes"]:
                    raise BasicSourceIntegrityError("Basic recovered role has another original byte extent/type")
        except BaseException as error:
            error.retirement_owner = self
            raise

    def require(self):
        if self not in _GUARDS or self.closed or self.thread != threading.get_ident() or self.domain is None:
            raise RuntimeError("Basic restore lost its actual original verified-source scope")
        if (self.domain._restore_guard is not self or self.domain.policy is not self.policy
                or self.domain.pager is not self.pager or self.domain.source_id != self.source_id
                or json.dumps(self.record, sort_keys=True, separators=(",", ":")) != self.record_json):
            raise BasicSourceIntegrityError("Basic original generation/source binding changed")
        self.domain._require_exclusive_pager()
        if self.buffer is None: self.buffer = bytearray(65536)  # Domain's already-held control allowance.
        for path, handle, checksum, byte_count, identity in self.handles:
            if (_identity(path.stat(follow_symlinks=False)) != identity
                    or _identity(os.fstat(handle.fileno())) != identity):
                raise BasicSourceIntegrityError("Basic original recovered immutable role identity changed")
            digest = hashlib.sha256()
            handle.seek(0)
            count = 0
            while True:
                take = handle.readinto(self.buffer)
                if not take: break
                count += take
                if count > byte_count: raise BasicSourceIntegrityError("Basic original recovered role grew")
                digest.update(memoryview(self.buffer)[:take])
            if count != byte_count or digest.hexdigest() != checksum:
                raise BasicSourceIntegrityError("Basic original selected generation role hash changed")
            if (_identity(path.stat(follow_symlinks=False)) != identity
                    or _identity(os.fstat(handle.fileno())) != identity):
                raise BasicSourceIntegrityError("Basic original recovered role changed while verifying")

    def close(self):
        if self.closed: return
        if threading.get_ident() != self.thread: raise RuntimeError("Basic restore cleanup has another thread")
        for _path, handle, _sha, _bytes, _identity_value in self.handles: handle.close()
        self.handles.clear(); self.buffer = None
        self.closed = True
        _GUARD_CUSTODY.discard(self)


def require_basic_restore_guard(guard, domain, *, bind_only=False):
    # Separate actual full-Root issuer, never the component key or a saved
    # descriptor/verified Boolean. Nonmatching legacy/component path stays exact.
    if type(guard)is not _RestoreSources:
        from .basic_brain_restore import BasicBrainRestoreSource,require_basic_brain_restore_guard
        if type(guard)is BasicBrainRestoreSource:
            return require_basic_brain_restore_guard(guard,domain,bind_only=bind_only)
        from .basic_connected_factory import BasicConnectedSource,require_basic_connected_source
        if type(guard)is BasicConnectedSource:
            return require_basic_connected_source(guard,domain,bind_only=bind_only)
        raise TypeError("Basic deferred domain has no actual private full/component restore source")
    if (type(guard) is not _RestoreSources or guard not in _GUARDS or guard.closed
            or guard.policy is not domain.policy or guard.pager is not domain.pager
            or guard.source_id != domain.source_id or guard.domain not in (None, domain)):
        raise TypeError("Basic deferred domain has no genuine recovered generation source")
    guard.domain = domain
    if not bind_only: guard.require()


def _record(domain, rng, activities=(), router_states=(),memory_record=None,memory_state=None):
    require_basic_component(domain)
    result = {"format": "omni-basic-matrix-component", "version": 1, "sourceId": domain.source_id,
        "coverage": list(COVERAGE), "corePrefix": _CORE, "rngKey": _RNG,
        "rngBytes": rng.numel(), "rngKind": "torch-private-cpu-generator",
        "torchVersion": str(torch.__version__), "byteOrder": sys.byteorder,
        "drawnTrits": domain._drawn_trits,
        "owners": [{"name": declaration.qualified_name, "rows": declaration.layout.rows,
            "columns": declaration.layout.columns, "bias": declaration.layout.bias,
            "sharedScaleLE": scale.hex()} for declaration, scale in domain._declarations]}
    if domain._learning_head[0] != 0 or any(owner.mutation_epoch != 0 for owner in domain._owners.values()):
        from .basic_batch_snapshot import basic_learning_head_record
        result["version"] = 2
        result["learningHead"] = basic_learning_head_record(domain)
    component = _COMPONENT_ORIGINS[domain]
    if component[0] in ("tables-v1", "gains-v1"):
        from .basic_table_layout import table_view_record
        from .basic_batch_snapshot import basic_learning_head_record
        result.update(version=3, coverage=list(domain.coverage),
            views=[table_view_record(view) for view in component[3]], learningHead=basic_learning_head_record(domain))
        if component[0] == "gains-v1":
            from .basic_gain_layout import gain_view_record
            result.update(version=4, gainViews=[gain_view_record(view) for view in component[4]])
    if component[0] == "convolutions-v1":
        from .basic_table_layout import table_view_record
        from .basic_convolution_layout import convolution_view_record
        from .basic_batch_snapshot import basic_learning_head_record
        result.update(version=5, coverage=list(domain.coverage), learningHead=basic_learning_head_record(domain),
            views=[table_view_record(value) for value in component[3]],
            convolutionViews=[convolution_view_record(value) for value in component[4]])
    if component[0] == "cfc-v1":
        from .basic_liquid_layout import cfc_view_record
        from .basic_batch_snapshot import basic_learning_head_record
        result.update(version=6,coverage=list(domain.coverage),learningHead=basic_learning_head_record(domain),
            cfcViews=[cfc_view_record(value)for value in component[3]],activity=[
                {"modulePath":d.module_name,"key":"basic.cfc_activity."+d.module_name,
                    "shape":list(binding[3]),"dtype":"F32","sha256":digest.hex()}
                for _entry,d,_value,binding,digest in activities])
    if component[0] == "ltc-v1":
        from .basic_ltc_layout import ltc_view_record
        from .basic_batch_snapshot import basic_learning_head_record
        result.update(version=7, coverage=list(domain.coverage), learningHead=basic_learning_head_record(domain),
            ltcViews=[ltc_view_record(value) for value in component[3]], activity=[
                {"modulePath": declaration.module_name, "key": "basic.ltc_activity." + declaration.module_name,
                    "shape": list(binding[3]), "dtype": "F32", "sha256": digest.hex()}
                for _entry, declaration, _value, binding, digest in activities])
    if component[0]=="router-v1":
        from .basic_router import router_views,require_basic_router_view,router_owner_declarations
        from .basic_router_layout import router_view_record
        from .basic_batch_snapshot import basic_learning_head_record
        result.update(version=8,coverage=list(domain.coverage),learningHead=basic_learning_head_record(domain),
            owners=[{"name":d.qualified_name,"rows":d.layout.rows,"columns":d.layout.columns,"bias":d.layout.bias,
                "sharedScaleLE":struct.pack("<e",d.shared_scale).hex()}for d in router_owner_declarations(domain)],
            routerViews=[router_view_record(require_basic_router_view(view).declaration,
                tuple(key for key,_owner in require_basic_router_view(view).topology.ordered()))for view in router_views(domain)],
            routerActivity=[{"key":key,"dtype":"F32"if value.dtype==torch.float32 else"I64","shape":list(value.shape),"sha256":digest.hex()}
                for key,value,_binding,digest in router_states])
    if result["version"]==8 or memory_record is not None:
        from .basic_router import router_owner_declarations
        from .basic_batch_snapshot import basic_learning_head_record
        result.update(version=8,learningHead=basic_learning_head_record(domain),
            owners=[{"name":d.qualified_name,"rows":d.layout.rows,"columns":d.layout.columns,"bias":d.layout.bias,
                "sharedScaleLE":struct.pack("<e",d.shared_scale).hex()}for d in router_owner_declarations(domain)],
            memory=memory_record,memoryData=None if memory_state is None else {
                "key":memory_state[0],"bytes":memory_state[1].numel(),"sha256":memory_state[3].hex()})
        result.setdefault("routerViews",[]);result.setdefault("routerActivity",[])
    return result


def _parse_learning_head(head, source_id, declarations):
    fields = {"format", "version", "sourceId", "sequence", "rngSha256", "owners"}
    def sha(value):
        return type(value) is str and len(value) == 64 and all(char in "0123456789abcdef" for char in value)
    if (type(head) is not dict or set(head) != fields or head["format"] != "omni-basic-learning-head"
            or type(head["version"]) is not int or head["version"] != 1 or head["sourceId"] != source_id
            or type(head["sequence"]) is not int or not 0 <= head["sequence"] < 1 << 53
            or not sha(head["rngSha256"]) or type(head["owners"]) is not list
            or len(head["owners"]) != len(declarations)):
        raise ValueError("Basic component v2 has another closed local DATA head")
    for item, (declaration, _scale) in zip(head["owners"], declarations):
        keys = {"_basic_codes", "_basic_scales_le"}
        if declaration.layout.bias: keys.update(("_basic_bias_codes", "_basic_bias_scales_le"))
        if (type(item) is not dict or set(item) != {"name", "epoch", "streams"}
                or item["name"] != declaration.qualified_name or type(item["epoch"]) is not int
                or not 0 <= item["epoch"] < 1 << 53 or type(item["streams"]) is not dict
                or set(item["streams"]) != keys or not all(sha(value) for value in item["streams"].values())):
            raise ValueError("Basic component v2 omits an exact declared owner/epoch/raw stream")
    return head


def _parse_record(value):
    fields = {"format", "version", "sourceId", "coverage", "corePrefix", "rngKey", "rngBytes",
        "rngKind", "torchVersion", "byteOrder", "drawnTrits", "owners"}
    version = value.get("version") if type(value) is dict else None
    expected = fields | {"learningHead","cfcViews","activity"} if type(version)is int and version==6 else (
        fields | {"learningHead", "views", "convolutionViews"} if type(version) is int and version == 5 else (
        fields | {"learningHead", "views", "gainViews"} if type(version) is int and version == 4 else (
        fields | {"learningHead", "views"} if type(version) is int and version == 3 else (
        fields | {"learningHead"} if type(version) is int and version == 2 else fields)
    )))
    if type(version) is int and version == 7: expected = fields | {"learningHead", "ltcViews", "activity"}
    if type(version)is int and version==8:expected=fields|{"learningHead","routerViews","routerActivity","memory","memoryData"}
    from .basic_table_layout import TABLE_COVERAGE
    from .basic_gain_layout import GAIN_COVERAGE
    from .basic_liquid_layout import CFC_COVERAGE
    from .basic_ltc_layout import LTC_COVERAGE
    from .basic_router_layout import ROUTER_COVERAGE
    if (type(value) is not dict or set(value) != expected or value["format"] != "omni-basic-matrix-component"
            or type(version) is not int or version not in (1, 2, 3, 4, 5, 6, 7, 8)
            or value["coverage"] != list(ROUTER_COVERAGE if version==8 and value.get("routerViews")else LTC_COVERAGE if version == 7 else CFC_COVERAGE if version==6 else CONVOLUTION_COVERAGE if version == 5 else GAIN_COVERAGE if version == 4 else TABLE_COVERAGE if version == 3 else COVERAGE)
            or value["corePrefix"] != _CORE or value["rngKey"] != _RNG
            or value["rngKind"] != "torch-private-cpu-generator" or value["torchVersion"] != str(torch.__version__)
            or value["byteOrder"] != sys.byteorder or type(value["rngBytes"]) is not int or not 1 <= value["rngBytes"] <= 65536
            or type(value["drawnTrits"]) is not int or value["drawnTrits"] < 0
            or type(value["sourceId"]) is not str or len(value["sourceId"]) != 32
            or any(char not in "0123456789abcdef" for char in value["sourceId"])
            or type(value["owners"]) is not list or not value["owners"]):
        raise ValueError("Basic saved component has another exact closed inventory/RNG representation")
    declarations = []
    for item in value["owners"]:
        if type(item) is not dict or set(item) != {"name", "rows", "columns", "bias", "sharedScaleLE"}:
            raise ValueError("Basic saved owner has another closed declaration")
        raw = item["sharedScaleLE"]
        if type(raw) is not str or len(raw) != 4 or any(char not in "0123456789abcdef" for char in raw):
            raise ValueError("Basic saved shared scale bytes are malformed")
        declarations.append(BasicMatrixDeclaration(item["name"], BasicOwnerLayout(item["rows"], item["columns"], item["bias"]),
            struct.unpack("<e", bytes.fromhex(raw))[0]))
    result = _declarations(tuple(declarations))
    if version in (2, 3, 4, 5, 6, 7, 8): _parse_learning_head(value["learningHead"], value["sourceId"], result)
    if version==8:
        _parse_memory_data(value)
        _parse_router_activity(value,_parse_router_views(value,result)[0])
    if version in (3, 4): _parse_views(value, result)
    if version == 4: _parse_gain_views(value, result)
    if version == 5: _parse_convolution_views(value, result)
    if version == 6: _parse_cfc_activity(value,_parse_cfc_views(value,result))
    if version == 7: _parse_ltc_activity(value, _parse_ltc_views(value, result))
    return result


def _parse_views(record, declarations):
    """Closed v3 DATA -> fresh declarations, never a live role capability."""
    from .basic_table_layout import parse_table_view, validate_table_declaration
    from .basic_native_factory import _table_declarations
    views = record.get("views")
    if type(views) is not list or len(views) != len(declarations):
        raise ValueError("Basic v3 must declare EVERY exact table owner/view")
    result = []
    for value, (owner, _scale) in zip(views, declarations):
        view = parse_table_view(value, shared_scale=owner.shared_scale)
        name, layout, scale = validate_table_declaration(view)
        if (name != owner.qualified_name or layout != owner.layout or scale != _scale):
            raise ValueError("Basic v3 role/orientation differs from its authenticated owner DATA")
        result.append(view)
    result = tuple(result)
    if _table_declarations(result) != declarations:
        raise ValueError("Basic v3 has a duplicate/aliased table namespace")
    return result


def _parse_gain_views(record, declarations):
    from .basic_gain_layout import parse_gain_view
    from .basic_native_factory import _gain_declarations
    values = record.get("gainViews")
    if type(values) is not list or len(values) != len(declarations):
        raise ValueError("Basic v4 omits an actual fixed composite/zero-offset leaf")
    gains = tuple(parse_gain_view(value) for value in values)
    actual, leaves = _gain_declarations(gains)
    if actual != declarations or leaves != _parse_views(record, declarations):
        raise ValueError("Basic v4 composite has another canonical shape/child/scale declaration")
    return gains


def _parse_convolution_views(record, declarations):
    from .basic_convolution_layout import parse_convolution_view
    from .basic_table_layout import parse_table_view, validate_table_declaration
    from .basic_native_factory import _convolution_declarations
    values = record.get("convolutionViews")
    if type(values) is not list or not values: raise ValueError("Basic v5 omits exact convolution geometry/owner roles")
    owners = {declaration.qualified_name: declaration for declaration, _scale in declarations}
    parsed = []
    for value in values:
        if type(value) is not dict or type(value.get("ownerPath")) is not str or value["ownerPath"] not in owners:
            raise ValueError("Basic v5 convolution has no actual declared weight source")
        parsed.append(parse_convolution_view(value, shared_scale=owners[value["ownerPath"]].shared_scale))
    parsed = tuple(parsed)
    normalized, leaves = _convolution_declarations(parsed)
    raw_views = record.get("views")
    if normalized != declarations or type(raw_views) is not list or len(raw_views) != len(leaves):
        raise ValueError("Basic v5 convolution changed its exact weight/bias shape/scale/child closure")
    for raw, expected in zip(raw_views, leaves):
        name, _layout, _scale = validate_table_declaration(expected)
        if parse_table_view(raw, shared_scale=owners[name].shared_scale) != expected:
            raise ValueError("Basic v5 bias DATA has another exact table role/control schema")
    return parsed, leaves


def _parse_router_views(record,declarations):
    from .basic_router_layout import parse_router_view,router_block_recipe
    from .basic_native_factory import _router_declarations
    raw=record.get("routerViews")
    if type(raw)is not list or not raw and record["memory"]is None:raise ValueError("Basic v8 omits real plain router/memory state")
    from .basic_substrate import parse_basic_substrate_record
    memory=()if record["memory"]is None else parse_basic_substrate_record(record["memory"])
    memory_names={d.qualified_name for d in memory}
    remaining=tuple((d,scale)for d,scale in declarations if d.qualified_name not in memory_names)
    parsed=tuple(parse_router_view(item)for item in raw)
    views=tuple(item[0]for item in parsed);fixed=_router_declarations(views)if views else remaining
    expected={d.qualified_name:d for d,_scale in fixed}
    for declaration,keys in parsed:
        for key in keys:
            recipe=router_block_recipe(declaration,key)
            expected[recipe.qualified_name]=BasicMatrixDeclaration(recipe.qualified_name,recipe.layout,recipe.shared_scale)
    expected.update({d.qualified_name:d for d in memory})
    actual={d.qualified_name:d for d,_scale in declarations}
    if expected!=actual:raise ValueError("Basic v8 has another exact projection/sparse-zero owner closure")
    return parsed,fixed


def _parse_memory_data(record):
    from .basic_substrate import parse_basic_substrate_record
    memory,state=record["memory"],record["memoryData"]
    if memory is None:
        if state is not None:raise ValueError("Basic v8 has memory DATA without its exact descriptor")
        return ()
    declarations=parse_basic_substrate_record(memory)
    count=memory["topologyBytes"]
    if count==0:
        if state is not None or declarations:raise ValueError("Basic empty memory has canonical rows without structural DATA")
        return declarations
    if(type(state)is not dict or set(state)!={"key","bytes","sha256"}or state["key"]!="basic.memory.structure"
            or type(state["bytes"])is not int or state["bytes"]!=count
            or type(state["sha256"])is not str or len(state["sha256"])!=64
            or any(c not in"0123456789abcdef"for c in state["sha256"])):
        raise ValueError("Basic v8 memory topology DATA changed its exact byte/digest binding")
    return declarations


def _parse_router_activity(record,views):
    from .basic_router_layout import router_activity_specs
    expected={"state.basic_router_activity."+d.module_name+"."+name:(dtype,shape)
        for d,_keys in views for name,dtype,shape in router_activity_specs(d)}
    raw=record.get("routerActivity")
    if type(raw)is not list or len(raw)!=len(expected):raise ValueError("Basic v8 omits original LIF/trace/counter DATA")
    result={}
    for item in raw:
        if(type(item)is not dict or set(item)!={"key","dtype","shape","sha256"}or type(item["key"])is not str
                or item["key"]not in expected or item["key"]in result):raise ValueError("Basic v8 activity key is not its closed original field")
        dtype,shape=expected[item["key"]];digest=item["sha256"]
        if(item["dtype"]!=dtype or type(item["shape"])is not list or any(type(n)is not int for n in item["shape"])
                or tuple(item["shape"])!=shape or type(digest)is not str or len(digest)!=64
                or any(c not in"0123456789abcdef"for c in digest)):
            raise ValueError("Basic v8 DATA changed its exact type/extent/original digest")
        result[item["key"]]=dtype,shape,bytes.fromhex(digest)
    return result


def _parse_cfc_views(record,declarations):
    from .basic_liquid_layout import parse_cfc_view
    from .basic_native_factory import _cfc_declarations
    values=record.get("cfcViews")
    if type(values)is not list or not values:raise ValueError("Basic v6 omits actual CfC composites")
    views=tuple(parse_cfc_view(value)for value in values)
    if _cfc_declarations(views)!=declarations:
        raise ValueError("Basic v6 changed its exact three-projection geometry/scale/paths")
    return views


def _parse_cfc_activity(record,views):
    values=record.get("activity")
    if type(values)is not list or len(values)>len(views):raise ValueError("Basic v6 has another recurrent DATA inventory")
    result=[];names=set();positions={d.module_name:i for i,d in enumerate(views)};last=-1
    for value in values:
        if(type(value)is not dict or set(value)!={"modulePath","key","shape","dtype","sha256"}
                or type(value["modulePath"])is not str or value["modulePath"]not in positions
                or value["modulePath"]in names or positions[value["modulePath"]]<=last):
            raise ValueError("Basic v6 recurrent DATA changed its original ordered view reference")
        declaration=views[positions[value["modulePath"]]];shape=value["shape"];digest=value["sha256"]
        if(value["key"]!="basic.cfc_activity."+declaration.module_name or value["dtype"]!="F32"
                or type(shape)is not list or len(shape)!=2 or any(type(n)is not int for n in shape)
                or not 0<=shape[0]<(1<<53) or shape[1]!=declaration.hidden_size
                or type(digest)is not str or len(digest)!=64 or any(c not in"0123456789abcdef"for c in digest)):
            raise ValueError("Basic v6 recurrent DATA needs exact CPUF32 geometry/digest, not a live grant")
        _safe_bytes(shape[0]*shape[1]*4)
        result.append((declaration,value["key"],tuple(shape),bytes.fromhex(digest)))
        names.add(declaration.module_name);last=positions[declaration.module_name]
    return tuple(result)


def _parse_ltc_views(record, declarations):
    from .basic_ltc_layout import parse_ltc_view
    from .basic_native_factory import _ltc_declarations
    values = record.get("ltcViews")
    if type(values) is not list or not values: raise ValueError("Basic v7 omits actual LTC composites")
    views = tuple(parse_ltc_view(value) for value in values)
    if _ltc_declarations(views) != declarations:
        raise ValueError("Basic v7 changed its exact direct five-owner geometry/scale/paths")
    return views


def _parse_ltc_activity(record, views):
    values = record.get("activity")
    if type(values) is not list or len(values) > len(views):
        raise ValueError("Basic v7 has another LTC activity DATA inventory")
    result, names, positions, last = [], set(), {declaration.module_name: i for i, declaration in enumerate(views)}, -1
    for value in values:
        if (type(value) is not dict or set(value) != {"modulePath", "key", "shape", "dtype", "sha256"}
                or type(value["modulePath"]) is not str or value["modulePath"] not in positions
                or value["modulePath"] in names or positions[value["modulePath"]] <= last):
            raise ValueError("Basic v7 LTC DATA changed its original ordered view reference")
        declaration = views[positions[value["modulePath"]]]; shape, digest = value["shape"], value["sha256"]
        if (value["key"] != "basic.ltc_activity." + declaration.module_name or value["dtype"] != "F32"
                or type(shape) is not list or len(shape) != 2 or any(type(n) is not int for n in shape)
                or not 0 <= shape[0] < (1 << 53) or shape[1] != declaration.hidden_size
                or type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("Basic v7 LTC DATA needs exact CPUF32 geometry/digest, not a live grant")
        _safe_bytes(shape[0] * shape[1] * 4)
        result.append((declaration, value["key"], tuple(shape), bytes.fromhex(digest)))
        names.add(declaration.module_name); last = positions[declaration.module_name]
    return tuple(result)


def _component_activity_records(domain):
    if _COMPONENT_ORIGINS[domain][0] == "ltc-v1":
        from .basic_ltc import ltc_activity_records
        return ltc_activity_records(domain)
    from .basic_liquid import cfc_activity_records
    return cfc_activity_records(domain)


def basic_saved_activity(domain):
    """Actual same-domain nonlearned DATA for the existing MSS role.

    Returned Tensor references grant neither a live owner nor root fate.
    Canonical learned streams belong exclusively to the core role.
    """
    require_basic_domain(domain)._inventory();domain._require_rng()
    result={}
    from .basic_router import router_declarations_for_domain,router_state_tensors
    if router_declarations_for_domain(domain):result.update(router_state_tensors(domain))
    from .basic_liquid import cfc_activity_records
    from .basic_ltc import ltc_activity_records
    for prefix,records in(("basic.cfc_activity.",cfc_activity_records(domain)),("basic.ltc_activity.",ltc_activity_records(domain))):
        result.update({prefix+d.module_name:value for _entry,d,value,_binding,_sha in records})
    if domain._connected_rng_bank is not None:
        from .basic_connected_memory import basic_connected_memory_tensors
        from .basic_connected_activity import basic_connected_activity_tensors
        result.update(basic_connected_memory_tensors(domain));result.update(basic_connected_activity_tensors(domain))
    else:
        from .basic_substrate import basic_substrate_state_tensors
        result.update(basic_substrate_state_tensors(domain))
    return result


def basic_domain_state_record(domain):
    """Closed full-domain checkpoint DATA, not a restore/readiness grant.

    The actual Brain writer must put this SAME record in its metadata and
    selected MSS generation. A component/JSON descriptor cannot issue it.
    """
    from .basic_native_factory import basic_brain_binding
    from .basic_brain_factory import basic_brain_plan_record
    from .basic_batch_snapshot import basic_learning_head_record
    from .basic_router import router_views,require_basic_router_view
    from .basic_router_layout import router_view_record
    from .basic_packed_owner import BasicPackedOwner
    from .basic_substrate import basic_substrate_record
    from .basic_brain_growth import basic_brain_growth_record
    require_basic_domain(domain).require_brain_coverage()
    brain,plan=basic_brain_binding(domain)
    if domain._connected_rng_bank is not None:
        from .basic_connected_state import basic_connected_domain_state_record
        return basic_connected_domain_state_record(domain)
    owners=domain._inventory();anchor=owners[0][1]
    activity=basic_saved_activity(domain)
    activity["state.liquid"]=brain.liquid_state
    controls={}
    for name,module in domain._nodes.items():
        if type(module)is BasicPackedOwner or name=="router"or name.startswith("router."):continue
        for key,value in module._buffers.items():
            if value is not None and key not in module._non_persistent_buffers_set:
                controls[(name+"."if name else"")+key]=value
    def records(values):
        result=[]
        for key,value in sorted(values.items()):
            _tensor_binding(value)
            result.append({"key":key,"dtype":str(value.dtype),"shape":list(value.shape),
                "bytes":value.numel()*value.element_size(),"sha256":anchor._digest(value).hex()})
        return result
    return {"format":"omni-basic-native-domain-state","version":1,"sourceId":domain.source_id,
        "constructor":basic_brain_plan_record(plan),"learningHead":basic_learning_head_record(domain),
        "memory":basic_substrate_record(domain),"growth":basic_brain_growth_record(domain),"routerViews":[router_view_record(
            require_basic_router_view(view).declaration,tuple(key for key,_owner in require_basic_router_view(view).topology.ordered()))
            for view in router_views(domain)],"activity":records(activity),"controls":records(controls)}


class BasicComponentCheckpointSource:
    """Actual original inventory/RNG held across existing MSS callbacks."""
    def __init__(self, key, domain):
        if key is not _KEY: raise TypeError("Basic checkpoint source requires its actual domain")
        self.domain, self._thread = domain, threading.get_ident()
        self._head = domain._learning_head
        self._pins, self._claimed, self._fence, self._lease = [], [], None, None
        self._rng, self._seal, self._metadata, self._record = None, None, None, None
        self._pointer, self._pointer_copy, self._store = None, None, None
        self._busy, self._closed, self._pin_closing, self._published = False, False, False, False
        self._activities=()
        self._router_states=()
        self._memory_record=self._memory_state=None
        from .basic_tables import _RAM_OWNERS
        _RAM_OWNERS.add(self)
        _ISSUED.add(self); _CUSTODY.add(self)

    @property
    def policy(self):return self.domain.policy

    @property
    def grant_field(self):return "_lease"

    @classmethod
    def prepare(cls, domain):
        require_basic_domain(domain).require_ready()
        source = cls(_KEY, domain)
        domain._snapshot, domain._phase = source, "checkpoint"
        try:
            source._prepare()
            return source
        except BaseException as error:
            try: source.close()
            except BaseException as cleanup:
                cleanup.retirement_owner, cleanup.operation_error = source, error
                raise cleanup from error
            raise

    def _identity(self):
        if (type(self) is not BasicComponentCheckpointSource or self not in _ISSUED
                or self._closed or threading.get_ident() != self._thread
                or self.domain._snapshot is not self or self.domain._phase != "checkpoint"
                or self.domain._learning_head is not self._head):
            raise RuntimeError("Basic checkpoint lost its exact privately issued original scope")

    def _prepare(self):
        self._identity()
        domain = self.domain
        with domain.pager._lock, ExitStack() as locks:
            for _name, owner in domain._inventory(): locks.enter_context(owner._claim_lock)
            for _name, owner in domain._inventory():
                if (owner._phase != "idle" or owner._active_source is not None or owner._active_update is not None
                        or owner._closing_call or owner._load_source is not None):
                    raise RuntimeError("Basic checkpoint cannot replace a live owner operation")
                owner._basic_component_snapshot, owner._phase = self, "domain-checkpoint"
                self._claimed.append(owner)
            for _name, owner in domain._inventory():
                self._pins.append(domain.pager.pin_cpu_source(owner,
                    expected_name=owner.owner_id, expected_policy=domain.policy))
        domain._require_rng()
        self._rng = domain._rng_state()
        self._activities = _component_activity_records(domain)
        from .basic_substrate import basic_substrate_record,basic_substrate_state_tensors
        self._memory_record=basic_substrate_record(domain)
        memory_states=tuple(basic_substrate_state_tensors(domain).items())
        if memory_states:
            if len(memory_states)!=1:raise BasicSourceIntegrityError("Basic memory has another exact canonical DATA inventory")
            key,value=memory_states[0]
            self._memory_state=key,value,_tensor_binding(value),self._claimed[0]._digest(value)
        if _COMPONENT_ORIGINS[domain][0]=="router-v1":
            from .basic_router import router_state_tensors
            self._router_states=tuple((key,value,_tensor_binding(value),self._claimed[0]._digest(value))
                for key,value in router_state_tensors(domain).items())
        tensors = tuple(value for owner in self._claimed for _name, value in owner._canonical())
        self._fence = _Fence(tensors + (self._rng,) + tuple(item[2]for item in self._activities)+tuple(item[1]for item in self._router_states)
            +(()if self._memory_state is None else(self._memory_state[1],)))
        self._fence.enter()
        self._seal = tuple((owner, owner._digests(), owner._canonical_state) for owner in self._claimed)
        if any(seal != owner._canonical_digest for owner, seal, _state in self._seal):
            raise BasicSourceIntegrityError("Basic checkpoint original learned bytes changed")
        self._metadata = (domain._root, domain._declarations, domain._drawn_trits,
            tuple((owner, owner._metadata()) for owner in self._claimed), _tensor_binding(self._rng),
            self._claimed[0]._digest(self._rng))
        maximum = max([self._rng.numel()] + [value.numel() for value in tensors]
            +[item[2].numel()*4 for item in self._activities]+[value.numel()*value.element_size()for _key,value,_binding,_sha in self._router_states]
            +([]if self._memory_state is None else[self._memory_state[1].numel()]))
        self._busy = True
        try:
            from .basic_tables import _reserve
            _reserve(self,_safe_bytes(3 * min(TRANSFER_BYTES, maximum)
                + 131072 + len(self._claimed) * 32768), "Basic bounded existing MSS checkpoint metadata/transfer")
        finally: self._busy = False
        self.require()
        self._record = _record(domain, self._rng,self._activities,self._router_states,self._memory_record,self._memory_state)

    def require(self):
        self._identity()
        domain = self.domain
        domain._inventory(); domain._require_rng()
        from .basic_substrate import basic_substrate_record,basic_substrate_state_tensors
        if basic_substrate_record(domain)!=self._memory_record:
            raise BasicSourceIntegrityError("Basic checkpoint memory descriptor changed after original capture")
        memory=basic_substrate_state_tensors(domain)
        if self._memory_state is None:
            if memory:raise BasicSourceIntegrityError("Basic checkpoint acquired an unissued memory DATA tensor")
        else:
            key,value,binding,digest=self._memory_state
            if(tuple(memory)!=(key,)or memory[key]is not value or _tensor_binding(value)!=binding
                    or self._claimed[0]._digest(value)!=digest):raise BasicSourceIntegrityError("Basic checkpoint original memory DATA changed")
        activities = _component_activity_records(domain)
        if len(activities)!=len(self._activities)or any(a[0]is not b[0]for a,b in zip(activities,self._activities)):
            raise BasicSourceIntegrityError("Basic checkpoint changed its original recurrent DATA map")
        if self._router_states:
            from .basic_router import router_state_tensors
            actual_states=router_state_tensors(domain)
            if tuple(actual_states)!=tuple(item[0]for item in self._router_states):raise BasicSourceIntegrityError("router checkpoint DATA inventory changed")
            for key,value,binding,digest in self._router_states:
                if(actual_states[key]is not value or _tensor_binding(value)!=binding or self._claimed[0]._digest(value)!=digest):
                    raise BasicSourceIntegrityError("router checkpoint original activity bytes changed")
        for pin in self._pins: pin.require()
        actual = (domain._root, domain._declarations, domain._drawn_trits,
            tuple((owner, owner._metadata()) for owner in self._claimed), _tensor_binding(self._rng),
            self._claimed[0]._digest(self._rng))
        if actual != self._metadata or not torch.equal(domain._rng_state(), self._rng):
            raise BasicSourceIntegrityError("Basic checkpoint original module/RNG source changed")
        for owner, seal, state in self._seal:
            if owner._canonical_state is not state or owner._digests() != seal:
                raise BasicSourceIntegrityError("Basic checkpoint changed its original canonical source")
        return self

    def stage(self, store, replay):
        if self._busy or self._pointer is not None: raise RuntimeError("Basic checkpoint stage cannot reenter/reexecute")
        self.require()
        if (type(store) is not MutableStateStore or store.policy is not self.domain.policy
                or store.brain_id != self.domain.source_id or type(replay) is not DurableReplayBuffer
                or replay.policy is not self.domain.policy):
            raise ValueError("Basic checkpoint requires its same actual existing MSS/replay owner")
        self._busy = True
        try:
            core = {_CORE + name + "." + key: value for name, owner in self.domain._inventory()
                for key, value in owner._canonical()}
            controls={_RNG:self._rng}
            prefix = "basic.ltc_activity." if _COMPONENT_ORIGINS[self.domain][0] == "ltc-v1" else "basic.cfc_activity."
            controls.update({prefix+d.module_name:value for _entry,d,value,_binding,_sha in self._activities})
            controls.update({key:value for key,value,_binding,_sha in self._router_states})
            if self._memory_state is not None:controls[self._memory_state[0]]=self._memory_state[1]
            self._pointer = store.stage_generation(core=core, plasticity=controls,
                optimizer_state={}, replay=replay, metadata={"basicComponent": self._record})
            self._pointer_copy, self._store = dict(self._pointer), store
            self.require()
            return self._pointer
        finally: self._busy = False

    def publish(self, store, pointer):
        self.require()
        if self._busy or store is not self._store or pointer is not self._pointer or pointer != self._pointer_copy:
            raise RuntimeError("Basic selector publication has no same staged existing MSS source")
        if self._published: return self._pointer
        self._busy = True
        try:
            try: store.publish(pointer)
            except BaseException as error:
                # Actual immutable generation + exact real selector, never an
                # exception's Boolean ACK or a caller's verified JSON flag.
                current = read_json(store.path / "manifest.json") if (store.path / "manifest.json").is_file() else None
                if current == self._pointer_copy:
                    store._generation(current)
                    self._published = True
                error.retirement_owner = self
                raise
            self._published = True
            self.require()
            return pointer
        finally: self._busy = False

    def close(self):
        if self._closed: return
        self._identity()
        if self._busy: raise RuntimeError("Basic checkpoint cannot close inside a callback/admission")
        self._busy = True
        integrity = None
        try:
            if self._metadata is not None and not self._pin_closing:
                try: self.require()
                except BaseException as error: integrity = error
            from .basic_tables import _retire
            _retire(self)
            if self._metadata is not None and not self._pin_closing:
                try: self.require()
                except BaseException as error:
                    if integrity is None: integrity = error
            self._pin_closing = True
            for pin in self._pins: pin.close()
            self._pins.clear()
            if self._fence is not None:
                self._fence.close()
                self._fence = None
            for owner in self._claimed:
                with owner._claim_lock:
                    if owner._phase != "domain-checkpoint" or owner.__dict__.get("_basic_component_snapshot") is not self:
                        raise RuntimeError("Basic checkpoint cleanup refuses a foreign owner claim")
                    owner.__dict__.pop("_basic_component_snapshot")
                    owner._phase = "idle"
            self._claimed.clear()
            self._rng, self._seal, self._metadata = None, None, None
            self._activities=()
            self._router_states=()
            self._memory_record=self._memory_state=None
            self.domain._snapshot, self.domain._phase = None, "ready"
            self._closed = True
            _CUSTODY.discard(self)
        except BaseException as error:
            raise BasicOwnerCleanupPending(self, error) from error
        finally: self._busy = False
        if integrity is not None: raise integrity

    def retry_cleanup(self): self.close()
    def __enter__(self): return self.require()
    def __exit__(self, _kind, error, _traceback):
        try: self.close()
        except BaseException as cleanup:
            if error is not None: cleanup.operation_error = error
            raise


def restore_basic_component(store, pointer, pager, replay, engine_path, *, kernel_directory=None):
    """Actual MSS verification -> private fresh deferred component -> RNG.

    No preverified dict/result/Boolean is accepted. This publishes no brain or
    application reference and confers only source-fixed MATRIX coverage.
    """
    if type(store) is not MutableStateStore or type(replay) is not DurableReplayBuffer or replay.policy is not store.policy:
        raise TypeError("Basic restore needs its actual existing MSS/replay")
    if type(pager) is not NativeCorePager or pager.shared_resource_policy is not store.policy:
        raise ValueError("Basic restore needs its same actual ResourcePolicy/native pager")
    with pager._lock:
        if pager._closed or pager._owners:
            raise ValueError("Basic restore requires an actual fresh exclusive pager before recovery")
    engine_path = Path(engine_path)
    verified = store.recover(pointer, engine_path, replay)
    metadata = verified["generation"]["metadata"]
    if type(metadata) is not dict or set(metadata) != {"basicComponent"}:
        raise ValueError("existing selected generation is not an exact Basic component")
    record = metadata["basicComponent"]
    declarations = _parse_record(record)
    if record["sourceId"] != store.brain_id or verified["generation"]["brainId"] != store.brain_id:
        raise ValueError("Basic original selected generation has another actual MSS source identity")
    guard = _RestoreSources(_GUARD_KEY, store, verified["generation"], record, pager, engine_path)
    domain = None
    try:
        convolutions = _parse_convolution_views(record, declarations) if record["version"] == 5 else None
        routers=_parse_router_views(record,declarations)if record["version"]==8 else None
        domain = BasicNativeDomain(_RESTORE_KEY, store.policy, pager, declarations if routers is None else routers[1], seed=None,
            source_id=record["sourceId"], restore_guard=guard, kernel_directory=kernel_directory,
            _table_views=(convolutions[1] if convolutions is not None else
                _parse_views(record, declarations) if record["version"] in (3, 4) else None),
            _gain_views=_parse_gain_views(record, declarations) if record["version"] == 4 else None,
            _convolution_views=None if convolutions is None else convolutions[0],
            _cfc_views=_parse_cfc_views(record,declarations)if record["version"]==6 else None,
            _ltc_views=_parse_ltc_views(record, declarations) if record["version"] == 7 else None,
            _router_views=None if routers is None or not routers[0]else tuple(d for d,_keys in routers[0]))
        guard.require()
        domain._construct()
        if routers is not None and routers[0]:
            domain._construct_router_saved_blocks(declarations,routers[0])
        memory=None
        if record["version"]==8 and record["memory"]is not None:
            memory=domain._construct_memory_saved_owners(record["memory"])
        if routers is not None:
            ordered=tuple((d.qualified_name,domain._owners[d.qualified_name])for d,_scale in declarations)
            domain._owners.clear();domain._owners.update(ordered)
        guard.require()
        reader = BoundedTensorFile(engine_path / "core.safetensors", chunk_bytes=65536)
        expected = {_CORE + name + "." + key for name, owner in domain._inventory() for key, _count in owner._expected()}
        if set(reader.specs) != expected: raise ValueError("Basic restored core differs from its complete declared component inventory")
        for name, owner in domain._inventory():
            guard.require()
            owner.load_bounded(reader, _CORE + name + ".")
            guard.require()
            owner._basic_restore_owner, owner._phase = domain, "domain-restore"
        controls = BoundedTensorFile(engine_path / "plasticity.safetensors", chunk_bytes=65536)
        activities=(_parse_cfc_activity(record,_COMPONENT_ORIGINS[domain][3])if record["version"]==6 else ())
        if record["version"] == 7: activities = _parse_ltc_activity(record, _COMPONENT_ORIGINS[domain][3])
        router_activity={}if routers is None else _parse_router_activity(record,routers[0])
        memory_data=record.get("memoryData")
        memory_key=()if memory_data is None else(memory_data["key"],)
        if (set(controls.specs)!={_RNG,*(item[1]for item in activities),*router_activity,*memory_key}
                or controls.specs[_RNG].dtype!=torch.uint8 or controls.specs[_RNG].shape!=(record["rngBytes"],)):
            raise ValueError("Basic restored owned RNG has another exact source shape/dtype")
        for _declaration,key,shape,_sha in activities:
            if controls.specs[key].dtype!=torch.float32 or controls.specs[key].shape!=shape:
                raise ValueError("Basic v6 restored activity has another exact original dtype/shape")
        if router_activity:
            from .basic_router import router_state_tensors
            actual=router_state_tensors(domain);loaded=[];fences=[]
            try:
                for key,(dtype,shape,digest)in router_activity.items():
                    value=actual[key];expected_dtype=torch.float32 if dtype=="F32"else torch.int64
                    if controls.specs[key].dtype!=expected_dtype or controls.specs[key].shape!=shape:
                        raise ValueError("Basic v8 activity changed its actual original source extent/dtype")
                    guard.require()
                    def checked(*_args):
                        guard.require()
                        if any(domain._children[0]._digest(v)!=sha for v,sha in loaded):
                            raise BasicSourceIntegrityError("earlier restored router activity changed in later copy callback")
                    controls.copy_into(key,value,on_chunk=checked)
                    checked()
                    if domain._children[0]._digest(value)!=digest:raise BasicSourceIntegrityError("Basic router activity differs from original verified DATA")
                    loaded.append((value,digest));fence=_Fence((value,));fence.enter();fences.append(fence)
            finally:
                for fence in reversed(fences):fence.close()
        if memory is not None:
            from .basic_substrate import restore_basic_substrate_state
            metadata=None
            if memory_data is not None:
                key=memory_data["key"];spec=controls.specs[key]
                if spec.dtype!=torch.uint8 or spec.shape!=(memory_data["bytes"],):
                    raise ValueError("Basic memory DATA differs from its actual original byte extent")
                # Source/custody is the genuine restored memory, retained on
                # the domain before this actual policy callback can execute.
                from .basic_substrate import _Admission
                admission=_Admission(domain.policy);memory._retired_metadata.append(admission)
                admission.reserve(_safe_bytes(memory_data["bytes"]+65536),"Basic bounded original memory DATA load")
                guard.require()
                metadata=torch.empty((memory_data["bytes"],),dtype=torch.uint8)
                admission.value=metadata
                controls.copy_into(key,metadata,on_chunk=lambda *_args:guard.require())
                guard.require()
                if domain._children[0]._digest(metadata).hex()!=memory_data["sha256"]:
                    raise BasicSourceIntegrityError("Basic memory DATA differs from its verified original raw digest")
            restore_basic_substrate_state(domain,record["memory"],metadata,guard)
            if memory_data is not None:
                admission.close();memory._retired_metadata.remove(admission)
        # Tiny bounded generator state lives under the domain's prepaid RNG
        # control allowance; no CPU/global set_rng_state is ever called.
        state = torch.empty((record["rngBytes"],), dtype=torch.uint8)
        guard.require()
        controls.copy_into(_RNG, state)
        guard.require()
        domain._generator.set_state(state)
        if not torch.equal(domain._rng_state(), state): raise BasicSourceIntegrityError("Basic private RNG restore readback differs")
        domain._expected_rng, domain._before_rng = domain._rng_state(), domain._rng_state()
        domain._drawn_trits, domain._rng_ready = record["drawnTrits"], True
        pager.finish_load()
        guard.require()
        if record["version"] in (2, 3, 4, 5, 6, 7, 8):
            head = record["learningHead"]
            if hashlib.sha256(state.numpy().tobytes()).hexdigest() != head["rngSha256"]:
                raise BasicSourceIntegrityError("Basic restored owned RNG differs from its exact v2 DATA head")
            pairs = []
            for item, (name, owner) in zip(head["owners"], domain._owners.items()):
                actual = owner._digests()
                if (item["name"] != name or item["streams"] != {key: raw.hex() for key, raw in actual}):
                    raise BasicSourceIntegrityError("Basic restored v2 owner differs from authenticated original raw streams")
                pairs.append((owner, (item["epoch"], actual)))
            # All comparisons precede this callback-free local DATA binding.
            # No old object references or live Root/private grants are read.
            for owner, pair in pairs: owner._canonical_state = pair
            domain._learning_head = ((0, None) if head["sequence"] == 0 else (head["sequence"],
                tuple((name, owner._canonical_state) for name, owner in domain._owners.items()), head["rngSha256"]))
        if activities:
            if record["version"] == 7:
                from .basic_ltc import restore_ltc_activity
                restore_ltc_activity(domain, activities, controls, guard)
            else:
                from .basic_liquid import restore_cfc_activity
                restore_cfc_activity(domain,activities,controls,guard)
            guard.require()
        guard.close()
        domain._restore_guard = None
        for _name, owner in domain._inventory():
            if owner._phase != "domain-restore": raise RuntimeError("Basic restore lost its actual unpublished owner phase")
            if owner.__dict__.pop("_basic_restore_owner", None) is not domain:
                raise RuntimeError("Basic restore lost its actual unpublished owner custody")
            owner._phase = "idle"
        domain._publish_ready()
        return domain
    except BaseException as error:
        # Constructor binds this actual guard BEFORE its first admission, so
        # even a failed initializer remains reachable through its real domain.
        actual = domain if domain is not None else guard.domain
        if actual is not None:
            actual._phase = "failed"
            error.retirement_owner = actual
        else:
            error.retirement_owner = guard
        raise


__all__ = ["BasicComponentCheckpointSource", "restore_basic_component"]
