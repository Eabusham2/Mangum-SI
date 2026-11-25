"""Selected MSS -> actual deferred Basic six-root/plain-memory restoration.

Saved JSON describes bytes; it is never a live constructor or learning grant.
Only this issuer pins the selected Root metadata and its immutable MSS roles
before the actual deferred domain's first admission. No fresh learned values,
legacy strengthened-memory conversion or process RNG restoration is used.
This whole-Brain source join has not been exercised by constructing a Brain.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
import threading
import weakref

import torch

from .basic_packed_owner import BasicSourceIntegrityError, _safe_bytes, _tensor_binding
from .bounded_tensor_io import BoundedTensorFile, _windows_map_budget, _windows_read_mapped_chunk
from .offload import MutableStateStore, NeuralStateResourcePause, ResourcePolicy


_KEY = object()
_SOURCES, _LOADED, _CONSTRUCTED = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet()
_HOST_TRANSFER_ATTEMPTS = weakref.WeakSet()
_CLOSING = weakref.WeakSet()
_CUSTODY, _ORIGINS = set(), weakref.WeakKeyDictionary()
_HOST_BINDINGS = weakref.WeakKeyDictionary()
_READ_ONLY_SOURCES = weakref.WeakKeyDictionary()
_CHUNK = 65536
_RNG = "state.basic_private_rng"
_HOST = frozenset(("state.liquid", "state.working_memory", "memory_lifecycle.afterimage_vectors",
    "state.starter_action_language_features", "state.starter_action_internal_features", "state.starter_action_targets"))
_DTYPES = {"torch.uint8": torch.uint8, "torch.float32": torch.float32,
    "torch.int64": torch.int64, "torch.bool": torch.bool}


def _identity(value):
    return value.st_dev, value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha(value):
    return type(value) is str and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _records(values):
    if type(values) is not list:
        raise ValueError("Basic restored tensor DATA inventory is not a list")
    result = {}
    last = ""
    for item in values:
        if (type(item) is not dict or set(item) != {"key", "dtype", "shape", "bytes", "sha256"}
                or type(item["key"]) is not str or not item["key"] or item["key"] <= last
                or item["dtype"] not in _DTYPES or type(item["shape"]) is not list
                or any(type(n) is not int or not 0 <= n < 1 << 53 for n in item["shape"])
                or type(item["bytes"]) is not int or not _sha(item["sha256"])):
            raise ValueError("Basic restored tensor DATA changed its exact ordered schema")
        dtype, shape = _DTYPES[item["dtype"]], tuple(item["shape"])
        amount = _safe_bytes(math.prod(shape) * torch.empty((), dtype=dtype).element_size())
        if amount != item["bytes"]:
            raise ValueError("Basic restored tensor DATA miscounts its actual byte extent")
        result[item["key"]] = dtype, shape, amount, bytes.fromhex(item["sha256"])
        last = item["key"]
    return result


def _open(path):
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        handle = os.fdopen(descriptor, "rb", buffering=0)
    except BaseException:
        os.close(descriptor)
        raise
    info = os.fstat(handle.fileno())
    if not stat.S_ISREG(info.st_mode) or _identity(path.stat(follow_symlinks=False)) != _identity(info):
        handle.close()
        raise BasicSourceIntegrityError("Basic selected source is not the same original named regular file")
    return handle, _identity(info)


def _require_admission(admission, policy, *, expected=None, database=False):
    from .basic_substrate import _Admission
    from .basic_tables import _RAM_OWNERS, _RAM_PENDING
    from .offload import _PolicyResourceLease
    from .shared_resource_ledger import SharedAllocationLease
    lease = admission.lease
    if (type(admission) is not _Admission or admission not in _RAM_OWNERS or admission in _RAM_PENDING
            or admission.policy is not policy or type(lease) is not _PolicyResourceLease
            or expected is not None and lease is not expected or type(lease._lease) is not SharedAllocationLease
            or lease._lease.ledger is not policy.shared_ledger or lease._lease.kind != "ram"):
        raise BasicSourceIntegrityError("Basic restore lost its actual same-policy pre-admitted RAM custody")
    if database:
        ledger = policy.shared_ledger
        with ledger._transaction() as db:
            row = db.execute("SELECT owner,kind,state,pid,session FROM leases WHERE token=?", (lease._lease.token,)).fetchone()
        if row != (policy.shared_resource_owner_id, "ram", "pending", ledger.pid, ledger.session):
            raise BasicSourceIntegrityError("Basic restore allocation has no actual original pending RAM row")
    return lease


class _RestoredPlastic(Mapping):
    """The existing loader sees the SAME admitted host destinations once."""
    def __init__(self, source):
        self.source, self.reader, self.destination_bytes_read = source, source.plastic_reader, 0

    def __len__(self):
        return len(self.reader.specs)

    def __iter__(self):
        return iter(sorted(self.reader.specs))

    def __getitem__(self, name):
        self.source.require()
        if name in self.source.host_names:
            return self.source.host_value(name)
        if name == _RNG:
            # Private, bounded state already copied/read back by the real
            # source. Never restore a process-global generator from this view.
            return self.source.domain._rng_state()
        raise KeyError(name)

    def __contains__(self, name):
        return name in self.source.host_names or name == _RNG


class BasicBrainRestoreSource:
    """Actual selected file/role custody, not a deserialized restore token."""
    def __init__(self, key, storage_path, metadata, config, *, _read_engine=None, _read_policy=None):
        if key is not _KEY:
            raise TypeError("Basic saved-brain sources have no caller-issued constructor")
        from .basic_substrate import _Admission
        self.storage_path = Path(storage_path).resolve()
        read_only = _READ_ONLY_SOURCES.get(self)
        if (_read_engine is not None or _read_policy is not None) and read_only is None:
            raise TypeError("A different Basic file root requires its actual read-only origin issuer")
        self.engine_path = self.storage_path / "engine" if _read_engine is None else Path(_read_engine)
        self.config = config
        self.metadata, self.record, self.domain, self.brain, self.pager = metadata, None, None, None, None
        self.thread, self.closed, self._busy = threading.get_ident(), False, False
        self.handles, self.buffer, self.admission, self.header_admission = [], None, None, None
        self.host_admission = None
        self._windows_map_admission = None
        self.host_values, self.host_bindings, self.host_specs = {}, {}, ()
        _HOST_BINDINGS[self] = {}
        self.core_reader = self.plastic_reader = self.plastic = None
        self.source_id = metadata.get("brain_id") if type(metadata) is dict else None
        _SOURCES.add(self); _CUSTODY.add(self)
        self.policy = _read_policy if _read_policy is not None else ResourcePolicy(self.engine_path, ram_reserve_bytes=config.ram_reserve_bytes,
            disk_reserve_bytes=config.disk_reserve_bytes, system_ram_share_percent=config.system_ram_share_percent,
            storage_bytes_per_second=config.storage_bytes_per_second, hardware_tier=config.hardware_tier,
            shared_resource_owner_id=self.source_id, shared_storage_pool_bytes=config.storage_pool_bytes,
            device_resource_settings=config.device_resource_settings)
        # The actor owns an actual canonical pre-return admission record before
        # any reserve callback. The existing _Admission retains unknown lower
        # grants and forbids a second reserve; a forecast is not the lease.
        root_path = self.engine_path / "brain.json"
        handle, identity = _open(root_path)
        self.handles.append((root_path, handle, identity, None))
        from .root_metadata_publication import _bound
        self.metadata_bound = _safe_bytes(_bound(metadata))
        self.admission = _Admission(self.policy)
        self.admission.reserve(_safe_bytes(4 * self.metadata_bound + 2 * identity[3] + 3 * 1024 * 1024),
            "Basic selected Root/MSS restore metadata and bounded file read")
        _require_admission(self.admission, self.policy, database=True)
        self.buffer = bytearray(_CHUNK)
        root_raw = self._file_digest(self.handles[0])
        handle.seek(0)
        root_bytes = handle.read(identity[3] + 1)
        if len(root_bytes) != identity[3]:
            raise BasicSourceIntegrityError("Basic selected Root metadata changed its original byte extent")
        actual_metadata = json.loads(root_bytes)
        if _canonical(actual_metadata) != _canonical(metadata):
            raise BasicSourceIntegrityError("Basic loader metadata is not the actual original selected Root file")
        del actual_metadata, root_bytes
        self.metadata_seal = hashlib.sha256(_canonical(metadata)).digest()
        self.config_seal = hashlib.sha256(_canonical(config.to_dict())).digest()
        self.handles[0] = root_path, handle, identity, root_raw
        fields = {"format", "version", "sourceId", "constructor", "learningHead", "memory", "routerViews", "activity", "controls"}
        record = metadata.get("basicNativeDomain")
        if (type(self.source_id) is not str or not self.source_id or type(record) is not dict
                or set(record) not in (fields, fields | {"growth"}) or record["format"] != "omni-basic-native-domain-state"
                or type(record["version"]) is not int or record["version"] != 1 or record["sourceId"] != self.source_id
                or metadata.get("connected_regions") is not None or metadata.get("connected_graph_states") is not None):
            raise ValueError("Basic full restore has no exact original solo-Root native domain record")
        self.record = record
        if read_only is not None and not (self.engine_path / "state").is_dir():
            raise ValueError("Basic origin read requires its actual existing immutable MSS directory")
        self.store = MutableStateStore(self.engine_path / "state", self.source_id, self.policy)
        self.pointer = metadata.get("mutable_state")
        if type(self.pointer) is not dict:
            raise ValueError("Basic full restore requires its Root-selected MSS generation")
        self.generation = self.store._generation(self.pointer)
        if (self.generation.get("brainId") != self.source_id
                or self.generation.get("metadata", {}).get("basicNativeDomain") != record
                or self.generation.get("metadata", {}).get("basicLearning") != record["learningHead"]
                or metadata.get("basicLearning") != record["learningHead"]):
            raise BasicSourceIntegrityError("Basic Root and actual selected MSS have different original domain/learning records")
        self.generation_bound = _safe_bytes(_bound(self.generation))
        self.generation_seal = hashlib.sha256(_canonical(self.generation)).digest()
        from .basic_brain_factory import build_basic_brain_restore_plan
        self.plan = build_basic_brain_restore_plan(config, record["constructor"])
        self.activity, self.controls = _records(record["activity"]), _records(record["controls"])
        self._parse_owners()
        header_bytes = 0
        for role in ("core", "plasticity", "optimizer"):
            spec = self.generation["roles"][role]
            path = self.store.path / spec["path"]
            role_handle, role_identity = _open(path)
            self.handles.append((path, role_handle, role_identity, spec["sha256"]))
            if role_identity[3] != spec["bytes"] or self._file_digest(self.handles[-1]) != spec["sha256"]:
                raise BasicSourceIntegrityError("Basic selected immutable role differs from its actual verified MSS bytes")
            role_handle.seek(0)
            prefix = role_handle.read(8)
            if len(prefix) != 8:
                raise ValueError("Basic immutable role has no safe-tensor header")
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= min(100_000_000, role_identity[3] - 8):
                raise ValueError("Basic immutable role header exceeds its actual admitted extent")
            header_bytes += length
        manifest_path = self.store.path / self.pointer["generationManifest"]
        manifest_handle, manifest_identity = _open(manifest_path)
        self.handles.append((manifest_path, manifest_handle, manifest_identity, self.pointer["generationManifestSha256"]))
        if self._file_digest(self.handles[-1]) != self.pointer["generationManifestSha256"]:
            raise BasicSourceIntegrityError("Basic selected MSS manifest changed before original file custody")
        self.header_admission = _Admission(self.policy)
        self.header_admission.reserve(_safe_bytes(16 * header_bytes + _CHUNK), "Basic actual selected tensor-header inventories")
        _require_admission(self.header_admission, self.policy, database=True)
        self.require()
        self.core_reader = BoundedTensorFile(self.handles[1][0], chunk_bytes=_CHUNK)
        self.require()
        self.plastic_reader = BoundedTensorFile(self.handles[2][0], chunk_bytes=_CHUNK)
        self.require()
        self.optimizer_reader = BoundedTensorFile(self.handles[3][0], chunk_bytes=_CHUNK)
        from .offload import _encode_safe_tree
        if (self.optimizer_reader.specs
                or self.generation.get("optimizerStructure") != _encode_safe_tree({"state": {}, "param_groups": []}, {})):
            raise ValueError("Basic selected MSS cannot contain floating masters or dense optimizer state")
        self._check_specs()
        self.reader_stamps = tuple((reader, reader.path, reader.specs,
            tuple((name, spec.dtype, spec.shape, spec.offset, spec.byte_count) for name, spec in sorted(reader.specs.items())))
            for reader in (self.core_reader, self.plastic_reader, self.optimizer_reader))
        self.host_names = frozenset(set(self.plastic_reader.specs) & _HOST)
        self.host_specs = tuple((name, self.plastic_reader.specs[name].dtype,
            self.plastic_reader.specs[name].shape, self.plastic_reader.specs[name].byte_count) for name in sorted(self.host_names))
        self.host_admission = _Admission(self.policy)
        self.host_admission.reserve(_safe_bytes(2 * sum(item[3] for item in self.host_specs) + 2 * _CHUNK),
            "Basic actual restored CPU host activity and transfer scratch")
        _require_admission(self.host_admission, self.policy, database=True)
        self.plastic = _RestoredPlastic(self)
        from .basic_identity_transport import prepare_basic_identity_transport
        prepare_basic_identity_transport(self)
        _ORIGINS[self] = (self.storage_path, metadata, config, self.policy, self.store, self.plan,
            self.record, self.pointer, self.generation, self.thread, self.core_reader, self.plastic_reader, self.host_admission,
            self.buffer, tuple(self.handles), self.reader_stamps, self.host_names, self.host_specs, self.declarations, self.routers,
            self.metadata_seal, self.metadata_bound, self.generation_seal, self.generation_bound, self.source_id,
            self.admission.lease, self.header_admission.lease, self.host_admission.lease, self.host_values, self.config_seal)
        self.require()

    def _parse_owners(self):
        from .basic_native_factory import BasicMatrixDeclaration, _declarations
        from .basic_router_layout import parse_router_view, router_block_recipe
        from .basic_substrate import parse_basic_substrate_record
        from .basic_brain_growth_layout import parse_basic_brain_growth, parse_basic_growth_entries
        if type(self.record["routerViews"]) is not list:
            raise ValueError("Basic full restore omits its original router topology")
        self.routers = tuple(parse_router_view(value) for value in self.record["routerViews"])
        expected = tuple(request.declaration for request in self.plan.requests if request.kind == "router")
        if tuple(item[0] for item in self.routers) != expected:
            raise ValueError("Basic saved router topology differs from the original born six-root recipe")
        dynamic = tuple(BasicMatrixDeclaration(recipe.qualified_name, recipe.layout, recipe.shared_scale)
            for declaration, keys in self.routers for recipe in (router_block_recipe(declaration, key) for key in keys))
        memory = parse_basic_substrate_record(self.record["memory"])
        if (self.record["memory"]["dimensions"] != self.plan.config.vsa_dim
                or self.record["memory"]["seed"] != self.plan.seed):
            raise ValueError("Basic saved plain memory changed its original born geometry/seed")
        self.growth_entries = parse_basic_growth_entries(self.record.get("growth"), self.plan)
        self.growth_declarations = parse_basic_brain_growth(self.record.get("growth"), self.plan)
        growth = self.record.get("growth")
        layers = dict(self.plan.shape)["layers"] if growth is None else growth["layers"]
        experts = 0 if growth is None else growth["experts"]
        if (type(self.config.n_layers) is not int or self.config.n_layers != layers
                or type(self.metadata.get("expert_count")) is not int or self.metadata["expert_count"] != experts):
            raise ValueError("Basic saved current configuration does not close its actual original append frontiers")
        self.declarations = _declarations((*self.plan.owner_declarations, *self.growth_declarations, *dynamic, *memory))
        head = self.record["learningHead"]
        expected_names = {declaration.qualified_name for declaration, _scale in self.declarations}
        if (type(head) is not dict or set(head) != {"format", "version", "sourceId", "sequence", "rngSha256", "owners"}
                or head["format"] != "omni-basic-learning-head" or type(head["version"]) is not int or head["version"] != 1
                or head["sourceId"] != self.source_id or type(head["sequence"]) is not int or not 0 <= head["sequence"] < 1 << 53
                or not _sha(head["rngSha256"]) or type(head["owners"]) is not list or len(head["owners"]) != len(expected_names)):
            raise ValueError("Basic full restore has another closed original learning head")
        self.head_by_name = {}
        for item in head["owners"]:
            name = item.get("name") if type(item) is dict else None
            if (type(item) is not dict or set(item) != {"name", "epoch", "streams"} or name not in expected_names
                    or name in self.head_by_name or type(item["epoch"]) is not int or not 0 <= item["epoch"] < 1 << 53
                    or type(item["streams"]) is not dict or not all(_sha(value) for value in item["streams"].values())):
                raise ValueError("Basic saved head changed an actual declared canonical owner")
            self.head_by_name[name] = item

    def _check_specs(self):
        expected = set(self.controls)
        for declaration, _scale in self.declarations:
            streams = {"_basic_codes": declaration.layout.weights.code_bytes,
                "_basic_scales_le": declaration.layout.weights.scale_bytes}
            if declaration.layout.bias_stream is not None:
                streams.update(_basic_bias_codes=declaration.layout.bias_stream.code_bytes,
                    _basic_bias_scales_le=declaration.layout.bias_stream.scale_bytes)
            if set(self.head_by_name[declaration.qualified_name]["streams"]) != set(streams):
                raise ValueError("Basic saved head is not the exact canonical byte-stream closure")
            for key, count in streams.items():
                name = declaration.qualified_name + "." + key
                spec = self.core_reader.specs.get(name)
                if spec is None or spec.dtype != torch.uint8 or spec.shape != (count,):
                    raise ValueError("Basic actual selected canonical source changed its plain byte layout")
                expected.add(name)
        if set(self.core_reader.specs) != expected:
            raise ValueError("Basic selected core has an undeclared/missing learned/control field")
        for name, (dtype, shape, amount, _digest) in self.controls.items():
            spec = self.core_reader.specs[name]
            if (spec.dtype, spec.shape, spec.byte_count) != (dtype, shape, amount):
                raise ValueError("Basic selected control field differs from its exact saved DATA description")
        if set(self.plastic_reader.specs) != set(self.activity) | {_RNG} | (set(self.plastic_reader.specs) & _HOST):
            raise ValueError("Basic selected plasticity contains unknown activity/legacy RNG/strength fields")
        for name, (dtype, shape, amount, _digest) in self.activity.items():
            spec = self.plastic_reader.specs.get(name)
            if spec is None or (spec.dtype, spec.shape, spec.byte_count) != (dtype, shape, amount):
                raise ValueError("Basic selected activity differs from its exact original DATA description")
        rng = self.plastic_reader.specs.get(_RNG)
        if rng is None or rng.dtype != torch.uint8 or len(rng.shape) != 1 or not 1 <= rng.byte_count <= _CHUNK:
            raise ValueError("Basic private CPU generator has another actual saved source extent")
        liquid = self.plastic_reader.specs.get("state.liquid")
        if liquid is None or liquid.dtype != torch.float32 or liquid.shape != (1, self.plan.config.idea_dim):
            raise ValueError("Basic saved external liquid activity differs from its original born width")

    def _file_digest(self, record):
        path, handle, identity, _expected = record
        if _identity(os.fstat(handle.fileno())) != identity or _identity(path.stat(follow_symlinks=False)) != identity:
            raise BasicSourceIntegrityError("Basic original selected source identity changed")
        digest, count = hashlib.sha256(), 0
        handle.seek(0)
        while True:
            take = handle.readinto(self.buffer)
            if not take: break
            count += take
            if count > identity[3]: raise BasicSourceIntegrityError("Basic immutable selected source grew")
            digest.update(memoryview(self.buffer)[:take])
        if count != identity[3] or _identity(os.fstat(handle.fileno())) != identity or _identity(path.stat(follow_symlinks=False)) != identity:
            raise BasicSourceIntegrityError("Basic immutable selected source changed during bounded verification")
        return digest.hexdigest()

    def require(self):
        if (type(self) is not BasicBrainRestoreSource or self not in _SOURCES or self.closed
                or self in _CLOSING or self.thread != threading.get_ident()):
            raise TypeError("Basic full restore lost its actual original selected-file source")
        original = _ORIGINS.get(self)
        if original is not None and (self.storage_path is not original[0] or self.metadata is not original[1]
                or self.config is not original[2] or self.policy is not original[3] or self.store is not original[4]
                or self.plan is not original[5] or self.record is not original[6] or self.pointer is not original[7]
                or self.generation is not original[8] or self.core_reader is not original[10]
                or self.plastic_reader is not original[11] or self.host_admission is not original[12]
                or self.buffer is not original[13] or tuple(self.handles) != original[14]
                or self.reader_stamps is not original[15] or self.host_names is not original[16]
                or self.host_specs is not original[17] or self.declarations is not original[18]
                or self.routers is not original[19] or self.metadata_seal != original[20]
                or self.metadata_bound != original[21] or self.generation_seal != original[22]
                or self.generation_bound != original[23] or self.source_id != original[24]
                or len(self.buffer) != _CHUNK or self.host_values is not original[28] or self.config_seal != original[29]):
            raise BasicSourceIntegrityError("Basic saved source lost an actual original file/policy/plan binding")
        if original is not None:
            for admission, lease in zip((self.admission, self.header_admission, self.host_admission), original[25:28]):
                _require_admission(admission, self.policy, expected=lease)
        from .root_metadata_publication import _bound
        if (_bound(self.metadata) > self.metadata_bound
                or hashlib.sha256(_canonical(self.metadata)).digest() != self.metadata_seal):
            raise BasicSourceIntegrityError("Basic original selected Root metadata changed during restoration")
        if (self.source_id != self.metadata["brain_id"] or _bound(self.generation) > self.generation_bound
                or hashlib.sha256(_canonical(self.generation)).digest() != self.generation_seal
                or self.activity != _records(self.record["activity"]) or self.controls != _records(self.record["controls"])
                or self.head_by_name != {item["name"]: item for item in self.record["learningHead"]["owners"]}):
            raise BasicSourceIntegrityError("Basic actual selected MSS/derived tensor inventory changed")
        read_only = _READ_ONLY_SOURCES.get(self)
        if read_only is not None:
            parent, domain, engine, policy = read_only
            brain, actual_domain = parent(), domain()
            from .basic_native_factory import basic_brain_binding
            from .basic_origin import require_basic_birth_source_identity
            if (brain is None or actual_domain is None or basic_brain_binding(actual_domain)[0] is not brain
                    or brain.resource_policy is not policy or self.policy is not policy
                    or self.engine_path != engine or self.domain is not None):
                raise BasicSourceIntegrityError("Basic origin read lost its actual parent/policy/readonly file root")
            if self.source_id != brain.brain_id:
                require_basic_birth_source_identity(brain, actual_domain, self.source_id, self.metadata.get("basicBirth"))
        for path, handle, identity, _sha_value in self.handles:
            if _identity(os.fstat(handle.fileno())) != identity or _identity(path.stat(follow_symlinks=False)) != identity:
                raise BasicSourceIntegrityError("Basic original selected Root/MSS name or file identity changed")
        for reader, path, specs, stamp in getattr(self, "reader_stamps", ()):
            if (reader.path is not path or reader.specs is not specs or reader.chunk_bytes != _CHUNK
                    or len(specs) != len(stamp)
                    or "copy_into" in reader.__dict__ or "tensor" in reader.__dict__
                    or tuple((name, spec.dtype, spec.shape, spec.offset, spec.byte_count)
                        for name, spec in sorted(specs.items())) != stamp):
                raise BasicSourceIntegrityError("Basic selected bounded reader changed its original method/path/extent closure")
        if self.domain is not None:
            if (self.domain._restore_guard is not self or self.domain.policy is not self.policy
                    or self.domain.pager is not self.pager or self.domain.source_id != self.source_id):
                raise BasicSourceIntegrityError("Basic deferred owner changed its original selected source")
            self.domain._require_exclusive_pager()
        return self

    def constructor_policy(self, brain, config):
        self.require()
        from .brain import AdaptiveBrain
        if (type(brain) is not AdaptiveBrain or self.brain not in (None, brain) or config is not self.config
                or brain.brain_id != self.source_id or brain.storage_path != self.storage_path
                or hashlib.sha256(_canonical(config.to_dict())).digest() != self.config_seal):
            raise TypeError("Basic deferred constructor is not the original selected saved Brain/config")
        self.brain = brain  # Strong original cleanup custody before domain quota.
        return self.policy

    def construct_for(self, brain):
        from .basic_native_factory import BasicNativeDomain
        self.require()
        if brain is not self.brain or brain.resource_policy is not self.policy or self.pager is not None:
            raise TypeError("Basic source cannot construct a replacement Brain/domain")
        self.pager = brain.core_pager
        domain = BasicNativeDomain.restore_brain_domain(self.policy, self.pager, self.plan,
            actual_brain=brain, restore_guard=self)
        brain.__dict__["_basic_native_domain"] = domain
        self.require()
        if self.growth_entries:
            from .basic_brain_growth import restore_basic_brain_growth
            restore_basic_brain_growth(domain, self)
            self.require()
        domain._construct_router_saved_blocks(self.declarations, self.routers)
        brain.memory = domain._construct_memory_saved_owners(self.record["memory"])
        brain.memory.growth_guard = brain._allow_substrate_growth
        for name, owner in domain._inventory():
            self.require()
            owner.load_bounded(self.core_reader, name + ".")
            self.require()
            actual = owner._digests()
            expected = self.head_by_name[name]
            if {key: digest.hex() for key, digest in actual} != expected["streams"]:
                raise BasicSourceIntegrityError("Basic restored canonical bytes differ from the original selected head")
            owner._canonical_state = expected["epoch"], actual
            owner._basic_restore_owner, owner._phase = domain, "domain-restore"
        from .basic_brain_factory import prepare_basic_brain_restore_controls
        controls = prepare_basic_brain_restore_controls(domain, self, self.core_reader)
        # Preserve the saved actual owner/head ordering; no JSON value creates
        # an owner, changes a layout or substitutes another module instance.
        ordered = tuple((item["name"], domain._owners[item["name"]]) for item in self.record["learningHead"]["owners"])
        domain._owners.clear(); domain._owners.update(ordered)
        self._restore_activity()
        from .nap_state import restore_nap_state
        restore_nap_state(brain, self.metadata.get("nap_state"))
        state = torch.empty(self.plastic_reader.specs[_RNG].shape, dtype=torch.uint8)
        self._copy(_RNG, state, self.plastic_reader)
        if hashlib.sha256(memoryview(state.numpy())).hexdigest() != self.record["learningHead"]["rngSha256"]:
            raise BasicSourceIntegrityError("Basic restored private generator differs from its original saved head")
        domain._generator.set_state(state)
        if not torch.equal(domain._rng_state(), state):
            raise BasicSourceIntegrityError("Basic private generator restoration failed actual readback")
        domain._expected_rng, domain._before_rng, domain._rng_ready = domain._rng_state(), domain._rng_state(), True
        head = self.record["learningHead"]
        domain._learning_head = ((0, None) if head["sequence"] == 0 else
            (head["sequence"], tuple((name, owner._canonical_state) for name, owner in domain._owners.items()), head["rngSha256"]))
        from .basic_router_activity import basic_router_state_view
        brain.router_state_pager = basic_router_state_view(domain, brain.router)
        self.pager.finish_load()
        self.require()
        for _name, owner in domain._inventory():
            if owner._phase != "domain-restore" or owner.__dict__.pop("_basic_restore_owner", None) is not domain:
                raise RuntimeError("Basic loaded owner lost its actual unpublished selected-source custody")
            owner._phase = "idle"
        domain._publish_ready()
        _LOADED.add(self)
        if set(controls) != set(self.controls):
            raise BasicSourceIntegrityError("Basic restore control publisher returned another actual inventory")
        return domain

    def _copy(self, name, value, reader):
        self.require()
        budget = (_windows_map_budget(reader.chunk_bytes, reader.specs[name].byte_count)
                  if type(reader) is BoundedTensorFile else 0)
        if budget:
            self._copy_with_windows_map(name, value, reader, budget)
        else:
            reader.copy_into(name, value, on_chunk=lambda *_args: self.require())
        self.require()
        digest = self.tensor_digest(reader, name)
        anchor = self.domain._children[0]
        if anchor._digest(value) != digest:
            raise BasicSourceIntegrityError("Basic restored tensor differs from its actual immutable selected role")
        self.require()

    def _copy_with_windows_map(self, name, value, reader, budget):
        from .basic_substrate import _Admission
        from .basic_tables import _reserve
        if self._windows_map_admission is not None:
            raise BasicSourceIntegrityError("Basic mapped checkpoint admission still awaits retirement")
        self._windows_map_admission = _Admission(self.policy)
        try:
            try:
                _reserve(self._windows_map_admission, budget, "Basic checkpoint mapped input window", optional_coalesced=True)
            except NeuralStateResourcePause:
                self._close_windows_map_admission()
            if self._windows_map_admission is None:
                reader.copy_into(name, value, on_chunk=lambda *_args: self.require())
            else:
                _require_admission(self._windows_map_admission, self.policy, database=True)
                reader.copy_into(name, value, on_chunk=lambda *_args: self.require(), _mapped_read=self._read_windows_map)
        except BaseException as operation:
            try:
                self._close_windows_map_admission()
            except BaseException as cleanup:
                operation.checkpoint_mapping_cleanup_error = cleanup
            raise
        else:
            self._close_windows_map_admission()

    def _read_windows_map(self, handle, view, offset, require_source):
        _require_admission(self._windows_map_admission, self.policy)
        return _windows_read_mapped_chunk(handle, view, offset, require_source)

    def _close_windows_map_admission(self):
        admission = getattr(self, "_windows_map_admission", None)
        if admission is not None:
            admission.close()
            self._windows_map_admission = None

    def tensor_digest(self, reader, name):
        self.require()
        if reader is not self.core_reader and reader is not self.plastic_reader:
            raise TypeError("Basic immutable tensor digest requires its actual selected original reader")
        role = self.handles[1 if reader is self.core_reader else 2]
        handle = role[1]; spec = reader.specs[name]
        handle.seek(spec.offset); digest = hashlib.sha256(); remaining = spec.byte_count
        while remaining:
            take = handle.readinto(memoryview(self.buffer)[:min(_CHUNK, remaining)])
            if not take: raise BasicSourceIntegrityError("Basic original selected tensor bytes were truncated")
            digest.update(memoryview(self.buffer)[:take]); remaining -= take
        self.require()
        return digest.digest()

    def _restore_activity(self):
        from .basic_router import router_state_tensors
        from .basic_router_activity import prepare_restored_router_activity
        from .basic_liquid import restore_cfc_activity
        from .basic_ltc import restore_ltc_activity
        from .basic_substrate import restore_basic_substrate_state, _Admission
        domain = self.domain
        prepare_restored_router_activity(domain, self.activity, self)
        router = router_state_tensors(domain)
        for name, value in router.items():
            if name not in self.activity:
                raise ValueError("Basic saved source omits an actual router activity field")
            self._copy(name, value, self.plastic_reader)
            if value.is_floating_point():
                flat = value.reshape(-1)
                for start in range(0, flat.numel(), 128):
                    if not bool(torch.isfinite(flat[start:start + 128]).all()):
                        raise ValueError("Basic saved router activity contains nonfinite values")
        for declaration, _keys in self.routers:
            prefix = "state.basic_router_activity." + declaration.module_name + "."
            ends, previous = router[prefix + "region_ends"], 0
            for index in range(ends.numel()):
                boundary = int(ends[index].item())
                if not previous < boundary <= declaration.neurons:
                    raise ValueError("Basic restored router regions are not an exact positive ordered partition")
                previous = boundary
            active = int(router[prefix + "active_prefix_neurons"].item())
            if previous != declaration.neurons or not 0 <= active <= declaration.neurons:
                raise ValueError("Basic restored router partition/active frontier exceeds its original population")
            if value.is_floating_point():
                flat = value.reshape(-1)
                for start in range(0, flat.numel(), 128):
                    if not bool(torch.isfinite(flat[start:start + 128]).all()):
                        raise BasicSourceIntegrityError("Basic restored CPU host activity contains nonfinite state")
        recurrent = set()
        for kind, prefix, restore in (("cfc", "basic.cfc_activity.", restore_cfc_activity),
                ("ltc", "basic.ltc_activity.", restore_ltc_activity)):
            records = []
            for request in self.plan.requests:
                if request.kind != kind: continue
                declaration = request.declaration; name = prefix + declaration.module_name
                if name not in self.activity: continue
                dtype, shape, _amount, digest = self.activity[name]
                if dtype != torch.float32 or len(shape) != 2 or shape[1] != declaration.hidden_size:
                    raise ValueError("Basic saved recurrent activity differs from its actual original view width")
                records.append((declaration, name, shape, digest)); recurrent.add(name)
            restore(domain, tuple(records), self.plastic_reader, self)
        memory_key = "basic.memory.structure"
        value = None
        if self.record["memory"]["topologyBytes"]:
            dtype, shape, amount, _digest = self.activity.get(memory_key, (None, None, None, None))
            if dtype != torch.uint8 or shape != (self.record["memory"]["topologyBytes"],):
                raise ValueError("Basic saved memory topology has another original U8 extent")
            admission = _Admission(self.policy); self.brain.memory._retired_metadata.append(admission)
            admission.reserve(_safe_bytes(amount + _CHUNK), "Basic selected plain memory topology transfer")
            self.require(); value = torch.empty(shape, dtype=torch.uint8); admission.value = value
            self._copy(memory_key, value, self.plastic_reader)
        restore_basic_substrate_state(domain, self.record["memory"], value, self)
        if value is not None:
            admission.value = None; value = None
            admission.close(); self.brain.memory._retired_metadata.remove(admission)
        expected = set(router) | recurrent | {"state.liquid"}
        if self.record["memory"]["topologyBytes"]: expected.add(memory_key)
        if set(self.activity) != expected:
            raise ValueError("Basic selected activity contains an unowned/non-native state field")

    def host_value(self, name):
        self.require()
        if name not in self.host_names:
            raise KeyError(name)
        value = self.host_values.get(name)
        if value is None:
            _require_admission(self.host_admission, self.policy, database=True)
            spec = self.plastic_reader.specs[name]
            value = torch.empty(spec.shape, dtype=spec.dtype, device="cpu")
            self.host_values[name] = value  # Own actual destination before copy callbacks.
            self._copy(name, value, self.plastic_reader)
            if self.host_values.get(name) is not value:
                raise BasicSourceIntegrityError("Basic admission changed an original host destination before its copy ACK")
            actual = _tensor_binding(value), self.domain._children[0]._digest(value)
            self.host_bindings[name] = actual
            _HOST_BINDINGS[self][name] = value, *actual
            self.plastic.destination_bytes_read += spec.byte_count
        original, binding, digest = _HOST_BINDINGS[self][name]
        if value is not original or _tensor_binding(value) != binding or self.domain._children[0]._digest(value) != digest:
            raise BasicSourceIntegrityError("Basic restored host activity changed before adoption")
        return value

    def _require_loaded(self, *, controls=None):
        self.require()
        if self not in _LOADED or self.domain is None or self.brain is None:
            raise TypeError("Basic restore source has not actually loaded its original owners")
        from .basic_native_state import basic_domain_state_record
        # Original constructor identity is checked separately by its private
        # plan. This compares every loaded canonical stream/epoch, persistent
        # control, private RNG, topology and recurrent activity by real readback.
        actual = basic_domain_state_record(self.domain)
        if "growth" not in self.record and "growth" in actual:
            from .basic_brain_growth_layout import empty_basic_brain_growth
            if actual["growth"] != empty_basic_brain_growth(self.plan):
                raise BasicSourceIntegrityError("A missing saved Basic growth history cannot adopt actual appended owners")
            actual.pop("growth")
        if actual != self.record:
            raise BasicSourceIntegrityError("Basic full loaded readback differs from the selected Root/MSS record")
        if controls is not None and set(controls) != set(self.controls):
            raise BasicSourceIntegrityError("Basic restore control publisher returned another actual inventory")
        for name in self.host_values: self.host_value(name)
        return self

    def finish_constructor(self, brain):
        self._require_loaded()
        if brain is not self.brain:
            raise TypeError("Basic restore constructor returned another actual Brain")
        from .basic_origin import restore_basic_birth
        restore_basic_birth(self.domain, self)
        from .basic_brain_factory import seal_basic_brain_restore
        seal_basic_brain_restore(self.domain, self)
        _CONSTRUCTED.add(self)

    def complete_load(self, brain):
        if self not in _CONSTRUCTED or brain is not self.brain:
            raise TypeError("Basic loader cannot finish before its actual restored constructor")
        self._require_loaded()
        from .basic_host_phase import retain_basic_restored_host_activity
        _HOST_TRANSFER_ATTEMPTS.add(self)  # Before a real publication/return ACK can be lost.
        retain_basic_restored_host_activity(self, brain, self.host_admission)
        domain = self.domain
        self.close()
        domain._restore_guard = None

    def close(self):
        if self.closed: return
        if self.thread != threading.get_ident():
            raise RuntimeError("Basic selected source cleanup requires its original thread")
        if self not in _CLOSING:
            transferred = False
            if self in _HOST_TRANSFER_ATTEMPTS:
                from .basic_host_phase import require_basic_restored_host_activity
                require_basic_restored_host_activity(self, self.brain, self.host_admission)
                transferred = True
            self._cleanup_host_admission = None if transferred else self.host_admission
            _CLOSING.add(self)  # Original cleanup-only continuation before fallible close ACKs.
        if self._cleanup_host_admission is not None:
            # Only this unpublished failed restore owns these destinations.
            # Clear them BEFORE the same real admission's cleanup ACK.
            if self.brain is not None:
                self.brain.liquid_state = None; self.brain.working_memory = []
                lifecycle = self.brain.__dict__.get("memory_lifecycle")
                if lifecycle is not None: lifecycle.afterimage_vectors = []
                for name in ("_starter_action_language_cache", "_starter_action_internal_cache", "_starter_action_target_cache"):
                    self.brain.__dict__[name] = None
            self.host_values.clear(); self.host_bindings.clear(); _HOST_BINDINGS[self].clear()
            self._cleanup_host_admission.close()
            self._cleanup_host_admission = None
        self._close_windows_map_admission()
        while self.handles:
            self.handles[-1][1].close(); self.handles.pop()
        self.buffer = None
        # No global weak-key value may retain this source through Brain ->
        # source after its real file/metadata custody retires. Host tensors
        # already belong to the actual admitted host, not this file actor.
        if self.brain is not None and self.brain.__dict__.get("_basic_restore_source") is self:
            self.brain.__dict__.pop("_basic_restore_source")
        self.host_values.clear(); self.host_bindings.clear()
        _HOST_BINDINGS.pop(self, None)
        self.metadata = self.record = self.generation = self.pointer = None
        self.core_reader = self.plastic_reader = self.plastic = None
        self.optimizer_reader = None
        self.reader_stamps = ()
        self.activity = self.controls = self.head_by_name = None
        from .basic_identity_transport import close_basic_identity_transport
        close_basic_identity_transport(self)
        if self.header_admission is not None: self.header_admission.close()
        if self.admission is not None: self.admission.close()
        self.closed = True; _CUSTODY.discard(self); _ORIGINS.pop(self, None)


def prepare_basic_brain_restore(storage_path, metadata, config):
    source = object.__new__(BasicBrainRestoreSource)
    try:
        BasicBrainRestoreSource.__init__(source, _KEY, storage_path, metadata, config)
        return source
    except BaseException as error:
        error.retirement_owner = source
        if source in _SOURCES:
            try: source.close()
            except BaseException as cleanup: error.basic_restore_cleanup_error = cleanup
        raise


def require_basic_brain_restore_guard(value, domain=None, *, bind_only=False):
    if (type(value) is not BasicBrainRestoreSource or value not in _SOURCES or value.closed
            or value in _READ_ONLY_SOURCES):
        raise TypeError("Basic full deferred restore lacks its actual private selected-file issuer")
    value.require()
    if domain is not None:
        from .basic_native_factory import BasicNativeDomain
        if (type(domain) is not BasicNativeDomain or value.domain not in (None, domain)
                or domain.policy is not value.policy or domain.pager is not value.pager
                or domain.source_id != value.source_id or domain._restore_guard is not value):
            raise TypeError("Basic full restored domain differs from its original source/policy/pager")
        value.domain = domain
    if not bind_only: value.require()
    return value


def require_basic_brain_restore_source(value, domain):
    require_basic_brain_restore_guard(value, domain)
    return value._require_loaded()


def require_basic_restore_constructor(value, brain_id, storage_path, config):
    require_basic_brain_restore_guard(value)
    if (value.source_id != str(brain_id) or value.storage_path != Path(storage_path).resolve()
            or value.config is not config):
        raise TypeError("Basic loading flag is not an actual original saved-source constructor")
    return value


def prepare_basic_origin_read(brain, engine):
    """Actual current parent issues only a historical/selected FILE read.

    This actor is explicitly rejected by ALL live constructor/restore guard
    routes. It creates no Brain, domain, generator or neural owner.
    """
    from .basic_learning import basic_domain_for_brain
    from .basic_brain_factory import basic_brain_plan_record
    from .basic_native_factory import basic_brain_binding
    from .whole_brain_catalog import InspectionScratch, read_owned_json
    from .config import OmniConfig
    domain = basic_domain_for_brain(brain)
    if domain is None: raise TypeError("Basic origin read needs its actual private current Brain")
    engine = Path(engine).resolve()
    root = brain.engine_path.resolve()
    if engine != root and (engine.parent != root or not (engine.name == "origin" or
            engine.name.startswith(".origin-") and engine.name.endswith(".next"))):
        raise ValueError("Basic origin read cannot select another storage/source tree")
    source = object.__new__(BasicBrainRestoreSource)
    _READ_ONLY_SOURCES[source] = weakref.ref(brain), weakref.ref(domain), engine, brain.resource_policy
    try:
        with InspectionScratch(brain.resource_policy.reserve_ram) as scratch:
            metadata, _sha_value = read_owned_json(engine, "brain.json", admit=scratch.admit)
            config = OmniConfig.from_dict(metadata["config"])
            BasicBrainRestoreSource.__init__(source, _KEY, brain.storage_path, metadata, config,
                _read_engine=engine, _read_policy=brain.resource_policy)
        parent_plan = basic_brain_binding(domain)[1]
        if basic_brain_plan_record(source.plan) != basic_brain_plan_record(parent_plan):
            raise BasicSourceIntegrityError("Basic historical origin differs from its actual original born factory recipe")
        source.require()
        return source
    except BaseException as error:
        if source in _SOURCES:
            try: source.close()
            except BaseException as cleanup:
                error.basic_origin_read_owner, error.basic_origin_read_cleanup = source, cleanup
        raise


__all__ = ["BasicBrainRestoreSource", "prepare_basic_brain_restore", "require_basic_brain_restore_guard",
    "require_basic_brain_restore_source", "require_basic_restore_constructor", "prepare_basic_origin_read"]
