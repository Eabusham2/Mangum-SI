"""Actual Basic owner catalog over the SAME existing Root MSS generation.

This is topology/inspection DATA, not a constructor, learner, restore token or
another weight store. Codes remain plain U8 radix3 and scales separate FP16LE
bytes. Plain-memory owners live under their actual seventh module namespace.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import struct
import threading
import weakref


BINDING_FORMAT = "omni-basic-native-mss-catalog-binding"
_KEY, _SCOPES = object(), weakref.WeakSet()
_FIELD = "_basic_whole_brain_catalog_read"
_MAX = (1 << 53) - 1
_ROLES = ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities")


def _read_at(fd, count, offset):
    # This is this Scope's independent readonly descriptor, never shared with
    # a decoder. lseek/read also works on Windows (which has no os.pread).
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, count)


def basic_catalog_data_digest(value):
    """Cross-language DATA digest; original JSON/code bytes are not rewritten.

    Numeric JSON lexemes such as8 and8.0 have the same parsed IEEE754 value.
    All exact safe numbers use F64LE framing, preserving negative zero. Other
    values retain their explicit type, UTF8 bytes and ordered array/object
    structure. Scratch is bounded per string; no transformed tree is built.
    """
    digest, active = hashlib.sha256(), set()
    def string(value):
        length = sum(len(value[start:start + 4096].encode("utf-8")) for start in range(0, len(value), 4096))
        digest.update(b"s" + str(length).encode("ascii") + b":")
        for start in range(0, len(value), 4096): digest.update(value[start:start + 4096].encode("utf-8"))
    def visit(item):
        kind = type(item)
        if item is None: digest.update(b"n"); return
        if kind is bool: digest.update(b"t" if item else b"f"); return
        if kind in (int, float):
            if kind is int and not -_MAX <= item <= _MAX or kind is float and not math.isfinite(item):
                raise ValueError("Basic catalog DATA has another exact JSON numeric extent")
            digest.update(b"d" + struct.pack("<d", item)); return
        if kind is str: string(item); return
        if kind not in (dict, list, tuple) or id(item) in active:
            raise ValueError("Basic catalog DATA must be closed noncyclic JSON")
        active.add(id(item))
        try:
            if kind is dict:
                if any(type(key) is not str for key in item): raise ValueError("Basic catalog DATA keys must be strings")
                digest.update(b"{" + str(len(item)).encode("ascii") + b":")
                for key in sorted(item): string(key); visit(item[key])
                digest.update(b"}")
            else:
                digest.update(b"[" + str(len(item)).encode("ascii") + b":")
                for child in item: visit(child)
                digest.update(b"]")
        finally: active.remove(id(item))
    visit(value)
    return digest.hexdigest()


def validate_basic_catalog_binding(value):
    from .whole_brain_catalog import _sha
    if (type(value) is not dict or set(value) != {"format", "version", "sourceId", "stateGeneration", "domainSha256"}
            or value["format"] != BINDING_FORMAT or type(value["version"]) is not int or value["version"] != 1
            or type(value["sourceId"]) is not str or not value["sourceId"] or "\0" in value["sourceId"]
            or not _sha(value["stateGeneration"]) or not _sha(value["domainSha256"])):
        raise ValueError("Basic catalog needs its closed actual unified-MSS source binding")
    return value


def _growth_data(record, constructor, head):
    """Structural saved DATA only; never manufacture the live born plan."""
    born = constructor.get("shape", {}).get("layers")
    if type(born) is not int or not 1 <= born <= _MAX: raise ValueError("Basic catalog lost its immutable born layer count")
    if record is None:
        original = {row["qualifiedName"] for row in constructor.get("owners", ())}
        if any(row["name"].startswith("decoder.") and row["name"] not in original for row in head.get("owners", ())):
            raise ValueError("missing Basic growth DATA cannot hide appended decoder owners")
        return
    if (type(record) is not dict or set(record) != {"format", "version", "bornLayers", "experts", "layers", "entries", "owners"}
            or record["format"] != "omni-basic-decoder-growth" or type(record["version"]) is not int or record["version"] not in (1, 2)
            or type(record["bornLayers"]) is not int or record["bornLayers"] != born
            or any(type(record[name]) is not int or not 0 <= record[name] <= _MAX for name in ("experts", "layers"))
            or record["layers"] < born or type(record["entries"]) is not list or type(record["owners"]) is not list
            or len(record["owners"]) != 4 * record["experts"] + 6 * (record["layers"] - born)
                + 3 * sum(type(item) is dict and item.get("kind") == "nap-expert" for item in record["entries"])
            or any(type(name) is not str or not name or "\0" in name for name in record["owners"])
            or len(set(record["owners"])) != len(record["owners"])):
        raise ValueError("Basic catalog growth has another closed original append DATA closure")
    frontiers = {"expert": 0, "depth": born}
    from .basic_brain_growth_layout import parse_basic_growth_entry, basic_nap_growth_layout
    entries = []
    for item in record["entries"]:
        entry = parse_basic_growth_entry(item); entries.append(entry)
        if entry.kind == "nap-expert":
            if entry.nap_memory[0] >= frontiers["depth"] or entry.nap_memory[3] > constructor["shape"]["dModel"]:
                raise ValueError("Basic catalog Nap growth exceeds its actual current FFN geometry")
            continue
        if entry.first != frontiers[entry.kind]:
            raise ValueError("Basic catalog growth skipped/replaced an original current frontier")
        frontiers[entry.kind] += entry.count
    basic_nap_growth_layout(entries)
    if record["version"] != (2 if any(entry.kind == "nap-expert" for entry in entries) else 1):
        raise ValueError("Basic catalog growth version does not identify its actual entry family")
    if frontiers != {"expert": record["experts"], "depth": record["layers"]}:
        raise ValueError("Basic catalog growth does not close its exact declared append frontiers")


def basic_source_binding(metadata):
    """Saved DATA only. The publisher separately requires the real domain."""
    if "basicNativeDomain" not in metadata: return None
    if type(metadata["basicNativeDomain"]) is dict and metadata["basicNativeDomain"].get("format") == "omni-basic-native-connected-domain-state":
        from .basic_connected_catalog import basic_connected_source_binding
        return basic_connected_source_binding(metadata)
    record, state = metadata["basicNativeDomain"], metadata.get("mutable_state")
    fields = {"format", "version", "sourceId", "constructor", "learningHead", "memory", "routerViews", "activity", "controls"}
    if type(record) is dict and "growth" in record: fields.add("growth")
    if (type(record) is not dict or set(record) != fields or record.get("format") != "omni-basic-native-domain-state"
            or type(record.get("version")) is not int or record["version"] != 1 or type(state) is not dict
            or type(record["constructor"]) is not dict or type(record["learningHead"]) is not dict
            or any(type(record[name]) is not list for name in ("routerViews", "activity", "controls"))
            or "growth" in record and type(record["growth"]) is not dict
            or type(record["memory"]) is not dict or record["memory"].get("format") != "omni-basic-substrate"
            or type(record["memory"].get("version")) is not int or record["memory"]["version"] != 1 or record["memory"].get("encoding") != "omni-basic-radix3-g128-f16"
            or record["memory"].get("groupTrits") != 128 or record["memory"].get("scaleType") != "F16"
            or metadata.get("substrate") != record["memory"]):
        raise ValueError("Basic catalog has no exact full-domain/plain-memory saved DATA")
    _growth_data(record.get("growth"), record["constructor"], record["learningHead"])
    return validate_basic_catalog_binding({"format": BINDING_FORMAT, "version": 1, "sourceId": record["sourceId"],
        "stateGeneration": state.get("activeGeneration"), "domainSha256": basic_catalog_data_digest(record)})


class _BasicCatalogRead:
    def __init__(self, key, brain, domain, metadata, registry, frame):
        from .basic_native_factory import basic_brain_binding
        from .basic_outer_fate import basic_outer_owner_for_domain
        if key is not _KEY or basic_brain_binding(domain)[0] is not brain:
            raise TypeError("Basic catalog requires its actual privately constructed Brain/domain")
        self.brain, self.domain, self.metadata, self.registry, self.frame = brain, domain, metadata, registry, frame
        self.thread, self.outer = threading.get_ident(), basic_outer_owner_for_domain(domain)
        self.snapshot = None if self.outer is None else self.outer.snapshot
        self.pins, self.claims, self.fence, self.owners, self.roots = [], [], None, (), None
        self.root_bindings = None
        self.seals, self.bindings, self.state_record, self.state_digest = None, None, None, None
        self.seen, self.closed, self.busy, self.prepared = set(), False, False, False
        self.pending_admission = None
        self.pointer = metadata.get("mutable_state")
        self.pointer_digest = basic_catalog_data_digest(self.pointer)
        self._origin = brain, domain, metadata, registry, frame, brain.resource_policy, brain.core_pager, brain.state_store
        _SCOPES.add(self)
        brain.__dict__[_FIELD] = self  # BEFORE any pin/admission/cleanup can fail.

    def _identity(self):
        from .brain import AdaptiveBrain
        from .basic_native_factory import basic_brain_binding, require_basic_domain
        if (self not in _SCOPES or self.closed or threading.get_ident() != self.thread
                or self.brain.__dict__.get(_FIELD) is not self or self._origin != (self.brain, self.domain, self.metadata,
                    self.registry, self.frame, self.brain.resource_policy, self.brain.core_pager, self.brain.state_store)
                or self.frame.f_code is not inspect.unwrap(AdaptiveBrain._save_checkpoint_impl).__code__
                or self.frame.f_locals.get("self") is not self.brain or self.frame.f_locals.get("basic_domain") is not self.domain
                or self.frame.f_locals.get("metadata") is not self.metadata
                or self.frame.f_locals.get("basic_native_domain") is not self.metadata.get("basicNativeDomain")
                or self.frame.f_locals.get("core") is not self.registry.get("core")
                or self.frame.f_locals.get("plasticity") is not self.registry.get("plasticity")
                or self.metadata.get("mutable_state") is not self.pointer or basic_catalog_data_digest(self.pointer) != self.pointer_digest
                or self.frame.f_locals.get("pointer") != self.pointer
                or basic_brain_binding(require_basic_domain(self.domain))[0] is not self.brain):
            raise ValueError("Basic catalog lost its actual lexical Save/registered-domain/source identity")

    def prepare(self):
        from .basic_packed_owner import _Fence, _tensor_binding
        from .basic_native_state import basic_domain_state_record
        from .basic_substrate import basic_substrate_for_domain, basic_substrate_module_root
        from .basic_native_factory import basic_brain_binding
        from .basic_brain_growth_layout import parse_basic_brain_growth
        self._identity(); self.domain.require_brain_coverage()
        self.owners = self.domain._inventory()
        self.state_record = self.metadata["basicNativeDomain"]
        parse_basic_brain_growth(self.state_record.get("growth"), basic_brain_binding(self.domain)[1])
        self.state_digest = basic_catalog_data_digest(self.state_record)
        if basic_catalog_data_digest(basic_domain_state_record(self.domain)) != self.state_digest:
            raise ValueError("Basic catalog metadata differs from its actual SAME saved domain")
        roots = self.brain._ternary_export_roots()
        if tuple(sorted(roots)) != tuple(sorted(_ROLES)) or any(roots[name] is not getattr(self.brain, name) for name in _ROLES):
            raise ValueError("Basic catalog omitted/replaced an actual six-role module root")
        memory = basic_substrate_for_domain(self.domain)
        if memory is not self.brain.memory: raise ValueError("Basic catalog cannot substitute another plain memory owner")
        self.roots = dict(roots, memory=basic_substrate_module_root(memory))
        self.root_bindings = tuple(self.roots.items())
        with self.domain.pager._lock, ExitStack() as locks:
            for _name, owner in self.owners: locks.enter_context(owner._claim_lock)
            for name, owner in self.owners:
                if self.snapshot is None:
                    if (owner._phase != "idle" or owner._active_source is not None or owner._active_update is not None
                            or owner._load_source is not None or owner._closing_call):
                        raise RuntimeError("fresh Basic catalog cannot replace an actual live owner operation")
                    owner._basic_catalog_read, owner._phase = self, "basic-catalog"
                    self.claims.append(owner)
                self.pins.append(self.domain.pager.pin_cpu_source(owner, expected_name=name, expected_policy=self.brain.resource_policy))
        tensors = tuple(value for _name, owner in self.owners for _key, value in owner._canonical())
        values = tuple(value for role in ("core", "plasticity") for value in self.registry[role].values())
        self.fence = _Fence(tensors + values)
        self.fence.enter()
        self.seals = tuple((owner, owner._canonical_state, owner._digests()) for _name, owner in self.owners)
        self.bindings = tuple((value, _tensor_binding(value)) for value in values)
        self.prepared = True
        self.require()

    def require(self):
        from .basic_packed_owner import _tensor_binding
        from .basic_native_state import basic_domain_state_record
        from .basic_outer_fate import require_basic_outer_owner
        self._identity()
        if not self.prepared: raise RuntimeError("Basic catalog source has not pinned its actual originals")
        if (tuple(self.roots.items()) != self.root_bindings or any(self.roots[name] is not getattr(self.brain, name) for name in _ROLES)
                or self.roots["memory"] is not self.brain.memory._module_root):
            raise ValueError("Basic catalog changed its original actual seven-root module aliases")
        if self.outer is not None:
            if require_basic_outer_owner(self.outer, self.domain).snapshot is not self.snapshot:
                raise ValueError("Basic catalog changed its genuine enclosing source snapshot")
        if self.snapshot is not None:
            self.snapshot._require_current(verify_bytes=True)
        elif any(owner._phase != "basic-catalog" or owner.__dict__.get("_basic_catalog_read") is not self for owner in self.claims):
            raise ValueError("Basic catalog callback changed its original private read phase")
        if tuple((name, id(owner)) for name, owner in self.domain._inventory()) != tuple((name, id(owner)) for name, owner in self.owners):
            raise ValueError("Basic catalog acquired/omitted an actual canonical owner")
        for pin in self.pins: pin.require()
        if any(owner._canonical_state is not state or owner._digests() != digest for owner, state, digest in self.seals):
            raise ValueError("Basic catalog original code/FP16LE bytes changed during admission")
        if any(_tensor_binding(value) != binding for value, binding in self.bindings):
            raise ValueError("Basic catalog original saved activity/control storage changed")
        if (self.metadata["basicNativeDomain"] is not self.state_record or basic_catalog_data_digest(self.state_record) != self.state_digest
                or basic_catalog_data_digest(basic_domain_state_record(self.domain)) != self.state_digest):
            raise ValueError("Basic catalog cannot rebaseline its original full-domain DATA")
        return self

    def _callback_guard(self):
        if self.snapshot is not None: return self.snapshot._activity_callback()
        host = None if self.outer is None else self.outer._host
        if host is not None: return host.cleanup_callback() if host.closed else host.callback()
        return nullcontext()

    def callback(self, method, *args):
        from .whole_brain_catalog import InspectionScratch
        scratch = getattr(method, "__self__", None)
        actual_admit = type(scratch) is InspectionScratch and getattr(method, "__func__", None) is InspectionScratch.admit
        if actual_admit and args[0] <= scratch.high_water:
            # The exact built-in method makes no callback in this branch.
            self._identity()
            return method(*args)
        self.require()
        if self.busy: raise RuntimeError("Basic catalog callbacks cannot recursively enter its publisher")
        if actual_admit:
            if self.pending_admission is not None: raise RuntimeError("Basic catalog retains an unresolved original RAM admission")
            self.pending_admission = {"bytes": args[0] - scratch.high_water, "label": args[1], "error": None, "lower": None,
                "scratch": scratch, "requested": args[0], "called": False, "returned": False}
        self.busy = True
        try:
            with self._callback_guard():
                if actual_admit: self.pending_admission["called"] = True
                result = method(*args)
                if actual_admit: self.pending_admission["returned"] = True
            if actual_admit: self.pending_admission = None  # Exact existing Scratch now owns its returned grant.
            return result
        except BaseException as error:
            if actual_admit:
                if not self.pending_admission["called"] or self.pending_admission["returned"]:
                    self.pending_admission = None  # No Scratch call, or its actual grant is already managed by Scratch.
                else:
                    self.pending_admission["error"] = error
                    self._resolve_admission()
            raise
        finally:
            self.busy = False
            self.require()

    def _resolve_admission(self):
        from .offload import ResourcePolicy, _PolicyResourceLease, NeuralStateResourcePause
        from .shared_resource_ledger import SharedAllocationLease, SharedResourceLedger, SharedQuotaPause
        from .whole_brain_catalog import InspectionScratch
        record = self.pending_admission
        if record is None or record["error"] is None or record["lower"] is not None: return
        policy, seen, admit_seen, trace = self._origin[5], False, False, record["error"].__traceback__
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is InspectionScratch.admit.__code__ and frame.f_locals.get("self") is record["scratch"]
                    and frame.f_locals.get("byte_count") == record["requested"] and frame.f_locals.get("label") == record["label"]):
                admit_seen = True
            if (frame.f_code is ResourcePolicy.reserve_ram.__code__ and frame.f_locals.get("self") is policy
                    and frame.f_locals.get("estimated_bytes") == record["bytes"] and frame.f_locals.get("operation") == record["label"]):
                seen = True
                lower = frame.f_locals.get("lease")
                if type(lower) is _PolicyResourceLease: lower = lower._lease
                if type(lower) is SharedAllocationLease and lower.kind == "ram" and lower.ledger is policy.shared_ledger:
                    record["lower"] = lower; return
                status = frame.f_locals.get("status")
                if (type(record["error"]) is NeuralStateResourcePause and "lease" not in frame.f_locals
                        and type(status) is dict and status == record["error"].status and status.get("memoryPressure") is True):
                    self.pending_admission = None; return  # Actual canonical pre-grant refusal.
            if admit_seen and frame.f_code is ExitStack.enter_context.__code__:
                value = frame.f_locals.get("cm")
                if type(value) is _PolicyResourceLease and value._lease.kind == "ram" and value._lease.ledger is policy.shared_ledger:
                    record["lower"] = value._lease; return
            trace = trace.tb_next
        cause = record["error"].__cause__
        trace = cause.__traceback__ if seen and type(cause) is SharedQuotaPause else None
        while trace is not None:
            frame = trace.tb_frame
            if (frame.f_code is SharedResourceLedger.reserve.__code__ and frame.f_locals.get("self") is policy.shared_ledger
                    and frame.f_locals.get("owner") == policy.shared_resource_owner_id and frame.f_locals.get("kind") == "ram"
                    and frame.f_locals.get("byte_count") == record["bytes"] and frame.f_locals.get("status") == cause.status):
                self.pending_admission = None; return
            trace = trace.tb_next

    def verify_saved_generation(self, admit, cancelled):
        """Exact persisted-role binding; no Tensor/model restoration or decode."""
        from .whole_brain_catalog import read_owned_json, check_cancel, _sha
        from .bounded_tensor_io import _DTYPES
        from .ultra_whole_brain_catalog import _owned_fd
        from .offload import _canonical_sha
        self.require()
        store = self.brain.state_store
        generation_id = self.pointer.get("activeGeneration")
        relative = self.pointer.get("generationManifest")
        if (not _sha(generation_id) or relative != "generations/" + generation_id + "/manifest.json"
                or Path(store.path).resolve() != (Path(self.brain.engine_path) / "state").resolve()
                or store.policy is not self.brain.resource_policy):
            raise ValueError("Basic catalog has another actual MSS generation/owner")
        generation, _raw_sha = read_owned_json(self.brain.engine_path, "state/" + relative, admit=admit,
            cancelled=cancelled, expected_sha=self.pointer.get("generationManifestSha256"))
        if (generation.get("format") != "omni-mutable-state" or type(generation.get("formatVersion")) is not int
                or generation["formatVersion"] != 1 or generation.get("brainId") != self.brain.brain_id
                or store.brain_id != self.brain.brain_id or generation.get("contentSha256") != generation_id
                or _canonical_sha({key: value for key, value in generation.items() if key != "contentSha256"}) != generation_id
                or basic_catalog_data_digest(generation.get("metadata", {}).get("basicNativeDomain")) != self.state_digest):
            raise ValueError("Basic catalog metadata differs from the SAME actual immutable MSS record")
        anchor = self.owners[0][1]
        for role in ("core", "plasticity"):
            descriptor = generation.get("roles", {}).get(role, {})
            sha = descriptor.get("sha256")
            if (not _sha(sha) or descriptor.get("path") != "blobs/" + sha + ".safetensors"
                    or type(descriptor.get("bytes")) is not int or descriptor["bytes"] < 8):
                raise ValueError("Basic catalog has another real MSS role/blob descriptor")
            path = "state/" + descriptor["path"]
            with _owned_fd(self.brain.engine_path, path, descriptor["bytes"]) as fd:
                prefix = _read_at(fd, 8, 0)
                if len(prefix) != 8: raise ValueError("Basic MSS role has a truncated actual header")
                header_bytes = struct.unpack("<Q", prefix)[0]
                if header_bytes > descriptor["bytes"] - 8 or header_bytes > 100_000_000:
                    raise ValueError("Basic MSS role header exceeds its immutable file/primary format limit")
                admit(header_bytes * 32 + 131072, "Basic actual MSS role header/inspection inventory")
                self.require()
                whole, offset = hashlib.sha256(), 0
                while offset < descriptor["bytes"]:
                    check_cancel(cancelled)
                    part = _read_at(fd, min(65536, descriptor["bytes"] - offset), offset)
                    if not part: raise ValueError("Basic MSS role was truncated during catalog binding")
                    whole.update(part); offset += len(part)
                if whole.hexdigest() != sha: raise ValueError("Basic catalog actual MSS role checksum changed")
                # Read the SAME pinned descriptor, never a named-file reopen
                # after admission. Its complete raw SHA above authenticates
                # this actual writer-produced header before JSON decoding.
                parts, offset = [], 8
                while offset < 8 + header_bytes:
                    part = _read_at(fd, min(65536, 8 + header_bytes - offset), offset)
                    if not part: raise ValueError("Basic MSS role header was truncated")
                    parts.append(part); offset += len(part)
                header = json.loads(b"".join(parts))
                if type(header) is not dict or set(header) - {"__metadata__"} != set(self.registry[role]):
                    raise ValueError("Basic catalog omitted or invented a SAME-MSS tensor key")
                intervals = []
                for name, tensor in self.registry[role].items():
                    spec = header[name]
                    if (type(spec) is not dict or set(spec) != {"dtype", "shape", "data_offsets"}
                            or _DTYPES.get(spec["dtype"]) != tensor.dtype or type(spec["shape"]) is not list
                            or any(type(value) is not int or value < 0 for value in spec["shape"])
                            or tuple(spec["shape"]) != tuple(tensor.shape) or type(spec["data_offsets"]) is not list
                            or len(spec["data_offsets"]) != 2 or any(type(value) is not int for value in spec["data_offsets"])):
                        raise ValueError("Basic catalog SAME saved tensor dtype/extent differs from actual owner/control")
                    first, last = spec["data_offsets"]
                    if not 0 <= first <= last <= descriptor["bytes"] - 8 - header_bytes or last - first != tensor.numel() * tensor.element_size():
                        raise ValueError("Basic catalog SAME saved tensor byte offsets differ")
                    intervals.append((first, last))
                    digest, offset, remaining = hashlib.sha256(), 8 + header_bytes + first, last - first
                    while remaining:
                        part = _read_at(fd, min(65536, remaining), offset)
                        if not part: raise ValueError("Basic MSS tensor was truncated during exact source binding")
                        digest.update(part); offset += len(part); remaining -= len(part)
                    if digest.digest() != anchor._digest(tensor):
                        raise ValueError("Basic catalog refuses a post-stage target rebaseline of actual code/scale/activity bytes")
                end = 0
                for first, last in sorted(intervals):
                    if first != end: raise ValueError("Basic MSS role has an overlapping/gapped source extent")
                    end = last
                if end != descriptor["bytes"] - 8 - header_bytes:
                    raise ValueError("Basic MSS role has undeclared trailing bytes")
            self.require()

    def packed_fields(self, module):
        from .basic_packed_owner import BasicPackedOwner
        from .basic_ternary_layout import BASIC_TERNARY_FORMAT
        if type(module) is not BasicPackedOwner: return []
        if not any(module is owner for _name, owner in self.owners): raise ValueError("catalog reached an unissued Basic owner")
        self.seen.add(id(module))
        layout = module.layout
        values = []
        for name, value in module._canonical():
            bias = name.startswith("_basic_bias_")
            spec = layout.bias_stream if bias else layout.weights
            values.append({"field": name, "shape": list(value.shape), "storageDtype": "U8",
                "encoding": BASIC_TERNARY_FORMAT, "part": "scales-f16le" if "scales" in name else "radix3-codes",
                "logicalShape": [layout.rows] if bias else [layout.rows, layout.columns],
                "logicalCount": spec.count, "groups": spec.groups, "codeBits": spec.code_bits,
                "codeBytes": spec.code_bytes, "scaleBytes": spec.scale_bytes})
        return values

    def finish_inventory(self):
        self.require()
        if self.seen != {id(owner) for _name, owner in self.owners}:
            raise ValueError("Basic catalog omitted actual canonical/plain-memory owners")

    def close(self):
        if self.closed: return
        if self.busy: raise RuntimeError("Basic catalog cannot close inside its quota callback")
        self._resolve_admission()
        if self.pending_admission is not None:
            lower = self.pending_admission["lower"]
            if lower is None: raise RuntimeError("Basic catalog retains its original unresolved pre-return RAM grant") from self.pending_admission["error"]
            with self._callback_guard(): lower.release()
            self.pending_admission = None  # Only AFTER the same actual lower cleanup RETURN ACK.
        if self.fence is not None: self.fence.close(); self.fence = None
        while self.pins: self.pins[0].close(); self.pins.pop(0)
        while self.claims:
            owner = self.claims[0]
            if owner.__dict__.get("_basic_catalog_read") is None and owner._phase == "idle":
                self.claims.pop(0); continue  # Only THIS privately recorded original cleanup receipt.
            if owner.__dict__.get("_basic_catalog_read") is not self or owner._phase != "basic-catalog":
                raise ValueError("Basic catalog cleanup cannot release another owner's phase")
            owner.__dict__.pop("_basic_catalog_read"); owner._phase = "idle"
            self.claims.pop(0)
        brain = self.brain
        if brain.__dict__.get(_FIELD) is self: brain.__dict__.pop(_FIELD)
        self.closed = True
        self.brain = self.domain = self.metadata = self.registry = self.frame = self.outer = self.snapshot = self.roots = None
        self.owners, self.seals, self.bindings, self.root_bindings, self.state_record, self.pointer, self._origin = (), None, None, None, None, None, None


def require_basic_catalog_read(value, brain, metadata):
    from .basic_connected_catalog import _ConnectedCatalogRead, require_basic_connected_catalog_read
    if type(value) is _ConnectedCatalogRead:
        return require_basic_connected_catalog_read(value, brain, metadata)
    if type(value) is not _BasicCatalogRead or value not in _SCOPES or value.brain is not brain or value.metadata is not metadata:
        raise TypeError("Basic catalog inventory needs the actual privately issued Save reader")
    return value.require()


def publish_basic_whole_brain_catalog(brain, metadata, engine_path, *, admit, reserve_disk, cancelled=None, tensor_registry=None):
    if type(metadata.get("basicNativeDomain")) is dict and metadata["basicNativeDomain"].get("format") == "omni-basic-native-connected-domain-state":
        from .basic_connected_catalog import publish_basic_connected_catalog
        return publish_basic_connected_catalog(brain, metadata, engine_path, admit=admit,
            reserve_disk=reserve_disk, cancelled=cancelled, tensor_registry=tensor_registry)
    from .basic_learning import basic_domain_for_brain
    from .whole_brain_catalog import publish_whole_brain_catalog
    domain = basic_domain_for_brain(brain)
    if domain is None or type(tensor_registry) is not dict or set(tensor_registry) != {"core", "plasticity"}:
        raise TypeError("Basic catalog needs its actual full Brain domain and SAME MSS role registries")
    frame = inspect.currentframe().f_back
    # The generic catalog entry is the only forwarding frame. It does not
    # grant anything; _identity verifies the real writer and actual objects.
    if frame.f_code is publish_whole_brain_catalog.__code__: frame = frame.f_back
    prior = brain.__dict__.get(_FIELD)
    if prior is not None:
        if type(prior) is not _BasicCatalogRead or prior not in _SCOPES or prior.brain is not brain:
            raise TypeError("Basic catalog has foreign retained cleanup custody")
        prior.close()
    scope = _BasicCatalogRead(_KEY, brain, domain, metadata, tensor_registry, frame)
    try:
        scope.prepare()
        guarded_admit = lambda size, label: scope.callback(admit, size, label)
        guarded_cancel = None if cancelled is None else lambda: scope.callback(cancelled)
        scope.verify_saved_generation(guarded_admit, guarded_cancel)
        return publish_whole_brain_catalog(brain, metadata, engine_path,
            admit=guarded_admit,
            reserve_disk=lambda size, label: scope.callback(reserve_disk, size, label),
            cancelled=guarded_cancel, tensor_registry=tensor_registry,
            _basic_scope=scope)
    except BaseException as error:
        error.retirement_owner = scope
        raise
    finally:
        scope.close()


def emit_basic_catalog_records(scope, brain, metadata, append, counts, database):
    """Closed extra7 records on the existing actual publisher continuation."""
    from .basic_connected_catalog import _ConnectedCatalogRead, emit_basic_connected_records
    if type(scope) is _ConnectedCatalogRead:
        return emit_basic_connected_records(scope, brain, metadata, append, counts, database)
    require_basic_catalog_read(scope, brain, metadata)  # Solo6 emitter stays unchanged.
