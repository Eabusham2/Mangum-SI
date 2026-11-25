"""Read-only Basic BrainMap views over the actual unified MSS/catalog.

There is no model construction or dense weight decode here. A selected contact
reads at most one 128-trit rank and its FP16LE shared scale at a time. Catalog
aliases, sparse endpoints and used tile rows retain their saved identities.
Neither a saved descriptor nor this reader can issue execution authority.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from contextlib import ExitStack, nullcontext
import datetime
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import time

from .basic_ternary_layout import BASIC_TERNARY_FORMAT, BasicTernarySpec, group_bit_span
from .basic_whole_brain_catalog import basic_source_binding, basic_catalog_data_digest
from .inspection_resources import current_inspection_resources
from .whole_brain_catalog import canonical, check_cancel, digest, validate_catalog_pointer, _sha

_STREAM_PROOFS = OrderedDict()  # bounded file-identity DATA cache, not model state
_CHUNK = 65536
_ITEMS = 256
_SIZES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "I32": 4, "I64": 8,
          "F16": 2, "BF16": 2, "F32": 4, "F64": 8}


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _count(value, default=0):
    value = default if value is None else value
    if type(value) is not int or not 0 <= value < 1 << 53:
        raise ValueError("invalid Basic inspection count")
    return value


def iter_basic_contact_values(spec, code_range, scale_range, first, count):
    """Pure bounded FILE/DATA decoding, not a saved/live Source issuer.

    The actual saved reader verifies its original streams before calling this
    routine. Plain byte/file callers can check the SAME arithmetic without
    constructing a Brain, catalog, MSS pointer or pretend authority object.
    """
    if type(spec) is not BasicTernarySpec: raise TypeError("Basic contact window needs its exact DATA layout")
    first, count = _count(first), _count(count)
    if first + count > spec.count: raise ValueError("Basic contact window exceeds exact logical extent")
    def read(reader, offset, size):
        raw = reader(offset, size)
        if type(raw) is not bytes or len(raw) != size: raise ValueError("Basic selected code/scale range was truncated")
        return raw
    if spec.code_bits % 8 and read(code_range, spec.code_bytes - 1, 1)[0] >> (spec.code_bits % 8):
        raise ValueError("Basic selected code stream has nonzero final padding")
    current, trits, scale = None, (), None
    for index in range(first, first + count):
        group = index // 128
        if group != current:
            span = group_bit_span(spec, group)
            raw = read(code_range, span.byte_start, span.byte_count)
            rank = int.from_bytes(raw, "little") >> span.bit_shift & ((1 << span.rank_bits) - 1)
            if rank >= 3 ** span.trits: raise ValueError("Basic selected group uses a reserved radix3 rank")
            values = []
            for _ in range(span.trits): rank, digit = divmod(rank, 3); values.append(digit - 1)
            trits, current = values, group
            scale = struct.unpack("<e", read(scale_range, group * 2, 2))[0]
            if not math.isfinite(scale) or scale <= 0: raise ValueError("Basic selected shared FP16 scale is not positive finite")
        yield index, trits[index % 128], scale


def basic_memory_used_addresses(vector_locations, synapses, vector_tiles, edge_tiles, *, vector_rows=64, edge_trits=128):
    """Pure saved DATA: logical used ordinals -> ORIGINAL physical slots.

    Sealed/imported/COW tiles can contain holes. Capacity and tile prefixes
    are never evidence that a row/contact exists. This function issues no
    file, model, Source, constructor, mutation or inspection authority.
    """
    if (type(vector_locations) is not list or type(synapses) is not list
            or any(type(value) is not int or not 0 <= value < 1 << 53 for value in (vector_tiles, edge_tiles))
            or type(vector_rows) is not int or vector_rows != 64 or type(edge_trits) is not int or edge_trits != 128
            or vector_tiles > len(vector_locations) or edge_tiles > len(synapses)):
        raise ValueError("Basic used-address DATA changed its actual tile recipe")
    vectors, contacts = [[] for _ in range(vector_tiles)], [[] for _ in range(edge_tiles)]
    rows_seen, lanes_seen, ids_seen, contact_ids = set(), set(), set(), set()
    for ordinal, item in enumerate(vector_locations):
        if (type(item) is not list or len(item) != 4 or type(item[0]) is not str or not item[0]
                or item[0] in ids_seen or any(type(value) is not int or value < 0 for value in item[1:])
                or item[1] >= vector_tiles or item[2] >= vector_rows or (item[1], item[2]) in rows_seen):
            raise ValueError("Basic original vector row is absent, duplicated or outside its physical tile")
        ids_seen.add(item[0]); rows_seen.add((item[1], item[2]))
        vectors[item[1]].append((item[2], ordinal, item[0]))
    for ordinal, item in enumerate(synapses):
        if (type(item) is not list or len(item) != 3 or type(item[0]) is not str or not item[0] or item[0] in contact_ids
                or type(item[1]) is not int or not 0 <= item[1] < edge_tiles * edge_trits or item[1] in lanes_seen):
            raise ValueError("Basic original contact lane is absent, duplicated or outside its physical tile")
        contact_ids.add(item[0]); lanes_seen.add(item[1])
        tile, offset = divmod(item[1], edge_trits)
        contacts[tile].append((offset, ordinal, item[0]))
    if any(not values for values in (*vectors, *contacts)):
        raise ValueError("Basic source has an allocated tile without an actual referenced slot")
    return {"vectors": tuple(tuple(sorted(values)) for values in vectors),
        "contacts": tuple(tuple(sorted(values)) for values in contacts)}


def basic_memory_tile_names(module_path, owners, vector_tiles, edge_tiles):
    """Exact raw-name aliases only; original U8 structural names stay intact."""
    if type(module_path) is not str or not (module_path == "memory" or module_path.endswith(".memory")):
        raise ValueError("Basic memory inspection has another actual current module path")
    prefix = None
    for role, plural, raw in (("vector", "vectors", vector_tiles), ("edge", "edges", edge_tiles)):
        actual = [owner["name"] for owner in owners if owner["role"] == role]
        if type(raw) is not list or len(raw) != len(actual): raise ValueError("Basic original/current tile counts differ")
        for index, name in enumerate(raw):
            if type(name) is not str: raise ValueError("Basic original memory tile lacks its exact name")
            before, marker, suffix = name.rpartition("." + plural + ".blocks.")
            if (not marker or suffix != str(index) or not re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", before)
                    or not (before == "memory" or before.endswith(".memory"))
                    or prefix is not None and prefix != before or actual[index] != module_path + "." + plural + ".blocks." + str(index)):
                raise ValueError("Basic memory lost its exact original-name/current-owner alias")
            prefix = before
    return "memory" if prefix is None else prefix


def iter_basic_mapped_contact_values(spec, code_range, scale_range, addresses):
    """Pure bounded group decode in exact selected PHYSICAL address order."""
    group, values = None, ()
    for index in addresses:
        if type(index) is not int or not 0 <= index < spec.count: raise ValueError("Basic selected physical address exceeds its original owner")
        current = index // 128
        if current != group:
            start = current * 128
            values = tuple(iter_basic_contact_values(spec, code_range, scale_range, start, min(128, spec.count - start)))
            group = current
        yield values[index % 128]


class _File:
    """One pinned no-follow source; header and payload use THIS descriptor."""
    def __init__(self, source, relative, expected_bytes=None):
        if type(relative) is not str or "\\" in relative or any(p in ("", ".", "..") for p in relative.split("/")):
            raise ValueError("unsafe Basic inspection source")
        self.source, self.path, self.fd = source, source.root / relative, None
        self.parents = []
        parent = source.root
        for part in relative.split("/")[:-1]:
            parent = parent / part
            info = parent.lstat()
            if not stat.S_ISDIR(info.st_mode) or parent.is_symlink():
                raise ValueError("Basic inspection ancestor is not an owned directory")
            self.parents.append((parent, (info.st_dev, info.st_ino)))
        before = self.path.lstat()
        if (not stat.S_ISREG(before.st_mode) or self.path.is_symlink()
                or expected_bytes is not None and before.st_size != expected_bytes):
            raise ValueError("Basic inspection source extent/type differs")
        self.signature = _identity(before)
        self.path.resolve().relative_to(source.root)
        self.fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try: self.require()
        except BaseException:
            self.close()
            raise

    def require(self):
        check_cancel(self.source.cancelled)
        if self.fd is None or _identity(os.fstat(self.fd)) != self.signature or _identity(self.path.lstat()) != self.signature:
            raise ValueError("Basic inspection file changed during the selected page")
        for path, identity in self.parents:
            current = path.lstat()
            if not stat.S_ISDIR(current.st_mode) or path.is_symlink() or (current.st_dev, current.st_ino) != identity:
                raise ValueError("Basic inspection source directory was replaced")
        self.path.resolve().relative_to(self.source.root)

    def read(self, offset, count):
        self.require()
        if type(offset) is not int or type(count) is not int or offset < 0 or not 0 <= count <= _CHUNK or offset + count > self.signature[2]:
            raise ValueError("Basic inspection read exceeds its exact bounded range")
        os.lseek(self.fd, offset, os.SEEK_SET)
        data = os.read(self.fd, count)
        if len(data) != count: raise ValueError("Basic inspection source was truncated")
        self.require()
        return data

    def json(self, expected_sha=None):
        size = self.signature[2]
        self.source.admit(size * 32 + _CHUNK, "Basic admitted immutable inspection JSON")
        chunks, sha = [], hashlib.sha256()
        for start in range(0, size, _CHUNK):
            part = self.read(start, min(_CHUNK, size - start)); chunks.append(part); sha.update(part)
        if expected_sha is not None and sha.hexdigest() != expected_sha:
            raise ValueError("Basic inspection JSON checksum differs")
        value = json.loads(b"".join(chunks))
        if type(value) is not dict: raise ValueError("Basic inspection JSON is not an object")
        self.source.held += size * 32
        return value, sha.hexdigest()

    def close(self):
        if self.fd is not None: os.close(self.fd); self.fd = None


class _SavedBasic:
    def __init__(self, engine, brain_id, metadata=None):
        self.root, self.brain_id = Path(engine).resolve(), brain_id
        self.raw_admit, self.cancelled = current_inspection_resources()
        if self.raw_admit is None: raise ValueError("Basic inspection requires actual entered inspection admission")
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode): raise ValueError("Basic inspection root is not a directory")
        self.root_id = info.st_dev, info.st_ino
        self.held, self.files, self.readers, self.modules, self.stack = 0, [], {}, [], ExitStack()
        self.expected_metadata = metadata

    def require(self):
        info = self.root.lstat()
        if not stat.S_ISDIR(info.st_mode) or (info.st_dev, info.st_ino) != self.root_id:
            raise ValueError("Basic inspection root was replaced")
        for value in self.files: value.require()

    def admit(self, size, label):
        self.require()
        self.raw_admit(self.held + _count(size) + 512 * 1024, label)
        self.require()  # callbacks cannot replace a selected source

    def file(self, relative, size=None):
        value = _File(self, relative, size)
        self.files.append(value)
        self.stack.callback(value.close)
        return value

    def __enter__(self):
        try:
            root_file = self.file("brain.json")
            if self.expected_metadata is not None:
                # The caller's already-decoded selector remains live too;
                # don't replace its admission with this second JSON tree.
                self.held += root_file.signature[2] * 32
            self.metadata, metadata_sha = root_file.json()
            if self.expected_metadata is not None and self.metadata != self.expected_metadata:
                raise ValueError("Basic inspection Root selector changed before opening")
            if self.metadata.get("brain_id") != self.brain_id:
                raise ValueError("Basic inspection belongs to another brain")
            self.binding = basic_source_binding(self.metadata)
            if self.binding is None: raise ValueError("Basic inspection has no saved Basic domain")
            self.record = self.metadata["basicNativeDomain"]
            self.connected = self.record.get("format") == "omni-basic-native-connected-domain-state"
            self.pointer = validate_catalog_pointer(self.metadata.get("whole_brain_catalog"), self.metadata)
            pointer = self.metadata["mutable_state"]
            generation_id = self.binding["stateGeneration"]
            if (pointer.get("generationManifest") != "generations/%s/manifest.json" % generation_id
                    or pointer.get("contentSha256") != generation_id or not _sha(pointer.get("generationManifestSha256"))):
                raise ValueError("Basic inspection generation selector differs")
            generation, _ = self.file("state/" + pointer["generationManifest"]).json(pointer["generationManifestSha256"])
            if (generation.get("format") != "omni-mutable-state" or type(generation.get("formatVersion")) is not int
                    or generation["formatVersion"] != 1 or generation.get("brainId") != self.brain_id
                    or generation.get("contentSha256") != generation_id
                    or digest({k: v for k, v in generation.items() if k != "contentSha256"}) != generation_id
                    or basic_catalog_data_digest(generation.get("metadata", {}).get("basicNativeDomain")) != self.binding["domainSha256"]):
                raise ValueError("Basic inspection Root/MSS full-domain binding differs")
            for role in ("core", "plasticity"):
                value = generation.get("roles", {}).get(role, {})
                sha, size = value.get("sha256"), value.get("bytes")
                if not _sha(sha) or type(size) is not int or size < 8 or value.get("path") != "blobs/%s.safetensors" % sha:
                    raise ValueError("Basic inspection has another MSS role descriptor")
                file = self.file("state/" + value["path"], size)
                self.readers[role] = file, self._header(file)
            self.head = {}
            for item in self.record["learningHead"].get("owners", ()):
                if type(item) is not dict or type(item.get("name")) is not str or item["name"] in self.head or type(item.get("streams")) is not dict:
                    raise ValueError("Basic inspection learning head is incomplete")
                self.head[item["name"]] = item
            self.memory_scopes = {"memory": {"descriptor": self.record["memory"], "structureKey": "basic.memory.structure"}}
            for item in self.record.get("regionalMemories", ()):
                path = item["modulePath"]
                if path in self.memory_scopes: raise ValueError("Basic inspected memories alias a current Root namespace")
                self.memory_scopes[path] = {"descriptor": item["descriptor"], "structureKey": item["structureKey"]}
            self.memory_owners = {}
            for path, scope in self.memory_scopes.items():
                counters = {"vector": 0, "edge": 0}
                for owner in scope["descriptor"]["owners"]:
                    if owner["name"] in self.memory_owners: raise ValueError("Basic inspected memory tiles alias a canonical owner")
                    role = owner["role"]; tile = counters[role]; counters[role] += 1
                    self.memory_owners[owner["name"]] = owner, path, tile
            self.structure, self.structures = None, {}
            from .whole_brain_catalog_index import catalog_index
            self.catalog = self.stack.enter_context(catalog_index(self.root, self.pointer["index"], admit=self.admit, cancelled=self.cancelled))
            self.catalog_owner_ids = {}
            self._inventory()
            self.revision = digest({"metadata": metadata_sha, "binding": self.binding, "index": self.pointer["index"]["sha256"]})
            self.require()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, kind, value, trace):
        try:
            if kind is None: self.require()
        finally: self.stack.close()

    def _header(self, file):
        length = struct.unpack("<Q", file.read(0, 8))[0]
        if length > 100_000_000 or length + 8 > file.signature[2]:
            raise ValueError("Basic safe-tensor header exceeds its actual format extent")
        self.admit(length * 32 + _CHUNK, "Basic immutable role header metadata")
        raw = b"".join(file.read(8 + start, min(_CHUNK, length - start)) for start in range(0, length, _CHUNK))
        header = json.loads(raw)
        if type(header) is not dict: raise ValueError("Basic MSS role header is not an object")
        result, spans = {}, []
        for key, value in header.items():
            if key == "__metadata__":
                if type(value) is not dict or any(type(a) is not str or type(b) is not str for a, b in value.items()):
                    raise ValueError("Basic MSS role metadata shape differs")
                continue
            if (type(value) is not dict or set(value) != {"dtype", "shape", "data_offsets"}
                    or value["dtype"] not in _SIZES or type(value["shape"]) is not list
                    or any(type(n) is not int or n < 0 for n in value["shape"])
                    or type(value["data_offsets"]) is not list or len(value["data_offsets"]) != 2
                    or any(type(n) is not int or n < 0 for n in value["data_offsets"])):
                raise ValueError("Basic MSS role has another tensor specification")
            first, end = value["data_offsets"]
            if end < first or end - first != math.prod(value["shape"]) * _SIZES[value["dtype"]] or end + 8 + length > file.signature[2]:
                raise ValueError("Basic MSS tensor extent differs")
            result[key] = dict(value, offset=8 + length + first, bytes=end - first)
            spans.append((first, end))
        previous = 0
        for first, end in sorted(spans):
            if first != previous: raise ValueError("Basic MSS role has overlapping or undeclared bytes")
            previous = end
        if previous != file.signature[2] - 8 - length: raise ValueError("Basic MSS role has trailing undeclared payload")
        self.held += length * 32
        return result

    def _inventory(self):
        from .whole_brain_catalog_index import catalog_index
        from .whole_brain_catalog import _address
        memory = self.memory_owners
        seen = set()
        with nullcontext(self.catalog) as index:
            rows = index.database.execute("SELECT id,shard,ordinal FROM records WHERE kind='inspection' ORDER BY id")
            # The index selects actual saved keys, not a guessed module prefix.
            for location in rows:
                self.require()
                binding = index.row(location)
                if binding.get("role") != "core" or not binding.get("field", "").endswith("radix3-codes"):
                    continue
                key = binding.get("tensorKey")
                if type(key) is not str or key != binding.get("moduleId") or "." not in key:
                    raise ValueError("Basic cortical code has no exact catalog tensor key")
                alias, field = key.rsplit(".", 1)
                if field not in ("_basic_codes", "_basic_bias_codes"): raise ValueError("Basic catalog codes use another canonical field")
                owner = index.get(binding["ownerId"])
                if owner is None or owner.get("kind") != "owner" or owner.get("sourceKind") != "basic-unified-mss":
                    raise ValueError("Basic cortical code has no actual saved owner")
                fields = {value["field"]: value for value in owner.get("packedFields", ())}
                code = fields.get(field)
                scales = field.replace("codes", "scales_le")
                scale = fields.get(scales)
                head = self.head.get(alias)
                if head is None:
                    head = self.head.get(owner.get("canonicalAlias"))
                if code is None or scale is None or head is None:
                    raise ValueError("Basic owner omitted its actual code/scale/head pair")
                shape = code.get("logicalShape")
                bias = field == "_basic_bias_codes"
                if (type(shape) is not list or len(shape) != (1 if bias else 2)
                        or any(type(n) is not int or n < 1 for n in shape)):
                    raise ValueError("Basic owner lacks exact logical geometry")
                rows_count, columns = (1, shape[0]) if bias else tuple(shape)
                spec = BasicTernarySpec(rows_count * columns)
                for value, part, size in ((code, "radix3-codes", spec.code_bytes), (scale, "scales-f16le", spec.scale_bytes)):
                    if (value.get("encoding") != BASIC_TERNARY_FORMAT or value.get("part") != part
                            or value.get("storageDtype") != "U8" or value.get("shape") != [size]
                            or value.get("logicalCount") != spec.count or value.get("groups") != spec.groups
                            or value.get("codeBits") != spec.code_bits or value.get("codeBytes") != spec.code_bytes
                            or value.get("scaleBytes") != spec.scale_bytes or value.get("logicalShape") != shape):
                        raise ValueError("Basic catalog code/scale geometry differs from exact radix3 layout")
                scale_key = alias + "." + scales
                for saved_key, expected in ((key, spec.code_bytes), (scale_key, spec.scale_bytes)):
                    saved = self.readers["core"][1].get(saved_key)
                    if saved is None or saved["dtype"] != "U8" or saved["shape"] != [expected] or saved["bytes"] != expected:
                        raise ValueError("Basic canonical field is absent from actual MSS storage")
                author = head["name"]
                self.catalog_owner_ids[author] = binding["ownerId"]
                if (author, field) in seen: continue  # same actual catalog owner alias
                seen.add((author, field))
                used_rows, used_columns = rows_count, columns
                memory_entry = memory.get(author)
                mem = None if memory_entry is None else memory_entry[0]
                extra = {}
                # These meanings come from the actual saved parent-view
                # registry, including appended depth. A suffix alone never
                # establishes an RMS/scalar/convolution role.
                separate_bias = False
                for suffix, classes, meaning in ((".scale_delta.owner", ("BasicRMSNorm",), "rms-gain-offset"),
                        (".levels.owner", ("BasicPackedScalar",), "scalar-digit"),
                        (".bias_values.owner", ("BasicPackedConv1d", "BasicPackedConv2d", "BasicPackedConv3d", "BasicPackedConvTranspose1d", "BasicPackedConvTranspose2d", "BasicPackedConvTranspose3d"), "bias")):
                    if not alias.endswith(suffix): continue
                    view_alias = alias[:-len(suffix)]
                    view = index.get(_address("alias", self.brain_id, view_alias))
                    view_owner = None if view is None else index.get(view.get("ownerId"))
                    if (view is None or view.get("kind") != "alias" or view.get("alias") != view_alias
                            or view_owner is None or view_owner.get("kind") != "owner" or view_owner.get("className") not in classes):
                        raise ValueError("Basic saved composite leaf lost its actual parent-view registry")
                    extra.update(parameterSemantics=meaning, registeredView=view_alias)
                    separate_bias = meaning == "bias"
                if mem is not None:
                    if bias or (mem["rows"], mem["columns"]) != (rows_count, columns):
                        raise ValueError("Basic plain-memory owner geometry differs")
                    _mem, memory_path, tile = memory_entry
                    data = self.memory_data(memory_path)
                    summary = self.memory_scopes[memory_path]["descriptor"]
                    extra = {"memoryModulePath": memory_path, "structureKey": self.memory_scopes[memory_path]["structureKey"],
                        "sourceGeneration": self.binding["stateGeneration"], "rowAddressing": "stored-used-address-order"}
                    if mem["role"] == "vector":
                        usage = data["_usage"]["vectors"][tile]
                        used_rows = len(usage)
                        extra.update(sourceKind="memory-vector", memoryTile=tile,
                            logicalRowStart=usage[0][1] if usage else 0, usedRowOffsets=[item[0] for item in usage],
                            logicalRowOrdinals=[item[1] for item in usage])
                    elif mem["role"] == "edge":
                        usage = data["_usage"]["contacts"][tile]
                        used_columns = len(usage)
                        extra.update(sourceKind="memory-contact", memoryTile=tile,
                            logicalContactStart=usage[0][1] if usage else 0, usedColumnOffsets=[item[0] for item in usage],
                            logicalContactOrdinals=[item[1] for item in usage])
                    else: raise ValueError("Basic plain memory has another owner role")
                public = {"id": key, "module": alias, "field": "bias" if bias or separate_bias else "weight", "role": "core",
                    "group": "memory" if mem else alias.split(".")[0], "rows": used_rows, "columns": used_columns,
                    "packedColumns": 0, "packedBytes": spec.code_bytes + spec.scale_bytes,
                    "codeBytes": spec.code_bytes, "scaleBytes": spec.scale_bytes, "allocatedRows": rows_count,
                    "allocatedColumns": columns, "allocatedLogicalParameters": spec.count,
                    "logicalShape": [columns] if bias or separate_bias else [used_rows, used_columns],
                    "logicalParameters": used_rows * used_columns, "encoding": BASIC_TERNARY_FORMAT,
                    "layout": "flat-c-order-radix3-g128-f16le", "storageKind": "basic-projection",
                    "shapeEvidence": "actual-registered-owner-and-same-MSS-code-scale-layout",
                    "activityOwner": author, "connectionStateBytes": 0, "structuralBytes": 0,
                    "activationObserved": False, "activation": None, **extra}
                self.admit(4096 + len(canonical(public)) * 12, "Basic logical cortical owner metadata")
                self.held += 4096 + len(canonical(public)) * 12
                self.modules.append({**public, "_spec": spec, "_columns": columns, "_scaleKey": scale_key,
                    "_head": head, "_field": field,
                    **({"_usage": usage, "_memory_path": memory_path} if mem is not None else {})})
        expected = {(name, field) for name, head in self.head.items() for field in head["streams"] if field.endswith("codes")}
        if seen != expected: raise ValueError("Basic cortical catalog omitted actual canonical/grown/plain-memory owners")
        self.modules.sort(key=lambda value: value["id"])

    def stream(self, role, key, first, count):
        file, specs = self.readers[role]
        value = specs.get(key)
        if value is None or first < 0 or count < 0 or first + count > value["bytes"]:
            raise ValueError("Basic selected stream range differs")
        return file.read(value["offset"] + first, count)

    def verify_stream(self, role, key, expected):
        if not _sha(expected): raise ValueError("Basic stream lacks its original raw-byte SHA")
        file, specs = self.readers[role]; value = specs[key]
        proof = (str(file.path), file.signature, value["offset"], value["bytes"], expected)
        self.require()
        if proof not in _STREAM_PROOFS:
            sha = hashlib.sha256()
            for start in range(0, value["bytes"], _CHUNK):
                sha.update(self.stream(role, key, start, min(_CHUNK, value["bytes"] - start)))
            if sha.hexdigest() != expected: raise ValueError("Basic selected canonical stream checksum differs")
            _STREAM_PROOFS[proof] = True
            while len(_STREAM_PROOFS) > 128: _STREAM_PROOFS.popitem(last=False)
        else: _STREAM_PROOFS.move_to_end(proof)
        self.require()

    def contacts(self, module, row, first, end):
        spec, field = module["_spec"], module["_field"]
        self.verify_stream("core", module["id"], module["_head"]["streams"].get(field))
        self.verify_stream("core", module["_scaleKey"], module["_head"]["streams"].get(field.replace("codes", "scales_le")))
        physical_row = module["_usage"][row][0] if module.get("sourceKind") == "memory-vector" else row
        columns = ([item[0] for item in module["_usage"][first:end]] if module.get("sourceKind") == "memory-contact"
            else range(first, end))
        addresses = (physical_row * module["_columns"] + column for column in columns)
        for column, (index, value, scale) in enumerate(iter_basic_mapped_contact_values(spec,
                lambda offset, size: self.stream("core", module["id"], offset, size),
                lambda offset, size: self.stream("core", module["_scaleKey"], offset, size), addresses), first):
            physical_column = index - physical_row * module["_columns"]
            yield {"row": row, "column": column, "value": value, "sharedScale": scale,
                "effectiveContribution": value * scale, "isRepeatedContact": False,
                **({"effectiveGain": 1. + value * scale} if module.get("parameterSemantics") == "rms-gain-offset" else {}),
                **({"physicalRow": physical_row, "physicalColumn": physical_column, "sourceOffset": index,
                    **({"physicalLane": module["memoryTile"] * 128 + physical_column} if module.get("sourceKind") == "memory-contact" else {})}
                    if module.get("sourceKind") in ("memory-vector", "memory-contact") else {}),
                "activationObserved": False, "activation": None}

    def endpoint_id(self, memory_path, original):
        if not self.connected: return original
        from .whole_brain_catalog import _address
        data = self.memory_data(memory_path); location = data["_locations"].get(original)
        if location is None: raise ValueError("Basic selected endpoint has no actual current memory row")
        scope = self.memory_scopes[memory_path]
        owners = [item for item in scope["descriptor"]["owners"] if item["role"] == "vector"]
        identifier = _address("owner", self.brain_id, memory_path + "/neurons/" + original)
        record = self.catalog.get(identifier)
        if (record is None or record.get("kind") != "owner" or record.get("canonicalAllocation") is not False
                or record.get("sourceKind") != "basic-unified-mss" or record.get("sourceGeneration") != self.binding["stateGeneration"]
                or record.get("originalId") != original or record.get("memoryModulePath") != memory_path
                or record.get("structureKey") != scope["structureKey"]
                or record.get("storageOwnerId") != self.catalog_owner_ids.get(owners[location[1]]["name"])
                or record.get("logicalStart") != location[2] * scope["descriptor"]["dimensions"]
                or record.get("logicalCount") != scope["descriptor"]["dimensions"]):
            raise ValueError("Basic current memory endpoint lost its actual SAME catalog owner binding")
        return identifier

    def contact_id(self, memory_path, original, lane, source, target, plain):
        if not self.connected: return original
        from .whole_brain_catalog import _address
        scope = self.memory_scopes[memory_path]
        owners = [item for item in scope["descriptor"]["owners"] if item["role"] == "edge"]
        tile, offset = divmod(lane, 128)
        identifier = _address("bridge", self.brain_id, ["basic-memory-contact", memory_path, original])
        record = self.catalog.get(identifier)
        if (record is None or record.get("kind") != "bridge" or record.get("exchange") != "basic-memory-contact"
                or record.get("sourceKind") != "basic-unified-mss" or record.get("sourceGeneration") != self.binding["stateGeneration"]
                or record.get("originalId") != original or record.get("memoryModulePath") != memory_path
                or record.get("structureKey") != scope["structureKey"] or record.get("plainTrit") != plain
                or record.get("sourceRegionId") != self.endpoint_id(memory_path, source)
                or record.get("targetRegionId") != self.endpoint_id(memory_path, target)
                or record.get("ownerId") != self.catalog_owner_ids.get(owners[tile]["name"])
                or record.get("logicalStart") != offset or record.get("logicalCount") != 1):
            raise ValueError("Basic selected contact lost its actual current catalog/MSS binding")
        return identifier

    def memory_data(self, memory_path="memory"):
        if memory_path in self.structures: return self.structures[memory_path]
        scope = self.memory_scopes.get(memory_path)
        if scope is None: raise ValueError("Basic selected memory is outside its actual current Root MSS")
        summary = scope["descriptor"]
        descriptors = [value for value in self.record["activity"] if value.get("key") == scope["structureKey"]]
        if not descriptors:
            if any(summary.get(key) for key in ("neuronVectorRows", "assemblyAliases", "synapseCount", "topologyBytes")):
                raise ValueError("Basic used sparse memory lacks its exact structural DATA stream")
            data = {"neurons": {}, "assemblies": [], "vectorLocations": [], "assemblyAliases": [], "synapses": [],
                "vectorTiles": [], "edgeTiles": [], "activeNeuronIds": [], "recalledAssemblyIds": [], "eligibleSynapseIds": [],
                "legacyRawActive": False, "_locations": {}, "_lanes": {}, "_assemblies": {}, "stateRevision": 0}
            if summary.get("owners"): raise ValueError("Basic empty topology cannot hide allocated current memory owners")
            data["_usage"] = basic_memory_used_addresses([], [], 0, 0)
            self.structures[memory_path] = data
            if memory_path == "memory": self.structure = data
            return data
        if len(descriptors) != 1: raise ValueError("Basic sparse memory structural DATA is ambiguous")
        descriptor = descriptors[0]; key = descriptor["key"]
        stored = self.readers["plasticity"][1].get(key)
        if (stored is None or stored["dtype"] != "U8" or descriptor.get("dtype") != "torch.uint8"
                or stored["shape"] != descriptor.get("shape") or stored["bytes"] != descriptor.get("bytes")
                or stored["bytes"] != summary.get("topologyBytes")):
            raise ValueError("Basic sparse memory structural extent differs")
        self.admit(stored["bytes"] * 32 + _CHUNK, "Basic original sparse topology/endpoint metadata")
        self.verify_stream("plasticity", key, descriptor.get("sha256"))
        encoded = b"".join(self.stream("plasticity", key, start, min(_CHUNK, stored["bytes"] - start))
            for start in range(0, stored["bytes"], _CHUNK))
        data = json.loads(encoded)
        if (type(data) is not dict or data.get("format") != "omni-basic-substrate" or type(data.get("version")) is not int or data["version"] != 1
                or data.get("dimensions") != summary["dimensions"] or data.get("seed") != summary["seed"]
                or type(data.get("neurons")) is not dict
                or any(type(data.get(field)) is not list for field in ("assemblies", "vectorLocations", "assemblyAliases", "synapses", "vectorTiles", "edgeTiles"))
                or len(data["vectorLocations"]) != summary["neuronVectorRows"]
                or len(data["synapses"]) != summary["synapseCount"] or len(data["assemblyAliases"]) != summary["assemblyAliases"]):
            raise ValueError("Basic sparse structural DATA does not close its actual used inventory")
        data["_raw_namespace"] = basic_memory_tile_names(memory_path, summary["owners"], data["vectorTiles"], data["edgeTiles"])
        sealed = []
        for field, tiles in (("sealedVectorTiles", data["vectorTiles"]), ("sealedEdgeTiles", data["edgeTiles"])):
            values = data.get(field, [])
            if (type(values) is not list or any(type(value) is not int or not 0 <= value < len(tiles) for value in values)
                    or values != sorted(set(values))):
                raise ValueError("Basic imported tile availability differs from actual bounded source DATA")
            sealed.append(set(values))
        locations, lanes = {}, {}
        for position, item in enumerate(data["vectorLocations"]):
            if (type(item) is not list or len(item) != 4 or type(item[0]) is not str or item[0] in locations
                    or any(type(n) is not int or n < 0 for n in item[1:]) or item[1] >= len(data["vectorTiles"])
                    or item[2] >= summary["vectorTileRows"]):
                raise ValueError("Basic sparse vector location differs")
            locations[item[0]] = item
        if set(data["neurons"]) != set(locations) or any(type(value) is not dict or value.get("id") != key or value.get("neuron_id") != key
                for key, value in data["neurons"].items()):
            raise ValueError("Basic sparse neurons do not match actual used vector identities")
        for position, item in enumerate(data["synapses"]):
            if (type(item) is not list or len(item) != 3 or type(item[0]) is not str or type(item[1]) is not int
                    or not 0 <= item[1] < len(data["edgeTiles"]) * summary["edgeTileTrits"] or item[1] in lanes or type(item[2]) is not dict
                    or set(item[2]) != {"id", "source_id", "target_id", "kind", "uses", "last_updated_at"}
                    or item[2].get("id") != item[0] or any(type(item[2].get(k)) is not str for k in ("source_id", "target_id"))):
                raise ValueError("Basic sparse contact lane/endpoint identity differs")
            if any(item[2][k] not in data["neurons"] for k in ("source_id", "target_id")):
                raise ValueError("Basic sparse contact lacks its actual neuron endpoint")
            lanes[item[1]] = item
        if len({(item[1], item[2]) for item in locations.values()}) != len(locations):
            raise ValueError("Basic sparse vector aliases must use their separate assembly alias records")
        if ({item[1] for item in locations.values()} != set(range(len(data["vectorTiles"])))
                or {lane // summary["edgeTileTrits"] for lane in lanes} != set(range(len(data["edgeTiles"])))):
            raise ValueError("Basic sparse source has unreferenced actual tile capacity")
        data["_usage"] = basic_memory_used_addresses(data["vectorLocations"], data["synapses"],
            len(data["vectorTiles"]), len(data["edgeTiles"]), vector_rows=summary["vectorTileRows"], edge_trits=summary["edgeTileTrits"])
        for tile, rows in enumerate(data["_usage"]["vectors"]):
            if tile not in sealed[0] and [row[0] for row in rows] != list(range(len(rows))):
                raise ValueError("Basic ordinary tile has an unexplained row hole")
        for tile, contacts in enumerate(data["_usage"]["contacts"]):
            if tile not in sealed[1] and [contact[0] for contact in contacts] != list(range(len(contacts))):
                raise ValueError("Basic ordinary edge tile has an unexplained contact hole")
        assemblies = {}
        for item in data["assemblies"]:
            if (type(item) is not dict or type(item.get("id")) is not str or item["id"] in assemblies
                    or item["id"] not in locations or type(item.get("neuron_ids")) is not list
                    or any(key not in locations for key in item["neuron_ids"])):
                raise ValueError("Basic assembly lost its original shared vector/member identities")
            assemblies[item["id"]] = item
        if len(set(data["assemblyAliases"])) != len(data["assemblyAliases"]) or set(assemblies) != set(data["assemblyAliases"]):
            raise ValueError("Basic assembly aliases differ from actual stored assembly records")
        for item in assemblies.values():
            if any(key not in assemblies for key in item.get("child_assembly_ids", ())):
                raise ValueError("Basic assembly has an absent original child endpoint")
        data["_locations"], data["_lanes"] = locations, lanes
        data["_assemblies"] = assemblies
        self.structures[memory_path] = data
        if memory_path == "memory": self.structure = data
        self.held += stored["bytes"] * 32
        return data


def _public(value):
    return {key: item for key, item in value.items() if not key.startswith("_")}


def _page_cursor(query, binding):
    offset = _count(query.get("offset"))
    if query.get("cursor"):
        try: decoded = json.loads(base64.urlsafe_b64decode(query["cursor"]))
        except (ValueError, TypeError): raise ValueError("invalid Basic inspection cursor")
        if type(decoded) is not dict or any(decoded.get(key) != item for key, item in binding.items()):
            raise ValueError("Basic inspection committed source/query changed")
        offset = _count(decoded.get("offset"))
    return offset


def _response(source, result):
    # Same existing RPC metadata viewport, not a model-size/graph-depth cap.
    from .whole_brain_inspection import _stream_json_size
    size = _stream_json_size(result)
    if size > 16 * 1024 * 1024:
        raise ValueError("Basic inspection response needs a narrower selected viewport")
    source.admit(size * 8 + _CHUNK, "Basic retained exact inspection response metadata")
    return result


def _number(value, default=0.):
    if type(value) not in (int, float) or not math.isfinite(value): return default
    return float(value)


def _timestamp(value):
    if value is None or type(value) is str: return value
    if type(value) not in (int, float) or not math.isfinite(value): raise ValueError("Basic sparse timestamp differs")
    return datetime.datetime.fromtimestamp(value, datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _neuron(data, key):
    raw = data["neurons"].get(key)
    if raw is None: raise ValueError("Basic inspected relationship has no actual neuron endpoint")
    active = data.get("legacyRawActive") is True or key in data.get("activeNeuronIds", ())
    return {"id": key, "label": str(raw.get("label", "")), "region": str(raw.get("region", "semantic")),
        "activation": _number(raw.get("activation")) if active else 0., "importance": _number(raw.get("importance")),
        "uncertainty": _number(raw.get("uncertainty"), .5), "exposures": _count(raw.get("exposures")),
        "createdAt": _timestamp(raw.get("created_at")), "lastActivatedAt": _timestamp(raw.get("last_activated_at")) if active else None,
        "aliases": [value for value in raw.get("aliases", ()) if type(value) is str]}


def _assembly(data, key, members=()):
    raw = data.get("_assemblies", {}).get(key)
    if raw is None: raise ValueError("Basic inspected relationship has no actual assembly endpoint")
    neurons, children = raw.get("neuron_ids", ()), raw.get("child_assembly_ids", ())
    selected_neurons = [value[2] for value in members if value[0] == "neuron"]
    selected_children = [value[2] for value in members if value[0] == "assembly"]
    active = data.get("legacyRawActive") is True or key in data.get("recalledAssemblyIds", ())
    return {"id": key, "label": str(raw.get("source_label", raw.get("kind", "assembly"))), "region": "assembly",
        "neuronIds": selected_neurons, "childAssemblyIds": selected_children, "neuronCount": len(neurons), "childAssemblyCount": len(children),
        "relationshipsPaged": len(members) < len(neurons) + len(children), "kind": str(raw.get("kind", "knowledge")),
        "source": str(raw.get("source", "")), "confidence": _number(raw.get("confidence"), .5),
        "importance": _number(raw.get("importance")), "rehearsals": _count(raw.get("rehearsals")),
        "createdAt": _timestamp(raw.get("created_at")), "lastRecalledAt": _timestamp(raw.get("last_recalled_at")) if active else None,
        "sourceLabel": str(raw.get("source_label", "")) or None, "retainsSourceText": "source_text" in raw,
        "activation": _neuron(data, key)["activation"], "activationObserved": True}


def _sparse_page(source, entity, zoom, memory_path="memory"):
    data = source.memory_data(memory_path)
    return {"brainId": source.brain_id, "revision": source.revision, "source": "committed-basic-native-substrate", "entity": entity,
        "queriedAt": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"), "zoom": zoom,
        "totals": {"neurons": len(data["neurons"]), "assemblies": len(data["assemblies"]), "synapses": len(data["synapses"])},
        "matched": 0, "offset": 0, "returned": 0, "neurons": [], "assemblies": [], "synapses": [], "clusters": [], "clusterAnchors": [],
        "sparseAliases": [], "hasMore": False, "nextCursor": None,
        "integrity": {"generationManifestVerified": True, "selectedRangesVerified": True, "wholeRolePayloadScanned": False},
        **({"memoryModulePath": memory_path, "structureKey": source.memory_scopes[memory_path]["structureKey"],
            "sourceGeneration": source.binding["stateGeneration"]} if source.connected else {})}


def _endpoints(source, result, keys, memory_path="memory"):
    data = source.memory_data(memory_path)
    neurons = {value["id"]: value for value in result["neurons"]}
    assemblies = {value["id"]: value for value in result["assemblies"]}
    aliases = {value["assemblyId"] for value in result["sparseAliases"]}
    for key in keys:
        check_cancel(source.cancelled)
        if key not in neurons: neurons[key] = _neuron(data, key)
        if key in data.get("_assemblies", {}):
            if key not in assemblies: assemblies[key] = _assembly(data, key)
            if key not in aliases:
                result["sparseAliases"].append({"assemblyId": key, "neuronId": key, "evidence": "actual-shared-Basic-vector-row"})
                aliases.add(key)
    result["neurons"], result["assemblies"] = list(neurons.values()), list(assemblies.values())


def _qualify_memory_page(source, result, memory_path="memory"):
    if not source.connected: return result
    context = {"memoryModulePath": memory_path, "structureKey": source.memory_scopes[memory_path]["structureKey"],
        "sourceGeneration": source.binding["stateGeneration"]}
    for kind in ("neurons", "assemblies"):
        for record in result[kind]:
            original = record["id"]; identifier = source.endpoint_id(memory_path, original)
            record.update(id=identifier, catalogOwnerId=identifier, originalId=original, **context)
            if kind == "assemblies":
                for field in ("neuronIds", "childAssemblyIds"):
                    record[field] = [source.endpoint_id(memory_path, value) for value in record[field]]
    for record in result["sparseAliases"]:
        original = record["neuronId"]
        identifier = source.endpoint_id(memory_path, original)
        record.update(assemblyId=identifier, neuronId=identifier, originalId=original, **context)
    for record in result["synapses"]:
        original = record["id"]; left, right = record["sourceId"], record["targetId"]
        data = source.memory_data(memory_path)
        item = next((item for item in data["synapses"] if item[0] == original), None)
        if item is None: raise ValueError("Basic selected contact has no original current memory metadata")
        identifier = source.contact_id(memory_path, original, item[1], left, right, record["effectiveWeight"])
        record.update(id=identifier, catalogBridgeId=identifier, originalId=original,
            sourceId=source.endpoint_id(memory_path, left), targetId=source.endpoint_id(memory_path, right),
            originalSourceId=left, originalTargetId=right, **context)
    membership = result.get("membershipPage")
    if membership is not None:
        membership["assemblyId"] = source.endpoint_id(memory_path, membership["assemblyId"])
        for member in membership["members"]:
            member["assemblyId"] = source.endpoint_id(memory_path, member["assemblyId"])
            member["memberId"] = source.endpoint_id(memory_path, member["memberId"])
    return result


def query_basic_substrate(engine, brain_id, query=None, *, metadata=None, expected_live=None):
    """Existing sparse/LOD protocol; original metadata and actual edge trits."""
    raw = dict(query or {}); entity = raw.get("entity", "overview")
    if entity not in ("overview", "neurons", "assemblies", "synapses"): raise ValueError("invalid Basic substrate facet")
    size = max(1, min(_ITEMS, _count(raw.get("pageSize"), 64)))
    zoom = min(1., max(0., _number(raw.get("zoom"))))
    filters = {key: raw.get(key, "") for key in ("region", "search", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand")}
    if any(type(value) is not str or len(value) > 512 for value in filters.values()): raise ValueError("Basic sparse filter exceeds viewport")
    region, search, connected, member_of, left_region, right_region, band = filters.values()
    if (connected and entity != "synapses" or member_of and (entity != "assemblies" or zoom < .66 or any((region, search, connected, left_region, right_region)))
            or bool(left_region) != bool(right_region) or left_region and (entity != "synapses" or zoom < .66)
            or band not in ("", "quiet", "medium", "high") or band and (entity != "neurons" or zoom < .66)):
        raise ValueError("Basic exact sparse filter differs from its facet")
    with _SavedBasic(engine, brain_id, metadata) as source:
        data = source.memory_data(); result = _sparse_page(source, entity, zoom)
        if source.connected:
            def original_endpoint(identifier):
                if not identifier or identifier in data["neurons"]: return identifier
                value = source.catalog.get(identifier)
                original = None if value is None else value.get("originalId")
                if type(original) is not str or source.endpoint_id("memory", original) != identifier:
                    raise ValueError("Basic sparse endpoint filter belongs to another current memory")
                return original
            connected, member_of = original_endpoint(connected), original_endpoint(member_of)
        if expected_live is not None and (expected_live.get("counts") != result["totals"]
                or expected_live.get("stateRevision") != data.get("stateRevision")
                or expected_live.get("attentionOverlay") != source.metadata.get("attention_overlay")):
            raise ValueError("Basic committed memory differs from its current live activity; save before inspection")
        binding = {"revision": source.revision, "entity": entity, "zoom": zoom, **filters}
        offset = _page_cursor(raw, binding)
        source.admit((len(data["neurons"]) + len(data["assemblies"]) + len(data["synapses"])) * 192 + 65536,
            "Basic sparse ordered/aggregate metadata viewport")
        if member_of:
            assembly = data.get("_assemblies", {}).get(member_of)
            if assembly is None: raise ValueError("Basic selected original assembly is absent")
            neurons, children = assembly.get("neuron_ids", ()), assembly.get("child_assembly_ids", ())
            total = len(neurons) + len(children); end = min(total, offset + size)
            members = [("neuron", index, neurons[index]) if index < len(neurons) else
                ("assembly", index - len(neurons), children[index - len(neurons)]) for index in range(offset, end)]
            result["assemblies"] = [_assembly(data, member_of, members)]
            _endpoints(source, result, [member_of, *(value[2] for value in members)])
            result["membershipPage"] = {"assemblyId": member_of, "total": total, "offset": offset, "returned": len(members),
                "members": [{"assemblyId": member_of, "memberKind": kind, "ordinal": ordinal, "memberId": key} for kind, ordinal, key in members]}
        else:
            kind = "neurons" if entity == "overview" else entity
            records = list(data["neurons"].items()) if kind == "neurons" else [(value["id"], value) for value in data["assemblies"]] if kind == "assemblies" else [(value[0], value) for value in data["synapses"]]
            def matches(pair):
                key, value = pair; record = value[2] if kind == "synapses" else value
                label = str(record.get("label", record.get("source_label", "")))
                if search and search.casefold() not in (key + " " + label).casefold(): return False
                if kind == "synapses":
                    left, right = record["source_id"], record["target_id"]
                    if connected and connected not in (left, right): return False
                    regions = (str(data["neurons"][left].get("region", "semantic")), str(data["neurons"][right].get("region", "semantic")))
                    return (not region or region in regions) and (not left_region or regions == (left_region, right_region))
                if region and ("assembly" if kind == "assemblies" else str(record.get("region", "semantic"))) != region: return False
                if band:
                    activity = _neuron(data, key)["activation"]
                    if ("high" if activity >= .66 else "medium" if activity >= .2 else "quiet") != band: return False
                return True
            records = sorted((item for item in records if matches(item)), key=lambda item: item[0])
            aggregate = entity == "overview" or zoom < .66 and kind in ("neurons", "assemblies")
            pathway = kind == "synapses" and zoom < .66 and not any((connected, left_region, region, search))
            if aggregate or pathway:
                groups = {}
                for key, value in records:
                    check_cancel(source.cancelled)
                    if pathway:
                        record = value[2]
                        label = (str(data["neurons"][record["source_id"]].get("region", "semantic")), str(data["neurons"][record["target_id"]].get("region", "semantic")))
                    else: label = "assembly" if kind == "assemblies" else str(value.get("region", "semantic"))
                    group = groups.setdefault(label, {"count": 0, "active": 0, "sum": 0., "max": 0., "weights": {"negative": 0, "zero": 0, "positive": 0}})
                    activity = 0. if pathway else _neuron(data, key)["activation"]
                    group["count"] += 1; group["active"] += activity >= .1; group["sum"] += activity; group["max"] = max(group["max"], activity)
                if pathway:
                    # Decode each actual used128-contact tile once. No sign
                    # histogram is guessed from capacity or zero placeholders.
                    for module in source.modules:
                        if module.get("sourceKind") != "memory-contact" or module.get("memoryModulePath") != "memory": continue
                        for contact in source.contacts(module, 0, 0, module["columns"]):
                            lane = contact["physicalLane"]
                            record = data["_lanes"][lane][2]
                            label = (str(data["neurons"][record["source_id"]].get("region", "semantic")), str(data["neurons"][record["target_id"]].get("region", "semantic")))
                            value = contact["value"]
                            groups[label]["weights"]["negative" if value < 0 else "positive" if value > 0 else "zero"] += 1
                names = sorted(groups); total = len(names); end = min(total, offset + size)
                for label in names[offset:end]:
                    value = groups[label]
                    result["clusters"].append({"id": "basic-" + digest([entity, label]), "label": " → ".join(label) if pathway else label,
                        "kind": "pathway" if pathway else "region", **({"sourceRegion": label[0], "targetRegion": label[1]} if pathway else {"region": label}),
                        "count": value["count"], "activeCount": value["active"], "meanActivation": value["sum"] / value["count"], "maxActivation": value["max"],
                        "effectiveWeights": value["weights"]})
                if pathway:
                    for label in sorted({part for pair in names[offset:end] for part in pair}):
                        selected = [key for key, value in data["neurons"].items() if str(value.get("region", "semantic")) == label]
                        activities = [_neuron(data, key)["activation"] for key in selected]
                        result["clusterAnchors"].append({"id": "basic-" + digest(["overview", label]), "label": label, "kind": "region", "region": label,
                            "count": len(selected), "activeCount": sum(value >= .1 for value in activities), "meanActivation": sum(activities) / len(activities) if activities else 0.,
                            "maxActivation": max(activities, default=0.), "effectiveWeights": {"negative": 0, "zero": 0, "positive": 0}})
            else:
                total = len(records); end = min(total, offset + size)
                for key, value in records[offset:end]:
                    if kind == "neurons": _endpoints(source, result, [key])
                    elif kind == "assemblies":
                        neurons, children = value.get("neuron_ids", ()), value.get("child_assembly_ids", ())
                        members = [("neuron", i, item) for i, item in enumerate(neurons[:size])]
                        members.extend(("assembly", i, item) for i, item in enumerate(children[:max(0, size - len(members))]))
                        result["assemblies"].append(_assembly(data, key, members)); _endpoints(source, result, [key, *(item[2] for item in members)])
                    else:
                        record, lane = value[2], value[1]
                        tile, column = divmod(lane, source.record["memory"]["edgeTileTrits"])
                        module = next((item for item in source.modules if item.get("sourceKind") == "memory-contact"
                            and item.get("memoryModulePath") == "memory" and item["memoryTile"] == tile), None)
                        if module is None: raise ValueError("Basic original contact has no actual edge owner")
                        logical = next((index for index, item in enumerate(module["_usage"]) if item[0] == column), None)
                        if logical is None: raise ValueError("Basic selected contact has no actual used physical lane")
                        contact = next(source.contacts(module, 0, logical, logical + 1))
                        result["synapses"].append({"id": key, "sourceId": record["source_id"], "targetId": record["target_id"], "kind": str(record["kind"]),
                            "effectiveWeight": contact["value"], "sharedScale": contact["sharedScale"], "effectiveContribution": contact["effectiveContribution"],
                            "encoding": BASIC_TERNARY_FORMAT, "uses": _count(record.get("uses")), "lastUpdatedAt": _timestamp(record.get("last_updated_at"))})
                        _endpoints(source, result, [record["source_id"], record["target_id"]])
        if offset > total: raise ValueError("Basic sparse offset exceeds actual selected inventory")
        result.update(matched=total, offset=offset, returned=end - offset, hasMore=end < total,
            nextCursor=base64.urlsafe_b64encode(canonical({**binding, "offset": end})).decode() if end < total else None)
        if left_region: result["pathwayFilter"] = {"sourceRegion": left_region, "targetRegion": right_region}
        if band: result["activationBand"] = band
        _qualify_memory_page(source, result)
        return _response(source, result)


def query_basic_cortex(engine, brain_id, query, *, metadata=None):
    entity = query.get("entity", "modules")
    if entity not in ("modules", "rows", "elements", "links", "boundaries"): raise ValueError("invalid Basic cortical facet")
    size, row = max(1, min(_ITEMS, _count(query.get("pageSize"), 64))), _count(query.get("row"))
    selected_id, group, search = (query.get(key, "") for key in ("moduleId", "group", "search"))
    if any(type(item) is not str or len(item) > 512 for item in (selected_id, group, search)): raise ValueError("Basic cortical filter exceeds viewport")
    search = search.casefold()
    with _SavedBasic(engine, brain_id, metadata) as source:
        modules = source.modules
        selected = next((item for item in modules if item["id"] == selected_id), None)
        binding = {"revision": source.revision, "entity": entity, "moduleId": selected_id, "row": row, "group": group, "search": search}
        offset, records, endpoints = _page_cursor(query, binding), [], None
        if entity == "modules":
            scope = [item for item in modules if (not group or item["group"] == group) and (not search or search in item["id"].casefold())]
            total = len(scope); end = min(total, offset + size); records = [_public(item) for item in scope[offset:end]]
        elif entity in ("rows", "elements", "links"):
            if selected is None: raise ValueError("Basic cortical owner is absent from actual catalog")
            if entity == "rows":
                total = selected["rows"]; end = min(total, offset + size)
                records = [{"row": index, "columns": selected["columns"], "activationObserved": False, "activation": None}
                    for index in range(offset, end)]
                if selected.get("sourceKind") == "memory-vector":
                    memory_path = selected["memoryModulePath"]
                    data = source.memory_data(memory_path)
                    for record in records:
                        physical, ordinal, original = selected["_usage"][record["row"]]
                        record.update(physicalRow=physical, nativeVectorId=source.endpoint_id(memory_path, original),
                            originalNativeVectorId=original, logicalRow=ordinal,
                            sourceOffset=physical * selected["_columns"])
                    endpoints = _sparse_page(source, "neurons", 1., memory_path)
                    _endpoints(source, endpoints, [record["originalNativeVectorId"] for record in records], memory_path)
            else:
                if row >= selected["rows"]: raise ValueError("Basic cortical row exceeds actual used geometry")
                total = selected["columns"]; end = min(total, offset + size)
                records = list(source.contacts(selected, row, offset, end))
                if selected.get("sourceKind") == "memory-vector":
                    memory_path = selected["memoryModulePath"]
                    physical, ordinal, original = selected["_usage"][row]
                    selected = {**selected, "nativeVectorId": source.endpoint_id(memory_path, original),
                        "originalNativeVectorId": original, "logicalRow": ordinal, "physicalRow": physical}
                    endpoints = _sparse_page(source, "neurons", 1., memory_path)
                    _endpoints(source, endpoints, [original], memory_path)
                if entity == "links":
                    bias = selected["field"] == "bias"
                    records = [{"moduleId": selected_id, "sourceAxis": "constant-one" if bias else "tensor-column",
                        "sourceIndex": 0 if bias else item["column"], "targetAxis": "output-row" if bias else "tensor-row",
                        "targetIndex": item["column"] if bias else item["row"], "relationship": "basic-shared-scale-bias" if bias else "basic-radix3-weight-coordinate",
                        "semanticExplanationVerified": False, **{key: value for key, value in item.items() if key not in ("row", "column")}}
                        for item in records]
                if selected.get("sourceKind") == "memory-contact":
                    memory_path = selected["memoryModulePath"]
                    data = source.memory_data(memory_path)
                    endpoints, keys = _sparse_page(source, "neurons", 1., memory_path), set()
                    for index, item in enumerate(records, offset):
                        physical, ordinal, original_id = selected["_usage"][index]
                        lane = selected["memoryTile"] * 128 + physical
                        original = data["_lanes"].get(lane)
                        if original is None or original[0] != original_id: raise ValueError("Basic used contact has no original endpoint record")
                        left, right = original[2]["source_id"], original[2]["target_id"]
                        contact_id = source.contact_id(memory_path, original_id, lane, left, right, item["value"])
                        item.update(sourceNeuronId=source.endpoint_id(memory_path, left), targetNeuronId=source.endpoint_id(memory_path, right),
                            nativeContactId=contact_id, originalNativeContactId=original_id, originalSourceNeuronId=left,
                            originalTargetNeuronId=right, ordinal=ordinal, physicalLane=lane,
                            **({"catalogBridgeId": contact_id} if source.connected else {}))
                        keys.update((original[2]["source_id"], original[2]["target_id"]))
                    _endpoints(source, endpoints, sorted(keys), memory_path)
        else:
            tokens = source.metadata.get("recent_token_context", [])
            if type(tokens) is not list: raise ValueError("Basic token boundary is not an original token sequence")
            total = len(tokens); end = min(total, offset + size)
            special = {0: "padding", 1: "start", 2: "end", 259: "human-boundary", 260: "brain-boundary"}
            for index in range(offset, end):
                token = tokens[index]
                if type(token) is not int or not 0 <= token <= 260: raise ValueError("Basic observed token boundary differs")
                records.append({"position": index, "tokenId": token, "kind": special.get(token, "utf8-byte"),
                    "byteValue": token - 3 if 3 <= token <= 258 else None, "embeddingRow": token, "languageHeadRow": token,
                    "observedInput": True, "firingObserved": False, "activation": None})
        if offset > total: raise ValueError("Basic cortical offset exceeds actual selected inventory")
        more = end < total
        allocated = sum(item["allocatedLogicalParameters"] for item in modules)
        used = sum(item["logicalParameters"] for item in modules)
        result = {"brainId": brain_id, "revision": source.revision, "source": "committed-basic-native-cortex", "entity": entity,
            "total": total, "offset": offset, "returned": len(records), "records": records, "hasMore": more,
            "nextCursor": base64.urlsafe_b64encode(canonical({**binding, "offset": end})).decode() if more else None,
            "selectedModule": _public(selected) if selected else None, "groups": sorted({item["group"] for item in modules}),
            "moduleCount": len(modules), "packedBytes": sum(item["packedBytes"] for item in modules),
            "logicalParameters": used, "logicalInventoryComplete": True, "connectionStateBytes": 0,
            "structuralBytes": sum(scope["descriptor"]["topologyBytes"] for scope in source.memory_scopes.values()), "scannedThrough": end,
            "inventory": {"baseLogicalParameters": used, "baseLogicalInventoryComplete": True,
                "allocatedLogicalParameters": allocated, "sharedScaleBytes": sum(item["scaleBytes"] for item in modules),
                "repeatedContactPages": 0, "allocatedRepeatedContactSlots": 0, "repeatedLiveContacts": 0},
            "activity": {"observed": False, "reason": "committed-Basic-trits-and-shared-scales-do-not-prove-live-forward-firing"},
            **({"memoryEndpoints": endpoints} if endpoints is not None else {}),
            "integrity": {"generationManifestVerified": True, "selectedTernaryCodesValidated": entity in ("elements", "links"), "wholeRolePayloadScanned": False},
            "relationships": {"kind": "computational-dependencies-not-semantic-explanation",
                "ideaInputs": sorted({item["module"] for item in modules if item["group"] in ("idea_adapter", "memory_bridge")}),
                "tokenInputs": sorted({item["module"] for item in modules if item["module"].startswith(("decoder.embedding.", "decoder.language_head."))})}}
        if endpoints is not None: _qualify_memory_page(source, endpoints, selected["memoryModulePath"])
        return _response(source, result)


def describe_basic_forward_output(owner):
    """Actual privately registered view geometry, never a storage-name guess."""
    from .basic_packed_owner import BasicPackedOwner, _OWNERS
    if type(owner) is not BasicPackedOwner or owner not in _OWNERS or owner._closed: return None
    from . import basic_gains as gains, basic_convolutions as conv, basic_tables as tables
    from .basic_gain_layout import BasicRmsDeclaration
    for view, original in gains._VIEWS.items():
        if original[2][1] is owner:
            gains.require_basic_gain(view)
            if type(original[0]) is not BasicRmsDeclaration: return None  # a scalar is not a population axis
            return {"outputAxis": "output-row", "outputSize": original[0].dimensions, "basicViewKind": "rms"}
    for view, original in conv._VIEWS.items():
        if original.owner is owner or original.bias_origin is not None and original.bias_origin[1] is owner:
            conv.require_basic_convolution(view)
            return {"outputAxis": "output-channel", "outputSize": original.declaration.out_channels, "basicViewKind": "convolution"}
    reference = tables._OWNER_VIEWS.get(owner)
    view = None if reference is None else reference()
    if view is not None:
        declaration = tables.require_basic_table(view)[0]
        return {"outputAxis": "embedding-column" if declaration.kind == "embedding" else "output-row",
            "outputSize": declaration.dimensions if declaration.kind == "embedding" else declaration.entries,
            "basicViewKind": "gather" if declaration.kind == "embedding" else "scores"}
    from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain
    from .basic_substrate import basic_substrate_owners
    domain = _OWNER_DOMAINS.get(owner)
    if domain is None: return None
    require_basic_domain(domain)
    if any(value is owner for _name, value in basic_substrate_owners(domain)): return None
    if domain._owners.get(owner.owner_id) is not owner: return None
    return {"outputAxis": "output-row", "outputSize": owner.layout.rows, "basicViewKind": "matrix"}


class _Observation:
    """Only retained viewport DATA/RAM; never owns the neural Source."""
    def __init__(self, pager, policy, name):
        from .basic_tables import _RAM_OWNERS
        self.pager, self.policy, self.name = pager, policy, name
        self.lease, self.grant_field, self.busy, self.closed, self.allocated = None, "lease", False, False, False
        _RAM_OWNERS.add(self)

    def prepare(self):
        from .basic_tables import _reserve, _retire, _RAM_PENDING
        if self.closed or self.busy: raise RuntimeError("Basic observed viewport custody is not idle")
        self.busy = True
        try:
            if self in _RAM_PENDING: _retire(self)  # exact unknown-return grant, BEFORE another admission
            if self.lease is None:
                self.allocated = False
                _reserve(self, 32768, "Basic observed256-cell viewport metadata")
            if not self.allocated:
                self.lease.mark_allocated()
                self.allocated = True  # SAME actual lease's allocation RETURN acknowledgement only.
        finally: self.busy = False

    def close(self):
        from .basic_tables import _retire
        if self.closed: return
        if self.busy: raise RuntimeError("Basic observation cannot retire inside its own admission")
        self.busy = True
        try:
            # Clear the retained list BEFORE releasing its actual metadata grant.
            self.pager._observations.pop(self.name, None)
            _retire(self)
            self.closed = True
        finally: self.busy = False


def retire_basic_observation(pager, module_name=None):
    actor = pager.__dict__.get("_basic_observation_custody")
    if actor is None or module_name is not None and actor.name != module_name: return
    if type(actor) is not _Observation or actor.pager is not pager:
        raise TypeError("Basic observation cleanup needs its same privately retained DATA owner")
    actor.close()
    if pager.__dict__.get("_basic_observation_custody") is actor:
        pager.__dict__.pop("_basic_observation_custody")


def observe_basic_output(source, inputs, output):
    """Consume ONLY a real native return in its still-pinned original Source.

    Codec calls this at the exact four compute return sites. Derivatives and
    table statistics are deliberately not firing. No second forward, tensor
    substitute, persisted flag or caller-created source is accepted.
    """
    import torch
    from . import basic_packed_owner as matrix, basic_tables as tables, basic_gains as gains, basic_convolutions as conv
    frame = inspect.currentframe()
    try:
        caller = None if frame is None else frame.f_back
        if type(source) is matrix.BasicReadSource and source in matrix._SOURCES:
            function, owner, expected_inputs = matrix.BasicReadSource._compute, source._identity(), source._activity
            if source._operation != "forward": return
            kind, active, owners = "matrix", source._computing, (owner,)
        elif type(source) is tables.BasicTableReadSource and source in tables._READS:
            function, owner, expected_inputs = tables.BasicTableReadSource._compute_guarded, source._identity(), source.value
            if source._operation not in ("gather", "scores"): return
            kind, active, owners = source._operation, source._computing, (owner,)
        elif type(source) is gains.BasicGainReadSource and source in gains._READS:
            source._identity()
            function, owner, expected_inputs = gains.BasicGainReadSource.compute, source.owner, source.inputs
            if source.gradient is not None or source.inputs is None: return
            kind, active, owners = "rms", source._busy, (owner,)
        elif type(source) is conv.BasicConvolutionReadSource and source in conv._READS:
            source._identity()
            function, owner, expected_inputs = conv.BasicConvolutionReadSource.compute, source.owner, source.inputs
            if source.gradient is not None: return
            kind, active = "convolution", source._busy
            owners = (owner,) if source.bias_owner is None else (owner, source.bias_owner)
        else: raise TypeError("Basic observation requires an actual private native Source")
        if (caller is None or caller.f_code is not function.__code__ or caller.f_locals.get("self") is not source
                or caller.f_locals.get("output") is not output or inputs is not expected_inputs or not active
                or type(output) is not torch.Tensor or output.device.type != "cpu" or output.dtype != torch.float32):
            raise TypeError("Basic observation is outside the exact original native output return")
        source.require()
        pager = owner._pager
        from .native_core_paging import _ACTIVITY_OBSERVATION
        if not _ACTIVITY_OBSERVATION.get(): return
        for actual_owner in owners:
            with pager._lock:
                registered = pager._owners.get(actual_owner)
                if registered is None or registered.name != actual_owner.owner_id:
                    raise RuntimeError("Basic observed Source lost its original pager registration")
                request = pager._observation_requests.get(registered.name)
                if request is None: continue
                descriptor = describe_basic_forward_output(actual_owner)
                # A codebook gather and its score matrix have different axes;
                # never relabel one operation's viewport as the other's.
                if descriptor is None or descriptor["basicViewKind"] != kind: continue
                start, count = request
                count = min(count, _ITEMS, descriptor["outputSize"] - start)
                if count < 1 or output.numel() == 0: continue
                if (descriptor["outputAxis"] == "output-channel" and (output.ndim < 3 or output.shape[1] != descriptor["outputSize"])
                        or descriptor["outputAxis"] != "output-channel" and (output.ndim < 1 or output.shape[-1] != descriptor["outputSize"])):
                    raise ValueError("Basic observed native return differs from its actual forward view geometry")
                binding, original_sha = matrix._tensor_binding(output), owner._activity_digest(output)
                fence = matrix._Fence((output,)); fence.enter()
                try:
                    actor = pager.__dict__.get("_basic_observation_custody")
                    if actor is not None and (type(actor) is not _Observation or actor.policy is not owner._policy or actor.name != registered.name):
                        retire_basic_observation(pager); actor = None
                    if actor is None:
                        actor = _Observation(pager, owner._policy, registered.name)
                        pager.__dict__["_basic_observation_custody"] = actor  # BEFORE the real RAM callback
                    actor.prepare()
                    source.require()
                    if (matrix._tensor_binding(output) != binding or owner._activity_digest(output) != original_sha
                            or pager._observation_requests.get(registered.name) != request):
                        raise ValueError("Basic observed original output/viewport changed during metadata admission")
                    end = start + count
                    if descriptor["outputAxis"] == "output-channel":
                        selected = output.detach()[0, start:end].reshape(count, -1)[:, -1]
                    else: selected = output.detach().reshape(-1, output.shape[-1])[-1, start:end]
                    values = selected.tolist()
                    if any(not math.isfinite(value) for value in values): raise ValueError("Basic observed native output is not finite")
                    input_row = int(inputs.detach().reshape(-1)[-1].item()) if kind == "gather" else None
                    source.require()
                    if matrix._tensor_binding(output) != binding or owner._activity_digest(output) != original_sha:
                        raise ValueError("Basic observed native output changed before publication")
                    pager._observations[registered.name] = {"observedAtUnix": time.time(), "axis": descriptor["outputAxis"],
                        "start": start, "end": end, "values": values, "embeddingRowObserved": input_row,
                        "sample": "actual-Basic-native-last-token-or-spatial-position", "fullPopulationObserved": False, "firingClassification": None}
                finally: fence.close()
    finally:
        del frame


_DEFAULT_BASIC_OUTPUT_OBSERVER = observe_basic_output
_DEFAULT_BASIC_OUTPUT_OBSERVER_CODE = _DEFAULT_BASIC_OUTPUT_OBSERVER.__code__
