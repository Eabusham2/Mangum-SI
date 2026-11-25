"""Actual Basic factory birth DATA and bounded immutable-origin verification.

The captured receipt describes the SAME initial owned trits/private RNG before
curriculum learning. It is not a live Source, training/effect permission or a
claim about learned quality. Cold readers independently replay the exact
bounded factory recipe; no second Brain, decoder or weight matrix is built.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from itertools import repeat
import json
import os
from pathlib import Path
import struct
import sys
import threading
import weakref

import torch

from .basic_packed_owner import BasicSourceIntegrityError, _Fence, _safe_bytes
from .basic_substrate import _Admission
from .basic_ternary_codec import iter_pack_trits, iter_pack_shared_scale


FIELD, FORMAT, VERSION = "basicBirth", "omni-basic-native-birth", 1
INITIALIZATION = "omni-basic-plain-radix3-factory-seed-v1"
_KEY = object()
_RECEIPTS, _BY_DOMAIN, _CUSTODY = weakref.WeakSet(), weakref.WeakKeyDictionary(), set()
_VERIFIED_BIRTH = weakref.WeakSet()
_BIRTH_IDENTITIES = weakref.WeakKeyDictionary()
_ORIGIN_CACHE, _READINESS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()


def _data_sha(value):
    from .basic_whole_brain_catalog import basic_catalog_data_digest
    return basic_catalog_data_digest(value)


def _actual(brain, domain):
    from .brain import AdaptiveBrain
    from .basic_native_factory import basic_brain_binding
    from .basic_brain_factory import require_basic_brain_plan
    actual, plan = basic_brain_binding(domain)
    if (type(brain) is not AdaptiveBrain or actual is not brain or brain.__dict__.get("_basic_native_domain") is not domain
            or brain.resource_policy is not domain.policy or brain.core_pager is not domain.pager):
        raise TypeError("Basic birth DATA needs its actual original Brain/domain/policy")
    require_basic_brain_plan(plan)
    return plan


def _checksum(order, declarations, streams):
    digest = hashlib.sha256(b"omni-basic-parameter-checksum-v1\0")
    for name in order:
        layout = declarations[name].layout
        address = json.dumps([name, layout.rows, layout.columns, layout.bias],
            separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        digest.update(len(address).to_bytes(8, "little")); digest.update(address)
        keys = ("_basic_codes", "_basic_scales_le") + (("_basic_bias_codes", "_basic_bias_scales_le") if layout.bias else ())
        for key in keys:
            encoded = key.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little")); digest.update(encoded)
            digest.update(bytes.fromhex(streams[name][key]))
    return digest.hexdigest()


def _tables(plan):
    from .basic_gain_layout import gain_leaf
    from .basic_convolution_layout import convolution_bias_declaration
    from .basic_table_layout import validate_table_declaration
    result = {}
    for request in plan.requests:
        declaration = request.declaration
        if request.kind in ("embedding", "column-codebook"):
            result[validate_table_declaration(declaration)[0]] = declaration
        elif request.kind in ("rms", "scalar"):
            table = gain_leaf(declaration); result[validate_table_declaration(table)[0]] = table
        elif request.kind == "convolution":
            table = convolution_bias_declaration(declaration)
            if table is not None: result[validate_table_declaration(table)[0]] = table
    return result


def _replay(plan, order):
    """The actual factory's128-trit draws and packing, not float weights."""
    from .basic_brain_factory import require_basic_brain_plan
    require_basic_brain_plan(plan)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(plan.seed)
    tables, streams, declarations = _tables(plan), {}, {}
    for recipe in plan.owner_recipes:
        declaration, layout = recipe.declaration, recipe.declaration.layout
        name = declaration.qualified_name; declarations[name] = declaration
        table = tables.get(name)
        result = {}; streams[name] = result
        def trits(count, *, bias=False):
            level = recipe.bias_initial_level if bias else recipe.weight_initial_level
            if level is None and table is not None: level = table.initial_level
            position, remaining = 0, count
            while remaining:
                take = min(128, remaining)
                values = (repeat(level, take) if level is not None else
                    (value - 1 for value in torch.randint(0, 3, (take,), dtype=torch.int8,
                        device="cpu", generator=generator).tolist()))
                for value in values:
                    yield 0 if table is not None and table.padding_index is not None and position // table.dimensions == table.padding_index else value
                    position += 1
                remaining -= take
        raw_streams = [("_basic_codes", "_basic_scales_le", layout.weights, False)]
        if layout.bias_stream is not None: raw_streams.append(("_basic_bias_codes", "_basic_bias_scales_le", layout.bias_stream, True))
        for codes, scales, spec, bias in raw_streams:
            digest = hashlib.sha256()
            for chunk in iter_pack_trits(trits(spec.count, bias=bias), spec.count): digest.update(chunk)
            result[codes] = digest.hexdigest()
            digest = hashlib.sha256()
            for chunk in iter_pack_shared_scale(declaration.shared_scale, spec.groups): digest.update(chunk)
            result[scales] = digest.hexdigest()
        require_basic_brain_plan(plan)
    if set(order) != set(declarations) or len(order) != len(declarations):
        raise ValueError("Basic birth replay lost the original exact constructor owner order")
    state = generator.get_state()
    rng_sha = hashlib.sha256(memoryview(state.numpy())).hexdigest()
    return streams, rng_sha, _checksum(order, declarations, streams)


def _verify_record(record, brain, domain):
    from .basic_brain_factory import basic_brain_plan_record
    plan = _actual(brain, domain)
    receipt = _BY_DOMAIN.get(domain)
    projection = _BIRTH_IDENTITIES.get(receipt) if receipt is not None else None
    source_id = domain.source_id
    if projection is not None:
        identity, sealed, target, source_id = projection
        if (_data_sha(identity) != sealed or target != domain.source_id or identity["currentSourceId"] != target
                or identity["birthSourceId"] != source_id):
            raise ValueError("Basic birth identity projection lost its privately verified original chain")
    fields = {"format", "version", "sourceId", "constructorSha256", "learningHead", "parameterChecksum",
        "logicalParameters", "torchVersion", "byteOrder"}
    if (type(record) is not dict or set(record) != fields or record["format"] != FORMAT
            or type(record["version"]) is not int or record["version"] != VERSION or record["sourceId"] != source_id
            or record["constructorSha256"] != _data_sha(basic_brain_plan_record(plan))
            or record["byteOrder"] != "little" or sys.byteorder != "little"
            or type(record["torchVersion"]) is not str or not 1 <= len(record["torchVersion"]) <= 128
            or type(record["logicalParameters"]) is not int
            or record["logicalParameters"] != sum(value.layout.logical_parameters for value in plan.owner_declarations)):
        raise ValueError("Basic birth receipt is not its actual original born recipe/count/identity")
    head = record["learningHead"]
    expected = {value.qualified_name: value for value in plan.owner_declarations}
    if (type(head) is not dict or set(head) != {"format", "version", "sourceId", "sequence", "rngSha256", "owners"}
            or head["format"] != "omni-basic-learning-head" or type(head["version"]) is not int or head["version"] != 1
            or head["sourceId"] != source_id or type(head["sequence"]) is not int or head["sequence"] != 0
            or type(head["owners"]) is not list or len(head["owners"]) != len(expected)):
        raise ValueError("Basic birth receipt has another original INITIAL canonical/RNG head")
    order = tuple(name for name, _owner in domain._inventory() if name in expected)
    if tuple(item.get("name") for item in head["owners"] if type(item) is dict) != order:
        raise ValueError("Basic initial head order differs from its actual original constructor forest")
    for item in head["owners"]:
        if type(item) is not dict or set(item) != {"name", "epoch", "streams"} or type(item["epoch"]) is not int or item["epoch"] != 0:
            raise ValueError("Basic birth head cannot claim later learned epochs")
    streams, rng_sha, checksum = _replay(plan, order)
    if (head["rngSha256"] != rng_sha or record["parameterChecksum"] != checksum
            or any(item["streams"] != streams[item["name"]] for item in head["owners"])):
        raise BasicSourceIntegrityError("Basic birth DATA fails actual bounded factory-seed/canonical/private-RNG replay")
    return record


class _BirthReceipt:
    def __init__(self, key, brain, domain, *, identity=None):
        if key is not _KEY: raise TypeError("Basic birth DATA has no caller-issued receipt")
        self.brain, self.domain, self.plan = weakref.ref(brain), weakref.ref(domain), _actual(brain, domain)
        self.policy, self.thread, self.closed, self.data, self.seal = domain.policy, threading.get_ident(), False, None, None
        self.bound = None
        self.admission = _Admission(self.policy)
        _RECEIPTS.add(self); _BY_DOMAIN[domain] = self; _CUSTODY.add(self)
        from .root_metadata_publication import _bound
        if identity is not None:
            _BIRTH_IDENTITIES[self] = (identity, _data_sha(identity), domain.source_id, identity["birthSourceId"])
        self.admission.reserve(_safe_bytes(6 * 65536 + 8192 * len(self.plan.owner_declarations) + (8 * _bound(identity) if identity is not None else 0)),
            "Basic actual initial factory birth receipt and bounded replay custody")
        _actual(brain, domain)

    def require(self, brain, domain):
        from .root_metadata_publication import _bound
        if (self not in _RECEIPTS or self.closed or _BY_DOMAIN.get(domain) is not self or self.brain() is not brain
                or self.domain() is not domain or self.policy is not domain.policy or self.thread != threading.get_ident()
                or _actual(brain, domain) is not self.plan or self.data is None or self.bound is None
                or _bound(self.data) > self.bound or _data_sha(self.data) != self.seal):
            raise TypeError("Basic birth metadata lost its actual privately captured DATA custody")
        projection = _BIRTH_IDENTITIES.get(self)
        if projection is not None and (_data_sha(projection[0]) != projection[1] or projection[2] != domain.source_id):
            raise TypeError("Basic birth identity lost its original verified projection DATA")
        return self.data

    def close(self, domain):
        if self.closed: return
        if (self.domain() is not domain or self.thread != threading.get_ident() or domain._phase not in ("closing", "closed")):
            raise RuntimeError("Basic birth metadata retires only after its actual domain byte cleanup")
        self.data = None
        self.admission.close()
        self.closed = True; _CUSTODY.discard(self); _BY_DOMAIN.pop(domain, None)
        _BIRTH_IDENTITIES.pop(self, None)

    def require_namespace(self, brain, domain, namespace):
        """Historical DATA borrow through the actual existing COW actor."""
        from .basic_training_namespace import require_basic_private_namespace
        from .basic_native_factory import basic_brain_binding
        from .root_metadata_publication import _bound
        require_basic_private_namespace(namespace, domain); namespace.require_original()
        original = self.domain()
        if (self not in _RECEIPTS or self.closed or original is None or _BY_DOMAIN.get(original) is not self
                or namespace.original is not original or namespace.brain is not brain or self.brain() is not brain
                or self.thread != threading.get_ident() or self.policy is not domain.policy or namespace.policy is not self.policy
                or basic_brain_binding(original) != (brain, self.plan) or _actual(brain, domain) is not self.plan
                or self.data is None or self.bound is None or _bound(self.data) > self.bound or _data_sha(self.data) != self.seal):
            raise TypeError("Basic private namespace cannot invent another original birth DATA receipt")
        return self.data


def capture_basic_birth(brain, domain):
    """Only the genuine fresh constructor-return seal captures this head."""
    from .basic_brain_factory import basic_brain_plan_record, _BORN_PLANS
    from .basic_batch_snapshot import basic_learning_head_record
    from .basic_substrate import basic_substrate_record
    plan = _actual(brain, domain)
    existing = _BY_DOMAIN.get(domain)
    if existing is not None: return existing.require(brain, domain)
    if (plan not in _BORN_PLANS or domain._restoring or domain._phase != "ready" or domain._learning_step is not None
            or domain._learning_head != (0, None) or len(domain._owners) != len(plan.owner_declarations)
            or any(owner.mutation_epoch != 0 for owner in domain._owners.values())
            or basic_substrate_record(domain)["neuronVectorRows"] != 0):
        raise TypeError("Basic birth capture requires the actual original pre-curriculum factory return")
    before = tuple((name, owner, owner._canonical_state) for name, owner in domain._inventory())
    before_rng = domain._rng_state()
    receipt = _BirthReceipt(_KEY, brain, domain)
    after = tuple(domain._inventory())
    if (len(after) != len(before) or any(name != original_name or owner is not original_owner or owner._canonical_state is not state
            for (name, owner), (original_name, original_owner, state) in zip(after, before))
            or domain._learning_step is not None or domain._learning_head != (0, None)
            or not torch.equal(domain._rng_state(), before_rng) or basic_substrate_record(domain)["neuronVectorRows"] != 0):
        raise BasicSourceIntegrityError("Basic actual factory source changed across birth metadata admission")
    values = tuple(value for _name, owner in domain._inventory() for _key, value in owner._canonical())
    fence = _Fence(values); fence.enter()
    try:
        head = basic_learning_head_record(domain)
        checksum = brain.parameter_checksum()
        data = {"format": FORMAT, "version": VERSION, "sourceId": domain.source_id,
            "constructorSha256": _data_sha(basic_brain_plan_record(plan)), "learningHead": head,
            "parameterChecksum": checksum, "logicalParameters": sum(value.layout.logical_parameters for value in plan.owner_declarations),
            "torchVersion": str(torch.__version__), "byteOrder": sys.byteorder}
        if basic_learning_head_record(domain) != head or domain._learning_head != (0, None):
            raise BasicSourceIntegrityError("Basic initial birth source changed across its real checksum admission")
        from .root_metadata_publication import _bound
        receipt.data, receipt.seal, receipt.bound = data, _data_sha(data), _bound(data)
        return receipt.require(brain, domain)
    finally: fence.close()


def basic_birth_metadata(brain):
    from .basic_learning import basic_domain_for_brain
    domain = basic_domain_for_brain(brain)
    if domain is None: return {}
    if domain._connected_rng_bank is not None:
        from .basic_connected_birth import basic_connected_birth_metadata
        return basic_connected_birth_metadata(brain,domain)
    receipt, record, _original = _birth_data(brain, domain)
    projection = _BIRTH_IDENTITIES.get(receipt)
    if projection is not None and _data_sha(projection[0]) != projection[1]:
        raise BasicSourceIntegrityError("Basic saved birth provenance changed its verified immutable chain")
    return {FIELD: record, **({"basicBirthIdentity": projection[0]} if projection is not None else {})}


def basic_birth_provenance_generations(brain):
    """Keep verified immutable JSON ancestry, not historical learned blobs."""
    from .basic_learning import basic_domain_for_brain
    domain = basic_domain_for_brain(brain)
    if domain is None: raise TypeError("Basic provenance retention needs its actual original domain")
    if domain._connected_rng_bank is not None:
        from .basic_connected_birth import basic_connected_birth_provenance_generations
        return basic_connected_birth_provenance_generations(brain,domain)
    receipt, _record, _original = _birth_data(brain, domain)
    projection = _BIRTH_IDENTITIES.get(receipt)
    if projection is None: return ()
    identity, sealed, target, _birth = projection
    if _data_sha(identity) != sealed or target != domain.source_id:
        raise BasicSourceIntegrityError("Basic provenance retention lost its privately verified identity chain")
    return tuple(sorted({entry[key]["activeGeneration"] for entry in identity["links"] for key in ("sourceState", "targetState")}))


def require_basic_birth_source_identity(brain, domain, source_id, record):
    """Read-only immutable-origin ancestry; never a restore/compute grant."""
    receipt, original, _domain = _birth_data(brain, domain)
    if record != original:
        raise BasicSourceIntegrityError("Basic read-only origin has another actual initial birth DATA")
    identities = {domain.source_id}
    projection = _BIRTH_IDENTITIES.get(receipt)
    if projection is not None:
        if _data_sha(projection[0]) != projection[1]:
            raise BasicSourceIntegrityError("Basic origin identity ancestry changed its actual receipt")
        for entry in projection[0]["links"]: identities.update((entry["sourceId"], entry["targetId"]))
    if source_id not in identities:
        raise BasicSourceIntegrityError("Basic read-only origin belongs to no verified actual ancestor")
    return source_id


def restore_basic_birth(domain, source):
    """Cold selected-file -> validated historical DATA, NOT fresh authority."""
    from .basic_brain_restore import require_basic_brain_restore_guard
    require_basic_brain_restore_guard(source, domain)
    brain, record = source.brain, source.metadata.get(FIELD)
    if record != source.generation.get("metadata", {}).get(FIELD):
        raise BasicSourceIntegrityError("Basic initial birth DATA differs between selected Root and MSS")
    existing = _BY_DOMAIN.get(domain)
    if existing is not None:
        if existing.require(brain, domain) != record: raise BasicSourceIntegrityError("Basic restore cannot replace its original birth DATA")
        return record
    from .basic_identity_transport import require_basic_identity_transport
    identity = require_basic_identity_transport(source)
    receipt = _BirthReceipt(_KEY, brain, domain, identity=identity)
    source.require()
    _verify_record(record, brain, domain)
    source.require()
    from .root_metadata_publication import _bound
    receipt.data, receipt.seal, receipt.bound = record, _data_sha(record), _bound(record)
    _VERIFIED_BIRTH.add(receipt)
    return receipt.require(brain, domain)


def retire_basic_birth(domain):
    if domain._connected_rng_bank is not None:
        from .basic_connected_birth import retire_basic_connected_birth
        return retire_basic_connected_birth(domain)
    receipt = _BY_DOMAIN.get(domain)
    if receipt is not None: receipt.close(domain)


def _verified_birth(brain, domain):
    receipt, record, _original = _birth_data(brain, domain)
    if receipt not in _VERIFIED_BIRTH:
        _verify_record(record, brain, domain)
        _birth_data(brain, domain)
        _VERIFIED_BIRTH.add(receipt)
    return record, receipt.seal


def _birth_data(brain, domain):
    receipt = _BY_DOMAIN.get(domain)
    if receipt is not None: return receipt, receipt.require(brain, domain), domain
    from .basic_training_namespace import private_namespace_for_domain
    namespace = private_namespace_for_domain(domain)
    receipt = None if namespace is None else _BY_DOMAIN.get(namespace.original)
    if receipt is None: raise TypeError("Basic native Brain has no actual retained original birth DATA")
    return receipt, receipt.require_namespace(brain, domain, namespace), namespace.original


def _file_identity(path):
    info = Path(path).stat(follow_symlinks=False)
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _ByteWindow:
    """Two prepaid byte windows, not a decoded/full learned matrix."""
    def __init__(self, handle, spec):
        self.handle, self.spec = handle, spec
        self.buffer, self.start, self.count = bytearray(65536 + 64), -1, 0

    def read(self, start, count):
        if not 0 <= start <= start + count <= self.spec.byte_count:
            raise ValueError("Basic origin group read exceeds its actual source extent")
        if not (self.start <= start and start + count <= self.start + self.count):
            self.start = start // 65536 * 65536
            self.count = min(len(self.buffer), self.spec.byte_count - self.start)
            self.handle.seek(self.spec.offset + self.start)
            if self.handle.readinto(memoryview(self.buffer)[:self.count]) != self.count:
                raise ValueError("Basic origin canonical source was truncated")
        offset = start - self.start
        return memoryview(self.buffer)[offset:offset + count]


def _validate_external_stream(source, name, spec):
    from .basic_ternary_codec import _group_rank, _valid_scale_bits
    from .basic_ternary_layout import group_bit_span
    reader, handle = source.core_reader, source.handles[1][1]
    codes = _ByteWindow(handle, reader.specs[name + "." + spec[0]])
    scales = _ByteWindow(handle, reader.specs[name + "." + spec[1]])
    layout = spec[2]
    for group in range(layout.groups):
        span = group_bit_span(layout, group)
        _group_rank(codes.read(span.byte_start, span.byte_count), span)
        raw = scales.read(2 * group, 2)
        _valid_scale_bits(raw[0] | raw[1] << 8)
    if layout.code_bits % 8 and codes.read(layout.code_bytes - 1, 1)[0] >> (layout.code_bits % 8):
        raise ValueError("Basic origin contains noncanonical final radix3 padding")
    source.require()


def _source_checksum(source):
    declarations = {declaration.qualified_name: declaration for declaration, _scale in source.declarations}
    head = source.record["learningHead"]
    streams, order = {}, tuple(item["name"] for item in head["owners"])
    for name in order:
        declaration = declarations[name]
        layout, actual = declaration.layout, {}
        descriptions = [("_basic_codes", "_basic_scales_le", layout.weights)]
        if layout.bias_stream is not None: descriptions.append(("_basic_bias_codes", "_basic_bias_scales_le", layout.bias_stream))
        for codes, scales, spec in descriptions:
            _validate_external_stream(source, name, (codes, scales, spec))
            for key in (codes, scales): actual[key] = source.tensor_digest(source.core_reader, name + "." + key).hex()
        if actual != source.head_by_name[name]["streams"]:
            raise BasicSourceIntegrityError("Basic immutable origin head differs from its actual canonical role bytes")
        streams[name] = actual
    for name, (_dtype, _shape, _amount, digest) in source.controls.items():
        if source.tensor_digest(source.core_reader, name) != digest:
            raise BasicSourceIntegrityError("Basic immutable origin control differs from its actual role bytes")
    for name, (_dtype, _shape, _amount, digest) in source.activity.items():
        if source.tensor_digest(source.plastic_reader, name) != digest:
            raise BasicSourceIntegrityError("Basic immutable origin activity differs from its actual role bytes")
    if source.tensor_digest(source.plastic_reader, "state.basic_private_rng").hex() != head["rngSha256"]:
        raise BasicSourceIntegrityError("Basic origin private RNG differs from its actual selected head")
    return _checksum(order, declarations, streams)


def basic_origin_proof(brain, origin):
    """Verified immutable DATA facts, cached only by real same-owner files."""
    from .basic_learning import basic_domain_for_brain
    from .basic_brain_restore import prepare_basic_origin_read
    from .ground_up import (validate_ground_up_v3_training_manifest, validate_ground_up_v3_training_receipt,
        resolve_ground_up_curriculum_manifest)
    domain = basic_domain_for_brain(brain)
    if domain is None: return None
    birth, birth_seal = _verified_birth(brain, domain)
    _receipt, _birth_record, origin_domain = _birth_data(brain, domain)
    origin = Path(origin).resolve()
    cached = _ORIGIN_CACHE.get(brain)
    if cached is not None and cached[0]() is origin_domain and cached[1] == birth_seal and cached[2] == origin:
        if _data_sha(cached[4]) == cached[5] and all(_file_identity(path) == identity for path, identity in cached[3]):
            return cached[4]
    source = prepare_basic_origin_read(brain, origin)
    try:
        if (source.metadata.get(FIELD) != birth or source.generation.get("metadata", {}).get(FIELD) != birth
                or source.metadata.get("substrate") != source.record["memory"]):
            raise BasicSourceIntegrityError("Basic immutable origin has another actual birth/plain-memory source")
        manifest = validate_ground_up_v3_training_manifest(source.metadata.get("ground_up_training_manifest"))
        receipt = validate_ground_up_v3_training_receipt(manifest.get("trainingReceipt"))
        initial = manifest.get("randomInitialization")
        if (type(initial) is not dict or initial.get("algorithm") != INITIALIZATION
                or initial.get("seed") != source.plan.seed or initial.get("parameterChecksum") != birth["parameterChecksum"]
                or initial.get("exactParameterCount") != birth["logicalParameters"]
                or receipt.get("parameterChecksumBefore") != birth["parameterChecksum"]):
            raise ValueError("Basic origin curriculum has no actual verified initial factory source")
        checksum = _source_checksum(source)
        if checksum != receipt.get("parameterChecksumAfter") or checksum != source.generation["metadata"].get("parameterChecksum"):
            raise BasicSourceIntegrityError("Basic origin learned bytes differ from its actual selected training receipt")
        curriculum = resolve_ground_up_curriculum_manifest(manifest)
        if curriculum is None or not brain._public_capability_origin_receipt_valid(manifest.get("publicCapabilityReadiness"), curriculum):
            raise ValueError("Basic origin has no matching typed native capability curriculum receipt")
        source.require()
        identities = tuple((path, identity) for path, _handle, identity, _sha_value in source.handles)
        facts = {"format": "omni-basic-native-origin", "version": 1,
            "parameterChecksum": checksum, "birthSha256": birth_seal,
            "stateGeneration": source.pointer["activeGeneration"], "learningHeadSha256": _data_sha(source.record["learningHead"]),
            "trainingManifestSha256": manifest["contentSha256"]}
    finally: source.close()
    # No descriptor/Source/callback/Tensor is kept by this cache. Real named
    # identities (including the selected MSS manifest) invalidate the DATA.
    _ORIGIN_CACHE[brain] = weakref.ref(origin_domain), birth_seal, origin, identities, facts, _data_sha(facts)
    return facts


def basic_origin_complete(brain, origin):
    try:
        return basic_origin_proof(brain, origin) is not None
    except (OSError, ValueError, KeyError, TypeError, BasicSourceIntegrityError):
        return False


class _BasicCreationData(Mapping):
    __hash__ = object.__hash__
    __eq__ = object.__eq__
    def __init__(self, key, brain, facts):
        if key is not _KEY: raise TypeError("Basic creation DATA has no caller-issued readiness")
        self.data = {"manifest": facts, "summary": {"format": "omni-basic-native-mss", "encoding": "omni-basic-radix3-g128-f16",
            "parameterChecksum": facts["parameterChecksum"], "stateGeneration": facts["stateGeneration"],
            "derivedTwoBitWeights": False}}
        _READINESS[self] = weakref.ref(brain), facts.copy()
    def __getitem__(self, name): return self.data[name]
    def __iter__(self): return iter(self.data)
    def __len__(self): return len(self.data)


def basic_creation_data(brain, origin):
    facts = basic_origin_proof(brain, origin)
    if facts is None: raise TypeError("Basic creation DATA needs its actual original native origin")
    return _BasicCreationData(_KEY, brain, facts)


def basic_creation_readiness(brain, value, origin):
    issued = _READINESS.get(value) if type(value) is _BasicCreationData else None
    facts = basic_origin_proof(brain, origin)
    if issued is None or issued[0]() is not brain or issued[1] != facts or value.data.get("manifest") != facts:
        raise TypeError("Basic native readiness requires its actual verified creation DATA")
    brain._validate_ground_up_training_manifest()
    return {"nativeCoreInitialized": True, "capabilityCurriculum": True, "toolTrainingRecorded": True,
        "modalitiesInitialized": True, "exactTernaryForward": True, "packedProvenance": True, "immutableRecoveryOrigin": True}


__all__ = ["basic_birth_metadata", "capture_basic_birth", "restore_basic_birth", "retire_basic_birth",
    "basic_origin_proof", "basic_origin_complete", "basic_creation_data", "basic_creation_readiness", "INITIALIZATION"]
