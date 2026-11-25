"""Actual plain memory roots inside one merged Basic domain.

The collection owns no generator, canonical store, optimizer or substitute
model. Every memory is the existing BasicNeuralSubstrate and every mutation
uses a real child BasicSubstrateBatch in the SAME enclosing Root snapshot.
Qualified module names are private aliases: original structural U8 bytes and
their original tile names are not rewritten when a parent is retained.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import re
import threading
import weakref

import torch

from .basic_packed_owner import BasicPackedOwner, BasicSourceIntegrityError, BasicOwnerCleanupPending, _tensor_binding


_KEY = object()
_COLLECTIONS, _BATCHES, _NAMESPACES = weakref.WeakSet(), weakref.WeakSet(), weakref.WeakSet()
_BY_DOMAIN, _ORIGINS, _BATCH_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_BINDINGS, _BINDING_ORIGINS, _RETURNS = weakref.WeakSet(), weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_PREFIXES, _NAMESPACE_ORIGINS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_COLLECTION_BINDINGS, _CHILDREN = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_COLLECTION_NAMESPACES = weakref.WeakKeyDictionary()
_DECLARATIONS = weakref.WeakKeyDictionary()
_CALLBACK_BINDINGS = weakref.WeakKeyDictionary()
_STRUCTURES = weakref.WeakKeyDictionary()
_CHILD_MEMORIES = weakref.WeakKeyDictionary()
_CALLBACK_RETURNS, _NAMESPACE_RESTORED = weakref.WeakSet(), weakref.WeakSet()
_SWAP_ORIGINS = weakref.WeakKeyDictionary()
_COLLECTION_GRANTS, _BINDING_GRANTS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_TRANSFER_RETURNS, _RESTORE_GRANTS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_COLLECTION_GRANT_ACKS, _BINDING_GRANT_ACKS = weakref.WeakKeyDictionary(), weakref.WeakKeyDictionary()
_CUSTODY = set()
_MODULE = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*\Z")


def _substrate():
    from . import basic_substrate
    return basic_substrate


def _source(source, domain, *, live=False):
    from .basic_connected_factory import require_basic_connected_source, require_basic_connected_memory_host
    return (require_basic_connected_source(source, domain) if live
            else require_basic_connected_memory_host(source, domain))


def _module(root, path):
    current = root
    for part in path.split("."):
        current = current._modules.get(part)
        if current is None:
            raise BasicSourceIntegrityError("Basic connected memory lost its actual structural module path")
    return current


def _require_grants(collection):
    actual = _COLLECTION_GRANTS.get(collection)
    if (collection.admission is not actual and not (collection.admission is None and actual is not None
            and _COLLECTION_GRANT_ACKS.get(collection) is actual)):
        raise BasicSourceIntegrityError("Basic memory collection replaced its actual original metadata admission")
    for binding in collection.bindings:
        original = _BINDING_GRANTS.get(binding)
        transferred = _TRANSFER_RETURNS.get(binding)
        if (binding.admission is not original and not (binding.admission is None and original is not None
                and (transferred is not None and transferred[1] is original
                    or _BINDING_GRANT_ACKS.get(binding) is original))):
            raise BasicSourceIntegrityError("Basic retained memory replaced its actual original structural admission")


def _close_collection_grant(collection):
    _require_grants(collection)
    actual = _COLLECTION_GRANTS.get(collection)
    if actual is not None:
        if _COLLECTION_GRANT_ACKS.get(collection) is not actual:
            actual.close()
            _COLLECTION_GRANT_ACKS[collection] = actual  # Actual close RETURN, before clearing mirrors.
        if collection.admission is not actual and collection.admission is not None:
            raise BasicSourceIntegrityError("Basic collection changed its actual admission during close")
        collection.admission = None
        _COLLECTION_GRANTS.pop(collection, None)
        _COLLECTION_GRANT_ACKS.pop(collection, None)


def _ack_structural_transfer(binding, memory, admission, tensor):
    if (_BINDING_GRANTS.get(binding) is not admission or binding.admission is not admission
            or memory is not binding.memory or memory._metadata_admission is not admission
            or memory._metadata_tensor is not tensor or admission.value is not tensor):
        raise BasicSourceIntegrityError("Basic structural admission has no actual same-object memory handoff")
    _TRANSFER_RETURNS[binding] = weakref.ref(memory), admission, weakref.ref(tensor), _tensor_binding(tensor)


class _MemoryBinding:
    """Private original-name mapping, never an imported constructor grant."""
    def __init__(self, key, collection, path, structure_key, stream, *, descriptor=None,
                 parent=None, old_path=None, old_key=None, region_id=None):
        if key is not _KEY or collection not in _COLLECTIONS:
            raise TypeError("Basic memory namespace needs its actual connected collection")
        if (type(path) is not str or not _MODULE.fullmatch(path) or not (path == "memory" or path.endswith(".memory"))
                or type(structure_key) is not str or type(stream) is not str):
            raise ValueError("Basic connected memory has another qualified original namespace")
        self.collection, self.path, self.structure_key, self.stream = collection, path, structure_key, stream
        self.descriptor, self.parent, self.old_path, self.old_key, self.region_id = descriptor, parent, old_path, old_key, region_id
        self.memory, self.tensor, self.admission = None, None, None
        _BINDINGS.add(self)
        _BINDING_ORIGINS[self] = (collection, path, structure_key, stream, descriptor,
            None if descriptor is None else _substrate()._state_digest(descriptor), parent, old_path, old_key, region_id)
        _PREFIXES[self] = "memory"

    def require(self, memory=None):
        original = _BINDING_ORIGINS.get(self)
        if (self not in _BINDINGS or original is None or self.collection not in _COLLECTIONS
                or (self.collection, self.path, self.structure_key, self.stream, self.descriptor) != original[:5]
                or (self.parent, self.old_path, self.old_key, self.region_id) != original[6:]
                or self.descriptor is not None and _substrate()._state_digest(self.descriptor) != original[5]
                or self not in self.collection.bindings or memory is not None and self.memory is not memory
                or self in _RETURNS and self.memory is not _RETURNS[self]):
            raise BasicSourceIntegrityError("Basic memory replaced its actual original connected namespace binding")
        self.collection.require()
        return self

    def qualified(self, role, index):
        self.require()
        if role not in ("vectors", "edges") or type(index) is not int or index < 0:
            raise ValueError("Basic memory has another exact tile role/index")
        return self.path + "." + role + ".blocks." + str(index)

    def raw_name(self, owner):
        self.require(self.memory)
        prefix = self.path + "."
        if type(owner) is not BasicPackedOwner or not owner.owner_id.startswith(prefix):
            raise BasicSourceIntegrityError("Basic memory tile is outside its actual private namespace")
        suffix = owner.owner_id[len(prefix):]
        if not re.fullmatch(r"(?:vectors|edges)\.blocks\.(?:0|[1-9][0-9]*)", suffix):
            raise BasicSourceIntegrityError("Basic memory tile has another actual canonical suffix")
        return _PREFIXES[self] + "." + suffix

    def owner_name(self, raw, role, index):
        self.require(self.memory)
        expected = _PREFIXES[self] + "." + role + ".blocks." + str(index)
        if raw != expected:
            raise BasicSourceIntegrityError("Basic retained structural bytes changed an original tile name/order")
        return self.qualified(role, index)

    @property
    def image_key(self):
        return "memory-structure" if self.path == "memory" else "connected-memory-" + self.path


def require_basic_connected_memory_binding(value, memory=None):
    if type(value) is not _MemoryBinding or value not in _BINDINGS:
        raise TypeError("Basic connected memory binding has no private original issuer")
    return value.require(memory)


def _original_stream(parent, path):
    """Resolve an EMPTY memory's stream without inventing an owner/seed."""
    from .basic_connected_layout import mapped_stream_id
    remaining, ancestry, regions = path, (), []
    while remaining.startswith("decoder.regions."):
        parts = remaining.split(".")
        if len(parts) < 4 or not parts[2].isdigit() or str(int(parts[2])) != parts[2]:
            raise ValueError("Basic memory ancestry has another exact source coordinate")
        index = int(parts[2]); metadata = parent.metadata_tree.get(ancestry)
        declarations = None if type(metadata) is not dict else metadata.get("connected_regions", {}).get("regions")
        if type(declarations) is not list or not 0 <= index < len(declarations):
            raise BasicSourceIntegrityError("Basic empty memory stream lost its actual original ancestor")
        regions.append(declarations[index]["regionId"])
        ancestry += (index,); remaining = ".".join(parts[3:])
    if remaining != "memory":
        raise ValueError("Basic original memory is not a complete regional root")
    stream = "root"
    for region in reversed(regions): stream = mapped_stream_id(region, stream)
    if not any(item[0] == stream for item in parent.rng_streams):
        raise BasicSourceIntegrityError("Basic retained empty memory omitted its actual original RNG bank stream")
    return stream


class BasicConnectedMemoryCollection:
    """Strong constructor/cleanup custody for genuine same-domain memories."""
    def __init__(self, key, source, domain, *, _namespace=None, _original=None):
        if key is not _KEY: raise TypeError("Basic memory collections have no public/JSON constructor")
        if _namespace is not None:
            self._prepare_namespace(source, domain, _namespace, _original)
            return
        _source(source, domain, live=True)
        if domain in _BY_DOMAIN:
            raise RuntimeError("Basic connected memory cannot replace another actual collection")
        self.source, self.domain, self.policy, self.pager = source, domain, domain.policy, domain.pager
        self.thread, self.phase, self.bindings, self.closed = threading.get_ident(), "constructing", [], False
        self.admission = None
        _COLLECTIONS.add(self); _BY_DOMAIN[domain] = self; _CUSTODY.add(self)
        _ORIGINS[self] = (source, domain, domain.policy, domain.pager, self.thread, self.bindings)
        S = _substrate()
        try:
            # Existing FILE metadata is already owned by its parent Source.
            # Admit new alias/descriptor containers before making those copies.
            selected = getattr(source, "selected_parent", None)
            if selected is not None:
                from .basic_connected_source import require_basic_connected_parent
                require_basic_connected_parent(selected)
                if getattr(source, "record", None) is not selected.record:
                    raise TypeError("Basic cold memories lost their actual selected Root FD record")
                count = 1 + len(selected.record["regionalMemories"])
                names = sum(len(item["name"].encode("utf-8")) + 512 for item in selected.owners)
            else:
                count = 1 + sum(1 + len(parent.record.get("regionalMemories", ())) for parent in source.parents)
                names = sum(len(item["name"].encode("utf-8")) + 512 for parent in source.parents for item in parent.owners)
            actual_admission = S._Admission(self.policy)
            _COLLECTION_GRANTS[self] = actual_admission  # BEFORE mirror/store/reserve callbacks.
            self.admission = actual_admission
            actual_admission.reserve(S._safe_bytes(65536 + 16384 * count + 16 * names), "Basic actual multi-memory namespace metadata")
            _require_grants(self)
            _source(source, domain, live=True)
            root = _MemoryBinding(_KEY, self, "memory", "basic.memory.structure", "root",
                descriptor=None if selected is None else selected.record["memory"],
                parent=selected, old_path=None if selected is None else "memory",
                old_key=None if selected is None else "basic.memory.structure")
            self.bindings.append(root)
            from .basic_connected_state import retained_memory_records
            from .basic_connected_layout import mapped_stream_id
            if selected is not None:
                for record in selected.record["regionalMemories"]:
                    self.bindings.append(_MemoryBinding(_KEY, self, record["modulePath"], record["structureKey"],
                        _original_stream(selected, record["modulePath"]), descriptor=record["descriptor"], parent=selected,
                        old_path=record["modulePath"], old_key=record["structureKey"], region_id=record["regionId"]))
            else:
                for index, (parent, region) in enumerate(zip(source.parents, source.descriptor["regions"])):
                    records = retained_memory_records(index, region["regionId"], parent.record)
                    originals = [("memory", "basic.memory.structure")] + [
                        (item["modulePath"], item["structureKey"]) for item in parent.record.get("regionalMemories", ())]
                    for record, (old_path, old_key) in zip(records, originals):
                        stream = mapped_stream_id(region["regionId"], _original_stream(parent, old_path))
                        self.bindings.append(_MemoryBinding(_KEY, self, record["modulePath"], record["structureKey"], stream,
                            descriptor=record["descriptor"], parent=parent, old_path=old_path, old_key=old_key, region_id=region["regionId"]))
            self.declarations = tuple(declaration for binding in self.bindings if binding.descriptor is not None
                for declaration in S.parse_basic_substrate_record(binding.descriptor, module_path=binding.path))
            _DECLARATIONS[self] = self.declarations
            _COLLECTION_BINDINGS[self] = tuple(self.bindings)
            for binding in self.bindings:
                memory = S.BasicNeuralSubstrate.__new__(S.BasicNeuralSubstrate)
                binding.memory = memory
                S._CONNECTED_BINDINGS[memory] = binding  # Before its FIRST real admission.
                descriptor = binding.descriptor
                dimensions = source.config.vsa_dim if descriptor is None else descriptor["dimensions"]
                seed = source.config.seed if descriptor is None else descriptor["seed"]
                S.BasicNeuralSubstrate.__init__(memory, S._KEY, domain, dimensions, seed, None, _connected_binding=binding)
                _RETURNS[binding] = memory
            self.require()
        except BaseException as error:
            error.retirement_owner = self
            raise

    def _prepare_namespace(self, source, domain, namespace, original):
        from .basic_training_namespace import require_basic_namespace_preparation
        require_basic_namespace_preparation(namespace)
        require_basic_connected_memory_collection(original, namespace.original)
        if (namespace.private_domain is not domain or original.source is not source or domain in _BY_DOMAIN):
            raise TypeError("Basic private memories require their actual original namespace/collection")
        _source(source, domain)
        self.source, self.domain, self.policy, self.pager = source, domain, domain.policy, domain.pager
        self.thread, self.phase, self.bindings, self.closed = threading.get_ident(), "namespace", [], False
        self.admission = None
        _COLLECTIONS.add(self); _BY_DOMAIN[domain] = self; _CUSTODY.add(self)
        _ORIGINS[self] = (source, domain, domain.policy, domain.pager, self.thread, self.bindings)
        _COLLECTION_NAMESPACES[self] = namespace, original
        S = _substrate()
        names = sum(len(owner.owner_id.encode("utf-8")) + 512 for binding in original.bindings
            for owner in binding.memory._ordered_owners())
        actual_admission = S._Admission(self.policy)
        _COLLECTION_GRANTS[self] = actual_admission
        self.admission = actual_admission
        actual_admission.reserve(S._safe_bytes(65536 + 16384 * len(original.bindings) + 16 * names),
            "Basic actual private multi-memory namespace metadata")
        _require_grants(self)
        require_basic_namespace_preparation(namespace); original.require()
        for before in original.bindings:
            binding = _MemoryBinding(_KEY, self, before.path, before.structure_key, before.stream,
                descriptor=before.memory._record(), parent=before.parent, old_path=before.old_path,
                old_key=before.old_key, region_id=before.region_id)
            _PREFIXES[binding] = _PREFIXES[before]
            self.bindings.append(binding)
        _COLLECTION_BINDINGS[self] = tuple(self.bindings)
        self.declarations = tuple(declaration for binding in self.bindings
            for declaration in S.parse_basic_substrate_record(binding.descriptor, module_path=binding.path))
        _DECLARATIONS[self] = self.declarations

    def require(self):
        original = _ORIGINS.get(self)
        if (self not in _COLLECTIONS or self.closed or original is None
                or (self.source, self.domain, self.policy, self.pager, self.thread, self.bindings) != original
                or self.domain.policy is not self.policy or self.domain.pager is not self.pager
                or self.thread != threading.get_ident() or _BY_DOMAIN.get(self.domain) is not self
                or self in _COLLECTION_BINDINGS and tuple(self.bindings) != _COLLECTION_BINDINGS[self]
                or self in _DECLARATIONS and self.declarations is not _DECLARATIONS[self]):
            raise BasicSourceIntegrityError("Basic memory collection lost its original one-domain binding")
        _source(self.source, self.domain)
        _require_grants(self)
        return self

    def bind_owner(self, source, owner):
        self.require(); _source(self.source, self.domain, live=True)
        from .basic_native_factory import _DeferredOwnerCustody, _DEFERRED, _CONV_RETURNS
        if (type(source) is not _DeferredOwnerCustody or source not in _DEFERRED or source.domain is not self.domain
                or source.owner is not owner or _CONV_RETURNS.get(source) is not owner or owner not in self.domain._children
                or type(owner) is not BasicPackedOwner or owner._policy is not self.policy or owner._pager is not self.pager
                or not owner._native_loading_checkpoint or self.phase != "constructing"):
            raise BasicSourceIntegrityError("Basic regional memory needs its actual same-domain deferred initializer RETURN")
        declaration = next((item for item in self.declarations if item.qualified_name == owner.owner_id), None)
        if declaration is None or source.declaration != declaration or owner.layout != declaration.layout:
            raise ValueError("Basic regional memory returned another canonical owner recipe")
        binding = next(item for item in self.bindings if owner.owner_id.startswith(item.path + "."))
        suffix = owner.owner_id[len(binding.path) + 1:].split(".")
        if len(suffix) != 3 or suffix[0] not in ("vectors", "edges") or suffix[1] != "blocks":
            raise ValueError("Basic regional memory tile has another qualified role")
        index = int(suffix[2]); memory = binding.memory
        tiles = memory.neuron_vectors._tiles if suffix[0] == "vectors" else memory.synapses._tiles
        if index != len(tiles) or suffix[2] != str(index):
            raise ValueError("Basic regional memory tiles must bind in exact original order")
        registry = memory._module_root._modules[suffix[0]]._modules["blocks"]
        if suffix[2] in registry._modules: raise RuntimeError("Basic regional memory refuses another actual owner")
        tiles.append(owner); registry.add_module(suffix[2], owner)
        return owner

    def install_namespaces(self):
        self.require()
        private = _COLLECTION_NAMESPACES.get(self)
        if private is None: _source(self.source, self.domain, live=True)
        else:
            from .basic_training_namespace import require_basic_namespace_preparation
            require_basic_namespace_preparation(private[0])
        for binding in self.bindings:
            memory = binding.memory
            if _RETURNS.get(binding) is not memory:
                raise BasicOwnerCleanupPending(self, RuntimeError("Basic memory retains a partial actual constructor"))
            parts = binding.path.split("."); parent = self.domain._root
            for part in parts[:-1]:
                parent = parent._modules.get(part)
                if parent is None: raise BasicSourceIntegrityError("Basic retained memory has no actual constructed regional parent")
            previous = parent._modules.get(parts[-1])
            if previous is not None and previous is not memory._module_root:
                if private is None:
                    raise BasicSourceIntegrityError("Basic connected memory cannot overwrite another actual structural root")
                frame = _substrate()._NAMESPACE_FRAMES.get(private[0])
                require_basic_connected_memory_namespace(frame)
                before, after = _namespace_memory_pair(frame, binding.path)
                if (frame.private_collection is not self or after is not binding
                        or previous is not before.memory._module_root
                        or _private_memory_root(frame, before, after) is not memory._module_root):
                    raise BasicSourceIntegrityError("Basic private memory can replace only its exact original constructor root")
                if binding.path != "memory":
                    entry = next((entry for entry in _SWAP_ORIGINS.get(frame, ()) if entry[4] is binding), None)
                    if entry is None or entry[0] is not parent or entry[1] is not previous:
                        raise BasicSourceIntegrityError("Basic private memory lost its pre-store original regional pointer")
            parent.add_module(parts[-1], memory._module_root)
            self.domain._nodes.update({binding.path + ("." + name if name else ""): value
                for name, value in memory._module_root.named_modules()})
            memory._namespace_attached = True
        return self

    def install_region_bindings(self):
        """Existing connected recall/learning callbacks, actual same memories."""
        self.require()
        from .connected_regions import NativeRegion
        from .connected_recall_binding import ConnectedRecallBinding
        callbacks = _CALLBACK_BINDINGS.setdefault(self, {})
        for binding in self.bindings:
            if binding.path == "memory": continue
            region = _module(self.domain._root, binding.path.rsplit(".", 1)[0])
            if type(region) is not NativeRegion:
                raise TypeError("Basic retained memory has no actual original NativeRegion")
            memory = _substrate().require_basic_substrate(binding.memory, self.domain)
            recall = ConnectedRecallBinding(memory, region.config.working_memory_slots)
            def learn(cue, *, event_key, importance, actual=memory):
                with actual._batch().mutation():
                    return actual.learn_vector(cue, fingerprint=event_key, kind="connected-experience",
                        source="shared-neural-workspace", importance=importance)
            callbacks[binding.path] = region, recall, learn  # BEFORE either pointer store.
            object.__setattr__(region, "_recall", recall)
            object.__setattr__(region, "_learn_memory", learn)
        _CALLBACK_RETURNS.add(self)  # Real complete installer RETURN frontier.
        return self

    def adopt_structures(self):
        self.require(); _source(self.source, self.domain, live=True)
        if self.phase != "constructing": raise RuntimeError("Basic connected topology can be adopted only once from its actual source")
        S = _substrate()
        for binding in self.bindings:
            if binding.parent is None: continue
            reader = binding.parent.readers["plasticity"]
            spec = reader.specs.get(binding.old_key)
            size = binding.descriptor["topologyBytes"]
            if size == 0:
                if spec is not None: raise ValueError("Basic empty memory has an unexpected structural tensor")
                binding.memory._restore_structure(None, dict(self.domain._owners), self.source)
                continue
            if spec is None or spec.dtype != torch.uint8 or spec.shape != (size,) or spec.byte_count != size:
                raise ValueError("Basic original sparse memory omitted its exact U8 structural role")
            admission = S._Admission(self.policy)
            if binding in _BINDING_GRANTS: raise RuntimeError("Basic structural source cannot replace an earlier actual admission")
            _BINDING_GRANTS[binding] = admission  # Original custody precedes the public mirror.
            binding.admission = admission
            admission.reserve(S._safe_bytes(16 * size + 16384), "Basic retained exact structural U8 and parse custody")
            _require_grants(self)
            _source(self.source, self.domain, live=True)
            raw = bytearray(size); offset = 0; digest = hashlib.sha256()
            for chunk in reader.byte_chunks(binding.old_key):
                if offset + len(chunk) > size: raise ValueError("Basic original structural tensor exceeded its real FD extent")
                raw[offset:offset + len(chunk)] = chunk; digest.update(chunk); offset += len(chunk)
            expected = binding.parent.tensor_digests.get(("plasticity", binding.old_key))
            if offset != size or digest.hexdigest() != expected:
                raise BasicSourceIntegrityError("Basic original structural U8 differs from its actual selected FD")
            payload = json.loads(raw.decode("utf-8"))
            names = [(role, index, name) for role, key in (("vectors", "vectorTiles"), ("edges", "edgeTiles"))
                for index, name in enumerate(payload.get(key, ()))]
            prefixes = set()
            for role, index, name in names:
                suffix = "." + role + ".blocks." + str(index)
                if type(name) is not str or not name.endswith(suffix):
                    raise ValueError("Basic original structural name changed its exact tile role/index")
                prefixes.add(name[:-len(suffix)])
            if len(prefixes) > 1 or any(not _MODULE.fullmatch(prefix) for prefix in prefixes):
                raise ValueError("Basic original structural memory has aliased namespace coordinates")
            if prefixes: _PREFIXES[binding] = next(iter(prefixes))
            binding.tensor = torch.frombuffer(raw, dtype=torch.uint8); admission.value = binding.tensor
            _STRUCTURES[binding] = binding.tensor, _tensor_binding(binding.tensor), expected
            _source(self.source, self.domain, live=True)
            binding.memory._restore_structure(binding.tensor, dict(self.domain._owners), self.source)
            binding.memory._metadata_tensor, binding.memory._metadata_admission = binding.tensor, admission
            binding.memory._require_sealed_metadata()
            if binding.memory._record() != binding.descriptor:
                raise BasicSourceIntegrityError("Basic retained sparse memory changed its exact current owner/structure recipe")
            # The actual memory now owns the SAME tensor/grant. Do not pin a
            # stale original structural generation through this source slot.
            _ack_structural_transfer(binding, binding.memory, admission, binding.tensor)
            _STRUCTURES.pop(binding, None)
            binding.tensor = binding.admission = None
        self.install_region_bindings()
        self.phase = "ready"
        return self

    def prepare_close(self):
        self.require()
        for binding in self.bindings:
            memory = binding.memory
            if memory is not None and memory in _substrate()._SUBSTRATES and not memory._closed:
                _substrate().prepare_basic_substrate_close(memory, self.domain)
        return self

    def retire_metadata(self):
        self.require()
        # Root-last preserves the ordinary root lookup until every retained
        # memory has its own real owner/metadata close acknowledgements.
        for binding in reversed(self.bindings):
            memory = binding.memory
            if memory is not None and memory in _substrate()._SUBSTRATES and not memory._closed:
                binding.tensor = None
                _STRUCTURES.pop(binding, None)
                _substrate().retire_basic_substrate_metadata(memory, self.domain)
            actual = _BINDING_GRANTS.get(binding)
            if actual is not None:
                _require_grants(self)
                _STRUCTURES.pop(binding, None)
                binding.tensor = None
                if _BINDING_GRANT_ACKS.get(binding) is not actual:
                    actual.close()
                    _BINDING_GRANT_ACKS[binding] = actual
                _require_grants(self)
                binding.admission = None
                _BINDING_GRANTS.pop(binding, None); _TRANSFER_RETURNS.pop(binding, None)
                _BINDING_GRANT_ACKS.pop(binding, None)
            for actual in _RESTORE_GRANTS.get(binding, ()):
                actual.close()
            _RESTORE_GRANTS.pop(binding, None)
        _close_collection_grant(self)
        self.closed, self.phase = True, "closed"
        for binding in self.bindings:
            _BINDING_ORIGINS.pop(binding, None); _PREFIXES.pop(binding, None); _RETURNS.pop(binding, None)
            _STRUCTURES.pop(binding, None); _BINDING_GRANTS.pop(binding, None)
            _TRANSFER_RETURNS.pop(binding, None); _RESTORE_GRANTS.pop(binding, None)
            _BINDING_GRANT_ACKS.pop(binding, None)
        _COLLECTION_BINDINGS.pop(self, None); _COLLECTION_NAMESPACES.pop(self, None)
        _DECLARATIONS.pop(self, None); _CALLBACK_BINDINGS.pop(self, None); _ORIGINS.pop(self, None)
        _BY_DOMAIN.pop(self.domain, None); _CUSTODY.discard(self)


def prepare_basic_connected_memories(source, domain):
    return BasicConnectedMemoryCollection(_KEY, source, domain)


def require_basic_connected_memory_collection(value, domain=None):
    if type(value) is not BasicConnectedMemoryCollection or value not in _COLLECTIONS:
        raise TypeError("Basic connected memories lack their actual private collection issuer")
    value.require()
    if domain is not None and value.domain is not domain:
        raise BasicSourceIntegrityError("Basic connected memory collection belongs to another domain")
    return value


def basic_connected_memory_collection(domain):
    value = _BY_DOMAIN.get(domain)
    return None if value is None else require_basic_connected_memory_collection(value, domain)


def basic_connected_memory_roots(domain):
    value = basic_connected_memory_collection(domain)
    if value is None: return ()
    S = _substrate(); result = []
    private = _COLLECTION_NAMESPACES.get(value)
    preparing = ((value.phase == "constructing" and domain._phase == "deferred" and not domain._rng_ready)
        or private is not None and private[0].phase == "preparing")
    for binding in value.bindings:
        binding.require()
        memory = binding.memory
        if memory is None or memory not in S._SUBSTRATES:
            if not preparing: raise BasicSourceIntegrityError("Basic completed collection omitted an actual memory constructor")
            continue  # Metadata-only original partial constructor, not coverage.
        result.append((binding.path, S.require_basic_substrate(memory, domain)))
    return tuple(result)


def _namespace_memory_pair(frame, path):
    require_basic_connected_memory_namespace(frame)
    private = frame.private_collection
    if private is None:
        private = _BY_DOMAIN.get(frame.private_domain)
    if (private is None or _COLLECTION_NAMESPACES.get(private) != (frame.namespace, frame.original)):
        raise TypeError("Basic memory tree has no actual original/private collection pair")
    private.require(); frame.original.require()
    before = next((binding for binding in frame.original.bindings if binding.path == path), None)
    after = next((binding for binding in private.bindings if binding.path == path), None)
    if before is None or after is None:
        raise BasicSourceIntegrityError("Basic memory COW tree changed its original qualified namespace")
    before.require(); after.require()
    return before, after


def _private_memory_root(frame, before, after):
    """Only the real child namespace initializer RETURN supplies this alias."""
    S = _substrate()
    child = next((child for child in frame.frames if child.source_memory is before.memory), None)
    if child is None: return None
    if not basic_connected_memory_namespace_member(frame, child):
        raise TypeError("Basic memory tree borrowed another actual child namespace")
    child.require_identity()
    returned = S._NAMESPACE_RETURNS.get(child)
    if returned is None: return None
    if (returned[0] is not after.memory or returned[1] is not after.memory._module_root
            or _RETURNS.get(after) is not returned[0] or S._CONNECTED_BINDINGS.get(returned[0]) is not after):
        raise BasicSourceIntegrityError("Basic memory tree changed its actual private child constructor RETURN")
    return S.basic_substrate_module_root(returned[0])


def basic_connected_memory_tree_roots(domain):
    """Authenticated aliases for forest normalization, NOT owner coverage.

    The existing COW wrapper shares retained region objects with the original
    graph. A private installer may therefore temporarily replace their memory
    container pointers. Only the exact original/private initializer roots are
    omitted from structural comparison, after their CURRENT pointer is checked.
    """
    collection = basic_connected_memory_collection(domain)
    if collection is None: return ()
    S = _substrate()
    namespace = domain._namespace
    frame = None if namespace is None else S._NAMESPACE_FRAMES.get(namespace)
    if type(frame) is not BasicConnectedMemoryNamespace or frame not in _NAMESPACES:
        result = []
        for path, memory in basic_connected_memory_roots(domain):
            root = S.basic_substrate_module_root(memory)
            parent = domain._root if path == "memory" else _module(domain._root, path.rsplit(".", 1)[0])
            current = parent._modules.get("memory")
            if (current is None and collection.phase == "constructing" and domain._phase == "deferred"
                    and not domain._rng_ready and domain._restore_guard is collection.source and domain._restoring):
                _source(collection.source, domain, live=True)
                continue  # Actual deferred constructor has not installed this container yet.
            if current is not root:
                raise BasicSourceIntegrityError("Basic forest memory pointer is not its actual bound constructor root")
            result.append((path, root))
        return tuple(result)
    require_basic_connected_memory_namespace(frame)
    from .basic_training_namespace import BasicTrainingNamespace, _ISSUED, _BINDINGS, _TREES
    origin = _BINDINGS.get(namespace) if type(namespace) is BasicTrainingNamespace else None
    tree = _TREES.get(namespace)
    if (namespace not in _ISSUED or origin is None or origin[0] is not frame.original.domain
            or origin[1] is not frame.original.policy or origin[2] != threading.get_ident()
            or namespace.original is not frame.original.domain or namespace.private_domain is not frame.private_domain
            or namespace.brain is not origin[4] or namespace.original._namespace is not namespace
            or domain not in (namespace.original, namespace.private_domain)
            or namespace.phase not in ("preparing", "active", "failed", "closing")
            or tree is None or tree[0] is not frame.private_domain or frame.private_domain._root is not tree[1]
            or tree[1]._modules is not tree[2] or frame.private_domain._nodes is not tree[3]):
        raise TypeError("Basic normalized memory tree lost its actual issued COW wrapper")
    restored = frame in _NAMESPACE_RESTORED
    if restored or namespace.phase == "closing":
        from .basic_training_namespace import require_basic_namespace_retirement
        require_basic_namespace_retirement(namespace)
    private = frame.private_collection or _BY_DOMAIN.get(frame.private_domain)
    if namespace.phase == "active" and (private is None or private not in _CALLBACK_RETURNS):
        raise BasicSourceIntegrityError("Basic active memory tree lacks its actual complete private installer RETURN")
    result = []
    for before in frame.original.bindings:
        before.require()
        original_root = S.basic_substrate_module_root(before.memory)
        result.append((before.path, original_root))
        after = None if private is None else next((binding for binding in private.bindings if binding.path == before.path), None)
        private_root = None if after is None else _private_memory_root(frame, before, after)
        if private_root is not None: result.append((before.path, private_root))
        if before.path == "memory":
            if namespace.original._root._modules.get("memory") is not original_root:
                raise BasicSourceIntegrityError("Basic COW changed the actual original top memory wrapper")
            current = frame.private_domain._root._modules.get("memory")
        else:
            region = _module(namespace.original._root, before.path.rsplit(".", 1)[0])
            if _module(frame.private_domain._root, before.path.rsplit(".", 1)[0]) is not region:
                raise BasicSourceIntegrityError("Basic COW replaced a retained regional module")
            entry = next((entry for entry in _SWAP_ORIGINS.get(frame, ()) if entry[4] is after), None)
            if entry is not None and (entry[0] is not region or entry[1] is not original_root):
                raise BasicSourceIntegrityError("Basic COW memory pointer differs from its immutable pre-store receipt")
            if private_root is not None and entry is None and region._modules.get("memory") is private_root:
                raise BasicSourceIntegrityError("Basic COW memory was installed before its original regional pointer was retained")
            current = region._modules.get("memory")
        expected = original_root if restored and before.path != "memory" else private_root if namespace.phase == "active" else None
        if expected is not None:
            if current is not expected:
                raise BasicSourceIntegrityError("Basic current COW memory root is not its actual private/restored pointer")
        elif current is not original_root and (private_root is None or current is not private_root):
            raise BasicSourceIntegrityError("Basic memory preparation/cleanup acquired an unissued container")
    return tuple(result)


def basic_connected_memory_stream(domain, memory):
    value = basic_connected_memory_collection(domain)
    if value is None: return None
    binding = _substrate()._CONNECTED_BINDINGS.get(memory)
    require_basic_connected_memory_binding(binding, memory)
    if binding.collection is not value: raise TypeError("Basic memory random draw belongs to another actual collection")
    return binding.stream


def basic_connected_memory_owner_stream(domain, owner):
    value = basic_connected_memory_collection(domain)
    if value is None: return None
    from .basic_native_factory import _OWNER_DOMAINS
    if _OWNER_DOMAINS.get(owner) is not domain: raise TypeError("Basic memory stream has another actual owner/domain")
    for binding in value.bindings:
        if binding.memory is not None and owner in binding.memory._ordered_owners(): return binding.stream
    return None


def basic_connected_memory_tensors(domain):
    value = basic_connected_memory_collection(domain)
    if value is None: return {}
    result = {}
    for binding in value.bindings:
        memory = _substrate().require_basic_substrate(binding.memory, domain)
        memory._require_sealed_metadata()
        if memory._metadata_tensor is not None: result[binding.structure_key] = memory._metadata_tensor
    return result


def basic_connected_memory_records(domain):
    value = basic_connected_memory_collection(domain)
    if value is None: return ()
    records = []
    for binding in value.bindings:
        memory = _substrate().require_basic_substrate(binding.memory, domain)
        memory._require_sealed_metadata()
        if binding.path != "memory": records.append({"regionId": binding.region_id, "modulePath": binding.path,
            "structureKey": binding.structure_key, "descriptor": memory._record()})
    return tuple(records)


def basic_connected_memory_module_at(domain, path):
    value = basic_connected_memory_collection(domain)
    if value is None or not any(binding.path == path for binding in value.bindings):
        raise TypeError("Basic memory module lookup has no actual bound namespace")
    return _module(domain._root, path)


def require_basic_connected_memory_callbacks(domain):
    """Check actual constructor pointers; never grant a learner/read source."""
    collection = basic_connected_memory_collection(domain)
    if collection is None: return
    actual, before, frame = collection, None, None
    namespace = getattr(domain, "_namespace", None)
    if namespace is not None:
        candidate = _substrate()._NAMESPACE_FRAMES.get(namespace)
        if type(candidate) is BasicConnectedMemoryNamespace and candidate in _NAMESPACES:
            frame = require_basic_connected_memory_namespace(candidate)
            from .basic_training_namespace import BasicTrainingNamespace, _ISSUED, _BINDINGS
            origin = _BINDINGS.get(namespace) if type(namespace) is BasicTrainingNamespace else None
            if (namespace not in _ISSUED or origin is None or origin[0] is not frame.original.domain
                    or domain not in (namespace.original, namespace.private_domain)
                    or namespace.original._namespace is not namespace):
                raise TypeError("Basic memory callback COW lost its actual original namespace issuer")
            before = frame.original
            if frame in _NAMESPACE_RESTORED:
                from .basic_training_namespace import require_basic_namespace_retirement
                require_basic_namespace_retirement(namespace)
                actual = before
            elif frame.private_collection is not None:
                actual = frame.private_collection
    issued = _CALLBACK_BINDINGS.get(actual, {})
    old = _CALLBACK_BINDINGS.get(before, {}) if before is not None else {}
    expected = {binding.path for binding in actual.bindings if binding.path != "memory"}
    if set(issued) - expected or actual in _CALLBACK_RETURNS and set(issued) != expected:
        raise BasicSourceIntegrityError("Basic memory callback inventory differs from its actual completed constructor")
    for path in expected:
        entry = issued.get(path)
        if entry is None:
            # Only a genuine in-progress constructor/private preparation may
            # still hold its original field pointers. Ready has no such arm.
            if frame is None:
                if actual.phase != "constructing" or actual.domain._rng_ready:
                    raise BasicSourceIntegrityError("Basic memory callbacks were never actually installed")
            elif namespace.phase not in ("preparing", "closing"):
                raise BasicSourceIntegrityError("Basic active private memory omitted an actual callback binding")
            entry = old.get(path)
            region = _module(domain._root, path.rsplit(".", 1)[0])
            recall, learn = (None, None) if entry is None else entry[1:]
        else:
            region, recall, learn = entry
            if _module(domain._root, path.rsplit(".", 1)[0]) is not region:
                raise BasicSourceIntegrityError("Basic memory callback changed its actual regional module")
        if region.__dict__.get("_recall") is not recall or region.__dict__.get("_learn_memory") is not learn:
            raise BasicSourceIntegrityError("Basic regional recall/learning callback is not its actual private constructor return")


def require_basic_connected_memory_restore(memory, actor, tensor):
    binding = _substrate()._CONNECTED_BINDINGS.get(memory)
    require_basic_connected_memory_binding(binding, memory)
    collection, domain = binding.collection, binding.collection.domain
    _source(collection.source, domain, live=True)
    if (actor is not collection.source or domain._restore_guard is not actor or not domain._restoring
            or domain._phase != "deferred" or collection.phase != "constructing" or tensor is not binding.tensor):
        raise TypeError("Basic retained topology has no actual original FILE-source restoration issuer")
    if tensor is not None:
        original = _STRUCTURES.get(binding)
        if (original is None or tensor is not original[0] or binding.admission is None
                or binding.admission.value is not tensor or _tensor_binding(tensor) != original[1]
                or hashlib.sha256(tensor.numpy().tobytes()).hexdigest() != original[2]
                or binding.parent.tensor_digests.get(("plasticity", binding.old_key)) != original[2]):
            raise BasicSourceIntegrityError("Basic retained topology replaced its actual pre-admitted original FD bytes")
    elif binding.descriptor is not None and binding.descriptor["topologyBytes"] != 0:
        raise BasicSourceIntegrityError("Basic nonempty retained topology cannot borrow a fresh empty source")
    return binding


def restore_basic_connected_memory_state(domain, root_record, regional_records, tensors, restore_guard):
    """Restore current U8 around actual ALREADY hydrated canonical owners.

    This accepts only the existing live Root restore guard and an already
    privately issued collection. Descriptor7/JSON does not create that issuer,
    owner forest, RNG bank, second store or a deferred initialization return.
    """
    from .basic_native_state import require_basic_restore_guard
    require_basic_restore_guard(restore_guard, domain)
    collection = basic_connected_memory_collection(domain)
    if (collection is None or domain._restore_guard is not restore_guard or not domain._restoring
            or restore_guard.record.get("memory") != root_record
            or restore_guard.record.get("regionalMemories") != regional_records
            or type(tensors) is not dict or type(regional_records) is not list):
        raise TypeError("Basic multi-memory state has no actual selected same-Root restore issuer")
    by_path = {item["modulePath"]: item for item in regional_records}
    if len(by_path) != len(regional_records) or set(by_path) != {binding.path for binding in collection.bindings if binding.path != "memory"}:
        raise ValueError("Basic recovered regional memories changed their actual complete namespace closure")
    S = _substrate()
    for binding in collection.bindings:
        record = root_record if binding.path == "memory" else by_path[binding.path]["descriptor"]
        if binding.path != "memory" and (by_path[binding.path]["structureKey"] != binding.structure_key
                or by_path[binding.path]["regionId"] != binding.region_id):
            raise ValueError("Basic recovered memory changed its actual structural/RNG coordinate")
        declarations = S.parse_basic_substrate_record(record, module_path=binding.path)
        if tuple(item.qualified_name for item in declarations) != tuple(owner.owner_id for owner in binding.memory._ordered_owners()):
            raise BasicSourceIntegrityError("Basic recovered memory omitted or replaced a real canonical tile")
        tensor = tensors.get(binding.structure_key)
        if record["topologyBytes"] == 0:
            if tensor is not None: raise ValueError("Basic empty recovered memory has an unexpected raw structural role")
            binding.memory._restore_structure(None, dict(domain._owners), restore_guard)
            continue
        if (type(tensor) is not torch.Tensor or tensor.dtype != torch.uint8 or tensor.device.type != "cpu"
                or not tensor.is_contiguous() or tensor.shape != (record["topologyBytes"],)):
            raise TypeError("Basic recovered memory needs its actual exact CPU U8 role")
        admission = S._Admission(domain.policy)
        _RESTORE_GRANTS.setdefault(binding, []).append(admission)
        binding.memory._retired_metadata.append(admission)
        admission.reserve(S._safe_bytes(16 * tensor.numel() + 16384), "Basic current regional sparse topology custody")
        require_basic_restore_guard(restore_guard, domain); collection.require()
        raw = tensor.numpy().tobytes(); payload = json.loads(raw.decode("utf-8"))
        specification = next((item for item in restore_guard.record.get("activity", ())
            if item.get("key") == binding.structure_key), None)
        if (specification is None or specification.get("dtype") != "torch.uint8"
                or specification.get("shape") != [tensor.numel()] or specification.get("bytes") != tensor.numel()
                or specification.get("sha256") != hashlib.sha256(raw).hexdigest()):
            raise BasicSourceIntegrityError("Basic recovered structural role differs from its actual selected Root digest")
        if S._json(payload) != raw: raise ValueError("Basic recovered structural bytes are not their exact canonical original DATA")
        prefixes = set()
        for role, key in (("vectors", "vectorTiles"), ("edges", "edgeTiles")):
            for index, name in enumerate(payload.get(key, ())):
                suffix = "." + role + ".blocks." + str(index)
                if type(name) is not str or not name.endswith(suffix):
                    raise ValueError("Basic recovered sparse memory changed an original tile address")
                prefixes.add(name[:-len(suffix)])
        if len(prefixes) > 1 or any(not _MODULE.fullmatch(value) for value in prefixes):
            raise ValueError("Basic recovered original memory namespace is aliased")
        if prefixes: _PREFIXES[binding] = next(iter(prefixes))
        binding.memory._restore_structure(tensor, dict(domain._owners), restore_guard)
        previous = binding.memory._metadata_admission
        if previous is not None and previous not in binding.memory._retired_metadata:
            binding.memory._retired_metadata.append(previous)
        admission.value = tensor
        binding.memory._metadata_tensor, binding.memory._metadata_admission = tensor, admission
        binding.memory._retired_metadata.remove(admission)
        binding.memory._require_sealed_metadata()
        if binding.memory._record() != record:
            raise BasicSourceIntegrityError("Basic current regional memory differs from the actual selected Root state")
    collection.install_region_bindings()
    collection.phase = "ready"
    return collection


class BasicConnectedMemoryBatch:
    """A closed collection of REAL child batches in one actual snapshot.

    This does not imitate BasicSubstrateBatch. Child issuers, mutations,
    beforeimages, receipts and appended owners remain the existing concrete
    class; common Root code recognizes this separate aggregate participant.
    """
    def __init__(self, key, snapshot, collection):
        if key is not _KEY: raise TypeError("Basic connected batch has no public issuer")
        from .basic_batch_snapshot import require_basic_batch_snapshot
        require_basic_batch_snapshot(snapshot, collection.domain)
        require_basic_connected_memory_collection(collection, snapshot.domain)
        self.snapshot, self.domain, self.collection = snapshot, snapshot.domain, collection
        self.thread, self.token, self.children, self.closed = threading.get_ident(), snapshot.source_token, [], False
        self.original_owners = tuple(self.domain._owners.items())
        self._current_owners = self.original_owners
        _BATCHES.add(self); _CUSTODY.add(self)
        _BATCH_ORIGINS[self] = (weakref.ref(snapshot), weakref.ref(snapshot.domain), weakref.ref(collection),
            self.thread, self.token, id(self.children))
        snapshot._memory = self  # BEFORE any real child constructor/callback.
        S = _substrate()
        try:
            for binding in collection.bindings:
                S.BasicSubstrateBatch(S._KEY, snapshot, binding.memory, _collection=self)
            _CHILDREN[self] = tuple(weakref.ref(child) for child in self.children)
        except BaseException as error:
            error.retirement_owner = self
            raise

    @property
    def step(self): return self.snapshot._step

    @property
    def current_owners(self): return self._current_owners

    @current_owners.setter
    def current_owners(self, value):
        self._current_owners = value
        for child in self.children: child.current_owners = value

    @property
    def images(self): return tuple(item for child in self.children for item in child.images)

    @property
    def byte_count(self): return sum(getattr(child, "byte_count", 0) for child in self.children)

    def require_identity(self):
        original = _BATCH_ORIGINS.get(self)
        from .basic_batch_snapshot import _SNAPSHOTS
        if (self not in _BATCHES or original is None
                or (original[0](), original[1](), original[2](), original[3], original[4], original[5]) !=
                    (self.snapshot, self.domain, self.collection, self.thread, self.token, id(self.children))
                or self.snapshot not in _SNAPSHOTS or self.snapshot._memory is not self
                or self.snapshot.domain is not self.domain or self.snapshot.source_token is not self.token
                or self.domain._batch_snapshot is not self.snapshot or self.thread != threading.get_ident()
                or self in _CHILDREN and tuple(self.children) != tuple(value() for value in _CHILDREN[self])):
            raise BasicSourceIntegrityError("Basic connected memories lost their actual enclosing Root snapshot")
        require_basic_connected_memory_collection(self.collection, self.domain)
        return self

    def require(self, *, verify_bytes=False):
        self.require_identity()
        if self.closed: raise RuntimeError("Basic closed connected memory batch grants no live computation")
        for child in self.children:
            if child.closed: child.require_cleanup_current(verify_bytes=verify_bytes)
            else: child.require(verify_bytes=verify_bytes)
        return self

    def require_cleanup_current(self, *, verify_bytes=False):
        self.require_identity()
        if (not self.closed or self.snapshot.phase != "closing"
                or self.snapshot._fate not in ("accepted", "aborted") or self.snapshot._closed):
            raise RuntimeError("Basic connected memory cleanup has no actual known-fate Root continuation")
        for child in self.children: child.require_cleanup_current(verify_bytes=verify_bytes)
        return self

    def register_child(self, child):
        self.require_identity()
        S = _substrate()
        if (self in _CHILDREN or type(child) is not S.BasicSubstrateBatch or child not in S._BATCHES
                or child.snapshot is not self.snapshot or child.domain is not self.domain
                or child.thread != self.thread or child in self.children
                or not any(binding.memory is child.memory for binding in self.collection.bindings)
                or any(existing.memory is child.memory for existing in self.children)):
            raise TypeError("Basic connected memory child is not its actual original batch constructor")
        self.children.append(child)
        _CHILD_MEMORIES[child] = weakref.ref(self), weakref.ref(child.memory), self.token
        return child

    def child_for(self, memory):
        self.require_identity()
        child = next((item for item in self.children if _CHILD_MEMORIES.get(item) is not None
            and _CHILD_MEMORIES[item][1]() is memory), None)
        if child is None: raise TypeError("Basic memory has no genuine child beforeimage in this Root")
        if child.memory is not memory: raise BasicSourceIntegrityError("Basic child replaced its original admitted memory source")
        return child

    def _coordinator(self):
        self.require_identity()
        current = _substrate()._CURRENT.get()
        if current is not None:
            if current not in self.children or current.snapshot is not self.snapshot:
                raise TypeError("Basic current memory mutation belongs to another Root collection")
            return current
        receipt = getattr(self.snapshot, "_prefix_receipt", None)
        if type(receipt) is _substrate().BasicSubstrateReceipt and receipt.batch in self.children:
            return receipt.batch
        if not self.children: raise RuntimeError("Basic memory collection has no completed original child")
        return self.children[0]

    @contextmanager
    def callback(self):
        self.require_identity()
        with ExitStack() as stack:
            for child in self.children:
                if child.closed: child.require_cleanup_current(verify_bytes=True)
                else: stack.enter_context(child.callback())
            yield
            for child in self.children:
                if child.closed: child.require_cleanup_current(verify_bytes=True)

    def ensure(self):
        self.require()
        for child in self.children: child.ensure()
        return self

    def is_original(self): return all(child.is_original() for child in self.children)

    def require_original(self, step):
        self.require_identity()
        for child in self.children: child.require_original(step)

    def publication_before(self, step): return self._coordinator().publication_before(step)
    def prepare_head(self, publication, head): return self._coordinator().prepare_head(publication, head)
    def acknowledge_head(self, publication, receipt): return receipt.batch.acknowledge_head(publication, receipt)
    def require_prefix(self, publication, receipt):
        if not basic_connected_memory_batch_member(self, receipt.batch):
            raise TypeError("Basic memory receipt belongs to another actual collection")
        receipt.batch.require_prefix(publication, receipt)

    def before_for(self, tx):
        self.require_identity()
        child = next((item for item in self.children if tx._owner in item.before_states), None)
        if child is None: raise TypeError("Basic memory proposal has no original child beforeimage")
        return child.before_for(tx)

    def verify_outer_head(self, head):
        self.require(verify_bytes=True)
        return self._coordinator().verify_outer_head(head)

    def image_entries(self): return tuple(item for child in self.children for item in child.image_entries())
    def saved_activity(self): return basic_connected_memory_tensors(self.domain)
    def image_digest(self, owner, key):
        child = next((item for item in self.children if any(actual is owner and name == key
            for actual, name, _value, _alias, _binding, _digest in item.images)), None)
        if child is None: raise KeyError(key)
        return child.image_digest(owner, key)
    def add_ram_images(self):
        for child in self.children: child.add_ram_images()
    def disk_tensors(self):
        values = {}
        for child in self.children:
            for key, tensor in child.disk_tensors().items():
                if key in values: raise BasicSourceIntegrityError("Basic memory beforeimages aliased a structural key")
                values[key] = tensor
        return values
    def restore_activity(self, reader):
        for child in self.children: child.restore_activity(reader)
    def note_restored_activity(self, owner, key, target, digest):
        return any(child.note_restored_activity(owner, key, target, digest) for child in self.children)
    def restore_appended(self, actor):
        for child in reversed(self.children): child.restore_appended(actor)
    def abort_partial_appends(self, actor):
        for child in reversed(self.children): child.abort_partial_appends(actor)
    def finish_restore(self, actor):
        for child in self.children: child.finish_restore(actor)
    def close(self):
        if self.closed: return
        self.require_identity()
        if self.snapshot._fate not in ("accepted", "aborted"):
            raise BasicOwnerCleanupPending(self, RuntimeError("Basic connected memories retain their actual unresolved Root fate"))
        for child in self.children:
            if not basic_connected_memory_batch_member(self, child):
                raise BasicSourceIntegrityError("Basic memory cleanup replaced its original actual child/source")
            child.close()
        self.closed = True; _CUSTODY.discard(self)


def prepare_basic_connected_memory_batch(snapshot):
    collection = basic_connected_memory_collection(snapshot.domain)
    if collection is None: return None
    return BasicConnectedMemoryBatch(_KEY, snapshot, collection)


def require_basic_connected_memory_batch(value):
    if type(value) is not BasicConnectedMemoryBatch or value not in _BATCHES:
        raise TypeError("Basic connected memory aggregate has no actual Root snapshot issuer")
    return value.require_identity()


def basic_connected_memory_batch_member(collection_batch, child):
    if type(collection_batch) is not BasicConnectedMemoryBatch or collection_batch not in _BATCHES:
        return False
    require_basic_connected_memory_batch(collection_batch)
    S = _substrate()
    origin = _CHILD_MEMORIES.get(child)
    return (type(child) is S.BasicSubstrateBatch and child in S._BATCHES and child in collection_batch.children
        and origin is not None and origin[0]() is collection_batch and origin[1]() is child.memory
        and origin[2] is collection_batch.token
        and child.snapshot is collection_batch.snapshot and child.domain is collection_batch.domain
        and child.thread == collection_batch.thread)


class BasicConnectedMemoryNamespace:
    """Explicit COW pointer/metadata participants of ONE actual namespace."""
    def __init__(self, key, namespace, private_domain, original):
        if key is not _KEY: raise TypeError("Basic multi-memory COW has no public issuer")
        from .basic_training_namespace import require_basic_namespace_preparation
        require_basic_namespace_preparation(namespace)
        require_basic_connected_memory_collection(original, namespace.original)
        self.namespace, self.private_domain, self.original = namespace, private_domain, original
        self.thread, self.frames, self.swaps = threading.get_ident(), [], []
        self.private_collection, self.phase, self._closing_call = None, "preparing", False
        _NAMESPACES.add(self); _CUSTODY.add(self)
        S = _substrate()
        if namespace in S._NAMESPACE_FRAMES: raise RuntimeError("Basic namespace already owns its actual memory COW frame")
        S._NAMESPACE_FRAMES[namespace] = self
        _NAMESPACE_ORIGINS[self] = (namespace, private_domain, original, self.thread, self.frames, self.swaps)
        try:
            private = BasicConnectedMemoryCollection(_KEY, original.source, private_domain,
                _namespace=namespace, _original=original)
            self.private_collection = private
            for before, after in zip(original.bindings, private.bindings):
                S.BasicSubstrateNamespace(S._KEY, namespace, private_domain, before.memory,
                    _collection_frame=self, _connected_binding=after)
            self.private_memory = self.frames[0].private_memory
            self.private_root = self.frames[0].private_root
            self.private_nodes = {name: value for frame in self.frames for name, value in frame.private_nodes.items()}
            # Nested modules are shared by the existing COW wrapper. Capture
            # each exact original field BEFORE pointer adoption; no learned
            # owner or neural constructor is copied/replaced here.
            for binding in private.bindings:
                if binding.path == "memory": continue
                region = _module(namespace.original._root, binding.path.rsplit(".", 1)[0])
                self.swaps.append([region, region._modules.get("memory"), region.__dict__.get("_recall"),
                    region.__dict__.get("_learn_memory"), binding, None, None])
            _SWAP_ORIGINS[self] = tuple(tuple(entry[:5]) for entry in self.swaps)
            private.install_namespaces()
            private.install_region_bindings()
            for region, _root, _recall, _learn, binding, _after_recall, _after_learn in self.swaps:
                entry = next(value for value in self.swaps if value[0] is region and value[4] is binding)
                entry[5], entry[6] = region.__dict__.get("_recall"), region.__dict__.get("_learn_memory")
            self.phase = "prepared"
        except BaseException as error:
            error.retirement_owner = self
            raise

    def require_identity(self):
        original = _NAMESPACE_ORIGINS.get(self)
        S = _substrate()
        if (self not in _NAMESPACES or original is None
                or (self.namespace, self.private_domain, self.original, self.thread, self.frames, self.swaps) != original
                or self.namespace.private_domain is not self.private_domain or self.namespace.original is not self.original.domain
                or self.thread != threading.get_ident() or S._NAMESPACE_FRAMES.get(self.namespace) is not self
                or self not in _SWAP_ORIGINS and self.swaps
                or self in _SWAP_ORIGINS and tuple(tuple(entry[:5]) for entry in self.swaps) != _SWAP_ORIGINS[self]):
            raise BasicSourceIntegrityError("Basic multi-memory COW lost its actual original namespace receipt")
        return self

    def register_child(self, frame):
        self.require_identity()
        S = _substrate()
        if (self.phase != "preparing" or type(frame) is not S.BasicSubstrateNamespace or frame not in S._NAMESPACE_VIEWS
                or frame.namespace is not self.namespace or frame.private_domain is not self.private_domain
                or any(value.source_memory is frame.source_memory for value in self.frames)
                or not any(binding.memory is frame.source_memory for binding in self.original.bindings)):
            raise TypeError("Basic multi-memory namespace child lacks its actual original constructor")
        self.frames.append(frame)

    def complete_child(self, frame, binding):
        self.require_identity()
        S = _substrate()
        returned = S._NAMESPACE_RETURNS.get(frame)
        if (frame not in self.frames or binding not in self.private_collection.bindings or returned is None
                or returned[0] is not frame.private_memory or binding.memory is not returned[0]
                or S._CONNECTED_BINDINGS.get(returned[0]) is not binding):
            raise TypeError("Basic COW memory has no exact original initializer RETURN")
        _RETURNS[binding] = returned[0]

    def partial_memory(self, frame):
        """Actual pre-return binding, never the domain's unrelated root slot."""
        self.require_identity()
        if frame not in self.frames or self.private_collection is None:
            raise TypeError("Basic COW partial memory has no actual original child issuer")
        index = next((index for index, binding in enumerate(self.original.bindings)
            if binding.memory is frame.source_memory), None)
        if index is None: raise TypeError("Basic COW partial memory belongs to another original source")
        binding = self.private_collection.bindings[index]
        require_basic_connected_memory_binding(binding, binding.memory)
        return binding.memory

    def restore_bindings(self):
        self.require_identity()
        from .basic_training_namespace import require_basic_namespace_retirement
        require_basic_namespace_retirement(self.namespace)
        for region, before_root, before_recall, before_learn, binding in reversed(_SWAP_ORIGINS.get(self, ())):
            after_recall = after_learn = None
            issued = _CALLBACK_BINDINGS.get(self.private_collection, {}).get(binding.path)
            if issued is not None:
                if issued[0] is not region: raise BasicSourceIntegrityError("Basic COW callback receipt changed its actual region")
                after_recall, after_learn = issued[1:]
            current = region._modules.get("memory")
            if current is not before_root and current is not binding.memory._module_root:
                raise BasicSourceIntegrityError("Basic COW cannot overwrite another current memory root")
            if (region.__dict__.get("_recall") not in (before_recall, after_recall)
                    or region.__dict__.get("_learn_memory") not in (before_learn, after_learn)):
                raise BasicSourceIntegrityError("Basic COW cannot overwrite another actual recall/learning binding")
            if before_root is None: region._modules.pop("memory", None)
            else: region._modules["memory"] = before_root
            object.__setattr__(region, "_recall", before_recall)
            object.__setattr__(region, "_learn_memory", before_learn)
        self.phase = "restored"
        _NAMESPACE_RESTORED.add(self)
        return self

    def close(self):
        if self.phase == "closed": return
        self.require_identity()
        from .basic_training_namespace import require_basic_namespace_retirement
        require_basic_namespace_retirement(self.namespace, restored=True)
        if self.phase != "restored": self.restore_bindings()
        if self._closing_call: raise RuntimeError("Basic multi-memory COW cleanup cannot reenter")
        self._closing_call = True
        try:
            for frame in reversed(self.frames): frame.close()
            private = self.private_collection
            if private is None:
                private = _BY_DOMAIN.get(self.private_domain)
                if private is not None:
                    require_basic_connected_memory_collection(private, self.private_domain)
                    if _COLLECTION_NAMESPACES.get(private) != (self.namespace, self.original):
                        raise TypeError("Basic COW cleanup found another partial collection issuer")
            if private is not None:
                _close_collection_grant(private)
                private.closed, private.phase = True, "closed"
                for binding in private.bindings:
                    _BINDING_ORIGINS.pop(binding, None); _PREFIXES.pop(binding, None); _RETURNS.pop(binding, None)
                    _BINDING_GRANTS.pop(binding, None); _TRANSFER_RETURNS.pop(binding, None)
                    _RESTORE_GRANTS.pop(binding, None)
                    _BINDING_GRANT_ACKS.pop(binding, None)
                _DECLARATIONS.pop(private, None); _COLLECTION_BINDINGS.pop(private, None)
                _COLLECTION_NAMESPACES.pop(private, None); _CALLBACK_BINDINGS.pop(private, None); _ORIGINS.pop(private, None)
                _BY_DOMAIN.pop(private.domain, None); _CUSTODY.discard(private)
            S = _substrate()
            S._NAMESPACE_FRAMES.pop(self.namespace, None)
            self.phase = "closed"; _CUSTODY.discard(self)
            _NAMESPACE_ORIGINS.pop(self, None); _SWAP_ORIGINS.pop(self, None)
        finally: self._closing_call = False


def prepare_basic_connected_memory_namespace(namespace, private_domain):
    from .basic_training_namespace import require_basic_namespace_preparation
    require_basic_namespace_preparation(namespace)
    original = basic_connected_memory_collection(namespace.original)
    if original is None: return None
    return BasicConnectedMemoryNamespace(_KEY, namespace, private_domain, original)


def require_basic_connected_memory_namespace(value):
    if type(value) is not BasicConnectedMemoryNamespace or value not in _NAMESPACES:
        raise TypeError("Basic multi-memory namespace lacks its actual private issuer")
    return value.require_identity()


def basic_connected_memory_namespace_member(collection_frame, child):
    if type(collection_frame) is not BasicConnectedMemoryNamespace or collection_frame not in _NAMESPACES: return False
    require_basic_connected_memory_namespace(collection_frame)
    S = _substrate()
    return (type(child) is S.BasicSubstrateNamespace and child in S._NAMESPACE_VIEWS
        and child in collection_frame.frames and child.namespace is collection_frame.namespace
        and child.private_domain is collection_frame.private_domain)


def restore_basic_connected_memory_namespace(namespace):
    frame = _substrate()._NAMESPACE_FRAMES.get(namespace)
    if type(frame) is BasicConnectedMemoryNamespace:
        require_basic_connected_memory_namespace(frame).restore_bindings()


__all__ = ["BasicConnectedMemoryCollection", "BasicConnectedMemoryBatch", "BasicConnectedMemoryNamespace",
    "prepare_basic_connected_memories", "require_basic_connected_memory_collection", "basic_connected_memory_collection",
    "basic_connected_memory_roots", "basic_connected_memory_tree_roots", "basic_connected_memory_owner_stream", "basic_connected_memory_stream",
    "basic_connected_memory_tensors", "basic_connected_memory_records", "prepare_basic_connected_memory_batch",
    "require_basic_connected_memory_batch", "basic_connected_memory_batch_member",
    "prepare_basic_connected_memory_namespace", "require_basic_connected_memory_namespace",
    "basic_connected_memory_namespace_member", "restore_basic_connected_memory_namespace",
    "restore_basic_connected_memory_state", "require_basic_connected_memory_callbacks"]
