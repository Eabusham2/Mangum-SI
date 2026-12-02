"""Read and observe the original LittleBit associative owners of a Mini graph."""
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import math
from types import MappingProxyType
import weakref

import torch

from .basic_brain_factory import BASIC_ROOT_NAMES
from .mini_connected_layout import validate_mini_connected_architecture
from .mini_native_host import MiniNativeHost
from .mini_native_linear import MiniNativeLinear
from .mini_paged_owner import MiniPagedProjection
from .mini_substrate import MiniNeuralSubstrate, mini_substrate_owners
from .offload import ResourcePolicy
from .whole_path_scheduler import owned_memory_effect


_ISSUER = object()
_MISSING = object()
_OBSERVATION_KIND = "connected-experience"
_RECALL_TOTALS = ("eligibleEdges", "inhibitoryEdges", "inhibitorySignals", "suppressedAssemblies", "activeNeuralNodes")


@dataclass(frozen=True, slots=True)
class _Member:
    region: object
    identity: object
    config: object
    host: MiniNativeHost
    memory: MiniNeuralSubstrate
    projection: MiniNativeLinear


def _finite_vector(value, width):
    return (type(value) is torch.Tensor and value.device.type == "cpu" and value.dtype is torch.float32
            and value.layout is torch.strided and tuple(value.shape) == (width,) and bool(torch.isfinite(value).all()))


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Mini connected recall stopped before delivery")


def _qualified_id(scope, value):
    if type(value) is not str or not value or "/" in value or "\0" in value:
        raise ValueError("Mini connected memory returned a foreign local identifier")
    return scope + "/" + value


def _qualified(member, row):
    scope = member.identity.region_id
    return {**row, "regionId": scope, "sourceParentId": member.identity.parent_id,
            "idea_id": _qualified_id(scope, row["idea_id"]), "assembly_id": _qualified_id(scope, row["assembly_id"]),
            "concept_ids": [_qualified_id(scope, value) for value in row["concept_ids"]],
            "neuron_ids": [_qualified_id(scope, value) for value in row["neuron_ids"]]}


@contextmanager
def _quiescent_memory(memory):
    # Do not borrow someone else's tentative contact/factor publication.
    with memory._operation:
        if memory._pending is not None:
            raise RuntimeError("Mini connected memory needs its own quiescent regional operation")
        yield


class _PreviewConcepts(Mapping):
    """Only the original uncertainty field, via its exact owning region."""

    def __init__(self, facade):
        self._facade = weakref.ref(facade)

    def _owner(self):
        facade = self._facade()
        if facade is None:
            raise RuntimeError("Mini connected concept view was retired")
        return facade

    def __getitem__(self, key):
        if type(key) is not str:
            raise KeyError(key)
        scope, separator, local = key.partition("/")
        if not separator or not scope or not local or "/" in local or "\0" in key:
            raise KeyError(key)
        try:
            member = self._owner()._member(scope)
        except ValueError:
            raise KeyError(key) from None
        with _quiescent_memory(member.memory):
            try:
                uncertainty = member.memory.concepts[local]["uncertainty"]
            except KeyError:
                raise KeyError(key) from None
            return MappingProxyType({"uncertainty": uncertainty})

    def __iter__(self):
        for scope, memory in self._owner().iter_memories():
            with _quiescent_memory(memory):
                keys, revision = iter(memory.concepts), memory.neurons.graph_revision
            while True:
                with _quiescent_memory(memory):
                    if memory.neurons.graph_revision != revision:
                        raise RuntimeError("Mini regional concepts changed while iterating their preview")
                    local = next(keys, _MISSING)
                if local is _MISSING:
                    break
                yield _qualified_id(scope, local)

    def __len__(self):
        size = 0
        for _, memory in self._owner().iter_memories():
            with _quiescent_memory(memory):
                size += len(memory.concepts)
        return size


class _LeafRecall:
    def __init__(self, facade, number):
        self._facade, self._number = weakref.ref(facade), number

    def __call__(self, cue):
        facade = self._facade()
        if facade is None:
            raise RuntimeError("Mini connected recall owner was retired")
        facade._require()
        return facade._recall(facade._members[self._number], cue, None, None)[0]


class MiniConnectedMemory:
    """A qualified live view; no copied coefficients or independent root graph."""

    def __init__(self, issuer, decoder, descriptor, policy, members):
        if issuer is not _ISSUER:
            raise TypeError("Mini connected memory needs an issued regional host closure")
        self._decoder = weakref.ref(decoder)
        self._pager = decoder.native_core_pager
        self._descriptor_sha256 = descriptor["sha256"]
        self._policy = policy
        self._members = tuple(members)
        self._callbacks = tuple(_LeafRecall(self, i) for i in range(len(members)))
        self._dimensions = tuple(item.config.vsa_dim for item in members)
        self._concepts = _PreviewConcepts(self)
        self._joint_recall_audit = {}

    @property
    def dimensions(self):
        return sum(self._dimensions)

    @property
    def concepts(self):
        self._require()
        return self._concepts

    def extract_concepts(self, text):
        self._require()
        if type(text) is not str:
            raise TypeError("Mini connected preview needs native text")
        with self._policy.reserve_ram(65536 + 512 * len(text), "Mini connected native preview labels"):
            return self._members[0].memory.extract_concepts(text)

    @property
    def _last_recall_audit(self):
        self._require()
        audit = self._joint_recall_audit
        if not audit:
            return {}
        # Chat makes a shallow dict() copy; do not let its nested diagnostics
        # alias this read-only facade's last complete observation.
        activations = audit["activationByAssembly"]
        with self._policy.reserve_ram(1024 + 256 * len(activations), "Mini joint recall audit copy"):
            return {**audit, "activationByAssembly": dict(activations)}

    def _require(self):
        decoder = self._decoder()
        if (decoder is None or getattr(decoder, "mini_memory", None) is not self or decoder.native_core_pager is not self._pager
                or self._pager._closed or decoder.mini_descriptor_sha256 != self._descriptor_sha256
                or decoder.config.vsa_dim != self.dimensions or len(decoder.regions) != len(self._members)):
            raise RuntimeError("Mini connected memory lost its original decoder scope")
        for region, member, recall, dimensions in zip(decoder.regions, self._members, self._callbacks, self._dimensions, strict=True):
            if (region is not member.region or region.identity is not member.identity or region.config is not member.config
                    or region.recall_projection is not member.projection or region._recall is not recall
                    or member.host.memory is not member.memory or member.memory.pager._closed
                    or member.host.forest._closed or member.memory.policy is not self._policy
                    or member.memory.space.dimensions != dimensions):
                raise RuntimeError("Mini connected memory lost an original regional host")

    def _member(self, region_id):
        self._require()
        for member in self._members:
            if member.identity.region_id == region_id:
                return member
        raise ValueError("Mini connected memory requires its exact qualified region ID")

    def iter_memories(self, prefix=""):
        self._require()
        for member in self._members:
            yield prefix + member.identity.region_id, member.memory

    def iter_factor_owners(self):
        for scope, memory in self.iter_memories():
            with memory._operation, memory.pager._lock:
                pairs = mini_substrate_owners(memory)
            for name, owner in pairs:
                yield scope + "/" + name, owner

    def vector_for_text(self, text):
        self._require()
        if type(text) is not str:
            raise TypeError("Mini connected memory needs text for its native regional cues")
        with self._policy.reserve_ram(65536 + 64 * len(text) + 8 * self.dimensions,
                                      "Mini connected original regional cue readout"):
            return torch.cat([member.memory.vector_for_text(text) for member in self._members])

    @torch.no_grad()
    def _recall(self, member, cue, workspace_slots, cancelled):
        _check_cancelled(cancelled)
        with self._policy.reserve_ram(65536 + 16 * member.config.vsa_dim, "Mini regional read-only recall cue"):
            if not _finite_vector(cue, member.config.vsa_dim):
                raise ValueError("Mini regional recall requires its original finite CPU float32 cue width")
            if workspace_slots is not None and (type(workspace_slots) is not int or workspace_slots < 1):
                raise ValueError("Mini regional recall needs an exact positive workspace slot count")
            slots = member.config.working_memory_slots
            if workspace_slots is not None:
                slots = min(slots, workspace_slots)
            memory = member.memory
            with _quiescent_memory(memory), memory.learning():
                previous = {name: getattr(memory, name, _MISSING) for name in ("_last_recall_audit", "_last_recall_rounds")}
                revision = memory.state_revision
                try:
                    signal, hits = memory.recall_vector(cue, workspace_slots=slots, record_activity=False, cancelled=cancelled)
                    # A no-hit native recall may leave the old field in place.
                    # Never take that previous invocation's audit as evidence.
                    audit = memory._last_recall_audit
                    if audit is previous["_last_recall_audit"]:
                        audit = {}
                    _check_cancelled(cancelled)
                    if memory.state_revision != revision or memory._pending:
                        raise RuntimeError("Mini connected read-only recall attempted regional publication")
                finally:
                    for name, value in previous.items():
                        if value is _MISSING:
                            memory.__dict__.pop(name, None)
                        else:
                            setattr(memory, name, value)
                return signal, hits, audit

    def recall_region(self, region_id, cue, *, workspace_slots=None, cancelled=None):
        member = self._member(region_id)
        signal, rows, _audit = self._recall(member, cue, workspace_slots, cancelled)
        with self._policy.reserve_ram(_hit_bytes(rows), "Mini qualified regional recall evidence"):
            return signal, [_qualified(member, row) for row in rows]

    @torch.no_grad()
    def recall_vector(self, cue, *, workspace_slots=None, record_activity=False, cancelled=None):
        self._require()
        if record_activity is not False:
            raise ValueError("Mini connected recall is read-only; use an owned regional observation")
        outputs, hits, audits = [], [], []
        with ExitStack() as admitted:
            admitted.enter_context(self._policy.reserve_ram(65536 + 16 * self.dimensions, "Mini connected combined recall cue"))
            _check_cancelled(cancelled)
            if not _finite_vector(cue, self.dimensions):
                raise ValueError("Mini connected recall requires its exact finite CPU float32 joint cue")
            for member, source in zip(self._members, cue.split(self._dimensions), strict=True):
                signal, rows, audit = self._recall(member, source, workspace_slots, cancelled)
                activations = audit.get("activationByAssembly", {})
                admitted.enter_context(self._policy.reserve_ram(_hit_bytes(rows) + 384 * len(activations),
                                                                "Mini qualified joint recall evidence"))
                outputs.append(signal)
                hits.extend(_qualified(member, row) for row in rows)
                audits.append(audit)
            signal = torch.cat(outputs)
            combined = _combined_audit(self._members, audits)
            _check_cancelled(cancelled)
            self._joint_recall_audit = combined
            return signal, hits

    @torch.no_grad()
    @owned_memory_effect("mini-connected-chat-memory")
    def _learn_admitted_chat_text(self, text, *, self_response=False, cancelled=None):
        """Learn the real input or observed own reply in the original regions."""
        if type(self_response) is not bool:
            raise TypeError("Mini native text admission requires exact human or self provenance")
        source, label, importance = ("self", "self-response", .35) if self_response else ("conversation", "chat", .7)
        return self._learn_observed_text(text, source, label, importance, cancelled)

    @torch.no_grad()
    @owned_memory_effect("mini-connected-app-memory")
    def _learn_admitted_app_text(self, text, *, source_label, cancelled=None):
        """Learn reviewed App text once, with no human-authorship claim."""
        return self._learn_observed_text(text, "mcp-app", source_label, .7, cancelled)

    def _learn_observed_text(self, text, source, label, importance, cancelled):
        self._require()
        rows = []
        with self._policy.reserve_ram(65536 + 128 * len(text) * len(self._members), "Mini connected chat source"):
            for member in self._members:
                _check_cancelled(cancelled)
                with _quiescent_memory(member.memory):
                    result = member.memory.learn(text, kind="experience", source=source, source_label=label, importance=importance)
                    rows.append(_qualified(member, {key: value for key, value in result.items() if key != "vector"}))
            _check_cancelled(cancelled)
        return tuple(rows)

    @torch.no_grad()
    @owned_memory_effect("mini-connected-chat-audio-memory")
    def _learn_admitted_chat_audio(self, cue, input_sha256, *, cancelled=None):
        from .mini_connected_chat_audio import AUDIO_IMPORTANCE, AUDIO_KIND, AUDIO_SOURCE, audio_assembly_id, audio_fingerprint

        self._require()
        if not _finite_vector(cue, self.dimensions):
            raise ValueError("Connected Mini audio needs its exact finite joint sensory cue")
        local = audio_assembly_id(input_sha256)
        rows = []
        with self._policy.reserve_ram(65536 + 16 * self.dimensions, "Connected Mini audio associations"):
            for member, part in zip(self._members, cue.split(self._dimensions), strict=True):
                _check_cancelled(cancelled)
                memory, scope = member.memory, member.identity.region_id
                with _quiescent_memory(memory):
                    if local in memory.assembly_by_id:
                        raise ValueError("Connected Mini audio already has a regional association outside this receipt")
                    learned = memory.learn_vector(part, fingerprint=audio_fingerprint(input_sha256), kind=AUDIO_KIND,
                        source=AUDIO_SOURCE, source_label="microphone", importance=AUDIO_IMPORTANCE)
                    if learned["assembly_id"] != local or learned["assemblies_created"] != 1:
                        raise RuntimeError("Connected Mini audio did not create the original source-bound assembly")
                rows.append({"regionId": scope, "sourceParentId": member.identity.parent_id,
                    "assembly_id": _qualified_id(scope, local), "novelty": learned["novelty"]})
            _check_cancelled(cancelled)
        return tuple(rows)

    @torch.no_grad()
    def _accepted_chat_audio_cue(self, admissions, input_sha256):
        from .mini_connected_chat_audio import AUDIO_KIND, AUDIO_SOURCE, audio_assembly_id

        self._require()
        local = audio_assembly_id(input_sha256)
        with self._policy.reserve_ram(65536 + 16 * self.dimensions, "Connected Mini retained audio cue"):
            pieces = []
            for member, row in zip(self._members, admissions, strict=True):
                memory, scope = member.memory, member.identity.region_id
                if row != {"regionId": scope, "assemblyId": _qualified_id(scope, local)}:
                    raise ValueError("Connected Mini audio cue has a different regional owner")
                with _quiescent_memory(memory):
                    entry = memory.assembly_by_id.get(local)
                    if entry is None or entry.get("kind") != AUDIO_KIND or entry.get("source") != AUDIO_SOURCE:
                        raise ValueError("Connected Mini original audio assembly is unavailable")
                    value = memory.assembly_vectors[local]
                    if not _finite_vector(value, member.config.vsa_dim):
                        raise ValueError("Connected Mini retained audio cue is invalid")
                    pieces.append(value)
            return torch.cat(pieces)

    @contextmanager
    def _owned_chat_assembly(self, qualified):
        scope, separator, identifier = qualified.partition("/")
        if not separator:
            raise ValueError("Connected Mini observed input requires a qualified regional assembly")
        member = self._member(scope)
        with _quiescent_memory(member.memory):
            record = member.memory.assembly_by_id.get(identifier)
            if record is None:
                raise ValueError("Connected Mini input receipt lost its observed regional assembly")
            yield scope, record

    def _chat_rehearsals(self, qualified):
        if not qualified:
            return 1
        with self._owned_chat_assembly(qualified) as (_, record):
            return max(1, int(record.get("rehearsals", 1)))

    def _observed_chat_neuron_ids(self, admissions):
        result = []
        for row in admissions:
            with self._owned_chat_assembly(row["assemblyId"]) as (scope, record):
                if scope != row["regionId"]:
                    raise ValueError("Connected Mini input receipt has another regional assembly")
                result.extend(_qualified_id(scope, value) for value in record["neuron_ids"])
        return result

    @torch.no_grad()
    def _media_reference_cues(self, identifiers):
        """Read original qualified assemblies without adding a root memory owner."""
        self._require()
        regions = {member.identity.region_id: index for index, member in enumerate(self._members)}
        count = 0
        with self._policy.reserve_ram(65536 + 24 * self.dimensions, "Connected Mini original media assembly cues"):
            vectors = [torch.zeros(width, dtype=torch.float32) for width in self._dimensions]
            for identifier in identifiers:
                scope, separator, local = identifier.partition("/")
                if not separator or not local or "/" in local or scope not in regions:
                    raise ValueError("Connected Mini media reference needs an original qualified regional assembly")
                index = regions[scope]
                member = self._members[index]
                with _quiescent_memory(member.memory):
                    vector = member.memory.assembly_vectors.get(local)
                    if not _finite_vector(vector, member.config.vsa_dim):
                        raise ValueError("Connected Mini media reference lost its actual regional assembly")
                    vectors[index].add_(vector)
                count += 1
            return (torch.cat(vectors) if count else None), count

    @torch.no_grad()
    @owned_memory_effect("mini-connected-region-memory")
    def observe_region(self, region_id, neural, *, event_key, importance=.5):
        """Commit one regional graph update, not a joint application Save."""
        member = self._member(region_id)
        if (type(event_key) is not str or not event_key or len(event_key) > 256 or "\0" in event_key
                or event_key != event_key.strip() or type(importance) not in (int, float)
                or not math.isfinite(importance) or not 0 <= importance <= 1):
            raise ValueError("Mini regional observation needs an exact event key and salience")
        with self._policy.reserve_ram(65536 + 16 * (member.config.d_model + member.config.vsa_dim),
                                      "Mini connected regional neural observation cue"):
            if type(neural) is torch.Tensor and tuple(neural.shape) == (1, member.config.d_model):
                neural = neural[0]
            if not _finite_vector(neural, member.config.d_model):
                raise ValueError("Mini regional observation requires one exact CPU float32 neural state")
            cue = member.projection(neural.unsqueeze(0))[0]
            fingerprint = sha256(("sensory:" + _OBSERVATION_KIND + ":" + event_key).encode("utf-8")).hexdigest()
            memory = member.memory
            with _quiescent_memory(memory):
                if fingerprint in memory.assembly_by_fingerprint:
                    raise ValueError("Mini regional observation event is already committed")
                with memory.learning():
                    row = memory.learn_vector(cue, fingerprint=event_key, kind=_OBSERVATION_KIND,
                        source="shared-neural-workspace", importance=importance)
                    if row["assemblies_created"] != 1:
                        raise RuntimeError("Mini regional event did not create its own original assembly")
                    qualified = _qualified(member, row)
            return {**qualified, "eventKey": event_key}


def _hit_bytes(rows):
    return 1024 + sum(1024 + 320 * (len(row["concept_ids"]) + len(row["neuron_ids"])) for row in rows)


def _combined_audit(members, audits):
    activations = {_qualified_id(member.identity.region_id, key): score
                   for member, audit in zip(members, audits, strict=True)
                   for key, score in audit.get("activationByAssembly", {}).items()}
    return {"rule": "effective-littlebit-regional-recurrent-settling", "exactTernaryContribution": False,
            "latentMagnitudeUsed": False, "fanInNormalization": True, "signalRule": "concatenated-regional-readouts",
            **{name: sum(audit.get(name, 0) for audit in audits) for name in _RECALL_TOTALS},
            # Regions settle independently; their iteration counts do not
            # add up to the number of steps of a single joined recurrence.
            "settledRounds": max(audit.get("settledRounds", 0) for audit in audits),
            "convergenceDelta": max(audit.get("convergenceDelta", 0.0) for audit in audits),
            "activationByAssembly": activations, "activationCount": len(activations)}


def attach_mini_connected_memory(decoder, architecture, hosts):
    """Bind actual loaded memories once, after the stage/decoder was verified."""
    from .mini_connected_decoder import MiniConnectedDecoder, _MiniConnectedRegion

    descriptor = validate_mini_connected_architecture(architecture)
    if (type(decoder) is not MiniConnectedDecoder or decoder.mini_descriptor_sha256 != descriptor["sha256"]
            or getattr(decoder, "mini_memory", None) is not None or type(hosts) not in (list, tuple)
            or len(hosts) != len(descriptor["regions"]) or len(decoder.regions) != len(hosts)
            or decoder.config.vsa_dim != descriptor["shape"]["vsaDimensions"]):
        raise ValueError("Mini connected memory needs the actual format-9 decoder and ordered loaded hosts")
    pager = decoder.native_core_pager
    policy = pager.shared_resource_policy
    if type(policy) is not ResourcePolicy or pager._closed:
        raise ValueError("Mini connected memory needs the original shared resource policy")
    members, pagers = [], {pager}
    with policy.reserve_ram(65536 + 8192 * len(hosts), "Mini connected original memory attachment"):
        for i, (region, host, source) in enumerate(zip(decoder.regions, hosts, descriptor["regions"], strict=True)):
            if type(region) is not _MiniConnectedRegion or type(host) is not MiniNativeHost:
                raise TypeError("Mini connected memory cannot substitute a foreign regional component")
            identity, config, memory, projection = region.identity, region.config, host.memory, region.recall_projection
            if (identity.region_id != f"mini-region-{i}" or identity.parent_id != source["sourceId"]
                    or identity.generation_sha256 != source["stateGeneration"]
                    or config.native_architecture["sha256"] != source["nativeArchitectureSha256"]
                    or (config.d_model, config.vsa_dim) != (source["dModel"], source["vsaDimensions"])
                    or type(memory) is not MiniNeuralSubstrate or memory.policy is not policy or memory.pager in pagers
                    or memory.space.dimensions != config.vsa_dim
                    or any(getattr(region, name) is not getattr(host.forest, name) for name in BASIC_ROOT_NAMES)):
                raise ValueError("Mini connected memory lost its exact original regional host")
            if (type(projection) is not MiniNativeLinear or type(projection.owner) is not MiniPagedProjection
                    or projection._pager is not pager or projection.owner not in pager._owners
                    or projection.owner._name != f"decoder.regions.{i}.recall_projection"
                    or (projection.in_features, projection.out_features) != (config.d_model, config.vsa_dim)):
                raise ValueError("Mini connected memory lost its own directed LittleBit recall projection")
            host.owners()
            pagers.add(memory.pager)
            members.append(_Member(region, identity, config, host, memory, projection))
        facade = MiniConnectedMemory(_ISSUER, decoder, descriptor, policy, members)
        for member, callback in zip(members, facade._callbacks, strict=True):
            member.region.attach_recall(callback)
        decoder.mini_memory = facade
        return facade
