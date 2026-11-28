"""Checked topology for an unpublished Mini memory within a host checkpoint.

These bytes contain no learned rows. Only the enclosing native module loader
may install factor streams and publish their verified owner revisions.
"""
from __future__ import annotations

import json
import math
import re
import threading

import torch

from .mini_checkpoint_context import mini_checkpoint_active
from .mini_littlebit import MiniLayout
from .mini_paged_owner import MiniPagedProjection, _CHECKPOINT_LOAD
from .mini_substrate import _CONTACTS, _OWNERS, _require_substrate, construct_mini_substrate, mini_substrate_owners
from .native_core_paging import NativeCorePager
from .offload import ResourcePolicy


_FORMAT = "omni-mini-memory-topology-1"
_MAX = (1 << 63) - 1
_NODE = {"id", "neuron_id", "label", "region", "activation", "importance", "uncertainty",
         "exposures", "created_at", "last_activated_at", "aliases"}
_ASSEMBLY = {"id", "assembly_neuron_id", "fingerprint", "neuron_ids", "concept_ids",
             "child_assembly_ids", "kind", "source", "confidence", "importance", "rehearsals",
             "created_at", "last_recalled_at", "source_label"}
_STATISTICAL = {"statistical_anchor_ids", "kind_provenance", "source_provenance",
                "statistical_experiences", "compressed_field"}
_SETTLING_SCORES = {"memory_strength", "retention_score", "activity_score", "plasticity_score",
                    "reinforcement_drive", "unfinished_score"}
_SETTLING = _SETTLING_SCORES | {"unfinished", "settling_signals", "last_settled_at"}
_SETTLING_SIGNALS = {"activation", "recurrence", "reuse", "salience", "stability",
                     "interference", "decayPressure"}
_CONTACT = {"id", "source_id", "target_id", "kind", "uses", "last_updated_at"}
_FIELDS = {"format", "dimensions", "seed", "name", "neurons", "assemblies", "synapses",
           "vectorLocations", "contactLocations", "assemblyAliases", "owners", "attention",
           "growth_events", "growth_pauses", "state_revision", "node_revision", "rngStateHex",
           "lastRecallAudit", "lastRecallRounds"}
_AUDIT = {"rule", "exactTernaryContribution", "latentMagnitudeUsed", "eligibleEdges", "inhibitoryEdges",
          "inhibitorySignals", "suppressedAssemblies", "settledRounds", "convergenceDelta", "damping",
          "fanInNormalization", "activeNeuralNodes", "signalRule", "activationByAssembly"}


def _fail(message):
    raise ValueError("invalid Mini memory topology: " + message)


def _integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= _MAX:
        _fail(label)


def _text(value, label, *, empty=False):
    if type(value) is not str or (not value and not empty):
        _fail(label)


def _number(value, label, *, unit=False):
    if type(value) not in (int, float):
        _fail(label)
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (unit and not 0 <= value <= 1):
        _fail(label)


def _keys(value, expected, label):
    if type(value) is not dict or set(value) != expected:
        _fail(label + " fields")


def _memory_record_fields(record, expected, label, *, allow_settling=True):
    # The lifecycle writes a complete score group to an assembly and its neuron.
    # Unsettled records still use the original exact key set.
    if not allow_settling or not _SETTLING.intersection(record):
        _keys(record, expected, label)
        return
    _keys(record, expected | _SETTLING, label)
    for field in _SETTLING_SCORES:
        _number(record[field], label + " settling " + field, unit=True)
    if type(record["unfinished"]) is not bool:
        _fail(label + " unfinished marker")
    signals = record["settling_signals"]
    _keys(signals, _SETTLING_SIGNALS, label + " settling signals")
    for field, value in signals.items():
        _number(value, label + " settling signal " + field, unit=True)
    timestamp = record["last_settled_at"]
    if type(timestamp) is not str or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", timestamp) is None:
        _fail(label + " settling timestamp")


def _identifiers(value, label, universe=None):
    if type(value) is not list:
        _fail(label)
    for identifier in value:
        _text(identifier, label)
    if len(set(value)) != len(value) or (universe is not None and not set(value) <= universe):
        _fail(label + " identities")
    return set(value)


def _records(value, label):
    if type(value) is not list:
        _fail(label)
    ids = []
    for record in value:
        if type(record) is not dict:
            _fail(label + " record")
        _text(record.get("id"), label + " id")
        ids.append(record["id"])
    if len(set(ids)) != len(ids):
        _fail(label + " duplicate id")
    return set(ids)


def _owner_records(memory):
    return [{"name": name, "rows": owner.layout.rows, "columns": owner.layout.cols,
             "ranks": list(owner.layout.ranks), "dtype": "uint8", "bias": False,
             "revision": owner.revision} for name, owner in mini_substrate_owners(memory)]


def _document(memory):
    return {"format": _FORMAT, "dimensions": memory.space.dimensions, "seed": memory.space.seed,
            "name": memory.name, "neurons": list(memory.neurons.values()), "assemblies": memory.assemblies,
            "synapses": list(memory.synapses._records.values()),
            "vectorLocations": [[key, index, memory.neuron_vectors._updates[key]]
                for key, index in memory.neuron_vectors._ids.items()],
            "contactLocations": [[key, *divmod(index, _CONTACTS)] for key, index in memory.synapses._ids.items()],
            "assemblyAliases": list(memory.assembly_vectors), "owners": _owner_records(memory),
            "attention": memory.attention_overlay_metadata(), "growth_events": memory.growth_events,
            "growth_pauses": memory.growth_pauses, "state_revision": memory.state_revision,
            "node_revision": memory.neurons.graph_revision,
            "rngStateHex": bytes(memory.generator.get_state().tolist()).hex(),
            "lastRecallAudit": memory._last_recall_audit,
            "lastRecallRounds": getattr(memory, "_last_recall_rounds", None)}


def _dump(document):
    try:
        return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                          allow_nan=False).encode("ascii")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("invalid Mini memory topology serialization") from error


def _text_charge(value, depth=0):
    """Bound escaping/object work without copying the ordinary metadata tree."""
    if depth > 8:
        _fail("metadata nesting")
    if type(value) is str:
        return 16 * len(value)
    if type(value) is dict:
        return sum(_text_charge(key, depth + 1) + _text_charge(item, depth + 1)
                   for key, item in value.items())
    if type(value) in (list, tuple):
        return sum(_text_charge(item, depth + 1) for item in value)
    return 0


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("duplicate JSON field")
        result[key] = value
    return result


def _parse(topology):
    if type(topology) is not bytes:
        _fail("requires bytes, not a dictionary or legacy data")
    try:
        data = json.loads(topology, object_pairs_hook=_unique_pairs,
            parse_constant=lambda _: _fail("nonfinite JSON number"))
    except (UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("invalid Mini memory topology JSON") from error
    _validate(data)
    return data


def _validate(data):
    _keys(data, _FIELDS, "root")
    if data["format"] != _FORMAT:
        _fail("format")
    _integer(data["dimensions"], "dimensions", 16)
    _integer(data["seed"], "seed")
    _text(data["name"], "name")
    nodes = _records(data["neurons"], "neurons")
    assemblies = _records(data["assemblies"], "assemblies")
    contacts = _records(data["synapses"], "synapses")
    for record in data["neurons"]:
        _memory_record_fields(record, _NODE, "neuron",
                              allow_settling=record["id"] in assemblies and record.get("region") == "assembly")
        if record["neuron_id"] != record["id"]:
            _fail("neuron alias")
        for field in ("label", "region"):
            _text(record[field], "neuron " + field, empty=field == "label")
        for field in ("activation", "importance", "uncertainty"):
            _number(record[field], "neuron " + field, unit=True)
        _integer(record["exposures"], "neuron exposures")
        for field in ("created_at", "last_activated_at"):
            _number(record[field], "neuron " + field)
        _identifiers(record["aliases"], "neuron aliases")
    fingerprints = set()
    for record in data["assemblies"]:
        statistical = record.get("compressed_field") is True
        _memory_record_fields(record, _ASSEMBLY | (_STATISTICAL if statistical else set()), "assembly")
        if record["assembly_neuron_id"] != record["id"] or record["id"] not in nodes:
            _fail("assembly neuron alias")
        _text(record["fingerprint"], "assembly fingerprint")
        if record["fingerprint"] in fingerprints:
            _fail("duplicate assembly fingerprint")
        fingerprints.add(record["fingerprint"])
        for field in ("kind", "source", "source_label"):
            _text(record[field], "assembly " + field, empty=True)
        for field in ("confidence", "importance"):
            _number(record[field], "assembly " + field, unit=True)
        _integer(record["rehearsals"], "assembly rehearsals", 1)
        _number(record["created_at"], "assembly created_at")
        if record["last_recalled_at"] is not None:
            _number(record["last_recalled_at"], "assembly last_recalled_at")
        _identifiers(record["neuron_ids"], "assembly members", nodes)
        _identifiers(record["concept_ids"], "assembly concept ids", nodes)
        if record["concept_ids"] != record["neuron_ids"]:
            _fail("assembly member aliases")
        _identifiers(record["child_assembly_ids"], "assembly children", assemblies)
        if record["id"] in record["child_assembly_ids"]:
            _fail("self child assembly")
        if statistical:
            _identifiers(record["statistical_anchor_ids"], "statistical anchors", nodes)
            _integer(record["statistical_experiences"], "statistical experiences", 1)
            for field in ("kind_provenance", "source_provenance"):
                if type(record[field]) is not dict:
                    _fail("statistical provenance")
                for key, count in record[field].items():
                    _text(key, "provenance source", empty=True)
                    _integer(count, "provenance count", 1)
    for record in data["synapses"]:
        _keys(record, _CONTACT, "synapse")
        _text(record["source_id"], "synapse source")
        _text(record["target_id"], "synapse target")
        if (record["source_id"] not in nodes or record["target_id"] not in nodes
                or record["source_id"] == record["target_id"]):
            _fail("synapse endpoints")
        _text(record["kind"], "synapse kind")
        if record["id"] != f"{record['source_id']}>{record['target_id']}:{record['kind']}":
            _fail("synapse id")
        _integer(record["uses"], "synapse uses", 1)
        _number(record["last_updated_at"], "synapse timestamp")
    for field, expected, width in (("vectorLocations", nodes, 3), ("contactLocations", contacts, 3)):
        entries = data[field]
        if type(entries) is not list or len(entries) != len(expected):
            _fail(field + " occupancy")
        seen = set()
        for index, entry in enumerate(entries):
            if type(entry) is not list or len(entry) != width or type(entry[0]) is not str or entry[0] in seen:
                _fail(field + " entry")
            seen.add(entry[0])
            _integer(entry[1], field + " address")
            _integer(entry[2], field + " lane or updates")
            if (field == "vectorLocations" and entry[1] != index
                    or field == "contactLocations" and (entry[1], entry[2]) != divmod(index, _CONTACTS)):
                _fail(field + " contiguous occupancy")
        if seen != expected:
            _fail(field + " identities")
    if [entry[0] for entry in data["contactLocations"]] != [record["id"] for record in data["synapses"]]:
        _fail("contact order")
    if _identifiers(data["assemblyAliases"], "assembly aliases", nodes) != assemblies:
        _fail("assembly alias census")
    expected = [(f"{data['name']}.{role}.{index}", width)
        for role, count, width in (("vectors", len(nodes), data["dimensions"]),
                                  ("edges", (len(contacts) + _CONTACTS - 1) // _CONTACTS, _CONTACTS))
        for index in range(count)]
    if type(data["owners"]) is not list or len(data["owners"]) != len(expected):
        _fail("owner occupancy")
    for record, (name, width) in zip(data["owners"], expected, strict=True):
        _keys(record, {"name", "rows", "columns", "ranks", "dtype", "bias", "revision"}, "owner")
        if (record["name"] != name or type(record["rows"]) is not int or record["rows"] != 1
                or type(record["columns"]) is not int or record["columns"] != width
                or type(record["ranks"]) is not list or len(record["ranks"]) != 1
                or type(record["ranks"][0]) is not int or record["ranks"][0] != 1
                or record["dtype"] != "uint8" or record["bias"] is not False):
            _fail("owner geometry or dtype")
        _integer(record["revision"], "owner revision")
    for field in ("growth_events", "growth_pauses", "state_revision", "node_revision"):
        _integer(data[field], field)
    attention = data["attention"]
    _keys(attention, {"format", "formatVersion", "epoch", "legacyRawActive", "activeNeuronIds",
                      "recalledAssemblyIds", "eligibleSynapseIds"}, "attention")
    if (attention["format"] != "omni-substrate-attention-overlay" or type(attention["formatVersion"]) is not int
            or attention["formatVersion"] != 1 or type(attention["legacyRawActive"]) is not bool):
        _fail("attention format")
    _integer(attention["epoch"], "attention epoch")
    for key, universe in (("activeNeuronIds", nodes), ("recalledAssemblyIds", assemblies), ("eligibleSynapseIds", contacts)):
        _identifiers(attention[key], key, universe)
    audit = data["lastRecallAudit"]
    if type(audit) is not dict or not set(audit) <= _AUDIT:
        _fail("recall audit")
    for key, value in audit.items():
        if key == "activationByAssembly":
            if type(value) is not dict or not set(value) <= assemblies:
                _fail("audit activation ids")
            for score in value.values():
                _number(score, "audit activation")
        elif type(value) not in (str, bool, int, float):
            _fail("audit value")
        elif type(value) in (int, float):
            _number(value, "audit value")
    if data["lastRecallRounds"] is not None:
        _integer(data["lastRecallRounds"], "recall rounds")
    rng = data["rngStateHex"]
    if type(rng) is not str or len(rng) != 2 * torch.Generator(device="cpu").get_state().numel() or re.fullmatch(r"[0-9a-f]+", rng) is None:
        _fail("private RNG geometry")
    try:
        torch.Generator(device="cpu").set_state(torch.tensor(list(bytes.fromhex(rng)), dtype=torch.uint8))
    except RuntimeError as error:
        raise ValueError("invalid Mini memory topology RNG state") from error


def encode_mini_memory_topology(memory):
    """Encode original topology; caller owns operation and original pager locks."""
    _require_substrate(memory)
    if memory._pending is not None or memory._grants is not None or memory._rollback_only:
        raise RuntimeError("Mini memory checkpoint cannot encode pending learning")
    if memory._thread != threading.get_ident():
        raise RuntimeError("Mini memory checkpoint belongs to its constructor thread")
    count = len(memory.neurons) + len(memory.assemblies) + len(memory.synapses)
    text = sum(_text_charge(record) for group in (memory.neurons.values(), memory.assemblies,
                                                memory.synapses._records.values()) for record in group)
    budget = 131072 + 8192 * count + text + _text_charge(memory._last_recall_audit) + 16 * len(memory.name) * max(1, count)
    with memory.policy.reserve_ram(budget, "Mini memory topology encode and validation"):
        document = _document(memory)
        _validate(document)
        return _dump(document)


def prepare_mini_memory_restore(pager, topology, *, dimensions, seed, growth_guard=None):
    """Build an unpublished typed memory, never a live engine or legacy graph."""
    if type(pager) is not NativeCorePager or type(pager.shared_resource_policy) is not ResourcePolicy:
        raise ValueError("Mini memory restore requires its exact native pager and policy")
    if not mini_checkpoint_active(pager):
        raise RuntimeError("Mini memory restore requires its unpublished checkpoint scope")
    if type(topology) is not bytes:
        _fail("requires bytes, not a dictionary or legacy data")
    with pager.shared_resource_policy.reserve_ram(131072 + 64 * len(topology),
            "Mini memory topology parse and typed restore"):
        data = _parse(topology)
        return _prepare_restore(pager, data, dimensions, seed, growth_guard)


def _prepare_restore(pager, data, dimensions, seed, growth_guard):
    if type(dimensions) is not int or type(seed) is not int or (data["dimensions"], data["seed"]) != (dimensions, seed):
        _fail("selected dimensions or seed")
    memory = construct_mini_substrate(pager, dimensions, seed=seed, growth_guard=growth_guard, name=data["name"])
    initial = set(pager._owners)
    try:
        with pager.construction(from_checkpoint=True):
            for role, count in (("vectors", len(data["vectorLocations"])),
                                ("edges", (len(data["contactLocations"]) + _CONTACTS - 1) // _CONTACTS)):
                rows = memory.neuron_vectors.rows if role == "vectors" else memory.synapses.rows
                for index in range(count):
                    owner = MiniPagedProjection(pager, name=f"{memory.name}.{role}.{index}",
                        layout=MiniLayout(1, rows.width, (1,)), has_bias=False, _loading=_CHECKPOINT_LOAD)
                    rows.owners[index] = owner
                    memory.module_root.get_submodule(role).add_module(str(index), owner)
                    _OWNERS[memory][role, index] = owner
        memory.neurons.update((record["id"], record) for record in data["neurons"])
        memory.neurons.graph_revision = data["node_revision"]
        memory.assemblies[:] = data["assemblies"]
        memory.neuron_vectors._ids = {key: index for key, index, _ in data["vectorLocations"]}
        memory.neuron_vectors._updates = {key: updates for key, _, updates in data["vectorLocations"]}
        memory.assembly_vectors._members = dict.fromkeys(data["assemblyAliases"])
        memory.synapses._ids = {key: page * _CONTACTS + lane for key, page, lane in data["contactLocations"]}
        memory.synapses._records = {record["id"]: record for record in data["synapses"]}
        for field in ("growth_events", "growth_pauses", "state_revision"):
            setattr(memory, field, data[field])
        memory.configure_attention_overlay(data["attention"]["epoch"], data["attention"])
        memory._last_recall_audit = data["lastRecallAudit"]
        if data["lastRecallRounds"] is not None:
            memory._last_recall_rounds = data["lastRecallRounds"]
        memory.generator.set_state(torch.tensor(list(bytes.fromhex(data["rngStateHex"])), dtype=torch.uint8))
        _require_substrate(memory)
        return memory
    except BaseException as error:
        for owner in tuple(pager._owners):
            if owner not in initial:
                try:
                    pager.retire(owner)
                except BaseException as cleanup:
                    error.mini_cleanup_error = cleanup
        raise


def validate_mini_memory_restored(memory, topology):
    """Cross-check topology and native revisions only after host stream install."""
    _require_substrate(memory)
    if type(topology) is not bytes:
        _fail("requires bytes, not a dictionary or legacy data")
    with memory.policy.reserve_ram(131072 + 64 * len(topology),
            "Mini memory installed topology verification"):
        return _validate_restored(memory, _parse(topology))


def _validate_restored(memory, data):
    if _dump(_document(memory)) != _dump(data):
        _fail("restored topology or owner revision changed")
    for rows in (memory.neuron_vectors.rows, memory.synapses.rows):
        for index, owner in rows.owners.items():
            if owner._native_loading_checkpoint or owner._publication is None:
                _fail("owner is not installed")
            if any(value.dtype != torch.uint8 for value in owner._buffers.values()):
                _fail("native stream dtype")
            row = rows.read(index)
            if not all(math.isfinite(value) for value in row):
                _fail("nonfinite decoded row")
            if rows.role == "edges":
                used = min(_CONTACTS, len(memory.synapses) - index * _CONTACTS)
                if any(value not in (-1., 0., 1.) for value in row[:used]) or any(value != 0. for value in row[used:]):
                    _fail("contact ternary levels or unoccupied lanes")
