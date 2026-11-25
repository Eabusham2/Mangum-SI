"""Read actual Ultra memory metadata/contact windows from the bound Store2 index."""
from __future__ import annotations

import base64
import datetime
import json
import math

from .inspection_resources import current_inspection_resources
from .whole_brain_catalog import canonical, digest, read_owned_json
from .ultra_whole_brain_catalog import native_source


def _number(value, default=0.):
    try: result = float(value)
    except (TypeError, ValueError): return default
    return result if math.isfinite(result) else default


def _timestamp(value):
    if value is None or isinstance(value, str): return value
    return datetime.datetime.fromtimestamp(_number(value), datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _count(value, default=0):
    if value is None: return default
    if type(value) is not int or value < 0: raise ValueError("invalid Ultra substrate selected count")
    return value


def _raw(source, location):
    kind, identifier, ordinal, offset, length, batch_index, sign_offset, strength_offset, slot, region, label, activation, left, right, sign, strength, resistance = location
    source_record = source.database.execute("SELECT component,original,scope FROM native_memory_sources WHERE kind=? AND id=?", (kind, identifier)).fetchone()
    if source_record is None: raise ValueError("Ultra memory locator lacks its actual source owner")
    component, original, scope = source_record
    state = source.states[component]
    blob = state["blobs"][kind]
    if length > 16 * 1024 * 1024: raise ValueError("Ultra selected record exceeds explicit metadata window")
    source.admit(source.metadata_bytes + 1024 * 1024 + length * 12, "Ultra bounded selected substrate metadata record")
    data = json.loads(source.blob_range(blob, offset, length))
    if kind == "synapses":
        if type(data) is not list or batch_index >= len(data): raise ValueError("Ultra contact locator is outside source metadata batch")
        data = data[batch_index]
        sign_byte = source.blob_range(blob, sign_offset + batch_index // 4, 1)[0]
        actual_sign = ((sign_byte >> (batch_index % 4 * 2)) & 3) - 1
        bit = batch_index * 5; first = bit // 8
        strength_bytes = source.blob_range(blob, strength_offset + first, 2 if bit % 8 > 3 else 1)
        actual_strength = (int.from_bytes(strength_bytes, "little") >> (bit % 8) & 31) + 1
        block = source.database.execute("SELECT offset FROM native_graph_blocks WHERE component=? AND block=?", (component, slot // 256)).fetchone()
        if block is None: raise ValueError("Ultra selected contact has no actual graph block")
        graph = state["blobs"]["graphPacked"]
        actual_resistance = source.blob_range(graph, block[0] + 64 + 160 + slot % 256 // 2, 1)[0] >> (slot % 2 * 4) & 15
        if data.get("_ultraSlot") != slot or source.memory_identity(component, data.get("source_id")) != left or source.memory_identity(component, data.get("target_id")) != right or (actual_sign, actual_strength, actual_resistance) != (sign, strength, resistance):
            raise ValueError("Ultra exact contact range differs from authenticated locator")
        if actual_sign not in (-1, 0, 1) or not 1 <= actual_strength <= 26: raise ValueError("Ultra selected contact code is reserved")
        data = {**data, "effective_weight": actual_sign, "connection_strength": actual_strength, "connection_resistance": actual_resistance}
    if type(data) is not dict or data.get("id") != original: raise ValueError("Ultra selected source record identity differs")
    if scope is not None:
        data = dict(data, id=identifier, originalId=original, memoryRegionId=scope,
            sourceManifestSha256=source.components[component]["pointer"]["manifestSha256"])
        if kind == "assemblies":
            for field in ("neuron_ids", "child_assembly_ids"):
                data[field] = [source.memory_identity(component, value) for value in data.get(field, ())]
            if data.get("assembly_neuron_id") is not None: data["assembly_neuron_id"] = source.memory_identity(component, data["assembly_neuron_id"])
        elif kind == "synapses":
            data.update(originalSourceId=data["source_id"], originalTargetId=data["target_id"], source_id=left, target_id=right)
    return data


def _active(source, kind, identifier):
    legacy = source.database.execute("SELECT legacy_active FROM native_memory_sources WHERE kind=? AND id=?", ({"neuron": "neurons", "assembly": "assemblies", "synapse": "synapses"}[kind], identifier)).fetchone()
    return bool(legacy is not None and legacy[0] or source.database.execute(
        "SELECT 1 FROM native_attention WHERE kind=? AND id=?", (kind, identifier)).fetchone())


def _identity(record):
    return {key: record[key] for key in ("originalId", "memoryRegionId", "sourceManifestSha256", "originalSourceId", "originalTargetId") if key in record}


def _neuron(source, record):
    active = _active(source, "neuron", record["id"])
    return {"id": record["id"], "label": str(record.get("label", "")), "region": str(record.get("region", "semantic")),
        "activation": _number(record.get("activation")) if active else 0., "importance": _number(record.get("importance")),
        "uncertainty": _number(record.get("uncertainty"), .5), "exposures": max(0, int(record.get("exposures", 0))),
        "createdAt": _timestamp(record.get("created_at")), "lastActivatedAt": _timestamp(record.get("last_activated_at")) if active else None,
        "aliases": [value for value in record.get("aliases", ()) if isinstance(value, str)], **_identity(record)}


def _assembly(source, record, *, members=None, size=256):
    neurons, children = record.get("neuron_ids", []), record.get("child_assembly_ids", [])
    selected_neurons = neurons[:size] if members is None else [member[3] for member in members if member[1] == "neuron"]
    selected_children = children[:max(0, size - len(selected_neurons))] if members is None else [member[3] for member in members if member[1] == "assembly"]
    return {"id": record["id"], "label": str(record.get("source_label", record.get("kind", "assembly"))), "region": "assembly",
        "neuronIds": selected_neurons, "childAssemblyIds": selected_children, "neuronCount": len(neurons), "childAssemblyCount": len(children),
        "relationshipsPaged": len(selected_neurons) < len(neurons) or len(selected_children) < len(children),
        "kind": str(record.get("kind", "knowledge")), "source": str(record.get("source", "")), "confidence": _number(record.get("confidence"), .5),
        "activation": 0., "activationObserved": False, "importance": _number(record.get("importance")), "rehearsals": max(0, int(record.get("rehearsals", 0))),
        "createdAt": _timestamp(record.get("created_at")), "lastRecalledAt": _timestamp(record.get("last_recalled_at")) if _active(source, "assembly", record["id"]) else None,
        "sourceLabel": str(record.get("source_label", "")) or None, "retainsSourceText": "source_text" in record, **_identity(record)}


def _synapse(source, record):
    sign, strength = record["effective_weight"], record["connection_strength"]
    return {"id": record["id"], "sourceId": record["source_id"], "targetId": record["target_id"], "kind": str(record.get("kind", "associates")),
        "effectiveWeight": sign, "connectionStrength": strength, "strengthLevels": 26, "resistance": record["connection_resistance"],
        "effectiveContribution": sign * strength, "eligibility": _number(record.get("eligibility")) if _active(source, "synapse", record["id"]) else 0.,
        "plasticity": _number(record.get("plasticity")), "stability": _number(record.get("stability")), "uses": max(0, int(record.get("uses", 0))),
        "lastUpdatedAt": _timestamp(record.get("last_updated_at")), **_identity(record)}


def query_ultra_substrate(engine, brain_id, query=None, *, metadata=None, expected_live=None):
    admit, cancelled = current_inspection_resources()
    if admit is None: raise ValueError("Ultra substrate inspection requires entered bounded resource admission")
    if metadata is None: metadata, _ = read_owned_json(engine, "brain.json", admit=admit, cancelled=cancelled)
    if metadata.get("brain_id") != brain_id: raise ValueError("Ultra memory inspection brain owner differs")
    if expected_live is not None and expected_live.get("persistence") != (metadata.get("substrate") or {}).get("persistence"):
        raise ValueError("Ultra committed memory differs from live source; save before inspection")
    raw = dict(query or {}); entity = raw.get("entity", "overview")
    if entity not in ("overview", "neurons", "assemblies", "synapses"): raise ValueError("invalid Ultra substrate facet")
    size = min(256, max(1, _count(raw.get("pageSize"), 64))); zoom = min(1., max(0., _number(raw.get("zoom"))))
    filters = {key: raw.get(key, "") for key in ("region", "search", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand")}
    if any(not isinstance(value, str) or len(value) > 512 for value in filters.values()): raise ValueError("Ultra substrate filter exceeds envelope")
    region, search, connected, members_of, source_region, target_region, band = (filters[key] for key in filters)
    if connected and entity != "synapses" or members_of and (entity != "assemblies" or zoom < .66 or any((region, search, connected, source_region, target_region))):
        raise ValueError("Ultra exact source filter does not match its facet")
    if bool(source_region) != bool(target_region) or source_region and (entity != "synapses" or zoom < .66): raise ValueError("Ultra pathway filter needs both exact regions and detailed synapses")
    if band not in ("", "quiet", "medium", "high") or band and (entity != "neurons" or zoom < .66): raise ValueError("Ultra activation-band filter needs detailed neurons")
    with native_source(engine, metadata, admit, cancelled) as (source, index, pointer):
        database = index.database; state = source.states["memory"]
        if expected_live is not None and (expected_live.get("stateRevision") != state["stateRevision"] or expected_live.get("counts") != {key: state["counts"][key] for key in ("neurons", "assemblies", "synapses")} or expected_live.get("attentionOverlay") != metadata.get("attention_overlay")):
            raise ValueError("Ultra committed memory activity/count frontier differs from its mutable live source")
        revision = digest({"memory": pointer["binding"]["nativeSource"], "index": pointer["index"]["sha256"]})
        binding = {"revision": revision, "entity": entity, "zoom": zoom, **filters}; offset = 0
        if raw.get("cursor"):
            try: saved = json.loads(base64.urlsafe_b64decode(raw["cursor"]))
            except (ValueError, TypeError): raise ValueError("invalid Ultra substrate cursor")
            if any(saved.get(key) != value for key, value in binding.items()): raise ValueError("Ultra substrate source/query cursor changed")
            offset = _count(saved.get("offset"))
        result = {"brainId": brain_id, "revision": revision, "source": "committed-ultra-store2-substrate", "entity": entity,
            "queriedAt": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"), "zoom": zoom,
            "totals": {key: sum(memory["counts"][key] for _component, _scope, memory in source.memories) for key in ("neurons", "assemblies", "synapses")},
            "matched": 0, "neurons": [], "assemblies": [], "synapses": [], "clusters": [], "clusterAnchors": [], "sparseAliases": [],
            "hasMore": False, "nextCursor": None, "integrity": {"generationManifestVerified": True, "selectedRangesVerified": True, "wholeRolePayloadScanned": False}}
        neuron_records, assembly_records = {}, {}
        aliases = set()
        def endpoint(identifier):
            for kind, collection, inspect in (("neurons", neuron_records, _neuron), ("assemblies", assembly_records, _assembly)):
                if identifier in collection and kind == "neurons": continue
                found = database.execute("SELECT * FROM native_memory WHERE kind=? AND id=?", (kind, identifier)).fetchone()
                if found is not None:
                    record = _raw(source, found)
                    if identifier not in collection: collection[identifier] = inspect(source, record, size=0) if kind == "assemblies" else inspect(source, record)
                    if kind == "assemblies" and record.get("assembly_neuron_id") is not None:
                        if record["assembly_neuron_id"] != identifier: raise ValueError("Ultra actual assembly backing neuron alias differs")
                        if not database.execute("SELECT 1 FROM native_memory WHERE kind='neurons' AND id=?", (identifier,)).fetchone(): raise ValueError("Ultra shared assembly-neuron source endpoint is absent")
                        if identifier not in aliases:
                            result["sparseAliases"].append({"assemblyId": identifier, "neuronId": identifier, "evidence": "actual-assembly_neuron_id"}); aliases.add(identifier)
        effective = "CASE WHEN EXISTS(SELECT 1 FROM native_memory_sources s WHERE s.kind=m.kind AND s.id=m.id AND s.legacy_active=1) OR EXISTS(SELECT 1 FROM native_attention a WHERE a.kind='neuron' AND a.id=m.id) THEN m.activation ELSE 0 END"
        where, args = "m.kind=?", ["neurons" if entity == "overview" else entity]
        if region:
            if entity == "synapses":
                where += " AND EXISTS(SELECT 1 FROM native_memory e WHERE e.kind IN ('neurons','assemblies') AND (e.id=m.source OR e.id=m.target) AND e.region=?)"
            else: where += " AND m.region=?"
            args.append(region)
        if search: where += " AND (instr(lower(m.label),?)>0 OR instr(lower(m.id),?)>0)"; args.extend([search.casefold()] * 2)
        if connected: where += " AND (m.source=? OR m.target=?)"; args.extend([connected, connected])
        if source_region:
            where += " AND EXISTS(SELECT 1 FROM native_memory s WHERE s.kind='neurons' AND s.id=m.source AND s.region=?) AND EXISTS(SELECT 1 FROM native_memory t WHERE t.kind='neurons' AND t.id=m.target AND t.region=?)"
            args.extend([source_region, target_region]); result["pathwayFilter"] = {"sourceRegion": source_region, "targetRegion": target_region}
        if band:
            where += " AND (CASE WHEN (" + effective + ")>=.66 THEN 'high' WHEN (" + effective + ")>=.2 THEN 'medium' ELSE 'quiet' END)=?"; args.append(band); result["activationBand"] = band
        matched = database.execute("SELECT COUNT(*) FROM native_memory m WHERE " + where, args).fetchone()[0]
        next_offset = offset
        if members_of:
            location = database.execute("SELECT * FROM native_memory WHERE kind='assemblies' AND id=?", (members_of,)).fetchone()
            if location is None: raise ValueError("Ultra selected assembly source is absent")
            record = _raw(source, location); neuron_count = len(record.get("neuron_ids", []))
            matched = neuron_count + len(record.get("child_assembly_ids", []))
            # Two exact index ranges avoid a cardinality-sized TEMP sort of a
            # large assembly merely to return a small membership page.
            members = list(database.execute("SELECT assembly,kind,ordinal,member FROM native_members WHERE assembly=? AND kind='neuron' AND ordinal>=? ORDER BY ordinal LIMIT ?", (members_of, offset, size))) if offset < neuron_count else []
            if len(members) < size:
                members.extend(database.execute("SELECT assembly,kind,ordinal,member FROM native_members WHERE assembly=? AND kind='assembly' AND ordinal>=? ORDER BY ordinal LIMIT ?", (members_of, max(0, offset - neuron_count), size - len(members))))
            assembly_records[members_of] = _assembly(source, record, members=members)
            for member in members: endpoint(member[3])
            endpoint(members_of)
            result["membershipPage"] = {"assemblyId": members_of, "total": matched, "offset": offset, "returned": len(members),
                "members": [{"assemblyId": item[0], "memberKind": item[1], "ordinal": item[2], "memberId": item[3]} for item in members]}
            next_offset += len(members)
        elif entity == "synapses" and zoom < .66 and not any((connected, source_region, region, search)):
            matched = database.execute("SELECT COUNT(*) FROM native_pathways").fetchone()[0]
            rows = database.execute("SELECT source_region,target_region,count,negative,zero_count,positive FROM native_pathways ORDER BY source_region,target_region LIMIT ? OFFSET ?", (size, offset))
            regions = set()
            for left, right, count, negative, zero, positive in rows:
                regions.update((left, right))
                result["clusters"].append({"id": "ultra-pathway-" + digest([left, right]), "kind": "pathway", "label": left + " → " + right,
                    "sourceRegion": left, "targetRegion": right, "count": count, "activeCount": 0, "meanActivation": 0., "maxActivation": 0.,
                    "effectiveWeights": {"negative": negative, "zero": zero, "positive": positive}, "activationObserved": False})
            for label in sorted(regions):
                count, active, mean, maximum = database.execute("SELECT COUNT(*),SUM(CASE WHEN (" + effective + ")>=.1 THEN 1 ELSE 0 END),AVG(" + effective + "),MAX(" + effective + ") FROM native_memory m WHERE m.kind='neurons' AND m.region=?", (label,)).fetchone()
                result["clusterAnchors"].append({"id": "ultra-region-" + digest(["neurons", label]), "kind": "region", "label": label, "region": label,
                    "count": count, "activeCount": active or 0, "meanActivation": mean or 0., "maxActivation": maximum or 0., "effectiveWeights": {"negative": 0, "zero": 0, "positive": 0}})
            next_offset += len(result["clusters"])
        elif entity == "overview" or zoom < .66 and entity in ("neurons", "assemblies"):
            # Actual committed metadata totals, not hypothetical semantic cells.
            grouping = "m.region"
            total = database.execute("SELECT COUNT(*) FROM (SELECT " + grouping + " FROM native_memory m WHERE " + where + " GROUP BY " + grouping + ")", args).fetchone()[0]
            rows = database.execute("SELECT m.region,COUNT(*),SUM(CASE WHEN (" + effective + ")>=.1 THEN 1 ELSE 0 END),AVG(" + effective + "),MAX(" + effective + ") FROM native_memory m WHERE " + where + " GROUP BY m.region ORDER BY m.region LIMIT ? OFFSET ?", (*args, size, offset))
            for label, count, active, mean, maximum in rows:
                result["clusters"].append({"id": "ultra-region-" + digest([entity, label]), "kind": "region", "label": label, "region": label,
                    "count": count, "activeCount": active, "meanActivation": mean, "maxActivation": maximum, "effectiveWeights": {"negative": 0, "zero": 0, "positive": 0}})
            matched = total; next_offset += len(result["clusters"])
        else:
            locations = list(database.execute("SELECT m.* FROM native_memory m WHERE " + where + " ORDER BY m.ordinal,m.id LIMIT ? OFFSET ?", (*args, size, offset)))
            for location in locations:
                record = _raw(source, location)
                if entity == "neurons": neuron_records[record["id"]] = _neuron(source, record)
                elif entity == "assemblies":
                    assembly_records[record["id"]] = _assembly(source, record, size=size)
                    for identifier in (*assembly_records[record["id"]]["neuronIds"], *assembly_records[record["id"]]["childAssemblyIds"]): endpoint(identifier)
                    endpoint(record["id"])
                else:
                    result["synapses"].append(_synapse(source, record)); endpoint(record["source_id"]); endpoint(record["target_id"])
            next_offset += len(locations)
        result["neurons"], result["assemblies"] = list(neuron_records.values()), list(assembly_records.values())
        for assembly in result["assemblies"]:
            if assembly["id"] in neuron_records: assembly.update(activation=neuron_records[assembly["id"]]["activation"], activationObserved=True)
        result["matched"] = matched; result["hasMore"] = next_offset < matched
        if result["hasMore"]: result["nextCursor"] = base64.urlsafe_b64encode(canonical({**binding, "offset": next_offset})).decode()
        if len(canonical(result)) > 16 * 1024 * 1024: raise ValueError("Ultra inspection transport requires a narrower selected page")
        return result
