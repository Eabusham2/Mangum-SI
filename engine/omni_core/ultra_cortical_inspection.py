"""Selected Store2 contact/control windows; no native owner construction."""
from __future__ import annotations

import base64
import hashlib
import json
import struct

from .whole_brain_catalog import canonical, digest, read_owned_json
from .ultra_whole_brain_catalog import native_source
from .inspection_resources import current_inspection_resources


def _count(value, default=0):
    value = default if value is None else value
    if type(value) is not int or value < 0: raise ValueError("invalid Ultra cortical selected count")
    return value


def _public(module): return {key: value for key, value in module.items() if key != "source"}


def _codes(source, streams, role, bits, row, columns, first, end, component):
    start, finish = first * bits // 8, (end * bits + 7) // 8
    stride = (columns * bits + 7) // 8
    data = source.stream(component, streams[role], row * stride + start, finish - start)
    for column in range(first, end):
        bit = column * bits - start * 8; index = bit // 8; shift = bit % 8
        value = data[index] >> shift
        if shift + bits > 8: value |= data[index + 1] << (8 - shift)
        yield value & ((1 << bits) - 1)


def _contacts(source, module, row, first, end):
    streams = module["source"]["streams"]; repeated = module["storageKind"] == "repeated-contact-page"
    prefix = "parallel_" if repeated else ""
    columns = module["columns"]
    component = module["source"]["component"]
    signs = _codes(source, streams, prefix + "signs", 2, row, columns, first, end, component)
    strengths = _codes(source, streams, prefix + "strengths", 5, row, columns, first, end, component)
    resistance = _codes(source, streams, prefix + "resistance", 4, row, columns, first, end, component)
    flags = source.stream(component, streams["parallel_flags"], first, end - first) if repeated and "parallel_flags" in streams else None
    endpoints = source.stream(component, streams["parallel_endpoints"], first * 24, (end - first) * 24) if repeated else None
    for position, (sign, strength, resist) in enumerate(zip(signs, strengths, resistance), first):
        if sign == 3 or strength > 25: raise ValueError("Ultra selected contact contains a reserved sign/strength code")
        if flags is not None and flags[position - first] not in (0, 1): raise ValueError("Ultra repeated-contact presence code differs")
        if flags is not None and flags[position - first] == 0: continue
        actual_row, column, extra = row, position, {}
        if endpoints is not None:
            contact_id, actual_row, column = struct.unpack_from("<QQQ", endpoints, (position - first) * 24)
            if actual_row >= module["parentRows"] or column >= module["parentColumns"]: raise ValueError("Ultra selected repeated contact exceeds its actual parent owner geometry")
            extra = {"ordinal": contact_id, "slot": position}
        value = sign - 1
        yield {"row": actual_row, "column": column, "value": value, "strength": strength + 1, "strengthLevels": 26,
            "resistance": resist, "effectiveContribution": value * (strength + 1), "isRepeatedContact": repeated,
            "activationObserved": False, "activation": None, **extra}


def query_ultra_cortex(engine, brain_id, query, *, metadata=None):
    admit, cancelled = current_inspection_resources()
    if admit is None: raise ValueError("Ultra cortical inspection requires entered bounded resource admission")
    if metadata is None: metadata, _ = read_owned_json(engine, "brain.json", admit=admit, cancelled=cancelled)
    if metadata.get("brain_id") != brain_id: raise ValueError("Ultra cortical source brain identity differs")
    entity = query.get("entity", "modules")
    if entity not in ("modules", "rows", "elements", "links", "boundaries"): raise ValueError("invalid Ultra cortical facet")
    size = max(1, min(256, _count(query.get("pageSize"), 64)))
    offset, row = _count(query.get("offset")), _count(query.get("row"))
    selected_id, group, search = query.get("moduleId", ""), query.get("group", ""), query.get("search", "")
    if any(not isinstance(value, str) or len(value) > 512 for value in (selected_id, group, search)): raise ValueError("Ultra cortical filter exceeds envelope")
    search = search.casefold()
    with native_source(engine, metadata, admit, cancelled) as (source, index, pointer):
        database = index.database
        revision = digest({"binding": pointer["binding"], "index": pointer["index"]["sha256"], "context": metadata.get("recent_token_context", [])})
        binding = {"revision": revision, "entity": entity, "moduleId": selected_id, "group": group, "search": search, "row": row}
        if query.get("cursor"):
            try: decoded = json.loads(base64.urlsafe_b64decode(query["cursor"]))
            except (TypeError, ValueError): raise ValueError("invalid Ultra cortical cursor")
            if any(decoded.get(key) != value for key, value in binding.items()): raise ValueError("Ultra cortical source/query cursor changed")
            offset = _count(decoded.get("offset"))
        retained_body_bytes = 0
        def read_module(identifier, length):
            admit(source.metadata_bytes + 1024 * 1024 + retained_body_bytes + length * 12, "Ultra admitted selected owner lane metadata")
            value = database.execute("SELECT body FROM native_modules WHERE id=?", (identifier,)).fetchone()
            if value is None: raise ValueError("Ultra source module location disappeared")
            return json.loads(value[0])
        selected_row = database.execute("SELECT id,length(body) FROM native_modules WHERE id=?", (selected_id,)).fetchone() if selected_id else None
        selected = read_module(*selected_row) if selected_row else None
        if selected_row: retained_body_bytes = selected_row[1] * 12
        where, args = "1", []
        if group: where += " AND group_name=?"; args.append(group)
        if search: where += " AND (instr(lower(body),?)>0)"; args.append(search)
        records, total, next_offset = [], 0, offset
        if entity == "modules":
            total = database.execute("SELECT COUNT(*) FROM native_modules WHERE " + where, args).fetchone()[0]
            locations = list(database.execute("SELECT id,length(body) FROM native_modules WHERE " + where + " ORDER BY id LIMIT ? OFFSET ?", (*args, size, offset)))
            for identifier, length in locations:
                value = _public(read_module(identifier, length)); records.append(value)
                retained_body_bytes += len(canonical(value)) * 8
            next_offset += len(records)
        elif entity in ("rows", "elements", "links"):
            if selected is None: raise ValueError("Ultra cortical selected native owner field is absent")
            if entity == "rows":
                total = selected["rows"]
                records = [{"row": index, "columns": selected["columns"], "activationObserved": False, "activation": None}
                    for index in range(offset, min(total, offset + size))]
                next_offset += len(records)
            elif selected["field"] == "control" and entity == "links":
                # A cell's adaptive control is not an additional synapse.
                total, next_offset = 0, 0
            else:
                if row >= selected["rows"]: raise ValueError("Ultra cortical selected row exceeds its actual shape")
                total = selected["columns"]
                if offset > total: raise ValueError("Ultra cortical selected offset exceeds actual shape")
                next_offset = min(total, offset + size)
                if selected["field"] == "control":
                    streams = selected["source"]["streams"]
                    codes = source.stream("neural", streams["codes"], offset, next_offset - offset)
                    remainders = source.stream("neural", streams["remainders"], offset * 2, (next_offset - offset) * 2)
                    for index, raw in enumerate(codes, offset):
                        code = raw - 256 if raw >= 128 else raw
                        remainder = struct.unpack_from("<h", remainders, (index - offset) * 2)[0]
                        if not -26 <= code <= 26 or not -4095 <= remainder <= 4095: raise ValueError("Ultra neuron control code/remainder is invalid")
                        records.append({"row": row, "column": index, "code": code, "remainder": remainder,
                            "controlFamily": selected["controlFamily"], "circuitRole": selected["circuitRole"],
                            "encoding": "signed26-neuron-control", "activationObserved": False, "activation": None})
                else:
                    records = list(_contacts(source, selected, row, offset, next_offset))
                    if entity == "links":
                        bias = selected["field"] == "bias"
                        records = [{"moduleId": selected_id, "sourceAxis": "constant-one" if bias else "tensor-column",
                            "sourceIndex": 0 if bias else contact["column"], "targetAxis": "output-row" if bias else "tensor-row",
                            "targetIndex": contact["column"] if bias else contact["row"],
                            "relationship": "packed-bias-addition" if bias else "packed-weight-coordinate",
                            "semanticExplanationVerified": False, **{key: value for key, value in contact.items() if key not in ("row", "column")}}
                            for contact in records]
        else:
            tokens = metadata.get("recent_token_context", []); total = len(tokens); next_offset = min(total, offset + size)
            special = {0: "padding", 1: "start", 2: "end", 259: "human-boundary", 260: "brain-boundary"}
            for position in range(offset, next_offset):
                token = tokens[position]
                if type(token) is not int or not 0 <= token <= 260: raise ValueError("Ultra observed token boundary is invalid")
                records.append({"position": position, "tokenId": token, "kind": special.get(token, "utf8-byte"),
                    "byteValue": token - 3 if 3 <= token <= 258 else None, "embeddingRow": token, "languageHeadRow": token,
                    "observedInput": True, "firingObserved": False, "activation": None})
        # SQL aggregate metadata stays on disk. Do not materialize every
        # module record just to populate the summary above a selected page.
        summary = database.execute("SELECT body FROM native_summary").fetchall()
        if len(summary) != 1: raise ValueError("Ultra source summary closure differs")
        totals = json.loads(summary[0][0]); groups = totals["groups"]
        has_more = next_offset < total
        return {"brainId": brain_id, "revision": revision, "source": "committed-ultra-store2-cortex", "entity": entity,
            "total": total, "offset": offset, "returned": len(records), "records": records, "hasMore": has_more,
            "nextCursor": base64.urlsafe_b64encode(canonical({**binding, "offset": next_offset})).decode() if has_more else None,
            "selectedModule": _public(selected) if selected else None, "groups": groups,
            **{key: totals[key] for key in ("moduleCount", "packedBytes", "logicalParameters", "connectionStateBytes", "structuralBytes")},
            "logicalInventoryComplete": True, "scannedThrough": next_offset,
            "inventory": {"baseLogicalParameters": totals["logicalParameters"], "baseLogicalInventoryComplete": True,
                **{key: totals[key] for key in ("repeatedContactPages", "allocatedRepeatedContactSlots", "repeatedLiveContacts", "controlValues")}},
            "activity": {"observed": False, "reason": "committed-native-connections-and-control-codes-do-not-prove-forward-firing"},
            "integrity": {"generationManifestVerified": True, "selectedTernaryCodesValidated": entity in ("elements", "links") and selected is not None and selected["field"] != "control",
                "selectedControlCodesValidated": entity == "elements" and selected is not None and selected["field"] == "control", "wholeRolePayloadScanned": False},
            "relationships": {"kind": "computational-dependencies-not-semantic-explanation", "ideaInputs": [], "tokenInputs": []}}
