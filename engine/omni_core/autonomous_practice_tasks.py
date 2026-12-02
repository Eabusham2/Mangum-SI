"""Host-owned, verifiable file and answer tasks for autonomous same-brain practice.

The actor has a tiny *data* interface, not Python, a shell, or a host file tool.
Fixtures are generated independently of the actor; expected results never enter
its workspace. A successful action, finished reply, or model-written verifier is
not task success. Only the fixed verifier can issue a PracticeVerification.

This is an application capability boundary, not an OS process sandbox. No model
code is executed. Attempts retain exact files and receipts in their candidate's
private directory. Normal app permissions and candidate publication remain the
caller's responsibility. This module neither constructs nor trains a brain.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Context, Decimal, InvalidOperation, localcontext
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import tomllib
import uuid
import weakref
from xml.etree import ElementTree


LEGACY_PRACTICE_FAMILIES = ("json-ledger", "csv-repair")
PRACTICE_FAMILIES = (*LEGACY_PRACTICE_FAMILIES, "markdown-brief")
TASK_VERSION = 1
_FORMAT = "omni-autonomous-practice-task"
_OUTCOME = "omni-verified-practice-outcome"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_NAME = re.compile(r"[a-z][a-z0-9_-]{0,46}\.[a-z0-9]{1,12}\Z")
_FOLDER = re.compile(r"[a-z][a-z0-9_-]{0,31}\Z")
_RESERVED_FOLDER = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])\Z")
_OWNER_FAMILY = re.compile(r"owner-[a-z][a-z0-9-]{0,35}\Z")
_XML_DECLARED_ENCODING = re.compile(r"""\ufeff?<\?xml[ \t\r\n]+[^?]*\bencoding[ \t\r\n]*=[ \t\r\n]*(['"])([^'"]+)\1""")
_RULE_COMPARISONS = frozenset(("json-checks", "jsonl-checks", "text-checks"))
_OWNER_COMPARISONS = _RULE_COMPARISONS | {
    "json-value", "jsonl-record-multiset", "toml-value", "csv-row-multiset", "text-line-multiset", "xml-tree"}
_JSONL_SUFFIXES = (".jsonl", ".ndjson")
_JSON_STRING_MARK = re.compile(r'["\\\r\n]')
_SURROGATE_RUN = re.compile(r"[\ud800-\udfff]+")
_TEXT_CHECK_FIELDS = {"contains": ("text",), "not-contains": ("text",), "contains-input": ("source",),
    "ordered": ("texts",), "occurrences": ("text", "min", "max")}
_JSON_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "number": Decimal, "null": type(None)}
_JSON_CHECK_FIELDS = {"exists": (), "missing": (), "equals": ("value",), "equals-input": ("source", "inputPath"), "type": ("type",),
    "equals-input-reduction": ("source", "inputPath", "reduction", "itemPath"),
    "number-between": ("min", "max"), "length-between": ("min", "max"), "unique": ()}
_NOT_FOUND = object()
_BLOCK = 65536
_CHUNKED_OUTPUT_BYTES = 4096
_OUTPUT_ARGUMENT_BYTES = 512
_ANSWER_RECORD = "practice-answer.txt"
_ACTION_KEYS = {"inspect": {"action"}, "list": {"action"}, "plan": {"action", "content"},
    "read": {"action", "path"}, "write": {"action", "path", "content"},
    "append": {"action", "path", "content"}, "copy": {"action", "path", "source"},
    "remove": {"action", "path"}, "submit": {"action", "content"}, "finish": {"action"}}
_ISSUER = object()
_ISSUED = weakref.WeakKeyDictionary()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _private_workspace_path(name):
    if type(name) is not str or len(name) > 128:
        return False
    parts = name.split("/")
    return (len(parts) <= 3 and _NAME.fullmatch(parts[-1]) is not None
            and (len(parts) == 1 or not _RESERVED_FOLDER.fullmatch(parts[-1].split(".", 1)[0]))
            and all(_FOLDER.fullmatch(part) and not _RESERVED_FOLDER.fullmatch(part) for part in parts[:-1]))


def _workspace_folders(names):
    return {"/".join(parts[:i]) for name in names for parts in [name.split("/")] for i in range(1, len(parts))}


def _windows_reparse(info):
    return bool(getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _json(raw):
    def invalid(_):
        raise ValueError("non-finite JSON value")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object, parse_constant=invalid)


def _csv_bytes(header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _csv_rows(raw, header):
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True))
    if not rows or rows[0] != list(header) or any(len(row) != len(header) for row in rows[1:]):
        raise ValueError("CSV schema differs from the task contract")
    return rows[1:]


def _json_value(value):
    if type(value) is dict:
        return "object", tuple((key, _json_value(item)) for key, item in sorted(value.items()))
    if type(value) is list:
        return "array", tuple(map(_json_value, value))
    # Tag scalars: in Python, True compares equal to Decimal(1).
    return type(value), value


def _toml_value(value):
    if type(value) is dict:
        return "table", tuple((key, _toml_value(item)) for key, item in sorted(value.items()))
    if type(value) is list:
        return "array", tuple(map(_toml_value, value))
    if type(value) in (date, datetime, time):
        return type(value), value.isoformat()
    if type(value) is Decimal and not value.is_finite():
        raise ValueError("non-finite TOML value")
    return type(value), value


def _precise_json(text):
    def reject_constant(_):
        raise ValueError("non-finite JSON value")
    return json.loads(text, object_pairs_hook=_json_object, parse_int=Decimal,
                      parse_float=Decimal, parse_constant=reject_constant)


def _jsonl_lines(text):
    # A record terminator isn't an extra record; a blank line is invalid.
    return text.removesuffix("\n").split("\n") if text else []


def _jsonl_records(text):
    lines = _jsonl_lines(text)
    if len(lines) > 512:
        raise ValueError("JSON Lines exceeds its bounded record count")
    return [_precise_json(line) for line in lines]


def _bounded_json_index(value):
    return type(value) is Decimal and 0 <= value <= 4096 and value == value.to_integral_value()


def _json_path(path):
    if (type(path) is not list or len(path) > 16
            or any(not (type(key) is str and len(key) <= 128 and "\0" not in key or _bounded_json_index(key))
                   for key in path)):
        raise ValueError("Invalid JSON check path")
    return tuple(key if type(key) is str else int(key) for key in path)


def _json_at_path(value, path):
    for key in path:
        if type(value) is dict and type(key) is str:
            value = value.get(key, _NOT_FOUND)
        elif type(value) is list and type(key) is int and key < len(value):
            value = value[key]
        else:
            return _NOT_FOUND
    return value


def _json_input_reduction(rows, reduction, item_path):
    path = _json_path(item_path)
    if type(rows) is not list or len(rows) > 512 or type(reduction) is not str or reduction not in {"count", "sum", "min", "max"}:
        raise ValueError("JSON reduction needs a bounded input array and a named operation")
    if reduction == "count":
        if path:
            raise ValueError("JSON count does not select a member field")
        return Decimal(len(rows))
    values = [_json_at_path(item, path) for item in rows]
    for value in values:
        if type(value) is not Decimal or not value.is_finite():
            raise ValueError("JSON numeric reductions need exact numbers for every selected member")
        parts = value.as_tuple()
        if len(parts.digits) > 128 or abs(parts.exponent) > 128:
            raise ValueError("JSON reduction numeric extent is too large")
    if reduction == "sum":
        # With at most 512 values, at most 128 digits each and exponents
        # within +/-128, 400 digits preserve the entire exact aligned sum.
        with localcontext(Context(prec=400, Emin=-512, Emax=512)):
            return sum(values, Decimal(0))
    if not values:
        raise ValueError("JSON extrema require a nonempty input array")
    return (min if reduction == "min" else max)(values)


def _json_check_spec(text, inputs, *, allow_jsonl_inputs=False):
    value = _precise_json(text)
    if type(value) is not dict or set(value) != {"checks"} or type(value["checks"]) is not list or not 1 <= len(value["checks"]) <= 32:
        raise ValueError("Expected one bounded JSON check list")
    result, frozen_inputs = [], {}
    for row in value["checks"]:
        op = row.get("op") if type(row) is dict else None
        if type(op) is not str or op not in _JSON_CHECK_FIELDS or set(row) != {"path", "op", *_JSON_CHECK_FIELDS[op]}:
            raise ValueError("Invalid JSON check")
        path = _json_path(row["path"])
        extra = tuple(row[key] for key in _JSON_CHECK_FIELDS[op])
        if op == "type" and (type(extra[0]) is not str or extra[0] not in _JSON_TYPES):
            raise ValueError("Invalid JSON check type")
        if op in ("number-between", "length-between") and (any(type(bound) is not Decimal for bound in extra)
                or extra[0] > extra[1] or op == "length-between" and not all(map(_bounded_json_index, extra))):
            raise ValueError("Invalid JSON check bounds")
        if op in ("equals-input", "equals-input-reduction"):
            name, input_path, *reduction = extra
            if type(name) is not str or name not in inputs:
                raise ValueError("JSON check may reference only an immutable declared input")
            if name not in frozen_inputs:
                parse = _jsonl_records if allow_jsonl_inputs and name.endswith(_JSONL_SUFFIXES) else _precise_json
                frozen_inputs[name] = parse(inputs[name].decode("utf-8"))
            frozen_value = _json_at_path(frozen_inputs[name], _json_path(input_path))
            if frozen_value is _NOT_FOUND:
                raise ValueError("JSON check's declared input path does not exist")
            if reduction:
                frozen_value = _json_input_reduction(frozen_value, *reduction)
            op, extra = "equals", (frozen_value,)
        result.append((op, path, extra))
    return tuple(result)


def _json_checks_match(content, checks):
    for op, path, args in checks:
        value = _json_at_path(content, path)
        if op == "missing":
            if value is not _NOT_FOUND:
                return False
        elif value is _NOT_FOUND:
            return False
        elif op == "equals" and _json_value(value) != _json_value(args[0]):
            return False
        elif op == "type" and type(value) is not _JSON_TYPES[args[0]]:
            return False
        elif op == "number-between" and (type(value) is not Decimal or not args[0] <= value <= args[1]):
            return False
        elif op == "length-between" and (type(value) not in (dict, list, str) or not args[0] <= len(value) <= args[1]):
            return False
        elif op == "unique" and (type(value) is not list or len(set(map(_json_value, value))) != len(value)):
            return False
    return True


def _text_literal(value):
    if type(value) is not str or not value or "\0" in value or len(value.encode("utf-8")) > 384:
        raise ValueError("Text checks require nonempty bounded UTF-8 literals")
    return value.replace("\r\n", "\n")


def _text_check_spec(raw, inputs):
    value = _json(raw)
    if type(value) is not dict or set(value) != {"checks"} or type(value["checks"]) is not list or not 1 <= len(value["checks"]) <= 32:
        raise ValueError("Expected one bounded text check list")
    result = []
    for row in value["checks"]:
        op = row.get("op") if type(row) is dict else None
        if type(op) is not str or op not in _TEXT_CHECK_FIELDS or set(row) != {"op", *_TEXT_CHECK_FIELDS[op]}:
            raise ValueError("Invalid text check")
        if op == "contains-input":
            source = row["source"]
            if type(source) is not str or source not in inputs:
                raise ValueError("Text check may reference only an immutable declared input")
            args = (_text_literal(inputs[source].decode("utf-8").replace("\r\n", "\n").removesuffix("\n")),)
            op = "contains"
        elif op == "ordered":
            texts = row["texts"]
            if type(texts) is not list or not 2 <= len(texts) <= 16:
                raise ValueError("Ordered text checks need two to sixteen literals")
            args = tuple(_text_literal(text) for text in texts)
        else:
            args = (_text_literal(row["text"]),)
            if op == "occurrences":
                low, high = row["min"], row["max"]
                if type(low) is not int or type(high) is not int or not 0 <= low <= high <= 512:
                    raise ValueError("Invalid text check occurrence bounds")
                args += (low, high)
        result.append((op, args))
    return tuple(result)


def _text_checks_match(raw, checks):
    text = raw.decode("utf-8").replace("\r\n", "\n")
    for op, args in checks:
        if op == "contains" and args[0] not in text or op == "not-contains" and args[0] in text:
            return False
        if op == "occurrences" and not args[1] <= text.count(args[0]) <= args[2]:
            return False
        if op == "ordered":
            offset = 0
            for literal in args:
                position = text.find(literal, offset)
                if position < 0:
                    return False
                offset = position + len(literal)
    return True


class _PracticeXmlTree(ElementTree.TreeBuilder):
    def __init__(self):
        super().__init__()
        self.source_values = []

    def doctype(self, name, pubid, system):
        raise ValueError("Practice XML does not allow a document type")

    def pi(self, target, text):
        raise ValueError("Practice XML does not allow processing instructions")

    def start_ns(self, prefix, uri):
        self.source_values.extend((prefix, uri))

    def comment(self, text):
        self.source_values.extend((text, text.strip()))


def _practice_xml(text):
    # Workspace files are written as UTF-8. A parser given a Unicode string
    # ignores the declaration, so check it before accepting the saved bytes.
    declaration = _XML_DECLARED_ENCODING.match(text)
    if declaration is not None and declaration[2].lower() != "utf-8":
        raise ValueError("Practice XML must use UTF-8")
    builder = _PracticeXmlTree()
    root = ElementTree.fromstring(text, parser=ElementTree.XMLParser(target=builder))
    return root, builder.source_values


def _owner_output_value(mode, raw, inputs=None):
    if mode == "bytes":
        return raw
    if mode == "text-checks":
        return _text_check_spec(raw, inputs or {})
    text = raw.decode("utf-8")
    if mode == "json-value":
        return _json_value(_precise_json(text))
    if mode == "jsonl-record-multiset":
        return Counter(map(_json_value, _jsonl_records(text)))
    if mode == "toml-value":
        return _toml_value(tomllib.loads(text, parse_float=Decimal))
    if mode == "xml-tree":
        root, _ = _practice_xml(text)
        # Expanded names and cardinality preserve the ordered tree without
        # recursion. XML text and tail whitespace are part of the result.
        return tuple((node.tag, tuple(sorted(node.attrib.items())), node.text or "", node.tail or "", len(node))
                     for node in root.iter())
    if mode in ("json-checks", "jsonl-checks"):
        return _json_check_spec(text, inputs or {}, allow_jsonl_inputs=mode == "jsonl-checks")
    if mode == "csv-row-multiset":
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
        if not rows or not rows[0] or not all(rows[0]) or len(set(rows[0])) != len(rows[0]) or any(
                len(row) != len(rows[0]) for row in rows[1:]):
            raise ValueError("invalid CSV header or row extent")
        return tuple(rows[0]), tuple(sorted(tuple(row) for row in rows[1:]))
    if mode == "text-line-multiset":
        # A final record terminator is not an extra line; multiple final
        # newlines and all other text (including whitespace) remain data.
        text = text.replace("\r\n", "\n")
        return tuple(sorted(text.removesuffix("\n").split("\n"))) if text else ()
    raise ValueError("unknown owner output comparison")


_OWNER_PARSE_ERRORS = (ValueError, csv.Error, InvalidOperation, RecursionError, ElementTree.ParseError)


def _required_value_bytes(value):
    values = [value]
    while values:
        item = values.pop()
        if type(item) is str:
            try:
                raw = item.encode("utf-8")
            except UnicodeEncodeError:
                # Keep the exact decoded byte identity, but also inspect the
                # valid text on either side of invalid escaped code points.
                yield item.encode("utf-8", errors="surrogatepass")
                yield from (part.encode("utf-8") for part in _SURROGATE_RUN.split(item) if part)
            else:
                yield raw
        elif type(item) in (int, Decimal):
            yield str(item).encode("ascii")
            if type(item) is Decimal and item.is_finite():
                parts = item.as_tuple()
                if len(parts.digits) <= 512 and abs(parts.exponent) <= 512:
                    fixed = format(item, "f")
                    if "." in fixed:
                        fixed = fixed.rstrip("0").rstrip(".")
                    yield ("0" if item.is_zero() else fixed).encode("ascii")
        elif type(item) in (date, datetime, time):
            yield item.isoformat().encode("ascii")
        elif type(item) is list:
            values.extend(item)
        elif type(item) is dict:
            values.extend(item.keys())
            values.extend(item.values())


def _json_source_bytes(text):
    try:
        value = _precise_json(text)
    except (ValueError, InvalidOperation, RecursionError):
        # An intermediate write is journaled even when malformed and can
        # be replayed after a later repair. Decode complete string tokens
        # for source inspection without relaxing the outcome verifier.
        start, escaped = None, -1
        for match in _JSON_STRING_MARK.finditer(text):
            mark, index = match[0], match.start()
            if mark in "\r\n":
                start = None  # Literal newlines cannot be inside JSON strings.
            elif index == escaped:
                continue
            elif mark == '"':
                if start is None:
                    start = index
                else:
                    token, start = text[start:index + 1], None
                    try:
                        decoded = json.loads(token)
                    except ValueError:
                        continue
                    yield from _required_value_bytes(decoded)
            elif start is not None:
                escaped = index + 1
    else:
        yield from _required_value_bytes(value)


def _structured_source_bytes(name, raw, mode=None):
    """Check decoded values as well as the original bytes. Never execute a fixture."""
    if mode == "json-checks":
        mode = "json-value"
    if mode in ("jsonl-record-multiset", "jsonl-checks") or (
            name.endswith(_JSONL_SUFFIXES) and mode not in ("json-value", "toml-value", "csv-row-multiset", "xml-tree")):
        for line in _jsonl_lines(raw.decode("utf-8")):
            yield from _json_source_bytes(line)
        return
    if mode not in ("json-value", "toml-value", "csv-row-multiset", "xml-tree"):
        extension = name.rsplit(".", 1)[-1]
        mode = {"json": "json-value", "toml": "toml-value", "csv": "csv-row-multiset", "xml": "xml-tree"}.get(extension)
    if mode is None:
        return
    try:
        text = raw.decode("utf-8")
        if mode == "xml-tree":
            root, extra = _practice_xml(text)
            yield from (item.encode("utf-8") for item in extra if item)
            for node in root.iter():
                for name in (node.tag, *node.attrib):
                    if name.startswith("{"):
                        yield name.rsplit("}", 1)[1].encode("utf-8")
                for item in (node.tag, node.text, node.tail, *node.attrib, *node.attrib.values()):
                    if item:
                        yield item.encode("utf-8")
            return
        if mode == "toml-value":
            # Comments are ignored by the semantic verifier but retained
            # verbatim. Include every possible full comment suffix, even
            # when a quoted value or the comment itself contains '#'.
            work = 0
            for line in text.split("\n"):
                for match in re.finditer("#", line):
                    extent = len(line) - match.end()
                    work += 1 + 4 * extent
                    if work > 2 * 1024**2:
                        raise RuntimeError("Practice could not finish the exact TOML comment source check")
                    comment = line[match.end():].strip(" \t\r")
                    if comment:
                        yield comment.encode("utf-8")
        if mode == "json-value":
            yield from _json_source_bytes(text)
        elif mode == "csv-row-multiset":
            yield from _required_value_bytes(list(csv.reader(io.StringIO(text, newline=""), strict=True)))
        else:
            yield from _required_value_bytes(tomllib.loads(text, parse_float=Decimal))
    except _OWNER_PARSE_ERRORS:
        # Malformed files still get the raw check and cannot pass their
        # structured verifier. No partial parse can make an output successful.
        return


def _file_source_bytes(name, raw, mode=None, *, include_raw=True):
    if include_raw:
        yield raw
    yield from _structured_source_bytes(name, raw, mode)


def _owner_output_matches(mode, actual, expected, inputs=None):
    if actual is None:
        return False
    try:
        if mode in ("json-checks", "jsonl-checks"):
            parse = _jsonl_records if mode == "jsonl-checks" else _precise_json
            return _json_checks_match(parse(actual.decode("utf-8")), _owner_output_value(mode, expected, inputs))
        if mode == "text-checks":
            return _text_checks_match(actual, _owner_output_value(mode, expected, inputs))
        return _owner_output_value(mode, actual) == _owner_output_value(mode, expected)
    except _OWNER_PARSE_ERRORS:
        return False


def _integer(value):
    return type(value) is int


def _json_ledger(seed):
    rng = random.Random(seed)
    ids = ["account-" + letter for letter in ("a", "b", "c")]
    accounts = [{"id": key, "openingCents": rng.randrange(1000, 9000)} for key in ids]
    transfers = []
    for _ in range(6):
        source, target = rng.sample(ids, 2)
        transfers.append({"from": source, "to": target, "amountCents": rng.randrange(1, 501)})
    balances = {row["id"]: row["openingCents"] for row in accounts}
    for row in transfers:
        balances[row["from"]] -= row["amountCents"]
        balances[row["to"]] += row["amountCents"]
    result = {"balances": [{"id": key, "balanceCents": balances[key]} for key in ids]}
    audit = {"transferCount": len(transfers), "totalTransferredCents": sum(row["amountCents"] for row in transfers),
             "netChangeCents": 0}
    instruction = (
        "Reconcile accounts.json and transfers.json. Apply every transfer once: subtract amountCents from its from "
        "account and add it to its to account. Write balances.json as an object with only balances, an array sorted "
        "by id, each row containing only id and integer balanceCents. Write audit.json with only integer "
        "transferCount, totalTransferredCents (sum of all transferred amounts), and netChangeCents (sum of final "
        "balances minus sum of opening balances). Preserve both input files. Inspect and read the actual files; "
        "then write both outputs and finish. A statement that the task is done is not an output file."
    )
    return instruction, (("accounts.json", _canonical(accounts)), ("transfers.json", _canonical(transfers))), (), (
        ("balances.json", _canonical(result)), ("audit.json", _canonical(audit)))


def _csv_repair(seed):
    rng = random.Random(seed)
    ids = ["item-" + letter for letter in ("a", "b", "c")]
    prices = {key: rng.randrange(11, 901) for key in ids}
    orders = []
    for index in range(5):
        orders.append(["order-" + str(index), ids[index % 3], str(rng.randrange(1, 6)), "active"])
    # Later rows replace earlier rows for that order, including cancellation.
    orders.extend([["order-1", "item-b", str(rng.randrange(6, 10)), "active"],
                   ["order-2", "item-c", "0", "cancelled"]])
    current = {row[0]: row for row in orders}
    active = [row for row in current.values() if row[3] == "active"]
    quantities = {key: sum(int(row[2]) for row in active if row[1] == key) for key in ids}
    totals = _csv_bytes(("product_id", "quantity", "total_cents"),
                        ((key, quantities[key], quantities[key] * prices[key]) for key in ids))
    summary = {"activeOrders": len(active), "units": sum(quantities.values()),
               "revenueCents": sum(quantities[key] * prices[key] for key in ids),
               "discardedRows": len(orders) - len(active)}
    instruction = (
        "Repair the stale summary.json using catalog.csv and orders.csv. The last row for an order_id replaces "
        "all earlier rows for that order, even when its status is cancelled. Retain only active orders after "
        "this replacement. Write totals.csv with the exact header product_id,quantity,total_cents and one row "
        "for every catalog product sorted by product_id, including zero quantities. quantity is the sum of active "
        "units and total_cents is quantity times unit_cents. Replace summary.json with an object containing only "
        "integer activeOrders, units, revenueCents, discardedRows. discardedRows is original order-row count minus "
        "activeOrders. Preserve both CSV input files. Inspect/read the actual files, write both outputs, then finish."
    )
    return instruction, (
        ("catalog.csv", _csv_bytes(("product_id", "unit_cents"), prices.items())),
        ("orders.csv", _csv_bytes(("order_id", "product_id", "quantity", "status"), orders))), (
        ("summary.json", _canonical(dict.fromkeys(summary, -1))),), (
        ("totals.csv", totals), ("summary.json", _canonical(summary)))


def _markdown_brief(seed):
    rng = random.Random(seed)
    batch = f"BATCH-{rng.randrange(10**10):010d}"
    done, next_item, blocked = (f"{name}-{rng.randrange(10**8):08d}" for name in ("review", "send", "access"))
    internal = f"INTERNAL-{rng.randrange(10**10):010d}"
    status = f"DONE: {done}\nNEXT: {next_item}\nBLOCKER: {blocked}\nINTERNAL: {internal}\n"
    instruction = ("Read batch.txt and status.txt. Write handover.md with # Handover, the exact batch ID, then "
        "## Done, ## Next, and ## Blockers in that order. Under each heading include the exact matching "
        "status item once. Omit the INTERNAL item. Preserve the input files. Write the real handover.md, then finish.")
    headings = ("\n## Done\n", "\n## Next\n", "\n## Blockers\n")
    checks = [{"op": "contains-input", "source": "batch.txt"},
        {"op": "ordered", "texts": ["# Handover\n", batch, headings[0], done, headings[1], next_item, headings[2], blocked]},
        {"op": "not-contains", "text": internal},
        *({"op": "occurrences", "text": item, "min": 1, "max": 1} for item in (*headings, done, next_item, blocked))]
    return instruction, (("batch.txt", (batch + "\n").encode("ascii")), ("status.txt", status.encode("ascii"))), (), (
        ("handover.md", _canonical({"checks": checks})),)


@dataclass(frozen=True, repr=False)
class PracticeTaskContract:
    family: str
    seed: int
    max_turns: int
    instruction: str
    _inputs: tuple
    _initial_outputs: tuple
    _expected: tuple
    _owner_case: bytes | None = None
    _comparisons: tuple = ()
    chunked_outputs: tuple = ()
    absent_outputs: tuple = ()
    copy_outputs: tuple = ()
    answer_required: bool = False

    @property
    def input_files(self):
        return tuple(name for name, _ in self._inputs)

    @property
    def output_files(self):
        return tuple(name for name, _ in self._expected)

    @property
    def result_files(self):
        return self.output_files + self.absent_outputs

    @property
    def workspace_files(self):
        return self.input_files + self.result_files

    @property
    def readable_files(self):
        return tuple(name for name in self.workspace_files if not self.answer_required or name != _ANSWER_RECORD)

    @property
    def fixture_sha256(self):
        return _sha(_canonical([[name, _sha(raw)] for name, raw in self._inputs + self._initial_outputs]))

    @property
    def verifier_sha256(self):
        return _sha(_canonical({"version": TASK_VERSION, "family": self.family,
            "expected": [[name, _sha(raw)] for name, raw in self._expected],
            **({"copyOutputs": dict(self.copy_outputs)} if self.copy_outputs else {}),
            **({"absentOutputs": list(self.absent_outputs)} if self.absent_outputs else {}),
            **({"outputComparisons": dict(self._comparisons)} if self._comparisons else {})}))

    def _manifest(self):
        return {"format": _FORMAT, "version": TASK_VERSION, "family": self.family, "seed": self.seed,
                "maxTurns": self.max_turns, "instruction": self.instruction,
                "inputFiles": list(self.input_files), "outputFiles": list(self.output_files),
                **({"absentOutputs": list(self.absent_outputs)} if self.absent_outputs else {}),
                "fixtureSha256": self.fixture_sha256, "verifierSha256": self.verifier_sha256,
                **({} if self._owner_case is None else {"ownerCase": _json(self._owner_case)})}

    @property
    def digest(self):
        return _sha(_canonical(self._manifest()))

    def manifest(self):
        return {**self._manifest(), "contractSha256": self.digest}

    def public(self):
        value = self.manifest()
        # The seed and expected content are not part of the actor interface.
        del value["seed"]
        if value.pop("ownerCase", None) is not None:
            # Do not even expose an enumerable commitment to an owner's
            # potentially short answers through the model's inspect route.
            for key in ("fixtureSha256", "verifierSha256", "contractSha256"):
                del value[key]
        if self.copy_outputs:
            value["copyOutputs"] = dict(self.copy_outputs)
        if self.chunked_outputs:
            value["chunkedOutputs"] = list(self.chunked_outputs)
        if self.answer_required:
            value["outputFiles"].remove(_ANSWER_RECORD)
            value["answerRequired"] = True
        return value


def owner_practice_hidden_rules(contract):
    """Private policy documents are exact-hash sources, not learning text."""
    modes = dict(contract._comparisons)
    return (raw for name, raw in contract._expected if modes.get(name) in _RULE_COMPARISONS)


def owner_practice_source_bytes(contract, *, include_hidden_rules=True):
    """Yield fixture bytes and data required by the verifier."""
    if type(contract) is not PracticeTaskContract or contract._owner_case is None:
        raise ValueError("Expected an actual private owner practice contract")
    yield contract.instruction.encode("utf-8")
    inputs, modes = dict(contract._inputs), dict(contract._comparisons)
    for name, raw in contract._inputs + contract._initial_outputs:
        yield from _file_source_bytes(name, raw, modes.get(name))

    for name, raw in contract._expected:
        mode = modes.get(name)
        if include_hidden_rules or mode not in _RULE_COMPARISONS:
            yield raw
        if mode == "text-checks":
            for op, args in _text_check_spec(raw, inputs):
                if op in ("contains", "ordered"):
                    yield from (literal.encode("utf-8") for literal in args)
                elif op == "occurrences" and args[1] > 0:
                    yield args[0].encode("utf-8")
        elif mode in ("json-checks", "jsonl-checks"):
            for op, _path, args in _owner_output_value(mode, raw, inputs):
                if op == "equals":
                    # Input references resolve to required values too.
                    yield from _required_value_bytes(args[0])
        else:
            yield from _structured_source_bytes(name, raw, mode)


def create_practice_contract(seed, family="json-ledger", max_turns=24):
    if type(seed) is not int or not 0 <= seed <= (1 << 53) - 1:
        raise ValueError("Practice seed must be an exact nonnegative integer")
    if family not in PRACTICE_FAMILIES:
        raise ValueError("Unknown independently verifiable practice family")
    if type(max_turns) is not int or not 1 <= max_turns <= (1 << 53) - 1:
        raise ValueError("Practice task turn budget must be a positive exact integer")
    generator = {"json-ledger": _json_ledger, "csv-repair": _csv_repair, "markdown-brief": _markdown_brief}[family]
    instruction, inputs, initial, expected = generator(seed)
    comparisons = (("handover.md", "text-checks"),) if family == "markdown-brief" else ()
    return PracticeTaskContract(family, seed, max_turns, instruction, inputs, initial, expected, _comparisons=comparisons)


def create_owner_practice_contract(seed, family, case, max_turns=24):
    if (type(seed) is not int or not 0 <= seed < 1 << 52 or type(family) is not str
            or not _OWNER_FAMILY.fullmatch(family) or type(max_turns) is not int or max_turns != 24):
        raise ValueError("Owner practice contract has an invalid identity or turn budget")
    if (type(case) is not dict or not {"instruction", "inputs"} <= set(case)
            or not {"expectedOutputs", "expectedAnswer"} & set(case)
            or set(case) - {"instruction", "inputs", "initialOutputs", "expectedOutputs", "outputComparisons",
                            "chunkedOutputs", "absentOutputs", "copyOutputs", "expectedAnswer", "answerComparison"}):
        raise ValueError("Owner practice cases need an instruction and private output or answer checks")
    answer_required = "expectedAnswer" in case
    answer_mode = case.get("answerComparison", "bytes")
    if (("answerComparison" in case and not answer_required) or type(answer_mode) is not str
            or answer_mode not in _OWNER_COMPARISONS and answer_mode != "bytes"):
        raise ValueError("Owner practice answer comparison needs a declared answer and a known mode")

    chunked = case.get("chunkedOutputs", [])
    if (type(chunked) is not list or len(chunked) > 12 or any(type(name) is not str for name in chunked)
            or len(set(chunked)) != len(chunked)):
        raise ValueError("Owner practice chunked outputs must be distinct declared outputs")
    absent = case.get("absentOutputs", [])
    if (type(absent) is not list or len(absent) > 12 or any(not _private_workspace_path(name) for name in absent)
            or len(set(absent)) != len(absent)):
        raise ValueError("Owner practice absent outputs must be distinct private workspace filenames")
    copies = case.get("copyOutputs", {})
    if (type(copies) is not dict or len(copies) > 12
            or any(not _private_workspace_path(name) or not _private_workspace_path(source) for name, source in copies.items())):
        raise ValueError("Owner practice copies need exact private input/output paths")

    def text(value, maximum):
        if type(value) is not str or "\0" in value:
            raise ValueError("Owner practice case content must be plain UTF-8 text")
        raw = value.encode("utf-8")
        if len(raw) > maximum:
            raise ValueError("Owner practice case exceeds the admitted file/argument budget")
        return raw

    def files(key, maximum, required=False):
        value = case.get(key, {})
        if (type(value) is not dict or len(value) > 12 or required and not value
                or any(not _private_workspace_path(name) for name in value)):
            raise ValueError("Owner practice paths must be bounded private workspace filenames")
        return tuple((name, text(value[name], _CHUNKED_OUTPUT_BYTES if key == "expectedOutputs" and
                                 (name in chunked or comparisons.get(name) in _RULE_COMPARISONS)
                                 else maximum)) for name in sorted(value))

    text(case["instruction"], 2048)
    if not case["instruction"].strip():
        raise ValueError("Owner practice requires the complete public task instruction")
    comparisons = case.get("outputComparisons", {})
    if (type(comparisons) is not dict
            or any(type(mode) is not str or mode not in _OWNER_COMPARISONS for mode in comparisons.values())):
        raise ValueError("Owner practice output comparisons must specify known modes for declared outputs")
    inputs, initial, expected = files("inputs", 2048), files("initialOutputs", 512), files(
        "expectedOutputs", 384, not absent and not copies and not answer_required)
    if answer_required:
        if (_ANSWER_RECORD in {name for name, _ in inputs + initial + expected}
                or _ANSWER_RECORD in absent or _ANSWER_RECORD in copies
                or _ANSWER_RECORD in chunked or _ANSWER_RECORD in comparisons):
            raise ValueError("The verified answer record is reserved and cannot be a practice file")
        answer = text(case["expectedAnswer"], _CHUNKED_OUTPUT_BYTES if answer_mode in _RULE_COMPARISONS else 384)
        if answer_mode not in _RULE_COMPARISONS and not _submitted_answer_fits(case["expectedAnswer"]):
            raise ValueError("Owner practice answer exceeds the native action budget")
        expected += ((_ANSWER_RECORD, answer),)
        if answer_mode != "bytes":
            comparisons = {**comparisons, _ANSWER_RECORD: answer_mode}
    sources = {**dict(inputs), **{name: raw for name, raw in initial if name in absent}}
    if (set(copies) & (set(dict(expected)) | set(chunked) | set(comparisons))
            or any(source not in sources for source in copies.values())):
        raise ValueError("Practice copies require exact declared input or obsolete files and distinct copy-only outputs")
    expected = tuple(sorted((*expected, *((name, sources[source]) for name, source in copies.items()))))
    if set(chunked) - set(dict(expected)):
        raise ValueError("Owner practice chunked outputs must be distinct declared outputs")
    if set(comparisons) - set(dict(expected)):
        raise ValueError("Owner practice output comparisons must specify known modes for declared outputs")
    expected_names, initial_names, absent_names = set(dict(expected)), set(dict(initial)), set(absent)
    outputs = expected_names | absent_names
    if (set(dict(inputs)) & outputs or initial_names - outputs or absent_names - initial_names
            or expected_names & absent_names or len(outputs) > 12):
        raise ValueError("Owner practice outputs cannot replace inputs or create undeclared files")
    input_values = dict(inputs)
    for name, raw in expected:
        try:
            _owner_output_value(comparisons.get(name, "bytes"), raw, input_values)
        except _OWNER_PARSE_ERRORS as error:
            raise ValueError("Owner practice expected output is invalid for its selected comparison") from error
    initial_by_name = dict(initial)
    if not absent and all(_owner_output_matches(comparisons.get(name, "bytes"), initial_by_name.get(name), raw, input_values) for name, raw in expected):
        raise ValueError("Owner practice requires actual work; initial outputs already pass")
    # Reject cases the existing write route could not possibly generate.
    for name, raw in expected:
        if (answer_required and name == _ANSWER_RECORD or name in chunked or name in copies
                or comparisons.get(name) in _RULE_COMPARISONS):
            continue  # The hidden declaration is not an actor-written output.
        if len(json.dumps({"path": name, "content": raw.decode("utf-8")}, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")) > _OUTPUT_ARGUMENT_BYTES:
            raise ValueError("Owner practice expected output exceeds the native action budget")
    return PracticeTaskContract(family, seed, max_turns, case["instruction"], inputs, initial, expected,
                                _canonical(case), tuple(sorted(comparisons.items())), tuple(sorted(chunked)), tuple(sorted(absent)),
                                tuple(sorted(copies.items())), answer_required)


def practice_contract_for_task(row):
    if type(row) is not dict or set(row) not in ({"family", "seed", "contractSha256"}, {"family", "seed", "contractSha256", "ownerCase"}):
        raise ValueError("Practice task omitted its exact frozen declaration")
    contract = (create_owner_practice_contract(row["seed"], row["family"], row["ownerCase"])
                if "ownerCase" in row else create_practice_contract(row["seed"], row["family"]))
    if row["contractSha256"] != contract.digest:
        raise ValueError("Practice task implementation or fixture changed")
    return contract


def restore_practice_contract(manifest):
    if type(manifest) is not dict:
        raise ValueError("Practice contract manifest must be an object")
    contract = (create_owner_practice_contract(manifest.get("seed"), manifest.get("family"), manifest["ownerCase"], manifest.get("maxTurns"))
                if "ownerCase" in manifest else create_practice_contract(manifest.get("seed"), manifest.get("family"), manifest.get("maxTurns")))
    if manifest != contract.manifest():
        raise ValueError("Practice contract differs from its fixed versioned generator/verifier")
    return contract


def practice_routes(contract):
    _require_contract(contract)
    def route(action, properties):
        return {"toolId": "practice.workspace", "action": action, "inputSchema": {
            "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}
    routes = (route("inspect", {}), route("list", {}), route("plan", {"content": {"type": "string"}}))
    if contract.readable_files:
        routes += (route("read", {"path": {"type": "string", "enum": list(contract.readable_files)}}),)
    writable = [name for name in contract.output_files
                if name not in dict(contract.copy_outputs) and name in contract.readable_files]
    if writable:
        routes += (route("write", {"path": {"type": "string", "enum": writable}, "content": {"type": "string"}}),)
    if contract.copy_outputs:
        routes += (route("copy", {"path": {"type": "string", "enum": [path for path, _ in contract.copy_outputs]},
            "source": {"type": "string", "enum": sorted({source for _, source in contract.copy_outputs})}}),)
    if contract.chunked_outputs:
        routes += (route("append", {"path": {"type": "string", "enum": list(contract.chunked_outputs)},
                                   "content": {"type": "string"}}),)
    if contract.absent_outputs:
        routes += (route("remove", {"path": {"type": "string", "enum": list(contract.absent_outputs)}}),)
    if contract.answer_required:
        routes += (route("submit", {"content": {"type": "string"}}),)
    return routes


def _practice_action_kind(contract, action):
    kind = action.get("action")
    if (type(kind) is str and kind in _ACTION_KEYS and set(action) == _ACTION_KEYS[kind]
            and all(type(value) is str for value in action.values())
            and (kind != "append" or contract.chunked_outputs) and (kind != "remove" or contract.absent_outputs)
            and (kind != "copy" or contract.copy_outputs) and (kind != "submit" or contract.answer_required)):
        return kind
    return None


def _copy_observation(contract, action, raw):
    path, source = action["path"], action["source"]
    if dict(contract.copy_outputs).get(path) != source:
        return {"ok": False, "error": "path-not-allowed"}
    if raw is None:
        return {"ok": False, "error": "file-not-found", "path": source}
    if raw != dict(contract._expected)[path]:
        raise ValueError("Practice copy source differs from its exact declared fixture")
    return {"ok": True, "path": path, "source": source, "bytes": len(raw), "sha256": _sha(raw)}


def _submitted_answer_fits(text):
    return ("\0" not in text and len(json.dumps({"content": text}, ensure_ascii=False,
        separators=(",", ":")).encode("utf-8")) <= _OUTPUT_ARGUMENT_BYTES)


def _practice_output_update(contract, action, before=b""):
    kind, text = action["action"], action["content"]
    name = _ANSWER_RECORD if kind == "submit" else action["path"]
    destinations = contract.chunked_outputs if kind == "append" else contract.output_files
    if (name not in destinations or name in dict(contract.copy_outputs) or not _private_workspace_path(name)
            or (not contract.answer_required if kind == "submit" else name not in contract.readable_files)):
        return {"ok": False, "error": "path-not-allowed"}, None
    try:
        raw = text.encode("utf-8")
        if kind == "submit":
            if not _submitted_answer_fits(text):
                return {"ok": False, "error": "output-budget"}, None
            return {"ok": True, "submitted": True, "bytes": len(raw), "sha256": _sha(raw)}, raw
    except UnicodeError:
        return {"ok": False, "error": "invalid-utf8"}, None
    if name in contract.chunked_outputs:
        arguments = json.dumps({"path": name, "content": text}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(arguments) > _OUTPUT_ARGUMENT_BYTES or len(before) + len(raw) > _CHUNKED_OUTPUT_BYTES:
            return {"ok": False, "error": "output-budget"}, None
    result = before + raw
    return {"ok": True, "path": name, "bytes": len(result), "sha256": _sha(result)}, result


def _require_contract(contract):
    if type(contract) is not PracticeTaskContract:
        raise ValueError("Practice requires a generated host-owned contract")
    expected = (create_owner_practice_contract(contract.seed, contract.family, _json(contract._owner_case), contract.max_turns)
                if contract._owner_case is not None else create_practice_contract(contract.seed, contract.family, contract.max_turns))
    if contract != expected:
        raise ValueError("Practice contract or hidden verifier was modified")


def _signature(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


@contextmanager
def _read_owned_bytes(path, policy, *, maximum_bytes=None, directory_fd=None):
    path = Path(path)
    def current():
        return path.lstat() if directory_fd is None else os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    before = current()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or path.is_symlink() or _windows_reparse(before):
        raise ValueError("Practice file is not an owned single-link regular file")
    if maximum_bytes is not None and before.st_size > maximum_bytes:
        raise ValueError("Practice task pack exceeds its maximum admitted size")
    with policy.reserve_ram(_BLOCK + before.st_size * 20, "Practice exact file read and decode"):
        fd = os.open(path if directory_fd is None else path.name,
                     os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=directory_fd)
        with os.fdopen(fd, "rb") as handle:
            if _signature(before) != _signature(os.fstat(handle.fileno())):
                raise ValueError("Practice file changed while opening")
            raw = handle.read(before.st_size + 1)
            if len(raw) != before.st_size or _signature(before) != _signature(os.fstat(handle.fileno())):
                raise ValueError("Practice file changed during read")
            if _signature(before) != _signature(current()):
                raise ValueError("Practice file path changed during read")
            yield raw


def _workspace_inventory(workspace, allowed):
    """Enumerate only declared directories; an empty declared directory is optional after transfer."""
    files, identities = set(), {}
    permitted_folders = _workspace_folders(allowed)
    pending = [""]
    while pending:
        folder = pending.pop()
        path = workspace / folder
        identities[path] = _regular_directory(path)
        for child in path.iterdir():
            name = folder + "/" + child.name if folder else child.name
            if name in permitted_folders:
                pending.append(name)
            elif name in allowed:
                files.add(name)
            else:
                raise ValueError("Practice workspace contains undeclared files or folders")
        if _regular_directory(path) != identities[path]:
            raise ValueError("Practice workspace directory changed during inventory")
    return files, identities


def _verifier_checks(contract, output_bytes, *, recorded_removals=None):
    """Fixed semantic checks, shared by live and independent saved verification."""
    if contract._owner_case is not None or contract._comparisons:
        comparisons = dict(contract._comparisons)
        inputs = dict(contract._inputs)
        checks = {("verified-answer" if contract.answer_required and name == _ANSWER_RECORD else
                    f"{comparisons[name]}-output:{name}" if name in comparisons else f"exact-output:{name}"):
                _owner_output_matches(comparisons.get(name, "bytes"), output_bytes.get(name), raw, inputs)
                for name, raw in contract._expected}
        checks.update({f"absent-output:{name}": output_bytes.get(name) is None and
            (recorded_removals is None or name in recorded_removals) for name in contract.absent_outputs})
        return checks
    values, expected = {}, dict(contract._expected)
    for name in contract.output_files:
        raw = output_bytes.get(name)
        try:
            values[name] = None if raw is None else (_csv_rows(raw, ("product_id", "quantity", "total_cents"))
                                                     if name.endswith(".csv") else _json(raw))
        except (UnicodeError, ValueError, csv.Error):
            values[name] = None
    if contract.family == "json-ledger":
        balances, audit = values["balances.json"], values["audit.json"]
        wanted_balances, wanted_audit = _json(expected["balances.json"]), _json(expected["audit.json"])
        rows = balances.get("balances") if type(balances) is dict else None
        schema = (type(balances) is dict and set(balances) == {"balances"} and type(rows) is list
                  and all(type(row) is dict and set(row) == {"id", "balanceCents"}
                          and type(row["id"]) is str and _integer(row["balanceCents"]) for row in rows))
        audit_schema = type(audit) is dict and set(audit) == set(wanted_audit) and all(_integer(x) for x in audit.values())
        return {"balances-schema": schema,
                "account-identities-and-order": bool(schema and [row["id"] for row in rows] == [row["id"] for row in wanted_balances["balances"]]),
                "all-account-balances": bool(schema and rows == wanted_balances["balances"]),
                "balance-conservation": bool(schema and sum(row["balanceCents"] for row in rows) == sum(row["balanceCents"] for row in wanted_balances["balances"])),
                "audit-schema": audit_schema,
                **{key: bool(audit_schema and audit[key] == value) for key, value in wanted_audit.items()}}
    totals, summary = values["totals.csv"], values["summary.json"]
    wanted_totals = _csv_rows(expected["totals.csv"], ("product_id", "quantity", "total_cents"))
    wanted_summary = _json(expected["summary.json"])
    csv_schema = type(totals) is list and all(re.fullmatch(r"0|[1-9][0-9]*", row[1])
                                            and re.fullmatch(r"0|[1-9][0-9]*", row[2]) for row in totals)
    summary_schema = type(summary) is dict and set(summary) == set(wanted_summary) and all(_integer(x) for x in summary.values())
    return {"totals-schema": bool(csv_schema),
            "product-identities-and-order": bool(csv_schema and [row[0] for row in totals] == [row[0] for row in wanted_totals]),
            "all-product-quantities-and-prices": bool(csv_schema and totals == wanted_totals),
            "summary-schema": summary_schema,
            **{key: bool(summary_schema and summary[key] == value) for key, value in wanted_summary.items()}}


def _terminal_observation(checks, reason):
    return {"ok": True, "terminal": True, "terminalReason": reason,
            "strictSuccess": reason == "actor-finish" and all(checks.values()),
            "passedChecks": sum(checks.values()), "totalChecks": len(checks), "checks": checks}


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Autonomous practice was cancelled; no task success was issued")


def _action_extent(action):
    """Admit even rejected model JSON before serializing/retaining it."""
    extent, stack, containers = 0, [action], set()
    while stack:
        value = stack.pop()
        if type(value) is str:
            extent += len(value) * 32 + 64
        elif value is None or type(value) in (int, bool):
            extent += 128 + (value.bit_length() if type(value) is int else 0)
        elif type(value) is float and math.isfinite(value):
            extent += 128
        elif type(value) in (dict, list):
            if id(value) in containers:
                raise ValueError("Practice sampled JSON contains aliased/cyclic containers")
            containers.add(id(value)); extent += len(value) * 128 + 128
            if type(value) is dict:
                if any(type(key) is not str for key in value):
                    raise ValueError("Practice JSON object keys must be strings")
                stack.extend(value.keys()); stack.extend(value.values())
            else:
                stack.extend(value)
        else:
            raise ValueError("Practice requires exact finite sampled JSON, not host objects")
    return _BLOCK + extent


class PracticeVerification:
    __slots__ = ("_payload", "_attempt", "__weakref__")

    def __init__(self, token=None, *, payload=None, attempt=None):
        if token is not _ISSUER:
            raise TypeError("Only the actual fixed task verifier can issue this outcome")
        self._payload, self._attempt = payload, attempt
        _ISSUED[self] = (_sha(payload), attempt)

    def evidence(self):
        return require_verification(self)


VerifiedPracticeOutcome = PracticeVerification


def require_verification(value):
    if type(value) is not PracticeVerification:
        raise ValueError("Whole-task learning requires an issued independent verification")
    entry = _ISSUED.get(value)
    if entry is None or entry != (_sha(value._payload), value._attempt):
        raise ValueError("Practice verification issuer or payload was changed")
    if value._payload != value._attempt._outcome_bytes:
        raise ValueError("Practice verification differs from its actual issued terminal outcome")
    value._attempt._validate_final_files()
    return _json(value._payload)


class PracticeAttempt:
    """One fresh file task; all paths/actions are an allowlisted data capability.

    ``decision_validator`` is a trusted host callback validating opaque sampled
    native decisions. It returns exactly policySha256 and decisionSha256. Actor
    JSON never supplies this callback, policy identity, verifier, or receipt.
    Unbound use is for task component checks; native learners must reject it.
    """
    def __init__(self, directory, contract, resource_policy, cancelled=None, *,
                 policy_identity=None, decision_validator=None, source_guard=None):
        if type(self) is not PracticeAttempt:
            raise ValueError("Practice cannot replace the host-owned verifier through a subclass")
        _require_contract(contract)
        if not callable(getattr(resource_policy, "reserve_ram", None)) or not callable(getattr(resource_policy, "reserve_spill", None)):
            raise ValueError("Practice requires the actual selected RCC policy")
        if (policy_identity is None) != (decision_validator is None):
            raise ValueError("Practice policy identity and live decision validator must be supplied together")
        if policy_identity is not None and (type(policy_identity) is not str or not _HEX.fullmatch(policy_identity)
                                            or not callable(decision_validator)):
            raise ValueError("Practice policy identity/validator is invalid")
        if source_guard is not None and not callable(source_guard):
            raise ValueError("Practice source guard must be host-owned")
        self.contract, self.policy, self.cancelled = contract, resource_policy, cancelled
        self.policy_identity, self._decision_validator = policy_identity, decision_validator
        self._source_guard = source_guard
        self.attempt_id = uuid.uuid4().hex
        self._closed, self._terminal, self._verification = False, False, None
        self._owned = ExitStack()
        self._steps, self._decisions, self._event_hashes = [], [], []
        self._recorded_removals, self._removable_leases = set(), {}
        self._trajectory_sha = _sha(b"omni-practice-trajectory-v1")
        self._final_hashes, self._outcome_bytes = None, None
        directory = Path(directory).absolute()
        # Resolve the selected parent once, then create this exact new child.
        # Never adopt an old, symlinked, or user-owned attempt directory.
        parent = directory.parent.resolve(strict=True)
        if directory.name in {"", ".", ".."}:
            raise ValueError("Practice requires a fresh named attempt directory")
        self.directory = parent / directory.name
        self.workspace = self.directory / "workspace"
        self._root_fd = self._workspace_fd = self._events_fd = None
        self._workspace_dirs = {}
        _check(cancelled)
        contract_bytes = sum(len(raw) for _, raw in contract._inputs + contract._initial_outputs + contract._expected)
        self._owned.enter_context(self.policy.reserve_ram(_BLOCK + contract_bytes * 16, "Practice contract and independent oracle"))
        try:
            if contract._owner_case is not None:
                # The practice runner checks hidden rules by whole-document
                # hash. Only their positive requirements can teach here.
                self._guard_sources(owner_practice_source_bytes(contract, include_hidden_rules=False))
            else:
                self._guard_sources(raw for _, raw in contract._inputs + contract._initial_outputs + contract._expected)
            self.directory.mkdir(mode=0o700)
            self.workspace.mkdir(mode=0o700)
            (self.directory / "events").mkdir(mode=0o700)
            self._root_fd = self._open_directory(self.directory)
            self._workspace_fd = self._open_directory(self.workspace)
            self._events_fd = self._open_directory(self.directory / "events")
            self._root_identity = self.directory.stat().st_dev, self.directory.stat().st_ino
            self._workspace_identity = self.workspace.stat().st_dev, self.workspace.stat().st_ino
            self._events_identity = (self.directory / "events").stat().st_dev, (self.directory / "events").stat().st_ino
            folders = sorted(_workspace_folders(contract.workspace_files))
            if folders:
                self._owned.enter_context(self.policy.reserve_spill(4096 * len(folders), "Practice private folder metadata"))
            for folder in folders:
                path = self.workspace / folder
                parent = folder.rpartition("/")[0]
                parent_fd = self._workspace_fd if not parent else self._workspace_dirs[parent][1]
                os.mkdir(path if parent_fd is None else path.name, mode=0o700, dir_fd=parent_fd)
                fd = self._open_directory(path, parent_fd=parent_fd)
                if fd is not None:
                    self._owned.callback(os.close, fd)
                identity = _regular_directory(path)
                if fd is not None and (os.fstat(fd).st_dev, os.fstat(fd).st_ino) != identity:
                    raise ValueError("Practice private folder changed during creation")
                self._workspace_dirs[folder] = (path, fd, identity)
            self._write_bytes(self.directory / "contract.json", self._root_fd, "contract.json", _canonical(contract.manifest()), replace=False)
            for name, raw in contract._inputs + contract._initial_outputs:
                path, fd = self._workspace_slot(name)
                lease = self._write_bytes(path, fd, path.name, raw, replace=False)
                if name in contract.absent_outputs:
                    self._removable_leases[name] = lease
        except BaseException:
            self.close()
            raise

    def _guard_sources(self, raw_values):
        if self._source_guard is not None:
            self._source_guard(raw_values)

    def _guard_file(self, name, raw, *, include_raw=True):
        self._guard_sources(_file_source_bytes(name, raw, dict(self.contract._comparisons).get(name), include_raw=include_raw))

    @staticmethod
    def _action_source_bytes(action):
        pending = [action]
        while pending:
            value = pending.pop()
            if type(value) is str:
                yield value.encode("utf-8")
            elif type(value) is dict:
                pending.extend(value.keys())
                pending.extend(value.values())
            elif type(value) is list:
                pending.extend(value)

    @staticmethod
    def _open_directory(path, *, parent_fd=None):
        path = Path(path)
        identity = _regular_directory(path)
        if os.name == "nt":
            return None  # Python does not expose directory-relative POSIX IO here.
        fd = os.open(path if parent_fd is None else path.name,
                     os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0), dir_fd=parent_fd)
        if identity != (os.fstat(fd).st_dev, os.fstat(fd).st_ino):
            os.close(fd)
            raise ValueError("Practice directory changed during open")
        return fd

    def _live(self):
        if self._closed:
            raise ValueError("Practice attempt is closed")
        _check(self.cancelled)
        for path, identity in ((self.directory, self._root_identity), (self.workspace, self._workspace_identity),
                               (self.directory / "events", self._events_identity)):
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or path.is_symlink() or (info.st_dev, info.st_ino) != identity:
                raise ValueError("Practice directory identity changed")
        self._require_workspace_folders()

    def _require_workspace_folders(self):
        for path, _fd, identity in self._workspace_dirs.values():
            if _regular_directory(path) != identity:
                raise ValueError("Practice workspace folder identity changed")

    def _workspace_slot(self, name):
        parent = name.rpartition("/")[0]
        fd = self._workspace_fd if not parent else self._workspace_dirs[parent][1]
        return self.workspace / name, None if self._closed else fd

    @contextmanager
    def _read_workspace_bytes(self, name, *, maximum_bytes=None):
        self._require_workspace_folders()
        path, fd = self._workspace_slot(name)
        with _read_owned_bytes(path, self.policy, maximum_bytes=maximum_bytes, directory_fd=fd) as raw:
            self._require_workspace_folders()
            yield raw

    @contextmanager
    def _read_bytes(self, path):
        with _read_owned_bytes(path, self.policy) as raw:
            yield raw

    def _write_bytes(self, path, directory_fd, name, raw, *, replace):
        _check(self.cancelled)
        lease = self.policy.reserve_spill(max(4096, ((len(raw) + 4095) // 4096) * 4096), "Practice owned exact file write")
        lease.bind_path(path)  # A lost commit ACK must still account for published bytes.
        temporary = ".write-" + uuid.uuid4().hex
        published = False
        try:
            def info_at():
                return os.stat(name, dir_fd=directory_fd, follow_symlinks=False) if directory_fd is not None else path.lstat()
            if replace:
                try:
                    info = info_at()
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or _windows_reparse(info):
                        raise ValueError("Practice refuses to replace an unowned/symbolic file")
                except FileNotFoundError:
                    pass
            else:
                try:
                    info_at()
                except FileNotFoundError:
                    pass
                else:
                    raise ValueError("Practice refuses to overwrite prior evidence")
            fd = os.open(temporary if directory_fd is not None else str(path.parent / temporary),
                         os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                         0o600, dir_fd=directory_fd)
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            _check(self.cancelled)
            if directory_fd is None:
                os.replace(path.parent / temporary, path)
            else:
                os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
            published = True
            if directory_fd is not None:
                os.fsync(directory_fd)
            lease.commit(path=path)
        finally:
            if not published:
                try:
                    os.unlink(temporary if directory_fd is not None else str(path.parent / temporary), dir_fd=directory_fd)
                except FileNotFoundError:
                    pass
            lease.release()
        return lease

    @property
    def turn_count(self):
        return len(self._steps)

    def _remove_output(self, name):
        if name not in self.contract.absent_outputs:
            return {"ok": False, "error": "path-not-allowed"}
        self._live()
        path, directory_fd = self._workspace_slot(name)
        def info_at():
            return os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False) if directory_fd is not None else path.lstat()
        try:
            before = info_at()
        except FileNotFoundError:
            return {"ok": False, "error": "file-not-found", "path": name}
        if name not in self._removable_leases:
            raise ValueError("Practice obsolete fixture was replaced after its recorded removal")
        with self._read_workspace_bytes(name) as raw:
            if raw != dict(self.contract._initial_outputs)[name]:
                raise ValueError("Practice will remove only its exact obsolete fixture")
        self._live()
        if _signature(info_at()) != _signature(before):
            raise ValueError("Practice obsolete fixture changed before removal")
        os.unlink(path.name if directory_fd is not None else path, dir_fd=directory_fd)
        if directory_fd is not None:
            os.fsync(directory_fd)
        self._removable_leases.pop(name).release()
        return {"ok": True, "path": name, "removed": True}

    def _validate_workspace(self):
        allowed = set(self.contract.workspace_files)
        self._require_workspace_folders()
        observed, _ = _workspace_inventory(self.workspace, allowed)
        hashes = {}
        for name in sorted(observed):
            with self._read_workspace_bytes(name) as raw:
                hashes[name] = _sha(raw)
        for name, raw in self.contract._inputs:
            if hashes.get(name) != _sha(raw):
                raise ValueError("Practice immutable input fixture changed")
        return hashes

    def execute(self, action, *, decision=None):
        self._live()
        if self._terminal:
            raise ValueError("Practice task already reached its terminal boundary")
        if self.turn_count >= self.contract.max_turns:
            raise ValueError("Practice task reached its declared turn budget; finish_for_budget is required")
        if type(action) is not dict:
            raise ValueError("Practice sampled action must have a host-issued JSON object envelope")
        estimate = _action_extent(action)
        with self.policy.reserve_ram(estimate, "Practice complete sampled action"):
            # Fence raw strings even in rejected actions: their envelope
            # would otherwise enter the durable attempt and replay journal.
            self._guard_sources(self._action_source_bytes(action))
            action_type = action.get("action")
            name = _ANSWER_RECORD if action_type == "submit" and self.contract.answer_required else action.get("path")
            content = action.get("content")
            if (self._source_guard is not None and (action_type in ("write", "append")
                    or action_type == "submit" and self.contract.answer_required)
                    and _private_workspace_path(name) and type(content) is str):
                # An otherwise invalid write is still retained as a
                # decision. Check its decoded data before recording it too.
                self._guard_file(name, content.encode("utf-8"), include_raw=False)
            raw_action = _canonical(action)
            action_sha = _sha(raw_action)
            decision_sha = None
            if self._decision_validator is not None:
                binding = self._decision_validator(decision, action)
                if (type(binding) is not dict or set(binding) != {"policySha256", "decisionSha256"}
                        or binding["policySha256"] != self.policy_identity
                        or type(binding["decisionSha256"]) is not str or not _HEX.fullmatch(binding["decisionSha256"])
                        or binding["decisionSha256"] in self._decisions):
                    raise ValueError("Practice action lacks its exact undispatched native policy decision")
                decision_sha = binding["decisionSha256"]
            elif decision is not None:
                raise ValueError("An unbound task cannot accept a native decision")
            observed = self._validate_workspace()
            kind = _practice_action_kind(self.contract, action)
            if kind is None:
                observation = {"ok": False, "error": "invalid-action"}
            elif kind == "inspect":
                observation = {"ok": True, "task": self.contract.public()}
            elif kind == "list":
                observation = {"ok": True, "files": sorted(name for name in observed if name in self.contract.readable_files)}
            elif kind == "plan":
                observation = {"ok": True, "plan": action["content"]}
            elif kind == "read":
                name = action["path"]
                if name not in self.contract.readable_files:
                    observation = {"ok": False, "error": "path-not-allowed"}
                else:
                    try:
                        with self._read_workspace_bytes(name) as raw:
                            self._guard_file(name, raw)
                            self._owned.enter_context(self.policy.reserve_ram(_BLOCK + len(raw) * 16,
                                "Practice returned observation custody"))
                            observation = {"ok": True, "path": name, "content": raw.decode("utf-8"), "sha256": _sha(raw)}
                    except FileNotFoundError:
                        observation = {"ok": False, "error": "file-not-found", "path": name}
            elif kind in ("write", "append", "submit"):
                name = _ANSWER_RECORD if kind == "submit" else action["path"]
                before = b""
                with ExitStack() as output:
                    if kind == "append" and name in self.contract.chunked_outputs:
                        output.enter_context(self.policy.reserve_ram(_BLOCK + _CHUNKED_OUTPUT_BYTES * 20,
                            "Practice assembled private output"))
                        try:
                            before = output.enter_context(self._read_workspace_bytes(name, maximum_bytes=_CHUNKED_OUTPUT_BYTES))
                        except FileNotFoundError:
                            pass
                    observation, raw = _practice_output_update(self.contract, action, before)
                    if raw is not None:
                        if kind == "append":
                            # Even individually allowed fragments can reconstruct a fenced source.
                            self._guard_file(name, raw)
                        path, fd = self._workspace_slot(name)
                        self._write_bytes(path, fd, path.name, raw, replace=True)
            elif kind == "copy":
                name, source = action["path"], action["source"]
                if dict(self.contract.copy_outputs).get(name) != source:
                    observation = _copy_observation(self.contract, action, None)
                else:
                    with ExitStack() as copy:
                        try:
                            raw = copy.enter_context(self._read_workspace_bytes(source, maximum_bytes=2048))
                        except FileNotFoundError:
                            observation = _copy_observation(self.contract, action, None)
                        else:
                            self._guard_file(source, raw)
                            self._guard_file(name, raw)
                            observation = _copy_observation(self.contract, action, raw)
                            path, fd = self._workspace_slot(name)
                            self._write_bytes(path, fd, path.name, raw, replace=True)
            elif kind == "remove":
                observation = self._remove_output(action["path"])
            else:
                checks = self._evaluate()
                observation = _terminal_observation(checks, "actor-finish")
            self._record_step(raw_action, action_sha, decision_sha, observation)
            if kind == "remove" and observation["ok"]:
                self._recorded_removals.add(action["path"])
            if observation.get("terminal"):
                self._publish_outcome(observation)
            return observation

    def _record_step(self, raw_action, action_sha, decision_sha, observation):
        self._live()
        raw_observation = _canonical(observation)
        record = _canonical({"action": _json(raw_action), "observation": observation,
            "policySha256": self.policy_identity, "decisionSha256": decision_sha,
            "sequence": self.turn_count + 1, "previousSha256": self._trajectory_sha})
        with self.policy.reserve_ram(_BLOCK + len(record) * 4, "Practice exact action/observation evidence"):
            name = "%08d.json" % (self.turn_count + 1)
            self._write_bytes(self.directory / "events" / name, self._events_fd, name, record, replace=False)
        metadata = {"actionSha256": action_sha, "observationSha256": _sha(raw_observation),
                    "decisionSha256": decision_sha, "eventSha256": _sha(record)}
        self._owned.enter_context(self.policy.reserve_ram(2048, "Practice ordered evidence identity"))
        self._steps.append(metadata)
        self._event_hashes.append((name, _sha(record)))
        self._trajectory_sha = _sha(_canonical([self._trajectory_sha, _sha(record)]))
        if decision_sha is not None:
            self._decisions.append(decision_sha)

    def _evaluate(self):
        self._live()
        self._validate_workspace()
        with ExitStack() as owned:
            values = {}
            for name in self.contract.result_files:
                try:
                    values[name] = owned.enter_context(self._read_workspace_bytes(name))
                except FileNotFoundError:
                    values[name] = None
            modes = dict(self.contract._comparisons)
            self._guard_sources(value for name, raw in values.items() if raw is not None
                                for value in _file_source_bytes(name, raw, modes.get(name)))
            return _verifier_checks(self.contract, values, recorded_removals=self._recorded_removals)

    def finish_for_budget(self):
        self._live()
        if self._terminal:
            raise ValueError("Practice task already reached its terminal boundary")
        if self.turn_count != self.contract.max_turns:
            raise ValueError("Only the declared exhausted task budget is a terminal failure")
        checks = self._evaluate()
        observation = _terminal_observation(checks, "task-turn-budget")
        self._publish_outcome(observation)
        return self.verification()

    def _publish_outcome(self, observation):
        self._live()
        _require_contract(self.contract)
        reason = observation.get("terminalReason")
        if reason not in {"actor-finish", "task-turn-budget"} or self.turn_count < 1:
            raise ValueError("Practice outcome has no actual terminal boundary")
        with self._read_bytes(self.directory / "events" / ("%08d.json" % self.turn_count)) as last:
            last_event = _json(last)
        if (reason == "actor-finish" and (last_event["action"] != {"action": "finish"} or last_event["observation"] != observation)
                or reason == "task-turn-budget" and (self.turn_count != self.contract.max_turns or last_event["observation"].get("terminal"))):
            raise ValueError("Practice outcome is not bound to its actual finish/exhaustion")
        if observation != _terminal_observation(PracticeAttempt._evaluate(self), reason):
            raise ValueError("Practice terminal outcome differs from independent file verification")
        hashes = self._validate_workspace()
        output_hashes = {name: hashes.get(name) for name in self.contract.result_files}
        payload = {"format": _OUTCOME, "version": 1, "attemptId": self.attempt_id, "family": self.contract.family,
                   "contractSha256": self.contract.digest, "fixtureSha256": self.contract.fixture_sha256,
                   "verifierSha256": self.contract.verifier_sha256, "trajectorySha256": self._trajectory_sha,
                   "outputSha256": _sha(_canonical(output_hashes)), "outputFiles": output_hashes,
                   "policyBound": self.policy_identity is not None, "policySha256": self.policy_identity,
                   "decisionSha256s": list(self._decisions), "steps": list(self._steps),
                   "turns": self.turn_count, "maxTurns": self.contract.max_turns,
                   "strictSuccess": observation["strictSuccess"], "terminalReason": observation["terminalReason"],
                   "passedChecks": observation["passedChecks"], "totalChecks": observation["totalChecks"],
                   "checks": observation["checks"]}
        raw = _canonical(payload)
        with self.policy.reserve_ram(_BLOCK + len(raw) * 8, "Practice terminal verification receipt"):
            self._write_bytes(self.directory / "outcome.json", self._root_fd, "outcome.json", raw, replace=False)
        self._final_hashes, self._outcome_bytes = hashes, raw
        self._terminal = True
        self._verification = PracticeVerification(_ISSUER, payload=raw, attempt=self)

    def _validate_final_files(self):
        if not self._terminal or self._outcome_bytes is None:
            raise ValueError("Practice attempt has no final independent verification")
        # This validation deliberately works after close; receipts outlive the
        # file-descriptor scope, but never survive mutation of their evidence.
        _require_contract(self.contract)
        for path, identity in ((self.directory, self._root_identity), (self.workspace, self._workspace_identity),
                               (self.directory / "events", self._events_identity)):
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or path.is_symlink() or (info.st_dev, info.st_ino) != identity:
                raise ValueError("Practice evidence directory changed")
        with self._read_bytes(self.directory / "contract.json") as raw:
            if raw != _canonical(self.contract.manifest()):
                raise ValueError("Practice fixed contract evidence changed")
        with self._read_bytes(self.directory / "outcome.json") as raw:
            if raw != self._outcome_bytes:
                raise ValueError("Practice final verification receipt changed")
        if self._validate_workspace() != self._final_hashes:
            raise ValueError("Practice final file state changed after verification")
        payload = _json(self._outcome_bytes)
        if ({name: self._final_hashes.get(name) for name in self.contract.result_files} != payload["outputFiles"]
                or list(self._steps) != payload["steps"] or list(self._decisions) != payload["decisionSha256s"]):
            raise ValueError("Practice final evidence binding changed")
        if set(os.listdir(self.directory / "events")) != {name for name, _ in self._event_hashes}:
            raise ValueError("Practice event evidence inventory changed")
        for name, digest in self._event_hashes:
            with self._read_bytes(self.directory / "events" / name) as raw:
                if _sha(raw) != digest:
                    raise ValueError("Practice action/observation evidence changed")

    def verification(self):
        if self._verification is None:
            raise ValueError("Practice has no independently verified terminal outcome")
        require_verification(self._verification)
        return self._verification

    def receipt(self):
        return self.verification().evidence()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for name in ("_events_fd", "_workspace_fd", "_root_fd"):
            fd = getattr(self, name, None)
            if fd is not None:
                os.close(fd)
                setattr(self, name, None)
        self._owned.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False


def _replay_observation(contract, state, action):
    """Pure data-protocol replay; never executes programs or solves the task."""
    if type(action) is not dict:
        raise ValueError("Saved practice action lost its JSON envelope")
    kind = _practice_action_kind(contract, action)
    if kind is None:
        return {"ok": False, "error": "invalid-action"}
    if kind == "inspect":
        return {"ok": True, "task": contract.public()}
    if kind == "list":
        return {"ok": True, "files": sorted(name for name in state if name in contract.readable_files)}
    if kind == "plan":
        return {"ok": True, "plan": action["content"]}
    if kind == "read":
        name = action["path"]
        if name not in contract.readable_files:
            return {"ok": False, "error": "path-not-allowed"}
        if name not in state:
            return {"ok": False, "error": "file-not-found", "path": name}
        return {"ok": True, "path": name, "content": state[name].decode("utf-8"), "sha256": _sha(state[name])}
    if kind in ("write", "append", "submit"):
        name = _ANSWER_RECORD if kind == "submit" else action["path"]
        observation, raw = _practice_output_update(contract, action, state.get(name, b"") if kind == "append" else b"")
        if raw is not None:
            state[name] = raw
        return observation
    if kind == "copy":
        raw = state.get(action["source"])
        observation = _copy_observation(contract, action, raw)
        if observation["ok"]:
            state[action["path"]] = raw
        return observation
    if kind == "remove":
        name = action["path"]
        if name not in contract.absent_outputs:
            return {"ok": False, "error": "path-not-allowed"}
        if name not in state:
            return {"ok": False, "error": "file-not-found", "path": name}
        del state[name]
        return {"ok": True, "path": name, "removed": True}
    return _terminal_observation(_verifier_checks(contract, state), "actor-finish")


def _regular_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.is_symlink() or _windows_reparse(info):
        raise ValueError("Saved practice evidence traverses a symbolic/non-directory path")
    return info.st_dev, info.st_ino


def verify_saved_attempt(directory, contract, expected_receipt, resource_policy, cancelled=None):
    """Independently replay retained data actions and reverify real final files.

    Returns ordinary persistence evidence, NEVER a new live native-learning
    capability. The external caller must bind ``expected_receipt`` to its own
    protected baseline/evaluation record. Files asserting success alone confer
    no authority. No task/program/model is rerun and no file is written.
    """
    _require_contract(contract)
    if not callable(getattr(resource_policy, "reserve_ram", None)):
        raise ValueError("Saved practice verification needs the selected RCC policy")
    root = Path(directory).absolute()
    identities = [(path, _regular_directory(path)) for path in (root, root / "events")]
    inventory = set(os.listdir(root))
    has_workspace = "workspace" in inventory
    required = {"events", "contract.json", "outcome.json"}
    if has_workspace:
        identities.append((root / "workspace", _regular_directory(root / "workspace")))
        required.add("workspace")
    if inventory != required or not (has_workspace or contract.absent_outputs):
        raise ValueError("Saved practice evidence inventory is incomplete or has unknown files")
    with ExitStack() as owned:
        with _read_owned_bytes(root / "contract.json", resource_policy) as raw:
            if raw != _canonical(contract.manifest()):
                raise ValueError("Saved practice contract differs from its independently generated fixture")
        raw_receipt = owned.enter_context(_read_owned_bytes(root / "outcome.json", resource_policy))
        receipt = _json(raw_receipt)
        fields = {"format", "version", "attemptId", "family", "contractSha256", "fixtureSha256", "verifierSha256",
                  "trajectorySha256", "outputSha256", "outputFiles", "policyBound", "policySha256", "decisionSha256s",
                  "steps", "turns", "maxTurns", "strictSuccess", "terminalReason", "passedChecks", "totalChecks", "checks"}
        if (type(receipt) is not dict or set(receipt) != fields or type(expected_receipt) is not dict
                or not fields <= set(expected_receipt) or set(expected_receipt) - fields - {"task", "samplingSeed", "attemptPath"}
                or raw_receipt != _canonical(receipt)
                or raw_receipt != _canonical({key: expected_receipt[key] for key in fields})):
            raise ValueError("Saved practice outcome differs from its protected exact receipt")
        if (receipt["format"] != _OUTCOME or type(receipt["version"]) is not int or receipt["version"] != 1
                or type(receipt["attemptId"]) is not str or re.fullmatch(r"[0-9a-f]{32}", receipt["attemptId"]) is None
                or receipt["family"] != contract.family or receipt["contractSha256"] != contract.digest
                or receipt["fixtureSha256"] != contract.fixture_sha256 or receipt["verifierSha256"] != contract.verifier_sha256
                or type(receipt["maxTurns"]) is not int or receipt["maxTurns"] != contract.max_turns
                or type(receipt["turns"]) is not int or not 1 <= receipt["turns"] <= contract.max_turns
                or type(receipt["steps"]) is not list or len(receipt["steps"]) != receipt["turns"]
                or type(receipt["decisionSha256s"]) is not list or type(receipt["policyBound"]) is not bool
                or type(receipt["strictSuccess"]) is not bool):
            raise ValueError("Saved practice outcome schema/contract identity is invalid")
        if (receipt["policyBound"] and (type(receipt["policySha256"]) is not str or not _HEX.fullmatch(receipt["policySha256"]))
                or not receipt["policyBound"] and receipt["policySha256"] is not None):
            raise ValueError("Saved practice native-policy binding is invalid")
        expected_names = {"%08d.json" % (index + 1) for index in range(receipt["turns"])}
        if set(os.listdir(root / "events")) != expected_names:
            raise ValueError("Saved practice event count/order changed")
        state = dict(contract._inputs + contract._initial_outputs)
        owned.enter_context(resource_policy.reserve_ram(_BLOCK + sum(len(raw) for raw in state.values()) * 20,
                                                       "Practice exact fixture replay"))
        chain, decisions, terminal = _sha(b"omni-practice-trajectory-v1"), [], None
        for index in range(receipt["turns"]):
            _check(cancelled)
            with _read_owned_bytes(root / "events" / ("%08d.json" % (index + 1)), resource_policy) as raw:
                event = _json(raw)
                if (type(event) is not dict or set(event) != {"action", "observation", "policySha256", "decisionSha256", "sequence", "previousSha256"}
                        or type(event["sequence"]) is not int or event["sequence"] != index + 1
                        or event["previousSha256"] != chain or event["policySha256"] != receipt["policySha256"]
                        or raw != _canonical(event) or terminal is not None):
                    raise ValueError("Saved practice trajectory sequence/authority changed")
                owned.enter_context(resource_policy.reserve_ram(_action_extent(event["action"]),
                                                               "Practice retained replay file effects"))
                observation = _replay_observation(contract, state, event["action"])
                if _canonical(event["observation"]) != _canonical(observation):
                    raise ValueError("Saved practice observation does not follow from the actual data actions")
                decision = event["decisionSha256"]
                if receipt["policyBound"]:
                    if type(decision) is not str or not _HEX.fullmatch(decision) or decision in decisions:
                        raise ValueError("Saved practice repeats or omits a native policy decision")
                    decisions.append(decision)
                elif decision is not None:
                    raise ValueError("Unbound practice cannot claim native decision evidence")
                step = {"actionSha256": _sha(_canonical(event["action"])), "observationSha256": _sha(_canonical(observation)),
                        "decisionSha256": decision, "eventSha256": _sha(raw)}
                if _canonical(step) != _canonical(receipt["steps"][index]):
                    raise ValueError("Saved practice decision/action/observation digest changed")
                chain = _sha(_canonical([chain, _sha(raw)]))
                if observation.get("terminal"):
                    terminal = observation
        if receipt["terminalReason"] == "task-turn-budget":
            if terminal is not None or receipt["turns"] != contract.max_turns:
                raise ValueError("Saved practice budget termination lacks exact exhaustion")
            terminal = _terminal_observation(_verifier_checks(contract, state), "task-turn-budget")
        if terminal is None or receipt["terminalReason"] not in {"actor-finish", "task-turn-budget"}:
            raise ValueError("Saved practice has no actual terminal decision/boundary")
        if (decisions != receipt["decisionSha256s"] or chain != receipt["trajectorySha256"]
                or any(_canonical(receipt[key]) != _canonical(terminal[key]) for key in (
                    "strictSuccess", "terminalReason", "passedChecks", "totalChecks", "checks"))):
            raise ValueError("Saved practice reward does not equal independent task verification")
        # File-only archives can omit a directory that the exact action replay
        # proves empty. Missing outputs or inputs never count as this case.
        saved_workspace = root / "workspace"
        observed, folder_ids = _workspace_inventory(saved_workspace, set(contract.workspace_files)) if has_workspace else (set(), {})
        if observed != set(state):
            raise ValueError("Saved practice final files differ from the actual action sequence")
        identities.extend(folder_ids.items())
        folder_fds = {}
        for path, identity in sorted(folder_ids.items(), key=lambda item: len(item[0].parts)):
            fd = PracticeAttempt._open_directory(path, parent_fd=folder_fds.get(path.parent))
            if fd is not None:
                owned.callback(os.close, fd)
                current = os.fstat(fd)
                if (current.st_dev, current.st_ino) != identity:
                    raise ValueError("Saved practice workspace folder changed before verification")
            folder_fds[path] = fd
        output_hashes = {}
        for name, expected_raw in state.items():
            _check(cancelled)
            path = saved_workspace / name
            with _read_owned_bytes(path, resource_policy, directory_fd=folder_fds[path.parent]) as raw:
                if raw != expected_raw:
                    raise ValueError("Saved practice final file was not produced by its recorded actions")
                if name in contract.result_files:
                    output_hashes[name] = _sha(raw)
        output_hashes = {name: output_hashes.get(name) for name in contract.result_files}
        if output_hashes != receipt["outputFiles"] or _sha(_canonical(output_hashes)) != receipt["outputSha256"]:
            raise ValueError("Saved practice final output identity changed")
        if set(os.listdir(root)) != inventory:
            raise ValueError("Saved practice evidence inventory changed during verification")
        if has_workspace and _workspace_inventory(saved_workspace, set(contract.workspace_files)) != (observed, folder_ids):
            raise ValueError("Saved practice file inventory changed during verification")
        for path, identity in identities:
            if _regular_directory(path) != identity:
                raise ValueError("Saved practice directory changed during verification")
        return receipt


def verify_persisted_practice_attempt(candidate_directory, relative_attempt_path, expected_contract_row,
                                      expected_receipt, *, resource_policy, cancelled=None):
    """Candidate-relative entry used by the protected evolution proof."""
    if (type(relative_attempt_path) is not str or not relative_attempt_path or "\\" in relative_attempt_path
            or "\0" in relative_attempt_path or ":" in relative_attempt_path
            or Path(relative_attempt_path).is_absolute()
            or any(part in {"", ".", ".."} for part in relative_attempt_path.split("/"))):
        raise ValueError("Saved practice attempt must be an exact candidate-relative path")
    root = Path(candidate_directory).absolute()
    _regular_directory(root)
    selected = root
    for part in relative_attempt_path.split("/"):
        selected = selected / part
        _regular_directory(selected)
    if type(expected_contract_row) is not dict:
        raise ValueError("Saved practice needs its protected task declaration")
    if "maxTurns" not in expected_contract_row:
        contract = practice_contract_for_task(expected_contract_row)
    else:
        contract = restore_practice_contract(expected_contract_row)
    if (type(expected_receipt) is dict and ("attemptPath" in expected_receipt and expected_receipt["attemptPath"] != relative_attempt_path
            or "task" in expected_receipt and expected_receipt["task"] != expected_contract_row)):
        raise ValueError("Saved practice receipt is bound to another task/attempt")
    return verify_saved_attempt(selected, contract, expected_receipt, resource_policy, cancelled)
