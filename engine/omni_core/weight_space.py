"""Paged native projection inspection and explicit, format-preserving edits.

This is not an optimizer, Python execution surface, or a live-brain mutation
RPC. The evolution manager alone applies a patch to its isolated candidate.
Only actual packed projection owners are addressable; paths never name files.
Shared scales, topology, neuronal controls and optimizer/activity state are
not silently reinterpreted as editable connections.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import hmac
import json
import re
import secrets
import threading
import weakref

import torch


FORMAT = "omni-weight-patch"
PAGE = 4096
_SHA = re.compile(r"^[a-f0-9]{64}$")
_ROOTS = ("decoder", "memory_bridge", "idea_adapter", "liquid", "router", "modalities")
_LIVE_KEYS = weakref.WeakKeyDictionary()
_KEY_LOCK = threading.RLock()
_ADMISSIONS = weakref.WeakKeyDictionary()
_RECEIPT_FIELDS = {"format", "version", "brainId", "ownerEpoch", "baseParameterChecksum", "target",
    "component", "family", "shape", "offset", "count", "valuesSha256", "mac"}


class _WeightPatchAdmission:
    """Only this module's private weak registry can issue candidate admission."""
    pass


def _integer(value, label, minimum=0, maximum=(1 << 53) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(label + " must be an exact integer in range")
    return value


def _cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Weight editing stopped; the live brain is unchanged")


def patch_sha256(patch):
    digest = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(patch):
        digest.update(chunk.encode("utf-8"))
    return digest.hexdigest()


def validate_weight_patch(value, brain_id, *, detach=True):
    if (type(value) is not dict or not {"format", "version", "brainId", "baseParameterChecksum", "edits"} <= set(value)
            or set(value) - {"format", "version", "brainId", "baseParameterChecksum", "edits", "inspectionReceipts"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != 1
            or value["brainId"] != brain_id or type(value["baseParameterChecksum"]) is not str
            or not _SHA.fullmatch(value["baseParameterChecksum"])):
        raise ValueError("Weight patch needs its exact brain, version and parameter checksum")
    edits = value["edits"]
    if type(edits) is not list or not edits:
        raise ValueError("Weight patch needs nonempty exact edits")
    contacts = 0
    ranges = {}
    for edit in edits:
        if (type(edit) is not dict or set(edit) != {"target", "component", "offset", "values"}
                or type(edit["target"]) is not str or not edit["target"] or len(edit["target"]) > 2048
                or any(ord(c) < 32 for c in edit["target"]) or edit["component"] not in ("weight", "bias")):
            raise ValueError("Weight edit needs an exact advertised target and component")
        start = _integer(edit["offset"], "Weight offset")
        values = edit["values"]
        if type(values) is not list or not values:
            raise ValueError("Weight edit values must be a nonempty contact array")
        contacts += len(values)
        _integer(contacts, "Weight patch contact count")
        end = _integer(start + len(values), "Weight end")
        key = edit["target"], edit["component"]
        ranges.setdefault(key, []).append((start, end))
        for contact in values:
            if type(contact) is not dict or not {"sign"} <= set(contact) <= {"sign", "strength", "resistance"}:
                raise ValueError("Weight contact must provide a sign and optional native strength/resistance")
            _integer(contact["sign"], "Weight sign", -1, 1)
            if "strength" in contact: _integer(contact["strength"], "Weight strength", 1, 26)
            if "resistance" in contact: _integer(contact["resistance"], "Weight resistance", 0, 15)
    for selected in ranges.values():
        previous_end = -1
        for start, end in sorted(selected):
            if start < previous_end: raise ValueError("Weight patch contains overlapping edits")
            previous_end = end
    if "inspectionReceipts" in value:
        receipts = value["inspectionReceipts"]
        if type(receipts) is not list or not receipts:
            raise ValueError("Inspected-page patches require their original inspection receipts")
        seen_receipts = set()
        for receipt in receipts:
            _validate_inspection_receipt(receipt, brain_id)
            identity = receipt["ownerEpoch"], receipt["mac"]
            if identity in seen_receipts: raise ValueError("Duplicate native weight inspection receipt")
            seen_receipts.add(identity)
            if receipt["ownerEpoch"] != receipts[0]["ownerEpoch"]:
                raise ValueError("Weight inspection receipts belong to different loaded owners")
            if not any(left < receipt["offset"] + receipt["count"] and receipt["offset"] < right
                    for left, right in ranges.get((receipt["target"], receipt["component"]), [])):
                raise ValueError("Weight inspection receipt does not cover any edited contact")
        if receipts[0]["baseParameterChecksum"] != value["baseParameterChecksum"]:
            raise ValueError("Weight patch base must identify its first supplied native inspection")
    # Detach all caller-owned data before any resource callback or write.
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False)) if detach else value


def _validate_inspection_receipt(value, brain_id):
    if (type(value) is not dict or set(value) != _RECEIPT_FIELDS
            or value["format"] != "omni-weight-inspection-receipt" or type(value["version"]) is not int or value["version"] != 1
            or value["brainId"] != brain_id or type(value["ownerEpoch"]) is not str
            or not re.fullmatch(r"[a-f0-9]{32}", value["ownerEpoch"])
            or any(type(value[key]) is not str or not _SHA.fullmatch(value[key])
                for key in ("baseParameterChecksum", "valuesSha256", "mac"))
            or type(value["target"]) is not str or not value["target"] or len(value["target"]) > 2048
            or value["component"] not in ("weight", "bias")
            or value["family"] not in ("basic-ternary", "standard-16", "ultra-26")
            or type(value["shape"]) is not list or len(value["shape"]) != 2):
        raise ValueError("Malformed native weight inspection receipt")
    for dimension in value["shape"]: _integer(dimension, "Inspection shape", 1)
    _integer(value["offset"], "Inspection receipt offset")
    _integer(value["count"], "Inspection receipt count", 1, PAGE)
    if value["offset"] + value["count"] > value["shape"][0] * value["shape"][1]:
        raise ValueError("Inspection receipt exceeds its original logical shape")


def _receipt_mac(value, secret):
    payload = {key: item for key, item in value.items() if key != "mac"}
    return hmac.new(secret, bytes.fromhex(patch_sha256(payload)), hashlib.sha256).hexdigest()


def _inspection_receipt(brain, result):
    with _KEY_LOCK:
        key = _LIVE_KEYS.get(brain)
        if key is None:
            key = (secrets.token_hex(16), secrets.token_bytes(32))
            _LIVE_KEYS[brain] = key
    value = {"format": "omni-weight-inspection-receipt", "version": 1, "brainId": brain.brain_id,
        "ownerEpoch": key[0], "baseParameterChecksum": result["baseParameterChecksum"],
        "target": result["target"], "component": result["component"], "family": result["family"],
        "shape": result["shape"], "offset": result["offset"], "count": len(result["values"]),
        "valuesSha256": patch_sha256(result["values"])}
    value["mac"] = _receipt_mac(value, key[1])
    return value


def _admission_data(patch, current):
    receipts = patch.get("inspectionReceipts", [])
    return {"mode": "inspected-pages" if receipts else "exact-parameters",
        "inspectedParameterChecksum": patch["baseParameterChecksum"],
        "inspectedParameterChecksums": list(dict.fromkeys(receipt["baseParameterChecksum"] for receipt in receipts))
            if receipts else [patch["baseParameterChecksum"]],
        "appliedParentParameterChecksum": current,
        "inspectionReceiptSha256": [patch_sha256(receipt) for receipt in receipts],
        "reconciledUnrelatedLearning": current != patch["baseParameterChecksum"]}


def admit_weight_patch(brain, value, *, cancelled=None):
    """Authenticate actual observed pages against the CURRENT live parent.

    A model-supplied expected value is never authority. Signatures are issued
    only by inspection, using an ephemeral key belonging to this exact loaded
    owner; reload/import cannot restore it. Receipts do not grant permissions.
    """
    validate_weight_patch(value, brain.brain_id, detach=False)
    contacts = sum(len(edit["values"]) for edit in value["edits"])
    receipts_count = len(value.get("inspectionReceipts", []))
    original = patch_sha256(value)
    with brain.resource_policy.reserve_ram(131072 + contacts * 2048 + receipts_count * 32768,
            "Native inspected weight patch admission"):
        _cancel(cancelled)
        if patch_sha256(value) != original: raise ValueError("Weight patch operands changed during admission")
        patch = validate_weight_patch(value, brain.brain_id)
        current = brain.parameter_checksum()
        receipts = patch.get("inspectionReceipts", [])
        if not receipts:
            if current != patch["baseParameterChecksum"]:
                raise ValueError("Weight patch is stale; inspect the current parameter generation")
        else:
            with _KEY_LOCK: key = _LIVE_KEYS.get(brain)
            if key is None: raise ValueError("Inspection owner was unloaded or replaced; inspect the current brain again")
            wanted = {receipt["target"] for receipt in receipts}
            owners = {target: (family, owner) for target, family, owner in _targets(brain) if target in wanted}
            coverage = {}
            for receipt in receipts:
                _cancel(cancelled)
                if receipt["ownerEpoch"] != key[0] or not hmac.compare_digest(receipt["mac"], _receipt_mac(receipt, key[1])):
                    raise ValueError("Weight inspection receipt has another live owner or was modified")
                selected = owners.get(receipt["target"])
                if selected is None: raise ValueError("Inspected weight target no longer exists")
                family, owner = selected
                if family != receipt["family"] or list(_shape(owner, family, receipt["component"])) != receipt["shape"]:
                    raise ValueError("Inspected weight target changed format or shape; inspect it again")
                values = _read_values(owner, family, receipt["component"], receipt["offset"], receipt["count"])
                if patch_sha256(values) != receipt["valuesSha256"]:
                    raise ValueError("Inspected weight contacts or shared scale changed; inspect them again")
                coverage.setdefault((receipt["target"], receipt["component"]), []).append(
                    (receipt["offset"], receipt["offset"] + receipt["count"]))
            for edit in patch["edits"]:
                frontier, end = edit["offset"], edit["offset"] + len(edit["values"])
                for left, right in sorted(coverage.get((edit["target"], edit["component"]), [])):
                    if left > frontier: break
                    if right > frontier: frontier = right
                    if frontier >= end: break
                if frontier < end: raise ValueError("Native inspection receipts do not cover every edited contact")
        _cancel(cancelled)
        if brain.parameter_checksum() != current:
            raise ValueError("Native parent changed while checking inspected weight pages; retry")
        admission = _WeightPatchAdmission()
        _ADMISSIONS[admission] = (original, _admission_data(patch, current))
        return admission


def weight_patch_admission_record(admission):
    if type(admission) is not _WeightPatchAdmission or admission not in _ADMISSIONS:
        raise ValueError("Direct weight patch has no native parent admission")
    return json.loads(json.dumps(_ADMISSIONS[admission][1]))


def _targets(brain):
    from .basic_packed_owner import BasicPackedOwner
    from .model import _PackedRowMetaplasticity
    from .ultra_torch import UltraTorchMatrixOwner
    roots = brain._ternary_export_roots()
    seen = set()
    for prefix in _ROOTS:
        root = roots.get(prefix)
        if root is None: continue
        for name, owner in root.named_modules():
            if id(owner) in seen: continue
            if type(owner) is BasicPackedOwner: family = "basic-ternary"
            elif isinstance(owner, UltraTorchMatrixOwner): family = "ultra-26"
            elif isinstance(owner, _PackedRowMetaplasticity): family = "standard-16"
            else: continue
            seen.add(id(owner))
            target = prefix + ("." + name if name else "")
            yield target, family, owner


def _shape(owner, family, component):
    if family == "basic-ternary":
        if component == "bias":
            if owner.layout.bias_stream is None: raise ValueError("Target has no bias component")
            return (1, owner.layout.rows)
        return (owner.layout.rows, owner.layout.columns)
    if family == "ultra-26":
        matrix = owner.bias_matrix if component == "bias" else owner.matrix
        if matrix is None: raise ValueError("Target has no bias component")
        return tuple(matrix.shape)
    state = owner._bias_connection_state if component == "bias" else owner._connection_state
    if state is None: raise ValueError("Target has no bias component")
    return tuple(state.shape)


def _description(target, family, owner):
    components = []
    for component in ("weight", "bias"):
        try: shape = _shape(owner, family, component)
        except ValueError: continue
        components.append({"name": component, "shape": list(shape), "length": shape[0] * shape[1]})
    return {"target": target, "family": family, "ownerType": type(owner).__name__, "components": components,
        "baseContactValue": "sign * sharedGroupScale" if family == "basic-ternary" else "sign * strength * sharedScale",
        "strengthRange": None if family == "basic-ternary" else [1, 26 if family == "ultra-26" else 16],
        "resistanceRange": None if family == "basic-ternary" else [0, 15], "scalesEditable": False,
        "parallelContactsEditable": False, "contactScope": "base-contacts; existing parallel contacts remain unchanged"}


@contextmanager
def _basic_read(owner):
    pin = owner._pager.pin_cpu_source(owner, expected_name=owner.owner_id, expected_policy=owner._policy)
    try:
        with owner._pager._lock, owner._claim_lock:
            pin.require()
            if owner._phase != "idle" or owner._active_source is not None or owner._active_update is not None:
                raise RuntimeError("Basic weight inspection requires its original idle owner")
            state = owner._canonical_state
            if owner._digests() != state[1]: raise ValueError("Basic weight source integrity changed")
            yield
            pin.require()
            if owner._canonical_state is not state or owner._digests() != state[1]:
                raise ValueError("Basic weight source changed during inspection")
    finally: pin.close()


def _basic_values(owner, component, offset, count):
    from .basic_cortical_inspection import iter_basic_contact_values
    bias = component == "bias"
    spec = owner.layout.bias_stream if bias else owner.layout.weights
    codes = owner._buffers["_basic_bias_codes" if bias else "_basic_codes"]
    scales = owner._buffers["_basic_bias_scales_le" if bias else "_basic_scales_le"]
    return [{"sign": sign, "scale": scale} for _index, sign, scale in iter_basic_contact_values(spec,
        lambda start, length: bytes(owner._read_bytes(codes, start, length)),
        lambda start, length: bytes(owner._read_bytes(scales, start, length)), offset, count)]


def _read_values(owner, family, component, offset, count):
    if family == "basic-ternary":
        with _basic_read(owner): return _basic_values(owner, component, offset, count)
    if family == "ultra-26":
        with owner._mutation("weight-space-read"):
            matrix = owner.bias_matrix if component == "bias" else owner.matrix
            values = []
            for index in range(offset, offset + count):
                contact = matrix.contact(*divmod(index, matrix.columns))
                values.append({"sign": contact.sign, "strength": contact.strength,
                    "resistance": contact.resistance, "scale": owner.scale})
            return values
    with owner._packed_residency_scope(owner._packed_forward_weight.device), torch.no_grad():
        state = owner._bias_connection_state if component == "bias" else owner._connection_state
        packed = owner._packed_forward_bias if component == "bias" else owner.packed_forward_weight()
        width = state.shape[1]
        values = []
        for index in range(offset, offset + count):
            row, column = divmod(index, width)
            sign = (int(packed[row, column // 4]) >> ((column % 4) * 2)) & 3
            if sign == 3: raise ValueError("Standard weight source contains reserved sign code")
            encoded = int(state[row, column])
            values.append({"sign": sign - 1, "strength": (encoded & 15) + 1,
                "resistance": encoded >> 4, "scale": float(owner._packed_forward_scale)})
        return values


def inspect_weights(brain, *, target=None, component="weight", offset=0, count=128,
        base_parameter_checksum=None, cancelled=None):
    offset = _integer(offset, "Inspection offset")
    count = _integer(count, "Inspection page size", 1, PAGE)
    if component not in ("weight", "bias"): raise ValueError("Unknown weight component")
    if target is not None and (type(target) is not str or not target): raise ValueError("Invalid weight target")
    if base_parameter_checksum is not None and (type(base_parameter_checksum) is not str or not _SHA.fullmatch(base_parameter_checksum)):
        raise ValueError("Invalid inspection parameter checksum")
    _cancel(cancelled)
    if getattr(brain, "_mini_native_host", None) is not None or getattr(brain, "_mini_connected_mount", None) is not None:
        from .mini_weight_inspection import inspect_mini_weights
        return inspect_mini_weights(brain, target=target, component=component, offset=offset, count=count,
            base_parameter_checksum=base_parameter_checksum, cancelled=lambda: _cancel(cancelled))
    with brain.resource_policy.reserve_ram(65536 + count * 2048, "Weight-space inspection page"):
        _cancel(cancelled)
        before = brain.parameter_checksum()
        if base_parameter_checksum is not None and before != base_parameter_checksum:
            raise ValueError("Weight inspection is stale; inspect the new parameter generation")
        result = {"format": "omni-weight-inspection", "version": 1, "brainId": brain.brain_id,
            "baseParameterChecksum": before, "scope": "native-projection-contacts", "offset": offset}
        if target is None:
            rows, total = [], 0
            for name, family, owner in _targets(brain):
                _cancel(cancelled)
                if offset <= total < offset + count: rows.append(_description(name, family, owner))
                total += 1
            if offset > total: raise ValueError("Weight inventory offset is outside its extent")
            result.update(targets=rows, total=total, nextOffset=offset + len(rows) if offset + len(rows) < total else None)
        else:
            selected = next((row for row in _targets(brain) if row[0] == target), None)
            if selected is None: raise ValueError("Weight target is not an advertised native projection")
            _name, family, owner = selected
            shape = _shape(owner, family, component)
            total = shape[0] * shape[1]
            if offset > total: raise ValueError("Weight offset is outside its exact logical extent")
            length = min(count, total - offset)
            values = _read_values(owner, family, component, offset, length)
            result.update(target=target, family=family, component=component, shape=list(shape), values=values,
                total=total, nextOffset=offset + length if offset + length < total else None)
        _cancel(cancelled)
        if brain.parameter_checksum() != before: raise ValueError("Weight inspection changed generation; retry the page")
        if target is not None and result["values"]:
            result["inspectionReceipt"] = _inspection_receipt(brain, result)
        return result


def _validate_owner_edit(owner, family, edit):
    shape = _shape(owner, family, edit["component"])
    if edit["offset"] + len(edit["values"]) > shape[0] * shape[1]:
        raise ValueError("Weight edit exceeds its advertised logical extent")
    for value in edit["values"]:
        if family == "basic-ternary" and set(value) != {"sign"}:
            raise ValueError("Basic is plain ternary; per-connection strength/resistance is not supported")
        if family == "standard-16" and value.get("strength", 1) > 16:
            raise ValueError("Standard supports strength levels 1 through 16")


def _write_basic(owner, edit):
    from .basic_group_update import BasicGroupReplacement
    component, start = edit["component"], edit["offset"]
    spec = owner.layout.bias_stream if component == "bias" else owner.layout.weights
    end = start + len(edit["values"])
    replacements = []
    with _basic_read(owner):
        epoch = owner.mutation_epoch
        for group in range(start // 128, (end - 1) // 128 + 1):
            first, count = group * 128, min(128, spec.count - group * 128)
            values = [row["sign"] for row in _basic_values(owner, component, first, count)]
            for index in range(max(start, first), min(end, first + count)):
                values[index - first] = edit["values"][index - start]["sign"]
            replacements.append(BasicGroupReplacement("bias" if component == "bias" else "weights", group, tuple(values)))
    with torch.no_grad():
        update = owner.prepare_group_update(tuple(replacements), expected_epoch=epoch)
        try: owner.apply_group_update(update)
        finally: update.close()


def _write_standard(owner, edit):
    from .parameter_diagnostics import packed_diagnostic_write
    with owner._packed_residency_scope(owner._packed_forward_weight.device), torch.no_grad():
        bias = edit["component"] == "bias"
        state = owner._bias_connection_state if bias else owner._connection_state
        packed = owner._packed_forward_bias if bias else owner.packed_forward_weight()
        width = state.shape[1]
        # Coalesce shared sign bytes before writing; all untouched lanes and
        # padding remain bit-identical, including non-multiple-of-four rows.
        signs, states = {}, {}
        for index, value in enumerate(edit["values"], edit["offset"]):
            row, column = divmod(index, width)
            key, shift = (row, column // 4), (column % 4) * 2
            original = signs.get(key, int(packed[key]))
            signs[key] = (original & ~(3 << shift)) | ((value["sign"] + 1) << shift)
            current = int(state[row, column])
            states[row, column] = (value.get("strength", (current & 15) + 1) - 1) | (value.get("resistance", current >> 4) << 4)
        for (row, column), value in signs.items():
            replacement = torch.tensor([value], dtype=torch.uint8, device=packed.device)
            with packed_diagnostic_write(owner, packed, replacement, start=row * packed.shape[1] + column):
                packed[row, column] = value
        for (row, column), value in states.items():
            replacement = torch.tensor([value], dtype=torch.uint8, device=state.device)
            with packed_diagnostic_write(owner, state, replacement, start=row * width + column):
                state[row, column] = value


@contextmanager
def _basic_patch_domains(owners):
    """Publish a real direct-edit head, without inventing an SGD/RNG step.

    A trained Basic checkpoint binds ALL canonical owner pairs to its local
    head. Canonical per-owner replacements alone cannot satisfy that binding.
    This private-candidate writer validates the original complete domain and
    unchanged RNG, blocks other domain work, then records the actual new pairs.
    Failed candidates retain no publishable head and are discarded by RSI.
    """
    from .basic_native_factory import _OWNER_DOMAINS, require_basic_domain
    from .basic_batch_snapshot import basic_learning_head_record, _rng_sha
    selected = {owner for family, owner in owners.values() if family == "basic-ternary"}
    domains = {_OWNER_DOMAINS.get(owner) for owner in selected}
    domains.discard(None)  # Standalone owner components have no domain head.
    records = []
    with ExitStack() as held:
        for domain in sorted(domains, key=id):
            require_basic_domain(domain).require_ready()
            inventory = domain._inventory()
            held.enter_context(domain.policy.reserve_ram(65536 + len(inventory) * 4096,
                "Basic isolated direct-edit canonical frontier"))
            held.enter_context(domain.pager._lock)
            domain.require_ready()
            if domain._learning_step is not None or domain._batch_snapshot is not None:
                raise RuntimeError("Direct weight edits cannot overlap a Basic learning transaction")
            basic_learning_head_record(domain)
            head, expected_rng = domain._learning_head, domain._expected_rng
            _integer(head[0] + 1, "Basic direct edit sequence")
            inventory = domain._inventory()
            for _name, owner in inventory: held.enter_context(owner._claim_lock)
            before = tuple((name, owner, owner._canonical_state) for name, owner in inventory)
            rng_sha = _rng_sha(domain._rng_state(), domain)
            records.append((domain, head, expected_rng, before, rng_sha))
            domain._busy = True
            held.callback(setattr, domain, "_busy", False)
        try:
            yield
            # Validate every domain before publishing ANY next head.
            prepared = []
            for domain, head, expected_rng, before, rng_sha in records:
                if (domain._learning_head is not head or domain._expected_rng is not expected_rng
                        or _rng_sha(domain._rng_state(), domain) != rng_sha
                        or tuple((name, owner) for name, owner, _state in before) != domain._inventory()):
                    raise ValueError("Basic direct editing changed its original inventory/RNG frontier")
                for _name, owner, state in before:
                    if owner not in selected and owner._canonical_state is not state:
                        raise ValueError("Basic direct editing changed an undeclared owner")
                    if owner._phase != "idle" or owner._digests() != owner._canonical_state[1]:
                        raise ValueError("Basic direct editing has an incomplete canonical publication")
                pairs = tuple((name, owner._canonical_state) for name, owner, _state in before)
                prepared.append((domain, (head[0] + 1, pairs, rng_sha)))
            for domain, head in prepared: domain._learning_head = head
        finally:
            for domain, *_rest in records: domain._busy = False


def _apply_pages(owners, edits, cancelled):
    changed = 0
    for edit in edits:
        _cancel(cancelled)
        family, owner = owners[edit["target"]]
        # One logical candidate and eventual promotion, with bounded native
        # pages rather than a lifetime/whole-patch contact quota.
        for start in range(0, len(edit["values"]), PAGE):
            _cancel(cancelled)
            page = {**edit, "offset": edit["offset"] + start, "values": edit["values"][start:start + PAGE]}
            old = _read_values(owner, family, page["component"], page["offset"], len(page["values"]))
            changed += sum(any(before_contact[key] != item for key, item in after.items())
                for before_contact, after in zip(old, page["values"]))
            if family == "basic-ternary": _write_basic(owner, page)
            elif family == "standard-16": _write_standard(owner, page)
            else:
                from .ultra_connections import UltraConnectionUpdate
                columns = _shape(owner, family, page["component"])[1]
                updates = tuple(UltraConnectionUpdate(*divmod(index, columns), **contact)
                    for index, contact in enumerate(page["values"], page["offset"]))
                owner.apply_weight_space_updates(updates, bias=page["component"] == "bias")
    _cancel(cancelled)
    return changed


def apply_weight_patch(candidate, value, *, cancelled=None, admission=None):
    """Called only on the existing evaluator's isolated candidate object.

    Every target/range/value is checked before the first write. An exception
    discards this private candidate, never publishing a partial live edit.
    """
    validate_weight_patch(value, candidate.brain_id, detach=False)
    contacts = sum(len(edit["values"]) for edit in value["edits"])
    before_request = patch_sha256(value)
    with candidate.resource_policy.reserve_ram(131072 + contacts * 2048 + len(value.get("inspectionReceipts", [])) * 32768,
            "Isolated weight-space patch plan"):
        if patch_sha256(value) != before_request:
            raise ValueError("Weight patch operands changed during resource admission")
        patch = validate_weight_patch(value, candidate.brain_id)
        before = candidate.parameter_checksum()
        if admission is None:
            if patch.get("inspectionReceipts"):
                raise ValueError("Inspected-page edits require their live parent's native admission")
            facts = _admission_data(patch, patch["baseParameterChecksum"])
        else:
            facts = weight_patch_admission_record(admission)
            if _ADMISSIONS[admission][0] != patch_sha256(patch):
                raise ValueError("Candidate patch differs from its admitted native operands")
        if before != facts["appliedParentParameterChecksum"]:
            raise ValueError("Weight patch is stale; inspect the current parameter generation")
        wanted = {edit["target"] for edit in patch["edits"]}
        owners = {target: (family, owner) for target, family, owner in _targets(candidate) if target in wanted}
        if set(owners) != wanted: raise ValueError("Weight patch names a non-advertised target")
        for edit in patch["edits"]:
            family, owner = owners[edit["target"]]
            _validate_owner_edit(owner, family, edit)
        _cancel(cancelled)
        with _basic_patch_domains(owners):
            if candidate.parameter_checksum() != before:
                raise ValueError("Weight source changed during native frontier admission")
            changed = _apply_pages(owners, patch["edits"], cancelled)
        _cancel(cancelled)
        after = candidate.parameter_checksum()
        return {"format": "omni-weight-patch-receipt", "version": 1, "brainId": candidate.brain_id,
            "patchSha256": patch_sha256(patch), "baseParameterChecksum": patch["baseParameterChecksum"],
            "admission": facts,
            "candidateParameterChecksum": after, "requestedContacts": contacts, "changedContacts": changed,
            "completed": True, "trainingPerformed": False, "liveBrainModified": False}


def valid_patch_receipt(record, baseline, parameter_checksum):
    receipt = record.get("weightPatchReceipt")
    patch = baseline.get("weightPatch")
    return (type(receipt) is dict and type(patch) is dict
        and set(receipt) == {"format", "version", "brainId", "patchSha256", "baseParameterChecksum", "admission",
            "candidateParameterChecksum", "requestedContacts", "changedContacts", "completed", "trainingPerformed", "liveBrainModified"}
        and receipt.get("format") == "omni-weight-patch-receipt" and type(receipt.get("version")) is int and receipt["version"] == 1
        and receipt.get("completed") is True and receipt.get("trainingPerformed") is False
        and receipt.get("liveBrainModified") is False and receipt.get("brainId") == baseline.get("brainId")
        and receipt.get("patchSha256") == patch_sha256(patch) == baseline.get("weightPatchSha256")
        and receipt.get("baseParameterChecksum") == patch.get("baseParameterChecksum")
        and (not patch.get("inspectionReceipts") or "weightPatchAdmission" in baseline)
        and receipt.get("admission") == baseline.get("weightPatchAdmission", _admission_data(patch, baseline.get("parentParameterChecksum")))
        and receipt["admission"]["appliedParentParameterChecksum"] == baseline.get("parentParameterChecksum")
        and receipt.get("candidateParameterChecksum") == parameter_checksum
        and type(receipt.get("requestedContacts")) is int
        and receipt["requestedContacts"] == sum(len(edit["values"]) for edit in patch["edits"])
        and type(receipt.get("changedContacts")) is int and 0 < receipt["changedContacts"] <= receipt["requestedContacts"])
