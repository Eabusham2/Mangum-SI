"""Host-owned, verifiable file tasks for autonomous same-brain practice.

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

from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import uuid
import weakref


PRACTICE_FAMILIES = ("json-ledger", "csv-repair")
TASK_VERSION = 1
_FORMAT = "omni-autonomous-practice-task"
_OUTCOME = "omni-verified-practice-outcome"
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_NAME = re.compile(r"[a-z][a-z0-9_-]*\.(?:json|csv)\Z")
_BLOCK = 65536
_ISSUER = object()
_ISSUED = weakref.WeakKeyDictionary()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("ascii")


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


@dataclass(frozen=True, repr=False)
class PracticeTaskContract:
    family: str
    seed: int
    max_turns: int
    instruction: str
    _inputs: tuple
    _initial_outputs: tuple
    _expected: tuple

    @property
    def input_files(self):
        return tuple(name for name, _ in self._inputs)

    @property
    def output_files(self):
        return tuple(name for name, _ in self._expected)

    @property
    def fixture_sha256(self):
        return _sha(_canonical([[name, _sha(raw)] for name, raw in self._inputs + self._initial_outputs]))

    @property
    def verifier_sha256(self):
        return _sha(_canonical({"version": TASK_VERSION, "family": self.family,
            "expected": [[name, _sha(raw)] for name, raw in self._expected]}))

    def _manifest(self):
        return {"format": _FORMAT, "version": TASK_VERSION, "family": self.family, "seed": self.seed,
                "maxTurns": self.max_turns, "instruction": self.instruction,
                "inputFiles": list(self.input_files), "outputFiles": list(self.output_files),
                "fixtureSha256": self.fixture_sha256, "verifierSha256": self.verifier_sha256}

    @property
    def digest(self):
        return _sha(_canonical(self._manifest()))

    def manifest(self):
        return {**self._manifest(), "contractSha256": self.digest}

    def public(self):
        value = self.manifest()
        # The seed and expected content are not part of the actor interface.
        del value["seed"]
        return value


def create_practice_contract(seed, family="json-ledger", max_turns=24):
    if type(seed) is not int or not 0 <= seed <= (1 << 53) - 1:
        raise ValueError("Practice seed must be an exact nonnegative integer")
    if family not in PRACTICE_FAMILIES:
        raise ValueError("Unknown independently verifiable practice family")
    if type(max_turns) is not int or not 1 <= max_turns <= (1 << 53) - 1:
        raise ValueError("Practice task turn budget must be a positive exact integer")
    instruction, inputs, initial, expected = (_json_ledger if family == "json-ledger" else _csv_repair)(seed)
    return PracticeTaskContract(family, seed, max_turns, instruction, inputs, initial, expected)


def restore_practice_contract(manifest):
    if type(manifest) is not dict:
        raise ValueError("Practice contract manifest must be an object")
    contract = create_practice_contract(manifest.get("seed"), manifest.get("family"), manifest.get("maxTurns"))
    if manifest != contract.manifest():
        raise ValueError("Practice contract differs from its fixed versioned generator/verifier")
    return contract


def practice_routes(contract):
    _require_contract(contract)
    def route(action, properties):
        return {"toolId": "practice.workspace", "action": action, "inputSchema": {
            "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}}
    return (route("inspect", {}), route("list", {}), route("plan", {"content": {"type": "string"}}),
            route("read", {"path": {"type": "string", "enum": list(contract.input_files + contract.output_files)}}),
            route("write", {"path": {"type": "string", "enum": list(contract.output_files)}, "content": {"type": "string"}}))


def _require_contract(contract):
    if type(contract) is not PracticeTaskContract:
        raise ValueError("Practice requires a generated host-owned contract")
    expected = create_practice_contract(contract.seed, contract.family, contract.max_turns)
    if contract != expected:
        raise ValueError("Practice contract or hidden verifier was modified")


def _signature(value):
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


@contextmanager
def _read_owned_bytes(path, policy):
    path = Path(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or path.is_symlink():
        raise ValueError("Practice file is not an owned single-link regular file")
    with policy.reserve_ram(_BLOCK + before.st_size * 20, "Practice exact file read and decode"):
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as handle:
            if _signature(before) != _signature(os.fstat(handle.fileno())):
                raise ValueError("Practice file changed while opening")
            raw = handle.read(before.st_size + 1)
            if len(raw) != before.st_size or _signature(before) != _signature(os.fstat(handle.fileno())):
                raise ValueError("Practice file changed during read")
            if _signature(before) != _signature(path.lstat()):
                raise ValueError("Practice file path changed during read")
            yield raw


def _verifier_checks(contract, output_bytes):
    """Fixed semantic checks, shared by live and independent saved verification."""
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
                 policy_identity=None, decision_validator=None):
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
        self.contract, self.policy, self.cancelled = contract, resource_policy, cancelled
        self.policy_identity, self._decision_validator = policy_identity, decision_validator
        self.attempt_id = uuid.uuid4().hex
        self._closed, self._terminal, self._verification = False, False, None
        self._owned = ExitStack()
        self._steps, self._decisions, self._event_hashes = [], [], []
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
        _check(cancelled)
        contract_bytes = sum(len(raw) for _, raw in contract._inputs + contract._initial_outputs + contract._expected)
        self._owned.enter_context(self.policy.reserve_ram(_BLOCK + contract_bytes * 16, "Practice contract and independent oracle"))
        try:
            self.directory.mkdir(mode=0o700)
            self.workspace.mkdir(mode=0o700)
            (self.directory / "events").mkdir(mode=0o700)
            self._root_fd = self._open_directory(self.directory)
            self._workspace_fd = self._open_directory(self.workspace)
            self._events_fd = self._open_directory(self.directory / "events")
            self._root_identity = self.directory.stat().st_dev, self.directory.stat().st_ino
            self._workspace_identity = self.workspace.stat().st_dev, self.workspace.stat().st_ino
            self._events_identity = (self.directory / "events").stat().st_dev, (self.directory / "events").stat().st_ino
            self._write_bytes(self.directory / "contract.json", self._root_fd, "contract.json", _canonical(contract.manifest()), replace=False)
            for name, raw in contract._inputs + contract._initial_outputs:
                self._write_bytes(self.workspace / name, self._workspace_fd, name, raw, replace=False)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _open_directory(path):
        info = Path(path).lstat()
        if not stat.S_ISDIR(info.st_mode) or Path(path).is_symlink():
            raise ValueError("Practice directory must not be a symbolic link")
        if os.name == "nt":
            return None  # Python does not expose directory-relative POSIX IO here.
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
        if (info.st_dev, info.st_ino) != (os.fstat(fd).st_dev, os.fstat(fd).st_ino):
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
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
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

    @property
    def turn_count(self):
        return len(self._steps)

    def _validate_workspace(self):
        allowed = set(self.contract.input_files + self.contract.output_files)
        observed = set(os.listdir(self.workspace))
        if not observed <= allowed:
            raise ValueError("Practice workspace contains undeclared files")
        hashes = {}
        for name in sorted(observed):
            with self._read_bytes(self.workspace / name) as raw:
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
            self._validate_workspace()
            kind = action.get("action")
            expected_keys = {"inspect": {"action"}, "list": {"action"}, "plan": {"action", "content"}, "read": {"action", "path"},
                             "write": {"action", "path", "content"}, "finish": {"action"}}
            if (type(kind) is not str or kind not in expected_keys or set(action) != expected_keys[kind]
                    or any(type(value) is not str for value in action.values())):
                observation = {"ok": False, "error": "invalid-action"}
            elif kind == "inspect":
                observation = {"ok": True, "task": self.contract.public()}
            elif kind == "list":
                observation = {"ok": True, "files": sorted(os.listdir(self.workspace))}
            elif kind == "plan":
                observation = {"ok": True, "plan": action["content"]}
            elif kind == "read":
                name = action["path"]
                if name not in self.contract.input_files + self.contract.output_files or _NAME.fullmatch(name) is None:
                    observation = {"ok": False, "error": "path-not-allowed"}
                else:
                    try:
                        with self._read_bytes(self.workspace / name) as raw:
                            self._owned.enter_context(self.policy.reserve_ram(_BLOCK + len(raw) * 16,
                                "Practice returned observation custody"))
                            observation = {"ok": True, "path": name, "content": raw.decode("utf-8"), "sha256": _sha(raw)}
                    except FileNotFoundError:
                        observation = {"ok": False, "error": "file-not-found", "path": name}
            elif kind == "write":
                name = action["path"]
                if name not in self.contract.output_files or _NAME.fullmatch(name) is None:
                    observation = {"ok": False, "error": "path-not-allowed"}
                else:
                    try:
                        raw = action["content"].encode("utf-8")
                    except UnicodeError:
                        observation = {"ok": False, "error": "invalid-utf8"}
                    else:
                        self._write_bytes(self.workspace / name, self._workspace_fd, name, raw, replace=True)
                        observation = {"ok": True, "path": name, "bytes": len(raw), "sha256": _sha(raw)}
            else:
                checks = self._evaluate()
                observation = _terminal_observation(checks, "actor-finish")
            self._record_step(raw_action, action_sha, decision_sha, observation)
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
            for name in self.contract.output_files:
                try:
                    values[name] = owned.enter_context(self._read_bytes(self.workspace / name))
                except FileNotFoundError:
                    values[name] = None
            return _verifier_checks(self.contract, values)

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
        output_hashes = {name: hashes.get(name) for name in self.contract.output_files}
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
        if ({name: self._final_hashes.get(name) for name in self.contract.output_files} != payload["outputFiles"]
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
    expected_keys = {"inspect": {"action"}, "list": {"action"}, "plan": {"action", "content"},
                     "read": {"action", "path"}, "write": {"action", "path", "content"}, "finish": {"action"}}
    if type(action) is not dict:
        raise ValueError("Saved practice action lost its JSON envelope")
    kind = action.get("action")
    if (type(kind) is not str or kind not in expected_keys or set(action) != expected_keys[kind]
            or any(type(value) is not str for value in action.values())):
        return {"ok": False, "error": "invalid-action"}
    if kind == "inspect":
        return {"ok": True, "task": contract.public()}
    if kind == "list":
        return {"ok": True, "files": sorted(state)}
    if kind == "plan":
        return {"ok": True, "plan": action["content"]}
    if kind == "read":
        name = action["path"]
        if name not in contract.input_files + contract.output_files or _NAME.fullmatch(name) is None:
            return {"ok": False, "error": "path-not-allowed"}
        if name not in state:
            return {"ok": False, "error": "file-not-found", "path": name}
        return {"ok": True, "path": name, "content": state[name].decode("utf-8"), "sha256": _sha(state[name])}
    if kind == "write":
        name = action["path"]
        if name not in contract.output_files or _NAME.fullmatch(name) is None:
            return {"ok": False, "error": "path-not-allowed"}
        try:
            raw = action["content"].encode("utf-8")
        except UnicodeError:
            return {"ok": False, "error": "invalid-utf8"}
        state[name] = raw
        return {"ok": True, "path": name, "bytes": len(raw), "sha256": _sha(raw)}
    return _terminal_observation(_verifier_checks(contract, state), "actor-finish")


def _regular_directory(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.is_symlink():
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
    identities = [(path, _regular_directory(path)) for path in (root, root / "workspace", root / "events")]
    if set(os.listdir(root)) != {"workspace", "events", "contract.json", "outcome.json"}:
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
        if set(os.listdir(root / "workspace")) != set(state):
            raise ValueError("Saved practice final files differ from the actual action sequence")
        output_hashes = {}
        for name, expected_raw in state.items():
            _check(cancelled)
            with _read_owned_bytes(root / "workspace" / name, resource_policy) as raw:
                if raw != expected_raw:
                    raise ValueError("Saved practice final file was not produced by its recorded actions")
                if name in contract.output_files:
                    output_hashes[name] = _sha(raw)
        output_hashes = {name: output_hashes.get(name) for name in contract.output_files}
        if output_hashes != receipt["outputFiles"] or _sha(_canonical(output_hashes)) != receipt["outputSha256"]:
            raise ValueError("Saved practice final output identity changed")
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
    if set(expected_contract_row) == {"family", "seed", "contractSha256"}:
        contract = create_practice_contract(expected_contract_row["seed"], expected_contract_row["family"])
        if contract.digest != expected_contract_row["contractSha256"]:
            raise ValueError("Saved practice task declaration changed")
    else:
        contract = restore_practice_contract(expected_contract_row)
    if (type(expected_receipt) is dict and ("attemptPath" in expected_receipt and expected_receipt["attemptPath"] != relative_attempt_path
            or "task" in expected_receipt and expected_receipt["task"] != expected_contract_row)):
        raise ValueError("Saved practice receipt is bound to another task/attempt")
    return verify_saved_attempt(selected, contract, expected_receipt, resource_policy, cancelled)
