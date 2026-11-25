"""Read-only main-issued process custody, never an allocation/Load grant."""
from __future__ import annotations

import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import quote

from managed_memory_inventory import MAX_ROWS, valid_birth, valid_pid

_OWNER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_SESSION = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")


@dataclass(frozen=True)
class OwnerProcessInventory:
    session: str
    root_pid: int
    root_birth_token: str
    sequence: int
    payload_hash: str
    actor: str
    owners: Mapping[str, Mapping[int, str]]


def read_owner_process_inventory(*, path=None, session=None, actor=None, root_pid=None) -> OwnerProcessInventory:
    path = os.environ.get("OMNI_SHARED_RESOURCE_LEDGER") if path is None else path
    session = os.environ.get("OMNI_MEMORY_OWNER_SESSION") if session is None else session
    actor = os.environ.get("OMNI_MEMORY_BRAIN_OWNER_ID") if actor is None else actor
    root_pid = os.environ.get("OMNI_MEMORY_OWNER_PID") if root_pid is None else root_pid
    if (not isinstance(session, str) or not _SESSION.fullmatch(session)
            or not isinstance(actor, str) or not _OWNER.fullmatch(actor)
            or not isinstance(path, (str, Path)) or not Path(path).is_absolute()
            or Path(path).is_symlink()):
        raise ValueError("native process custody requires its current main-issued session/actor")
    if isinstance(root_pid, str) and root_pid.isdecimal() and len(root_pid) <= 10:
        root_pid = int(root_pid)
    if not valid_pid(root_pid):
        raise ValueError("native process custody requires its trusted main root")
    uri = "file:" + quote(str(Path(path)), safe="/") + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=0.1)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        header = db.execute("SELECT main_pid,main_birth,collection_sequence,payload_sha256 FROM managed_process_sessions WHERE session=?", (session,)).fetchone()
        if (header is None or header[0] != root_pid or not valid_birth(header[1])
                or type(header[2]) is not int or not 1 <= header[2] <= (1 << 53) - 1
                or not isinstance(header[3], str) or not re.fullmatch(r"[0-9a-f]{64}", header[3])):
            raise ValueError("native process custody has no exact current main session")
        owner_rows = db.execute("SELECT owner FROM managed_process_owners WHERE session=? LIMIT ?", (session, MAX_ROWS + 1)).fetchall()
        process_rows = db.execute("SELECT owner,pid,birth FROM managed_process_inventory WHERE session=? LIMIT ?", (session, MAX_ROWS + 1)).fetchall()
        if len(owner_rows) > MAX_ROWS or len(process_rows) > MAX_ROWS:
            raise ValueError("native process custody exceeds its metadata envelope")
        owners: dict[str, dict[int, str]] = {}
        for (owner,) in owner_rows:
            if not isinstance(owner, str) or not _OWNER.fullmatch(owner) or owner in owners:
                raise ValueError("native process custody repeats an invalid actor")
            owners[owner] = {}
        seen = set()
        for owner, pid, birth in process_rows:
            if owner not in owners or not valid_pid(pid) or pid == root_pid or pid in seen or not valid_birth(birth):
                raise ValueError("native process custody repeats an invalid process")
            seen.add(pid); owners[owner][pid] = birth
        if actor not in owners:
            raise ValueError("native process actor was not explicitly prepared by main")
        return OwnerProcessInventory(session, root_pid, header[1], header[2], header[3], actor, owners)


def combined_owner_pids(inventory: OwnerProcessInventory, *, rows, present_pids,
                        worker_root_pid: int) -> tuple[tuple[int, ...], int]:
    """Charge worker + live owned sibling helpers from ONE verified OS frame.

    Closed historical extras are excluded only if two complete PID presence
    passes proved absence. A present PID with changed birth/outside ancestry
    cannot be attributed, cannot be assumed to use zero, and pauses admission.
    The actual native worker/main roots are required, never optional extras.
    """
    main = rows.get(inventory.root_pid)
    if main is None or main.birth_token != inventory.root_birth_token or worker_root_pid not in rows:
        raise ValueError("native process custody main/worker incarnation is absent or changed")
    if inventory.actor not in inventory.owners or present_pids is None:
        raise ValueError("native process custody has no verified complete presence frame")
    claims, retired = {}, 0
    for owner, processes in inventory.owners.items():
        for pid, birth in processes.items():
            row = rows.get(pid)
            if row is None:
                if pid in present_pids:
                    raise ValueError("a published helper remains present outside its attributable family")
                retired += int(owner == inventory.actor)
                continue
            if row.birth_token != birth:
                raise ValueError("a published helper PID was reused; await current main custody")
            if pid == inventory.root_pid or pid in claims:
                raise ValueError("native process custody repeats a shared process")
            claims[pid] = owner
    if worker_root_pid == inventory.root_pid or claims.get(worker_root_pid, inventory.actor) != inventory.actor:
        raise ValueError("native worker was attributed to another actor")
    # A newly launched, budget-admitted worker can precede the next publication;
    # its immutable launcher actor and actual ancestry bind its root here.
    claims[worker_root_pid] = inventory.actor
    children = {}
    for pid, row in rows.items(): children.setdefault(row.parent_pid, []).append(pid)
    pending, attributed, seen = [(inventory.root_pid, None)], {}, set()
    while pending:
        pid, inherited = pending.pop()
        if pid in seen:
            raise ValueError("native process custody descendant cycle")
        seen.add(pid)
        claimed = claims.get(pid)
        if claimed is not None and inherited is not None and claimed != inherited:
            raise ValueError("native process custody overlaps two saved brain actors")
        owner = claimed if claimed is not None else inherited
        if owner is not None: attributed[pid] = owner
        pending.extend((child, owner) for child in children.get(pid, ()))
    if set(rows) != seen or any(pid not in attributed for pid in claims):
        raise ValueError("native process custody contains an outside process")
    return tuple(sorted(pid for pid, owner in attributed.items() if owner == inventory.actor)), retired

from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())

