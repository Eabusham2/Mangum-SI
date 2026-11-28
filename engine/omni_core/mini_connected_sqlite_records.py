"""Traverse a standalone SQLite database, never a live WAL or a source path alias."""
from contextlib import closing, contextmanager
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from .datasets import _TRAINING_TEXT_FIELDS, _sqlite_identifier, _sqlite_row_order, _structured_record
from .text_spool import DatasetResourcePause, INLINE_TEXT_BYTES


def require_standalone_sqlite_path(path):
    if any(os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal")):
        raise ValueError("Connected Mini SQLite requires a standalone database without WAL or journal sidecars")


def require_owned_sqlite_snapshot(path, storage, manifest_id, digest):
    if (not isinstance(manifest_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", manifest_id)
            or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or not Path(storage).is_absolute()
            or path != str(Path(storage) / "datasets" / manifest_id / "snapshots" / (digest + ".sqlite"))):
        raise ValueError("Connected Mini SQLite snapshot needs its exact originally committed manifest path and digest")


@contextmanager
def _open_selected(data, policy):
    if callable(getattr(sqlite3.Connection, "deserialize", None)):
        # No VFS path to replace or sidecar to open. Shipped desktop Python
        # supports this; the fallback is for older developer environments.
        with closing(sqlite3.connect(":memory:")) as database:
            database.deserialize(data)
            yield database
        return
    directory = Path(policy.probe_path).resolve(strict=True)
    policy.require_disk(len(data) + 65536, "Connected Mini original SQLite parser scratch")
    with TemporaryDirectory(prefix=".mini-sqlite-", dir=directory) as scratch:
        path = Path(scratch) / "selected.sqlite3"
        with path.open("xb") as output:
            output.write(data)
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as database:
            yield database


def sqlite_records(source, coverage, working):
    source.guard()
    if source.complete:
        raise ValueError("Connected Mini SQLite source pass was already consumed")
    policy = working.resource_policy

    def interrupted():
        try:
            source.check()
        except InterruptedError:
            return 1
        return 0

    with policy.reserve_ram(4 * 1024 * 1024 + 16 * source.extent, "Connected Mini SQLite standalone decode"):
        source.raw.seek(0)
        data = source.raw.read(source.extent)
        if len(data) != source.extent or not data.startswith(b"SQLite format 3\0") or data[18:20] != b"\1\1":
            raise ValueError("Connected Mini SQLite needs its original complete rollback-mode database")
        source.guard()
        try:
            with _open_selected(data, policy) as database:
                database.execute("PRAGMA trusted_schema=OFF")
                database.execute("PRAGMA query_only=ON")
                database.execute("PRAGMA temp_store=MEMORY")
                database.set_progress_handler(interrupted, 4096)
                page_size = database.execute("PRAGMA page_size").fetchone()[0]
                page_count = database.execute("PRAGMA page_count").fetchone()[0]
                if page_size * page_count != source.extent:
                    raise ValueError("Connected Mini SQLite page census does not cover the original selected file")
                tables = database.execute("SELECT name,sql FROM sqlite_schema WHERE type='table' AND name NOT GLOB 'sqlite_*' ORDER BY name COLLATE BINARY")
                observed = 0
                for table, sql in tables:
                    source.guard()
                    if not isinstance(sql, str) or not re.match(r"^CREATE\s+TABLE\b", sql, re.I):
                        raise ValueError("Connected Mini SQLite refuses virtual or external tables")
                    quoted = _sqlite_identifier(table)
                    columns = [str(row[1]) for row in database.execute(f"PRAGMA table_info({quoted})")]
                    selected = [name for name in columns if name in _TRAINING_TEXT_FIELDS or name == "format"]
                    if "messages" in columns or not any(name in _TRAINING_TEXT_FIELDS for name in selected):
                        raise ValueError("Connected Mini SQLite needs explicit literal text columns in every original table")
                    order, _ = _sqlite_row_order(database, table)
                    fields = ", ".join(map(_sqlite_identifier, selected))
                    for values in database.execute(f"SELECT {fields} FROM {quoted} ORDER BY {order}"):
                        source.check()
                        if any(value is not None and type(value) is not str for value in values):
                            raise ValueError("Connected Mini SQLite refuses nonliteral original columns")
                        if sum(len(value.encode("utf-8")) for value in values if value is not None) > INLINE_TEXT_BYTES:
                            raise DatasetResourcePause("Connected Mini SQLite requires an unadmitted inline row")
                        record = _structured_record(dict(zip(selected, values, strict=True)), f"verified SQLite#row-{observed + 1}", 0,
                                                    coverage, _strict_inline_connected=True)
                        if record is None or record.kind != "text" or record.text_payload is not None or not record.text:
                            raise ValueError("Connected Mini SQLite row has no original local inline text")
                        observed += 1
                        yield record
                if not observed:
                    raise ValueError("Connected Mini SQLite has no original inline rows")
        except (sqlite3.Error, UnicodeError) as error:
            source.check()
            raise ValueError("Connected Mini SQLite could not decode its complete original database") from error
    source.guard()
    coverage.processed_bytes += source.extent
    source.complete = True
