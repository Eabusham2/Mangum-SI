"""Real SQLite source checks, without constructing a brain."""
from contextlib import closing, nullcontext
from hashlib import sha256
import sqlite3
from types import SimpleNamespace

import pytest

from omni_core import mini_connected_file_text as connected
from omni_core.datasets import DatasetCoverage
from omni_core.mini_connected_sqlite_records import require_owned_sqlite_snapshot


def _select(path):
    assert "sqlite" in connected._ROW_READERS, "Connected Mini has no held standalone SQLite rows"
    working = SimpleNamespace(resource_policy=SimpleNamespace(probe_path=path.parent,
        reserve_ram=lambda *_: nullcontext(), require_disk=lambda *_: None))
    return working, connected._verified_record_source(str(path), sha256(path.read_bytes()).hexdigest(), working, lambda: None, kind="sqlite")


def _db(path, *, invalid=None):
    with closing(sqlite3.connect(path)) as connection:
        if invalid == "wal-header":
            assert connection.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        connection.executescript("CREATE TABLE a(rank INTEGER PRIMARY KEY, text TEXT, path TEXT);"
                                 "INSERT INTO a VALUES(9,'second','not an admitted file');"
                                 "INSERT INTO a VALUES(3,'first','metadata ignored');")
        if invalid == "reference":
            connection.execute("CREATE TABLE z(path TEXT)")
            connection.execute("INSERT INTO z VALUES('not an admitted file')")
        if invalid == "later-row":
            connection.execute("INSERT INTO a VALUES(10,NULL,'not an admitted file')")
        connection.commit()
    if invalid == "sidecar":
        path.with_name(path.name + "-wal").write_bytes(b"external bytes not selected")
    return path


def test_sqlite_reads_all_held_literal_rows_in_stock_table_key_order(tmp_path):
    path = _db(tmp_path / "lesson.db")
    working, select = _select(path)
    coverage = DatasetCoverage()
    with select as (source, size, current, consumed, census):
        rows = list(connected._ROW_READERS["sqlite"](source, coverage, working))
        current()
        consumed()
        assert [row.text for row in rows] == ["first", "second"]
        assert size == path.stat().st_size == coverage.processed_bytes
        assert census[:2] == (2, 11)
        assert coverage.processed_records == 2 and coverage.rejected_records == 0
    assert not list(tmp_path.glob(".mini-sqlite-*"))


@pytest.mark.parametrize("invalid", ["wal-header", "sidecar", "reference", "later-row"])
def test_sqlite_refuses_wal_or_nonliteral_rows_before_mutation(tmp_path, invalid):
    path = _db(tmp_path / "source.sqlite3", invalid=invalid)
    _, select = _select(path)
    with pytest.raises(ValueError), select:
        pytest.fail("SQLite allowed mutation before proving every original inline row")
    assert not list(tmp_path.glob(".mini-sqlite-*"))


def test_committed_sqlite_snapshot_reads_no_live_original_and_cannot_borrow_a_path(tmp_path):
    source = _db(tmp_path / "original.db")
    storage = tmp_path / "owned-mini", "manifest-1"
    owner, manifest = storage
    directory = owner / "datasets" / manifest / "snapshots"
    directory.mkdir(parents=True)
    pending = directory / "pending.sqlite"
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as reader:
        reader.execute("VACUUM INTO ?", (str(pending),))
    digest = sha256(pending.read_bytes()).hexdigest()
    snapshot = directory / (digest + ".sqlite")
    pending.rename(snapshot)
    source.unlink()
    require_owned_sqlite_snapshot(str(snapshot), owner, manifest, digest)
    working, select = _select(snapshot)
    with select as (held, _, _, consumed, _):
        assert [row.text for row in connected._ROW_READERS["sqlite"](held, DatasetCoverage(), working)] == ["first", "second"]
        consumed()
    with pytest.raises(ValueError, match="committed manifest path"):
        require_owned_sqlite_snapshot(str(snapshot), owner, "other-manifest", digest)
    with pytest.raises(ValueError, match="committed manifest path"):
        require_owned_sqlite_snapshot(str(source), owner, manifest, digest)
    with pytest.raises(ValueError, match="committed manifest path"):
        require_owned_sqlite_snapshot(str(snapshot), owner, manifest, "0" * 64)
