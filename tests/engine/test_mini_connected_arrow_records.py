"""Actual tiny Arrow files; this suite never constructs a brain."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace

import pytest

from omni_core import mini_connected_file_text as connected
from omni_core.datasets import DatasetCoverage
from omni_core.text_spool import DatasetResourcePause


class _Policy:
    def __init__(self, deny=None):
        self.deny, self.active = deny, []

    @contextmanager
    def reserve_ram(self, amount, label):
        assert type(amount) is int and amount > 0
        if self.deny == label:
            raise DatasetResourcePause("fixture refused the decoder reservation")
        self.active.append(label)
        try:
            yield
        finally:
            assert self.active.pop() == label


def _write(path, rows, *, stream=False, compression=None):
    arrow = pytest.importorskip("pyarrow")
    ipc = pytest.importorskip("pyarrow.ipc")
    table = arrow.Table.from_pylist(rows)
    start = ipc.new_stream if stream else ipc.new_file
    with start(str(path), table.schema, options=ipc.IpcWriteOptions(compression=compression)) as writer:
        writer.write_table(table, max_chunksize=1)
    return path


def _select(path, policy, *, expected=None):
    assert "arrow" in connected._ROW_READERS, "Connected Mini has no stock held Arrow IPC reader"
    working = SimpleNamespace(resource_policy=policy)
    return connected._verified_record_source(str(path), expected or sha256(path.read_bytes()).hexdigest(),
        working, lambda: None, kind="arrow")


@pytest.mark.parametrize("stream,compression", [(False, None), (True, "zstd")])
def test_held_arrow_preserves_every_literal_row_and_typed_assistant_target(tmp_path, stream, compression):
    first = [{"role": "system", "content": "never learn"}, {"role": "user", "content": "u"},
             {"role": "assistant", "content": "é!"}]
    second = [{"role": "user", "content": "水"}]
    path = _write(tmp_path / ("lesson.ipc" if stream else "lesson.feather"),
                  [{"messages": first}, {"messages": second}], stream=stream, compression=compression)
    policy, coverage = _Policy(), DatasetCoverage()
    with _select(path, policy) as (selected, size, same_source, consumed, census):
        rows = list(connected._ROW_READERS["arrow"](selected, coverage, SimpleNamespace(resource_policy=policy)))
        same_source()
        consumed()
        assert [row.text for row in rows] == ["human: u\nbrain: é!", "human: 水"]
        assert rows[0].provenance["excludedRoles"] == {"system": 1}
        assert census[:2] == (2, 29)
        assert census[3:] == (2, 1, 4)
        assert size == path.stat().st_size == coverage.processed_bytes
        assert coverage.processed_records == 2 and coverage.rejected_records == 0
    assert not policy.active


@pytest.mark.parametrize("kind", ["reference", "invalid-row", "suffix", "hash"])
def test_arrow_preflight_refuses_sources_without_complete_inline_coverage(tmp_path, kind):
    rows = [{"path": "inside/not-ours.txt"}] if kind == "reference" else [{"text": "original text"}]
    if kind == "invalid-row":
        rows.append({"text": None})
    path = _write(tmp_path / "source.arrow", rows, stream=kind == "suffix")
    if kind == "suffix":
        with path.open("ab") as stream:
            stream.write(b"unexpected bytes after Arrow EOS")
    with pytest.raises(ValueError), _select(path, _Policy(), expected="f" * 64 if kind == "hash" else None):
        pytest.fail("Arrow permitted mutation without complete original inline source coverage")


def test_arrow_refuses_file_replacement_and_unadmitted_native_batch(tmp_path):
    path = _write(tmp_path / "original.ipc", [{"text": "one"}, {"text": "two"}], stream=True)
    denied = _Policy("Connected Mini Arrow native batch decode")
    with pytest.raises(DatasetResourcePause, match="refused"), _select(path, denied):
        pytest.fail("Arrow decoded a batch before resource admission")
    assert not denied.active
    replacement = _write(tmp_path / "replacement.ipc", [{"text": "one"}, {"text": "two"}], stream=True)
    assert replacement.read_bytes() == path.read_bytes()
    policy = _Policy()
    with _select(path, policy) as (selected, _, _, _, _):
        replacement.replace(path)
        with pytest.raises(ValueError, match="source identity changed"):
            list(connected._ROW_READERS["arrow"](selected, DatasetCoverage(), SimpleNamespace(resource_policy=policy)))
    assert not policy.active
