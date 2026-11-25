"""Stdlib data/SQLite fixtures only; no OS census, Torch, brain or target memory."""
import importlib.util
import io
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

ENGINE = (Path(__file__).resolve().parents[2] / "engine")
sys.path.insert(0, str(ENGINE))
import managed_memory_inventory as numeric

# Load only the two stdlib core modules, never omni_core.__init__/Torch.
PACKAGE = "_owner_inventory_fixture_core"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE); package.__path__ = [str(ENGINE / "omni_core")]
    sys.modules[PACKAGE] = package
def module(name):
    key = PACKAGE + "." + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ENGINE / "omni_core" / (name + ".py"))
        value = importlib.util.module_from_spec(spec); sys.modules[key] = value; spec.loader.exec_module(value)
    return sys.modules[key]
custody = module("owner_process_inventory")
managed = module("managed_process_memory")
SESSION = "11111111-1111-1111-1111-111111111111"


def rows():
    return {pid: numeric.NumericProcessRow(pid, parent, rss, f"darwin:{pid}:0")
        for pid, parent, rss in ((10, 1, 100), (11, 10, 200), (12, 11, 50),
            (20, 10, 300), (21, 20, 80), (30, 10, 400))}


def inventory(**changes):
    value = custody.OwnerProcessInventory(SESSION, 10, "darwin:10:0", 1, "a" * 64, "a",
        {"a": {11: "darwin:11:0", 20: "darwin:20:0"}, "b": {30: "darwin:30:0"}})
    return replace(value, **changes)


def table(values=None, *, present=None):
    values = rows() if values is None else values
    return managed.ProcessTable({pid: managed.ProcessRow(row.pid, row.parent_pid, row.rss_bytes, row.birth_token)
        for pid, row in values.items()}, present_pids=frozenset(values if present is None else present))


class NumericManagedInventoryTests(unittest.TestCase):
    def test_two_passes_share_birth_rss_and_conservatively_reduce(self):
        first = rows(); second = dict(first); second[11] = replace(first[11], rss_bytes=190)
        provider = Mock(side_effect=[numeric.ObservationPass(first, frozenset(first)), numeric.ObservationPass(second, frozenset(second))])
        frame = numeric.observe_managed_memory(10, required_pids=(11,), pass_provider=provider)
        self.assertEqual(frame.rows[11].rss_bytes, 200); self.assertEqual(provider.call_count, 2)

    def test_presence_union_prevents_false_absence_if_seen_in_either_pass(self):
        value = rows()
        provider = Mock(side_effect=[numeric.ObservationPass(value, frozenset([*value, 99])), numeric.ObservationPass(value, frozenset(value))])
        self.assertIn(99, numeric.observe_managed_memory(10, pass_provider=provider).present_pids)

    def test_pid_reuse_reparenting_missing_rss_and_truncation_fail(self):
        for mutation in (lambda value: value.__setitem__(20, replace(value[20], birth_token="darwin:999:0")),
                lambda value: value.__setitem__(20, replace(value[20], parent_pid=30)), lambda value: value.pop(20)):
            first, second = rows(), rows(); mutation(second)
            provider = Mock(side_effect=[numeric.ObservationPass(first, frozenset(first)), numeric.ObservationPass(second, frozenset(second))])
            with self.assertRaises(ValueError): numeric.observe_managed_memory(10, pass_provider=provider)
        value = rows(); value[20] = replace(value[20], rss_bytes=None)
        with self.assertRaises(ValueError): numeric.observe_managed_memory(10, pass_provider=lambda *_: numeric.ObservationPass(value, frozenset(value)))

    def test_required_actual_worker_is_never_optional(self):
        value = rows()
        with self.assertRaisesRegex(ValueError, "required"):
            numeric.observe_managed_memory(10, required_pids=(99,), pass_provider=lambda *_: numeric.ObservationPass(value, frozenset(value)))

    def test_deadline_failure_never_returns_a_partial_observation(self):
        clock = Mock(side_effect=[0.0, 0.1, 2.0])
        with self.assertRaises(OSError): numeric.observe_managed_memory(10, pass_provider=lambda *_: numeric.ObservationPass(rows(), frozenset(rows())), now=clock)

    def test_linux_stat_uses_exact_birth_and_pages_without_decoding_name(self):
        # Field 3 onward: PPID=10, starttime(field22)=123, RSS(field24)=7.
        fields = [b"S", b"10", *([b"0"] * 17), b"123", b"0", b"7"]
        raw = b"11 (opaque \xff ) name) " + b" ".join(fields)
        actual = numeric.parse_linux_stat(raw, 11, SESSION, 4096)
        self.assertEqual(actual, numeric.NumericProcessRow(11, 10, 28672, "linux:" + SESSION + ":123"))

    def test_cli_exact_numeric_contract_and_sanitized_failure(self):
        value = rows(); observer = Mock(return_value=numeric.ManagedMemoryInventory(10, value, frozenset(value)))
        request = {"format": "omni-managed-memory-inventory-request", "version": 1, "rootPid": 10, "pids": [10, 11]}
        output = io.StringIO()
        self.assertEqual(numeric.main(io.BytesIO((json.dumps(request) + "\n").encode()), output, observer=observer), 0)
        self.assertEqual(json.loads(output.getvalue())["rows"][1]["birthToken"], "darwin:11:0")
        for invalid in (dict(request, pids=[10, 10]), dict(request, pids=[[1]]), dict(request, unexpected="credential")):
            output = io.StringIO()
            self.assertEqual(numeric.main(io.BytesIO((json.dumps(invalid) + "\n").encode()), output, observer=observer), 1)
            self.assertEqual(output.getvalue(), "")

    def test_birth_validation_matches_canonical_node_tokens(self):
        for good in ("darwin:123:0", "darwin:123:999999", "win32:123", "linux:" + SESSION + ":123"):
            self.assertTrue(numeric.valid_birth(good))
        for bad in ("darwin:123:01", "darwin:123:1000000", "win32:01", "linux:" + SESSION + ":0"):
            self.assertFalse(numeric.valid_birth(bad))


class OwnerProcessCustodyTests(unittest.TestCase):
    def combined(self, value=None, values=None, present=None, root=11):
        values = rows() if values is None else values
        return custody.combined_owner_pids(value or inventory(), rows=values,
            present_pids=frozenset(values if present is None else present), worker_root_pid=root)

    def test_worker_plus_owned_sibling_descendants_are_deduplicated(self):
        value = inventory(owners={"a": {11: "darwin:11:0", 12: "darwin:12:0", 20: "darwin:20:0", 21: "darwin:21:0"}, "b": {30: "darwin:30:0"}})
        self.assertEqual(self.combined(value), ((11, 12, 20, 21), 0))

    def test_explicit_empty_prepared_actor_binds_coldstart_worker_not_other_brains(self):
        value = inventory(owners={"a": {}, "b": {30: "darwin:30:0"}})
        self.assertEqual(self.combined(value), ((11, 12), 0))
        with self.assertRaises(ValueError): self.combined(inventory(owners={"b": {}}))

    def test_absent_closed_extra_retires_without_main_republication(self):
        value = inventory(owners={"a": {11: "darwin:11:0", 99: "darwin:99:0"}, "b": {30: "darwin:30:0"}})
        self.assertEqual(self.combined(value), ((11, 12), 1))
        # Presence in EITHER OS pass is not proof of exit; no phantom zero RSS.
        with self.assertRaisesRegex(ValueError, "remains present"):
            self.combined(value, present=[*rows(), 99])

    def test_reused_helper_pid_or_main_birth_requires_fresh_main_custody(self):
        value = rows(); value[20] = replace(value[20], birth_token="darwin:999:0")
        with self.assertRaisesRegex(ValueError, "reused"): self.combined(values=value)
        with self.assertRaisesRegex(ValueError, "incarnation"): self.combined(inventory(root_birth_token="darwin:999:0"))

    def test_main_actual_worker_missing_and_overlapping_owner_are_not_retired(self):
        value = rows(); value.pop(11)
        with self.assertRaisesRegex(ValueError, "worker"): self.combined(values=value)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.combined(inventory(owners={"a": {11: "darwin:11:0"}, "b": {12: "darwin:12:0"}}))
        with self.assertRaisesRegex(ValueError, "another actor"):
            self.combined(inventory(owners={"a": {}, "b": {11: "darwin:11:0"}}))

    def test_sampler_charges_combined_actor_and_global_from_one_frame(self):
        provider = Mock(return_value=table())
        sampler = managed.ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=provider, owner_inventory_provider=inventory)
        result = sampler.sample()
        self.assertTrue(result.verified); self.assertEqual(result.rss_bytes, 630)
        self.assertEqual(result.global_rss_bytes, 1130); self.assertEqual(result.owned_pids, (11, 12, 20, 21))
        self.assertEqual(result.owner_inventory_sequence, 1); provider.assert_called_once()

    def test_new_publication_invalidates_cached_sample_and_custody_race_pauses(self):
        values = [inventory()]
        reader = lambda: values[0]
        provider = Mock(return_value=table())
        sampler = managed.ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=provider, owner_inventory_provider=reader, now=lambda: 1.0)
        self.assertTrue(sampler.sample().verified); self.assertTrue(sampler.sample().cached)
        values[0] = inventory(sequence=2, payload_hash="b" * 64)
        self.assertFalse(sampler.sample().cached); self.assertEqual(provider.call_count, 2)
        raced = managed.ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=lambda: table(), owner_inventory_provider=Mock(side_effect=[inventory(), values[0]]))
        self.assertFalse(raced.sample().verified)

    def test_missing_session_metadata_and_unverified_presence_fail_closed(self):
        sampler = managed.ManagedProcessMemorySampler(worker_pid=11, owner_pid="10", owner_scope="brain-worker-family",
            provider=lambda: table(), owner_inventory_provider=lambda: (_ for _ in ()).throw(ValueError("absent session")))
        self.assertFalse(sampler.sample().verified)
        with self.assertRaisesRegex(ValueError, "presence"):
            custody.combined_owner_pids(inventory(), rows=rows(), present_pids=None, worker_root_pid=11)

    def test_sqlite_reader_is_read_only_pinned_to_main_session_actor_and_birth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "custody.sqlite3"
            with sqlite3.connect(path) as db:
                db.executescript("CREATE TABLE managed_process_sessions(session TEXT,main_pid INTEGER,main_birth TEXT,collection_sequence INTEGER,payload_sha256 TEXT);"
                    "CREATE TABLE managed_process_owners(session TEXT,owner TEXT);CREATE TABLE managed_process_inventory(session TEXT,owner TEXT,pid INTEGER,birth TEXT);")
                db.execute("INSERT INTO managed_process_sessions VALUES(?,?,?,?,?)", (SESSION, 10, "darwin:10:0", 3, "a" * 64))
                db.execute("INSERT INTO managed_process_owners VALUES(?,?)", (SESSION, "prepared"))
            value = custody.read_owner_process_inventory(path=path, session=SESSION, actor="prepared", root_pid=10)
            self.assertEqual(value.sequence, 3); self.assertEqual(value.owners, {"prepared": {}})
            for changes in ({"session": "22222222-2222-2222-2222-222222222222"}, {"root_pid": 11}, {"actor": "unknown"}):
                arguments = dict(path=path, session=SESSION, actor="prepared", root_pid=10); arguments.update(changes)
                with self.assertRaises(ValueError): custody.read_owner_process_inventory(**arguments)
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("SELECT name FROM sqlite_master WHERE name='owners'").fetchall(), [])


if __name__ == "__main__": unittest.main()
