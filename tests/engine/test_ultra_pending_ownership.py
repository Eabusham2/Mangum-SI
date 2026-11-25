"""Pending-region protocol guards; no neural constructor or executable capsule.

Actual imported chat/adoption/parent-stage methods are exercised with inert
closed manifests and a tiny SQLite message map. These are ownership/failure
boundary checks, not saved reply, Complete-CAS, RCC fit or model-quality proof.
"""
from __future__ import annotations

from contextlib import nullcontext
import copy
import hashlib
import importlib
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))
B = importlib.import_module("omni_core.brain")
Q = importlib.import_module("omni_core.connected_execution")
P = importlib.import_module("omni_core.ultra_pending_ownership")
C = importlib.import_module("omni_core.ultra_complete_state")
PP = importlib.import_module("omni_core.ultra_private_parent")
I = importlib.import_module("omni_core.ultra_native_identity")
S = importlib.import_module("omni_core.ultra_state_store")


def entry(number, path, *, status="queued"):
    identifier = hashlib.sha256(str(number).encode()).hexdigest()
    row = {"id": identifier, "rootTurnId": "turn-" + str(number), "parentId": "source-" + str(number),
        "regionPath": list(path), "sourceEnginePath": "engine/parent-" + str(number) + "/engine",
        "sourceCheckpointId": "a" * 32, "sourceManifestSha256": "b" * 64, "sourceBindingId": "c" * 64,
        "originalTurnId": "original-" + str(number), "historyParentId": "source-" + str(number),
        "historyHumanMessageId": "human-" + str(number), "rootHumanMessageId": "mapped-" + str(number),
        "status": status, "backend": "cpu", "lineage": []}
    if status == "complete":
        row["completion"] = {"resultPath": "engine/connected-executions/" + identifier + "/result.json",
            "sha256": "d" * 64, "turnId": row["rootTurnId"]}
    return row


def queue(rows):
    return {"format": Q.FORMAT, "formatVersion": Q.VERSION, "entries": list(rows)}


def committed_metadata(rows, **extra):
    """Real closed header hashes, not a loadable/claimed Complete Store."""
    identity = I.native_identity("parent")
    pointer = S.StatePointer("brain-ultra-complete:" + hashlib.sha256(b"parent").hexdigest(),
        "gen-" + "0" * 32, 0, "1" * 64)
    learned = S.StatePointer(I.native_namespace(identity), "gen-" + "2" * 32, 0, "3" * 64)
    metadata = {"brain_id": "parent", "config": {"hardware_tier": "ultra-workstation"},
        "nativeIdentity": identity, "mutable_state": C.neural_component(learned),
        "connected_executions": queue(rows), **extra}
    metadata["ultra_state"] = {"format": C.FORMAT, "version": C.VERSION, "pointer": pointer.record(),
        "metadataSha256": hashlib.sha256(C.canonical(metadata)).hexdigest()}
    return metadata


class NativePendingOwnershipCases(unittest.TestCase):
    def test_disjoint_nested_paths_are_preserved_and_historical_ancestors_do_not_own_frontiers(self):
        state = queue([entry(1, ["left", "a"]), entry(2, ["left", "b"], status="suspended"),
            entry(3, ["right"]), entry(4, ["left"], status="complete"), entry(5, ["left", "a"], status="stopped")])
        before = copy.deepcopy(state)
        self.assertEqual(P.pending_region_antichain(state), (("left", "a"), ("left", "b"), ("right",)))
        self.assertEqual(state, before)
        self.assertEqual(Q.validated_connected_executions(state), before)

    def test_equal_or_ancestor_pending_paths_refuse_in_either_order_without_filtering(self):
        for paths in ((["left"], ["left"]), (["left"], ["left", "child"]),
                (["left", "child"], ["left"])):
            with self.subTest(paths=paths):
                state = queue([entry(index, path) for index, path in enumerate(paths)])
                original = copy.deepcopy(state)
                with self.assertRaisesRegex(ValueError, "overlapping Ultra pending regions"):
                    P.pending_region_antichain(state)
                self.assertEqual(state, original)
        self.assertEqual(P.pending_region_antichain(queue([entry(1, ["a"]), entry(2, ["ab"])])),
            (("a",), ("ab",)))

    def test_root_chat_or_idle_frontier_cannot_overlap_live_descendants(self):
        for name in ("ultra_execution", "ultra_idle_speech"):
            with self.subTest(kind=name):
                value = {"connected_executions": queue([entry(1, ["left"])]), name: {"status": "suspended"}}
                before = copy.deepcopy(value)
                with self.assertRaisesRegex(ValueError, "whole-root Ultra continuation overlaps"):
                    P.validate_native_pending_ownership(value)
                self.assertEqual(value, before)
                value["connected_executions"]["entries"][0]["status"] = "stopped"
                self.assertEqual(P.validate_native_pending_ownership(value), ())

    def test_malformed_pending_status_or_path_fails_closed_without_mutating_input(self):
        for changes in ({"status": []}, {"status": "invented"}, {"regionPath": []},
                {"regionPath": ["left", "../source"]}):
            with self.subTest(changes=changes):
                state = queue([dict(entry(1, ["left"]), **changes)])
                before = copy.deepcopy(state)
                with self.assertRaises(ValueError): P.pending_region_antichain(state)
                self.assertEqual(state, before)

    def test_actual_parent_validator_rejects_overlap_even_with_valid_outer_metadata_hash(self):
        value = committed_metadata([entry(1, ["left"]), entry(2, ["left", "child"])])
        with self.assertRaisesRegex(ValueError, "overlapping Ultra pending regions"):
            C.validate_parent(value, "parent")
        valid = committed_metadata([entry(1, ["left", "a"]), entry(2, ["left", "b"])])
        self.assertEqual(C.validate_parent(valid, "parent")[1]["connected_executions"], valid["connected_executions"])

    def test_actual_private_copy_rejects_overlap_before_destination_or_store_creation(self):
        with tempfile.TemporaryDirectory(prefix="omni-native-pending-ownership-") as folder:
            root = Path(folder).resolve(); source = root / "source"; source.mkdir()
            path = source / "brain.json"
            original = C.canonical(committed_metadata([entry(1, ["left"]), entry(2, ["left", "child"])]))
            path.write_bytes(original)
            destination = root / "copy"
            # Inert metadata admission only. No resource-fit evidence is claimed.
            policy = B.ResourcePolicy(root, hardware_tier="ultra-workstation")
            with patch.object(policy, "reserve_ram", side_effect=lambda *_args: nullcontext()), \
                    patch.object(PP._Stage, "source_store", side_effect=AssertionError("rejected parent reached Store copying")), \
                    patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor")):
                with self.assertRaisesRegex(ValueError, "overlapping Ultra pending regions"):
                    PP.stage_private_parent_source(source, destination, "region", policy=policy)
            self.assertFalse(destination.exists())
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(source.iterdir()), [path])

    def test_actual_direct_ultra_chat_refuses_before_activity_or_input_admission(self):
        brain = object.__new__(B.AdaptiveBrain)
        brain.config = SimpleNamespace(hardware_tier="ultra-workstation")
        brain.connected_executions = queue([entry(1, ["left"])])
        brain._activity_now = Mock(side_effect=AssertionError("chat moved activity"))
        original = copy.deepcopy(brain.connected_executions)
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor")):
            with self.assertRaisesRegex(B.NeuralStateResourcePause, "resume inherited native turns"):
                B.AdaptiveBrain.chat(brain, "not yet admitted")
        brain._activity_now.assert_not_called()
        self.assertEqual(brain.connected_executions, original)

    def test_ordinary_direct_chat_does_not_take_new_native_guard(self):
        brain = object.__new__(B.AdaptiveBrain)
        brain.config = SimpleNamespace(hardware_tier="personal")
        brain._activity_now = Mock(side_effect=RuntimeError("ordinary existing body reached"))
        with patch.object(Q, "require_joint_mutation_allowed", side_effect=AssertionError("native guard on ordinary tier")):
            with self.assertRaisesRegex(RuntimeError, "ordinary existing body reached"):
                B.AdaptiveBrain.chat(brain, "ordinary")
        brain._activity_now.assert_called_once_with()

    def test_direct_ultra_chat_waits_for_actual_writer_settlement_after_terminal_row(self):
        brain = object.__new__(B.AdaptiveBrain)
        brain.config = SimpleNamespace(hardware_tier="ultra-workstation")
        row = entry(1, ["left"], status="stopped")
        brain.connected_executions = queue([row])
        brain._connected_execution_active = row["id"]
        brain._activity_now = Mock(side_effect=AssertionError("terminal writer was not settled"))
        with self.assertRaisesRegex(B.NeuralStateResourcePause, "settle inherited native writer"):
            B.AdaptiveBrain.chat(brain, "wait for real cleanup")
        brain._activity_now.assert_not_called()

    def test_actual_native_queue_refuses_overlap_before_retaining_or_preparing_source(self):
        state = queue([entry(1, ["left"]), entry(2, ["left", "child"])])
        brain = SimpleNamespace(config=SimpleNamespace(hardware_tier="ultra-workstation"),
            connected_executions=state, _connected_regions=object())
        with self.assertRaisesRegex(ValueError, "overlapping Ultra pending regions"):
            Q.ConnectedExecutionQueue(brain)
        self.assertIs(brain.connected_executions, state)

    def test_actual_native_adoption_preserves_disjoint_nested_frontiers_and_deduplicates_exact_alias(self):
        with tempfile.TemporaryDirectory(prefix="omni-native-pending-adoption-") as folder, sqlite3.connect(":memory:") as index:
            brain = SimpleNamespace(brain_id="root", storage_path=Path(folder), resource_policy=None,
                config=SimpleNamespace(hardware_tier="ultra-workstation"))
            index.execute("CREATE TABLE conversation_sources(parent_id,kind,original_id,target_id)")
            for parent, old in (("a", "own-human"), ("b", "mapped-1"), ("b", "mapped-2")):
                index.execute("INSERT INTO conversation_sources VALUES(?,?,?,?)", (parent, "message", old, "root-" + old))
            snapshots = tuple(SimpleNamespace(parent_id=identifier, region_id=region,
                engine_relative_path="engine/" + region + "/engine", generation_sha256="4" * 64,
                metadata_sha256="5" * 64) for identifier, region in (("a-alias", "left"), ("a", "left"), ("b", "right")))
            a = {"brain_id": "a", "ultra_execution": {"status": "suspended"}}
            b = {"brain_id": "b", "connected_executions": queue([entry(1, ["x"]), entry(2, ["y"])])}
            metadata = {"a": a, "a-alias": copy.deepcopy(a), "b": b}
            own = {"checkpointId": "a" * 32, "manifestSha256": "b" * 64,
                "bindingId": "c" * 64, "workerStateSha256": "d" * 64}
            manifest = {"presentation": {"inputReceipt": {"humanMessageId": "own-human"}, "publishedText": ""},
                "frontier": {"turnId": "own-turn"}, "backend": "cpu", "minimumContextTokens": 2}
            calls = []
            def identity(_engine, parent, **_options):
                calls.append(parent)
                return own if parent == "a" else None
            with patch.object(Q, "suspended_execution_identity", side_effect=identity), \
                    patch.object(Q.ExecutionCheckpointStore, "current", return_value=manifest):
                result = Q.adopt_connected_executions(brain, snapshots, index, metadata)
            self.assertEqual(calls, ["a", "b"])
            self.assertEqual(P.pending_region_antichain(result), (("left",), ("right", "x"), ("right", "y")))
            self.assertEqual(len(result["entries"]), 3)
            self.assertEqual(metadata["b"], b)
            # A further merge prefixes disjoint subtrees without inventing a
            # paused whole-parent cursor. Copy/import retain these same paths.
            nested = copy.deepcopy(result)
            for value in nested["entries"]: value["regionPath"].insert(0, "outer")
            self.assertEqual(P.pending_region_antichain(nested),
                (("outer", "left"), ("outer", "right", "x"), ("outer", "right", "y")))

    def test_actual_native_adoption_rejects_ancestor_cursor_before_any_message_mapping(self):
        brain = SimpleNamespace(config=SimpleNamespace(hardware_tier="ultra-workstation"))
        snapshot = SimpleNamespace(parent_id="a", region_id="left", metadata_sha256="5" * 64)
        metadata = {"a": {"brain_id": "a", "ultra_execution": {"status": "suspended"},
            "connected_executions": queue([entry(1, ["child"])])}}
        before = copy.deepcopy(metadata)
        with patch.object(Q, "suspended_execution_identity", side_effect=AssertionError("invalid source reached native cursor")):
            with self.assertRaisesRegex(ValueError, "whole-root Ultra continuation overlaps"):
                Q.adopt_connected_executions(brain, [snapshot], None, metadata)
        self.assertEqual(metadata, before)


if __name__ == "__main__": unittest.main()
