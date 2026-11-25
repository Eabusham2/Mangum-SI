"""Pure closed-record lineage/path rule; NOT runtime source-capability proof."""
from __future__ import annotations
import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
X = importlib.import_module("omni_core.ultra_connected_execution_files")
Q = importlib.import_module("omni_core.connected_execution")


class CompletionPaths(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omni-native-result-paths-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        engine = self.root / "selected-export-root"
        engine.mkdir()
        self.source = SimpleNamespace(engine=engine, parent_id="global", metadata={})

    def entry(self, identifier="a" * 64):
        return {"id": identifier, "parentId": "ancestor", "originalTurnId": "original-turn", "regionPath": ["region"],
            "lineage": [], "status": "complete", "completion": {"resultPath": "engine/connected-executions/" + identifier + "/result.json",
                "sha256": "b" * 64, "turnId": "historical-turn"}}

    def test_new_root_receipt_is_canonical_even_for_reparented_frontier(self):
        entry = self.entry(); entry["lineage"] = [{"parentId": "prior", "executionId": "c" * 64, "generationSha256": "d" * 64}]
        self.assertEqual(X._completion_source(self.source, entry, {}), self.source.engine / "connected-executions" / entry["id"] / "result.json")
        entry["completion"]["resultPath"] = "engine/arbitrary/result.json"
        with self.assertRaises(ValueError): X._completion_source(self.source, entry, {})

    def test_source_selection_rejects_self_and_noncanonical_logical_engine_addresses(self):
        with self.assertRaises(ValueError):
            X._selected(self.source, {"sourceEnginePath": "engine", "parentId": "global"}, {self.source.engine: self.source})
        for path in ("selected-export-root/child", "engine//child", "engine/./child", "engine/../child", "engine\\child"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                X._logical_engine_path(self.source.engine, path)

    def test_exact_historical_child_queue_receipt_preserves_turn_sha_and_path_for_both_terminal_states(self):
        child_engine = self.source.engine / "child/source/engine"
        child_engine.mkdir(parents=True)
        for status in ("complete", "stopped"):
            prior = self.entry("c" * 64); prior.update(status=status, completion={"resultPath": "engine/connected-executions/" + "c" * 64 + "/result.json",
                "sha256": "b" * 64, "turnId": "historical-turn"})
            child = SimpleNamespace(engine=child_engine, parent_id="prior-owner", metadata={"connected_executions": {
                "format": Q.FORMAT, "formatVersion": 1, "entries": []}})
            # Only the path resolver is under test. The containing public
            # iterator separately validates full exact queue/capability rows.
            queue = {"format": Q.FORMAT, "formatVersion": 1, "entries": [prior]}
            child.metadata["connected_executions"] = queue
            self.source.metadata = {"ultra_connected": {"parents": [{"regionId": "region", "sourceEnginePath": "child/source/engine"}]}}
            entry = self.entry()
            entry["lineage"] = [{"parentId": child.parent_id, "executionId": prior["id"], "generationSha256": "d" * 64}]
            expected = child_engine / "connected-executions" / prior["id"] / "result.json"
            entry["completion"]["resultPath"] = "engine/" + expected.relative_to(self.source.engine).as_posix()
            from unittest.mock import patch
            with patch.object(Q, "validated_connected_executions", side_effect=lambda value: value):
                self.assertEqual(X._completion_source(self.source, entry, {child_engine: child}), expected)
                entry["completion"]["sha256"] = "e" * 64
                with self.assertRaises(ValueError): X._completion_source(self.source, entry, {child_engine: child})


if __name__ == "__main__": unittest.main()
