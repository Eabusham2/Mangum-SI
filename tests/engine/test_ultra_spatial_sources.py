"""Actual SQLite/inbox source protocol with synthetic selected tickets, no AI."""
import hashlib
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from .test_ultra_torch_cortex import PACKAGE
from .test_ultra_tool_timing import observation

S = importlib.import_module(PACKAGE + ".ultra_action_spatial")
O = importlib.import_module(PACKAGE + ".chat_tool_observation")
L = importlib.import_module(PACKAGE + ".conversation_ledger")


class UltraSpatialSourceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="omni-ultra-spatial-source-")
        self.addCleanup(directory.cleanup)
        ledger = L.NeuralConversationLedger(Path(directory.name) / "source.sqlite3", "brain")
        self.addCleanup(ledger.close)
        self.brain = SimpleNamespace(brain_id="brain", conversation=ledger, _attention_epoch=lambda: 0)
        self.selected("a" * 32)

    def selected(self, native_id):
        identifier = "ultra-action-prediction:" + native_id
        self.brain.conversation.append("trace", ({"id": identifier, "kind": "ultra-action-prediction", "turnId": "turn",
            "attention_epoch": 0, "created_at": "2026-10-28T00:00:00Z",
            "prediction": {"brainId": "brain", "toolId": "fixture.digital", "action": "observe"}},))
        return self.brain.conversation.entry_reference("trace", identifier)

    def observed(self):
        value = observation(output={"spatialObservation": {"frame": "app", "position": [.1, .2, 0., 0.]}})
        inbox = O.ChatToolObservationInbox("brain", "turn", lambda _size: True)
        self.addCleanup(inbox.close)
        inbox.register("a" * 32, {"kind": "tool", "toolId": "fixture.digital", "action": "observe"})
        inbox.offer(value)
        retained = inbox.drain()[0]
        S.retain_live_spatial(self.brain, retained)
        retained.release()
        return value

    def test_live_and_later_durable_result_are_the_same_observed_source_not_a_newer_pose(self):
        value = self.observed()
        head = self.brain.conversation.summary()
        S.retain_observed_spatial(self.brain, spatial=("app", [.1, .2, 0., 0.]), timing=value["ultraTiming"],
            turn_id="turn", native_id=value["neuralActionId"], action_event_id=value["actionEventId"],
            execution_id=value["executionId"], tool_id=value["toolId"], action=value["action"],
            completed_at=value["completedAt"], payload_sha256=value["payloadSha256"])
        self.assertEqual(self.brain.conversation.summary(), head)
        before = S.last_observed_spatial(self.brain)
        selected = self.selected("b" * 32)
        self.assertEqual(S.validate_before_spatial(self.brain, before, selected), before)
        later = {**value["ultraTiming"], "dispatchMicros": 6_000_000, "completedMicros": 7_000_000, "elapsedMicros": 1_000_000}
        self.assertTrue(S.comparable_spatial(before, ("app", [.3, .2, 0., 0.]), later))
        self.assertFalse(S.comparable_spatial(before, ("app", [.3, .2, 0., 0.]), value["ultraTiming"]))
        self.assertFalse(S.comparable_spatial(before, ("other", [.3, .2, 0., 0.]), later))

    def test_cloned_history_is_not_reauthored_as_this_hosts_current_observed_pose(self):
        self.observed()
        self.brain.brain_id = "new-runtime-identity"
        self.assertIsNone(S.last_observed_spatial(self.brain))
        rows = self.brain.conversation.connection.execute("SELECT payload_json FROM entries").fetchall()
        self.assertTrue(all("new-runtime-identity" not in record[0] for record in rows))

    def test_requested_or_unrelated_numeric_coordinates_are_not_observed_spatial_authority(self):
        selected = self.selected("b" * 32)
        with self.assertRaisesRegex(ValueError, "not an observed"):
            S.validate_before_spatial(self.brain, {"frame": "app", "position": [0., 0., 0., 0.]}, selected)
        coords = {"coords": {"latitude": 1., "longitude": 2.}}
        self.assertIsNone(S.spatial_from_output(coords, tool_id="system.location"))
        location = {**coords, "format": "omni-location", "version": 1, "source": "device-geolocation", "coordinateSystem": "WGS84"}
        self.assertIsNone(S.spatial_from_output(location, tool_id="fixture.digital"))
        self.assertEqual(S.spatial_from_output(location, tool_id="system.location"),
            ("WGS84-normalized-longitude-latitude", [2. / 180., 1. / 90., 0., 0.]))


if __name__ == "__main__": unittest.main()
