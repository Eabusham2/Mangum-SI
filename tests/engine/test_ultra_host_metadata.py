"""Host schema preflight and real tiny writer refusal, never a full brain."""
import copy
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_ultra_complete_state as components


C = components.C
B = importlib.import_module(components.PACKAGE + ".brain")


def metadata():
    return {"counters": {"training_steps": 0}, "current_context": {"tokenCount": 0},
        "recent_token_context": [], "recent_token_activity": components.RECENT.RecentTokenActivity().metadata([]),
        "training_sources": [], "installed_modality_packs": [], "completed_ingestions": [],
        "completed_chat_turns": [], "completed_chat_slow_learning": [], "pending_chat_slow_learning": [],
        "accepted_chat_inputs": [], "modality_training": {}, "ingestion_checkpoints": {}}


class HostMetadataSchemaCases(unittest.TestCase):
    config = SimpleNamespace(max_seq_len=16, vocab_size=261)
    def test_valid_constructor_host_shapes_remain_unchanged(self):
        value = metadata(); before = copy.deepcopy(value)
        C.validate_retained_host_metadata(value, config=self.config, human_id=259)
        self.assertEqual(value, before)

    def test_every_declared_host_list_and_mapping_refuses_wrong_container_without_coercion(self):
        for name in ("training_sources", "installed_modality_packs", "completed_ingestions", "completed_chat_turns",
                "completed_chat_slow_learning", "pending_chat_slow_learning", "accepted_chat_inputs",
                "modality_training", "ingestion_checkpoints"):
            with self.subTest(field=name):
                value = metadata(); value[name] = [] if name in {"modality_training", "ingestion_checkpoints"} else {}
                before = copy.deepcopy(value)
                with self.assertRaisesRegex(C.UltraCompleteStateError, "host (list|mapping) is invalid"):
                    C.validate_retained_host_metadata(value, config=self.config, human_id=259)
                self.assertEqual(value, before)

    def test_counter_context_and_recent_token_ranges_match_strict_loader(self):
        for change in ({"counters": {"steps": True}}, {"counters": {"steps": -1}},
                {"current_context": {"tokenCount": 17}}, {"current_context": {"tokenCount": False}},
                {"recent_token_context": [261]}, {"recent_token_context": [True]}):
            with self.subTest(change=change):
                value = dict(metadata(), **change)
                with self.assertRaises(C.UltraCompleteStateError):
                    C.validate_retained_host_metadata(value, config=self.config, human_id=259)

    def test_actual_complete_writer_refuses_invalid_host_list_before_global_publish(self):
        fixture = components.CompleteStateCases(
            methodName="test_global_parent_closes_actual_neural_memory_host_rows_and_never_reads_legacy_archives_or_rng")
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain constructor")), \
                patch.object(components.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor")):
            fixture.setUp()
            self.addCleanup(fixture.doCleanups)
            fixture.owner.save_checkpoint()
            before = (fixture.engine / "brain.json").read_bytes()
            original = fixture.brain._metadata
            fixture.brain._metadata = lambda: dict(original(), installed_modality_packs={})
            with patch.object(fixture.owner, "_publish", side_effect=AssertionError("invalid metadata reached global CAS")):
                with self.assertRaisesRegex(C.UltraCompleteStateError, "installed_modality_packs"):
                    fixture.owner.save_checkpoint()
            self.assertEqual((fixture.engine / "brain.json").read_bytes(), before)


if __name__ == "__main__": unittest.main()
