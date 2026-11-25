"""Real connected owners and host refine/undo, no brain/model constructor.

The save facade records the actual promoted head, not a Complete2 checkpoint;
complete-parent persistence and public device readiness remain separate gates.
"""
from array import array
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import test_ultra_native_connected as F

H = importlib.import_module(F.PACKAGE + ".ultra_refinement_host")
B = importlib.import_module(F.PACKAGE + ".brain")
CL = importlib.import_module(F.PACKAGE + ".conversation_ledger")
BT = importlib.import_module(F.PACKAGE + ".tokenizer")
C = importlib.import_module(F.PACKAGE + ".ultra_connections")
U = importlib.import_module(F.PACKAGE + ".ultra_torch")
NR = importlib.import_module(F.PACKAGE + ".ultra_native_refinement")


class Spill:
    def bind_path(self, path): self.path = path
    def commit(self, *, path): self.path = path
    def release(self): pass


class ConnectedRefinementCases(unittest.TestCase):
    setUp = F.UltraNativeConnectedTests.setUp
    cleanup = F.UltraNativeConnectedTests.cleanup
    backend = F.UltraNativeConnectedTests.backend
    parent = F.UltraNativeConnectedTests.parent
    compose = F.UltraNativeConnectedTests.compose

    def actual(self):
        directory = tempfile.TemporaryDirectory(prefix="omni-connected-refinement-")
        # Register before component cleanup so native file readers retire first.
        self._cleanups.insert(0, (directory.cleanup, (), {}))
        parents = (self.parent("same-original-ids", "first", width=2), self.parent("same-original-ids", "second", width=2))
        forest = self.compose(parents)
        region = parents[1].component.root.decoder._ultra_cortical_region
        owner = region.projections["I_II"].owner
        matrix = C.UltraConnectionMatrix.from_values(2, 2, (0, 0, 0, 0)).with_parallel_contacts((
            C.UltraContact(0, 1, 1, 2, 3), C.UltraContact(0, 1, -1, 2, 3)))
        state = owner.get_extra_state()
        try:
            changed = dict(state); changed["matrix"] = matrix.snapshot()
            changed["eligibility"] = U._credit_bytes(array("h", (0, 0, 0, 0, 0, 0)))
            owner.set_extra_state(changed)
        finally: NR.release_snapshot_readers((state, changed["matrix"]))
        brain = object.__new__(B.AdaptiveBrain)
        brain.brain_id, brain.engine_path = "connected-refinement", Path(directory.name).resolve()
        for name in ("decoder", "memory_bridge", "idea_adapter", "router", "liquid", "modalities"):
            setattr(brain, name, getattr(forest.root, name))
        brain.memory, brain.config, brain.device = forest.root.memory, forest.decoder.config, F.torch.device("cpu")
        brain.tokenizer, brain.liquid_state = BT.ByteTokenizer(), F.torch.zeros(1, 4)
        brain._runtime_training_max_seq_len = 12
        brain._idea_model_vector = lambda value: brain.memory_bridge(value.reshape(1, -1))
        brain.resource_policy = type("Policy", (), {"reserve_spill": staticmethod(lambda _size, _purpose: Spill())})()
        brain.conversation = CL.NeuralConversationLedger(brain.engine_path / "conversation.sqlite3", brain.brain_id)
        self.addCleanup(brain.conversation.close)
        brain.conversation.append("message", ({"id": "human1", "role": "human", "content": "hi", "created_at": "now"},))
        brain.current_context, brain.recent_token_context = {"source": "retained"}, [1, 2, 3]
        brain.training_sources, brain.pending_chat_slow_learning, brain.completed_chat_slow_learning = [], [], []
        brain.ingestion_checkpoints, brain.distributed_training_seal, brain.ultra_refinement_head = {}, None, None
        brain.save = lambda: (brain.engine_path / "brain.json").write_text(json.dumps({"ultra_refinement_head": brain.ultra_refinement_head}), encoding="utf8")
        return brain, forest, parents, region

    def test_actual_connected_refinement_selects_later_qualified_region_and_undo_keeps_all_ids(self):
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor")), \
                patch.object(F.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor")):
            brain, forest, parents, region = self.actual()
            owners = tuple(map(id, forest.owners))
            addresses = tuple(forest.domain.qualified_address(owner) for owner in forest.owners)
            untouched = parents[0].component.root.decoder._ultra_cortical_region
            with NR.captured_region(untouched, "unchanged") as (_state, untouched_before): pass
            with NR.captured_region(region, brain.brain_id) as (_state, before): pass
            context = copy.deepcopy(brain.current_context)
            receipt = brain.refine_ultra_connectivity()
            self.assertTrue(receipt["refined"])
            head = receipt["head"]
            self.assertEqual(head["version"], 2)
            self.assertEqual(head["regionAddress"], json.loads(forest.domain.region_address(region)))
            self.assertEqual(head["regionAddress"][0], "second")
            self.assertEqual(len(region.projections["I_II"].owner.matrix.parallel), 0)
            self.assertTrue(head["receipt"]["allSixRolesChecked"])
            forest.domain._current()
            self.assertEqual(tuple(map(id, forest.owners)), owners)
            self.assertEqual(tuple(forest.domain.qualified_address(owner) for owner in forest.owners), addresses)
            self.assertEqual(brain.current_context, context)
            with NR.captured_region(untouched, "unchanged") as (_state, untouched_after): pass
            self.assertEqual(untouched_after, untouched_before)
            self.assertTrue(brain.undo_ultra_refinement()["reverted"])
            with NR.captured_region(region, brain.brain_id) as (_state, restored): pass
            self.assertEqual(restored, before)
            forest.domain._current()

    def test_failed_connected_root_save_recovers_target_and_retains_existing_context(self):
        brain, forest, _parents, region = self.actual()
        with NR.captured_region(region, brain.brain_id) as (_state, before): pass
        def fail_save():
            raise OSError("root save refused")
        brain.save = fail_save
        with self.assertRaisesRegex(OSError, "root save refused"):
            brain.refine_ultra_connectivity()
        with NR.captured_region(region, brain.brain_id) as (_state, restored): pass
        self.assertEqual(restored, before)
        self.assertIsNone(brain.ultra_refinement_head)
        forest.domain._current()
        self.assertEqual(brain.conversation.summary()["messageCount"], 1)

    def test_new_source_during_publication_admission_is_preserved_and_refinement_refuses(self):
        brain, forest, _parents, region = self.actual()
        def append_source(purpose):
            if "publication staging" not in purpose: return
            self.ledger.callback = None
            brain.conversation.append("message", ({"id": "new-human", "role": "human", "content": "keep this input", "created_at": "later"},))
        self.ledger.callback = append_source
        with self.assertRaisesRegex(ValueError, "source/dependency/canonical"):
            brain.refine_ultra_connectivity()
        self.assertIsNone(brain.ultra_refinement_head)
        self.assertEqual(len(region.projections["I_II"].owner.matrix.parallel), 2)
        self.assertEqual(brain.conversation.summary()["messageCount"], 2)
        forest.domain._current()


if __name__ == "__main__": unittest.main()
