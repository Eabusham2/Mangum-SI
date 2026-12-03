"""DRAFT two NEW authority/source-routing boundaries, NOT positive Source.

The lifecycle helper is reused without inheriting/selecting its five parked
tests. No assembled Brain, factory replacement, successful load/merge ACK,
sampler, generation or neural learning is manufactured by these controls.
"""
import ast
import inspect
import textwrap
import unittest

from omni_core import brain as B
from omni_core import connected_execution as E
from omni_core import connected_execution_owner as O
from omni_core import full_merge as F
import test_standard_participant_provenance_boundaries as _fixture_standard_participant_provenance_boundaries


def source(function):
    return ast.parse(textwrap.dedent(inspect.getsource(function)))


def calls(tree):
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


class StandardWarmPublicationBoundaryCases(unittest.TestCase):
    setUp = _fixture_standard_participant_provenance_boundaries.StandardParticipantProvenanceBoundaryCases.setUp
    cleanup_fixture = _fixture_standard_participant_provenance_boundaries.StandardParticipantProvenanceBoundaryCases.cleanup_fixture
    limits = _fixture_standard_participant_provenance_boundaries.StandardParticipantProvenanceBoundaryCases.limits

    def test_warm_index_observer_requires_actual_assembler_frame_not_fieldless_root_or_unissued_actor(self):
        root = object.__new__(B.AdaptiveBrain)  # FIELDLESS forgery refusal only; no assembled Brain
        with self.assertRaisesRegex(ValueError, "actual native assembly publication"):
            with O.observe_standard_adoption_index(root): self.fail("caller DATA is not an assembler issuer")
        self.assertEqual(root.__dict__, {})
        actor = object.__new__(O.StandardWarmAdoptionPublication)
        with self.assertRaises(ValueError): actor.require()
        self.limits()

    def test_actual_generic_local_suffix_has_no_child_reexecution_and_actual_assembler_wraps_only_root_save(self):
        suffix = source(E.ConnectedExecutionSession._continue_root_result_handoff)
        banned = {"_finish_chat_continuation", "_finish_admitted", "chat", "resume_chat", "generate", "backward",
            "learn_experience", "_learn_experience_impl", "packed_online_step", "train"}
        attributes = {node.func.attr for node in calls(suffix) if isinstance(node.func, ast.Attribute)}
        self.assertFalse(attributes & banned)
        self.assertIn("save", attributes)
        self.assertIn("retire_unselected_publication", attributes)
        self.assertIn("retry_notification", attributes)
        self.assertIn("settle_finalization_publication", attributes)
        self.assertNotIn("read_json", {node.func.id for node in calls(suffix) if isinstance(node.func, ast.Name)})
        prefix = source(E.ConnectedExecutionSession._finish_admitted)
        self.assertEqual(sum(isinstance(node.func, ast.Attribute) and node.func.attr == "_finish_chat_continuation"
            for node in calls(prefix)), 1)
        self.assertFalse(any(isinstance(node.func, ast.Attribute) and node.func.attr == "save" for node in calls(prefix)))
        self.assertTrue(any(isinstance(node.func, ast.Attribute) and node.func.attr == "bind_result" for node in calls(prefix)))
        assembler = source(F.assemble_full_merge)
        observed = [node for node in ast.walk(assembler) if isinstance(node, ast.With)
            and any(isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name)
                and item.context_expr.func.id == "observe_standard_adoption_index" for item in node.items)]
        self.assertEqual(len(observed), 1)
        self.assertEqual(len(observed[0].body), 1)
        self.assertEqual(ast.unparse(observed[0].body[0]), "brain.save()")
        self.limits()
