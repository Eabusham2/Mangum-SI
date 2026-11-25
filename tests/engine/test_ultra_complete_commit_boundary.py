"""DRAFT constructor/serialized-DATA negatives for the Complete-state seam.

No authentic Source/Brain/native Complete owner is constructed or forged.
These controls cannot qualify a positive commit, retained serialization scope,
UNKNOWN recovery, component cleanup, durability, or an actual media forward.
All old successful FILE/Save-body cohorts remain separate and parked.
"""
import unittest

from omni_core.ultra_complete_commit import (
    UltraCompletePublicationDisposition,
    UltraCompletePublicationPending,
    UltraCompletePublicationState,
    require_complete_publication_disposition,
)


class CompleteCommitBoundaryTests(unittest.TestCase):
    def test_state_constructor_refuses_nonissuer_before_owner_dependencies(self):
        with self.assertRaisesRegex(TypeError, "real writer issuer"):
            UltraCompletePublicationState(object(), object(), group=None,
                scopes=None, early_sources=None, clock=None, paused_before=True,
                parent=None, metadata=None, pending=None, memory=None,
                live_clocks=None, register=None, last_receipt=None)

    def test_disposition_constructor_refuses_nonissuer(self):
        with self.assertRaisesRegex(TypeError, "real preallocated state"):
            UltraCompletePublicationDisposition(object(), None)

    def test_serialized_commit_flags_cannot_issue_global_or_settled_fate(self):
        shaped = {"outcome": "selected", "global_root": True, "settled": True, "durable": True,
            "parent": {"format": "omni-ultra-complete-brain-state"},
            "caller_notification": "acknowledged"}
        for root_required, settled_required in ((True, True), (False, False)):
            with self.subTest(global_root=root_required, settled=settled_required):
                with self.assertRaisesRegex(ValueError, "actual component issuer"):
                    require_complete_publication_disposition(shaped, object(),
                        global_root=root_required, settled=settled_required)

    def test_pending_error_cannot_promote_a_shaped_state(self):
        with self.assertRaisesRegex(ValueError, "actual writer state"):
            UltraCompletePublicationPending({"owner": object(), "settled": False})

    def test_requirement_arguments_are_only_literal_predicates(self):
        for requirements in ({"global_root": "yes"}, {"settled": 1}, {"durable": "yes"}):
            with self.subTest(requirements=requirements):
                with self.assertRaisesRegex(TypeError, "explicit predicates"):
                    require_complete_publication_disposition({}, object(), **requirements)


if __name__ == "__main__":
    unittest.main()
