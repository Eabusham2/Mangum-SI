"""Companion checkpoint eligibility without a learned runtime or device."""
import ast
from copy import deepcopy
from pathlib import Path
from unittest import TestCase

class CompanionInheritedResumeTests(TestCase):
    def test_only_an_exact_effect_free_resuspension_can_be_presented(self):
        path = Path(__file__).resolve().parents[2] / "engine" / "worker_lifecycle.py"
        source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        scope = {}
        selected = [node for node in source.body if getattr(node, "name", None) == "_effect_free_companion_resuspension"]
        exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
        eligible = scope.get("_effect_free_companion_resuspension", lambda *_args: False)
        saved = {"status": "suspended", "phase": "single-pass",
                 "frontier": {"phase": "native-text-token-boundary", "exactSupportedResume": True},
                 "presentation": {"actions": [], "inputReceipt": {}},
                 "worker": {"brainId": "parent", "turnId": "original", "actions": [], "inbox": {
                     "format": "omni-chat-observation-frontier", "version": 2, "brainId": "parent", "turnId": "original",
                     "expected": {}, "seen": [], "awaiting": [], "pending": [], "receipts": {}, "waitSeconds": 20}}}
        entry = {"status": "suspended", "ultraNativeResume": {"actionAliases": [], "effectOutbox": [],
                 "imaginationChoices": [], "imaginationIntents": []}}
        self.assertTrue(eligible(entry, saved))
        for field, value in (("expected", {"a": []}), ("awaiting", ["a"]), ("receipts", {"a": {}}), ("brainId", "different")):
            changed = deepcopy(saved)
            changed["worker"]["inbox"][field] = value
            self.assertFalse(eligible(entry, changed), field)
        for field in ("effectOutbox", "actionAliases", "imaginationChoices", "imaginationIntents"):
            self.assertFalse(eligible({**entry, "ultraNativeResume": {**entry["ultraNativeResume"], field: [{}]}}, saved), field)
        self.assertFalse(eligible({**entry, "status": "queued"}, saved))
        self.assertFalse(eligible(entry, {**saved, "phase": "selected-replay"}))
        self.assertFalse(eligible(entry, {**saved, "presentation": {"actions": [{"kind": "tool"}], "inputReceipt": {}}}))
