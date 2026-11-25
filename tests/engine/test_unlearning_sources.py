"""Source/token components only; no brain, training, provider or user data."""
from contextlib import nullcontext
import copy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

from omni_core.conversation_ledger import NeuralConversationLedger
from omni_core.tokenizer import ByteTokenizer
from omni_core.unlearning_sources import count_removed_tokens, native_source_page, tokenizer_fingerprint


def fixture():
    return SimpleNamespace(brain_id="native-source-component", tokenizer=ByteTokenizer(),
        parameter_checksum=Mock(return_value="a" * 64),
        resource_policy=SimpleNamespace(reserve_ram=lambda *_args: nullcontext()))


class TokenSourceComponentTests(unittest.TestCase):
    def test_removed_tokens_count_actual_removed_text_not_replacement_difference(self):
        brain = fixture()
        params = {"brainId": brain.brain_id, "requestId": "count-one", "blocks": [
            {"id": "one", "beforeText": "a", "afterText": "{cleaned by user request}"},
            {"id": "two", "beforeText": "é🧠\n", "afterText": ""}]}
        result = count_removed_tokens(brain, params)
        self.assertEqual(result["removedTokens"], 8)
        self.assertEqual(result["blocks"][0]["removedTokens"], 1)
        self.assertGreater(result["totalAfterTokens"], result["totalBeforeTokens"])
        self.assertEqual(result["tokenizerFingerprint"], tokenizer_fingerprint(brain.tokenizer))
        self.assertEqual(result["parameterChecksumBefore"], result["parameterChecksumAfter"])
        self.assertFalse(result["learningPerformed"])
        self.assertFalse(result["contextRetained"])
        self.assertEqual(count_removed_tokens(brain, params)["inputSha256"], result["inputSha256"])
        changed = copy.deepcopy(params)
        changed["blocks"][0]["id"] = "another"
        self.assertNotEqual(count_removed_tokens(brain, changed)["inputSha256"], result["inputSha256"])

    def test_token_accounting_rejects_duplicate_ids_invalid_unicode_foreign_owner_and_cancel(self):
        brain = fixture()
        params = {"brainId": brain.brain_id, "requestId": "count-one", "blocks": [
            {"id": "one", "beforeText": "a", "afterText": ""}]}
        for changed in ({**params, "brainId": "foreign"}, {**params, "prompt": "hidden"},
                        {**params, "blocks": [params["blocks"][0]] * 2},
                        {**params, "blocks": [{"id": "one", "beforeText": "\ud800", "afterText": ""}]}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                count_removed_tokens(brain, changed)
        with self.assertRaises(InterruptedError): count_removed_tokens(brain, params, cancelled=lambda: True)

    def test_token_count_parameter_change_or_admission_input_change_cannot_issue_receipt(self):
        brain = fixture()
        params = {"brainId": brain.brain_id, "requestId": "count-one", "blocks": [
            {"id": "one", "beforeText": "a", "afterText": ""}]}
        brain.parameter_checksum.side_effect = ["a" * 64, "b" * 64]
        with self.assertRaisesRegex(RuntimeError, "changed learned"):
            count_removed_tokens(brain, params)
        brain = fixture()
        def admit(*_args):
            params["blocks"][0]["beforeText"] = "changed-at-admission"
            return nullcontext()
        brain.resource_policy.reserve_ram = admit
        with self.assertRaisesRegex(RuntimeError, "inputs changed during admission"):
            count_removed_tokens(brain, params)

    def test_native_source_inventory_returns_actual_record_hashes_and_content_projection(self):
        brain = fixture()
        with tempfile.TemporaryDirectory(prefix="omni-native-source-component-") as directory:
            ledger = NeuralConversationLedger(Path(directory) / "fixture.sqlite3", brain.brain_id)
            try:
                ledger.append("message", [{"id": "m-one", "turn_id": "t-one", "role": "human", "content": "Aé🧠"}])
                ledger.append("trace", [{"id": "trace-one", "turnId": "t-one", "detail": "trace-only"}])
                ledger.append("message", [{"id": "m-two", "turn_id": "t-two", "role": "brain", "content": "later"}])
                brain.conversation = ledger
                params = {"brainId": brain.brain_id, "requestId": "sources-one", "limit": 2}
                page = native_source_page(brain, params)
                self.assertEqual([item["id"] for item in page["records"]], ["trace:trace-one", "message:m-two"])
                self.assertEqual(page["records"][-1]["text"], "later")
                self.assertEqual(page["records"][-1]["logicalId"], "message:m-two")
                self.assertEqual(page["head"]["sequence"], 3)
                older = native_source_page(brain, {**params, "beforeSequence": page["nextBeforeSequence"]})
                self.assertEqual(older["records"][0]["text"], "Aé🧠")
                raw = ledger.connection.execute("SELECT payload_json FROM entries WHERE entry_key='message:m-one'").fetchone()[0]
                self.assertEqual(older["records"][0]["sha256"], hashlib.sha256(raw.encode()).hexdigest())
                self.assertEqual(older["records"][0]["turnId"], "t-one")
                empty = native_source_page(brain, {**params, "beforeSequence": 1})
                self.assertEqual(empty["records"], [])
                self.assertIsNone(empty["nextBeforeSequence"])
            finally: ledger.close()


if __name__ == "__main__": unittest.main()
