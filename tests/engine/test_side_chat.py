import unittest
from contextlib import nullcontext
from types import SimpleNamespace

from omni_core.tokenizer import ByteTokenizer


class SideChatTests(unittest.TestCase):
    def test_inference_uses_copied_parent_context_without_archiving_or_learning_it(self):
        import torch
        from omni_core.side_chat import infer_side_turn
        from unittest.mock import Mock
        tokenizer = ByteTokenizer()
        decoder = Mock(training=True)
        def generate(prompt, **options):
            words = tokenizer.decode(prompt[0].tolist())
            self.assertIn("Side question", words)
            self.assertIn("INHERITED", words)
            self.assertNotIn("activity_callback", options)
            return torch.cat((prompt, torch.tensor([tokenizer.encode("Side answer")])), dim=1), []
        decoder.generate.side_effect = generate
        brain = SimpleNamespace(brain_id="sidechat-01234567-0123-0123-0123-0123456789ab", tokenizer=tokenizer,
            config=SimpleNamespace(max_seq_len=256, temperature=0.5, top_k=10),
            resource_policy=SimpleNamespace(reserve_ram=lambda *_args: nullcontext()), decoder=decoder,
            device="cpu", recent_token_context=tokenizer.encode("INHERITED"), memory=SimpleNamespace(vector_for_text=lambda _text: None),
            _idea_model_vector=lambda value: value, chat=Mock(), learn_experience=Mock(), save=Mock())
        result = infer_side_turn(brain, [], "fresh-side-turn", "Side question", lambda: False)
        self.assertEqual(result["text"], "Side answer")
        self.assertEqual(result["retained"][0]["id"], "fresh-side-turn")
        self.assertEqual(result["inheritedRemaining"], len(tokenizer.encode("INHERITED")))
        self.assertNotIn("INHERITED", tokenizer.decode(result["retained"][0]["tokens"]))
        brain.chat.assert_not_called()
        brain.learn_experience.assert_not_called()
        brain.save.assert_not_called()
        self.assertEqual(tokenizer.decode(brain.recent_token_context), "INHERITED")

    def test_retired_parent_tokens_do_not_reappear_when_side_turns_roll_out(self):
        import torch
        from omni_core.side_chat import infer_side_turn
        from unittest.mock import Mock
        tokenizer = ByteTokenizer(); seen = []
        decoder = Mock(training=False)
        def generate(prompt, **options):
            seen.append(tokenizer.decode(prompt[0].tolist()))
            return torch.cat((prompt, torch.tensor([tokenizer.encode("answer words")])), dim=1), []
        decoder.generate.side_effect = generate
        parent = tokenizer.encode("PARENT-OLDEST " + "x" * 21 + " PARENT-LATEST")
        brain = SimpleNamespace(brain_id="sidechat-01234567-0123-0123-0123-0123456789ab", tokenizer=tokenizer,
            config=SimpleNamespace(max_seq_len=54, temperature=0.5, top_k=10),
            resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext()), decoder=decoder,
            device="cpu", recent_token_context=parent, memory=SimpleNamespace(vector_for_text=lambda _: None), _idea_model_vector=lambda value: value)
        first = infer_side_turn(brain, [], "first", "First question", lambda: False)
        self.assertNotIn("PARENT-OLDEST", seen[0])
        self.assertIn("PARENT-LATEST", seen[0])
        self.assertLess(first["inheritedRemaining"], len(parent))
        second = infer_side_turn(brain, first["retained"], "second", "Second question", lambda: False,
            inherited_remaining=first["inheritedRemaining"])
        third = infer_side_turn(brain, second["retained"], "third", "Short?", lambda: False,
            inherited_remaining=second["inheritedRemaining"])
        self.assertNotIn("PARENT-LATEST", seen[2]); self.assertEqual(third["inheritedRemaining"], 0)

    def test_rollover_keeps_exact_whole_turns_and_rejects_oversized_new_input(self):
        from omni_core.side_chat import finished_turn, plan_turn
        tokenizer = ByteTokenizer()
        first = finished_turn(tokenizer, "first", "Old question", "Old reply")
        second = finished_turn(tokenizer, "second", "New question", "New reply")
        active, prompt, budget = plan_turn(tokenizer, [first, second], "next?", 54)
        self.assertEqual([row["id"] for row in active], ["second"])
        self.assertEqual(prompt, [tokenizer.bos_id, *second["tokens"], tokenizer.human_id,
            *tokenizer.encode("next?"), tokenizer.brain_id])
        self.assertGreaterEqual(budget, 1)
        with self.assertRaisesRegex(ValueError, "without truncation"):
            plan_turn(tokenizer, [], "x" * 100, 54)

    def test_seal_learns_only_retired_messages_and_retains_live_context_once(self):
        from omni_core.side_chat import finished_turn, seal_side_chat
        tokenizer = ByteTokenizer()
        calls = []
        def learn(text, **fields): calls.append((text, fields["source"], fields["steps"]))
        brain = SimpleNamespace(brain_id="sidechat-01234567-0123-0123-0123-0123456789ab", tokenizer=tokenizer,
            config=SimpleNamespace(max_seq_len=256), decoder=SimpleNamespace(), learn_experience=learn,
            _sync_recent_dialogue_counts=lambda: None, save=lambda: calls.append("save"))
        rows = [{"id": "old", "input": "The question that aged out", "output": "The evicted answer"},
            {"id": "live", "input": "Still active?", "output": "Yes."}]
        live = [finished_turn(tokenizer, "live", rows[-1]["input"], rows[-1]["output"])]
        receipt = seal_side_chat(brain, rows, live, lambda: False)
        self.assertEqual(receipt, seal_side_chat(brain, rows, live, lambda: False))
        self.assertEqual(brain.recent_token_context, live[0]["tokens"])
        self.assertEqual(calls, [("The question that aged out", "side-chat-merge", 0),
            ("The evicted answer", "side-chat-merge", 0), "save"])
