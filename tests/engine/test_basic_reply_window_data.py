"""Pure source-window DATA checks, not a Brain/decoder or learning fixture.

Compile only the actual four string/generator helpers and read the tokenizer's
literal role IDs. No neural modules, native libraries or source issuers run.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
NAMES = {"_utf8_chunks", "_utf8_tail", "_exact_reply_windows", "_single_reply_window"}
TREE = ast.parse((ROOT / "engine/omni_core/basic_experience_learning.py").read_text())
NODES = [node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name in NAMES]
if {node.name for node in NODES} != NAMES:
    raise RuntimeError("Basic reply DATA fixture is missing an actual source helper")
SCOPE = {}
exec(compile(ast.Module(body=NODES, type_ignores=[]), "basic-exact-reply-data", "exec"), SCOPE)
TOKEN_IDS = {}
for node in ast.walk(ast.parse((ROOT / "engine/omni_core/tokenizer.py").read_text())):
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        name = node.targets[0].id
        if name in {"bos_id", "eos_id", "human_id", "brain_id", "byte_offset"} and isinstance(node.value, ast.Constant):
            TOKEN_IDS[name] = node.value.value
TOKENIZER = SimpleNamespace(**TOKEN_IDS)


class BasicReplyWindowData(unittest.TestCase):
    def test_exact_windows_preserve_all_utf8_targets_and_single_eos(self):
        human = "context Ω 🌍 " * 90
        response = "aé🧠\n" * 600
        expected = [byte + TOKENIZER.byte_offset for byte in response.encode("utf-8")] + [TOKENIZER.eos_id]
        for limit in (8, 31, 64, 2048):
            observed, previous, count = [], None, 0
            for ids, start, targets in SCOPE["_exact_reply_windows"](TOKENIZER, human, response, limit):
                self.assertLessEqual(len(ids), limit)
                self.assertEqual(targets, len(ids) - start)
                self.assertEqual(ids[:2], [TOKENIZER.bos_id, TOKENIZER.human_id])
                self.assertEqual(ids[start - (2 if previous is not None else 1)], TOKENIZER.brain_id)
                if previous is not None:
                    self.assertEqual(ids[start - 1], previous)
                selected = ids[start:]
                observed.extend(selected)
                previous = selected[-1]
                count += 1
            self.assertGreater(count, 1)
            self.assertEqual(observed, expected)
            self.assertEqual(observed.count(TOKENIZER.eos_id), 1)

    def test_nonexact_windows_match_existing_suffix_and_mask_policy(self):
        for human, response in (("hi", "ok"), ("人" * 100, "réponse 🧠" * 300)):
            human_bytes, response_bytes = human.encode("utf-8"), response.encode("utf-8")
            for limit in (8, 31, 64):
                actual = list(SCOPE["_single_reply_window"](TOKENIZER, human, response, limit, len(human_bytes), len(response_bytes)))
                targets = response_bytes
                context = human_bytes
                if len(context) + len(targets) + 4 > limit:
                    targets = targets[-max(1, limit // 2):]
                    if len(targets) + 5 > limit:
                        targets = targets[-(limit - 5):]
                    context = context[-max(1, limit - len(targets) - 4):]
                ids = [TOKENIZER.bos_id, TOKENIZER.human_id, *[byte + TOKENIZER.byte_offset for byte in context],
                    TOKENIZER.brain_id, *[byte + TOKENIZER.byte_offset for byte in targets], TOKENIZER.eos_id]
                self.assertEqual(actual, [(ids, 3 + len(context), len(targets) + 1)])
                self.assertLessEqual(len(ids), limit)


if __name__ == "__main__":
    unittest.main()
