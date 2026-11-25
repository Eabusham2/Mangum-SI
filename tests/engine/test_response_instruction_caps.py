"""Actual production parser/budget bodies; stdlib only, no neural imports.

Compile only these two self-contained methods from the actual source AST.
There is no Brain/decoder, tokenizer substitute, sampler, training or quota
simulation here. These tests qualify instruction arithmetic, not generation.
"""
import ast
import hashlib
import math
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple
import unittest


SOURCE = Path(__file__).resolve().parents[2] / "engine/omni_core/brain.py"
tree = ast.parse(SOURCE.read_text())
brain = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
names = {"_explicit_response_length_constraint", "_response_generation_budget"}
methods = [node for node in brain.body if isinstance(node, ast.FunctionDef) and node.name in names]
if len(methods) != 2:
    raise RuntimeError("Actual production response-instruction method inventory changed")
for method in methods:
    method.decorator_list = []
namespace = dict(re=re, hashlib=hashlib, math=math, Any=Any, Dict=Dict, Optional=Optional, Tuple=Tuple)
exec(compile(ast.Module(body=methods, type_ignores=[]), str(SOURCE), "exec"), namespace)
parse = namespace["_explicit_response_length_constraint"]
budget = namespace["_response_generation_budget"]


class ResponseInstructionCapsCases(unittest.TestCase):
    def test_format_and_content_requests_are_not_literal_or_length_caps(self):
        for prompt in (
            "Answer with examples.",
            "Answer with a detailed explanation.",
            "Respond using Markdown.",
            "Reply with citations.",
            "Answer only with valid JSON.",
            "Reply only with JSON.",
            "Respond only with the Python code.",
            "Reply only with Python.",
            "Reply with only a summary.",
            "Reply with only remembered.",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(parse(prompt))
                # This branch must not even need a tokenizer: no literal
                # string was requested and no numeric cap was supplied.
                owner = SimpleNamespace(_explicit_response_length_constraint=parse)
                resolved, trace = budget(owner, prompt, cognitive_demand=1, caller_limit=None)
                self.assertIsNone(resolved)
                self.assertEqual(trace["source"], "natural-completion-resource-guarded")

    def test_explicit_counts_above_4096_keep_the_requested_value(self):
        for prompt, count in (("Reply in 5000 tokens.", 5000), ("Answer in at most 20000 words.", 20000)):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse(prompt)["count"], count)

    def test_clear_literals_and_existing_referential_exclusions_remain(self):
        for prompt, value in (
            ("Reply with only the word remembered.", "remembered"),
            ("Reply only with ORCHID-7421.", "ORCHID-7421"),
            ('Reply with "hello world".', "hello world"),
            ("Answer using the phrase hello world.", "hello world"),
            ("Reply with `v1.2`.", "v1.2"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse(prompt)["literal"], value)
        for prompt in ("Reply only with the code.", "Reply only with it.", "Do not answer in two words."):
            with self.subTest(prompt=prompt): self.assertIsNone(parse(prompt))

    def test_real_count_arithmetic_and_explicit_caller_limit_are_retained(self):
        owner = SimpleNamespace(_explicit_response_length_constraint=parse)
        requested, trace = budget(owner, "Answer in at most 20000 words.", cognitive_demand=0, caller_limit=None)
        self.assertEqual(requested, 80002)
        self.assertEqual(trace["explicitConstraint"]["count"], 20000)
        limited, _trace = budget(owner, "Answer with examples.", cognitive_demand=0, caller_limit=900)
        self.assertEqual(limited, 900)

    def test_character_limits_use_the_actual_integer_budget_branch(self):
        owner = SimpleNamespace(_explicit_response_length_constraint=parse)
        requested, trace = budget(owner, "Answer in 10001 characters.", cognitive_demand=1, caller_limit=None)
        self.assertEqual(requested, 5003)
        self.assertEqual(trace["explicitConstraint"]["count"], 10001)

    def test_unsafe_integer_counts_refuse_instead_of_silently_shrinking(self):
        with self.assertRaisesRegex(ValueError, "exact integer accounting"):
            parse("Reply in 9007199254740992 tokens.")


if __name__ == "__main__": unittest.main()
