"""Closed media-cursor DATA only: no brain, Source, Root or engine import.

Extract the production parser/hash bodies and their actual pure JSON digest
helpers. Only the two local digest imports are resolved in this namespace to
avoid omni_core.__init__ importing the neural runtime. These records do not
constitute saved brains, live permissions or selected publication receipts.
"""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import unittest


DIRECTORY = Path(__file__).resolve().parents[2] / "engine" / "omni_core"


def parser_bodies():
    namespace = {"hashlib": hashlib, "json": json, "math": math}
    for filename, names in (
        ("ultra_inherited_imagination_files.py", {"canonical", "digest"}),
        ("ultra_inherited_imagination_observation.py", {
            "validate_inherited_media_cursor", "inherited_media_cursor_sha256"}),
    ):
        path = DIRECTORY / filename
        tree = ast.parse(path.read_text(), filename=str(path))
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in functions} == names
        imports = 0
        for function in functions:
            for node in list(function.body):
                if isinstance(node, ast.ImportFrom):
                    assert node.level == 1 and node.module == "ultra_inherited_imagination_files"
                    assert [(alias.name, alias.asname) for alias in node.names] == [("digest", None)]
                    function.body.remove(node)
                    imports += 1
        assert imports == (2 if filename.endswith("observation.py") else 0)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["validate_inherited_media_cursor"], namespace["inherited_media_cursor_sha256"]


VALIDATE, DIGEST = parser_bodies()


def cursor_data():
    return {
        "format": "omni-inherited-artifact-media-window", "version": 1, "recordOrdinal": 1,
        **{key: "a" * 64 for key in ("evidenceId", "evidenceSha256", "participantSha256",
            "contentSha256", "decoderConfigSha256")},
        "executionId": "data-only-execution", "sourceBrainId": "data-only-brain",
        "sourceActionId": "data-only-action", "rootActionId": "data-only-root-action",
        "streams": {"primary": {
            "kind": "audio", "contentSha256": "a" * 64, "unit": "samples", "windowSize": 256,
            "stepsPerWindow": 3, "targetShape": [32], "decodedPrefixSha256": "b" * 64,
            "windows": 2, "processedUnits": 384, "tailUnits": 128,
            "lossSum": 4.8, "lossCount": 6, "initialLoss": 0.9, "finalLoss": 0.7,
            "sensorySum": [1.25, -1.0], "sensoryAssemblyIds": ["data-a", "data-b"],
            "visionContrastive": None, "primaryResult": None,
        }},
        "observedMedia": {"windows": 2, "sum": [1.25, -1.0]}, "result": None,
    }


class InheritedMediaCursorDataTests(unittest.TestCase):
    def test_partial_primary_prefix_is_closed_data_with_stable_checksum(self):
        value = cursor_data()
        self.assertIs(VALIDATE(value), value)
        self.assertEqual(DIGEST(value), DIGEST(copy.deepcopy(value)))
        changed = copy.deepcopy(value)
        changed["sourceActionId"] += "-other"
        self.assertNotEqual(DIGEST(value), DIGEST(changed))

    def test_invalid_or_inconsistent_completed_prefix_is_rejected(self):
        for field, replacement in (("windows", True), ("processedUnits", 256),
            ("tailUnits", 0), ("lossCount", 5), ("sensoryAssemblyIds", ["one"]),
            ("decodedPrefixSha256", "not-a-digest"), ("lossSum", float("nan"))):
            with self.subTest(field=field):
                value = cursor_data()
                value["streams"]["primary"][field] = replacement
                with self.assertRaises(ValueError): VALIDATE(value)

    def test_embedded_audio_requires_the_completed_original_video_stage(self):
        value = cursor_data()
        audio = copy.deepcopy(value["streams"]["primary"])
        audio["contentSha256"] += ":embedded-audio"
        value["streams"]["embedded-audio"] = audio
        with self.assertRaises(ValueError): VALIDATE(value)
        video = value["streams"]["primary"]
        video.update(kind="video", unit="frames", windowSize=8, processedUnits=12, tailUnits=4)
        with self.assertRaises(ValueError): VALIDATE(value)
        video["primaryResult"] = {"trained": True, "windows": 2, "primarySteps": 6,
            "coverage": {"complete": True}}
        self.assertIs(VALIDATE(value), value)
        audio["contentSha256"] = "c" * 64 + ":embedded-audio"
        with self.assertRaises(ValueError): VALIDATE(value)

    def test_complete_result_cannot_precede_complete_primary_stage(self):
        value = cursor_data()
        value["result"] = {"trained": True, "coverage": {"complete": True}}
        with self.assertRaises(ValueError): VALIDATE(value)
        value["streams"]["primary"]["primaryResult"] = {
            "trained": True, "windows": 2, "primarySteps": 6, "coverage": {"complete": True}}
        self.assertIs(VALIDATE(value), value)

    def test_unknown_fields_or_observation_double_count_are_rejected(self):
        value = cursor_data()
        value["selected"] = True
        with self.assertRaises(ValueError): VALIDATE(value)
        del value["selected"]
        value["observedMedia"]["windows"] = 4
        with self.assertRaises(ValueError): VALIDATE(value)


if __name__ == "__main__": unittest.main()
