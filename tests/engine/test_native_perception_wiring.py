"""Exact-source joins and tiny tensor DATA, no brain or neural generation."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "engine/omni_core"


class NativePerceptionWiringCases(unittest.TestCase):
    def test_generated_video_feedback_uses_real_tail_frames_and_live_sequence_path(self):
        tree = ast.parse((CORE / "ultra_inherited_imagination_observation.py").read_text())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        helper = copy.deepcopy(functions["_artifact_video_windows"])
        scope = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), "actual-artifact-window-helper", "exec"), scope)
        padded = torch.tensor([.1, .8, .8]).reshape(1, 1, 3, 1, 1)
        closed = []
        def windows(_path):
            try: yield padded, 2
            finally: closed.append(True)
        owner = SimpleNamespace(_iter_video_windows=windows)
        receipt = {"decodedWindows": 0, "sourceFrames": 0}
        result = list(scope["_artifact_video_windows"](owner, SimpleNamespace(ensure_path=lambda: "inert-source"), receipt))
        self.assertEqual(result[0][0].shape[2], 2)
        torch.testing.assert_close(result[0][0].flatten(), torch.tensor([.1, .8]))
        self.assertEqual(result[0][1], 2.); self.assertEqual(receipt, {"decodedWindows": 1, "sourceFrames": 2})
        self.assertEqual(closed, [True])
        body = functions["perceive_artifact"]
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_artifact_video_windows" for node in ast.walk(body)))
        perceive = next(node for node in ast.walk(body) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "perceive_native")
        self.assertEqual(ast.unparse(next(value.value for value in perceive.keywords if value.arg == "live_sequence")), "modality == 'video'")

    def test_all_native_media_dependencies_are_part_of_both_exact_execution_seals(self):
        required = {"native_live_audio.py", "native_task_media.py", "mcp_sampling_media.py", "speech_training.py"}
        tree = ast.parse((CORE / "ultra_execution_compatibility.py").read_text())
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ULTRA_EXECUTION_SOURCES" for target in node.targets))
        self.assertTrue(required <= set(ast.literal_eval(assignment.value)))
        tree = ast.parse((CORE / "execution_compatibility.py").read_text())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "source_names" for target in node.targets):
                names.update(ast.literal_eval(node.value))
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "source_names":
                names.update(ast.literal_eval(node.value))
        self.assertTrue(required <= names)

    def test_live_audio_caller_consumes_whole_native_embedding_and_coverage_not_a_first_window(self):
        tree = ast.parse((CORE / "brain.py").read_text())
        brain = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AdaptiveBrain")
        integrate = next(node for node in brain.body if isinstance(node, ast.FunctionDef) and node.name == "_integrate_live_packet")
        self.assertIn("perceive_live_audio(self, payload, normalized_mime, packet_settings, cancelled=cancelled)", ast.unparse(integrate))
        self.assertNotIn("self._live_audio_tensor(", ast.unparse(integrate))


if __name__ == "__main__": unittest.main()
