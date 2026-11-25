"""Dependency recipe/isolation tests: no model, tensor, vendor SDK or hardware."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("omni_sdk_setup", ROOT / "engine/setup_accelerator_sdk.py")
SDK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SDK)


class AcceleratorSdkSetupTests(unittest.TestCase):
    def test_recipes_keep_npu_tpu_workers_and_tpu_license_boundary(self):
        self.assertEqual(SDK.load_recipe("npu")[0]["role"], "engine-worker")
        self.assertEqual(SDK.load_recipe("tpu")[0]["role"], "engine-worker")
        self.assertFalse(SDK.load_recipe("tpu")[0]["publicEnvironmentRedistributable"])

    def test_existing_python_and_pip_overrides_are_not_injected(self):
        with patch.dict(os.environ, {"PYTHONPATH": "/bad", "PYTHONHOME": "/bad", "VIRTUAL_ENV": "/bad",
                                    "PIP_EXTRA_INDEX_URL": "https://bad.invalid", "TORCH_NPU_FALLBACK_CPU_DISABLE": "0"}):
            env = SDK.clean_environment()
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertNotIn("PIP_EXTRA_INDEX_URL", env)
        self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)
        self.assertEqual(env["TORCH_NPU_FALLBACK_CPU_DISABLE"], "0")

    def test_sdk_replaces_only_torch_requirement_not_learning_design(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "requirements.txt").write_text("# pinned\ntorch==2.10.0; sys_platform != 'darwin'\nnumpy==2.2.6\nsafetensors==0.8.0\n")
            self.assertEqual(SDK.engine_requirements(root), ["numpy==2.2.6", "safetensors==0.8.0"])

    def test_unsupported_target_fails_before_creating_any_environment(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(SDK.sys, "platform", "darwin"):
            root = Path(temporary) / "not-created"
            with self.assertRaisesRegex(RuntimeError, "unsupported"):
                SDK.prepare("npu", root, ROOT / "engine")
            self.assertFalse(root.exists())

    def test_install_failure_removes_only_new_owned_environment(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            retained = root / "existing-runtime"
            retained.mkdir()
            (retained / "keep").write_text("untouched")
            with patch.object(SDK, "check_target", return_value="linux-x64"), \
                    patch.object(SDK.venv.EnvBuilder, "create", side_effect=RuntimeError("fixture install failure")):
                with self.assertRaisesRegex(RuntimeError, "fixture install failure"):
                    SDK.prepare("tpu", root, ROOT / "engine")
            self.assertEqual(list(root.iterdir()), [retained])
            self.assertEqual((retained / "keep").read_text(), "untouched")

    def test_portable_tpu_refuses_vendor_payload_before_install(self):
        with tempfile.TemporaryDirectory() as temporary, patch.object(SDK, "check_target", return_value="linux-x64"):
            root = Path(temporary) / "not-created"
            with self.assertRaisesRegex(RuntimeError, "redistribution review"):
                SDK.prepare("tpu", root, ROOT / "engine", Path("/fixture/python"))
            self.assertFalse(root.exists())

    def test_portable_media_wrapper_kept_without_conveying_wheel_ffmpeg(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "lib/python3.11/site-packages/imageio_ffmpeg/binaries"
            directory.mkdir(parents=True)
            executable = directory / "ffmpeg-linux-x86_64"
            executable.write_bytes(b"not an executable, test fixture only")
            source = directory / "ffmpeg.py"
            source.write_text("# retain wrapper source")
            SDK.strip_separately_licensed_media_executable(root)
            self.assertFalse(executable.exists())
            self.assertTrue(source.exists())


if __name__ == "__main__":
    unittest.main()
