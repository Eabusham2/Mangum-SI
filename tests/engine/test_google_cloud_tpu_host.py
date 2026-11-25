"""Cloud host add-on contracts only: no gcloud, network, SDK, app or brain."""
from __future__ import annotations

import base64
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("omni_google_cloud_tpu_host", ROOT / "scripts/google-cloud-tpu-host.py")
CLOUD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = CLOUD
SPEC.loader.exec_module(CLOUD)


class GoogleCloudTpuHostTests(unittest.TestCase):
    def config(self, **patches):
        return CLOUD.HostConfig(**{"project": "my-project", "zone": "us-central1-a", "instance": "my-tpu-host",
                                  "state_dir": "/home/omni/private-host", "remote_app": "/opt/Omni Studio/omni-agi-studio", **patches})

    def arguments(self, **patches):
        values = {"--project": "my-project", "--zone": "us-central1-a", "--instance": "my-tpu-host",
                  "--state-dir": "/home/omni/private-host", "--remote-app": "/opt/omni-agi-studio", **patches}
        return [argument for key, value in values.items() for argument in ([key] if value is True else [key, str(value)])]

    def test_default_is_a_pure_plan_with_no_cloud_process_or_secret(self):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(CLOUD.main(self.arguments(), runner=lambda *_args, **_kwargs: self.fail("cloud executed")), 0)
        result = json.loads(output.getvalue())
        self.assertFalse(result["apply"])
        self.assertFalse(result["resourceCreation"])
        self.assertFalse(result["firewallChanges"])
        self.assertFalse(result["rccControlsChanged"])
        self.assertEqual(result["endpoint"], "http://127.0.0.1:7820")
        self.assertIn("--tunnel-through-iap", result["command"])
        self.assertNotIn("base64", output.getvalue())

    def test_invalid_identifiers_ports_and_remote_roots_are_rejected(self):
        for change in ({"project": "--evil"}, {"zone": "us;echo leak"}, {"instance": "vm --flag"},
                       {"user": "a;whoami"}, {"remote_port": 80}, {"local_port": True},
                       {"state_dir": "/"}, {"state_dir": "/home/../etc/host"}, {"remote_app": "/opt/app\nargument"}):
            with self.subTest(change=change), self.assertRaises(CLOUD.CloudTpuHostError):
                self.config(**change)

    def test_tunnel_is_loopback_only_and_never_provisions_resources(self):
        command = CLOUD.command_for(self.config(local_port=8001, remote_port=8002), "tunnel")
        self.assertEqual(command[:3], ["gcloud", "compute", "ssh"])
        self.assertIn("127.0.0.1:8001:127.0.0.1:8002", command)
        self.assertIn("ExitOnForwardFailure=yes", command)
        self.assertNotIn("0.0.0.0", " ".join(command))
        for action in ("inspect", "prepare", "serve", "token", "tunnel"):
            operation = CLOUD.command_for(self.config(), action)
            for prohibited in ("create", "delete", "resize", "firewall-rules", "--no-sandbox"):
                self.assertNotIn(prohibited, operation)

    def test_paths_are_data_not_remote_shell_source(self):
        app = "/opt/Omni's app; $(touch ignored)/studio"
        command = CLOUD.command_for(self.config(remote_app=app), "prepare")
        remote = next(part.removeprefix("--command=") for part in command if part.startswith("--command="))
        argv = shlex.split(remote)
        self.assertEqual(argv[:2], ["python3", "-c"])
        payload = json.loads(base64.b64decode(argv[3]))
        self.assertEqual(payload["remoteApp"], app)
        self.assertNotIn(app, argv[2])
        source = base64.b64decode(argv[2].split("base64.b64decode(", 1)[1].split(")", 1)[0].strip("'"))
        self.assertIn(b'OMNI_ACCELERATOR_SDK_BACKEND="tpu"', source)
        self.assertNotIn(b"torch_xla", source)
        compile(source, "<cloud-host-fixture>", "exec")

    def test_remote_metadata_inspection_does_not_import_torch_or_run_brains(self):
        with patch.object(sys, "platform", "linux"), patch.object(os, "geteuid", return_value=12345):
            result = CLOUD._remote_main({"action": "inspect"})
        self.assertFalse(result["hardwareExecutionVerified"])
        self.assertFalse(result["brainLoaded"])

    def test_root_remote_account_is_refused_before_state_creation(self):
        with patch.object(sys, "platform", "linux"), patch.object(os, "geteuid", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "non-root"):
                CLOUD._remote_main({"action": "prepare", "stateDir": "/never-created/host"})

    @unittest.skipIf(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, "POSIX private token fixture")
    def test_preparation_is_private_idempotent_and_never_starts_application(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            app = root / "omni-agi-studio"
            app.write_bytes(b"inert app fixture")
            app.chmod(0o700)
            payload = {"action": "prepare", "stateDir": str(root / "host"), "remoteApp": str(app)}
            with patch.object(sys, "platform", "linux"), patch.object(os, "execve", side_effect=AssertionError("app started")):
                first = CLOUD._remote_main(payload)
                token = (root / "host/token").read_bytes()
                second = CLOUD._remote_main(payload)
            self.assertEqual(first, second)
            self.assertNotIn(token.decode(), json.dumps(first))
            self.assertEqual((root / "host/token").read_bytes(), token)
            self.assertEqual(stat.S_IMODE((root / "host/token").stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE((root / "host").stat().st_mode), 0o700)

    @unittest.skipIf(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, "POSIX private token fixture")
    def test_remote_token_links_public_directories_and_nonprivate_token_are_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            root.chmod(0o700)
            outside = root / "secret"
            outside.write_text("a" * 64)
            outside.chmod(0o600)
            host = root / "host"
            host.mkdir(mode=0o700)
            (host / "token").symlink_to(outside)
            with patch.object(sys, "platform", "linux"), self.assertRaises(OSError):
                CLOUD._remote_main({"action": "token", "stateDir": str(host)})
            (host / "token").unlink()
            (host / "token").write_text("a" * 64)
            (host / "token").chmod(0o644)
            with patch.object(sys, "platform", "linux"), self.assertRaisesRegex(RuntimeError, "private"):
                CLOUD._remote_main({"action": "token", "stateDir": str(host)})
            (host / "token").chmod(0o600)
            host.chmod(0o755)
            with patch.object(sys, "platform", "linux"), self.assertRaisesRegex(RuntimeError, "private"):
                CLOUD._remote_main({"action": "token", "stateDir": str(host)})

    @unittest.skipIf(os.name == "nt" or not hasattr(os, "geteuid") or os.geteuid() == 0, "POSIX private token fixture")
    def test_serve_reuses_same_app_and_explicit_tpu_worker_without_cpu_or_sandbox_bypass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            app = root / "omni"
            app.write_bytes(b"inert fixture")
            app.chmod(0o700)
            payload = {"action": "prepare", "stateDir": str(root / "host"), "remoteApp": str(app), "remotePort": 7820, "virtualDisplay": True}
            with patch.object(sys, "platform", "linux"):
                CLOUD._remote_main(payload)
                with patch.dict(os.environ, {}, clear=True), patch("shutil.which", return_value="/usr/bin/xvfb-run"), patch.object(os, "execve") as execute:
                    CLOUD._remote_main({**payload, "action": "serve"})
            executable, arguments, environment = execute.call_args.args
            self.assertEqual(executable, "/usr/bin/xvfb-run")
            self.assertEqual(arguments, [executable, "-a", str(app)])
            self.assertEqual(environment["OMNI_ACCELERATOR_SDK_BACKEND"], "tpu")
            self.assertEqual(environment["OMNI_REMOTE_HOST"], "1")
            self.assertEqual(environment["OMNI_REMOTE_HOST_TOKEN_FILE"], str(root / "host/token"))
            self.assertNotIn("--no-sandbox", arguments)

    @unittest.skipIf(os.name == "nt", "POSIX private token fixture")
    def test_token_export_is_exclusive_private_and_never_prints_credential(self):
        token = b"a" * 64
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            root.chmod(0o700)
            output = root / "token"
            messages = io.StringIO()
            with redirect_stdout(messages):
                status = CLOUD.main(self.arguments(**{"--action": "token", "--apply": True, "--token-output": output}), runner=lambda *_args, **_kwargs: token)
            self.assertEqual(status, 0)
            self.assertEqual(output.read_bytes(), token)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o600)
            self.assertNotIn(token.decode(), messages.getvalue())
            with self.assertRaises(FileExistsError):
                CLOUD.save_private_token(str(output), b"b" * 64)
            self.assertEqual(output.read_bytes(), token)

    def test_runner_failure_does_not_echo_private_process_output(self):
        output, error = io.StringIO(), io.StringIO()
        def denied(*_args, **_kwargs):
            raise OSError("PRIVATE_TOKEN_MUST_NOT_LEAK")
        with redirect_stdout(output), redirect_stderr(error):
            self.assertEqual(CLOUD.main(self.arguments(**{"--apply": True}), runner=denied), 1)
        self.assertNotIn("PRIVATE_TOKEN_MUST_NOT_LEAK", output.getvalue() + error.getvalue())

    def test_token_action_requires_private_output_even_for_plan(self):
        error = io.StringIO()
        with redirect_stderr(error):
            self.assertEqual(CLOUD.main(self.arguments(**{"--action": "token"}), runner=lambda *_a, **_k: self.fail("cloud executed")), 1)
        self.assertIn("--token-output", error.getvalue())

    @unittest.skipIf(os.name == "nt", "POSIX process-group cancellation")
    def test_cancellation_targets_only_the_owned_gcloud_process_group(self):
        with patch.object(CLOUD.subprocess, "Popen") as launch, patch.object(os, "killpg") as kill:
            process = launch.return_value
            process.pid = 34567
            process.communicate.side_effect = KeyboardInterrupt
            process.poll.return_value = None
            with self.assertRaises(KeyboardInterrupt):
                CLOUD.run_command(["gcloud", "compute", "ssh", "fixture"])
            kill.assert_called_once_with(34567, CLOUD.signal.SIGTERM)
            self.assertFalse(launch.call_args.kwargs["shell"])
            self.assertTrue(launch.call_args.kwargs["start_new_session"])
            process.wait.assert_called_once_with(timeout=3)

    @unittest.skipIf(os.name == "nt", "POSIX process-group cancellation")
    def test_timeout_escalates_only_the_same_owned_process_group(self):
        with patch.object(CLOUD.subprocess, "Popen") as launch, patch.object(os, "killpg") as kill:
            process = launch.return_value
            process.pid = 34567
            process.communicate.side_effect = subprocess.TimeoutExpired("gcloud", 60)
            process.poll.return_value = None
            process.wait.side_effect = [subprocess.TimeoutExpired("gcloud", 3), 0]
            with self.assertRaises(subprocess.TimeoutExpired):
                CLOUD.run_command(["gcloud", "compute", "ssh", "fixture"])
            self.assertEqual(kill.call_args_list[0].args, (34567, CLOUD.signal.SIGTERM))
            self.assertEqual(kill.call_args_list[1].args, (34567, CLOUD.signal.SIGKILL))
            self.assertEqual(kill.call_count, 2)

    @unittest.skipIf(os.name == "nt", "POSIX private token fixture")
    def test_local_token_export_refuses_nonprivate_or_redirected_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            root.chmod(0o755)
            with self.assertRaisesRegex(CLOUD.CloudTpuHostError, "private"):
                CLOUD.save_private_token(str(root / "token"), b"a" * 64)
            root.chmod(0o700)
            alias = root / "alias"
            alias.symlink_to(root, target_is_directory=True)
            with self.assertRaises(CLOUD.CloudTpuHostError):
                CLOUD.save_private_token(str(alias / "token"), b"a" * 64)


if __name__ == "__main__":
    unittest.main()
