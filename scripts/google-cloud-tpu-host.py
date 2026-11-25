#!/usr/bin/env python3
"""Connect an existing Google Compute Engine TPU host to Omni's full-host mode.

All actions are plans unless --apply is supplied. No action creates, deletes,
resizes, purchases, or opens firewall access to a cloud resource. The installed
Omni app, same-brain TorchTPU runtime and existing per-brain RCC controls are
reused; this is not a hosted-model API or a local-memory grant.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import inspect
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import subprocess
import sys


class CloudTpuHostError(RuntimeError):
    pass


def _remote_path(value: str) -> str:
    if not isinstance(value, str) or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise CloudTpuHostError("Use an absolute remote path without control characters.")
    parsed = PurePosixPath(value)
    if not parsed.is_absolute() or value.startswith("//") or ".." in parsed.parts or len(parsed.parts) < 3:
        raise CloudTpuHostError("Use a specific absolute remote path, not a root directory.")
    return str(parsed)


@dataclass(frozen=True)
class HostConfig:
    project: str
    zone: str
    instance: str
    state_dir: str
    remote_app: str | None = None
    user: str | None = None
    local_port: int = 7820
    remote_port: int = 7820
    transport: str = "iap"
    virtual_display: bool = True

    def __post_init__(self):
        rules = ((self.project, r"[a-z][a-z0-9-]{4,28}[a-z0-9]"),
                 (self.zone, r"[a-z]+-[a-z0-9]+[0-9]-[a-z]"),
                 (self.instance, r"[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?"))
        if any(not isinstance(value, str) or re.fullmatch(pattern, value) is None for value, pattern in rules):
            raise CloudTpuHostError("Use a valid Google project ID, zone and existing VM instance name.")
        if self.user is not None and re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", self.user) is None:
            raise CloudTpuHostError("Use a plain Linux SSH username, or omit --user for OS Login.")
        for port in (self.local_port, self.remote_port):
            if type(port) is not int or not 1024 <= port <= 65535:
                raise CloudTpuHostError("Use unprivileged ports between 1024 and 65535.")
        if self.transport not in {"iap", "internal", "external"} or type(self.virtual_display) is not bool:
            raise CloudTpuHostError("Invalid host transport or display setting.")
        _remote_path(self.state_dir)
        if self.remote_app is not None:
            _remote_path(self.remote_app)

    @property
    def endpoint(self):
        return f"http://127.0.0.1:{self.local_port}"


def _remote_main(payload):
    # This whole function is sent as fixed source. User values are base64 JSON,
    # never interpolated into shell/Python syntax. No bearer token is an argv.
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import re
    import secrets
    import shutil
    import stat
    import sys

    if sys.platform != "linux" or os.geteuid() == 0:
        raise RuntimeError("Use a non-root account on an existing Linux TPU VM.")
    action = payload["action"]
    if action == "inspect":
        devices = []
        root = Path("/sys/bus/pci/devices")
        if root.is_dir():
            for entry in root.iterdir():
                try:
                    vendor = (entry / "vendor").read_text().strip()
                    device = (entry / "device").read_text().strip()
                    if vendor == "0x1ae0" and device in {"0x005e", "0x0062", "0x0063", "0x006f", "0x0076"}:
                        devices.append({"vendor": vendor, "device": device})
                except OSError:
                    continue
        try:
            runtime = importlib.metadata.version("torch-tpu")
        except importlib.metadata.PackageNotFoundError:
            runtime = None
        return {"platform": sys.platform, "torchTpuVersion": runtime, "tpuPciCandidates": devices,
                "hardwareExecutionVerified": False, "brainLoaded": False}

    directory = payload["stateDir"]
    # No symlink traversal, including parent components. Parent permissions
    # are not changed; only a new owned directory may be created.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open("/", flags)
    try:
        parts = Path(directory).parts[1:]
        for index, component in enumerate(parts):
            if action == "prepare":
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
            if index == len(parts) - 1:
                info = os.fstat(descriptor)
                if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                    raise RuntimeError("The host state directory must be owned and private (0700).")

        if action in {"prepare", "serve"}:
            executable = payload["remoteApp"]
            info = os.lstat(executable)
            if not stat.S_ISREG(info.st_mode) or info.st_uid not in {0, os.geteuid()} or info.st_mode & 0o022 or not os.access(executable, os.X_OK):
                raise RuntimeError("Choose an installed, non-writable-by-others Omni executable, not a link.")
        if action == "prepare":
            try:
                token_fd = os.open("token", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=descriptor)
            except FileExistsError:
                pass  # A repeated preparation keeps the exact existing token.
            else:
                try:
                    token = secrets.token_urlsafe(48).encode("ascii")
                    with os.fdopen(token_fd, "wb") as stream:
                        stream.write(token)
                        stream.flush()
                        os.fsync(stream.fileno())
                except BaseException:
                    # Never remove another/replaced token after a failed write.
                    raise
        token_fd = os.open("token", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor)
        try:
            before = os.fstat(token_fd)
            if not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid() or before.st_nlink != 1 or before.st_mode & 0o077 or not 32 <= before.st_size <= 256:
                raise RuntimeError("The bearer token must be a private, owned, unlinked regular file.")
            token = os.read(token_fd, 257)
            after = os.fstat(token_fd)
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns) or re.fullmatch(rb"[A-Za-z0-9_-]{32,256}", token) is None:
                raise RuntimeError("The bearer token changed or is invalid.")
        finally:
            os.close(token_fd)
        if action == "token":
            return token  # Captured privately by the local helper, never printed.
        if action == "prepare":
            return {"prepared": True, "tokenFile": directory + "/token", "brainLoaded": False}
        if action != "serve":
            raise RuntimeError("Unsupported host action.")

        environment = dict(os.environ)
        for key in ("OMNI_PYTHON", "OMNI_AGI_PYTHON", "OMNI_DEVICE", "OMNI_ENGINE_DEVICE", "OMNI_COMPUTE_DEVICE", "OMNI_ENGINE_RUNTIME", "OMNI_TORCH_ACCELERATOR_BACKEND"):
            if environment.get(key):
                raise RuntimeError("Existing explicit worker overrides conflict with this dedicated TPU host. Use a clean account/session.")
        environment.update(OMNI_REMOTE_HOST="1", OMNI_REMOTE_HOST_PORT=str(payload["remotePort"]),
                           OMNI_REMOTE_HOST_TOKEN_FILE=directory + "/token", OMNI_ACCELERATOR_SDK_BACKEND="tpu")
        command = [executable]
        if payload["virtualDisplay"] and not environment.get("DISPLAY"):
            virtual_display = shutil.which("xvfb-run")
            if not virtual_display:
                raise RuntimeError("Install xvfb on the host or use --no-virtual-display with an existing display.")
            command = [virtual_display, "-a", *command]
        os.execve(command[0], command, environment)
    finally:
        os.close(descriptor)


def _ssh_base(config: HostConfig):
    target = f"{config.user}@{config.instance}" if config.user else config.instance
    command = ["gcloud", "compute", "ssh", target, f"--project={config.project}", f"--zone={config.zone}",
               "--strict-host-key-checking=ask"]
    if config.transport == "iap":
        command.append("--tunnel-through-iap")
    elif config.transport == "internal":
        command.append("--internal-ip")
    return command


def command_for(config: HostConfig, action: str):
    if action == "tunnel":
        return [*_ssh_base(config), "--", "-N", "-T", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=30",
                "-L", f"127.0.0.1:{config.local_port}:127.0.0.1:{config.remote_port}"]
    if action not in {"prepare", "inspect", "serve", "token"}:
        raise CloudTpuHostError("Unknown host action.")
    if action in {"prepare", "serve"} and config.remote_app is None:
        raise CloudTpuHostError("--remote-app is required for prepare and serve.")
    payload = {"action": action, "stateDir": config.state_dir, "remoteApp": config.remote_app,
               "remotePort": config.remote_port, "virtualDisplay": config.virtual_display}
    source = inspect.getsource(_remote_main) + "\nimport base64,json,sys\nresult=_remote_main(json.loads(base64.b64decode(sys.argv[1])))\n" + \
        "sys.stdout.buffer.write(result) if isinstance(result,bytes) else print(json.dumps(result))\n"
    encoded_source = base64.b64encode(source.encode()).decode("ascii")
    encoded_payload = base64.b64encode(json.dumps(payload).encode()).decode("ascii")
    bootstrap = "import base64;exec(compile(base64.b64decode(" + repr(encoded_source) + "),'<omni-cloud-tpu>','exec'))"
    remote_command = shlex.join(["python3", "-c", bootstrap, encoded_payload])
    return [*_ssh_base(config), "--command=" + remote_command, "--", "-T"]


def public_plan(config: HostConfig, action: str):
    command = command_for(config, action)
    display = ["--command=<fixed Omni host helper; no credential in arguments>" if part.startswith("--command=") else part for part in command]
    return {"action": action, "apply": False, "project": config.project, "zone": config.zone, "instance": config.instance,
            "endpoint": config.endpoint, "command": display, "remoteTokenFile": config.state_dir + "/token",
            "resourceCreation": False, "firewallChanges": False, "rccControlsChanged": False,
            "note": "Requires an existing single-host Compute Engine TPU VM and installed Omni. No brain is loaded by this helper."}


def run_command(command, *, stream=False, timeout=60):
    """Own only this helper's gcloud/SSH process group; never a broad kill."""
    process = subprocess.Popen(command, shell=False, stdin=None, stdout=None if stream else subprocess.PIPE,
                               stderr=None if stream else subprocess.DEVNULL, start_new_session=os.name != "nt")
    try:
        output, _ = process.communicate(timeout=None if stream else timeout)
        if process.returncode:
            raise CloudTpuHostError("The gcloud/SSH operation failed. Check login, IAM, host key and VM availability; no credential was printed.")
        if output is not None and len(output) > 1024 * 1024:
            raise CloudTpuHostError("The host response exceeded the expected metadata size.")
        return output or b""
    except BaseException:
        if process.poll() is None:
            try:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
            except ProcessLookupError:
                pass  # This exact process may have exited after poll().
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                try:
                    if os.name != "nt":
                        os.killpg(process.pid, signal.SIGKILL)
                    else:
                        process.kill()
                except ProcessLookupError:
                    pass
                process.wait(timeout=3)
        raise


def save_private_token(destination: str, token: bytes):
    if not isinstance(token, bytes) or re.fullmatch(rb"[A-Za-z0-9_-]{32,256}", token) is None:
        raise CloudTpuHostError("The remote host did not return a valid private token.")
    output = Path(destination)
    if not output.is_absolute() or output.parent.resolve() != output.parent or output.parent.is_symlink():
        raise CloudTpuHostError("Choose an absolute token output in an existing real private directory.")
    if os.name == "nt":
        raise CloudTpuHostError("Use the remote private token file on Windows; this helper cannot establish a private Windows ACL for token export.")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent = os.open("/", flags)
    try:
        for component in output.parent.parts[1:]:
            next_parent = os.open(component, flags, dir_fd=parent)
            os.close(parent)
            parent = next_parent
        directory = os.fstat(parent)
        if directory.st_uid != os.getuid() or directory.st_mode & 0o077:
            raise CloudTpuHostError("The token output directory must be owned and private (0700).")
        descriptor = os.open(output.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(token)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(parent)


def main(argv=None, *, runner=run_command):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--zone", required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--state-dir", required=True, help="Absolute private directory on the remote VM")
    parser.add_argument("--remote-app", help="Absolute installed Omni executable on the remote VM")
    parser.add_argument("--user", help="Optional SSH user; omit for Google OS Login")
    parser.add_argument("--local-port", type=int, default=7820)
    parser.add_argument("--remote-port", type=int, default=7820)
    parser.add_argument("--transport", choices=("iap", "internal", "external"), default="iap")
    parser.add_argument("--no-virtual-display", action="store_true")
    parser.add_argument("--action", choices=("prepare", "inspect", "serve", "tunnel", "token"), default="prepare")
    parser.add_argument("--token-output", help="New private local file for --action token; never overwritten")
    parser.add_argument("--apply", action="store_true", help="Execute the selected action; otherwise print a plan only")
    args = parser.parse_args(argv)
    try:
        config = HostConfig(args.project, args.zone, args.instance, args.state_dir, args.remote_app, args.user,
                            args.local_port, args.remote_port, args.transport, not args.no_virtual_display)
        if args.action == "token" and not args.token_output:
            raise CloudTpuHostError("--token-output is required; bearer credentials are never written to stdout.")
        plan = public_plan(config, args.action)
        if not args.apply:
            print(json.dumps(plan, indent=2))
            return 0
        if args.action in {"serve", "tunnel"}:
            print(f"{args.action}: {config.endpoint} · foreground SSH session. No cloud billing lifecycle is managed.", flush=True)
        output = runner(command_for(config, args.action), stream=args.action in {"serve", "tunnel"})
        if args.action == "token":
            save_private_token(args.token_output, output)
            print("Access token saved privately. Enter it in the existing server connection settings; do not share the file.")
        elif output:
            # Only fixed-helper metadata is returned by inspect/prepare.
            value = json.loads(output)
            print(json.dumps(value, indent=2))
        return 0
    except KeyboardInterrupt:
        print("SSH operation stopped. Check the host before retrying; remote work and cloud billing may continue.", file=sys.stderr)
        return 130
    except (CloudTpuHostError, OSError, subprocess.SubprocessError, ValueError) as error:
        # Never print subprocess stdout/stderr, which can include credentials.
        message = str(error) if isinstance(error, CloudTpuHostError) else "The host operation did not complete. Check the existing VM, installed app and private paths."
        print(message, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
