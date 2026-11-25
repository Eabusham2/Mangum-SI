"""Real Worker.main metadata preflight, not a model or resume shim.

Preserves the genuine Supervisor-managed environment and shared ledger. The
fixture only installs forbidden full-constructor guards and observational
profiling. No methods, factories, verifiers, health or protocol are replaced.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(os.environ["OMNI_NATIVE_PREFLIGHT_SOURCE"]).resolve(strict=True)
FORBIDDEN = (Path("/Users/eyadabushama/Documents/Omni-AGI"),
    Path("/Users/eyadabushama/.codex/worktrees/9eaa/Omni-AGI"),
    Path("/Users/eyadabushama/.codex/evidence/omni-valid-warm-directory-fixed.LPwiOt/snapshot"), SOURCE)


def audit(event, arguments):
    if event not in {"open", "ctypes.dlopen"} or not arguments or not isinstance(arguments[0], (str, bytes)):
        return
    value = arguments[0].decode() if isinstance(arguments[0], bytes) else arguments[0]
    path = Path(value).resolve()
    if any(path == base or base in path.parents for base in FORBIDDEN):
        raise AssertionError("preflight child attempted source/model or mutable-code access: " + str(path))


sys.addaudithook(audit)
sys.path.insert(0, str(ROOT / "engine"))
import worker as W
from omni_core import model as M
from omni_core import ultra_native_brain_host as H


def main():
    names = ("OMNI_MEMORY_OWNER_PID", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
        "OMNI_MEMORY_OWNER_SESSION", "OMNI_SHARED_RESOURCE_LEDGER", "OMNI_WORKER_ROLE")
    environment = {name: os.environ.get(name) for name in names}
    if environment["OMNI_MEMORY_OWNER_PID"] != str(os.getppid()):
        raise AssertionError("trusted Supervisor Main PID differs from actual OS parent")
    if environment["OMNI_MEMORY_OWNER_SCOPE"] is not None or environment["OMNI_MEMORY_BRAIN_OWNER_ID"] is not None:
        raise AssertionError("this metadata-only fixture requires actual app-family bootstrap")
    ledger = Path(environment["OMNI_SHARED_RESOURCE_LEDGER"]).resolve(strict=True)
    codes = {W.main.__code__: "worker_main", W.Worker.__init__.__code__: "worker_ctor",
        W.Worker.health.__code__: "health", W.Worker.dispatch.__code__: "dispatch",
        W.Worker.dispatch_control.__code__: "dispatch_control", W.Worker._send.__code__: "send",
        H.construct_unpublished_brain_host.__code__: "native_factory"}
    calls, lock = {name: 0 for name in codes.values()}, threading.Lock()
    def profile(frame, event, _argument):
        if event == "call" and frame.f_code in codes:
            with lock: calls[codes[frame.f_code]] += 1
    with ExitStack() as guards:
        brain_guard = guards.enter_context(patch.object(W.AdaptiveBrain, "__init__",
            side_effect=AssertionError("full Brain constructor forbidden")))
        decoder_guard = guards.enter_context(patch.object(M.OmniDecoder, "__init__",
            side_effect=AssertionError("full Decoder constructor forbidden")))
        sys.setprofile(profile); threading.setprofile(profile)
        try:
            result = W.main()  # exact real ctor/serve_worker_stdio/dispatch/control/_send
        finally:
            sys.setprofile(None); threading.setprofile(None)
        if {name: os.environ.get(name) for name in names} != environment:
            raise AssertionError("managed environment changed during the actual worker lifetime")
        if brain_guard.call_count or decoder_guard.call_count or calls["native_factory"]:
            raise AssertionError("metadata preflight reached model construction")
        origins = {}
        for name, module in tuple(sys.modules.items()):
            if name == "omni_core" or name.startswith("omni_core.") or name == "worker" or name.startswith("worker_"):
                file = getattr(module, "__file__", None)
                if file is None or not Path(file).resolve().is_relative_to(ROOT / "engine"):
                    raise AssertionError("preflight worker escaped frozen runtime: " + name)
                origins[name] = str(Path(file).resolve().relative_to(ROOT))
        with sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True) as database:
            rows = [list(row) for row in database.execute(
                "SELECT owner,kind,bytes,state,pid FROM leases WHERE pid=? ORDER BY owner,kind,token", (os.getpid(),))]
        report = {"pid": os.getpid(), "parentPid": os.getppid(), "environment": environment,
            "calls": calls, "fullBrainCtorCalls": brain_guard.call_count, "fullDecoderCtorCalls": decoder_guard.call_count,
            "nativeRowsBeforeProcessExit": rows, "allWorkerImportsFrozen": True, "origins": origins,
            "sourceFilesOpenedByChild": False, "modelOrResumeExecuted": False, "workerMainExit": result}
        sys.stderr.write("NATIVE_SOURCE_PREFLIGHT " + json.dumps(report, sort_keys=True) + "\n")
        sys.stderr.flush()
        return result


if __name__ == "__main__":
    raise SystemExit(main())
