"""An actual stage-only CLI process consumes one exact private archive authorization."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Queue
from shutil import copytree
import sqlite3
from subprocess import PIPE, Popen, TimeoutExpired, run
import sys
from threading import Thread
from uuid import uuid4

import pytest

from managed_memory_inventory import observe_managed_memory
from omni_core.brain_lease import BrainOwnerLease
from omni_core.offload import MIB, SharedResourceLedger


REPO = Path(__file__).resolve().parents[2]
METHOD = "stage_mini_connected_pair_rebind"
REQUEST = "rekey:actual-stage"
ROLE = "mini-rebind-stage"


@contextmanager
def _worker(root, target, ledger, session):
    env = {**os.environ, "OMNI_WORKER_ROLE": ROLE, "OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family",
        "OMNI_MEMORY_OWNER_PID": str(os.getpid()), "OMNI_MEMORY_OWNER_SESSION": session,
        "OMNI_MEMORY_BRAIN_OWNER_ID": target.name, "OMNI_SHARED_RESOURCE_LEDGER": str(ledger), "OMNI_HOME": str(root),
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for variable in ("OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_UNLEARNING_SOURCE_FENCE_ROOT", "OMNI_TORCH_ACCELERATOR_BACKEND",
                     "OMNI_PERSISTENT_CACHE_AUTH_FD", "OMNI_PERSISTENT_CACHE_AUTH_EXPECTED"):
        env.pop(variable, None)
    stderr = root / "stage-worker.log"
    with stderr.open("w") as diagnostics, Popen([sys.executable, "-B", "-u", str(REPO / "engine/worker.py")],
            cwd=REPO, env=env, stdin=PIPE, stdout=PIPE, stderr=diagnostics, text=True, encoding="utf-8") as child:
        responses = Queue()

        def read_frames():
            try:
                for line in child.stdout:
                    responses.put(json.loads(line))
            finally:
                responses.put(None)

        reader = Thread(target=read_frames, daemon=True)
        reader.start()

        def rpc(method=METHOD, params=None):
            request = REQUEST if method == METHOD else f"rekey:{method}"
            if params is None:
                params = {"brainId": target.name, "storagePath": str(target)} if method == METHOD else {}
            try:
                child.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request, "method": method,
                    "accelerationEnabled": False, "params": params}) + "\n")
                child.stdin.flush()
            except BrokenPipeError:
                pytest.fail(f"private stage Worker would not accept its RPC: {stderr.read_text()[-3000:]}")
            response = responses.get(timeout=55)
            assert response is not None, f"private stage Worker exited: {stderr.read_text()[-3000:]}"
            assert response.get("id") == request, response
            return response

        try:
            yield child.pid, rpc
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=10)
            except TimeoutExpired:
                child.kill()
                child.wait(timeout=10)
            reader.join(timeout=1)


def _selected_pair(stage):
    current_parent = stage / "current"
    current_parent.mkdir(mode=0o700)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMNI_HOME": str(current_parent)}
    for variable in ("OMNI_SHARED_RESOURCE_LEDGER", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
                     "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_UNLEARNING_SOURCE_FENCE_ROOT"):
        env.pop(variable, None)
    run([sys.executable, "-B", str(REPO / "tests/fixtures/miniConnectedBirthBridge.py"), str(current_parent)],
        cwd=REPO, env=env, check=True, timeout=50)
    current = current_parent / "saved-connected-mini-birth"
    origin = stage / "origin" / current.name
    copytree(current / "engine", origin / "engine")
    (origin / "engine/brain.json").write_bytes((current / "engine/mini-connected-origin.json").read_bytes())
    return current, origin


def test_stage_only_cli_binds_the_exact_cpu_private_pair_handoff_without_loading(tmp_path):
    root = tmp_path.resolve()
    stage = root / "library" / ".connected-mini-import-fixture"
    stage.mkdir(mode=0o700, parents=True)
    target = stage / "rebound" / "fresh-mini-archive-owner"
    target.parent.mkdir(mode=0o700)
    ledger = root / "main-resources.sqlite3"
    ledger.touch(mode=0o600)
    SharedResourceLedger(ledger)
    main_pid = os.getpid()
    birth = observe_managed_memory(main_pid).rows[main_pid].birth_token
    session, ram, pool, epoch = str(uuid4()), 2048 * MIB, 128 * MIB, 7

    with closing(sqlite3.connect(ledger, timeout=1)) as db:
        db.executescript("""
            CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,
                minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT);
            CREATE TABLE active_runtime_devices(owner TEXT,epoch INTEGER);
            CREATE TABLE managed_process_sessions(session TEXT PRIMARY KEY,main_pid INTEGER,main_birth TEXT,
                collection_sequence INTEGER,sampled_at_ms INTEGER,payload_sha256 TEXT);
            CREATE TABLE managed_process_owners(session TEXT,owner TEXT,PRIMARY KEY(session,owner));
            CREATE TABLE managed_process_inventory(session TEXT,owner TEXT,pid INTEGER,birth TEXT,PRIMARY KEY(session,pid));
            CREATE TABLE mini_connected_rebind_handoffs(owner TEXT,main_pid INTEGER,main_session TEXT,request_id TEXT,
                ram_epoch INTEGER,worker_pid INTEGER,descriptor_json TEXT,PRIMARY KEY(owner,main_pid,main_session,request_id));
        """)
        with db:
            db.execute("INSERT INTO owners VALUES(?,?,?,?,?)", (target.name, pool, ram, main_pid, session))
            db.execute("INSERT INTO policy VALUES('ram',?)", (ram,))
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                (target.name, ram, ram, 128 * MIB, 0, "manual", epoch, main_pid, session))
            db.execute("INSERT INTO managed_process_sessions VALUES(?,?,?,1,1,?)", (session, main_pid, birth, "a" * 64))
            db.execute("INSERT INTO managed_process_owners VALUES(?,?)", (session, target.name))

        with _worker(root, target, ledger, session) as (worker_pid, rpc):
            health = rpc("health").get("result", {})
            assert health.get("worker") == "python-mini-rebind-stage" and health.get("loadedBrains") == 0, health
            for method in ("load", "create", "checkpoint", "full_merge_assemble"):
                assert rpc(method)["error"]["code"] == -32601
            current, origin = _selected_pair(stage)
            source_ids = (current / "engine/brain.json", origin / "engine/brain.json")
            old_current, old_origin = (path.read_bytes() for path in source_ids)
            old_current_sha, old_origin_sha = (sha256(raw).hexdigest() for raw in (old_current, old_origin))

            def publish(*, row_worker=worker_pid, **changes):
                value = {"format": "omni-main-mini-connected-rebind-handoff", "version": 1, "operation": "rebind",
                    "executionDevice": "cpu", "brainId": target.name, "sourceBrainId": current.name,
                    "storageDirectory": str(target), "sourceCurrentRootSha256": old_current_sha, "sourceOriginRootSha256": old_origin_sha,
                    "filesystemDeviceId": str(stage.stat().st_dev), "hardwareTier": "micro", "mainPid": main_pid, "mainSession": session,
                    "requestId": REQUEST, "ramEpoch": epoch, "workerPid": worker_pid, "ramBudgetBytes": ram,
                    "requiredRamBytes": 128 * MIB, "storagePoolBytes": pool, "requiredStorageBytes": 32 * MIB, **changes}
                with db:
                    db.execute("DELETE FROM mini_connected_rebind_handoffs")
                    db.execute("INSERT INTO mini_connected_rebind_handoffs VALUES(?,?,?,?,?,?,?)",
                        (target.name, main_pid, session, REQUEST, value["ramEpoch"], row_worker, json.dumps(value)))

            def row_count():
                return db.execute("SELECT count(*) FROM mini_connected_rebind_handoffs").fetchone()[0]

            def refused(text, **kwargs):
                response = rpc(**kwargs)
                assert text in response.get("error", {}).get("message", ""), response
                assert not target.exists()

            refused("one-shot Main handoff")
            assert not (target.parent / ".omni-brain-leases").exists()
            publish(row_worker=worker_pid + 1)
            refused("one-shot Main handoff")
            publish(workerPid=worker_pid + 1)
            refused("exact Main CPU owner")
            publish(ramEpoch=epoch + 1)
            refused("current Main CPU resource grant")
            publish()
            with db:
                db.execute("INSERT INTO active_runtime_devices VALUES(?,?)", (target.name, epoch))
            refused("current Main CPU resource grant")
            with db:
                db.execute("DELETE FROM active_runtime_devices")
            refused("exact brainId and storagePath", params={"brainId": target.name, "storagePath": str(target), "sourceBrainId": current.name})
            target.mkdir()
            assert "absent target" in rpc()["error"]["message"] and row_count() == 1
            target.rmdir()
            with BrainOwnerLease(target):
                refused("active in another neural worker")
            source_ids[1].write_bytes(old_origin + b"\n")
            refused("exact original Root")
            source_ids[1].write_bytes(old_origin)
            assert row_count() == 1 and not target.exists()

            finished = rpc()
            assert "result" in finished, finished
            selected = (target / "engine/brain.json", target / "engine/mini-connected-origin.json")
            new_current, new_origin = (path.read_bytes() for path in selected)
            chosen = json.loads(new_current)
            assert chosen["brain_id"] == json.loads(new_origin)["brain_id"] == target.name
            assert chosen["architectureSha256"] == json.loads(new_origin)["architectureSha256"]
            assert finished["result"] == {"format": "omni-mini-connected-pair-rebind", "version": 1, "requestId": REQUEST,
                "sourceBrainId": current.name, "brainId": target.name, "sourceCurrentRootSha256": old_current_sha,
                "sourceOriginRootSha256": old_origin_sha, "architectureSha256": chosen["architectureSha256"],
                "currentRootSha256": sha256(new_current).hexdigest(), "originRootSha256": sha256(new_origin).hexdigest()}
            assert row_count() == 0 and rpc().get("error") and rpc("health")["result"]["loadedBrains"] == 0
            assert list(target.iterdir()) == [target / "engine"]
            with BrainOwnerLease(target):
                pass
            assert rpc("shutdown")["result"] == {"stopping": True}
    assert [path.read_bytes() for path in source_ids] == [old_current, old_origin]
