from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Queue
from shutil import copytree
import sqlite3
from subprocess import PIPE, Popen, TimeoutExpired
import sys
from threading import Thread
from time import monotonic
from uuid import uuid4

import pytest

from managed_memory_inventory import observe_managed_memory
from omni_core.brain_lease import BrainOwnerLease
from omni_core.offload import MIB
from tests.engine.test_mini_connected_sources import parents


@contextmanager
def _source_worker(stderr, launch, storage):
    # This test process is actually the worker's Main ancestor. Using the
    # test runner's own parent would include unrelated jobs in the OS census.
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, **launch, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env.pop("OMNI_MEMORY_BRAIN_WORKER_PID", None)
    env.pop("OMNI_UNLEARNING_SOURCE_FENCE_ROOT", None)
    with stderr.open("w") as diagnostics, Popen([sys.executable, "-u", str(repo / "engine" / "worker.py")],
            cwd=repo, env=env, stdin=PIPE, stdout=PIPE, stderr=diagnostics, text=True, encoding="utf-8") as child:
        responses = Queue()

        def read_frames():
            try:
                for line in child.stdout:
                    responses.put(json.loads(line))
            finally:
                responses.put(None)

        reader = Thread(target=read_frames, daemon=True)
        reader.start()

        def rpc(operation, **params):
            request = f"merge:{operation}"
            child.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request, "method": f"full_merge_{operation}",
                "accelerationEnabled": False, "params": {"brainId": storage.name, "storagePath": str(storage), **params}}) + "\n")
            child.stdin.flush()
            deadline = monotonic() + 45
            while True:
                response = responses.get(timeout=max(0, deadline - monotonic()))
                if response is None:
                    pytest.fail(f"real source worker exited: {stderr.read_text()[-3000:]}")
                if response.get("id") == request:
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


def test_main_merge_grants_bind_the_original_lease_cpu_epoch_order_and_selected_root(tmp_path, parents):

    storage = tmp_path.resolve() / ".full-merges" / "reviewed-operation" / "target" / "merged-mini"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    selected_root = engine / "brain.json"
    ordered = []
    for parent, *_ in parents:
        identity = parent["brainId"]
        relative = f"merge/parents/{identity}/engine"
        copytree(parent["enginePath"], storage / relative)
        ordered.append({"brainId": identity, "enginePath": relative, "rootSha256": parent["rootSha256"],
                        "generationSha256": sha256(f"frozen archive {identity}".encode()).hexdigest()})
    declarations = [{k: v for k, v in parent.items() if k != "rootSha256"} for parent in ordered]
    config = {"architectureChoice": "mini"}
    main_pid = os.getpid()
    birth = observe_managed_memory(main_pid).rows[main_pid].birth_token
    session, ram, pool = str(uuid4()), 2_048 * MIB, 128 * MIB
    ledger = tmp_path.resolve() / "main-resources.sqlite3"
    ledger.touch(mode=0o600)
    launch = {"OMNI_WORKER_ROLE": "neural", "OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family",
              "OMNI_MEMORY_OWNER_PID": str(main_pid), "OMNI_MEMORY_OWNER_SESSION": session,
              "OMNI_MEMORY_BRAIN_OWNER_ID": storage.name, "OMNI_SHARED_RESOURCE_LEDGER": str(ledger)}

    with closing(sqlite3.connect(ledger, timeout=1)) as db:
        db.executescript("""
                CREATE TABLE owners(owner TEXT PRIMARY KEY,pool INTEGER NOT NULL,ram INTEGER,pid INTEGER NOT NULL,session TEXT NOT NULL);
                CREATE TABLE policy(key TEXT PRIMARY KEY,bytes INTEGER NOT NULL);
                CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,
                    minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT);
                CREATE TABLE active_runtime_devices(owner TEXT,epoch INTEGER);
                CREATE TABLE managed_process_sessions(session TEXT PRIMARY KEY,main_pid INTEGER,main_birth TEXT,
                    collection_sequence INTEGER,sampled_at_ms INTEGER,payload_sha256 TEXT);
                CREATE TABLE managed_process_owners(session TEXT,owner TEXT,PRIMARY KEY(session,owner));
                CREATE TABLE managed_process_inventory(session TEXT,owner TEXT,pid INTEGER,birth TEXT,PRIMARY KEY(session,pid));
                CREATE TABLE mini_connected_merge_handoffs(owner TEXT,main_pid INTEGER,main_session TEXT,request_id TEXT,
                    ram_epoch INTEGER,worker_pid INTEGER,descriptor_json TEXT,PRIMARY KEY(owner,main_pid,main_session,request_id));
            """)
        with db:
            db.execute("INSERT INTO owners VALUES (?,?,?,?,?)", (storage.name, pool, ram, main_pid, session))
            db.execute("INSERT INTO policy VALUES ('ram', ?)", (ram,))
            db.execute("INSERT INTO active_runtime_ram VALUES (?,?,?,?,?,?,?,?,?)",
                       (storage.name, ram, ram, 128 * MIB, 0, "manual", 1, main_pid, session))
            db.execute("INSERT INTO managed_process_sessions VALUES (?,?,?,1,1,?)", (session, main_pid, birth, "a" * 64))
            db.execute("INSERT INTO managed_process_owners VALUES (?,?)", (session, storage.name))

        with _source_worker(tmp_path / "stdio-worker.log", launch, storage) as (worker_pid, rpc):
            def publish(operation, selected=None, *, issuer_worker=worker_pid, **changes):
                request = f"merge:{operation}"
                value = {"format": "omni-main-mini-connected-merge-handoff", "version": 1,
                         "operation": operation, "executionDevice": "cpu", "hardwareTier": "micro",
                         "requestId": request, "brainId": storage.name, "storageDirectory": str(storage),
                         "filesystemDeviceId": str(engine.stat().st_dev), "mainPid": main_pid, "mainSession": session,
                         "ramEpoch": 1, "ramBudgetBytes": ram, "requiredRamBytes": 128 * MIB,
                         "storagePoolBytes": pool, "requiredStorageBytes": 32 * MIB,
                         "pager": {"cpuHotBytes": 2 * MIB, "residentBytes": MIB, "tileBytes": MIB,
                                   "pageTokens": 2, "scratchBytes": 0},
                         "parents": ordered, "selectedRootSha256": selected, **changes}
                with db:
                    db.execute("INSERT OR REPLACE INTO mini_connected_merge_handoffs VALUES (?,?,?,?,?,?,?)",
                               (storage.name, main_pid, session, request, value["ramEpoch"], issuer_worker, json.dumps(value)))

            def grant_count():
                return db.execute("SELECT COUNT(*) FROM mini_connected_merge_handoffs").fetchone()[0]

            def rejected(operation, phrase, **kwargs):
                response = rpc(operation, **kwargs)
                assert phrase in response.get("error", {}).get("message", ""), response

            build = {"parents": declarations, "config": config}
            rejected("assemble", "one-shot Main handoff", **build, privateMiniMerge={"authority": True})
            publish("assemble", issuer_worker=worker_pid + 1)
            rejected("assemble", "one-shot Main handoff", **build)
            publish("assemble", ramEpoch=2)
            rejected("assemble", "current Main CPU resource grant", **build)
            publish("assemble")
            with db:
                db.execute("INSERT INTO active_runtime_devices VALUES (?,1)", (storage.name,))
            rejected("assemble", "current Main CPU resource grant", **build)
            with db:
                db.execute("DELETE FROM active_runtime_devices WHERE owner=? AND epoch=1", (storage.name,))
            with BrainOwnerLease(storage):
                rejected("assemble", "active in another neural worker", **build)
            rejected("assemble", "ordered approved private parents", parents=declarations[::-1], config=config)
            rejected("assemble", "RPC-supplied CPU policy", parents=declarations, config={**config, "device": "mps"})
            wrong_parent = storage / ordered[0]["enginePath"] / "brain.json"
            original = wrong_parent.read_bytes()
            wrong_parent.write_bytes(original + b"\n")
            rejected("assemble", "exact format-8 LittleBit Root", **build)
            wrong_parent.write_bytes(original)
            assert grant_count() == 1 and not selected_root.exists()
            assert not (engine / "mini-connected-sources").exists()

            assembled = rpc("assemble", **build)
            assert "result" in assembled, assembled
            receipt = assembled["result"]
            assert grant_count() == 0 and receipt["executionDevice"] == "cpu"
            settled_root = selected_root.read_bytes()
            root_sha = sha256(settled_root).hexdigest()
            assert receipt["selectedRootSha256"] == root_sha and receipt["regionCount"] == 2
            publish("assemble", selected=root_sha)
            assert rpc("assemble", **build) == assembled and grant_count() == 0

            publish("verify", selected="f" * 64)
            rejected("verify", "exact selected Root")
            assert grant_count() == 1
            publish("verify", selected=root_sha, parents=ordered[::-1])
            rejected("verify", "retained parents differ from the ordered Main selection")
            assert grant_count() == 1
            publish("verify", selected=root_sha)
            reopened = rpc("verify")
            assert "result" in reopened, reopened
            verified = reopened["result"]
            assert verified["exactNativeReopen"] is True and verified["selectedRootSha256"] == root_sha
            assert grant_count() == 0
            rejected("verify", "one-shot Main handoff")
            with BrainOwnerLease(storage):
                pass
            assert selected_root.read_bytes() == settled_root
            for parent, *_ in parents:
                assert sha256((parent["enginePath"] / "brain.json").read_bytes()).hexdigest() == parent["rootSha256"]
