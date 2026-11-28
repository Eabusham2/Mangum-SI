from contextlib import closing, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Queue
import sqlite3
from subprocess import PIPE, Popen, TimeoutExpired
import sys
from threading import Thread
from time import monotonic
from uuid import uuid4

from managed_memory_inventory import observe_managed_memory
from omni_core.brain_lease import BrainOwnerLease
from omni_core.config import OmniConfig
from omni_core.mini_adaptive_application import construct_mini_application
from omni_core.offload import MIB, SharedResourceLedger
from tests.engine.test_mini_extended_resident import _selection


REPO = Path(__file__).resolve().parents[2]
REQUEST = "mini-primary-kv:load"


@contextmanager
def _worker(tmp_path, storage, ledger, session):
    env = {**os.environ, "OMNI_WORKER_ROLE": "neural", "OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family",
        "OMNI_MEMORY_OWNER_PID": str(os.getpid()), "OMNI_MEMORY_OWNER_SESSION": session,
        "OMNI_MEMORY_BRAIN_OWNER_ID": storage.name, "OMNI_SHARED_RESOURCE_LEDGER": str(ledger),
        "OMNI_HOME": str(tmp_path), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for key in ("OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_PERSISTENT_CACHE_AUTH_FD", "OMNI_PERSISTENT_CACHE_AUTH_EXPECTED",
                "OMNI_UNLEARNING_SOURCE_FENCE_ROOT"):
        env.pop(key, None)
    log = tmp_path / "native-worker.log"
    with log.open("w") as diagnostics, Popen([sys.executable, "-B", "-u", str(REPO / "engine/worker.py")],
            cwd=REPO, env=env, stdin=PIPE, stdout=PIPE, stderr=diagnostics, text=True, encoding="utf-8") as child:
        messages = Queue()

        def receive():
            try:
                for line in child.stdout:
                    messages.put(json.loads(line))
            finally:
                messages.put(None)

        reader = Thread(target=receive, daemon=True)
        reader.start()

        def rpc(method, *, request=None, **fields):
            request = request or (REQUEST if method == "load" else f"mini-primary-kv:{method}")
            params = {"brainId": storage.name, "storagePath": str(storage), **fields}
            child.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "id": request,
                                          "params": params, "accelerationEnabled": False}) + "\n")
            child.stdin.flush()
            deadline = monotonic() + 40
            while True:
                response = messages.get(timeout=max(0, deadline - monotonic()))
                assert response is not None, log.read_text()[-3000:]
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


def test_primary_kv_load_consumes_only_the_exact_managed_request_and_retires_its_lease(tmp_path):
    storage = tmp_path.resolve() / "native-primary-mini"
    born, raw = _selection()
    raw.update(contextOffloadBudgetBytes=0)
    brain = construct_mini_application(storage.name, storage,
                                     OmniConfig._from_main_selected_mini(raw, native_architecture=born))
    try:
        brain.memory.learn("synthetic primary KV fixture", source_label="fixture")
        learned = brain.parameter_checksum()
        brain.save()
    finally:
        brain.close()
    engine, root = storage / "engine", storage / "engine/brain.json"
    before = root.read_bytes()
    digest = sha256(before).hexdigest()

    ledger = tmp_path.resolve() / "private-resources.sqlite3"
    ledger.touch(mode=0o600)
    SharedResourceLedger(ledger)
    main_pid = os.getpid()
    birth = observe_managed_memory(main_pid).rows[main_pid].birth_token
    session, ram, pool, epoch = str(uuid4()), 3072 * MIB, raw["storagePoolBytes"], 7
    unit = max(4096, os.statvfs(engine).f_frsize) if hasattr(os, "statvfs") else 65536
    capacity = unit * 4
    review = {**raw, "contextOffloadBudgetBytes": capacity, "memoryOffloadBytes": capacity - 37}
    descriptor = {"format": "omni-main-mini-primary-kv-load-handoff", "version": 1,
        "requestId": REQUEST, "brainId": storage.name, "storageDirectory": str(storage),
        "filesystemDeviceId": str(engine.stat().st_dev), "engineDirectoryInode": str(engine.stat().st_ino),
        "selectedRootSha256": digest, "nativeArchitectureSha256": born["sha256"],
        "contextTokens": raw["contextWindowTokens"], "coldPageBudgetBytes": capacity, "primaryStoragePoolBytes": pool,
        "mainPid": main_pid, "mainSession": session, "ramEpoch": epoch, "ramBudgetBytes": ram}

    with closing(sqlite3.connect(ledger, timeout=1)) as db:
        db.executescript("""
            CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,
                minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT);
            CREATE TABLE active_runtime_devices(owner TEXT,epoch INTEGER);
            CREATE TABLE managed_process_sessions(session TEXT PRIMARY KEY,main_pid INTEGER,main_birth TEXT,
                collection_sequence INTEGER,sampled_at_ms INTEGER,payload_sha256 TEXT);
            CREATE TABLE managed_process_owners(session TEXT,owner TEXT,PRIMARY KEY(session,owner));
            CREATE TABLE managed_process_inventory(session TEXT,owner TEXT,pid INTEGER,birth TEXT,PRIMARY KEY(session,pid));
            CREATE TABLE mini_primary_kv_load_handoffs(owner TEXT NOT NULL,main_pid INTEGER NOT NULL,main_session TEXT NOT NULL,
                request_id TEXT NOT NULL,ram_epoch INTEGER NOT NULL,worker_pid INTEGER NOT NULL,descriptor_json TEXT NOT NULL,
                PRIMARY KEY(owner,main_pid,main_session,request_id));
        """)
        with db:
            db.execute("INSERT INTO owners VALUES(?,?,?,?,?)", (storage.name, pool, ram, main_pid, session))
            db.execute("INSERT INTO policy VALUES('ram',?)", (ram,))
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                (storage.name, ram, ram, 128 * MIB, 0, "manual", epoch, main_pid, session))
            db.execute("INSERT INTO managed_process_sessions VALUES(?,?,?,1,1,?)", (session, main_pid, birth, "a" * 64))
            db.execute("INSERT INTO managed_process_owners VALUES (?,?)", (session, storage.name))

        with _worker(tmp_path, storage, ledger, session) as (worker_pid, rpc):
            def publish(*, issuer=worker_pid, **changes):
                candidate = {**descriptor, **changes}
                with db:
                    db.execute("DELETE FROM mini_primary_kv_load_handoffs")
                    db.execute("INSERT INTO mini_primary_kv_load_handoffs VALUES(?,?,?,?,?,?,?)",
                        (storage.name, main_pid, session, REQUEST, candidate["ramEpoch"], issuer, json.dumps(candidate)))

            def rows():
                return db.execute("SELECT count(*) FROM mini_primary_kv_load_handoffs").fetchone()[0]

            def refuse(phrase, **kwargs):
                response = rpc("load", **{"config": review, **kwargs})
                assert phrase in response.get("error", {}).get("message", ""), response
                assert root.read_bytes() == before
                with BrainOwnerLease(storage):
                    pass

            refuse("one-shot Main")
            assert rows() == 0
            publish(issuer=worker_pid + 1)
            refuse("one-shot Main")
            assert rows() == 1
            publish(ramEpoch=epoch + 1)
            refuse("current Main CPU resource grant")
            publish(engineDirectoryInode=str(engine.stat().st_ino + 1))
            refuse("engine")
            publish(selectedRootSha256="0" * 64)
            refuse("selected another saved Root")
            publish()
            refuse("reviewed", config={**review, "memoryOffloadBytes": capacity + 1})
            assert rows() == 1
            assert root.read_bytes() == before

            result = rpc("load", config=review)
            assert "result" in result, result
            assert result["result"]["miniPrimaryKv"] == {"selectedRootSha256": digest,
                "coldPageBudgetBytes": capacity, "contextTokens": raw["contextWindowTokens"]}
            assert not rows() and root.read_bytes() == before
            assert "error" in rpc("load", config=review)  # Existing owner cannot re-ACK the old one-shot.
            checkpoint = rpc("checkpoint", operationId="primary-kv-test")
            assert checkpoint.get("result", {}).get("parameterChecksum") == learned, checkpoint
            persisted = root.read_bytes()
            stored = json.loads(persisted)
            assert stored["config"]["working_attention_scratch_budget_bytes"] == capacity
            assert stored["config"]["memory_offload_bytes"] == review["memoryOffloadBytes"]
            assert "miniPrimaryKv" not in stored and "ramEpoch" not in stored["config"]
            with db:
                db.execute("UPDATE active_runtime_ram SET epoch=? WHERE owner=?", (epoch + 1, storage.name))
            stale = rpc("checkpoint", operationId="rejected-old-epoch")
            assert "current Main CPU resource grant" in stale.get("error", {}).get("message", ""), stale
            assert root.read_bytes() == persisted
            assert rpc("unload")["result"]["unloaded"] is True
            with BrainOwnerLease(storage):
                pass
            after = rpc("load", config=review)
            assert "one-shot Main" in after.get("error", {}).get("message", ""), after
            assert root.read_bytes() == persisted and not rows()
            assert rpc("shutdown")["result"] == {"stopping": True}
