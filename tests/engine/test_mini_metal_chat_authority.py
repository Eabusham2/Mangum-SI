import os

from omni_core.acceleration import acceleration_scope
from omni_core.offload import ResourcePolicy
from omni_core.shared_resource_ledger import SharedResourceLedger


def test_selected_metal_chat_grant_is_exact_read_only_and_on_only(tmp_path, monkeypatch):
    from omni_core import mini_metal_chat_authority as authority

    monkeypatch.setattr(authority, "_supported_metal_host", lambda: True)
    session = "11111111-1111-4111-8111-111111111111"
    main_pid, owner, mib = os.getppid(), "mini-metal-selection", 1 << 20
    for field, value in {"OWNER_SESSION": session, "OWNER_SCOPE": "brain-worker-family", "BRAIN_OWNER_ID": owner,
                         "OWNER_PID": str(main_pid), "BRAIN_WORKER_PID": str(os.getpid())}.items():
        monkeypatch.setenv("OMNI_MEMORY_" + field, value)
    ledger = SharedResourceLedger(tmp_path / "quota.sqlite")
    ledger.path.chmod(0o600)
    payer = ResourcePolicy(tmp_path, shared_ledger=ledger, execution_device="cpu", include_accelerator_memory=False)
    monkeypatch.setenv("OMNI_SHARED_RESOURCE_LEDGER", str(ledger.path))
    with ledger._transaction() as db:
        db.execute("CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
        db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT,PRIMARY KEY(owner,device_id))")
        db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)",
                   (owner, 512 * mib, 512 * mib, 0, 1, "manual", 2, main_pid, session))
    with acceleration_scope(True):
        assert authority._selected_grant(payer) is None
        grant = (owner, "mps:0", "mps", "ram:system", 128 * mib, 1, 2, main_pid, session, "a" * 64)
        with ledger._transaction() as db:
            db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)", grant)
        selected = authority._selected_grant(payer)
        assert selected == {
            "owner": owner, "device_id": "mps:0", "execution_device": "mps", "memory_group_id": "ram:system",
            "ceiling": 128 * mib, "shared_with_ram": 1, "epoch": 2, "pid": main_pid, "session": session, "selection_sha256": "a" * 64}
        budget = authority._ChatProjectionBudget(payer, selected)
        topology = {"devices": [{"id": "mps:0", "kind": "gpu", "backend": "mps", "executionDevice": "mps",
            "memoryGroupId": "ram:system", "unifiedMemory": True, "totalBytes": 1024 * mib,
            "recommendedLimitBytes": 512 * mib, "availableBytes": 420 * mib, "nativeComputeSupported": True}]}
        measured, = budget.device_resources.budgets({"systemRamBudgetBytes": 512 * mib, "diskReserveBytes": 0},
            observed_topology=topology)
        assert measured["ceilingBytes"] == 128 * mib and not measured["autoIncrease"]
        with acceleration_scope(False):
            assert authority._selected_grant(payer) is None
        with ledger._transaction() as db:
            db.execute("UPDATE active_runtime_devices SET ceiling=?", (513 * mib,))
        assert authority._selected_grant(payer) is None
        with ledger._transaction() as db:
            db.execute("UPDATE active_runtime_devices SET ceiling=?, epoch=?", (128 * mib, 3))
        assert authority._selected_grant(payer) is None
    assert payer.device_resources is None and payer.execution_device == "cpu"
