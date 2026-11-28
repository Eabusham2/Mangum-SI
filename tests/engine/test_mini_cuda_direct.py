import ctypes as C
import importlib
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from uuid import UUID

import pytest

# Load the real adapter and ledger without importing Omni's brain factory.
_PACKAGE = "_mini_cuda_direct_contract"
_namespace = ModuleType(_PACKAGE)
_namespace.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
sys.modules[_PACKAGE] = _namespace
direct = importlib.import_module(_PACKAGE + ".mini_cuda_direct")
offload = importlib.import_module(_PACKAGE + ".offload")
_ledger = importlib.import_module(_PACKAGE + ".shared_resource_ledger")
SharedQuotaPause, SharedResourceLedger = _ledger.SharedQuotaPause, _ledger.SharedResourceLedger


_UUID = UUID("00000000-0000-0000-0000-00000000000a")
_DEVICE = "cuda:GPU-" + str(_UUID)


def _unified_uuid(index, target):
    if index:
        return 1
    C.memmove(target, _UUID.bytes, 16)
    return 0


def _wddm_budget(budget, used):
    def query(index, expected_uuid, budget_target, used_target):
        assert (index, C.string_at(expected_uuid, 16)) == (0, _UUID.bytes)
        C.cast(budget_target, C.POINTER(C.c_uint64))[0] = budget
        C.cast(used_target, C.POINTER(C.c_uint64))[0] = used
        return 0
    return query


def _fixture(monkeypatch, events):
    identifier = "GPU-00000000-0000-0000-0000-00000000000a"
    monkeypatch.setattr(direct, "_identifier", lambda *args: identifier)
    monkeypatch.setattr(direct, "_nvml_memory", lambda _: (4 << 30, 8 << 30))
    grant = {"execution_device": "cuda:0", "device_id": "cuda:" + identifier,
             "memory_group_id": "cuda:" + identifier, "ceiling": 1 << 30}

    def reserve(owner, device, amount, *, observe):
        assert observe(grant)["remainingBytes"] == 4 << 30
        assert (owner, device, amount) == ("mini", "cuda:0", 392 << 20)
        events.append("reserve")
        return SimpleNamespace(release=lambda: events.append("release"))

    def open_context(index, amount, target):
        assert (index, amount) == (0, 8 << 20)
        events.append("open")
        C.cast(target, C.POINTER(C.c_void_p))[0] = C.c_void_p(1)
        return 0

    def close_context(handle):
        assert handle.value == 1
        events.append("close")
        return 0

    ledger = SimpleNamespace(reserve_device=reserve)
    payer = SimpleNamespace(shared_resource_owner_id="mini", _shared_ledger_instance=ledger)
    facts = SimpleNamespace(require_current=lambda: None)
    return direct._DirectSession(payer, grant, ({"open": open_context, "close": close_context}, facts))


def test_cuda_cold_context_is_admitted_and_retires_before_its_reservation(monkeypatch):
    events = []
    session = _fixture(monkeypatch, events)
    session.open()
    session.close()
    session.close()
    assert events == ["reserve", "open", "close", "release"]


def test_failed_cuda_context_retirement_does_not_release_device_capacity(monkeypatch):
    events = []
    session = _fixture(monkeypatch, events)
    session.open()
    original_close = session.api["close"]
    session.api["close"] = lambda handle: 1
    with pytest.raises(direct._CudaDirectUnretired) as error:
        session.close()
    assert error.value.retirement_owner is session
    assert events == ["reserve", "open"]
    session.api["close"] = original_close
    session.close()
    assert events == ["reserve", "open", "close", "release"]


def test_integrated_cuda_discovery_binds_only_a_measured_linux_host_pool(monkeypatch):
    monkeypatch.setattr(direct.sys, "platform", "linux")
    api = {"devices": lambda: 2, "uuid": lambda *_: 1, "unified_uuid": _unified_uuid}
    monkeypatch.setattr(direct, "direct_artifact", lambda: (api, object()))
    monkeypatch.setattr(direct, "_nvml_memory", lambda _: pytest.fail("integrated CUDA must not use a VRAM counter"))
    (row,) = direct.direct_cuda_topology(lambda: False, host_total=8 << 30, host_available=2 << 30)
    assert (row["id"], row["executionDevice"], row["memoryGroupId"], row["unifiedMemory"], row["totalBytes"],
            row["availableBytes"], row["tensorStorageSupported"]) == (_DEVICE, "cuda:0", "ram:system", True, 8 << 30, 2 << 30, False)
    assert direct.direct_cuda_topology(lambda: False, host_total=8 << 30, host_available=None) == []
    monkeypatch.setattr(direct.sys, "platform", "win32")
    assert direct.direct_cuda_topology(lambda: False, host_total=8 << 30, host_available=2 << 30) == []


def test_windows_integrated_cuda_discovery_uses_wddm_and_does_not_invent_vram(monkeypatch):
    monkeypatch.setattr(direct.sys, "platform", "win32")
    api = {"devices": lambda: 1, "uuid": lambda *_: 1, "unified_uuid": _unified_uuid,
           "windows_budget": _wddm_budget(1536 << 20, 512 << 20)}
    monkeypatch.setattr(direct, "direct_artifact", lambda: (api, object()))
    monkeypatch.setattr(direct, "_nvml_memory", lambda _: pytest.fail("integrated WDDM must not use NVML"))
    (row,) = direct.direct_cuda_topology(lambda: False, host_total=8 << 30, host_available=2 << 30)
    assert (row["id"], row["memoryGroupId"], row["totalBytes"], row["availableBytes"], row["recommendedLimitBytes"],
            row["miniCudaWindowsUma"]) == (_DEVICE, "ram:system", 8 << 30, 1 << 30, 1536 << 20, True)
    api["windows_budget"] = lambda *_: 1
    assert not direct.direct_cuda_topology(lambda: False, host_total=8 << 30, host_available=2 << 30)


def _unified_session(tmp_path, monkeypatch, *, available=2 << 30, platform="linux"):
    monkeypatch.setattr(direct.sys, "platform", platform)
    monkeypatch.setattr(offload, "_linux_memory", lambda: (8 << 30, available))
    monkeypatch.setattr(offload, "_windows_memory", lambda: (8 << 30, available))
    ledger = SharedResourceLedger(tmp_path / "cuda-ledger.sqlite")
    ledger.register_owner("mini", 0, 1 << 30)
    with ledger._transaction() as db:
        db.execute("CREATE TABLE active_runtime_ram(owner TEXT,budget INTEGER,maximum INTEGER,minimum INTEGER,demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT)")
        db.execute("CREATE TABLE active_runtime_devices(owner TEXT,device_id TEXT,execution_device TEXT,memory_group_id TEXT,ceiling INTEGER,shared_with_ram INTEGER,epoch INTEGER,pid INTEGER,session TEXT,selection_sha256 TEXT)")
        db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", ("mini", 1 << 30, 1 << 30, 0, 0, "manual", 1, 10, "main"))
        db.execute("INSERT INTO active_runtime_devices VALUES(?,?,?,?,?,?,?,?,?,?)",
                   ("mini", _DEVICE, "cuda:0", "ram:system", 1 << 30, 1, 1, 10, "main", "a" * 64))
    grant = ledger.device_grant("mini", "cuda:0")
    events = []

    def escrows():
        with ledger._transaction() as db:
            return (db.execute("SELECT bytes FROM leases WHERE owner='mini' AND kind='ram' AND state='pending'").fetchall(),
                    db.execute("SELECT bytes FROM ultra_device_leases WHERE owner='mini' AND memory_group_id='ram:system' AND state='pending'").fetchall())

    def reserve_ram(amount, _purpose, *, _optional_coalesced):
        assert _optional_coalesced is True
        return ledger.reserve("mini", "ram", amount, ram_budget_bytes=1 << 30, observed_ram_bytes=0, verified=True)

    def open_unified(index, expected_uuid, amount, target):
        assert (index, C.string_at(expected_uuid, 16), amount) == (0, _UUID.bytes, 8 << 20)
        assert escrows() == ([(392 << 20,)], [(392 << 20,)])
        events.append("native-open")
        C.cast(target, C.POINTER(C.c_void_p))[0] = C.c_void_p(1)
        return 0

    def close_context(handle):
        assert handle.value == 1
        assert escrows() == ([(392 << 20,)], [(392 << 20,)])
        events.append("native-close")
        return 0

    payer = SimpleNamespace(shared_resource_owner_id="mini", _shared_ledger_instance=ledger, reserve_ram=reserve_ram)
    facts = SimpleNamespace(require_current=lambda: None)
    api = {"uuid": lambda *_: 1, "unified_uuid": _unified_uuid, "open_unified": open_unified, "close": close_context}
    if platform == "win32":
        api["windows_budget"] = _wddm_budget(2 << 30, 0)
    return direct._DirectSession(payer, grant, (api, facts)), escrows, events


def test_integrated_cuda_retains_both_real_escrows_until_native_reset(tmp_path, monkeypatch):
    session, escrows, events = _unified_session(tmp_path, monkeypatch)
    session.open()
    original = session.api["close"]
    session.api["close"] = lambda _: 1
    with pytest.raises(direct._CudaDirectUnretired):
        session.close()
    session.ledger.status(owner="mini", observed_ns=time.time_ns(), verified=True)
    assert escrows() == ([(392 << 20,)], [(392 << 20,)])
    session.api["close"] = original
    session.close()
    assert escrows() == ([], [])
    assert events == ["native-open", "native-close"]


def test_integrated_cuda_refuses_small_live_host_headroom_before_open(tmp_path, monkeypatch):
    session, escrows, events = _unified_session(tmp_path, monkeypatch, available=128 << 20)
    with pytest.raises(SharedQuotaPause, match="physical room"):
        session.open()
    session.close()
    assert escrows() == ([], [])
    assert events == []


def test_windows_cuda_holds_real_ram_and_device_escrows_and_refuses_wddm_pressure(tmp_path, monkeypatch):
    session, escrows, events = _unified_session(tmp_path, monkeypatch, platform="win32")
    session.open()
    assert escrows() == ([(392 << 20,)], [(392 << 20,)])
    session.api["windows_budget"] = _wddm_budget(128 << 20, 192 << 20)
    with pytest.raises(direct._CudaTileUnrepresentable, match="WDDM"):
        session._check_windows_window()
    assert escrows() == ([], []) and events == ["native-open", "native-close"]


def test_integrated_cuda_cannot_borrow_gpu_without_its_ram_escrow(tmp_path, monkeypatch):
    session, escrows, events = _unified_session(tmp_path, monkeypatch)
    ledger = session.ledger
    with ledger.reserve("mini", "ram", 768 << 20, ram_budget_bytes=1 << 30, observed_ram_bytes=0, verified=True):
        with pytest.raises(SharedQuotaPause, match="selected ceiling"):
            session.open()
        assert escrows() == ([(768 << 20,)], [])
        assert events == []
    session.close()
    assert escrows() == ([], [])


def test_integrated_cuda_without_native_open_ack_keeps_original_escrows(tmp_path, monkeypatch):
    session, escrows, _ = _unified_session(tmp_path, monkeypatch)
    session.api["open_unified"] = lambda *_: 0  # A success status without the owned native pointer is unacknowledged.
    with pytest.raises(direct._CudaDirectUnretired):
        session.open()
    with pytest.raises(direct._CudaDirectUnretired):
        session.close()
    assert escrows() == ([(392 << 20,)], [(392 << 20,)])
