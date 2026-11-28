import os
import shutil
import subprocess
import sys

import pytest

from omni_core.brain import AdaptiveBrain
from omni_core.offload import MIB
from tests.engine.test_mini_descriptor_boundary import descriptor
from worker import RpcFault, Worker


def _selected_build(storage):
    return {
        "brainId": storage.name,
        "storagePath": str(storage),
        "hardwareTier": "micro",
        "nativeArchitecture": descriptor(),
        "streamId": "mini-build-retry",
        "config": {"architectureChoice": "mini", "device": "cpu", "storagePoolBytes": 64 * MIB},
    }


def _identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino


def test_main_selected_manual_mini_reaches_native_allocation(tmp_path, monkeypatch):
    worker = Worker()
    storage = tmp_path / "mini-manual-build"
    params = _selected_build(storage)
    params["config"].update(workingMemoryMode="manual", workingMemorySlots=128, contextWindowTokens=256)

    def stop_at_allocation(_name, **event):
        assert event["data"]["phase"] == "allocating"
        assert not (storage / "engine" / "brain.json").exists()
        raise InterruptedError("admitted the exact native Mini selection")

    monkeypatch.setattr(worker, "notify", stop_at_allocation)
    with pytest.raises(InterruptedError, match="exact native Mini selection"):
        worker.create(params, request_id=None)
    assert storage.name not in worker.brains and storage.name not in worker._brain_leases


def test_worker_can_retry_an_interrupted_mini_build_without_reusing_its_engine(tmp_path, monkeypatch):
    storage = tmp_path / "mini-interrupted-build"
    storage.mkdir()
    (storage / "brain.json").write_text('{"status":"initializing"}')
    engine = storage / "engine"
    attempts = []

    def stop_at_allocation(*args, **event):
        assert event["data"]["phase"] == "allocating"
        assert not (engine / "brain.json").exists()
        attempts.append(_identity(engine))
        raise InterruptedError("fixture stopped before Mini curriculum")

    def stop_one(parameters):
        worker = Worker()
        monkeypatch.setattr(worker, "notify", stop_at_allocation)
        with pytest.raises(InterruptedError, match="before Mini curriculum"):
            worker.create(parameters, request_id=None)
        assert storage.name not in worker.brains and storage.name not in worker._brain_leases

    params = _selected_build(storage)
    stop_one(params)
    for change in ({"brainId": "another-brain"}, {"modalities": ["audio"]}):
        with pytest.raises(FileExistsError):
            Worker().create({**params, **change}, request_id=None)
        assert _identity(engine) == attempts[0]
    stop_one(params)

    assert len(attempts) == 2 and attempts[0] != attempts[1]
    retained = [path.parent for path in storage.rglob("conversation.sqlite3")
                if _identity(path.parent) == attempts[0]]
    assert len(retained) == 1 and retained[0] != engine
    assert (storage / "brain.json").read_text() == '{"status":"initializing"}'
    assert not (engine / "brain.json").exists()


def test_worker_keeps_lease_until_same_mini_owner_closes(tmp_path, monkeypatch):
    storage = tmp_path / "mini-retry-pending-close"
    worker = Worker()
    params = _selected_build(storage)
    attempts = []
    closes = []
    close = AdaptiveBrain.close

    def stop_at_allocation(*args, **event):
        assert event["data"]["phase"] == "allocating"
        attempts.append(_identity(storage / "engine"))
        raise InterruptedError("fixture stopped before Mini curriculum")

    def fail_first_close(brain):
        closes.append(brain)
        if len(closes) == 1:
            raise OSError("fixture close did not acknowledge retirement")
        return close(brain)

    monkeypatch.setattr(worker, "notify", stop_at_allocation)
    monkeypatch.setattr(AdaptiveBrain, "close", fail_first_close)
    try:
        with pytest.raises(InterruptedError):
            worker.create(params, request_id=None)
        assert storage.name in worker._brain_leases
        with pytest.raises(RpcFault, match="active in another neural worker"):
            Worker().create(params, request_id=None)
        assert len(attempts) == 1 and len(closes) == 1

        with pytest.raises(InterruptedError):
            worker.create(params, request_id=None)
        assert closes[1] is closes[0] and closes[2] is not closes[0]
        assert len(attempts) == 2 and attempts[0] != attempts[1]
        assert storage.name not in worker.brains and storage.name not in worker._brain_leases
    finally:
        # Keep the genuinely allocated host independently recoverable if an
        # assertion stops this test before the second create call.
        if len(closes) == 1:
            close(closes[0])
        worker._release_all_owner_leases()


def test_worker_can_retry_after_proven_original_process_exit(tmp_path, monkeypatch):
    storage = tmp_path / "mini-worker-exit-before-save"
    crashed = subprocess.run(
        [sys.executable, "-c", """
import os
from pathlib import Path
import sys
from tests.engine.test_mini_build_retry import _selected_build
from worker import Worker

worker = Worker()
def stop(*_args, **event):
    assert event["data"]["phase"] == "allocating"
    os._exit(73)

worker.notify = stop
worker.create(_selected_build(Path(sys.argv[1])), request_id=None)
""", str(storage)], capture_output=True, text=True, timeout=20,
        env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    assert crashed.returncode == 73, crashed.stderr
    engine = storage / "engine"
    previous = _identity(engine)
    assert not (engine / "brain.json").exists()

    def stop_retry(*args, **event):
        assert event["data"]["phase"] == "allocating"
        assert _identity(engine) != previous
        raise InterruptedError("fixture stopped retry before Mini curriculum")

    worker = Worker()
    monkeypatch.setattr(worker, "notify", stop_retry)
    with pytest.raises(InterruptedError, match="stopped retry"):
        worker.create(_selected_build(storage), request_id=None)
    assert any(_identity(path.parent) == previous for path in storage.rglob("conversation.sqlite3"))


def test_copied_receipts_do_not_claim_an_unrelated_worker_engine(tmp_path, monkeypatch):
    storage = tmp_path / "mini-swapped-engine"
    params = _selected_build(storage)
    worker = Worker()

    def stop(*args, **event):
        assert event["data"]["phase"] == "allocating"
        raise InterruptedError("fixture stopped before Mini curriculum")

    monkeypatch.setattr(worker, "notify", stop)
    with pytest.raises(InterruptedError):
        worker.create(params, request_id=None)
    engine = storage / "engine"
    genuine = engine.rename(storage / "moved-by-fixture")
    engine.mkdir()
    for receipt in genuine.glob(".mini-build-*.json"):
        shutil.copy2(receipt, engine / receipt.name)
    foreign = engine / "foreign.sqlite3"
    foreign.write_bytes(b"unrelated engine bytes")
    foreign_id = _identity(engine)

    with pytest.raises(FileExistsError):
        worker.create(params, request_id=None)
    assert foreign.read_bytes() == b"unrelated engine bytes" and _identity(engine) == foreign_id
    assert (genuine / "conversation.sqlite3").is_file()
    assert not list(storage.glob(".mini-build-failed-*"))


def test_raced_quarantine_target_is_not_replaced(tmp_path, monkeypatch):
    from omni_core import mini_adaptive_application as application

    storage = tmp_path / "mini-target-race"
    params = _selected_build(storage)
    worker = Worker()

    def stop(*args, **event):
        assert event["data"]["phase"] == "allocating"
        raise InterruptedError("fixture stopped before Mini curriculum")

    monkeypatch.setattr(worker, "notify", stop)
    with pytest.raises(InterruptedError):
        worker.create(params, request_id=None)
    engine = storage / "engine"
    original = _identity(engine)
    directory_identity = application._directory_identity
    inserted = {}

    def install_foreign_target(directory):
        result = directory_identity(directory)
        if directory.path.name.startswith(".mini-build-failed-"):
            target = directory.path / "engine"
            target.mkdir()
            inserted[target] = _identity(target)
        return result

    monkeypatch.setattr(application, "_directory_identity", install_foreign_target)
    with pytest.raises(FileExistsError):
        worker.create(params, request_id=None)
    assert len(inserted) == 1
    for target, identity in inserted.items():
        assert _identity(target) == identity
    assert _identity(engine) == original and (engine / "conversation.sqlite3").is_file()


def test_existing_mini_checkpoint_uses_normal_resume_without_quarantine(tmp_path, monkeypatch):
    from omni_core.config import OmniConfig
    from omni_core.mini_adaptive_application import construct_mini_application

    storage = tmp_path / "mini-committed-resume"
    parameters = _selected_build(storage)
    config = OmniConfig._from_main_selected_mini({**parameters["config"], "hardwareTier": "micro"},
                                                 native_architecture=parameters["nativeArchitecture"])
    original = construct_mini_application(storage.name, storage, config)
    try:
        checksum = original.parameter_checksum()
        original.save()
    finally:
        original.close()
    engine = storage / "engine"
    identity, checkpoint = _identity(engine), (engine / "brain.json").read_bytes()
    prepare = AdaptiveBrain.prepare_native_execution

    def stop_before_origin(brain, *, operation, **kwargs):
        if operation == "ground-up-create-resume":
            assert brain.parameter_checksum() == checksum and _identity(engine) == identity
            raise InterruptedError("fixture reached committed Mini resume")
        return prepare(brain, operation=operation, **kwargs)

    monkeypatch.setattr(AdaptiveBrain, "prepare_native_execution", stop_before_origin)
    with pytest.raises(InterruptedError, match="committed Mini resume"):
        Worker().create(parameters, request_id=None)
    assert (engine / "brain.json").read_bytes() == checkpoint
    assert not list(storage.glob(".mini-build-failed-*"))
