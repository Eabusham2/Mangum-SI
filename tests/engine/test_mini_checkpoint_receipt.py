import hashlib

from omni_core.persistence import read_json
from tests.engine.test_mini_snapshot_transport import _loaded_mini


def test_worker_checkpoint_acknowledges_selected_mini_without_ternary_export(tmp_path):
    storage = tmp_path / "mini-recovery-point-receipt"
    with _loaded_mini(storage) as (worker, dispatch):
        brain = worker.brains[storage.name]
        receipt = dispatch("checkpoint", operationId="mini-native-recovery")
        root = storage / "engine" / "brain.json"
        metadata = read_json(root)
        assert receipt["formatVersion"] == 4 and receipt["committed"] is True
        assert receipt["brainId"] == storage.name and receipt["operationId"] == "mini-native-recovery"
        assert receipt["metadataSha256"] == hashlib.sha256(root.read_bytes()).hexdigest()
        assert receipt["parameterChecksum"] == brain.parameter_checksum()
        assert receipt["miniState"] == metadata["mini_application_checkpoint"]
        assert receipt["snapshotCreated"] is False and not (root.parent / "snapshots").exists()
        assert not (root.parent / "packed-ternary").exists()
