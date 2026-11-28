"""Produce an actual Worker-selected image Encode in a disposable Mini pair."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from tests.engine.test_mini_connected_learning import _load_learning
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import Worker


root = Path(sys.argv[1]).resolve(strict=True)
sources = parents.__wrapped__(SimpleNamespace(mktemp=lambda name: root / name))
storage, policy, _, _, original = selected_minis.__wrapped__(root, sources)
selected_root = storage / "engine" / "brain.json"
initial = selected_root.read_text(encoding="utf8")
path = Path(sys.argv[2]).resolve(strict=True)
checksum = sha256(path.read_bytes()).hexdigest()
manifest_id, manifest_hash, *run = sys.argv[3:]
transaction = sha256("\0".join(("omni-dataset-entry-v2" if run else "omni-dataset-entry-v1", *run,
    manifest_id, "0", "0", checksum, "encode")).encode()).hexdigest()
worker = Worker()
try:
    _load_learning(worker, storage, policy, original[selected_root])
    receipt = rpc(worker, storage, "ingest", path=str(path), kind="image", policy="encode", contentHash=checksum,
        transactionKey=transaction, idempotencyKey=transaction, epoch=0, allowReplay=False, committedSqliteSnapshot=False,
        manifestId=manifest_id, manifestHash=manifest_hash, entryIndex=0)
    assert receipt["selectedRootSha256"] != original[selected_root]
finally:
    worker.shutdown({}, None)
print(json.dumps({"brainDirectory": str(storage), "initial": initial, "ack": receipt}))
