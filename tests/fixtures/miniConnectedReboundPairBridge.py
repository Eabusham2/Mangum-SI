"""Make a real native rebound pair in private, disposable test storage."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from runpy import run_path
from shutil import copytree
import sys

from omni_core.mini_connected_pair_rebind import stage_mini_connected_pair_rebind
from omni_core.offload import MIB, ResourcePolicy


root = Path(sys.argv[1]).resolve(strict=True)
current_parent = root / "current"
current_parent.mkdir()
sys.argv[1] = str(current_parent)
run_path(str(Path(__file__).with_name("miniConnectedBirthBridge.py")), run_name="__main__")
current = current_parent / "saved-connected-mini-birth"
origin = root / "origin" / current.name
target = root / "rebound" / "fresh-connected-mini-verification"
target.parent.mkdir()
copytree(current / "engine", origin / "engine")
old_origin = (current / "engine/mini-connected-origin.json").read_bytes()
(origin / "engine/brain.json").write_bytes(old_origin)
old_current = (current / "engine/brain.json").read_bytes()
original_descriptor = json.loads((current / "engine/mini-connected-sources/mini-connected-sources.json").read_bytes())
policy = ResourcePolicy(target.parent, shared_resource_owner_id=target.name, shared_storage_pool_bytes=128 * MIB,
    hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
rebound = stage_mini_connected_pair_rebind(current, origin, target, expected_current_root_sha256=sha256(old_current).hexdigest(),
    expected_origin_root_sha256=sha256(old_origin).hexdigest(), policy=policy)
assert (current / "engine/brain.json").read_bytes() == old_current
assert (origin / "engine/brain.json").read_bytes() == old_origin
print(json.dumps({"receipt": asdict(rebound), "originalDescriptor": original_descriptor}, ensure_ascii=True))
