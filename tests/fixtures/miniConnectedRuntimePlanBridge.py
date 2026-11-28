"""Build a disposable saved connected Mini selection using the real engine."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import torch

from omni_core.mini_connected_application import save_mini_connected_checkpoint
from omni_core.mini_connected_application_state import open_mini_connected_application_stores
from omni_core.mini_connected_decoder import load_mini_connected_decoder
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.offload import MIB, ResourcePolicy
from tests.engine.test_mini_connected_application import _pagers
from tests.engine.test_mini_connected_sources import parents


root = Path(sys.argv[1]).resolve()
storage = root / "saved-connected-mini"
engine = storage / "engine"
engine.mkdir(parents=True)
declarations = parents.__wrapped__(SimpleNamespace(mktemp=lambda name: root / name))
policy = ResourcePolicy(engine, shared_storage_pool_bytes=64 * MIB, hardware_tier="micro",
    execution_device="cpu", include_accelerator_memory=False)
stage = engine / "mini-connected-sources"
architecture = stage_mini_connected_sources(stage, storage.name, tuple(row[0] for row in declarations), policy=policy)
weights, working = _pagers(root, "main-rcc", policy)
decoder = None
try:
    bank = construct_mini_connected_links(stage, architecture, weights)
    initial = save_mini_connected_checkpoint(storage, architecture, bank)
    decoder = load_mini_connected_decoder(stage, architecture, bank, working, root / "opened-regions")
    decoder.mini_memory.observe_region("mini-region-0", torch.eye(32)[0], event_key="main-rcc-new-learned-owner")
    with open_mini_connected_application_stores(storage, initial, engine / ".main-rcc-controller", policy) as stores:
        vector = torch.tensor([0., -.25, 1.])
        stores.conversation_ledger.append("message", [{"id": "rcc-fixture-turn", "role": "user", "content": "disposable fixture"}])
        stores.replay.append(vector)
        stores.paged_working_memory.append(vector, {"assemblyId": "rcc-fixture-pattern"})
        current = save_mini_connected_checkpoint(storage, architecture, bank, decoder=decoder, application_stores=stores)
    print(json.dumps({"initial": initial, "current": current, "retainedBytes": sum(
        path.stat().st_size for path in (stage / "regions").rglob("*") if path.is_file())}))
finally:
    if decoder is not None:
        decoder.close()
    working.close()
    weights.close()
