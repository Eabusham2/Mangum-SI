"""Write real first and later connected checkpoints in a disposable owner."""
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

from omni_core.mini_connected_application import save_mini_connected_checkpoint
from omni_core.mini_connected_application_state import _open_mini_connected_genesis_stores, open_mini_connected_application_stores
from omni_core.mini_connected_conversation import adopt_mini_connected_conversation
from omni_core.mini_connected_decoder import load_mini_connected_decoder
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.offload import MIB, ResourcePolicy
from tests.engine.test_mini_connected_application import _pagers
from tests.engine.test_mini_connected_sources import parents


root = Path(sys.argv[1]).resolve(strict=True)
storage = root / "saved-connected-mini-birth"
engine = storage / "engine"
engine.mkdir(parents=True)
originals = parents.__wrapped__(SimpleNamespace(mktemp=lambda name: root / name))
payer = ResourcePolicy(engine, shared_resource_owner_id=storage.name, shared_storage_pool_bytes=64 * MIB,
    hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
stage = engine / "mini-connected-sources"
descriptor = stage_mini_connected_sources(stage, storage.name, tuple(row[0] for row in originals), policy=payer)
weights, working = _pagers(root, "connected-birth", payer)
decoder = None
try:
    bank = construct_mini_connected_links(stage, descriptor, weights)
    scratch = engine / ".mini-assembly-birth-fixture"
    scratch.mkdir()
    with _open_mini_connected_genesis_stores(storage, scratch / "application", payer) as stores:
        adopted = adopt_mini_connected_conversation(stores.conversation_ledger, descriptor, stage, payer=payer)
        assert adopted["counts"]["imported"] == 2
        first = save_mini_connected_checkpoint(storage, descriptor, bank, application_stores=stores)
    scratch.rmdir()
    # Model exactly the Main capture: copy only the already-selected native
    # bytes before any later checkpoint; never reconstruct them from JSON.
    with (engine / "mini-connected-origin.json").open("xb") as birth:
        birth.write((engine / "brain.json").read_bytes())
    decoder = load_mini_connected_decoder(stage, descriptor, bank, working, root / "birth-opened-regions")
    decoder.mini_memory.observe_region("mini-region-0", torch.eye(32)[0], event_key="birth-fixture-later-owner")
    with open_mini_connected_application_stores(storage, first, engine / ".birth-fixture-live", payer) as stores:
        stores.conversation_ledger.append("message", [{"id": "joined-later", "role": "human", "content": "only in current"}])
        stores.replay.append(torch.tensor([0., -.25, 1.]))
        stores.paged_working_memory.append(torch.tensor([.125, .5, 0.]), {"assemblyId": "later-only"})
        save_mini_connected_checkpoint(storage, descriptor, bank, decoder=decoder, application_stores=stores)
finally:
    if decoder is not None:
        decoder.close()
    working.close()
    weights.close()
