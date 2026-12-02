"""Selected format-9 resident F32 activity, without constructing a brain."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import struct
from types import SimpleNamespace

import pytest
import torch

from omni_core.mini_connected_application_state import (_open_application_stores, _open_mini_connected_genesis_stores,
    open_mini_connected_application_stores, save_application_state)
from omni_core.mini_connected_merge_working import _checked_pages, _working_image
from omni_core.offload import MIB, ResourcePolicy


_CLOCK = {"format": "omni-native-activity-clock", "version": 1, "elapsed": 123.5, "paused": True}
_STAMP = "2026-11-27T15:37:00Z"


@pytest.fixture
def selected_workspace(tmp_path):
    from omni_core.mini_connected_resident_working import MiniConnectedResidentWorkingBinding

    engine = tmp_path / "format9-origin" / "engine"
    scratch = engine / ".mini-assembly-fixture"
    scratch.mkdir(parents=True)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="format9-origin", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    binding = MiniConnectedResidentWorkingBinding((("leaf-a", "a" * 64, 2), ("leaf-b", "b" * 64, 3)),
        capacity=4, attention_epoch=7, sensory_slots=2)
    return engine, scratch, policy, binding


def _item(i, source):
    return {"id": str(i) * 32, "assemblyId": f"mini-region-{i - 1}/" + str(i) * 24, "source": source,
        "salience": 0.4, "rehearsals": i, "enteredAt": _STAMP, "lastActiveAt": _STAMP}


def test_selected_f9_work_reopens_exact_resident_bytes_and_retires_without_touching_cold_pages(selected_workspace):
    from omni_core.mini_connected_resident_working import read_mini_connected_resident_working, write_mini_connected_resident_working

    engine, scratch, policy, binding = selected_workspace
    vectors = [torch.tensor([-0.0, 0.125, -4.0, 8.0, 0.0], dtype=torch.float32),
               torch.tensor([3.0, -2.0, 0.75, 0.0, -1.0], dtype=torch.float32)]
    expected_raw = (struct.pack("<5f", -0.0, 0.125, -4.0, 8.0, 0.0), struct.pack("<5f", 3.0, -2.0, 0.75, 0.0, -1.0))
    items = [_item(1, "live-audio"), _item(2, "live-video")]
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "before", policy) as stores:
        page = stores.paged_working_memory.append(torch.ones(5), {**_item(3, "live-image"), "assemblyId": ""})
        write_mini_connected_resident_working(stores.paged_working_memory, binding, vectors, items, _CLOCK)
        selected = save_application_state(engine, stores, policy, None)
    old_image = engine / selected["working"]["path"]
    old_digest = sha256(old_image.read_bytes()).hexdigest()
    with _working_image(engine, engine.parent.name, selected["working"], policy, None) as db:
        restored = read_mini_connected_resident_working(db, binding, policy=policy, extent=selected["working"]["bytes"])
        assert tuple(tensor.numpy().tobytes() for tensor in restored.vectors) == expected_raw
        assert restored.metadata == items and restored.activity_clock == _CLOCK
        with pytest.raises(ValueError, match="resident.*Merge|Merge.*resident"):
            list(_checked_pages(db, 5, 2, policy, None))
    with _open_application_stores(engine, scratch / "after", policy, selected) as stores:
        # Fresh Attention clears resident arrays before the regular writer.
        write_mini_connected_resident_working(stores.paged_working_memory,
            replace(binding, attention_epoch=8, sensory_slots=0), [], [], _CLOCK)
        assert stores.paged_working_memory.count() == 1
        retired = save_application_state(engine, stores, policy, None)
    with _working_image(engine, engine.parent.name, retired["working"], policy, None) as db:
        assert read_mini_connected_resident_working(db, replace(binding, attention_epoch=8, sensory_slots=0),
            policy=policy, extent=retired["working"]["bytes"]) is None
        assert db.execute("SELECT page_id FROM working_pages").fetchone() == (page,)
    assert sha256(old_image.read_bytes()).hexdigest() == old_digest


def test_bare_legacy_sensory_slot_count_never_manufactures_a_resident_payload(selected_workspace):
    from omni_core.mini_connected_resident_working import read_mini_connected_resident_working, write_mini_connected_resident_working

    engine, scratch, policy, binding = selected_workspace
    assert binding.sensory_slots == 2
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "without-residents", policy) as stores:
        write_mini_connected_resident_working(stores.paged_working_memory, binding, [], [], _CLOCK)
        selected = save_application_state(engine, stores, policy, None)
    with _working_image(engine, engine.parent.name, selected["working"], policy, None) as db:
        assert read_mini_connected_resident_working(db, binding, policy=policy, extent=selected["working"]["bytes"]) is None


def test_controller_checkpoint_uses_selected_resident_vectors_and_continues_original_clock_without_a_brain(selected_workspace):
    from omni_core.activity_clock import ActivityClock
    from omni_core.mini_connected_controller_state import restore_mini_connected_controller_state, write_mini_connected_controller_state
    from omni_core.mini_connected_resident_working import read_mini_connected_resident_working, restore_mini_connected_resident_working
    from omni_core.recent_token_activity import RecentTokenActivity
    from omni_core.tokenizer import ByteTokenizer

    engine, scratch, policy, binding = selected_workspace
    owner = engine.parent.name
    config = SimpleNamespace(idea_dim=5, max_seq_len=32, memory_resident_items=4, working_memory_slots=8, vocab_size=261)
    decoder = SimpleNamespace(config=config, regions=tuple(SimpleNamespace(
        identity=SimpleNamespace(parent_id=region, generation_sha256=stamp), config=SimpleNamespace(d_model=width))
        for region, stamp, width in binding.regions))

    def controller(stores, selected, clock):
        # Only the unneeded native decoder and Worker lease are doubles.
        # The real workspace, conversation and Root selection are on disk.
        mount = SimpleNamespace(application_stores=stores, checkpoint=SimpleNamespace(decoder=decoder, selected_root=selected),
            request=SimpleNamespace(worker=SimpleNamespace(brains={})), retiring=False, require_owner=lambda: None)
        brain = SimpleNamespace(_mini_connected_mount=mount, decoder=decoder, config=config, resource_policy=policy,
            brain_id=owner, conversation=stores.conversation_ledger, paged_working_memory=stores.paged_working_memory,
            tokenizer=ByteTokenizer(), recent_token_context=[], recent_token_activity=RecentTokenActivity(),
            _attention_epoch=lambda: binding.attention_epoch, _owned_activity_clock=lambda: clock, counters={"inference_count": 0},
            current_context={"tokenCount": 0, "tokenHash": "", "sensorySlots": 0, "updatedAt": _STAMP},
            working_memory=[], workspace_items=[])
        mount.request.worker.brains[owner] = brain
        return brain

    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        brain = controller(stores, None, ActivityClock(123.5, paused=True))
        item = _item(1, "live-audio")
        brain.working_memory = [torch.tensor([-0.0, 0.25, 2.0, -7.0, 0.5], dtype=torch.float32)]
        brain.workspace_items = [item]
        brain.current_context["sensorySlots"] = 2
        write_mini_connected_controller_state(brain, stores)
        first = save_application_state(engine, stores, policy, None)
    root = {"format": "omni-mini-connected-engine", "brain_id": owner, "applicationState": first}
    (engine / "brain.json").write_text(json.dumps(root))

    now = [1000.0]  # Reopening must not charge the time that the owner was absent.
    with open_mini_connected_application_stores(engine.parent, root, scratch / "reopened", policy) as stores:
        reopened = controller(stores, root, ActivityClock(0.25, clock=lambda: now[0]))
        assert restore_mini_connected_controller_state(reopened, stores)
        restore_mini_connected_resident_working(reopened, stores)
        assert reopened.working_memory[0].numpy().tobytes() == struct.pack("<5f", -0.0, 0.25, 2.0, -7.0, 0.5)
        assert reopened.workspace_items == [item] and reopened.current_context["sensorySlots"] == 2
        now[0] += 4.0
        write_mini_connected_controller_state(reopened, stores)
        next_state = save_application_state(engine, stores, policy, None)
    with _working_image(engine, owner, next_state["working"], policy, None) as db:
        preserved = read_mini_connected_resident_working(db, binding, policy=policy, extent=next_state["working"]["bytes"])
        assert preserved.activity_clock == {**_CLOCK, "elapsed": 127.5, "paused": False}


@pytest.mark.parametrize("case", ["region-order", "epoch", "slot-count", "row-bytes"])
def test_f9_resident_work_refuses_rekeyed_geometry_or_mutated_bytes(selected_workspace, case):
    from omni_core.mini_connected_resident_working import (_TABLE, read_mini_connected_resident_working,
        write_mini_connected_resident_working)

    engine, scratch, policy, binding = selected_workspace
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "original", policy) as stores:
        store = stores.paged_working_memory
        write_mini_connected_resident_working(store, binding, [torch.arange(5, dtype=torch.float32)], [_item(1, "live-audio")], _CLOCK)
        with closing(store._connect()) as db:
            alternative, match = binding, "resident.*binding"
            if case == "region-order":
                alternative = replace(binding, regions=tuple(reversed(binding.regions)))
            elif case == "epoch":
                alternative = replace(binding, attention_epoch=8)
            elif case == "slot-count":
                alternative = replace(binding, sensory_slots=1)
            else:
                with db:
                    db.execute(f"UPDATE {_TABLE} SET payload=? WHERE slot=1", (struct.pack("<5f", 3.0, 1.0, 2.0, 3.0, 4.0),))
                match = "resident.*checksum"
            with pytest.raises(ValueError, match=match):
                read_mini_connected_resident_working(db, alternative, policy=policy, extent=65536)
