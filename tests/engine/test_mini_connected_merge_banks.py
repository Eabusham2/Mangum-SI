"""Exact native link-file transfer; no brain, model, pager, or optimizer is built."""
from hashlib import sha256
import importlib
import json
from pathlib import Path
import struct

import pytest
import torch
from torch import nn

from omni_core.mini_connected_layout import make_mini_connected_architecture, mini_connected_connection_roles
from omni_core.mini_connected_link_checkpoint import _FORMAT
from omni_core.mini_connected_links import _link_layout, _link_path
from omni_core.mini_paged_owner import _stream_sizes
from omni_core.offload import MIB, ResourcePolicy


def _sha(value):
    return sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def _region(index, owner, width):
    roles = {kind: {"path": f"blobs/{_sha(owner + kind)}.safetensors", "bytes": 8,
                    "sha256": _sha(owner + kind), "tensorCount": 1} for kind in ("core", "plasticity", "optimizer")}
    return {"sourceId": owner, "sourceFormatVersion": 8, "path": f"regions/{index}/engine", "hardwareTier": "micro",
            "dModel": width, "vsaDimensions": width, "nativeArchitectureSha256": _sha(owner + "arch"),
            "rootSha256": _sha(owner + "root"), "stateGeneration": _sha(owner + "state"),
            "generationManifestSha256": _sha(owner + "manifest"), "parameterChecksum": _sha(owner + "parameters"),
            "originRootSha256": None, "roles": roles, "closureSha256": _sha(owner + "closure"), "fileCount": 1}


def _layout(name, rows):
    return make_mini_connected_architecture(name, [_region(index, owner, width) for index, (owner, width) in enumerate(rows)])


def _bank(engine, descriptor, seed, revision):
    engine.mkdir(parents=True); (engine / "mini-connected-banks").mkdir()
    path = "mini-connected-banks/" + str(seed) * 32 + ".safetensors"
    streams, owners = {}, {}
    for index, role in enumerate(mini_connected_connection_roles(descriptor)):
        digests = []
        for ordinal, (name, size) in enumerate(_stream_sizes(_link_layout(role), role["bias"]).items()):
            raw = bytes([(seed + 7 * index + ordinal) % 256]) * size
            streams[f"{_link_path(role)}.owner.{name}"] = raw
            digests.append(_sha(raw))
        owners[role["name"]] = [revision + index, digests]
    offset, header = 0, {}
    for name, raw in streams.items():
        header[name] = {"dtype": "U8", "shape": [len(raw)], "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    header["__metadata__"] = {"format": _FORMAT, "plan": descriptor["sha256"],
        "owners": json.dumps(owners, separators=(",", ":"), sort_keys=True), "controls": "{}"}
    data = json.dumps(header, separators=(",", ":")).encode()
    data += b" " * ((-len(data)) % 8)
    raw = struct.pack("<Q", len(data)) + data + b"".join(streams.values())
    (engine / path).write_bytes(raw)
    return {"format": _FORMAT, "descriptorSha256": descriptor["sha256"], "path": path, "sha256": _sha(raw), "bytes": len(raw)}


def _reads(path):
    raw = path.read_bytes(); start = 8 + struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:start]); meta = header.pop("__metadata__")
    return {key: raw[start + value["data_offsets"][0]:start + value["data_offsets"][1]] for key, value in header.items()}, json.loads(meta["owners"])


def _fixture(tmp_path):
    left = _layout("left-graph", [("leaf-a", 16), ("leaf-b", 24)])
    right = _layout("right-graph", [("leaf-c", 20), ("leaf-d", 28)])
    assembled = _layout("target-graph", [("leaf-a", 16), ("leaf-b", 24), ("leaf-c", 20), ("leaf-d", 28)])
    left_engine, right_engine, target_engine = [tmp_path / name / "engine" for name in ("left-graph", "right-graph", "target-graph")]
    left_bank = _bank(left_engine, left, 1, 301)
    right_bank = _bank(right_engine, right, 2, 601)
    template = _bank(target_engine, assembled, 3, 0)
    policy = ResourcePolicy(tmp_path, shared_resource_owner_id="target-graph", shared_storage_pool_bytes=64 * MIB,
        hardware_tier="micro", execution_device="cpu", include_accelerator_memory=False)
    return target_engine, assembled, template, ((left_engine, left, left_bank), (right_engine, right, right_bank)), policy


def test_transplant_keeps_inherited_directed_and_recall_bytes_without_replacing_cross_parent_links(tmp_path):
    target, architecture, template, parents, policy = _fixture(tmp_path)
    module = importlib.import_module("omni_core.mini_connected_merge_banks")
    origins = tuple(module.MiniConnectedBankSelection(*parent) for parent in parents)
    original_target, original_owners = _reads(target / template["path"])
    right_rows, right_owners = _reads(parents[1][0] / parents[1][2]["path"])
    receipt = module.stage_mini_connected_directed_bank(target, architecture, template, origins, policy=policy)
    assert receipt["path"] != template["path"] and _sha((target / receipt["path"]).read_bytes()) == receipt["sha256"]
    streams, owners = _reads(target / receipt["path"])
    for name in ("_mini_packed_weights", "_mini_fp32_masters"):
        assert streams[f"workspace_exchange.bridges.r2_to_r3.owner.{name}"] == right_rows[f"workspace_exchange.bridges.r0_to_r1.owner.{name}"]
        assert streams[f"recall.3.owner.{name}"] == right_rows[f"recall.1.owner.{name}"]
        assert streams[f"workspace_exchange.bridges.r1_to_r2.owner.{name}"] == original_target[f"workspace_exchange.bridges.r1_to_r2.owner.{name}"]
    assert owners["decoder.workspace_exchange.bridges.r2_to_r3"] == right_owners["decoder.workspace_exchange.bridges.r0_to_r1"]
    assert owners["modalities.selector"] == original_owners["modalities.selector"]  # It is not falsely reported as inherited.
    assert all(_sha((engine / bank["path"]).read_bytes()) == bank["sha256"] for engine, _, bank in parents)
    assert _sha((target / template["path"]).read_bytes()) == template["sha256"]


def test_transplant_refuses_ambiguous_leaf_owners_and_changed_parent_bytes(tmp_path):
    target, architecture, template, parents, policy = _fixture(tmp_path)
    module = importlib.import_module("omni_core.mini_connected_merge_banks")
    left, right = (module.MiniConnectedBankSelection(*parent) for parent in parents)
    with pytest.raises(ValueError, match="owner|overlap|distinct"):
        module.stage_mini_connected_directed_bank(target, architecture, template, (left, left), policy=policy)
    parent_path = Path(right.engine) / right.receipt["path"]
    with parent_path.open("r+b") as stream:
        stream.seek(-1, 2); stream.write(b"\xff")
    with pytest.raises(ValueError, match="checksum"):
        module.stage_mini_connected_directed_bank(target, architecture, template, (left, right), policy=policy)
    assert list((target / "mini-connected-banks").iterdir()) == [target / template["path"]]


def test_cancelled_transplant_retires_only_its_unpublished_output(tmp_path):
    target, architecture, template, parents, policy = _fixture(tmp_path)
    module = importlib.import_module("omni_core.mini_connected_merge_banks")
    origins = tuple(module.MiniConnectedBankSelection(*parent) for parent in parents)
    bank_path = target / "mini-connected-banks"
    with pytest.raises(InterruptedError):
        module.stage_mini_connected_directed_bank(target, architecture, template, origins, policy=policy,
            cancelled=lambda: len(tuple(bank_path.iterdir())) == 2)
    assert list(bank_path.iterdir()) == [target / template["path"]]
    assert _sha((target / template["path"]).read_bytes()) == template["sha256"]


def _approved_parent(descriptor, selected_bank, suffix="3", *, extra=None):
    root = {"format": "omni-mini-connected-engine", "formatVersion": 1, "brain_id": descriptor["graphId"],
        "architectureSha256": descriptor["sha256"], "selectedLinkBank": selected_bank,
        "applicationState": {role: {"path": f"mini-connected-state/{suffix * 32}/{role}.sqlite3", "bytes": 4096,
            "sha256": _sha(role + suffix)} for role in ("conversation", "replay", "working")},
        "selectedRegions": [{"index": i, "parentRootSha256": region["rootSha256"],
            **{role: {"path": f"mini-connected-live/{suffix * 32}/{i}-{role}.safetensors", "bytes": 256,
                "sha256": _sha(f"{suffix}-{i}-{role}")} for role in ("core", "activity")}}
                for i, region in enumerate(descriptor["regions"])]}
    if extra:
        root.update(extra)
    raw = json.dumps(root, separators=(",", ":"), ensure_ascii=False).encode()
    return descriptor, raw, _sha(raw)


def test_mixed_flatten_keeps_a_real_solo_leaf_between_unchanged_selector_groups(tmp_path):
    from omni_core.mini_connected_merge import _retained_merge_parents
    from omni_core.mini_connected_merge_sources import MiniConnectedSoloLift, plan_mini_connected_flatten

    _, _, _, parents, _ = _fixture(tmp_path)
    receipts = {role: {"path": path, "bytes": 4096, "sha256": _sha(role)} for role, path in (
        ("conversation", "conversation.sqlite3"), ("replay", "state/replay.sqlite3"), ("working", "state/working-memory.sqlite3"))}
    solo = {"format": "omni-cortex-engine", "release_format": "stable-1.0", "brain_id": "solo-leaf"}
    raw = json.dumps(solo).encode()
    region = {**_region(0, "solo-leaf", 24), "rootSha256": _sha(raw)}
    left = _approved_parent(parents[0][1], parents[0][2], "1")
    right = _approved_parent(parents[1][1], parents[1][2], "2")
    lifted = MiniConnectedSoloLift(region, receipts)
    plan = plan_mini_connected_flatten("target-graph", (left, (lifted, raw, _sha(raw)), right))
    assert [row.ancestor["sourceId"] for row in plan.regions] == ["leaf-a", "leaf-b", "solo-leaf", "leaf-c", "leaf-d"]
    assert _retained_merge_parents(plan.architecture) == (("left-graph", left[2]), ("solo-leaf", _sha(raw)), ("right-graph", right[2]))
    assert [(group["sourceGraphId"], group["firstRegion"], group["regionCount"]) for group in plan.architecture["inheritedModalitySelectors"]] == [
        ("left-graph", 0, 2), ("right-graph", 3, 2)]
    assert plan.parents[1].selected_root == solo and plan.parents[1].application_state == receipts
    assert plan.regions[2].overlay is None and plan.regions[2].ancestor["roles"] == region["roles"]
    with pytest.raises(ValueError, match="overlap|distinct"):
        plan_mini_connected_flatten("target-graph", (left, (MiniConnectedSoloLift({**region, "sourceId": "leaf-a"}, receipts),
            json.dumps({**solo, "brain_id": "leaf-a"}).encode(), _sha(json.dumps({**solo, "brain_id": "leaf-a"}).encode())), right))


def test_flatten_plan_offsets_exact_regional_selections_and_keeps_parent_application_provenance(tmp_path):
    _, architecture, _, parents, _ = _fixture(tmp_path)
    module = importlib.import_module("omni_core.mini_connected_merge_sources")
    left, right = [_approved_parent(parent[1], parent[2], str(i)) for i, parent in enumerate(parents, 1)]
    plan = module.plan_mini_connected_flatten("target-graph", (left, right))
    assert plan.architecture["regions"] == architecture["regions"]
    assert plan.architecture["links"] == architecture["links"]
    assert plan.architecture["modalitySelector"]["initialization"] == "littlebit-zero-v1"
    assert [(group["firstRegion"], group["regionCount"], group["selector"]["columns"])
        for group in plan.architecture["inheritedModalitySelectors"]] == [(0, 2, 40), (2, 2, 48)]
    assert [item.brain_id for item in plan.parents] == ["left-graph", "right-graph"]
    assert [item.first_region for item in plan.parents] == [0, 2]
    assert plan.parents[1].root_sha256 == right[2]
    assert plan.parents[1].application_state["working"]["sha256"] == _sha("working2")
    assert plan.parents[1].selected_bank == parents[1][2]
    assert plan.parents[1].selector["columns"] == 48
    leaf = plan.regions[3]
    assert (leaf.source_brain_id, leaf.source_index, leaf.target_index) == ("right-graph", 1, 3)
    assert leaf.ancestor["path"] == "regions/3/engine" and leaf.ancestor["sourceId"] == "leaf-d"
    assert leaf.overlay["core"]["path"] == f"mini-connected-live/{'2' * 32}/1-core.safetensors"
    assert leaf.overlay["activity"]["sha256"] == _sha("2-1-activity")


def test_flatten_plan_refuses_changed_root_foreign_overlay_or_active_execution(tmp_path):
    _, _, _, parents, _ = _fixture(tmp_path)
    module = importlib.import_module("omni_core.mini_connected_merge_sources")
    left, right = [_approved_parent(parent[1], parent[2], str(i)) for i, parent in enumerate(parents, 1)]
    with pytest.raises(ValueError, match="Root"):
        module.plan_mini_connected_flatten("target-graph", (left, (right[0], right[1] + b"\n", right[2])))
    overlay = json.loads(right[1])["selectedRegions"]
    overlay[0]["parentRootSha256"] = _sha("another ancestor")
    wrong = _approved_parent(right[0], parents[1][2], "2", extra={"selectedRegions": overlay})
    with pytest.raises(ValueError, match="ancestor"):
        module.plan_mini_connected_flatten("target-graph", (left, wrong))
    suspended = _approved_parent(right[0], parents[1][2], "2", extra={"connectedExecution": {}})
    with pytest.raises(ValueError, match="retained execution"):
        module.plan_mini_connected_flatten("target-graph", (left, suspended))


def test_stage_binds_directed_output_to_exact_parent_root_files_and_never_publishes_root(tmp_path):
    target, _, _, parents, policy = _fixture(tmp_path)
    module = importlib.import_module("omni_core.mini_connected_merge_sources")
    expected, approved = [], []
    for index, (engine, descriptor, bank) in enumerate(parents, 1):
        stage = engine / "mini-connected-sources"
        stage.mkdir()
        (stage / "mini-connected-sources.json").write_text(json.dumps(descriptor), encoding="utf-8")
        _, raw, digest = _approved_parent(descriptor, bank, str(index))
        (engine / "brain.json").write_bytes(raw)
        expected.append(module.FrozenMiniConnectedMergeInput(engine, descriptor["graphId"], digest))
        approved.append((descriptor, raw, digest))
    architecture = module.plan_mini_connected_flatten("target-graph", tuple(approved)).architecture
    target = tmp_path / "private-candidate" / "target-graph" / "engine"
    template = _bank(target, architecture, 3, 0)
    plan, receipt = module.stage_exact_mini_connected_nested_links(target, "target-graph", template, tuple(expected), policy=policy)
    assert not (target / "brain.json").exists()
    assert [parent.root_sha256 for parent in plan.parents] == [parent.root_sha256 for parent in expected]
    assert _sha((target / receipt["path"]).read_bytes()) == receipt["sha256"]
    streams, owners = _reads(target / receipt["path"])
    for index, (engine, _, selected) in enumerate(parents):
        original, seals = _reads(engine / selected["path"])
        for name in ("_mini_packed_weights", "_mini_fp32_masters", "_mini_packed_bias"):
            assert streams[f"inherited_modality_selectors.{index}.owner.{name}"] == original[f"modality_selector.owner.{name}"]
        assert owners[f"modalities.inherited_selectors.{index}"] == seals["modalities.selector"]
    input_root = expected[1].engine / "brain.json"
    input_root.write_bytes(input_root.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Root"):
        module.stage_exact_mini_connected_nested_links(target, "target-graph", template, tuple(expected), policy=policy)
    assert sorted(path.name for path in (target / "mini-connected-banks").iterdir()) == sorted(
        (Path(template["path"]).name, Path(receipt["path"]).name))
    (target / "brain.json").write_bytes(b"already installed")
    with pytest.raises(ValueError, match="unpublished"):
        module.stage_exact_mini_connected_nested_links(target, "target-graph", template, tuple(expected), policy=policy)
    assert (target / "brain.json").read_bytes() == b"already installed"


def test_grouped_selector_routes_each_exact_inherited_feature_block_in_original_order():
    from omni_core.mini_connected_links import _MiniGroupedModalitySelector

    class ScoredFixture(nn.Module):
        def __init__(self, values, columns=None):
            super().__init__()
            self.values, self.columns = torch.tensor(values, dtype=torch.float32), columns

        def forward(self, value):
            if self.columns is not None:
                assert value.tolist() == [self.columns]
            return self.values.unsqueeze(0)

    joint = ScoredFixture([0, 0, 0, 0, 0, 0])
    left = ScoredFixture([10, 20, 30, 40], [1, 2, 3, 4, 5])
    left_child = ScoredFixture([4, 5], [4, 5])
    right = ScoredFixture([50, 60], [6, 7, 8])
    declarations = ({"firstRegion": 0, "regionCount": 4}, {"firstRegion": 2, "regionCount": 2},
        {"firstRegion": 4, "regionCount": 2})
    route = _MiniGroupedModalitySelector(joint, (1, 2, 1, 1, 2, 1), declarations, (left, left_child, right))
    assert route(torch.tensor([[1., 2., 3., 4., 5., 6., 7., 8.]])).tolist() == [[10., 20., 34., 45., 50., 60.]]


def test_nested_birth_stages_exact_regional_core_and_activity_under_one_remapped_cohort(tmp_path):
    target, _, _, parents, policy = _fixture(tmp_path)
    module = importlib.import_module("omni_core.mini_connected_merge_sources")
    approved, locations, expected = [], {}, []
    for index, (engine, descriptor, bank) in enumerate(parents, 1):
        locations[descriptor["graphId"]] = engine
        overlays = json.loads(_approved_parent(descriptor, bank, str(index))[1])["selectedRegions"]
        for item in overlays:
            payloads = []
            for role in ("core", "activity"):
                receipt = item[role]; path = engine / receipt["path"]
                path.parent.mkdir(exist_ok=True, parents=True)
                data = f"native fixture {index} slot {item['index']} {role}".encode()
                path.write_bytes(data)
                receipt.update(bytes=len(data), sha256=_sha(data))
                payloads.append(data)
            expected.append(tuple(payloads))
        approved.append(_approved_parent(descriptor, bank, str(index), extra={"selectedRegions": overlays}))
    plan = module.plan_mini_connected_flatten("target-graph", tuple(approved))
    selected = module.stage_mini_connected_nested_birth_overlays(target, plan, locations, policy=policy)
    assert [entry["index"] for entry in selected] == [0, 1, 2, 3]
    assert len({entry[role]["path"].rsplit("/", 1)[0] for entry in selected for role in ("core", "activity")}) == 1
    for index, (entry, payloads) in enumerate(zip(selected, expected, strict=True)):
        for role, data in zip(("core", "activity"), payloads, strict=True):
            path = target / entry[role]["path"]
            assert path.name == f"{index}-{role}.safetensors" and path.read_bytes() == data
            assert entry[role]["sha256"] == _sha(data)
    assert not (target / "brain.json").exists()
    right = plan.regions[-1]
    (locations[right.source_brain_id] / right.overlay["core"]["path"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="size|checksum"):
        module.stage_mini_connected_nested_birth_overlays(target, plan, locations, policy=policy)
    assert len(tuple((target / "mini-connected-live").iterdir())) == 1


def test_nested_birth_adopts_current_connected_parent_conversation_as_passive_original_history(tmp_path):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_merge_sources import plan_mini_connected_flatten
    from omni_core import mini_connected_conversation

    target, _, _, parents, policy = _fixture(tmp_path)
    approved, locations, selected = [], {}, {}
    for index, (engine, descriptor, bank) in enumerate(parents, 1):
        owner = descriptor["graphId"]
        locations[owner] = engine
        state = json.loads(_approved_parent(descriptor, bank, str(index))[1])["applicationState"]
        path = engine / state["conversation"]["path"]
        path.parent.mkdir(parents=True, mode=0o700)
        ledger = NeuralConversationLedger(path, owner)
        try:
            ledger.append("message", [{"id": f"new-after-assembly-{index}", "role": "human", "content": f"selected original note {index}",
                "created_at": f"2026-10-05T11:12:1{index}.000Z", "turn_id": f"original-turn-{index}"}])
            ledger.connection.execute("PRAGMA journal_mode=DELETE")
        finally:
            ledger.close()
        data = path.read_bytes()
        state["conversation"].update(bytes=len(data), sha256=_sha(data))
        selected[path] = _sha(data)
        parent = _approved_parent(descriptor, bank, str(index), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(parent[1])
        approved.append(parent)
    plan = plan_mini_connected_flatten("target-graph", tuple(approved))
    destination = NeuralConversationLedger(target / "joined.sqlite3", "target-graph")
    try:
        receipt = mini_connected_conversation.adopt_nested_mini_connected_conversation(destination, plan, locations, payer=policy)
        assert receipt["counts"]["inserted"] == 2
        values = [json.loads(row[0]) for row in destination.connection.execute("SELECT payload_json FROM entries ORDER BY sequence")]
        assert [item["content"] for item in values] == ["selected original note 1", "selected original note 2"]
        assert [item["mergeOriginal"]["id"] for item in values] == ["new-after-assembly-1", "new-after-assembly-2"]
        assert all(item["id"] != item["mergeOriginal"]["id"] for item in values)
        assert all(_sha(path.read_bytes()) == digest for path, digest in selected.items())
    finally:
        destination.close()


def test_nested_application_staging_keeps_original_selected_images_outside_active_engine_scope(tmp_path):
    import sqlite3
    from omni_core import mini_connected_merge_sources as module

    target, _, _, parents, policy = _fixture(tmp_path)
    approved, locations, originals = [], {}, {}
    for index, (engine, descriptor, bank) in enumerate(parents, 1):
        owner = descriptor["graphId"]
        locations[owner] = engine
        state = json.loads(_approved_parent(descriptor, bank, str(index))[1])["applicationState"]
        originals[owner] = {}
        for role, receipt in state.items():
            path = engine / receipt["path"]
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            database = sqlite3.connect(path)
            try:
                database.execute("CREATE TABLE source(payload TEXT)")
                database.execute("INSERT INTO source VALUES (?)", (f"exact {owner} {role}",))
                database.commit()
            finally:
                database.close()
            raw = path.read_bytes()
            receipt.update(bytes=len(raw), sha256=_sha(raw))
            originals[owner][role] = raw
        original = _approved_parent(descriptor, bank, str(index), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(original[1]); approved.append(original)
    plan = module.plan_mini_connected_flatten("target-graph", tuple(approved))
    private = target.parent / "merge"
    private.mkdir()
    staged = module.stage_mini_connected_nested_application_inputs(private, plan, locations, policy=policy)
    assert not (target / "mini-connected-state").exists() and not (target / "brain.json").exists()
    for owner, roles in originals.items():
        for role, raw in roles.items():
            assert (staged / owner / f"{role}.sqlite3").read_bytes() == raw


def test_mixed_birth_overlay_copies_the_exact_baseline_liquid_stream_only(tmp_path):
    from omni_core import mini_connected_merge_sources as module

    target, _, _, _, policy = _fixture(tmp_path)
    format8 = tmp_path / "exact-retained-format8"
    format8.mkdir()
    liquid = struct.pack("<ffff", 0.5, -1.25, -0.0, 3.75)
    header = json.dumps({"state.liquid": {"dtype": "F32", "shape": [1, 4], "data_offsets": [0, 16]},
        "state.unrelated": {"dtype": "U8", "shape": [2], "data_offsets": [16, 18]}}, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 8)
    raw = struct.pack("<Q", len(header)) + header + liquid + b"xx"
    (format8 / "plasticity.safetensors").write_bytes(raw)
    original = {"path": "plasticity.safetensors", "bytes": len(raw), "sha256": _sha(raw), "tensorCount": 2}
    output = target / "regional-activity.safetensors"
    receipt = module.stage_mini_connected_baseline_liquid(format8, original, output, 4, policy=policy)
    produced = output.read_bytes(); start = 8 + struct.unpack("<Q", produced[:8])[0]
    assert produced[start:] == liquid and receipt["sha256"] == _sha(produced)
    assert set(json.loads(produced[8:start])) == {"state.liquid"}
    assert (format8 / "plasticity.safetensors").read_bytes() == raw


def test_nested_expert_frontier_keeps_learned_owner_counts_and_original_birth_receipts(tmp_path):
    from omni_core import mini_connected_merge_sources as module

    _, _, _, parents, _ = _fixture(tmp_path)
    approved = []
    for index, (_, descriptor, bank) in enumerate(parents):
        expert = {"format": "omni-mini-connected-expert-growth", "version": 1, "noveltyStreak": index + 1,
            "regions": [{"parentRootSha256": region["rootSha256"], "retainedExpertCount": i + 1}
                        for i, region in enumerate(descriptor["regions"])],
            "births": [{"regionIndex": 1, "expertIndex": 2, "evidenceSha256": _sha(f"exact-parent-birth-{index}")}]}
        approved.append(_approved_parent(descriptor, bank, str(index + 1), extra={"expertGrowth": expert}))
    plan = module.plan_mini_connected_flatten("target-graph", tuple(approved))
    combined = module.combine_mini_connected_nested_expert_growth(plan, (1, 2, 1, 2))
    assert combined["births"] == [{"regionIndex": 1, "expertIndex": 2, "evidenceSha256": _sha("exact-parent-birth-0")},
        {"regionIndex": 3, "expertIndex": 2, "evidenceSha256": _sha("exact-parent-birth-1")}]
    assert plan.parents[1].selected_root["expertGrowth"]["noveltyStreak"] == 2
    assert combined["noveltyStreak"] == 0  # It is a new owner's future scheduling, not inherited learned weights.
    with pytest.raises(ValueError, match="retained|ancestor"):
        module.combine_mini_connected_nested_expert_growth(plan, (1, 3, 1, 2))


def test_nested_depth_frontier_carries_both_actual_grown_regions_under_target_indices(tmp_path):
    from omni_core.mini_connected_depth_growth_state import advance_mini_connected_depth_growth
    from omni_core import mini_connected_merge_sources as module

    _, _, _, parents, _ = _fixture(tmp_path)
    retained = (3, 5, 2, 4)
    approved = []
    for index, (_, descriptor, bank) in enumerate(parents):
        record = advance_mini_connected_depth_growth(None, tuple(region["rootSha256"] for region in descriptor["regions"]),
            retained[2 * index:2 * index + 2], index + 1)
        approved.append(_approved_parent(descriptor, bank, str(index + 1), extra={"depthGrowth": record}))
    plan = module.plan_mini_connected_flatten("target-graph", tuple(approved))
    combined = module.combine_mini_connected_nested_depth_growth(plan, retained)
    assert combined["version"] == 2
    assert [(row["regionIndex"], row["retainedLayers"], row["currentLayers"]) for row in combined["regions"]] == [(1, 5, 6), (3, 4, 6)]
    with pytest.raises(ValueError, match="deepest retained parent"):
        module.combine_mini_connected_nested_depth_growth(plan, (6, 5, 2, 4))


def test_nested_router_frontier_keeps_original_population_plan_and_current_regional_ordinal(tmp_path):
    from omni_core.mini_router_growth import router_growth_root_record
    from omni_core import mini_connected_merge_sources as module

    _, _, _, parents, _ = _fixture(tmp_path)
    approved, exact = [], []
    for i, (_, descriptor, bank) in enumerate(parents):
        roots = tuple(region["rootSha256"] for region in descriptor["regions"])
        record = {"neurons": 80 + i, "planSha256": _sha(f"actual original router {i}")}
        local = router_growth_root_record(roots, ((), (record,)))
        approved.append(_approved_parent(descriptor, bank, str(i + 1), extra={"routerGrowth": local}))
        exact.extend(local["regions"])
    plan = module.plan_mini_connected_flatten("target-graph", tuple(approved))
    assert module.combine_mini_connected_nested_router_growth(plan) == {"format": "omni-mini-connected-router-growth", "version": 1,
        "regions": exact}


def test_nested_empty_application_gate_checks_actual_sqlite_rows_without_reading_live_replay(tmp_path):
    import sqlite3
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_merge_sources import require_nested_mini_empty_application
    from omni_core.mini_connected_replay_queue import _DDL as QUEUE
    from omni_core.offload import DurableReplayBuffer, PagedWorkingMemory

    _, _, _, parents, policy = _fixture(tmp_path)
    engine, architecture, bank = parents[0]
    original = json.loads(_approved_parent(architecture, bank)[1]); state = original["applicationState"]
    paths = {role: engine / receipt["path"] for role, receipt in state.items()}
    paths["conversation"].parent.mkdir(parents=True)
    ledger = NeuralConversationLedger(paths["conversation"], architecture["graphId"])
    ledger.close()
    DurableReplayBuffer(paths["replay"], policy); PagedWorkingMemory(paths["working"], policy)

    def refresh(role):
        db = sqlite3.connect(paths[role])
        try:
            db.execute("PRAGMA journal_mode=DELETE")
        finally:
            db.close()
        raw = paths[role].read_bytes()
        state[role].update(bytes=len(raw), sha256=_sha(raw))

    for role in paths:
        refresh(role)
    assert require_nested_mini_empty_application(engine, original, policy=policy) == 0
    with sqlite3.connect(paths["conversation"]) as db:
        db.execute(QUEUE)
        db.execute("INSERT INTO mini_connected_replay_queue VALUES(1,?)", (json.dumps({"brainId": architecture["graphId"],
            "version": 1, "completed": [_sha("original completed job")], "pending": [], "trainingSteps": 7}, sort_keys=True, separators=(",", ":")),))
    refresh("conversation")
    assert require_nested_mini_empty_application(engine, original, policy=policy) == 7
    with sqlite3.connect(paths["replay"]) as db:
        db.execute("INSERT INTO replay(created_at,sha256,dtype,shape_json,payload) VALUES(?,?,?,?,?)",
            (100.0, _sha("original"), "float32", "[2]", b"unparsed"))
    refresh("replay")
    with pytest.raises(ValueError, match="active replay"):
        require_nested_mini_empty_application(engine, original, policy=policy)


def test_nested_idle_queue_preserves_training_count_without_minting_local_historical_ids(tmp_path):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_merge_replay import stage_nested_mini_training_counter, verify_nested_mini_training_counter

    target, _, _, _, policy = _fixture(tmp_path)
    relative = f"mini-connected-state/{'a' * 32}/conversation.sqlite3"
    path = target / relative
    book = NeuralConversationLedger(path, "target-graph")
    try:
        stage_nested_mini_training_counter(book, "target-graph", 31, policy=policy)
        value, = book.connection.execute("SELECT payload FROM mini_connected_replay_queue").fetchone()
        assert json.loads(value) == {"version": 1, "brainId": "target-graph", "pending": [], "completed": [], "trainingSteps": 31}
        with pytest.raises(ValueError, match="fresh"):
            stage_nested_mini_training_counter(book, "target-graph", 12, policy=policy)
    finally:
        book.close()
    raw = path.read_bytes()
    receipt = {"path": relative, "bytes": len(raw), "sha256": _sha(raw)}
    verify_nested_mini_training_counter(target, "target-graph", receipt, 31, policy=policy)
    with pytest.raises(ValueError, match="counter"):
        verify_nested_mini_training_counter(target, "target-graph", receipt, 30, policy=policy)


def _dialogue_fixture(tmp_path, case):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_controller_state import _DDL, _json
    from omni_core.mini_connected_merge_sources import plan_mini_connected_flatten
    from omni_core.recent_token_activity import RecentTokenActivity, token_hash

    target, _, _, sources, policy = _fixture(tmp_path)
    approved, paths, original, caps, values = [], {}, {}, [], []
    for index, (engine, arch, bank) in enumerate(sources):
        owner = arch["graphId"]
        state = json.loads(_approved_parent(arch, bank)[1])["applicationState"]
        path = engine / state["conversation"]["path"]
        path.parent.mkdir(parents=True)
        book = NeuralConversationLedger(path, owner)
        capacity = (8 if case == "overflow" else 16) + 4 * index
        tokens = [259, 104 + index, 260, 107 + index, 2]
        timestamp = ("2026-11-25T12:03:02Z", "2026-11-25T11:03:00-01:00")[index]
        span = {"tokenCount": len(tokens), "afterimageId": "unknown/afterimage" if case == "afterimage" and index == 0 else ""}
        if case == "duplicate-side" or case == "side" and index == 0:
            span.update(afterimageId="side:" + _sha("original side id"), retainUntilCapacity=True)
        activity = RecentTokenActivity([span]).metadata(tokens)
        context = {"tokenCount": 7, "tokenHash": _sha("original prompt diagnostics " + owner), "updatedAt": timestamp,
            "recentTokenCount": len(tokens), "recentTokenHash": _sha("wrong") if case == "bad-hash" and index == 1 else token_hash(tokens),
            "sensorySlots": int(case == "sensory" and index == 0)}
        if case == "local-exclusion" and index == 1:
            book.append("message", [{"id": "blocked", "role": "human", "content": "fixture", "created_at": timestamp}])
            source, = book.connection.execute("SELECT payload_sha256 FROM entries WHERE entry_key='message:blocked'").fetchone()
            with book.connection as db:
                db.execute("INSERT INTO unlearning_learning_exclusions VALUES(?,?,?,?,?,?)", (_sha("exclusion"), "message:blocked", source, _sha("fixture"), 1, 1))
        try:
            with book.connection as db:
                db.execute(_DDL)
                db.execute("INSERT INTO mini_connected_controller_state VALUES (1,1,?,?,?,?,?,?)",
                    (owner, capacity, index + 3, struct.pack("<5H", *tokens), _json(activity), _json(context)))
            book.connection.execute("PRAGMA journal_mode=DELETE")
        finally:
            book.close()
        raw = path.read_bytes()
        state["conversation"].update(bytes=len(raw), sha256=_sha(raw))
        source = _approved_parent(arch, bank, str(index + 1), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(source[1])
        paths[owner], original[path] = engine, _sha(raw)
        caps.append((owner, capacity))
        values.append(tokens)
        approved.append(source)
    plan = plan_mini_connected_flatten("target-graph", tuple(approved))
    return target, policy, plan, paths, tuple(caps), original, list(reversed(values))


@pytest.mark.parametrize("case", ["valid", "side"])
def test_nested_dialogue_keeps_both_exact_live_token_windows_without_using_history(tmp_path, case):
    from omni_core.mini_connected_application_state import _open_application_stores, _open_mini_connected_genesis_stores, save_application_state
    from omni_core.mini_connected_merge_dialogue import adopt_nested_mini_dialogue, verify_nested_mini_dialogue
    from omni_core.recent_token_activity import token_hash

    engine, policy, plan, paths, caps, original, (first, second) = _dialogue_fixture(tmp_path, case)
    scratch = engine / ".mini-assembly-fixture"
    scratch.mkdir()
    with _open_mini_connected_genesis_stores(engine.parent, scratch / "app", policy) as stores:
        book = stores.conversation_ledger
        proof = adopt_nested_mini_dialogue(book, plan, paths, caps, policy=policy)
        assert proof["tokens"] == 10 and proof["inferenceCount"] == 7
        owner, capacity, count, data, spans, context = book.connection.execute(
            "SELECT brain_id,max_seq_len,inference_count,tokens,activity,current_context FROM mini_connected_controller_state").fetchone()
        assert (owner, capacity, count) == ("target-graph", 16, 7)
        assert data == struct.pack("<10H", *first, *second)
        expected_spans = [{"afterimageId": "", "tokenCount": 5}, {"afterimageId": "", "tokenCount": 5}]
        if case == "side":
            expected_spans[-1].update(afterimageId="side:" + _sha("original side id"), retainUntilCapacity=True)
        assert json.loads(spans)["spans"] == expected_spans
        assert json.loads(context) == {"tokenCount": 10, "tokenHash": token_hash(first + second), "recentTokenCount": 10,
            "recentTokenHash": token_hash(first + second), "sensorySlots": 0, "updatedAt": "2026-11-25T12:03:02Z"}
        assert book.connection.execute("SELECT COUNT(*) FROM entries").fetchone() == (0,)
        selected = save_application_state(engine, stores, policy, None)
    verify_nested_mini_dialogue(engine, "target-graph", selected["conversation"], 16, proof, policy=policy)
    with pytest.raises(ValueError, match="exact.*dialogue"):
        verify_nested_mini_dialogue(engine, "target-graph", selected["conversation"], 16, {**proof, "inferenceCount": 6}, policy=policy)
    with _open_application_stores(engine, scratch / "reopen", policy, selected) as restored:
        assert restored.selected_controller_state.row == (owner, capacity, count, data, spans, context)
    assert not (engine / "brain.json").exists()
    assert all(_sha(path.read_bytes()) == digest for path, digest in original.items())


@pytest.mark.parametrize(("case", "error"), [("overflow", "live.*tokens|window"), ("afterimage", "afterimage"),
    ("sensory", "sensory"), ("bad-hash", "context bindings"), ("local-exclusion", "exclusion"), ("duplicate-side", "ambiguous.*side")])
def test_nested_dialogue_refuses_lossy_or_unproved_source_windows(tmp_path, case, error):
    from omni_core.conversation_ledger import NeuralConversationLedger
    from omni_core.mini_connected_merge_dialogue import adopt_nested_mini_dialogue

    engine, policy, plan, paths, caps, original, _ = _dialogue_fixture(tmp_path, case)
    book = NeuralConversationLedger(engine / "joined.sqlite3", "target-graph")
    try:
        with pytest.raises(ValueError, match=error):
            adopt_nested_mini_dialogue(book, plan, paths, caps, policy=policy)
        assert book.connection.execute("SELECT 1 FROM sqlite_schema WHERE name='mini_connected_controller_state'").fetchone() is None
    finally:
        book.close()
    assert all(_sha(path.read_bytes()) == digest for path, digest in original.items())


def test_nested_latent_replay_embeds_only_exact_parent_features_and_keeps_original_rows(tmp_path):
    import sqlite3
    from omni_core.mini_connected_merge_sources import plan_mini_connected_flatten
    from omni_core import mini_connected_merge_replay as module
    from omni_core.offload import DurableReplayBuffer

    target, _, _, parents, policy = _fixture(tmp_path)
    approved, locations, before, expect_payloads = [], {}, {}, []
    for index, (engine, descriptor, bank) in enumerate(parents):
        owner = descriptor["graphId"]
        width = descriptor["shape"]["dModel"]
        locations[owner] = engine
        state = json.loads(_approved_parent(descriptor, bank, str(index + 1))[1])["applicationState"]
        selected = engine / state["replay"]["path"]
        replay = DurableReplayBuffer(selected, policy)
        tensor = torch.arange(width, dtype=torch.float32) * float(index + 1)
        replay.append(tensor)
        db = sqlite3.connect(selected)
        try: db.execute("PRAGMA journal_mode=DELETE")
        finally: db.close()
        raw = selected.read_bytes()
        state["replay"].update(bytes=len(raw), sha256=_sha(raw))
        before[selected] = _sha(raw)
        original = _approved_parent(descriptor, bank, str(index + 1), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(original[1]); approved.append(original)
        expect_payloads.append(([0.] * 40 if index else []) + tensor.tolist() + ([] if index else [0.] * 48))
    plan = plan_mini_connected_flatten("target-graph", tuple(approved))
    destination = DurableReplayBuffer(target / "replay.sqlite3", policy)
    proof = module.adopt_nested_mini_latent_replay(destination, plan, locations, policy=policy)
    assert proof["rows"] == 2
    assert [value.tolist() for value in destination] == expect_payloads
    assert all(_sha(path.read_bytes()) == digest for path, digest in before.items())
    with pytest.raises(ValueError, match="empty private"):
        module.adopt_nested_mini_latent_replay(destination, plan, locations, policy=policy)


def test_nested_cold_working_page_preserves_wall_age_and_rebinds_region_identity(tmp_path):
    import sqlite3
    from omni_core.mini_connected_merge_sources import plan_mini_connected_flatten
    from omni_core import mini_connected_merge_working as module
    from omni_core.offload import PagedWorkingMemory

    target, _, _, parents, policy = _fixture(tmp_path)
    approved, locations, original_page, original_time = [], {}, None, None
    for index, (engine, descriptor, bank) in enumerate(parents):
        owner = descriptor["graphId"]; locations[owner] = engine
        state = json.loads(_approved_parent(descriptor, bank, str(index + 1))[1])["applicationState"]
        selected = engine / state["working"]["path"]
        working = PagedWorkingMemory(selected, policy)
        if index:
            original_page = working.append(torch.arange(48, dtype=torch.float32), {"id": "a" * 32,
                "assemblyId": f"mini-region-1/{'b' * 24}", "source": "live-image", "salience": 0.45,
                "rehearsals": 2, "enteredAt": "2026-10-05T11:00:00Z", "lastActiveAt": "2026-10-05T11:12:00Z"})
        db = sqlite3.connect(selected)
        try:
            db.execute("PRAGMA journal_mode=DELETE")
            if index:
                original_time = db.execute("SELECT updated_at FROM working_pages").fetchone()[0]
        finally:
            db.close()
        raw = selected.read_bytes()
        state["working"].update(bytes=len(raw), sha256=_sha(raw))
        original = _approved_parent(descriptor, bank, str(index + 1), extra={"applicationState": state})
        (engine / "brain.json").write_bytes(original[1]); approved.append(original)
    plan = plan_mini_connected_flatten("target-graph", tuple(approved))
    destination = PagedWorkingMemory(target / "working.sqlite3", policy)
    staged = module.adopt_nested_mini_cold_working(destination, plan, locations, 4, policy=policy)
    assert staged["rows"] == 1
    db = sqlite3.connect(destination.path)
    try:
        page, assembly, metadata, updated, payload = db.execute("SELECT page_id,assembly_id,metadata_json,updated_at,payload FROM working_pages").fetchone()
        assert page != original_page and assembly == f"mini-region-3/{'b' * 24}" and updated == original_time
        assert json.loads(metadata)["lastActiveAt"] == "2026-10-05T11:12:00Z"
        assert list(struct.unpack("<" + "f" * 88, payload)) == [0.] * 40 + list(map(float, range(48)))
    finally:
        db.close()


def test_nested_interrupted_birth_cleans_only_proven_private_outputs(tmp_path):
    from omni_core.mini_connected_merge import _NestedStageFiles

    engine = tmp_path / "candidate" / "engine"
    engine.mkdir(parents=True)
    (engine.parent / "merge").mkdir()
    staged = _NestedStageFiles(engine)
    bank = staged.mkdir(engine / "mini-connected-banks")
    (bank / "fixture").write_text("partial owned transfer")
    state = staged.mkdir(engine / "mini-connected-state")
    retired = state.with_name("saved-private-output")
    state.rename(retired)
    state.mkdir()
    (state / "do-not-remove").write_text("replacement ownership")
    staged.discard_if_unpublished()
    assert not bank.exists()
    assert (state / "do-not-remove").exists()
    assert retired.is_dir()
    later = _NestedStageFiles(engine)
    bank = later.mkdir(engine / "mini-connected-banks")
    (engine / "brain.json").write_text("Root may already be selected")
    later.discard_if_unpublished()
    assert bank.is_dir()
