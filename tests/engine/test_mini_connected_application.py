from hashlib import sha256

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_connected_decoder import load_mini_connected_decoder
from omni_core.mini_connected_links import construct_mini_connected_links
from omni_core.mini_connected_sources import stage_mini_connected_sources
from omni_core.mini_native_linear import mini_linear_learning
from omni_core.native_core_paging import NativeCorePager
from omni_core.offload import MIB
from omni_core.working_attention_paging import WorkingAttentionPager
from tests.engine.test_mini_connected_sources import parents, policy, _raw_sha


def _pagers(tmp_path, prefix, policy):
    return (
        NativeCorePager(tmp_path / (prefix + "-weights"), cpu_hot_bytes=2 * MIB, accelerator_hot_bytes=0,
            resource_policy=policy, reserve_disk=policy.require_disk),
        WorkingAttentionPager(tmp_path / (prefix + "-work"), resident_budget_bytes=MIB, scratch_budget_bytes=MIB,
            device_tile_budget_bytes=MIB, page_tokens=2, resource_policy=policy),
    )


def test_connected_root_reopens_its_conversation_replay_and_working_pages(tmp_path, parents, policy):
    from omni_core import mini_connected_application as application

    storage = tmp_path / "joined-mini-state"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    stage = engine / "mini-connected-sources"
    descriptor = stage_mini_connected_sources(stage, storage.name, tuple(row[0] for row in parents), policy=policy)
    weights, working = _pagers(tmp_path, "controller", policy)
    message = {"id": "joined-turn-1", "role": "user", "content": "keep this committed turn"}
    latent = torch.tensor([0.0, -0.25, 1.0])
    try:
        links = construct_mini_connected_links(stage, descriptor, weights)
        initial = application.save_mini_connected_checkpoint(storage, descriptor, links)
        with application.open_mini_connected_application_stores(storage, initial, engine / ".test-controller", policy) as live:
            live.conversation_ledger.append("message", [message])
            live.replay.append(latent)
            page = live.paged_working_memory.append(latent, {"assemblyId": "joined-pattern"})
            saved = application.save_mini_connected_checkpoint(storage, descriptor, links, application_stores=live)
            live.conversation_ledger.append("message", [{"id": "pending", "content": "do not restore this"}])
            assert live.conversation_ledger.payload_by_id("message", "pending") is not None
            snapshots = engine / "mini-connected-state"
            prior_files = set(snapshots.glob("*/*.sqlite3"))
            with pytest.raises(InterruptedError):
                application.save_mini_connected_checkpoint(storage, descriptor, links, application_stores=live,
                    cancelled=lambda: any(path not in prior_files for path in snapshots.glob("*/replay.sqlite3")))
            assert set(snapshots.glob("*/*.sqlite3")) == prior_files
        assert not (engine / ".test-controller").exists()
        advanced = application.save_mini_connected_checkpoint(storage, descriptor, links)
        assert advanced["applicationState"] == saved["applicationState"]
        working.close()
        weights.close()
        weights, working = _pagers(tmp_path, "controller-reopened", policy)
        with application.open_mini_connected_checkpoint(storage, weights, working, engine / ".test-regions") as mounted:
            with application.open_mini_connected_application_stores(
                    storage, mounted.selected_root, engine / ".test-reopened", policy) as reopened:
                assert reopened.conversation_ledger.payload_by_id("message", "joined-turn-1") == message
                assert reopened.conversation_ledger.payload_by_id("message", "pending") is None
                assert len(reopened.replay) == 1 and torch.equal(reopened.replay[0], latent)
                assert torch.equal(reopened.paged_working_memory.page_in(page)[0], latent)
        selected = engine / advanced["applicationState"]["conversation"]["path"]
        with selected.open("r+b") as broken:
            broken.seek(-1, 2)
            last = broken.read(1)
            broken.seek(-1, 2)
            broken.write(bytes([last[0] ^ 1]))
        with pytest.raises(ValueError, match="selected application SQLite checksum"):
            with application.open_mini_connected_checkpoint(storage, weights, working, engine / ".test-corrupted"):
                pytest.fail("loaded a compromised saved conversation")
        assert not (engine / ".test-corrupted").exists()
    finally:
        working.close()
        weights.close()


def test_connected_mini_root_selects_a_complete_reopenable_generation(tmp_path, parents, policy, monkeypatch):
    from omni_core import mini_connected_application as application
    from omni_core.mini_connected_application import open_mini_connected_checkpoint, save_mini_connected_checkpoint

    storage = tmp_path / "joined-mini-root"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    stage = engine / "mini-connected-sources"
    selected = stage_mini_connected_sources(stage, storage.name, tuple(row[0] for row in parents), policy=policy)
    weights, working = _pagers(tmp_path, "initial", policy)
    decoder = None
    try:
        links = construct_mini_connected_links(stage, selected, weights)
        decoder = load_mini_connected_decoder(stage, selected, links, working, tmp_path / "initial-regions")
        first = save_mini_connected_checkpoint(storage, selected, links)
        modules = tuple(links.workspace_exchange.bridges.values())
        with mini_linear_learning(tuple((layer, 0) for layer in modules)) as updates:
            loss = links.workspace_exchange.alignment_loss((torch.eye(32)[:1], torch.eye(48)[:1]))
            loss.backward()
            with torch.no_grad():
                for update in updates:
                    latent = update.training_state.primary.l
                    latent.sub_(0.25 * latent.grad)
                    update.publish()
        tokens = torch.tensor([[3, 7, 19]])
        with torch.no_grad(), acceleration_scope(False):
            expected = decoder(tokens)["logits"].clone()
            expected_tokens, _ = decoder.generate(tokens, max_new_tokens=2, seed=73, use_cache=True)
        second = save_mini_connected_checkpoint(storage, selected, links)
        assert first["selectedLinkBank"]["sha256"] != second["selectedLinkBank"]["sha256"]
        assert (engine / first["selectedLinkBank"]["path"]).is_file()
        assert second["brain_id"] == storage.name
        assert second["architectureSha256"] == selected["sha256"]
    finally:
        if decoder is not None:
            decoder.close()
        working.close()
        weights.close()

    weights, working = _pagers(tmp_path, "reopened", policy)
    try:
        with open_mini_connected_checkpoint(storage, weights, working, tmp_path / "reopened-regions") as reopened:
            assert reopened.selected_root == second
            with torch.no_grad(), acceleration_scope(False):
                assert torch.equal(reopened.decoder(tokens)["logits"], expected)
                sample, _ = reopened.decoder.generate(tokens, max_new_tokens=2, seed=73, use_cache=True)
                assert torch.equal(sample, expected_tokens)
            observation = reopened.decoder.mini_memory.observe_region("mini-region-0", torch.eye(32)[0],
                event_key="persist-only-new-joined-observation")
            learned_id = observation["assembly_id"].split("/", 1)[1]
            third = save_mini_connected_checkpoint(storage, selected, reopened.links, decoder=reopened.decoder)
            assert third["selectedLinkBank"]["path"] != second["selectedLinkBank"]["path"]
            assert [entry["index"] for entry in third["selectedRegions"]] == [0, 1]
            previous_root = (engine / "brain.json").read_bytes()
            banks = engine / "mini-connected-banks"
            count = len(tuple(banks.glob("*.safetensors")))
            with pytest.raises(InterruptedError):
                save_mini_connected_checkpoint(storage, selected, reopened.links,
                    cancelled=lambda: len(tuple(banks.glob("*.safetensors"))) > count)
            assert (engine / "brain.json").read_bytes() == previous_root
        working.close()
        weights.close()
        weights, working = _pagers(tmp_path, "learned", policy)
        with open_mini_connected_checkpoint(storage, weights, working, tmp_path / "learned-regions") as learned:
            memories = dict(learned.decoder.mini_memory.iter_memories())
            assert learned_id in {record["id"] for record in memories["mini-region-0"].assemblies}
            assert learned_id not in {record["id"] for record in memories["mini-region-1"].assemblies}
        core = engine / third["selectedRegions"][0]["core"]["path"]
        original_core = core.read_bytes()
        try:
            core.write_bytes(original_core[:-1] + bytes((original_core[-1] ^ 1,)))
            with pytest.raises(ValueError, match="selected regional file checksum"):
                with open_mini_connected_checkpoint(storage, weights, working, tmp_path / "changed-host"):
                    pytest.fail("opened corrupted selected regional state")
            assert not (tmp_path / "changed-host").exists()
        finally:
            core.write_bytes(original_core)
        weights.close()
        working.close()
        weights, working = _pagers(tmp_path, "replaced", policy)
        load = application.load_mini_connected_decoder

        def replace_verified_file(*args, **kwargs):
            copy = core.with_name("unselected-copy")
            copy.write_bytes(original_core)
            copy.replace(core)
            return load(*args, **kwargs)

        with monkeypatch.context() as fixture:
            fixture.setattr(application, "load_mini_connected_decoder", replace_verified_file)
            with pytest.raises(ValueError, match="regional checkpoint changed after verification"):
                with open_mini_connected_checkpoint(storage, weights, working, tmp_path / "replaced-regions"):
                    pytest.fail("accepted a replaced selected regional source")
        # Even valid earlier bank bytes cannot silently replace a selected file.
        path = engine / third["selectedLinkBank"]["path"]
        path.write_bytes((engine / first["selectedLinkBank"]["path"]).read_bytes())
        with pytest.raises(ValueError, match="(digest|checksum|selected link bank)"):
            with open_mini_connected_checkpoint(storage, weights, working, tmp_path / "wrong-regions"):
                pytest.fail("opened an unselected generation")
        assert not (tmp_path / "wrong-regions").exists()
        for source, *_ in parents:
            assert _raw_sha(source["enginePath"] / "brain.json") == source["rootSha256"]
    finally:
        working.close()
        weights.close()


def test_connected_mini_commit_refuses_stale_mount_and_reports_exact_observed_root(tmp_path, parents, policy, monkeypatch):
    from omni_core import mini_connected_application as application

    storage = tmp_path / "joined-commit"
    engine = storage / "engine"
    engine.mkdir(parents=True)
    stage = engine / "mini-connected-sources"
    selected = stage_mini_connected_sources(stage, storage.name, tuple(row[0] for row in parents), policy=policy)
    weights, working = _pagers(tmp_path, "commit", policy)
    decoder = None
    try:
        links = construct_mini_connected_links(stage, selected, weights)
        application.save_mini_connected_checkpoint(storage, selected, links)
        root = engine / "brain.json"
        previous = sha256(root.read_bytes()).hexdigest()
        decoder = load_mini_connected_decoder(stage, selected, links, working, tmp_path / "commit-regions")
        application.save_mini_connected_checkpoint(storage, selected, links)
        current = root.read_bytes()
        stamp = sha256(current).hexdigest()
        assert stamp != previous
        banks = engine / "mini-connected-banks"
        before = set(banks.iterdir())
        with pytest.raises(ValueError, match="mounted .*Root changed"):
            application.commit_mini_connected_checkpoint(storage, selected, links, decoder, expected_root_sha256=previous)
        assert root.read_bytes() == current and set(banks.iterdir()) == before

        write = application.atomic_write_json

        def before_ack(_path, _value):
            raise OSError("fixture stopped before replacement")

        with monkeypatch.context() as fixture:
            fixture.setattr(application, "atomic_write_json", before_ack)
            with pytest.raises(OSError, match="before replacement"):
                application.commit_mini_connected_checkpoint(storage, selected, links, decoder, expected_root_sha256=stamp)
        assert root.read_bytes() == current

        def after_commit(path, value):
            write(path, value)
            raise OSError("fixture lost acknowledgment after replacement")

        with monkeypatch.context() as fixture:
            fixture.setattr(application, "atomic_write_json", after_commit)
            committed = application.commit_mini_connected_checkpoint(storage, selected, links, decoder, expected_root_sha256=stamp)
        assert committed.root_sha256 == sha256(root.read_bytes()).hexdigest() != stamp
        assert len(committed.root["selectedRegions"]) == 2
        assert (engine / committed.root["selectedLinkBank"]["path"]).is_file()
    finally:
        if decoder is not None:
            decoder.close()
        working.close()
        weights.close()
