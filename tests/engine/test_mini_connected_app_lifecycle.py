from contextlib import closing, nullcontext
import sqlite3
from types import SimpleNamespace

import torch

from omni_core import mini_connected_app_observation as app, mini_connected_lifecycle_runtime as runtime
from tests.engine.test_app_observation import observation


def test_reviewed_app_settles_only_its_new_regional_admission_before_selecting_checkpoint(monkeypatch):
    events = []
    regions = ("mini-region-0", "mini-region-1")
    rows = tuple({"regionId": region, "assembly_id": region + "/" + "a" * 24,
                  "sourceParentId": f"fixture-{index}", "novelty": .3}
        for index, region in enumerate(regions))
    cue = torch.tensor([.25, .5])
    measured = {"idea": torch.tensor([[.25, .5]]), "training": {"loss": 0.}, "spiking": {"spike_rate": 0.}}

    def learned(text, **_):
        events.append(("admit", text))
        return rows

    def preview(text, vector, recalled):
        assert vector is cue and recalled == ()
        events.append(("measure", text))
        return measured

    def settle(_brain, admitted, experience, **options):
        assert admitted is rows and experience is measured
        events.append(("settle", options["source"], options["importance"]))

    monkeypatch.setattr(runtime, "require_regional_lifecycle_sources", lambda *_: None)
    monkeypatch.setattr(runtime, "settle_regional_admissions", settle)
    with closing(sqlite3.connect(":memory:")) as connection:
        worker = object()
        ledger = SimpleNamespace(connection=connection)
        mount = SimpleNamespace(require_checkpoint_authority=lambda *_: None, retiring=False,
            commit_checkpoint=lambda *_a, **_k: events.append(("select",)))
        brain = SimpleNamespace(brain_id="app-native-fixture", _mini_connected_mount=mount,
            _mini_connected_regional_lifecycles={"fixture": object()}, _mini_connected_cortex=SimpleNamespace(region_ids=regions, _descriptor={}),
            conversation=ledger, app_observation_frontier=None, counters={}, _attention_epoch=lambda: 0,
            config=SimpleNamespace(vector_symbolic_memory=False), _preview_chat_experience=preview,
            memory=SimpleNamespace(_learn_admitted_app_text=learned, vector_for_text=lambda _: cue),
            resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext(), require_disk=lambda *_: None))
        monkeypatch.setattr(app, "_selected", lambda active: app._read(active, ledger, 1024 * 1024))
        wire = observation(brain_id=brain.brain_id)
        first = app.admit_mini_connected_app_observation(worker, brain, wire, cancelled=lambda: False)
        duplicate = app.admit_mini_connected_app_observation(worker, brain, wire, cancelled=lambda: False)
        assert first["duplicate"] is False and duplicate["duplicate"] is True
        assert duplicate["frontierSha256"] == first["frontierSha256"]
        assert events == [("admit", "copper leaves drift"), ("measure", "copper leaves drift"),
                          ("settle", "mcp-app", .7), ("select",)]
