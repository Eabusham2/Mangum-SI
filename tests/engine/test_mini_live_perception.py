from dataclasses import replace
import hashlib
import io

import pytest
import torch
from PIL import Image

from omni_core.brain import AdaptiveBrain
from omni_core.memory_lifecycle import OrganicMemoryLifecycle
from omni_core.mini_littlebit import unpack_payload
from omni_core.persistence import EventLog
from tests.engine.test_mini_descriptor_boundary import descriptor
from tests.engine.test_mini_native_host import mini_host


@pytest.fixture
def live_brain(tmp_path, mini_host):
    host, weights, policy = mini_host
    brain = AdaptiveBrain.__new__(AdaptiveBrain)
    brain.brain_id = "mini-working-capture"
    brain._mini_native_host = host
    brain.config = replace(host.forest.decoder.config, native_architecture=descriptor())
    brain.device, brain.core_pager, brain.resource_policy = torch.device("cpu"), weights, policy
    for name in ("decoder", "memory_bridge", "idea_adapter", "liquid", "router", "modalities"):
        setattr(brain, name, getattr(host.forest, name))
    brain.memory = host.memory
    brain.liquid_state = torch.zeros(1, brain.config.idea_dim)
    brain.working_memory, brain.workspace_items, brain.current_context = [], [], {}
    brain.memory_lifecycle = OrganicMemoryLifecycle()
    brain.events = EventLog(tmp_path / "events.sqlite3", brain.brain_id)
    try:
        yield brain, host
    finally:
        brain.events.close()


def _packet():
    pixels = bytes((13 * offset + 112) % 256 for offset in range(8 * 8 * 3))
    with io.BytesIO() as stream:
        Image.frombytes("RGB", (8, 8), pixels).save(stream, format="PNG")
        payload = stream.getvalue()
    return dict(modality="image", mime_type="image/png", payload=payload,
                session_id="local-fixture", sequence=2, timestamp_ms=6.0,
                retention="working", settings={"width": 8, "height": 8})


def test_mini_tied_projection_reads_the_changed_packed_factors(mini_host):
    host, weights, _ = mini_host
    bridge = host.forest.memory_bridge
    with bridge.learning(expected_revision=0) as update:
        with torch.no_grad():
            update.training_state.primary.h[0].add_(0.5)
            update.training_state.bias[0].fill_(0.375)
        update.publish()
    row = torch.arange(bridge.out_features, dtype=torch.float32).view(1, -1) / 16
    row[0, 0] = 1
    with bridge.owner.inference(pager=weights) as source:
        layout = source.projection.layout
        assert source.bias is not None and any(source.bias)
        expected = torch.zeros((1, layout.cols), dtype=torch.float64)
        for rank, path in zip(layout.ranks, unpack_payload(layout, source.projection.payload), strict=True):
            t = lambda values: torch.tensor(values, dtype=torch.float64)
            u = t(path.u).reshape(layout.rows, rank)
            v = t(path.v).reshape(rank, layout.cols)
            expected += (((row.double() * t(path.h)) @ u) * t(path.l) @ v) * t(path.g)
    assert bridge.owner.revision == 1 and expected.ne(0).any()
    assert torch.equal(bridge.transpose_projection(row), expected.float())
    assert bridge.owner.revision == 1


def test_working_image_packet_uses_the_same_mini_and_keeps_learned_state(live_brain):
    brain, host = live_brain
    packet = _packet()
    seals = tuple(owner._publication for owner in host.owners())
    response, conditioning = brain.condition_live_packet(None, **packet)
    packet_sha = hashlib.sha256(packet["payload"]).hexdigest()
    assert response["packetSha256"] == packet_sha
    assert response["perception"]["spatialTileEncoder"] == "same-brain-mini-littlebit-image-region"
    assert response["memoryAdmission"] == "working-only" and response["assemblyId"] is None
    assert not response["rawPacketStored"] and not response["datasetCoverageCommitted"]
    assert conditioning.shape == (1, brain.config.idea_dim) and bool(conditioning.isfinite().all())
    assert conditioning.ne(0).any() and not conditioning.requires_grad
    assert [row["source"] for row in brain.workspace_items] == ["live-image"]
    assert brain.events.recent()[0]["payload"]["packetSha256"] == packet_sha
    assert not host.memory.assemblies and tuple(owner._publication for owner in host.owners()) == seals


def test_mini_stop_after_decode_never_admits_live_image(live_brain):
    brain, host = live_brain
    seals = tuple(owner._publication for owner in host.owners())
    checks = iter((False, True))
    with pytest.raises(InterruptedError, match="before admission"):
        brain.observe_live_packet(**_packet(), cancelled=lambda: next(checks))
    assert not brain.working_memory and not brain.current_context and not brain.events.recent()
    assert not brain.liquid_state.any() and tuple(owner._publication for owner in host.owners()) == seals


@pytest.mark.parametrize("retention,mutable,error", [
    ("neural", False, "standalone live image"),
    ("working", True, "immutable packet"),
])
def test_mini_refuses_unqualified_live_capture_before_any_effect(live_brain, retention, mutable, error):
    brain, host = live_brain
    packet = _packet()
    packet["retention"] = retention
    if mutable:
        packet["payload"] = bytearray(packet["payload"])
    seals = tuple(owner._publication for owner in host.owners())
    with pytest.raises(ValueError, match=error):
        brain.condition_live_packet(None, **packet)
    assert not brain.working_memory and not host.memory.assemblies and not brain.events.recent()
    assert tuple(owner._publication for owner in host.owners()) == seals
