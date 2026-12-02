"""Component checks for Basic's saved fast-weight state, without a brain."""
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import torch

path = Path(__file__).resolve().parents[2] / "engine/omni_core/basic_ttt_memory.py"


def test_fast_weights_continue_from_saved_state():
    assert path.is_file(), "Basic has no recurrent fast-weight learner"
    api = runpy.run_path(str(path))
    Memory, encode_state, decode_state, observe, read = (
        api[key] for key in ("Memory", "encode_state", "decode_state", "observe", "read")
    )
    state = Memory.empty()
    lesson = b"report format: PDF. " * 4
    learned = observe(state, lesson)
    assert learned.writes > 0
    assert not torch.equal(learned.linear, state.linear)
    assert not torch.equal(learned.up, state.up)
    assert not torch.equal(read(learned, b"report format: "), read(state, b"report format: "))
    saved = json.loads(json.dumps(encode_state(learned, "source-fence")))
    assert decode_state(saved, "other-fence") is None
    resumed = decode_state(saved, "source-fence")
    torch.testing.assert_close(read(resumed, b"report format: "), read(learned, b"report format: "))
    torch.testing.assert_close(observe(resumed, lesson).linear, observe(learned, lesson).linear)
    # Guided Learn chooses one of four spans; the ordinary learner sees all four.
    source = bytes(range(256))
    assert observe(state, source, guided=True).writes == 1
    assert observe(state, source).writes == 4


def test_layers_share_a_saved_write_and_next_token_loss_uses_native_logits():
    shared = path.with_name("basic_shared_ttt.py")
    assert shared.is_file(), "Basic has no shared decoder-layer memory"
    api = runpy.run_path(str(shared))
    start = api["SharedWeights"].empty()
    x = torch.eye(8)[:4]
    x[3] = 0.5 * (x[0] + x[3])
    base = torch.zeros(4, 256)
    targets = torch.full((4,), 7)

    def forward_window(deeper_values, logits=base):
        work = api["WriteBatch"](start)
        work.add_layer(x, x)
        work.add_layer(x, deeper_values)
        return work.finish(x, logits, targets)

    learned = forward_window(x)
    other = forward_window(-x)
    assert not torch.equal(api["read_latent"](learned, x), api["read_latent"](other, x))
    assert (base == 0).all()
    assert (api["read_scores"](learned, x)[:, 7] > 0).all()
    easy = base.clone()
    easy[:, 7] = 10
    assert api["read_scores"](forward_window(x, easy), x)[:, 7].max() < api["read_scores"](learned, x)[:, 7].min()
    assert not torch.equal(learned.gates, start.gates)
    receipt = json.loads(json.dumps(api["encode_state"](learned, "original")))
    saved = api["decode_state"](receipt, "original")
    torch.testing.assert_close(api["read_latent"](saved, x), api["read_latent"](learned, x))
    assert api["decode_state"](receipt, "forgotten") is None

    shallow = SimpleNamespace(training=False)
    frontier = x[None, None, :, :4]
    binding = api["_READ"].set((None, {id(shallow)}, saved, "saved"))
    try:
        with torch.no_grad():
            assert api["attention"](shallow, frontier, frontier, frontier, torch.zeros_like(frontier)).abs().sum() > 0
            assert api["attention"](SimpleNamespace(training=False), frontier, frontier, frontier,
                                    torch.zeros_like(frontier)).abs().sum() == 0
    finally:
        api["_READ"].reset(binding)
