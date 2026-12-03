"""Component checks for Basic's saved fast-weight state, without a brain."""
import json
import struct
import sys
from base64 import b64decode, b64encode
from contextlib import nullcontext
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_package = ModuleType("_omni_fast_bank_components")
_package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine/omni_core")]
sys.modules[_package.__name__] = _package


def _bank(name):
    # Avoid the real package initializer: these checks only need small banks.
    return import_module(f"{_package.__name__}.basic_{name}")


def test_fast_weights_continue_from_saved_state():
    api = vars(_bank("ttt_memory"))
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
    api = vars(_bank("shared_ttt"))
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


def _byte_conflict():
    bank = _bank("ttt_memory")
    x = torch.eye(bank.WIDTH)[:1]
    start = bank.Memory.empty()
    first = bank._update(start, (x, torch.tensor([7])))
    return bank, first, (x + torch.eye(bank.WIDTH)[1], torch.tensor([8]))


def test_byte_conflict_preserves_used_weight_without_freezing_unused_weight():
    bank, first, conflict = _byte_conflict()
    assert getattr(first, "protection", None) is not None, "observed CE did not record importance"
    protected = bank._update(first, conflict)
    ordinary = bank._update(replace(first, protection=None), conflict)
    anchor = first.linear[7]
    protected_drift = (protected.linear[7] - anchor).abs()
    ordinary_drift = (ordinary.linear[7] - anchor).abs()
    assert 0 < protected_drift[0] < ordinary_drift[0] * .8
    assert protected_drift[1] > 0
    torch.testing.assert_close(protected_drift[1], ordinary_drift[1], rtol=0, atol=0)
    assert protected.protection.reference[0][7, 0] != protected.linear[7, 0]
    for a, b in zip(protected.momentum, ordinary.momentum):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_opposing_example_gradients_do_not_cancel_importance():
    bank = _bank("ttt_memory")
    x = torch.zeros(2, bank.WIDTH)
    x[:, 1] = torch.tensor([1., -1.])
    state = bank._update(bank.Memory.empty(), (x, torch.tensor([7, 7])))
    assert state.linear[7, 1] == 0
    assert getattr(state, "protection", None) is not None, "Fisher metadata is missing"
    assert state.protection.importance[0][7, 1] > .2
    assert state.protection.importance[0][7, 2] == 0


def _shared_conflict():
    bank = _bank("shared_ttt")
    x = torch.eye(8)[0].repeat(4, 1)
    base = torch.zeros(4, 256)

    def update(before, features, label, sign):
        write = bank.WriteBatch(before)
        write.add_layer(features, sign * features)
        return write.finish(features, base, torch.full((4,), label))

    first = update(bank.SharedWeights.empty(), x, 7, 1)
    return bank, first, lambda before: update(before, x + torch.eye(8)[1], 8, -1)


def test_shared_conflict_protects_association_and_keeps_original_velocity():
    _, first, conflict = _shared_conflict()
    assert getattr(first, "protection", None) is not None, "native K/V and token gradients did not record importance"
    protected = conflict(first)
    plain = conflict(replace(first, protection=None))
    protected_drift = (protected.weights[0] - first.weights[0]).abs()
    plain_drift = (plain.weights[0] - first.weights[0]).abs()
    assert 0 < protected_drift[0, 0] < plain_drift[0, 0] * .8
    assert protected_drift[0, 1] > 0
    torch.testing.assert_close(protected_drift[:, 1], plain_drift[:, 1], rtol=0, atol=0)
    for a, b in zip(protected.velocity, plain.velocity):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def _query_conflict():
    bank = _bank("query_memory")
    generator = torch.Generator().manual_seed(81)
    key, value = (torch.randn(1, 2, 8, 8, generator=generator) * 2 for _ in range(2))
    # Query's native replay branch is the authoritative durable learner.
    owner = SimpleNamespace()
    run = bank._Run(SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=lambda *_: nullcontext())),
                    frozenset({id(owner)}), None, True, None)

    def update(before, target):
        run.durable, run.candidate = before, None
        token = bank._SCOPE.set(run)
        try:
            assert bank.attention_queries(owner, key, key, target, 0) is key
        finally:
            bank._SCOPE.reset(token)
        return run.candidate

    first = update(None, value)
    return bank, first, lambda before: update(before, value.flip(-2)), (key, value.flip(-2))


def test_query_replay_protection_leaves_throwaway_fit_and_unused_factor_plastic():
    bank, first, conflict, data = _query_conflict()
    assert getattr(first, "protection", None) is not None, "durable replay did not record causal MSE gradients"
    ordinary_parent = replace(first, protection=None)
    raw = bank.fit(first, *data)
    assert raw == bank.fit(ordinary_parent, *data)
    assert raw.protection is None
    protected = conflict(first)
    assert protected.down == raw.down and protected.down != first.down
    raw_drift = (torch.tensor(raw.up) - torch.tensor(first.up)).abs()
    protected_drift = (torch.tensor(protected.up) - torch.tensor(first.up)).abs()
    coord = int(first.protection.importance[1].argmax())
    assert 0 < protected_drift[coord] < raw_drift[coord] * .95


def test_query_replay_rejects_nonfinite_objective_even_when_gradient_is_finite():
    bank = _bank("query_memory")
    key = torch.zeros(1, 1, 3, 8)
    values = torch.zeros_like(key)
    values[..., -1, :] = 1e20
    # Finite error derivative against an all-zero available prefix, but its
    # squared loss overflows. Do not accept/discount evidence for that write.
    assert bank.fit(bank.initial(), key, values, durable=True) is None


def _checkpoint_bank(bank_name):
    if bank_name == "byte":
        bank, state, _ = _byte_conflict()
        encode, decode = bank.encode_state, bank.decode_state
    elif bank_name == "shared":
        bank, state, _ = _shared_conflict()
        encode, decode = bank.encode_state, bank.decode_state
    else:
        bank, state, _, _ = _query_conflict()
        encode, decode = bank.pack, bank.unpack
    return bank, state, encode, decode


@pytest.mark.parametrize("bank_name", ["byte", "shared", "query"])
def test_protection_checkpoint_roundtrips_and_rejects_invalid_data(bank_name):
    _, state, encode, decode = _checkpoint_bank(bank_name)
    record = json.loads(json.dumps(encode(state, "current-fence")))
    assert "protection" in record, "accepted bank checkpoint has no protection metadata"
    reopened = decode(record, "current-fence")
    assert encode(reopened, "current-fence") == record
    assert decode(record, "retired-fence") is None
    legacy = {key: val for key, val in record.items() if key != "protection"}
    assert decode(legacy, "current-fence").protection is None
    assert encode(decode(legacy, "current-fence"), "current-fence") == legacy

    for key, damaged in (("reference", float("nan")), ("importance", float("inf")), ("importance", -0.1)):
        raw = b64decode(record["protection"][key])
        incorrect = b64encode(struct.pack("<f", damaged) + raw[4:]).decode("ascii")
        assert decode({**record, "protection": {**record["protection"], key: incorrect}}, "current-fence") is None
    assert decode({**record, "protection": {**record["protection"], "importance": "QUJDRA=="}}, "current-fence") is None
    assert decode({**record, "protection": None}, "current-fence") is None


@pytest.mark.parametrize("bank_name", ["byte", "shared", "query"])
def test_protection_restore_needs_admission_without_changing_legacy_restore(bank_name):
    bank, state, encode, _ = _checkpoint_bank(bank_name)
    record = encode(state, None)
    legacy = {key: value for key, value in record.items() if key != "protection"}

    def reject(size, purpose):
        assert size > 0 and purpose
        raise RuntimeError("resource denied")

    brain = SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=reject))
    bank.restore(brain, legacy)
    assert bank.metadata(brain) == {bank.FIELD: legacy}
    with pytest.raises(RuntimeError, match="resource denied"):
        bank.restore(brain, record)
    assert bank.metadata(brain) == {bank.FIELD: legacy}


@pytest.mark.parametrize("bank_name", ["shared", "query"])
def test_protected_replay_rechecks_source_fence_after_admission(bank_name):
    def reserve(*_):
        # Admission is fallible external work. Do not republish the old
        # replay if ownership changed before its publication lease issued.
        brain.unlearningSourceFence = {"revision": 2, "selectionSha256": "fresh"}
        return nullcontext()

    brain = SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=reserve))
    if bank_name == "shared":
        bank, state, _ = _shared_conflict()
        run = bank._Replay(brain, frozenset(), state, None, 0)
    else:
        bank, state, _, _ = _query_conflict()
        run = bank._Run(brain, frozenset(), None, True, None, candidate=state)
    bank.commit_replay(brain, run)
    assert not hasattr(brain, "_" + bank.FIELD), "retired source replay briefly became authoritative"
