"""Real bounded tensors and real scope/readout; no decoder construction."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

PACKAGE = "_basic_request_components"
package = ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules[PACKAGE] = package
shared = import_module(PACKAGE + ".basic_shared_ttt")
NeuralStateResourcePause = import_module(PACKAGE + ".offload").NeuralStateResourcePause
SourceCleanupRequired = import_module(PACKAGE + ".unlearning_fence").SourceCleanupRequired
ByteTokenizer = import_module(PACKAGE + ".tokenizer").ByteTokenizer
prompt_with_temporary_user_inputs = import_module(PACKAGE + ".temporary_steering_context").prompt_with_temporary_user_inputs


@pytest.fixture(scope="module")
def adaptation():
    path = Path(package.__path__[0]) / "basic_request_adaptation.py"
    assert path.is_file(), "Basic cannot adapt an admitted request yet"
    return import_module(PACKAGE + ".basic_request_adaptation")


class Budget:
    held = 0
    refuse = False

    def status(self, *, estimated_ram_bytes):
        return {"memoryPressure": False}

    @contextmanager
    def reserve_ram(self, amount, operation):
        if self.refuse:
            raise NeuralStateResourcePause(operation, {})
        self.held += amount
        try:
            yield
        finally:
            self.held -= amount


def fixture(text="abababab"):
    tokenizer = ByteTokenizer.__new__(ByteTokenizer)
    brain = SimpleNamespace(brain_id="basic-test", decoder=SimpleNamespace(training=False), resource_policy=Budget(),
                            tokenizer=tokenizer, config=SimpleNamespace(online_learning=True))
    ids, _ = prompt_with_temporary_user_inputs(tokenizer, text, ("discarded draft",),
        [tokenizer.human_id, *tokenizer.encode("old history"), tokenizer.brain_id],
        capacity=1024, policy=brain.resource_policy)
    prompt = torch.tensor([ids])
    embedded = torch.zeros(1, prompt.shape[1], shared.WIDTH)
    embedded[0, prompt[0] == ord("a") + 3, 0] = 1
    embedded[0, prompt[0] == ord("b") + 3, 0] = -1
    receipt = {"turnId": "turn-1", "inputSha256": hashlib.sha256(text.encode()).hexdigest(),
               "humanMessageId": "human-1", "committed": True}
    return brain, text, prompt, embedded, receipt


def test_admitted_activations_change_only_request_logits_then_retire(adaptation):
    brain, text, prompt, embedded, receipt = fixture()
    parent = shared.SharedWeights.empty()
    parent.weights[3][ord("a"), 0] = 0.8
    parent_expected = parent.weights[3].clone()
    base = torch.linspace(-1, 1, 261).unsqueeze(0)
    rng = torch.get_rng_state()
    mark = shared._READ.set((brain, frozenset(), parent, "parent"))
    try:
        with adaptation.chat_scope(brain), torch.no_grad():
            assert adaptation.generation_binding(brain) is None
            with adaptation.capture_input(brain, text, prompt, receipt):
                adaptation.capture_embeddings(brain.decoder, prompt, embedded)
            after = adaptation.read_logits(brain.decoder, prompt, base)
            assert after[0, ord("a") + 3] > base[0, ord("a") + 3]
            assert after[0, brain.tokenizer.brain_id] == base[0, brain.tokenizer.brain_id]
            assert adaptation.generation_binding(brain) is not None
            assert adaptation.read_logits(object(), prompt, base) is base
        assert adaptation.read_logits(brain.decoder, prompt, base) is base
        assert brain.resource_policy.held == 0 and adaptation.generation_binding(brain) is None
        torch.testing.assert_close(parent.weights[3], parent_expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    finally:
        shared._READ.reset(mark)


def test_request_record_restores_same_delta_without_refitting_generated_tokens(adaptation):
    brain, text, prompt, embedded, receipt = fixture()
    base = torch.zeros(1, 261)
    with adaptation.chat_scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        encoded = adaptation.checkpoint_record(brain)
        binding = adaptation.generation_binding(brain)
        window = torch.cat((prompt, torch.tensor([[100, 101, 99]])), dim=1)
        expected = adaptation.read_logits(brain.decoder, window, base)
        # Lookups use a bounded visible suffix, not positions or earlier rows.
        torch.testing.assert_close(adaptation.read_logits(brain.decoder, window[:, -8:], base), expected)
        assert adaptation.generation_binding(brain) == binding
    with adaptation.chat_scope(brain), torch.no_grad():
        adaptation.restore(brain, encoded, text, prompt, receipt)
        assert adaptation.generation_binding(brain) == binding
        torch.testing.assert_close(adaptation.read_logits(brain.decoder, window, base), expected, rtol=0, atol=0)
    assert brain.resource_policy.held == 0


def test_fit_ignores_history_and_unobserved_activations(adaptation):
    brain, text, prompt, embedded, receipt = fixture()
    def fitted(activations):
        with adaptation.chat_scope(brain), torch.no_grad():
            with adaptation.capture_input(brain, text, prompt, receipt):
                adaptation.capture_embeddings(brain.decoder, prompt, activations)
            return adaptation.generation_binding(brain)
    original = fitted(embedded)
    altered = embedded.clone()
    altered[:, :-len(text) - 1] = 100  # history, draft and current human-role marker
    altered[:, -1] = -100  # future role marker is neither a feature nor a target
    assert original is not None and fitted(altered) == original


def test_refusal_and_error_leave_no_temporary_learner(adaptation):
    brain, text, prompt, embedded, receipt = fixture()
    with adaptation.chat_scope(brain), torch.no_grad():
        with pytest.raises(InterruptedError):
            with adaptation.capture_input(brain, text, prompt, receipt):
                adaptation.capture_embeddings(brain.decoder, prompt, embedded)
                raise InterruptedError("stop")
        assert adaptation.generation_binding(brain) is None
        brain.resource_policy.refuse = True
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        assert adaptation.generation_binding(brain) is None and brain.resource_policy.held == 0
    brain.resource_policy.refuse = False
    with pytest.raises(RuntimeError, match="injected exception"):
        with adaptation.chat_scope(brain), torch.no_grad():
            with adaptation.capture_input(brain, text, prompt, receipt):
                adaptation.capture_embeddings(brain.decoder, prompt, embedded)
            assert adaptation.generation_binding(brain) is not None
            raise RuntimeError("injected exception")
    assert adaptation.generation_binding(brain) is None and brain.resource_policy.held == 0


def test_forgetting_invalidates_active_read_and_rejects_stale_resume(adaptation):
    brain, text, prompt, embedded, receipt = fixture()
    base = torch.zeros(1, 261)
    with adaptation.chat_scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        record = adaptation.checkpoint_record(brain)
        brain.unlearningSourceFence = {"revision": 2, "selectionSha256": "a" * 64}
        assert adaptation.generation_binding(brain) is None
        assert adaptation.read_logits(brain.decoder, prompt, base) is base
    with adaptation.chat_scope(brain), pytest.raises((ValueError, SourceCleanupRequired)):
        adaptation.restore(brain, record, text, prompt, receipt)


def test_mismatched_admitted_bytes_cannot_fit_even_when_suffix_matches(adaptation):
    brain, text, prompt, embedded, receipt = fixture("ab" * 30)
    prompt[0, -len(text) - 1] = ord("X") + 3
    with adaptation.chat_scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        assert adaptation.generation_binding(brain) is None


def test_private_read_only_lives_as_long_as_its_original_request(adaptation):
    brain, text, prompt, embedded, receipt = fixture()
    base = torch.zeros(1, 261)
    with adaptation.chat_scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        read = adaptation.read_binding(brain)
        expected = adaptation.read_logits(brain.decoder, prompt, base)
        with adaptation.private_read_scope(None):
            assert adaptation.read_logits(brain.decoder, prompt, base) is base
            with adaptation.private_read_scope(read):
                torch.testing.assert_close(adaptation.read_logits(brain.decoder, prompt, base), expected)
    with adaptation.private_read_scope(read), torch.no_grad():
        assert adaptation.read_logits(brain.decoder, prompt, base) is base
        assert adaptation.generation_binding(brain) is None


def test_earlier_admitted_material_changes_logits_with_identical_recent_tail(adaptation):
    base = torch.zeros(1, 261)

    def logits(text, read_byte):
        brain, text, prompt, embedded, receipt = fixture(text)
        with adaptation.chat_scope(brain), torch.no_grad():
            with adaptation.capture_input(brain, text, prompt, receipt):
                adaptation.capture_embeddings(brain.decoder, prompt, embedded)
            return adaptation.read_logits(brain.decoder, torch.tensor([[ord(read_byte) + 3]]), base)

    suffix = "ab" * 14
    assert logits("a" * 96 + suffix, "a")[0, ord("a") + 3] > logits("b" * 96 + suffix, "a")[0, ord("a") + 3]
    b = logits("b" * 96 + suffix, "b")
    assert b[0, ord("b") + 3] > logits("a" * 96 + suffix, "b")[0, ord("b") + 3]
    assert logits("bbbX" + "b" * 92 + suffix, "b")[0, ord("X") + 3] > b[0, ord("X") + 3]


def test_existing_learning_policy_can_refuse_request_adaptation(adaptation):
    brain, text, prompt, embedded, receipt = fixture()
    brain.config.online_learning = False
    with adaptation.chat_scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        assert adaptation.generation_binding(brain) is None
        assert brain.resource_policy.held == 0


def test_verified_cache_rebind_uses_same_read_banks_as_resume(adaptation, monkeypatch):
    sensory = import_module(PACKAGE + ".basic_sensory_learning")
    byte = import_module(PACKAGE + ".basic_ttt_memory")
    query = import_module(PACKAGE + ".basic_query_memory")
    # The real scopes only need decoder classes for target discovery here.
    # No packed decoder or native source is allocated by this test.
    model = ModuleType(PACKAGE + ".model")
    model.OmniDecoder = type("OmniDecoder", (), {})
    model.CausalSelfAttention = type("CausalSelfAttention", (), {})
    monkeypatch.setitem(sys.modules, model.__name__, model)
    brain, text, prompt, embedded, receipt = fixture()
    brain.decoder.modules = lambda: ()
    state = replace(shared.SharedWeights.empty(), revision=1)
    setattr(brain, shared.OWNER, shared.encode_state(state, None))

    def signature():
        return query.generation_binding(), shared.generation_binding(brain), adaptation.generation_binding(brain)

    with byte.chat_scope(brain), shared.chat_scope(brain), adaptation.chat_scope(brain), query.scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        record = adaptation.checkpoint_record(brain)
    # The former verified-cache path activated just the temporary overlay.
    checkpoint_scope = getattr(sensory, "basic_chat_read_scope", adaptation.chat_scope)
    with checkpoint_scope(brain):
        adaptation.restore(brain, record, text, prompt, receipt)
        verified_cache_signature = signature()
    with byte.chat_scope(brain), shared.chat_scope(brain), adaptation.chat_scope(brain), query.scope(brain):
        adaptation.restore(brain, record, text, prompt, receipt)
        live_resume_signature = signature()
    assert all(part is not None for part in live_resume_signature)
    assert verified_cache_signature == live_resume_signature


def test_source_verification_obeys_request_reservation(adaptation, monkeypatch):
    brain, text, prompt, embedded, receipt = fixture()
    checks = []
    validate_source = adaptation._source

    def check_charge(*args):
        checks.append(brain.resource_policy.held)
        return validate_source(*args)

    monkeypatch.setattr(adaptation, "_source", check_charge)
    with adaptation.chat_scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        record = adaptation.checkpoint_record(brain)
    with adaptation.chat_scope(brain):
        adaptation.restore(brain, record, text, prompt, receipt)
    assert len(checks) == 2 and min(checks) > 0
    brain.resource_policy.refuse = True
    with adaptation.chat_scope(brain), torch.no_grad():
        with adaptation.capture_input(brain, text, prompt, receipt):
            adaptation.capture_embeddings(brain.decoder, prompt, embedded)
        assert adaptation.generation_binding(brain) is None
        with pytest.raises(NeuralStateResourcePause):
            adaptation.restore(brain, record, text, prompt, receipt)
    assert len(checks) == 2 and brain.resource_policy.held == 0
