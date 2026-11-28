from hashlib import sha256

import pytest
import torch

from omni_core.acceleration import acceleration_scope
from omni_core.mini_connected_adoption import MiniConnectedLoadPlan, admit_mini_connected_load
from omni_core.offload import MIB
from tests.engine.test_mini_connected_chat_input import _load
from tests.engine.test_mini_connected_sources import parents
from tests.engine.test_mini_connected_worker import rpc, selected_minis
from worker import RpcFault, Worker


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _language_owners(brain):
    return tuple(region.decoder.language_head.owner for region in brain.decoder.regions)


def _load_learning(worker, storage, policy, seal):
    # Exact tested QAT admission; the smaller 1 MiB routing fixture is not
    # evidence that both regional derivative windows fit.
    plan = MiniConnectedLoadPlan(policy, seal, cpu_hot_bytes=2 * MIB, resident_bytes=16 * MIB,
        scratch_bytes=8 * MIB, tile_bytes=2 * MIB, page_tokens=2)
    with admit_mini_connected_load(worker, storage, plan):
        rpc(worker, storage, "load")
    return worker.brains[storage.name]


def test_connected_slow_reply_uses_native_text_and_one_joined_dialogue_before_single_root_selection(selected_minis):
    from omni_core.mini_connected_learning import learn_mini_connected_reply

    storage, payer, _, _, sources = selected_minis
    root = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load_learning(worker, storage, payer, sources[root])
        human, turn = "hi", "mini-learned-reply"
        receipt, _, _ = brain._admit_connected_mini_text_input(human, turn)
        assert receipt["committed"]
        input_root = _digest(root)
        cue = brain.memory.vector_for_text(human)
        prompt = torch.tensor([[brain.tokenizer.bos_id, 107, 108]], dtype=torch.long)
        with acceleration_scope(False), torch.no_grad():
            # A tiny untrained fixture can choose only whitespace or EOS.
            # Feed the learner a real completed nonblank sample of this
            # same joined decoder, not a manufactured target string.
            for seed in (7, 13, 27, 61):
                result, _ = brain.decoder.generate(prompt, seed=seed, max_new_tokens=3,
                                                   printable_only=True, use_cache=False)
                response = brain.tokenizer.decode(result[0, prompt.shape[1]:].tolist())
                if response.strip():
                    break
        assert response.strip()
        observed_rows = []

        def observe_joined(_module, _args, options, output):
            labels = options["labels"]
            assert output["logits"].shape[-1] == 261
            observed_rows.extend(int(token) for token in labels[0] if int(token) != brain.tokenizer.pad_id)

        owners = _language_owners(brain)
        revisions = tuple(owner.revision for owner in owners)
        links = tuple(view.owner for view in brain._mini_connected_mount.checkpoint.links.cortical_exchange.bridges.values())
        link_revisions = tuple(owner.revision for owner in links)
        counter = brain.counters["training_steps"]
        with brain.decoder.register_forward_hook(observe_joined, with_kwargs=True):
            training, pair = learn_mini_connected_reply(brain, human, response, cue, steps=1)
        assert training["language_loss"] > 0 and pair["loss"] > 0
        wanted = [value + brain.tokenizer.byte_offset for value in response.encode("utf-8")] + [brain.tokenizer.eos_id]
        assert observed_rows == wanted and pair["target_tokens"] == len(wanted)
        assert tuple(owner.revision for owner in owners) == tuple(value + 2 for value in revisions)
        assert tuple(owner.revision for owner in links) == tuple(value + 1 for value in link_revisions)
        assert brain.counters["training_steps"] == counter + 2
        assert _digest(root) == input_root  # The learner did not select a regional or reply checkpoint.

        learned = brain.parameter_checksum()
        brain.messages.append({"id": "actual-reply", "role": "brain", "turn_id": turn,
                               "content": response, "created_at": receipt["createdAt"], "attention_epoch": 0})
        saved = brain._mini_connected_mount.commit_checkpoint(worker, brain, "mini-learned-reply-checkpoint")
        assert saved["committed"] and saved["metadataSha256"] == _digest(root) != input_root
        rpc(worker, storage, "unload")
        restored = _load_learning(worker, storage, payer, saved["metadataSha256"])
        assert restored.parameter_checksum() == learned
        assert tuple(owner.revision for owner in _language_owners(restored)) == tuple(value + 2 for value in revisions)
        assert restored.conversation.payload_by_id("message", "actual-reply")["content"] == response
        assert all(_digest(path) == digest for path, digest in sources.items() if path != root)
    finally:
        worker.shutdown({}, None)


def test_partial_connected_training_keeps_previous_root_and_requires_explicit_reopen(selected_minis):
    from omni_core.mini_connected_learning import learn_mini_connected_reply

    storage, payer, _, _, sources = selected_minis
    root = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load(worker, storage, payer, sources[root])
        receipt, _, _ = brain._admit_connected_mini_text_input("hi", "mini-cancel-slow")
        previous_root, previous_weights = _digest(root), brain.parameter_checksum()
        left, right = _language_owners(brain)
        first, second = left.revision, right.revision
        counter = brain.counters["training_steps"]
        cue = brain.memory.vector_for_text("hi")
        mount = brain._mini_connected_mount
        # This is the reply caller's original failure disposition: it owns
        # the sole lease/Root and rejects every warm mutation after failure.
        with pytest.raises(InterruptedError, match="Connected Mini.*learning"):
            try:
                learn_mini_connected_reply(brain, "hi", None, cue, steps=1,
                                           cancelled=lambda: left.revision > first)
            except BaseException:
                mount.retiring = True
                raise
        assert left.revision == first + 1 and right.revision == second
        assert brain.counters["training_steps"] == counter
        assert mount.retiring and _digest(root) == previous_root
        with pytest.raises(RpcFault, match="retir|mount"):
            rpc(worker, storage, "checkpoint", operationId="not-a-recovery")
        rpc(worker, storage, "unload")
        reopened = _load(worker, storage, payer, previous_root)
        assert reopened.parameter_checksum() == previous_weights
        assert reopened._accepted_input_receipt("mini-cancel-slow", receipt["inputSha256"]) == receipt
        assert reopened.conversation.counts()["messageCount"] == 1
    finally:
        worker.shutdown({}, None)


def test_connected_replay_trains_one_stock_overlap_window_at_the_queued_strength(selected_minis, monkeypatch):
    from omni_core import mini_connected_learning as learning
    from omni_core.online_replay import replay_window

    storage, payer, _, _, sources = selected_minis
    root = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load_learning(worker, storage, payer, sources[root])
        text = "AéB"
        receipt, _, _ = brain._admit_connected_mini_text_input(text, "mini-overlap-replay")
        observed = brain.conversation.payload_by_id("message", receipt["humanMessageId"], learning=True)["content"]
        first, next_cursor, done = replay_window(observed, None, 3, brain.tokenizer)
        row, remaining, final = replay_window(observed, next_cursor, 3, brain.tokenizer)
        assert row == [198, 172, 69] and first[-1] == row[0] and not done and not final
        ids = torch.tensor([row], dtype=torch.long)
        cue = brain.memory.vector_for_text(observed)
        before = _digest(root)
        old_steps = brain.counters["training_steps"]
        owners = _language_owners(brain)
        revisions = tuple(owner.revision for owner in owners)
        links = brain._mini_connected_mount.checkpoint.links
        link_revisions = tuple(view.owner.revision for view in links.connection_views())
        real_train = learning.train_mini_text_window
        visited = []

        def record(host, window, source, **options):
            visited.append((host, window, source.clone(), options["learning_rate"]))
            return real_train(host, window, source, **options)

        monkeypatch.setattr(learning, "train_mini_text_window", record)
        with pytest.raises(InterruptedError, match="Connected Mini replay learning"):
            learning.learn_mini_connected_replay_window(brain, ids, cue, replay_strength=.5, cancelled=lambda: True)
        with pytest.raises(ValueError, match="non-replay token"):
            learning.learn_mini_connected_replay_window(brain, torch.tensor([[brain.tokenizer.bos_id,
                brain.tokenizer.human_id]]), cue, replay_strength=.5)
        assert not visited and brain.counters["training_steps"] == old_steps
        assert tuple(owner.revision for owner in owners) == revisions

        metrics = learning.learn_mini_connected_replay_window(brain, ids, cue, replay_strength=.5)
        assert metrics["applied"] is True and metrics["language_loss"] > 0
        assert metrics["replayTargetsVisited"] == 2 and brain.counters["training_steps"] == old_steps + 1
        assert brain._optimizer is None
        assert len(visited) == 2 and all(window is ids and rate == .5 * brain.config.learning_rate
                                         for _, window, _, rate in visited)
        assert torch.equal(torch.cat([source for _, _, source, _ in visited]), cue)
        assert tuple(host.forest.decoder for host, *_ in visited) == tuple(region.decoder for region in brain.decoder.regions)
        assert tuple(owner.revision for owner in owners) == tuple(value + 1 for value in revisions)
        assert tuple(view.owner.revision for view in links.connection_views()) == link_revisions
        assert _digest(root) == before and remaining["phase"] == "text"

        learned = brain.parameter_checksum()
        # Execute the actual connected native row with a positive learning
        # rate below F32 precision, so only a proposal, not bytes, can move.
        brain.config.learning_rate = 1e-300
        unchanged = learning.learn_mini_connected_replay_window(brain, ids, cue, replay_strength=.5)
        assert unchanged["applied"] is False and brain.counters["training_steps"] == old_steps + 1
        assert brain.parameter_checksum() == learned and _digest(root) == before
    finally:
        worker.shutdown({}, None)


def test_connected_replay_partial_stop_leaves_the_original_selected_root_for_its_caller(selected_minis):
    from omni_core.mini_connected_learning import learn_mini_connected_replay_window
    from omni_core.online_replay import replay_window

    storage, payer, _, _, sources = selected_minis
    root = storage / "engine" / "brain.json"
    worker = Worker()
    try:
        brain = _load_learning(worker, storage, payer, sources[root])
        text = "hi"
        brain._admit_connected_mini_text_input(text, "mini-overlap-stop")
        previous_root, previous_weights = _digest(root), brain.parameter_checksum()
        left, right = _language_owners(brain)
        first, second = left.revision, right.revision
        steps = brain.counters["training_steps"]
        row, _, _ = replay_window(text, None, 3, brain.tokenizer)
        with pytest.raises(InterruptedError, match="Connected Mini replay learning"):
            try:
                learn_mini_connected_replay_window(brain, torch.tensor([row]), brain.memory.vector_for_text(text),
                    replay_strength=.5, cancelled=lambda: left.revision > first)
            except BaseException:
                brain._mini_connected_mount.retiring = True
                raise
        assert left.revision == first + 1 and right.revision == second
        assert brain.counters["training_steps"] == steps and _digest(root) == previous_root
        with pytest.raises(RpcFault, match="retir|mount"):
            rpc(worker, storage, "checkpoint", operationId="not-a-replay-recovery")
        rpc(worker, storage, "unload")
        reopened = _load_learning(worker, storage, payer, previous_root)
        assert reopened.parameter_checksum() == previous_weights
    finally:
        worker.shutdown({}, None)
