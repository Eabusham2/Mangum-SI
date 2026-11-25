"""Review and placement tests without creating or running a brain."""
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

from omni_core.recent_token_activity import RecentTokenActivity


def fixture(name, spans, *, capacity=64):
    tokens = [token for _key, row in spans for token in row]
    activity = RecentTokenActivity([{"tokenCount": len(row), "afterimageId": key} for key, row in spans])
    brain = SimpleNamespace(
        brain_id=name, config=SimpleNamespace(max_seq_len=capacity),
        tokenizer=SimpleNamespace(vocab_size=261, human_id=259, brain_id=260, bos_id=1, eos_id=2, byte_offset=3, pad_id=0),
        resource_policy=SimpleNamespace(reserve_ram=lambda *_args: nullcontext()),
        decoder=SimpleNamespace(), recent_token_context=tokens, recent_token_activity=activity,
        current_context={"recentTokenCount": len(tokens)},
        _sync_recent_dialogue_counts=lambda: None,
    )
    brain._recent_token_activity = lambda: brain.recent_token_activity
    return brain


class RetainedContextMergeTests(unittest.TestCase):
    def test_keeps_both_independent_native_contexts_and_deduplicates_inherited_turns(self):
        from omni_core.retained_context_merge import review_context_overlay, publish_context_overlay
        base = [259, 7, 260, 8, 2]
        parent_turn = [259, 9, 260, 10, 2]
        child_turn = [259, 11, 260, 12, 2]
        parent = fixture("parent", [("inherited", base), ("parent-own", parent_turn)])
        child = fixture("child", [("inherited", base), ("child-own", child_turn)])
        with review_context_overlay(parent, child) as review:
            self.assertEqual(review.public["addedTokens"], len(child_turn))
            self.assertEqual(review.public["duplicateTokens"], len(base))
            self.assertEqual(parent.recent_token_context, base + parent_turn)
            with publish_context_overlay(parent, review):
                self.assertEqual(parent.recent_token_context, base + parent_turn + child_turn)
        self.assertEqual(parent.recent_token_context, base + parent_turn + child_turn)
        self.assertEqual(child.recent_token_context, base + child_turn)
        with review_context_overlay(parent, child) as repeated:
            self.assertEqual(repeated.public["addedTokens"], 0)
        metadata = parent.recent_token_activity.metadata(parent.recent_token_context)
        restored = RecentTokenActivity.from_state(metadata, parent.recent_token_context)
        self.assertTrue(restored.spans[-1]["retainUntilCapacity"])

    def test_review_refuses_to_drop_context_or_guess_an_unbound_inherited_span(self):
        from omni_core.retained_context_merge import review_context_overlay
        row = [259, 11, 260, 12, 2]
        parent = fixture("parent", [("parent-own", row)], capacity=9)
        child = fixture("child", [("child-own", row)])
        with self.assertRaisesRegex(ValueError, "capacity"):
            with review_context_overlay(parent, child):
                self.fail("overflow must not be admitted")
        parent.config.max_seq_len = 32
        with self.assertRaisesRegex(ValueError, "source identity"):
            with review_context_overlay(parent, fixture("child", [("", row)])):
                self.fail("unbound context must not be admitted")

    def test_preview_binds_context_and_failed_publication_keeps_parent(self):
        from omni_core.retained_context_merge import review_context_overlay, publish_context_overlay
        parent = fixture("parent", [("parent", [259, 7, 2])])
        child = fixture("child", [("child", [259, 8, 2])])
        with review_context_overlay(parent, child) as previous:
            child.recent_token_context[-2] = 9
            with review_context_overlay(parent, child) as current:
                self.assertNotEqual(previous.public["sourceSha256"], current.public["sourceSha256"])
                with self.assertRaisesRegex(RuntimeError, "test failed save"):
                    with publish_context_overlay(parent, current):
                        raise RuntimeError("test failed save")
        self.assertEqual(parent.recent_token_context, [259, 7, 2])

    def test_worker_saves_the_context_under_the_same_reviewed_overlay(self):
        from worker import Worker, RpcFault
        from omni_core.retained_context_merge import publish_context_overlay
        parent = fixture("parent", [("parent", [259, 7, 2])])
        child = fixture("child", [("child", [259, 8, 2])])
        parent.config.hardware_tier = child.config.hardware_tier = "personal"
        parent.preview_overlay = lambda _: {"digest": "a" * 64}
        saved = []

        def merge(given, digest, *, context_overlay):
            self.assertIs(given, child)
            self.assertEqual(digest, "a" * 64)
            with publish_context_overlay(parent, context_overlay):
                saved.append(list(parent.recent_token_context))
            return {"reviewedDigest": digest, "weightsAveraged": False}

        parent.merge_overlay = merge
        rpc = SimpleNamespace(_get=lambda params: {"parent": parent, "child": child}[params["brainId"]])
        params = {"sourceBrainId": "child", "targetBrainId": "parent", "includeRetainedContext": True}
        stale = Worker.preview_overlay(rpc, params, "preview")
        child.recent_token_context[-2] = 9
        with self.assertRaises(RpcFault):
            Worker.merge_overlay(rpc, {**params, "expectedPreviewDigest": stale["digest"]}, "merge")
        self.assertEqual(saved, [])
        current = Worker.preview_overlay(rpc, params, "preview")
        result = Worker.merge_overlay(rpc, {**params, "expectedPreviewDigest": current["digest"]}, "merge")
        self.assertEqual(result["reviewedDigest"], current["digest"])
        self.assertEqual(result["retainedContext"], current["retainedContext"])
        self.assertEqual(saved, [[259, 7, 2, 259, 9, 2]])
