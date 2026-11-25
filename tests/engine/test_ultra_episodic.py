"""Stdlib-only episodic/replay transactions; no model creation or training."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import replace
import hashlib
import importlib
from itertools import repeat
from pathlib import Path
import sys
import types
import unittest


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "owned_ultra_episodic_contract"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT / "engine/omni_core")]
sys.modules[PACKAGE] = package
E = importlib.import_module(PACKAGE + ".ultra_episodic")
C = importlib.import_module(PACKAGE + ".ultra_connections")


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def source_exists(reference, checksum):
    return reference.startswith("memory:") and checksum == digest(reference)


def record(identity, *, context="a", stream="conversation", sequence=0, timestamp=10,
           embedding=(1, 0), provenance="observation", verified=False):
    source = "memory:" + identity
    return E.EpisodeReference(identity, source, digest(source), context, stream, sequence, timestamp,
        embedding, provenance, verified)


def index():
    return E.UltraEpisodeIndex.create(2).bind_context(E.ContextBinding("a", (1, 0))) \
        .bind_context(E.ContextBinding("b", (-1, 0)))


class Pressure(RuntimeError):
    pass


class Reservation:
    def __init__(self, *, deny=False):
        self.deny, self.calls, self.open = deny, [], 0

    @contextmanager
    def __call__(self, size, operation):
        self.calls.append((size, operation))
        if self.deny:
            raise Pressure("inert resource pause")
        self.open += 1
        try:
            yield self
        finally:
            self.open -= 1


class InertAtomicOwner:
    """Counters simulate a durable owner; no neural learning is performed."""

    def __init__(self):
        self.state = {"jobs": {}, "receipts": {}, "applied": []}
        self.fail = None

    @contextmanager
    def transaction(self, _job_id):
        working = copy.deepcopy(self.state)
        owner = self

        class Transaction:
            def load_job(self, job_id):
                return copy.deepcopy(working["jobs"].get(job_id))

            def receipt(self, token):
                return working["receipts"].get(token)

            def learn_episode(self, episode, *, learning_kind):
                working["applied"].append((episode.episode_id, learning_kind, episode.verified))
                if owner.fail == "learn":
                    raise RuntimeError("inert learn failure")

            def save_job(self, job_id, snapshot):
                working["jobs"][job_id] = copy.deepcopy(snapshot)
                if owner.fail == "save":
                    raise RuntimeError("inert save failure")

            def record_receipt(self, token, fingerprint):
                working["receipts"][token] = fingerprint
                if owner.fail == "receipt":
                    raise RuntimeError("inert receipt failure")

        yield Transaction()
        if self.fail == "commit":
            raise RuntimeError("inert commit failure")
        self.state = working
        if self.fail == "unknown-commit":
            raise RuntimeError("inert transport loss after commit")


class UltraEpisodeIndexCases(unittest.TestCase):
    def test_similar_content_remains_separated_by_context_and_partial_cue(self):
        value = index().admit(record("one", verified=True), source_check=source_exists)
        value = value.admit(record("two", context="b", sequence=1, verified=True), source_check=source_exists)
        self.assertEqual(value.recall((1, 0), context_id="a")[0].episode.episode_id, "one")
        self.assertEqual(value.recall((1, 0), context_id="b")[0].episode.episode_id, "two")
        self.assertEqual(len(value.recall((1, 0), limit=1)), 1)
        self.assertEqual(len(value.episodes), 2)  # Recall bounds do not discard authority.

    def test_generated_and_unverified_provenance_are_preserved_not_promoted(self):
        value = index()
        for ordinal, (provenance, verified) in enumerate((("observation", True), ("observation", False),
                ("imagination", False), ("prediction", False))):
            value = value.admit(record(str(ordinal), sequence=ordinal, provenance=provenance, verified=verified),
                source_check=source_exists)
        self.assertEqual({hit.episode.episode_id for hit in value.recall((1, 0))}, {"0", "1"})
        self.assertEqual([hit.episode.episode_id for hit in value.recall((1, 0), include_unverified=False)], ["0"])
        expanded = value.recall((1, 0), include_generated=True)
        self.assertEqual(len(expanded), 4)
        self.assertEqual([hit.episode.episode_id for hit in expanded if hit.verified_observation], ["0"])
        for provenance in ("imagination", "prediction"):
            with self.assertRaisesRegex(E.UltraEpisodicError, "verified"):
                record("bad", provenance=provenance, verified=True)

    def test_reference_only_snapshot_and_full_closure_round_trip(self):
        value = index().admit(record("one"), source_check=source_exists)
        snapshot = value.snapshot()
        self.assertEqual(set(snapshot["episodes"][0]), E._EPISODE_FIELDS)
        self.assertNotIn("text", snapshot["episodes"][0])
        self.assertNotIn("raw", snapshot["episodes"][0])
        restored = E.UltraEpisodeIndex.from_snapshot(snapshot, source_check=source_exists)
        self.assertEqual(restored, value)
        self.assertEqual(restored.recall((1, 0)), value.recall((1, 0)))
        with self.assertRaisesRegex(E.UltraEpisodicError, "reference/digest"):
            E.UltraEpisodeIndex.from_snapshot(snapshot, source_check=lambda *_: False)

    def test_admission_and_restore_failure_leave_original_unchanged(self):
        value = index().admit(record("one"), source_check=source_exists)
        snapshot = copy.deepcopy(value.snapshot())
        failures = []
        for field, replacement in (("sequence", True), ("embedding", [1]), ("sourceDigest", "bad"),
                ("context", "missing"), ("observedAt", float("inf")), ("provenance", "verified")):
            damaged = copy.deepcopy(snapshot)
            damaged["episodes"][0][field] = replacement
            failures.append(damaged)
        missing = copy.deepcopy(snapshot)
        missing["contexts"] = ()
        failures.append(missing)
        unknown = copy.deepcopy(snapshot)
        unknown["rawText"] = "unwanted extra payload"
        failures.append(unknown)
        for damaged in failures:
            with self.assertRaises((E.UltraEpisodicError, C.UltraConnectionError)):
                E.UltraEpisodeIndex.from_snapshot(damaged, source_check=source_exists)
        self.assertEqual(value.snapshot(), snapshot)
        with self.assertRaises(E.UltraEpisodicError):
            value.admit(record("two", sequence=1), source_check=lambda *_: False)
        self.assertEqual(len(value.episodes), 1)

    def test_identity_and_sequence_immutability(self):
        first = record("one")
        value = index().admit(first, source_check=source_exists)
        self.assertIs(value.admit(first, source_check=source_exists), value)
        for changed in (replace(first, embedding=(0, 1)), record("two", sequence=0)):
            with self.assertRaises(E.UltraEpisodicError):
                value.admit(changed, source_check=source_exists)
        with self.assertRaisesRegex(E.UltraEpisodicError, "rebound"):
            value.bind_context(E.ContextBinding("a", (0, 1)))
        self.assertIs(value.bind_context(E.ContextBinding("a", (1, 0))), value)

    def test_resource_denial_does_not_truncate_or_replace_records(self):
        value = index().admit(record("one"), source_check=source_exists)
        reserve = Reservation(deny=True)
        with self.assertRaises(Pressure):
            value.admit(record("two", sequence=1), source_check=source_exists, reserve=reserve)
        with self.assertRaises(Pressure):
            value.recall((1, 0), reserve=reserve)
        with self.assertRaises(Pressure):
            E.UltraEpisodeIndex.from_snapshot(value.snapshot(), source_check=source_exists, reserve=reserve)
        self.assertEqual([episode.episode_id for episode in value.episodes], ["one"])
        self.assertTrue(all(size > 0 for size, _operation in reserve.calls))

    def test_learning_and_context_resource_denial_preserve_the_original_authority(self):
        value = index().admit(record("one", embedding=(0, 1)), source_check=source_exists)
        before = value.snapshot()
        reserve = Reservation(deny=True)
        with self.assertRaises(Pressure):
            value.learn_similarity((1, 0), "one", context_id="a", target=1, learning_rate=8, reserve=reserve)
        with self.assertRaises(Pressure):
            value.bind_context(E.ContextBinding("new", (0, 1)), reserve=reserve)
        self.assertEqual(value.snapshot(), before)

    def test_resource_lease_is_released_on_success_and_closure_failure(self):
        reserve = Reservation()
        value = E.UltraEpisodeIndex.create(2, reserve=reserve).bind_context(E.ContextBinding("a", (1, 0)), reserve=reserve)
        value = value.admit(record("one"), source_check=source_exists, reserve=reserve)
        E.UltraEpisodeIndex.from_snapshot(value.snapshot(), source_check=source_exists, reserve=reserve)
        with self.assertRaises(E.UltraEpisodicError):
            E.UltraEpisodeIndex.from_snapshot(value.snapshot(), source_check=lambda *_: False, reserve=reserve)
        self.assertEqual(reserve.open, 0)
        with self.assertRaises(TypeError):
            value._by_episode["forged"] = record("forged", sequence=1)

    def test_packed_index_transform_really_learns_from_similarity_error(self):
        value = index().admit(record("one", embedding=(0, 1)), source_check=source_exists)
        before = value.transform.identity()
        score_before = value.recall((1, 0), context_id="a")[0].similarity
        learned = value.learn_similarity((1, 0), "one", context_id="a", target=1, learning_rate=8)
        self.assertNotEqual(learned.transform.identity(), before)
        self.assertGreater(learned.recall((1, 0), context_id="a")[0].similarity, score_before)
        self.assertEqual(value.transform.identity(), before)
        self.assertEqual(learned.episodes, value.episodes)
        self.assertEqual(learned.contexts, value.contexts)

    def test_subthreshold_credit_accumulates_and_survives_snapshot(self):
        value = index().admit(record("one", embedding=(0, 1)), source_check=source_exists)
        learned = value.learn_similarity((1, 0), "one", context_id="a", target=1, learning_rate=0.2)
        self.assertEqual(learned.transform.identity(), value.transform.identity())
        self.assertTrue(learned.eligibility)
        restored = E.UltraEpisodeIndex.from_snapshot(learned.snapshot(), source_check=source_exists)
        for _ in range(30):
            restored = restored.learn_similarity((1, 0), "one", context_id="a", target=1, learning_rate=0.2)
        self.assertNotEqual(restored.transform.identity(), value.transform.identity())
        self.assertGreater(restored.recall((1, 0), context_id="a")[0].similarity,
            value.recall((1, 0), context_id="a")[0].similarity)

    def test_invalid_credit_and_bad_geometry_fail_closed(self):
        value = index().admit(record("one"), source_check=source_exists)
        for target, rate in ((2, 1), (0, -1), (float("nan"), 1), (1, float("inf"))):
            with self.assertRaises(E.UltraEpisodicError):
                value.learn_similarity((1, 0), "one", target=target, learning_rate=rate)
        snapshot = value.snapshot()
        snapshot["eligibility"] = ((0, 0, 1.0),)
        with self.assertRaisesRegex(E.UltraEpisodicError, "subthreshold"):
            E.UltraEpisodeIndex.from_snapshot(snapshot, source_check=source_exists)
        for dimensions in (0, True, E._MAX_EMBEDDING_DIMENSIONS + 1):
            with self.assertRaises(E.UltraEpisodicError):
                E.UltraEpisodeIndex.create(dimensions)

    def test_projected_overflow_does_not_produce_a_false_confident_hit(self):
        value = E.UltraEpisodeIndex.create(1).bind_context(E.ContextBinding("a", (1,)))
        value = value.admit(record("one", embedding=(1e308,)), source_check=source_exists)
        value = replace(value, transform=value.transform.apply_local_updates([
            C.UltraConnectionUpdate(0, 0, strength=26)]))
        with self.assertRaisesRegex(E.UltraEpisodicError, "finite"):
            value.recall((1,), context_id="a")


class UltraReplayCases(unittest.TestCase):
    def sequence(self):
        value = index()
        # Admit out of order; original ordinal, not insertion order or reverse
        # traversal, remains the authority for the recorded sequence.
        for ordinal in (2, 0, 1):
            value = value.admit(record(str(ordinal), sequence=ordinal, timestamp=10 + ordinal * 4), source_check=source_exists)
        return value

    def events(self, cursor, value):
        events = []
        while True:
            event, cursor = cursor.next(value)
            if event is None:
                return events, cursor
            events.append(event)

    def test_forward_reverse_and_compressed_preserve_all_original_events(self):
        value = self.sequence()
        original = value.snapshot()
        for mode, compression, order, intervals in (("forward", 1, [0, 1, 2], [0, 4, 4]),
                ("reverse", 1, [2, 1, 0], [0, 4, 4]), ("compressed", 4, [0, 1, 2], [0, 1, 1])):
            cursor = E.UltraReplayCursor.create(value, "conversation", mode=mode, compression=compression)
            events, finished = self.events(cursor, value)
            self.assertEqual([event.episode.sequence for event in events], order)
            self.assertEqual([event.internal_elapsed for event in events], intervals)
            self.assertEqual([event.episode.observed_at for event in events], [10 + ordinal * 4 for ordinal in order])
            self.assertTrue(all(event.simulated for event in events))
            self.assertEqual(len(events), 3)
            self.assertIs(finished.next(value)[1], finished)
        self.assertEqual(value.snapshot(), original)

    def test_replay_resume_and_selection_closure(self):
        value = self.sequence()
        cursor = E.UltraReplayCursor.create(value, "conversation", mode="reverse")
        first, cursor = cursor.next(value)
        restored = E.UltraReplayCursor.from_snapshot(cursor.snapshot(), index=value)
        events, _finished = self.events(restored, value)
        self.assertEqual([first.episode.sequence] + [event.episode.sequence for event in events], [2, 1, 0])
        for key, bad in (("episodeIds", ("missing", "1", "2")), ("fingerprints", ("0" * 64,) * 3),
                ("position", 99), ("compression", 2), ("stream", "other")):
            damaged = dict(cursor.snapshot(), **{key: bad})
            with self.assertRaises(E.UltraEpisodicError):
                E.UltraReplayCursor.from_snapshot(damaged, index=value)

    def test_replay_snapshot_cannot_replace_recorded_order_with_traversal_order(self):
        value = self.sequence()
        cursor = E.UltraReplayCursor.create(value, "conversation")
        snapshot = cursor.snapshot()
        snapshot["episodeIds"] = tuple(reversed(snapshot["episodeIds"]))
        snapshot["fingerprints"] = tuple(reversed(snapshot["fingerprints"]))
        with self.assertRaisesRegex(E.UltraEpisodicError, "original sequence order"):
            E.UltraReplayCursor.from_snapshot(snapshot, index=value)

    def test_replay_resource_refusal_does_not_advance_or_drop_events(self):
        value = self.sequence()
        cursor = E.UltraReplayCursor.create(value, "conversation")
        reserve = Reservation(deny=True)
        with self.assertRaises(Pressure):
            E.UltraReplayCursor.create(value, "conversation", reserve=reserve)
        with self.assertRaises(Pressure):
            cursor.next(value, reserve=reserve)
        with self.assertRaises(Pressure):
            E.UltraReplayCursor.from_snapshot(cursor.snapshot(), index=value, reserve=reserve)
        self.assertEqual(cursor.position, 0)
        self.assertEqual(len(cursor.episode_ids), 3)


class UltraConsolidationCases(unittest.TestCase):
    def data(self):
        value = index()
        for ordinal, provenance in enumerate(("observation", "imagination", "prediction")):
            value = value.admit(record(str(ordinal), sequence=ordinal, provenance=provenance), source_check=source_exists)
        return value, E.UltraConsolidationJob.create(value, "consolidate-1", ("0", "1", "2"))

    def test_admitted_pending_and_committed_states_with_exactly_once_owner(self):
        value, original = self.data()
        self.assertEqual(original.status, "admitted")
        pending = original.prepare(value)
        self.assertEqual(pending.status, "pending")
        owner = InertAtomicOwner()
        first = pending.step(value, owner, source_check=source_exists)
        self.assertEqual(first.next_index, 1)
        self.assertEqual(first.status, "admitted")
        restored = E.UltraConsolidationJob.from_snapshot(first.snapshot(), index=value)
        second = restored.step(value, owner, source_check=source_exists)
        final = second.step(value, owner, source_check=source_exists)
        self.assertEqual(final.status, "committed")
        self.assertEqual(owner.state["applied"], [("0", "observed", False), ("1", "simulation", False), ("2", "simulation", False)])
        self.assertEqual(len(owner.state["receipts"]), 3)
        # Reusing an old/pending object or a completed object cannot retrain or
        # move the durable cursor backwards.
        self.assertEqual(pending.step(value, owner, source_check=source_exists), final)
        self.assertEqual(final.step(value, owner, source_check=source_exists), final)
        self.assertEqual(len(owner.state["applied"]), 3)

    def test_failure_at_every_transaction_stage_rolls_back_cursor_and_effect(self):
        value, job = self.data()
        for stage in ("learn", "save", "receipt", "commit"):
            owner = InertAtomicOwner()
            before = copy.deepcopy(owner.state)
            owner.fail = stage
            with self.assertRaises(RuntimeError):
                job.step(value, owner, source_check=source_exists)
            self.assertEqual(owner.state, before)
            self.assertEqual(job.next_index, 0)
            owner.fail = None
            resumed = job.step(value, owner, source_check=source_exists)
            self.assertEqual(resumed.next_index, 1)
            self.assertEqual(len(owner.state["applied"]), 1)

    def test_unknown_commit_outcome_is_recovered_without_duplicate_learning(self):
        value, job = self.data()
        owner = InertAtomicOwner()
        owner.fail = "unknown-commit"
        with self.assertRaises(RuntimeError):
            job.step(value, owner, source_check=source_exists)
        self.assertEqual(len(owner.state["applied"]), 1)
        owner.fail = None
        recovered = job.step(value, owner, source_check=source_exists)
        self.assertEqual(recovered.next_index, 1)
        self.assertEqual(len(owner.state["applied"]), 1)

    def test_missing_sources_pressure_or_nontransactional_callbacks_cannot_learn(self):
        value, job = self.data()
        owner = InertAtomicOwner()
        with self.assertRaises(E.UltraEpisodicError):
            job.step(value, owner, source_check=lambda *_: False)
        with self.assertRaises(Pressure):
            job.step(value, owner, source_check=source_exists, reserve=Reservation(deny=True))
        with self.assertRaisesRegex(E.UltraEpisodicError, "transactional"):
            job.step(value, lambda *_: None, source_check=source_exists)
        self.assertEqual(owner.state["applied"], [])

    def test_forged_committed_cursor_and_missing_receipts_are_rejected(self):
        value, job = self.data()
        owner = InertAtomicOwner()
        forged = replace(job, next_index=3)
        with self.assertRaisesRegex(E.UltraEpisodicError, "durable"):
            forged.step(value, owner, source_check=source_exists)
        first = job.step(value, owner, source_check=source_exists)
        owner.state["receipts"].clear()
        with self.assertRaisesRegex(E.UltraEpisodicError, "receipt"):
            first.step(value, owner, source_check=source_exists)

    def test_conflicting_job_identity_or_selection_cannot_overwrite_durable_state(self):
        value, job = self.data()
        owner = InertAtomicOwner()
        job.step(value, owner, source_check=source_exists)
        before = copy.deepcopy(owner.state)
        conflicting = E.UltraConsolidationJob.create(value, job.job_id, ("1", "2"))
        with self.assertRaisesRegex(E.UltraEpisodicError, "conflicts"):
            conflicting.step(value, owner, source_check=source_exists)
        self.assertEqual(owner.state, before)

    def test_snapshot_restoration_validates_pending_token_and_full_selection(self):
        value, job = self.data()
        pending = job.prepare(value)
        self.assertEqual(E.UltraConsolidationJob.from_snapshot(pending.snapshot(), index=value), pending)
        for key, bad in (("episodeIds", ("missing", "1", "2")), ("fingerprints", ("0" * 64,) * 3),
                ("nextIndex", -1), ("pendingToken", "0" * 64), ("version", True)):
            with self.assertRaises(E.UltraEpisodicError):
                E.UltraConsolidationJob.from_snapshot(dict(pending.snapshot(), **{key: bad}), index=value)

    def test_unbounded_or_duplicate_job_selection_is_rejected_without_hanging(self):
        value, _job = self.data()
        with self.assertRaisesRegex(E.UltraEpisodicError, "capacity"):
            E.UltraConsolidationJob.create(value, "endless", repeat("0"))
        with self.assertRaisesRegex(E.UltraEpisodicError, "duplicate"):
            E.UltraConsolidationJob.create(value, "duplicates", ("0", "0"))
        empty = E.UltraConsolidationJob.create(value, "empty", ())
        self.assertEqual(empty.status, "committed")
        self.assertIs(empty.step(value, object(), source_check=source_exists), empty)

    def test_job_admission_and_restore_resource_refusal_are_atomic(self):
        value, job = self.data()
        reserve = Reservation(deny=True)
        with self.assertRaises(Pressure):
            E.UltraConsolidationJob.create(value, "other", ("0",), reserve=reserve)
        with self.assertRaises(Pressure):
            job.prepare(value, reserve=reserve)
        with self.assertRaises(Pressure):
            E.UltraConsolidationJob.from_snapshot(job.snapshot(), index=value, reserve=reserve)
        self.assertEqual(job.status, "admitted")


if __name__ == "__main__":
    unittest.main()
