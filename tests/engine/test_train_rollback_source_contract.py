"""Extract real transaction control with inert owners; no torch/model imports.

These checks exercise sequencing and allocation contracts, not neural training,
learned quality or actual packed-kernel numerical equivalence.
"""
from __future__ import annotations

import ast
import copy
import functools
import itertools
import math
import types
import unittest
from contextvars import ContextVar
from pathlib import Path


CORE = (Path(__file__).resolve().parents[2] / "engine") / "omni_core"


def extract(path, name, namespace, *, inert_imports=False):
    node = copy.deepcopy(next(value for value in ast.walk(ast.parse(path.read_text()))
        if isinstance(value, ast.FunctionDef) and value.name == name))
    node.decorator_list = []
    if inert_imports:
        node.body = [statement for statement in node.body if not isinstance(statement, (ast.Import, ast.ImportFrom))]
    tree = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    return namespace[name]


class Cancelled(BaseException):
    pass


class Lease:
    def __init__(self, events, label):
        self.events, self.label = events, label

    def __enter__(self):
        self.events.append(("enter", self.label))
        return self

    def __exit__(self, *_):
        self.events.append(("exit", self.label))


class Policy:
    def __init__(self, owner):
        self.owner = owner

    def status(self, **_):
        return {}

    def require_disk(self, *_):
        pass

    def reserve_ram(self, size, label):
        self.owner.events.append(("ram", size, label))
        if self.owner.failure == "ram":
            raise RuntimeError("RAM refused")
        return Lease(self.owner.events, "ram")

    def reserve_spill(self, size, label):
        self.owner.events.append(("disk", size, label))
        if self.owner.failure == "disk":
            raise RuntimeError("disk refused")
        return Lease(self.owner.events, "disk")


class Window:
    shape = (1, 2)

    def __getitem__(self, _):
        return self


class Loss:
    def __init__(self, owner):
        self.owner = owner

    def __truediv__(self, _):
        return self

    def backward(self):
        self.owner.value += 1
        self.owner.rng += 1
        if self.owner.failure == "cancel":
            raise Cancelled("inert cancellation after a recorded byte change")
        if self.owner.failure == "wave":
            raise RuntimeError("inert backward failure")


class Replay(list):
    def truncate(self, count):
        del self[count:]


class Snapshot(dict):
    def close(self):
        self["owner"].events_owner.append(("closed",))


class Owner:
    """Plain transaction fixture: integers and receipts, no neural state."""
    def __init__(self, namespace, failure=""):
        self.namespace, self.failure = namespace, failure
        self.value, self.durable, self.rng = 7, 7, 3
        self.counters = {"training_steps": 12, "other": 2}
        self.events = []
        self.replay = Replay(["retained"])
        self.resource_policy = Policy(self)
        self.memory = types.SimpleNamespace(vector_for_text=lambda text: text)
        self.tokenizer = types.SimpleNamespace(window_tensors=lambda *_args, **_kwargs: iter((Window(),)))
        self.config = types.SimpleNamespace(grad_clip=1.0)
        self.brain_id = "inert-owner"
        self.device = "inert"
        self.training_sources = []
        self.modules = {name: types.SimpleNamespace(train=lambda: None)
            for name in ("decoder", "memory_bridge", "idea_adapter", "liquid", "router", "modalities")}
        for name, module in self.modules.items():
            setattr(self, name, module)
        self._optimizer = types.SimpleNamespace(param_groups=[{"params": []}],
            zero_grad=lambda **_: None, step=lambda: None)
        self.records = []
        self.events_owner = self.events
        self.evaluations = 0
        # Production appends one completed-operation event at the end.
        self.events = types.SimpleNamespace(append=self.events_owner.append)

    def _training_resource_plan(self):
        return {"pauseBeforeStep": False, "windowTokens": 4,
            "physicalBatchRecords": 1, "gradientAccumulation": 1}

    def parameter_checksum(self):
        return str(self.value)

    def _ternary_export_roots(self):
        return self.modules

    def _snapshot_slow_transaction_state(self, *, modules):
        assert modules == self.modules
        snapshot = Snapshot(owner=self, value=self.value, rng=self.rng,
            counters=dict(self.counters))
        self.events_owner.append(("snapshot", tuple(modules)))
        self.namespace["_LIFETIME"].get().append(snapshot)
        return snapshot

    def _restore_slow_transaction_state(self, snapshot):
        self.value, self.rng = snapshot["value"], snapshot["rng"]
        self.counters = dict(snapshot["counters"])
        self.events_owner.append(("restored",))

    def _ensure_optimizer_resident(self):
        pass

    def _new_optimizer(self, _rate):
        if self.failure == "optimizer":
            raise RuntimeError("optimizer refused")
        return self._optimizer

    def _begin_candidate(self, _kind):
        if self.failure == "snapshot":
            raise RuntimeError("stable snapshot refused")
        self.stable = self.durable
        self.events_owner.append(("stable",))
        return "inert-candidate", Path("inert-candidate")

    def _evaluate_experience(self, *_):
        self.evaluations += 1
        if self.failure == "baseline":
            raise RuntimeError("baseline failed")
        return 1.0 if self.evaluations == 1 else 2.0 if self.failure == "regress" else 0.5

    def _check_neural_learning_boundary(self, _label):
        pass

    def _experience_ids_batch_loss(self, *_):
        return Loss(self), {"loss": 0.5}

    def _append_selected_replay_batch(self, values):
        self.replay.extend(values)

    def _idea_model_vector(self, value):
        return value

    def _accumulate_slow_importance(self):
        self.counters["other"] += 1

    def _maintain_neural_state_resources(self):
        pass

    def _save_training_candidate_core(self, _directory):
        self.events_owner.append(("candidate-write",))
        if self.failure == "candidate-write":
            raise RuntimeError("candidate write failed")

    def _record_candidate(self, _directory, **record):
        self.records.append(record)

    def _commit_slow_anchors(self, **_):
        pass

    def save(self):
        self.durable = self.value
        if self.failure == "promotion":
            raise RuntimeError("promotion file failed")

    def _restore_candidate_checkpoint(self, _directory):
        self.durable = self.stable
        self.events_owner.append(("disk-restored",))

    def metrics(self):
        return {}


class TrainRollbackSourceContract(unittest.TestCase):
    def setUp(self):
        self.namespace = {"functools": functools, "_LIFETIME": ContextVar("test-slow-lifetime", default=None),
            "itertools": itertools, "math": math, "_iso_now": lambda: "now",
            "torch": types.SimpleNamespace(nn=types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=lambda *_: None)))}
        lifetime = extract(CORE / "slow_state_snapshot.py", "slow_snapshot_lifetime", self.namespace)
        self.run_transaction = lifetime(extract(CORE / "brain.py", "train", self.namespace))

    def owner(self, failure=""):
        owner = Owner(self.namespace, failure)
        # Permit the production two-argument events.append API, while retaining
        # a plain sequence for the source-control fixture's observations.
        owner.events = types.SimpleNamespace(append=lambda *args: owner.events_owner.append(args))
        return owner

    def test_success_commits_native_candidate_without_full_clone(self):
        owner = self.owner()
        result = self.run_transaction(owner, texts=["one"])
        self.assertTrue(result["promoted"])
        self.assertEqual((owner.value, owner.durable), (8, 8))
        self.assertEqual(owner.replay, ["retained", "one"])
        self.assertEqual(owner.records[-1]["status"], "promoted")
        self.assertEqual(owner.events_owner[-1], ("closed",))

    def test_validation_rejection_restores_exact_state_and_replay(self):
        owner = self.owner("regress")
        result = self.run_transaction(owner, texts=["one"])
        self.assertFalse(result["promoted"])
        self.assertEqual((owner.value, owner.durable, owner.rng), (7, 7, 3))
        self.assertEqual(owner.counters, {"training_steps": 12, "other": 2})
        self.assertEqual(owner.replay, ["retained"])
        self.assertEqual(owner.events_owner[-1], ("closed",))

    def test_failure_and_cancellation_restore_live_and_durable_state(self):
        for failure in ("optimizer", "snapshot", "baseline", "wave", "cancel", "candidate-write", "promotion"):
            with self.subTest(failure=failure):
                owner = self.owner(failure)
                with self.assertRaises(Cancelled if failure == "cancel" else RuntimeError):
                    self.run_transaction(owner, texts=["one"], learning_rate=0.01)
                self.assertEqual((owner.value, owner.durable, owner.rng), (7, 7, 3))
                self.assertEqual(owner.replay, ["retained"])
                self.assertEqual(owner.counters, {"training_steps": 12, "other": 2})
                self.assertEqual(owner.events_owner[-1], ("closed",))
                if failure not in {"optimizer", "snapshot"}:
                    self.assertEqual(owner.records[-1]["status"], "rejected")

    def test_source_uses_existing_bounded_snapshot_and_keeps_durable_recovery(self):
        source = ast.parse((CORE / "brain.py").read_text())
        method = next(node for node in ast.walk(source) if isinstance(node, ast.FunctionDef) and node.name == "train")
        body = ast.unparse(method)
        self.assertIn("@slow_snapshot_lifetime", body)
        self.assertNotIn(".clone()", body)
        self.assertNotIn("_clone_state_to_cpu", body)
        self.assertNotIn("_stability_copy", body)
        self.assertIn("_snapshot_slow_transaction_state(modules=self._ternary_export_roots())", body)
        self.assertIn("_restore_candidate_checkpoint(candidate_dir)", body)
        self.assertLess(body.index("status='promoting'"), body.index("self.save()"))
        snapshot = (CORE / "slow_state_snapshot.py").read_text()
        self.assertIn("atomic_save_tensors_bounded", snapshot)
        self.assertIn("include_state=True", snapshot)
        recovery = next(node for node in ast.walk(source) if isinstance(node, ast.FunctionDef) and node.name == "_recover_interrupted_candidates")
        self.assertIn("_restore_candidate_checkpoint(candidate_dir)", ast.unparse(recovery))

    def test_candidate_writer_admits_bounded_ram_not_model_bytes(self):
        events = []
        owner = types.SimpleNamespace(events=events, failure="", brain_id="inert-owner")
        owner.resource_policy = Policy(owner)
        huge_view = types.SimpleNamespace(numel=lambda: 10**12, element_size=lambda: 1,
            clone=lambda: self.fail("full clone"), cpu=lambda: self.fail("full CPU copy"))
        owner._core_tensors = lambda: {"packed": huge_view}
        owner._check_neural_learning_boundary = lambda label: events.append(("boundary", label))
        owner._learning_cancel_check = lambda: False
        calls = []
        def write(path, tensors, **options):
            calls.append((path, tensors, options))
            self.assertEqual(events[-1], ("enter", "disk"))
            self.assertIs(options["cancelled"], owner._learning_cancel_check)
            options["on_chunk"](None, 0, 1)
        space = {"TRANSFER_BYTES": 4 * 1024 * 1024, "atomic_save_tensors_bounded": write,
            "admit_snapshot_metadata": lambda *_: 4096}
        save = extract(CORE / "brain.py", "_save_training_candidate_core", space, inert_imports=True)
        save(owner, Path("owned-candidate"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(next(row[1] for row in events if row[0] == "ram"), 8 * 1024 * 1024 + 4096)
        self.assertEqual(next(row[1] for row in events if row[0] == "disk"), 10**12 + 4096)
        self.assertEqual(events[-2:], [("exit", "disk"), ("exit", "ram")])

    def test_candidate_writer_refuses_before_any_file_write(self):
        for refusal in ("ram", "disk"):
            with self.subTest(refusal=refusal):
                owner = types.SimpleNamespace(events=[], failure=refusal, brain_id="inert-owner",
                    _core_tensors=lambda: {}, _check_neural_learning_boundary=lambda _: None)
                owner.resource_policy = Policy(owner)
                space = {"TRANSFER_BYTES": 4096, "atomic_save_tensors_bounded": lambda *_a, **_k: self.fail("unadmitted write"),
                    "admit_snapshot_metadata": lambda *_: 1024}
                save = extract(CORE / "brain.py", "_save_training_candidate_core", space, inert_imports=True)
                with self.assertRaisesRegex(RuntimeError, "refused"):
                    save(owner, Path("owned-candidate"))
                if refusal == "disk":
                    self.assertEqual(owner.events[-1], ("exit", "ram"))

    def test_restart_replays_only_the_committed_high_water_mark(self):
        """Extract the unchanged real recovery method over inert receipt rows."""
        class MissingPath:
            def __truediv__(self, _): return self
            def is_file(self): return False
        replay = Replay(["committed", "uncommitted-a", "uncommitted-b"])
        replay.verify_checkpoint = lambda _: {"committedExamples": 1, "pendingExamples": len(replay) - 1}
        publications = []
        owner = types.SimpleNamespace(path=MissingPath(), brain_id="inert-owner",
            materialize=lambda *_: {"generation": {"brainId": "inert-owner", "replay": {"highWaterId": 1}}},
            publish=publications.append)
        recover = extract(CORE / "offload.py", "recover", {})
        result = recover(owner, {"activeGeneration": "committed"}, MissingPath(), replay)
        self.assertEqual(replay, ["committed"])
        self.assertEqual(result["replay"]["rolledBackExamples"], 2)
        self.assertEqual(publications, [{"activeGeneration": "committed"}])


if __name__ == "__main__":
    unittest.main()
