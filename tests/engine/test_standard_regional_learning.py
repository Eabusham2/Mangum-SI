"""Real tiny native16 learning waves; no full decoder/brain construction.

The fixtures exercise the application helper with the actual ResourcePolicy,
shared ledger, pager, autograd operators and collective journal. They are not
evidence of a trained brain or a full application training run.
"""
from contextlib import ExitStack
import gc
import importlib
import inspect
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
import weakref
from types import MethodType
from unittest.mock import patch

import torch
from tests.engine import test_standard_regional as fixture

P = fixture.PACKAGE
R, N = fixture.R, fixture.N
L = importlib.import_module(P + ".standard_regional_learning")
O = importlib.import_module(P + ".offload")
D = importlib.import_module(P + ".device_resources")
W = importlib.import_module(P + ".working_attention_paging")
S = importlib.import_module(P + ".shared_resource_ledger")
C = importlib.import_module(P + ".packed_collective")
H = importlib.import_module(P + ".packed_collective_hooks")
Q = importlib.import_module(P + ".parameter_diagnostics")


class BrainShell(SimpleNamespace):
    """Weak-referenceable host shell; never constructs a complete brain."""


class StandardRegionalLearningCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.scope = ExitStack(); self.addCleanup(self.scope.close)
        self.directory = Path(self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-standard-learning-components-")))
        self.ledger = S.SharedResourceLedger(self.directory / "quota.sqlite3", process_alive=lambda _pid: True)
        self.reading = O.ResourceReading(32 * O.GIB, 24 * O.GIB, O.MIB, 128 * O.GIB, 100 * O.GIB)
        self.policy = O.ResourcePolicy(self.directory, disk_reserve_bytes=O.GIB, reading_provider=lambda: self.reading,
            shared_resource_owner_id="standard-learning-fixture", shared_storage_pool_bytes=32 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.settings = {"version": 1, "allocations": [], "allowStorageSpill": True,
            "autoIncreaseStorage": False, "storageDirectories": []}
        self.policy.device_resources = D.DeviceResourceManager(self.settings, policy=self.policy)
        self.pager = W.WorkingAttentionPager(self.directory / "pages", resource_policy=self.policy,
            resident_budget_bytes=65536, scratch_budget_bytes=O.MIB, device_tile_budget_bytes=O.MIB,
            compute_device=torch.device("cpu"))
        self.scope.callback(self.pager.close)
        self.runtime = R.StandardRegionalRevisiting(2, reserve=self.policy.reserve_ram, working_pager=self.pager,
            generator=torch.Generator(device="cpu").manual_seed(13))
        self.decoder = torch.nn.Module(); self.decoder.config = SimpleNamespace(d_model=2)
        self.decoder.standard_regional = self.runtime
        self.brain = BrainShell(decoder=self.decoder, resource_policy=self.policy,
            config=SimpleNamespace(best_work_enabled=True, device_resource_settings=self.settings, native_architecture=None),
            counters={"training_steps": 0}, brain_id="tiny-same-brain", device=torch.device("cpu"),
            _live_paging_cache_directory=self.directory / "learning-cache")
        with torch.no_grad():
            for node in self.runtime.modules():
                if type(node) is N.PackedAdaptiveBitLinear:
                    node.fill_ternary_(1); node.online_learning_rate = 100.
        self.scope.callback(self.retire)
        self.scope.enter_context(patch.object(N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")))
        B = importlib.import_module(P + ".brain")
        self.scope.enter_context(patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain forbidden")))

    def retire(self):
        gc.collect()
        L.retry_standard_learning_cleanup(self.brain)
        self.runtime.retry_cleanup(); self.runtime.close()
        self.pager.close()
        # Allocated learned bytes remain residency escrow until the next
        # independently verified RSS sample; transient learning promises do not.
        with self.ledger._transaction() as database:
            self.assertEqual(database.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)

    def snapshot(self):
        return {name: value.clone() for name, value in self.runtime.named_buffers()}

    def assert_snapshot(self, original):
        current = dict(self.runtime.named_buffers())
        self.assertEqual(set(current), set(original))
        for name, value in original.items(): self.assertTrue(torch.equal(value, current[name]), name)

    @staticmethod
    def source(): return L.source_identity(("two actual records", "with delayed output"))

    def backwards(self):
        output = self.runtime(torch.tensor([[[.2, -.3], [.4, .1]]]))
        loss = (output - torch.tensor([[[.9, -.8], [-.6, .7]]])).square().sum()
        loss.backward()
        del loss, output
        gc.collect()

    def application_shell(self):
        """Actual tiny decoder methods with inert ancillary host services."""
        B = importlib.import_module(P + ".brain")
        decoder = fixture.StandardRegionalCases.decoder_shell(self)
        decoder.standard_regional = self.runtime
        self.decoder = self.brain.decoder = decoder
        self.brain.config.max_seq_len, self.brain.config.grad_clip = 16, 1.
        self.brain.device_backend = "cpu"
        self.brain._runtime_training_max_seq_len, self.brain._runtime_train_batch_size = 3, 1
        self.brain.tokenizer = SimpleNamespace(pad_id=0, window_tensors=lambda *_args, **_kwargs:
            iter((torch.tensor([[1, 3, 4]]),)))
        with N.native_packed_initialization(torch.Generator().manual_seed(37)):
            self.brain.memory_bridge = N.PackedAdaptiveBitLinear(2, 2)
            self.brain.idea_adapter = N.PackedAdaptiveBitLinear(2, 2)
        liquid = torch.nn.Module()
        liquid.forward = lambda idea, state, elapsed: (idea, state)
        self.brain.liquid, self.brain.liquid_state = liquid, torch.zeros(1, 2)
        self.brain._idea_model_vector = lambda value: value.reshape(1, 2)
        self.brain._ensure_optimizer_resident = lambda: None
        self.brain._streaming_experience_parameters = MethodType(B.AdaptiveBrain._streaming_experience_parameters, self.brain)
        self.brain._experience_ids_batch_loss = MethodType(B.AdaptiveBrain._experience_ids_batch_loss, self.brain)
        self.brain._stability_penalty = lambda _parameters: torch.tensor(0.)
        self.brain._accumulate_slow_importance = lambda _parameters=None: None
        self.brain._commit_slow_anchors = lambda **_options: None
        self.brain._clear_allocator_recovery_pause = lambda: None
        self.brain._release_training_allocator_cache = lambda: None
        self.brain._maintain_neural_state_resources = lambda: None
        self.brain._named_slow_parameters = lambda: {}
        self.brain._validate_streaming_optimizer_state = lambda *_args, **_options: None
        self.brain._canonicalize_streaming_learning_state = lambda _parameters: 0.
        self.brain._training_resource_plan = lambda: {"pauseBeforeStep": False, "physicalBatchRecords": 1, "windowTokens": 3}
        self.brain._slow_transaction_modules = lambda: {"decoder": decoder,
            "idea_adapter": self.brain.idea_adapter, "memory_bridge": self.brain.memory_bridge}
        self.brain._streaming_experience_window_batches = lambda experiences, **_options: (
            ([torch.tensor([1, 3, 4])], [vector]) for _text, vector in experiences)
        self.optimizer_boundaries = []
        def step():
            wave = self.runtime._learning_wave
            self.assertIsInstance(wave, L.StandardRegionalLearningStep)
            self.assertIs(H.current_packed_derivative_sink(), wave)
            self.optimizer_boundaries.append((wave.gradient_scale, wave.controller.identity(),
                {row[0] for row in wave.controller.database.execute("SELECT DISTINCT owner FROM derivatives")}))
        self.brain._optimizer = importlib.import_module(P + ".optimizers").PackedOnlyOptimizer()
        self.brain._optimizer.step = step
        return B.AdaptiveBrain

    def dialogue_application_shell(self):
        brain_type = self.application_shell()
        with N.native_packed_initialization(torch.Generator().manual_seed(43)):
            self.decoder.embedding = N.PackedAdaptiveTernaryEmbedding(261, 2, padding_idx=0)
            self.decoder.language_head = N.PackedAdaptiveBitLinear(2, 261)
        self.brain.tokenizer = importlib.import_module(P + ".tokenizer").ByteTokenizer()
        self.brain._runtime_training_max_seq_len = 16
        self.brain._local_exact_dialogue_windows = MethodType(brain_type._local_exact_dialogue_windows, self.brain)
        return brain_type

    def test_actual_repeated_neuron_and_branch_derivatives_commit_once_without_process_rng(self):
        before, random = self.snapshot(), torch.random.get_rng_state().clone()
        applied = []
        original = N._apply_packed_gradient_rows
        def apply(*args, **kwargs):
            if H.current_packed_derivative_sink() is None:
                applied.append((id(H.current_packed_row_owner()), args[2]))
            return original(*args, **kwargs)
        with patch.object(N, "_apply_packed_gradient_rows", side_effect=apply):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as step:
                self.assertEqual(step.controller.database_path, ":memory:")
                self.backwards(); self.backwards()
                self.assert_snapshot(before)
                staged = {row[0] for row in step.controller.database.execute("SELECT DISTINCT owner FROM derivatives")}
                self.assertIn("decoder.standard_regional.dynamics.r0", staged)
                self.assertIn("decoder.standard_regional.branches.r0", staged)
                self.assertEqual(applied, [])
        self.assertEqual(len(applied), len(set(applied)))
        self.assertTrue(applied)
        current = dict(self.runtime.named_buffers())
        self.assertFalse(torch.equal(before["dynamics.r0._connection_state"], current["dynamics.r0._connection_state"]))
        self.assertFalse(torch.equal(before["branches.r0._connection_state"], current["branches.r0._connection_state"]))
        self.assertTrue(torch.equal(random, torch.random.get_rng_state()))
        self.assertIsNone(self.runtime._learning_wave)
        self.assertFalse(self.brain.__dict__.get(L._CLEANUP))
        self.assertEqual(list(self.brain._live_paging_cache_directory.iterdir()), [])

    def test_failed_loss_or_combined_commit_restores_exact_native16_source(self):
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "loss failed"):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()):
                self.backwards()
                raise RuntimeError("loss failed")
        self.assert_snapshot(before)
        original = N._apply_packed_gradient_rows
        calls = []
        def fail_after_write(*args, **kwargs):
            result = original(*args, **kwargs)
            if H.current_packed_derivative_sink() is None:
                calls.append(True)
                raise RuntimeError("failed after canonical native16 write")
            return result
        with patch.object(N, "_apply_packed_gradient_rows", side_effect=fail_after_write), \
                self.assertRaisesRegex(RuntimeError, "canonical native16 write"):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()): self.backwards()
        self.assertTrue(calls); self.assert_snapshot(before)
        self.assertIsNone(self.runtime._learning_wave)

    def test_ram_denial_never_enables_disabled_storage_or_touches_source(self):
        self.settings["allowStorageSpill"] = False
        self.policy.device_resources.settings["allowStorageSpill"] = False
        before, reserve = self.snapshot(), self.policy.reserve_ram
        def denied(size, purpose):
            if purpose == "Standard exact logical derivative and RAM beforeimage journal":
                raise O.NeuralStateResourcePause("fixture selected RAM ceiling", {"paused": True, "recoverable": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=denied), \
                patch.object(self.policy, "allocate_spill_file", side_effect=AssertionError("disabled storage used")), \
                patch.object(self.policy, "reserve_spill", side_effect=AssertionError("default storage used")), \
                self.assertRaisesRegex(O.NeuralStateResourcePause, "selected RAM ceiling"):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()):
                self.fail("RAM refusal must precede neural work")
        self.assert_snapshot(before); self.assertIsNone(self.runtime._learning_wave)
        self.assertFalse(self.brain._live_paging_cache_directory.exists())

    def test_subtree_sink_keeps_unrelated_gradient_normalization_and_readonly_semantics(self):
        with N.native_packed_initialization(torch.Generator().manual_seed(21)):
            other = N.PackedAdaptiveBitLinear(2, 2)
        other.fill_ternary_(0)
        activity, downstream = torch.tensor([[1., 2.], [3., 4.]]), torch.ones(2, 2)
        observed, original = [], N._apply_packed_gradient_rows
        def inspect(*args, **kwargs):
            if H.current_packed_row_owner() is other:
                observed.append(args[3].clone())
                return 0
            return original(*args, **kwargs)
        with patch.object(N, "_apply_packed_gradient_rows", side_effect=inspect), H.packed_row_owner(other):
            other.learn_from_gradient(activity, downstream, 1.)
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()):
                self.assertFalse(H.packed_derivative_collective_active())
                other.learn_from_gradient(activity, downstream, 1.)
                with self.assertRaisesRegex(RuntimeError, "cannot mutate"):
                    self.runtime.dynamics["r0"].fill_ternary_(-1)
                other.fill_ternary_(1)
        self.assertEqual(len(observed), 2)
        self.assertTrue(torch.equal(observed[0], observed[1]))
        with Q.native_parameter_read_only(), self.assertRaisesRegex(RuntimeError, "cannot mutate"):
            other.fill_ternary_(0)

    def test_selected_drive_journal_uses_one_authorized_file_and_that_drives_live_reserve(self):
        pool = importlib.import_module(P + ".drive_pool")
        drive = self.directory / "selected-drive"; drive.mkdir()
        backing = drive / ".omni-spill-learning-fixture"; backing.mkdir()
        root_stat, backing_stat = drive.stat(), backing.stat()
        with self.ledger._transaction() as database:
            database.execute("INSERT INTO drive_pools VALUES(?,?,?,?,?,?,?,?,?)", ("learning-pool", str(drive), str(backing),
                str(root_stat.st_dev), str(root_stat.st_ino), str(backing_stat.st_dev), str(backing_stat.st_ino), "fixture-volume", 1))
            database.execute("INSERT INTO drive_access VALUES(?,?)", (self.policy.shared_resource_owner_id, "learning-pool"))
        self.settings["storageDirectories"] = [str(drive)]
        self.policy.device_resources = D.DeviceResourceManager(self.settings, policy=self.policy)
        free = [100 * O.GIB]
        self.policy.device_resources._drive_pool = pool.DrivePoolManager(self.policy,
            self.policy.device_resources.settings, disk_usage=lambda _path: SimpleNamespace(total=128 * O.GIB, free=free[0]))
        original, reserve = self.snapshot(), self.policy.reserve_ram
        def bounded(size, purpose):
            if purpose == "Standard exact logical derivative and RAM beforeimage journal":
                raise O.NeuralStateResourcePause("fixture RAM-only journal unavailable", {"paused": True, "recoverable": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=bounded), \
                patch.object(self.policy, "require_disk", side_effect=AssertionError("unselected default drive probed")):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as step:
                selected = step.path
                self.assertEqual(selected.parent.parent, backing)
                self.assertEqual(list(selected.parent.iterdir()), [selected])
                self.assertEqual(step.controller.database.execute("PRAGMA journal_mode").fetchone()[0], "memory")
                self.backwards(); self.assert_snapshot(original)
                free[0] = O.GIB
                with self.assertRaisesRegex(O.NeuralStateResourcePause, "selected drive reserve"):
                    step._reserve(disk_bytes=4096)
                self.assert_snapshot(original)
                free[0] = 100 * O.GIB
            self.assertFalse(selected.exists())
        self.assertEqual(self.ledger.status()["physicalSpillUsageBytes"], 0)
        self.assertFalse(self.brain._live_paging_cache_directory.exists())

    def test_postcommit_retirement_retains_exact_owner_and_retry_never_relearns(self):
        reserve, failed = self.policy.reserve_ram, []
        def issued(size, purpose):
            lease = reserve(size, purpose)
            if purpose == "Standard exact logical derivative and RAM beforeimage journal":
                release = lease.release
                def once():
                    if not failed:
                        failed.append(True)
                        raise O.NeuralStateResourcePause("fixture release acknowledgement unavailable", {"paused": True, "recoverable": True})
                    return release()
                lease.release = once
            return lease
        with patch.object(self.policy, "reserve_ram", side_effect=issued):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as step:
                self.backwards()
        self.assertTrue(step.committed); self.assertTrue(step.cleanup_pending)
        self.assertIs(self.runtime._learning_wave, step)
        self.assertEqual(self.brain.__dict__[L._CLEANUP], [step])
        finished, random = self.snapshot(), torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(O.NeuralStateResourcePause, "must settle"):
            self.runtime(torch.ones(1, 1, 2))
        with patch.object(N, "_apply_packed_gradient_rows", side_effect=AssertionError("retirement must not relearn")):
            L.retry_standard_learning_cleanup(self.brain)
        self.assert_snapshot(finished)
        self.assertTrue(torch.equal(random, torch.random.get_rng_state()))
        self.assertFalse(self.brain.__dict__.get(L._CLEANUP)); self.assertIsNone(self.runtime._learning_wave)

    def test_resource_callback_cannot_reenter_or_change_native_owners_before_admission(self):
        reserve, probes = self.policy.reserve_ram, []
        def observed(size, purpose):
            if purpose == "Standard exact logical derivative and RAM beforeimage journal":
                with self.assertRaisesRegex(O.NeuralStateResourcePause, "must settle"):
                    self.runtime(torch.ones(1, 1, 2))
                with self.assertRaisesRegex(RuntimeError, "cannot mutate"):
                    self.runtime.dynamics["r0"].fill_ternary_(-1)
                probes.append(True)
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=observed):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()): self.backwards()
        self.assertEqual(probes, [True])

    def test_actual_experience_entry_joins_same_brain_neuron_update_without_full_constructor(self):
        brain_type = self.application_shell()
        before = self.snapshot()
        # Keep this smallest positive-update fixture independent of earlier
        # tests' noise draws without altering the application's learner.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            result = brain_type._optimize_experience(self.brain, "one source record", torch.tensor([.2, -.1]), 1,
                commit_stability=False)
        self.assertEqual(self.brain.counters["training_steps"], 1)
        self.assertEqual(len(self.optimizer_boundaries), 1)
        self.assertIn("decoder.standard_regional.dynamics.r0", self.optimizer_boundaries[0][2])
        self.assertIn("decoder.standard_regional.branches.r0", self.optimizer_boundaries[0][2])
        self.assertEqual(result["regional_learning_cleanup_pending"], 0.)
        current = dict(self.runtime.named_buffers())
        self.assertTrue(any(not torch.equal(value, current[name]) for name, value in before.items()
            if name.startswith(("dynamics.", "branches.")) and name.endswith("_connection_state")))
        self.assertIsNone(self.runtime._learning_wave)

    def test_actual_streaming_entry_combines_two_source_records_before_one_normalized_update(self):
        brain_type = self.application_shell()
        result = brain_type._optimize_streaming_experience_batch(self.brain,
            [("first source", torch.tensor([.2, -.1])), ("second source", torch.tensor([-.3, .4]))])
        self.assertEqual(self.brain.counters["training_steps"], 1)
        self.assertEqual(len(self.optimizer_boundaries), 1)
        self.assertEqual(self.optimizer_boundaries[0][0], .5)
        self.assertIn("decoder.standard_regional.branches.r0", self.optimizer_boundaries[0][2])
        self.assertEqual((result["records"], result["optimizer_steps"], result["regional_learning_cleanup_pending"]), (2., 1., 0.))
        self.assertIsNone(self.runtime._learning_wave)

    def test_disabled_best_pick_training_never_computes_or_updates_compartments(self):
        self.brain.config.best_work_enabled = False
        before = self.snapshot()
        with patch.object(self.runtime.branches["r0"], "forward", side_effect=AssertionError("disabled input branches computed")):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as step:
                self.backwards()
                names = {row[0] for row in step.controller.database.execute("SELECT DISTINCT owner FROM derivatives")}
                self.assertIn("decoder.standard_regional.dynamics.r0", names)
                self.assertFalse(any(".branches." in name for name in names))
        current = dict(self.runtime.named_buffers())
        for name, value in before.items():
            if name.startswith("branches."): self.assertTrue(torch.equal(value, current[name]), name)

    def test_existing_complete_collective_remains_only_derivative_authority_with_typed_best_pick_scope(self):
        owners = {"decoder.standard_regional." + name: node for name, node in self.runtime.named_modules()
            if type(node) is N.PackedAdaptiveBitLinear}
        context = SimpleNamespace(device=torch.device("cpu"), backend=None, distributed=False,
            is_rank_zero=True, world_size=1, rank=0)
        held = self.policy.reserve_ram(8 * O.MIB, "test-owned existing whole-model derivative envelope")
        self.scope.callback(held.release)
        outer = C.PackedCollectiveController(owners, context, self.directory / "outer-collective",
            N._apply_packed_gradient_rows, database_path=":memory:", journal_mode="MEMORY")
        self.scope.callback(outer.close)
        outer.begin("existing-source-step")
        before = self.snapshot()
        with H.packed_derivative_sink(outer), patch.object(C.PackedCollectiveController, "__init__",
                side_effect=AssertionError("nested learner created")):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as nested:
                self.assertIsNone(nested)
                self.assertIs(H.current_packed_derivative_sink(), outer)
                self.backwards(); self.assert_snapshot(before)
            self.assertIsNone(self.runtime._learning_wave)
        names = {row[0] for row in outer.database.execute("SELECT DISTINCT owner FROM derivatives")}
        self.assertIn("decoder.standard_regional.branches.r0", names)
        outer.commit()
        self.assertIsNone(self.runtime._learning_wave)

    def test_actual_dialogue_steps_each_commit_their_typed_native16_wave(self):
        brain_type = self.dialogue_application_shell()
        result = brain_type._optimize_dialogue_pair(self.brain, "hi", "ok", torch.tensor([.2, -.1]),
            steps=2, commit_stability=False)
        self.assertEqual(self.brain.counters["training_steps"], 2)
        self.assertEqual(len(self.optimizer_boundaries), 2)
        self.assertTrue(all("decoder.standard_regional.branches.r0" in row[2] for row in self.optimizer_boundaries))
        self.assertEqual(result["regional_learning_cleanup_pending"], 0.)

    def test_actual_exact_dialogue_covers_all_literal_targets_with_packed_only_optimizer(self):
        brain_type = self.dialogue_application_shell()
        response = "abcde"
        expected = list(self.brain._local_exact_dialogue_windows("q", response, training_sequence_tokens=7))
        self.assertGreater(len(expected), 1)
        result = brain_type._optimize_exact_dialogue_pair(self.brain, "q", response, torch.tensor([.2, -.1]),
            1, False, 7)
        self.assertEqual((result["target_tokens"], result["target_windows"], result["optimizer_steps"]),
            (len(response.encode()) + 1, len(expected), 1))
        self.assertEqual(len(self.optimizer_boundaries), 1)
        self.assertIn("decoder.standard_regional.dynamics.r0", self.optimizer_boundaries[0][2])
        self.assertEqual(self.brain.counters["training_steps"], 1)

    def test_actual_leased_literal_window_joins_its_exact_ids_and_cue_then_commits_once(self):
        brain_type = self.dialogue_application_shell()
        ids, cue = [260, 100, 101, 2], torch.tensor([.2, -.1])
        digest = L.window_source_identity(self.brain, ids, cue)
        self.assertNotEqual(digest, L.window_source_identity(self.brain, [260, 100, 102, 2], cue))
        self.assertNotEqual(digest, L.window_source_identity(self.brain, ids, cue + .1))
        result = brain_type._optimize_leased_dialogue_window(self.brain, ids, cue)
        self.assertEqual((result["target_tokens"], result["regional_learning_cleanup_pending"]), (3, 0.))
        self.assertEqual(len(self.optimizer_boundaries), 1)
        self.assertIn("decoder.standard_regional.branches.r0", self.optimizer_boundaries[0][2])
        self.assertEqual(self.brain.counters["training_steps"], 1)

    def test_initial_ram_callback_cannot_mutate_raw_original_native16_alias(self):
        reserve, before = self.policy.reserve_ram, self.snapshot()
        def raw_alias(size, purpose):
            if purpose == "Standard exact logical derivative and RAM beforeimage journal":
                with self.assertRaisesRegex(RuntimeError, "read-only"):
                    self.runtime.dynamics["r0"]._connection_state.data.fill_(7)
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=raw_alias):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()): pass
        self.assert_snapshot(before)

    def test_initial_callback_buffer_replacement_is_rejected_before_source_adoption(self):
        reserve = self.policy.reserve_ram
        node = self.runtime.dynamics["r0"]
        original = node._connection_state
        replacement = original.clone()
        def replace(size, purpose):
            if purpose == "Standard exact logical derivative and RAM beforeimage journal":
                node._buffers["_connection_state"] = replacement
            return reserve(size, purpose)
        try:
            with patch.object(self.policy, "reserve_ram", side_effect=replace), \
                    self.assertRaisesRegex(RuntimeError, "source bindings changed"):
                with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()):
                    self.fail("replaced original source was admitted")
            self.assertIsNone(self.runtime._learning_wave)
        finally:
            node._buffers["_connection_state"] = original

    def test_actual_candidate_training_logical_group_uses_one_regional_commit(self):
        brain_type = self.dialogue_application_shell()
        brain = self.brain
        brain._runtime_training_max_seq_len = 3
        brain._training_resource_plan = lambda: {"pauseBeforeStep": False, "physicalBatchRecords": 1,
            "windowTokens": 3, "gradientAccumulation": 2}
        brain._check_neural_learning_boundary = MethodType(brain_type._check_neural_learning_boundary, brain)
        brain.parameter_checksum = lambda: self.runtime.source_digest(self.runtime.output._connection_state)
        brain._ternary_export_roots = brain._slow_transaction_modules
        brain._snapshot_slow_transaction_state = lambda **_options: {}
        brain._restore_slow_transaction_state = lambda _snapshot: None
        brain._restore_candidate_checkpoint = lambda _path: None
        brain._begin_candidate = lambda _kind: ("inert-candidate-id", self.directory / "inert-candidate")
        brain._record_candidate = lambda *_args, **_kwargs: None
        brain._save_training_candidate_core = lambda _path: None
        brain._evaluate_experience = lambda *_args: 1.  # Promotion UI/quality is not under test.
        brain.memory = SimpleNamespace(vector_for_text=lambda _text: torch.tensor([.2, -.1]))
        class Replay(list):
            def truncate(self, count): del self[count:]
        brain.replay = Replay()
        brain._append_selected_replay_batch = lambda values: brain.replay.extend(value.detach() for value in values)
        brain.save = lambda: None
        brain.metrics = lambda: {}
        brain.events = SimpleNamespace(append=lambda *_args: None)
        result = inspect.unwrap(brain_type.train)(brain, texts=["a", "b"], epochs=1)
        self.assertEqual((result["samples"], result["optimizerSteps"]), (2, 1))
        self.assertEqual(result["regional_learning_cleanup_pending"], 0.)
        self.assertEqual(len(self.optimizer_boundaries), 1)
        self.assertEqual(brain.counters["training_steps"], 1)
        self.assertIn("decoder.standard_regional.branches.r0", self.optimizer_boundaries[0][2])
        self.assertIsNone(self.runtime._learning_wave)

    def test_actual_media_entry_updates_registered_same_brain_sensory_heads(self):
        B = importlib.import_module(P + ".brain")
        M = importlib.import_module(P + ".modalities")
        self.runtime.close()
        self.runtime = R.StandardRegionalRevisiting(2, reserve=self.policy.reserve_ram, working_pager=self.pager,
            modality_channels=2, generator=torch.Generator(device="cpu").manual_seed(67))
        self.decoder.standard_regional = self.runtime
        hub = object.__new__(M.ModalityHub); torch.nn.Module.__init__(hub)
        hub.config = self.brain.config
        with N.native_packed_initialization(torch.Generator().manual_seed(71)):
            hub.audio = M.TinyAudioCodec(2, 8, 2)
            hub.imagination_selector = N.PackedAdaptiveBitLinear(2, 3)
        for name, kind in (("vision", M.TinyVisionEncoder), ("image", M.TinyImageImagination), ("video", M.TinyVideoImagination)):
            component = object.__new__(kind); torch.nn.Module.__init__(component); setattr(hub, name, component)
        self.brain.modalities = hub
        sensory = self.runtime.sensory
        sensory.__dict__.update(_brain=weakref.ref(self.brain), _hub=weakref.ref(hub), _decoder=weakref.ref(self.decoder),
            _components=tuple(weakref.ref(getattr(hub, name)) for name in ("vision", "image", "audio", "video")))
        for name in ("vision", "image", "audio", "video"):
            getattr(hub, name).__dict__["_standard_sensory_feedback"] = weakref.ref(sensory)
        self.brain.config.__dict__.update(vsa_dim=2, audio_samples=8, learning_rate=.01, grad_clip=1.,
            audio_enabled=True, vision_enabled=False, image_enabled=False, video_enabled=False, hardware_tier="personal")
        self.brain._media_idea = lambda _name: torch.tensor([[.2, -.1]])
        self.brain._iter_audio_windows = lambda _path: iter(((torch.linspace(-.7, .7, 8).reshape(1, 1, 8), 8),))
        self.brain._check_neural_learning_boundary = MethodType(B.AdaptiveBrain._check_neural_learning_boundary, self.brain)
        self.brain._stability_penalty = lambda _parameters: torch.tensor(0.)
        self.brain._accumulate_slow_importance = lambda _parameters: None
        self.brain._commit_slow_anchors = lambda **_options: None
        self.brain._admit_sensory_embedding = lambda value, **_options: {"assemblyId": "inert-neural-assembly",
            "vector": value.detach().reshape(-1)}
        self.brain.modality_training = {"audio": 0}
        observed, commit = [], L.StandardRegionalLearningStep.commit
        def actual(step):
            observed.append({row[0] for row in step.controller.database.execute("SELECT DISTINCT owner FROM derivatives")})
            return commit(step)
        with patch.object(L.StandardRegionalLearningStep, "commit", actual):
            result = B.AdaptiveBrain._train_media(self.brain, "inert-source.wav", "audio", "literal audio source",
                steps=1, content_sha256="f" * 64 + ":embedded-audio")
        self.assertEqual((result["trained"], result["primarySteps"], result["coverage"]["processedSamples"]), (True, 1, 8))
        self.assertEqual(result["regional_learning_cleanup_pending"], 0.)
        self.assertEqual(len(observed), 1)
        self.assertIn("decoder.standard_regional.sensory.heads.audio_spatial", observed[0])
        self.assertIn("decoder.standard_regional.sensory.heads.sensory_prediction", observed[0])
        self.assertEqual(self.brain.counters["training_steps"], 1)
        self.assertIsNone(self.runtime._learning_wave)

    def test_media_target_is_fenced_before_first_identity_reservation_and_binds_actual_values(self):
        target, reserve = torch.tensor([[[.2, -.4]]]), self.policy.reserve_ram
        before = target.clone()
        def changed(size, purpose):
            if purpose == "Standard bounded source-wave identity":
                with self.assertRaisesRegex(RuntimeError, "read-only"): target.data.add_(1)
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", side_effect=changed):
            with L.standard_regional_media_learning_batch(self.brain, target, fingerprint="e" * 64,
                    kind="audio", window=1, step=0) as first:
                original = first._source
        self.assertTrue(torch.equal(target, before))
        with L.standard_regional_media_learning_batch(self.brain, target + .1, fingerprint="e" * 64,
                kind="audio", window=1, step=0) as second:
            self.assertNotEqual(original, second._source)

    def test_cold_native_paged_source_is_fenced_without_moving_or_cloning_original_buffers(self):
        NP = importlib.import_module(P + ".native_core_paging")
        pager = NP.NativeCorePager(self.directory / "native-cold", cpu_hot_bytes=0, resource_policy=self.policy,
            reserve_disk=self.policy.require_disk)
        original = self.runtime
        owner = None
        try:
            with pager.construction():
                owner = R.StandardRegionalRevisiting(2, reserve=self.policy.reserve_ram, working_pager=self.pager,
                    generator=torch.Generator().manual_seed(83))
            self.runtime = self.decoder.standard_regional = owner
            value, reserve = owner.dynamics["r0"]._connection_state, self.policy.reserve_ram
            storage = value.untyped_storage()._cdata
            def raw(size, purpose):
                if purpose == "Standard exact logical derivative and RAM beforeimage journal":
                    with self.assertRaisesRegex(RuntimeError, "read-only"): value.data.fill_(7)
                    self.assertEqual(owner.dynamics["r0"]._connection_state.untyped_storage()._cdata, storage)
                return reserve(size, purpose)
            with patch.object(self.policy, "reserve_ram", side_effect=raw):
                with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()): pass
            self.assertIs(owner.dynamics["r0"]._connection_state, value)
            self.assertEqual(value.untyped_storage()._cdata, storage)
        finally:
            if owner is not None: owner.close()
            self.runtime = self.decoder.standard_regional = original
            pager.close()

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
    def test_actual_mps_neuron_learning_keeps_original_backend_and_private_rng(self):
        from tests.engine.test_standard_regional_mps import StandardRegionalMpsCases
        self.runtime.to("mps")
        self.brain.device = torch.device("mps")
        before = self.runtime.dynamics["r0"]._connection_state.cpu().clone()
        cpu_random, mps_random = torch.random.get_rng_state().clone(), torch.mps.get_rng_state().clone()
        with StandardRegionalMpsCases.forbid_cpu_arithmetic():
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as step:
                output = self.runtime(torch.tensor([[[.2, -.3], [.4, .1]]], device="mps"))
                loss = (output - torch.tensor([[[.9, -.8], [-.6, .7]]], device="mps")).square().sum()
                loss.backward()
                self.assertEqual(self.runtime.dynamics["r0"]._connection_state.device.type, "mps")
                self.assertTrue(torch.equal(before, self.runtime.dynamics["r0"]._connection_state.cpu()))
                del loss, output
                gc.collect()
        torch.mps.synchronize()
        self.assertFalse(torch.equal(before, self.runtime.dynamics["r0"]._connection_state.cpu()))
        self.assertEqual(self.runtime.dynamics["r0"]._connection_state.device.type, "mps")
        self.assertTrue(torch.equal(cpu_random, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(mps_random, torch.mps.get_rng_state()))

    def test_foreign_sql_threads_are_denied_but_actual_forward_bound_backward_is_admitted(self):
        failures = []
        def foreign(operation):
            try: operation()
            except BaseException as error: failures.append(error)
        with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as step:
            cursor = step.controller.database.execute("SELECT 1")
            for operation in (lambda: step.controller.database.execute("SELECT 1"), cursor.fetchone):
                thread = threading.Thread(target=foreign, args=(operation,))
                thread.start(); thread.join(5)
                self.assertFalse(thread.is_alive())
            self.assertEqual(len(failures), 2)
            self.assertTrue(all(isinstance(error, RuntimeError) for error in failures))
            before = self.snapshot()
            output = self.runtime.dynamics["r0"](torch.tensor([[.2, -.3]]))
            loss = output.square().sum()
            failures.clear()
            thread = threading.Thread(target=foreign, args=(loss.backward,))
            thread.start(); thread.join(5)
            self.assertFalse(thread.is_alive()); self.assertEqual(failures, [])
            self.assert_snapshot(before)
            self.assertGreater(step.controller.database.execute("SELECT COUNT(*) FROM derivatives").fetchone()[0], 0)
            del loss, output
            gc.collect()

    def test_backward_binding_refuses_wrong_owner_or_source_without_a_generic_thread_grant(self):
        with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as step:
            binding = step.capture_backward_binding(self.runtime.dynamics["r0"])
            with self.assertRaisesRegex(RuntimeError, "exact original"):
                with H.activate_packed_derivative_binding(binding, self.runtime.dynamics["r1"]): pass
            original = step._source
            step._source = "0" * 64
            try:
                with self.assertRaisesRegex(RuntimeError, "exact original"):
                    with H.activate_packed_derivative_binding(binding, self.runtime.dynamics["r0"]): pass
            finally: step._source = original
            with self.assertRaisesRegex(TypeError, "issued callback"):
                with H.activate_packed_derivative_binding(object(), self.runtime.dynamics["r0"]): pass
        context = SimpleNamespace(device=torch.device("cpu"), distributed=False)
        with self.assertRaisesRegex(TypeError, "privately issued"):
            C.PackedCollectiveController({}, context, self.directory / "fake-thread-grant", N._apply_packed_gradient_rows,
                database_path=":memory:", standard_access=SimpleNamespace(open=lambda *_: None))

    def test_late_actual_backward_refuses_before_any_retired_wave_mutation(self):
        with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()):
            output = self.runtime.dynamics["r0"](torch.tensor([[.2, -.3]]))
            loss = output.square().sum()
        before = self.snapshot()
        try:
            with self.assertRaisesRegex(RuntimeError, "original"):
                loss.backward()
            self.assert_snapshot(before)
        finally:
            del loss, output
            gc.collect()

    def test_actual_old_wave_backward_cannot_join_or_poison_a_new_wave(self):
        with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()):
            old_output = self.runtime.dynamics["r0"](torch.tensor([[.2, -.3]]))
            old_loss = old_output.square().sum()
        try:
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()) as current:
                before = self.snapshot()
                with self.assertRaisesRegex(RuntimeError, "original"):
                    old_loss.backward()
                self.assert_snapshot(before)
                self.assertEqual(current.controller.database.execute("SELECT COUNT(*) FROM derivatives").fetchone()[0], 0)
                self.backwards()
                self.assertGreater(current.controller.database.execute("SELECT COUNT(*) FROM derivatives").fetchone()[0], 0)
        finally:
            del old_loss, old_output
            gc.collect()

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable")
    def test_actual_mps_failed_canonical_write_restores_original_native16_bytes(self):
        from tests.engine.test_standard_regional_mps import StandardRegionalMpsCases
        self.runtime.to("mps"); self.brain.device = torch.device("mps")
        before, apply, failures = self.snapshot(), N._apply_packed_gradient_rows, []
        def interrupted(*arguments, **options):
            changed = apply(*arguments, **options)
            if H.current_packed_derivative_sink() is None:
                failures.append(True)
                raise RuntimeError("injected MPS canonical update failure")
            return changed
        with StandardRegionalMpsCases.forbid_cpu_arithmetic(), \
                patch.object(N, "_apply_packed_gradient_rows", side_effect=interrupted), \
                self.assertRaisesRegex(RuntimeError, "MPS canonical update failure"):
            with L.standard_regional_learning_batch(self.brain, source_sha256=self.source()):
                output = self.runtime(torch.tensor([[[.2, -.3], [.4, .1]]], device="mps"))
                loss = output.square().sum(); loss.backward()
                del output, loss
                gc.collect()
        torch.mps.synchronize()
        self.assertTrue(failures); self.assert_snapshot(before)
        self.assertIsNone(self.runtime._learning_wave)


if __name__ == "__main__": unittest.main()
