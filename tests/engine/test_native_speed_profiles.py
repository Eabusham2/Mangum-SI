"""Tiny SQLite/profile and inert consumer tests; no neural brain or device."""
import copy
import hashlib
import importlib
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_operation_auto_policy import AUTO, Ops, WHOLE, sqlite_plan_reservations

PROFILES = importlib.import_module(AUTO.__package__ + ".native_speed_profiles")
RUNTIME = importlib.import_module(AUTO.__package__ + ".native_speed_profile_runtime")
CALIBRATION = importlib.import_module(AUTO.__package__ + ".native_speed_calibration")
COMPAT = importlib.import_module(AUTO.__package__ + ".execution_compatibility")


class Policy:
    def __init__(self): self.reservations, self.writes = [], []
    def reserve_ram(self, size, purpose):
        self.reservations.append((size, purpose))
        return nullcontext()
    def require_disk(self, size, purpose): self.writes.append((size, purpose))


class InertTensor:
    def __init__(self, shape, dtype="torch.int64"):
        self.shape, self.dtype = shape, dtype
    def __repr__(self): raise AssertionError("tensor content is not a performance fingerprint")
    def tolist(self): raise AssertionError("profile must not read tensor values")
    def numpy(self): raise AssertionError("profile must not read tensor values")


class Owner:
    def __init__(self, **values): self.__dict__.update(values)


def candidates():
    home = Ops.candidate("cpu", "native-cpu", "a")
    other = Ops.candidate("mps", "native-metal", "b")
    third = {**other, "planSha256": "c" * 64, "deviceId": "another-admitted-route"}
    return [home, other, third]


def decision(selected):
    return {"decision": "propose-at-quiescence", "calibration": {"validControls": True},
        "proposedCandidate": {"planSha256": selected["planSha256"]},
        "candidateEvidence": {"samples": 3, "sumNanoseconds": "30"}}


class NativeSpeedProfileCases(unittest.TestCase):
    def store(self, root, policy=None):
        policy = policy or Policy()
        return PROFILES.SpeedProfileStore(Path(root) / "profiles.sqlite3", reserve_ram=policy.reserve_ram, require_disk=policy.require_disk)

    def runtime_fixture(self, root):
        policy = Policy()
        brain = Owner(brain_id="owned-brain", engine_path=Path(root) / "engine", resource_policy=policy,
            config=Owner(architecture="standard", d_model=8, n_layers=2, n_heads=2, vocab_size=258, max_seq_len=2048),
            counters={"training_steps": 7}, mutable_state_manifest={"generation": "d" * 64})
        module = Owner(_buffers={"codes": InertTensor((8, 2), "torch.uint8")}, _non_persistent_buffers_set=set(), in_features=8, out_features=8)
        operation = {"identity": {"topologySha256": "1" * 64, "policySha256": "2" * 64, "budgetSha256": "3" * 64,
                "workKind": "native.decoder.uncached-full-forward"},
            "closure": {"modules": {id(module): module}, "names": {id(module): "decoder.block.0"}},
            "window": InertTensor((1, 8)), "cue": None, "forwardGeometry": {"input": [1, 8]},
            "privateInputTextNeverForPersistence": "secret-personal-fact-abcdef"}
        return Owner(brain=brain), operation, {"binding": {"ownerSessionId": "different-each-process"}}, candidates()

    def test_real_sqlite_profile_stop_is_not_an_optional_miss(self):
        ledger, _issued, reserve = sqlite_plan_reservations(self)
        with tempfile.TemporaryDirectory() as root:
            store = PROFILES.SpeedProfileStore(Path(root) / "profiles.sqlite3", reserve_ram=lambda n, _label: reserve(n),
                require_disk=lambda *_args: None)
            pool, fingerprint = candidates(), "1" * 64
            profile = PROFILES.NativeSpeedProfile(store, fingerprint, pool)
            profile.record(decision(pool[1]), pool[1])
            original = PROFILES.candidate_hint_sha(pool[1])
            interrupted = None
            observed = []

            def hook(event, args):
                if interrupted is not None and event == "sqlite3.connect" and str(args[0]).startswith(store.path.as_uri() + "?"):
                    observed.append(interrupted)
                    raise interrupted

            sys.addaudithook(hook)
            for operation in (
                    lambda: PROFILES.prepare_speed_profile(Owner(speed_profile=lambda *_args:
                        PROFILES.NativeSpeedProfile(store, fingerprint, pool)), {}, {}, pool),
                    lambda: PROFILES.record_speed_profile(profile, decision(pool[2]), pool[2]),
                    lambda: store.discard(fingerprint)):
                with self.subTest(operation=operation):
                    stop = InterruptedError("original real speed-profile SQLite Stop")
                    interrupted = stop
                    try:
                        with self.assertRaises(InterruptedError) as actual: operation()
                    finally:
                        interrupted = None
                    self.assertIs(actual.exception, stop)
                    self.assertIs(observed[-1], stop)
                    self.assertEqual(store.get(fingerprint), original)
                    with ledger._transaction() as db:
                        self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)
            self.assertEqual(len(observed), 3)

            stop = InterruptedError("profile read Stop with lost RAM release acknowledgement")
            fault = OSError("the real RAM release committed before its acknowledgement was lost")
            release, attempts = ledger.release, []
            def lose_release(token):
                release(token)
                attempts.append(token)
                raise fault
            interrupted = stop
            try:
                with patch.object(ledger, "release", lose_release), self.assertRaises(InterruptedError) as actual:
                    store.get(fingerprint)
            finally:
                interrupted = None
            self.assertIs(actual.exception, stop)
            self.assertIs(stop.__cause__, fault)
            self.assertEqual(len(attempts), 1)
            self.assertEqual(store.get(fingerprint), original)
            with ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT count(*) FROM leases WHERE state='pending'").fetchone()[0], 0)

    def test_inconclusive_current_comparison_does_not_erase_a_profile_but_measured_loss_does(self):
        for candidate_ns, erases, replaces in ((99, False, False), (150, True, False), (150, False, True)):
            with self.subTest(candidate_ns=candidate_ns, concurrent_write=replaces), tempfile.TemporaryDirectory() as root:
                ops, store, fingerprint = Ops(), self.store(root), "1" * 64
                pool = [ops.current, ops.other]
                original = PROFILES.candidate_hint_sha(ops.other)
                self.assertTrue(store.put(fingerprint, original, decision(ops.other)["candidateEvidence"]))
                before, concurrent = store._record(fingerprint), []
                if replaces:
                    open_db = store._open
                    other = self.store(root)
                    def update_before_delete(*, write=False, create=False):
                        connection = open_db(write=write, create=create)
                        if write and not create:
                            self.assertTrue(other.put(fingerprint, original, {"samples": 4, "sumNanoseconds": "44"}))
                            concurrent.append(other._record(fingerprint))
                        return connection
                    store._open = update_before_delete
                ops.speed_profile = lambda _op, _review, candidates: PROFILES.NativeSpeedProfile(store, fingerprint, candidates)
                execute = ops.execute
                def measure(candidate, *args):
                    result = execute(candidate, *args)
                    if candidate == ops.other: ops.clock.now += candidate_ns - 10
                    return result
                ops.execute = measure
                policy = AUTO.OperationAutoPolicy("owned", ops, recorder=WHOLE.WholePathRecorder(clock_ns=ops.clock))
                self.addCleanup(policy.close)
                review = policy.prepare(); policy.arm(operation_id="profile-controlled-retune", reviewed=review["binding"])
                self.assertEqual(policy.consume(None, "image", [2, 3], lambda: self.fail("unexpected public replay")), [4, 6])
                self.assertEqual(len(ops.calls), 11)
                self.assertTrue(all(output.closed for output in ops.outputs))
                self.assertEqual(store.get(fingerprint), None if erases else original)
                if replaces:
                    self.assertEqual(len(concurrent), 1)
                    self.assertNotEqual(concurrent[0], before)
                    self.assertEqual(store._record(fingerprint), concurrent[0])
                proof = next(row["comparison"]["calibration"] for _, row in ops.rows if row["phase"] == "selection")
                self.assertEqual(proof.get("measuredLosingProfilePlanSha256"), ops.other["planSha256"] if candidate_ns == 150 else None)

    def test_save_reopen_restores_only_candidate_priority_and_keeps_unproven_hint(self):
        with tempfile.TemporaryDirectory() as root:
            pool = candidates()
            first = PROFILES.NativeSpeedProfile(self.store(root), "1" * 64, pool)
            self.assertIsNone(first.preferred_plan_sha)
            first.record(decision(pool[2]), pool[2])
            restored = PROFILES.NativeSpeedProfile(self.store(root), "1" * 64, copy.deepcopy(pool))
            self.assertEqual(restored.preferred_plan_sha, pool[2]["planSha256"])
            warm = next(CALIBRATION.calibration_rounds(pool, pool[0], 3, preferred_plan_sha=restored.preferred_plan_sha))[1]
            self.assertEqual([index for index, _plan, _marker in warm], [0, 2, 1])
            rounds = [(sample, list(entries)) for sample, entries in CALIBRATION.calibration_rounds(pool, pool[0], 3,
                preferred_plan_sha=restored.preferred_plan_sha)]
            self.assertEqual(len(rounds), 4)
            self.assertTrue(all(len(entries) == 5 for sample, entries in rounds if sample >= 0))
            restored.record({"decision": "retain-supported-current-fallback"}, pool[0])
            self.assertEqual(PROFILES.NativeSpeedProfile(self.store(root), "1" * 64, pool).preferred_plan_sha, pool[2]["planSha256"])

    def test_source_candidate_not_disk_descriptor_is_used_and_changed_pool_is_not_authorized(self):
        with tempfile.TemporaryDirectory() as root:
            pool = candidates(); profile = PROFILES.NativeSpeedProfile(self.store(root), "1" * 64, pool)
            profile.record(decision(pool[1]), {**pool[1], "backendMode": "unapproved"})
            self.assertIsNone(self.store(root).get("1" * 64))
            profile.record(decision(pool[1]), pool[1])
            self.assertIsNone(PROFILES.NativeSpeedProfile(self.store(root), "1" * 64, [pool[0]]).preferred_plan_sha)
            self.assertIsNone(PROFILES.NativeSpeedProfile(self.store(root), "1" * 64, [pool[0], pool[1], pool[1]]).preferred_plan_sha)

    def test_fingerprint_excludes_live_inputs_outputs_randomness_and_owner_session(self):
        pool = candidates()
        identity = {"topologySha256": "1" * 64, "policySha256": "2" * 64, "budgetSha256": "3" * 64,
            "workKind": "native.decoder.step", "stageCoverage": ["cached-step"],
            "cache": {"heat": "warm", "backendInitialization": "warm", "logicalStateSha256": "a" * 64}}
        kwargs = dict(model_sha256="4" * 64, runtime_sha256="5" * 64, geometry_sha256="6" * 64, candidates=pool)
        first = PROFILES.profile_fingerprint(identity=identity, **kwargs)
        altered = {**identity, "workloadSha256": "secret input", "samplingContractSha256": "private RNG", "ownerSessionId": "new owner",
            "cache": {**identity["cache"], "logicalStateSha256": "b" * 64}}
        self.assertEqual(first, PROFILES.profile_fingerprint(identity=altered, **kwargs))
        for field in ("topologySha256", "policySha256", "budgetSha256", "workKind", "stageCoverage"):
            self.assertNotEqual(first, PROFILES.profile_fingerprint(identity={**identity, field: "changed"}, **kwargs))
        for field in ("heat", "backendInitialization"):
            changed_cache = {**identity["cache"], field: "cold"}
            self.assertNotEqual(first, PROFILES.profile_fingerprint(identity={**identity, "cache": changed_cache}, **kwargs))
        for field in ("model_sha256", "runtime_sha256", "geometry_sha256"):
            self.assertNotEqual(first, PROFILES.profile_fingerprint(identity=identity, **{**kwargs, field: "7" * 64}))

    def test_prepared_workload_class_does_not_restore_a_hint_for_a_different_schedule_or_storage(self):
        with tempfile.TemporaryDirectory() as root, patch.object(RUNTIME, "_runtime_sha", return_value="a" * 64):
            ops, operation, review, pool = self.runtime_fixture(root)
            operation["identity"]["workKind"] = "native.training.prepared-whole-wave"
            geometry = {"preparedShapeSha256": "c" * 64, "schedule": {"physicalBatchRecords": 2, "gradientAccumulation": 2},
                "preparedStorage": "ram"}
            operation["forwardGeometry"] = geometry
            original = RUNTIME.make_native_speed_profile(ops, operation, review, pool)
            original.record(decision(pool[1]), pool[1])
            restored = RUNTIME.make_native_speed_profile(ops, operation, review, pool)
            self.assertEqual(restored.preferred_plan_sha, pool[1]["planSha256"])
            for changed in ({**geometry, "schedule": {**geometry["schedule"], "physicalBatchRecords": 1}},
                            {**geometry, "preparedStorage": "sqlite"}):
                revised = RUNTIME.make_native_speed_profile(ops, {**operation, "forwardGeometry": changed}, review, pool)
                self.assertNotEqual(revised.fingerprint, original.fingerprint)
                self.assertIsNone(revised.preferred_plan_sha)

    def test_real_runtime_adapter_is_stable_across_owner_objects_and_reads_no_tensor_values(self):
        with tempfile.TemporaryDirectory() as root, patch.object(RUNTIME, "_runtime_sha", return_value="a" * 64):
            ops, operation, review, pool = self.runtime_fixture(root)
            first = RUNTIME.make_native_speed_profile(ops, operation, review, pool)
            self.assertIsNone(first.preferred_plan_sha)
            first.record(decision(pool[2]), pool[2])
            other_ops, other_operation, other_review, other_pool = self.runtime_fixture(root)
            restored = RUNTIME.make_native_speed_profile(other_ops, other_operation, other_review, other_pool)
            self.assertEqual(first.fingerprint, restored.fingerprint)
            self.assertEqual(restored.preferred_plan_sha, pool[2]["planSha256"])
            data = (Path(root) / "engine/state/native-speed-profiles.sqlite3").read_bytes()
            self.assertNotIn(b"secret-personal-fact-abcdef", data)
            self.assertNotIn(b"owned-brain", data)
            self.assertNotIn(b"decoder.block.0", data)
            self.assertTrue(ops.brain.resource_policy.reservations)
            self.assertTrue(ops.brain.resource_policy.writes)

    def test_model_generation_runtime_geometry_hardware_and_budget_changes_do_not_restore_hint(self):
        with tempfile.TemporaryDirectory() as root, patch.object(RUNTIME, "_runtime_sha", return_value="a" * 64):
            ops, operation, review, pool = self.runtime_fixture(root)
            original = RUNTIME.make_native_speed_profile(ops, operation, review, pool)
            original.record(decision(pool[1]), pool[1])
            for change in ("model", "geometry", "hardware", "budget", "runtime"):
                fresh_ops, fresh_op, fresh_review, fresh_pool = self.runtime_fixture(root)
                if change == "model": fresh_ops.brain.mutable_state_manifest["generation"] = "e" * 64
                if change == "geometry": fresh_op["window"].shape = (1, 9)
                if change == "hardware": fresh_op["identity"]["topologySha256"] = "f" * 64
                if change == "budget": fresh_op["identity"]["budgetSha256"] = "f" * 64
                with patch.object(RUNTIME, "_runtime_sha", return_value=("b" if change == "runtime" else "a") * 64):
                    fresh = RUNTIME.make_native_speed_profile(fresh_ops, fresh_op, fresh_review, fresh_pool)
                self.assertIsNone(fresh.preferred_plan_sha, change)

    def test_actual_runtime_fingerprint_reads_metadata_not_neural_state(self):
        # Actual installed PyTorch/build/source metadata; no tensor allocation,
        # model constructor, device transfer or forward/inference is involved.
        with tempfile.TemporaryDirectory() as root:
            ops, operation, review, pool = self.runtime_fixture(root)
            ops.brain.device = "cpu"
            profile = RUNTIME.make_native_speed_profile(ops, operation, review, pool)
            self.assertEqual(len(profile.fingerprint), 64)
            self.assertIsNone(profile.preferred_plan_sha)
            self.assertFalse((Path(root) / "engine/state/native-speed-profiles.sqlite3").exists())

    def test_rebound_accelerator_slot_cannot_restore_old_speed_hint(self):
        with tempfile.TemporaryDirectory() as root:
            ops, operation, review, pool = self.runtime_fixture(root)
            ops.brain.device = "cuda:0"
            with patch.object(RUNTIME, "_read_hardware_identity", side_effect=[
                {"accelerator": {"uuid": "first"}}, {"accelerator": {"uuid": "second"}},
            ]) as read_identity:
                original = RUNTIME.make_native_speed_profile(ops, operation, review, pool)
                original.record(decision(pool[1]), pool[1])
                rebound = RUNTIME.make_native_speed_profile(ops, operation, review, pool)
                self.assertNotEqual(original.fingerprint, rebound.fingerprint)
                self.assertIsNone(rebound.preferred_plan_sha)
                self.assertEqual([call.args for call in read_identity.call_args_list], [("cuda:0",), ("cuda:0",)])

    def test_source_hash_cache_retains_the_complete_runtime_dependency_walk(self):
        directory = Path(RUNTIME.__file__).parent
        paths = [directory / name for name in RUNTIME._SOURCES]
        suffixes = {".cpp", ".cu", ".cuh", ".hip", ".h", ".metal", ".metallib", ".comp", ".spv",
            ".txt", ".so", ".dylib", ".dll", ".json"}
        for subdirectory in (directory / "kernels", directory / "native"):
            if subdirectory.is_dir():
                paths.extend(path for path in subdirectory.iterdir() if path.is_file() and path.suffix in suffixes)
        # Tiny byte files exercise the actual current footprint (at least129
        # on source-only platforms), without reading binaries or using Torch.
        count = max(129, len({str(path) for path in paths}))
        cache = COMPAT._file_seal
        cache.cache_clear(); self.addCleanup(cache.cache_clear)
        with tempfile.TemporaryDirectory() as root:
            files = [Path(root) / (str(index) + ".py") for index in range(count)]
            for index, path in enumerate(files): path.write_bytes(str(index).encode("ascii"))
            cold = [RUNTIME._source_sha(path) for path in files]
            before = cache.cache_info()
            self.assertEqual([COMPAT._digest(path) for path in files], cold)
            after = cache.cache_info()
            self.assertGreaterEqual(after.maxsize, count)
            self.assertEqual(after.currsize, count)
            self.assertEqual(after.misses, before.misses)
            self.assertEqual(after.hits - before.hits, count)

    def test_source_hash_cache_rechecks_fresh_stat_after_same_size_content_change(self):
        cache = COMPAT._file_seal
        cache.cache_clear(); self.addCleanup(cache.cache_clear)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.py"; path.write_bytes(b"first")
            def checked(): return RUNTIME._source_sha(path)
            self.assertEqual(checked(), hashlib.sha256(b"first").hexdigest())
            self.assertEqual(checked(), hashlib.sha256(b"first").hexdigest())
            before = cache.cache_info(); stamp = path.stat()
            path.write_bytes(b"other")
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 2_000_000_000))
            self.assertEqual(path.stat().st_size, stamp.st_size)
            self.assertEqual(checked(), hashlib.sha256(b"other").hexdigest())
            self.assertEqual(cache.cache_info().misses, before.misses + 1)
            self.assertEqual(cache.cache_info().hits, before.hits)

    def test_runtime_hints_bind_frozen_code_and_refuse_unknown_frozen_identity(self):
        frozen = importlib.import_module(RUNTIME.__package__ + ".frozen_runtime_code")
        owner = Owner(device="cpu")
        with patch.object(frozen, "capture_frozen_runtime_code", return_value=None):
            ordinary = RUNTIME._runtime_sha(owner)
        with patch.object(frozen, "capture_frozen_runtime_code", return_value={"pyzSha256": "a" * 64}):
            first = RUNTIME._runtime_sha(owner)
        with patch.object(frozen, "capture_frozen_runtime_code", return_value={"pyzSha256": "b" * 64}):
            second = RUNTIME._runtime_sha(owner)
        self.assertEqual(len({ordinary, first, second}), 3)
        with patch.object(frozen, "capture_frozen_runtime_code", side_effect=ValueError("unknown frozen layout")):
            with self.assertRaisesRegex(ValueError, "unknown frozen layout"):
                RUNTIME._runtime_sha(owner)

    def test_runtime_hints_bind_original_projection_helper_dependencies(self):
        # Metadata-only: changing a helper must invalidate ordering hints,
        # even when the caller's tensor geometry and learned state are equal.
        names = ("basic_brain_controls.py", "basic_native_factory.py", "native_projection_construction.py",
            "basic_media_learning.py", "basic_table_layout.py", "router_state_paging.py", "training_randomness.py",
            "cooperative_projection_plans.py", "ultra_native_kernel.py", "jsonl_span_runtime.py",
            "ultra_connections.py", "ultra_paged_connections.py", "ultra_working_continuation.py")
        self.assertTrue(all(name in RUNTIME._SOURCES for name in names))
        owner = Owner(device="cpu")
        # Fix unrelated source hashes so concurrent development cannot make
        # this dependency test pass because a different file changed.
        with patch.object(RUNTIME, "_source_sha", return_value="a" * 64):
            baseline = RUNTIME._runtime_sha(owner)
        for changed in names:
            def source_sha(path, *stamp):
                return "f" * 64 if Path(path).name == changed else "a" * 64
            with patch.object(RUNTIME, "_source_sha", side_effect=source_sha):
                self.assertNotEqual(RUNTIME._runtime_sha(owner), baseline, changed)

    def test_only_linux_speed_hints_bind_the_linux_vulkan_verifier(self):
        owner = Owner(device="cpu")
        filename = "linux_vulkan_artifacts.py"

        def modified(path):
            return "f" * 64 if Path(path).name == filename else "a" * 64

        for platform_name in ("darwin", "linux"):
            platform_facts = SimpleNamespace(platform=platform_name, implementation=sys.implementation,
                byteorder=sys.byteorder)
            with self.subTest(platform=platform_name), patch.object(RUNTIME, "sys", platform_facts):
                with patch.object(RUNTIME, "_source_sha", return_value="a" * 64):
                    baseline = RUNTIME._runtime_sha(owner)
                with patch.object(RUNTIME, "_source_sha", side_effect=modified):
                    changed = RUNTIME._runtime_sha(owner)
                self.assertEqual(changed != baseline, platform_name == "linux")

    def test_unknown_or_corrupt_cache_is_not_replaced_and_cannot_fail_actual_operation(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "profiles.sqlite3"; path.write_bytes(b"foreign file, not a cache")
            store = self.store(root)
            self.assertIsNone(store.get("1" * 64))
            self.assertFalse(store.put("1" * 64, "2" * 64, {"samples": 3, "sumNanoseconds": "30"}))
            self.assertEqual(path.read_bytes(), b"foreign file, not a cache")
            broken = Owner(speed_profile=lambda *_args: (_ for _ in ()).throw(RuntimeError("metadata pressure")))
            self.assertIsNone(PROFILES.prepare_speed_profile(broken, {}, {}, []))
            PROFILES.record_speed_profile(Owner(record=lambda *_args: (_ for _ in ()).throw(OSError("disk full"))), {}, {})

    def test_dangling_cache_link_cannot_create_or_initialize_its_target(self):
        with tempfile.TemporaryDirectory() as root:
            store = self.store(root)
            foreign = Path(root) / "foreign.sqlite3"
            try: store.path.symlink_to(foreign)
            except (NotImplementedError, OSError) as error: self.skipTest(str(error))
            self.assertFalse(store.put("1" * 64, "2" * 64, {"samples": 3, "sumNanoseconds": "30"}))
            self.assertTrue(store.path.is_symlink())
            self.assertFalse(foreign.exists())

    def test_disk_admission_cannot_turn_an_absent_cache_into_a_foreign_writer(self):
        with tempfile.TemporaryDirectory() as root:
            store = self.store(root)
            before = []
            def admit_then_install_foreign(*_):
                self.assertFalse(store.path.exists())
                connection = sqlite3.connect(store.path)
                try:
                    connection.execute("PRAGMA application_id=451")
                    connection.execute("CREATE TABLE sentinel(value TEXT)")
                    connection.execute("INSERT INTO sentinel VALUES ('untouched')")
                    connection.commit()
                finally: connection.close()
                before.append(store.path.read_bytes())
            store.require_disk = admit_then_install_foreign
            self.assertFalse(store.put("1" * 64, "2" * 64, {"samples": 3, "sumNanoseconds": "30"}))
            self.assertEqual([store.path.read_bytes()], before)
            with sqlite3.connect(store.path) as connection:
                self.assertEqual(connection.execute("PRAGMA application_id").fetchone()[0], 451)
                self.assertEqual(connection.execute("SELECT value FROM sentinel").fetchone()[0], "untouched")

    def test_cache_limits_and_busy_database_preserve_ordinary_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            store = self.store(root)
            for index in range(70):
                self.assertTrue(store.put(f"{index:064x}", "a" * 64, {"samples": 3, "sumNanoseconds": "30"}))
            with sqlite3.connect(store.path) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM profiles").fetchone()[0], 64)
                connection.execute("BEGIN EXCLUSIVE")
                self.assertIsNone(self.store(root).get(f"{69:064x}"))
                self.assertFalse(self.store(root).put("f" * 64, "a" * 64, {"samples": 3, "sumNanoseconds": "30"}))

    def test_persisted_hint_does_not_skip_any_exact_current_consumer_trial(self):
        ops = Ops(); policy = AUTO.OperationAutoPolicy("owned", ops, recorder=WHOLE.WholePathRecorder(clock_ns=ops.clock))
        self.addCleanup(policy.close)
        calls, recorded = [], []
        profile = Owner(preferred_plan_sha=ops.other["planSha256"], record=lambda *args: recorded.append(args))
        ops.speed_profile = lambda *args: calls.append(args) or profile
        review = policy.prepare(); policy.arm(operation_id="profile-current-qualification", reviewed=review["binding"])
        self.assertEqual(policy.consume(None, "image", [2, 3], lambda: self.fail("unexpected ordinary fallback")), [4, 6])
        self.assertEqual(len(ops.calls), 11)
        self.assertEqual(len(calls), 1); self.assertEqual(len(recorded), 1)
        measured = [row["observation"] for _key, row in ops.rows if row["phase"] == "measured"]
        self.assertEqual(len(measured), 9)
        self.assertTrue(all(row["exactEmbeddingEquality"] for row in measured))
        self.assertEqual(recorded[0][1], ops.other)

    def test_profile_disk_admission_cannot_deliver_an_out_of_date_perception_result(self):
        with tempfile.TemporaryDirectory() as root:
            ops = Ops(); writes, ordinary = [], []
            def changed_owner(*_):
                ops.epoch += 1
                writes.append(ops.epoch)
            store = PROFILES.SpeedProfileStore(Path(root) / "profiles.sqlite3",
                reserve_ram=lambda *_: nullcontext(), require_disk=changed_owner)
            ops.speed_profile = lambda _op, _review, pool: PROFILES.NativeSpeedProfile(store, "1" * 64, pool)
            policy = AUTO.OperationAutoPolicy("owned", ops, recorder=WHOLE.WholePathRecorder(clock_ns=ops.clock))
            self.addCleanup(policy.close)
            review = policy.prepare(); policy.arm(operation_id="profile-late-owner", reviewed=review["binding"])
            baseline = ["fresh ordinary result"]
            def normal():
                ordinary.append(ops.epoch)
                return baseline
            actual = policy.consume(None, "image", [2, 3], normal)
            self.assertEqual(writes, [2])
            self.assertTrue(store.path.is_file(), "a genuine optional SQLite admission ran")
            self.assertIs(actual, baseline)
            self.assertEqual(ordinary, [2])
            self.assertTrue(all(output.closed and not output.taken for output in ops.outputs))
            self.assertEqual(policy.status()["qualifiedPlanCount"], 0)


if __name__ == "__main__": unittest.main()
