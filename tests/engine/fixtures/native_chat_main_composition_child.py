"""Real Worker/serve loop plus ONE test-only authenticated cold bootstrap.

Not worker.main(), not a public loader, and not a source/cursor producer.
The normal resume and body/receipt methods are unchanged. The managed parent
environment and one real shared ledger exist before any fixture admission.
"""
from contextlib import ExitStack, redirect_stdout
import copy
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import resource
import sqlite3
import sys
import threading
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path(os.environ["OMNI_NATIVE_COMPOSITION_SOURCE"]).resolve(strict=True)
CONTAINER = Path(os.environ["OMNI_NATIVE_COMPOSITION_ROOT"]).resolve(strict=True) / "native"
FORBIDDEN_CODE = (Path("/Users/eyadabushama/Documents/Omni-AGI"),
    Path("/Users/eyadabushama/.codex/worktrees/9eaa/Omni-AGI"),
    Path("/Users/eyadabushama/.codex/evidence/omni-valid-warm-directory-fixed.LPwiOt/snapshot"),
    Path("/Users/eyadabushama/.codex/evidence/omni-native-main-ram-observed.YvbZn7/snapshot"))


def audit(event, args):
    if event not in {"open", "ctypes.dlopen"} or not args or not isinstance(args[0], (str, bytes)): return
    path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
    if any(path == base or base in path.parents for base in FORBIDDEN_CODE):
        raise AssertionError("composition attempted a mutable/old implementation fallback: " + str(path))


sys.addaudithook(audit)
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tests/engine")]
import worker as W
import test_native_saved_finalization_worker as N
from test_ultra_valid_cold_saved_finalization import ValidColdSavedFinalizationCases as Cold
from test_ultra_valid_cold_saved_finalization import SOURCE_SHA, SOURCE_CHECKSUM, tree_sha
from test_ultra_real_source_factory import global_rng_signature
from omni_core.config import OmniConfig
from omni_core.ultra_host_resources import UltraHostResources
from omni_core.ultra_state_store import UltraStateStore
from omni_core.ultra_source_initialization import _normalized_source_record
from native_composition_guard import NumericLearningStepGuard
from native_ram_measurement import NativeRamMeasurement


class ManagedColdTarget(Cold):
    """Harness-only setup; inherited actual restore methods are unchanged."""
    def initialize_managed(self):
        self.stack = ExitStack()
        self.container = CONTAINER
        self.container.mkdir(mode=0o700)
        self.root, self.source = self.container / "restored", SOURCE
        self.host = self.worker = None
        self.cursors, self.readers, self.scopes, self.fast_observations = [], [], [], []
        self.policy = N.O.ResourcePolicy(self.container, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=N.O.MIB, disk_reserve_bytes=N.O.GIB,
            shared_resource_owner_id="numeric-valid-finalizer", shared_storage_pool_bytes=64 * N.O.MIB)
        self.policy._adaptive_disk_reserve = lambda _total: N.O.GIB  # explicit test-only floor, real statfs
        self.ledger = self.policy.shared_ledger
        if self.ledger.path.resolve() != Path(os.environ["OMNI_SHARED_RESOURCE_LEDGER"]).resolve(strict=True):
            raise AssertionError("native bootstrap must use the actual managed Main ledger")
        self.assertIsNone(self.policy.reading_provider)
        self._install_ram_measurement(NativeRamMeasurement(self.policy, self.container / "RAM-MEASUREMENTS.jsonl",
            family_rss_limit_bytes=N.O.GIB))
        self.original = N.PRIVATE._open_immutable_parent_source(self.source / "engine",
            "native-main-original", policy=self.policy)
        self.stack.callback(self.original.close)
        self.expected = N.PER.read_json(self.source.parent / "expected9.json")
        self.files = N.PER.read_json(self.source.parent / "selected-files.json")
        self.assertEqual(self.original.metadata_sha256, SOURCE_SHA)
        self.assert_original()
        stage = N.PRIVATE.stage_private_parent_source(self.source / "engine", self.root,
            "native-main-target", policy=self.policy)
        self.stack.callback(stage.close)
        stage.validate(); self.assertEqual(stage.metadata_sha256, SOURCE_SHA); stage.close()
        self.metadata = N.PER.read_json(self.root / "engine/brain.json")
        self.pointer, self.body = N.COMPLETE.validate_parent(self.metadata, "numeric-valid-finalizer")
        raw = self.body["config"]
        self.assertLessEqual(set(raw), {value.name for value in fields(OmniConfig)})
        self.config = OmniConfig(**copy.deepcopy(raw))
        _normalized_source_record(self.config)
        self.assertEqual(N.COMPLETE.canonical(self.config.to_dict()), N.COMPLETE.canonical(raw))
        self.verification = UltraHostResources(self.policy); self.stack.callback(self.verification.close)
        self.verified_store = UltraStateStore(self.root / "engine/ultra-state/host", self.pointer.owner_scope,
            metadata_budget_bytes=8 * N.O.MIB, payload_budget_bytes=(1 << 53) - 1, chunk_bytes=65536,
            max_depth=128, max_nodes=1000000, reserve=self.verification.reserve_ram,
            reserve_spill=self.verification.reserve_spill)
        self.stack.callback(self.verified_store.close)
        self.state = self.verified_store.load(self.pointer, lazy=True)
        self.assertEqual(self.state["metadata"], self.body)
        self.assertEqual((self.state["brainId"], self.state["revision"]), (self.body["brain_id"], self.pointer.revision))
        self.assertEqual(self.state["binding"]["parameterChecksum"], SOURCE_CHECKSUM)
        self.assertIsNone(self.state["acceptedWorking"])
        neural = self.state["neural"]
        self.neural_manifest = N.PER.read_json(self.root / "engine/ultra-state/neural" / neural["generation"] / "manifest.json")
        self.assertEqual(tree_sha(self.neural_manifest), neural["manifestSha256"])
        self.initialize_existing_shell()
        self.stack.callback(self.cleanup_neural_owners)
        self.shell_audit(); self.require_resources()


def main():
    N.torch.set_num_threads(1)  # same controlled CPU execution as the sealed source
    parent = str(os.getppid())
    keys = ("OMNI_MEMORY_OWNER_PID", "OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID",
        "OMNI_SHARED_RESOURCE_LEDGER", "OMNI_WORKER_ROLE")
    environment = {key: os.environ.get(key) for key in keys}
    if environment["OMNI_MEMORY_OWNER_PID"] != parent or environment["OMNI_MEMORY_OWNER_SCOPE"] is not None:
        raise AssertionError("composition requires the genuine managed app-family parent")
    target = ram_measurement = None
    worker = W.Worker()  # actual managers and complete method table; no model
    counts = {"bootstrap": 0, "resume": 0, "receipt": 0, "factory": 0, "positiveSteps": 0}
    step_guard = NumericLearningStepGuard(N.B.AdaptiveBrain._learn_experience_impl)
    from omni_core.ultra_native_brain_host import construct_unpublished_brain_host
    codes = {W.Worker.resume_chat.__code__: "resume", W.Worker.chat_result_delivery_receipt.__code__: "receipt",
        construct_unpublished_brain_host.__code__: "factory"}
    def profile(frame, event, _argument):
        if ram_measurement is not None:
            ram_measurement.observe(frame, event, _argument)
        if event != "call": return
        if frame.f_code in codes: counts[codes[frame.f_code]] += 1
        try: step_guard.observe(frame)
        except AssertionError:
            counts["positiveSteps"] += 1
            raise
    def bootstrap(params, request_id):
        nonlocal target, ram_measurement
        if params != {} or target is not None or worker.brains:
            raise ValueError("test bootstrap is exact, one-use and cannot replace a loaded owner")
        counts["bootstrap"] += 1
        target = ManagedColdTarget("test_pure_existing_engine_shell_and_authenticated_restore_preflight")
        def install_measurement(value):
            nonlocal ram_measurement
            if ram_measurement is not None: raise AssertionError("RAM measurement must retain its original one-use window")
            ram_measurement = value
        target._install_ram_measurement = install_measurement
        # Only diagnostic prints are redirected. All actual Worker requests,
        # notifications, body frames and receipts retain the real stdout path.
        with redirect_stdout(sys.stderr):
            target.initialize_managed()
            target.restore_fresh_components()
        brain = target.brain
        worker._owner_lease(brain.brain_id, target.root)
        worker.brains[brain.brain_id] = brain
        worker._ever_loaded_brains.add(brain.brain_id)
        target.worker = worker
        return {"brainId": brain.brain_id, "storagePath": str(target.root), "sourceRootSha256": SOURCE_SHA,
            "sourceChecksum": SOURCE_CHECKSUM, "freshRoots": 6, "freshOwners": 148,
            "acceptedWorking": None, "originalPublication": target.expected["publication9"],
            "limits": target.require_resources()}
    worker.methods["fixture_native_cold_bootstrap"] = bootstrap  # test-only RPC, not an app route
    try:
        sys.setprofile(profile); threading.setprofile(profile)
        W.serve_worker_stdio(worker, W.ProtocolLineReader(sys.stdin.buffer.fileno()), W.Worker._send,
            W._available_memory_bytes, W.RpcFault)
    finally:
        sys.setprofile(None); threading.setprofile(None)
        cleanup_error = None
        try:
            if target is not None:
                target.assert_original()
                target.stack.close()
            worker._shutdown_inline_generations(); worker._release_all_owner_leases()
        except BaseException as error:
            cleanup_error = error
        try:
            if ram_measurement is not None: ram_measurement.close()
        except BaseException as error:
            if cleanup_error is not None: error.operation_error = cleanup_error
            raise
        if cleanup_error is not None: raise cleanup_error
    if environment != {key: os.environ.get(key) for key in keys}:
        raise AssertionError("managed environment changed during native composition")
    if target is None or counts != {"bootstrap": 1, "resume": 1, "receipt": 1, "factory": 1, "positiveSteps": 0}:
        raise AssertionError("composition did not execute its exact one-use native lifecycle: " + repr(counts))
    origins = {}
    for name, module in tuple(sys.modules.items()):
        if name == "omni_core" or name.startswith("omni_core.") or name == "worker" or name.startswith("worker_"):
            file = getattr(module, "__file__", None)
            if file is None or not Path(file).resolve().is_relative_to(ROOT / "engine"):
                raise AssertionError("native composition escaped frozen runtime: " + name)
            origins[name] = str(Path(file).resolve().relative_to(ROOT))
    with sqlite3.connect(Path(environment["OMNI_SHARED_RESOURCE_LEDGER"]).as_uri() + "?mode=ro", uri=True) as database:
        rows = [list(value) for value in database.execute("SELECT owner,kind,bytes,state,pid FROM leases WHERE pid=?", (os.getpid(),))]
    report = {"pid": os.getpid(), "parentPid": os.getppid(), "environment": environment, "calls": counts,
        "observations": step_guard.observations, "sourceRootSha256": SOURCE_SHA, "originalPublication": target.expected["publication9"],
        "actualWorkerMainFunction": False, "actualWorkerAndServeLoop": True,
        "nativeRowsBeforeProcessExit": rows, "peakProcessRssBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "ramMeasurementPath": str(ram_measurement.path), "ramMeasurementRecords": ram_measurement.sequence,
        "ramMeasurementBytes": ram_measurement.bytes,
        "allWorkerImportsFrozen": True, "origins": origins}
    sys.stderr.write("NATIVE_CHAT_MAIN_COMPOSITION " + json.dumps(report, sort_keys=True) + "\n"); sys.stderr.flush()
    return 0


if __name__ == "__main__":
    global_before = global_rng_signature()
    with ExitStack() as guards:
        for owner in (W.AdaptiveBrain, N.N.OmniDecoder):
            guards.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden")))
        for name in ("create", "load", "chat"):
            guards.enter_context(patch.object(W.AdaptiveBrain, name, side_effect=AssertionError("public create/load/newchat forbidden")))
        guards.enter_context(patch.object(N.N.OmniDecoder, "generate", side_effect=AssertionError("new sampler forbidden")))
        for name in ("_optimize_experience", "_optimize_dialogue_pair"):
            guards.enter_context(patch.object(W.AdaptiveBrain, name, side_effect=AssertionError("positive-step optimizer forbidden")))
        for name in ("get_rng_state", "set_rng_state", "manual_seed"):
            guards.enter_context(patch.object(N.torch, name, side_effect=AssertionError("process RNG operation forbidden")))
        result = main()
    if global_rng_signature() != global_before:
        raise AssertionError("native/Main composition changed process RNG state")
    raise SystemExit(result)
