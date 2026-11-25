"""Selected Start custody through the actual Worker boundary; no brain or decoder construction."""
from contextlib import ExitStack, contextmanager, redirect_stdout
import copy
import hashlib
import hmac
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests.engine.test_worker_reply_publication import FailableWire, InertRoot, ReplyFixture, selected_fork
from omni_core.chat_tool_observation import ChatToolObservationInbox
from omni_core.connected_execution import ConnectedExecutionSession
from omni_core.execution_checkpoint import ExecutionCheckpointStore, canonical
from omni_core.model import OmniDecoder
from omni_core.offload import GIB, MIB, ResourcePolicy, ResourceReading
from omni_core.persistence import atomic_write_json
from worker import AdaptiveBrain, RpcFault, Worker


class HeldStart:
    owner, checkpoint, epoch, budget = "fixture", "c" * 32, 41, 8 * GIB
    main_pid, main_session = os.getpid() + 10000, "fixture-main-session"

    def __init__(self, root):
        self.fixture = fixture = ReplyFixture(root)
        self.worker, self.brain, self.ledger = fixture.worker, fixture.brain, fixture.ledger
        with self.ledger._transaction() as db:
            db.executescript("""
                CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,epoch INTEGER,pid INTEGER,session TEXT);
                CREATE TABLE managed_process_sessions(session TEXT PRIMARY KEY,main_pid INTEGER);
                CREATE TABLE managed_process_inventory(session TEXT,owner TEXT,pid INTEGER,PRIMARY KEY(session,pid));
                CREATE TABLE chat_output_ram_reviews(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,
                    source_sha TEXT NOT NULL,policy_sha TEXT NOT NULL,old_epoch INTEGER NOT NULL,new_epoch INTEGER NOT NULL,
                    old_budget INTEGER NOT NULL,new_budget INTEGER NOT NULL,ram_percent REAL NOT NULL,main_pid INTEGER NOT NULL,
                    main_session TEXT NOT NULL,worker_pid INTEGER NOT NULL,body_json TEXT NOT NULL,body_mac TEXT NOT NULL);
            """)
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?)", (self.owner, self.budget, self.epoch, self.main_pid, self.main_session))
            db.execute("INSERT INTO managed_process_sessions VALUES(?,?)", (self.main_session, self.main_pid))
            db.execute("INSERT INTO managed_process_inventory VALUES(?,?,?)", (self.main_session, self.owner, os.getpid()))
        reading = ResourceReading(32 * GIB, 30 * GIB, MIB, 128 * GIB, 100 * GIB)
        self.brain.storage_path = self.brain.engine_path.parent
        self.policy = self.brain.resource_policy = ResourcePolicy(root, shared_ledger=self.ledger,
            reading_provider=lambda: reading, shared_resource_owner_id=self.owner, shared_storage_pool_bytes=MIB,
            execution_device="cpu", device_resource_settings={"version": 1, "allocations": [
                {"deviceId": "ram:system", "enabled": True, "mode": "auto", "percent": 90, "autoIncrease": False}],
                "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []})
        self.entry = self.policy.device_resources.settings["allocations"][0]
        self.store = ExecutionCheckpointStore(self.brain.engine_path, self.owner, policy=self.policy)
        self.engine = self.brain.engine_path
        self.root_head = self.engine / "brain.json"
        atomic_write_json(self.root_head, {"brain_id": self.owner, "config": {"hardware_tier": "standard"}})
        self.worker._execution_store = lambda *_a, **_kw: self.store
        self.lease = self.policy.reserve_ram(1024, "existing selected Start fixture token")

    def capture(self, operation="start"):
        action, selected = selected_fork(operation=operation)
        self.action = action["actionId"]
        self.query = {"format": "omni-best-work-checkpoint-ram-source", "version": 1, "brainId": self.owner,
            "storagePath": str(self.engine.parent), "source": {"kind": "selected-start", "checkpointId": self.checkpoint,
                "turnId": "turn", "actionId": self.action, "inheritedExecutionId": None}}
        def unexpected_generation(*_):
            raise AssertionError("unexpected generation")
        self.fixture.prepare(unexpected_generation)
        self.fixture.params = {**self.fixture.params, "bestWorkDeferredHandoff": True, "bestWorkDeferredStart": True}
        def produce(_prompt, *, stream_callback, suspend_callback, **_kwargs):
            selected.check(action)
            stream_callback("action", {"actionId": self.action, "action": action})
            return suspend_callback({"before_parameters": None}, object(), {"phase": "selected-replay",
                "activity": {"bestWorkEffect": selected.state()}})
        self.brain.chat = produce

        def save(_brain, _context, _cursor, *, phase, worker_state, journal, continuation):
            assert phase == "selected-replay" and journal is None
            directory = self.store._root(create=True) / self.checkpoint
            directory.mkdir()
            frontier = {"checkpointId": self.checkpoint, "turnId": "turn", "inputSha256": hashlib.sha256(b"synthetic input").hexdigest(),
                "phase": "native-text-token-boundary", "exactSupportedResume": True,
                "lastStreamSequence": worker_state["lastStreamSequence"], "sampledTokens": 0, "publishedTokens": 0}
            manifest = {"format": self.store.format, "version": 2, "brainId": self.owner, "phase": phase, "status": "suspended",
                "checkpointId": self.checkpoint, "frontier": frontier, "worker": worker_state, "minimumContextTokens": 0,
                "presentation": {"input": "synthetic input", "actions": worker_state["actions"], "publishedText": ""}}
            self.manifest = self.store._publish(directory, manifest)
            self.manifest_path, = directory.glob("m-*.json")
            return self.manifest

        self.store.save = save  # Only the trained cursor writer is inert; actual Store selects the exact fixture.
        wire = FailableWire()
        result = self.fixture.run(wire)
        self.worker._chat_steering.clear()  # The genuine public wrapper would release its serial turn here.
        assert result["suspended"] and result["bestWorkEffectActionId"] == self.action
        assert json.loads(wire.getvalue())["params"]["data"]["action"]["actionId"] == self.action
        assert self.store.current(self.checkpoint) == self.manifest

    def rpc(self, name, params):
        method = getattr(Worker, name, None)
        assert callable(method), f"missing private serial Worker RPC: {name}"
        return method(self.worker, params, "private-main")

    def source(self, params=None):
        return self.rpc("best_work_checkpoint_ram_source", self.query if params is None else params)

    def publish(self, source, *, kind="increase", percent=70, epoch=42, budget=9 * GIB, token="a" * 32, **changes):
        body = {"kind": kind, "sourceSha256": source["sourceSha256"], "policySha256": source["policySha256"],
            "oldEpoch": source["epoch"], "newEpoch": epoch, "oldBudget": source["budget"], "newBudget": budget,
            "ramPercent": percent, "mainPid": source["mainPid"], "mainSession": source["mainSession"],
            "workerPid": source["workerPid"], **changes}
        encoded = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        mac = hmac.new(bytes.fromhex(source["reviewKey"]), encoded.encode(), hashlib.sha256).hexdigest()
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_ram SET budget=?,epoch=? WHERE owner=?", (budget, epoch, self.owner))
            db.execute("INSERT INTO chat_output_ram_reviews VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (token, self.owner,
                body["kind"], body["sourceSha256"], body["policySha256"], body["oldEpoch"], body["newEpoch"], body["oldBudget"],
                body["newBudget"], body["ramPercent"], body["mainPid"], body["mainSession"], body["workerPid"], encoded, mac))
        return {**self.query, "format": "omni-best-work-checkpoint-ram-review", "reviewToken": token}

    def apply(self, request):
        return self.rpc("best_work_checkpoint_review_ram", request)

    def tokens(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT token,owner,kind,bytes,state,pid,session FROM leases ORDER BY token").fetchall()


class BestWorkCheckpointRamTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(os.environ))
        for key in ("OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID"):
            os.environ.pop(key, None)
        stack.enter_context(patch.object(AdaptiveBrain, "__init__", side_effect=AssertionError("brain construction forbidden")))
        stack.enter_context(patch.object(OmniDecoder, "__init__", side_effect=AssertionError("decoder construction forbidden")))
        root = Path(stack.enter_context(TemporaryDirectory(prefix="omni-best-work-checkpoint-ram-"))).resolve()
        self.held = HeldStart(root)
        stack.callback(self.held.lease.release)

    def assert_original_policy(self):
        self.assertEqual(self.held.policy.configured_system_ram_share_percent, 0)
        self.assertEqual(self.held.entry["mode"], "auto")

    def test_exact_checkpoint_adopts_only_live_ram_scalar_and_replays_ack(self):
        held = self.held
        held.capture()
        policy, config, manager, entry = held.policy, held.brain.config, held.policy.device_resources, held.entry
        tokens = held.tokens()
        files = {path: path.read_bytes() for path in (held.root_head, held.store.root / "active.json", held.manifest_path)}
        source = held.source()
        encoded = json.dumps(held.query, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        self.assertEqual(source, {"format": "omni-best-work-checkpoint-ram-source-ack", "version": 1, "brainId": held.owner,
            "sourceSha256": hashlib.sha256(encoded).hexdigest(), "policySha256": source["policySha256"],
            "reviewKey": source["reviewKey"], "workerPid": os.getpid(), "budget": 8 * GIB, "epoch": 41,
            "mainPid": held.main_pid, "mainSession": held.main_session})
        self.assertEqual(len(source["reviewKey"]), 64)
        self.assertEqual(len(source["policySha256"]), 64)
        self.assertEqual(held.source(), source)
        request = held.publish(source)
        ack = {"format": "omni-best-work-checkpoint-ram-review-ack", "version": 1, "brainId": held.owner,
            "kind": "increase", "reviewToken": "a" * 32, "sourceSha256": source["sourceSha256"], "epoch": 42, "budget": 9 * GIB}
        self.assertEqual(held.apply(request), ack)
        self.assertEqual(held.apply(request), ack)
        self.assertIs(held.brain.config, config)
        self.assertIs(held.brain.resource_policy, policy)
        self.assertIs(policy.device_resources, manager)
        self.assertIs(manager.settings["allocations"][0], entry)
        self.assertEqual(policy.configured_system_ram_share_percent, 70)
        self.assertEqual(entry, {"deviceId": "ram:system", "enabled": True, "mode": "manual", "percent": 70, "autoIncrease": False})
        self.assertEqual(held.tokens(), tokens)
        self.assertEqual({path: path.read_bytes() for path in files}, files)
        self.assertEqual(held.source()["epoch"], 42)

    def test_forged_row_leaves_previous_policy_requeryable_and_accepts_exact_restoration(self):
        held = self.held
        held.capture()
        source = held.source()
        forged = held.publish(source, oldEpoch=40)
        with self.assertRaises(RpcFault): held.apply(forged)
        self.assert_original_policy()
        with held.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_ram SET budget=?,epoch=?", (8 * GIB, 41))
        self.assertEqual(held.source(), source)
        restore = held.publish(source, kind="restoration", percent=0, epoch=43, budget=8 * GIB, token="b" * 32)
        self.assertEqual(held.apply(restore)["kind"], "restoration")
        self.assertEqual(held.apply(restore)["epoch"], 43)
        self.assert_original_policy()

    def test_lost_post_apply_transaction_ack_retries_only_the_exact_original_token(self):
        held = self.held
        held.capture()
        request = held.publish(held.source())
        transaction = held.ledger._transaction
        @contextmanager
        def lost_ack():
            with transaction() as db: yield db
            raise RuntimeError("controlled duplicate ACK loss")
        with patch.object(held.ledger, "_transaction", lost_ack), self.assertRaisesRegex(RuntimeError, "duplicate ACK loss"):
            held.apply(request)
        self.assertEqual(held.policy.configured_system_ram_share_percent, 70)
        self.assertEqual(held.apply(request)["epoch"], 42)
        with self.assertRaises(RpcFault): held.apply({**request, "reviewToken": "b" * 32})

    def test_replacing_checkpoint_during_ledger_admission_cannot_change_ram(self):
        held = self.held
        held.capture()
        request = held.publish(held.source())
        transaction = held.ledger._transaction
        @contextmanager
        def replaced_source():
            with transaction() as db:
                atomic_write_json(held.root_head, {"brain_id": held.owner, "anotherRootSelection": True})
                yield db
        with patch.object(held.ledger, "_transaction", replaced_source), self.assertRaises(RpcFault):
            held.apply(request)
        self.assert_original_policy()

    def test_serial_review_does_not_start_a_quota_reconciling_watchdog(self):
        held = self.held
        held.capture()
        held.worker._cleanup_expired_inline_generations = lambda: self.fail("RAM-only metadata RPC retired unrelated native media")
        held.worker.methods = {name: getattr(held.worker, name) for name in (
            "best_work_checkpoint_ram_source", "best_work_checkpoint_review_ram")}
        def rpc(method, params):
            raw = {"jsonrpc": "2.0", "id": "private", "method": method, "params": params}
            with self.assertRaises(RpcFault): held.worker.dispatch_control(raw)
            return held.worker.dispatch(raw)["result"]
        def deny_monitor(_purpose):
            self.fail("RAM-only metadata RPC started a quota-reconciling active-operation watcher")
        with patch.object(held.policy, "active_operation", deny_monitor):
            source = rpc("best_work_checkpoint_ram_source", held.query)
            self.assertEqual(rpc("best_work_checkpoint_review_ram", held.publish(source))["epoch"], 42)

    def assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram(self, change):
        held = self.held
        held.capture()
        request = held.publish(held.source())
        query = copy.deepcopy(request)
        if change == "action": query["source"]["actionId"] = "d" * 32
        if change == "checkpoint": query["source"]["checkpointId"] = "d" * 32
        if change == "extraConfig": query["config"] = {"contextWindowTokens": 7}
        if change == "policy": held.brain.resource_policy = copy.copy(held.policy)
        if change == "owner":
            replacement = InertRoot(**vars(held.brain))
            held.worker.brains[held.owner] = replacement
        if change == "worker": held.worker = InertRoot(**vars(held.worker))
        if change == "manifest": held.manifest_path.write_bytes(held.manifest_path.read_bytes() + b" ")
        if change == "pointer":
            detached = copy.deepcopy(held.manifest)
            detached["worker"]["inbox"]["awaiting"] = []
            held.store._publish(held.manifest_path.parent, detached)
        if change == "inventory":
            with held.ledger._transaction() as db: db.execute("DELETE FROM managed_process_inventory")
        with self.assertRaises(RpcFault): held.apply(query)
        self.assert_original_policy()

    def test_wrong_selected_action_cannot_adopt_review(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("action")

    def test_wrong_checkpoint_cannot_adopt_review(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("checkpoint")

    def test_review_rejects_bundled_configuration(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("extraConfig")

    def test_replaced_policy_cannot_adopt_review(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("policy")

    def test_replaced_root_cannot_adopt_review(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("owner")

    def test_replaced_worker_cannot_adopt_review_even_in_same_process(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("worker")

    def test_changed_manifest_cannot_adopt_review(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("manifest")

    def test_changed_pending_inbox_selection_cannot_adopt_review(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("pointer")

    def test_worker_missing_from_managed_inventory_cannot_adopt_review(self):
        self.assert_wrong_or_replaced_original_cannot_adopt_reviewed_ram("inventory")

    def test_suspended_spawn_is_not_a_selected_start_ram_source(self):
        self.held.capture("spawn")
        with self.assertRaises(RpcFault): self.held.source()

    def test_inherited_start_review_binds_live_root_alias_and_current_private_checkpoint(self):
        held = self.held
        root, fixture, worker = held.brain, held.fixture, held.worker
        engine = root.storage_path / "preserved" / "engine"
        engine.mkdir(parents=True)
        child = InertRoot(brain_id="preserved", resource_policy=held.policy, engine_path=engine,
            config=root.config, current_context={"tokenCount": 0}, conversation=SimpleNamespace(summary=lambda: {}))
        session = object.__new__(ConnectedExecutionSession)
        session.root, session.brain, session.closed = root, child, False
        session.original_turn_id, session.root_turn_id = "original-turn", "turn"
        session.prior_action_ids, session.new_actions, session.source_actions = set(), set(), {}
        session.entry = {"id": "e" * 64, "parentId": child.brain_id, "originalTurnId": session.original_turn_id, "rootTurnId": "turn"}
        root._connected_execution_active = session.entry["id"]
        root.connected_executions = {"entries": [session.entry]}
        action, selected = selected_fork(session.original_turn_id, operation="start")
        native_id, alias = action["actionId"], session.action_id(action["actionId"])
        turn_input = fixture.params["input"]
        frontier = {"checkpointId": held.checkpoint, "turnId": session.original_turn_id, "publishedTokens": 0,
            "inputSha256": hashlib.sha256(turn_input.encode()).hexdigest()}
        payload = {"context": {"clean": turn_input, "normalized_tools": []}}
        inbox = ChatToolObservationInbox(child.brain_id, session.original_turn_id, lambda _: True)
        try:
            original = {"frontier": frontier, "minimumContextTokens": 0, "worker": {"brainId": child.brain_id,
                "turnId": session.original_turn_id, "lastStreamSequence": 0, "publishedText": "", "actions": [],
                "inbox": inbox.suspension_state(), "priorLedgerHead": None}}
        finally: inbox.close()
        atomic_write_json(engine / "brain.json", {"brain_id": child.brain_id})

        def resuspend(_context, _cursor, continuation, state):
            child_store = ExecutionCheckpointStore(engine, child.brain_id, policy=held.policy)
            directory = child_store._root(create=True) / held.checkpoint
            directory.mkdir()
            saved = child_store._publish(directory, {"format": child_store.format, "version": 2, "brainId": child.brain_id,
                "status": "suspended", "checkpointId": held.checkpoint, "frontier": frontier, "worker": state,
                "phase": continuation["phase"]})
            session.entry.update(status="suspended", resumeCheckpointId=held.checkpoint,
                resumeEnginePath=engine.relative_to(root.storage_path).as_posix(), resumeManifestSha256=hashlib.sha256(canonical(saved)).hexdigest())
            atomic_write_json(held.root_head, {"brain_id": root.brain_id, "connected_executions": root.connected_executions})
            return {"brainId": root.brain_id, "turnId": "turn", "executionId": session.entry["id"], "suspended": True,
                "turnCommitted": False, "resume": {**frontier, "turnId": "turn"}}

        def reply(_payload, *, stream_callback, suspend_callback, **_kwargs):
            selected.check(action)
            stream_callback("action", {"actionId": native_id, "action": action})
            return suspend_callback({"before_parameters": None}, object(), {"phase": "selected-replay",
                "activity": {"bestWorkEffect": selected.state()}})

        session.resuspend, child.resume_chat = resuspend, reply
        fixture.prepare(lambda *_: self.fail("unrelated root decoder was called"), resumed=True)
        worker._active_request = ("resume_inherited_chat", "rpc")
        wire = FailableWire()
        with redirect_stdout(SimpleNamespace(buffer=wire)):
            result = worker._chat({**fixture.params, "bestWorkDeferredStart": True}, "rpc", resume_payload=payload,
                resume_manifest=original, execution_session=session)
        self.assertEqual(result["bestWorkEffectActionId"], alias)
        self.assertNotEqual(alias, native_id)
        root._connected_execution_active = None
        worker._chat_steering.clear()
        held.query = {"format": "omni-best-work-checkpoint-ram-source", "version": 1, "brainId": root.brain_id,
            "storagePath": str(root.storage_path), "source": {"kind": "selected-start", "turnId": "turn",
                "checkpointId": held.checkpoint, "actionId": alias, "inheritedExecutionId": session.entry["id"]}}
        with self.assertRaises(RpcFault):
            held.source({**held.query, "source": {**held.query["source"], "actionId": native_id}})
        request = held.publish(held.source())
        session.entry["status"] = "stopped"
        with self.assertRaises(RpcFault): held.apply(request)
        self.assertEqual(held.policy.configured_system_ram_share_percent, 0)
        session.entry["status"] = "suspended"
        self.assertEqual(held.apply(request)["epoch"], 42)
        self.assertIs(child.resource_policy, held.policy)
