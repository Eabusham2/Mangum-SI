"""Signed RAM adoption on real SQLite/policy and original tiny CPU/MPS sources.

The Main PID/session/inventory and resource readings are controlled fixtures;
they do not prove desktop authorization, OS pressure or a full chat delivery.
Actual Worker methods are called unbound, never constructed or implicitly
loaded. No Brain/OmniDecoder constructor, generation, training or provider.
"""
from contextlib import ExitStack, contextmanager
import copy
import hashlib
import hmac
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ENGINE = str(Path(__file__).resolve().parents[2] / "engine")
if ENGINE not in sys.path: sys.path.insert(0, ENGINE)
W = importlib.import_module("worker")
R = importlib.import_module("omni_core.chat_output_ram")
O = importlib.import_module("omni_core.chat_output_custody")
C = importlib.import_module("omni_core.chat_finalization")
P = importlib.import_module("omni_core.offload")
L = importlib.import_module("omni_core.shared_resource_ledger")


class ChatOutputRamCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.stack.enter_context(patch.object(W.AdaptiveBrain, "__init__", side_effect=AssertionError("full brain forbidden")))
        self.stack.enter_context(patch.object(importlib.import_module("omni_core.model").OmniDecoder,
            "__init__", side_effect=AssertionError("full decoder forbidden")))
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="omni-chat-ram-")))
        path = root / "brain" / "engine"; path.mkdir(parents=True)
        self.ledger = L.SharedResourceLedger(root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.owner, self.main_pid, self.main_session = "signed-ram-fixture", os.getpid() + 10000, "controlled-main-session"
        self.old_budget = 8 * P.GIB
        with self.ledger._transaction() as db:
            db.executescript("""
                CREATE TABLE active_runtime_ram(owner TEXT PRIMARY KEY,budget INTEGER,maximum INTEGER,minimum INTEGER,
                    demand INTEGER,mode TEXT,epoch INTEGER,pid INTEGER,session TEXT);
                CREATE TABLE managed_process_sessions(session TEXT PRIMARY KEY,main_pid INTEGER,main_birth TEXT,
                    collection_sequence INTEGER,sampled_at_ms INTEGER,payload_sha256 TEXT);
                CREATE TABLE managed_process_inventory(session TEXT,owner TEXT,pid INTEGER,birth TEXT,PRIMARY KEY(session,pid));
                CREATE TABLE chat_output_ram_reviews(token TEXT PRIMARY KEY,owner TEXT NOT NULL,kind TEXT NOT NULL,
                    source_sha TEXT NOT NULL,policy_sha TEXT NOT NULL,old_epoch INTEGER NOT NULL,new_epoch INTEGER NOT NULL,
                    old_budget INTEGER NOT NULL,new_budget INTEGER NOT NULL,ram_percent REAL NOT NULL,main_pid INTEGER NOT NULL,
                    main_session TEXT NOT NULL,worker_pid INTEGER NOT NULL,body_json TEXT NOT NULL,body_mac TEXT NOT NULL);
            """)
            db.execute("INSERT INTO active_runtime_ram VALUES(?,?,?,?,?,?,?,?,?)", (self.owner, self.old_budget,
                self.old_budget, P.MIB, P.MIB, "auto", 1, self.main_pid, self.main_session))
            db.execute("INSERT INTO managed_process_sessions VALUES(?,?,?,?,?,?)", (self.main_session, self.main_pid,
                "controlled-main-birth", 1, 1, "b" * 64))
            db.execute("INSERT INTO managed_process_inventory VALUES(?,?,?,?)", (self.main_session, self.owner,
                os.getpid(), "controlled-worker-birth"))
        reading = P.ResourceReading(32 * P.GIB, 30 * P.GIB, P.MIB, 128 * P.GIB, 100 * P.GIB)
        settings = {"version": 1, "allocations": [{"deviceId": "ram:system", "enabled": True,
            "mode": "auto", "percent": 90, "autoIncrease": False}], "allowStorageSpill": True,
            "autoIncreaseStorage": False, "storageDirectories": []}
        if "empty_allocations" in self._testMethodName: settings["allocations"] = []
        self.device = "mps" if "actual_mps" in self._testMethodName else "cpu"
        self.policy = P.ResourcePolicy(root, reading_provider=lambda: reading, shared_resource_owner_id=self.owner,
            shared_storage_pool_bytes=P.MIB, shared_ledger=self.ledger, device_resource_settings=settings,
            execution_device=self.device)
        self.brain = SimpleNamespace(brain_id=self.owner, engine_path=path, storage_path=path.parent,
            resource_policy=self.policy, device=torch.device(self.device), config=SimpleNamespace(unchanged=True),
            decoder=SimpleNamespace(last_generation_stop_reason="complete"))
        self.worker = SimpleNamespace(worker_role="neural", brains={self.owner: self.brain},
            _active_request=("chat", "original-raw-rpc"), _active_request_lock=threading.Lock(),
            _get=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("implicit Load forbidden")))
        self.scope = O.issue_chat_output_request(self.worker, self.brain, "original-raw-rpc",
            turn_id="original-turn", input_sha256="a" * 64)
        self.reader = self.scope.prepare_source_reader()
        self.context = dict.fromkeys(C.FINAL_FIELDS)
        self.context.update(turn_id="original-turn", input_sha256="a" * 64,
            generated=torch.tensor([[1, 100, 68, 69]], dtype=torch.long, device=self.device),
            prompt_ids=torch.tensor([[1, 100]], dtype=torch.long, device=self.device),
            before_parameters=object(), clean="a", proposed_actions=[], entropies=[.5, .5])
        self.cursor = C.capture_chat_finalization_cursor(self.brain, self.context)
        self.leases = []
        self.stack.callback(self.cleanup)
        self.leases.append(self.policy.reserve_ram(1024, "controlled existing native RAM"))
        self.leases.append(self.policy.reserve_spill(32, "controlled existing native spill"))
        reserve = self.policy.reserve_ram
        def deny(size, purpose):
            if purpose == "ordinary full-output predecode materialization":
                raise P.NeuralStateResourcePause("controlled output pressure", {"fixture": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", deny), self.assertRaises(O.ChatOutputMaterializationPending):
            with O.chat_output_materialization(self.brain, self.context, finalization_cursor=self.cursor):
                self.fail("no decode/materialization before admission")
        self.query = {"format": "omni-chat-output-ram-source", "version": 1, "brainId": self.owner,
            "storagePath": str(path.parent), "source": {"kind": "retained-output", "originalRequestId": self.scope.request_id,
                "originalMethod": self.scope.method, "turnId": self.scope.turn_id, "inputSha256": self.scope.input_sha256,
                "executionId": self.scope.execution_id, "resumeId": self.scope.resume_id}}

    def cleanup(self):
        self.cursor.close(); self.reader.close()
        for lease in self.leases: lease.release()
        R.retire_chat_output_ram_origin(self.scope)

    def tokens(self):
        with self.ledger._transaction() as db:
            return db.execute("SELECT token,owner,kind,bytes,state,pid,session FROM leases ORDER BY token").fetchall()

    def source(self):
        return W.Worker.chat_output_ram_source(self.worker, self.query, "private-main-query")

    def publish(self, *, kind="increase", budget=None, epoch=None, percent=None, token="1" * 32, changes=None):
        source = self.source()
        body = {"kind": kind, "sourceSha256": source["sourceSha256"], "policySha256": source["policySha256"],
            "oldEpoch": source["epoch"], "newEpoch": source["epoch"] + 1 if epoch is None else epoch,
            "oldBudget": source["budget"], "newBudget": (source["budget"] + P.GIB if kind == "increase" else source["budget"]) if budget is None else budget,
            "ramPercent": (60 if kind == "increase" else self.policy.configured_system_ram_share_percent) if percent is None else percent,
            "mainPid": source["mainPid"], "mainSession": source["mainSession"], "workerPid": source["workerPid"]}
        if changes: body.update(changes)
        # Main JSON's integer60 and SQLite REAL60.0 deliberately differ in
        # serialization. Sign exactly the Main-produced text, never the REAL.
        text = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        mac = hmac.new(bytes.fromhex(source["reviewKey"]), text.encode("utf8"), hashlib.sha256).hexdigest()
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_ram SET budget=?,maximum=?,epoch=? WHERE owner=?",
                (body["newBudget"], body["newBudget"], body["newEpoch"], self.owner))
            db.execute("INSERT INTO chat_output_ram_reviews VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (token, self.owner,
                body["kind"], body["sourceSha256"], body["policySha256"], body["oldEpoch"], body["newEpoch"], body["oldBudget"],
                body["newBudget"], body["ramPercent"], body["mainPid"], body["mainSession"], body["workerPid"], text, mac))
        request = {**self.query, "format": "omni-chat-output-ram-review", "reviewToken": token}
        return request, body, text

    def apply(self, request):
        return W.Worker.chat_output_review_ram(self.worker, request, "private-main-apply")

    def test_actual_policy_increase_preserves_same_source_manager_reader_config_and_every_native_token(self):
        policy, manager, reader, config, generated = self.policy, self.policy.device_resources, self.reader, self.brain.config, self.cursor.generated
        entry = manager.settings["allocations"][0]
        before_tokens, before_settings = self.tokens(), copy.deepcopy(manager.settings)
        request, body, text = self.publish()
        self.assertIn('"ramPercent":60,', text)
        with self.ledger._transaction() as db:
            self.assertIs(type(db.execute("SELECT ram_percent FROM chat_output_ram_reviews").fetchone()[0]), float)
        ack = self.apply(request)
        self.assertEqual((ack["kind"], ack["epoch"], ack["budget"]), ("increase", body["newEpoch"], body["newBudget"]))
        self.assertIs(self.brain.resource_policy, policy); self.assertIs(policy.device_resources, manager)
        self.assertIs(self.scope.source_reader, reader); self.assertIs(self.brain.config, config)
        self.assertIs(self.cursor.generated, generated); self.assertIs(manager.settings["allocations"][0], entry)
        expected = copy.deepcopy(before_settings); expected["allocations"][0].update(mode="manual", percent=60)
        self.assertEqual(manager.settings, expected); self.assertEqual(policy.configured_system_ram_share_percent, 60.)
        self.assertEqual(self.tokens(), before_tokens)
        next_source = self.source(); self.assertEqual(next_source["epoch"], body["newEpoch"])
        self.assertNotEqual(next_source["policySha256"], body["policySha256"])

    def _assert_empty_allocations_increase(self):
        manager, allocations = self.policy.device_resources, self.policy.device_resources.settings["allocations"]
        settings, tokens = copy.deepcopy(manager.settings), self.tokens()
        request, _body, _text = self.publish(); self.apply(request)
        self.assertIs(self.policy.device_resources, manager)
        self.assertIs(manager.settings["allocations"], allocations)
        self.assertEqual(manager.settings, settings); self.assertEqual(allocations, [])
        self.assertEqual(self.policy.configured_system_ram_share_percent, 60.)
        self.assertIs(self.scope.source_reader, self.reader); self.assertEqual(self.tokens(), tokens)
        self.cursor.require_prepared_source_integrity()

    def test_empty_allocations_preserve_implicit_defaults_without_inventing_an_enabled_ram_entry(self):
        self._assert_empty_allocations_increase()

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; not qualified")
    def test_actual_mps_empty_allocations_preserve_original_default_manager_and_source(self):
        self._assert_empty_allocations_increase()

    def test_exact_signed_restoration_moves_only_epoch_pin_and_keeps_auto_policy(self):
        settings, tokens = copy.deepcopy(self.policy.device_resources.settings), self.tokens()
        source = self.source(); request, body, _text = self.publish(kind="restoration", epoch=3)
        ack = self.apply(request)
        self.assertEqual(ack["kind"], "restoration"); self.assertEqual(ack["budget"], self.old_budget)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)
        self.assertEqual(self.policy.device_resources.settings, settings); self.assertEqual(self.tokens(), tokens)
        self.assertEqual(self.source()["policySha256"], source["policySha256"])
        self.assertEqual(self.source()["epoch"], body["newEpoch"])

    def test_equal_budget_is_not_an_increase_and_signed_wrong_restoration_policy_is_rejected(self):
        request, _body, _text = self.publish(budget=self.old_budget)
        with self.assertRaisesRegex(W.RpcFault, "strictly raise"):
            self.apply(request)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)
        with self.ledger._transaction() as db: db.execute("UPDATE active_runtime_ram SET epoch=1 WHERE owner=?", (self.owner,))
        request, _body, _text = self.publish(kind="restoration", percent=60, token="2" * 32)
        with self.assertRaisesRegex(W.RpcFault, "preserve its original"):
            self.apply(request)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)

    def test_same_token_lost_ack_retry_requires_same_live_selected_row_not_an_unrelated_epoch(self):
        request, body, _text = self.publish(); ack = self.apply(request)
        tokens = self.tokens(); self.assertEqual(self.apply(request), ack); self.assertEqual(self.tokens(), tokens)
        with self.ledger._transaction() as db:
            db.execute("UPDATE active_runtime_ram SET epoch=? WHERE owner=?", (body["newEpoch"] + 1, self.owner))
        with self.assertRaisesRegex(W.RpcFault, "actual selected Main"):
            self.apply(request)
        with self.assertRaisesRegex(W.RpcFault, "unrelated later"):
            self.source()

    def test_completed_older_signed_token_cannot_be_replayed_under_another_token(self):
        request, _body, _text = self.publish(); self.apply(request)
        with self.ledger._transaction() as db:
            db.execute("INSERT INTO chat_output_ram_reviews SELECT ?,owner,kind,source_sha,policy_sha,old_epoch,new_epoch,old_budget,new_budget,ram_percent,main_pid,main_session,worker_pid,body_json,body_mac FROM chat_output_ram_reviews WHERE token=?",
                ("2" * 32, request["reviewToken"]))
        with self.assertRaisesRegex(W.RpcFault, "signed original"):
            self.apply({**request, "reviewToken": "2" * 32})

    def test_mac_scalar_column_and_cross_source_tampering_never_change_policy_or_tokens(self):
        request, _body, _text = self.publish(); tokens = self.tokens()
        with self.ledger._transaction() as db: db.execute("UPDATE chat_output_ram_reviews SET new_budget=new_budget+1")
        with self.assertRaisesRegex(W.RpcFault, "scalar columns"):
            self.apply(request)
        with self.ledger._transaction() as db:
            db.execute("UPDATE chat_output_ram_reviews SET new_budget=new_budget-1,body_mac=?", ("0" * 64,))
        with self.assertRaisesRegex(W.RpcFault, "signed original"):
            self.apply(request)
        bad = {**request, "source": {**request["source"], "turnId": "another-turn"}}
        with self.assertRaisesRegex(W.RpcFault, "another original finalization"):
            self.apply(bad)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.); self.assertEqual(self.tokens(), tokens)

    def test_oversized_raw_sql_body_is_rejected_before_fetch_parse_or_policy_adoption(self):
        request, _body, _text = self.publish()
        with self.ledger._transaction() as db: db.execute("UPDATE chat_output_ram_reviews SET body_json=?", ("x" * 20000,))
        with patch.object(R.json, "loads", side_effect=AssertionError("oversized raw SQL parse")), \
                self.assertRaisesRegex(W.RpcFault, "bounded signed scalar"):
            self.apply(request)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)

    def test_private_process_inventory_and_main_session_are_required(self):
        request, _body, _text = self.publish()
        with self.ledger._transaction() as db: db.execute("DELETE FROM managed_process_inventory")
        with self.assertRaisesRegex(W.RpcFault, "Main/Worker process ownership"):
            self.apply(request)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)

    def test_source_fence_precedes_ledger_callback_and_aftercheck_precedes_adoption(self):
        request, _body, _text = self.publish(); source = self.cursor.generated
        transaction = self.ledger._transaction
        @contextmanager
        def mutate_before_ledger():
            source.data.add_(1)
            with transaction() as db: yield db
        with patch.object(self.ledger, "_transaction", mutate_before_ledger), \
                self.assertRaisesRegex(RuntimeError, "read-only"):
            self.apply(request)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)
        review_row = R._review_row
        def raw_change(*args):
            result = review_row(*args)
            with torch._C._DisableTorchDispatch(): source.data.add_(1)
            return result
        with patch.object(R, "_review_row", raw_change), self.assertRaisesRegex((W.RpcFault, ValueError), "raw tensor bytes changed"):
            self.apply(request)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 0.)
        self.assertIsNone(R._ORIGINS[self.scope]["lastToken"])

    def test_post_adoption_ack_fault_retains_applied_receipt_and_same_token_retry(self):
        request, body, _text = self.publish()
        transaction = self.ledger._transaction
        @contextmanager
        def lost_ack():
            with transaction() as db: yield db
            if R._ORIGINS[self.scope]["lastToken"] == request["reviewToken"]:
                raise OSError("controlled post-adoption acknowledgement loss")
        with patch.object(self.ledger, "_transaction", lost_ack), self.assertRaisesRegex(OSError, "acknowledgement loss") as failed:
            self.apply(request)
        self.assertTrue(failed.exception.chat_output_ram_applied)
        self.assertIs(failed.exception.retirement_owner, self.scope)
        self.assertEqual(self.policy.configured_system_ram_share_percent, 60.)
        self.assertEqual(self.apply(request)["epoch"], body["newEpoch"])

    def test_worker_handlers_are_loaded_only_and_signed_key_is_not_persisted_on_source_or_ledger(self):
        source = self.source()
        self.assertNotIn(source["reviewKey"], repr(vars(self.scope)))
        self.assertNotIn(source["reviewKey"], repr(vars(self.cursor)))
        request, _body, text = self.publish(); self.assertNotIn(source["reviewKey"], text)
        self.assertNotIn("reviewKey", text)
        self.worker.brains.clear()
        for method, params in ((W.Worker.chat_output_ram_source, self.query), (W.Worker.chat_output_review_ram, request)):
            with self.assertRaisesRegex(W.RpcFault, "existing loaded neural owner"):
                method(self.worker, params, "cold-control")
        self.worker.brains[self.owner] = self.brain

    @unittest.skipUnless(torch.backends.mps.is_available(), "actual MPS unavailable; not qualified")
    def test_actual_mps_original_source_survives_signed_policy_increase_without_reallocation(self):
        pointer, version, reader = self.cursor.generated.data_ptr(), self.cursor.generated._version, self.reader
        before = self.cursor._source_fingerprint(); tokens = self.tokens()
        request, body, _text = self.publish(); self.apply(request)
        self.assertEqual(self.cursor._source_fingerprint(), before)
        self.assertEqual((self.cursor.generated.data_ptr(), self.cursor.generated._version), (pointer, version))
        self.assertIs(self.scope.source_reader, reader); self.assertEqual(self.tokens(), tokens)
        self.assertEqual(self.source()["epoch"], body["newEpoch"])


if __name__ == "__main__": unittest.main()
