"""Actual issued idle-result cap at constructor-free Worker lifecycle seams.

Only disposable controlled-logit parent/files are used. Model constructors
remain forbidden by the shared fixture; policy/get/copy tripwires expose
ordering without loading, constructing or training a saved model.
"""
import ast
import copy
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import sys
import threading
import types
import unittest
from unittest.mock import patch
from typing import Any, Dict, Optional

import test_idle_output_custody as fixture


class IdleOutputLifecycleGuardCases(unittest.TestCase):
    retire_history = staticmethod(fixture.IdleOutputCustodyCases.retire_history)
    drop_cursor = fixture.IdleOutputCustodyCases.drop_cursor
    publish_parent = fixture.IdleOutputCustodyCases.publish_parent
    notify = fixture.IdleOutputCustodyCases.notify
    close_session = fixture.IdleOutputCustodyCases.close_session
    completed = fixture.IdleOutputCustodyCases.completed
    params = fixture.IdleOutputCustodyCases.params

    def setUp(self):
        fixture.IdleOutputCustodyCases.setUp(self)
        self.completed("exact committed output before lifecycle review")
        self.owner = self.brain.__dict__[fixture.delivery._SLOT]
        worker_path = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
        tree = ast.parse(worker_path.read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        names = {"load", "update_config", "restore_snapshot", "reload", "_require_pending_idle_output_settled"}
        methods = [copy.deepcopy(node) for node in worker.body if isinstance(node, ast.FunctionDef) and node.name in names]
        fault = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RpcFault")
        dispatch = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch")
        execute = next(node for node in dispatch.body if isinstance(node, ast.FunctionDef) and node.name == "execute_request")
        self.effects = []
        self.namespace = {"Any": Any, "Dict": Dict, "Optional": Optional, "Path": Path, "shutil": shutil,
            "os": os, "nullcontext": nullcontext,
            "copy_substrate_snapshot": lambda *_args: self.effects.append("copy substrate"),
            "copy_mutable_state_snapshot": lambda *_args: self.effects.append("copy mutable"),
            "bind_trusted_backend_brain": lambda _host, brain: brain,
            "AdaptiveBrain": types.SimpleNamespace(load=lambda *_args, **_kwargs: self.effects.append("load model"))}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fault, *methods, copy.deepcopy(execute)], type_ignores=[])),
            str(worker_path), "exec"), self.namespace)
        self.host = types.SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            _brain_id=lambda _params: self.brain.brain_id, _storage=lambda *_args: self.brain.engine_path.parent,
            _owner_lease=lambda *_args: self.effects.append("owner lease"),
            _discard_inline_generations=lambda *_args: self.effects.append("discard"),
            _clear_inline_staging=lambda *_args: self.effects.append("clear"),
            _release_owner_lease=lambda *_args: self.effects.append("release"),
            _cooperative_cancel=threading.Event(),
            _execution_store=lambda *_args, **_kwargs: types.SimpleNamespace(current=lambda: None,
                mark_loaded=lambda: self.effects.append("mark loaded")),
            reviewed_execution_runtime_config=lambda _brain, raw, **_kwargs: raw)
        for method in methods: setattr(self.host, method.name, types.MethodType(self.namespace[method.name], self.host))
        root = types.ModuleType("omni_core")
        root.__path__ = [str(worker_path.parent / "omni_core")]
        self.scope.enter_context(patch.dict(sys.modules, {"omni_core": root,
            "omni_core.idle_output_custody": fixture.delivery, "omni_core.idle_speech": fixture.idle,
            "omni_core.idle_steering": fixture.base.steering}))
        self.before = self.decoder.calls, self.saves, self.brain.counters["idle_cognition_cycles"]

    def assert_pending(self, error):
        self.assertIsInstance(error, self.namespace["RpcFault"], "the exact pending target must remain a structured RPC error")
        self.assertEqual(error.code, -32021)
        self.assertEqual(error.data, self.owner.pending(RuntimeError("fixture")).data)
        self.assertIs(self.brain.__dict__[fixture.delivery._SLOT], self.owner)
        self.assertIs(self.host.brains[self.brain.brain_id], self.brain)
        self.assertEqual((self.decoder.calls, self.saves, self.brain.counters["idle_cognition_cycles"]), self.before)

    def policy_tripwire(self, name):
        policy = self.brain.resource_policy
        def get(_params, **_kwargs):
            self.effects.append("get")
            return self.brain
        def update(_raw, **_kwargs):
            self.effects.append("replace policy")
            self.brain.resource_policy = types.SimpleNamespace()
            raise RuntimeError("policy replacement reached before pending-output refusal")
        self.host._get, self.brain.update_config = get, update
        caught = None
        try:
            try: getattr(self.host, name)({"brainId": self.brain.brain_id, "config": {"storageBytesPerSecond": 1}}, "review")
            except BaseException as error: caught = error
        finally: self.brain.resource_policy = policy
        self.assert_pending(caught)
        self.assertEqual(self.effects, [], "pending delivery must refuse before get/lease/policy/cache changes")

    def test_explicit_load_refuses_before_get_or_policy_replacement_for_the_actual_pending_result(self):
        self.policy_tripwire("load")

    def test_settings_refuse_before_get_or_policy_replacement_for_the_actual_pending_result(self):
        self.policy_tripwire("update_config")

    def test_snapshot_restore_refuses_before_any_parent_or_tensor_file_replacement(self):
        engine = self.brain.engine_path
        snapshot = engine / "snapshots" / "owned-guard-fixture"
        snapshot.mkdir(parents=True)
        for name in ("brain.json", "core.safetensors", "plasticity.safetensors"):
            if not (engine / name).exists(): (engine / name).write_bytes(b"original fixture tensor bytes")
            (snapshot / name).write_bytes(b"unadmitted replacement fixture bytes")
        before = {name: (engine / name).read_bytes() for name in ("brain.json", "core.safetensors", "plasticity.safetensors")}
        caught = None
        try:
            try: self.host.restore_snapshot({"brainId": self.brain.brain_id, "snapshotPath": str(snapshot)}, "restore")
            except BaseException as error: caught = error
            self.assert_pending(caught)
            self.assertEqual(self.effects, [], "reload refusal is too late after snapshot copies/owner changes")
            self.assertEqual({name: (engine / name).read_bytes() for name in before}, before)
        finally:
            # Only this disposable fixture's changed bytes are restored for
            # teardown; no application recovery or saved-instance mutation.
            for name, value in before.items(): (engine / name).write_bytes(value)

    def test_serial_mutation_keeps_the_rich_pending_target_before_get_or_device_preparation(self):
        def get(_params): self.effects.append("get"); return self.brain
        self.host._get = get
        self.brain.prepare_native_execution = lambda **_kwargs: self.effects.append("prepare device")
        self.namespace.update(self=self.host, method="chat", params={"brainId": self.brain.brain_id},
            correlated_id="new-chat-must-not-enter")
        caught = None
        try: self.namespace["execute_request"]()
        except BaseException as error: caught = error
        self.assert_pending(caught)
        self.assertEqual(self.effects, [], "the rich refusal belongs before get or native migration")

    def test_actual_host_receipt_retires_only_this_guard_and_allows_normal_entry_again(self):
        fixture.delivery.acknowledge_idle_output(self.brain, self.params(self.owner, receipt=True))
        self.host._require_pending_idle_output_settled({"brainId": self.brain.brain_id})
        self.assertFalse(self.owner.active)
        self.assertEqual(self.effects, [])
        self.assertEqual((self.decoder.calls, self.saves, self.brain.counters["idle_cognition_cycles"]), self.before)


if __name__ == "__main__": unittest.main()
