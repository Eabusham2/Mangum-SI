"""Warm-worker owner gate and delivery routing; no Torch, native code or brain."""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest


CORE = Path(__file__).resolve().parents[2] / "engine/omni_core"


class StripImports(ast.NodeTransformer):
    def visit_ImportFrom(self, _node):
        return None


class Request:
    pass


class Flags:
    def current(self):
        return self.active

    def computation_stopped(self):
        return not self.active or self.stopped


class ExistingController:
    def __init__(self):
        self.calls = []

    def execute(self, source, activity, output, cancelled, *, cpu_targets=None, reuse_only=False):
        self.calls.append((source, activity, output, cpu_targets, reuse_only))
        return "cpu-weight-only"


class BasicBestWorkWarmWorkers(unittest.TestCase):
    def setup_fixture(self):
        names = {"warm_basic_best_work_scope", "_warm_basic_best_work_source_current", "maybe_measured_basic_projection"}
        tree = ast.parse((CORE / "basic_measured_projection.py").read_text())
        nodes = [StripImports().visit(node) for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.private = ContextVar("inert-private-operation", default=True)
        self.scope = ContextVar("inert-owner-receipt", default=None)
        self.ordinary = True
        self.acceleration = True
        self.policy = SimpleNamespace()
        self.brain = SimpleNamespace(decoder=object(), resource_policy=self.policy)
        self.domain = SimpleNamespace(policy=self.policy, _thread=threading.get_ident(), _learning_step=None)
        self.request = Request()
        vars(self.request).update(decoder=self.brain.decoder, invocation=object(), running=True, done=False, closed=False)
        self.actual_invocation = self.request.invocation
        self.flags = Flags()
        vars(self.flags).update(brain=self.brain, active=True, stopped=False)
        self.owner = SimpleNamespace(_policy=self.policy, domain=self.domain)
        self.source = SimpleNamespace(_operation="forward", _learning_step=None, _identity=lambda: self.owner)
        self.space = {"contextmanager": contextmanager, "threading": threading, "PRIVATE_OPERATION": self.private,
            "_LIVE_BASIC_BEST_WORK": self.scope, "basic_brain_binding": lambda _: (self.brain, None),
            "basic_domain_for_module": lambda owner: owner.domain, "BestWorkControlFlags": Flags,
            "NativeForwardRequest": Request, "current_generation_invocation": lambda: self.actual_invocation,
            "_measured_basic_policy_enabled": lambda _: self.ordinary, "acceleration_enabled": lambda: self.acceleration,
            "measured_basic_enabled": lambda _: self.ordinary, "BasicMeasuredProjection": ExistingController,
            "_projection_cancelled": lambda _: lambda: False}
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "inert-basic-warm-adapter", "exec"), self.space)
        return self.space["warm_basic_best_work_scope"](self.brain, self.domain, self.request, self.flags)

    def test_native_scope_allows_only_original_live_read_and_never_a_parallel_thread(self):
        with self.setup_fixture():
            qualifies = self.space["_warm_basic_best_work_source_current"]
            self.assertTrue(qualifies(self.source, self.owner))
            current = self.actual_invocation
            self.actual_invocation = object()
            self.assertFalse(qualifies(self.source, self.owner))
            self.actual_invocation = current
            self.request._native_pure_delta_consumer = object()
            self.assertFalse(qualifies(self.source, self.owner))
            del self.request._native_pure_delta_consumer
            self.domain._thread += 1
            self.assertFalse(qualifies(self.source, self.owner))
            self.domain._thread -= 1
            self.flags.stopped = True
            self.assertFalse(qualifies(self.source, self.owner))
        self.flags.stopped = False
        self.assertIsNone(self.scope.get())
        self.assertFalse(qualifies(self.source, self.owner))

    def test_private_delivery_does_not_create_a_controller_or_publish_a_timing_status(self):
        with self.setup_fixture():
            project = self.space["maybe_measured_basic_projection"]
            self.assertIs(project(self.source, "input", "output", cpu_targets="original"), False)
            self.assertFalse(hasattr(self.owner, "_basic_measured_projection"))
            controller = self.owner._basic_measured_projection = ExistingController()
            self.acceleration = False
            self.assertIs(project(self.source, "input", "output", cpu_targets="original"), False)
            self.assertEqual(controller.calls, [])
            self.acceleration = True
            self.assertEqual(project(self.source, "input", "output", cpu_targets="original"), "cpu-weight-only")
            self.assertEqual(controller.calls, [(self.source, "input", "output", "original", True)])
        self.assertIs(project(self.source, "input", "output", cpu_targets="original"), False)
        self.assertFalse(hasattr(self.policy, "_basic_measured_projection_status"))
