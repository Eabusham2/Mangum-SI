"""Execute the actual agent-routing branch with stdlib-only dependencies."""

import ast
import copy
import re
import unittest
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


def extracted_route():
    source = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "brain.py"
    module = ast.parse(source.read_text())
    method = next(node for node in ast.walk(module)
                  if isinstance(node, ast.FunctionDef) and node.name == "_select_structured_actions")
    selected = next(node for node in ast.walk(method)
                    if isinstance(node, ast.If)
                    and "kind == 'agent'" in ast.unparse(node.test)
                    and "agent.fork" in ast.unparse(node.test))
    branch = copy.deepcopy(selected)
    branch.orelse = []
    boundary = source.with_name("best_work_boundary.py")
    bindings = {"_DEFERRED_HANDOFF", "_DEFERRED_START", "_CONNECTED_MINI_SPAWN", "_NATIVE_SPAWN_SOURCE", "_NATIVE_START_ARGUMENTS"}
    functions = {"best_work_deferred_handoff_scope", "best_work_deferred_protocol", "best_work_deferred_start_enabled",
                 "best_work_deferred_action_enabled"}
    protocol_nodes = [node for node in ast.parse(boundary.read_text()).body
                      if (isinstance(node, ast.FunctionDef) and node.name in functions)
                      or (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in bindings
                                                              for target in node.targets))]

    class InlineBoundaryImport(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.module == "best_work_boundary" and node.level == 1:
                assert all(alias.name in functions for alias in node.names)
                return None
            return node

    scaffold = ast.parse(
        "def route(self, available, schemas, input_text, neural_state=None, kind='agent', *, _best_work_start_route=False):\n"
        "    actions = []\n"
        "    base_arguments = {}\n"
        "    confidence = 0.9\n"
    )
    function = scaffold.body[0]
    function.body.extend([InlineBoundaryImport().visit(branch), ast.Return(value=ast.Name(id="actions", ctx=ast.Load()))])
    namespace = {"contextmanager": contextmanager, "ContextVar": ContextVar, "re": re}
    exec(compile(ast.Module(body=protocol_nodes, type_ignores=[]), str(boundary), "exec"), namespace)
    exec(compile(ast.fix_missing_locations(scaffold), str(source), "exec"), namespace)
    return namespace["route"]


def extracted_ordinary_tool_predicate():
    source = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "brain.py"
    module = ast.parse(source.read_text())
    method = next(node for node in ast.walk(module)
                  if isinstance(node, ast.FunctionDef) and node.name == "_select_structured_actions")
    predicate = copy.deepcopy(next(node for node in ast.walk(method)
                                   if isinstance(node, ast.FunctionDef)
                                   and node.name == "ordinary_tool_candidate"))
    # Only annotations are removed; execute the real current predicate body.
    for argument in predicate.args.args:
        argument.annotation = None
    predicate.returns = None
    namespace = {}
    extracted = ast.Module(body=[predicate], type_ignores=[])
    exec(compile(ast.fix_missing_locations(extracted), str(source), "exec"), namespace)
    return namespace["ordinary_tool_candidate"]


def extracted_required_content():
    source = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "brain.py"
    module = ast.parse(source.read_text())
    method = next(node for node in ast.walk(module)
                  if isinstance(node, ast.FunctionDef) and node.name == "_materialize_internal_action")
    selected = copy.deepcopy(next(node for node in ast.walk(method)
                                  if isinstance(node, ast.Assign)
                                  and any(isinstance(target, ast.Name) and target.id == "required_content"
                                          for target in node.targets)))
    scaffold = ast.parse("def required_content(tool_id, action):\n    pass\n")
    scaffold.body[0].body = [selected, ast.Return(value=ast.Name(id="required_content", ctx=ast.Load()))]
    namespace = {}
    exec(compile(ast.fix_missing_locations(scaffold), str(source), "exec"), namespace)
    return namespace["required_content"]


class NativeAgentSpawnRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route = staticmethod(extracted_route())
        cls.ordinary_tool_candidate = staticmethod(extracted_ordinary_tool_predicate())
        cls.required_content = staticmethod(extracted_required_content())

    def test_controls_do_not_inherit_the_spawn_objective_requirement(self):
        source = Path(__file__).resolve().parents[2] / "engine" / "omni_core" / "brain.py"
        module = ast.parse(source.read_text())
        method = next(node for node in ast.walk(module)
                      if isinstance(node, ast.FunctionDef) and node.name == "_materialize_internal_action")
        assignment = next(node for node in ast.walk(method) if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "required_content" for target in node.targets))
        scaffold = ast.parse("def required(tool_id, action):\n    pass\n")
        scaffold.body[0].body = [copy.deepcopy(assignment), ast.Return(value=ast.Name(id="required_content", ctx=ast.Load()))]
        namespace = {}
        exec(compile(ast.fix_missing_locations(scaffold), str(source), "exec"), namespace)
        required = namespace["required"]
        for action in ("read", "send", "merge", "status", "list", "stop"):
            with self.subTest(action=action):
                self.assertIsNone(required("agent.fork", action))
        self.assertEqual(required("agent.fork", "spawn"), "objective")
        self.assertEqual(required("agent.fork", "start"), "objective")
        self.assertEqual(required("web.search", "search"), "query")

    def test_prefers_async_spawn_when_both_actions_are_offered(self):
        materialize = Mock(return_value=None)
        actions = self.route(SimpleNamespace(_materialize_internal_action=materialize),
                             {"agent.fork": {"spawn", "start"}}, [], "Inspect the crash")
        self.assertEqual(actions[0]["action"], "spawn")
        self.assertEqual(actions[0]["arguments"], {"objective": "Inspect the crash"})
        self.assertEqual(materialize.call_args.kwargs["action"], "spawn")

    def test_selected_typed_helper_can_use_the_start_result_route(self):
        materialize = Mock(return_value={"arguments": {"backend": "helper", "objective": "Inspect evidence"}, "routeEvidence": {}})
        head = SimpleNamespace(select_internal=Mock(return_value={"selected": {"toolId": "agent.fork", "action": "start"}}))
        brain = SimpleNamespace(config=SimpleNamespace(best_work_enabled=True),
            decoder=SimpleNamespace(tool_route_head=head), _materialize_internal_action=materialize)
        actions = self.route(brain, {"agent.fork": {"spawn", "start"}}, [], "", neural_state=object())
        self.assertEqual(actions[0]["action"], "start")
        self.assertEqual(actions[0]["arguments"]["backend"], "helper")
        materialize.assert_called_once()

    def test_trained_exact_native_start_overrides_spawn_only_with_start_opt_in(self):
        native_start = {"objective": "Inspect evidence", "workers": 2, "bestWorkEnabled": False}
        evidence = {"kind": "trained-internal-schema-route"}
        materialize = Mock(side_effect=lambda **kwargs: {
            "arguments": dict(native_start), "routeEvidence": evidence
        } if kwargs["action"] == "start" else None)
        head = SimpleNamespace(select_internal=Mock(return_value={"selected": {"toolId": "agent.fork", "action": "start"}}))
        brain = SimpleNamespace(config=SimpleNamespace(best_work_enabled=True),
            decoder=SimpleNamespace(tool_route_head=head), _materialize_internal_action=materialize)
        available = {"agent.fork": {"spawn", "start"}}
        scope = self.route.__globals__["best_work_deferred_handoff_scope"]
        with scope(True):
            self.assertEqual(self.route(brain, available, [], "Task", neural_state=object(), _best_work_start_route=True)[0]["action"], "spawn")
        with scope(False, start_enabled=True):
            self.assertEqual(self.route(brain, available, [], "Task", neural_state=object())[0]["action"], "spawn")
            action = self.route(brain, available, [], "Task", neural_state=object(), _best_work_start_route=True)[0]
            self.assertEqual((action["action"], action["arguments"], action["routeEvidence"]), ("start", native_start, evidence))
            native_start["workers"] = True
            self.assertEqual(self.route(brain, available, [], "Task", neural_state=object(), _best_work_start_route=True)[0]["action"], "spawn")

    def test_preserves_blocking_start_fallback_for_older_schema(self):
        materialize = Mock(return_value=None)
        actions = self.route(SimpleNamespace(_materialize_internal_action=materialize),
                             {"agent.fork": {"start"}}, [], "Inspect the crash")
        self.assertEqual(actions[0]["action"], "start")
        self.assertEqual(materialize.call_args.kwargs["action"], "start")

    def test_connected_mini_accepts_an_exact_saved_alternate_spawn_source(self):
        can_defer = self.route.__globals__["best_work_deferred_action_enabled"]
        for identifier, allowed in (("existing-agent42", True), ("sidechat-temporary", False),
                                    ("../another-owner", False), (None, False)):
            with self.subTest(identifier=identifier):
                action = {"kind": "agent", "toolId": "agent.fork", "action": "spawn",
                          "arguments": {"objective": "Continue their work", "forkFromAgentId": identifier}}
                self.assertIs(can_defer(action, spawn=True, start=False, connected_mini_spawn=True), allowed)
                self.assertFalse(can_defer(action, spawn=False, start=True, connected_mini_spawn=True))

    def test_no_enabled_route_cannot_invent_a_fork(self):
        materialize = Mock(return_value=None)
        self.assertEqual(self.route(SimpleNamespace(_materialize_internal_action=materialize),
                                    {}, [], "Inspect the crash"), [])
        materialize.assert_not_called()

    def test_empty_objective_without_grounded_arguments_does_not_spawn(self):
        materialize = Mock(return_value=None)
        self.assertEqual(self.route(SimpleNamespace(_materialize_internal_action=materialize),
                                    {"agent.fork": {"spawn"}}, [], ""), [])

    def test_grounded_internal_objective_and_evidence_are_preserved(self):
        evidence = {"kind": "trained-internal-schema-route"}
        materialize = Mock(return_value={"arguments": {"objective": "Learned exact objective"},
                                         "routeEvidence": evidence})
        actions = self.route(SimpleNamespace(_materialize_internal_action=materialize),
                             {"agent.fork": {"spawn"}}, [], "")
        self.assertEqual(actions[0]["arguments"], {"objective": "Learned exact objective"})
        self.assertEqual(actions[0]["routeEvidence"], evidence)

    def test_agent_read_send_merge_and_status_remain_ordinary_tool_candidates(self):
        for action in ("read", "send", "merge", "merge-status", "status", "list", "stop"):
            with self.subTest(action=action):
                self.assertTrue(self.ordinary_tool_candidate({"toolId": "agent.fork", "action": action}))

    def test_agent_start_and_spawn_remain_dedicated_agent_actions(self):
        for action in ("start", "spawn"):
            with self.subTest(action=action):
                self.assertFalse(self.ordinary_tool_candidate({"toolId": "agent.fork", "action": action}))

    def test_existing_media_source_and_mutating_weight_exclusions_are_preserved(self):
        for tool_id, action in (("modality.imagine", "generate"), ("source.self-modify", "propose"),
                                ("brain.weights", "propose"), ("brain.weights", "assist"),
                                ("brain.weights", "unlearn")):
            with self.subTest(tool_id=tool_id, action=action):
                self.assertFalse(self.ordinary_tool_candidate({"toolId": tool_id, "action": action}))
        self.assertTrue(self.ordinary_tool_candidate({"toolId": "brain.weights", "action": "inspect"}))
        self.assertTrue(self.ordinary_tool_candidate({"toolId": "system.files", "action": "read"}))

    def test_agent_controls_do_not_require_an_unrelated_fork_objective(self):
        for action in ("read", "send", "merge", "merge-status", "list", "status"):
            with self.subTest(action=action):
                self.assertIsNone(self.required_content("agent.fork", action))

    def test_fork_objectives_and_existing_search_source_content_gates_are_preserved(self):
        for action in ("start", "spawn"):
            with self.subTest(action=action):
                self.assertEqual(self.required_content("agent.fork", action), "objective")
        self.assertEqual(self.required_content("web.search", "search"), "query")
        self.assertEqual(self.required_content("source.self-modify", "propose"), "objective")
        self.assertIsNone(self.required_content("system.files", "read"))


if __name__ == "__main__":
    unittest.main()
