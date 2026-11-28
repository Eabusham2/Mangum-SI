"""Constructor-free Teach orchestration/metadata contracts, not neural proof.

Real tokenizer/RecentTokenActivity and extracted Worker/native-owner bodies;
optimizer and checkpoint callbacks are deliberate inert test doubles. No real
brain is created, loaded, trained, saved or quizzed.
"""
import ast
import copy
from contextlib import nullcontext
import hashlib
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "teach_fact_component_fixture"
package = ModuleType(PACKAGE); package.__path__ = [str(ROOT / "engine/omni_core")]; sys.modules[PACKAGE] = package
T = importlib.import_module(PACKAGE + ".teach_fact")
tokenizer_path = ROOT / "engine/omni_core/tokenizer.py"
tokenizer_tree = ast.parse(tokenizer_path.read_text())
tokenizer_module = ModuleType(PACKAGE + ".tokenizer")
tokenizer_module.__package__, tokenizer_module.__file__ = PACKAGE, str(tokenizer_path)
sys.modules[tokenizer_module.__name__] = tokenizer_module
# Keep the stock formatter helpers and witnesses. Only tensor entry points
# need Torch; postpone type annotations and never call those entry points.
tokenizer_body = [node for node in tokenizer_tree.body if not (isinstance(node, ast.Import)
    and [value.name for value in node.names] == ["torch"])]
future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *tokenizer_body], type_ignores=[])),
    str(tokenizer_path), "exec"), vars(tokenizer_module))
Tokenizer = tokenizer_module.ByteTokenizer


class Shell: pass
class Lease:
    def __init__(self): self.released = False; self.allocated = False
    def release(self): self.released = True
    def mark_allocated(self): self.allocated = True


def fixture(capacity=4096, tokens=()):
    brain = Shell(); brain.brain_id = "fixture"; brain.tokenizer = Tokenizer()
    brain.config = SimpleNamespace(max_seq_len=capacity, online_learning=True)
    brain.decoder = SimpleNamespace(); brain.recent_token_context = list(tokens)
    brain.recent_token_activity = T.RecentTokenActivity.from_state(None, brain.recent_token_context)
    brain._recent_token_activity = lambda: brain.recent_token_activity
    brain.current_context = {}; brain._sync_recent_dialogue_counts = lambda: brain.current_context.update(recentTokenCount=len(brain.recent_token_context))
    lease = Lease(); brain.resource_policy = SimpleNamespace(reserve_ram=Mock(return_value=lease))
    brain.counters = {"training_steps": 0}; brain.teach_fact_receipts = {}; brain.messages = []; brain.traces = []
    brain._training_resource_plan = Mock(return_value={"pauseBeforeStep": False})
    brain._check_neural_learning_boundary = Mock()
    def learn(*_args, **_kwargs): brain.counters["training_steps"] += 1
    brain.learn_experience = Mock(side_effect=learn)
    saved = []
    brain.save = Mock(side_effect=lambda: saved.append({"receipts": copy.deepcopy(brain.teach_fact_receipts), "context": list(brain.recent_token_context)}))
    return brain, lease, saved


def extracted_method(file, class_name, name, symbols):
    tree = ast.parse((ROOT / file).read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and (class_name is None or node.name == class_name)
        and any(isinstance(item, ast.FunctionDef) and item.name == name for item in node.body))
    method = copy.deepcopy(next(item for item in cls.body if isinstance(item, ast.FunctionDef) and item.name == name))
    method.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(file), "exec"), symbols)
    return symbols[name]


class TeachFactContracts(unittest.TestCase):
    def test_ultra_complete_metadata_preserves_validates_and_restores_teach_receipts(self):
        path = ROOT / "engine/omni_core/ultra_complete_state.py"
        tree = ast.parse(path.read_text())
        fields = next(node for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_SOURCE_FIELDS" for target in node.targets))
        self.assertIn("teach_fact_receipts", ast.literal_eval(fields.value))
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        restore_body = functions["_restore_host_metadata"]
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "_restore_teach_fact_receipts" for node in ast.walk(restore_body)))
        scope = {"__package__": PACKAGE}
        body = ast.Module(body=[copy.deepcopy(functions["_restore_teach_fact_receipts"])], type_ignores=[])
        exec(compile(ast.fix_missing_locations(body), str(path), "exec"), scope)
        brain, _lease, _saved = fixture()
        receipt = T.teach_fact(brain, "An explicit fact", "request-a")
        restored = SimpleNamespace(brain_id="fixture")
        scope["_restore_teach_fact_receipts"](restored, {"teach_fact_receipts": {"request-a": receipt}})
        self.assertEqual(restored.teach_fact_receipts, {"request-a": receipt})
        self.assertIsNot(restored.teach_fact_receipts["request-a"], receipt)
        copied = SimpleNamespace(brain_id="different-copy")
        scope["_restore_teach_fact_receipts"](copied, {"teach_fact_receipts": {"request-a": receipt}})
        self.assertEqual(copied.teach_fact_receipts, {})
        with self.assertRaises(ValueError):
            scope["_restore_teach_fact_receipts"](restored, {"teach_fact_receipts": {"request-a": {**receipt, "committed": False}}})

    def test_actual_unicode_tokenization_and_both_actions_publish_one_joint_receipt(self):
        brain, lease, saved = fixture(tokens=(259, 2))
        text = "🌌" * 500
        receipt = T.teach_fact(brain, text, "request-a")
        expected = [brain.tokenizer.human_id, *brain.tokenizer.encode(text), brain.tokenizer.eos_id]
        self.assertEqual(receipt["characters"], 500); self.assertEqual(receipt["tokenCount"], 2002)
        self.assertEqual(brain.recent_token_context, [259, 2, *expected])
        self.assertEqual(receipt["context"], {"beforeTokens": 2, "afterTokens": 2004, "capacityTokens": 4096})
        self.assertEqual(receipt["learning"], {"policy": "experience", "parameterSteps": 1})
        brain.learn_experience.assert_called_once_with(text, kind="knowledge", source="teach", source_label="Explicit taught fact", steps=1)
        self.assertEqual(saved[0]["receipts"]["request-a"], receipt); self.assertEqual(saved[0]["context"], brain.recent_token_context)
        self.assertEqual(brain.messages, []); self.assertEqual(brain.traces, [])
        self.assertTrue(lease.released and lease.allocated)

    def test_character_context_and_nul_rejections_precede_learning_or_context_change(self):
        for text, capacity, tokens in [("🌌" * 501, 4096, ()), ("ab", 10, (259, 2, 259, 2, 259, 2)), ("a\0b", 4096, ())]:
            brain, _lease, saved = fixture(capacity, tokens)
            with self.assertRaises(ValueError): T.teach_fact(brain, text, "request-a")
            brain.learn_experience.assert_not_called(); brain.save.assert_not_called()
            self.assertEqual(brain.recent_token_context, list(tokens)); self.assertFalse(saved)
            brain.resource_policy.reserve_ram.assert_not_called()

    def test_ram_and_training_admission_refuse_before_any_mutation(self):
        brain, _lease, _saved = fixture()
        brain.resource_policy.reserve_ram.side_effect = RuntimeError("RCC unavailable")
        with self.assertRaisesRegex(RuntimeError, "RCC"): T.teach_fact(brain, "Fact", "request-a")
        brain.learn_experience.assert_not_called(); self.assertEqual(brain.recent_token_context, [])
        brain, lease, _saved = fixture(); brain._training_resource_plan.return_value = {"pauseBeforeStep": True}
        offload = ModuleType(PACKAGE + ".offload")
        class Pause(RuntimeError):
            def __init__(self, message, status): super().__init__(message); self.status = status
        offload.NeuralStateResourcePause = Pause
        with patch.dict(sys.modules, {offload.__name__: offload}), self.assertRaises(Pause): T.teach_fact(brain, "Fact", "request-a")
        brain.learn_experience.assert_not_called(); brain.save.assert_not_called(); self.assertTrue(lease.released)

    def test_ordinary_cooling_is_held_only_for_teach_and_no_previous_prefix_is_evicted(self):
        brain, _lease, _saved = fixture(tokens=(259, 2, 259, 2))
        brain.recent_token_activity = T.RecentTokenActivity([{"tokenCount": 2, "afterimageId": "old"}, {"tokenCount": 2, "afterimageId": "current"}])
        cool = extracted_method("engine/omni_core/brain.py", "AdaptiveBrain", "_cool_recent_dialogue", {"__package__": PACKAGE})
        def learn(*_args, **_kwargs):
            self.assertTrue(T.teach_context_held(brain)); self.assertEqual(cool(brain)["cooledTokens"], 0)
            brain.counters["training_steps"] += 1
        brain.learn_experience.side_effect = learn
        T.teach_fact(brain, "Fact", "request-a")
        self.assertEqual(brain.recent_token_context[:4], [259, 2, 259, 2]); self.assertFalse(T.teach_context_held(brain))

    def test_zero_parameter_step_or_changed_prefix_never_claims_success(self):
        for mutate in (lambda brain: None, lambda brain: (brain.recent_token_context.pop(), brain.counters.update(training_steps=1))):
            brain, _lease, saved = fixture(tokens=(259, 2))
            brain.learn_experience.side_effect = lambda *_args, **_kwargs: mutate(brain)
            with self.assertRaises(RuntimeError): T.teach_fact(brain, "Fact", "request-a")
            self.assertTrue(brain._native_execution_restore_required); self.assertFalse(saved)
            brain.save.assert_not_called(); self.assertFalse(brain.teach_fact_receipts)

    def test_checkpoint_failure_requires_explicit_recovery_and_duplicate_cannot_claim_uncommitted_state(self):
        brain, _lease, _saved = fixture(); brain.save.side_effect = OSError("synthetic checkpoint failure")
        with self.assertRaises(OSError): T.teach_fact(brain, "Fact", "request-a")
        with self.assertRaisesRegex(RuntimeError, "explicit recovery"): T.teach_fact(brain, "Fact", "request-a")
        brain.learn_experience.assert_called_once()

    def test_checkpointed_exact_request_is_idempotent_and_mismatched_fact_is_rejected(self):
        brain, _lease, saved = fixture(); first = T.teach_fact(brain, "A fact", "request-a")
        second = T.teach_fact(brain, "A fact", "request-a"); self.assertEqual(second, first)
        brain.learn_experience.assert_called_once(); brain.save.assert_called_once()
        second["learning"]["parameterSteps"] = 999
        self.assertEqual(brain.teach_fact_receipts["request-a"]["learning"]["parameterSteps"], 1)
        with self.assertRaisesRegex(ValueError, "different fact"): T.teach_fact(brain, "Another fact", "request-a")
        reloaded, _lease, _saved = fixture(); reloaded.teach_fact_receipts = T.validated_teach_receipts(saved[0]["receipts"], reloaded.brain_id)
        self.assertEqual(T.teach_fact(reloaded, "A fact", "request-a"), first); reloaded.learn_experience.assert_not_called()

    def test_worker_route_is_loaded_only_guarded_and_returns_main_envelope(self):
        receipt = {"format": T.FORMAT, "committed": True}
        brain = SimpleNamespace(brain_id="fixture", teach_fact=Mock(return_value=receipt), metrics=Mock(return_value={"trainingSteps": 1}))
        class Fault(RuntimeError):
            def __init__(self, code, message, data=None): super().__init__(message); self.code, self.data = code, data
        symbols = {"RpcFault": Fault, "native_activity_call": lambda _brain, fn, *args: fn(*args)}
        route = extracted_method("engine/worker.py", None, "teach_fact", symbols)
        worker = SimpleNamespace(worker_role="neural", _get=Mock(return_value=brain), _require_pending_idle_output_settled=Mock(),
            _outer_learning_scope=lambda *_args: nullcontext())
        params = {"brainId": "fixture", "storagePath": "/inert", "text": "A fact", "requestId": "request-a"}
        native = ModuleType("omni_core"); native.__path__ = package.__path__
        with patch.dict(sys.modules, {"omni_core": native, "omni_core.teach_fact": T}):
            self.assertEqual(route(worker, params, "transport-a"), {"brainId": "fixture", "committed": True, "teachFactReceipt": receipt, "metrics": {"trainingSteps": 1}})
            worker._get.assert_called_once_with(params, allow_mini_connected=True)  # No allow_load=True.
            worker._require_pending_idle_output_settled.assert_called_once_with(params)
            worker._get.side_effect = Fault(-32004, "Explicit Load required")
            with self.assertRaises(Fault): route(worker, params, "transport-b")
            brain.teach_fact.assert_called_once()

    def test_ultra_uses_real_prepaid_publication_body_without_a_late_admission_callback(self):
        brain, _lease, _saved = fixture(); brain.decoder.__dict__["_ultra_native_registry_domain"] = object()
        owner = SimpleNamespace(recent_spans=(), revision=0, _lease=Lease(), _requests=[], _completed=None)
        owner.resources = SimpleNamespace(acquire=Mock(return_value=Lease()))
        owner._transition = lambda _name: nullcontext(); owner._retire = lambda _value: None; owner._cleanup = lambda **_kw: None
        owner.recent_pairs = lambda tokens, activity: activity._validate_alignment(tokens)
        brain._ultra_working_continuation = owner
        native = ModuleType(PACKAGE + ".brain"); native.AdaptiveBrain = Shell
        working = ModuleType(PACKAGE + ".ultra_working_continuation")
        working.working_owner = lambda _brain: owner
        working.source_token_id = lambda namespace, kind, index, token: hashlib.sha256(f"{namespace}:{kind}:{index}:{token}".encode()).hexdigest()
        replace = extracted_method("engine/omni_core/ultra_working_continuation.py", "UltraWorkingContinuation", "replace_recent",
            {"__package__": PACKAGE, "_pairs": lambda values: tuple(values)})
        owner.replace_recent = lambda *args, **kwargs: replace(owner, *args, **kwargs)
        with patch.dict(sys.modules, {native.__name__: native, working.__name__: working}):
            receipt = T.teach_fact(brain, "A fact", "request-a")
        self.assertTrue(receipt["committed"]); self.assertEqual(owner.revision, 1)
        owner.resources.acquire.assert_called_once()  # Preparation, not post-learning quota acquisition.
        self.assertEqual([token for _name, values in owner.recent_spans for token, _source in values], brain.recent_token_context)

    def test_source_registers_receipt_persistence_plugin_and_existing_writer_guards(self):
        worker = (ROOT / "engine/worker.py").read_text()
        self.assertIn('"teach_fact": self.teach_fact', worker)
        execute = worker[worker.index("def execute_request():"):]
        self.assertIn('"learn_action_result", "teach_fact"', execute)
        for path in ("trusted_backend_extensions.py", "ultra_app_activity.py", "whole_path_scheduler.py"):
            self.assertIn('"teach_fact"', (ROOT / "engine/omni_core" / path).read_text())
        brain = (ROOT / "engine/omni_core/brain.py").read_text()
        self.assertIn('"teach_fact_receipts": self.teach_fact_receipts', brain)
        self.assertIn('validated_teach_receipts(metadata.get("teach_fact_receipts"), brain.brain_id)', brain)


if __name__ == "__main__": unittest.main()
