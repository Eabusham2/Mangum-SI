"""Inert trusted-extension contract checks: fake owners, no Torch/models."""
from __future__ import annotations

import ast
from contextlib import nullcontext
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading
import types
import typing
import unittest
import weakref
from unittest.mock import patch


ENGINE = (Path(__file__).resolve().parents[2] / "engine")
ROOT = ENGINE.parent
SPEC = importlib.util.spec_from_file_location(
    "omni_trusted_backend_test_runtime", ENGINE / "omni_core" / "trusted_backend_extensions.py")
native = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = native
SPEC.loader.exec_module(native)


def envelope(source="def activate(ctx):\n    pass\n", *, settings=None, brain_id="test-brain", modules=None):
    descriptor = {"pluginId": "test-addon", "contentSha256": "a" * 64, "moduleId": "experiment",
        "sourceSha256": hashlib.sha256(source.encode()).hexdigest(), "language": "python", "source": source,
        "settings": {} if settings is None else settings,
        "catalogRevision": 1, "instanceRevision": 2, "configurationRevision": 3}
    payload = {"format": native.FORMAT, "version": 1, "brainId": brain_id,
        "descriptors": [descriptor] if modules is None else modules}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**payload, "canonicalJson": canonical, "sha256": hashlib.sha256(canonical.encode()).hexdigest()}


def reseal(value):
    canonical = json.dumps({key: item for key, item in value.items() if key not in {"canonicalJson", "sha256"}},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    value["canonicalJson"] = canonical
    value["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return value


class FakeDecoder:
    def __init__(self, identity="original", regions=()):
        self.identity, self.regions = identity, regions

    def _generation_signature(self, cue=None):
        return None if cue == "uncacheable" else (self.identity, cue)


class FakeBrain:
    def __init__(self, identifier="test-brain"):
        self.brain_id = identifier
        self.config = types.SimpleNamespace(best_work_enabled=False)
        self.model = FakeDecoder()
        self.events = []

    def train(self, value):
        self.events.append(value)
        return "trained:" + value


class FakeWorker:
    worker_role = "neural"

    def __init__(self, brain=None):
        self.brains = {} if brain is None else {brain.brain_id: brain}
        self.events = []
        self.methods = {}


def run(worker, source=None, *, method="chat", settings=None, operation=None, env=None, **host_policy):
    selected = env if env is not None else envelope(source or "def activate(ctx):\n    pass\n", settings=settings)
    params = {"brainId": "test-brain", native.ENVELOPE_KEY: selected}
    return native.run_trusted_backend_request(worker, method, params, "request-1", operation or (lambda: "original"), **host_policy)


class TrustedBackendEnvelopeTests(unittest.TestCase):
    def test_plain_request_calls_exact_existing_operation_without_context(self):
        worker, params, marker = FakeWorker(), {"brainId": "test-brain"}, object()
        def operation():
            self.assertIsNone(native.current_backend_fingerprint())
            self.assertEqual(params, {"brainId": "test-brain"})
            return marker
        self.assertIs(native.run_trusted_backend_request(worker, "chat", params, "r", operation), marker)

    def test_empty_envelope_does_not_execute_or_require_neural_role(self):
        worker = FakeWorker()
        worker.worker_role = "inspection"
        self.assertEqual(run(worker, env=envelope(modules=[]), method="health"), "original")
        self.assertIsNone(native.current_backend_fingerprint())

    def test_checks_owner_and_hashes_before_executing_source(self):
        source = "raise AssertionError('unapproved source executed')"
        for mutate in (
            lambda value: value.update(brainId="other-brain"),
            lambda value: value.update(sha256="0" * 64),
            lambda value: value["descriptors"][0].update(source="raise AssertionError('changed')"),
            lambda value: value["descriptors"][0].update(contentSha256="not-a-hash"),
        ):
            value = envelope(source)
            mutate(value)
            with self.assertRaises(native.TrustedBackendExtensionError):
                run(FakeWorker(), env=value)

    def test_resealed_source_mismatch_still_rejected(self):
        value = envelope()
        value["descriptors"][0]["source"] += "\nraise AssertionError('changed')\n"
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "source checksum"):
            run(FakeWorker(), env=reseal(value))

    def test_canonical_json_is_bound_to_outer_settings_and_not_boolean_number_alias(self):
        value = envelope(settings={"enabled": True})
        value["descriptors"][0]["settings"]["enabled"] = 1
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "does not match"):
            run(FakeWorker(), env=value)

    def test_host_unicode_and_javascript_number_spelling_is_accepted(self):
        value = envelope(settings={"name": "مخ 🧠", "fraction": 1.0, "tiny": 1e-7, "large": 1e20})
        canonical = value["canonicalJson"].replace('"fraction":1.0', '"fraction":1').replace("1e-07", "1e-7").replace("1e+20", "100000000000000000000")
        value.update(canonicalJson=canonical, sha256=hashlib.sha256(canonical.encode()).hexdigest())
        self.assertEqual(run(FakeWorker(), env=value), "original")

    def test_duplicate_canonical_keys_nonfinite_and_duplicate_descriptors_rejected(self):
        value = envelope()
        canonical = value["canonicalJson"].replace('"version":1', '"version":1,"version":1')
        value.update(canonicalJson=canonical, sha256=hashlib.sha256(canonical.encode()).hexdigest())
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "duplicate key"):
            run(FakeWorker(), env=value)
        value = envelope()
        canonical = value["canonicalJson"].replace('"settings":{}', '"settings":{"bad":NaN}')
        value.update(canonicalJson=canonical, sha256=hashlib.sha256(canonical.encode()).hexdigest())
        with self.assertRaises(native.TrustedBackendExtensionError):
            run(FakeWorker(), env=value)
        value = envelope()
        value["descriptors"].append(copy.deepcopy(value["descriptors"][0]))
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "duplicated"):
            run(FakeWorker(), env=reseal(value))

    def test_inspection_metadata_and_control_never_execute_source(self):
        value = envelope("raise AssertionError('code ran')")
        for method in ("health", "hardware_topology", "query_whole_brain", "state", "cancel", "shutdown"):
            with self.assertRaisesRegex(native.TrustedBackendExtensionError, "forbidden"):
                run(FakeWorker(), env=value, method=method)
        worker = FakeWorker()
        worker.worker_role = "inspection"
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "forbidden"):
            run(worker, env=value, method="chat")

    def test_revision_fields_are_safe_integers_not_boolean(self):
        for revision in (-1, True, 1.5, 1 << 53):
            value = envelope()
            value["descriptors"][0]["configurationRevision"] = revision
            with self.assertRaisesRegex(native.TrustedBackendExtensionError, "safe integer"):
                run(FakeWorker(), env=reseal(value))

    def test_all_sources_validated_before_first_module_exec(self):
        first = envelope("def activate(ctx):\n    ctx.worker.events.append('ran')\n")["descriptors"][0]
        second = copy.deepcopy(first)
        second.update(moduleId="second", sourceSha256="0" * 64)
        worker = FakeWorker()
        with self.assertRaises(native.TrustedBackendExtensionError):
            run(worker, env=envelope(modules=[first, second]))
        self.assertEqual(worker.events, [])


class TrustedBackendRuntimeTests(unittest.TestCase):
    def test_opted_in_adapter_selects_one_exact_callback_from_the_host_policy(self):
        source = """def around_request(ctx, call_next):
    def literal():
        ctx.worker.events.append('ordinary')
        output = bytearray()
        for value in (2, 4, 3):
            output.extend((value,) * value)
        return bytes(output)
    def grouped():
        ctx.worker.events.append('accelerated')
        return b''.join(bytes((value,)) * value for value in (2, 4, 3))
    return ctx.run_lossless_adapter(literal, grouped if ctx.settings['available'] else None,
        acknowledge_exact_output=True)
"""
        for policy, available, expected in ((True, True, "accelerated"), (False, True, "ordinary"),
                (True, False, "ordinary"), (None, True, "ordinary")):
            with self.subTest(policy=policy, available=available):
                worker = FakeWorker()
                # Neither module settings nor JSON request operands may
                # substitute for the actual installation policy snapshot.
                kwargs = {} if policy is None else {"acceleration_policy": policy}
                try:
                    result = run(worker, source, settings={"available": available, "accelerationEnabled": True}, **kwargs)
                except (AttributeError, TypeError) as error:
                    self.fail(f"No runtime acceleration selector at the trusted launch boundary: {error}")
                self.assertEqual(result, bytes((2, 2, 4, 4, 4, 4, 3, 3, 3)))
                self.assertEqual(worker.events, [expected])

    def test_lossless_adapter_respects_narrowed_native_scope(self):
        # Load the production relative modules without the neural package initializer.
        package = types.ModuleType("omni_trusted_adapter_scope_fixture")
        package.__path__ = [str(ENGINE / "omni_core")]
        with patch.dict(sys.modules, {package.__name__: package}):
            runtime = importlib.import_module(package.__name__ + ".trusted_backend_extensions")
            acceleration_scope = importlib.import_module(package.__name__ + ".acceleration").acceleration_scope
            worker, output = FakeWorker(), object()
            source = "def around_request(ctx, call_next):\n    ctx.worker.adapter = ctx.run_lossless_adapter\n    return call_next()\n"

            def ordinary():
                worker.events.append("ordinary")
                return output

            def fast():
                worker.events.append("accelerated")
                return output

            def operation():
                self.assertIs(worker.adapter(ordinary, fast, acknowledge_exact_output=True), output)
                with acceleration_scope(False), acceleration_scope(True):
                    self.assertIs(worker.adapter(ordinary, fast, acknowledge_exact_output=True), output)
                return worker.adapter(ordinary, fast, acknowledge_exact_output=True)

            self.assertIs(runtime.run_trusted_backend_request(worker, "chat", {
                "brainId": "test-brain", runtime.ENVELOPE_KEY: envelope(source),
            }, "request-native-scope", operation, acceleration_policy=True), output)
            self.assertEqual(worker.events, ["accelerated", "ordinary", "accelerated"])

    def test_adapter_requires_literal_opt_in_and_does_not_retry_a_selected_failure(self):
        worker = FakeWorker()
        source = """def around_request(ctx, call_next):
    def ordinary():
        ctx.worker.events.append('ordinary')
        return 'ordinary'
    def fast():
        ctx.worker.events.append('accelerated')
        raise RuntimeError('owned adapter failed')
    return ctx.run_lossless_adapter(ordinary, fast, acknowledge_exact_output=ctx.settings['ack'])
"""
        for acknowledgement in (False, 1, "true"):
            with self.subTest(acknowledgement=acknowledgement), self.assertRaisesRegex(native.TrustedBackendExtensionError, "acknowledge exact output"):
                run(worker, source, settings={"ack": acknowledgement}, acceleration_policy=True)
        self.assertEqual(worker.events, [])
        with self.assertRaisesRegex(RuntimeError, "owned adapter failed"):
            run(worker, source, settings={"ack": True}, acceleration_policy=True)
        self.assertEqual(worker.events, ["accelerated"])

    def test_nested_adapter_cannot_override_off_or_reuse_a_foreign_or_retired_context(self):
        worker = FakeWorker()
        outer = """def around_request(ctx, call_next):
    ctx.worker.outer = ctx
    return call_next()
"""
        inner = """def around_request(ctx, call_next):
    return ctx.run_lossless_adapter(lambda: 'ordinary', lambda: 'accelerated', acknowledge_exact_output=True)
"""
        def check():
            self.assertEqual(run(worker, inner, acceleration_policy=True), "ordinary")
            with self.assertRaisesRegex(native.TrustedBackendExtensionError, "different active request"):
                run(worker, operation=lambda: worker.outer.run_lossless_adapter(lambda: "stale", acknowledge_exact_output=True))
            return "finished"
        self.assertEqual(run(worker, outer, operation=check, acceleration_policy=False), "finished")
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "closed"):
            worker.outer.run_lossless_adapter(lambda: "stale", acknowledge_exact_output=True)

    def test_actual_worker_mutable_params_settings_and_around_order(self):
        worker = FakeWorker()
        source = """def activate(ctx):
    assert ctx.worker_globals['FakeWorker'] is type(ctx.worker)
    ctx.worker.events.append(('activate', ctx.method, ctx.request_id))
def around_request(ctx, call_next):
    ctx.params['newMode'] = ctx.settings['label']
    ctx.worker.events.append('before')
    value = call_next()
    ctx.worker.events.append('after')
    return {'result': value, 'mode': ctx.params['newMode']}
"""
        result = run(worker, source, settings={"label": "custom"})
        self.assertEqual(result, {"result": "original", "mode": "custom"})
        self.assertEqual(worker.events, [("activate", "chat", "request-1"), "before", "after"])

    def test_existing_brain_methods_and_real_settings_are_scoped(self):
        brain, worker = FakeBrain(), FakeWorker()
        worker.brains[brain.brain_id] = brain
        source = """def on_brain(ctx, brain):
    assert ctx.brain is brain
    ctx.patch(brain.config, 'best_work_enabled', ctx.settings['enabled'])
    ctx.wrap(brain, 'train', lambda original: lambda value: original(value.upper()))
"""
        result = run(worker, source, settings={"enabled": True},
            operation=lambda: (brain.config.best_work_enabled, brain.train("new-mode")))
        self.assertEqual(result, (True, "trained:NEW-MODE"))
        self.assertFalse(brain.config.best_work_enabled)
        self.assertNotIn("train", brain.__dict__)
        self.assertEqual(brain.events, ["NEW-MODE"])  # Actual mutations are not undone.

    def test_load_replacement_binds_once_and_foreign_owner_untouched(self):
        worker = FakeWorker()
        source = """def on_brain(ctx, brain):
    ctx.worker.events.append(brain)
    ctx.patch(brain.config, 'best_work_enabled', True)
"""
        first, replacement, foreign = FakeBrain(), FakeBrain(), FakeBrain("other")
        def operation():
            self.assertIs(native.bind_trusted_backend_brain(worker, first), first)
            native.bind_trusted_backend_brain(worker, first)
            worker.brains[first.brain_id] = replacement
            native.bind_trusted_backend_brain(worker, replacement)
            native.bind_trusted_backend_brain(worker, foreign)
            self.assertTrue(first.config.best_work_enabled)
            self.assertTrue(replacement.config.best_work_enabled)
            self.assertFalse(foreign.config.best_work_enabled)
        run(worker, source, operation=operation)
        self.assertEqual(worker.events, [first, replacement])
        self.assertFalse(first.config.best_work_enabled)
        self.assertFalse(replacement.config.best_work_enabled)

    def test_lazy_brain_access_never_loads_and_detects_direct_replacement(self):
        worker = FakeWorker()
        source = """def activate(ctx):
    assert ctx.brain is None
def on_brain(ctx, brain):
    ctx.worker.events.append(brain)
def around_request(ctx, call_next):
    call_next()
    assert ctx.brain is ctx.worker.brains['test-brain']
"""
        brain = FakeBrain()
        run(worker, source, operation=lambda: worker.brains.update({brain.brain_id: brain}))
        self.assertEqual(worker.events, [brain])

    def test_mapping_inherited_attribute_and_cleanup_lifo_restored_after_failure(self):
        worker, brain = FakeWorker(), FakeBrain()
        worker.brains[brain.brain_id] = brain
        original = brain.train.__func__
        source = """def activate(ctx):
    ctx.patch(ctx.worker.methods, 'new', 1)
    ctx.wrap(type(ctx.brain), 'train', lambda original: lambda self, value: original(self, value))
    return lambda: ctx.worker.events.append(('cleanup', ctx.worker.methods['new']))
"""
        with self.assertRaisesRegex(ValueError, "handler failed"):
            run(worker, source, operation=lambda: (_ for _ in ()).throw(ValueError("handler failed")))
        self.assertEqual(worker.events, [("cleanup", 1)])
        self.assertEqual(worker.methods, {})
        self.assertIs(FakeBrain.train, original)
        self.assertIsNone(native.current_backend_fingerprint())

    def test_partial_activation_restores_patches_and_failure_is_not_silent_fallback(self):
        worker = FakeWorker()
        source = """def activate(ctx):
    ctx.patch(ctx.worker, 'extra', True)
    raise RuntimeError('activation failed')
"""
        with self.assertRaisesRegex(RuntimeError, "activation failed"):
            run(worker, source, operation=lambda: self.fail("core must not run after activation failed"))
        self.assertFalse(hasattr(worker, "extra"))

    def test_registered_parameter_property_and_slots_restore_resolved_references(self):
        class RegisteredOwner:
            def __init__(self, value):
                self._parameters = {"weight": value}
            def __getattr__(self, name):
                if name in self._parameters:
                    return self._parameters[name]
                raise AttributeError(name)
            def __setattr__(self, name, value):
                if name == "weight":
                    self._parameters[name] = value
                else:
                    object.__setattr__(self, name, value)
        class PropertyOwner:
            def __init__(self, value):
                self._weight = value
            @property
            def weight(self):
                return self._weight
            @weight.setter
            def weight(self, value):
                self._weight = value
        class SlotOwner:
            __slots__ = ("weight",)
            def __init__(self, value):
                self.weight = value
        worker = FakeWorker()
        original, worker.replacement = object(), object()
        worker.owners = [RegisteredOwner(original), PropertyOwner(original), SlotOwner(original)]
        source = """def activate(ctx):
    for owner in ctx.worker.owners:
        ctx.patch(owner, 'weight', ctx.worker.replacement)
"""
        def operation():
            for owner in worker.owners:
                self.assertIs(owner.weight, worker.replacement)
        run(worker, source, operation=operation)
        for owner in worker.owners:
            self.assertIs(owner.weight, original)
        self.assertNotIn("weight", worker.owners[0].__dict__)
        self.assertNotIn("weight", worker.owners[1].__dict__)

    def test_sources_are_real_temporary_python_modules_supporting_dataclasses(self):
        worker = FakeWorker()
        source = """from dataclasses import dataclass
import importlib
@dataclass
class Mode:
    title: str
def activate(ctx):
    assert importlib.import_module(__name__).Mode is Mode
    ctx.worker.events.append((__name__, Mode('custom training').title))
"""
        run(worker, source)
        name, title = worker.events[0]
        self.assertEqual(title, "custom training")
        self.assertNotIn(name, sys.modules)

    def test_around_may_replace_result_but_helper_prevents_double_learning(self):
        worker = FakeWorker()
        self.assertEqual(run(worker, "def around_request(ctx, call_next):\n    return 'custom path'\n"), "custom path")
        source = "def around_request(ctx, call_next):\n    call_next()\n    return call_next()\n"
        calls = []
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "only be called once"):
            run(worker, source, operation=lambda: calls.append(1))
        self.assertEqual(calls, [1])

    def test_chained_modules_have_deterministic_onion_order_and_reverse_cleanup(self):
        first = envelope("""def activate(ctx):
    ctx.worker.events.append('first-activate')
    return lambda: ctx.worker.events.append('first-cleanup')
def around_request(ctx, call_next):
    ctx.worker.events.append('first-before')
    result = call_next()
    ctx.worker.events.append('first-after')
    return result
""")["descriptors"][0]
        second = envelope("""def activate(ctx):
    ctx.worker.events.append('second-activate')
    return lambda: ctx.worker.events.append('second-cleanup')
def around_request(ctx, call_next):
    ctx.worker.events.append('second-before')
    return call_next()
""")["descriptors"][0]
        second["moduleId"] = "second"
        worker = FakeWorker()
        run(worker, env=envelope(modules=[first, second]), operation=lambda: worker.events.append("core"))
        self.assertEqual(worker.events, ["first-activate", "second-activate", "first-before", "second-before",
            "core", "first-after", "second-cleanup", "first-cleanup"])

    def test_nested_request_restores_outer_scope_patches_and_identity(self):
        worker = FakeWorker(FakeBrain())
        source = "def activate(ctx):\n    ctx.patch(ctx.worker, 'label', ctx.settings['label'])\n"
        outer_env = envelope(source, settings={"label": "outer"})
        def operation():
            self.assertEqual(worker.label, "outer")
            fingerprint = native.current_backend_fingerprint()
            self.assertEqual(run(worker, source, settings={"label": "inner"}, operation=lambda: worker.label), "inner")
            self.assertEqual(worker.label, "outer")
            self.assertEqual(native.current_backend_fingerprint(), fingerprint)
        run(worker, env=outer_env, operation=operation)
        self.assertFalse(hasattr(worker, "label"))

    def test_cleanup_failure_tries_remaining_restoration_and_reports_unusable_worker(self):
        worker = FakeWorker()
        source = """def activate(ctx):
    ctx.patch(ctx.worker, 'label', 'transient')
    def cleanup():
        raise RuntimeError('cleanup failed')
    return cleanup
"""
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "restart"):
            run(worker, source)
        self.assertFalse(hasattr(worker, "label"))
        self.assertIsNone(native.current_backend_fingerprint())
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "restart"):
            native.run_trusted_backend_request(worker, "chat", {}, "r", lambda: self.fail("poisoned worker reused"))
        self.assertEqual(native.run_trusted_backend_request(worker, "shutdown", {}, "r", lambda: "stopped"), "stopped")

    def test_reentrant_context_brain_keeps_on_brain_callbacks_in_module_order(self):
        source = """def activate(ctx):
    assert ctx.brain is not None
    ctx.worker.events.append(ctx.module_id + '-activate')
def on_brain(ctx, brain):
    ctx.worker.events.append(ctx.module_id + '-before')
    assert ctx.brain is brain
    ctx.worker.events.append(ctx.module_id + '-after')
"""
        first = envelope(source)["descriptors"][0]
        second = copy.deepcopy(first)
        second["moduleId"] = "second"
        worker = FakeWorker(FakeBrain())
        run(worker, env=envelope(modules=[first, second]))
        self.assertEqual(worker.events, ["experiment-activate", "second-activate",
            "experiment-before", "experiment-after", "second-before", "second-after"])

    def test_compile_failure_in_later_module_prevents_any_module_activation(self):
        first = envelope("def activate(ctx):\n    ctx.worker.events.append('ran')\n")["descriptors"][0]
        second = envelope("def activate(ctx)\n    pass\n")["descriptors"][0]
        second["moduleId"] = "second"
        worker = FakeWorker()
        with self.assertRaises(SyntaxError):
            run(worker, env=envelope(modules=[first, second]))
        self.assertEqual(worker.events, [])

    def test_closed_callback_cannot_reenter_or_patch_later(self):
        worker = FakeWorker()
        source = """def around_request(ctx, call_next):
    ctx.worker.saved = (ctx, call_next)
    return call_next()
"""
        run(worker, source)
        context, call_next = worker.saved
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "closed"):
            call_next()
        with self.assertRaisesRegex(native.TrustedBackendExtensionError, "closed"):
            context.patch(worker, "late", True)

    def test_signature_identity_differs_restores_and_private_copy_signs_own_decoder(self):
        brain = FakeBrain()
        brain.model.regions = [types.SimpleNamespace(decoder=FakeDecoder("nested"))]
        worker = FakeWorker(brain)
        before = FakeDecoder._generation_signature
        expected = envelope()
        def operation():
            self.assertEqual(brain.model._generation_signature("cue"),
                (("original", "cue"), ("trusted-backend", expected["sha256"])))
            private = copy.deepcopy(brain.model)
            private.identity = "private-copy"
            self.assertEqual(private._generation_signature("cue")[0], ("private-copy", "cue"))
            self.assertEqual(private.regions[0].decoder._generation_signature()[0], ("nested", None))
            self.assertIsNone(brain.model._generation_signature("uncacheable"))
        run(worker, env=expected, operation=operation)
        self.assertIs(FakeDecoder._generation_signature, before)
        self.assertEqual(brain.model._generation_signature("cue"), ("original", "cue"))

    def test_active_extension_scopes_serialized_across_threads(self):
        entered, release, second = threading.Event(), threading.Event(), threading.Event()
        failures = []
        def first_operation():
            entered.set()
            if not release.wait(2):
                raise AssertionError("test scope did not release")
        def dispatch(operation):
            try:
                run(FakeWorker(), operation=operation)
            except BaseException as error:
                failures.append(error)
        first = threading.Thread(target=dispatch, args=(first_operation,))
        other = threading.Thread(target=dispatch, args=(second.set,))
        first.start()
        self.assertTrue(entered.wait(2))
        other.start()
        self.assertFalse(second.wait(.04))
        release.set()
        first.join(2)
        other.join(2)
        self.assertFalse(first.is_alive() or other.is_alive())
        self.assertTrue(second.is_set())
        self.assertEqual(failures, [])


class TrustedBackendWorkerSourceTests(unittest.TestCase):
    def test_module_imports_are_standard_library_only(self):
        tree = ast.parse((ENGINE / "omni_core" / "trusted_backend_extensions.py").read_text())
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports.extend(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
        self.assertFalse(any(name and (name.startswith("torch") or name.startswith("omni_core")) for name in imports))

    def test_whole_dispatch_wrapped_and_get_binds_existing_and_loaded_owners(self):
        tree = ast.parse((ENGINE / "worker.py").read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        methods = {node.name: node for node in worker.body if isinstance(node, ast.FunctionDef)}
        dispatch = methods["dispatch"]
        execute = next(node for node in dispatch.body if isinstance(node, ast.FunctionDef) and node.name == "execute_request")
        calls = [node for node in ast.walk(dispatch) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "run_trusted_backend_request"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].args[-1].id, "execute_request")
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_get" for node in ast.walk(execute)))
        get_binds = [node for node in ast.walk(methods["_get"]) if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == "bind_trusted_backend_brain"]
        self.assertEqual(len(get_binds), 2)
        for method in ("create", "reload", "_restore_committed_brain_after_failed_chat", "feedback",
                "learn_tool_route_outcome", "ingest", "observe_packet", "evolution_promote", "evolution_rollback"):
            self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "bind_trusted_backend_brain" for node in ast.walk(methods[method])), method)

    def test_actual_worker_get_existing_branch_runs_real_on_brain_hook(self):
        tree = ast.parse((ENGINE / "worker.py").read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        get = copy.deepcopy(next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_get"))
        namespace = {"__name__": __name__, "Dict": dict, "Any": object, "AdaptiveBrain": object,
            "RpcFault": RuntimeError, "bind_trusted_backend_brain": native.bind_trusted_backend_brain}
        # This fixture supplies only a plain warm owner. Retain the real
        # no-pending guard body without importing the neural package initializer
        # (or impersonating an issued deferred operation) through its new import.
        deferred = ast.parse((ENGINE / "omni_core/ultra_inherited_imagination_deferred.py").read_text())
        guard = copy.deepcopy(next(node for node in deferred.body if isinstance(node, ast.FunctionDef)
            and node.name == "require_no_unsettled_deferred_operation"))
        field = next(node.value for node in deferred.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_OPERATION" for target in node.targets))
        namespace.update(_OPERATION=ast.literal_eval(field), _OPERATIONS=weakref.WeakSet(),
            _DeferredMediaOperation=type("UnissuedDeferredFixtureDeclaration", (), {}))
        exec(compile(ast.Module(body=[guard], type_ignores=[]), "inert-actual-deferred-guard", "exec"), namespace)
        class SuppliedGuard(ast.NodeTransformer):
            def visit_ImportFrom(self, node):
                return None if node.module == "omni_core.ultra_inherited_imagination_deferred" else node
        get = SuppliedGuard().visit(get)
        exec(compile(ast.Module(body=[get], type_ignores=[]), "worker.py:_get", "exec"), namespace)
        worker = FakeWorker(FakeBrain())
        worker._brain_id = lambda params: params["brainId"]
        worker._storage = lambda _params, _identifier: "/fake-owner"
        worker._owner_lease = lambda *_args: None
        brain = worker.brains["test-brain"]
        brain.storage_path = "/fake-owner"
        source = "def on_brain(ctx, brain):\n    ctx.patch(brain.config, 'best_work_enabled', True)\n"
        def operation():
            returned = namespace["_get"](worker, {"brainId": "test-brain"})
            self.assertIs(returned, brain)
            self.assertTrue(returned.config.best_work_enabled)
        run(worker, source, operation=operation)
        self.assertFalse(brain.config.best_work_enabled)

    def test_actual_dispatch_preparation_and_handler_run_inside_native_scope(self):
        tree = ast.parse((ENGINE / "worker.py").read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        dispatch = copy.deepcopy(next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch"))
        pending_output_guard = copy.deepcopy(next(node for node in owner.body if isinstance(node, ast.FunctionDef)
            and node.name == "_require_pending_idle_output_settled"))
        class RpcFault(Exception):
            def __init__(self, code, message, data=None):
                self.code, self.data = code, data
                super().__init__(message)
        def codec_owner(request_id, brain_id, job_id, stream_id, action_id):
            return types.SimpleNamespace(request_id=request_id, brain_id=brain_id, job_id=job_id,
                stream_id=stream_id, action_id=action_id)
        namespace = {"__name__": __name__, "Any": typing.Any, "Dict": typing.Dict, "Optional": typing.Optional,
            "RpcFault": RpcFault, "CodecOwner": codec_owner, "SPARSE_READ_METHODS": (),
            "nullcontext": nullcontext, "owned_request_path": lambda *_args: nullcontext(),
            "CodecRuntimeCancelled": type("CodecRuntimeCancelled", (Exception,), {}),
            "ChatGenerationCancelled": type("ChatGenerationCancelled", (Exception,), {}),
            "run_trusted_backend_request": native.run_trusted_backend_request}
        exec(compile(ast.Module(body=[pending_output_guard, dispatch], type_ignores=[]), "worker.py:dispatch", "exec"), namespace)
        brain, worker = FakeBrain(), FakeWorker()
        worker.brains[brain.brain_id] = brain
        worker._cleanup_expired_inline_generations = lambda: None
        worker._cooperative_cancel = threading.Event()
        worker._active_request_lock = threading.Lock()
        worker._active_request = worker._artifact_request_owner = worker._codec_gateway = None
        brain.config.hardware_tier = "personal"
        worker._get = lambda _params: native.bind_trusted_backend_brain(worker, brain)
        worker._brain_id = lambda params: params["brainId"]
        worker._require_pending_idle_output_settled = types.MethodType(namespace["_require_pending_idle_output_settled"], worker)
        worker.cancelled_jobs = set()
        def prepare(**_kwargs):
            self.assertTrue(brain.config.best_work_enabled)
            worker.events.append("prepare")
        brain.prepare_native_execution = prepare
        def original(params, request_id):
            self.assertTrue(brain.config.best_work_enabled)
            self.assertIsNotNone(native.current_backend_fingerprint())
            worker.events.append("handler")
            return params["input"] + ":" + request_id
        worker.methods["chat"] = original
        source = """def activate(ctx):
    ctx.params['input'] = 'custom-input'
    ctx.wrap(ctx.worker.methods, 'chat', lambda original: lambda params, request_id: original(params, request_id) + ':wrapped')
def on_brain(ctx, brain):
    ctx.patch(brain.config, 'best_work_enabled', True)
"""
        connected = types.ModuleType("omni_core.connected_execution")
        connected.require_joint_mutation_allowed = lambda *_args, **_kwargs: worker.events.append("admit")
        with patch.dict(sys.modules, {"omni_core.connected_execution": connected}):
            result = namespace["dispatch"](worker, {"jsonrpc": "2.0", "id": "r", "method": "chat",
                "params": {"brainId": brain.brain_id, "input": "old", native.ENVELOPE_KEY: envelope(source)}})
        self.assertEqual(result, {"jsonrpc": "2.0", "id": "r", "result": "custom-input:r:wrapped"})
        self.assertEqual(worker.events, ["admit", "prepare", "handler"])
        self.assertIs(worker.methods["chat"], original)
        self.assertFalse(brain.config.best_work_enabled)
        self.assertIsNone(worker._active_request)

    def test_execution_seals_include_fingerprint_conditionally(self):
        checkpoint = ast.parse((ENGINE / "omni_core" / "execution_checkpoint.py").read_text())
        function = copy.deepcopy(next(node for node in checkpoint.body
            if isinstance(node, ast.FunctionDef) and node.name == "binding_state_for"))
        function.body = [node for node in function.body if not isinstance(node, ast.ImportFrom)]
        namespace = {"current_backend_fingerprint": native.current_backend_fingerprint, "AdaptiveBrain": object}
        # Execute the current real early type gate for this non-Brain fixture;
        # no Basic domain, constructor or binding authority is manufactured.
        class SuppliedImports(ast.NodeTransformer):
            def visit_ImportFrom(self, node): return None
        dependencies = []
        for filename, name in (("basic_learning.py", "basic_domain_for_brain"),
                ("basic_execution_state.py", "basic_execution_binding")):
            source = ast.parse((ENGINE / "omni_core" / filename).read_text())
            dependency = copy.deepcopy(next(node for node in source.body
                if isinstance(node, ast.FunctionDef) and node.name == name))
            dependencies.append(SuppliedImports().visit(dependency))
        exec(compile(ast.Module(body=dependencies, type_ignores=[]), "inert-actual-basic-type-gate", "exec"), namespace)
        exec(compile(ast.Module(body=[function], type_ignores=[]), "execution_checkpoint.py:binding", "exec"), namespace)
        brain = FakeBrain()
        brain.mutable_state_manifest = {"revision": 1}
        brain.memory = types.SimpleNamespace(persistence_manifest={"revision": 2})
        brain.parameter_checksum = lambda: "core"
        brain._attention_epoch = lambda: 3
        baseline = namespace["binding_state_for"](brain, "turn")
        self.assertNotIn("trustedBackendExtensionsSha256", baseline)
        selected = envelope()
        def operation():
            current = namespace["binding_state_for"](brain, "turn")
            self.assertEqual(current["trustedBackendExtensionsSha256"], selected["sha256"])
            self.assertNotEqual(current, baseline)
        run(FakeWorker(brain), env=selected, operation=operation)
        self.assertEqual(namespace["binding_state_for"](brain, "turn"), baseline)
        compatibility = ast.parse((ENGINE / "omni_core" / "execution_compatibility.py").read_text())
        capture = next(node for node in compatibility.body
            if isinstance(node, ast.FunctionDef) and node.name == "capture_execution_compatibility")
        self.assertTrue(any(isinstance(node, ast.Constant) and node.value == "trustedBackendExtensionsSha256"
            for node in ast.walk(capture)))

    def test_host_and_native_eligible_method_sets_match(self):
        host_path = ROOT / "src" / "main" / "pluginBackendService.ts"
        self.assertTrue(host_path.is_file(), "host service must publish the same dispatch method contract")
        host = host_path.read_text()
        match = re.search(r"TRUSTED_BACKEND_NEURAL_METHODS\s*=\s*\[([\s\S]*?)\]\s*as const", host)
        self.assertIsNotNone(match)
        methods = set(re.findall(r'["\']([A-Za-z0-9_.]+)["\']', match.group(1)))
        self.assertEqual(methods, native.TRUSTED_BACKEND_NEURAL_METHODS)


if __name__ == "__main__":
    unittest.main()
