"""Mechanical source equivalence and proof refusals; no model construction."""
import ast
import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omni_core import config as C, model as M, offload as O
from omni_core import ultra_native_brain_host as H
from omni_core import ultra_native_architecture as A
from omni_core import ultra_source_initialization as I
from omni_core.shared_resource_ledger import SharedResourceLedger


def _function(path, name, owner=None):
    tree = ast.parse(Path(path).read_bytes())
    body = tree.body if owner is None else next(node.body for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == owner)
    return next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name)


def _body(node):
    values = node.body
    if values and isinstance(values[0], ast.Expr) and isinstance(values[0].value, ast.Constant) and type(values[0].value.value) is str:
        values = values[1:]
    return copy.deepcopy(values)


def _digest(node):
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def valid_config():
    cfg = C.OmniConfig(hardware_tier="ultra-workstation", d_model=2, idea_dim=2, d_ff=4, n_heads=1,
        n_layers=1, vsa_dim=32, router_neurons=4, working_memory_slots=8, modality_channels=1,
        image_size=8, audio_samples=16, video_frames=2, max_seq_len=16, liquid_steps=1,
        online_learning=False, online_steps=0, best_work_enabled=False)
    cfg.native_architecture = A.make_ultra_native_architecture(H._shape(cfg), {})
    return cfg


class SourceAstEquivalenceCases(unittest.TestCase):
    def test_same_decoder_body_and_public_constructor_order_as_pre_extraction(self):
        init = _function(M.__file__, "__init__", "OmniDecoder")
        source = _body(_function(M.__file__, "_initialize_decoder_source", "OmniDecoder"))
        self.assertEqual(_digest(ast.Module(body=source, type_ignores=[])),
            "5a70c0ed3cfd3cb359f65e1c01cc5299db2d432650900aa986e2bfd88cf69916")
        self.assertEqual(ast.dump(init.body[2], include_attributes=False),
            "Expr(value=Call(func=Attribute(value=Name(id='self', ctx=Load()), attr='_initialize_decoder_source', ctx=Load()), args=[Name(id='config', ctx=Load())], keywords=[]))")
        self.assertEqual(len(init.body), 3)
        before = copy.deepcopy(init); before.body = before.body[:2] + source
        self.assertEqual(_digest(before), "c3125ec7ed11fecd0bd266704e90402b220d15d71ec240639f2ec8a46a5d6b5d")

    def test_same_common_validation_and_original_public_readiness_order(self):
        public = _function(C.__file__, "validate", "OmniConfig")
        common = _body(_function(C.__file__, "_validate_contents", "OmniConfig"))
        self.assertEqual(_digest(ast.Module(body=common, type_ignores=[])),
            "6cd909f2eb2b4bf28efc8c07377598ea4d995b1a9683af06efb1fb90d08128ea")
        self.assertEqual(len(public.body), 2)
        self.assertEqual(ast.dump(public.body[1], include_attributes=False),
            "Expr(value=Call(func=Attribute(value=Name(id='self', ctx=Load()), attr='_validate_contents', ctx=Load()), args=[], keywords=[]))")
        self.assertEqual(ast.dump(public.body[0].test, include_attributes=False), ast.dump(common[0].test, include_attributes=False))
        original_guard = copy.deepcopy(public.body[0])
        original_guard.body.extend(common[0].body)
        reconstructed = ast.Module(body=[original_guard, *common[1:]], type_ignores=[])
        self.assertEqual(_digest(reconstructed), "5f70c0fea32cd64f840a9fe282b2162bb3e1bd5876c584ec7fc0c067ca648834")

    def test_native_six_root_source_is_unchanged_except_fixed_decoder_entry(self):
        source = _function(H.__file__, "native_brain_source")
        source.body = [node for node in source.body if not (isinstance(node, ast.ImportFrom)
            and node.module == "ultra_source_initialization")]
        changed = 0
        for node in source.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Attribute) and node.targets[0].attr == "decoder":
                self.assertEqual(ast.dump(node.value, include_attributes=False),
                    "Call(func=Name(id='construct_native_decoder_source', ctx=Load()), args=[Name(id='config', ctx=Load())], keywords=[])")
                node.value.func.id = "OmniDecoder"; changed += 1
        self.assertEqual(changed, 1)
        self.assertEqual(_digest(source), "f4f6c0844fa4a771ac1af7b656db709ef620f00a9527a65d5e0692ed0e537850")

    def test_new_executing_helper_is_in_each_exact_source_inventory_once(self):
        directory = Path(H.__file__).parent
        ordinary = _function(directory / "execution_compatibility.py", "capture_execution_compatibility")
        self.assertEqual(sum(isinstance(node, ast.Constant) and node.value == "ultra_source_initialization.py"
            for node in ast.walk(ordinary)), 1)
        ultra = ast.parse((directory / "ultra_execution_compatibility.py").read_bytes())
        inventory = next(node.value for node in ultra.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "ULTRA_EXECUTION_SOURCES" for target in node.targets))
        self.assertEqual(ast.literal_eval(inventory).count("ultra_source_initialization.py"), 1)


class SourcePureGuardCases(unittest.TestCase):
    def test_internal_values_validate_real_descriptor_without_asserting_public_readiness(self):
        cfg = valid_config()
        self.assertIs(type(I._normalized_source_record(cfg)), bytes)
        self.assertEqual((cfg.d_model, cfg.n_heads, cfg.n_layers), (2, 1, 1))
        from omni_core.ultra_readiness import ultra_workstation_public_ready
        if not ultra_workstation_public_ready():
            with self.assertRaisesRegex(ValueError, "not available yet"): cfg.validate()

    def test_missing_descriptor_and_bad_actual_geometry_cannot_issue_validated_config(self):
        cfg = valid_config(); cfg.native_architecture = None
        with self.assertRaisesRegex(ValueError, "exact main-selected"): I._normalized_source_record(cfg)
        cfg = valid_config(); cfg.d_model = cfg.idea_dim = 1
        with self.assertRaisesRegex(ValueError, "head dimension must be even"): I._normalized_source_record(cfg)
        cfg = valid_config(); cfg.n_layers = 0
        with self.assertRaisesRegex(ValueError, "descriptor does not match"): I._normalized_source_record(cfg)

    def test_raw_records_method_shims_and_extra_permission_flags_are_not_config_proofs(self):
        for value in ({"hardware_tier": "ultra-workstation"}, SimpleNamespace(hardware_tier="ultra-workstation", validate=lambda: None)):
            with self.assertRaises(I.UltraSourceInitializationError): I._normalized_source_record(value)
        cfg = valid_config(); cfg.skipValidation = True
        with self.assertRaisesRegex(ValueError, "permission fields"): I._normalized_source_record(cfg)
        with self.assertRaisesRegex(ValueError, "exact private factory proof"): I.construct_native_decoder_source(valid_config())

    def test_real_issued_but_unentered_or_revoked_proof_cannot_construct_a_decoder(self):
        with tempfile.TemporaryDirectory(prefix="omni-source-pure-") as directory:
            policy = O.ResourcePolicy(Path(directory), hardware_tier="ultra-workstation", execution_device="cpu")
            proof = I.source_initialization(valid_config(), policy, "pure-source-owner", Path(directory) / "native-cache")
            with self.assertRaisesRegex(ValueError, "lexical owner"): proof.construct_decoder(proof.config)
            proof.close()
            with self.assertRaisesRegex(ValueError, "reused"): proof.__enter__()


class SourceReservationTargetCases(unittest.TestCase):
    def test_actual_first_reserve_callback_cannot_substitute_next_reserve_method(self):
        with tempfile.TemporaryDirectory(prefix="omni-source-target-") as directory:
            path = Path(directory)
            ledger = SharedResourceLedger(path / "quota.sqlite3")
            policy = O.ResourcePolicy(path, hardware_tier="ultra-workstation", execution_device="cpu",
                shared_resource_owner_id="source-target-negative", shared_storage_pool_bytes=64 * O.MIB,
                shared_ledger=ledger)
            config = valid_config()
            proof = I.source_initialization(config, policy, "source-target-negative", path / "native-cache")
            before = I._config_record(config)
            original_status, replacement_calls, measured_statuses = policy.status, [], []
            def replacement(*args, **kwargs):
                replacement_calls.append((args, kwargs))
                self.fail("a replaced source reserve must never issue a grant")
            def measured_then_substitute(*args, **kwargs):
                status = original_status(*args, **kwargs)
                measured_statuses.append(status)
                policy.reserve_spill = replacement
                return status
            with patch.object(H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("no host/factory control yet")), \
                    patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")), \
                    patch.object(policy, "status", measured_then_substitute):
                with self.assertRaisesRegex(I.UltraSourceInitializationError, "reserve callable identity changed"):
                    with proof: self.fail("the changed method cannot enter a source scope")
            self.assertTrue(measured_statuses)
            self.assertTrue(measured_statuses[0]["ramAdmissionVerified"])
            self.assertIsNone(policy.reading_provider)
            self.assertEqual(replacement_calls, [])
            self.assertEqual(I._config_record(config), before)
            self.assertTrue(proof._revoked)
            self.assertIsNone(proof._pending)
            self.assertIsNone(proof._lease)
            self.assertIsNone(proof._reservation_error)
            self.assertEqual(ledger.status()["ramEscrowBytes"], 0)
            with self.assertRaises(I.UltraSourceInitializationError): proof.reserve("ram", 1, "no revoked grant")
