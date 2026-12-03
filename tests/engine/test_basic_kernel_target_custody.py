"""ONE NEW combined three-family FFI callback-substitution guard control.

Actual private component/policy/pagers and explicit temporary ABI3/4/5 are
used; no old numeric test is called/collected. C++/artifact bytes do not change.
This is a Source/call-target integrity negative, not quality/throughput/whole
Basic/accelerator/package proof. Source drafting only until Root runtime GO.
"""
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

import test_basic_gains as _fixture_basic_gains
from omni_core import model as M, modalities as V
from omni_core import basic_native_factory as F, basic_tables as T, basic_gains as Q
from omni_core.basic_gain_layout import BasicRmsDeclaration
from omni_core.basic_table_layout import BasicTableDeclaration
from omni_core.basic_ternary_layout import BasicOwnerLayout


ROOT = Path(__file__).resolve().parents[2]


class BasicKernelTargetCustodyCases(unittest.TestCase):
    setUp, retire = _fixture_basic_gains.BasicGainCases.setUp, _fixture_basic_gains.BasicGainCases.retire
    pager, activity = _fixture_basic_gains.BasicGainCases.pager, _fixture_basic_gains.BasicGainCases.activity
    retire_native = classmethod(_fixture_basic_gains.BasicGainCases.retire_native.__func__)

    @classmethod
    def setUpClass(cls):
        cls.native = Path(tempfile.mkdtemp(prefix="omni-basic-target-abis-", dir=os.environ.get("OMNI_BASIC_GAIN_SCRATCH_ROOT")))
        cls.retain_native = True; cls.addClassCleanup(cls.retire_native)
        for ordinal, name in enumerate(("build-basic-native-kernels.py", "build-basic-table-native-kernels.py", "build-basic-gain-native-kernels.py")):
            spec = importlib.util.spec_from_file_location("omni_target_temp_build_" + str(ordinal), ROOT / "scripts" / name)
            builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
            builder.build(cls.native)  # Explicit temp artifacts ONLY, not installed ABIs.
        cls.retain_native = False

    def born_target(self, family):
        pager = self.pager("target-" + family)
        if family == "matrix":
            with patch.object(M.PackedAdaptiveBitLinear, "__init__", side_effect=AssertionError("old native16 initializer forbidden")):
                domain = F.BasicNativeDomain.native_linear_component(self.policy, pager,
                    (F.BasicMatrixDeclaration("projection", BasicOwnerLayout(2, 3, True), .125),), seed=701, kernel_directory=self.native)
            module = domain._nodes["projection"]
            operation, purpose, name = (lambda: module(torch.tensor([[1., -2., .5]]))), \
                "Basic CPU output native storage custody", "omni_basic_radix3_forward_f32"
            library = lambda: module._kernel
            owner = module
        elif family == "table":
            with patch.object(V.PackedTernaryTable, "__init__", side_effect=AssertionError("old native16 table initializer forbidden")):
                domain = F.BasicNativeDomain.native_table_component(self.policy, pager,
                    (BasicTableDeclaration("table", "column-codebook", 3, 2, .125),), seed=702, kernel_directory=self.native)
            module = domain._nodes["table"]; owner = module.table_owner
            operation, purpose, name = (lambda: module.scores(torch.tensor([[1., -2.]]))), \
                "Basic TABLE output native storage custody", "omni_basic_radix3_column_scores_f32"
            library = lambda: T._KERNELS[owner].library
        else:
            with patch.object(M.RMSNorm, "__init__", side_effect=AssertionError("old RMS initializer forbidden")):
                domain = F.BasicNativeDomain.native_gain_component(self.policy, pager,
                    (BasicRmsDeclaration("norm", 3),), seed=703, kernel_directory=self.native)
            module = domain._nodes["norm"]; owner = module.gain_owner
            operation, purpose, name = (lambda: module(torch.tensor([[1., -2., .5]]))), \
                "Basic gain output native storage custody", "omni_basic_radix3_rms_forward_f32"
            library = lambda: Q._KERNELS[owner].library
        self.domains.append(domain)
        return domain, owner, operation, purpose, name, library

    def test_actual_output_quota_cannot_substitute_matrix_table_gain_native_targets(self):
        reserve, records = self.policy.reserve_ram, []
        for family in ("matrix", "table", "gain"):
            domain, owner, operation, purpose, name, get_library = self.born_target(family)
            before = owner._canonical_state, owner._digests(), domain._rng_state()
            for mutation in ("export", "prototype", "errcheck"):
                with self.subTest(family=family, mutation=mutation):
                    changed, fake_calls = [], []
                    def fake(*_args): fake_calls.append(True); return 0
                    def callback(amount, label, *args, **kwargs):
                        lease = reserve(amount, label, *args, **kwargs)
                        if label == purpose and not changed:
                            library = get_library(); original = getattr(library, name)
                            changed.append((library, original, original.argtypes))
                            if mutation == "export": setattr(library, name, fake)
                            elif mutation == "prototype": original.argtypes = tuple(original.argtypes[:-1])
                            else: original.errcheck = lambda result, _function, _arguments: result
                        return lease
                    try:
                        with torch.no_grad(), patch.object(self.policy, "reserve_ram", side_effect=callback):
                            with self.assertRaises(RuntimeError): operation()
                        self.assertEqual(len(changed), 1); self.assertEqual(fake_calls, [])
                    finally:
                        for library, original, arguments in changed:
                            setattr(library, name, original)
                            original.argtypes = arguments
                            if mutation == "errcheck": del original.errcheck
                    # Restore ONLY the original verified FFI metadata, not a
                    # new baseline or learned-source/epoch rewrite. Drop the
                    # unreturned error graph before exact storage cleanup.
                    gc.collect(); owner.retry_cleanup()
                    self.assertIs(owner._canonical_state, before[0]); self.assertEqual(owner._digests(), before[1])
                    self.assertTrue(torch.equal(domain._rng_state(), before[2]))
                    self.assertIsNone(owner._active_source)
                    self.assertFalse(any(value.lease is not None for value in owner._outputs))
                    records.append({"family": family, "mutation": mutation, "fakeCalls": len(fake_calls)})
        print("BASIC_KERNEL_TARGET_GUARDS " + json.dumps({"cases": records, "abiSourcesChanged": False,
            "scope": "NEW callback target/prototype/error integrity only, no numericgreen rerun"}), flush=True)


if __name__ == "__main__": unittest.main()
