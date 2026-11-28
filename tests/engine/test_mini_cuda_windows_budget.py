"""Compile-time native admission checks; never opens DXGI or a CUDA context."""

from pathlib import Path
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[2]


class MiniCudaWindowsBudgetPolicy(unittest.TestCase):
    def test_exact_node_budget_and_growth_rejection(self):
        compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if compiler is None:
            self.skipTest("a host C++17 compiler is required for the native policy fixture")
        result = subprocess.run([compiler, "-std=c++17", "-fsyntax-only",
            "-I" + str(ROOT / "engine/omni_core/kernels"), str(ROOT / "tests/fixtures/miniCudaWindowsBudgetPolicy.cpp")],
            capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
