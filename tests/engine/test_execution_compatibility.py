"""Runtime compatibility is strict; this suite constructs no neural owner."""
import copy
import ctypes
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from omni_core.execution_compatibility import capture_execution_compatibility, require_execution_compatibility, validate_execution_compatibility, _file_seal, _digest
from omni_core import execution_compatibility as COMPAT


def sealed(body):
    return {"declaration": body, "sha256": hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}


class ExecutionCompatibilityTests(unittest.TestCase):
    def test_frozen_artifact_identity_is_additive_and_unknown_layout_is_not_ignored(self):
        # Metadata injection tests only the seal join. The actual frozen-loader
        # helper has separate real-file/stdlib-frozen tests, not a fake grant.
        from omni_core import frozen_runtime_code as frozen
        artifact = {"format": "omni-frozen-runtime-code", "version": 1,
            "executable": {"bytes": 128, "sha256": "a" * 64},
            "pyz": {"bytes": 128, "sha256": "b" * 64, "offset": 16,
                "location": "embedded-executable", "path": "omni-engine"}}
        with patch.object(frozen, "capture_frozen_runtime_code", return_value=None):
            ordinary = capture_execution_compatibility("cpu")
            self.assertNotIn("frozenRuntimeCode", ordinary["declaration"])
        with patch.object(frozen, "capture_frozen_runtime_code", return_value=artifact):
            packaged = capture_execution_compatibility("cpu")
            self.assertEqual(packaged["declaration"]["frozenRuntimeCode"], artifact)
            self.assertNotEqual(packaged["sha256"], ordinary["sha256"])
        changed = copy.deepcopy(artifact); changed["pyz"]["sha256"] = "c" * 64
        with patch.object(frozen, "capture_frozen_runtime_code", return_value=changed):
            self.assertNotEqual(capture_execution_compatibility("cpu")["sha256"], packaged["sha256"])
        with patch.object(frozen, "capture_frozen_runtime_code", side_effect=ValueError("unknown frozen layout")):
            with self.assertRaisesRegex(ValueError, "unknown frozen layout"):
                capture_execution_compatibility("cpu")

    def test_current_cpu_hardware_kernel_build_and_threads_have_a_reproducible_seal(self):
        first = capture_execution_compatibility("cpu")
        self.assertEqual(first, capture_execution_compatibility("cpu"))
        self.assertIs(validate_execution_compatibility(first), first)
        self.assertIn("weighted_ternary.cpp", " ".join(first["declaration"]["kernels"]))
        self.assertIn("libraries", first["declaration"]["torch"])
        with patch("omni_core.execution_compatibility.capture_execution_compatibility", return_value=first):
            require_execution_compatibility(first, "cpu")
            for field in ("system", "torch", "kernels", "threads"):
                changed = copy.deepcopy(first["declaration"]); changed[field] = {"changed": True}
                with self.assertRaisesRegex(ValueError, "unsupported"):
                    require_execution_compatibility(sealed(changed), "cpu")

    def test_native_helper_dependencies_participate_in_ordinary_runtime_seal(self):
        # Test the metadata join independently of unrelated files changing.
        # This does not make a synthetic source digest execution authority.
        names = ("basic_brain_controls.py", "basic_native_factory.py", "native_projection_construction.py",
            "basic_media_learning.py", "basic_table_layout.py", "router_state_paging.py", "training_randomness.py",
            "cooperative_projection_plans.py", "best_work_prefix_cohorts.py", "standard_image_source_read.py",
            "ultra_native_kernel.py", "jsonl_span_runtime.py",
            "ultra_connections.py", "ultra_paged_connections.py", "ultra_working_continuation.py")
        with patch.object(COMPAT, "_digest", return_value="a" * 64):
            baseline = capture_execution_compatibility("cpu")
        for changed in names:
            self.assertIn(changed, baseline["declaration"]["kernels"])
            def source_digest(path):
                return "f" * 64 if Path(path).name == changed else "a" * 64
            with patch.object(COMPAT, "_digest", side_effect=source_digest):
                self.assertNotEqual(capture_execution_compatibility("cpu")["sha256"], baseline["sha256"], changed)

    def test_old_or_corrupted_frontier_does_not_guess_an_exact_runtime(self):
        with self.assertRaisesRegex(ValueError, "predates"):
            require_execution_compatibility(None, "cpu")
        with self.assertRaisesRegex(ValueError, "invalid"):
            validate_execution_compatibility({"declaration": {"format": "omni-exact-runtime-compatibility", "version": 1}, "sha256": "0" * 64})

    def test_complete_source_closure_fits_bounded_digest_cache_without_warm_scan_thrash(self):
        _file_seal.cache_clear()
        first = capture_execution_compatibility("cpu")
        before = _file_seal.cache_info()
        second = capture_execution_compatibility("cpu")
        after = _file_seal.cache_info()
        self.assertEqual(first, second)
        self.assertGreater(len(first["declaration"]["kernels"]), 96)
        self.assertEqual(after.misses, before.misses)
        self.assertGreater(after.hits, before.hits)
        self.assertLessEqual(after.currsize, 1024)

    def test_cached_source_digest_still_rejects_changed_bytes_and_stat_identity(self):
        with TemporaryDirectory(prefix="omni-source-seal-metadata-") as temporary:
            path = Path(temporary) / "source.py"
            path.write_bytes(b"first-source")
            first = _digest(path)
            before = _file_seal.cache_info()
            self.assertEqual(first, _digest(path))
            self.assertEqual(_file_seal.cache_info().hits, before.hits + 1)
            path.write_bytes(b"changed-source")
            self.assertEqual(_digest(path), hashlib.sha256(b"changed-source").hexdigest())
            self.assertNotEqual(first, _digest(path))

    def test_swap_between_stat_and_open_cannot_poison_cached_runtime_evidence(self):
        with TemporaryDirectory(prefix="omni-source-seal-swap-") as temporary:
            path, replacement = Path(temporary) / "source.py", Path(temporary) / "replacement.py"
            path.write_bytes(b"original")
            replacement.write_bytes(b"replaced")
            original_open = Path.open

            def swap(source, *args, **kwargs):
                if source == path: replacement.replace(path)
                return original_open(source, *args, **kwargs)

            with patch.object(Path, "open", swap):
                with self.assertRaisesRegex(ValueError, "source changed before hashing"):
                    _digest(path)
            self.assertEqual(_digest(path), hashlib.sha256(b"replaced").hexdigest())

    @unittest.skipUnless(sys.platform == "darwin", "real Darwin sysctl ABI unavailable")
    def test_native_hardware_read_matches_original_cli_and_never_caches_values(self):
        for key in ("hw.model", "machdep.cpu.brand_string", "hw.optional.arm64"):
            result = subprocess.run(["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True, timeout=2)
            expected = result.stdout.strip() if result.returncode == 0 else None
            self.assertEqual(COMPAT._darwin_hardware_value(key), expected)
        values = {b"hw.model": b"model-one\0"}
        def native(key, target, old_size, new_value, new_size):
            self.assertIsNone(new_value); self.assertEqual(new_size, 0)
            pointer = ctypes.cast(old_size, ctypes.POINTER(ctypes.c_size_t))
            raw = values[key]
            if target is not None: ctypes.memmove(target, raw, len(raw))
            pointer[0] = len(raw); return 0
        with patch.object(COMPAT, "_darwin_sysctl_function", return_value=native):
            self.assertEqual(COMPAT._darwin_hardware_value("hw.model"), "model-one")
            values[b"hw.model"] = b"model-two\0"
            self.assertEqual(COMPAT._darwin_hardware_value("hw.model"), "model-two")

    def test_native_hardware_unknown_errors_and_types_keep_cli_fallback(self):
        with patch.object(COMPAT, "_darwin_sysctl_function") as binding:
            self.assertIsNone(COMPAT._darwin_hardware_value("untrusted.arbitrary.key")); binding.assert_not_called()
        def broken(*_args): return -1
        with patch.object(COMPAT, "_darwin_sysctl_function", return_value=broken):
            self.assertIsNone(COMPAT._darwin_hardware_value("hw.model"))
        def denied(*_args): raise RuntimeError("inert native audit restriction")
        with patch.object(COMPAT, "_darwin_sysctl_function", return_value=denied):
            self.assertIsNone(COMPAT._darwin_hardware_value("hw.model"))
        def oversized(_key, _target, old_size, _new_value, _new_size):
            ctypes.cast(old_size, ctypes.POINTER(ctypes.c_size_t))[0] = 8192
            return 0
        with patch.object(COMPAT, "_darwin_sysctl_function", return_value=oversized):
            self.assertIsNone(COMPAT._darwin_hardware_value("hw.model"))
            self.assertIsNone(COMPAT._darwin_hardware_value("hw.optional.arm64"))
        with patch.object(COMPAT.sys, "platform", "darwin"), patch.object(COMPAT, "_darwin_hardware_value", return_value=None), \
                patch.object(COMPAT.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=" original-cli \n")) as cli:
            value = COMPAT._hardware(SimpleNamespace(type="cpu"))
            self.assertEqual([value[key] for key in ("hw.model", "machdep.cpu.brand_string", "hw.optional.arm64")], ["original-cli"] * 3)
            self.assertEqual(cli.call_count, 3)

    def test_unavailable_native_binding_keeps_ordinary_hardware_probe(self):
        COMPAT._darwin_sysctl_function.cache_clear()
        try:
            with patch.object(COMPAT.sys, "platform", "darwin"), \
                    patch.object(COMPAT.ctypes, "CDLL", side_effect=RuntimeError("inert library audit restriction")):
                self.assertIsNone(COMPAT._darwin_sysctl_function())
        finally:
            COMPAT._darwin_sysctl_function.cache_clear()


if __name__ == "__main__": unittest.main()
