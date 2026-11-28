"""Native candidate boundary fixtures; no installs, compilation, or brain."""

from pathlib import Path
from hashlib import sha256
import json
import runpy
import struct
import sys
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "build-windows-arm64-dependency-candidate.py"
FREEZE_SCRIPT = ROOT / "scripts" / "build-windows-arm64-frozen-candidate.py"
WHEEL = "pyarrow-26.0.1-cp311-cp311-win_arm64.whl"


def pe(machine):
    dos = bytearray(64)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 64)
    return bytes(dos) + struct.pack("<4sH", b"PE\0\0", machine)


class WindowsArm64SourceCandidateTests(unittest.TestCase):
    def candidate(self):
        self.assertTrue(SCRIPT.is_file(), "Native dependency candidate builder is missing")
        return runpy.run_path(str(SCRIPT))

    def test_official_runtime_candidates_keep_the_same_package_closure(self):
        script = self.candidate()
        runtime, build = script["candidate_pins"]()
        self.assertEqual(len(runtime), 32)
        self.assertNotIn("pyarrow", runtime)  # only built from the sealed ASF source
        self.assertEqual(runtime["torch"][0], "2.10.0+cpu")
        self.assertEqual(runtime["numpy"][0], "2.4.6")
        self.assertEqual(runtime["soundfile"][0], "0.14.0")
        self.assertEqual(build["cmake"][0], "4.1.2")
        self.assertEqual(build["numpy"], runtime["numpy"])
        self.assertNotIn("torch", build)

    def test_bundled_arrow_wheel_content_must_be_native_even_when_tags_claim_native(self):
        verify = self.candidate()["verify_arrow_wheel"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / WHEEL

            def write(machine, bundle_parquet):
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr("pyarrow/lib.cp311-win_arm64.pyd", pe(machine))
                    archive.writestr("pyarrow/_parquet.cp311-win_arm64.pyd", pe(0xAA64))
                    archive.writestr("pyarrow/arrow.dll", pe(0xAA64))
                    if bundle_parquet:
                        archive.writestr("pyarrow/parquet.dll", pe(0xAA64))
                    archive.writestr("pyarrow-26.0.1.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: cp311-cp311-win_arm64\n")

            write(0x8664, True)
            with self.assertRaisesRegex(ValueError, "not an ARM64 PE"):
                verify(wheel)
            write(0xAA64, False)
            with self.assertRaisesRegex(ValueError, "required Arrow/Parquet"):
                verify(wheel)
            write(0xAA64, True)
            self.assertRegex(verify(wheel), r"^[0-9a-f]{64}$")

    def test_source_checksum_is_checked_before_unpacking(self):
        extract = self.candidate()["extract_source"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "unreviewed.tar.gz"
            archive.write_bytes(b"not the official tarball")
            output = root / "source"
            with self.assertRaisesRegex(ValueError, "Apache Arrow source SHA-512 mismatch"):
                extract(archive, output)
            self.assertFalse(output.exists())

    def test_preflight_names_missing_wheel_before_expensive_native_work(self):
        require = self.candidate()["require_wheelhouse"]
        pins = {"torch": ("2.10.0+cpu", sha256(b"expected bytes").hexdigest())}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / "torch-2.10.0+cpu-cp311-cp311-win_arm64.whl"
            wheel.write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, r"torch==2\.10\.0\+cpu"):
                require(root, pins)
            wheel.write_bytes(b"expected bytes")
            require(root, pins)

    def test_build_only_yaml_wheel_cannot_hide_a_native_extension(self):
        script = self.candidate()
        self.assertIn("libcst", script["candidate_pins"]()[1])
        verify = script["verify_yaml_wheel"]
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "pyyaml-6.0.4-py3-none-any.whl"
            for has_extension in (True, False):
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr("yaml/__init__.py", b"")
                    archive.writestr("pyyaml-6.0.4.dist-info/WHEEL", "Root-Is-Purelib: true\nTag: py3-none-any\n")
                    if has_extension:
                        archive.writestr("yaml/_yaml.pyd", pe(0x8664))
                if has_extension:
                    with self.assertRaisesRegex(ValueError, "pure Python"):
                        verify(wheel)
                else:
                    self.assertRegex(verify(wheel), r"^[0-9a-f]{64}$")

    def test_frozen_worker_guard_refuses_a_git_checkout_even_with_a_matching_marker(self):
        self.assertTrue(FREEZE_SCRIPT.is_file(), "Native worker freeze entry point is missing")
        script = runpy.run_path(str(FREEZE_SCRIPT))
        verify = script["verify_scratch"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            root.mkdir()
            marker = {"format": "omni-windows-arm64-freeze-scratch", "dependencyReceiptSha256": "b" * 64}
            (root / script["SCRATCH_MARKER"]).write_text(json.dumps(marker), encoding="utf-8")
            verify(root, "b" * 64)
            with self.assertRaisesRegex(ValueError, "dependency receipt"):
                verify(root, "a" * 64)
            (root / ".git").mkdir()
            with self.assertRaisesRegex(ValueError, "not a Git checkout"):
                verify(root, "b" * 64)

    def test_frozen_worker_requires_arm64_worker_python_and_format_libraries(self):
        self.assertTrue(FREEZE_SCRIPT.is_file(), "Native worker freeze entry point is missing")
        verify = runpy.run_path(str(FREEZE_SCRIPT))["verify_frozen_binaries"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "_internal").mkdir()
            (root / "omni-engine.exe").write_bytes(pe(0xAA64))
            python = root / "_internal" / "python311.dll"
            python.write_bytes(pe(0x8664))
            with self.assertRaisesRegex(ValueError, "python311.dll is not an ARM64 PE"):
                verify(root)
            python.write_bytes(pe(0xAA64))
            with self.assertRaisesRegex(ValueError, "Missing required frozen worker binary.*pyarrow"):
                verify(root)
            for relative in ("pyarrow/lib.cp311-win_arm64.pyd", "pyarrow/_parquet.cp311-win_arm64.pyd",
                             "pyarrow/arrow.dll", "pyarrow/parquet.dll", "_soundfile_data/libsndfile_arm64.dll"):
                binary = root / "_internal" / relative
                binary.parent.mkdir(exist_ok=True)
                binary.write_bytes(pe(0xAA64))
            verify(root)

    @unittest.skipIf(sys.platform == "win32", "This case checks a non-Windows host")
    def test_non_windows_cannot_enter_the_build_path(self):
        with self.assertRaisesRegex(RuntimeError, "native Windows ARM64 CPython 3.11.9"):
            self.candidate()["require_native_host"]()


if __name__ == "__main__":
    unittest.main()
