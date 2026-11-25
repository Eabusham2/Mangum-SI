"""Stdlib-only custody tests for the stock Basic ABI3–6 build composer."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch


_PATH = Path(__file__).resolve().parents[2] / "scripts/build-basic-family-native-kernels.py"
_SPEC = importlib.util.spec_from_file_location("_test_basic_family_build", _PATH)
FAMILY = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(FAMILY)


class BasicFamilyBuilderCustodyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="test-omni-basic-family-stage-")
        self.addCleanup(temporary.cleanup)
        self.destination = Path(temporary.name) / "output"
        self.destination.mkdir()
        self.sentinel = self.destination / "separate-kernel-preserved.txt"
        self.sentinel.write_bytes(b"not a stock Basic artifact")
        self.previous = self.destination / "basic-manifest.json"
        self.previous.write_bytes(b"previous stage untouched until all checks finish")
        self.working = []
        self.bad_abi = None

    def fake_module(self, name):
        if name == "native_kernel_integrity.py":
            return types.SimpleNamespace(macho_payload=lambda _path, *, raw, library_name: {
                "architecture": "arm64", "sha256": FAMILY._sha(raw),
            })
        kernel = next(member for member in FAMILY._KERNELS if member.producer == name)

        def produce(directory):
            self.assertTrue(directory.is_dir())
            self.assertEqual(list(directory.iterdir()), [])
            self.assertFalse(directory.resolve().is_relative_to(FAMILY._ROOT))
            self.working.append(directory)
            library = kernel.stem + FAMILY._suffix()
            raw = f"compiled test bytes for ABI{kernel.abi}".encode()
            (directory / library).write_bytes(raw)
            (directory / kernel.manifest).write_text(json.dumps({
                "abi": kernel.abi, "file": library, "architecture": "arm64",
                "sourceSha256": FAMILY._sha((FAMILY._CORE / "kernels" / kernel.source).read_bytes()),
                "sha256": "0" * 64 if kernel.abi == self.bad_abi else FAMILY._sha(raw),
                "machoPayloadSha256": FAMILY._sha(raw),
            }), encoding="utf-8")
            (directory / "unrelated-producer-file.txt").write_bytes(b"never published")

        return types.SimpleNamespace(build=produce)

    def test_only_exact_family_pairs_publish_after_one_stock_probe(self):
        def probe(command, **options):
            self.assertEqual(len(self.working), 4)
            self.assertEqual(len({directory.parent for directory in self.working}), 1)
            arguments = json.loads(command[-1])
            self.assertEqual([Path(entry[0]) for entry in arguments], self.working)
            self.assertEqual([entry[2] for entry in arguments], [kernel.loader for kernel in FAMILY._KERNELS])
            self.assertIn("-I", command)
            self.assertEqual(options, {"check": True, "timeout": 30})
            self.assertEqual(self.previous.read_bytes(), b"previous stage untouched until all checks finish")

        with patch.object(FAMILY, "_module", side_effect=self.fake_module), \
                patch.object(FAMILY.subprocess, "run", side_effect=probe) as run:
            report = FAMILY.build(self.destination)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(set(report["artifacts"]), {"3", "4", "5", "6"})
        names = {name for kernel in FAMILY._KERNELS for name in (kernel.stem + FAMILY._suffix(), kernel.manifest)}
        self.assertEqual({path.name for path in self.destination.iterdir()}, names | {self.sentinel.name})
        self.assertEqual(self.sentinel.read_bytes(), b"not a stock Basic artifact")
        self.assertFalse(any(directory.exists() for directory in self.working))

    def test_mismatched_final_family_member_does_not_modify_existing_output(self):
        self.bad_abi = 6
        with patch.object(FAMILY, "_module", side_effect=self.fake_module), \
                patch.object(FAMILY.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "ABI6.*exact stock"):
                FAMILY.build(self.destination)
        run.assert_not_called()
        self.assertEqual(len(self.working), 4)
        self.assertEqual({path.name for path in self.destination.iterdir()}, {self.previous.name, self.sentinel.name})
        self.assertEqual(self.previous.read_bytes(), b"previous stage untouched until all checks finish")

    def test_bytes_changed_during_stock_probe_are_not_published(self):
        def change_one_file(*_args, **_kwargs):
            abi4 = FAMILY._KERNELS[1]
            (self.working[1] / (abi4.stem + FAMILY._suffix())).write_bytes(b"changed across real load boundary")

        with patch.object(FAMILY, "_module", side_effect=self.fake_module), \
                patch.object(FAMILY.subprocess, "run", side_effect=change_one_file):
            with self.assertRaisesRegex(ValueError, "changed across its stock loader probe"):
                FAMILY.build(self.destination)
        self.assertEqual({path.name for path in self.destination.iterdir()}, {self.previous.name, self.sentinel.name})

    def test_plain_staging_refuses_a_redirected_family_leaf_before_any_replacement(self):
        redirected = self.destination / (FAMILY._KERNELS[-1].stem + FAMILY._suffix())
        try:
            redirected.symlink_to(self.sentinel)
        except OSError:
            self.skipTest("platform does not permit temporary test symlinks")
        with patch.object(FAMILY, "_module", side_effect=self.fake_module), \
                patch.object(FAMILY.subprocess, "run"):
            with self.assertRaisesRegex(ValueError, "redirected output"):
                FAMILY.build(self.destination)
        self.assertTrue(redirected.is_symlink())
        self.assertEqual(self.sentinel.read_bytes(), b"not a stock Basic artifact")
        self.assertEqual(self.previous.read_bytes(), b"previous stage untouched until all checks finish")


if __name__ == "__main__":
    unittest.main()
