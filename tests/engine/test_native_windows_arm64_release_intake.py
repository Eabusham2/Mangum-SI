"""Data-only archive intake fixtures. No workflow, package, compiler or executable."""
from hashlib import sha256
from pathlib import Path
import runpy
import stat
import tempfile
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/extract-native-windows-arm64-release.py"
EXPECTED = {
    "release/Omni AGI Studio-2.0.0-Windows-arm64.exe": b"fixture installer bytes",
    "release/Omni AGI Studio-2.0.0-Windows-arm64.zip": b"fixture portable bytes",
    "release/windows-package-smoke-arm64.json": b"{}",
    "review/windows-arm64-release-promotion.json": b"{}",
    "review/dependency-qualification.json": b"{}",
    "review/windows-arm64-candidate-resolved.lock": b"locked fixture",
}
APPROVAL = sha256(EXPECTED["review/windows-arm64-release-promotion.json"]).hexdigest()


class NativeReleaseIntakeCases(unittest.TestCase):
    def test_only_exact_members_can_leave_the_archive(self):
        extract = runpy.run_path(str(SCRIPT))["extract_bundle"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            incoming, staged = root / "incoming", root / "staged"
            incoming.mkdir()
            with zipfile.ZipFile(incoming / "omni-native-windows-arm64-promotion.zip", "w") as archive:
                for name, value in EXPECTED.items():
                    archive.writestr(name, value)
            with self.assertRaisesRegex(ValueError, "independent receipt SHA-256"):
                extract(incoming, staged, "Omni AGI Studio", "2.0.0", "0" * 64)
            self.assertFalse(staged.exists())
            extract(incoming, staged, "Omni AGI Studio", "2.0.0", APPROVAL)
            self.assertEqual({path.relative_to(staged).as_posix(): path.read_bytes() for path in staged.rglob("*") if path.is_file()},
                             EXPECTED)
            with self.assertRaisesRegex(ValueError, "fresh"):
                extract(incoming, staged, "Omni AGI Studio", "2.0.0", APPROVAL)

    def test_refuses_unexpected_or_linked_archive_entries_before_writing_payloads(self):
        extract = runpy.run_path(str(SCRIPT))["extract_bundle"]
        for hostile in ("foreign", "link", "duplicate"):
            with self.subTest(hostile=hostile), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                incoming, staged = root / "incoming", root / "staged"
                incoming.mkdir()
                with zipfile.ZipFile(incoming / "omni-native-windows-arm64-promotion.zip", "w") as archive:
                    for name, value in EXPECTED.items():
                        if hostile == "link" and name.endswith(".exe"):
                            info = zipfile.ZipInfo(name)
                            info.create_system = 3
                            info.external_attr = (stat.S_IFLNK | 0o777) << 16
                            archive.writestr(info, "not a regular file")
                        else:
                            archive.writestr(name, value)
                    if hostile == "foreign":
                        archive.writestr("../unapproved.txt", "not a release file")
                    if hostile == "duplicate":
                        archive.writestr("release/WINDOWS-PACKAGE-SMOKE-ARM64.JSON", "not the canonical name")
                with self.assertRaisesRegex(ValueError, "exact|regular"):
                    extract(incoming, staged, "Omni AGI Studio", "2.0.0", APPROVAL)
                self.assertFalse(staged.exists())
