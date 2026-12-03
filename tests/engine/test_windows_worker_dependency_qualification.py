"""Metadata fixtures only: no network, installation, or Windows worker."""

import json
from pathlib import Path
import runpy
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "checks" / "qualify-windows-worker-dependencies.py"
PYTHON = (3, 11, 9)
X64_DIGEST = "a" * 64
ARM64_DIGEST = "b" * 64


def file(filename, digest=ARM64_DIGEST, *, requires_python=None, yanked=False):
    return dict(filename=filename, digests={"sha256": digest}, requires_python=requires_python, yanked=yanked)


class WindowsWorkerQualificationFixtures(unittest.TestCase):
    def qualify(self, pins, metadata):
        self.assertTrue(SCRIPT.is_file(), "Windows wheel metadata report is missing")
        return runpy.run_path(str(SCRIPT))["qualify"](pins, PYTHON, metadata.__getitem__)

    def test_target_tags_reject_yanked_wrong_abi_wrong_pin_and_wrong_python(self):
        arm64 = "example-1.0-cp310-abi3-win_arm64.whl"
        x64 = "example-1.0-cp311-cp311-win_amd64.whl"
        url = "https://pypi.org/pypi/example/1.0/json"
        report = self.qualify({"example": ("1.0", X64_DIGEST)}, {url: json.dumps({"urls": [
            file(arm64, requires_python=">=3.10"),
            file(x64, X64_DIGEST),
            file("example-1.0-cp311-cp311-win_arm64.whl", yanked=True),
            file("example-1.0-cp312-cp312-win_arm64.whl"),
            file("example-1.0-cp311-cp311t-win_arm64.whl"),
            file("example-1.0-py3-none-any.whl", requires_python=">=3.12"),
            file("example-1.1-cp311-cp311-win_arm64.whl"),
            file("example-1.0.tar.gz"),
        ]})})
        row = report["packages"]["example"]
        self.assertEqual(row["windowsArm64"], {"status": "wheel-listed", "wheelSha256": {arm64: ARM64_DIGEST}})
        self.assertEqual(row["windowsX64"], {"status": "wheel-listed", "wheelSha256": {x64: X64_DIGEST}})
        self.assertTrue(row["reviewedX64WheelListed"])
        self.assertFalse(report["nativeWorkerQualified"])

    def test_official_torch_index_local_version_is_not_the_public_version(self):
        x64 = "torch-2.10.0+cpu-cp311-cp311-win_amd64.whl"
        url = "https://download.pytorch.org/whl/cpu/torch/"
        html = (
            f'<a href="https://download-r2.pytorch.org/whl/cpu/{x64.replace("+", "%2B")}#sha256={X64_DIGEST}">{x64}</a>'
            f'<a href="torch-2.10.0-cp311-cp311-win_arm64.whl#sha256={ARM64_DIGEST}">wrong build</a>'
            f'<a href="torch-2.10.0%2Bcpu-cp311-cp311-win_arm64.whl#sha256={ARM64_DIGEST}" data-yanked="">yanked</a>'
        )
        row = self.qualify({"torch": ("2.10.0+cpu", X64_DIGEST)}, {url: html})["packages"]["torch"]
        self.assertTrue(row["reviewedX64WheelListed"])
        self.assertEqual(row["windowsArm64"], {"status": "no-compatible-wheel", "wheelSha256": {}})

    def test_universal_soundfile_wheel_does_not_prove_bundled_libsndfile(self):
        universal = "soundfile-0.13.1-py2.py3-none-any.whl"
        url = "https://pypi.org/pypi/soundfile/0.13.1/json"
        files = {"urls": [file(universal), file("soundfile-0.13.1-py2.py3-none-win_amd64.whl", X64_DIGEST)]}
        row = self.qualify({"soundfile": ("0.13.1", X64_DIGEST)}, {url: json.dumps(files)})["packages"]["soundfile"]
        self.assertTrue(row["reviewedX64WheelListed"])
        self.assertEqual(row["windowsX64"]["status"], "wheel-listed")
        self.assertEqual(row["windowsArm64"]["status"], "no-platform-wheel-with-libsndfile")
        self.assertEqual(row["windowsArm64"]["wheelSha256"], {universal: ARM64_DIGEST})

    def test_unusable_upstream_metadata_is_not_treated_as_missing_wheels(self):
        url = "https://pypi.org/pypi/example/1.0/json"
        for metadata in ({}, {url: "this is not JSON"}, {url: '{"urls": {}}'},
                         {url: json.dumps({"urls": [file("example-1.0-py3-none-any.whl", "broken digest")]})}):
            with self.subTest(metadata=metadata):
                report = self.qualify({"example": ("1.0", X64_DIGEST)}, metadata)
                self.assertFalse(report["metadataComplete"])
                row = report["packages"]["example"]
                self.assertEqual(row["windowsX64"]["status"], "index-error")
                self.assertEqual(row["windowsArm64"]["status"], "index-error")


if __name__ == "__main__":
    unittest.main()
