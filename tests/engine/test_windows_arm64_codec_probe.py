"""Inert package/cache fixtures. Never execute FFmpeg, a worker or a brain."""
import hashlib
import json
from pathlib import Path
import runpy
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fixture(root, machine=0xAA64):
    licenses = root / "licenses"
    licenses.mkdir()
    dos = bytearray(64); dos[:2] = b"MZ"; struct.pack_into("<I", dos, 60, 64)
    binary = bytes(dos) + struct.pack("<4sH", b"PE\0\0", machine)
    inputs = {"ffmpeg.exe": binary, "ffmpeg-source.tar.xz": b"corresponding source",
              "build-material.tar.gz": b"exact build configuration",
              "LICENSE-NOTICES.txt": b"reviewed notices", "x264-source.tar.gz": b"linked source"}

    def pin(name):
        return {"fileName": name, "sizeBytes": len(inputs[name]), "sha256": digest(inputs[name])}

    artifact = {"id": "reviewed-native-codec", "target": "win32-arm64", "binary": pin("ffmpeg.exe"),
                "correspondingSource": pin("ffmpeg-source.tar.xz"), "buildAndInstallMaterial": pin("build-material.tar.gz"),
                "licenseNotices": pin("LICENSE-NOTICES.txt"), "linkedLibraries": [{"source": pin("x264-source.tar.gz")}],
                "provenance": {"completeCorrespondingSourceReviewed": True, "allLinkedNonSystemLibrariesReviewed": True,
                               "distributionLicenseReviewed": True}}
    manifest = {"schemaVersion": 1, "component": "FFmpeg", "artifacts": [artifact], "unavailableTargets": []}
    policy = {"executable": {"bundled": False, "automaticProvisioning": {"status": "ready-pinned",
        "manifestFile": "ffmpeg-runtime-manifest.json", "manifestContentSha256": digest(encoded(manifest)),
        "executeDownloadedSetupScripts": False}}}
    (licenses / "ffmpeg-runtime-manifest.json").write_bytes(encoded(manifest))
    (licenses / "ffmpeg-runtime-policy.json").write_bytes(encoded(policy))
    artifact_digest = digest(encoded(artifact))
    bundle = root / ("reviewed-native-codec-" + artifact_digest)
    bundle.mkdir()
    for name, raw in inputs.items():
        (bundle / name).write_bytes(raw)
    (bundle / "receipt.json").write_bytes(encoded({"schemaVersion": 1, "artifactSha256": artifact_digest, "artifact": artifact}))
    return licenses, bundle, binary


class WindowsCodecProbeCases(unittest.TestCase):
    def inspection(self):
        return runpy.run_path(str(ROOT / "engine/windows_arm64_installed_codec_probe.py"))["stage_reviewed_codec"]

    def test_stages_only_exact_native_codec_after_all_source_bytes_are_verified(self):
        verify = self.inspection()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            licenses, bundle, binary = fixture(root)
            owned = root / "codec-scratch"; owned.mkdir()
            result = verify(licenses, bundle, owned)
            self.assertEqual(result["runtimeId"], "reviewed-native-codec")
            self.assertEqual(result["binarySha256"], digest(binary))
            self.assertEqual(Path(result["executable"]).read_bytes(), binary)
            self.assertEqual(list(owned.iterdir()), [owned / "ffmpeg.exe"])

    def test_rejects_missing_source_and_resealed_emulated_codec_before_creating_executable(self):
        verify = self.inspection()
        for machine, wrong_source, message in ((0xAA64, True, "payload"), (0x8664, False, "native PE")):
            with self.subTest(machine=machine), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                licenses, bundle, _binary = fixture(root, machine)
                if wrong_source:
                    (bundle / "x264-source.tar.gz").write_bytes(b"replaced source")
                owned = root / "codec-scratch"; owned.mkdir()
                with self.assertRaisesRegex(ValueError, message):
                    verify(licenses, bundle, owned)
                self.assertFalse((owned / "ffmpeg.exe").exists())
