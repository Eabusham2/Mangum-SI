"""Signed iOS entitlement policy with synthetic plists and no codesign/build."""

import importlib.util
import json
from pathlib import Path
import plistlib
import subprocess
import sys
import tempfile
import unittest
import zipfile


path = Path(__file__).resolve().parents[2] / "scripts/checks/inspect-ios-broadcast.py"
spec = importlib.util.spec_from_file_location("_ios_broadcast_inspector", path)
inspector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspector)


class BroadcastEntitlementsTests(unittest.TestCase):
    def test_both_bundle_entitlements_must_match_the_archive_and_requested_team(self):
        team = "ABCDE12345"
        package = {"hostBundleId": "ai.omniagi.fixture", "extensionBundleId": "ai.omniagi.fixture.screenbroadcast",
            "appGroup": "group.ai.omniagi.fixture.screenbroadcast", "signedDeviceTested": False}
        def value(bundle):
            return {"application-identifier": team + "." + bundle, "com.apple.developer.team-identifier": team,
                "com.apple.security.application-groups": [package["appGroup"]]}
        app, extension = value(package["hostBundleId"]), value(package["extensionBundleId"])
        with tempfile.TemporaryDirectory() as directory:
            host = Path(directory) / "host.plist"
            broadcast = Path(directory) / "broadcast.plist"
            host.write_bytes(plistlib.dumps(app))
            broadcast.write_bytes(plistlib.dumps(extension, fmt=plistlib.FMT_BINARY))
            result = inspector.verify_signed_broadcast_entitlements(package, host, broadcast, team)
            self.assertTrue(result["signedAppGroupVerified"])
            self.assertFalse(result["signedDeviceTested"])
            self.assertNotIn(team, repr(result))
            for changes in (
                {"com.apple.security.application-groups": []},
                {"com.apple.security.application-groups": [package["appGroup"], "group.unexpected"]},
                {"com.apple.developer.team-identifier": "OTHER12345"},
                {"application-identifier": team + "." + package["hostBundleId"]},
                {"application-identifier": "OTHER12345." + package["extensionBundleId"]},
            ):
                with self.subTest(changes=changes):
                    broadcast.write_bytes(plistlib.dumps({**extension, **changes}))
                    with self.assertRaisesRegex(ValueError, "signed|entitlement"):
                        inspector.verify_signed_broadcast_entitlements(package, host, broadcast, team)
            broadcast.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "entitlement"):
                inspector.verify_signed_broadcast_entitlements(package, host, broadcast, team)

    def test_offline_cli_keeps_signed_group_evidence_separate_from_device_testing(self):
        team, bundle = "ABCDE12345", "ai.omniagi.fixture"
        extension_id = bundle + ".screenbroadcast"
        group = "group." + extension_id
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ipa = root / "fixture.ipa"
            with zipfile.ZipFile(ipa, "w") as archive:
                archive.writestr(inspector.APP + "/Info.plist",
                    plistlib.dumps({"CFBundleIdentifier": bundle, "OmniBroadcastAppGroup": group}, fmt=plistlib.FMT_BINARY))
                archive.writestr(inspector.EXTENSION + "/Info.plist", plistlib.dumps({
                    "CFBundleIdentifier": extension_id, "CFBundleExecutable": "OmniScreenBroadcast",
                    "OmniBroadcastAppGroup": group, "NSExtension": {
                        "NSExtensionPointIdentifier": "com.apple.broadcast-services-upload",
                        "NSExtensionPrincipalClass": "OmniScreenBroadcast.SampleHandler",
                        "RPBroadcastProcessMode": "RPBroadcastProcessModeSampleBuffer"}}, fmt=plistlib.FMT_BINARY))
                archive.writestr(inspector.EXTENSION + "/OmniScreenBroadcast", bytes.fromhex("cffaedfe") + bytes(28))
            host, broadcast = root / "app.plist", root / "extension.plist"
            for output, identifier in ((host, bundle), (broadcast, extension_id)):
                output.write_bytes(plistlib.dumps({"application-identifier": team + "." + identifier,
                    "com.apple.developer.team-identifier": team, "com.apple.security.application-groups": [group]}))
            command = [sys.executable, "-I", str(path), str(ipa)]
            unsigned = json.loads(subprocess.check_output(command, timeout=3))
            self.assertNotIn("signedAppGroupVerified", unsigned)
            signed = json.loads(subprocess.check_output([*command, "--signed-team", team,
                "--host-entitlements", str(host), "--extension-entitlements", str(broadcast)], timeout=3))
            self.assertEqual(signed, {**unsigned, "signedAppGroupVerified": True})
            self.assertFalse(signed["signedDeviceTested"])
