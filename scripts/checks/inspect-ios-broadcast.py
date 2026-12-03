"""Read the fixed ReplayKit members of an IPA, without extracting or running it."""

import argparse
import json
from pathlib import Path
import plistlib
import re
import stat
import sys
import zipfile


APP = "Payload/Omni AGI Companion.app"
EXTENSION = APP + "/PlugIns/OmniScreenBroadcast.appex"
MACH_O = {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"}


def inspect_ios_broadcast(path):
    path = Path(path)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size < 2 ** 31:
        raise ValueError("expected a bounded regular IPA")
    with path.open("rb") as raw:
        end = zipfile._EndRecData(raw)
        if not end or end[zipfile._ECD_ENTRIES_TOTAL] > 50_000 or end[zipfile._ECD_SIZE] > 16 * 1024 ** 2:
            raise ValueError("IPA directory is missing or exceeds its admitted extent")
        with zipfile.ZipFile(raw) as archive:
            entries = archive.infolist()

            def member(name, minimum, maximum):
                matches = [entry for entry in entries if entry.filename.casefold() == name.casefold()]
                if len(matches) != 1:
                    raise ValueError("missing or ambiguous broadcast bundle member: " + name)
                entry = matches[0]
                if (entry.filename != name or entry.orig_filename != name or entry.is_dir() or entry.flag_bits & 1
                        or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                        or not minimum <= entry.file_size <= maximum):
                    raise ValueError("invalid broadcast bundle member: " + name)
                return entry

            def plist_at(name):
                with archive.open(member(name, 1, 1024 * 1024)) as source:
                    value = plistlib.loads(source.read(1024 * 1024 + 1))
                if type(value) is not dict:
                    raise ValueError("invalid broadcast plist dictionary")
                return value

            app = plist_at(APP + "/Info.plist")
            extension = plist_at(EXTENSION + "/Info.plist")
            bundle = app.get("CFBundleIdentifier")
            if type(bundle) is not str or not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", bundle) or len(bundle) > 200:
                raise ValueError("invalid companion bundle identifier")
            extension_id = bundle + ".screenbroadcast"
            group = "group." + extension_id
            replaykit = extension.get("NSExtension")
            if (extension.get("CFBundleIdentifier") != extension_id or app.get("OmniBroadcastAppGroup") != group
                    or extension.get("OmniBroadcastAppGroup") != group or type(replaykit) is not dict
                    or replaykit.get("NSExtensionPointIdentifier") != "com.apple.broadcast-services-upload"
                    or replaykit.get("NSExtensionPrincipalClass") != "OmniScreenBroadcast.SampleHandler"
                    or replaykit.get("RPBroadcastProcessMode") != "RPBroadcastProcessModeSampleBuffer"
                    or extension.get("CFBundleExecutable") != "OmniScreenBroadcast"):
                raise ValueError("broadcast identity, shared app group, or ReplayKit handler differs")
            with archive.open(member(EXTENSION + "/OmniScreenBroadcast", 32, 256 * 1024 ** 2)) as executable:
                if executable.read(4) not in MACH_O:
                    raise ValueError("broadcast executable has no Mach-O header")
    return {"format": "omni-ios-broadcast-package", "version": 1, "hostBundleId": bundle,
            "extensionBundleId": extension_id, "appGroup": group, "embedded": True, "signedDeviceTested": False}


def verify_signed_broadcast_entitlements(package, host_path, extension_path, expected_team):
    """Compare actual signature entitlements from the two staged bundles."""
    if not re.fullmatch(r"[A-Z0-9]{10}", expected_team or ""):
        raise ValueError("signed broadcast entitlements need the requested Apple team ID")
    limit = 1024 * 1024

    def read(path, bundle):
        path = Path(path)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("signed broadcast entitlements are missing or not a bounded regular plist")
        with path.open("rb") as handle:
            data = handle.read(limit + 1)
        if len(data) != info.st_size:
            raise ValueError("signed broadcast entitlement evidence changed")
        row = plistlib.loads(data)
        if (type(row) is not dict or row.get("com.apple.developer.team-identifier") != expected_team
                or row.get("com.apple.security.application-groups") != [package["appGroup"]]):
            raise ValueError("signed broadcast entitlements must use the requested team and exactly the ReplayKit App Group")
        identifier = row.get("application-identifier")
        prefix, separator, actual_bundle = identifier.partition(".") if type(identifier) is str else ("", "", "")
        if not separator or not re.fullmatch(r"[A-Z0-9]{10}", prefix) or actual_bundle != bundle:
            raise ValueError("signed broadcast entitlements belong to a different bundle")
        return prefix

    if read(host_path, package["hostBundleId"]) != read(extension_path, package["extensionBundleId"]):
        raise ValueError("signed app and broadcast entitlements use different App ID prefixes")
    return {**package, "signedAppGroupVerified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ipa", type=Path)
    parser.add_argument("--signed-team")
    parser.add_argument("--host-entitlements", type=Path)
    parser.add_argument("--extension-entitlements", type=Path)
    args = parser.parse_args()
    signed = (args.signed_team, args.host_entitlements, args.extension_entitlements)
    if any(item is not None for item in signed) and not all(item is not None for item in signed):
        parser.error("signed evidence needs its requested team and both staged entitlement plists")
    try:
        result = inspect_ios_broadcast(args.ipa)
        if args.signed_team is not None:
            result = verify_signed_broadcast_entitlements(result, args.host_entitlements, args.extension_entitlements, args.signed_team)
        print(json.dumps(result, separators=(",", ":")))
    except (OSError, ValueError, zipfile.BadZipFile, plistlib.InvalidFileException) as error:
        sys.exit(f"iOS broadcast package check failed: {error}")
