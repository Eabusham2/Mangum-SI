#!/usr/bin/env python3
"""Compare exact Windows CPU worker pins against official wheel metadata only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import runpy
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import urlopen

from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import InvalidWheelFilename, parse_wheel_filename
from packaging.version import Version


TORCH_INDEX = "https://download.pytorch.org/whl/cpu/torch/"
PLATFORMS = {"windowsX64": "win_amd64", "windowsArm64": "win_arm64"}
METADATA_LIMIT = 2_000_000


class TorchIndex(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "a" and attributes.get("href"):
            link = urlsplit(attributes["href"])
            filename = unquote(PurePosixPath(link.path).name)
            if filename.endswith(".whl"):
                digest = parse_qs(link.fragment).get("sha256", [None])[0]
                self.files.append((filename, digest, attributes.get("data-requires-python"), "data-yanked" in attributes))


def fetch_metadata(url):
    # Never fetch wheel links: this report reads only the two index formats.
    with urlopen(url, timeout=8) as response:
        payload = response.read(METADATA_LIMIT + 1)
    if len(payload) > METADATA_LIMIT:
        raise ValueError("Index response exceeded the metadata size limit")
    return payload.decode("utf-8")


def wheel_metadata(source, payload):
    if source == TORCH_INDEX:
        index = TorchIndex()
        index.feed(payload)
        index.close()
        if not index.files:
            raise ValueError("Official PyTorch index contained no wheel entries")
        return index.files

    files = json.loads(payload)["urls"]
    if not isinstance(files, list):
        raise ValueError("PyPI release response did not contain a file list")
    return [(entry["filename"], entry["digests"]["sha256"], entry.get("requires_python"), entry["yanked"])
            for entry in files]


def qualify(pins, python_version, get_metadata=fetch_metadata):
    """Return metadata evidence, without downloading, installing, or validating wheels."""
    version = ".".join(map(str, python_version))
    minor = python_version[:2]
    abi = f"cp{minor[0]}{minor[1]}"
    tags_by_target = {
        target: set(cpython_tags(minor, abis=[abi], platforms=[platform])) |
                set(compatible_tags(minor, interpreter=abi, platforms=[platform]))
        for target, platform in PLATFORMS.items()
    }

    def inspect(name):
        exact, lock_digest = pins[name]
        source = TORCH_INDEX if name == "torch" else f"https://pypi.org/pypi/{name}/{exact}/json"
        row = {"version": exact, "metadataSource": source, "reviewedX64WheelListed": False}
        wheels = {target: {} for target in PLATFORMS}
        platform_wheels = set()
        try:
            pinned_release = Version(exact)
            for filename, digest, requires_python, yanked in wheel_metadata(source, get_metadata(source)):
                if not isinstance(filename, str):
                    raise ValueError("Index file name was not a string")
                if yanked or not filename.endswith(".whl"):
                    continue
                try:
                    package, release, _, tags = parse_wheel_filename(filename)
                except InvalidWheelFilename:
                    continue
                if package != name or release != pinned_release:
                    continue
                if requires_python and not SpecifierSet(requires_python).contains(version):
                    continue
                for target, platform in PLATFORMS.items():
                    compatible = tags & tags_by_target[target]
                    if not compatible:
                        continue
                    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise ValueError(f"No valid published SHA-256 for {filename}")
                    wheels[target][filename] = digest
                    if any(tag.platform == platform for tag in compatible):
                        platform_wheels.add(target)
        except (KeyError, OSError, TypeError, ValueError) as error:
            row["metadataError"] = str(error)
            for target in PLATFORMS:
                row[target] = {"status": "index-error", "wheelSha256": {}}
            return row

        row["reviewedX64WheelListed"] = lock_digest in wheels["windowsX64"].values()
        for target, listed in wheels.items():
            status = "wheel-listed" if listed else "no-compatible-wheel"
            # The universal wrapper delegates to a system libsndfile. A clean,
            # self-contained worker cannot count it as the platform wheel.
            if name == "soundfile" and listed and target not in platform_wheels:
                status = "no-platform-wheel-with-libsndfile"
            row[target] = {"status": status, "wheelSha256": dict(sorted(listed.items()))}
        return row

    names = sorted(pins)
    with ThreadPoolExecutor(max_workers=6) as pool:
        packages = dict(zip(names, pool.map(inspect, names)))
    return {"scope": "published-wheel-metadata-only", "python": version, "nativeWorkerQualified": False,
            "metadataComplete": all("metadataError" not in row for row in packages.values()), "packages": packages}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    installer = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "install-engine-lock.py"))
    target = "windows-x86_64"
    path = installer["lock_path"](target)
    versions = installer["parse_lock"](path)
    hashes = {installer["canonical_name"](match["name"]): match["hash"]
              for line in path.read_text(encoding="utf-8").splitlines()
              if (match := installer["LOCK_PATTERN"].fullmatch(line.strip()))}
    report = qualify({name: (version, hashes[name]) for name, version in versions.items()},
                     installer["TARGET_PYTHON_VERSIONS"][target])
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["metadataComplete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
