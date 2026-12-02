"""Copy the approved data-only artifact members; never extract arbitrary names."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
import zipfile


def extract_bundle(incoming, destination, product, version, approval_pin):
    incoming, destination = Path(incoming), Path(destination)
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,79}", product)
            or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
            or not re.fullmatch(r"[a-f0-9]{64}", approval_pin)):
        raise ValueError("Expected canonical names from the tagged application metadata.")
    if destination.exists() or destination.is_symlink():
        raise ValueError("Native intake requires a fresh staging directory.")
    incoming = incoming.resolve(strict=True)
    archives = list(incoming.iterdir())
    if (len(archives) != 1 or archives[0].suffix.lower() != ".zip" or
            not stat.S_ISREG(archives[0].lstat().st_mode) or not 0 < archives[0].stat().st_size < 4 * 1024 ** 3 + 262144):
        raise ValueError("Expected exactly one bounded raw GitHub artifact ZIP.")
    approval = "review/windows-arm64-release-promotion.json"
    limits = {"release/" + product + "-" + version + "-Windows-arm64." + suffix: 2 ** 31 - 1 for suffix in ("exe", "zip")}
    limits.update({"release/windows-package-smoke-arm64.json": 1024 * 1024, approval: 65536,
                   "review/dependency-qualification.json": 65536, "review/windows-arm64-candidate-resolved.lock": 65536})
    with archives[0].open("rb") as raw:
        # Bound central-directory allocation before ZipFile loads all records.
        end = zipfile._EndRecData(raw)
        if not end or end[zipfile._ECD_ENTRIES_TOTAL] != len(limits) or end[zipfile._ECD_SIZE] > 16384:
            raise ValueError("Native artifact ZIP must contain the exact six approved files.")
        with zipfile.ZipFile(raw) as archive:
            entries = archive.infolist()
            if len(entries) != len(limits) or {entry.filename for entry in entries} != limits.keys():
                raise ValueError("Native artifact ZIP differs from its exact file list.")
            for entry in entries:
                if (entry.orig_filename != entry.filename or entry.is_dir() or entry.flag_bits & 1
                        or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or not 0 < entry.file_size <= limits[entry.filename]):
                    raise ValueError("Native artifact ZIP requires bounded regular files.")
            with archive.open(approval) as receipt:
                approved = sha256(receipt.read(limits[approval] + 1)).hexdigest()
            if approved != approval_pin:
                raise ValueError("The artifact approval does not match the independent receipt SHA-256.")
            destination.mkdir(mode=0o700)
            for folder in ("release", "review"):
                (destination / folder).mkdir(mode=0o700)
            for entry in entries:
                # Only fixed paths admitted above are ever passed to open.
                with archive.open(entry) as source, (destination / entry.filename).open("xb") as target:
                    remaining = entry.file_size
                    while remaining:
                        block = source.read(min(1024 * 1024, remaining))
                        if not block:
                            raise ValueError("Native artifact member was truncated.")
                        target.write(block)
                        remaining -= len(block)
                    if source.read(1):
                        raise ValueError("Native artifact member exceeded its declared size.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incoming", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--approval-sha256", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{64}", args.approval_sha256):
        parser.error("The native approval needs an independent SHA-256.")
    metadata = json.loads(Path("package.json").read_text(encoding="utf-8"))
    extract_bundle(args.incoming, args.destination, metadata["build"]["productName"], metadata["version"], args.approval_sha256)
