#!/usr/bin/env python3
"""Publish selectable learning collections without staging a complete archive.

List only (the default; no writes or GitHub calls)::

    python3 scripts/publish-training-materials.py --source-root '/path/ai train'

Upload the short prefix selections first, then complete collections::

    python3 scripts/publish-training-materials.py --source-root '/path/ai train' \
      --staging '/path/outside-repository/training-upload' --upload --tier small --tier medium
    python3 scripts/publish-training-materials.py --source-root '/path/ai train' \
      --staging '/path/outside-repository/training-upload' --upload --tier large

The release starts as a draft. Only --publish makes it public. Completed tiers
are added to catalog.json after each archive; previous catalog snapshots and
dataset assets are immutable. Rerunning the same command resumes receipts and
verifies existing assets instead of uploading duplicate data. Incomplete archives
are deterministically replayed; compression work may be repeated, uploads are not.

--output-dir selects a local fixture/output sink instead of GitHub. Its output
retains every archive part and therefore needs space for the complete selection.
Neither mode imports a model, trains a brain, nor executes dataset contents.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import dataclasses
import datetime
import decimal
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterator
from urllib.parse import quote
import uuid
import zipfile
import zlib


REPOSITORY = "Eabusham2/Omni-AGI"
RELEASE_TAG = "training-materials-2026-10-25"
GIB = 1024 ** 3
MIB = 1024 ** 2
FORMAT = "omni-starter-material-catalog"
EXCLUDED = frozenset({".git", ".gitattributes", ".gitignore", ".cache", ".ds_store", "teachers", "tools", "__pycache__"})
SAMPLE_RECORDS = {"small": 1000, "medium": 10000}
TIERS = ("small", "medium", "large")
UNKNOWN_LICENSE = "User-provided training collection; original source/license not recorded"
CHUNK_BYTES = MIB
MAX_RECORD_BYTES = 64 * MIB
FIXED_ZIP_DATE = (2026, 10, 25, 0, 0, 0)


@dataclasses.dataclass(frozen=True)
class Collection:
    id: str
    path: str
    title: str
    license: str
    source_url: str
    description: str


COLLECTIONS = (
    Collection("train-00", "00.jsonl", "Pile Uncopyrighted · starter samples", "Other; see the original dataset card and component sources",
               "https://huggingface.co/datasets/monology/pile-uncopyrighted/tree/3be90335b66f24456a5d6659d9c8d208c0357119",
               "Selections from the local decoded Pile Uncopyrighted shard00, retaining its original record fields."),
    Collection("train-jsonl", "train.jsonl", "Training collection", UNKNOWN_LICENSE, "",
               "The selected train.jsonl learning collection, with its original record fields retained."),
    Collection("tinystories", "tinystories", "TinyStories", "CDLA-Sharing-1.0; original dataset card retained",
               "https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
               "Short synthetic stories from the local TinyStories collection."),
    Collection("python-edu", "python-edu", "Python-Edu",
               "ODC-By database; original source-code licenses and attribution fields retained; see dataset card",
               "https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus",
               "Educational Python records from the local SmolLM Python-Edu collection."),
    Collection("ultrachat-200k", "ultrachat_200k", "UltraChat 200k", "MIT; original dataset card retained",
               "https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a",
               "Synthetic conversation records from the local UltraChat 200k collection."),
    Collection("sample-10bt", "sample/10BT", "FineWeb-Edu 10BT", "ODC-By; original record attribution retained",
               "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT",
               "The selected FineWeb-Edu sample/10BT Parquet collection, retaining original record metadata."),
)
UNAVAILABLE_COLLECTIONS = {"python-edu": "The selected Python-Edu files contain repository/blob metadata, not source code or training text. They are excluded from learning bundles."}
TRAINABLE_COLLECTIONS = tuple(item for item in COLLECTIONS if item.id not in UNAVAILABLE_COLLECTIONS)


class PublishError(RuntimeError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    if path.is_symlink():
        raise PublishError(f"Refusing symbolic-link receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".receipt-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(canonical_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def safe_name(value: str) -> str:
    parsed = PurePosixPath(value)
    if not value or "\\" in value or "\x00" in value or parsed.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise PublishError(f"Unsafe archive member: {value!r}")
    return value


def file_snapshot(path: Path) -> dict[str, int]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise PublishError(f"Only regular source files are allowed: {path}")
    return {"bytes": info.st_size, "mtimeNs": info.st_mtime_ns, "ctimeNs": info.st_ctime_ns,
            "device": info.st_dev, "inode": info.st_ino}


@dataclasses.dataclass(frozen=True)
class SourceFile:
    path: Path
    name: str
    snapshot: dict[str, int]


def source_files(root: Path, collection: Collection) -> list[SourceFile]:
    selected = root / collection.path
    current = root
    for component in PurePosixPath(safe_name(collection.path)).parts:
        current = current / component
        if current.is_symlink():
            raise PublishError(f"Source collection contains a symbolic link: {current}")
    if not selected.exists():
        raise PublishError(f"Missing source collection: {selected}")
    found: list[Path] = []
    if selected.is_file():
        found.append(selected)
    else:
        for directory, directories, names in os.walk(selected, followlinks=False):
            directories[:] = sorted(name for name in directories if name.casefold() not in EXCLUDED)
            for name in directories:
                if (Path(directory) / name).is_symlink():
                    raise PublishError(f"Source contains a symbolic-link directory: {Path(directory) / name}")
            for name in sorted(names):
                if name.casefold() not in EXCLUDED:
                    found.append(Path(directory) / name)
    files = [SourceFile(path, safe_name(path.relative_to(root).as_posix()), file_snapshot(path)) for path in found]
    if not files:
        raise PublishError(f"Source collection contains no material: {selected}")
    return sorted(files, key=lambda item: item.name)


def json_scalar(value: Any) -> Any:
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, bytes):
        return {"encoding": "base64", "bytes": base64.b64encode(value).decode("ascii")}
    raise TypeError(f"Unsupported Parquet record field: {type(value).__name__}")


def ordered_record_files(files: list[SourceFile]) -> list[SourceFile]:
    def rank(source: SourceFile) -> tuple[int, str]:
        stem = source.path.stem.casefold()
        return (0 if "train" in stem else 2 if "test" in stem or "valid" in stem else 1, source.name)
    return sorted((source for source in files if source.path.suffix.casefold() in (".jsonl", ".parquet")), key=rank)


def prefix_records(files: list[SourceFile], limit: int) -> Iterator[tuple[SourceFile, bytes]]:
    remaining = limit
    candidates = ordered_record_files(files)
    if not candidates:
        raise PublishError("A prefix tier requires JSONL or Parquet training records.")
    for source in candidates:
        if file_snapshot(source.path) != source.snapshot:
            raise PublishError(f"Source changed before reading: {source.name}")
        if source.path.suffix.casefold() == ".jsonl":
            with source.path.open("rb") as handle:
                while remaining:
                    raw = handle.readline(MAX_RECORD_BYTES + 1)
                    if not raw:
                        break
                    if len(raw) > MAX_RECORD_BYTES:
                        raise PublishError(f"A record exceeds the {MAX_RECORD_BYTES}-byte sampling bound: {source.name}")
                    if not raw.strip():
                        continue
                    try:
                        json.loads(raw)
                    except (ValueError, UnicodeError) as error:
                        raise PublishError(f"Invalid JSONL record in {source.name}: {error}") from error
                    yield source, raw if raw.endswith(b"\n") else raw + b"\n"
                    remaining -= 1
        else:
            try:
                import pyarrow.parquet as parquet
            except ImportError as error:
                raise PublishError("Parquet prefix tiers require pyarrow; complete original-file tiers do not.") from error
            reader = parquet.ParquetFile(source.path)
            try:
                for batch in reader.iter_batches(batch_size=128, use_threads=False):
                    for row in batch.to_pylist():
                        raw = (json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                                          default=json_scalar) + "\n").encode("utf-8")
                        if len(raw) > MAX_RECORD_BYTES:
                            raise PublishError(f"A Parquet record exceeds the sampling bound: {source.name}")
                        yield source, raw
                        remaining -= 1
                        if remaining == 0:
                            break
                    if remaining == 0:
                        break
            finally:
                reader.close()
        if file_snapshot(source.path) != source.snapshot:
            raise PublishError(f"Source changed while reading: {source.name}")
        if remaining == 0:
            return


class Staging:
    """Only files created inside this explicit, marked staging area are removed."""
    def __init__(self, path: Path, repository: str, tag: str):
        self.path = path
        if path.is_symlink():
            raise PublishError("Staging must not be a symbolic link.")
        path.mkdir(parents=True, exist_ok=True)
        marker = path / "publisher.json"
        if marker.is_symlink():
            raise PublishError("Publisher ownership marker must not be a symbolic link.")
        if marker.exists():
            self.identity = json.loads(marker.read_text(encoding="utf-8"))
            if self.identity.get("format") != "omni-training-publisher" or self.identity.get("repository") != repository or self.identity.get("releaseTag") != tag:
                raise PublishError("Staging belongs to a different publisher/release.")
        else:
            if any(path.iterdir()):
                raise PublishError("Use an empty staging directory or a prior marked publisher directory.")
            self.identity = {"format": "omni-training-publisher", "version": 1, "owner": uuid.uuid4().hex,
                             "repository": repository, "releaseTag": tag}
            atomic_json(marker, self.identity)
        self.receipts = path / "receipts"
        if self.receipts.is_symlink():
            raise PublishError("Publisher receipts must not be a symbolic link.")
        self.receipts.mkdir(exist_ok=True)
        self.session: Path | None = None

    def new_session(self) -> Path:
        if self.session is None:
            self.session = Path(tempfile.mkdtemp(prefix="owned-parts-", dir=self.path))
            atomic_json(self.session / "owner.json", self.identity)
        return self.session

    def remove_acknowledged(self, path: Path) -> None:
        if self.session is None or path.parent != self.session or path.is_symlink() or not path.is_file():
            raise PublishError("Refusing to remove an unowned generated part.")
        path.unlink()

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        # flock releases on process death, so interrupted runs need no unsafe stale-lock deletion.
        lock_path = self.path / "publisher.lock"
        if lock_path.is_symlink():
            raise PublishError("Refusing a symbolic-link publisher lock.")
        with lock_path.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                if handle.read(1) == b"":
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    raise PublishError("Another publisher is using this staging directory.") from error
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as error:
                    raise PublishError("Another publisher is using this staging directory.") from error
            try:
                yield
            finally:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class LocalStore:
    def __init__(self, path: Path):
        if path.is_symlink():
            raise PublishError("Local output must not be a symbolic link.")
        path.mkdir(parents=True, exist_ok=True)
        self.path = path

    def verify(self, name: str, size: int, sha256: str) -> bool:
        path = self.path / name
        if not path.exists():
            return False
        if path.is_symlink() or not path.is_file() or digest_file(path) != (size, sha256):
            raise PublishError(f"Immutable output asset differs: {name}")
        return True

    def put(self, path: Path, name: str, size: int, sha256: str) -> None:
        if self.verify(name, size, sha256):
            return
        destination = self.path / name
        # Exclusive creation never overwrites an unrelated file in a fixture output folder.
        with path.open("rb") as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target, CHUNK_BYTES)
            target.flush()
            os.fsync(target.fileno())
        self.verify(name, size, sha256)

    def read_catalog(self) -> dict[str, Any] | None:
        path = self.path / "catalog.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def replace_catalog(self, path: Path) -> None:
        atomic_json(self.path / "catalog.json", json.loads(path.read_text(encoding="utf-8")))


class GitHubStore:
    def __init__(self, repository: str, tag: str, create_draft: bool = True):
        self.repository, self.tag = repository, tag
        self.release_id = 0
        self.assets: dict[str, Any] = {}
        release = self.find_release()
        if release is None:
            if not create_draft:
                raise PublishError(f"Release not found: {repository}@{tag}")
            try:
                self.run(["release", "create", tag, "--repo", repository, "--draft", "--title", "Optional learning materials",
                          "--notes", "Selectable learning data for Omni. Dataset cards and source metadata are retained in the bundles. Small and Medium contain prefix samples; Large contains the complete selected local collection. No model weights are included."])
            except subprocess.CalledProcessError:
                # Recover a draft accepted before a connection failure; do not create again.
                release = self.find_listed_release()
                if release is None:
                    raise
            else:
                release = self.find_listed_release()
            if release is None:
                raise PublishError("Draft creation returned without a visible exact-tag release. Retry lookup later; no second draft was created.")
        self.release_id = int(release["id"])
        self.refresh()

    def find_listed_release(self) -> dict[str, Any] | None:
        # GitHub's by-tag route can return 404 for an authenticated draft. The
        # releases list includes drafts and must be checked before creating one.
        pages = self.call_json(["api", f"repos/{self.repository}/releases?per_page=100", "--paginate", "--slurp"])
        matches = [release for page in pages for release in page if release.get("tag_name") == self.tag]
        if len(matches) > 1:
            raise PublishError(f"Multiple releases use the exact tag {self.tag}; no release was changed.")
        return matches[0] if matches else None

    def find_release(self) -> dict[str, Any] | None:
        try:
            release = self.call_json(["api", f"repos/{self.repository}/releases/tags/{self.tag}"])
        except subprocess.CalledProcessError as error:
            if not re.search(r"\b404\b", error.stderr or ""):
                raise
            return self.find_listed_release()
        if release.get("tag_name") != self.tag:
            raise PublishError("By-tag lookup returned a different release; no release was changed.")
        return release

    @staticmethod
    def run(arguments: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["gh", *arguments], check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    @classmethod
    def call_json(cls, arguments: list[str]) -> Any:
        return json.loads(cls.run(arguments).stdout)

    def refresh(self) -> None:
        pages = self.call_json(["api", f"repos/{self.repository}/releases/{self.release_id}/assets?per_page=100", "--paginate", "--slurp"])
        assets = [asset for page in pages for asset in page]
        self.assets = {asset["name"]: asset for asset in assets}
        if len(self.assets) != len(assets):
            raise PublishError("Release has duplicate asset names; resolve them before publishing.")

    def downloaded_digest(self, asset: dict[str, Any]) -> tuple[int, str]:
        digest = hashlib.sha256()
        size = 0
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(["gh", "api", f"repos/{self.repository}/releases/assets/{asset['id']}",
                                        "-H", "Accept: application/octet-stream"], stdout=subprocess.PIPE, stderr=errors)
            assert process.stdout is not None
            for chunk in iter(lambda: process.stdout.read(CHUNK_BYTES), b""):
                size += len(chunk)
                if size > int(asset["size"]):
                    process.kill()
                    process.wait()
                    raise PublishError(f"Asset response exceeded its advertised size: {asset['name']}")
                digest.update(chunk)
            if process.wait() != 0:
                raise PublishError(f"Unable to verify existing release asset: {asset['name']}")
        return size, digest.hexdigest()

    def verify(self, name: str, size: int, sha256: str) -> bool:
        asset = self.assets.get(name)
        if asset is None:
            return False
        if int(asset["size"]) != size or asset.get("state") != "uploaded":
            raise PublishError(f"Existing release asset is incomplete or differs: {name}")
        digest = asset.get("digest", "") or ""
        if digest.startswith("sha256:"):
            if digest[7:] != sha256:
                raise PublishError(f"Existing immutable release asset has a different hash: {name}")
        elif self.downloaded_digest(asset) != (size, sha256):
            raise PublishError(f"Existing immutable release asset has a different hash: {name}")
        return True

    def put(self, path: Path, name: str, size: int, sha256: str) -> None:
        if self.verify(name, size, sha256):
            return
        if path.name != name:
            raise PublishError("Upload basename must match its immutable asset name.")
        try:
            self.run(["release", "upload", self.tag, str(path), "--repo", self.repository])
        except subprocess.CalledProcessError:
            # A connection can fail after GitHub accepted the upload. Recover the same asset.
            self.refresh()
            if self.verify(name, size, sha256):
                return
            raise
        self.refresh()
        if not self.verify(name, size, sha256):
            raise PublishError(f"GitHub did not acknowledge the uploaded asset: {name}")

    def read_catalog(self) -> dict[str, Any] | None:
        asset = self.assets.get("catalog.json")
        if asset is None:
            return None
        if int(asset["size"]) > 8 * MIB:
            raise PublishError("Existing catalog is unexpectedly large.")
        result = self.run(["api", f"repos/{self.repository}/releases/assets/{asset['id']}", "-H", "Accept: application/octet-stream"])
        return json.loads(result.stdout)

    def replace_catalog(self, path: Path) -> None:
        size, sha256 = digest_file(path)
        existing = self.assets.get("catalog.json")
        if existing and int(existing["size"]) == size and existing.get("digest") == "sha256:" + sha256:
            return
        try:
            self.run(["release", "upload", self.tag, str(path), "--repo", self.repository, "--clobber"])
        except subprocess.CalledProcessError:
            self.refresh()
            if self.verify("catalog.json", size, sha256):
                return
            raise
        self.refresh()
        if not self.verify("catalog.json", size, sha256):
            raise PublishError("GitHub did not acknowledge catalog.json.")

    def publish(self) -> None:
        self.run(["release", "edit", self.tag, "--repo", self.repository, "--draft=false", "--latest=false"])


class SplitArchive(io.RawIOBase):
    """Nonseekable ZIP sink: one bounded part at a time, then acknowledged upload."""
    def __init__(self, staging: Staging, archive_name: str, part_bytes: int, reserve_bytes: int,
                 on_part: Callable[[Path, dict[str, Any]], None]):
        super().__init__()
        if not 1 <= part_bytes <= GIB:
            raise PublishError("Archive parts must be between 1 byte and 1 GiB.")
        self.staging, self.archive_name, self.part_bytes = staging, archive_name, part_bytes
        self.reserve_bytes, self.on_part = reserve_bytes, on_part
        self.total_bytes = 0
        self.total_hash = hashlib.sha256()
        self.parts: list[dict[str, Any]] = []
        self.part_file: Any = None
        self.part_path: Path | None = None
        self.part_size = 0
        self.part_hash = hashlib.sha256()
        self.failed = False

    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def tell(self) -> int:
        return self.total_bytes

    def _open_part(self) -> None:
        if shutil.disk_usage(self.staging.path).free < self.reserve_bytes + self.part_bytes:
            raise PublishError(f"Not enough staging space: free at least {self.reserve_bytes + self.part_bytes} bytes for the next bounded upload part.")
        name = f"{self.archive_name}.part{len(self.parts) + 1:05d}"
        self.part_path = self.staging.new_session() / name
        self.part_file = self.part_path.open("xb")
        self.part_size = 0
        self.part_hash = hashlib.sha256()

    def write(self, data: bytes) -> int:
        if self.failed or self.closed:
            raise PublishError("Cannot continue a failed or closed archive stream.")
        view = memoryview(data)
        original_length = len(view)
        try:
            while view:
                if self.part_file is None:
                    self._open_part()
                take = min(len(view), self.part_bytes - self.part_size)
                chunk = view[:take]
                if shutil.disk_usage(self.staging.path).free < self.reserve_bytes + take:
                    raise PublishError("Free staging disk space fell below the requested reserve; generated temporary part is retained.")
                self.part_file.write(chunk)
                self.part_hash.update(chunk)
                self.total_hash.update(chunk)
                self.part_size += take
                self.total_bytes += take
                view = view[take:]
                if self.part_size == self.part_bytes:
                    self._finish_part()
        except BaseException:
            self.failed = True
            raise
        return original_length

    def _finish_part(self) -> None:
        if self.part_file is None:
            return
        self.part_file.flush()
        os.fsync(self.part_file.fileno())
        self.part_file.close()
        self.part_file = None
        assert self.part_path is not None
        record = {"filename": self.part_path.name, "bytes": self.part_size, "sha256": self.part_hash.hexdigest()}
        self.on_part(self.part_path, record)
        self.parts.append(record)
        self.staging.remove_acknowledged(self.part_path)
        self.part_path = None

    def finish(self) -> None:
        if self.failed:
            raise PublishError("Archive failed; partial temporary data is retained.")
        self._finish_part()

    def close(self) -> None:
        # Never publish a partial archive from cleanup/finalizers.
        if self.part_file is not None:
            self.part_file.close()
            self.part_file = None
        super().close()


def zip_info(name: str) -> zipfile.ZipInfo:
    result = zipfile.ZipInfo(safe_name(name), FIXED_ZIP_DATE)
    result.compress_type = zipfile.ZIP_DEFLATED
    result._compresslevel = 9
    result.create_system = 3
    result.external_attr = (stat.S_IFREG | 0o644) << 16
    return result


def write_archive(archive: zipfile.ZipFile, files: list[SourceFile], collection: Collection, tier: str,
                  source_url: str) -> dict[str, Any]:
    file_records: list[dict[str, Any]] = []

    def add_bytes(name: str, chunks: Iterator[bytes]) -> None:
        sha256 = hashlib.sha256()
        size = 0
        with archive.open(zip_info(name), "w", force_zip64=True) as target:
            for chunk in chunks:
                target.write(chunk)
                size += len(chunk)
                sha256.update(chunk)
        file_records.append({"path": name, "bytes": size, "sha256": sha256.hexdigest()})

    def add_original(source: SourceFile) -> None:
        if file_snapshot(source.path) != source.snapshot:
            raise PublishError(f"Source changed before archiving: {source.name}")
        with source.path.open("rb") as handle:
            add_bytes(source.name, iter(lambda: handle.read(CHUNK_BYTES), b""))
        if file_snapshot(source.path) != source.snapshot:
            raise PublishError(f"Source changed during archiving: {source.name}")

    sampled_rows = 0
    sampled_sources: dict[str, int] = {}
    if tier == "large":
        for source in files:
            add_original(source)
    else:
        def sampled_chunks() -> Iterator[bytes]:
            nonlocal sampled_rows
            for source, raw in prefix_records(files, SAMPLE_RECORDS[tier]):
                sampled_rows += 1
                sampled_sources[source.name] = sampled_sources.get(source.name, 0) + 1
                yield raw
        add_bytes(f"{collection.id}/samples/{tier}.jsonl", sampled_chunks())
        if sampled_rows == 0:
            raise PublishError(f"No training records were found in {collection.id}.")
        # Copy original cards and licence notices verbatim into every independently usable tier.
        for source in files:
            name = source.path.name.casefold()
            if name.startswith(("readme", "licen", "copying", "notice", "attribution")):
                add_original(source)
    provenance = {"format": "omni-learning-material-source", "version": 1, "collection": collection.id,
                  "sourceUrl": source_url, "license": collection.license, "tier": tier,
                  "selection": "complete-local-collection" if tier == "large" else "deterministic-prefix-records",
                  "sampleRecords": sampled_rows if tier != "large" else None,
                  "sampledSourceRecords": sampled_sources, "files": list(file_records),
                  "notes": "Large preserves the complete selected local files, not necessarily the complete upstream dataset. Prefix samples are not randomized or quality-ranked. Original data is never executed. Sizes are storage requirements, not model memory or learning-duration estimates."}
    add_bytes(f"{collection.id}/OMNI-SOURCE.json", iter([canonical_bytes(provenance)]))
    return {"files": file_records, "expandedBytes": sum(item["bytes"] for item in file_records),
            "fileCount": len(file_records), "sampleRecords": sampled_rows}


def release_base(repository: str, tag: str) -> str:
    return f"https://github.com/{repository}/releases/download/{quote(tag, safe='')}/"


def material_header(collection: Collection, repository: str, tag: str) -> dict[str, Any]:
    return {"id": collection.id, "title": collection.title, "description": collection.description,
            "modalities": ["text"], "license": collection.license,
            "sourceUrl": collection.source_url or f"https://github.com/{repository}/releases/tag/{quote(tag, safe='')}",
            "storageNote": "Select one size per collection. Small and Medium are prefix samples contained in Large. Downloading and unpacking require the displayed compressed and expanded space; learning may require more storage."}


def build_tier(root: Path, collection: Collection, tier: str, staging: Staging,
               store: LocalStore | GitHubStore, part_bytes: int, reserve_bytes: int) -> dict[str, Any]:
    if collection.id in UNAVAILABLE_COLLECTIONS:
        raise PublishError(UNAVAILABLE_COLLECTIONS[collection.id])
    files = source_files(root, collection)
    plan = {"format": "omni-training-archive-plan", "version": 1, "collection": dataclasses.asdict(collection),
            "tier": tier, "partBytes": part_bytes, "compression": {"method": "ZIP_DEFLATED", "level": 9,
            "zip64": True, "timestamp": list(FIXED_ZIP_DATE), "zlib": zlib.ZLIB_RUNTIME_VERSION,
            "python": list(sys.version_info[:3])}, "records": SAMPLE_RECORDS.get(tier),
            "sourceRoot": str(root), "files": [{"path": item.name, **item.snapshot} for item in files]}
    if tier != "large" and any(item.path.suffix.casefold() == ".parquet" for item in ordered_record_files(files)):
        try:
            import pyarrow
        except ImportError as error:
            raise PublishError("Install pyarrow for Parquet prefix sampling, or choose --tier large to copy originals.") from error
        plan["pyarrowVersion"] = pyarrow.__version__
    plan_hash = digest_bytes(canonical_bytes(plan))
    receipt_path = staging.receipts / f"{collection.id}-{tier}.json"
    prior = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else None
    if prior is not None and prior.get("planSha256") != plan_hash:
        raise PublishError(f"Source or encoder changed for {collection.id}/{tier}; keep this release immutable and use a new release/staging area.")
    receipt = prior or {"format": "omni-training-upload-receipt", "version": 1, "planSha256": plan_hash,
                        "plan": plan, "status": "in-progress", "parts": [], "material": material_header(collection, staging.identity["repository"], staging.identity["releaseTag"])}
    if receipt["status"] == "complete":
        for part in receipt["parts"]:
            if not store.verify(part["filename"], part["bytes"], part["sha256"]):
                raise PublishError(f"An acknowledged immutable part is missing: {part['filename']}")
        print(json.dumps({"event": "already-complete", "collection": collection.id, "tier": tier}), flush=True)
        return receipt
    atomic_json(receipt_path, receipt)
    archive_name = f"{collection.id}-{tier}.zip"
    replay_index = 0

    def on_part(path: Path, part: dict[str, Any]) -> None:
        nonlocal replay_index
        if replay_index < len(receipt["parts"]) and receipt["parts"][replay_index] != part:
            raise PublishError(f"Deterministic replay mismatch for {part['filename']}; no existing asset was overwritten.")
        store.put(path, part["filename"], part["bytes"], part["sha256"])
        if replay_index == len(receipt["parts"]):
            receipt["parts"].append(part)
        atomic_json(receipt_path, receipt)
        replay_index += 1
        print(json.dumps({"event": "part-acknowledged", "collection": collection.id, "tier": tier, **part}), flush=True)

    sink = SplitArchive(staging, archive_name, part_bytes, reserve_bytes, on_part)
    try:
        archive = zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9, allowZip64=True)
        try:
            detail = write_archive(archive, files, collection, tier, receipt["material"]["sourceUrl"])
        except BaseException:
            sink.failed = True
            try:
                archive.close()
            except BaseException:
                pass
            raise
        archive.close()
        sink.finish()
        if replay_index != len(receipt["parts"]):
            raise PublishError("Replay produced fewer parts than an earlier attempt.")
        for source in files:
            if file_snapshot(source.path) != source.snapshot:
                raise PublishError(f"Source changed before archive completion: {source.name}")
        base = release_base(staging.identity["repository"], staging.identity["releaseTag"])
        archive_manifest = {"filename": archive_name, "bytes": sink.total_bytes, "expandedBytes": detail["expandedBytes"],
                            "fileCount": detail["fileCount"], "sha256": sink.total_hash.hexdigest(),
                            "parts": [{"url": base + quote(part["filename"], safe=""), "bytes": part["bytes"], "sha256": part["sha256"]} for part in sink.parts]}
        tier_manifest = {"id": tier, "label": tier.title(),
                         "detail": "Complete selected local collection; original files" if tier == "large" else f"First {detail['sampleRecords']:,} complete records; prefix sample, not randomized",
                         "downloadBytes": sink.total_bytes, "maxDownloadBytes": sink.total_bytes,
                         "fileCount": detail["fileCount"], "sourceIds": [], "archiveBytes": sink.total_bytes,
                         "expandedBytes": detail["expandedBytes"], "archive": archive_manifest}
        receipt.update(status="complete", tier=tier_manifest, files=detail["files"])
        atomic_json(receipt_path, receipt)
        return receipt
    finally:
        sink.close()


def catalog_from_receipts(staging: Staging) -> dict[str, Any]:
    materials: dict[str, dict[str, Any]] = {}
    for path in sorted(staging.receipts.glob("*.json")):
        if path.is_symlink():
            raise PublishError("Refusing a symbolic-link receipt.")
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt.get("format") != "omni-training-upload-receipt" or receipt.get("status") != "complete":
            continue
        header = receipt["material"]
        material = materials.setdefault(header["id"], {**header, "tiers": []})
        if {key: value for key, value in material.items() if key != "tiers"} != header:
            raise PublishError("Collection metadata differs between completed tiers.")
        material["tiers"].append(receipt["tier"])
    for material in materials.values():
        material["tiers"].sort(key=lambda item: TIERS.index(item["id"]))
    return {"format": FORMAT, "version": 1, "repository": staging.identity["repository"],
            "releaseTag": staging.identity["releaseTag"], "materials": sorted(materials.values(), key=lambda item: item["id"])}


def assert_catalog_extension(previous: dict[str, Any] | None, current: dict[str, Any]) -> None:
    if previous is None:
        return
    for key in ("format", "version", "repository", "releaseTag"):
        if previous.get(key) != current.get(key):
            raise PublishError("Existing catalog belongs to a different format/release.")
    new_materials = {material["id"]: material for material in current["materials"]}
    for old in previous["materials"]:
        new = new_materials.get(old["id"])
        if new is None or {key: value for key, value in new.items() if key != "tiers"} != {key: value for key, value in old.items() if key != "tiers"}:
            raise PublishError("An incremental catalog may not remove or rewrite a published collection.")
        new_tiers = {tier["id"]: tier for tier in new["tiers"]}
        if any(new_tiers.get(tier["id"]) != tier for tier in old["tiers"]):
            raise PublishError("An incremental catalog may only add completed tiers, not replace earlier data.")


def publish_catalog(staging: Staging, store: LocalStore | GitHubStore) -> dict[str, Any]:
    catalog = catalog_from_receipts(staging)
    if not catalog["materials"]:
        raise PublishError("There are no completed tiers to publish.")
    base = release_base(staging.identity["repository"], staging.identity["releaseTag"])
    for material in catalog["materials"]:
        for tier in material["tiers"]:
            for part in tier["archive"]["parts"]:
                if not part["url"].startswith(base):
                    raise PublishError("A completed receipt refers to a different release.")
                name = part["url"][len(base):]
                if not store.verify(name, part["bytes"], part["sha256"]):
                    raise PublishError(f"A completed catalog asset is missing: {name}")
    previous = store.read_catalog()
    assert_catalog_extension(previous, catalog)
    data = canonical_bytes(catalog)
    sha256 = digest_bytes(data)
    snapshot_name = f"catalog-{sha256}.json"
    path = staging.new_session() / snapshot_name
    if not path.exists():
        path.write_bytes(data)
    store.put(path, snapshot_name, len(data), sha256)
    staging.remove_acknowledged(path)
    index = staging.path / "catalog.json"
    atomic_json(index, catalog)
    # Recheck immediately before replacing the one mutable index. Dataset assets and
    # every content-addressed catalog snapshot are never overwritten or removed.
    assert_catalog_extension(store.read_catalog(), catalog)
    store.replace_catalog(index)
    print(json.dumps({"event": "catalog-ready", "materials": len(catalog["materials"]),
                      "tiers": sum(len(item["tiers"]) for item in catalog["materials"]), "sha256": sha256}), flush=True)
    return catalog


def parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, default=Path.home() / "Downloads" / "ai train")
    parser.add_argument("--staging", type=Path, help="Explicit, persistent directory outside the repository and source tree")
    parser.add_argument("--collection", action="append", choices=[item.id for item in COLLECTIONS], help="Repeat to choose collections; defaults to all five trainable collections. Metadata-only Python-Edu is unavailable")
    parser.add_argument("--tier", action="append", choices=TIERS, help="Repeat to choose sizes; defaults to small and medium. Complete originals require explicit --tier large")
    parser.add_argument("--part-bytes", type=int, default=GIB, help="Maximum uploaded part size; never greater than 1 GiB")
    parser.add_argument("--reserve-bytes", type=int, default=512 * MIB, help="Free disk to leave beside the next bounded temporary part")
    parser.add_argument("--repository", default=REPOSITORY)
    parser.add_argument("--release-tag", default=RELEASE_TAG)
    parser.add_argument("--list", "--dry-run", dest="list_only", action="store_true", help="Read source inventory only; no writes, compression or GitHub calls")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--upload", action="store_true", help="Upload generated parts to GitHub using gh; creates a draft if needed")
    destination.add_argument("--output-dir", type=Path, help="Local fixture/output sink; requires full archive disk space")
    parser.add_argument("--publish", action="store_true", help="Explicitly make the reviewed draft release public after this command completes")
    parser.add_argument("--allow-partial", action="store_true", help="With --publish, allow only the completed tiers to be available initially")
    parser.add_argument("--catalog-only", action="store_true", help="Recover/publish the catalog from completed staging receipts without recompressing")
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    args = parse_args(arguments)
    root = args.source_root.expanduser().resolve(strict=True)
    if not root.is_dir():
        raise PublishError("Source root must be a directory.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository) or not re.fullmatch(r"training-materials-[A-Za-z0-9._-]+", args.release_tag):
        raise PublishError("Use an explicit repository and a training-materials-* tag, never an application release tag.")
    if not 1 <= args.part_bytes <= GIB or args.reserve_bytes < 0:
        raise PublishError("Part size must be at most 1 GiB and reserve must be nonnegative.")
    if args.collection and any(item in UNAVAILABLE_COLLECTIONS for item in args.collection):
        raise PublishError(" ".join(UNAVAILABLE_COLLECTIONS[item] for item in args.collection if item in UNAVAILABLE_COLLECTIONS))
    selected = [item for item in TRAINABLE_COLLECTIONS if not args.collection or item.id in args.collection]
    tiers = [tier for tier in TIERS if tier in (args.tier or ["small", "medium"])]
    if args.list_only or not (args.upload or args.output_dir):
        inventory = [{**dataclasses.asdict(item), "files": [{"path": entry.name, "bytes": entry.snapshot["bytes"]} for entry in source_files(root, item)]} for item in selected]
        print(json.dumps({"dryRun": True, "repository": args.repository, "releaseTag": args.release_tag, "tiers": tiers,
                          "excluded": sorted(EXCLUDED), "unavailableCollections": UNAVAILABLE_COLLECTIONS, "collections": inventory}, indent=2))
        return 0
    if args.publish and not args.upload:
        raise PublishError("--publish requires --upload.")
    if args.staging is None:
        raise PublishError("--staging is required for resumable publication or local output.")
    staging_path = args.staging.expanduser().absolute()
    repo = Path(__file__).resolve().parents[1]
    resolved = staging_path.resolve()
    if resolved in (Path(resolved.anchor), Path.home().resolve()) or resolved.is_relative_to(root) or resolved.is_relative_to(repo):
        raise PublishError("Use a dedicated staging directory outside the source tree and repository.")
    output = args.output_dir.expanduser().absolute() if args.output_dir else None
    if output is not None and (output.resolve().is_relative_to(root) or output.resolve().is_relative_to(staging_path.resolve()) or staging_path.resolve().is_relative_to(output.resolve())):
        raise PublishError("Local output must be separate from the source and staging directories.")
    staging = Staging(staging_path, args.repository, args.release_tag)
    with staging.locked():
        store = GitHubStore(args.repository, args.release_tag) if args.upload else LocalStore(output)
        if args.catalog_only:
            catalog = publish_catalog(staging, store)
        else:
            # Small cohorts are useful quickly; expensive complete originals are last.
            for tier in tiers:
                for collection in selected:
                    build_tier(root, collection, tier, staging, store, args.part_bytes, args.reserve_bytes)
                    catalog = publish_catalog(staging, store)
        if args.publish:
            completed = {(item["id"], tier["id"]) for item in catalog["materials"] for tier in item["tiers"]}
            expected = {(item.id, tier) for item in TRAINABLE_COLLECTIONS for tier in TIERS}
            if completed != expected and not args.allow_partial:
                raise PublishError(f"Not all {len(expected)} tiers are complete. Keep the draft, or explicitly use --allow-partial to publish only available tiers.")
            assert isinstance(store, GitHubStore)
            store.publish()
            print(json.dumps({"event": "release-published", "url": f"https://github.com/{args.repository}/releases/tag/{args.release_tag}",
                              "completeCatalog": completed == expected}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (PublishError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Publication stopped: {error}. Original sources were not changed; owned staging files and receipts are retained.", file=sys.stderr)
        raise SystemExit(1)
