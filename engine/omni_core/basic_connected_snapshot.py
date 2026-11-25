"""Exact Basic7 input FILE snapshots; no model, conversion or Source issuer.

The existing Main parents.jsonl is the authoritative complete original set,
including histories and deduplicated aliases.  Native regional owner lists
are deliberately NOT used as a file-copy inventory.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat

_WINDOW = 65536


def _stamp(value):
    return (value.st_dev, value.st_ino, value.st_mode, value.st_size,
            value.st_mtime_ns, value.st_ctime_ns)


def _inside(root, relative):
    if (type(relative) is not str or not relative or relative.startswith("/")
            or "\\" in relative or any(part in ("", ".", "..") for part in relative.split("/"))):
        raise ValueError("Basic input snapshot escaped its original relative namespace")
    root = Path(root)
    if root.is_symlink():
        raise ValueError("Basic input snapshot refuses a symbolic root")
    path = root
    for part in relative.split("/"):
        path = path / part
        if path.is_symlink():
            raise ValueError("Basic input snapshot refuses symbolic path components")
    return path


def _unique(values):
    result = {}
    for key, value in values:
        if key in result:
            raise ValueError("Basic input snapshot metadata has duplicate JSON fields")
        result[key] = value
    return result


class _Inputs:
    """Only original read/copy custody; close never replays a copy or model."""
    def __init__(self, source, policy):
        self.source, self.policy = Path(source), policy
        self.metadata_admission = self.window_admission = self.index = None
        self.metadata = self.descriptor = self.buffer = self.base = None
        self.root_identity = None

    def prepare(self):
        from .offload import ResourcePolicy
        from .basic_substrate import _Admission
        from .basic_connected_layout import validate_basic_connected_architecture
        from .basic_connected_provenance import open_basic_connected_parent_index
        if self.source.is_symlink() or not self.source.is_dir():
            raise ValueError("Basic input snapshot requires its actual engine directory")
        self.source = self.source.resolve()
        if self.policy is None:
            if os.environ.get("OMNI_MEMORY_OWNER_SCOPE") == "brain-worker-family":
                raise ValueError("Pooled Basic input preflight requires its actual reviewed resource policy")
            self.policy = ResourcePolicy(self.source)
        if type(self.policy) is not ResourcePolicy:
            raise TypeError("Basic input snapshot requires the actual resource policy")
        self.metadata_admission = _Admission(self.policy)  # pre-return grant custody
        path = _inside(self.source, "brain.json")
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb", buffering=0) as handle:
            before = os.fstat(handle.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError("Basic input snapshot Root is not a regular file")
            self.root_identity = _stamp(before)
            self.metadata_admission.reserve(8 * before.st_size + _WINDOW,
                "Basic input snapshot admitted Root/constructor DATA")
            self.require_root()
            if _stamp(os.fstat(handle.fileno())) != self.root_identity:
                raise ValueError("Basic snapshot Root changed during metadata admission")
            raw = handle.read(before.st_size + 1)
            if len(raw) != before.st_size or _stamp(os.fstat(handle.fileno())) != self.root_identity:
                raise ValueError("Basic input snapshot Root changed during its bounded read")
            self.metadata = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
            self.metadata_admission.value = self.metadata
        self.require_root()
        if type(self.metadata) is not dict or type(self.metadata.get("config")) is not dict:
            raise ValueError("Basic input snapshot omitted its actual constructor DATA")
        self.descriptor = validate_basic_connected_architecture(self.metadata["config"].get("native_architecture"))
        connected = self.metadata.get("connected_regions")
        if type(connected) is not dict or connected.get("sha256") != self.descriptor["connectedDescriptorSha256"]:
            raise ValueError("Basic input snapshot has another original connected descriptor")
        # An already self-contained snapshot wins.  A partial embedded tree
        # cannot silently borrow a different live parent's index.
        embedded = self.source / "connected-inputs"
        if embedded.is_symlink():
            raise ValueError("Basic input snapshot refuses a symbolic embedded input root")
        self.base = embedded if embedded.exists() else self.source.parent
        if self.base.is_symlink() or not self.base.is_dir():
            raise ValueError("Basic input snapshot has no owned original input root")
        _inside(self.base, "merge/parents.jsonl")
        _inside(self.base, "merge/parents")
        declarations = tuple({"brainId": parent["parentId"],
            "enginePath": "merge/parents/" + parent["parentId"] + "/engine",
            "generationSha256": parent["generationSha256"]} for parent in self.descriptor["parents"])
        try:
            self.index = open_basic_connected_parent_index(self.base, declarations, self.policy)
        except BaseException as error:
            # Only this canonical call's actual branded original reader may
            # survive a constructor RETURN/cleanup acknowledgement failure.
            from .basic_connected_provenance import BasicConnectedParentIndex, _INDEXES
            retained = getattr(error, "retirement_owner", None)
            if (type(retained) is BasicConnectedParentIndex and retained in _INDEXES and retained.root == self.base.resolve()
                    and retained.policy is self.policy):
                self.index = retained
            raise
        self.window_admission = _Admission(self.policy)
        self.window_admission.reserve(2 * _WINDOW + _WINDOW,
            "Basic original input snapshot bounded hash/copy window")
        self.require()
        self.buffer = bytearray(_WINDOW)
        self.window_admission.value = self.buffer

    def require_root(self):
        if (self.root_identity is not None
                and _stamp(_inside(self.source, "brain.json").stat(follow_symlinks=False)) != self.root_identity):
            raise ValueError("Basic snapshot lost its original Root FILE identity")

    def require(self):
        self.require_root()
        if self.index is not None:
            _inside(self.base, "merge/parents.jsonl")
            self.index.require()

    def entries(self):
        self.require()
        self.index.file.seek(0)
        self.index._line()  # same actual privately issued header already checked
        while True:
            row = self.index._line()
            if row is None:
                break
            self.index._row(row)
            relative = "merge/parents/" + row["parentId"] + "/" + row["path"]
            yield relative, _inside(self.base, relative), row["bytes"], row["sha256"], row["mode"]
        # Preserve the real complete Main index, not a region-only replacement.
        info = self.index.path.stat(follow_symlinks=False)
        yield "merge/parents.jsonl", self.index.path, info.st_size, self.index.digest, info.st_mode & 0o777
        # Root-owned auxiliary history/blob data is outside the per-parent
        # index. Preserve it too, without materializing a whole path list.
        def auxiliaries(relative):
            directory = _inside(self.base, relative)
            with os.scandir(directory) as entries:
                for entry in entries:
                    if relative == "merge" and entry.name in ("parents", "parents.jsonl"):
                        continue
                    name = relative + "/" + entry.name
                    path = _inside(self.base, name)
                    info = path.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode):
                        yield from auxiliaries(name)
                    elif stat.S_ISREG(info.st_mode):
                        if entry.name.endswith(("-wal", "-shm", "-journal")):
                            if not entry.name.endswith("-shm") and info.st_size:
                                raise ValueError("Basic input auxiliary history must be quiescent before snapshot")
                            continue
                        yield name, path, info.st_size, None, info.st_mode & 0o777
                    else:
                        raise ValueError("Basic input snapshot auxiliary is not an owned regular FILE")
        yield from auxiliaries("merge")
        # Main writes this final host marker AFTER Python assembly.  It is
        # absent legitimately during first origin creation; retain it if real.
        marker = _inside(self.base, "full-merge.json")
        if marker.exists():
            info = marker.stat(follow_symlinks=False)
            yield "full-merge.json", marker, info.st_size, None, info.st_mode & 0o777
        self.require()

    def transfer(self, source, size, expected, mode, target=None, target_root=None):
        self.require()
        source_relative = source.relative_to(self.base).as_posix()
        _inside(self.base, source_relative)
        fd = os.open(source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb", buffering=0) as reader:
            before = _stamp(os.fstat(reader.fileno()))
            if (not stat.S_ISREG(before[2]) or before[3] != size or before[2] & 0o777 != mode
                    or _stamp(source.stat(follow_symlinks=False)) != before):
                raise ValueError("Basic original input differs from its indexed FILE extent/mode")
            if target is not None:
                self.policy.require_disk(size + _WINDOW, "Basic complete original input snapshot")
                self.require()
                _inside(self.base, source_relative)
                _inside(target_root, target.relative_to(target_root).as_posix())
                if _stamp(os.fstat(reader.fileno())) != before or _stamp(source.stat(follow_symlinks=False)) != before:
                    raise ValueError("Basic original input changed during destination admission")
            digest = hashlib.sha256()
            existing = target is not None and target.exists()
            writer = None
            try:
                if target is not None and not existing:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode)
                    writer = os.fdopen(descriptor, "wb", buffering=0)
                remaining = size
                while remaining:
                    take = reader.readinto(memoryview(self.buffer)[:min(remaining, _WINDOW)])
                    if not take:
                        raise ValueError("Basic original indexed input ended before its declared extent")
                    block = memoryview(self.buffer)[:take]
                    digest.update(block)
                    if writer is not None:
                        offset = 0
                        while offset < take:
                            written = writer.write(block[offset:])
                            if not written:
                                raise OSError("Basic original input snapshot write made no progress")
                            offset += written
                    remaining -= take
                if reader.read(1):
                    raise ValueError("Basic original indexed input grew beyond its declared extent")
                actual = digest.hexdigest()
                if (expected is not None and actual != expected
                        or _stamp(os.fstat(reader.fileno())) != before
                        or _stamp(source.stat(follow_symlinks=False)) != before):
                    raise ValueError("Basic original input raw bytes/FILE identity changed")
                if writer is not None:
                    writer.flush()
                    if hasattr(os, "fchmod"):
                        os.fchmod(writer.fileno(), mode)
                    else:
                        # Python3.10 Windows has only path chmod/read-only
                        # semantics. Never chmod a substituted path instead
                        # of the SAME original writer FILE.
                        _inside(target_root, target.relative_to(target_root).as_posix())
                        original = _stamp(os.fstat(writer.fileno()))
                        if _stamp(target.stat(follow_symlinks=False)) != original:
                            raise ValueError("Basic mode preservation lost its actual writer FILE")
                        os.chmod(target, mode)
                        if _stamp(target.stat(follow_symlinks=False)) != _stamp(os.fstat(writer.fileno())):
                            raise ValueError("Basic mode preservation changed its original writer FILE")
                    os.fsync(writer.fileno())
            finally:
                if writer is not None:
                    writer.close()
            if target is not None:
                target_info = target.stat(follow_symlinks=False)
                if (target.is_symlink() or not stat.S_ISREG(target_info.st_mode) or target_info.st_size != size
                        or target_info.st_mode & 0o777 != mode):
                    raise ValueError("Basic input snapshot destination is not the exact regular FILE")
                target_stamp = _stamp(target_info)
                fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
                with os.fdopen(fd, "rb", buffering=0) as copied:
                    if _stamp(os.fstat(copied.fileno())) != target_stamp:
                        raise ValueError("Basic input snapshot destination changed before readback")
                    result = hashlib.sha256()
                    while True:
                        take = copied.readinto(self.buffer)
                        if not take:
                            break
                        result.update(memoryview(self.buffer)[:take])
                    if _stamp(os.fstat(copied.fileno())) != target_stamp:
                        raise ValueError("Basic input snapshot destination changed during readback")
                if result.hexdigest() != actual or _stamp(target.stat(follow_symlinks=False)) != target_stamp:
                    raise ValueError("Basic input snapshot destination conflicts or failed actual readback")
                _inside(target_root, target.relative_to(target_root).as_posix())
            _inside(self.base, source_relative)
            self.require()

    def close(self):
        if self.index is not None:
            self.index.close()
            self.index = None
        self.buffer = self.metadata = self.descriptor = None
        if self.window_admission is not None:
            self.window_admission.value = None
            self.window_admission.close()
            self.window_admission = None
        if self.metadata_admission is not None:
            self.metadata_admission.value = None
            self.metadata_admission.close()
            self.metadata_admission = None


@contextmanager
def _inputs(source, policy=None):
    original = _Inputs(source, policy)
    try:
        original.prepare()
        yield original
    except BaseException as error:
        try:
            original.close()
        except BaseException as cleanup:
            error.basic_input_snapshot_cleanup_error = cleanup
            error.retirement_owner = original
        raise
    else:
        try:
            original.close()
        except BaseException as error:
            error.retirement_owner = original
            raise


def basic_connected_input_snapshot_required_bytes(source, resource_policy=None):
    """Actual indexed extents; copy independently verifies every raw digest."""
    total = 0
    with _inputs(source, resource_policy) as inputs:
        for _relative, path, size, expected, mode in inputs.entries():
            inputs.require()
            info = path.stat(follow_symlinks=False)
            if (path.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_size != size
                    or info.st_mode & 0o777 != mode):
                raise ValueError("Basic input snapshot size differs from the actual indexed extent")
            total += size
    return total


def copy_basic_connected_inputs(source, destination, resource_policy=None):
    """Copy ALL original parents/index to the existing connected-input alias."""
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("Basic input snapshot destination engine is symbolic")
    if Path(source).resolve() == destination.resolve():
        raise ValueError("Basic input snapshot cannot replace its original engine")
    with _inputs(source, resource_policy) as inputs:
        root = destination / "connected-inputs"
        if root.is_symlink():
            raise ValueError("Basic input snapshot destination is symbolic")
        source_merge = (inputs.base / "merge").resolve()
        if root.resolve() == source_merge or source_merge in root.resolve().parents:
            raise ValueError("Basic input snapshot cannot recursively copy into its original input tree")
        root.mkdir(parents=True, exist_ok=True)
        for relative, path, size, expected, mode in inputs.entries():
            target = _inside(root, relative)
            if target.resolve() == path.resolve():
                raise ValueError("Basic input snapshot cannot overwrite its original input")
            inputs.transfer(path, size, expected, mode, target, root)


__all__ = ["basic_connected_input_snapshot_required_bytes", "copy_basic_connected_inputs"]
