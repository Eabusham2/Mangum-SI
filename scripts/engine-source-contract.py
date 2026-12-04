"""Collect and verify raw source DATA for the normal PyInstaller build.

This contract makes existing filesystem source seals reachable. It does not
claim that a source sidecar proves which bytecode the frozen loader executed.
No engine package, Torch module, worker or neural object is imported here.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat


MANIFEST_NAME = "omni-engine-source-contract.json"
_EXCLUDED = frozenset({"tests", "test", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
_ROOT_SOURCES = (
    "cache_auth_bootstrap.py",
    "managed_memory_inventory.py",
    "device_usage_scope.py",
    "accelerator_bootstrap.py",
)
_ROOT_REFERENCES = {"../" + name: name for name in _ROOT_SOURCES}
_DECLARATIONS = (
    ("execution_compatibility.py", "source_names", "capture_execution_compatibility"),
    ("ultra_execution_compatibility.py", "ULTRA_EXECUTION_SOURCES", None),
    ("native_speed_profile_runtime.py", "_SOURCES", None),
    ("basic_execution_state.py", "sources", "basic_projection_runtime_binding"),
    ("basic_measured_projection.py", "sources", "basic_measured_runtime_binding"),
)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns,
        getattr(info, "st_file_attributes", 0))


def _ordinary(info, *, directory=False):
    return (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)) and not (
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _root(path):
    path = Path(path).absolute()
    if not _ordinary(path.lstat(), directory=True):
        raise ValueError("Engine source contract requires a regular directory, not a link")
    return path.resolve(strict=True)


def _file(root, relative):
    parts = PurePosixPath(relative)
    if (not isinstance(relative, str) or not relative or "\\" in relative or parts.is_absolute()
            or any(part in {"", ".", ".."} for part in relative.split("/"))):
        raise ValueError("Engine source contract has an unsafe relative path")
    path = root
    for index, part in enumerate(parts.parts):
        path = path / part
        if not _ordinary(path.lstat(), directory=index + 1 < len(parts.parts)):
            raise ValueError("Engine source contract cannot follow source or package links")
    return path


def _read(path):
    before = path.lstat()
    if not _ordinary(before):
        raise ValueError("Engine source contract requires regular input bytes")
    # Windows CRT text mode otherwise rewrites CRLF and treats Ctrl-Z as EOF.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    try:
        if _stamp(os.fstat(fd)) != _stamp(before):
            raise ValueError("Engine source changed before its build read")
        chunks = []
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            chunks.append(block)
        if _stamp(os.fstat(fd)) != _stamp(before) or _stamp(path.lstat()) != _stamp(before):
            raise ValueError("Engine source changed during its build read")
        return b"".join(chunks)
    finally:
        os.close(fd)


def _python_paths(engine_root):
    package = _file(engine_root, "omni_core/__init__.py").parent
    result = []
    for directory, names, filenames in os.walk(package, followlinks=False):
        current = Path(directory)
        names[:] = sorted(name for name in names if name not in _EXCLUDED and not name.startswith(".")
            and _ordinary((current / name).lstat(), directory=True))
        for name in sorted(filenames):
            if name.endswith(".py") and not name.startswith(".") and _ordinary((current / name).lstat()):
                result.append((current / name).relative_to(engine_root).as_posix())
    # Fixed source DATA dependencies only, never a walk of the engine root.
    result.extend(_ROOT_SOURCES)
    return sorted(result)


def _literal_sources(raw, filename, variable, function):
    tree = ast.parse(raw, filename=filename)
    if function is None:
        nodes = tree.body
    else:
        selected = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function]
        if len(selected) != 1:
            raise ValueError("Engine source closure function is missing or ambiguous: " + filename)
        nodes = list(ast.walk(selected[0]))
    values, found = [], False
    for node in nodes:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, (ast.AnnAssign, ast.AugAssign)) else []
        if any(isinstance(target, ast.Name) and target.id == variable for target in targets):
            if isinstance(node, ast.AugAssign) and not isinstance(node.op, ast.Add):
                raise ValueError("Engine source closure has an unsupported mutation")
            try:
                sequence = ast.literal_eval(node.value)
            except (ValueError, TypeError) as error:
                raise ValueError("Engine source closure must remain an explicit literal sequence") from error
            if not isinstance(sequence, (list, tuple)) or any(type(value) is not str for value in sequence):
                raise ValueError("Engine source closure must contain exact string paths")
            values.extend(sequence)
            found = True
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == variable
                and node.func.attr in {"append", "extend", "insert", "clear", "pop", "remove"}):
            raise ValueError("Engine source closure has an unsupported dynamic mutation")
    if not found or not values:
        raise ValueError("Engine source closure declaration is missing: " + filename)
    return values


def source_contract(engine_root):
    """Capture the exact normal-build source inputs without importing them."""
    engine_root = _root(engine_root)
    paths = _python_paths(engine_root)
    raw = {name: _read(_file(engine_root, name)) for name in paths}
    required = set()
    for filename, variable, function in _DECLARATIONS:
        relative = "omni_core/" + filename
        if relative not in raw:
            raise ValueError("Engine source closure module was not collected: " + relative)
        for name in _literal_sources(raw[relative], relative, variable, function):
            # Only these exact parent-relative helper names are permitted.
            # Every other spelling retains _file's existing traversal checks.
            target = _ROOT_REFERENCES.get(name, "omni_core/" + name)
            _file(engine_root, target)
            if any(part in _EXCLUDED or part.startswith(".") for part in PurePosixPath(target).parts):
                raise ValueError("Engine source closure refers to excluded build material")
            required.add(target)
    for name in sorted(required - raw.keys()):
        raw[name] = _read(_file(engine_root, name))
    files = {name: {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()} for name, body in sorted(raw.items())}
    document = {"format": "omni-engine-source-contract", "version": 1,
        "pythonSources": paths, "required": sorted(required), "files": files}
    return {"document": document, "inputSha256": hashlib.sha256(_canonical(document)).hexdigest()}


def collect_source_data(engine_root, manifest_path):
    """PyInstaller hook DATA only; the default PYZ module mode is unchanged."""
    engine_root, manifest_path = _root(engine_root), Path(manifest_path)
    contract = source_contract(engine_root)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(_canonical(contract) + b"\n")
    data = [(str(_file(engine_root, name)), PurePosixPath(name).parent.as_posix())
        for name in contract["document"]["pythonSources"]]
    data.append((str(manifest_path), "."))
    return data


def verify_source_data(engine_root, worker_root):
    """Fail the build if captured inputs or the packaged source closure differ."""
    worker_root = _root(worker_root)
    internal = _root(worker_root / "_internal")
    stored = json.loads(_read(_file(internal, MANIFEST_NAME)))
    current = source_contract(engine_root)
    if stored != current:
        raise ValueError("Packaged source contract differs from its captured normal-build input")
    document = stored["document"]
    for name, expected in document["files"].items():
        body = _read(_file(internal, name))
        if len(body) != expected["bytes"] or hashlib.sha256(body).hexdigest() != expected["sha256"]:
            raise ValueError("Packaged source bytes differ from the captured build input: " + name)
    observed = _python_paths(internal)
    if observed != document["pythonSources"]:
        raise ValueError("Packaged Python source coverage differs from the captured build input")
    return {"inputSha256": stored["inputSha256"], "pythonSources": len(document["pythonSources"]),
        "requiredPaths": len(document["required"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--worker-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify_source_data(args.engine_root, args.worker_root), sort_keys=True))


if __name__ == "__main__":
    main()
