"""Read actual solo Mini candidate checkpoint roles; no live installation."""
from hashlib import sha256
import json
from pathlib import Path

from .mini_application_checkpoint import _read_mini_application_selection
from .mini_creation_origin import _owned_file
from .mini_native_architecture import FRESH_VERSION
from .persistence import _file_sha256, read_json
from .unlearning_fence import require_snapshot_source_fence


def is_mini_evolution_checkpoint(engine):
    value = read_json(Path(engine) / "brain.json")
    config = value.get("config")
    native = config.get("native_architecture") if type(config) is dict else None
    return type(native) is dict and type(native.get("formatVersion")) is int and native["formatVersion"] == FRESH_VERSION


def selected_mini_evolution_state(engine):
    engine = Path(engine)
    root = _owned_file(engine, "brain.json")
    root_sha = _file_sha256(root)
    metadata = read_json(root)
    require_snapshot_source_fence(metadata["brain_id"], metadata, engine)
    pointer = metadata["mutable_state"]
    _owned_file(engine, "state/" + pointer["generationManifest"])
    config, core, generation, _occupied = _read_mini_application_selection(engine, metadata)
    roles = generation["roles"]
    if set(roles) != {"core", "plasticity", "optimizer"}:
        raise ValueError("Mini factor evaluator cannot borrow an unrelated saved neural role")
    files = tuple((_owned_file(engine, "state/" + roles[role]["path"]), role + ":") for role in ("core", "plasticity", "optimizer"))
    if (files[0][0] != core or _file_sha256(root) != root_sha
            or metadata["files"].get("core") != "state/" + roles["core"]["path"]
            or metadata["files"].get("plasticity") != "state/" + roles["plasticity"]["path"]):
        raise ValueError("Mini evaluator cannot substitute a different Root-selected state")
    body = {"format": "omni-mini-evolution-selected-state", "version": 1, "nativeArchitecture": config.native_architecture,
        "generation": generation, "checkpoint": metadata["mini_application_checkpoint"]}
    digest = sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    return files, digest, generation["metadata"]["parameterChecksum"]
