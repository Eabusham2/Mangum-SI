"""Regenerate baked-origin DATA metadata without importing the brain package.

Only the two project-authored stdlib curriculum modules execute. There are no
model constructors, training calls, user-data reads or third-party imports.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

sys.dont_write_bytecode = True
project = Path(sys.argv[1]).resolve()
root = project / "engine" / "omni_core"
package = types.ModuleType("_omni_initial_material_data")
package.__path__ = [str(root)]
sys.modules[package.__name__] = package

for name in ("native_curriculum", "ground_up"):
    spec = importlib.util.spec_from_file_location(
        package.__name__ + "." + name, root / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

curriculum = sys.modules[package.__name__ + ".ground_up"]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


groups = []
for name, rows in (
    ("action-examples", curriculum.GROUND_UP_ACTION_EXAMPLES),
    ("tool-trajectories", curriculum.GROUND_UP_TOOL_TRAJECTORIES),
    ("negative-tool-examples", curriculum.GROUND_UP_TOOL_NEGATIVE_EXAMPLES),
):
    payload = "\n".join(canonical(row) for row in rows).encode("utf8")
    groups.append({"id": name, "records": len(rows), "bytes": len(payload),
                   "sha256": hashlib.sha256(payload).hexdigest()})

if any(name.split(".")[0] in {"torch", "numpy", "omni_core"}
       for name in sys.modules):
    raise RuntimeError("Initial-material metadata unexpectedly imported neural code")

print(json.dumps({
    "format": "omni-native-origin-material-inventory",
    "version": 1,
    "curriculumId": curriculum.GROUND_UP_CURRICULUM_ID,
    "curriculumSha256": curriculum.current_ground_up_curriculum_manifest()["sha256"],
    "basis": "unique-source-records-not-derived-training-views",
    "serialization": "canonical-json-lines-utf8",
    "sourceTextNormalization": "line-endings-to-lf",
    "groups": groups,
    "sourceFiles": [{
        "path": "engine/omni_core/" + name + ".py",
        "sha256": hashlib.sha256((root / (name + ".py")).read_text(encoding="utf8").encode("utf8")).hexdigest(),
    } for name in ("native_curriculum", "ground_up")],
}, ensure_ascii=False, indent=2))
