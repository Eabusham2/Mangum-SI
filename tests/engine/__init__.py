"""OmniCortex engine tests, with source and sibling-fixture import paths."""

from pathlib import Path
import sys

SUITE_ROOT = Path(__file__).resolve().parent
ENGINE_ROOT = SUITE_ROOT.parents[1] / "engine"
for directory in (ENGINE_ROOT, SUITE_ROOT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
