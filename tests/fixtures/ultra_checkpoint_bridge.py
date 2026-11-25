"""Actual tiny checkpoint receipt/source for main-workflow protocol tests.

No app model/brain constructor, training, token sampling or provider is used.
The Node tests supply a synthetic RPC transport and must label that boundary.
"""
from pathlib import Path
import json
import shutil
import sys
from unittest.mock import patch

from test_ultra_checkpoint_receipt import NativeCheckpointCases, B, fixture


def main():
    target, operation = Path(sys.argv[1]).absolute(), sys.argv[2]
    case = NativeCheckpointCases(methodName="test_actual_method_emits_native_parent_receipt_without_legacy_packed_files")
    try:
        case.setUp(); case.prepare_checkpoint()
        with patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("brain constructor")), \
             patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor")):
            if len(sys.argv) > 3 and sys.argv[3] == "paused":
                fixture.CompleteStateCases.test_actual_empty_frontier_capsule_co_commits_with_parent_and_recovers_without_active_pointer(case)
                result = None
            else: result = B.AdaptiveBrain.checkpoint(case.brain, operation)
        shutil.copytree(case.engine, target)
        print(json.dumps({"receipt": result, "modelConstructed": False}))
    finally: case.doCleanups()


if __name__ == "__main__": main()
