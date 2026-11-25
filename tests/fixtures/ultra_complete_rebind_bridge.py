"""Opt-in Node/Python file-protocol proof over tiny actual native owners.

This reuses the inspected two-dimensional constructor-free forest, never an
AdaptiveBrain/OmniDecoder constructor, token generation, training or corpus.
"""
from pathlib import Path
import importlib
import json
import shutil
import sys
from unittest.mock import patch

import test_ultra_complete_state as fixture


def main():
    mode, source = sys.argv[1], Path(sys.argv[2]).absolute()
    brain_type = importlib.import_module(fixture.PACKAGE + ".brain").AdaptiveBrain
    with patch.object(brain_type, "__init__", side_effect=AssertionError("brain constructor forbidden")), \
            patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("decoder constructor forbidden")):
        if mode == "source":
            case = fixture.CompleteStateCases(methodName="test_parent_metadata_tamper_is_rejected_independently_of_valid_child_pointers")
            try:
                case.setUp()
                metadata = case.brain._metadata
                case.brain._metadata = lambda: dict(metadata(),
                    config=dict(metadata()["config"], origin_kind="ground-up"),
                    runtime_card={"origin_kind": "ground-up", "pretrained": False, "baseFrozen": False})
                case.accepted_working()
                case.owner.save_checkpoint()
                if len(sys.argv) > 3:
                    rebind = importlib.import_module(fixture.PACKAGE + ".ultra_parent_rebind")
                    rebind.stage_rebound_complete_parent(case.engine, source, sys.argv[3], policy=case.policy,
                        new_brain_name="Recovery file fixture")
                else:
                    shutil.copytree(case.engine, source)
                print(json.dumps({"brainId": sys.argv[3] if len(sys.argv) > 3 else case.brain.brain_id, "modelConstructed": False}))
            finally:
                case.doCleanups()
        elif mode == "rebind":
            # Real finite resource ledger with bounded fixture readings; no new
            # native forest is built in the receiving process.
            case = fixture.sql_fixture.SqliteCases(methodName="test_allocated_gaps_do_not_get_renumbered")
            try:
                case.setUp()
                rebind = importlib.import_module(fixture.PACKAGE + ".ultra_parent_rebind")
                with patch.object(fixture.H.UltraNativeBrainHost, "__init__", side_effect=AssertionError("native host constructor forbidden")):
                    result = rebind.stage_rebound_complete_parent(source, Path(sys.argv[3]).absolute(), sys.argv[4],
                        policy=case.policy, new_brain_name=sys.argv[5], stream_receipt=True)
                print(json.dumps(result))
            finally:
                case.doCleanups()
        else:
            raise ValueError("unknown bounded bridge mode")


if __name__ == "__main__":
    main()
