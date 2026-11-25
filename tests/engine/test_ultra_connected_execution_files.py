"""Real capsule3+Complete2 file custody; no brain/decoder constructor/load.

The component fixture explicitly forbids both full constructors and substitutes
only its constructor-free private loader containing the real native owners.
No generation, model training, corpus or GPU operation is executed.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import importlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import test_ultra_connected_complete as fixture


P = fixture.P
X = importlib.import_module(P + ".ultra_connected_execution_files")
E = importlib.import_module(P + ".execution_checkpoint")
Q = importlib.import_module(P + ".connected_execution")
G = importlib.import_module(P + ".ultra_complete_group")
U = importlib.import_module(P + ".ultra_execution_checkpoint")
C = importlib.import_module(P + ".generation_cursor")
R = importlib.import_module(P + ".ultra_native_cortical_runtime")
D = importlib.import_module(P + ".parameter_diagnostics")


class NativeConnectedExecutionFilesCases(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.ConnectedCompleteCases(methodName="test_actual_parent_child_neural_memory_sql_host_publish_through_one_global_cas")
        self.fixture.setUp(); self.addCleanup(self.fixture.doCleanups)

    def capsule(self, brain):
        brain.device = torch.device("cpu")
        owner = fixture.single.C.owned_complete_state(brain)
        brain.save = lambda: owner.save_checkpoint()
        private = torch.Generator(device="cpu"); private.manual_seed(71)
        cursor = C.NativeGenerationCursor(torch.tensor([[1, 2]]), 2, None, None, [], private.get_state(),
            None, 2, 2, 4, {"context_capacity": 8}, {})
        cursor.ultra_activity = R.UltraGenerationActivity(brain.decoder)
        self.addCleanup(cursor.close)
        journal = D.ParameterDeltaJournal([(name, getattr(brain, name)) for name in D.ParameterDeltaJournal.scope["modules"]],
            directory=brain._live_paging_cache_directory / "diagnostics", reserve_ram=brain._reserve_core_diagnostic_state,
            reserve_disk=brain.resource_policy.require_disk, resource_policy=brain.resource_policy)
        self.addCleanup(journal.close)
        text = "inert file-only frontier"
        context = {"turn_id": "original-turn", "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "clean": text, "admitted_input": {"inputSha256": hashlib.sha256(text.encode()).hexdigest()}}
        worker = {"brainId": brain.brain_id, "turnId": "original-turn", "lastStreamSequence": 0,
            "publishedText": "", "actions": []}
        return E.ExecutionCheckpointStore(brain.engine_path, brain.brain_id, policy=brain.resource_policy), context, cursor, worker, journal

    def test_actual_capsules_complete_parent_and_result_files_close_without_legacy_archives_or_global_rng(self):
        case = self.fixture
        original = case.fresh(case.root / "original-left", "original-left")
        store, context, cursor, worker, journal = self.capsule(original)
        saved = store.save(original, context, cursor, phase="single-pass", worker_state=worker,
            journal=journal, continuation={"format": "omni-visible-chat-continuation", "version": 1})
        # The committed original already owns the durable capsule. This is not
        # runtime queue adoption or a claim that a suspended chat was executed.
        cursor.close()
        other = case.fresh(case.root / "original-right", "original-right")
        fixture.single.C.owned_complete_state(other).save_checkpoint()
        brain = case.shell(case.root / "joined", "joined", fixture.config(2))
        sources = []
        with patch.object(fixture.single.C, "load_complete_brain", case.private_component_loader):
            for region, parent in (("left", original), ("right", other)):
                source = fixture.PP.stage_connected_parent_source(parent.engine_path, brain.engine_path, region, policy=case.policy)
                case.sources.append(source); source.restore(); sources.append(source)
        host, root, wrapper = fixture.B.construct_connected_source_forest(brain, tuple(sources), bridge_owner_id=brain.brain_id)
        case.attach(brain, host, root); brain._connected_regions = wrapper
        fixture.PP.adopt_private_parent_shells(host, tuple(sources))
        source = sources[0]
        entry = dict(id="a" * 64, rootTurnId="root-historical-turn", parentId=original.brain_id,
            regionPath=["left"], sourceEnginePath=source.original_engine.relative_to(brain.storage_path).as_posix(),
            sourceCheckpointId=saved["checkpointId"], sourceManifestSha256=Q._digest(saved), sourceBindingId=saved["bindingId"],
            originalTurnId="original-turn", historyParentId=original.brain_id, historyHumanMessageId="original-human",
            rootHumanMessageId="mapped-human", status="suspended", backend="cpu", lineage=[], workerStateSha256=Q._digest(saved["worker"]))
        brain.connected_executions = Q.validated_connected_executions(dict(format=Q.FORMAT, formatVersion=1, entries=[entry]))
        entry = brain.connected_executions["entries"][0]
        child = source.brain
        child_store, child_context, child_cursor, child_worker, child_journal = self.capsule(child)
        owner = fixture.single.C.owned_complete_state(brain)
        with U.pending_ultra_execution(child_store, child, child_context, child_cursor, phase="single-pass", worker_state=child_worker,
                journal=child_journal, continuation={"format": "omni-visible-chat-continuation", "version": 1}) as publication:
            with G.UltraCompleteStateGroup(owner.all_owners()) as group:
                child_owner = fixture.single.C.owned_complete_state(child)
                group.stage(child_owner)
                record = group.records[child_owner]
                current = record["metadata"]["ultra_execution"]
                header = importlib.import_module(P + ".ultra_connected_complete_header")
                entry.update(resumeEnginePath="engine/" + header.component_engine_path("left", "current", record["parent"]["pointer"]["generation"]),
                    resumeCheckpointId=current["checkpointId"], resumeManifestSha256=Q._digest(current),
                    ultraNativeResume=dict(format="omni-ultra-connected-resume-source", version=1,
                        currentParent=record["parent"], currentMetadataSha256=hashlib.sha256((child.engine_path / "brain.json").read_bytes()).hexdigest(),
                        bindingId=current["bindingId"]))
                result = brain.engine_path / "connected-executions" / entry["id"] / "result.json"
                result.parent.mkdir(parents=True)
                from_json = {"brainId": "original-history-author", "turnId": entry["rootTurnId"], "text": "inert historical receipt"}
                importlib.import_module(P + ".persistence").atomic_write_json(result, from_json)
                entry.update(status="complete", completion={"resultPath": result.relative_to(brain.storage_path).as_posix(),
                    "sha256": Q.file_digest(result), "turnId": entry["rootTurnId"]})
                group.stage(owner, commit_callback=lambda: setattr(publication, "_global_committed", True))
        child_cursor.close()
        source_cap = fixture.PP._open_immutable_parent_source(brain.engine_path, "copy-root", policy=case.policy)
        self.addCleanup(source_cap.close)
        with patch.object(torch, "get_rng_state", side_effect=AssertionError("global RNG read")), \
                patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG write")):
            files = list(X.native_connected_execution_snapshot_entries(source_cap))
        names = {name for name, _path, _size, _sha in files}
        self.assertIn("connected-executions/" + entry["id"] + "/result.json", names)
        self.assertTrue(any("/source/engine/.execution/" in name for name in names))
        self.assertTrue(any("/current/" in name and "/.execution/" in name for name in names))
        self.assertFalse(any(name.endswith(("core.safetensors", "plasticity.safetensors")) for name in names))
        self.assertTrue(all(path.stat().st_size == size and Q.file_digest(path) == digest for _name, path, size, digest in files))
        self.assertEqual(json.loads(result.read_text()), from_json)


if __name__ == "__main__": unittest.main()
