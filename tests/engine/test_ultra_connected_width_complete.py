"""Opt-in actual width-grown Complete2 component boundary.

Reuses the immutable saved six-root fixture instead of producing it again.
The already built private tiny components replace only the full constructor
selection seam. This is not an application creation/load/merge qualification.
"""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import gc
import math
import time
from unittest.mock import patch
import unittest

from . import test_ultra_width_complete as width

torch, S, P = width.torch, width.S, width.P
fixture, T, J = width.fixture, width.T, width.J
ARCH = importlib.import_module(P + ".ultra_connected_architecture")
WIDTH = importlib.import_module(P + ".ultra_connected_width")
GEOMETRY = importlib.import_module(P + ".ultra_native_width")
IDENTITY = importlib.import_module(P + ".ultra_native_identity")
RESTORE = importlib.import_module(P + ".ultra_connected_restore")
TRANSFER = importlib.import_module(P + ".ultra_parent_rebind")
SOURCE = os.environ.get("OMNI_ULTRA_WIDTH_RESTORE_ENGINE")
DESCRIPTOR = os.environ.get("OMNI_ULTRA_CONNECTED_WIDTH_DESCRIPTOR")
CONNECTED_RESTORE = os.environ.get("OMNI_ULTRA_CONNECTED_WIDTH_RESTORE_ENGINE")
RESTORED_SQL = os.environ.get("OMNI_ULTRA_CONNECTED_WIDTH_RESTORED_SQL_ENGINE")
RESTORED_SQL_CHILD = os.environ.get("OMNI_ULTRA_CONNECTED_WIDTH_RESTORED_SQL_CHILD_ENGINE")
SQL = importlib.import_module(P + ".ultra_sqlite_state")
HISTORY_GEOMETRY = importlib.import_module(P + ".ultra_history_geometry")
PRIVATE_ANCHORS = os.environ.get("OMNI_ULTRA_WIDTH_PRIVATE_ANCHORS") == "1"
FIXTURE_DISK_RESERVE = os.environ.get("OMNI_ULTRA_WIDTH_FIXTURE_DISK_RESERVE_GIB")


def _fingerprint(engine):
    return {str(path.relative_to(engine)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(engine.rglob("*")) if path.is_file()}


class ConnectedWidthCompleteCases(unittest.TestCase):
    def setUp(self):
        width.WidthCompleteCases.setUp(self)
        # This complete recursive fixture is not the SQL row fixture's64MiB
        # spill pool. Keep the actual same authority and real process-death
        # reconciliation; never reset its accounting or bypass reservations.
        self.fixture.ledger.process_alive = self.fixture.ledger._process_alive
        self.policy.configure_shared_resources(owner_id=self.policy.shared_resource_owner_id,
            storage_pool_bytes=256 * fixture.O.MIB)
        test_reserve = FIXTURE_DISK_RESERVE
        if test_reserve not in (None, "1"):
            raise ValueError("tiny width qualifier accepts only its explicitly authorized1GiB fixture reserve")
        self.policy.configured_disk_reserve = (1 if test_reserve == "1" else 20) * fixture.O.GIB
        if test_reserve == "1":
            # Only this explicitly authorized synthetic fixture instance gets
            # a smaller floor. Real statfs, require_disk, quotas and the class's
            # production20GiB adaptive helper remain unchanged.
            self.policy._adaptive_disk_reserve = lambda _total: fixture.O.GIB
        def reading():
            disk = shutil.disk_usage(self.root)
            return fixture.O.ResourceReading(16 * fixture.O.GIB, 8 * fixture.O.GIB, fixture.O.MIB, disk.total, disk.free)
        self.policy.reading_provider = reading
        if shutil.disk_usage(self.root).free < self.policy.configured_disk_reserve + 256 * fixture.O.MIB:
            raise RuntimeError("complete width fixture requires its actual selected disk reserve plus256MiB allocation")
    close_shells = width.WidthCompleteCases.close_shells
    metadata = staticmethod(width.WidthCompleteCases.metadata)
    source = width.WidthCompleteCases.source

    @staticmethod
    def attach(brain, host, root):
        width.WidthCompleteCases.attach(brain, host, root)
        # Match the actual runtime host attachment, not a synthetic pager or
        # an attribute flag. The native evaluator and private width preflight
        # require these same issued live pagers before doing any source work.
        brain.core_pager, brain.router_state_pager = host.core_pager, host.router_pager

    def shell(self, storage, brain_id, cfg):
        defaults = importlib.import_module(P + ".config").OmniConfig()
        for name in ("consolidation_enabled", "learning_rate", "grad_clip"):
            if not hasattr(cfg, name): setattr(cfg, name, getattr(defaults, name))
        brain = width.WidthCompleteCases.shell(self, storage, brain_id, cfg)
        brain.created_at = brain.updated_at = "2026-10-29T00:00:00Z"
        brain._trainable_modules = lambda: tuple(getattr(brain, name) for name in S.H.MODULE_NAMES)
        # Fresh component contact caches use their actual receiving width;
        # retained saved activity is subsequently restored verbatim.
        brain._starter_action_language_cache = torch.zeros(1, cfg.idea_dim)
        return brain

    def anchor_learning_runtime(self, brain):
        PAGING = importlib.import_module(P + ".working_attention_paging")
        pager = PAGING.WorkingAttentionPager(brain._live_paging_cache_directory / "anchor-working-attention",
            resident_budget_bytes=0, scratch_budget_bytes=fixture.O.MIB, device_tile_budget_bytes=fixture.O.MIB,
            resource_policy=self.policy, page_tokens=1)
        self.addCleanup(pager.close)
        brain.decoder.working_attention_pager = pager
        brain.device = torch.device("cpu")
        brain._runtime_training_max_seq_len = brain.config.max_seq_len
        # Only the organic/noise input is controlled. Native host, policy,
        # writer receipts, learned source and actual pager remain genuine.
        brain._organic_state = lambda: {"predictionError": 0., "uncertainty": 0., "novelty": 0., "tension": 0.}

    @unittest.skipUnless(FIXTURE_DISK_RESERVE == "1", "explicit1GiB tiny-fixture reserve authorization only")
    def test_authorized_fixture_disk_floor_is_instance_local_and_uses_actual_statfs(self):
        actual = shutil.disk_usage(self.root)
        self.assertEqual(fixture.O.ResourcePolicy._adaptive_disk_reserve(actual.total), 20 * fixture.O.GIB)
        self.assertEqual(self.policy.configured_disk_reserve, fixture.O.GIB)
        status = self.policy.require_disk(4096, "one explicitly authorized fixture-only disk preflight")
        self.assertEqual(status["diskReserveBytes"], fixture.O.GIB)
        self.assertEqual(status["mandatoryFreeDiskBytes"], fixture.O.GIB)
        self.assertGreaterEqual(status["diskFreeBytes"], fixture.O.GIB + 256 * fixture.O.MIB)
        self.assertGreaterEqual(status["diskFreeBytes"], actual.free - fixture.O.MIB)
        self.assertLessEqual(status["diskFreeBytes"], actual.free + fixture.O.MIB)
        self.assertEqual(status["sharedQuota"]["largestConfiguredPoolBytes"], 256 * fixture.O.MIB)
        self.assertEqual(self.fixture.ledger.process_alive, self.fixture.ledger._process_alive)
        print("WIDTH_FIXTURE_DISK_PREFLIGHT=" + json.dumps({"actualStatfsFreeBytes": status["diskFreeBytes"],
            "testOnlyReserveBytes": status["diskReserveBytes"], "productionClassReserveBytes": 20 * fixture.O.GIB,
            "realRequireDiskExecuted": True, "sharedPoolBytes": 256 * fixture.O.MIB}), flush=True)

    def test_actual_fixture_metric_replay_and_complete_preflight_before_retained_restore(self):
        """Cheap real runtime closure; no immutable ORIGINAL restore/producer."""
        EVOLUTION = importlib.import_module(P + ".ultra_native_evolution")
        COORDINATES = importlib.import_module(P + ".ultra_evolution_anchor_coordinates")
        ANCHORS = importlib.import_module(P + ".evolution_anchors")
        cfg = fixture.config(2)
        cfg.n_layers = 1
        cfg.native_architecture = width.A.make_ultra_native_architecture(S.H._shape(cfg), {})
        brain = self.shell(self.root / "tiny-anchor-preflight", "tiny-anchor-preflight", cfg)
        host = S.H.UltraNativeBrainHost(self.policy, brain._live_paging_cache_directory / "native-preflight",
            brain.brain_id, seed=cfg.seed, cpu_hot_bytes=fixture.O.MIB,
            envelopes={"metadata_budget_bytes": 2 * fixture.O.MIB, "auxiliary_budget_bytes": fixture.O.MIB})
        def native_preflight_source():
            root = fixture.native_source(host, cfg)
            root.decoder.blocks = torch.nn.ModuleList((width.N.DecoderBlock(cfg),))
            return root
        root = host.build(native_preflight_source)
        self.attach(brain, host, root); self.anchor_learning_runtime(brain)
        brain.working_memory, brain.workspace_items = [], []
        brain.memory_lifecycle.afterimage_vectors, brain.memory_lifecycle.afterimage_items = [], []
        brain.replay.truncate(0); brain.replay.append(torch.tensor([.25, .75]))
        brain.paged_working_memory.clear()
        self.assertIs(EVOLUTION.actual_native_host(brain), host)
        self.assertIs(COORDINATES._current(brain)[0], host)
        self.assertIs(brain.router_state_pager, host.router_pager)
        modes = tuple((node, node.training) for node in root.modules())
        with EVOLUTION._read_only_measurement(brain):
            self.assertTrue(all(not node.training for node, _mode in modes))
        self.assertEqual(tuple((node, node.training) for node, _mode in modes), modes)
        original_pager = brain.core_pager
        try:
            brain.core_pager = object()
            with self.assertRaisesRegex(COORDINATES.UltraAnchorCoordinateError, "actual open same-policy"):
                COORDINATES._current(brain)
        finally:
            brain.core_pager = original_pager
        S.C.validate_retained_host_metadata(self.metadata(brain), config=cfg, human_id=brain.tokenizer.human_id)
        S.C.canonical(S.C._source_view(brain))
        anchor_path = self.root / "tiny-preflight-anchors.safetensors"
        reservation = self.policy.reserve_spill(65536, "tiny runtime preflight anchor file")
        try:
            reservation.bind_path(anchor_path)
            row = brain.replay[0]
            anchors = ANCHORS.save_retention_anchors(anchor_path, (row,), count=1, width=2,
                candidate_id="tiny-runtime-preflight", policy=self.policy)
            del row; gc.collect()
            reservation.commit(path=anchor_path)
        finally:
            reservation.release()
        learned = EVOLUTION._train(brain, (), anchors, 1, None, None, None)
        self.assertEqual((learned["steps"], learned["replayExamples"]), (1, 1))
        receipt = S.C.owned_complete_state(brain).save_checkpoint()
        self.assertTrue(receipt["committed"])
        _pointer, body = S.C.validate_parent(json.loads((brain.engine_path / "brain.json").read_text()))
        self.assertEqual(body["config"]["d_model"], 2)

    def private_component_loader(self, _cls, storage, metadata, **kwargs):
        """Use actual birth reconstruction and restore, no full initializers."""
        pointer, body = S.C.validate_parent(metadata)
        selected = T.width_constructor_config(body)
        cfg = fixture.config(selected["d_model"]); cfg.__dict__.update(copy.deepcopy(selected))
        cfg.to_dict = lambda: {name: value for name, value in vars(cfg).items() if name != "to_dict"}
        custody = kwargs["_private_parent_source"]
        custody.require_loader(storage, metadata)
        brain = self.shell(storage, body["brain_id"], cfg)
        if body.get("ultra_connected") is not None:
            plan = RESTORE.verified_connected_restore_plan(brain_id=brain.brain_id, engine_path=brain.engine_path,
                config=cfg, pointer=pointer, metadata=body, parent_source=custody)
            with patch.object(S.C, "load_complete_brain", self.private_component_loader):
                host, root = plan.construct_for(brain)
            self.attach(brain, host, root)
        else:
            identity = IDENTITY.validate_native_identity(body["nativeIdentity"])
            host = S.H.UltraNativeBrainHost(self.policy, brain._live_paging_cache_directory / "tiny-private-native",
                identity["constructionOwner"], seed=cfg.seed, cpu_hot_bytes=fixture.O.MIB,
                envelopes={"metadata_budget_bytes": 8 * fixture.O.MIB, "auxiliary_budget_bytes": 2 * fixture.O.MIB})
            root = host.build(lambda: self.source(host, cfg))
            plan = fixture.PR.verified_restore_plan(brain_id=brain.brain_id, engine_path=brain.engine_path,
                config=cfg, pointer=pointer, native_identity=body["nativeIdentity"], parent_source=custody)
            with patch.object(fixture.PR, "construct_unpublished_brain_host", return_value=(host, root)):
                issued, restored_root = plan.construct_for(brain)
            self.attach(brain, issued, restored_root)
            if body.get("ultra_geometry_timeline") is not None:
                T.restore_geometry_timeline(brain, body["ultra_geometry_timeline"], restore_plan=plan)
        owner = S.C.owned_complete_state(brain)
        state = owner.host_store.load(pointer, lazy=True)
        S.C.restore_complete_components(brain, state, plan=plan, owner=owner)
        owner.neural_store.recover_current(state["neural"])
        owner.memory_store.recover_current(state["memory"])
        owner.host_store.recover_current(pointer)
        brain.ultra_state_manifest = metadata["ultra_state"]
        brain.__dict__["_ultra_private_parent_source"] = custody
        plan.finish()
        return brain

    def saved_sql_expected(self, engine):
        """Read actual selected Complete SQL, never create missing source DBs."""
        source = fixture.PP._open_immutable_parent_source(engine, "expected-complete-sql", policy=self.policy)
        try:
            _store, state, _manifest = source._stage.source_store("ultra-state/host", source.pointer)
            pointer, body = S.C.validate_parent(source.metadata)
            self.assertEqual(pointer, source.pointer)
            self.assertEqual(S.C.canonical(state["metadata"]), S.C.canonical(body))
            count, high_water, digest = 0, 0, hashlib.sha256()
            for row in SQL.restored_rows(state["replay"]):
                count += 1
                high_water = fixture.O.DurableReplayBuffer._update_checkpoint_digest(digest, row)
            replay = fixture.O.DurableReplayBuffer._checkpoint_summary(count, high_water, digest)
            count, high_water, digest, pages = 0, 0, hashlib.sha256(), []
            for row in SQL.restored_rows(state["working"]):
                count += 1; high_water = row[0]; pages.append(row[1])
                digest.update(str(row[0]).encode("ascii")); digest.update(b"\0")
                digest.update(row[1].encode("ascii")); digest.update(b"\0")
                digest.update(row[4].encode("ascii")); digest.update(b"\n")
            working = fixture.O.PagedWorkingMemory.empty_checkpoint()
            working.update(count=count, highWaterId=high_water, contentSha256=digest.hexdigest())
            raw = tuple({name: record[name] for name in ("count", "highWaterId", "allocationSequence", "rowSha256", "maxRowBytes", "activityBaseline")}
                for record in (state["replay"], state["working"]))
            source.validate()
            return {"checkpoints": (replay, working), "workingPages": tuple(pages), "raw": raw}
        finally:
            source.close()

    @unittest.skipUnless(SOURCE and PRIVATE_ANCHORS, "one opt-in retained ORIGINAL private anchor issuer qualification")
    def test_retained_original4_actual_private_growth_anchor_issuer_learning_metric_and_candidate_source(self):
        """Real private custody/issuer; constructor selection alone is injected."""
        CHECKPOINT = importlib.import_module(P + ".ultra_evolution_checkpoint")
        CUSTODY = importlib.import_module(P + ".ultra_evolution_custody")
        COORDINATES = importlib.import_module(P + ".ultra_evolution_anchor_coordinates")
        ANCHORS = importlib.import_module(P + ".evolution_anchors")
        EVOLUTION = importlib.import_module(P + ".ultra_native_evolution")
        PAGED = importlib.import_module(P + ".ultra_paged_connections")
        original = Path(SOURCE).resolve(strict=True)
        if not any(part.startswith("omni-ultra-width-complete.") for part in original.parts):
            self.fail("issuer qualifier accepts retained tiny ORIGINAL source only")
        before_files, start = _fingerprint(original), time.monotonic()
        source = CHECKPOINT.UltraEvolutionCheckpointSource.open(original, "actual-anchor-original", policy=self.policy)
        self.addCleanup(source.close)
        original_receipt = source.receipt()
        self.assertEqual(source.source.metadata["config"]["d_model"], 4)
        with patch.object(S.C, "load_complete_brain", self.private_component_loader):
            custody = CUSTODY.UltraEvolutionPrivateStage.restore(original, self.root / "private-anchor-working",
                "actual-anchor-candidate", policy=self.policy)
        self.addCleanup(custody.close)
        brain = custody.brain
        host, domain = brain._ultra_native_host, brain._ultra_native_host.result.registry_domain
        self.assertIs(host.resources.policy, self.policy)
        self.assertIs(custody.policy, source.policy)
        self.assertEqual((brain.config.d_model, brain.config.idea_dim), (4, 4))
        self.assertEqual(tuple(brain.working_memory[0].shape), (4,))
        phases = []
        def report(phase, **values):
            phases.append({"phase": phase, "elapsedSeconds": time.monotonic() - start, **values})
            EVOLUTION._write_json(brain, self.root / "private-anchor-progress.json",
                {"format": "omni-private-anchor-component-qualification", "version": 1,
                    "notFullAppOrQualityProof": True, "phases": phases}, "bounded private anchor qualification evidence")
        report("original-private-restored", originalReceipt=original_receipt)
        self.anchor_learning_runtime(brain)
        anchor_path = self.root / "protected-original4-anchors.safetensors"
        reservation = self.policy.reserve_spill(65536, "exact protected ORIGINAL4 retention file")
        try:
            reservation.bind_path(anchor_path)
            row = brain.replay[0]
            self.assertEqual(row.tolist(), [1., -0., 0., 0.])
            anchors = ANCHORS.save_retention_anchors(anchor_path, (row,), count=1, width=4,
                candidate_id="actual-private-width-issuer", policy=self.policy)
            del row; gc.collect()
            reservation.commit(path=anchor_path)
        finally:
            reservation.release()
        anchor_sha = hashlib.sha256(anchor_path.read_bytes()).hexdigest()
        raw_before = brain.replay.checkpoint(), brain.paged_working_memory.checkpoint()
        identities = tuple((id(owner), owner.owner_id) for owner in host.result.owners)
        mutation = EVOLUTION.normalize_architecture_change({"mutation": "resize-width", "dModel": 6,
            "feedForward": 12, "nHeads": 3})
        insertion = EVOLUTION._insert(custody, mutation, None)
        self.assertIs(insertion["functionPreserved"], False)
        self.assertEqual(insertion["nativeCoordinateMigration"]["actualTargetGeometryBefore"]["d_model"], 4)
        self.assertEqual(insertion["nativeCoordinateMigration"]["actualTargetGeometryAfter"]["d_model"], 6)
        self.assertEqual((brain.config.d_model, brain.config.idea_dim, brain.config.n_heads), (6, 6, 3))
        self.assertEqual(tuple(brain.working_memory[0].shape), (6,))
        self.assertEqual(tuple((id(owner), owner.owner_id) for owner in host.result.owners), identities)
        self.assertEqual((brain.replay.checkpoint(), brain.paged_working_memory.checkpoint()), raw_before)
        for owner in host.result.owners:
            self.assertIs(type(owner.matrix), PAGED.UltraPagedConnectionMatrix)
            self.assertIs(owner.matrix.pool, host.pool)
        report("actual-private-width-published", oldWidth=4, currentWidth=6, sameHostPolicy=True,
            actualProjectionOwners=len(identities), originalOwnerIdsRetained=True, originalRawSqlUnchanged=True)
        mapper = COORDINATES.issue_private_anchor_coordinates(custody, source, anchors,
            expected_anchor_sha=anchor_sha, expected_source_receipt=original_receipt)
        self.addCleanup(mapper.close)
        self.assertEqual((mapper.plan.original[0], mapper.plan.current[0], mapper.plan.segments), (4, 6, ((0, 0, 4),)))
        self.assertIs(mapper.host, host); self.assertIs(mapper.brain, brain)
        report("genuine-original-coordinate-issuer", originalWidth=4, currentWidth=6,
            sourceReceiptSha256=original_receipt["sha256"], anchorSha256=anchor_sha)
        intermediate = S.C.owned_complete_state(brain).save_checkpoint()
        self.assertTrue(intermediate["committed"])
        retained = custody.snapshot_current(self.root / "retained-private-width6", "actual-anchor-intermediate")
        self.addCleanup(retained.close)
        retained.validate()
        report("grown-private-complete-retained-before-replay", checkpointReceipt=retained.receipt(),
            enginePath=str(retained.engine), complete=brain.ultra_state_manifest,
            parameterChecksum=brain.parameter_checksum(), anchorSha256=anchor_sha)
        with EVOLUTION._read_only_measurement(brain):
            metric_before = COORDINATES.measure_private_anchor_retention(mapper)
        process, rng = torch.get_rng_state().clone(), domain.generator.get_state().clone()
        learned = EVOLUTION._train(brain, (), anchors, 1, None, None, None, coordinates=mapper)
        self.assertEqual((learned["steps"], learned["replayExamples"], learned["sourceWindows"]), (1, 1, 1))
        self.assertTrue(torch.equal(torch.get_rng_state(), process))
        self.assertFalse(torch.equal(domain.generator.get_state(), rng))
        with EVOLUTION._read_only_measurement(brain):
            metric_after = COORDINATES.measure_private_anchor_retention(mapper)
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in (metric_before, metric_after)))
        self.assertEqual(hashlib.sha256(anchor_path.read_bytes()).hexdigest(), anchor_sha)
        mapper.validate(); mapper.close()
        report("actual-grown-replay-and-retention", learned=learned, retentionBefore=metric_before,
            retentionAfter=metric_after, qualityImprovementNotAsserted=True)
        receipt = S.C.owned_complete_state(brain).save_checkpoint()
        self.assertTrue(receipt["committed"])
        report("private-candidate-complete-published", complete=brain.ultra_state_manifest)
        selected = custody.snapshot_current(self.root / "validated-private-anchor-candidate", "actual-anchor-selected")
        self.addCleanup(selected.close)
        candidate_receipt = CHECKPOINT.validate_checkpoint_receipt(selected.receipt())
        self.assertEqual(selected.source.metadata["config"]["d_model"], 6)
        self.assertNotEqual(candidate_receipt["sha256"], original_receipt["sha256"])
        selected.validate(); source.validate(); custody.validate()
        self.assertEqual(_fingerprint(original), before_files)
        report("candidate-source-validated-original-unchanged", candidateReceipt=candidate_receipt,
            sharedPolicyObserved=True, currentHotWidth=6, originalFilesUnchanged=True)

    @unittest.skipUnless(SOURCE and DESCRIPTOR, "opt-in retained exact parent and main-issued descriptor4 only")
    def test_retained_grown_parent_connected_width_complete2_raw_sql_and_birth_bridge_restore(self):
        source_engine = Path(SOURCE).resolve(strict=True)
        if not any(part.startswith("omni-ultra-width-complete.") for part in source_engine.parts):
            self.fail("this component qualifier accepts the retained tiny saved producer only, never an app brain")
        source_before = _fingerprint(source_engine)
        source_metadata = json.loads((source_engine / "brain.json").read_text())
        descriptor = ARCH.validate_connected_native_architecture(json.loads(Path(DESCRIPTOR).read_text()))
        selected = descriptor["connected"]["parents"]
        self.assertEqual(len(selected), 1)  # Narrow bridge/current-child boundary, not the >=2-source BirthPlan.
        selected = selected[0]
        self.assertEqual(selected["sourceBrainId"], source_metadata["brain_id"])
        self.assertEqual(selected["sourceMetadataSha256"], hashlib.sha256((source_engine / "brain.json").read_bytes()).hexdigest())
        self.assertEqual(selected["sourceComplete"], source_metadata["ultra_state"])
        self.assertEqual(ARCH.require_connected_parent_geometry(selected, source_metadata),
            {"d_model": 4, "d_ff": 8, "n_heads": 2, "idea_dim": 4})

        cfg = fixture.config(4); cfg.__dict__.update(copy.deepcopy(source_metadata["config"]))
        cfg.native_architecture = copy.deepcopy(descriptor)
        cfg.to_dict = lambda: {name: value for name, value in vars(cfg).items() if name != "to_dict"}
        self.assertEqual(S.H._shape(cfg), descriptor["shape"])
        brain = self.shell(self.root / "connected-width-source", "connected-width-complete", cfg)
        with patch.object(S.C, "load_complete_brain", self.private_component_loader):
            source = fixture.PP.stage_connected_parent_source(source_engine, brain.engine_path, selected["regionId"], policy=self.policy)
            self.sources.append(source); source.restore()
        host, root, wrapper = fixture.B.construct_connected_source_forest(brain, (source,), bridge_owner_id=brain.brain_id)
        self.attach(brain, host, root); brain._connected_regions = wrapper
        fixture.PP.adopt_private_parent_shells(host, (source,))
        self.assertEqual((source.brain.config.d_model, brain.config.d_model), (4, 4))
        original_complete = copy.deepcopy(source.metadata["ultra_state"])
        # Initial fixture-owned global rows, before its first checkpoint.
        brain.replay.truncate(0); brain.replay.append(torch.tensor([1., 2., 3., 4.]))
        brain.paged_working_memory.clear()
        page = brain.paged_working_memory.append(torch.tensor([5., 6., 7., 8.]), {"id": "original-global-width4"})
        brain.working_memory, brain.workspace_items = [torch.tensor([.1, .2, .3, .4])], [{"id": "original-global-hot"}]
        brain.memory_lifecycle.afterimage_vectors = [torch.tensor([.5, .6, .7, .8])]
        global_raw = brain.replay.checkpoint(), brain.paged_working_memory.checkpoint()
        child_raw = source.brain.replay.checkpoint(), source.brain.paged_working_memory.checkpoint()
        plan = WIDTH.plan_connected_width(brain, (selected["regionId"],),
            {"d_model": 6, "d_ff": 12, "n_heads": 3, "idea_dim": 6})
        with host.result.domain.quiescent_growth():
            GEOMETRY._apply_owned_width(brain, plan.domain_plans, roots=brain._trainable_modules(),
                parent_axes=plan.parent_axes, parent_coordinates=plan.parent_coordinates, _connected=plan)
        self.assertEqual((source.brain.config.d_model, brain.config.d_model), (6, 6))
        self.assertEqual(brain.config.native_architecture, descriptor)
        checksum = brain.parameter_checksum()
        owner = S.C.owned_complete_state(brain)
        receipt = owner.save_checkpoint(); self.assertTrue(receipt["committed"])
        metadata = json.loads((brain.engine_path / "brain.json").read_text())
        self.assertEqual(metadata["ultra_geometry_timeline"]["birthParentWidths"], [4])
        self.assertEqual(metadata["ultra_geometry_timeline"]["currentParentWidths"], [6])
        self.assertEqual(metadata["ultra_connected"]["parents"][0]["sourceOriginalParent"], original_complete)
        self.restore_saved_connected_parent(brain.engine_path, metadata, global_raw, child_raw, page,
            checksum=checksum, ownership=host.result.domain.descriptor())
        self.assertEqual(_fingerprint(source_engine), source_before)

    @unittest.skipUnless(CONNECTED_RESTORE, "target-only continuation requires an actual committed retained Complete2")
    def test_retained_committed_width_complete2_target_only(self):
        """Never reconstruct an uncommitted global source from dimensions."""
        source = Path(CONNECTED_RESTORE).resolve(strict=True)
        if not any(part.startswith("omni-ultra-connected-width-frozen.") for part in source.parts):
            self.fail("only this retained tiny component producer may be continued")
        before = _fingerprint(source)
        engine = self.root / "retained-connected-width-source" / "engine"
        transfer = TRANSFER._Stage(source, engine, self.policy)
        self.addCleanup(TRANSFER._close_stage, transfer)
        for path in sorted(source.rglob("*")):
            if path.is_symlink(): self.fail("retained component input cannot contain symlinks")
            if path.is_file(): transfer.copy(path, str(path.relative_to(source)))
        transfer.validate_sources()
        metadata = json.loads((engine / "brain.json").read_text())
        _pointer, body = S.C.validate_parent(metadata)
        self.assertEqual(body["ultra_geometry_timeline"]["currentParentWidths"], [6])
        global_expected = self.saved_sql_expected(engine)
        pages = global_expected["workingPages"]; self.assertEqual(len(pages), 1)
        child_engine = engine / metadata["ultra_connected"]["parents"][0]["currentEnginePath"]
        child_expected = self.saved_sql_expected(child_engine)
        self.restore_saved_connected_parent(engine, metadata,
            global_expected["checkpoints"], child_expected["checkpoints"], pages[0])
        self.assertEqual(_fingerprint(source), before)

    @unittest.skipUnless(CONNECTED_RESTORE and RESTORED_SQL and RESTORED_SQL_CHILD, "retained actual restored SQL suffix only")
    def test_retained_restored_complete2_sql_suffix_without_repeating_neural_restore(self):
        """A separate SQL suffix, never relabel the failed full test as passed."""
        source, target = Path(CONNECTED_RESTORE).resolve(strict=True), Path(RESTORED_SQL).resolve(strict=True)
        if (not any(part.startswith("omni-ultra-connected-width-frozen.") for part in source.parts)
                or not any(part.startswith("omni-ultra-connected-width-birth-consumer.") for part in target.parts)):
            self.fail("suffix accepts the exact retained constructor-free evidence only")
        source_before, target_before = _fingerprint(source), _fingerprint(target)
        metadata = json.loads((source / "brain.json").read_text())
        self.assertEqual(hashlib.sha256((target / "brain.json").read_bytes()).hexdigest(),
            hashlib.sha256((source / "brain.json").read_bytes()).hexdigest())
        parent = metadata["ultra_connected"]["parents"][0]
        # The prior executing fixture's exact retained path is supplied, not a
        # CURRENT/latest-directory guess. Its metadata must match this source.
        child = Path(RESTORED_SQL_CHILD).resolve(strict=True)
        self.assertTrue(child.is_relative_to(target))
        self.assertEqual(hashlib.sha256((child / "brain.json").read_bytes()).hexdigest(), parent["currentMetadataSha256"])
        expected = (self.saved_sql_expected(source), self.saved_sql_expected(source / parent["currentEnginePath"]))
        actual, mapped = [], []
        for ordinal, (engine, expected_rows) in enumerate(zip((target, child), expected)):
            destination = self.root / ("retained-sql-suffix-" + str(ordinal))
            stage = TRANSFER._Stage(engine, destination, self.policy)
            self.addCleanup(TRANSFER._close_stage, stage)
            for name in ("replay.sqlite3", "working.sqlite3"):
                self.assertTrue((engine / name).is_file())
                for suffix in ("", "-wal", "-shm"):
                    path = engine / (name + suffix)
                    if path.exists(): stage.copy(path, path.name)
            stage.validate_sources()
            replay = fixture.O.DurableReplayBuffer(destination / "replay.sqlite3", self.policy)
            working = fixture.O.PagedWorkingMemory(destination / "working.sqlite3", self.policy)
            self.assertEqual((replay.checkpoint(), working.checkpoint()), expected_rows["checkpoints"])
            for kind, owner, raw in zip(("replay", "working"), (replay, working), expected_rows["raw"]):
                with SQL.sqlite_source_boundary(owner, kind, resources=stage.resources.hooks()) as boundary:
                    record = boundary.capture()
                    self.assertEqual({name: record[name] for name in raw}, raw)
            body = metadata if ordinal == 0 else json.loads((child / "brain.json").read_text())
            value = J.validate_timeline(body["ultra_geometry_timeline"])
            records = tuple(J.decode_event(item, index).record for index, item in enumerate(value["events"]) if item["kind"] == "width")
            adapters = []
            try:
                for owner in (replay, working):
                    adapter = HISTORY_GEOMETRY.issue_history_geometry(owner, records, stage.resources.hooks())
                    owner.__dict__[HISTORY_GEOMETRY.ATTRIBUTE] = adapter; adapters.append(adapter)
                vector = replay[0]
                page = working.read(expected_rows["workingPages"][0], touch=False)[0]
                mapped.append((vector.tolist(), page.tolist()))
                del vector, page; gc.collect()
                self.assertEqual((replay.checkpoint(), working.checkpoint()), expected_rows["checkpoints"])
            finally:
                for owner, adapter in zip((replay, working), adapters):
                    owner.__dict__.pop(HISTORY_GEOMETRY.ATTRIBUTE, None); adapter.close()
            actual.append(expected_rows["checkpoints"])
        self.assertEqual(mapped[0], ([1., 2., 3., 4., 0., 0.], [5., 6., 7., 8., 0., 0.]))
        self.assertEqual(mapped[1], ([1., -0., 0., 0., 0., 0.], [.25, .75, 0., 0., 0., 0.]))
        self.assertEqual(_fingerprint(source), source_before)
        self.assertEqual(_fingerprint(target), target_before)

    def restore_saved_connected_parent(self, engine, metadata, global_raw, child_raw, page, *, checksum=None, ownership=None):
        descriptor = metadata["config"]["native_architecture"]
        original_complete = metadata["ultra_connected"]["parents"][0]["sourceOriginalParent"]
        original_architecture = descriptor["connected"]["parents"][0]["architecture"]
        before = _fingerprint(Path(engine))
        target = fixture.PP.stage_private_parent_source(engine, self.root / "restored-connected-width", "outer", policy=self.policy)
        self.sources.append(target)
        with patch.object(S.C, "load_complete_brain", self.private_component_loader): target.restore()
        restored = target.brain
        child = restored._ultra_native_host._parent_shells[0]
        if checksum is None:
            pointer, _body = S.C.validate_parent(metadata)
            state = S.C.owned_complete_state(restored).host_store.load(pointer, lazy=True)
            checksum = state["binding"]["parameterChecksum"]
        self.assertEqual(restored.parameter_checksum(), checksum)
        self.assertEqual((restored.config.d_model, child.brain.config.d_model), (6, 6))
        self.assertEqual(restored.config.native_architecture, descriptor)
        self.assertEqual(child.brain.config.native_architecture, original_architecture)
        self.assertEqual(child.original_metadata["config"]["d_model"], 4)
        self.assertEqual(child.original_metadata["ultra_state"], original_complete)
        self.assertNotEqual(child.metadata["ultra_state"], original_complete)
        self.assertEqual(S.C.canonical(restored._ultra_native_host.result.domain.descriptor()),
            S.C.canonical(metadata["ultra_connected"]["ownership"] if ownership is None else ownership))
        self.assertEqual((restored.replay.checkpoint(), restored.paged_working_memory.checkpoint()), global_raw)
        self.assertEqual((child.brain.replay.checkpoint(), child.brain.paged_working_memory.checkpoint()), child_raw)
        self.assertEqual(restored.replay[0].tolist(), [1., 2., 3., 4., 0., 0.])
        self.assertEqual(restored.paged_working_memory.read(page, touch=False)[0].tolist(), [5., 6., 7., 8., 0., 0.])
        self.assertEqual(child.brain.replay[0].tolist(), [1., -0., 0., 0., 0., 0.])
        self.assertEqual(tuple(restored.working_memory[0].shape), (6,))
        self.assertEqual(len(restored._ultra_native_host.pools), 2)
        self.assertTrue(all(item.policy is self.policy for item in restored._ultra_native_host._parent_shells))
        self.assertEqual(_fingerprint(Path(engine)), before)


if __name__ == "__main__": unittest.main()
