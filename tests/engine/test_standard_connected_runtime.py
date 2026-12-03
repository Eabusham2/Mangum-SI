"""DRAFT: new connected Standard numeric operators, NOT merged-brain readiness.

No full Brain/OmniDecoder constructor, sampler, corpus, optimizer loop or
public create/load/train is allowed. Real small retained roles and the actual
light ConnectedOmniDecoder constructor feed its unchanged peer/temporal path.
The derivative case performs REAL numeric learning/mutation in ONE root
journal. Complete/Brain feedback/save and application continuation stay open.
"""
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from test_standard_connected_attachment import config, sha
import test_standard_connected_attachment as _fixture_standard_connected_attachment
from omni_core import brain as B, model as M, offload as O
from omni_core import connected_regions as R, full_merge as G, standard_native_factory as F, standard_sensory as S
from omni_core import standard_connected_runtime as C, standard_connected_learning as L
from omni_core import standard_regional_learning as D, standard_regional_history as H
from omni_core import standard_regional_eligibility as E
from omni_core import generation_invocation as I
from omni_core.bounded_tensor_io import BoundedTensorFile, atomic_save_tensors_bounded, load_module_bounded
from omni_core.config import OmniConfig
from omni_core.execution_state_codec import ExecutionStateWriter, ExecutionStateReader
from omni_core.generation_cursor import NativeGenerationCursor
from omni_core.modalities import ModalityHub
from omni_core.persistence import tensor_checksum
from omni_core.ultra_execution_sources import tensor_leaves, fingerprint
from omni_core.working_attention_paging import WorkingAttentionPager


class StandardConnectedOperatorCases(unittest.TestCase):
    # Reuse actual resource/lifetime helpers, NOT the six already-passed tests.
    close_scratch = _fixture_standard_connected_attachment.StandardConnectedAttachmentCases.close_scratch
    close_pager = _fixture_standard_connected_attachment.StandardConnectedAttachmentCases.close_pager
    limits = _fixture_standard_connected_attachment.StandardConnectedAttachmentCases.limits
    ram_rows = _fixture_standard_connected_attachment.StandardConnectedAttachmentCases.ram_rows
    assert_exact_ram_fate = _fixture_standard_connected_attachment.StandardConnectedAttachmentCases.assert_exact_ram_fate

    def setUp(self):
        _fixture_standard_connected_attachment.StandardConnectedAttachmentCases.setUp(self)
        self.frames, self.caches, self.cursors, self.images = [], [], [], []
        self.working = WorkingAttentionPager(self.root / "working", resource_policy=self.policy,
            resident_budget_bytes=65536, scratch_budget_bytes=8 * O.MIB,
            device_tile_budget_bytes=O.MIB, compute_device=torch.device("cpu"))
        for name in ("train", "_optimize_experience", "_learn_experience_impl"):
            self.stack.enter_context(patch.object(B.AdaptiveBrain, name,
                side_effect=AssertionError("no Brain training entry")))

    def retire(self):
        try:
            for owner in reversed(getattr(self, "images", [])): owner.close()
            for owner in reversed(getattr(self, "cursors", [])): owner.close()
            for cache in reversed(getattr(self, "caches", [])):
                if cache is not None: cache.close()
            for frame in reversed(getattr(self, "frames", [])): frame.close_ultra_activity()
            gc.collect()
            for brain, _graph in self.graphs: D.retry_standard_learning_cleanup(brain)
            _fixture_standard_connected_attachment.StandardConnectedAttachmentCases.retire(self)
            if hasattr(self, "working"): self.working.close()
        except BaseException:
            self.retain_scratch = True
            raise

    def retained_roles(self, leaf, cfg, decoder, hub, generator):
        """Genuine small role operators; no replacement constructor result.

        This is explicitly an operator harness, NOT a claim that the complete
        NativeRegion/Brain factory or public merge path executed. Every role
        called by the real NativeRegion.condition is the original class.
        """
        with self.pager.construction(), M.native_packed_initialization(generator):
            leaf.decoder = decoder
            leaf.memory_bridge = M.PackedAdaptiveBitLinear(cfg.vsa_dim, cfg.idea_dim, bias=True)
            leaf.idea_adapter = torch.nn.Sequential(M.PackedAdaptiveBitLinear(cfg.idea_dim, cfg.idea_dim * 2, bias=True),
                torch.nn.SiLU(), M.PackedAdaptiveBitLinear(cfg.idea_dim * 2, cfg.idea_dim, bias=True))
            leaf.router = R.AssociativeSpikingRouter(cfg.idea_dim, cfg.router_neurons, leak=cfg.membrane_leak,
                threshold=cfg.firing_threshold, learning_rate=cfg.stdp_learning_rate,
                tau_pre=cfg.stdp_tau_pre, tau_post=cfg.stdp_tau_post, a_plus=cfg.stdp_a_plus, a_minus=cfg.stdp_a_minus,
                metaplasticity_rate=cfg.metaplasticity_rate)
            leaf.liquid = R.LiquidController(cfg.idea_dim, mode=cfg.liquid_mode, solver_steps=cfg.liquid_steps)
            leaf.modalities = ModalityHub(cfg) if hub is None else hub
            leaf.register_buffer("liquid_state", torch.zeros(1, cfg.idea_dim))
            leaf.recall_projection = M.PackedAdaptiveBitLinear(cfg.d_model, cfg.vsa_dim)
        object.__setattr__(leaf, "_recall", None)
        object.__setattr__(leaf, "_learn_memory", None)

    def leaf(self, number, *, source=None):
        cfg = config(17 + number) if source is None else OmniConfig.from_dict(source.config.to_dict())
        cfg.validate()
        leaf = object.__new__(R.NativeRegion); torch.nn.Module.__init__(leaf)
        leaf.config = cfg
        leaf.identity = (R.RegionIdentity("operator-region" + str(number), "operator-parent" + str(number), sha(str(number).encode()))
            if source is None else source.identity)
        with self.pager.construction(), F.standard_region_initialization(leaf, cfg) as generator:
            F.require_standard_region_initialization(leaf, cfg, generator)
            decoder = object.__new__(M.OmniDecoder); torch.nn.Module.__init__(decoder)
            with M.native_packed_initialization(generator):
                M.OmniDecoder._initialize_decoder_source(decoder, cfg)
            decoder.configure_working_attention(self.working)
            self.retained_roles(leaf, cfg, decoder, None, generator)
            object.__setattr__(leaf, "_standard_core_pager", self.pager)
            object.__setattr__(leaf, "_standard_resource_policy", self.policy)
            object.__setattr__(leaf, "_standard_construction_device", decoder.embedding._native_compute_device)
            F.construct_standard_region(leaf, generator=generator)
        self.leaves.append(leaf)
        return leaf

    def connected(self, leaves, *, nested=None):
        width = sum(leaf.config.d_model for leaf in leaves)
        cfg = OmniConfig.micro(max_seq_len=8, d_model=width, idea_dim=width, n_heads=1, n_layers=1,
            d_ff=width * 2, vsa_dim=width * 4, router_neurons=max(2, width // 2),
            working_memory_slots=8, native_architecture=None)
        cfg.validate()
        generator = torch.Generator(device="cpu").manual_seed(994 + len(self.leaves) + width)
        with self.pager.construction(), M.native_packed_initialization(generator):
            # Real LIGHT joined constructor: no flat/summed OmniDecoder birth.
            decoder = R.ConnectedOmniDecoder(cfg, leaves)
            hub = R.ConnectedModalityHub(decoder)
        decoder.configure_working_attention(self.working)
        records, parents = [], []
        namespace = "engine/operator-data/graph-%d" % len(self.graphs)
        for leaf in leaves:
            name = leaf.identity.region_id
            directory = self.root / namespace / name
            directory.mkdir(parents=True, exist_ok=True)
            metadata = G._canonical({"scope": "numeric-operator-not-complete-source", "config": leaf.config.to_dict()})
            (directory / "brain.json").write_bytes(metadata)
            digest = tensor_checksum(leaf.state_dict(keep_vars=True).values())
            records.append({"regionId": name, "parentId": leaf.identity.parent_id,
                "generationSha256": leaf.identity.generation_sha256, "neuralSha256": digest,
                "config": leaf.config.to_dict(), "coreSha256": digest, "plasticitySha256": sha(b"numeric-operator"),
                "metadataSha256": sha(metadata), "enginePath": namespace + "/" + name})
            parents.append({"parentId": leaf.identity.parent_id, "regionId": name,
                "generationSha256": leaf.identity.generation_sha256})
        body = {"format": G.FORMAT, "formatVersion": G.FORMAT_VERSION, "regions": records,
            "parents": parents, "deduplication": "identical-complete-neural-state-only"}
        graph = G.LoadedConnectedRegions({**body, "sha256": sha(G._canonical(body))}, decoder, hub,
            {}, {}, [], {}, nested={} if nested is None else nested)
        return cfg, graph

    def graph(self, *, nested=False, copy_from=None):
        number = len(self.leaves)
        # Genuine fresh numeric destinations are constructed from the source
        # DATA config/identity, not relabelled after birth. No Complete/source
        # authority, old executable capsule or caller verifier is substituted.
        leaves = [self.leaf(number + index, source=None if copy_from is None else copy_from.decoder.regions[index])
            for index in range(2)]
        if nested:
            inner_cfg, inner = self.connected(leaves)
            wrapper = object.__new__(R.NativeRegion); torch.nn.Module.__init__(wrapper)
            wrapper.config, wrapper.identity = inner_cfg, R.RegionIdentity("operator-nested", "operator-nested-parent", sha(b"nested"))
            self.retained_roles(wrapper, inner_cfg, inner.decoder, inner.modalities,
                torch.Generator(device="cpu").manual_seed(881))
            third = self.leaf(number + 2)
            cfg, graph = self.connected([wrapper, third], nested={wrapper.identity.region_id: inner})
        else: cfg, graph = self.connected(leaves)
        brain = object.__new__(B.AdaptiveBrain)
        brain.config, brain.decoder, brain.modalities = cfg, graph.decoder, graph.modalities
        brain.core_pager, brain.resource_policy, brain._connected_regions = self.pager, self.policy, graph
        brain.brain_id, brain.device, brain.counters = "standard-connected-operators", torch.device("cpu"), {"training_steps": 0}
        brain._live_paging_cache_directory = self.root / "derivative"
        self.graphs.append((brain, graph))
        prefix = "operator%d." % len(self.graphs)
        self.pager.bind_names(((prefix + "decoder.", graph.decoder), (prefix + "modalities.", graph.modalities)))
        S.bind_connected_standard_sensory(brain, graph)
        graph.decoder.eval()
        return brain, graph

    def frame(self, decoder, *, activity=None, branch=None):
        frame = I.GenerationInvocation((name, node) for name, node in decoder.named_modules() if isinstance(node, I.GenerationMetadataOwner))
        if branch is not None: frame.connected_standard_best_pick_binding = C.ConnectedStandardBestPickBinding(decoder, branch)
        if activity is not None: frame.state_for(decoder)[C.ACTIVITY_FIELD] = activity
        self.frames.append(frame)
        return frame

    @torch.no_grad()
    def step(self, decoder, frame, ids, *, frontier=None, start=0, cache=None, cue=None,
            exact_count=0, exact_proof=None, commit=True, uncached=False):
        window = ids if type(ids) is torch.Tensor else torch.tensor([ids], dtype=torch.long)
        frontier = window.shape[1] - exact_count + start if frontier is None else frontier
        with frame.activate(), self.working.activate():
            cohort = C.invocation_activity(decoder)
            cohort.prepare(window, generated_length=frontier, window_start=start,
                exact_count=exact_count, exact_proof=exact_proof, cue=cue)
            old = tuple(activity.history._root for activity in cohort.activities)
            if uncached:
                logits, state = decoder._isolated_generation_logits(window, cue)
                new_cache = None
            else:
                logits, new_cache = decoder._generation_step(window, cue, cache)
                self.caches.append(new_cache)
                state = decoder.last_generation_neural_state
            self.assertEqual(tuple(activity.history._root for activity in cohort.activities), old)
            if commit: C.commit_generation_result(state)
            return logits, new_cache, cohort, state

    def state_signature(self, cohort):
        return tuple((activity.history.source_frontier, activity.history.transition_frontier,
            activity.history._root.revision, activity.history._root.state.activity.clone(),
            activity.history._root.state.recent_input.clone()) for activity in cohort.activities)

    def tape_return_fault(self, invoke, *, seam):
        """Actual canonical reserve commits; its RETURN ACK then raises.

        The fault is not a substituted lease/factory. The newly issued exact
        lower lease must stay owned by an ALREADY retained tape shell, then
        only that real pending token may be retired. No whole-RAM-zero claim.
        """
        observed = []
        code = O.ResourcePolicy.reserve_ram.__code__
        def profile(frame, event, lease):
            if (event != "return" or frame.f_code is not code or observed
                    or frame.f_locals.get("operation") != "Standard connected exact readout/source-witness tape metadata"):
                return
            parent, tape, retained = frame.f_back, None, False
            while parent is not None:
                if parent.f_code is C._ReadoutTape.__init__.__code__: tape = parent.f_locals["self"]
                if tape is not None and seam == "constructor" and parent.f_code is C._LeafStream.__init__.__code__:
                    retained = parent.f_locals["self"].tape is tape
                if tape is not None and seam == "fork" and parent.f_code is C.ConnectedStandardActivity._fork_admitted.__code__:
                    retained = any(value is tape for value in parent.f_locals["result"]._building_tapes)
                if tape is not None and seam == "from_record" and parent.f_code is C.ConnectedStandardActivityImage.bind_verified.__code__:
                    retained = any(value is tape for value in parent.f_locals["result"]._building_tapes)
                parent = parent.f_back
            observed.append((tape, retained, lease))
            raise OSError("controlled actual tape metadata RETURN acknowledgement loss")
        previous = sys.getprofile(); sys.setprofile(profile)
        try:
            with self.assertRaisesRegex(OSError, "tape metadata RETURN"): invoke()
        finally: sys.setprofile(previous)
        self.assertEqual(len(observed), 1)
        tape, retained, lease = observed[0]
        self.assertTrue(retained); self.assertIsNotNone(tape)
        self.assertTrue(tape.closed); self.assertFalse(tape.admission_pending)
        self.assertIsNone(tape.known_admission_lease)
        self.assertIsNotNone(tape.admission_error)
        self.assertNotIn(lease._lease.token, self.ram_rows())

    @torch.no_grad()
    def test_real_flat_forward_uses_original_peer_temporal_and_standard_owners_without_process_rng(self):
        before_rng = torch.get_rng_state().clone()
        brain, graph = self.graph()
        routes = C.connected_standard_routes(brain.decoder)
        seen = []
        codes = {M.OmniDecoder._forward_bounded.__code__, R.NativeRegion.condition.__code__,
            type(routes[0].require()[1]).step.__code__, R.RegionExchange.forward.__code__}
        def profile(frame, event, _value):
            if event == "call" and frame.f_code in codes: seen.append((frame.f_code, id(frame.f_locals.get("self"))))
        previous = sys.getprofile(); sys.setprofile(profile)
        try:
            output = brain.decoder(torch.tensor([[1, 65, 66]]), memory_bias=torch.ones(1, brain.config.d_model) * .1)
        finally: sys.setprofile(previous)
        self.assertTrue(bool(torch.isfinite(output["logits"]).all()))
        self.assertEqual(output["hidden"].shape, (1, 3, 8))
        self.assertFalse(any(code is M.OmniDecoder._forward_bounded.__code__ for code, _owner in seen))
        self.assertEqual(sum(code is R.NativeRegion.condition.__code__ for code, _owner in seen), 2)
        for route in routes:
            decoder, runtime = route.require(brain.decoder)
            self.assertEqual(sum(owner == id(runtime) for code, owner in seen if code is type(runtime).step.__code__), 3)
            self.assertIs(S.sensory_feedback_for(decoder.standard_regional.sensory._connected_binding.hub().vision), runtime.sensory)
        self.assertNotIn("standard_regional", brain.decoder._modules)
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.limits()

    @torch.no_grad()
    def test_cached_prefix_shift_changed_cue_preserve_frontier_and_unissued_exact_input_refuses(self):
        brain, _graph = self.graph()
        decoder = brain.decoder
        left, right = self.frame(decoder), self.frame(decoder)
        a, cache, cohort, _state = self.step(decoder, left, [1, 65])
        b, _none, other, _ = self.step(decoder, right, [1, 65], uncached=True)
        self.assertTrue(torch.equal(a, b))
        a, cache, cohort, _ = self.step(decoder, left, [1, 65, 66], cache=cache)
        b, _, other, _ = self.step(decoder, right, [1, 65, 66], uncached=True)
        self.assertTrue(torch.equal(a, b))
        cue = torch.tensor([[.1, -.2, .3, -.4, .4, -.3, .2, -.1]])
        a, cache, cohort, _ = self.step(decoder, left, [65, 66, 67], frontier=4, start=1, cache=cache, cue=cue)
        b, _, other, _ = self.step(decoder, right, [65, 66, 67], frontier=4, start=1, cue=cue, uncached=True)
        self.assertTrue(torch.equal(a, b))
        for x, y in zip(self.state_signature(cohort), self.state_signature(other)):
            self.assertEqual(x[:3], y[:3]); self.assertTrue(torch.equal(x[3], y[3])); self.assertTrue(torch.equal(x[4], y[4]))
        before = [activity.history.transition_frontier for activity in cohort.activities]
        changed = -cue
        self.step(decoder, left, [65, 66, 67], frontier=4, start=1, cache=cache, cue=changed)
        self.assertEqual([activity.history.transition_frontier for activity in cohort.activities], before)
        # A real memory-snapshot/Worker admission is outside this operator
        # harness. Do not fabricate matching SHA strings to pretend otherwise.
        with self.assertRaises(ValueError):
            self.step(decoder, left, [90, 65, 66, 67], frontier=4, start=1, exact_count=1, cue=changed)
        self.assertEqual([activity.history.transition_frontier for activity in cohort.activities], before)
        self.limits()

    @torch.no_grad()
    def test_nested_root_qualifies_three_original_leaves_and_one_private_branch_contribution(self):
        brain, _graph = self.graph(nested=True)
        decoder = brain.decoder
        frame = self.frame(decoder, branch="numeric-best-pick-branch")
        logits, _cache, cohort, _state = self.step(decoder, frame, [1, 65, 66])
        self.assertEqual([route.indices for route in cohort.routes], [(0, 0), (0, 1), (1,)])
        self.assertEqual([activity.history.source_frontier for activity in cohort.activities], [3, 3, 3])
        self.assertTrue(all(activity.history._root.state.branches is not None for activity in cohort.activities))
        self.assertTrue(bool(torch.isfinite(logits).all()))
        prompt = torch.tensor([[1, 65, 66]])  # actual input; NO sampled/generated reply is fabricated
        contribution = L.snapshot_connected_contribution(frame, decoder, prompt, brain=brain)
        self.assertEqual(len(contribution["leaves"]), 3)
        frame.close_ultra_activity()
        L.validate_connected_contribution(contribution, decoder, generated=prompt)
        changed = dict(contribution, leaves=list(contribution["leaves"][:-1]))
        with self.assertRaises(ValueError): L.validate_connected_contribution(changed, decoder, generated=prompt)
        self.limits()

    @torch.no_grad()
    def test_all_leaf_commit_precedes_cleanup_fault_and_same_owner_retry_does_not_republish(self):
        brain, _graph = self.graph()
        frame = self.frame(brain.decoder)
        self.step(brain.decoder, frame, [1, 65])
        _logits, _cache, cohort, state = self.step(brain.decoder, frame, [1, 65, 66], commit=False)
        old = [activity.history._root for activity in cohort.activities]
        group = cohort.pending
        publications = []
        code = C._ConnectedSelection.publish.__code__
        def lost_point_ack(frame, event, _value):
            if event == "return" and frame.f_code is code and frame.f_locals.get("self") is cohort._selection:
                publications.append(cohort._selection.point)
                raise OSError("controlled actual selected-point RETURN acknowledgement loss")
        previous = sys.getprofile(); sys.setprofile(lost_point_ack)
        try:
            with self.assertRaises(C.StandardRegionalCleanupError) as ack: C.commit_generation_result(state)
        finally: sys.setprofile(previous)
        self.assertTrue(ack.exception.committed)
        self.assertIs(cohort._selection.point, group.point)
        self.assertEqual(tuple(activity.history._root for activity in cohort.activities), group.point.roots)
        self.assertTrue(all(trial.closed and trial.candidate is None for trial in group.trials))
        group.close()  # known selected point: MUST NOT retire any newly accepted leaf
        self.assertTrue(all(root.state is not None for root in group.point.roots))
        real_close, seen = H._HistoryRoot.close, []
        def refuse(owner):
            if owner is old[1] and not seen:
                seen.append(True)
                self.assertTrue(all(activity.history._root is not original for activity, original in zip(cohort.activities, old)))
                raise OSError("controlled real displaced-root cleanup refusal")
            return real_close(owner)
        with patch.object(H._HistoryRoot, "close", new=refuse):
            with self.assertRaises(C.StandardRegionalCleanupError) as caught: group.commit()
        self.assertIs(caught.exception.retirement_owner, cohort); self.assertTrue(caught.exception.committed)
        accepted = [activity.history._root for activity in cohort.activities]
        with self.assertRaises(RuntimeError): cohort.portable()
        cohort.settle_unselected()
        self.assertEqual([activity.history._root for activity in cohort.activities], accepted)
        self.assertEqual([activity.history.source_frontier for activity in cohort.activities], [3, 3])
        image = cohort.portable(); self.images.append(image); image.record()
        self.assertEqual(seen, [True])
        self.assertEqual(publications, [group.point])  # retry did cleanup, never a second CAS
        self.limits()

    @torch.no_grad()
    def test_strided_source_inventory_is_callback_free_and_actual_prepared_reader_detects_alias_edit(self):
        brain, _graph = self.graph()
        frame = self.frame(brain.decoder)
        ids = torch.tensor([[1, 65, 66], [1, 67, 68]])[:, :2]
        cue = torch.tensor([[.1] * 10, [.2] * 10])[:, :8]
        self.assertFalse(ids.is_contiguous()); self.assertFalse(cue.is_contiguous())
        self.step(brain.decoder, frame, ids, cue=cue)
        with frame.activate(): cohort = C.invocation_activity(brain.decoder)
        reader = cohort.activities[0].runtime._source_reader
        code, calls = O.ResourcePolicy.reserve_ram.__code__, []
        def profile(frame, event, _value):
            if event == "call" and frame.f_code is code: calls.append(True)
        previous = sys.getprofile(); sys.setprofile(profile)
        try: leaves = tuple(tensor_leaves(cohort))
        finally: sys.setprofile(previous)
        self.assertTrue(leaves); self.assertEqual(calls, [])
        before = fingerprint(cohort, device_read=reader)
        with self.assertRaises(ValueError): fingerprint(cohort)
        with self.assertRaises(ValueError): fingerprint(cohort, device_read=type("ForeignReader", (), {"digest": lambda *_: "0" * 64})())
        original = cohort._selection.point
        self.tape_return_fault(lambda: self.step(brain.decoder, frame,
            torch.tensor([[1, 65, 66], [1, 67, 68]]), cue=cue), seam="constructor")
        self.assertIs(cohort._selection.point, original)
        self.tape_return_fault(cohort.fork, seam="fork")
        self.assertIs(cohort._selection.point, original)
        image = cohort.portable(); self.images.append(image)
        self.tape_return_fault(lambda: image.bind_verified(brain.decoder), seam="from_record")
        self.assertIs(cohort._selection.point, original)
        before = fingerprint(cohort, device_read=reader)
        cue.data[0, 0] += .5
        self.assertNotEqual(before, fingerprint(cohort, device_read=reader))
        with frame.activate():
            with self.assertRaises(ValueError): cohort.activities[0].source.validate()
        self.limits()

    @torch.no_grad()
    def test_closed_cursor_codec_rebinds_fresh_numeric_owners_and_never_reuses_old_process_tape_epoch(self):
        brain, graph = self.graph()
        frame = self.frame(brain.decoder)
        inputs = torch.tensor([[1, 65]])
        self.step(brain.decoder, frame, inputs)
        with frame.activate():
            cursor = NativeGenerationCursor.capture(generated=inputs, input_length=2, memory_bias=None, cache=None,
                entropies=[], generator=torch.Generator().manual_seed(71), text_boundaries=None,
                last_text_boundary=2, emission_start=2, token_budget=4, options={"seed": 71}, decoder=brain.decoder)
        self.cursors.append(cursor)
        directory = self.root / "cursor-wire"; directory.mkdir()
        writer = ExecutionStateWriter(directory, policy=self.policy)
        tree = writer.encode(cursor)
        self.assertEqual(tree["kind"], "connected-standard-generation-v1")
        target, target_graph = self.graph(copy_from=graph)
        state_path = self.root / "strict-connected-numeric.safetensors"
        state = brain.decoder.state_dict(keep_vars=True)
        size = sum(value.numel() * value.element_size() for value in state.values()) + O.MIB
        held = self.policy.reserve_spill(size, "numeric connected strict native16 operator state")
        try: atomic_save_tensors_bounded(state_path, state, spill_lease=held)
        finally: held.backing_closed(); held.release()
        source_hash = tensor_checksum(state.values())
        self.assertIsNot(target.decoder, brain.decoder)
        load_module_bounded(target.decoder, BoundedTensorFile(state_path), "")
        self.assertEqual(tensor_checksum(target.decoder.state_dict(keep_vars=True).values()), source_hash)
        reader = ExecutionStateReader(directory, writer.files, pager=self.working, device="cpu", policy=self.policy)
        try:
            restored = reader.decode(tree)
            restored.bind_verified_cache(target.decoder)
            cohort = restored.connected_standard_activity
            self.assertTrue(all(entry.seal[0] == "verified-cold-numeric-rebuild" for tape in cohort.tapes for entry in tape.entries.values()))
            next_frame = self.frame(target.decoder, activity=cohort)
            del restored.connected_standard_activity  # same explicit ownership transfer, no new baseline
            self.step(target.decoder, next_frame, [1, 65, 66])
            self.assertEqual([activity.history.source_frontier for activity in cohort.activities], [3, 3])
            self.assertTrue(all(entry.seal[0] != "verified-cold-numeric-rebuild" for tape in cohort.tapes for entry in tape.entries.values()))
        finally: reader.close()
        self.limits()

    def test_one_real_root_numeric_derivative_journal_updates_both_original_leaf_owners(self):
        """REAL numeric learning/mutation, not corpus/Brain training/no-learning."""
        brain, _graph = self.graph()
        # SAME actual module-mode entry used by Brain's real learner. The
        # shared graph helper starts in eval for inference controls, where
        # native packed projections deliberately detach autograd triggers.
        brain.decoder.train()
        binding = L.learning_binding(brain)
        self.assertTrue(all(module.training for runtime in binding.runtimes for module in runtime.modules()
            if type(module) is M.PackedAdaptiveBitLinear))
        with torch.no_grad():
            for runtime in binding.runtimes:
                for module in runtime.modules():
                    if type(module) is M.PackedAdaptiveBitLinear:
                        module.fill_ternary_(1); module.online_learning_rate = 100.
        before_rng = torch.get_rng_state().clone()
        before = [tensor_checksum(runtime.state_dict(keep_vars=True).values()) for runtime in binding.runtimes]
        source = D.source_identity(("numeric operator inputs .2,-.3,.4,.1 and literal local target",), policy=self.policy)
        with D.standard_regional_learning_batch(brain, source_sha256=source) as step:
            self.assertEqual(len(step.runtimes), 2)
            self.assertTrue(all(runtime._learning_wave is step for runtime in step.runtimes))
            outputs = [runtime(torch.tensor([[[.2, -.3, .4, .1], [.4, .1, -.2, .3]]])) for runtime in step.runtimes]
            self.assertTrue(all(output.requires_grad for output in outputs))
            loss = sum((output - torch.tensor([[[.9, -.8, .7, -.6], [-.6, .7, -.8, .9]]])).square().sum() for output in outputs)
            self.assertTrue(loss.requires_grad)
            loss.backward()
            names = {row[0] for row in step.controller.database.execute("SELECT DISTINCT owner FROM derivatives")}
            self.assertTrue(any(name.startswith("decoder.regions.0.decoder.standard_regional.") for name in names))
            self.assertTrue(any(name.startswith("decoder.regions.1.decoder.standard_regional.") for name in names))
            self.assertEqual(set(step.controller.owners), set(binding.owners()))
            step.commit()
            self.assertTrue(step.committed)
            del outputs, loss
        gc.collect()
        after = [tensor_checksum(runtime.state_dict(keep_vars=True).values()) for runtime in binding.runtimes]
        self.assertTrue(all(old != new for old, new in zip(before, after)))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(all(runtime._learning_wave is None for runtime in binding.runtimes))
        self.assertEqual(brain.counters["training_steps"], 0)  # no fabricated outer Brain training receipt
        self.limits()


if __name__ == "__main__": unittest.main()
