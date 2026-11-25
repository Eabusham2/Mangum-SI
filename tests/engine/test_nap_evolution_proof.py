"""Direct existing-core proof components. No full brain is created or run.

Receipt fixtures are DATA tests, not learning/quality evidence. Native source
tests use tiny real packed operators and independently protected checksums.
"""
import copy
import hashlib
import random
from contextlib import nullcontext, ExitStack
from types import SimpleNamespace
import unittest
import importlib
from unittest.mock import patch

from omni_core import nap_evolution_proof as P
from omni_core.nap import NapRecipe


def sha(value): return hashlib.sha256(value.encode()).hexdigest()


class Policy:
    def reserve_ram(self, _size, _purpose): return nullcontext()


def recipe():
    return NapRecipe(teacher_steps=1, consolidation_steps=4, teacher_samples=2, update_intervals=(1, 2, 4),
        dream_candidates=3, dream_greedy=1, dream_random=1, inner_steps=1, generator_steps=1)


def geometry():
    targets = ["decoder.blocks.0.feed_forward.down", "decoder.blocks.0.feed_forward.up", "decoder.output"]
    owners = [{"name": "0.blocks.0.feed_forward.down", "shape": [4, 8], "bias": False, "family": "standard"},
              {"name": "0.blocks.0.feed_forward.up", "shape": [16, 4], "bias": False, "family": "standard"},
              {"name": "0.output", "shape": [4, 4], "bias": False, "family": "standard"}]
    return {"family": "standard", "modelGraph": [{"path": "decoder.blocks.0.feed_forward",
        "type": "omni_core.model.SwiGLU", "children": ["up", "down"], "geometry": {}}],
        "nativeOwners": [{"name": path, "paths": [path], "shape": owner["shape"], "bias": False, "format": "native16"}
                         for path, owner in zip(targets, owners)],
        "targetPaths": targets, "targetAliases": targets, "selectedOwners": owners,
        "targetOwnerNames": [owner["name"] for owner in owners], "selectedParallelTensors": {},
        "protectedParallelLayouts": {}, "growth": None, "legacyNapState": None,
        "unselectedParameterSha256": sha("unchanged-unselected")}


def group_definitions():
    return [{"groupId": "fast", "period": 1, "targetIndices": [2]},
            {"groupId": "slow", "period": 4, "targetIndices": [0, 1]}]


def clock_fixture(clock_id, role, phases, source_hashes, teacher_hashes, baseline, *, policy_hashes=None, unchanged_groups=()):
    """Independent DATA oracle for the real issued-window receipt protocol."""
    specs = P._groups(baseline["timescaleGroups"], baseline["nativeGeometry"], baseline["recipe"])
    if role == "teacher": specs = {"fast": specs["fast"]}
    states = {name: sha(clock_id + name + ":before") for name in specs}
    pending = {name: [] for name in specs}
    chains = {name: P._CHAIN_SEED for name in specs}
    captures, commits = [], []
    def commit(name, partial):
        window = pending[name]; count = len(window)
        before = states[name]; end = window[-1]["observation"]
        after = before if name in unchanged_groups else sha(before + ":" + str(end))
        update = {"loss": .5 * count, "terms": 2 * count, "applied": True,
            "sourceSha256": sha(clock_id + name + ":publication:" + str(end)),
            "beforeSelectedSha256": before, "afterSelectedSha256": after, "changed": before != after,
            "targetPathsSha256": specs[name]["targetPathsSha256"], "selectedOwnersSha256": specs[name]["selectedOwnersSha256"]}
        commits.append({"groupId": name, "firstObservation": window[0]["observation"], "lastObservation": end,
            "observationCount": count, "partialFlush": partial, "captureIds": [row["captureId"] for row in window],
            "accumulatedSourcesSha256": chains[name], "accumulatedGradientSha256": sha(clock_id + name + ":sum:" + str(end)),
            "teacherSources": sorted({row["teacherSourceSha256"] for row in window if row["teacherSourceSha256"] is not None}),
            "nativeUpdate": update})
        states[name] = after; pending[name] = []
    for index, phase in enumerate(phases, 1):
        identity = "capture-" + clock_id.replace(":", "-") + "-" + str(index)
        digest = sha(identity + ":gradient")
        policy = policy_hashes[index - 1] if policy_hashes is not None and policy_hashes[index - 1] is not None else sha(identity + ":policy")
        contributions = []
        for name, spec in specs.items():
            if not pending[name]: chains[name] = P._CHAIN_SEED
            chains[name] = hashlib.sha256((chains[name] + identity + digest).encode()).hexdigest()
            contributions.append({"groupId": name, "selectedSourceSha256": states[name],
                "observationCount": len(pending[name]) + 1, "accumulatedSourcesSha256": chains[name]})
        row = {"observation": index, "phase": phase, "sourceSha256": source_hashes[index - 1],
            "teacherSourceSha256": teacher_hashes[index - 1], "captureId": identity,
            "captureDigestSha256": digest, "captureSourceSha256": policy, "loss": .5, "terms": 2, "contributions": contributions}
        captures.append(row)
        for name in specs: pending[name].append(row)
        for name, spec in specs.items():
            if index % spec["period"] == 0: commit(name, False)
    for name in specs:
        if pending[name]: commit(name, True)
    return {"clockId": clock_id, "role": role, "observations": len(captures), "captures": captures,
        "commits": commits, "completed": True, "pendingObservations": 0}


def rebuild_timescales(training, baseline, *, unchanged_groups=()):
    nap = training["nap"]; teacher, transfer, dream = nap["teacherAdaptation"], nap["consolidation"], nap["dreaming"]
    n, m = transfer["steps"], dream["generatorSftSteps"]
    positive = [trial["sampleSha256"] for trial in dream["innerTrials"] if trial["reward"] == 1]
    candidate = clock_fixture("candidate", "candidate", ["integration"] * n + ["dream-sft"] * m,
        transfer["sampleSources"] + [P.proof_sha256(positive)] * m,
        [teacher["frozenSourceSha256"]] * n + [None] * m, baseline,
        policy_hashes=transfer["samplePolicySources"] + [None] * m, unchanged_groups=unchanged_groups)
    clocks = [candidate, clock_fixture("teacher", "teacher", ["teacher-source"] * teacher["steps"],
        [P.proof_sha256(baseline["sourceTextSha256"])] * teacher["steps"], [None] * teacher["steps"], baseline)]
    for trial in dream["innerTrials"]:
        clocks.append(clock_fixture(trial["clockId"], "trial", ["dream-trial"] * trial["steps"],
            [trial["sampleSha256"]] * trial["steps"], [None] * trial["steps"], baseline))
    results = []
    for group in baseline["timescaleGroups"]:
        rows = [row for row in candidate["commits"] if row["groupId"] == group["groupId"]]
        transfers = [row for row in rows if row["teacherSources"]]
        results.append({"groupId": group["groupId"], "publications": len(rows),
            "changedPublications": sum(row["nativeUpdate"]["changed"] for row in rows),
            "transferPublications": len(transfers),
            "changedTransferPublications": sum(row["nativeUpdate"]["changed"] for row in transfers)})
    nap["timescales"] = {"completed": True, "scope": "nap-only", "mechanism": "accumulated-native-gradients",
        "ordinaryLearningChanged": False, "recyclingPerformed": False, "groups": copy.deepcopy(baseline["timescaleGroups"]),
        "clocks": clocks, "groupResults": results, "transferQualityVerified": False}
    training["steps"] = len(candidate["commits"])


def fixture(*, unchanged_groups=()):
    value = geometry(); settings = P._recipe(recipe())
    tensors = {"core:decoder.blocks.0.feed_forward.up._packed_forward_weight": {"shape": [16, 1], "dtype": "torch.uint8"},
               "core:decoder.blocks.0.feed_forward.down._packed_forward_weight": {"shape": [4, 2], "dtype": "torch.uint8"},
               "core:decoder.output._packed_forward_weight": {"shape": [4, 1], "dtype": "torch.uint8"}}
    signature = {"headGeometry": {"d_model": 4}, "protectedGeometry": {"vocab_size": 256}, "layers": 1,
        "fixedTensors": copy.deepcopy(tensors), "tensorInventory": copy.deepcopy(tensors)}
    baseline = P._seal({"format": P.BASELINE_FORMAT, "version": P.VERSION, "brainId": "parent",
        "parentParameterSha256": sha("parent"), "sourceTextSha256": [sha("source")], "inputTokens": 6,
        "developmentSha256": sha("dev"), "finalHoldoutBenchmarkSha256": sha("holdout"), "recipe": settings,
        "signature": signature, "nativeGeometry": value, "timescaleGroups": group_definitions()})
    teacher = {"completed": True, "steps": 1, "clockId": "teacher", "targetPaths": [value["targetPaths"][2]],
        "sourceParameterSha256": sha("parent"), "frozenSourceSha256": sha("adapted-teacher")}
    consolidation = {"completed": True, "steps": 4, "clockId": "candidate", "firstObservation": 1, "lastObservation": 4,
        "sampleSources": [sha("sample" + str(i)) for i in range(4)],
        "samplePolicySources": [sha("sample-policy" + str(i)) for i in range(4)], "teacherSamples": 2,
        "onPolicyRollouts": 4, "sampledTokens": 8, "semanticJudgments": 4, "meanImitationReward": .5,
        "meanGradientSurrogate": .5, "existingCoreParametersUpdated": True, "samplePolicyRecheckedBeforeEachStep": True, "teacherFrozen": True}
    dream = {"completed": True, "generated": 3, "selected": 2, "greedySelected": 1, "randomSelected": 1, "accepted": 1,
        "innerTrials": [{"sampleIndex": 0, "sampleSha256": sha("same-draw"), "baselineLoss": 2., "trialLoss": 1.,
                        "reward": 1, "steps": 1, "clockId": "trial:0"},
                       {"sampleIndex": 1, "sampleSha256": sha("same-draw"), "baselineLoss": 2., "trialLoss": 3.,
                        "reward": 0, "steps": 1, "clockId": "trial:1"}],
        "generatorSftSteps": 1, "generatorClockId": "candidate", "generatorFirstObservation": 5, "generatorLastObservation": 5,
        "generatorUpdateReason": "positive-performance-reward-trajectories", "selectionUsesActualNativeGradients": True,
        "developmentSha256": sha("dev"), "finalHoldoutsUsedForSelection": False,
        "routingMode": "single-existing-path", "extraExpertDraws": 0}
    training = {"mode": P.METHOD, "promoted": True, "steps": 0, "parameterChecksumBefore": sha("parent"),
        "parameterChecksumAfter": sha("candidate"), "allRequestedWindowsCompleted": True, "meanLoss": .5,
        "nap": {"method": P.METHOD, "completed": True, "sameBrain": True, "finalHoldoutsUntouched": True,
            "placement": "existing-native-core", "modelTopologyPreserved": True, "addedMemoryLayerCount": 0,
            "existingParametersUpdated": True, "targetPaths": value["targetPaths"], "recipe": settings, "seed": 1,
            "teacherAdaptation": teacher, "consolidation": consolidation, "dreaming": dream,
            "developmentSha256": sha("dev"), "finalHoldoutBenchmarkSha256": sha("holdout"),
            "practiceTextSha256": [sha("practice")], "originalBrainPublished": False, "improvementEstablished": False,
            "publicationRequiresIndependentEvaluation": True}}
    rebuild_timescales(training, baseline, unchanged_groups=unchanged_groups)
    return baseline, training, value, signature


class NapEvolutionProofCases(unittest.TestCase):
    def sealed(self):
        baseline, training, value, signature = fixture()
        candidate = SimpleNamespace(resource_policy=Policy(), parameter_checksum=lambda: sha("candidate"))
        with patch.object(P, "_live_geometry", return_value=value), patch.object(P, "_capture_groups", return_value=group_definitions()):
            proof = P.seal_nap_training(candidate, signature, training, baseline, candidate_id="candidate",
                state_checksum=sha("state"), metadata_sha256=sha("metadata"))
        return baseline, training, value, signature, candidate, proof

    def test_direct_core_complete_receipt_and_candidate_only_step_count(self):
        baseline, training, value, signature, candidate, proof = self.sealed()
        self.assertEqual(proof["version"], 3)
        self.assertEqual((proof["learningUpdates"], proof["changedLearningUpdates"]), (7, 7))
        self.assertTrue(P.verify_nap_proof_bindings(training, baseline, proof, candidate_id="candidate",
            state_checksum=sha("state"), metadata_sha256=sha("metadata")))
        with patch.object(P, "_live_geometry", return_value=value), patch.object(P, "_capture_groups", return_value=group_definitions()):
            self.assertTrue(P.verify_nap_training(candidate, signature, training, baseline, proof,
                candidate_id="candidate", state_checksum=sha("state"), metadata_sha256=sha("metadata")))

    def test_current_checker_rejects_old_memory_growth_proofs_but_read_only_reader_preserves_data(self):
        baseline, training, _value, _signature, _candidate, proof = self.sealed()
        for version in (1, 2):
            legacy = P._seal({**{key: value for key, value in proof.items() if key != "sha256"}, "version": version})
            old = P.read_legacy_nap_proof(legacy)
            self.assertFalse(old["promotable"]); self.assertEqual(old["proof"], legacy)
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "schema|version"):
                P.verify_nap_proof_bindings(training, baseline, legacy, candidate_id="candidate",
                    state_checksum=sha("state"), metadata_sha256=sha("metadata"))

    def test_wrong_selected_owner_paths_and_helper_counter_inflation_are_rejected(self):
        baseline, training, *_ = fixture()
        for kind in ("paths", "owners", "steps", "memory"):
            changed = copy.deepcopy(training)
            if kind in ("paths", "owners"):
                changed["nap"]["timescales"]["clocks"][0]["commits"][0]["nativeUpdate"]["targetPathsSha256" if kind == "paths" else "selectedOwnersSha256"] = sha("foreign")
            elif kind == "steps": changed["steps"] += 1
            else: changed["nap"]["addedMemoryLayerCount"] = 1
            with self.subTest(kind=kind), self.assertRaises(ValueError): P._completed_training(changed, baseline)

    def test_helper_only_changes_do_not_complete_direct_core_learning(self):
        baseline, training, *_ = fixture(unchanged_groups=("fast", "slow"))
        with self.assertRaisesRegex(ValueError, "changed no original|helper|no-op"): P._completed_training(training, baseline)

    def test_original_layers_owner_shapes_legacy_memory_and_unselected_bytes_are_protected(self):
        baseline, _training, value, signature = fixture()
        for kind in ("layer", "owner", "legacy", "unselected", "foreign-tensor"):
            current, actual = copy.deepcopy(signature), copy.deepcopy(value)
            if kind == "layer": actual["modelGraph"].append({"path": "decoder.added", "type": "foreign", "children": [], "geometry": {}})
            elif kind == "owner": actual["nativeOwners"][0]["shape"] = [8, 8]
            elif kind == "legacy": actual["legacyNapState"] = {"invented": True}
            elif kind == "unselected": actual["unselectedParameterSha256"] = sha("changed-other-owner")
            else: current["tensorInventory"]["core:decoder.new.weight"] = {"shape": [1], "dtype": "uint8"}
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                P._compatible(baseline["nativeGeometry"], actual, baseline["signature"], current, baseline["recipe"])

    def test_genuine_selected_native_page_evolution_is_allowed_but_unknown_page_format_is_not(self):
        from omni_core.packed_connections import CONTACT_PAGE_CAPACITY
        baseline, _training, value, signature = fixture()
        name = "core:" + value["targetPaths"][0] + ".parallel_connections.pages.w_r0_p0._packed_sign"
        spec = {"shape": [1, CONTACT_PAGE_CAPACITY // 4], "dtype": "uint8"}
        current, actual = copy.deepcopy(signature), copy.deepcopy(value)
        actual["selectedParallelTensors"][name] = spec
        current["tensorInventory"][name] = current["fixedTensors"][name] = spec
        self.assertTrue(P._compatible(baseline["nativeGeometry"], actual, signature, current, baseline["recipe"]))
        actual["selectedParallelTensors"][name]["shape"] = [999]
        with self.assertRaisesRegex(ValueError, "native encoded layout"):
            P._compatible(baseline["nativeGeometry"], actual, signature, current, baseline["recipe"])

    def test_dream_routing_is_honest_for_single_path_or_existing_experts(self):
        baseline, training, *_ = fixture()
        self.assertEqual(P._completed_training(training, baseline), (7, 7))
        dream = training["nap"]["dreaming"]
        dream.update(routingMode="existing-expert-mixture", extraExpertDraws=3)
        self.assertEqual(P._completed_training(training, baseline), (7, 7))
        dream["extraExpertDraws"] = 0
        with self.assertRaisesRegex(ValueError, "routing"): P._completed_training(training, baseline)

    def test_empty_baseline_is_readable_but_cannot_complete(self):
        baseline, training, value, signature = fixture()
        source = SimpleNamespace(brain_id="parent", resource_policy=Policy(), parameter_checksum=lambda: sha("parent"))
        prepared = {"texts": (), "textSha256": frozenset(), "inputTokens": 0,
            "development": {"developmentSha256": sha("dev"), "holdoutBenchmarkSha256": sha("holdout")},
            "holdoutBenchmarkSha256": sha("holdout")}
        with patch.object(P, "_live_geometry", return_value=value), patch.object(P, "_capture_groups", return_value=group_definitions()):
            empty = P.capture_nap_baseline(source, signature, prepared, recipe=baseline["recipe"])
        self.assertEqual(empty["sourceTextSha256"], [])
        with self.assertRaisesRegex(ValueError, "no-op"): P._completed_training(training, empty)

    def test_tampered_saved_state_or_proof_is_refused_before_live_capture(self):
        baseline, training, _value, signature, candidate, proof = self.sealed()
        with self.assertRaisesRegex(ValueError, "binding"):
            P.verify_nap_proof_bindings(training, baseline, proof, candidate_id="candidate",
                state_checksum=sha("changed"), metadata_sha256=sha("metadata"))
        proof["learningUpdates"] += 1
        with patch.object(P, "_live_geometry", side_effect=AssertionError("must reject before capture")):
            with self.assertRaisesRegex(ValueError, "seal"):
                P.verify_nap_training(candidate, signature, training, baseline, proof, candidate_id="candidate",
                    state_checksum=sha("state"), metadata_sha256=sha("metadata"))

    def test_dev_recipe_incomplete_nonfinite_and_false_reward_claims_are_rejected(self):
        baseline, training, *_ = fixture()
        for kind in ("dev", "recipe", "incomplete", "nan", "reward"):
            current = copy.deepcopy(training)
            if kind == "dev": current["nap"]["developmentSha256"] = sha("different")
            elif kind == "recipe": current["nap"]["recipe"]["teacher_steps"] += 1
            elif kind == "incomplete": current["nap"]["timescales"]["clocks"][0]["commits"].pop()
            elif kind == "nan": current["nap"]["timescales"]["clocks"][0]["commits"][0]["nativeUpdate"]["loss"] = float("nan")
            else: current["nap"]["dreaming"]["innerTrials"][0]["reward"] = 0
            with self.subTest(kind=kind), self.assertRaises(ValueError): P._completed_training(current, baseline)

    def test_no_positive_dreams_retains_generator_without_fabricated_updates(self):
        baseline, training, *_ = fixture()
        dream = training["nap"]["dreaming"]
        dream["innerTrials"][0].update(trialLoss=3., reward=0)
        dream.update(accepted=0, generatorSftSteps=0, generatorFirstObservation=None, generatorLastObservation=None,
            generatorUpdateReason="no-positive-dreams;ReSTEM-retains-generator")
        rebuild_timescales(training, baseline)
        self.assertEqual(P._completed_training(training, baseline), (5, 5))

    def test_groups_are_real_disjoint_complete_owner_partitions_with_whole_ffn_pairs(self):
        baseline, _training, value, _signature = fixture()
        for mutation in ("overlap", "missing", "split-pair", "period", "order", "empty"):
            groups = group_definitions()
            if mutation == "overlap": groups[0]["targetIndices"] = [0, 2]
            elif mutation == "missing": groups[1]["targetIndices"] = [0]
            elif mutation == "split-pair": groups[0]["targetIndices"], groups[1]["targetIndices"] = [1, 2], [0]
            elif mutation == "period": groups[1]["period"] = 3
            elif mutation == "order": groups.reverse()
            else: groups[1]["targetIndices"] = []
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): P._groups(groups, value, baseline["recipe"])

    def test_clock_commits_only_due_groups_and_one_explicit_final_partial_window(self):
        baseline, training, *_ = fixture()
        original = training["nap"]["timescales"]["clocks"][0]
        self.assertEqual([(row["lastObservation"], row["partialFlush"]) for row in original["commits"] if row["groupId"] == "slow"], [(4, False), (5, True)])
        for mutation in ("early", "wrong-flush", "dropped-flush", "reordered", "extra"):
            current = copy.deepcopy(training); clock = current["nap"]["timescales"]["clocks"][0]
            slow = next(row for row in clock["commits"] if row["groupId"] == "slow")
            if mutation == "early": slow["lastObservation"] = 3
            elif mutation == "wrong-flush": slow["partialFlush"] = True
            elif mutation == "dropped-flush": clock["commits"].pop()
            elif mutation == "reordered": clock["commits"][0], clock["commits"][1] = clock["commits"][1], clock["commits"][0]
            else: clock["commits"].append(copy.deepcopy(clock["commits"][0]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): P._completed_training(current, baseline)

    def test_nondue_native_sources_cannot_change_and_published_sources_must_continue_exactly(self):
        baseline, training, *_ = fixture()
        for mutation in ("nondue", "continuity", "before-publication"):
            current = copy.deepcopy(training); clock = current["nap"]["timescales"]["clocks"][0]
            if mutation == "nondue": clock["captures"][1]["contributions"][1]["selectedSourceSha256"] = sha("changed-slow-before-due")
            elif mutation == "continuity": clock["commits"][0]["nativeUpdate"]["afterSelectedSha256"] = sha("unrelated-fast-after")
            else: clock["commits"][0]["nativeUpdate"]["beforeSelectedSha256"] = sha("not-captured-before")
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): P._completed_training(current, baseline)

    def test_single_capture_gradient_chain_sum_and_current_policy_are_bound(self):
        baseline, training, *_ = fixture()
        for mutation in ("duplicate-capture", "chain", "capture-list", "sum-loss", "sum-terms", "policy", "teacher"):
            current = copy.deepcopy(training); clock = current["nap"]["timescales"]["clocks"][0]
            if mutation == "duplicate-capture": clock["captures"][1]["captureId"] = clock["captures"][0]["captureId"]
            elif mutation == "chain": clock["captures"][1]["contributions"][1]["accumulatedSourcesSha256"] = sha("fake-chain")
            elif mutation == "capture-list": clock["commits"][4]["captureIds"].pop()
            elif mutation == "sum-loss": clock["commits"][4]["nativeUpdate"]["loss"] = .5
            elif mutation == "sum-terms": clock["commits"][4]["nativeUpdate"]["terms"] = 2
            elif mutation == "policy": clock["captures"][0]["captureSourceSha256"] = sha("off-policy")
            else: clock["commits"][4]["teacherSources"] = []
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): P._completed_training(current, baseline)

    def test_trial_and_teacher_clocks_cannot_be_counted_as_candidate_updates(self):
        baseline, training, *_ = fixture()
        for mutation in ("teacher-slow", "trial-clock", "candidate-reset", "pending", "unrelated-clock"):
            current = copy.deepcopy(training); times = current["nap"]["timescales"]
            if mutation == "teacher-slow": times["clocks"][1]["commits"][0]["groupId"] = "slow"
            elif mutation == "trial-clock": current["nap"]["dreaming"]["innerTrials"][0]["clockId"] = "candidate"
            elif mutation == "candidate-reset": current["nap"]["dreaming"]["generatorFirstObservation"] = 1
            elif mutation == "pending": times["clocks"][0]["pendingObservations"] = 1
            else: times["clocks"].append(copy.deepcopy(times["clocks"][1]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError): P._completed_training(current, baseline)

    def test_timescales_are_nap_only_no_recycling_and_no_unverified_transfer_quality_claim(self):
        baseline, training, *_ = fixture()
        for field, value in (("ordinaryLearningChanged", True), ("recyclingPerformed", True),
                             ("transferQualityVerified", True), ("scope", "always"), ("mechanism", "learning-rate-labels")):
            current = copy.deepcopy(training); current["nap"]["timescales"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): P._completed_training(current, baseline)
        current = copy.deepcopy(training)
        current["nap"]["timescales"]["groupResults"][1]["changedPublications"] += 1
        with self.assertRaisesRegex(ValueError, "totals"): P._completed_training(current, baseline)

    def test_real_slow_publication_may_quantize_to_no_change_without_claiming_semantic_transfer(self):
        baseline, training, *_ = fixture(unchanged_groups=("slow",))
        self.assertEqual(P._completed_training(training, baseline), (7, 5))
        slow = training["nap"]["timescales"]["groupResults"][1]
        self.assertEqual((slow["publications"], slow["changedPublications"], slow["transferPublications"], slow["changedTransferPublications"]), (2, 0, 1, 0))
        self.assertIs(training["nap"]["timescales"]["transferQualityVerified"], False)

    def test_claimed_large_observation_count_refuses_before_allocating_expected_clock(self):
        baseline, training, *_ = fixture()
        current = copy.deepcopy(training)
        current["nap"]["timescales"]["clocks"][0]["observations"] = (1 << 53) - 1
        with self.assertRaisesRegex(ValueError, "observations"):
            P._completed_training(current, baseline)

    def test_large_teacher_recipe_refuses_before_building_expected_phase_arrays(self):
        baseline, training, *_ = fixture()
        baseline["recipe"]["teacher_steps"] = (1 << 53) - 1
        training["nap"]["recipe"] = copy.deepcopy(baseline["recipe"])
        training["nap"]["teacherAdaptation"]["steps"] = (1 << 53) - 1
        with self.assertRaisesRegex(ValueError, "extent"):
            P._completed_training(training, baseline)

    def test_three_actual_groups_have_separate_due_counts_and_one_final_flush_phase(self):
        baseline, _training, value, _signature = fixture()
        targets = ["decoder.blocks." + str(block) + ".feed_forward." + name for block in (0, 1) for name in ("down", "up")] + ["decoder.output"]
        value["targetPaths"] = value["targetAliases"] = targets
        value["targetOwnerNames"] = ["0." + path[len("decoder."):] for path in targets]
        value["selectedOwners"] = [{"name": name, "shape": [4, 4], "bias": False, "family": "standard"} for name in value["targetOwnerNames"]]
        value["modelGraph"] = [{"path": "decoder.blocks." + str(block) + ".feed_forward", "type": "omni_core.model.SwiGLU",
            "children": ["up", "down"], "geometry": {}} for block in (0, 1)]
        baseline["nativeGeometry"] = value
        baseline["timescaleGroups"] = [{"groupId": "fast", "period": 1, "targetIndices": [4]},
            {"groupId": "medium", "period": 2, "targetIndices": [0, 1]}, {"groupId": "slow", "period": 4, "targetIndices": [2, 3]}]
        phases, sources, teachers = ["integration"] * 4 + ["dream-sft"], [sha("source")] * 5, [sha("teacher")] * 4 + [None]
        clock = clock_fixture("candidate", "candidate", phases, sources, teachers, baseline)
        specs = P._groups(baseline["timescaleGroups"], value, baseline["recipe"])
        result = P._clock(clock, specs, clock_id="candidate", role="candidate", phases=phases, source_hashes=sources, teacher_hashes=teachers)
        self.assertEqual([result[name]["publications"] for name in result], [5, 3, 2])
        self.assertEqual([(row["groupId"], row["lastObservation"]) for row in clock["commits"] if row["partialFlush"]], [("medium", 5), ("slow", 5)])

    def test_integration_must_finish_due_windows_before_dream_baselines(self):
        from dataclasses import replace
        with self.assertRaises(ValueError): replace(recipe(), consolidation_steps=3).validate()


class NativeStandardProofCases(unittest.TestCase):
    def fixture(self):
        import torch
        from torch import nn
        from omni_core.model import SwiGLU, PackedAdaptiveBitLinear
        from omni_core.brain import AdaptiveBrain
        roots = [nn.Module() for _ in range(6)]
        block = nn.Module()
        with torch.random.fork_rng():
            block.feed_forward = SwiGLU(4, 8)
            roots[0].output = PackedAdaptiveBitLinear(4, 4, bias=False)
            roots[1].protected = PackedAdaptiveBitLinear(4, 4, bias=False)
        roots[0].blocks = nn.ModuleList([block])
        brain = SimpleNamespace(**dict(zip(P._ROOTS, roots)), resource_policy=Policy(),
            _trainable_modules=lambda: tuple(roots), _learned_parameter_tensors=AdaptiveBrain._learned_parameter_tensors)
        return brain, block.feed_forward

    def signature(self, brain):
        tensors = {}
        for prefix, root in zip(P._ROOTS, brain._trainable_modules()):
            for path, node in root.named_modules():
                for name, tensor in node._buffers.items():
                    if tensor is not None and name not in node._non_persistent_buffers_set:
                        tensors["core:" + prefix + ("." + path if path else "") + "." + name] = P._tensor_spec(tensor)
        return {"headGeometry": {"d_model": 4}, "fixedTensors": tensors, "tensorInventory": dict(tensors)}

    def test_actual_existing_core_and_unselected_native_sources_with_real_parallel_page(self):
        brain, ffn = self.fixture()
        before, signature = P._live_geometry(brain), self.signature(brain)
        ffn.up.parallel_connections.add(0, 0, sign=1, strength=1)
        after = P._live_geometry(brain)
        self.assertTrue(after["selectedParallelTensors"])
        self.assertEqual(before["unselectedParameterSha256"], after["unselectedParameterSha256"])
        self.assertTrue(P._compatible(before, after, signature, self.signature(brain), P._recipe(recipe())))
        brain.memory_bridge.protected.parallel_connections.add(0, 0, sign=1, strength=1)
        changed = P._live_geometry(brain)
        self.assertNotEqual(after["unselectedParameterSha256"], changed["unselectedParameterSha256"])
        with self.assertRaisesRegex(ValueError, "unselected|geometry"):
            P._compatible(after, changed, self.signature(brain), self.signature(brain), P._recipe(recipe()))

    def test_actual_model_append_and_unknown_selected_buffer_are_refused(self):
        import torch
        from torch import nn
        brain, ffn = self.fixture()
        before, signature = P._live_geometry(brain), self.signature(brain)
        brain.decoder.unrelated = nn.Identity()
        with self.assertRaisesRegex(ValueError, "geometry"):
            P._compatible(before, P._live_geometry(brain), signature, self.signature(brain), P._recipe(recipe()))
        ffn.up.register_buffer("foreign", torch.zeros(1))
        with self.assertRaisesRegex(ValueError, "undeclared persistent tensor"): P._live_geometry(brain)

    def test_group_proof_is_derived_from_actual_existing_ffn_pairs_and_head(self):
        brain, _ffn = self.fixture()
        live = P._live_geometry(brain)
        groups = P._capture_groups(brain, live, P._recipe(recipe()))
        self.assertEqual(groups, group_definitions())
        self.assertEqual(live["targetOwnerNames"], ["0.blocks.0.feed_forward.down", "0.blocks.0.feed_forward.up", "0.output"])


from tests.engine import test_basic_learning as _Basic


class NativeBasicProofCases(unittest.TestCase):
    setUpClass = classmethod(_Basic.BasicLearningCases.setUpClass.__func__)
    retire_native = classmethod(_Basic.BasicLearningCases.retire_native.__func__)
    setUp = _Basic.BasicLearningCases.setUp
    retire_scratch = _Basic.BasicLearningCases.retire_scratch
    pager = _Basic.BasicLearningCases.pager
    bind_activity = _Basic.BasicLearningCases.bind_activity
    born = _Basic.BasicLearningCases.born

    def test_actual_basic_owner_classification_and_unselected_bytes_ignore_selected_updates_rng_and_epochs(self):
        import torch
        from omni_core.basic_learning import basic_packed_online_step
        domain = self.born(declarations=(
            _Basic.F.BasicMatrixDeclaration("selected", _Basic.BasicOwnerLayout(2, 3), .125),
            _Basic.F.BasicMatrixDeclaration("protected", _Basic.BasicOwnerLayout(2, 3), .125)))
        selected, protected = domain._owners["selected"], domain._owners["protected"]
        self.assertEqual(P._unselected_roots((domain.root,), (selected,)), (protected,))
        inert = SimpleNamespace()
        before = P._unselected_sha256(inert, (domain.root,), (selected,), "basic")
        def change(owner):
            with basic_packed_online_step((domain.root,), learning_rate=1.) as step:
                step.freeze_parameters_except((owner,))
                inputs = torch.ones((2, 3), requires_grad=True)
                output = owner(inputs); loss = output.sum() * 100.; loss.backward()
                inputs.grad = None; output = loss = None
        change(selected)
        self.assertEqual(P._unselected_sha256(inert, (domain.root,), (selected,), "basic"), before)
        change(protected)
        self.assertNotEqual(P._unselected_sha256(inert, (domain.root,), (selected,), "basic"), before)


from tests.engine import test_ultra_native_neural_state as _Ultra


class NativeUltraProofCases(unittest.TestCase):
    setUp = _Ultra.JointNeuralCases.setUp
    cleanup = _Ultra.JointNeuralCases.cleanup
    fixture = _Ultra.JointNeuralCases.fixture
    alter = staticmethod(_Ultra.JointNeuralCases.alter)

    def test_full_real_registry_exclusion_retains_other_projections_cortex_and_substrate(self):
        fingerprint = importlib.import_module(_Ultra.PACKAGE + ".ultra_native_fingerprint")
        connections = importlib.import_module(_Ultra.PACKAGE + ".ultra_connections")
        memory_type = importlib.import_module(_Ultra.PACKAGE + ".ultra_substrate").UltraNeuralSubstrate
        result, _adapter, _store = self.fixture(cortical=True)
        memory = memory_type(16, 19, owner_id="proof:retained-memory", resources=self.ledger.hooks())
        self.addCleanup(memory.close)
        memory.learn("small blue signal")
        roots, selected = (result.module, memory), result.owners[0]
        self.assertEqual(fingerprint.ultra_native_checksum(roots),
            fingerprint.ultra_native_checksum_except_projections(roots, ()))
        before = fingerprint.ultra_native_checksum_except_projections(roots, (selected,))
        sign = selected.matrix.contact(0, 0).sign
        selected.apply_weight_space_updates((connections.UltraConnectionUpdate(0, 0, sign=-1 if sign != -1 else 1),))
        self.assertEqual(fingerprint.ultra_native_checksum_except_projections(roots, (selected,)), before)
        protected = result.owners[1]
        sign = protected.matrix.contact(0, 0).sign
        protected.apply_weight_space_updates((connections.UltraConnectionUpdate(0, 0, sign=-1 if sign != -1 else 1),))
        self.assertNotEqual(fingerprint.ultra_native_checksum_except_projections(roots, (selected,)), before)
        all_projections = tuple(result.owners)
        before = fingerprint.ultra_native_checksum_except_projections(roots, all_projections)
        control = result.cortical_owners[0]
        with control._learned_phase():
            row = next(iter(next(iter(control.codes.values())).values()))
            row[0] += -1 if row[0] == 26 else 1
        self.assertNotEqual(fingerprint.ultra_native_checksum_except_projections(roots, all_projections), before)
        before = fingerprint.ultra_native_checksum_except_projections(roots, all_projections)
        neuron = next(iter(memory.neuron_vectors))
        memory.neuron_vectors[neuron] = -memory.neuron_vectors[neuron]
        self.assertNotEqual(fingerprint.ultra_native_checksum_except_projections(roots, all_projections), before)

    def test_foreign_duplicate_or_missing_registry_exclusions_and_whole_api_partial_keyword_are_refused(self):
        fingerprint = importlib.import_module(_Ultra.PACKAGE + ".ultra_native_fingerprint")
        result, _adapter, _store = self.fixture(cortical=True)
        other, _other_adapter, _other_store = self.fixture()
        owner = result.owners[0]
        for exclusions in ([owner], (owner, owner), (other.owners[0],), (result.cortical_owners[0],)):
            with self.subTest(exclusions=type(exclusions)), self.assertRaises(fingerprint.UltraFingerprintError):
                fingerprint.ultra_native_checksum_except_projections((result.module,), exclusions)
        for function in (fingerprint.ultra_native_checksum, fingerprint.ultra_projection_checksum):
            with self.assertRaisesRegex(fingerprint.UltraFingerprintError, "whole"):
                function((result.module,), _excluded_projections=(owner,))
        saved = result.module.__dict__[fingerprint.RECURRENCE_REGISTRY]
        result.module.__dict__[fingerprint.RECURRENCE_REGISTRY] = ()
        try:
            with self.assertRaises(fingerprint.UltraFingerprintError):
                fingerprint.ultra_native_checksum_except_projections((result.module,), tuple(result.owners))
        finally: result.module.__dict__[fingerprint.RECURRENCE_REGISTRY] = saved


if __name__ == "__main__": unittest.main()
