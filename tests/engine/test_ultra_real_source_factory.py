"""ONE real, production-valid 2x1 native source; no full brain/decoder ctor.

The preflight is separate and never invokes the factory. The actual component
case requires explicit coordination and runs only from its frozen source cut.
It produces no execution capsule, reply, training or external effect.
"""
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import ultra_native_brain_host as H
from omni_core import ultra_native_architecture as A
from omni_core import ultra_source_initialization as I
from omni_core.ultra_cortex import CORTICAL_ROLES
from omni_core.shared_resource_ledger import SharedResourceLedger
from omni_core.ultra_native_construction import RNG_CHUNK
from omni_core.ultra_readiness import ultra_workstation_public_ready
from test_ultra_source_initialization import valid_config


FACTORY_GO = os.environ.get("OMNI_REAL_SOURCE_FACTORY_GO") == "1"
EVIDENCE_BASE = os.environ.get("OMNI_REAL_SOURCE_FACTORY_EVIDENCE")


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def private_state_sha(generator):
    return digest_bytes(generator.get_state().numpy().tobytes())


def global_rng_signature():
    state = np.random.get_state()
    return (digest_bytes(torch.get_rng_state().numpy().tobytes()), repr(random.getstate()),
        (state[0], digest_bytes(state[1].tobytes()), *state[2:]))


class RealSourceFactoryCases(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(B.AdaptiveBrain, "__init__", side_effect=AssertionError("full Brain constructor forbidden")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "__init__", side_effect=AssertionError("full Decoder constructor forbidden")))
        self.stack.enter_context(patch.object(M.OmniDecoder, "generate", side_effect=AssertionError("no language sampler")))
        base = Path(EVIDENCE_BASE or "/Users/eyadabushama/.codex/evidence").resolve()
        if Path("/Users/eyadabushama/.codex") not in base.parents:
            raise ValueError("factory evidence needs its explicitly owned .codex location")
        base.mkdir(exist_ok=True, parents=True)
        self.root = Path(tempfile.mkdtemp(prefix="valid-source-factory.", dir=base)).resolve()
        self.owner_id = "valid-source-factory-" + self.root.name.rsplit(".", 1)[-1]
        self.ledger = SharedResourceLedger(self.root / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.root, hardware_tier="ultra-workstation", execution_device="cpu",
            ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB, shared_resource_owner_id=self.owner_id,
            shared_storage_pool_bytes=64 * O.MIB, shared_ledger=self.ledger)
        self.policy._adaptive_disk_reserve = lambda _total: O.GIB  # approved ONE-fixture floor, actual statfs
        self.config = valid_config(); self.config.seed = 17
        self.config.storage_pool_bytes = 64 * O.MIB
        self.host = None
        self.stack.callback(self.close_host)

    def close_host(self):
        if self.host is not None: self.host.close()

    def record(self, name, value):
        (self.root / name).write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")

    def limits(self):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        physical = sum(path.stat().st_blocks * 512 for path in self.root.rglob("*") if path.is_file())
        self.assertLessEqual(peak, 768 * O.MIB)
        self.assertLessEqual(physical, 64 * O.MIB)
        reading = os.statvfs(self.root)
        return {"peakProcessRssBytes": peak, "physicalTargetBytes": physical,
            "actualStatfsFreeBytes": reading.f_bavail * reading.f_frsize,
            "fixtureDiskFloorBytes": O.GIB, "targetPoolBytes": 64 * O.MIB}

    def pure_preflight(self):
        self.assertFalse(ultra_workstation_public_ready())
        with self.assertRaisesRegex(ValueError, "not available yet"): self.config.validate()
        I._normalized_source_record(self.config)
        shape = H._shape(self.config)
        inventory, envelopes = A.ultra_fresh_inventory(shape), H.constructor_envelopes(self.config)
        self.assertEqual((shape["dModel"], shape["nHeads"], shape["layers"]), (2, 1, 1))
        self.assertEqual(inventory["projectionOwners"], 148)
        forecast = sum(envelopes.values()) + 8 * O.MIB
        status = self.policy.status(estimated_ram_bytes=forecast, estimated_write_bytes=64 * O.MIB, fresh_memory_sample=True)
        self.assertIsNone(self.policy.reading_provider)
        self.assertTrue(status["ramAdmissionVerified"])
        self.assertFalse(status["memoryPressure"])
        self.assertFalse(status["diskPressure"])
        self.assertEqual(status["diskReserveBytes"], O.GIB)
        self.assertFalse((self.root / "native-cache").exists())
        self.assertFalse((self.root / "brain.json").exists())
        self.assertFalse((self.root / "engine").exists())
        return {"shape": shape, "inventory": inventory, "envelopes": envelopes,
            "conservativePreflightRamBytes": forecast, "actualResourceStatus": {
                name: status.get(name) for name in ("systemRamBudgetBytes", "availableSafeRamBytes", "processMemoryBytes",
                    "diskFreeBytes", "diskReserveBytes", "ramAdmissionVerified", "memoryPressure", "diskPressure")},
            "limits": self.limits(), "factoryExecuted": False, "modelExecuted": False,
            "publicAvailability": "blocked"}

    def test_pure_valid_envelope_and_real_resource_preflight_without_factory(self):
        result = self.pure_preflight()
        self.record("PREFLIGHT.json", result)
        print("VALID_SOURCE_PREFLIGHT " + json.dumps({"root": str(self.root), **result}), flush=True)

    @unittest.skipUnless(FACTORY_GO, "one frozen real-factory component needs explicit Root GO")
    def test_one_real_valid_source_factory_preserves_order_private_rng_and_retires_actual_owners(self):
        preflight = self.pure_preflight()
        cache_parent = self.root / "native-cache"
        cache_parent.mkdir()
        self.assertEqual(tuple(cache_parent.iterdir()), ())
        before = global_rng_signature()
        started = time.perf_counter()
        with self.policy.reserve_ram(256 * 1024,
                "valid source component bounded diagnostic/RNG metadata") as diagnostics:
            with patch.object(torch, "manual_seed", side_effect=AssertionError("global RNG seed forbidden")), \
                    patch.object(torch, "set_rng_state", side_effect=AssertionError("global RNG restore forbidden")), \
                    patch.object(torch, "get_rng_state", side_effect=AssertionError("factory cannot read global RNG")):
                self.host, root = H.construct_unpublished_brain_host(self.config, self.policy,
                    cache_parent, self.owner_id, cpu_hot_bytes=O.MIB)
            host, backend, result = self.host, self.host.backend, self.host.result
            self.assertIs(type(host), H.UltraNativeBrainHost)
            self.assertIs(result.module, root)
            self.assertEqual(tuple(root._modules), H.MODULE_NAMES)
            self.assertIs(type(root.decoder), M.OmniDecoder)
            self.assertIs(root.decoder.config, self.config)
            self.assertEqual(len(root.decoder.blocks), 1)
            self.assertIs(type(root.decoder.blocks[0]), M.DecoderBlock)
            self.assertEqual((root.decoder.blocks[0].attention.n_heads, root.decoder.blocks[0].attention.head_dim), (1, 2))
            expected_decoder_modules = ("embedding", "global_workspace", "workspace_strength", "memory_projection",
                "memory_strength", "blocks", "final_norm", "language_head", "action_policy", "internal_action_policy",
                "experts", "expert_prototypes", "tool_route_head", "action_argument_head", "_ultra_cortical_region")
            self.assertEqual(tuple(root.decoder._modules), expected_decoder_modules)
            self.assertIs(type(root.decoder.action_policy), M.ActionPolicyHead)
            self.assertIs(type(root.decoder.internal_action_policy), M.ActionPolicyHead)
            self.assertIs(type(root.decoder.tool_route_head), M.ToolRouteHead)
            self.assertIs(type(root.decoder.action_argument_head), M.ActionArgumentHead)
            self.assertEqual(len(root.modalities.ultra_regional.heads), 14)
            self.assertEqual(len(result.owners), preflight["inventory"]["projectionOwners"])
            self.assertEqual(len(result.recurrence_owners), 1)
            self.assertEqual(result.substrate_owners, (root.memory,))
            self.assertEqual(len(result.cortical_regions), 1)
            cortex = root.decoder._ultra_cortical_region
            self.assertEqual(set(cortex.projections), {left + "_" + right for left in CORTICAL_ROLES for right in CORTICAL_ROLES})
            self.assertIs(result.registry_domain.lifetime, result)
            result.registry_domain._current()
            namespace = "brain-ultra:" + digest_bytes(self.owner_id.encode())
            self.assertEqual(host.pool.owner_scope, namespace)
            self.assertIs(host.resources.policy, self.policy)
            self.assertIs(backend.page_pool, host.pool)
            records = backend._records
            receipt = result.receipt()
            self.assertEqual(len(records), 148)
            self.assertTrue(receipt["directPackedInitialization"])
            self.assertFalse(receipt["legacySourceTreeCreated"])
            self.assertFalse(receipt["fullFloatLearnedMatrixCreated"])
            counter = backend.committed_counter
            expected_ids = {"ultra-direct:" + digest_bytes((namespace + "\0" + str(index)).encode()): index
                for index in range(counter)}
            ordered = [expected_ids[record["ownerId"]] for record in records]
            self.assertEqual(ordered, sorted(set(ordered)))
            self.assertEqual(root.decoder.embedding.owner.owner_id, "ultra-direct:" + digest_bytes((namespace + "\0" + "0").encode()))
            for owner, index in ((root.decoder.workspace_strength.levels.owner, 8),
                    (root.decoder.memory_projection.owner, 9), (root.decoder.memory_strength.levels.owner, 10)):
                self.assertEqual(owner.owner_id,
                    "ultra-direct:" + digest_bytes((namespace + "\0" + str(index)).encode()))
            events = {expected_ids[record["ownerId"]]: ("projection", record) for record in records}
            for kind, prefix, owners in (("cortex", "ultra-direct-cortex:", result.cortical_regions),
                    ("recurrence", "ultra-direct-recurrence:", result.recurrence_owners),
                    ("substrate", "ultra-direct-substrate:", result.substrate_owners)):
                for owner in owners:
                    matches = [index for index in range(counter) if prefix + digest_bytes(
                        (namespace + "\0" + kind + "\0" + str(index)).encode()) == owner.owner_id]
                    self.assertEqual(len(matches), 1)
                    self.assertNotIn(matches[0], events)
                    events[matches[0]] = (kind, None)
            self.assertEqual(set(events), set(range(counter)))
            # Replay ONLY deterministic fresh-construction draw counts into an
            # independent private generator; never language sampling or a
            # second model. Constant norm/scalar and bias initialization draw0.
            expected_rng = torch.Generator(device="cpu"); expected_rng.manual_seed(self.config.seed)
            initial_private = private_state_sha(expected_rng)
            for index in range(counter):
                kind, record = events[index]
                if kind == "cortex":
                    torch.randint(0, 1 << 31, (1,), generator=expected_rng)
                elif kind == "projection" and record["sourceType"] not in {"RMSNorm", "PackedAdaptiveTernaryScalar"}:
                    count = math.prod(record["shape"])
                    for offset in range(0, count, RNG_CHUNK):
                        torch.randint(-1, 2, (min(RNG_CHUNK, count - offset),), dtype=torch.int8, generator=expected_rng)
            actual_private = digest_bytes(backend.private_rng_state().numpy().tobytes())
            self.assertNotEqual(actual_private, initial_private)
            self.assertEqual(actual_private, private_state_sha(expected_rng))
            seed_rng = torch.Generator(device="cpu"); seed_rng.manual_seed(self.config.seed)
            self.assertEqual(private_state_sha(result.registry_domain.generator), private_state_sha(seed_rng))
            self.assertIsNone(I._SOURCE.get())
            with self.assertRaisesRegex(I.UltraSourceInitializationError, "private factory proof"):
                I.construct_native_decoder_source(self.config)
            self.assertFalse(ultra_workstation_public_ready())
            limits = self.limits()
            with patch.object(torch, "set_rng_state", side_effect=AssertionError("no global RNG restore during close")):
                host.close()
            self.assertTrue(host._closed)
            self.assertTrue(result._closed)
            self.assertTrue(host.pool._closed)
            self.assertEqual(host.pool.pending_retirements, 0)
            self.assertEqual(host.pool.pinned_readers, 0)
            self.assertTrue(all(owner._closed for owner in result.owners))
            self.assertEqual(host.cleanup_status()["pendingAdapterRetirements"], 0)
        self.assertEqual(global_rng_signature(), before)
        status = self.ledger.status(owner=self.owner_id)
        self.assertEqual(status["ramEscrowBytes"], 0)
        self.assertEqual(status["pendingSpillBytes"], 0)
        report = {"scope": "one real production-valid unpublished source component", "elapsedSeconds": time.perf_counter() - started,
            "shape": preflight["shape"], "projectionOwners": 148, "constructorCounter": counter,
            "constructorPrivateRngSha256": actual_private, "growthPrivateRngUnadvanced": True,
            "globalRngUnchanged": True, "allSixActualRoots": True, "sourceProofExpired": True,
            "hostPoolAndOwnersClosed": True, "actualLedgerAfterClose": status, "peakLimits": limits,
            "finalLimits": self.limits(), "sourceOrFactoryPatched": False, "fullConstructorsExecuted": False,
            "generationTrainingCapsuleFinalizerExecuted": False, "publicAvailability": "blocked"}
        self.record("RESULT.json", report)
        print("VALID_REAL_SOURCE_FACTORY_PASSED " + json.dumps({"root": str(self.root), **report}), flush=True)
