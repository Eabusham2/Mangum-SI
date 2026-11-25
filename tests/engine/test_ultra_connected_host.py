"""Actual multi-pool/shared-ledger tiny forest, no brain/decoder ctor/load."""
from __future__ import annotations

import hashlib
import importlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_ultra_native_brain_host import UltraNativeBrainHostTests as PolicyFixture, H, P
from .test_ultra_native_connected import native_source, _config, D, J, F, torch, PACKAGE


X = importlib.import_module(PACKAGE + ".ultra_connected_host")


class UltraConnectedHostTests(unittest.TestCase):
    setUp, host = PolicyFixture.setUp, PolicyFixture.host
    policy_cleanup = PolicyFixture.cleanup

    def cleanup(self):
        for value in reversed(getattr(self, "connected", ())): value.close()
        for value in reversed(getattr(self, "forests", ())): value.close()
        self.policy_cleanup()

    def parent(self, key):
        host, config = self.host(), _config()
        root = host.build(lambda: native_source(host.backend, config))
        component = D.UltraConnectedComponent(key, (key + ":source",), host.result,
            F.ultra_native_checksum((root,)), hashlib.sha256(host.backend.private_rng_state().numpy().tobytes()).hexdigest())
        return host, J.UltraNativeParent(component, config, torch.zeros(1, 1))

    def compose(self):
        self.connected, self.forests = [], []
        left, a = self.parent("left")
        right, b = self.parent("right")
        bridge = self.host()
        forest = J.UltraNativeConnectedForest(_config(2), (a, b), backend=bridge.backend)
        self.forests.append(forest)
        value = X.UltraConnectedBrainHost(forest, parent_hosts=(left, right), bridge_host=bridge, cpu_hot_bytes=P.MIB)
        self.connected.append(value)
        return value

    def test_actual_pools_and_owner_floors_share_one_policy_and_one_partition(self):
        host = self.compose()
        self.assertEqual(len(host.pools), 3)
        self.assertTrue(all(value.resources.policy is self.policy for value in (*host.parent_hosts, host.bridge_host)))
        status = host.core_pager.status()
        self.assertEqual(status["actualComponentPools"], 3)
        self.assertEqual(status["actualComponentDomains"], 3)
        self.assertEqual(status["registeredPackedOwners"], len(host.result.owners))
        self.assertEqual(status["sharedPoolPhysicalDiskBytes"], sum(pool.disk_bytes for pool in host.pools))
        fixed = host.core_pager.fixed_control_residency()["cpu"]
        self.assertEqual(sum(pool.cache_bytes for pool in host.pools), P.MIB - fixed)
        self.assertEqual(status["cpuHeapBytes"], fixed + sum(pool.cached_bytes for pool in host.pools))
        self.assertEqual(len({id(value) for value in host.core_pager.named_authorities().values()}), len(host.result.owners))
        with host.core_pager.quiescent(operation="actual multi-domain snapshot") as receipts:
            self.assertEqual(set(receipts), {id(domain) for domain in host.result.domain.domains})
            self.assertTrue(all(domain.execution_status()["exclusiveKind"] == "snapshot" for domain in host.result.domain.domains))
        self.assertTrue(host.core_pager.flush()["immutablePagesAlreadyCommitted"])
        self.assertTrue(host.core_pager.reclaim_for_context("cpu", 0)["targetReached"])

    def test_different_parent_policy_is_refused_before_view_or_cache_adoption(self):
        host = self.compose()
        forest, bridge = host.result, host.bridge_host
        other = P.ResourcePolicy(self.directory, hardware_tier="ultra-workstation",
            reading_provider=lambda: self.reading)
        original = host.parent_hosts[0].resources.policy
        host.parent_hosts[0].resources.policy = other
        before = tuple(pool.cache_bytes for pool in host.pools)
        try:
            with self.assertRaisesRegex(ValueError, "same.*RCC|exact.*RCC"):
                X.UltraConnectedBrainHost(forest, parent_hosts=host.parent_hosts, bridge_host=bridge, cpu_hot_bytes=P.MIB)
        finally: host.parent_hosts[0].resources.policy = original
        self.assertEqual(tuple(pool.cache_bytes for pool in host.pools), before)
        self.assertFalse(forest._closed)

    def test_actual_evolution_modes_and_geometry_hold_every_native_component_domain(self):
        E = importlib.import_module(PACKAGE + ".ultra_native_evolution")
        Brain = importlib.import_module(PACKAGE + ".brain").AdaptiveBrain
        Model = importlib.import_module(PACKAGE + ".model")
        with patch.object(Brain, "__init__", side_effect=AssertionError("full brain constructor forbidden")), \
                patch.object(Model.OmniDecoder, "__init__", side_effect=AssertionError("full decoder constructor forbidden")):
            host = self.compose()
        root = host.result.module
        brain = SimpleNamespace(_ultra_native_host=host, core_pager=host.core_pager, resource_policy=self.policy,
            memory=root.memory, **{name: getattr(root, name) for name in H.MODULE_NAMES})
        modes = tuple((node, node.training) for node in root.modules())
        with self.assertRaisesRegex(RuntimeError, "actual evaluation body failed"):
            with E._read_only_measurement(brain):
                self.assertTrue(all(domain._execution_gate.owns("slow") for domain in host.result.domain.domains))
                self.assertTrue(all(not node.training for node, _mode in modes))
                raise RuntimeError("actual evaluation body failed")
        self.assertEqual(tuple((node, node.training) for node, _mode in modes), modes)
        self.assertTrue(all(domain.execution_status()["exclusiveKind"] is None for domain in host.result.domain.domains))
        def observe(actual_brain, actual_host, *_args):
            self.assertIs(actual_brain, brain); self.assertIs(actual_host, host)
            self.assertTrue(all(domain.execution_status()["activeReadLeases"] >= 1 for domain in host.result.domain.domains))
            with host.result.domain.registry_read(): return {"actualHeldDomainCount": len(host.result.domain.domains)}
        # This observes only real source guard coordination. Geometry/count
        # generation itself is an explicit inert seam, not a synthetic proof.
        with patch.object(E, "_geometry_locked", side_effect=observe):
            self.assertEqual(E._geometry(brain), {"actualHeldDomainCount": 3})
        self.assertTrue(all(domain.execution_status()["activeReadLeases"] == 0 for domain in host.result.domain.domains))


del PolicyFixture

if __name__ == "__main__": unittest.main()
