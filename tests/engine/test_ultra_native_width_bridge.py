"""Actual isolated bridge coordinates, not a whole connected publication."""
import importlib
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import test_ultra_native_connected as fixture

torch = fixture.torch
W = importlib.import_module(fixture.PACKAGE + ".ultra_native_width_layout")
G = importlib.import_module(fixture.PACKAGE + ".ultra_native_width")
T = importlib.import_module(fixture.PACKAGE + ".ultra_native_geometry")
H = importlib.import_module(fixture.PACKAGE + ".ultra_geometry_journal")
NS = importlib.import_module(fixture.PACKAGE + ".ultra_native_neural_state")
BRIDGE_SOURCE = os.environ.get("OMNI_ULTRA_BRIDGE_BIRTH_SOURCE")


class BridgeWidthCases(unittest.TestCase):
    setUp = fixture.UltraNativeConnectedTests.setUp
    cleanup = fixture.UltraNativeConnectedTests.cleanup
    backend = fixture.UltraNativeConnectedTests.backend
    parent = fixture.UltraNativeConnectedTests.parent

    def source(self):
        parents = (self.parent("birth:left", "left", width=2), self.parent("birth:right", "right", width=2))
        config, backend = fixture._config(4), self.backend("birth:bridge")
        built = backend.build(lambda: fixture.J._new_bridge_source(config, parents, backend))
        self.results.append(built)
        return parents, config, built

    def test_actual_isolated_bridge_maps_later_parent_axes_without_touching_any_parent_owner(self):
        parents, config, built = self.source()
        root, domain = built.module, built.registry_domain
        before = {name: getattr(config, name) for name in ("d_model", "d_ff", "n_heads", "idea_dim")}
        after = dict(before, d_model=6, d_ff=12, idea_dim=6)
        plan = W.plan_bridge_width(root, before, after, (2, 2), (4, 2))
        paths = {value.path: value for value in plan.projections}
        self.assertEqual(paths["memory_bridge"].row_segments, ((0, 0, 2), (2, 4, 2)))
        self.assertEqual(paths["router.input_projection"].column_segments, ((0, 0, 2), (2, 4, 2)))
        old = root.memory_bridge.owner.matrix
        values = tuple(old.contact(row, column) for row in range(4) for column in range(old.columns))
        source_checksums = tuple(fixture.F.ultra_native_checksum((parent.component.root,)) for parent in parents)
        identities = tuple((id(owner), owner.owner_id) for owner in built.owners)
        brain = SimpleNamespace(config=config, router=root.router)
        with domain.quiescent_growth():
            receipt = G._apply_owned_width(brain, ((domain, plan),), roots=tuple(root.children()),
                parent_axes={id(domain): ((2, 2), (4, 2))}, activity=False)
        self.assertEqual(tuple((id(owner), owner.owner_id) for owner in built.owners), identities)
        self.assertEqual(tuple(fixture.F.ultra_native_checksum((parent.component.root,)) for parent in parents), source_checksums)
        actual = root.memory_bridge.owner.matrix
        for row, target in ((0, 0), (1, 1), (2, 4), (3, 5)):
            for column in range(old.columns):
                a, b = actual.contact(target, column), values[row * old.columns + column]
                self.assertEqual((a.sign, a.strength, a.resistance), (b.sign, b.strength, b.resistance))
        self.assertEqual(root.workspace_exchange.widths, (4, 2))
        self.assertEqual(tuple(root.memory_bridge(torch.zeros(1, config.vsa_dim)).shape), (1, 6))
        self.assertEqual(receipt["constructionRecords"][0]["coordinateSegments"], [[0, 0, 2], [2, 4, 2]])

    def test_bridge_refuses_loss_or_missing_ordered_parent_before_any_staging(self):
        _parents, config, built = self.source()
        before = {name: getattr(config, name) for name in ("d_model", "d_ff", "n_heads", "idea_dim")}
        source = tuple(owner.generation_signature() for owner in built.owners)
        with self.assertRaises(W.UltraWidthLayoutError):
            W.plan_bridge_width(built.module, before, dict(before, d_model=3, idea_dim=3), (2, 2), (1, 2))
        self.assertEqual(tuple(owner.generation_signature() for owner in built.owners), source)


class PreCompositeBridgeReplayCases(unittest.TestCase):
    """Real factory replay seam, not the outer Complete2 source capability.

    No Composite is installed, no full model initializer runs, and the event
    is produced by the actual packed width transaction rather than invented.
    The separately authenticated Complete2 source path is a different check.
    """
    setUp = BridgeWidthCases.setUp
    cleanup = BridgeWidthCases.cleanup
    backend = BridgeWidthCases.backend
    parent = BridgeWidthCases.parent

    def fresh(self):
        parent = self.parent("replay:parent", "only", width=2)
        config, backend = fixture._config(2), self.backend("replay:bridge")
        with patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")):
            built = backend.build(lambda: fixture.J._new_bridge_source(config, (parent,), backend))
        self.results.append(built)
        return parent, SimpleNamespace(config=config, router=built.module.router), built

    def recorded(self):
        parent, brain, built = self.fresh()
        root, domain = built.module, built.registry_domain
        before = {name: getattr(brain.config, name) for name in H.GEOMETRY_FIELDS}
        after = dict(before, d_model=4, d_ff=8, idea_dim=4)
        neurons, ends = root.router.neurons, root.router.region_ends.tolist()
        plan = W.plan_bridge_width(root, before, after, (2,), (4,))
        with domain.quiescent_growth():
            G._apply_owned_width(brain, ((domain, plan),), roots=(NS.component_neural_root(built),),
                parent_axes={id(domain): ((2,), (4,))}, activity=False)
        event = domain._geometry_history[0]
        value = {"format": H.FORMAT, "version": H.VERSION, "domainOwner": domain.lifetime._receipt["owner"],
            "scope": "bridge", "targetPath": event.record.target, "birthGeometry": before, "currentGeometry": after,
            "baseExperts": 0, "baseDepth": 0, "baseRouterNeurons": neurons, "baseRegionEnds": ends,
            "birthParentWidths": [2], "currentParentWidths": [4], "events": [H.encode_event(event, 0)]}
        value["sha256"] = H.digest(value)
        H.validate_timeline(value)
        return parent, built, value, (event,)

    def test_real_one_parent_bridge_replays_as_one_exact_owner_closure_before_composite(self):
        _old_parent, source, value, events = self.recorded()
        parent, brain, rebuilt = self.fresh()
        root, domain = rebuilt.module, rebuilt.registry_domain
        self.assertEqual(len(tuple(root.workspace_exchange.bridges.values())), 0)
        with self.assertRaisesRegex(NS.UltraNativeNeuralStateError, "explicit learned Ultra owner closure"):
            NS._roots(tuple(root.children()))
        parent_before = fixture.F.ultra_native_checksum((parent.component.root,))
        ids = tuple((id(owner), owner.owner_id) for owner in rebuilt.owners)
        calls = []
        T._replay(brain, root, value, domain, events, restore_plan=None,
            require=lambda: calls.append(True), bridge=True)
        self.assertEqual(brain.config.d_model, 4)
        self.assertEqual(H.history_signature(domain._geometry_history), H.history_signature(events))
        self.assertEqual(tuple((id(owner), owner.owner_id) for owner in rebuilt.owners), ids)
        self.assertEqual(fixture.F.ultra_native_checksum((parent.component.root,)), parent_before)
        self.assertEqual(fixture.F.ultra_native_checksum((NS.component_neural_root(rebuilt),)),
            fixture.F.ultra_native_checksum((NS.component_neural_root(source),)))
        self.assertTrue(torch.equal(domain.generator.get_state(), source.registry_domain.generator.get_state()))
        self.assertEqual(len(calls), 2)

    def test_bridge_replay_refuses_foreign_domain_before_neural_or_config_changes(self):
        _parent, _source, value, events = self.recorded()
        _current_parent, brain, rebuilt = self.fresh()
        domain = rebuilt.registry_domain
        before = tuple(owner.generation_signature() for owner in rebuilt.owners)
        with self.assertRaisesRegex(T.UltraNativeGeometryError, "exact fresh unpublished domain"):
            T._replay(brain, rebuilt.module, dict(value, domainOwner="foreign:bridge"), domain, events,
                restore_plan=None, require=lambda: None, bridge=True)
        self.assertEqual(brain.config.d_model, 2)
        self.assertEqual(domain._geometry_history, ())
        self.assertEqual(tuple(owner.generation_signature() for owner in rebuilt.owners), before)

    def test_bridge_replay_preserves_exact_owner_refusal_instead_of_allowing_empty_closures(self):
        _parent, _source, value, events = self.recorded()
        _current_parent, brain, rebuilt = self.fresh()
        root, domain = rebuilt.module, rebuilt.registry_domain
        field = "_ultra_native_owner_registry"
        registered = root.__dict__.pop(field)
        before = tuple(owner.generation_signature() for owner in rebuilt.owners)
        try:
            with self.assertRaisesRegex(ValueError, "registry|owner"):
                T._replay(brain, root, value, domain, events, restore_plan=None,
                    require=lambda: None, bridge=True)
        finally:
            root.__dict__[field] = registered
        self.assertEqual(brain.config.d_model, 2)
        self.assertEqual(domain._geometry_history, ())
        self.assertEqual(tuple(owner.generation_signature() for owner in rebuilt.owners), before)

    def test_real_bridge_birth_component_keeps_immutable_digest_while_actual_replay_reaches_current_width(self):
        _parent, source, value, events = self.recorded()
        _current_parent, brain, rebuilt = self.fresh()
        backend = self.backends[-1]
        component = fixture.J._fresh_bridge_component(rebuilt, backend, "connections")
        birth_checksum = fixture.F.ultra_native_checksum((rebuilt.module,))
        self.assertEqual(component.complete_sha256, birth_checksum)
        T._replay(brain, rebuilt.module, value, rebuilt.registry_domain, events, restore_plan=None,
            require=lambda: None, bridge=True)
        self.assertIs(component.result, rebuilt)
        self.assertEqual(component.complete_sha256, birth_checksum)
        self.assertNotEqual(component.complete_sha256, fixture.F.ultra_native_checksum((rebuilt.module,)))
        self.assertEqual(fixture.F.ultra_native_checksum((rebuilt.module,)), fixture.F.ultra_native_checksum((source.module,)))
        with self.assertRaisesRegex(ValueError, "fresh constructor lifetime before replay"):
            fixture.J._fresh_bridge_component(rebuilt, backend, "connections")

    def test_bridge_birth_component_refuses_another_actual_backend_without_publishing_provenance(self):
        _parent, _brain, rebuilt = self.fresh()
        foreign = self.backend("another:actual-bridge")
        before = tuple(owner.generation_signature() for owner in rebuilt.owners)
        with self.assertRaisesRegex(ValueError, "fresh constructor lifetime before replay"):
            fixture.J._fresh_bridge_component(rebuilt, foreign, "connections")
        self.assertEqual(tuple(owner.generation_signature() for owner in rebuilt.owners), before)
        self.assertEqual(rebuilt.registry_domain._geometry_history, ())

    @unittest.skipUnless(BRIDGE_SOURCE, "explicit retained component source for tiny birth-only comparison")
    def test_retained_width_source_bridge_birth_receipt_matches_actual_unreplayed_constructor(self):
        """File metadata plus one bridge only; no parent/model/brain restore."""
        engine = Path(BRIDGE_SOURCE).resolve(strict=True)
        if not any(part.startswith("omni-ultra-connected-width-frozen.") for part in engine.parts):
            self.fail("bridge comparison accepts retained component evidence only, never a saved user brain")
        path = engine / "brain.json"
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata = json.loads(path.read_bytes())
        RESTORE = importlib.import_module(fixture.PACKAGE + ".ultra_connected_restore")
        IDENTITY = importlib.import_module(fixture.PACKAGE + ".ultra_native_identity")
        HEADER = importlib.import_module(fixture.PACKAGE + ".ultra_connected_complete_header")
        header = HEADER.validate_connected_complete_header(metadata["ultra_connected"], metadata=metadata)
        cfg = SimpleNamespace(**T.width_constructor_config(metadata))
        parents = []
        for row, width in zip(header["parents"], metadata["ultra_geometry_timeline"]["birthParentWidths"]):
            original = json.loads((engine / row["sourceEnginePath"] / "brain.json").read_bytes())
            parents.append(RESTORE._BirthBridgeParent(RESTORE._BirthBridgeConfig(width, original["config"]["vsa_dim"])))
        backend = fixture.C.UltraNativeConstruction(IDENTITY.native_namespace(metadata["nativeIdentity"]),
            resources=self.ledger.hooks(), seed=cfg.seed, metadata_budget_bytes=2 * 1024**2, auxiliary_budget_bytes=131072)
        self.backends.append(backend)
        with patch.object(fixture.N.OmniDecoder, "__init__", side_effect=AssertionError("full decoder forbidden")):
            built = backend.build(lambda: fixture.J._new_bridge_source(cfg, tuple(parents), backend))
        self.results.append(built)
        region = header["ownership"]["bridgeRegionId"]
        component = fixture.J._fresh_bridge_component(built, backend, region)
        saved = next(row for row in header["ownership"]["components"] if row["regionId"] == region)
        self.assertEqual(component.complete_sha256, saved["completeSha256"])
        self.assertEqual(component.runtime_sha256, saved["runtimeSha256"])
        self.assertEqual(tuple(owner.owner_id for owner in (*built.owners, *built.recurrence_owners, *built.substrate_owners)),
            tuple(saved["nativeOwnerIds"]))
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)


if __name__ == "__main__": unittest.main()
