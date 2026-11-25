"""NEW matrix-component factory/private RNG/existing MSS lifecycle only.

No Brain/Decoder constructor, forward kernel, text sampler, corpus, optimizer,
learning or public enablement. Real ResourcePolicy/SQLite/OS readings; fixture
disk floor1GiB/pool8MiB. Numeric next-trit data is NOT whole-brain/training
continuation. No live expected-RNG frontier is manually rebased by tests.
"""
from contextlib import ExitStack
import hashlib
from itertools import repeat
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

from omni_core import brain as B, model as M, offload as O
from omni_core import basic_native_factory as F
from omni_core import basic_native_state as S
from omni_core.basic_packed_owner import BasicPackedOwner, BasicOwnerCleanupPending, BasicSourceIntegrityError
from omni_core.basic_ternary_codec import iter_pack_scales, replace_group_window
from omni_core.basic_ternary_layout import BasicOwnerLayout, group_bit_span
from omni_core.bounded_tensor_io import BoundedTensorFile
from omni_core.native_core_paging import NativeCorePager
from omni_core.shared_resource_ledger import SharedResourceLedger


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""): digest.update(block)
    return digest.hexdigest()


class BasicNativeFactoryCases(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(tempfile.mkdtemp(prefix="omni-basic-component-",
            dir=os.environ.get("OMNI_BASIC_COMPONENT_SCRATCH_ROOT")))
        self.domains, self.pagers, self.snapshots, self.ledger = [], [], [], None
        self.addCleanup(self.finish_scratch)
        for kind in (B.AdaptiveBrain, M.OmniDecoder):
            self.stack.enter_context(patch.object(kind, "__init__", side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(O.ResourcePolicy, "_adaptive_disk_reserve", staticmethod(lambda _total: O.GIB)))
        self.ledger = SharedResourceLedger(self.directory / "quota.sqlite3")
        self.policy = O.ResourcePolicy(self.directory, ram_reserve_bytes=O.MIB, disk_reserve_bytes=O.GIB,
            shared_resource_owner_id="basic-native-component", shared_storage_pool_bytes=8 * O.MIB,
            shared_ledger=self.ledger, execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free < O.GIB + 8 * O.MIB:
            self.skipTest("actual statfs does not cover tiny pool plus fixture1GiB floor")
        self.reading = self.policy.status(estimated_ram_bytes=4 * O.MIB, fresh_memory_sample=True)
        if self.reading["memoryPressure"]:
            self.skipTest("actual OS/ResourcePolicy cannot admit tiny component (no synthetic free/RSS readings)")

    def finish_scratch(self):
        result = None if self._outcome is None else self._outcome.result
        failed = result is not None and any(test is self for test, _error in result.failures + result.errors)
        skipped = result is not None and any(test is self for test, _reason in result.skipped)
        cleanup = None
        try:
            self.retire()
        except BaseException as error:
            cleanup = error
        seen, physical, logical = set(), 0, 0
        for path in self.directory.rglob("*"):
            value = path.lstat()
            identity = value.st_dev, value.st_ino
            if identity not in seen:
                seen.add(identity)
                physical += value.st_blocks * 512 if hasattr(value, "st_blocks") else value.st_size
                logical += value.st_size
        if physical > 8 * O.MIB and cleanup is None:
            cleanup = AssertionError("actual physical component scratch exceeded8MiB")
        retained = failed or cleanup is not None
        print("BASIC_COMPONENT_SCRATCH " + json.dumps({"test": self.id(), "path": str(self.directory),
            "physicalBytes": physical, "logicalBytes": logical, "retained": retained,
            "verified": not failed and not skipped and cleanup is None,
            "cleanupAcknowledged": cleanup is None}, sort_keys=True), flush=True)
        if not retained:
            shutil.rmtree(self.directory)  # Exact newly-owned fixture root, all cleanup ACKs settled.
        if cleanup is not None: raise cleanup

    def retire(self):
        for source in reversed(self.snapshots): source.close()
        for domain in reversed(self.domains): domain.close()
        for pager in reversed(self.pagers): pager.close()
        if self.ledger is not None:
            with self.ledger._transaction() as db:
                self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0], 0)

    def pager(self, name, *, hot=O.MIB):
        pager = NativeCorePager(self.directory / name, resource_policy=self.policy, cpu_hot_bytes=hot, chunk_bytes=65536)
        self.pagers.append(pager)
        return pager

    @staticmethod
    def declarations():
        return (F.BasicMatrixDeclaration("decoder.blocks.0", BasicOwnerLayout(3, 73, True), 0.125),
            F.BasicMatrixDeclaration("sensory", BasicOwnerLayout(1, 129), 0.25))

    def born(self, name="born", *, declarations=None):
        domain = F.BasicNativeDomain.component(self.policy, self.pager(name),
            self.declarations() if declarations is None else declarations, seed=9817)
        self.domains.append(domain)
        return domain

    def saved(self):
        domain = self.born()
        replay = O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        store = O.MutableStateStore(self.directory / "state", domain.source_id, self.policy)
        with domain.checkpoint_source() as source:
            self.snapshots.append(source)
            pointer = source.stage(store, replay)
            source.publish(store, pointer)
        return domain, store, replay, pointer

    def test_real_private_birth_is_bounded_plain_matrix_inventory_and_cannot_claim_whole_brain(self):
        global_before = torch.get_rng_state().clone()
        chunks, pack = [], F.iter_pack_trits
        def observed(*args, **kwargs):
            for chunk in pack(*args, **kwargs):
                chunks.append(len(chunk))
                yield chunk
        declarations = (F.BasicMatrixDeclaration("decoder.blocks.0", BasicOwnerLayout(1, 340000, True), 0.125),)
        with patch.object(F, "iter_pack_trits", side_effect=observed): domain = self.born(declarations=declarations)
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(max(chunks), 65536)
        self.assertTrue(all(0 < size <= 65536 for size in chunks))
        self.assertEqual(domain.coverage, ("matrix-forward", "matrix-input-adjoint"))
        self.assertEqual(domain._drawn_trits, declarations[0].layout.logical_parameters)
        self.assertEqual(list(domain.root.parameters()), [])
        self.assertEqual(tuple(name for name, _owner in domain.owners), ("decoder.blocks.0",))
        owner = domain.owners[0][1]
        self.assertEqual(sum(value.numel() for value in owner.buffers()), owner.layout.payload_bytes)
        self.assertTrue(all(value.dtype == torch.uint8 for value in owner.buffers()))
        self.assertFalse(hasattr(owner, "_connection_state"))
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): domain.require_brain_coverage()
        with self.assertRaisesRegex(RuntimeError, "training"): owner.train()

    def test_shared_scale_birth_preserves_actual_owner_bytes_and_rng(self):
        name = "decoder.blocks.0"
        declaration = F.BasicMatrixDeclaration(name, BasicOwnerLayout(16, 1025, True), .1234130859375)
        original_rng = torch.get_rng_state().clone()
        def literal(value, groups, **options):
            return iter_pack_scales(repeat(value, groups), groups, **options)
        with patch.object(F, "iter_pack_shared_scale", literal):
            reference = self.born("reference", declarations=(declaration,))
        actual = self.born("actual", declarations=(declaration,))
        self.assertEqual(actual.owners[0][1]._digests(), reference.owners[0][1]._digests())
        self.assertEqual(actual._drawn_trits, reference._drawn_trits)
        self.assertTrue(torch.equal(actual._generator.get_state(), reference._generator.get_state()))
        self.assertTrue(torch.equal(torch.get_rng_state(), original_rng))

    def test_born_actual_mss_fresh_deferred_restore_preserves_bytes_and_private_numeric_trit_frontier(self):
        global_before = torch.get_rng_state().clone()
        original, store, replay, pointer = self.saved()
        before = {name: owner._digests() for name, owner in original.owners}
        roles = store._generation(pointer)["roles"]
        immutable = {role: sha(store.path / value["path"]) for role, value in roles.items()}
        target = S.restore_basic_component(store, pointer, self.pager("restored", hot=0), replay, self.directory / "engine")
        self.domains.append(target)
        self.assertIsNot(target, original)
        self.assertIsNot(target.root, original.root)
        self.assertEqual(target.source_id, original.source_id)
        self.assertEqual({name: owner._digests() for name, owner in target.owners}, before)
        self.assertTrue(all(left is not right for (_name, left), (_other_name, right) in zip(original.owners, target.owners)))
        self.assertTrue(torch.equal(original._generator.get_state(), target._generator.get_state()))
        self.assertEqual(target._drawn_trits, original._drawn_trits)
        self.assertTrue(all(owner.mutation_epoch == 0 for _name, owner in target.owners))
        with self.assertRaisesRegex(RuntimeError, "not a whole brain"): target.require_brain_coverage()
        self.assertEqual({role: sha(store.path / value["path"]) for role, value in roles.items()}, immutable)
        # Raw next-draw comparison is numeric DATA evidence only. It does NOT
        # grant a learning scope or rebase either live expected frontier.
        left = torch.randint(0, 3, (128,), dtype=torch.int8, generator=original._generator)
        right = torch.randint(0, 3, (128,), dtype=torch.int8, generator=target._generator)
        self.assertTrue(torch.equal(left, right))
        with self.assertRaises(BasicSourceIntegrityError): original.require_ready()
        with self.assertRaises(BasicSourceIntegrityError): target.require_ready()
        self.assertTrue(torch.equal(global_before, torch.get_rng_state()))

    def test_snapshot_pins_all_originals_before_quota_and_known_publish_requires_exact_binding(self):
        domain = self.born()
        replay = O.DurableReplayBuffer(self.directory / "replay.sqlite3", self.policy)
        store = O.MutableStateStore(self.directory / "state", domain.source_id, self.policy)
        reserve, entered = self.policy.reserve_ram, []
        def callback(count, operation="native RAM allocation"):
            if operation == "Basic bounded existing MSS checkpoint metadata/transfer":
                entered.append(True)
                for _name, owner in domain._owners.items():
                    self.assertEqual(domain.pager._owners[owner].pins, 1)
                    with self.assertRaisesRegex(RuntimeError, "read-only"): owner._basic_codes.data.add_(1)
                with self.assertRaises(RuntimeError): domain.close()
            return reserve(count, operation)
        with patch.object(self.policy, "reserve_ram", side_effect=callback): source = domain.checkpoint_source()
        self.snapshots.append(source)
        self.assertEqual(entered, [True])
        pointer = source.stage(store, replay)
        publish = store.publish
        def lost_ack(value):
            publish(value)
            raise OSError("controlled actual MSS selector ACK loss")
        with patch.object(store, "publish", side_effect=lost_ack):
            with self.assertRaisesRegex(OSError, "selector ACK"): source.publish(store, pointer)
        self.assertTrue(source._published)
        foreign = O.MutableStateStore(self.directory / "foreign-state", domain.source_id, self.policy)
        with self.assertRaises(RuntimeError): source.publish(foreign, pointer)
        with self.assertRaises(RuntimeError): source.publish(store, dict(pointer))
        with patch.object(store, "publish", side_effect=AssertionError("known exact selector cannot republish")):
            self.assertIs(source.publish(store, pointer), pointer)
        source.close()

    def test_valid_core_and_control_drift_after_recover_before_first_domain_admission_refuse_original_source(self):
        original, store, replay, pointer = self.saved()
        selected_roles = store._generation(pointer)["roles"]
        immutable = {role: sha(store.path / value["path"]) for role, value in selected_roles.items()}
        reserve = self.policy.reserve_ram
        for role in ("core", "control"):
            with self.subTest(role=role):
                pager, engine, edited = self.pager("bad-" + role), self.directory / ("bad-" + role + "-engine"), []
                def callback(count, operation="native RAM allocation"):
                    lease = reserve(count, operation)
                    if operation == "Basic actual domain/generator/birth metadata" and not edited:
                        if role == "core":
                            path = engine / "core.safetensors"
                            reader = BoundedTensorFile(path, chunk_bytes=64)
                            spec = reader.specs["component.decoder.blocks.0._basic_codes"]
                            plain = self.declarations()[0].layout.weights
                            span = group_bit_span(plain, 0)
                            with path.open("r+b") as file:
                                file.seek(spec.offset + span.byte_start)
                                before = file.read(span.byte_count)
                                replacement = replace_group_window(plain, 0, before, (0,) * span.trits)
                                file.seek(spec.offset + span.byte_start); file.write(replacement)
                        else:
                            path = engine / "plasticity.safetensors"
                            reader = BoundedTensorFile(path, chunk_bytes=64)
                            spec = reader.specs[S._RNG]
                            rng = torch.Generator(device="cpu").manual_seed(7788).get_state()
                            self.assertEqual(rng.numel(), spec.byte_count)
                            with path.open("r+b") as file:
                                file.seek(spec.offset); file.write(bytes(rng.tolist()))
                        edited.append(True)
                    return lease
                with patch.object(self.policy, "reserve_ram", side_effect=callback):
                    with self.assertRaises(BasicSourceIntegrityError) as raised:
                        S.restore_basic_component(store, pointer, pager, replay, engine)
                failed = raised.exception.retirement_owner
                self.assertIs(type(failed), F.BasicNativeDomain)
                self.domains.append(failed)
                self.assertEqual(edited, [True])
                self.assertEqual(failed._phase, "failed")
                self.assertEqual(pager._owners, {})
                failed.close()
        self.assertEqual({role: sha(store.path / value["path"]) for role, value in selected_roles.items()}, immutable)
        original.require_ready()

    def test_original_source_identity_and_foreign_pager_refuse_without_rebinding_or_touching_existing_owners(self):
        domain, store, replay, pointer = self.saved()
        before = {name: owner._digests() for name, owner in domain.owners}
        rng = domain._generator.get_state()
        with patch.object(store, "recover", side_effect=AssertionError("foreign pager must refuse before recover")):
            with self.assertRaisesRegex(ValueError, "fresh exclusive"):
                S.restore_basic_component(store, pointer, domain.pager, replay, self.directory / "foreign-engine")
        self.assertEqual({name: owner._digests() for name, owner in domain.owners}, before)
        self.assertTrue(torch.equal(rng, domain._generator.get_state()))
        domain.source_id = "0" * 32
        with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("changed origin cannot admit/save")):
            with self.assertRaises(BasicSourceIntegrityError): domain.checkpoint_source()
        # No manual origin/RNG repair or a second selector publication.
        domain.close()

    def test_failed_deferred_initializer_is_held_before_its_first_owner_admission_and_restore_close_cannot_reenter(self):
        _original, store, replay, pointer = self.saved()
        pager, partials, reserve = self.pager("failed-init"), [], self.policy.reserve_ram
        def callback(count, operation="native RAM allocation"):
            if operation == "Basic packed owner/read custody":
                actual = next(domain for domain in F._DOMAINS if domain.pager is pager)
                self.assertEqual(actual._phase, "deferred")
                with self.assertRaises(RuntimeError): actual.close()
                self.assertEqual(len(actual._children), 1)
                partials.append(actual._children[0])
                self.assertIs(type(partials[0]), BasicPackedOwner)
                raise OSError("controlled first deferred owner allocation refused")
            return reserve(count, operation)
        with patch.object(self.policy, "reserve_ram", side_effect=callback):
            with self.assertRaisesRegex(OSError, "deferred owner") as raised:
                S.restore_basic_component(store, pointer, pager, replay, self.directory / "failed-engine")
        actual = raised.exception.retirement_owner
        self.assertIs(type(actual), F.BasicNativeDomain)
        self.domains.append(actual)
        self.assertIn(partials[0], actual._children)
        self.assertFalse(partials[0]._closed)
        actual.close()
        self.assertTrue(partials[0]._closed)
        self.assertEqual(pager._owners, {})

    def test_partial_child_close_and_checkpoint_lease_ack_loss_keep_exact_cleanup_owners_and_deny_ready_use(self):
        domain = self.born()
        child = domain._children[-1]
        lease, release, once = child._custody_lease, child._custody_lease.release, [True]
        def lose_child_ack():
            release()
            if once.pop() if once else False: raise OSError("controlled child close ACK loss")
        with patch.object(lease, "release", side_effect=lose_child_ack):
            with self.assertRaises(BasicOwnerCleanupPending): domain.close()
            self.assertEqual(domain._phase, "closing")
            with self.assertRaises(RuntimeError): domain.require_ready()
            with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("same child cleanup cannot admit")):
                domain.close()
        self.assertEqual(domain._phase, "closed")
        second = self.born("snapshot-close")
        source = second.checkpoint_source()
        self.snapshots.append(source)
        held, release_held, fail = source._lease, source._lease.release, [True]
        def lose_snapshot_ack():
            release_held()
            if fail.pop() if fail else False: raise OSError("controlled snapshot release ACK loss")
        with patch.object(held, "release", side_effect=lose_snapshot_ack):
            with self.assertRaises(BasicOwnerCleanupPending): source.close()
            self.assertIs(second._snapshot, source)
            self.assertTrue(all(second.pager._owners[owner].pins == 1 for owner in second._children))
            with self.assertRaises(RuntimeError): second.require_ready()
            with patch.object(self.policy, "reserve_ram", side_effect=AssertionError("snapshot cleanup cannot admit")):
                source.close()
        second.require_ready()


if __name__ == "__main__": unittest.main()
