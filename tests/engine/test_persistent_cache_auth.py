"""Private pipe/HMAC/epoch/anchor metadata only; no Torch or neural model."""
import base64
import copy
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import types
import unittest
import weakref
from unittest.mock import patch


ENGINE = Path(__file__).resolve().parents[2] / "engine"
if str(ENGINE) not in sys.path: sys.path.insert(0, str(ENGINE))
BOOT = importlib.import_module("cache_auth_bootstrap")
PACKAGE = "persistent_cache_auth_metadata_fixture"
package = types.ModuleType(PACKAGE); package.__path__ = [str(ENGINE / "omni_core")]
sys.modules[PACKAGE] = package
AUTH = importlib.import_module(PACKAGE + ".persistent_cache_auth")
ANCHOR = importlib.import_module(PACKAGE + ".checkpoint_cache_anchor")


class Lease:
    def __init__(self, policy, size): self.policy, self.size, self.closed = policy, size, False
    def release(self):
        if self.policy.release_failure:
            self.policy.release_failure = False
            raise RuntimeError("metadata release acknowledgement unavailable")
        if not self.closed: self.policy.held -= self.size; self.closed = True


class Policy:
    def __init__(self): self.held, self.refuse, self.release_failure = 0, False, False
    def reserve_ram(self, size, _purpose):
        if self.refuse: raise RuntimeError("selected metadata budget unavailable")
        self.held += size
        return Lease(self, size)


class Decoder:
    def __init__(self): self.revision = 0
    def _generation_signature(self, _cue, *, learned_only): return ("metadata-only-current-parameters", self.revision)


class BrainMetadata:
    def __init__(self, owner):
        self.brain_id, self.resource_policy, self.decoder = owner, Policy(), Decoder()
        self.mutable_state_manifest = {"format": "verified-fixture-root", "activeGeneration": "committed-generation-1", "sha256": "a" * 64}
        self.memory = types.SimpleNamespace(persistence_manifest={"format": "verified-fixture-memory", "sha256": "b" * 64})
        self.ultra_state_manifest, self._connected_graph_states = None, None


class WorkerMetadata:
    worker_role = "neural"
    def __init__(self): self.brains = {}


class PersistentAuthenticationCases(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="private-cache-auth-")
        self.root = Path(self.temp.name).resolve() / "installation-private"
        self.root.mkdir(mode=0o700)
        self.owner, self.secret = "brain-a", secrets.token_bytes(32)
        self.key_path, self.epoch_path = self.root / "brain-a.key.json", self.root / "brain-a.epoch.json"
        self.key = {"format": "omni-private-cache-auth-key", "version": 1, "brainId": self.owner,
            "keyId": hashlib.sha256(self.secret).hexdigest(), "secret": base64.b64encode(self.secret).decode("ascii")}
        self.write(self.key_path, self.key)
        self.write(self.epoch_path, {"format": "omni-private-cache-auth-epoch", "version": 1, "brainId": self.owner, "epoch": secrets.token_hex(16)})
        self.brains = []
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for brain in self.brains: ANCHOR.retire_checkpoint_anchor(brain)
        self.temp.cleanup()

    def write(self, path, value):
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "wb") as stream: stream.write(json.dumps(value).encode("ascii"))

    def packet(self, *, unavailable=False):
        return {"format": "omni-private-cache-auth-bootstrap", "version": 1, "brainId": self.owner,
            "authorityPath": str(self.key_path), "epochPath": str(self.epoch_path),
            "keyId": None if unavailable else self.key["keyId"], "secret": None if unavailable else self.key["secret"]}

    def capture(self, packet=None, *, role="neural", owner=None, expected=False):
        # A real worker consumes fd3 before any Store/SDK exists. Combined
        # constructor-free suites already have deferred object finalizers;
        # flush/fence those before temporarily borrowing their descriptor slot.
        gc.collect()
        enabled = gc.isenabled(); gc.disable()
        previous, read, write = None, None, None
        try:
            try: previous = os.dup(3)
            except OSError: previous = None
            read, write = os.pipe()
            if read != 3: os.dup2(read, 3); os.close(read)
            read = None
            raw = json.dumps(self.packet() if packet is None else packet).encode("ascii") + b"\n"
            os.write(write, raw); os.close(write); write = None
            with patch.dict(os.environ, {"OMNI_PERSISTENT_CACHE_AUTH_FD": "3", "OMNI_WORKER_ROLE": role,
                    "OMNI_PERSISTENT_CACHE_AUTH_EXPECTED": "1" if expected else "",
                    "OMNI_MEMORY_OWNER_SCOPE": "brain-worker-family", "OMNI_MEMORY_BRAIN_OWNER_ID": owner or self.owner}):
                result = BOOT.capture_owned_cache_auth_bootstrap()
                self.assertNotIn("OMNI_PERSISTENT_CACHE_AUTH_FD", os.environ)
                return result
        finally:
            try:
                if write is not None: os.close(write)
                if read is not None and read != 3: os.close(read)
                if previous is not None: os.dup2(previous, 3); os.close(previous)
                else:
                    try: os.close(3)
                    except OSError: pass
            finally:
                if enabled: gc.enable()

    def binding(self, bootstrap=None):
        bootstrap = self.capture() if bootstrap is None else bootstrap
        worker, brain = WorkerMetadata(), BrainMetadata(self.owner)
        worker.brains[self.owner] = brain
        self.brains.append(brain)
        self.assertTrue(ANCHOR.note_verified_checkpoint_load(brain))
        self.assertTrue(AUTH.register_cache_auth_worker(worker, bootstrap))
        self.assertTrue(AUTH.bind_cache_auth_brain(worker, brain))
        anchor = ANCHOR.current_checkpoint_anchor(brain)
        claims = {name: hashlib.sha256(name.encode()).hexdigest() for name in AUTH._DIGESTS}
        claims.update(sourceSha256=AUTH.persistent_cache_source_sha256(brain, anchor), cut=32)
        return worker, brain, anchor, claims

    def test_cross_restart_proof_uses_private_key_and_fresh_issued_checkpoint_not_imported_capability(self):
        worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        self.assertIsNotNone(proof)
        serialized = json.dumps(proof)
        self.assertNotIn(self.key["secret"], serialized); self.assertNotIn("authorityPath", serialized)
        worker.brains.clear(); ANCHOR.retire_checkpoint_anchor(brain)
        worker2, restored, current, current_claims = self.binding()
        self.assertEqual(current_claims, claims)
        self.assertTrue(AUTH.verify_persistent_cache(restored, current, current_claims, json.loads(serialized)))
        self.assertIs(worker2.brains[self.owner], restored)

    def test_json_and_forged_bootstrap_cannot_issue_signing_or_checkpoint_authority(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        copied = ANCHOR.checkpoint_anchor_binding(brain, anchor)
        self.assertFalse(AUTH.verify_persistent_cache(brain, json.loads(json.dumps(copied)), claims, proof))
        forged = object.__new__(BOOT._Bootstrap)
        self.assertIsNone(BOOT.bootstrap_owner(forged))
        self.assertFalse(AUTH.register_cache_auth_worker(WorkerMetadata(), forged))
        self.assertIsNone(AUTH.sign_persistent_cache({"brainId": self.owner}, copied, claims))
        self.assertIsNone(self.capture(proof))
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, {**claims, "chosenResult": "untrusted text"}))

    def test_every_digest_cut_owner_epoch_and_mac_tamper_is_an_ordinary_miss(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        for name in claims:
            changed = {**claims, name: 33 if name == "cut" else "f" * 64}
            self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, changed, proof), name)
        for name, value in (("brainId", "brain-b"), ("epoch", "f" * 32), ("mac", "0" * 64), ("keyId", "f" * 64)):
            self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, {**proof, name: value}), name)
        self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, {**proof, "extra": True}))
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, {**claims, "cut": True}))

    def test_explicit_revoke_invalidates_old_proofs_without_any_parameter_change(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        before = AUTH.persistent_cache_source_sha256(brain, anchor)
        self.assertTrue(AUTH.revoke_persistent_cache(brain))
        self.assertEqual(before, AUTH.persistent_cache_source_sha256(brain, anchor))
        self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, proof))
        fresh = AUTH.sign_persistent_cache(brain, anchor, claims)
        self.assertNotEqual(fresh["epoch"], proof["epoch"])
        self.assertTrue(AUTH.verify_persistent_cache(brain, anchor, claims, fresh))

    def test_missing_key_still_has_main_issued_revocation_and_recovery_cannot_revive_old_proof(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        self.key_path.unlink()
        unavailable = self.capture(self.packet(unavailable=True))
        self.assertEqual(BOOT.bootstrap_owner(unavailable), self.owner)
        _worker2, no_key, current, body = self.binding(unavailable)
        self.assertIsNone(AUTH.sign_persistent_cache(no_key, current, body))
        self.assertFalse(AUTH.verify_persistent_cache(no_key, current, body, proof))
        self.assertTrue(AUTH.revoke_persistent_cache(no_key))
        self.write(self.key_path, self.key)
        _worker3, recovered, current, body = self.binding()
        self.assertFalse(AUTH.verify_persistent_cache(recovered, current, body, proof))
        self.assertIsNotNone(AUTH.sign_persistent_cache(recovered, current, body))

    def test_corrupt_epoch_and_key_fail_miss_and_revocation_never_requires_a_key(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        self.write(self.epoch_path, {"untrusted": True})
        self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, proof))
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        self.assertTrue(AUTH.revoke_persistent_cache(brain))
        self.write(self.key_path, {"untrusted": True})
        unavailable = self.capture()  # A raced/invalid key downgrades, not loses revocation.
        self.assertEqual(BOOT.bootstrap_owner(unavailable), self.owner)
        _other, current, token, body = self.binding(unavailable)
        self.assertTrue(AUTH.revoke_persistent_cache(current))
        self.write(self.key_path, self.key)
        self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, proof))

    def test_configured_but_missing_bootstrap_never_reports_successful_clear_before_recovery(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        failed = self.capture({"unavailable-launch-packet": True}, expected=True)
        self.assertEqual(BOOT.bootstrap_owner(failed), self.owner)
        _missing_worker, no_transport, current, body = self.binding(failed)
        self.assertIsNone(AUTH.sign_persistent_cache(no_transport, current, body))
        self.assertFalse(AUTH.verify_persistent_cache(no_transport, current, body, proof))
        cleared = False
        with self.assertRaisesRegex(RuntimeError, "revocation is unavailable"):
            AUTH.revoke_persistent_cache(no_transport)
            cleared = True
        self.assertFalse(cleared)
        # Recovery may still read old data because the clear correctly FAILED;
        # after the actual durable retry, no old proof may reappear.
        _restored_worker, restored, current, body = self.binding()
        self.assertTrue(AUTH.revoke_persistent_cache(restored))
        self.assertFalse(AUTH.verify_persistent_cache(restored, current, body, proof))

    def test_no_key_no_scope_wrong_owner_and_inspection_never_sign(self):
        self.assertIsNone(self.capture(role="inspection"))
        self.assertIsNone(self.capture(owner="brain-b"))
        with patch.dict(os.environ, {"OMNI_PERSISTENT_CACHE_AUTH_FD": "", "OMNI_CACHE_AUTH_SECRET": self.key["secret"]}):
            self.assertIsNone(BOOT.capture_owned_cache_auth_bootstrap())
        worker, brain, anchor, claims = self.binding()
        worker.worker_role = "inspection"
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        worker.worker_role = "neural"; worker.brains.clear()
        self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, {}))

    def test_actual_source_epoch_policy_rebind_and_metadata_quota_remain_authoritative(self):
        worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        brain.resource_policy.refuse = True
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, proof))
        brain.resource_policy.refuse = False
        brain.resource_policy = Policy()
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        self.assertTrue(AUTH.bind_cache_auth_brain(worker, brain))
        self.assertTrue(AUTH.verify_persistent_cache(brain, anchor, claims, proof))
        brain.decoder.revision += 1
        self.assertFalse(AUTH.verify_persistent_cache(brain, anchor, claims, proof))

    def test_verification_stop_outlives_a_refused_metadata_release(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        policy = brain.resource_policy
        before = policy.held
        stop = InterruptedError("Stop during original signer verification")
        policy.release_failure = True
        try:
            with patch.object(AUTH, "verify_bound_claims", side_effect=stop):
                with self.assertRaises(InterruptedError) as actual:
                    AUTH.verify_persistent_cache(brain, anchor, claims, proof)
            self.assertIs(actual.exception, stop)
            self.assertIsInstance(stop.cleanup_error, RuntimeError)
            self.assertEqual(policy.held, before + 16384)
            AUTH._reap_retired()
            self.assertEqual(policy.held, before)
        finally:
            AUTH._reap_retired()
            stop.__traceback__ = None

    def test_release_failure_retains_charge_and_no_proof_publishes_until_retry(self):
        _worker, brain, anchor, claims = self.binding()
        original = brain.resource_policy.held
        brain.resource_policy.release_failure = True
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        self.assertEqual(brain.resource_policy.held, original + 16384)
        self.assertIsNotNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        self.assertEqual(brain.resource_policy.held, original)

    def test_retired_metadata_is_retryable_after_policy_replacement(self):
        worker, brain, anchor, claims = self.binding()
        previous = brain.resource_policy
        original = previous.held
        previous.release_failure = True
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        self.assertEqual(previous.held, original + 16384)
        brain.resource_policy = Policy()
        self.assertTrue(AUTH.bind_cache_auth_brain(worker, brain))
        self.assertEqual(previous.held, original)

    def test_bounded_global_retry_keeps_real_custody_after_owner_gc(self):
        worker, brain, anchor, claims = self.binding()
        policy = brain.resource_policy
        policy.release_failure = True
        self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
        ANCHOR.retire_checkpoint_anchor(brain)
        self.assertEqual(policy.held, 16384)
        worker.brains.clear(); self.brains.remove(brain)
        brain_ref, worker_ref = weakref.ref(brain), weakref.ref(worker)
        del brain, worker, anchor, claims
        gc.collect()
        self.assertIsNone(brain_ref()); self.assertIsNone(worker_ref())
        self.assertEqual(AUTH._reap_retired(), 1)
        self.assertEqual(policy.held, 0)

    def test_global_retirement_window_is_bounded_without_dropping_the_remainder(self):
        policies = []
        with patch.object(AUTH, "_reap_retired", return_value=0):
            for _index in range(9):
                _worker, brain, anchor, claims = self.binding()
                baseline = brain.resource_policy.held
                brain.resource_policy.release_failure = True
                self.assertIsNone(AUTH.sign_persistent_cache(brain, anchor, claims))
                policies.append((brain.resource_policy, baseline))
        self.assertEqual(AUTH._reap_retired(), 8)
        self.assertEqual(sum(policy.held - baseline for policy, baseline in policies), 16384)
        self.assertEqual(AUTH._reap_retired(), 1)
        self.assertEqual(sum(policy.held - baseline for policy, baseline in policies), 0)

    def test_failed_epoch_publication_is_not_reported_as_successful_forgetting(self):
        _worker, brain, anchor, claims = self.binding()
        proof = AUTH.sign_persistent_cache(brain, anchor, claims)
        with patch.object(BOOT.os, "replace", side_effect=OSError("epoch publication refused")):
            with self.assertRaisesRegex(OSError, "epoch publication refused"):
                AUTH.revoke_persistent_cache(brain)
        self.assertTrue(AUTH.verify_persistent_cache(brain, anchor, claims, proof))
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["brain-a.epoch.json", "brain-a.key.json"])

    def test_opaque_capability_cannot_be_copied_or_serialized(self):
        value = self.capture()
        self.assertIsNone(copy.deepcopy(value))
        import pickle
        with self.assertRaises(TypeError): pickle.dumps(value)
        self.assertNotIn("torch", sys.modules)


if __name__ == "__main__": unittest.main()
