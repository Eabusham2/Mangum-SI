"""Actual selected-file display projection; no neural runtime restoration.

The parent component pointers are closed protocol fixtures, not CompleteState
or learned-model qualification. Safetensor bytes, immutable descriptors and
ResourcePolicy/SQLite escrow are real. No tensor is created by these cases.
"""
from contextlib import ExitStack
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from typing import Any, Dict, Optional


PACKAGE = "_omni_idle_saved_display_contract"
if PACKAGE not in sys.modules:
    package = types.ModuleType(PACKAGE)
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
    sys.modules[PACKAGE] = package
display = importlib.import_module(PACKAGE + ".idle_saved_presentation")
idle = importlib.import_module(PACKAGE + ".idle_speech")
offload = importlib.import_module(PACKAGE + ".offload")
ledger_module = importlib.import_module(PACKAGE + ".shared_resource_ledger")
codec = importlib.import_module(PACKAGE + ".execution_state_codec")


def encoded(value):
    if value is None or type(value) in (bool, int, float, str): return value
    if type(value) is dict:
        return {"kind": "map", "entries": [[key, encoded(item)] for key, item in value.items()]}
    if type(value) is list: return {"kind": "list", "items": [encoded(item) for item in value]}
    raise AssertionError("fixture accepts only its plain source metadata")


class IdleSavedPresentationCases(unittest.TestCase):
    def setUp(self):
        self.scope = ExitStack()
        self.addCleanup(self.scope.close)
        self.scope.enter_context(patch.dict(os.environ, {}, clear=True))
        self.root = Path(self.scope.enter_context(tempfile.TemporaryDirectory(prefix="omni-idle-display-")))
        self.engine = self.root / "engine"
        self.engine.mkdir()
        reading = offload.ResourceReading(32 * offload.GIB, 31 * offload.GIB,
            offload.MIB, 128 * offload.GIB, 100 * offload.GIB)
        self.ledger = ledger_module.SharedResourceLedger(self.root / "quota.sqlite3", process_alive=lambda _pid: True)
        self.policy = offload.ResourcePolicy(self.root, reading_provider=lambda: reading,
            shared_resource_owner_id="idle-file-display", shared_storage_pool_bytes=offload.MIB,
            shared_ledger=self.ledger)
        self.brain = types.SimpleNamespace(brain_id="idle-file-display", engine_path=self.engine,
            config=types.SimpleNamespace(hardware_tier="personal"), resource_policy=self.policy)
        self.params = {"brainId": self.brain.brain_id, "storagePath": str(self.root), "requestId": "main-display-exact"}
        self.events = []
        self.scope.callback(self.retire)

    def retire(self):
        display.retry_saved_presentation_cleanup(self.brain)

    def notify(self, kind, **event):
        self.events.append((kind, event))

    def fixture(self, public=" \n" + "€" * 4100 + "\t", *, private=b"\xf0\x90", native=False, regional=False, regional_version=1):
        public_bytes = public.encode("utf8")
        values = [1, 260] + [value + 3 for value in public_bytes + private]
        header = json.dumps({"activity": {"dtype": "I64", "shape": [1, len(values)],
            "data_offsets": [0, len(values) * 8]}}, separators=(",", ":")).encode("utf8")
        header += b" " * (-len(header) % 8)
        raw = struct.pack("<Q", len(header)) + header + struct.pack("<%dq" % len(values), *values)
        source = {"idleCycleIndex": 4, "attentionEpoch": 5, "traceId": "d" * 32,
            "parameterChecksumBefore": "a" * 64, "parameterChecksumAfter": "b" * 64}
        continuation = {"format": "omni-idle-speech-continuation", "version": 2,
            "brainId": self.brain.brain_id, "jobId": "c" * 32, "promptFree": True, "promptTokenCount": 0,
            "source": source, "completion": {"trace": {"id": source["traceId"], "promptTokenCount": 0,
                "hiddenBehavioralPrompt": False}, "clockValue": 100., "previous": {"idleCycles": 4,
                "lastIdleCycleAt": 0., "lastActivityDecay": 0., "lastVisibleActionAt": 0.},
                "plasticityEvents": 0, "confidence": .8, "activeAssemblyIds": [], "afterimageId": ""},
            "sampling": {"temperature": .9, "topK": 40, "noise": 0., "seed": 12}, "boundaryTokenIds": [1, 260],
            "presentation": {"sequence": 17 if public else 0, "utf8Bytes": len(public_bytes),
                "outputTokens": len(public_bytes), "sha256": hashlib.sha256(public_bytes).hexdigest()}}
        pointer = lambda marker: {"activeGeneration": marker * 64, "contentSha256": marker * 64}
        if native:
            native_pointer = lambda marker: {"format": "omni-ultra-state-pointer", "version": 1,
                "owner": "idle-display:" + marker, "generation": "gen-" + marker * 32,
                "revision": 1, "manifestSha256": marker * 64}
            neural = {"format": "omni-ultra-native-neural-component", "version": 1, "pointer": native_pointer("a")}
            memory = {"format": "omni-ultra-native-memory-component", "version": 1, "pointer": native_pointer("b"),
                "counts": {"neurons": 0, "assemblies": 0, "synapses": 0}}
            binding = {"neural": neural, "memory": memory, "parameterChecksum": "e" * 64, "attentionEpoch": 5}
            self.brain.config.hardware_tier = "ultra-workstation"
        else:
            neural, memory = pointer("a"), pointer("b")
            binding = {"mutableState": neural, "substrate": memory, "parameterChecksum": "e" * 64, "attentionEpoch": 5}
        fields = encoded({"input_length": 2, "token_budget": None, "emission_start": 2 + len(public_bytes),
            "last_text_boundary": 2 + len(public_bytes)})
        fields["entries"].append(["generated", {"kind": "tensor", "file": "t-0.safetensors"}])
        cursor = {"kind": "ultra-generation-v1" if native else "standard-regional-generation-v%d" % regional_version if regional else "generation", "fields": fields}
        if native or regional: cursor["activity"] = {"kind": "never-decode-native-activity"}
        payload = {"kind": "map", "entries": [["cursor", cursor], ["continuation", encoded(continuation)],
            ["activityClock", {"kind": "never-decode-clock"}],
            ["privateRngOwner" if native else "globalRng", {"kind": "never-adopt-rng"}]]}
        record = {"format": idle.FORMAT, "version": 1, "kind": "ultra" if native else "standard",
            "brainId": self.brain.brain_id, "jobId": "c" * 32, "checkpointId": "f" * 32,
            "status": "suspended", "phase": "idle-speech", "promptFree": True, "promptTokenCount": 0,
            "backend": "declared-file-only-protocol-fixture", "source": source, "binding": binding,
            "bindingId": "", "minimumContextTokens": 2, "files": {"t-0.safetensors": {
                "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "device": "cpu",
                "shape": [1, len(values)], "dtype": "torch.int64"}}, "payload": payload,
            "ultraRuntimeCompatibility" if native else "runtimeCompatibility": {"fileOnlyFixture": True}}
        record["bindingId"] = idle._binding_id(record)
        directory = self.engine / "idle-speech" / record["jobId"] / record["checkpointId"]
        directory.mkdir(parents=True, exist_ok=True)
        token_file = directory / "t-0.safetensors"
        token_file.write_bytes(raw)
        parent = {"brain_id": self.brain.brain_id, "mutable_state": neural, "substrate": {"persistence": memory},
            "ultra_idle_speech" if native else "idle_speech": record}
        self.select(parent)
        return parent, token_file, public

    def select(self, parent):
        record = parent.get("idle_speech") or parent.get("ultra_idle_speech")
        if record:
            directory = self.engine / "idle-speech" / record["jobId"] / record["checkpointId"]
            raw = idle.canonical(record)
            (directory / ("m-" + hashlib.sha256(raw).hexdigest() + ".json")).write_bytes(raw)
        (self.engine / "brain.json").write_bytes(idle.canonical(parent))

    def prohibited(self):
        stack = ExitStack()
        for name in ("tensor", "empty", "zeros", "ones", "frombuffer", "from_numpy", "set_rng_state", "manual_seed"):
            stack.enter_context(patch.object(idle.torch, name, side_effect=AssertionError("saved display must not construct tensors or adopt RNG")))
        stack.enter_context(patch.object(codec.ExecutionStateReader, "__init__", side_effect=AssertionError("saved display must not restore an execution reader")))
        stack.enter_context(patch.object(codec.ExecutionStateReader, "decode", side_effect=AssertionError("saved display must not decode a cursor")))
        stack.enter_context(patch.object(idle.IdleSpeechSession, "__init__", side_effect=AssertionError("saved display must not create an idle invocation")))
        return stack

    def test_actual_selected_i64_projection_is_bounded_exact_and_excludes_private_bytes_for_both_architectures(self):
        for native in (False, True):
            with self.subTest(native=native):
                self.events.clear()
                parent, token_file, public = self.fixture(native=native)
                before = (self.engine / "brain.json").read_bytes(), token_file.read_bytes()
                reads, preads = [], []
                read, pread = os.read, os.pread
                def bounded_read(fd, count):
                    reads.append(count)
                    return read(fd, count)
                def bounded_pread(fd, count, offset):
                    preads.append(count)
                    return pread(fd, count, offset)
                with self.prohibited(), patch.object(display.os, "read", bounded_read), patch.object(display.os, "pread", bounded_pread):
                    result = display.present_saved_idle_speech(self.brain, self.params, self.notify)
                self.assertTrue(result["found"])
                prefixes = [row["data"] for kind, row in self.events if kind == "idle-speech-prefix"]
                self.assertEqual("".join(row["delta"] for row in prefixes), public)
                self.assertTrue(prefixes[-1]["complete"])
                self.assertTrue(all(len(row["delta"].encode("utf8")) <= 4096 for row in prefixes))
                self.assertTrue(all(count <= 32768 for count in reads + preads))
                self.assertEqual({row["sequence"] for row in prefixes}, {17})
                self.assertEqual({row["data"]["jobId"] for _kind, row in self.events}, {"c" * 32})
                self.assertEqual({row["data"]["traceId"] for _kind, row in self.events}, {"d" * 32})
                self.assertFalse(any(kind == "idle-speech-token" for kind, _row in self.events))
                self.assertEqual(((self.engine / "brain.json").read_bytes(), token_file.read_bytes()), before)
                self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_changed_descriptor_or_token_bytes_refuse_without_a_completed_projection(self):
        parent, token_file, _public = self.fixture(public="exact")
        record = parent["idle_speech"]
        descriptor = token_file.parent / ("m-" + hashlib.sha256(idle.canonical(record)).hexdigest() + ".json")
        descriptor.write_bytes(b" " + descriptor.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "checksum"):
            display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertEqual(self.events, [])
        self.select(parent)
        content = bytearray(token_file.read_bytes()); content[-1] ^= 1; token_file.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "checksum"):
            display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertEqual(self.events, [])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_selected_new_standard_regional_cursor_projects_only_i64_without_decoding_activity(self):
        _parent, _token_file, public = self.fixture(regional=True)
        with self.prohibited():
            result = display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertTrue(result["found"])
        prefixes = [row["data"] for kind, row in self.events if kind == "idle-speech-prefix"]
        self.assertEqual("".join(row["delta"] for row in prefixes), public)
        self.assertTrue(all(len(row["delta"].encode("utf8")) <= 4096 for row in prefixes))
        self.assertTrue(prefixes[-1]["complete"])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_selected_standard_v2_activity_is_not_reconstructed_or_relabelled_by_display(self):
        parent, token_file, public = self.fixture(regional=True, regional_version=2)
        before = (token_file.read_bytes(), (self.engine / "brain.json").read_bytes())
        with self.prohibited():
            result = display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertTrue(result["found"])
        prefixes = [row["data"] for kind, row in self.events if kind == "idle-speech-prefix"]
        self.assertEqual("".join(row["delta"] for row in prefixes), public)
        self.assertTrue(prefixes[-1]["complete"])
        self.assertTrue(all(len(row["delta"].encode("utf8")) <= 4096 for row in prefixes))
        self.assertEqual((token_file.read_bytes(), (self.engine / "brain.json").read_bytes()), before)
        self.assertEqual(dict(parent["idle_speech"]["payload"]["entries"])["cursor"]["kind"], "standard-regional-generation-v2")
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_selected_standard_v3_delayed_activity_is_not_decoded_by_display(self):
        parent, token_file, public = self.fixture(regional=True, regional_version=3)
        before = token_file.read_bytes(), (self.engine / "brain.json").read_bytes()
        with self.prohibited():
            result = display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertTrue(result["found"])
        prefixes = [row["data"] for kind, row in self.events if kind == "idle-speech-prefix"]
        self.assertEqual("".join(row["delta"] for row in prefixes), public)
        self.assertTrue(prefixes[-1]["complete"])
        self.assertEqual(dict(parent["idle_speech"]["payload"]["entries"])["cursor"]["kind"], "standard-regional-generation-v3")
        self.assertEqual((token_file.read_bytes(), (self.engine / "brain.json").read_bytes()), before)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_legacy_unpublished_cursor_never_infers_public_text_from_emission_start(self):
        parent, _token_file, _public = self.fixture(public="decoder-private-output")
        continuation = dict(parent["idle_speech"]["payload"]["entries"])["continuation"]
        continuation["entries"] = [[key, value] for key, value in continuation["entries"] if key != "presentation"]
        next(pair for pair in continuation["entries"] if pair[0] == "version")[1] = 1
        self.select(parent)
        with self.prohibited():
            result = display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertTrue(result["found"])
        self.assertEqual([kind for kind, _row in self.events], ["idle-speech-start"])
        self.assertEqual(self.events[0][1]["data"]["presentation"], {"sequence": 0, "utf8Bytes": 0,
            "outputTokens": 0, "sha256": hashlib.sha256(b"").hexdigest()})
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_empty_tagged_map_still_requires_its_closed_envelope(self):
        for malformed in ({"kind": "map"}, {"kind": "map", "entries": [], "extra": True},
                {"kind": "map", "entries": {}}, {"kind": "map", "entries": [["x", 1], ["x", 2]]}):
            with self.subTest(value=malformed), self.assertRaises(ValueError):
                display._plain(malformed)
        self.assertEqual(display._plain({"kind": "map", "entries": []}), {})

    def test_live_borrowed_tensor_reconstruction_obeys_the_same_utf8_delta_limit(self):
        # This is the real shared reconstruction method over a tiny test-owned
        # tensor; sampler ownership has its separate actual live-boundary proof.
        public = " \n" + "𐐀€" * 2100 + "\t"
        raw = public.encode("utf8")
        generated = idle.torch.tensor([[1, 260] + [value + 3 for value in raw + b"\xf0\x90"]], dtype=idle.torch.long)
        evidence = {"sequence": 17, "utf8Bytes": len(raw), "outputTokens": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest()}
        owner = types.SimpleNamespace(brain=self.brain, continuation={"presentation": dict(evidence),
            "jobId": "c" * 32, "source": {"traceId": "d" * 32}},
            handoff=types.SimpleNamespace(emit=lambda kind, data: self.events.append((kind, data))))
        with self.prohibited():
            idle.IdleSpeechSession._emit_prefix_from_source(owner, evidence, None, generated=generated, emission_start=2 + len(raw))
        prefixes = [row for kind, row in self.events if kind == "idle-speech-prefix"]
        self.assertEqual("".join(row["delta"] for row in prefixes), public)
        self.assertTrue(all(len(row["delta"].encode("utf8")) <= 4096 for row in prefixes))
        self.assertTrue(prefixes[-1]["complete"])
        self.assertEqual(owner.continuation["presentation"], evidence)
        self.assertFalse(any(kind == "idle-speech-token" for kind, _row in self.events))
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_actual_serial_worker_handler_uses_only_its_loaded_brain_and_never_gets_or_loads_one(self):
        self.fixture(public="actual file-only worker prefix")
        worker_path = Path(__file__).resolve().parents[2] / "engine" / "worker.py"
        tree = ast.parse(worker_path.read_text())
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Worker")
        fault = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RpcFault")
        handler = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "idle_speech_saved_presentation")
        namespace = {"Any": Any, "Dict": Dict, "Optional": Optional}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fault, handler], type_ignores=[])), str(worker_path), "exec"), namespace)
        def forbidden(*_args, **_kwargs): raise AssertionError("saved display must not get/load/create an owner")
        owner = types.SimpleNamespace(worker_role="neural", brains={self.brain.brain_id: self.brain},
            notify=self.notify, _get=forbidden, load=forbidden, create=forbidden)
        root = types.ModuleType("omni_core")
        root.__path__ = [str(worker_path.parent / "omni_core")]
        steering = importlib.import_module(PACKAGE + ".idle_steering")
        with patch.dict(sys.modules, {"omni_core": root, "omni_core.idle_steering": steering,
                "omni_core.idle_saved_presentation": display}), self.prohibited():
            result = namespace[handler.name](owner, self.params, "wire-display-request")
            self.assertTrue(result["found"])
            owner.brains = {}
            with self.assertRaises(namespace["RpcFault"]) as absent:
                namespace[handler.name](owner, self.params, "wire-display-request")
        self.assertEqual(absent.exception.code, -32021)
        self.assertTrue(absent.exception.data["sourcePreserved"])
        dispatch = next(node for node in worker.body if isinstance(node, ast.FunctionDef) and node.name == "dispatch_control")
        self.assertFalse(any(isinstance(node, ast.Constant) and node.value == "idle_speech_saved_presentation" for node in ast.walk(dispatch)))
        transport = ast.parse(worker_path.with_name("worker_transport.py").read_text())
        self.assertFalse(any(isinstance(node, ast.Constant) and node.value == "idle_speech_saved_presentation" for node in ast.walk(transport)))
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_parent_replacement_during_delivery_never_finishes_or_changes_the_selected_source(self):
        parent, token_file, _public = self.fixture()
        before = token_file.read_bytes()
        replacement = self.engine / "replacement.json"
        replacement.write_bytes(idle.canonical(parent))
        def replaced(kind, **event):
            self.notify(kind, **event)
            if kind == "idle-speech-start": os.replace(replacement, self.engine / "brain.json")
        with self.assertRaisesRegex(ValueError, "changed"):
            display.present_saved_idle_speech(self.brain, self.params, replaced)
        self.assertFalse(any(row["data"].get("complete") is True for _kind, row in self.events))
        self.assertEqual(token_file.read_bytes(), before)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_policy_or_brain_identity_swap_cannot_redirect_an_issued_display_capability(self):
        self.fixture(public="exact published source")
        for field, foreign in (("resource_policy", types.SimpleNamespace(reserve_ram=self.policy.reserve_ram)),
                ("brain_id", "another-brain")):
            with self.subTest(field=field):
                self.events.clear()
                original = getattr(self.brain, field)
                def swapped(kind, **event):
                    self.notify(kind, **event)
                    if kind == "idle-speech-start": setattr(self.brain, field, foreign)
                try:
                    with self.assertRaisesRegex(ValueError, "actual owner"):
                        display.present_saved_idle_speech(self.brain, self.params, swapped)
                finally: setattr(self.brain, field, original)
                self.assertFalse(any(row["data"].get("complete") is True for _kind, row in self.events))
                self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_display_admission_failure_keeps_files_and_releases_earlier_real_reservations(self):
        _parent, token_file, _public = self.fixture()
        before = token_file.read_bytes(), (self.engine / "brain.json").read_bytes()
        reserve = self.policy.reserve_ram
        def refuse(size, purpose):
            if purpose == "idle saved presentation bounded I64 transfer":
                raise offload.NeuralStateResourcePause("test display admission", {"fixture": True})
            return reserve(size, purpose)
        with patch.object(self.policy, "reserve_ram", refuse):
            with self.assertRaisesRegex(offload.NeuralStateResourcePause, "test display admission"):
                display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertEqual(self.events, [])
        self.assertEqual((token_file.read_bytes(), (self.engine / "brain.json").read_bytes()), before)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_real_cleanup_failure_retains_same_readonly_owner_until_retry_without_reemission(self):
        self.fixture(public="exact")
        release = offload._PolicyResourceLease.release
        failures = []
        def interrupted(lease):
            if not failures:
                failures.append(1)
                raise OSError("lost cleanup before real lease release")
            return release(lease)
        with patch.object(offload._PolicyResourceLease, "release", interrupted):
            with self.assertRaises(display.IdleSavedPresentationCustodyError) as failed:
                display.present_saved_idle_speech(self.brain, self.params, self.notify)
        owner = failed.exception.retirement_owner
        self.assertTrue(owner.active)
        self.assertIs(self.brain.__dict__[display._RETIRED][0], owner)
        self.assertTrue(failed.exception.read_only)
        self.assertTrue(failed.exception.source_preserved)
        before = list(self.events)
        display.retry_saved_presentation_cleanup(self.brain)
        self.assertFalse(owner.active)
        self.assertNotIn(display._RETIRED, self.brain.__dict__)
        self.assertEqual(self.events, before)
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_first_stat_and_close_fault_retains_the_open_descriptor_even_during_source_construction(self):
        self.fixture(public="exact")
        for target in (str(self.engine.resolve()), "t-0.safetensors"):
            with self.subTest(target=target):
                actual_open, actual_stat, actual_close = os.open, os.fstat, os.close
                captured, failed_stat, failed_close = [], [], []
                def opened(path, *args, **kwargs):
                    descriptor = actual_open(path, *args, **kwargs)
                    if str(path) == target: captured.append(descriptor)
                    return descriptor
                def stat_once(descriptor):
                    if captured and descriptor == captured[-1] and not failed_stat:
                        failed_stat.append(1)
                        raise OSError("first stat unavailable after actual open")
                    return actual_stat(descriptor)
                def close_once(descriptor):
                    if captured and descriptor == captured[-1] and not failed_close:
                        failed_close.append(1)
                        raise OSError("first owned close unavailable")
                    return actual_close(descriptor)
                self.events.clear()
                with patch.object(display.os, "open", opened), patch.object(display.os, "fstat", stat_once), patch.object(display.os, "close", close_once):
                    with self.assertRaises(display.IdleSavedPresentationCustodyError) as failed:
                        display.present_saved_idle_speech(self.brain, self.params, self.notify)
                self.assertTrue(captured)
                owner = failed.exception.retirement_owner
                self.assertIs(self.brain.__dict__[display._RETIRED][0], owner)
                self.assertTrue(owner.active)
                actual_stat(captured[-1])
                display.retry_saved_presentation_cleanup(self.brain)
                self.assertFalse(owner.active)
                with self.assertRaises(OSError): actual_stat(captured[-1])
                self.assertEqual(self.events, [])
                self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)

    def test_absent_source_is_closed_false_not_permission_to_replay_or_discard(self):
        self.select({"brain_id": self.brain.brain_id})
        with self.prohibited():
            result = display.present_saved_idle_speech(self.brain, self.params, self.notify)
        self.assertEqual(result, {"format": "omni-idle-speech-saved-presentation-ack", "version": 1,
            "brainId": self.brain.brain_id, "requestId": self.params["requestId"], "found": False})
        self.assertEqual(self.events, [])
        self.assertEqual(self.ledger.status()["ramEscrowBytes"], 0)


if __name__ == "__main__": unittest.main()
