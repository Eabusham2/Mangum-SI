"""Native-writer exact-value admission; reader controls never perform inference."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import threading
from pathlib import Path

from exact_memory_context_queue import (EXACT_MEMORY_CANCEL, EXACT_MEMORY_CONTROLS,
    SOURCE_FORMAT, ExactMemoryAdmission, ExactMemoryInbox, exact_memory_proof)


MAX_PAGE_BYTES = 1024 * 1024  # Same bounded native adapter page, not a context cap.
MAX_RECORD_BYTES = ((MAX_PAGE_BYTES + 2) // 3) * 4 + 65536


def _same_file(row, identity):
    return (stat.S_ISREG(row.st_mode) and str(row.st_dev) == identity["device"]
        and str(row.st_ino) == identity["inode"] and row.st_size == identity["size"])


def _private_directory(path):
    row = path.lstat()
    if not stat.S_ISDIR(row.st_mode) or path.resolve() != path:
        raise ValueError("exact memory staging needs a private non-linked directory")
    if os.name != "nt" and (row.st_mode & 0o077 or hasattr(os, "getuid") and row.st_uid != os.getuid()):
        raise ValueError("exact memory stage belongs to another device user")


def open_exact_memory_stage(root, source):
    """Only main's trusted bootstrap root and one exact stage/file identity."""
    if not isinstance(root, str) or not root or not Path(root).is_absolute():
        raise ValueError("the exact memory staging root is not configured")
    base = Path(root)
    _private_directory(base)
    directory = base / source["stageId"]
    _private_directory(directory)
    path = directory / "values.jsonl"
    before = path.lstat()
    if not _same_file(before, source["fileIdentity"]) or stat.S_ISLNK(before.st_mode):
        raise ValueError("exact memory file identity/coverage changed")
    if os.name != "nt" and (before.st_mode & 0o077 or hasattr(os, "getuid") and before.st_uid != os.getuid()):
        raise ValueError("exact memory file is not private to this device user")
    descriptor = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    try:
        if not _same_file(os.fstat(descriptor), source["fileIdentity"]) or path.resolve() != path:
            raise ValueError("exact memory file changed before its native reader opened")
        return os.fdopen(descriptor, "rb", buffering=65536)
    except BaseException:
        os.close(descriptor)
        raise


def exact_memory_records(handle, source, current):
    """Validate every source/page byte, yielding the original JSONL bytes only."""
    digest, encoded, captured, previous_end, header_seen = hashlib.sha256(), 0, 0, None, False
    while True:
        if not current():
            raise ValueError("exact memory owner retired during native byte admission")
        raw = handle.readline(MAX_RECORD_BYTES + 1)
        if not raw:
            break
        if len(raw) > MAX_RECORD_BYTES or not raw.endswith(b"\n"):
            raise ValueError("exact memory record exceeds its native page envelope")
        encoded += len(raw)
        if encoded > source["encodedBytes"]:
            raise ValueError("exact memory stage exceeds committed byte coverage")
        row = json.loads(raw.decode("utf-8"), parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite exact memory metadata")))
        if not isinstance(row, dict):
            raise ValueError("exact memory record is not an object")
        if not header_seen:
            if (set(row) != {"format", "snapshotId", "snapshotSha256", "identity", "expectedBytes", "capturedBytes", "atomicSnapshot", "freshness"}
                    or row["format"] != SOURCE_FORMAT or row["snapshotId"] != source["snapshotId"]
                    or row["snapshotSha256"] != source["snapshotSha256"] or type(row["expectedBytes"]) is not int
                    or row["expectedBytes"] != source["capturedBytes"] or type(row["capturedBytes"]) is not int
                    or row["capturedBytes"] != source["capturedBytes"] or row["atomicSnapshot"] is not False
                    or row["freshness"] != "source-time-immutable" or not isinstance(row["identity"], dict)):
                raise ValueError("exact memory header lost its source-time snapshot binding")
            header_seen = True
        else:
            if (set(row) != {"segmentId", "address", "length", "sha256", "observedAt", "dataBase64"}
                    or any(not isinstance(row[key], str) or not row[key] for key in ("segmentId", "address", "sha256", "observedAt", "dataBase64"))
                    or type(row["length"]) is not int or not 0 < row["length"] <= MAX_PAGE_BYTES):
                raise ValueError("invalid exact memory source page")
            data = base64.b64decode(row["dataBase64"], validate=True)
            if (len(data) != row["length"] or base64.b64encode(data).decode("ascii") != row["dataBase64"]
                    or hashlib.sha256(data).hexdigest() != row["sha256"]):
                raise ValueError("exact memory page bytes failed their count/hash")
            try:
                address = int(row["address"], 16)
            except ValueError as error:
                raise ValueError("invalid exact memory page address") from error
            if row["address"] != "0x%x" % address or address < 0 or previous_end is not None and address < previous_end:
                raise ValueError("exact memory pages overlap or changed address order")
            previous_end = address + len(data)
            captured += len(data)
            if captured > source["capturedBytes"]:
                raise ValueError("exact memory pages exceed captured coverage")
        digest.update(raw)
        yield raw
    if (not header_seen or encoded != source["encodedBytes"] or captured != source["capturedBytes"]
            or digest.hexdigest() != source["encodingSha256"] or not _same_file(os.fstat(handle.fileno()), source["fileIdentity"])):
        raise ValueError("exact memory source ended without every committed encoded/captured byte")
    if not current():
        raise ValueError("exact memory owner retired before native retention")


class WorkerExactMemoryContext:
    def initialize_exact_memory_context(self):
        self._exact_memory_lock = threading.RLock()
        self._exact_memory_inboxes = {}
        # Never accept a source/model supplied absolute path here.
        self._exact_memory_root = os.environ.get("OMNI_EXACT_MEMORY_CONTEXT_ROOT", "")

    def open_exact_memory_context(self, key, request_id):
        with self._steering_lock:
            session = self._chat_steering.get(key)
            if session is None or session.request_id != str(request_id or ""):
                raise ValueError("exact memory inbox has no current native reply owner")
        inbox = ExactMemoryInbox(key[0], key[1], str(request_id or ""), self._send,
            lambda: self._live_sensory_current(key, session, str(request_id or "")))
        with self._exact_memory_lock:
            if key in self._exact_memory_inboxes:
                raise ValueError("exact memory inbox already belongs to this reply")
            self._exact_memory_inboxes[key] = inbox
        return inbox

    def register_exact_memory_action(self, key, action_id, action):
        with self._exact_memory_lock:
            inbox = self._exact_memory_inboxes.get(key)
        if inbox is not None:
            inbox.register(action_id, action)

    def close_exact_memory_context(self, key, inbox):
        with self._exact_memory_lock:
            if self._exact_memory_inboxes.get(key) is inbox:
                self._exact_memory_inboxes.pop(key, None)
        inbox.close()

    def note_context_occupancy(self, key, request_id, count, maximum):
        """Actual writer metadata, scoped to root controls even for a leaf."""
        if type(count) is not int or count < 0 or type(maximum) is not int or not 0 <= count <= maximum:
            raise ValueError("native context occupancy exceeds its actual token capacity")
        with self._steering_lock:
            session = self._chat_steering.get(key)
            if (session is not None and session.request_id == str(request_id or "") and session.claimed
                    and session.generation_open and not session.suspension_freezing
                    and not session.requested.is_set() and not session.suspension_requested.is_set()
                    and not self._cooperative_cancel.is_set()):
                session.minimum_context_tokens = count
                return True
        return False

    def exact_memory_context_control(self, request):
        """Reader: retain admitted metadata or set exact cancellation flags only."""
        from stdio_request_admission import retain_request_allocation
        params = request.get("params", {})
        with self._exact_memory_lock:
            inbox = self._exact_memory_inboxes.get((params.get("brainId"), params.get("streamId")))
        if inbox is None:
            raise ValueError("exact memory control has no current reply")
        if request.get("method") == EXACT_MEMORY_CANCEL:
            return {"jsonrpc": "2.0", "id": request.get("id"), "result": inbox.cancel(params)}
        if request.get("method") not in EXACT_MEMORY_CONTROLS:
            raise ValueError("unsupported exact memory reader control")
        allocation = retain_request_allocation(request)
        try:
            inbox.offer(request, allocation)
        except BaseException:
            if allocation is not None:
                allocation.release()
            raise
        return None  # The native writer, not this queue, sends the actual ACK.

    def take_exact_memory_context(self, inbox, brain, *, retained_tokens, max_context_tokens, device, context_revision):
        """Called solely by this reply's real native generation safe boundary."""
        if (type(retained_tokens) is not int or retained_tokens < 0 or type(max_context_tokens) is not int
                or max_context_tokens < retained_tokens or not callable(context_revision)):
            raise ValueError("exact memory admission needs actual native capacity/frontier")
        item = inbox.take()
        if item is None:
            return None
        source, allocation, working, tokens = item.source, None, None, None
        try:
            if not inbox.is_current(item):
                raise ValueError("exact memory request retired before its native safe boundary")
            remaining = max_context_tokens - retained_tokens
            revision = context_revision()
            if source["encodedBytes"] > remaining:
                inbox.finish(item, result=exact_memory_proof(source, "insufficient-context", remaining, revision,
                    "Every exact JSONL byte needs one native byte token; the complete values do not fit this current reply."))
                return None
            if not self._exact_memory_root:
                inbox.finish(item, result=exact_memory_proof(source, "unavailable", remaining, revision,
                    "The private native memory staging root is not configured."))
                return None
            tokenizer = brain.tokenizer
            if tokenizer.byte_offset != 3 or tokenizer.vocab_size != 261:
                raise ValueError("exact memory admission requires the current native ByteTokenizer")
            # Account old retained tensors through actual RSS too. Replacing an
            # evidence buffer does not make its still-live RAM disappear.
            scratch_bytes = min(source["encodedBytes"], MAX_RECORD_BYTES)
            allocation = brain.resource_policy.reserve_ram(source["encodedBytes"] * 8,
                "exact DMA retained byte-token tensor")
            working = brain.resource_policy.reserve_ram(scratch_bytes * 32 + 65536,
                "exact DMA bounded JSONL validation")
            brain.resource_policy.require_device(device, source["encodedBytes"] * 8 + scratch_bytes * 16,
                "exact DMA native token tensor")
            import torch  # Writer-only; never imported by the control reader.
            # This is a future peak envelope, not a simultaneously allocated
            # 32x buffer. Keep its escrow intact through the whole parse/read.
            tokens = torch.empty((1, source["encodedBytes"]), dtype=torch.long, device=device)
            if hasattr(allocation, "mark_allocated"):
                allocation.mark_allocated()
            offset = 0
            with open_exact_memory_stage(self._exact_memory_root, source) as handle:
                for raw in exact_memory_records(handle, source, lambda: inbox.is_current(item)):
                    # Bounded page only; no whole-source Python int/string list.
                    values = torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(dtype=torch.long, device=device)
                    values.add_(tokenizer.byte_offset)
                    tokens[:, offset:offset + len(raw)].copy_(values.reshape(1, -1))
                    offset += len(raw)
                    del values
            if offset != source["encodedBytes"] or not inbox.is_current(item):
                raise ValueError("exact native token admission ended with changed coverage/ownership")
            proof = exact_memory_proof(source, "admitted", remaining, revision)
            result = ExactMemoryAdmission(inbox, item, tokens, proof, allocation)
            allocation, tokens = None, None
            return result  # Root must retain SAME tensor then commit the ACK.
        except Exception as error:
            inbox.finish(item, error={"code": -32800 if not inbox.is_current(item) else -32010,
                "message": str(error), "data": {"exactValues": False, "automaticRetryAllowed": False}})
            return None
        finally:
            tokens = None
            if working is not None:
                working.release()
            if allocation is not None:
                allocation.release()
