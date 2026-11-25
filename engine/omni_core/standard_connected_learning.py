"""One real root's qualified Standard native16 derivative owner closure.

The existing Standard logical step/controller owns the combined journal and
normalization. This adapter supplies no proxy Brain, optimizer, external
teacher, changed geometry or process-RNG restoration.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import sys
import threading
import weakref

from .standard_connected_runtime import connected_standard_routes

_KEY = object()
_ISSUED = weakref.WeakSet()
ORIGINAL_EVIDENCE_FORMAT = "omni-standard-original-participant-evidence"
ORIGINAL_EVIDENCE_REFERENCE = ORIGINAL_EVIDENCE_FORMAT + "-reference"
_PARTICIPANT_KEY = object()
_PARTICIPANTS = weakref.WeakSet()
_PARTICIPANT_BINDINGS = weakref.WeakKeyDictionary()
_PARTICIPANT_SLOT = "_standard_selected_participants"


def _data_sha(value):
    digest = hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).iterencode(value):
        digest.update(part.encode())
    return digest.hexdigest()


def _require_reference(reference, *, prefix=None):
    from .standard_connected_runtime import _text, _valid_sha
    if (type(reference) is not dict or set(reference) != {"sequence", "sourceRef", "sourceDigest", "rowDigest", "attentionEpoch", "recordedAt"}
            or type(reference["sequence"]) is not int or reference["sequence"] < 1
            or type(reference["attentionEpoch"]) is not int or reference["attentionEpoch"] < 0
            or not _text(reference["sourceRef"]) or type(reference["recordedAt"]) is not str
            or not _valid_sha(reference["sourceDigest"]) or not _valid_sha(reference["rowDigest"])
            or prefix is not None and not reference["sourceRef"].startswith(prefix)):
        raise ValueError("Standard original participant has another exact ledger reference")
    return reference


def _head_covers(ledger, head, reference):
    """A current authentic ledger must still contain the EXACT saved prefix."""
    _require_reference(reference)
    if (type(head) is not dict or type(head.get("headSequence")) is not int
            or head["headSequence"] < reference["sequence"]):
        return False
    row = ledger.connection.execute("SELECT row_sha256 FROM entries WHERE sequence=?", (head["headSequence"],)).fetchone()
    return row is not None and row[0] == head.get("headSha256")


def _eligibility_items(reference, author, message_id):
    """Closed ORIGINAL local routes. It does not select any current owner."""
    from .standard_connected_runtime import _validate_route_record, _valid_sha
    from .standard_regional_feedback import REFERENCE_FORMAT
    if type(reference) is not dict:
        raise ValueError("Standard original participant omitted its selected eligibility reference")
    if reference.get("format") == "omni-connected-standard-selected-eligibility-ref":
        if (set(reference) != {"format", "version", "brainId", "brainMessageId", "leaves", "snapshotSha256"}
                or type(reference["version"]) is not int or reference["version"] != 1
                or reference["brainId"] != author or reference["brainMessageId"] != message_id
                or type(reference["leaves"]) is not list or not reference["leaves"]):
            raise ValueError("Standard original participant changed its original connected author/leaf set")
        result, metadata, paths = [], [], set()
        for item in reference["leaves"]:
            if type(item) is not dict or set(item) != {"route", "reference"}:
                raise ValueError("Standard original participant changed its closed leaf reference")
            route = item["route"]
            _validate_route_record(route)
            path = tuple(route["indices"])
            if any(path[:len(old)] == old or old[:len(path)] == path for old in paths):
                raise ValueError("Standard original contribution has overlapping/duplicated local routes")
            paths.add(path)
            leaf = item["reference"]
            _eligibility_items(leaf, author, message_id)
            result.append((route, leaf))
            metadata.append({"route": route, "sha256": leaf["snapshotSha256"]})
        if _data_sha({"brainId": author, "leaves": metadata}) != reference["snapshotSha256"]:
            raise ValueError("Standard original participant lost its whole original selected seal")
        return tuple(result)
    if (set(reference) != {"format", "version", "source", "snapshotSha256", "brainMessageId"}
            or reference["format"] != REFERENCE_FORMAT or type(reference["version"]) is not int or reference["version"] != 1
            or reference["brainMessageId"] != message_id or not _valid_sha(reference["snapshotSha256"])):
        raise ValueError("Standard original participant changed its original selected leaf reference")
    _require_reference(reference["source"], prefix="trace:standard-eligibility:")
    return ((None, reference),)


def _require_original_record(record, original, *, author, turn_id, message_id, trace_id, local_route):
    from .standard_regional_feedback import FORMAT
    fields = {"id", "kind", "version", "brainId", "turnId", "brainMessageId", "chatTraceId", "created_at",
        "attention_epoch", "messageSource", "source", "snapshotSha256", "contribution", "creditRule"}
    if local_route is not None: fields.add("connectedRoute")
    if (type(record) is not dict or set(record) != fields or record["kind"] != FORMAT
            or type(record["version"]) is not int or record["version"] != 1
            or record["brainId"] != author or record["turnId"] != turn_id
            or record["brainMessageId"] != message_id or record["chatTraceId"] != trace_id
            or record["snapshotSha256"] != original["snapshotSha256"]
            or type(record["source"]) is not dict or type(record["contribution"]) is not dict
            or record["snapshotSha256"] != _data_sha({"brainId": author, "source": record["source"]})
            or record["creditRule"] != "normalized-original-pre-post-local-correlation-not-historical-bptt"
            or _data_sha(record.get("connectedRoute")) != _data_sha(local_route)):
        raise ValueError("Standard original contribution changed its exact author/interval/source/route")
    _require_reference(record["messageSource"], prefix="message:")
    if record["messageSource"]["sourceRef"] != "message:" + message_id:
        raise ValueError("Standard original contribution changed its original observed message address")
    identity = [author, message_id, trace_id, original["snapshotSha256"]]
    if local_route is not None: identity.append(local_route)
    if (record["id"] != "standard-eligibility:" + _data_sha(identity)
            or original["source"]["sourceRef"] != "trace:" + record["id"]):
        raise ValueError("Standard original contribution has another actual selected ledger identity")
    return record


def _require_evidence(envelope):
    from .standard_connected_runtime import _text, _valid_sha, _digest, _validate_route_record
    from .conversation_ledger import NeuralConversationLedger
    fields = {"id", "format", "version", "executionId", "originalAuthor", "originalTurnId", "originalMessageId",
        "originalTraceId", "originalReference", "originalPayloadJson", "originalLedgerHead", "originalMessageSource",
        "originalMessagePayloadJson", "originalTracePayloadJson", "originalTurnReceipt", "registeredRegionPath", "localRoute",
        "sourceCheckpointId", "sourceManifestSha256", "sourceBindingId", "sourceMetadataCanonicalSha256", "created_at", "attention_epoch"}
    if (type(envelope) is not dict or set(envelope) != fields or envelope["format"] != ORIGINAL_EVIDENCE_FORMAT
            or type(envelope["version"]) is not int or envelope["version"] != 1
            or any(not _text(envelope[name]) for name in ("executionId", "originalAuthor", "originalTurnId", "originalMessageId", "originalTraceId", "sourceCheckpointId"))
            or any(not _valid_sha(envelope[name]) for name in ("sourceManifestSha256", "sourceBindingId", "sourceMetadataCanonicalSha256"))
            or any(type(envelope[name]) is not str for name in ("originalPayloadJson", "originalMessagePayloadJson", "originalTracePayloadJson", "created_at"))
            or type(envelope["attention_epoch"]) is not int or envelope["attention_epoch"] < 0
            or type(envelope["registeredRegionPath"]) is not list or not envelope["registeredRegionPath"]
            or any(not _text(part) for part in envelope["registeredRegionPath"])):
        raise ValueError("Standard original evidence has another closed retained-data protocol")
    if envelope["localRoute"] is not None: _validate_route_record(envelope["localRoute"])
    head = envelope["originalLedgerHead"]
    if (type(head) is not dict or set(head) != {"format", "formatVersion", "totalEntries", "messageCount", "actionCount", "traceCount",
            "attentionEpoch", "headSequence", "headSha256"} or head["format"] != NeuralConversationLedger.FORMAT
            or type(head["formatVersion"]) is not int or head["formatVersion"] != NeuralConversationLedger.VERSION
            or any(type(head[name]) is not int or head[name] < 0 for name in ("totalEntries", "messageCount", "actionCount", "traceCount", "attentionEpoch", "headSequence"))
            or head["totalEntries"] != head["headSequence"] or not _valid_sha(head["headSha256"])):
        raise ValueError("Standard original evidence lost its exact original ledger prefix")
    original = envelope["originalReference"]
    _eligibility_items(original, envelope["originalAuthor"], envelope["originalMessageId"])
    _require_reference(envelope["originalMessageSource"], prefix="message:")
    if (not envelope["originalMessageSource"]["sequence"] < original["source"]["sequence"] <= head["headSequence"]
            or envelope["id"] != "standard-participant-evidence:" + _digest({key: value for key, value in envelope.items()
                if key not in ("id", "created_at", "attention_epoch")})):
        raise ValueError("Standard original evidence changed its retained source order/canonical identity")
    from .brain import AdaptiveBrain
    AdaptiveBrain._validated_completed_chat_turns([envelope["originalTurnReceipt"]])
    return envelope


def _participant_route(root, scope, local):
    return _qualified_participant_route(root, scope.path, scope.decoder, scope.region, scope.memory, scope.nested, local)


def _qualified_participant_route(root, path, source_decoder, source_region, source_memory, source_nested, local):
    """Resolve an original LOCAL route by the actual registered outer suffix.

    Persisted IDs/indices are not rewritten. Only the separate current Root
    derivative address is qualified, with the original physical leaf identity.
    """
    from .connected_execution_owner import registered_owner
    from .connected_regions import ConnectedOmniDecoder
    path, current = tuple(path), source_decoder
    if local is not None:
        for index, identity in zip(local["indices"], local["identities"]):
            if type(current) is not ConnectedOmniDecoder or index >= len(current.regions):
                raise ValueError("Standard original local route is not an actual registered decoder")
            region = current.regions[index]
            if (region.identity.region_id, region.identity.parent_id, region.identity.generation_sha256) != tuple(identity):
                raise ValueError("Standard original local route changed its original regional identity")
            current = region.decoder
    matches = [route for route in connected_standard_routes(root.decoder) if route.decoder() is current]
    if len(matches) != 1:
        raise ValueError("Standard original contributor has no unique current qualified Root destination")
    route = matches[0]
    recorded = route.record()
    prefix = tuple(item[0] for item in recorded["identities"][:len(path)])
    if (prefix != path or registered_owner(root, path) != (source_region, source_memory, source_nested)
            or local is None and len(recorded["indices"]) != len(path)
            or local is not None and (tuple(recorded["indices"][len(path):]) != tuple(local["indices"])
                or _data_sha(recorded["identities"][len(path):]) != _data_sha(local["identities"])
                or any(recorded[name] != local[name] for name in ("descriptorSha256", "owner", "geometry")))):
        raise ValueError("Standard original contributor no longer matches its separate outer-path suffix")
    return route


class StandardInheritedSelectedParticipant:
    """Root-committed ORIGINAL provenance, not borrowed-view compute authority.

    The exact source view/Store binding is needed for preparation, not after
    genuine Root file publication. Current learning must still use its own
    existing Root journal; these references only select original contributors.
    """
    def __init__(self, key, session):
        from .connected_execution import ConnectedExecutionSession
        from .connected_execution_owner import StandardInheritedSourceBinding
        if key is not _PARTICIPANT_KEY or type(session) is not ConnectedExecutionSession:
            raise TypeError("Standard participant requires its actual original connected session")
        scope = session.owner.standard_source
        if type(scope) is not StandardInheritedSourceBinding or scope.session is not session:
            raise TypeError("Standard participant has no actual original borrowed owner")
        scope.require_live()
        self.root, self.session, self.source = session.root, session, scope
        self.policy, self.decoder, self.connected = session.root.resource_policy, session.root.decoder, session.root._connected_regions
        self.thread, self.phase = threading.get_ident(), "preparing"
        self.lease = self.reservation_error = None
        self.reservation_pending, self.file_selected = False, False
        self.origin = self.origin_sha = self.result = self.completion = None
        self.root_message_ref = self.root_trace_ref = self.selected_head = None
        self.routes = self.records = self.originals = self.entry_identity = None
        self.publication_sha = None
        self.origin_kind = "execution"
        self.index_specs = None
        self.record_hashes, self.ephemeral = None, False
        _PARTICIPANTS.add(self)

    def prepare(self, result):
        from .conversation_ledger import NeuralConversationLedger
        from .offload import ResourcePolicy
        from .slow_state_snapshot import snapshot_metadata_bytes
        scope, root, session = self.source, self.root, self.session
        scope.require_live()
        if (self.phase != "preparing" or self.lease is not None or not session._finalizing
                or session._finalization_transaction.brain is not root or result["trace"].get("standardEligibilityOrigin") is None
                or type(root.resource_policy) is not ResourcePolicy):
            raise RuntimeError("Standard participant preparation is outside its actual Root finalization")
        origin = result["trace"]["standardEligibilityOrigin"]
        origin_sha = _data_sha(origin)
        if type(origin) is not dict or type(origin.get("contributors")) is not list:
            raise ValueError("Standard participant omitted its original retained contributor data")
        payload_bytes = 0
        for retained in origin["contributors"]:
            if type(retained) is not dict: raise ValueError("Standard participant has another original contributor descriptor")
            ref = _require_reference(retained.get("rootReference"), prefix="trace:standard-participant-evidence:")
            row = root.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
                (ref["sourceRef"],)).fetchone()
            if row is None or type(row[0]) is not int or row[0] < 2:
                raise ValueError("Standard participant lost its retained original payload before admission")
            payload_bytes += row[0]
        self.reservation_pending = True
        try:
            self.lease = root.resource_policy.reserve_ram(262144 + 32 * (snapshot_metadata_bytes(origin) + payload_bytes),
                "Standard exact original participant membership and retained publication metadata")
            self.reservation_pending = False
        except BaseException as error:
            # Only the canonical pre-lease RAM-pressure branch is known not
            # to own a row. Unknown pre-return allocation stays with this shell.
            from .offload import NeuralStateResourcePause
            trace = error.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                if (type(error) is NeuralStateResourcePause and frame.f_code is ResourcePolicy.reserve_ram.__code__
                        and frame.f_locals.get("self") is self.policy and "lease" not in frame.f_locals
                        and type(frame.f_locals.get("status")) is dict and type(error.status) is dict
                        and error.status == frame.f_locals["status"] and error.status.get("memoryPressure") is True):
                    self.reservation_pending = False
                trace = trace.tb_next
            self.reservation_error = error
            raise
        scope.require_live()
        if (_data_sha(origin) != origin_sha or result["trace"].get("standardEligibilityOrigin") is not origin
                or set(origin) != {"format", "version", "executionId", "originalAuthor",
                "originalMessageId", "originalTraceId", "regionPath", "contributors"}
                or origin["format"] != ORIGINAL_EVIDENCE_REFERENCE or type(origin["version"]) is not int or origin["version"] != 1
                or origin["executionId"] != session.entry["id"] or origin["originalAuthor"] != scope.author
                or tuple(origin["regionPath"]) != scope.path or type(origin["contributors"]) is not list):
            raise ValueError("Standard participant changed its exact Root-retained original source interval")
        items = _eligibility_items(result["trace"]["standardEligibility"], scope.author, origin["originalMessageId"])
        if len(items) != len(origin["contributors"]):
            raise ValueError("Standard participant omitted an original contributor")
        records, originals, routes = [], [], []
        for (local, original), retained in zip(items, origin["contributors"]):
            if (type(retained) is not dict or set(retained) != {"localRoute", "rootReference", "originalReference", "originalAuthor"}
                    or retained["originalAuthor"] != scope.author or retained["originalReference"] != original
                    or _data_sha(retained["localRoute"]) != _data_sha(local)):
                raise ValueError("Standard participant changed its original retained contribution descriptor")
            ref = _require_reference(retained["rootReference"], prefix="trace:standard-participant-evidence:")
            identifier = ref["sourceRef"][6:]
            envelope = root.conversation.payload_by_id("trace", identifier)
            _require_evidence(envelope)
            if (root.conversation.entry_reference("trace", identifier) != ref or type(envelope) is not dict
                    or NeuralConversationLedger._payload_sha(envelope) != ref["sourceDigest"]
                    or envelope.get("format") != ORIGINAL_EVIDENCE_FORMAT or envelope.get("version") != 1
                    or envelope.get("executionId") != session.entry["id"] or envelope.get("originalAuthor") != scope.author
                    or envelope.get("originalTurnId") != scope.turn or envelope.get("originalMessageId") != origin["originalMessageId"]
                    or envelope.get("originalTraceId") != origin["originalTraceId"]
                    or envelope.get("originalReference") != original or _data_sha(envelope.get("localRoute")) != _data_sha(local)
                    or tuple(envelope.get("registeredRegionPath", ())) != scope.path
                    or envelope.get("sourceCheckpointId") != scope.checkpoint or envelope.get("sourceManifestSha256") != scope.manifest_sha
                    or envelope.get("sourceBindingId") != scope.source_binding_id
                    or envelope.get("sourceMetadataCanonicalSha256") != scope.source_metadata_sha):
                raise ValueError("Standard participant has no exact retained original evidence row")
            record = json.loads(envelope["originalPayloadJson"])
            _require_original_record(record, original, author=scope.author, turn_id=scope.turn,
                message_id=origin["originalMessageId"], trace_id=origin["originalTraceId"], local_route=local)
            if (hashlib.sha256(envelope["originalPayloadJson"].encode()).hexdigest() != original["source"]["sourceDigest"]
                    or scope.brain.conversation.entry_reference("trace", original["source"]["sourceRef"][6:]) != original["source"]
                    or not _head_covers(scope.brain.conversation, envelope["originalLedgerHead"], original["source"])
                    or envelope.get("originalMessageSource") != record["messageSource"]
                    or hashlib.sha256(envelope["originalMessagePayloadJson"].encode()).hexdigest() != record["messageSource"]["sourceDigest"]
                    or scope.brain.conversation.entry_reference("message", origin["originalMessageId"]) != record["messageSource"]):
                raise ValueError("Standard original contribution changed before Root membership staging")
            route = _participant_route(root, scope, local)
            _leaf, runtime = route.require(root.decoder)
            if (record.get("contribution", {}).get("owner") != runtime.owner_id
                    or record["contribution"].get("geometry") != runtime.geometry):
                raise ValueError("Standard original contribution has no unchanged current native geometry")
            records.append(record); originals.append(ref); routes.append(route)
        if len({id(route.decoder()) for route in routes}) != len(routes):
            raise ValueError("Standard participant duplicated an actual contributor")
        self.origin, self.origin_sha, self.result = origin, _data_sha(origin), result
        self.routes, self.records, self.originals = tuple(routes), tuple(records), tuple(originals)
        self.record_hashes = tuple(_data_sha(record) for record in self.records)
        names = ("id", "rootTurnId", "parentId", "regionPath", "sourceEnginePath", "sourceCheckpointId",
            "sourceManifestSha256", "sourceBindingId", "originalTurnId", "backend")
        self.entry_identity = {name: session.entry[name] for name in names}
        self.phase = "prepared"
        _PARTICIPANT_BINDINGS[self] = (root, self.policy, self.decoder, self.connected,
            self.origin_sha, _data_sha(self.entry_identity), tuple((route.binding, route.decoder(), route.runtime(),
                _data_sha(route.record())) for route in self.routes), self.record_hashes, None,
            self.origin_kind, _data_sha(self.index_specs), self.ephemeral)

    def stage(self):
        self._require_prepared()
        session = self.session
        if session.entry["status"] != "complete" or type(session.entry.get("completion")) is not dict:
            raise ValueError("Standard selected participant precedes its actual completed Root result")
        self.completion = json.loads(json.dumps(session.entry["completion"]))
        self.phase = "staged"

    def _require_prepared(self):
        if (self not in _PARTICIPANTS or self.phase not in ("prepared", "staged", "committed")
                or self.thread != threading.get_ident() or self.root.resource_policy is not self.policy
                or self.root.decoder is not self.decoder or self.root._connected_regions is not self.connected
                or self.origin_sha != _data_sha(self.origin)):
            raise ValueError("Standard participant lost its original issued Root membership preparation")

    def commit(self, proof):
        from .root_metadata_publication import RootMetadataPublication
        if type(proof) is not RootMetadataPublication:
            raise TypeError("Standard membership requires the actual selected Root file-publication witness")
        proof.require(self.root.engine_path)
        if self.phase == "committed":
            if proof.canonical_sha256 != self.publication_sha:
                raise ValueError("Standard membership ACK retry belongs to another original publication")
            return require_standard_selected_participant(self.root, self)
        self._require_prepared()
        session, root = self.session, self.root
        from .connected_execution import ConnectedFinalizationPublication
        publication = None if session is None else session.__dict__.get("_root_finalization_publication")
        if (self.phase != "staged" or session is None or type(publication) is not ConnectedFinalizationPublication
                or publication.participant is not self or publication.observation is None
                or publication.observation.proof() is not proof
                or session._finalization_transaction is not publication.transaction or publication.root is not root):
            raise ValueError("Standard membership callback is outside its actual Root finalization publication")
        publication.require_transaction(publication.transaction)
        # Known FILE selection is not yet a membership grant. The SAME staged
        # shell remains owned if any later validation/notification ACK fails.
        self.file_selected = True
        metadata = proof.metadata
        entry = next((item for item in metadata.get("connected_executions", {}).get("entries", ())
            if item.get("id") == self.entry_identity["id"]), None)
        message, trace = self.result["message"], self.result["trace"]
        message_ref = root.conversation.entry_reference("message", message["id"])
        trace_ref = root.conversation.entry_reference("trace", trace["id"])
        if (metadata.get("brain_id") != root.brain_id or entry is None or entry.get("status") != "complete"
                or entry.get("completion") != self.completion
                or any(entry.get(name) != value for name, value in self.entry_identity.items())
                or root.conversation.summary() != metadata.get("conversation")
                or _data_sha(metadata.get("mutable_state")) != _data_sha(root.mutable_state_manifest)
                or message_ref is None or trace_ref is None
                or message_ref["sourceDigest"] != root.conversation._payload_sha(message)
                or trace_ref["sourceDigest"] != root.conversation._payload_sha(trace)
                or any(not _head_covers(root.conversation, metadata["conversation"], ref)
                    for ref in (*self.originals, message_ref, trace_ref))):
            raise ValueError("Standard membership is not in the actually selected Root parent/ledger/result closure")
        self.root_message_ref, self.root_trace_ref = message_ref, trace_ref
        self.selected_head, self.publication_sha = metadata["conversation"], proof.canonical_sha256
        binding = _PARTICIPANT_BINDINGS[self]
        _PARTICIPANT_BINDINGS[self] = (*binding[:8], (_data_sha(message_ref), _data_sha(trace_ref),
            _data_sha(self.selected_head), _data_sha(self.completion), self.publication_sha), self.origin_kind, _data_sha(self.index_specs), self.ephemeral)
        self.phase = "committed"  # SAME preallocated receipt: no duplicate post-CAS issuer.
        # Durable Root ledger bytes and the actual registered contributor
        # family now own provenance. The old execution view may genuinely close.
        self.result = self.session = self.source = self.records = None
        return require_standard_selected_participant(root, self)

    def contributor_routes(self, root):
        require_standard_selected_participant(root, self)
        return self.routes

    def close(self):
        # Retirement never needs a still-open original view or compute proof.
        self.phase = "retiring"
        if self.lease is not None: self.lease.release(); self.lease = None
        if self.reservation_pending:
            error = RuntimeError("Standard participant retains an unresolved pre-return metadata reservation")
            error.retirement_owner, error.operation_error = self, self.reservation_error
            raise error
        self.result = self.session = self.source = self.records = self.routes = self.originals = None
        self.origin = self.entry_identity = self.root_message_ref = self.root_trace_ref = None
        self.selected_head = self.completion = None
        self.index_specs = self.record_hashes = None
        _PARTICIPANT_BINDINGS.pop(self, None)
        self.phase = "retired"


def require_standard_selected_participant(root, selection):
    from .conversation_ledger import NeuralConversationLedger
    if (type(selection) is not StandardInheritedSelectedParticipant or selection not in _PARTICIPANTS
            or selection.root is not root or selection.phase != "committed"
            or not any(value is selection for value in root.__dict__.get(_PARTICIPANT_SLOT, ()))):
        raise TypeError("Standard selection is not an actual LIVE Root-committed participant receipt")
    selection._require_prepared()
    binding = _PARTICIPANT_BINDINGS.get(selection)
    if (binding is None or binding[:4] != (root, root.resource_policy, root.decoder, root._connected_regions)
            or binding[4] != selection.origin_sha or binding[5] != _data_sha(selection.entry_identity)
            or len(binding[6]) != len(selection.routes) or binding[7] != selection.record_hashes
            or selection.records is not None and binding[7] != tuple(_data_sha(record) for record in selection.records)
            or binding[8] != (_data_sha(selection.root_message_ref), _data_sha(selection.root_trace_ref),
                _data_sha(selection.selected_head), _data_sha(selection.completion), selection.publication_sha)
            or binding[9] != selection.origin_kind
            or binding[10] != _data_sha(selection.index_specs)
            or binding[11] is not selection.ephemeral
            or type(root.conversation) is not NeuralConversationLedger or root.conversation.brain_id != root.brain_id):
        raise ValueError("Standard participant changed its privately staged original evidence/contributor family")
    if selection.origin_kind == "execution":
        entries = root.connected_executions["entries"]
        entry = next((item for item in entries if item["id"] == selection.entry_identity["id"]), None)
        if (entry is None or entry.get("completion") != selection.completion or entry.get("status") != "complete"
                or any(entry.get(name) != value for name, value in selection.entry_identity.items())):
            raise ValueError("Standard participant lost its actual Root-committed original queue membership")
    elif selection.origin_kind == "adoption":
        if (_data_sha(root.connected_runtime_adoption) != selection.entry_identity["adoptionSha256"]
                or selection.completion != selection.entry_identity):
            raise ValueError("Standard participant lost its actual selected original adoption membership")
    else: raise ValueError("Standard selected membership has another privately issued origin")
    for route, (sensory, leaf, runtime, record_sha) in zip(selection.routes, binding[6]):
        actual_leaf, actual_runtime = route.require(root.decoder)
        if (route.binding is not sensory or actual_leaf is not leaf or actual_runtime is not runtime
                or _data_sha(route.record()) != record_sha):
            raise ValueError("Standard participant has another current registered contributor/geometry")
    for ref in (*selection.originals, selection.root_message_ref, selection.root_trace_ref):
        if (root.conversation.entry_reference("trace" if ref["sourceRef"].startswith("trace:") else "message",
                ref["sourceRef"].split(":", 1)[1]) != ref or not _head_covers(root.conversation, selection.selected_head, ref)):
            raise ValueError("Standard participant lost its retained original selected ledger prefix")
    return selection


def prepare_standard_selected_participant(session, result):
    if result["trace"].get("standardEligibilityOrigin") is None: return None
    from .connected_execution import ConnectedExecutionSession
    caller = sys._getframe(1)
    if (type(session) is not ConnectedExecutionSession or caller.f_code is not ConnectedExecutionSession._finish_admitted.__code__
            or caller.f_locals.get("self") is not session):
        raise ValueError("Standard membership preparation belongs only to the actual Root finisher")
    value = getattr(session, "_standard_selected_participant", None)
    if value is None:
        value = StandardInheritedSelectedParticipant(_PARTICIPANT_KEY, session)
        session._standard_selected_participant = value
        session.root.__dict__.setdefault(_PARTICIPANT_SLOT, []).append(value)
    if type(value) is not StandardInheritedSelectedParticipant or value not in _PARTICIPANTS:
        raise TypeError("Standard participant preparation changed its private original owner")
    if value.phase == "preparing": value.prepare(result)
    if session.entry.get("status") == "complete": value.stage()
    return value


def find_standard_selected_participant(root, trace_id, message_id, *, missing_ok=False):
    matches = [value for value in root.__dict__.get(_PARTICIPANT_SLOT, ())
        if type(value) is StandardInheritedSelectedParticipant and value.phase == "committed"
        and value.root_trace_ref["sourceRef"] == "trace:" + trace_id
        and value.root_message_ref["sourceRef"] == "message:" + message_id]
    if not matches:
        acknowledgement = root.__dict__.get("_standard_participant_load_acknowledgement")
        if acknowledgement is not None:
            with acknowledgement.requested_feedback(trace_id, message_id):
                value = reissue_standard_loaded_participants(root, acknowledgement, trace_id=trace_id, message_id=message_id)
            if value is not None: return value
        if missing_ok: return None
    if len(matches) != 1:
        raise ValueError("Standard original credit has no unique actual LIVE Root-committed participant")
    return require_standard_selected_participant(root, matches[0])


def close_standard_selected_participants(root):
    from .connected_execution import require_connected_finalization_settled
    require_connected_finalization_settled(root)
    acknowledgement = root.__dict__.get("_standard_participant_load_acknowledgement")
    if acknowledgement is not None:
        from .connected_execution_owner import StandardLoadedParticipantAcknowledgement
        if type(acknowledgement) is not StandardLoadedParticipantAcknowledgement:
            raise TypeError("Standard original load cleanup has another actual owner")
        acknowledgement.close()
        if root.__dict__.get("_standard_participant_load_acknowledgement") is acknowledgement:
            root.__dict__.pop("_standard_participant_load_acknowledgement")
    pending = root.__dict__.get(_PARTICIPANT_SLOT, [])
    while pending:
        pending[0].close(); pending.pop(0)
    root.__dict__.pop(_PARTICIPANT_SLOT, None)
    root.__dict__.pop("_standard_warm_adoption_publication", None)  # already admitted as known settled before bindings revoked


def retire_loaded_standard_participant(root, selection):
    """Only scratch LIVE receipts reissued by the actual load are transient.

    Original DATA remains in the existing Root ledger/index/immutable parent
    closure. A later request may authenticate it again through the SAME real
    loaded index lifetime, not by deserializing this retired receipt.
    """
    if (type(selection) is not StandardInheritedSelectedParticipant or selection not in _PARTICIPANTS
            or selection.root is not root or selection.ephemeral is not True):
        raise TypeError("Standard temporary membership cleanup has another actual owner")
    if selection.phase != "retired": selection.close()
    pending = root.__dict__.get(_PARTICIPANT_SLOT, [])
    for index, value in enumerate(pending):
        if value is selection:
            del pending[index]
            break
    if not pending: root.__dict__.pop(_PARTICIPANT_SLOT, None)


def _loaded_membership(root, acknowledgement, *, origin_kind, origin, routes, records, root_refs,
        message_ref, trace_ref, entry_identity, completion, index_specs=None):
    """Issue only INSIDE the actual successful-load acknowledgement.

    This reconstructs runtime membership from authenticated selected bytes;
    no serialized record or old FILE/DATA acknowledgement calls this issuer.
    """
    from .connected_execution_owner import StandardLoadedParticipantAcknowledgement
    if type(acknowledgement) is not StandardLoadedParticipantAcknowledgement or acknowledgement.root is not root:
        raise TypeError("Standard cold membership has no actual successful loader issuer")
    acknowledgement.require(); acknowledgement.validate_files()
    value = object.__new__(StandardInheritedSelectedParticipant)
    value.root, value.policy, value.decoder, value.connected = root, root.resource_policy, root.decoder, root._connected_regions
    value.session = value.source = value.result = None
    value.thread, value.phase = threading.get_ident(), "preparing"
    value.lease = value.reservation_error = None
    value.reservation_pending, value.file_selected = False, True
    value.origin_kind, value.origin, value.origin_sha = origin_kind, origin, _data_sha(origin)
    value.routes, value.records, value.originals = tuple(routes), tuple(records), tuple(root_refs)
    value.record_hashes, value.ephemeral = tuple(_data_sha(record) for record in records), True
    value.root_message_ref, value.root_trace_ref = message_ref, trace_ref
    value.entry_identity, value.completion = entry_identity, completion
    value.selected_head, value.publication_sha = acknowledgement.head, acknowledgement.metadata_sha
    value.index_specs = index_specs
    _PARTICIPANTS.add(value)
    root.__dict__.setdefault(_PARTICIPANT_SLOT, []).append(value)  # BEFORE first admission.
    from .slow_state_snapshot import snapshot_metadata_bytes
    value.reservation_pending = True
    try:
        value.lease = root.resource_policy.reserve_ram(262144 + 32 * snapshot_metadata_bytes((origin, records, index_specs)),
            "Standard actual loaded original-participant membership/contributor metadata")
        value.reservation_pending = False
    except BaseException as error:
        from .connected_execution_owner import _known_standard_ram_refusal
        value.reservation_error = error
        if _known_standard_ram_refusal(root.resource_policy, error): value.reservation_pending = False
        raise
    acknowledgement.validate_files()
    if (value.origin_sha != _data_sha(origin) or len(set(id(route.decoder()) for route in routes)) != len(routes)
            or any(_data_sha(record) != item["originalReference"]["source"]["sourceDigest"]
                for record, item in zip(records, origin["contributors"]))
            or any(not _head_covers(root.conversation, acknowledgement.head, ref) for ref in (*root_refs, message_ref, trace_ref))):
        raise ValueError("Standard loaded membership changed its original selected contributor interval")
    _PARTICIPANT_BINDINGS[value] = (root, value.policy, value.decoder, value.connected,
        value.origin_sha, _data_sha(entry_identity), tuple((route.binding, route.decoder(), route.runtime(),
            _data_sha(route.record())) for route in routes), value.record_hashes,
        (_data_sha(message_ref), _data_sha(trace_ref), _data_sha(value.selected_head), _data_sha(completion), value.publication_sha),
        origin_kind, _data_sha(index_specs), True)
    if origin_kind == "execution": value.records = None  # factors remain in the existing Root ledger, not an eager history cache
    value.phase = "committed"
    return require_standard_selected_participant(root, value)


def _loaded_payload(acknowledgement, ledger, kind, identifier):
    """Read one previously authenticated ledger object under actual quota."""
    reference = ledger.entry_reference(kind, identifier)
    row = ledger.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        (kind + ":" + identifier,)).fetchone()
    if reference is None or row is None or type(row[0]) is not int or row[0] < 2:
        raise ValueError("Standard loaded provenance has no exact earlier ledger source")
    with acknowledgement.metadata_admission(131072 + 32 * row[0], "Standard bounded loaded original ledger payload"):
        value = ledger.payload_by_id(kind, identifier)
        if (ledger.entry_reference(kind, identifier) != reference or value is None
                or ledger._payload_sha(value) != reference["sourceDigest"]):
            raise ValueError("Standard loaded original ledger payload changed across admission")
        return value, reference


def _reissue_loaded_execution(root, acknowledgement, trace, trace_ref):
    from .connected_execution_owner import registered_owner
    from .connected_execution import _inside
    origin = trace["standardEligibilityOrigin"]
    if (type(origin) is not dict or set(origin) != {"format", "version", "executionId", "originalAuthor",
            "originalMessageId", "originalTraceId", "regionPath", "contributors"}
            or origin["format"] != ORIGINAL_EVIDENCE_REFERENCE or type(origin["version"]) is not int or origin["version"] != 1):
        raise ValueError("Standard loaded original participant changed its closed provenance descriptor")
    entries = acknowledgement.metadata.get("connected_executions", {}).get("entries", ())
    entry = next((row for row in entries if row.get("id") == origin["executionId"]), None)
    if (entry is None or entry.get("status") != "complete" or entry["parentId"] != origin["originalAuthor"]
            or entry["regionPath"] != origin["regionPath"] or type(entry.get("completion")) is not dict):
        raise ValueError("Standard loaded original participant has no actually selected completed Root entry")
    completion = entry["completion"]
    path = _inside(root.storage_path, completion["resultPath"])
    if not path.is_file(): path = _inside(root.engine_path / "connected-execution-inputs", completion["resultPath"])
    with acknowledgement.original_file(path, metadata=True, raw_sha=completion["sha256"]) as result:
        if (result.get("trace") != trace or result.get("turnId") != entry["rootTurnId"]
                or result.get("executionId") != entry["id"] or result.get("turnCommitted") is not True):
            raise ValueError("Standard loaded selected result does not contain this exact Root reply/trace")
        message, message_ref = _loaded_payload(acknowledgement, root.conversation, "message", result["message"]["id"])
        if message != result["message"]:
            raise ValueError("Standard loaded Root message changed its original committed result bytes")
        items = _eligibility_items(trace.get("standardEligibility"), origin["originalAuthor"], origin["originalMessageId"])
        if type(origin["contributors"]) is not list or len(items) != len(origin["contributors"]):
            raise ValueError("Standard loaded original participant omitted a contributor")
        region, memory, nested = registered_owner(root, origin["regionPath"])
        records, routes, references = [], [], []
        for (local, original), retained in zip(items, origin["contributors"]):
            if (type(retained) is not dict or set(retained) != {"localRoute", "rootReference", "originalReference", "originalAuthor"}
                    or _data_sha(retained["localRoute"]) != _data_sha(local) or retained["originalReference"] != original
                    or retained["originalAuthor"] != origin["originalAuthor"]):
                raise ValueError("Standard loaded participant changed its original contribution descriptor")
            root_ref = _require_reference(retained["rootReference"], prefix="trace:standard-participant-evidence:")
            envelope, actual_ref = _loaded_payload(acknowledgement, root.conversation, "trace", root_ref["sourceRef"][6:])
            _require_evidence(envelope)
            if (actual_ref != root_ref or envelope.get("format") != ORIGINAL_EVIDENCE_FORMAT
                    or envelope.get("executionId") != entry["id"] or envelope.get("originalAuthor") != entry["parentId"]
                    or envelope.get("originalTurnId") != entry["originalTurnId"]
                    or envelope.get("originalReference") != original or envelope.get("registeredRegionPath") != entry["regionPath"]
                    or envelope.get("originalMessageId") != origin["originalMessageId"]
                    or envelope.get("originalTraceId") != origin["originalTraceId"]
                    or _data_sha(envelope.get("localRoute")) != _data_sha(local)):
                raise ValueError("Standard loaded original evidence is not in the selected Root ledger interval")
            # Authenticate the immutable ORIGINAL parent/paused selection. The
            # new reply rows were retained in Root before its real publication;
            # they are not falsely claimed to occur in that earlier SQL head.
            logical = entry.get("resumeEnginePath", entry["sourceEnginePath"])
            source_engine = _inside(root.storage_path, logical)
            if not (source_engine / "brain.json").is_file():
                source_engine = _inside(root.engine_path / "connected-execution-inputs", logical)
            raw_metadata_sha = (entry.get("runtimeFiles", {}).get("brain.json") or {}).get("sha256")
            with acknowledgement.original_file(source_engine / "brain.json", metadata=True, raw_sha=raw_metadata_sha,
                    canonical_sha=envelope["sourceMetadataCanonicalSha256"]) as source_metadata:
                if source_metadata.get("brain_id") != entry["parentId"]:
                    raise ValueError("Standard loaded retained evidence changed its immutable original parent author")
            expected_checkpoint = entry.get("resumeCheckpointId", entry["sourceCheckpointId"])
            expected_manifest = entry.get("resumeManifestSha256", entry["sourceManifestSha256"])
            if (envelope["sourceCheckpointId"] != expected_checkpoint or envelope["sourceManifestSha256"] != expected_manifest
                    or envelope["sourceBindingId"] != entry["sourceBindingId"]):
                raise ValueError("Standard loaded retained evidence changed its original selected paused interval")
            with acknowledgement.original_file(source_engine / ".execution" / expected_checkpoint / ("m-" + expected_manifest + ".json"),
                    metadata=True, canonical_sha=expected_manifest) as original_manifest:
                if (original_manifest.get("brainId") != entry["parentId"] or original_manifest.get("checkpointId") != expected_checkpoint
                        or original_manifest.get("bindingId") != entry["sourceBindingId"]
                        or original_manifest.get("backend") != entry["backend"]
                        or original_manifest.get("frontier", {}).get("turnId") != entry["originalTurnId"]):
                    raise ValueError("Standard loaded membership changed its exact original paused manifest/source")
            raw = envelope["originalPayloadJson"]
            if type(raw) is not str or hashlib.sha256(raw.encode()).hexdigest() != original["source"]["sourceDigest"]:
                raise ValueError("Standard loaded original contribution bytes changed")
            record = _require_original_record(json.loads(raw), original, author=entry["parentId"], turn_id=entry["originalTurnId"],
                message_id=origin["originalMessageId"], trace_id=origin["originalTraceId"], local_route=local)
            original_message = json.loads(envelope["originalMessagePayloadJson"])
            original_trace = json.loads(envelope["originalTracePayloadJson"])
            original_receipt = envelope["originalTurnReceipt"]
            if (envelope.get("originalMessageSource") != record["messageSource"]
                    or hashlib.sha256(envelope["originalMessagePayloadJson"].encode()).hexdigest() != record["messageSource"]["sourceDigest"]
                    or original_message.get("id") != origin["originalMessageId"] or original_message.get("content") != message.get("content")
                    or original_trace.get("id") != origin["originalTraceId"] or original_trace.get("turn_id") != entry["originalTurnId"]
                    or original_receipt.get("turnId") != entry["originalTurnId"]
                    or original_receipt.get("brainMessageId") != origin["originalMessageId"]
                    or original_receipt.get("traceId") != origin["originalTraceId"]):
                raise ValueError("Standard loaded participant changed its exact original author/message/receipt")
            route = _qualified_participant_route(root, origin["regionPath"], region.decoder, region, memory, nested, local)
            runtime = route.require(root.decoder)[1]
            if record["contribution"].get("owner") != runtime.owner_id or record["contribution"].get("geometry") != runtime.geometry:
                raise ValueError("Standard loaded original contributor changed its retained native geometry")
            records.append(record); routes.append(route); references.append(root_ref)
        names = ("id", "rootTurnId", "parentId", "regionPath", "sourceEnginePath", "sourceCheckpointId",
            "sourceManifestSha256", "sourceBindingId", "originalTurnId", "backend")
        return _loaded_membership(root, acknowledgement, origin_kind="execution", origin=origin, routes=routes, records=records,
            root_refs=references, message_ref=message_ref, trace_ref=trace_ref,
            entry_identity={name: entry[name] for name in names}, completion=completion)


def reissue_standard_loaded_participants(root, acknowledgement, *, trace_id, message_id):
    from .connected_execution_owner import StandardLoadedParticipantAcknowledgement
    if type(acknowledgement) is not StandardLoadedParticipantAcknowledgement or acknowledgement.root is not root:
        raise TypeError("Standard original membership cannot be reissued from saved DATA or a FILE-only acknowledgement")
    acknowledgement.require(); acknowledgement.validate_files()
    trace, ref = _loaded_payload(acknowledgement, root.conversation, "trace", trace_id)
    if not _head_covers(root.conversation, acknowledgement.head, ref): return None
    if "mergeOriginal" not in trace and trace.get("standardEligibilityOrigin") is not None:
        value = _reissue_loaded_execution(root, acknowledgement, trace, ref)
    elif trace.get("mergeOriginal") is not None and trace.get("standardEligibility") is not None:
        value = _reissue_adopted_standard_participants(root, acknowledgement, trace, ref)
    else: return None
    if value.root_message_ref["sourceRef"] != "message:" + message_id:
        raise ValueError("Standard loaded historical feedback selected another original message/trace pair")
    acknowledgement.validate_files()
    return value


def _original_reference(row):
    return {"sequence": row["sequence"], "sourceRef": row["entry_key"], "sourceDigest": row["payload_sha256"],
        "rowDigest": row["row_sha256"], "attentionEpoch": row["attention_epoch"], "recordedAt": row["created_at"]}


def _verify_original_prefix(connection, author, head):
    """Bounded byte/row-chain authentication of ONLY the committed prefix."""
    from .conversation_ledger import NeuralConversationLedger, ZERO_HASH
    if (type(head) is not dict or type(head.get("headSequence")) is not int or head["headSequence"] < 0
            or connection.execute("SELECT value FROM meta WHERE key='brain_id'").fetchone() != (author,)):
        raise ValueError("Standard prior index has another immutable original ledger author/prefix")
    previous, expected = ZERO_HASH, 0
    for row in connection.execute("SELECT sequence,entry_key,kind,created_at,attention_epoch,payload_sha256,previous_sha256,row_sha256,"
            "length(CAST(payload_json AS BLOB)) FROM entries WHERE sequence<=? ORDER BY sequence", (head["headSequence"],)):
        expected += 1
        record = dict(zip(("sequence", "entry_key", "kind", "created_at", "attention_epoch", "payload_sha256", "previous_sha256", "row_sha256"), row[:8]))
        if (row[0] != expected or row[6] != previous or NeuralConversationLedger._row_sha(record) != row[7]
                or type(row[8]) is not int or row[8] < 2):
            raise ValueError("Standard prior source changed its original committed row chain")
        digest = hashlib.sha256()
        for offset in range(1, row[8] + 1, 65536):
            block = connection.execute("SELECT substr(CAST(payload_json AS BLOB),?,65536) FROM entries WHERE sequence=?",
                (offset, row[0])).fetchone()
            if block is None or type(block[0]) is not bytes: raise ValueError("Standard original ledger lost bounded payload bytes")
            digest.update(block[0])
        if digest.hexdigest() != row[5]: raise ValueError("Standard original ledger payload bytes changed")
        previous = row[7]
    if expected != head["headSequence"] or previous != head.get("headSha256"):
        raise ValueError("Standard prior ledger does not contain its exact immutable selected head")


def _original_payload(acknowledgement, connection, kind, identifier, head, *, reference=None):
    row = connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?", (kind + ":" + identifier,)).fetchone()
    if row is None or type(row[0]) is not int or row[0] < 2:
        raise ValueError("Standard original participant is missing its immutable prior payload")
    with acknowledgement.metadata_admission(131072 + 32 * row[0], "Standard immutable original payload/row authentication"):
        fields = ("sequence", "entry_key", "kind", "created_at", "attention_epoch", "payload_json", "payload_sha256", "previous_sha256", "row_sha256")
        raw = connection.execute("SELECT " + ",".join(fields) + " FROM entries WHERE entry_key=?", (kind + ":" + identifier,)).fetchone()
        if raw is None: raise ValueError("Standard original row disappeared during admitted reading")
        record = dict(zip(fields, raw))
        from .conversation_ledger import NeuralConversationLedger
        actual = _original_reference(record)
        if (record["sequence"] > head["headSequence"] or record["kind"] != kind
                or hashlib.sha256(record["payload_json"].encode()).hexdigest() != record["payload_sha256"]
                or NeuralConversationLedger._row_sha(record) != record["row_sha256"]
                or reference is not None and actual != reference):
            raise ValueError("Standard original payload is outside its exact selected source interval")
        value = json.loads(record["payload_json"])
        if type(value) is not dict or value.get("id") != identifier:
            raise ValueError("Standard original payload changed its exact immutable original ID")
        return value, actual, record["payload_json"]


def _index_row(index, *, parent, kind, original=None, target=None):
    where, args = ["parent_id=?", "kind=?"], [parent, kind]
    if original is not None: where.append("original_id=?"); args.append(original)
    if target is not None: where.append("target_id=?"); args.append(target)
    rows = index.execute("SELECT sequence,original_id,target_id,source_payload_sha256,source_row_sha256 FROM conversation_sources WHERE "
        + " AND ".join(where), args).fetchmany(2)
    if len(rows) != 1: raise ValueError("Standard historical index is missing/ambiguous for its exact original author/ID")
    return rows[0]


def _indexed_payload(acknowledgement, index, target, kind):
    row = index.execute("SELECT length(CAST(payload_json AS BLOB)) FROM conversation_payloads WHERE target_id=? AND kind=?", (target, kind)).fetchone()
    if row is None or type(row[0]) is not int or row[0] < 2: raise ValueError("Standard historical index lost its retained original bytes")
    with acknowledgement.metadata_admission(131072 + 32 * row[0], "Standard bounded existing adoption-index original bytes"):
        record = index.execute("SELECT payload_json,source_payload_sha256 FROM conversation_payloads WHERE target_id=? AND kind=?", (target, kind)).fetchone()
        if record is None or hashlib.sha256(record[0].encode()).hexdigest() != record[1]:
            raise ValueError("Standard historical index changed its retained original payload bytes")
        value = json.loads(record[0])
        if type(value) is not dict: raise ValueError("Standard historical original payload is not closed object data")
        return value, record[0], record[1]


def _require_index_row(row, source_ref, original_id):
    if (row[0] != source_ref["sequence"] or row[1] != original_id
            or row[3] != source_ref["sourceDigest"] or row[4] != source_ref["rowDigest"]
            or row[2] != _data_sha(["merged-conversation-v1", source_ref["sourceRef"].split(":", 1)[0], source_ref["sourceDigest"]])):
        raise ValueError("Standard adoption index does not match the actual original saved ledger row")


def _mapped_original(value, target, author):
    # EXACT existing _adopt_conversations top-level mapping. Historical
    # nested eligibility/prediction descriptors stay opaque and unchanged.
    result = dict(value)
    result["id"] = target
    if "brainId" in result: result["brainId"] = author
    if "brain_id" in result: result["brain_id"] = author
    result["mergeOriginal"] = {"id": value["id"], "payloadSha256": _data_sha(value)}
    return result


def _parent_declaration(metadata, connected, parent_id):
    from .full_merge import LoadedConnectedRegions, validate_connected_descriptor
    from .connected_runtime import validate_runtime_adoption
    if type(connected) is not LoadedConnectedRegions:
        raise ValueError("Standard historical chain has no actual registered nested graph")
    descriptor = validate_connected_descriptor(metadata.get("connected_regions"))
    if _data_sha(descriptor) != _data_sha(connected.descriptor):
        raise ValueError("Standard historical chain changed its actual descriptor-selected registered graph")
    declarations = [row for row in descriptor["regions"] if row["parentId"] == parent_id]
    if len(declarations) != 1: raise ValueError("Standard historical author has an ambiguous original physical parent route")
    declaration = declarations[0]
    adoption = validate_runtime_adoption(metadata.get("connected_runtime_adoption"))
    expected = {"parentId": parent_id, "enginePath": declaration["enginePath"],
        "generationSha256": declaration["generationSha256"], "metadataSha256": declaration["metadataSha256"]}
    if adoption is None or sum(row == expected for row in adoption.get("parents", ())) != 1:
        raise ValueError("Standard historical index is not declared by its actual immutable parent adoption")
    matches = [region for region in connected.decoder.regions if region.identity.region_id == declaration["regionId"]]
    if (len(matches) != 1 or matches[0].identity.parent_id != parent_id
            or matches[0].identity.generation_sha256 != declaration["generationSha256"]):
        raise ValueError("Standard historical source changed its actual qualified parent identity")
    return declaration, matches[0], (connected.nested or {}).get(declaration["regionId"])


def _resolved_parent_engine(acknowledgement, engine, declaration):
    from pathlib import Path
    from .full_merge import resolve_connected_input
    engine = Path(engine)
    # The existing resolver's optional sibling metadata reads remain admitted;
    # its returned source must still pass the declared raw metadata FD digest.
    sizes = sum(path.stat().st_size for path in (engine / "brain.json", engine.parent / "brain.json") if path.is_file())
    with acknowledgement.metadata_admission(262144 + 32 * sizes, "Standard descriptor-selected prior input resolution"):
        return resolve_connected_input(engine, declaration, verify=False)


def _unique_original_parent(acknowledgement, engine, metadata, connected, index, trace):
    """Index DATA cannot hide an ambiguous original merely by deleting a row.

    Search actual descriptor-selected ORIGINAL saved prefixes for this one
    requested trace digest; require the index to match every genuine match.
    Nothing asks unused current leaves for made-up activity/factors.
    """
    from .connected_runtime import validate_runtime_adoption
    adoption = validate_runtime_adoption(metadata.get("connected_runtime_adoption"))
    merge = trace["mergeOriginal"]
    if adoption is None: raise ValueError("Standard earlier index has no actual parent publication")
    found = []
    for parent in adoption["parents"]:
        declaration, _region, _nested = _parent_declaration(metadata, connected, parent["parentId"])
        child_engine = _resolved_parent_engine(acknowledgement, engine, declaration)
        with acknowledgement.original_file(child_engine / "brain.json", metadata=True, raw_sha=declaration["metadataSha256"]) as child_metadata:
            if child_metadata.get("brain_id") != parent["parentId"]:
                raise ValueError("Standard original parent changed its exact declared author")
            with acknowledgement.original_file(child_engine / "conversation.sqlite3") as child_ledger:
                _verify_original_prefix(child_ledger, parent["parentId"], child_metadata["conversation"])
                rows = child_ledger.execute("SELECT entry_key FROM entries WHERE kind='trace' AND payload_sha256=? AND sequence<=?",
                    (merge["payloadSha256"], child_metadata["conversation"]["headSequence"])).fetchmany(2)
                if len(rows) > 1: raise ValueError("Standard original ledger contains ambiguous source trace identities")
                if not rows: continue
                value, ref, raw = _original_payload(acknowledgement, child_ledger, "trace", rows[0][0][6:], child_metadata["conversation"])
                if value["id"] != merge["id"] or _mapped_original(value, trace["id"], metadata["brain_id"]) != trace:
                    raise ValueError("Standard original parent has another actual requested trace byte mapping")
                row = _index_row(index, parent=parent["parentId"], kind="trace", original=value["id"], target=trace["id"])
                _require_index_row(row, ref, value["id"])
                retained, retained_raw, sha = _indexed_payload(acknowledgement, index, trace["id"], "trace")
                if retained_raw != raw or retained != value or sha != ref["sourceDigest"]:
                    raise ValueError("Standard adoption index did not retain its actual original saved bytes")
                found.append(parent["parentId"])
                if len(found) > 1:
                    raise ValueError("Standard original contributor is ambiguous across actual preserved parent paths")
    if len(found) != 1: raise ValueError("Standard requested historical trace has no proven original parent prefix")
    return found[0]


def _resolve_original_credit(root, acknowledgement, engine, metadata, connected, prefix, trace, trace_ref, *, visited):
    """Authenticate arbitrary earlier-index chains; no fixed depth/product cap.

    The result is inert ORIGINAL data plus a separate current registered path.
    It cannot issue membership or computation. Only the successful actual
    loader above may publish the resulting private membership receipt.
    """
    from pathlib import Path
    from .connected_execution_owner import registered_owner
    key = (str(Path(engine).absolute()), _data_sha(metadata), trace_ref["rowDigest"])
    if key in visited: raise ValueError("Standard original index provenance is cyclic")
    visited.add(key)
    try:
        author, head = metadata["brain_id"], metadata["conversation"]
        if _data_sha(trace) != trace_ref["sourceDigest"]: raise ValueError("Standard historical trace changed its authenticated original bytes")
        with acknowledgement.original_file(Path(engine) / "conversation.sqlite3") as ledger:
            _verify_original_prefix(ledger, author, head)
            actual_trace, actual_trace_ref, _raw = _original_payload(acknowledgement, ledger, "trace", trace["id"], head, reference=trace_ref)
            if actual_trace != trace: raise ValueError("Standard earlier trace is not in its exact immutable selected ledger")
            origin = trace.get("standardEligibilityOrigin") if "mergeOriginal" not in trace else None
            if origin is not None:
                if (type(origin) is not dict or origin.get("format") != ORIGINAL_EVIDENCE_REFERENCE
                        or type(origin.get("version")) is not int or origin["version"] != 1):
                    raise ValueError("Standard prior Root-retained origin has another closed protocol")
                entry = next((item for item in metadata.get("connected_executions", {}).get("entries", ()) if item.get("id") == origin.get("executionId")), None)
                if (entry is None or entry.get("status") != "complete" or entry.get("parentId") != origin.get("originalAuthor")
                        or entry.get("regionPath") != origin.get("regionPath")):
                    raise ValueError("Standard prior retained participant has no actual selected Root completion")
                from .connected_execution import _inside
                path = _inside(Path(engine).parent, entry["completion"]["resultPath"])
                if not path.is_file(): path = _inside(Path(engine) / "connected-execution-inputs", entry["completion"]["resultPath"])
                with acknowledgement.original_file(path, metadata=True, raw_sha=entry["completion"]["sha256"]) as result:
                    if result.get("trace") != trace or result.get("executionId") != entry["id"] or result.get("turnCommitted") is not True:
                        raise ValueError("Standard prior retained trace lost its exact original Root result publication")
                    message, message_ref, _raw_message = _original_payload(acknowledgement, ledger, "message", result["message"]["id"], head)
                    if message != result["message"]: raise ValueError("Standard prior retained message differs from its exact selected result")
                items = _eligibility_items(trace["standardEligibility"], origin["originalAuthor"], origin["originalMessageId"])
                if type(origin.get("contributors")) is not list or len(items) != len(origin["contributors"]):
                    raise ValueError("Standard prior retained participant omitted a contributor")
                records, evidence = [], []
                for (local, original), retained in zip(items, origin["contributors"]):
                    if (type(retained) is not dict or retained.get("originalReference") != original
                            or retained.get("originalAuthor") != origin["originalAuthor"]
                            or _data_sha(retained.get("localRoute")) != _data_sha(local)):
                        raise ValueError("Standard prior retained contributor changed its original source descriptor")
                    ref = _require_reference(retained.get("rootReference"), prefix="trace:standard-participant-evidence:")
                    envelope, envelope_ref, _raw_envelope = _original_payload(acknowledgement, ledger, "trace", ref["sourceRef"][6:], head, reference=ref)
                    _require_evidence(envelope)
                    raw = envelope["originalPayloadJson"]
                    if (envelope["executionId"] != entry["id"] or envelope["originalReference"] != original
                            or envelope["originalAuthor"] != origin["originalAuthor"]
                            or envelope["originalMessageId"] != origin["originalMessageId"]
                            or envelope["originalTraceId"] != origin["originalTraceId"]
                            or hashlib.sha256(raw.encode()).hexdigest() != original["source"]["sourceDigest"]):
                        raise ValueError("Standard prior Root envelope changed its exact original contributor bytes")
                    record = _require_original_record(json.loads(raw), original, author=origin["originalAuthor"], turn_id=entry["originalTurnId"],
                        message_id=origin["originalMessageId"], trace_id=origin["originalTraceId"], local_route=local)
                    original_message, original_trace = json.loads(envelope["originalMessagePayloadJson"]), json.loads(envelope["originalTracePayloadJson"])
                    if (hashlib.sha256(envelope["originalMessagePayloadJson"].encode()).hexdigest() != record["messageSource"]["sourceDigest"]
                            or original_message.get("id") != origin["originalMessageId"] or original_message.get("content") != message.get("content")
                            or original_trace.get("id") != origin["originalTraceId"] or original_trace.get("turn_id") != entry["originalTurnId"]):
                        raise ValueError("Standard prior participant lost its original observed message/trace bytes")
                    records.append((local, original, record, raw)); evidence.append(envelope_ref)
                return {"author": origin["originalAuthor"], "message": original_message, "trace": original_trace,
                    "records": tuple(records), "evidence": tuple(evidence), "path": (*prefix, *origin["regionPath"]),
                    "levelMessage": message, "levelMessageRef": message_ref, "levelTraceRef": actual_trace_ref,
                    "originalMessageJson": envelope["originalMessagePayloadJson"], "originalTraceJson": envelope["originalTracePayloadJson"],
                    "originalTurnReceipt": envelope["originalTurnReceipt"], "topSpecs": None,
                    "chain": [{"metadataSha256": _data_sha(metadata), "conversation": head, "trace": actual_trace_ref, "origin": origin}]}
            reference = trace.get("standardEligibility")
            message_id = None if type(reference) is not dict else reference.get("brainMessageId")
            own_items = None
            if message_id is not None:
                reference_author = reference.get("brainId", author)
                own_items = _eligibility_items(reference, reference_author, message_id)
                own = reference_author == author and all(ledger.execute("SELECT 1 FROM entries WHERE entry_key=? AND sequence<=?", (item[1]["source"]["sourceRef"], head["headSequence"])).fetchone()
                    for item in own_items)
            else: own = False
            if own:
                message, message_ref, _raw_message = _original_payload(acknowledgement, ledger, "message", message_id, head)
                if message.get("role") != "brain" or message.get("turn_id") != trace.get("turn_id"):
                    raise ValueError("Standard immutable original feedback has another observed turn/message")
                records, evidence = [], []
                for local, original in own_items:
                    record, actual, raw = _original_payload(acknowledgement, ledger, "trace", original["source"]["sourceRef"][6:], head, reference=original["source"])
                    _require_original_record(record, original, author=author, turn_id=trace.get("turn_id"), message_id=message_id, trace_id=trace["id"], local_route=local)
                    if record["messageSource"] != message_ref: raise ValueError("Standard immutable earlier contribution changed its exact original message source")
                    records.append((local, original, record, raw)); evidence.append(actual)
                return {"author": author, "message": message, "trace": trace, "records": tuple(records), "evidence": tuple(evidence),
                    "path": tuple(prefix), "levelMessage": message, "levelMessageRef": message_ref, "levelTraceRef": actual_trace_ref,
                    "originalMessageJson": _raw_message, "originalTraceJson": _raw, "topSpecs": None,
                    "originalTurnReceipt": next((value for value in metadata.get("completed_chat_turns", ())
                        if value.get("traceId") == trace["id"] and value.get("brainMessageId") == message["id"]), None),
                    "chain": [{"metadataSha256": _data_sha(metadata), "conversation": head, "trace": actual_trace_ref}]}
            merge = trace.get("mergeOriginal")
            if type(merge) is not dict or set(merge) != {"id", "payloadSha256"}:
                raise ValueError("Standard original activity has neither a proven own source nor an earlier immutable adoption")
            with acknowledgement.original_file(Path(engine) / "connected-runtime.sqlite3") as index:
                parent = _unique_original_parent(acknowledgement, engine, metadata, connected, index, trace)
                declaration, region, nested = _parent_declaration(metadata, connected, parent)
                child_engine = _resolved_parent_engine(acknowledgement, engine, declaration)
                indexed_trace, raw_trace, raw_sha = _indexed_payload(acknowledgement, index, trace["id"], "trace")
                if (raw_sha != merge["payloadSha256"] or indexed_trace.get("id") != merge["id"]
                        or _mapped_original(indexed_trace, trace["id"], author) != trace):
                    raise ValueError("Standard prior index does not preserve its original trace byte mapping")
                with acknowledgement.original_file(child_engine / "brain.json", metadata=True, raw_sha=declaration["metadataSha256"]) as child_metadata:
                    if child_metadata.get("brain_id") != parent:
                        raise ValueError("Standard original declared parent metadata changed author")
                    with acknowledgement.original_file(child_engine / "conversation.sqlite3") as child_ledger:
                        _verify_original_prefix(child_ledger, parent, child_metadata["conversation"])
                        child_trace, child_trace_ref, actual_raw = _original_payload(acknowledgement, child_ledger, "trace", indexed_trace["id"], child_metadata["conversation"])
                        if actual_raw != raw_trace: raise ValueError("Standard prior index original bytes differ from its immutable child ledger")
                    _require_index_row(_index_row(index, parent=parent, kind="trace", target=trace["id"]), child_trace_ref, child_trace["id"])
                    result = _resolve_original_credit(root, acknowledgement, child_engine, child_metadata, nested,
                        (*prefix, declaration["regionId"]), child_trace, child_trace_ref, visited=visited)
                message_index = _index_row(index, parent=parent, kind="message", original=result["levelMessage"]["id"])
                _require_index_row(message_index, result["levelMessageRef"], result["levelMessage"]["id"])
                indexed_message, raw_message, _sha_message = _indexed_payload(acknowledgement, index, message_index[2], "message")
                if _data_sha(indexed_message) != result["levelMessageRef"]["sourceDigest"]:
                    raise ValueError("Standard earlier message index changed its immutable original payload")
                message, message_ref, _raw_message = _original_payload(acknowledgement, ledger, "message", message_index[2], head)
                if _mapped_original(indexed_message, message["id"], author) != message:
                    raise ValueError("Standard earlier message changed its exact top-level adoption mapping")
                evidence, top_specs = [], []
                for original_ref in result["evidence"]:
                    row = _index_row(index, parent=parent, kind="trace", original=original_ref["sourceRef"][6:])
                    _require_index_row(row, original_ref, original_ref["sourceRef"][6:])
                    original_payload, _original_raw, _source_sha = _indexed_payload(acknowledgement, index, row[2], "trace")
                    if _data_sha(original_payload) != original_ref["sourceDigest"]:
                        raise ValueError("Standard earlier contribution index changed its exact retained source bytes")
                    mapped, mapped_ref, _mapped_raw = _original_payload(acknowledgement, ledger, "trace", row[2], head)
                    if _mapped_original(original_payload, row[2], author) != mapped:
                        raise ValueError("Standard earlier evidence changed its exact Root-retained mapping")
                    evidence.append(mapped_ref)
                    top_specs.append({"parentId": parent, "sequence": row[0], "originalId": row[1], "targetId": row[2],
                        "sourceDigest": row[3], "rowDigest": row[4], "originalPayloadJson": _original_raw})
                result["evidence"] = tuple(evidence)
                result["topSpecs"] = tuple(top_specs)
                result["levelMessage"], result["levelMessageRef"], result["levelTraceRef"] = message, message_ref, actual_trace_ref
                result["chain"].append({"metadataSha256": _data_sha(metadata), "conversation": head,
                    "trace": actual_trace_ref, "parentId": parent, "parentMetadataSha256": declaration["metadataSha256"],
                    "parentGenerationSha256": declaration["generationSha256"]})
                return result
    finally: visited.remove(key)


def _reissue_adopted_standard_participants(root, acknowledgement, trace, trace_ref):
    """One requested chain, not an eager full-history/factor cache."""
    if acknowledgement.metadata.get("connected_runtime_adoption") is None:
        raise ValueError("Standard historical credit has no authentic selected parent adoption")
    data = _resolve_original_credit(root, acknowledgement, root.engine_path, acknowledgement.metadata,
        root._connected_regions, (), trace, trace_ref, visited=set())
    if data["levelTraceRef"] != trace_ref or not data["path"] or data["topSpecs"] is None:
        raise ValueError("Standard requested historical credit did not traverse its actual original adoption index")
    from .connected_execution_owner import registered_owner
    region, memory, nested = registered_owner(root, data["path"])
    routes, records, contributors = [], [], []
    for (local, original, record, raw), root_ref in zip(data["records"], data["evidence"]):
        route = _qualified_participant_route(root, data["path"], region.decoder, region, memory, nested, local)
        runtime = route.require(root.decoder)[1]
        if (hashlib.sha256(raw.encode()).hexdigest() != original["source"]["sourceDigest"]
                or record["contribution"].get("owner") != runtime.owner_id or record["contribution"].get("geometry") != runtime.geometry):
            raise ValueError("Standard original historical contributor changed its exact retained native owner/geometry")
        routes.append(route); records.append(record)
        contributors.append({"localRoute": local, "originalReference": original, "rootReference": root_ref,
            "originalAuthor": data["author"]})
    origin = {"format": "omni-standard-adopted-original-participant", "version": 1,
        "originalAuthor": data["author"], "originalMessageId": data["message"]["id"], "originalTraceId": data["trace"]["id"],
        "regionPath": list(data["path"]), "contributors": contributors, "chain": data["chain"],
        "originalMessageJson": data["originalMessageJson"], "originalTraceJson": data["originalTraceJson"],
        "originalTurnReceipt": data["originalTurnReceipt"]}
    identity = {"adoptionSha256": _data_sha(root.connected_runtime_adoption),
        "rootTrace": trace_ref, "rootMessage": data["levelMessageRef"]}
    return _loaded_membership(root, acknowledgement, origin_kind="adoption", origin=origin, routes=routes, records=records,
        root_refs=data["evidence"], message_ref=data["levelMessageRef"], trace_ref=trace_ref,
        entry_identity=identity, completion=identity, index_specs=data["topSpecs"])


def has_standard_learning_owners(decoder):
    from .standard_regional import standard_regional_for
    return standard_regional_for(decoder) is not None or bool(connected_standard_routes(decoder))


class ConnectedStandardLearningBinding:
    def __init__(self, key, brain, routes, *, selection=None):
        if key is not _KEY: raise TypeError("connected Standard learning routes are privately issued")
        self.brain, self.root = weakref.ref(brain), weakref.ref(brain.decoder)
        self.policy, self.config, self.routes = brain.resource_policy, brain.config, tuple(routes)
        self.selection = selection
        self._bindings = tuple(route.binding for route in self.routes)
        _ISSUED.add(self)

    def require(self, brain):
        if self.selection is None:
            actual = connected_standard_routes(brain.decoder)
        else:
            from .connected_execution_owner import require_selected_participant
            selected = require_selected_participant(brain, self.selection)
            if type(selected) is not StandardInheritedSelectedParticipant:
                raise TypeError("Standard Root derivatives need their actual Standard contributor receipt")
            actual = selected.contributor_routes(brain)
        if (self not in _ISSUED or self.brain() is not brain or self.root() is not brain.decoder
                or self.policy is not brain.resource_policy or self.config is not brain.config
                or tuple(route.binding for route in self.routes) != self._bindings
                or tuple(route.binding for route in actual) != self._bindings):
            raise ValueError("connected Standard learning lost its actual original brain/root")
        for route in self.routes:
            route.require(brain.decoder)
            if route.binding.owner.brain() is not brain:
                raise ValueError("connected Standard learner cannot use a copied root binding")
        return self

    @property
    def runtimes(self): return tuple(route.require(self.root())[1] for route in self.routes)

    @staticmethod
    def owner_prefix(route):
        return "decoder." + "".join("regions.%s.decoder." % index for index in route.indices) + "standard_regional."

    def owners(self):
        from .model import PackedAdaptiveBitLinear
        result = {}
        for route in self.routes:
            _decoder, runtime = route.require(self.root())
            prefix = self.owner_prefix(route)
            for name, node in runtime.named_modules():
                if type(node) is PackedAdaptiveBitLinear: result[prefix + name] = node
        if not result or len({id(owner) for owner in result.values()}) != len(result):
            raise ValueError("connected Standard derivatives have duplicated registered owners")
        return result

    def modules(self):
        return tuple(("/".join(map(str, route.indices)) + ":" + name, node)
            for route in self.routes for name, node in route.require(self.root())[1].named_modules())

    def source_bindings(self):
        from .standard_regional_tensor_read import standard_runtime_source_bindings
        return tuple(("/".join(map(str, route.indices)) + ":" + name, role, key, value)
            for route in self.routes for name, role, key, value in standard_runtime_source_bindings(route.require(self.root())[1]))

    @contextmanager
    def source_fence(self):
        from .standard_regional_tensor_read import standard_runtime_source_fence
        self.require(self.brain())
        with ExitStack() as stack:
            for runtime in self.runtimes: stack.enter_context(standard_runtime_source_fence(runtime))
            yield


def learning_binding(brain, *, selection=None):
    from .brain import AdaptiveBrain
    from .connected_execution_owner import current_standard_source, require_not_borrowed_standard_learner
    require_not_borrowed_standard_learner(brain)
    from .connected_execution import require_connected_finalization_settled
    require_connected_finalization_settled(brain)
    if current_standard_source(brain.decoder) is not None:
        raise ValueError("borrowed Standard source cannot create a second learner; current Root journal owns credit")
    if selection is None:
        routes = connected_standard_routes(brain.decoder)
    else:
        from .connected_execution_owner import require_selected_participant
        selected = require_selected_participant(brain, selection)
        if type(selected) is not StandardInheritedSelectedParticipant:
            raise TypeError("Standard current Root journal cannot borrow another backend's provenance")
        routes = selected.contributor_routes(brain)
    if not routes: return None
    if type(brain) is not AdaptiveBrain: raise ValueError("connected Standard learning requires its actual brain")
    return ConnectedStandardLearningBinding(_KEY, brain, routes, selection=selection).require(brain)


def snapshot_connected_contribution(frame, root, generated, *, brain=None):
    from .standard_connected_runtime import ConnectedStandardActivity, ACTIVITY_FIELD
    from .standard_regional_eligibility import snapshot_standard_contribution, _json
    from .generation_invocation import GenerationInvocation
    import hashlib
    routes = connected_standard_routes(root)
    if not routes: return None
    if type(frame) is not GenerationInvocation: raise ValueError("connected contribution needs its actual invocation")
    cohort = frame.state_for(root).get(ACTIVITY_FIELD)
    if cohort is None: return None
    if type(cohort) is not ConnectedStandardActivity or cohort.root() is not root:
        raise ValueError("connected selected contribution has a foreign cohort")
    cohort.require()
    if brain is None: brain = routes[0].author_brain()
    if brain is None or brain.decoder is not root: raise ValueError("connected contribution lost its actual brain")
    values = []
    for route, activity in zip(cohort.routes, cohort.activities):
        leaf, _runtime = route.require(root)
        snapshot = snapshot_standard_contribution(frame, leaf, generated, brain=brain,
            _connected_route=route, _connected_activity=activity)
        if snapshot is None:
            # Quiet whole invocations have no credit. A partially present set
            # cannot stand in for the one selected connected transition.
            if values or any(item.history._root is not None for item in cohort.activities):
                raise ValueError("connected selected contribution omitted an actual leaf transition")
            return None
        values.append({"route": route.record(), "snapshot": snapshot})
    metadata = {"brainId": brain.brain_id, "leaves": [{"route": value["route"], "sha256": value["snapshot"]["sha256"]} for value in values]}
    return {"format": "omni-connected-standard-selected-contribution", "version": 1,
        "brainId": brain.brain_id, "leaves": values, "sha256": hashlib.sha256(_json(metadata).encode()).hexdigest()}


def validate_connected_contribution(snapshot, root, *, generated=None):
    from .standard_regional_eligibility import validate_snapshot, _json
    import hashlib
    validate_connected_cargo(snapshot)
    routes = connected_standard_routes(root)
    if (type(snapshot) is not dict or set(snapshot) != {"format", "version", "brainId", "leaves", "sha256"}
            or snapshot["format"] != "omni-connected-standard-selected-contribution" or type(snapshot["version"]) is not int or snapshot["version"] != 1
            or type(snapshot["leaves"]) is not list or len(snapshot["leaves"]) != len(routes)):
        raise ValueError("connected Standard contribution needs its complete closed qualified leaf set")
    for route, item in zip(routes, snapshot["leaves"]):
        if type(item) is not dict or set(item) != {"route", "snapshot"} or _json(item["route"]) != _json(route.record()):
            raise ValueError("connected Standard contribution changed its original source route")
        _leaf, runtime = route.require(root)
        brain = route.author_brain()
        if brain is None or brain.brain_id != snapshot["brainId"]: raise ValueError("connected Standard contribution has a foreign author")
        validate_snapshot(item["snapshot"], runtime, generated=generated, brain_id=brain.brain_id)
    metadata = {"brainId": snapshot["brainId"], "leaves": [{"route": item["route"], "sha256": item["snapshot"]["sha256"]} for item in snapshot["leaves"]]}
    if hashlib.sha256(_json(metadata).encode()).hexdigest() != snapshot["sha256"]:
        raise ValueError("connected Standard contribution source metadata changed")
    return snapshot


def validate_connected_cargo(snapshot):
    """Closed archival metadata only; never issues a live leaf or credit.

    The real reconstructed root must still validate every factor/source byte
    through validate_connected_contribution before it can be used.
    """
    from .standard_connected_runtime import _validate_route_record, _text, _valid_sha, _digest
    from .standard_regional_eligibility import SNAPSHOT_FORMAT
    if (type(snapshot) is not dict or set(snapshot) != {"format", "version", "brainId", "leaves", "sha256"}
            or snapshot["format"] != "omni-connected-standard-selected-contribution"
            or type(snapshot["version"]) is not int or snapshot["version"] != 1
            or not _text(snapshot["brainId"]) or not _valid_sha(snapshot["sha256"])
            or type(snapshot["leaves"]) is not list or not snapshot["leaves"]):
        raise ValueError("connected Standard completion has another closed cargo protocol")
    paths, metadata, branch = set(), [], None
    for item in snapshot["leaves"]:
        if type(item) is not dict or set(item) != {"route", "snapshot"}:
            raise ValueError("connected Standard cargo changed its qualified leaf fields")
        route, leaf = item["route"], item["snapshot"]
        _validate_route_record(route)
        path = tuple(route["indices"])
        if any(path[:len(old)] == old or old[:len(path)] == path for old in paths):
            raise ValueError("connected Standard cargo duplicates/overlaps its original leaf route")
        paths.add(path)
        if (type(leaf) is not dict or set(leaf) != {"format", "version", "brainId", "source", "contribution", "sha256"}
                or leaf["format"] != SNAPSHOT_FORMAT or type(leaf["version"]) is not int or leaf["version"] != 1
                or leaf["brainId"] != snapshot["brainId"] or not _valid_sha(leaf["sha256"])
                or type(leaf["source"]) is not dict or type(leaf["contribution"]) is not dict
                or leaf["source"].get("owner") != route["owner"] or leaf["contribution"].get("owner") != route["owner"]
                or leaf["contribution"].get("geometry") != route["geometry"]
                or leaf["sha256"] != _digest({"brainId": snapshot["brainId"], "source": leaf["source"]})):
            raise ValueError("connected Standard cargo changed its original leaf source metadata")
        current = (leaf["source"].get("branchId"), leaf["source"].get("generatedSha256"))
        if branch is None: branch = current
        elif branch != current: raise ValueError("connected Standard completion is not one actual branch/result")
        metadata.append({"route": route, "sha256": leaf["sha256"]})
    if _digest({"brainId": snapshot["brainId"], "leaves": metadata}) != snapshot["sha256"]:
        raise ValueError("connected Standard completion lost its whole-root original source seal")
    return snapshot


def publish_connected_eligibility(brain, snapshot, generated, message, trace):
    from .standard_regional_feedback import publish_selected_eligibility
    if snapshot is None: return None
    validate_connected_contribution(snapshot, brain.decoder, generated=generated)
    routes = connected_standard_routes(brain.decoder)
    refs = []
    for route, leaf in zip(routes, snapshot["leaves"]):
        reference = publish_selected_eligibility(brain, leaf["snapshot"], generated, message, trace, _connected_route=route)
        if reference is None: raise ValueError("connected selected reply lost one actual leaf credit reference")
        refs.append({"route": route.record(), "reference": reference})
    return {"format": "omni-connected-standard-selected-eligibility-ref", "version": 1,
        "brainId": brain.brain_id, "brainMessageId": message["id"], "leaves": refs, "snapshotSha256": snapshot["sha256"]}


def selected_credit_routes(step, reference, message_id):
    """Map ALL historical leaf refs to today's exact registered root owners.

    The references themselves are not authority: the caller must authenticate
    every existing-ledger payload and saved-selector acknowledgement before
    staging any derivative in the one current root journal.
    """
    from .standard_regional_feedback import REFERENCE_FORMAT, _sha
    binding = step._connected
    if type(binding) is not ConnectedStandardLearningBinding:
        raise ValueError("connected credit requires its actual root learning binding")
    binding.require(step.brain)
    fields = {"format", "version", "brainId", "brainMessageId", "leaves", "snapshotSha256"}
    if (type(reference) is not dict or set(reference) != fields
            or reference["format"] != "omni-connected-standard-selected-eligibility-ref"
            or type(reference["version"]) is not int or reference["version"] != 1
            or reference["brainId"] != step.brain.brain_id or reference["brainMessageId"] != message_id
            or type(reference["leaves"]) is not list or len(reference["leaves"]) != len(binding.routes)):
        raise ValueError("connected selected reply has no complete original leaf credit set")
    result, metadata = [], []
    for route, item in zip(binding.routes, reference["leaves"]):
        if (type(item) is not dict or set(item) != {"route", "reference"}
                or _sha(item["route"]) != _sha(route.record())):
            raise ValueError("connected selected credit changed its qualified source route")
        leaf = item["reference"]
        if (type(leaf) is not dict or set(leaf) != {"format", "version", "source", "snapshotSha256", "brainMessageId"}
                or leaf["format"] != REFERENCE_FORMAT or type(leaf["version"]) is not int or leaf["version"] != 1
                or leaf["brainMessageId"] != message_id):
            raise ValueError("connected selected credit changed its original leaf reference")
        result.append((route, route.require(step.brain.decoder)[1], binding.owner_prefix(route), leaf))
        metadata.append({"route": item["route"], "sha256": leaf["snapshotSha256"]})
    if _sha({"brainId": step.brain.brain_id, "leaves": metadata}) != reference["snapshotSha256"]:
        raise ValueError("connected selected credit lost its complete original source seal")
    return tuple(result)


@contextmanager
def participant_credit_sources(step, selection, trace, message, trace_ref, message_ref):
    """Only ORIGINAL contributors, using the ONE existing current Root step.

    Root-retained ledger copies prove committed custody; source author/IDs and
    factor payloads remain original. No closed borrowed view is reopened and
    no unused current leaf is required to invent a historical contribution.
    """
    from .connected_execution_owner import require_selected_participant
    from .standard_regional_feedback import _payload
    selection = require_selected_participant(step.brain, selection)
    if selection.origin_kind == "adoption":
        with _adopted_credit_sources(step, selection, trace, message, trace_ref, message_ref) as values:
            yield values
        return
    if (type(selection) is not StandardInheritedSelectedParticipant or step._connected.selection is not selection
            or trace_ref != selection.root_trace_ref or message_ref != selection.root_message_ref
            or _data_sha(trace.get("standardEligibilityOrigin")) != selection.origin_sha):
        raise ValueError("Standard feedback changed its actual selected original participant")
    items = _eligibility_items(trace.get("standardEligibility"), selection.origin["originalAuthor"],
        selection.origin["originalMessageId"])
    if len(items) != len(selection.routes):
        raise ValueError("Standard feedback omitted an actual original contributor")
    result = []
    with ExitStack() as sources:
        for index, ((local, original), route, root_ref) in enumerate(zip(items, selection.routes, selection.originals)):
            envelope, actual = sources.enter_context(_payload(step.brain, step, "trace", root_ref["sourceRef"][6:]))
            _require_evidence(envelope)
            if (actual != root_ref or envelope.get("originalReference") != original
                    or _data_sha(envelope.get("localRoute")) != _data_sha(local)
                    or envelope.get("originalAuthor") != selection.origin["originalAuthor"]):
                raise ValueError("Standard retained feedback evidence changed its original source descriptor")
            raw = envelope.get("originalPayloadJson")
            if type(raw) is not str or hashlib.sha256(raw.encode()).hexdigest() != original["source"]["sourceDigest"]:
                raise ValueError("Standard retained feedback changed the original selected payload bytes")
            record = json.loads(raw)
            _require_original_record(record, original, author=envelope["originalAuthor"], turn_id=envelope["originalTurnId"],
                message_id=selection.origin["originalMessageId"], trace_id=selection.origin["originalTraceId"], local_route=local)
            original_message = json.loads(envelope["originalMessagePayloadJson"])
            original_trace = json.loads(envelope["originalTracePayloadJson"])
            receipt = envelope["originalTurnReceipt"]
            if (_data_sha(record) != selection.record_hashes[index]
                    or hashlib.sha256(envelope["originalMessagePayloadJson"].encode()).hexdigest() != record["messageSource"]["sourceDigest"]
                    or original_message.get("id") != selection.origin["originalMessageId"] or original_message.get("role") != "brain"
                    or original_message.get("content") != message.get("content")
                    or original_trace.get("id") != selection.origin["originalTraceId"]
                    or original_trace.get("turn_id") != original_message.get("turn_id")
                    or receipt.get("brainMessageId") != original_message["id"] or receipt.get("traceId") != original_trace["id"]
                    or receipt.get("turnId") != envelope["originalTurnId"]):
                raise ValueError("Standard original participant feedback lost its exact original message/trace/receipt")
            _leaf, runtime = route.require(step.brain.decoder)
            result.append((route, runtime, step._connected.owner_prefix(route), record, root_ref,
                original["source"], envelope["originalAuthor"]))
        yield tuple(result)
        require_selected_participant(step.brain, selection)


@contextmanager
def _adopted_credit_sources(step, selection, trace, message, trace_ref, message_ref):
    from pathlib import Path
    from .connected_runtime import _readonly
    from .standard_regional_feedback import _payload, _metadata_admission
    if (step._connected.selection is not selection or trace_ref != selection.root_trace_ref
            or message_ref != selection.root_message_ref or type(selection.index_specs) is not tuple
            or selection.records is None):
        raise ValueError("Standard historical feedback has another actual requested original participant")
    items = _eligibility_items(trace.get("standardEligibility"), selection.origin["originalAuthor"], selection.origin["originalMessageId"])
    if len(items) != len(selection.routes) or len(items) != len(selection.index_specs):
        raise ValueError("Standard historical feedback changed its exact original contributor subset")
    held = _metadata_admission(step, 262144 + 128 * sum(len(item["originalPayloadJson"]) for item in selection.index_specs),
        "Standard current Root retained-index exact original feedback payloads")
    try:
        with _readonly(Path(step.brain.engine_path) / "connected-runtime.sqlite3") as index, ExitStack() as sources:
            result = []
            for position, ((local, original), route, root_ref, spec) in enumerate(zip(items, selection.routes, selection.originals, selection.index_specs)):
                row = _index_row(index, parent=spec["parentId"], kind="trace", original=spec["originalId"], target=spec["targetId"])
                actual_raw = index.execute("SELECT payload_json,source_payload_sha256 FROM conversation_payloads WHERE target_id=? AND kind='trace'", (spec["targetId"],)).fetchone()
                if (row != (spec["sequence"], spec["originalId"], spec["targetId"], spec["sourceDigest"], spec["rowDigest"])
                        or actual_raw is None or actual_raw[0] != spec["originalPayloadJson"]
                        or actual_raw[1] != spec["sourceDigest"] or hashlib.sha256(actual_raw[0].encode()).hexdigest() != spec["sourceDigest"]):
                    raise ValueError("Standard current Root index changed its retained original historical payload/row")
                mapped, actual = sources.enter_context(_payload(step.brain, step, "trace", root_ref["sourceRef"][6:]))
                if actual != root_ref or _mapped_original(json.loads(actual_raw[0]), spec["targetId"], step.brain.brain_id) != mapped:
                    raise ValueError("Standard retained historical evidence is not in its actual current Root ledger")
                record = selection.records[position]
                _require_original_record(record, original, author=selection.origin["originalAuthor"],
                    turn_id=json.loads(selection.origin["originalTraceJson"]).get("turn_id"),
                    message_id=selection.origin["originalMessageId"], trace_id=selection.origin["originalTraceId"], local_route=local)
                if _data_sha(record) != selection.record_hashes[position]:
                    raise ValueError("Standard actual original historical factor bytes changed before current credit")
                original_message, original_trace = json.loads(selection.origin["originalMessageJson"]), json.loads(selection.origin["originalTraceJson"])
                if (original_message.get("id") != selection.origin["originalMessageId"] or original_message.get("role") != "brain"
                        or original_message.get("content") != message.get("content")
                        or _data_sha(original_message) != record["messageSource"]["sourceDigest"]
                        or original_trace.get("id") != selection.origin["originalTraceId"]
                        or original_trace.get("turn_id") != original_message.get("turn_id")):
                    raise ValueError("Standard historical feedback changed the exact original observed reply/trace")
                result.append((route, route.require(step.brain.decoder)[1], step._connected.owner_prefix(route), record,
                    root_ref, original["source"], selection.origin["originalAuthor"]))
            yield tuple(result)
            require_standard_selected_participant(step.brain, selection)
    finally:
        with step._admission_source_fence(): held.close()


def retain_standard_original_evidence(session, source_result, adopted_result):
    """Retain ORIGINAL payload bytes/ref/head in the Root ledger before CAS.

    This is Source DATA, never a live selection/compute grant. The actual
    publication witness must separately acknowledge Root membership; the
    original borrowed view may then close without losing its evidence.
    """
    import hashlib
    import json
    from .connected_execution_owner import StandardInheritedSourceBinding
    from .conversation_ledger import NeuralConversationLedger
    from .standard_connected_runtime import _canonical, _digest
    scope = getattr(session.owner, "standard_source", None)
    if scope is None: return None
    from .connected_execution import ConnectedExecutionSession
    caller = sys._getframe(1)
    if (type(session) is not ConnectedExecutionSession or caller.f_code is not ConnectedExecutionSession._adopt_completion.__code__
            or caller.f_locals.get("self") is not session or not session._finalizing
            or session._finalization_transaction.brain is not session.root):
        raise ValueError("original Standard evidence belongs only to the actual Root adoption boundary")
    if type(scope) is not StandardInheritedSourceBinding: raise ValueError("foreign Standard participant source")
    scope.require_live()
    view, root = scope.brain, scope.root
    reference = source_result["trace"].get("standardEligibility")
    if reference is None: return None  # genuinely quiet/no regional transition has no invented credit
    if type(view.conversation) is not NeuralConversationLedger or view.conversation.brain_id != scope.author:
        raise ValueError("Standard original evidence lost its actual same-author ledger")
    items = _eligibility_items(reference, scope.author, source_result["message"]["id"])
    message_id = source_result["message"]["id"]
    message_size = view.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
        ("message:" + message_id,)).fetchone()
    if message_size is None or type(message_size[0]) is not int or message_size[0] < 2:
        raise ValueError("Standard original participant lost its finalized observed message payload")
    from .slow_state_snapshot import snapshot_metadata_bytes
    trace_bytes = snapshot_metadata_bytes((source_result["trace"], source_result.get("turnReceipt")))
    retained = []
    for route, original in items:
        if (type(original) is not dict or type(original.get("source")) is not dict
                or not str(original["source"].get("sourceRef", "")).startswith("trace:standard-eligibility:")):
            raise ValueError("Standard participant omitted its original selected eligibility source")
        identifier = original["source"]["sourceRef"][6:]
        row = view.conversation.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
            ("trace:" + identifier,)).fetchone()
        if row is None or type(row[0]) is not int or row[0] < 2:
            raise ValueError("Standard participant has no original contribution payload")
        with root.resource_policy.reserve_ram(131072 + (row[0] + message_size[0] + trace_bytes) * 32,
                "Standard original selected-participant exact payload retention"):
            actual = view.conversation.entry_reference("trace", identifier)
            raw_row = view.conversation.connection.execute("SELECT payload_json FROM entries WHERE entry_key=?", ("trace:" + identifier,)).fetchone()
            raw = None if raw_row is None else raw_row[0]
            if (actual != original["source"] or type(raw) is not str
                    or hashlib.sha256(raw.encode()).hexdigest() != actual["sourceDigest"]):
                raise ValueError("Standard original contribution changed before Root retention")
            record = json.loads(raw)
            _require_original_record(record, original, author=scope.author, turn_id=scope.turn,
                message_id=message_id, trace_id=source_result["trace"]["id"], local_route=route)
            message_ref = view.conversation.entry_reference("message", message_id)
            message_row = view.conversation.connection.execute("SELECT payload_json FROM entries WHERE entry_key=?",
                ("message:" + message_id,)).fetchone()
            message_raw = None if message_row is None else message_row[0]
            receipt = source_result.get("turnReceipt")
            if (message_ref != record["messageSource"] or type(message_raw) is not str
                    or hashlib.sha256(message_raw.encode()).hexdigest() != message_ref["sourceDigest"]
                    or NeuralConversationLedger._payload_sha(source_result["message"]) != message_ref["sourceDigest"]
                    or type(receipt) is not dict or receipt.get("turnId") != scope.turn
                    or receipt.get("brainMessageId") != message_id or receipt.get("traceId") != source_result["trace"]["id"]
                    or not any(value == receipt for value in view.completed_chat_turns)):
                raise ValueError("Standard original evidence lost its actual finalized message/turn receipt")
            head = view.conversation.summary()
            body = {"format": ORIGINAL_EVIDENCE_FORMAT, "version": 1,
                "executionId": session.entry["id"], "originalAuthor": scope.author,
                "originalTurnId": scope.turn, "originalMessageId": source_result["message"]["id"],
                "originalTraceId": source_result["trace"]["id"], "originalReference": original,
                "originalPayloadJson": raw, "originalLedgerHead": head,
                "originalMessageSource": message_ref, "originalMessagePayloadJson": message_raw,
                "originalTracePayloadJson": _canonical(source_result["trace"]), "originalTurnReceipt": receipt,
                "registeredRegionPath": list(scope.path), "localRoute": route,
                "sourceCheckpointId": scope.checkpoint, "sourceManifestSha256": scope.manifest_sha,
                "sourceBindingId": scope.source_binding_id, "sourceMetadataCanonicalSha256": scope.source_metadata_sha}
            envelope = {"id": "standard-participant-evidence:" + _digest(body), **body,
                "created_at": source_result["message"].get("created_at", ""),
                "attention_epoch": source_result["message"].get("attention_epoch", 0)}
            root.conversation.append("trace", (envelope,))
            root_ref = root.conversation.entry_reference("trace", envelope["id"])
            if root_ref is None or root_ref["sourceDigest"] != NeuralConversationLedger._payload_sha(envelope):
                raise ValueError("Root did not acknowledge exact original Standard evidence retention")
            if view.conversation.entry_reference("trace", identifier) != actual or view.conversation.summary() != head:
                raise ValueError("original Standard evidence changed during Root retention")
            retained.append({"localRoute": route, "rootReference": root_ref,
                "originalReference": original, "originalAuthor": scope.author})
    # Protocol IDs on the NEW message/trace may map to Root. These historical
    # source descriptors/authors are opaque and remain byte-identical.
    adopted_result["trace"]["standardEligibility"] = json.loads(_canonical(reference))
    origin = {"format": ORIGINAL_EVIDENCE_REFERENCE, "version": 1,
        "executionId": session.entry["id"], "originalAuthor": scope.author,
        "originalMessageId": source_result["message"]["id"], "originalTraceId": source_result["trace"]["id"],
        "regionPath": list(scope.path), "contributors": retained}
    adopted_result["trace"]["standardEligibilityOrigin"] = origin
    return origin
