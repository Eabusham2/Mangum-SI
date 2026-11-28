"""One committed Connected Mini idle output from a sealed rehearsal cue.

No prompt text enters the private language decoder. Original learned owners
never become writable; only a complete speech pair or a typed unexecuted
utility proposal leaves through the existing format-9 Root-last checkpoint.
"""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import math

import torch

from .acceleration import acceleration_scope
from .architecture_migration import preserve_runtime_rng
from .generation_invocation import current_generation_invocation
from .mini_connected_application_state import (_open_completed_turn_image, _open_selected_completed_turn_ledger,
    _selected_turn_payload)
from .mini_connected_idle_rehearsal import _latent_cue_sha256
from .mini_connected_idle_tool import _FORMAT as _TOOL_FORMAT, _KIND as _TOOL_KIND, IdleToolPick, choose_mini_idle_utility
from .mini_connected_layout import is_mini_connected_digest
from .mini_connected_learning import _mounted_graph
from .mini_connected_nap_teacher import _OriginalNapBinding, _TeacherLifetime, _all_owner_seals, _open_teacher
from .mini_connected_private_weights import _reset_private_weight_activity
from .mini_connected_sources import _check, _record
from .model import ACTION_KINDS
from .nap import _nap_attention_rows, _sha
from .nap_sampling import _private_read
from .unlearning_fence import source_blocked
from .working_attention_paging import WorkingAttentionCancelled


_FORMAT = "omni-mini-connected-idle-speech"
_KIND = "connected-mini-idle-speech"


def _scope_sha(*parts):
    return sha256("\0".join(map(str, parts)).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _SealedCue:
    text: str
    source_key: str
    row_sha256: str
    source_sha256: str
    text_sha256: str
    turn: str
    rehearsal_id: str
    cue_sha256: str | None
    job_id: str
    trace_id: str

    def blocked(self, brain):
        return source_blocked(brain, logical_ids=(self.source_key, "trace:" + self.rehearsal_id),
            hashes=(self.text_sha256, self.source_sha256, self.row_sha256), turn_ids=(self.turn,))

    def tool_trace(self, brain_id):
        return _scope_sha(brain_id, self.job_id, "mini-idle-tool-trace-v1")


def _selected_refractory(ledger, seconds):
    """Honor the stock visible-activity interval across cold reopen."""
    row = ledger.connection.execute("""SELECT created_at FROM entries WHERE kind='trace'
        AND CASE WHEN length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 65536 AND json_valid(payload_json)
            THEN json_extract(payload_json,'$.kind') IN (?,?) ELSE 0 END ORDER BY sequence DESC LIMIT 1""", (_KIND, _TOOL_KIND)).fetchone()
    if row is None:
        return True
    try:
        date = datetime.fromisoformat(row[0].replace("Z", "+00:00")) if type(row[0]) is str else None
        if date is None or date.tzinfo is None:
            raise ValueError()
    except ValueError:
        raise ValueError("Connected Mini selected idle speech has no exact persisted cadence") from None
    return (datetime.now(timezone.utc) - date).total_seconds() >= seconds


@contextmanager
def _sealed_cue(brain, epoch, refractory, stopped):
    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        if ledger is None or not _selected_refractory(ledger, refractory):
            yield None
            return
        with closing(_nap_attention_rows(brain, ledger, epoch, stopped, maximum_extent=extent)) as rows:
            for key, identifier, row in rows:
                _check(stopped)
                text, turn = row.get("content"), row.get("turn_id")
                if type(text) is not str or not text.strip() or "\0" in text or type(turn) is not str or not turn:
                    continue
                text_sha = _sha(text)
                rehearsal_id = _scope_sha(brain.brain_id, epoch, text_sha, "mini-latent-idle-v1")
                reference = ledger.entry_reference("message", identifier)
                if (reference is None or reference["sourceRef"] != key or reference["attentionEpoch"] != epoch
                        or not is_mini_connected_digest(reference["rowDigest"]) or not is_mini_connected_digest(reference["sourceDigest"])):
                    raise ValueError("Connected Mini idle speech lost its original selected source row")
                job = _scope_sha(brain.brain_id, epoch, rehearsal_id, "mini-idle-speech-v1")
                trace = _scope_sha(brain.brain_id, job, "mini-idle-speech-trace-v1")
                candidate = _SealedCue(text, key, reference["rowDigest"], reference["sourceDigest"], text_sha, turn, rehearsal_id, None, job, trace)
                if candidate.blocked(brain):
                    continue
                # Physical existence is checked even for redacted rows: an
                # already used cue is not a fresh opportunity after cleanup.
                if ledger.connection.execute("SELECT 1 FROM entries WHERE entry_key=?",
                        ("trace:" + candidate.tool_trace(brain.brain_id),)).fetchone() is not None:
                    continue  # Never reissue an already selected proposal, even after a lost reply.
                existing = ledger.connection.execute("SELECT entry_key FROM entries WHERE entry_key IN (?,?)",
                    ("message:" + job, "trace:" + trace)).fetchall()
                if existing:
                    if len(existing) != 2:
                        raise ValueError("Connected Mini idle speech is missing half of its committed pair")
                    continue
                rehearsal = _selected_turn_payload(ledger, brain.resource_policy, extent, "trace", rehearsal_id)
                if rehearsal is None:
                    continue  # A source without an actual selected rehearsal is not a speech cue.
                proof = rehearsal.get("rehearsal")
                cue_sha = rehearsal.get("cueSha256")
                if (rehearsal.get("kind") != "connected-mini-idle-rehearsal" or rehearsal.get("id") != rehearsal_id
                        or rehearsal.get("attention_epoch") != epoch or type(rehearsal.get("turn_id")) is not str or type(proof) is not dict
                        or proof.get("format") != "omni-mini-connected-idle-rehearsal" or type(proof.get("version")) is not int or proof["version"] != 1
                        or proof.get("operationId") != rehearsal_id or proof.get("promptFree") is not True
                        or proof.get("attentionEpoch") != epoch or not is_mini_connected_digest(proof.get("sourceRowSha256"))
                        or not is_mini_connected_digest(proof.get("beforeRootSha256"))
                        or cue_sha is not None and not is_mini_connected_digest(cue_sha)):
                    raise ValueError("Connected Mini idle speech has no exact sealed rehearsal linkage")
                if rehearsal["turn_id"] != turn or proof["sourceRowSha256"] != reference["rowDigest"]:
                    continue  # A repeated equal human message cannot borrow the older source row's rehearsal.
                yield _SealedCue(text, key, reference["rowDigest"], reference["sourceDigest"], text_sha,
                    turn, rehearsal_id, cue_sha, job, trace)
                return
        yield None


@contextmanager
def _private_idle_graph(brain, mount, hosts, job, architecture, checksum, stopped):
    lifetime = _TeacherLifetime(brain, mount, hosts, job,
        _OriginalNapBinding(mount.root_sha256, checksum, architecture["sha256"]), stopped)
    failure = None
    try:
        lifetime.require_parent(verify_parameters=True)
        _open_teacher(lifetime, architecture, role="idle-speech")
        _reset_private_weight_activity(lifetime, checksum)
        yield lifetime
        lifetime.require_parent(verify_parameters=True)
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            lifetime.close()
        except BaseException as cleanup:
            if failure is not None:
                cleanup.operation_error = failure
            raise


def _decode(lifetime, source, organic, elapsed, output_reservations, tool_schemas):
    from .brain import ACTION_PROPOSAL_CONFIDENCE

    cortex, readout, stopped = lifetime.cortex, lifetime.readout, lifetime.stopped
    decoder, policy = readout.decoder, readout.resource_policy
    exact = _all_owner_seals(lifetime.checkpoint, cortex)
    with (policy.reserve_ram(65536 + 64 * sum(cortex.vsa_widths), "Connected Mini private idle latent and decision"),
          preserve_runtime_rng(readout.device), acceleration_scope(False), _private_read(readout), readout.working_attention_pager.activate(stopped)):
        # Only the native VSA read consumes the old sealed source. Its known
        # learned geometry is in this exact private reopen. Text never enters
        # the decoder or appears in the new trace.
        latent = decoder.mini_memory.vector_for_text(source.text)
        cue_sha = _latent_cue_sha256(latent)
        if source.cue_sha256 is not None and cue_sha != source.cue_sha256:
            return None  # The original sealed latent is no longer available unchanged.
        if not bool(torch.count_nonzero(latent)):
            return None
        idea = torch.tanh(cortex.memory_bridge(latent.reshape(1, -1)))
        _temporal, controls = cortex.liquid(idea, state=torch.zeros_like(idea), elapsed=max(1., elapsed))
        ponder = float(controls["ponder_scale"].mean())
        demand = max(0., min(1., .38 * float(organic["tension"]) + .30 * float(organic["curiosity"])
            + .20 * float(organic["uncertainty"]) + .12 * max(0., ponder - 1.)))
        logits = decoder.internal_action_policy(idea)
        if (type(logits) is not torch.Tensor or tuple(logits.shape) != (1, len(ACTION_KINDS)) or not bool(torch.isfinite(logits).all())
                or not math.isfinite(ponder) or not all(math.isfinite(float(organic[key])) for key in ("tension", "curiosity", "uncertainty"))):
            raise ValueError("Connected Mini idle speech needs its actual learned action scores and organic control values")
        probabilities = torch.softmax(logits.detach().float(), dim=-1)[0]
        index = int(probabilities.argmax())
        confidence = float(probabilities[index])
        _check(stopped)
        picked = None
        if confidence >= ACTION_PROPOSAL_CONFIDENCE:
            if ACTION_KINDS[index] == "tool" and tool_schemas:
                picked = choose_mini_idle_utility(lifetime, idea, tool_schemas, source.job_id, cue_sha, confidence, output_reservations)
            elif ACTION_KINDS[index] == "talk" and demand >= .35:
                picked = _decode_speech(lifetime, source, idea, organic, controls, ponder, demand, confidence, cue_sha, output_reservations)
    if (cortex.learned_checksum() != lifetime.before or _all_owner_seals(lifetime.checkpoint, cortex) != exact
            or readout.working_attention_pager.status()["livePages"]):
        raise RuntimeError("Connected Mini idle decode changed learned owners or retained private working state")
    return picked


def _decode_speech(lifetime, source, idea, organic, controls, ponder, demand, confidence, cue_sha, output_reservations):
    cortex, readout, stopped = lifetime.cortex, lifetime.readout, lifetime.stopped
    decoder, tokenizer, policy = readout.decoder, readout.tokenizer, readout.resource_policy
    routed, _metrics = cortex.router.route(idea, steps=max(2, int(round(ponder + 3. * demand))), learn=False,
        threshold_offset=float(controls["threshold_offset"].mean()))
    bias = cortex.idea_adapter(routed)
    ids = torch.tensor([[tokenizer.bos_id, tokenizer.brain_id]], dtype=torch.long, device=readout.device)
    seed = int.from_bytes(bytes.fromhex(source.job_id)[:8], "little") & 0x7fffffff
    noise = max(.005, min(.35, .02 + .14 * float(organic["curiosity"]) + .08 * float(organic["uncertainty"])))
    generated, _ = decoder.generate(ids, memory_bias=bias, max_new_tokens=None,
        temperature=float(readout.config.temperature), top_k=int(readout.config.top_k), noise=noise, seed=seed,
        printable_only=True, cancelled=stopped, use_cache=True)
    _check(stopped)
    if decoder.last_generation_stop_reason != "learned-boundary":
        return None  # No partial speech on any non-learned boundary.
    if (type(generated) is not torch.Tensor or generated.dtype != torch.long or generated.ndim != 2 or generated.shape[0] != 1
            or generated.shape[1] < 2 or not torch.equal(generated[:, :2], ids)):
        raise RuntimeError("Connected Mini private idle decode lost its exact bare native boundary tokens")
    extent = generated.shape[1] - 2
    if extent > ((1 << 53) - 65536) // 128:
        raise ValueError("Connected Mini idle output exceeds exact resource arithmetic")
    # Admit the observed native output before creating its list/text, and
    # retain that hold across paired SQLite staging and Root verification.
    output_reservations.enter_context(policy.reserve_ram(65536 + 128 * extent, "Connected Mini measured idle output"))
    tokens = generated[0, 2:].tolist()
    if tokens and tokens[-1] == tokenizer.eos_id:
        tokens.pop()
    if any(not tokenizer.byte_offset <= value < tokenizer.byte_offset + 256 for value in tokens):
        raise ValueError("Connected Mini idle speech contains a non-visible native role token")
    raw = bytes(value - tokenizer.byte_offset for value in tokens)
    text = raw.decode("utf-8", errors="strict")
    if not text.strip() or "\0" in text or tokenizer.encode(text) != tokens:
        return None
    return text, sha256(raw).hexdigest(), len(tokens), cue_sha, confidence, demand


def speak_connected_mini_idle(brain, minimum_idle_seconds, cancelled, *, tool_schemas=()):
    with ExitStack() as output_reservations:
        return _speak(brain, minimum_idle_seconds, cancelled, output_reservations, tool_schemas)


def _speak(brain, minimum_idle_seconds, cancelled, output_reservations, tool_schemas):
    from .brain import _iso_now

    mount, hosts = _mounted_graph(brain)
    worker, payer, before = mount.request.worker, brain.resource_policy, mount.root_sha256
    if (brain.brain_id.startswith("sidechat-") or current_generation_invocation() is not None
            or mount.request.plan.scratch_bytes != 0 or "connectedExecution" in mount.checkpoint.selected_root):
        return None
    worker._require_connected_mini_nap_quiet(brain.brain_id)
    now = brain._activity_now()
    refractory = max(45., minimum_idle_seconds * 4.)
    if now - brain.last_idle_visible_action_at < refractory:
        return None
    elapsed = now - max(brain.last_activity_decay, brain.last_idle_cycle_at)
    epoch = brain._attention_epoch()
    try:
        with _sealed_cue(brain, epoch, refractory, cancelled) as source:
            if source is None:
                return None
            checksum = brain.parameter_checksum()
            original = _all_owner_seals(mount.checkpoint, brain._mini_connected_cortex)
            architecture = mount.require_checkpoint_authority(worker, brain, source.job_id)
            organic = brain._organic_state(cancel_check=cancelled)
            with _private_idle_graph(brain, mount, hosts, source.job_id, architecture, checksum, cancelled) as lifetime:
                picked = _decode(lifetime, source, organic, elapsed, output_reservations, tool_schemas)
    except WorkingAttentionCancelled as error:
        if cancelled() and getattr(error, "retirement_owner", None) is None:
            raise InterruptedError("Connected Mini idle speech stopped at its private working boundary") from error
        raise
    if picked is None:
        return None

    def require_current():
        _check(cancelled)
        worker._require_connected_mini_nap_quiet(brain.brain_id)
        if mount.root_sha256 != before or brain._attention_epoch() != epoch or source.blocked(brain):
            raise ValueError("Connected Mini idle speech lost its original approved source before publication")

    require_current()
    mount.require_checkpoint_authority(worker, brain, source.job_id)
    if brain.parameter_checksum() != checksum or _all_owner_seals(mount.checkpoint, brain._mini_connected_cortex) != original:
        raise RuntimeError("Connected Mini idle speech did not preserve its original learned runtime")
    receipt = {"version": 1, "brainId": brain.brain_id, "jobId": source.job_id, "beforeRootSha256": before, "attentionEpoch": epoch,
        "rehearsalId": source.rehearsal_id, "sourceRowSha256": source.row_sha256, "parameterChecksum": checksum, "promptFree": True}
    created = _iso_now()
    if type(picked) is IdleToolPick:
        arguments = picked.action["arguments"]
        if source_blocked(brain, hashes=tuple(_sha(value) for value in arguments.values() if type(value) is str)):
            return None
        trace_id = source.tool_trace(brain.brain_id)
        receipt.update(format=_TOOL_FORMAT, traceId=trace_id, cueSha256=picked.cue_sha256, action=picked.action)
        trace = {"id": trace_id, "kind": _TOOL_KIND, "created_at": created, "attention_epoch": epoch, "idleTool": receipt}
        message = None
    else:
        text, text_sha, tokens, cue_sha, confidence, demand = picked
        if source_blocked(brain, hashes=(text_sha,)):
            return None
        trace_id = source.trace_id
        receipt.update(format=_FORMAT, messageId=source.job_id, traceId=trace_id, cueSha256=cue_sha, textSha256=text_sha,
            outputTokens=tokens, talkConfidence=confidence, computeDemand=demand)
        trace = {"id": trace_id, "kind": _KIND, "created_at": created, "attention_epoch": epoch, "idleSpeech": receipt}
        message = {"id": source.job_id, "role": "brain", "content": text, "created_at": created, "attention_epoch": epoch}
    # SQLite is still private scratch. Only the exact selected Root may
    # publish; no token event or tool invocation is emitted by this path.
    appended = False
    try:
        if message is None:
            brain.conversation.append_idle_tool_trace(trace, require_current=require_current)
        else:
            brain.conversation.append_idle_speech_pair(message, trace, require_current=require_current)
        appended = True
        mount.commit_checkpoint(worker, brain, source.job_id, cancelled=cancelled)
        with _record(brain.engine_path, "brain.json", payer) as (root, stamp):
            if stamp == before or stamp != mount.root_sha256 or root != mount.checkpoint.selected_root:
                raise RuntimeError("Connected Mini idle speech lost its selected output checkpoint")
            with _open_completed_turn_image(brain.engine_path, brain.brain_id, root, payer, None) as (ledger, extent):
                if (ledger is None or _selected_turn_payload(ledger, payer, extent, "trace", trace_id) != trace
                        or message is not None and _selected_turn_payload(ledger, payer, extent, "message", source.job_id) != message):
                    raise RuntimeError("Connected Mini idle output lost its committed native rows")
    except BaseException:
        if appended:
            mount.retiring = True  # Never expose a half-cleared or ambiguously published scratch owner.
        raise
    brain.last_idle_cycle_at = brain.last_idle_visible_action_at = brain._activity_now()
    return {**receipt, "afterRootSha256": stamp}
