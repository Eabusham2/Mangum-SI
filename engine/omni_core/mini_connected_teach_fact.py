"""One explicit native Teach on the original, leased connected Mini owner."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import math
import re

import torch

from .mini_connected_application_state import _open_selected_completed_turn_ledger
from .mini_connected_file_media import _file_media_saved_activations
from .mini_connected_learning import _mounted_graph, _replay_publications, _text_objective
from .teach_fact import FORMAT, MAX_CHARACTERS, VERSION, PreparedTeachContext, TeachFactRefused, _ID, _KEY, validated_teach_receipts
from .unlearning_fence import reject_source
from .working_attention_paging import _scoped_resident_saved_activation_hooks


_KIND = "connected-mini-teach-fact"
_ASSEMBLY = re.compile(r"[a-f0-9]{24}\Z")


def _selected_receipt(brain, trace_id, request_id, content, characters, token_count, region_ids):
    # A warm scratch row cannot acknowledge an uncertain or failed Root.
    with _open_selected_completed_turn_ledger(brain) as (ledger, extent):
        if ledger is None:
            return None
        row = ledger.connection.execute("SELECT length(CAST(payload_json AS BLOB)) FROM entries WHERE entry_key=?",
                                        ("trace:" + trace_id,)).fetchone()
        if row is None:
            return None
        if type(row[0]) is not int or not 0 < row[0] <= min(extent, 4096 + 512 * len(region_ids)):
            raise ValueError("Connected Mini Teach receipt exceeds its selected trace extent")
        with brain.resource_policy.reserve_ram(65536 + 12 * row[0], "Connected Mini selected Teach receipt"):
            reference = ledger.entry_reference("trace", trace_id)
            trace = ledger.payload_by_id("trace", trace_id, learning=True)
            if (reference is None or type(trace) is not dict
                    or trace.keys() != {"id", "kind", "created_at", "attention_epoch", "teachFactReceipt", "regions"}
                    or trace["id"] != trace_id or trace["kind"] != _KIND or trace["created_at"] != reference["recordedAt"]
                    or type(trace["attention_epoch"]) is not int or trace["attention_epoch"] != reference["attentionEpoch"]):
                raise ValueError("Connected Mini Teach receipt lost its exact selected trace")
            receipt = validated_teach_receipts({request_id: trace["teachFactReceipt"]}, brain.brain_id).get(request_id)
            if receipt is None or type(receipt["version"]) is not int:
                raise ValueError("Connected Mini Teach receipt has another owner")
            if receipt["contentSha256"] != content:
                raise ValueError("Teach requestId already belongs to a different fact")
            regions = trace["regions"]
            if (receipt["characters"] != characters or receipt["tokenCount"] != token_count
                    or receipt["context"]["capacityTokens"] != brain.config.max_seq_len
                    or receipt["learning"]["parameterSteps"] > token_count - 1
                    or type(regions) is not list or len(regions) != len(region_ids) or any(
                        type(row) is not dict or row.keys() != {"regionId", "assemblyId"} or row["regionId"] != region_id
                        or type(row["assemblyId"]) is not str or not row["assemblyId"].startswith(region_id + "/")
                        or _ASSEMBLY.fullmatch(row["assemblyId"][len(region_id) + 1:]) is None
                        for row, region_id in zip(regions, region_ids, strict=True))):
                raise ValueError("Connected Mini Teach lost its exact native token or regional coverage")
            return receipt


@contextmanager
def _owned_context(brain, mount, turn, request_id):
    try:
        prepared = PreparedTeachContext(_KEY, brain, turn, request_id)
    except BaseException as error:
        owner = getattr(error, "retirement_owner", None)
        if type(owner) is PreparedTeachContext and owner.brain is brain:
            mount.retiring = True
            mount.retirements.append(owner.close)
        raise
    retire = prepared.close
    mount.retirements.append(retire)
    try:
        yield prepared
    finally:
        try:
            retire()
        except BaseException as error:
            mount.retiring = True
            error.retirement_owner = prepared
            raise
        else:
            mount.retirements.remove(retire)


def teach_mini_connected_fact(worker, brain, text, request_id, *, cancelled=None):
    from .brain import _iso_now

    mount, hosts = _mounted_graph(brain)
    if (worker is not mount.request.worker or cancelled is not None and not callable(cancelled)
            or "connectedExecution" in mount.checkpoint.selected_root):
        raise ValueError("Connected Mini Teach needs its exact quiescent Worker and pending-output boundary")
    if type(request_id) is not str or _ID.fullmatch(request_id) is None:
        raise ValueError("Teach requires a stable requestId")
    if type(text) is not str or not text or "\0" in text:
        raise ValueError("Teach requires a nonempty fact without NUL characters")
    if len(text) > MAX_CHARACTERS:
        raise TeachFactRefused("Teach accepts at most 500 Unicode characters. Use Learn for longer material.",
                               reason="too-long", characters=len(text))
    if not text.strip():
        raise ValueError("Teach requires a nonempty fact")
    literal = text.encode("utf-8", errors="strict")
    source_sha = sha256(literal).digest()
    content = source_sha.hex()
    trace_id = sha256(f"{brain.brain_id}\0{request_id}\0teach-fact-v1".encode("utf-8")).hexdigest()
    region_ids = tuple(region.identity.region_id for region in brain.decoder.regions)

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancelled is not None and cancelled())

    def check():
        if stopped():
            raise InterruptedError("Connected Mini Teach stopped before Root publication")

    def boundary(label):
        check()
        brain._check_neural_learning_boundary(label)

    mount.require_checkpoint_authority(worker, brain, trace_id)
    reject_source(brain, hashes=(content,), logical_ids=("trace:" + trace_id,))
    check()
    tokenizer = brain.tokenizer
    prior = _selected_receipt(brain, trace_id, request_id, content, len(text), len(literal) + 2, region_ids)
    if prior is not None:
        check()
        return prior
    if getattr(brain.config, "online_learning", None) is not True:
        raise TeachFactRefused("The ordinary experience learner is disabled. Use Learn or enable learning before Teach.",
                               reason="learning-disabled")
    # The stock context admission never trims an earlier span to fit a fact.
    turn = (tokenizer.human_id, *tokenizer.encode(text), tokenizer.eos_id)
    if len(turn) != len(literal) + 2:
        raise RuntimeError("Connected Mini Teach lost literal UTF-8 tokens")
    working = brain.working_attention_pager
    limit = min(len(turn), brain.config.max_seq_len, brain._runtime_training_max_seq_len,
                *(region.decoder.maximum_forward_tokens(1) for region in brain.decoder.regions))
    if limit < 2:
        working._pause("Connected Mini Teach needs a selected training token window", maximumForwardTokens=limit)
    regional_pagers = tuple(region.decoder.working_attention_pager for region in brain.decoder.regions)
    mutation_started = False
    try:
        with (_owned_context(brain, mount, turn, request_id) as prepared,
              brain.resource_policy.reserve_ram(65536 + 512 * len(text) * len(hosts) + 256 * limit + 16 * brain.memory.dimensions,
                                                "Connected Mini Teach source and regional cue"),
              torch.inference_mode(False), torch.no_grad()):
            cue = brain.memory.vector_for_text(text)
            if not bool(torch.isfinite(cue).all()):
                raise ValueError("Connected Mini Teach requires its original finite regional cue")
            before = tuple(_replay_publications((host,)) for host in hosts)
            resident = (_scoped_resident_saved_activation_hooks(regional_pagers, brain.resource_policy,
                        lambda pager: _file_media_saved_activations(pager, "text", _relay_nested=True))
                        if not working.scratch_budget_bytes else nullcontext())
            boundary("Connected Mini Teach learning")
            with resident:
                mutation_started = True
                measured, steps = _text_objective(brain, hosts, text, cue, limit, 1, stopped, boundary, source_sha)
            if (steps != (len(literal) + limit - 1) // (limit - 1) or not math.isfinite(measured["loss"])
                    or any(previous == _replay_publications((host,)) for previous, host in zip(before, hosts, strict=True))):
                raise RuntimeError("Connected Mini Teach did not learn the full fact in each original region")
            regions = []
            for host, region_id in zip(hosts, region_ids, strict=True):
                boundary("Connected Mini Teach fact association")
                learned = host.memory.learn(text, kind="knowledge", source="teach", source_label="Explicit taught fact",
                                            retain_source_text=False)
                local = learned["assembly_id"]
                if type(local) is not str or _ASSEMBLY.fullmatch(local) is None:
                    raise RuntimeError("Connected Mini Teach did not establish its original knowledge association")
                regions.append({"regionId": region_id, "assemblyId": region_id + "/" + local})
                del learned
            brain.counters["training_steps"] += steps
            receipt = {"format": FORMAT, "version": VERSION, "brainId": brain.brain_id, "requestId": request_id,
                       "contentSha256": content, "characters": len(text), "tokenCount": len(turn), "context": prepared.commit(),
                       "learning": {"policy": "experience", "parameterSteps": steps}, "committed": True}
            trace = {"id": trace_id, "kind": _KIND, "created_at": _iso_now(), "attention_epoch": brain._attention_epoch(),
                     "teachFactReceipt": receipt, "regions": regions}
            brain.conversation.append("trace", [trace])
            if brain.conversation.payload_by_id("trace", trace_id, learning=True) != trace:
                raise RuntimeError("Connected Mini Teach did not retain its exact completion receipt")
            boundary("Connected Mini Teach checkpoint")
            mount.commit_checkpoint(worker, brain, trace_id, cancelled=stopped)
            return receipt
    except BaseException:
        if mutation_started:
            mount.retiring = True
        raise
