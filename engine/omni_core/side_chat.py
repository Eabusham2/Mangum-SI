"""Inference and explicitly authorized merge staging for a private side fork."""
import hashlib
import json
import re

from .recent_token_activity import RecentTokenActivity


SIDE_OWNER = re.compile(r"sidechat-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z")
TURN_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}\Z")
_MINI_SIDE_SPAN = re.compile(r"side:([a-f0-9]{64})\Z")


def require_side_owner(brain_id):
    if not SIDE_OWNER.fullmatch(brain_id):
        raise ValueError("side chat inference requires its private temporary fork")


def _check_text(text, *, empty=False):
    if not isinstance(text, str) or "\0" in text or not empty and not text.strip():
        raise ValueError("side chat requires valid nonempty literal text")
    text.encode("utf-8", errors="strict")
    return text


def finished_turn(tokenizer, turn_id, text, reply):
    text = _check_text(text)
    reply = _check_text(reply, empty=True)
    if not isinstance(turn_id, str) or not TURN_ID.fullmatch(turn_id):
        raise ValueError("invalid side chat turn identity")
    return {"id": turn_id, "tokens": [tokenizer.human_id, *tokenizer.encode(text),
        tokenizer.brain_id, *tokenizer.encode(reply), tokenizer.eos_id]}


def _owned_rows(tokenizer, retained, capacity):
    if type(retained) is not list or len(retained) > capacity:
        raise ValueError("invalid side chat retained context")
    ids = set()
    size = 0
    for row in retained:
        if type(row) is not dict or set(row) != {"id", "tokens"} or not isinstance(row["id"], str) or not TURN_ID.fullmatch(row["id"]):
            raise ValueError("invalid side chat retained source")
        tokens = row["tokens"]
        if row["id"] in ids or type(tokens) is not list or len(tokens) < 4 or tokens[0] != tokenizer.human_id or tokens[-1] != tokenizer.eos_id:
            raise ValueError("side chat source is not a complete distinct turn")
        middle = tokens[1:-1]
        if middle.count(tokenizer.brain_id) != 1 or middle[0] == tokenizer.brain_id or any(
            type(token) is not int or token != tokenizer.brain_id and
            not tokenizer.byte_offset <= token < tokenizer.byte_offset + 256 for token in middle):
            raise ValueError("side chat source has invalid role or byte tokens")
        size += len(tokens)
        if size > capacity:
            raise ValueError("side chat retained source exceeds admitted context capacity")
        ids.add(row["id"])
    return size


def mini_side_context_span_id(child_id, turn_id):
    """One detached source identity across stock side returns and Connected Mini."""
    require_side_owner(child_id)
    if type(turn_id) is not str or not TURN_ID.fullmatch(turn_id):
        raise ValueError("invalid side chat turn identity")
    return "side:" + hashlib.sha256((child_id + "\0" + turn_id).encode("utf-8")).hexdigest()


def rebind_mini_retained_side_spans(tokenizer, tokens, spans, capacity, *, allow_connected_ids):
    """Rebind only complete detached side turns, never a neural afterimage."""
    offset, retained, rewritten = 0, [], []
    for span in spans:
        end = offset + span["tokenCount"]
        identity = span["afterimageId"]
        if identity:
            error = "Connected Mini nested Merge cannot adopt a live ring with unproved owner-bound afterimage activity"
            if span.get("retainUntilCapacity") is not True:
                raise ValueError(error)
            if not (allow_connected_ids and _MINI_SIDE_SPAN.fullmatch(identity)):
                source = identity.split(":")
                if (len(source) != 3 or source[0] != "side" or not SIDE_OWNER.fullmatch(source[1])
                        or not TURN_ID.fullmatch(source[2])):
                    raise ValueError(error)
                identity = mini_side_context_span_id(source[1], source[2])
            retained.append({"id": identity.removeprefix("side:"), "tokens": tokens[offset:end]})
        rewritten.append({**span, "afterimageId": identity})
        offset = end
    _owned_rows(tokenizer, retained, capacity)
    return rewritten


def plan_turn(tokenizer, retained, text, capacity, *, inherited=()):
    history_tokens = _owned_rows(tokenizer, retained, capacity)
    current = [tokenizer.human_id, *tokenizer.encode(_check_text(text)), tokenizer.brain_id]
    # Reserve room for at least one generated token. Do not cut the newest
    # human text, including when the entire previous context is retired.
    if len(current) + 2 > capacity:
        raise ValueError("The message does not fit the side chat's context without truncation.")
    first = 0
    while history_tokens + len(current) + 2 > capacity:
        history_tokens -= len(retained[first]["tokens"])
        first += 1
    active = retained[first:]
    room = min(len(inherited), capacity - history_tokens - len(current) - 2)
    prefix = inherited[-room:] if room else ()
    prompt = [tokenizer.bos_id, *prefix, *(token for row in active for token in row["tokens"]), *current]
    return active, prompt, capacity - len(prompt)


def infer_side_turn(brain, retained, turn_id, text, cancelled, *, allowed_reads=(), observation=None, inherited_remaining=None):
    """Only the native decoder is executed; no ordinary chat/learning path."""
    import torch
    from .parameter_diagnostics import native_parameter_read_only
    require_side_owner(brain.brain_id)
    if not isinstance(turn_id, str) or not TURN_ID.fullmatch(turn_id):
        raise ValueError("invalid side chat turn identity")
    if any(row.get("id") == turn_id for row in retained if isinstance(row, dict)):
        raise ValueError("side chat turn already exists")
    tokenizer, capacity = brain.tokenizer, int(brain.config.max_seq_len)
    with brain.resource_policy.reserve_ram(65536 + 64 * capacity, "temporary side chat token state"):
        parent = brain.recent_token_context
        remaining = len(parent) if inherited_remaining is None else inherited_remaining
        if type(remaining) is not int or not 0 <= remaining <= len(parent):
            raise ValueError("The side chat inherited context does not match its copied checkpoint.")
        inherited = parent[-remaining:] if remaining else ()
        active, prompt, _ = plan_turn(tokenizer, retained, text, capacity, inherited=inherited)
        literal_count = len(tokenizer.encode(text))
        prefill_input_count = literal_count
        # Instructions and read results are transient input for this one
        # generation. They are not encoded as caller words in the retained turn.
        instruction = ""
        if observation is not None:
            if not isinstance(observation, str) or len(observation.encode("utf-8")) > 8192:
                raise ValueError("The side chat read result exceeds its transfer envelope.")
            instruction = "\n[Read-only result: " + observation + "] Answer from this result."
        elif allowed_reads:
            if type(allowed_reads) is not list or any(value not in ("system.time", "utility.calculate") for value in allowed_reads):
                raise ValueError("Unsupported side chat read-only capability.")
            routes = (["@side-time for the current local time"] if "system.time" in allowed_reads else []) + (
                ["@side-calc followed by a formula for arithmetic"] if "utility.calculate" in allowed_reads else [])
            instruction = "\n[If a read-only tool is needed, emit only " + " or ".join(routes) + ". Otherwise answer normally.]"
        if instruction:
            extra = tokenizer.encode(instruction)
            if observation is not None or len(extra) + 8 < capacity:
                try:
                    active, prompt, _ = plan_turn(tokenizer, retained, text + instruction, capacity, inherited=inherited)
                    prefill_input_count = literal_count + len(extra)
                except ValueError:
                    if observation is not None:
                        raise ValueError("The side chat read result cannot fit this context without truncation.")
        if cancelled():
            raise InterruptedError("side chat send stopped")
        prompt_tensor = torch.tensor([prompt], dtype=torch.long, device=brain.device)
        seed = int.from_bytes(hashlib.sha256((brain.brain_id + "\0" + turn_id).encode()).digest()[:4], "big")
        training = brain.decoder.training
        try:
            brain.decoder.eval()
            with torch.no_grad(), native_parameter_read_only():
                cue = brain._idea_model_vector(brain.memory.vector_for_text(text))
                output, _ = brain.decoder.generate(prompt_tensor, memory_bias=cue,
                    temperature=brain.config.temperature, top_k=brain.config.top_k,
                    max_new_tokens=capacity - literal_count - 3, seed=seed, cancelled=cancelled)
        finally:
            brain.decoder.train(training)
        if cancelled():
            raise InterruptedError("side chat send stopped")
        reply = tokenizer.decode(output[0, len(prompt):].detach().cpu().tolist()).strip()
        row = finished_turn(tokenizer, turn_id, text, reply)
        # The actual visible form may add a role boundary or a UTF-8
        # replacement byte. Refuse loss rather than shorten the new turn.
        if len(row["tokens"]) > capacity:
            raise ValueError("The completed side chat turn cannot fit without truncation.")
        previous_side_size = sum(len(item["tokens"]) for item in active)
        inherited_in_prompt = len(prompt) - previous_side_size - prefill_input_count - 3
        # The decoder can slide during generation. Never resurrect tokens that
        # left that window, even if transient tool text no longer occupies it.
        slid = max(0, int(output.shape[1]) - capacity - 1)
        still_inherited = max(0, inherited_in_prompt - slid)
        slid_side = max(0, slid - inherited_in_prompt - 1)
        size = previous_side_size + len(row["tokens"])
        first = 0
        while first < len(active) and (size > capacity or slid_side > 0):
            count = len(active[first]["tokens"])
            size -= count
            slid_side -= count
            first += 1
        return {"text": reply, "retained": [*active[first:], row],
            "inheritedRemaining": min(still_inherited, capacity - size)}


def seal_side_chat(brain, rows, retained, cancelled):
    """User-approved merge only: install actual context and disjoint old evidence."""
    require_side_owner(brain.brain_id)
    tokenizer, capacity = brain.tokenizer, int(brain.config.max_seq_len)
    _owned_rows(tokenizer, retained, capacity)
    if type(rows) is not list:
        raise ValueError("side chat merge requires its exact turn archive")
    retained_by_id = {row["id"]: row for row in retained}
    canonical = {}
    for row in rows:
        if type(row) is not dict or set(row) != {"id", "input", "output"} or row["id"] in canonical:
            raise ValueError("side chat archive has invalid or duplicate turns")
        canonical[row["id"]] = finished_turn(tokenizer, row["id"], row["input"], row["output"])
    if any(canonical.get(identifier) != row for identifier, row in retained_by_id.items()):
        raise ValueError("retained side chat context differs from its actual archive")
    received = json.dumps([rows, retained], ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(received).hexdigest()
    if getattr(brain, "side_chat_merge_sha256", None) == digest:
        return {"sealed": True, "sha256": digest}
    status = getattr(brain, "_side_chat_merge_seal", None)
    if status:
        if status == ("committed", digest):
            return {"sealed": True, "sha256": digest}
        raise RuntimeError("Side chat merge staging was interrupted; reload its untouched temporary checkpoint before retrying.")
    brain._side_chat_merge_seal = ("preparing", digest)
    tokens = [token for row in retained for token in row["tokens"]]
    spans = [{"tokenCount": len(row["tokens"]), "afterimageId": "side:" + brain.brain_id + ":" + row["id"],
        "retainUntilCapacity": True} for row in retained]
    activity = RecentTokenActivity(spans)
    ultra = "_ultra_native_registry_domain" in getattr(brain.decoder, "__dict__", {})
    # This is the first and only path that learns from an archived side turn.
    # No visible prompt or conversation message is manufactured on the parent.
    for row in rows:
        if cancelled():
            raise InterruptedError("side chat merge staging was stopped")
        if row["id"] in retained_by_id:
            continue
        for role in ("input", "output"):
            if row[role]:
                brain.learn_experience(row[role], kind="experience", source="side-chat-merge",
                    source_label=brain.brain_id + ":" + row["id"] + ":" + role, steps=0)
    if ultra:
        from .ultra_working_continuation import working_owner, source_token_id
        owner = working_owner(brain)
        references = [(span["afterimageId"], tuple((token, source_token_id(span["afterimageId"],
            "side-chat-token", offset, token)) for offset, token in enumerate(row["tokens"])))
            for span, row in zip(spans, retained)]
        owner.replace_recent(references, _brain_publication=(brain, tokens, activity, {}, None))
    else:
        brain.recent_token_context, brain.recent_token_activity = tokens, activity
    brain._sync_recent_dialogue_counts()
    brain.side_chat_merge_sha256 = digest
    try:
        brain.save()
    except BaseException:
        brain.side_chat_merge_sha256 = None
        raise
    brain._side_chat_merge_seal = ("committed", digest)
    return {"sealed": True, "sha256": digest}
