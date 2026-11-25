"""Exact recent dialogue as a participant in a reviewed native fork overlay."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json

from .recent_token_activity import RecentTokenActivity


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _tokenizer_signature(brain):
    tokenizer = brain.tokenizer
    return tuple(getattr(tokenizer, key) for key in (
        "vocab_size", "pad_id", "bos_id", "eos_id", "byte_offset", "human_id", "brain_id"))


def _snapshot(brain):
    tokens = list(brain.recent_token_context)
    activity = brain._recent_token_activity().metadata(tokens)
    vocab = brain.tokenizer.vocab_size
    if any(type(token) is not int or not 0 <= token < vocab for token in tokens):
        raise ValueError("native merge context has a token outside its tokenizer")
    ultra = "_ultra_native_registry_domain" in getattr(brain.decoder, "__dict__", {})
    references = None
    if ultra:
        from .ultra_working_continuation import working_owner
        owner = working_owner(brain, create=False)
        if owner is None and tokens:
            raise ValueError("Ultra merge context requires its exact retained source owner")
        if owner is not None:
            owner.recent_pairs(tokens, brain._recent_token_activity())
            references = owner.recent_spans
        else:
            references = ()
    return tokens, activity, references


def _rows(tokens, activity, references):
    offset = 0
    for index, span in enumerate(activity["spans"]):
        end = offset + span["tokenCount"]
        yield span, tokens[offset:end], None if references is None else references[index]
        offset = end


@dataclass(frozen=True)
class ContextOverlay:
    target_id: str
    target_snapshot: tuple
    tokens: list
    spans: list
    references: object
    public: dict


@contextmanager
def review_context_overlay(target, source):
    if _tokenizer_signature(target) != _tokenizer_signature(source):
        raise ValueError("retained context merge requires the same native tokenizer")
    # Buy the sidecar snapshot and its private preview/validation scratch before
    # copying token blocks, including Ultra's source-position references.
    count = len(target.recent_token_context) + len(source.recent_token_context)
    with target.resource_policy.reserve_ram(64 * 1024 + 768 * count, "review native retained context merge"):
        old = _snapshot(target)
        incoming = _snapshot(source)
        if incoming[0] and (old[2] is None) != (incoming[2] is None):
            raise ValueError("retained context merge requires compatible native source-reference layouts")
        tokens, spans = list(old[0]), [dict(span) for span in old[1]["spans"]]
        refs = None if old[2] is None else list(old[2])
        known = {}
        for span, row, _refs in _rows(*old):
            key = span["afterimageId"]
            if key:
                if key in known: raise ValueError("target context has a duplicate native source identity")
                known[key] = row
        duplicates = 0
        for span, row, refs_row in _rows(*incoming):
            key = span["afterimageId"]
            if not key:
                raise ValueError("retained source token span has no exact source identity; text matching is not a merge proof")
            if key in known:
                if known[key] != row:
                    raise ValueError("a shared native context source has changed token coverage")
                duplicates += len(row)
                continue
            known[key] = row
            tokens.extend(row)
            spans.append({**span, "retainUntilCapacity": True})
            if refs is not None:
                refs.append(refs_row)
        if len(tokens) > int(target.config.max_seq_len):
            raise ValueError("Retained context exceeds the parent's current context capacity. Increase the allocation before merging; neither context was dropped.")
        yield ContextOverlay(target.brain_id, old, tokens, spans, None if refs is None else tuple(refs),
            {"version": 1, "sourceSha256": _digest(incoming), "targetSha256": _digest(old),
             "sourceTokens": len(incoming[0]), "targetTokens": len(old[0]),
             "duplicateTokens": duplicates, "addedTokens": len(tokens) - len(old[0])})


@contextmanager
def publish_context_overlay(target, review):
    """Publish into the caller's existing native save, never a second save."""
    if review is None:
        yield
        return
    if target.brain_id != review.target_id or _snapshot(target) != review.target_snapshot:
        raise ValueError("retained context changed after its reviewed preview")
    if not review.public["addedTokens"]:
        yield
        return
    previous_tokens, previous_activity = target.recent_token_context, target.recent_token_activity
    previous_context = dict(target.current_context)
    owner = None
    if review.references is not None:
        from .ultra_working_continuation import working_owner
        owner = working_owner(target)
        previous_refs, completed = owner.recent_spans, owner._completed
    activity = RecentTokenActivity(review.spans)
    if owner is not None:
        owner.replace_recent(review.references, _brain_publication=(target, review.tokens, activity, {}, None))
    else:
        target.recent_token_context, target.recent_token_activity = review.tokens, activity
    try:
        target._sync_recent_dialogue_counts()
        yield
    except BaseException:
        if owner is not None:
            owner.replace_recent(previous_refs, _brain_publication=(target, previous_tokens, previous_activity, {}, completed))
        else:
            target.recent_token_context, target.recent_token_activity = previous_tokens, previous_activity
        target.current_context = previous_context
        raise


def bind_overlay_review(preview, context):
    digest = _digest({"format": "omni-reviewed-overlay-with-retained-context", "version": 1,
                      "overlayDigest": preview["digest"], "retainedContext": context.public})
    return {**preview, "digest": digest, "retainedContext": context.public}
