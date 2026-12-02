"""Custody for a standalone text replay job's non-executable dialogue pin."""
import re

from .mini_connected_layout import is_mini_connected_digest, is_mini_connected_id


_EPISODE = re.compile(r"[a-f0-9]{32}\Z")
PIN_STATE = "afterimagePinState"


def _episode(job):
    episode = job.get("afterimageId")
    if episode == "":
        return None
    if (type(episode) is not str or _EPISODE.fullmatch(episode) is None
            or job.get("evidenceRole") not in {"human", "brain", "mcp-app"}
            or (job["evidenceRole"] == "mcp-app") != ("inputProvenance" in job)):
        raise ValueError("Connected Mini replay pin needs a witnessed original solo text afterimage")
    return episode


def require_solo_replay_afterimage(root, job):
    """Check the original current Root; the merge still verifies its exact tensors and ledger."""
    episode = _episode(job)
    if episode is None:
        return
    from .mini_connected_inherited_replay import checked_mini_replay_app_source

    provenance = checked_mini_replay_app_source(job)
    counters, boundary = root.get("memory_lifecycle"), root.get("fresh_attention_boundary")
    items = counters.get("afterimageItems") if type(counters) is dict else None
    ring = root.get("recent_token_activity")
    spans = ring.get("spans") if type(ring) is dict else None
    accepted = root.get("accepted_chat_inputs")
    epoch = 0 if boundary is None else boundary.get("epoch") if type(boundary) is dict else None
    if (type(epoch) is not int or epoch < 0 or type(accepted) is not list or type(items) is not list or type(spans) is not list
            or PIN_STATE in job):
        raise ValueError("Mixed Mini replay pin needs its exact selected original lifecycle and dialogue")
    matches = sum(type(item) is dict and item.get("id") == episode for item in items)
    spans_match = any(type(span) is dict and span.get("afterimageId") == episode and "lifecycleScope" not in span for span in spans)
    self_replay = job["evidenceRole"] == "brain"
    if matches > 1 or (spans_match and not matches) or (matches and not spans_match and not self_replay):
        raise ValueError("Mixed Mini replay pin has only one of its original lifecycle or dialogue bindings")
    if self_replay:
        # Own speech is settled independently, but the chat ring normally
        # links the human settlement, not the separate reply episode. Keep
        # the original reply's ID without inventing a new dialogue link.
        completed = root.get("completed_chat_turns")
        if type(completed) is not list or sum(type(receipt) is dict
                and type(receipt.get("turnId")) is str and receipt["turnId"] + ":self" == job["turnId"]
                and receipt.get("brainMessageId") == job["humanMessageId"] for receipt in completed) != 1:
            raise ValueError("Mixed Mini self replay pin needs its exact committed original reply")
        # The original selected ledger and reply bytes are checked by the
        # source-job verifier before the merge may publish this indication.
        return "active" if spans_match else "inactive"
    identity = ("turnId", "inputSha256", "humanMessageId")
    if sum(type(receipt) is dict and all(receipt.get(key) == job[key] for key in identity)
            and receipt.get("afterimageId") == episode and receipt.get("slowJobId") == job["jobId"]
            and receipt.get("committed") is True and type(receipt.get("attentionEpoch")) is int
            and 0 <= receipt["attentionEpoch"] <= epoch and (not matches or receipt["attentionEpoch"] == epoch)
            and ("inputProvenance" in receipt) == (provenance is not None)
            and receipt.get("inputProvenance") == provenance and "nativeAudioInput" not in receipt
            for receipt in accepted) != 1:
        raise ValueError("Mixed Mini replay pin needs its own original committed text acceptance")
    # Inactivity is only a candidate until the full original lifecycle tensor
    # role and full ring have been authenticated by the source reader.
    return "active" if matches else "inactive"


def inherited_replay_afterimage_reference(job, descriptor):
    """Validate the original identity independently from its current activity."""
    episode = _episode(job)
    if PIN_STATE in job and (episode is None or job[PIN_STATE] != "inactive"):
        raise ValueError("Connected Mini replay carries an invalid inactive pin marker")
    if episode is None:
        return None
    origin = job.get("inheritedReplay")
    source = origin.get("sourceGraphId") if type(origin) is dict else None
    stamp = origin.get("sourceRootSha256") if type(origin) is dict else None
    if (not is_mini_connected_id(source) or not is_mini_connected_digest(stamp) or type(descriptor) is not dict
            or type(descriptor.get("regions")) is not list
            or any(row["sourceGraphId"] == source for row in descriptor.get("inheritedModalitySelectors", ()))
            or sum(row["sourceId"] == source and row["rootSha256"] == stamp and row["sourceFormatVersion"] == 8
                   for row in descriptor["regions"]) != 1):
        raise ValueError("Connected Mini replay pin cannot borrow another retained lifecycle owner")
    from .mini_connected_lifecycle_runtime import lifecycle_scope_id

    return lifecycle_scope_id(source, stamp), episode


def inherited_replay_afterimage_pin(job, descriptor):
    reference = inherited_replay_afterimage_reference(job, descriptor)
    # An inactive historical ID can never pin a current token span, even if
    # a future scope somehow reuses the same local episode identifier.
    return None if job.get(PIN_STATE) == "inactive" else reference
