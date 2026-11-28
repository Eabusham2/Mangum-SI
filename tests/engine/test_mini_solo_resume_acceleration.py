from copy import deepcopy
from importlib.util import find_spec


def _mapping(**values):
    return {"kind": "map", "entries": [[key, value] for key, value in values.items()]}


def test_only_effect_free_saved_text_is_eligible_for_a_resume_device_review():
    assert find_spec("omni_core.mini_solo_resume_acceleration") is not None, "no exact Solo Resume eligibility boundary"
    from omni_core.mini_solo_resume_acceleration import solo_mini_resume_manifest_eligible

    cache = {"kind": "decoder-cache", "fields": _mapping()}
    cursor = {"kind": "generation", "fields": _mapping(cache=cache, options=_mapping(use_cache=True),
        window_start=0, pending_activity=None, resumed_conditioning=None, exact_context_tokens=None,
        exact_context_proof=None)}
    continuation = _mapping(format="omni-visible-chat-continuation", version=1, phase="single-pass",
        activity=_mapping(cue={"kind": "tensor", "file": "t-0.safetensors"}, decisionIndex=1))
    saved = {"version": 2, "phase": "single-pass", "backend": "cpu", "status": "suspended",
        "binding": {"miniSource": {}}, "frontier": {"phase": "native-text-token-boundary", "sampledTokens": 2},
        "worker": {"actions": [], "inbox": {"expected": {}, "seen": [], "awaiting": [], "pending": [], "receipts": {}}},
        "payload": _mapping(cursor=cursor, continuation=continuation)}

    assert solo_mini_resume_manifest_eligible(saved)
    assert not solo_mini_resume_manifest_eligible({**saved, "phase": "selected-replay"})
    effect = deepcopy(saved)
    effect["payload"]["entries"][1][1]["entries"][-1][1]["entries"].append(["pendingPonder", 1])
    assert not solo_mini_resume_manifest_eligible(effect)
    pending = deepcopy(saved)
    pending["worker"]["inbox"]["pending"].append({"actionId": "retained"})
    assert not solo_mini_resume_manifest_eligible(pending)
    assert not solo_mini_resume_manifest_eligible({**saved, "binding": {"miniSource": {}, "trustedBackendExtensionsSha256": "a"}})
