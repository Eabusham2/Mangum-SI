import importlib


def test_only_plain_root_selected_connected_cache_can_request_resume_device_review():
    module = importlib.import_module("omni_core.mini_connected_cached_acceleration")
    assert hasattr(module, "connected_mini_resume_manifest_eligible"), "no Connected Resume device eligibility boundary"
    eligible = module.connected_mini_resume_manifest_eligible

    def record(**fields):
        return {"kind": "map", "entries": [[key, value] for key, value in fields.items()]}

    def manifest(**activity):
        return {"version": 2, "phase": "single-pass", "status": "suspended", "backend": "cpu",
            "binding": {"connectedMiniSourceSha256": "a" * 64},
            "frontier": {"phase": "native-text-token-boundary", "sampledTokens": 2, "exactSupportedResume": True},
            "worker": {"actions": [], "inbox": {"expected": {}, "receipts": {}, "seen": [], "awaiting": [], "pending": []}},
            "payload": record(cursor={"kind": "generation", "fields": record(
                cache={"kind": "connected-cache"}, window_start=0, options=record(use_cache=True))},
                continuation=record(format="omni-visible-chat-continuation", version=1, phase="single-pass",
                    activity=record(cue={}, decisionIndex=0, **activity)))}

    saved = manifest()
    assert eligible(saved)
    assert not eligible(manifest(nativeEffectDirective={}))
    assert not eligible({**saved, "phase": "selected-replay"})
    saved["worker"]["inbox"]["pending"].append({"actionId": "owned"})
    assert not eligible(saved)
