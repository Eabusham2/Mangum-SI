"""One real stdin/native-prefix/stdout refusal, never a restored model.

Main's OS inventory is explicitly synthetic in the calling Node fixture. This
child uses actual ResourcePolicy readings, a private actual SQLite ledger and
real PID reconciliation. Full constructors, implicit Load, decode and chat are
forbidden. The invalid executable fixture is metadata-authentic to Main only.
"""
from contextlib import ExitStack
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import sys
from unittest.mock import patch


def main():
    repository = Path(sys.argv[1]).resolve(strict=True)
    sys.path[:0] = [str(repository / "engine"), str(repository / "tests" / "engine")]
    fixture = importlib.import_module("test_chat_saved_origin_refusal")
    W, E, R, P, L = fixture.W, fixture.E, fixture.R, fixture.P, fixture.L
    request = json.loads(sys.stdin.readline())
    if request.get("method") != "resume_chat" or type(request.get("params")) is not dict:
        raise AssertionError("fixture accepts one actual resume_chat stdin request only")
    params, request_id = request["params"], request["id"]
    storage = Path(params["storagePath"]).resolve(strict=True)
    policy_root = storage.parent / "native-prefix-policy"
    ledger = L.SharedResourceLedger(policy_root / "quota.sqlite3")
    policy = P.ResourcePolicy(policy_root, shared_resource_owner_id=params["brainId"],
        shared_storage_pool_bytes=P.MIB, shared_ledger=ledger,
        hardware_tier="ultra-workstation", include_accelerator_memory=False)
    worker, brain = fixture.native_prefix_worker(storage, policy,
        brain_id=params["brainId"], request_id=request_id)
    codes = {W.Worker.resume_chat.__code__: "resume_chat", E.ExecutionCheckpointStore.current.__code__: "store_current",
        R.SavedOriginRefusalAttempt.read_metadata.__code__: "owned_metadata_read"}
    calls = {name: 0 for name in codes.values()}
    def profile(frame, event, _argument):
        if event == "call" and frame.f_code in codes: calls[codes[frame.f_code]] += 1
    def tokens():
        with ledger._transaction() as db:
            return [list(row) for row in db.execute("SELECT token,bytes,pid FROM leases WHERE kind='ram' ORDER BY token")]
    with ExitStack() as guards:
        for owner in (W.AdaptiveBrain, W.Worker, importlib.import_module("omni_core.model").OmniDecoder):
            guards.enter_context(patch.object(owner, "__init__", side_effect=AssertionError("full constructor forbidden")))
        guards.enter_context(patch.object(W.Worker, "_get", side_effect=AssertionError("implicit Load forbidden")))
        guards.enter_context(patch.object(W.Worker, "_chat", side_effect=AssertionError("source/finisher work forbidden")))
        guards.enter_context(patch.object(E.ExecutionCheckpointStore, "restore", side_effect=AssertionError("decode forbidden")))
        unrelated = policy.reserve_ram(1024, "unrelated native prefix fixture reservation")
        before = tokens()
        try:
            sys.setprofile(profile)
            try:
                worker.resume_chat(params, request_id)
            except W.RpcFault as error:
                if error.code != -32026: raise
                response = {"jsonrpc": "2.0", "id": request_id,
                    "error": {"code": error.code, "message": str(error), "data": error.data}}
                cause = {"type": type(error.__cause__).__name__, "message": str(error.__cause__)}
            else:
                raise AssertionError("invalid executable metadata must refuse before decode")
            finally:
                sys.setprofile(None)
            after = tokens()
            if before != after or R._SLOT in brain.__dict__:
                raise AssertionError("actual native metadata cleanup did not settle independently")
            if calls["resume_chat"] != 1 or calls["store_current"] != 1 or calls["owned_metadata_read"] < 1:
                raise AssertionError("actual native prefix was not executed exactly once: " + json.dumps({"calls": calls, "cause": cause}))
        finally:
            unrelated.release()
        if tokens(): raise AssertionError("native prefix fixture retained an unexpected RAM token")
        W.Worker._send(response)
    proof = {"boundary": "actual Python child/Worker normal prefix/Store.current/metadata lease/sender; no decoder, source restore or finisher",
        "pid": os.getpid(), "calls": calls, "cause": cause,
        "nativeReadings": "actual ResourcePolicy default readings; real PID reconciliation",
        "unrelatedNativeRamBefore": before, "unrelatedNativeRamAfter": after,
        "nativeRamRowsAtEnd": 0, "sourceAttemptSlotCleared": R._SLOT not in brain.__dict__,
        "maxRssBytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "actualHandlerOrigin": str(Path(W.Worker.resume_chat.__code__.co_filename).resolve()),
        "actualSenderOrigin": str(Path(W.Worker._send.__code__.co_filename).resolve()),
        "selectedParentSha256": hashlib.sha256((storage / "engine" / "brain.json").read_bytes()).hexdigest()}
    print("OMNI_SAVED_ORIGIN_PREFIX_PROOF:" + json.dumps(proof, sort_keys=True), file=sys.stderr, flush=True)
    if sys.stdin.read().strip(): raise AssertionError("fixture accepts no second native request")


if __name__ == "__main__": main()
