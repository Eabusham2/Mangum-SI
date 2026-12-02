"""Connected Mini's owned regional cue for a typed native audio Chat turn."""
from hashlib import sha256
from uuid import uuid4

from .mini_connected_sensory_windows import mini_sensory_window_binding


AUDIO_KIND = "audio-conversation"
AUDIO_SOURCE = "conversation-audio"
AUDIO_IMPORTANCE = .7


def audio_fingerprint(input_sha256):
    return "native-audio:" + input_sha256


def audio_assembly_id(input_sha256):
    fingerprint = sha256(("sensory:" + AUDIO_KIND + ":" + audio_fingerprint(input_sha256)).encode("ascii")).hexdigest()
    return sha256(("assembly:" + fingerprint).encode("ascii")).hexdigest()[:24]


def mini_audio_window_binding(brain):
    return mini_sensory_window_binding(brain, "audio", "native-audio-window:")


def retained_mini_chat_audio(brain, accepted, receipt):
    local = audio_assembly_id(accepted["inputSha256"])
    expected = [{"regionId": scope, "assemblyId": f"{scope}/{local}"} for scope in brain._mini_connected_cortex.region_ids]
    if (receipt["assemblyId"] != local or accepted.get("miniRegionalAdmissions") != expected
            or accepted.get("attentionEpoch") != brain._attention_epoch()):
        raise ValueError("Connected Mini audio retry has lost its original regional or attention receipt")
    from .unlearning_fence import reject_source
    reject_source(brain, hashes=(accepted["inputSha256"], receipt["sourceSha256"]), turn_ids=(accepted["turnId"],))
    return brain.memory._accepted_chat_audio_cue(expected, accepted["inputSha256"])


def admit_mini_connected_audio_input(brain, turn_id, identity, cue, decoded, prior, *, cancel_check):
    # Codec IO has already proved the whole immutable source. No transcript,
    # fallback text episode, supervised text replay or second tool effect.
    from .brain import _iso_now
    from .native_audio_chat import audio_preview_experience, validate_native_audio_receipt
    from .unlearning_fence import reject_source

    mount = brain._mini_connected_mount
    worker = mount.request.worker
    digest = identity["inputSha256"]
    source_hashes = (digest, identity["attachment"]["contentSha256"])
    operation = sha256((brain.brain_id + "\0" + turn_id + "\0accepted-input-v1").encode()).hexdigest()
    mount.require_checkpoint_authority(worker, brain, operation)
    reject_source(brain, hashes=source_hashes, turn_ids=(turn_id,))

    def stopped():
        return worker._cooperative_cancel.is_set() or (cancel_check is not None and cancel_check())

    def publication_cancelled():
        if stopped():
            return True
        reject_source(brain, hashes=source_hashes, turn_ids=(turn_id,))
        return False

    def preview(accepted, vector, *, previous):
        hits = ()
        recalled = vector
        if brain.config.vector_symbolic_memory:
            recalled, hits = brain.memory.recall_vector(vector, workspace_slots=brain.config.working_memory_slots,
                record_activity=False, cancelled=stopped)
        value = audio_preview_experience(brain, vector, hits,
            assembly_id=accepted["miniRegionalAdmissions"][0]["assemblyId"],
            settling={"afterimageId": "", **({"previouslyAdmittedInput": True} if previous else {})})
        value["connectedReplyInputs"] = vector, recalled, hits, dict(brain.memory._last_recall_audit)
        return value

    if stopped():
        raise InterruptedError("Connected Mini audio stopped before accepting input")
    if prior is not None:
        return prior, brain.conversation.payload_by_id("message", prior["humanMessageId"]), preview(prior, cue, previous=True)
    local = audio_assembly_id(digest)
    audio_receipt = validate_native_audio_receipt({"input": identity, "assemblyId": local, **decoded}, input_sha256=digest)
    window = brain.config.audio_samples
    if (audio_receipt["modelSampleRate"] != 16000
            or audio_receipt["decodedWindows"] != (audio_receipt["modelSamples"] + window - 1) // window):
        raise ValueError("Connected Mini audio did not account for each exact native sample window")
    try:
        learned = brain.memory._learn_admitted_chat_audio(cue, digest, cancelled=stopped)
        regions = [{"regionId": row["regionId"], "assemblyId": row["assembly_id"]} for row in learned]
        now, epoch = _iso_now(), brain._attention_epoch()
        human = {"id": uuid4().hex, "role": "human", "content": "", "created_at": now,
            "attention_epoch": epoch, "turn_id": turn_id, "input_accepted_before_reply": True,
            "native_audio_input": audio_receipt}
        accepted = {"turnId": turn_id, "inputSha256": digest, "humanMessageId": human["id"],
            "afterimageId": "", "createdAt": now, "attentionEpoch": epoch, "committed": True,
            "miniRegionalAdmissions": regions, "nativeAudioInput": audio_receipt}
        # Initial reply and exact input retry consume the same learned packed
        # regional associations. The raw encoder cannot run on retry.
        retained = retained_mini_chat_audio(brain, accepted, audio_receipt)
        experience = preview(accepted, retained, previous=False)
        experience.update(assemblies_created=len(regions), preview=False)
        if getattr(brain, "_mini_connected_regional_lifecycles", None):
            from .mini_connected_lifecycle_runtime import settle_regional_admissions

            settled = settle_regional_admissions(brain, learned, experience, source=AUDIO_SOURCE,
                importance=AUDIO_IMPORTANCE, sensory=True, cancelled=publication_cancelled)
            experience["memory_settling"]["regionalLifecyclesAdvanced"] = len(settled)
        brain.messages.append(human)
        brain.traces.append({"id": operation, "created_at": now, "attention_epoch": epoch,
            "kind": "chat-input-accepted", "inputAccepted": accepted})
        mount.commit_checkpoint(worker, brain, operation, cancelled=publication_cancelled)
        brain.accepted_chat_inputs = [accepted]
    except BaseException:
        mount.retiring = True  # Only the last exact selected Root may recover.
        raise
    return accepted, human, experience
