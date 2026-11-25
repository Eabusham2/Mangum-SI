"""Source-authenticated neural cues for the existing resumable replay job.

The job's UTF-8 causal-target cursor, optimizer transaction and atomic source
commit stay authoritative. Ultra adds its actual retained contextual neural
state; it does not replace source targets with generated text or duplicate
training content. Structured traversal changes episode order, never byte order
inside a causal language example or the original event ledger.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

from .ultra_contextual_episodes import validate_episode_metadata
from .ultra_substrate import UltraNeuralSubstrate


FORMAT = "omni-ultra-neural-replay-source"
VERSION = 1
FIELDS = {"format", "version", "assemblyId", "sourceRef", "sourceDigest", "contextId", "sequence"}
WAVE_FORMAT = "omni-ultra-episode-replay-wave"


def validate_wave(value):
    if value is None:
        return None
    if (type(value) is not dict or set(value) != {"format", "version", "wave", "direction", "remainingJobIds"}
            or value["format"] != WAVE_FORMAT or type(value["version"]) is not int or value["version"] != 1
            or type(value["wave"]) is not int or not 1 <= value["wave"] <= (1 << 53) - 1
            or value["direction"] not in {"forward-episodes", "reverse-episodes"}
            or type(value["remainingJobIds"]) is not list):
        raise ValueError("Ultra structured replay wave is invalid")
    ids = value["remainingJobIds"]
    if any(type(key) is not str or len(key) != 64 or any(c not in "0123456789abcdef" for c in key) for key in ids):
        raise ValueError("Ultra structured replay wave has an invalid source job identity")
    if len(set(ids)) != len(ids):
        raise ValueError("Ultra structured replay wave repeats an episode job")
    return {**value, "remainingJobIds": list(ids)}


def validate_reference(value):
    if not isinstance(value, Mapping) or set(value) != FIELDS:
        raise ValueError("Ultra replay requires its complete typed episode reference")
    result = dict(value)
    if result["format"] != FORMAT or type(result["version"]) is not int or result["version"] != VERSION:
        raise ValueError("Ultra replay source format differs")
    for key in ("assemblyId", "sourceRef", "contextId"):
        if type(result[key]) is not str or not result[key] or len(result[key].encode()) > 4096:
            raise ValueError("Ultra replay source identifier is invalid")
    digest = result["sourceDigest"]
    if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Ultra replay source digest is invalid")
    if type(result["sequence"]) is not int or not 0 <= result["sequence"] <= (1 << 53) - 1:
        raise ValueError("Ultra replay source ordinal is invalid")
    return result


def _memory(brain):
    if getattr(brain.config, "hardware_tier", None) != "ultra-workstation" or type(brain.memory) is not UltraNeuralSubstrate:
        raise ValueError("Ultra neural replay requires this brain's actual native memory")
    return brain.memory


def bind_job(brain, job, admission):
    memory = _memory(brain)
    with memory._phase():
        record = memory.assembly_by_id.get(admission["assemblyId"])
        metadata = validate_episode_metadata(record.get("ultra_episode") if record is not None else None)
        if metadata["sourceRef"] != "message:" + job["humanMessageId"]:
            raise ValueError("Ultra slow job cannot bind another episode's source")
        reference = validate_reference(dict(format=FORMAT, version=VERSION, assemblyId=record["id"],
            **{key: metadata[key] for key in ("sourceRef", "sourceDigest", "contextId", "sequence")}))
        if job.get("ultraEpisode") is not None and validate_reference(job["ultraEpisode"]) != reference:
            raise ValueError("Ultra slow job episode binding cannot be overwritten")
        job["ultraEpisode"] = reference
        return reference


def _verified_metadata(brain, record):
    memory = _memory(brain)
    reference = validate_reference(record.get("ultraEpisode"))
    assembly = memory.assembly_by_id.get(reference["assemblyId"])
    metadata = validate_episode_metadata(assembly.get("ultra_episode") if assembly is not None else None)
    if (any(reference[key] != metadata[key] for key in ("sourceRef", "sourceDigest", "contextId", "sequence"))
            or metadata["sourceRef"] != "message:" + record["humanMessageId"]):
        raise ValueError("Ultra replay's retained source/context/ordinal changed")
    source = brain.conversation.entry_reference("message", record["humanMessageId"])
    message = brain.conversation.payload_by_id("message", record["humanMessageId"], learning=True)
    from .native_audio_chat import observed_input_sha256
    if (source is None or source["sourceRef"] != metadata["sourceRef"]
            or source["sourceDigest"] != metadata["sourceDigest"] or source["sequence"] != metadata["sequence"]
            or source["recordedAt"] != metadata["recordedAt"] or message is None
            or observed_input_sha256(message) != record["inputSha256"]):
        raise ValueError("Ultra neural replay lost its exact original source evidence")
    return reference, metadata


class UltraReplayCue:
    """One admitted decoded neural row, retained through the real slow step."""
    def __init__(self, brain, record):
        self.brain, self.memory, self.lease, self.cue = brain, _memory(brain), None, None
        self._closing = False
        with self.memory._phase():
            self.reference, self.metadata = _verified_metadata(brain, record)
            self.lease = self.memory._internal_resources.acquire(16384 + 64 * self.memory.space.dimensions,
                "Ultra retained neural consolidation cue")
            try:
                self.cue = self.memory.assembly_vectors[self.reference["assemblyId"]].detach().cpu().float().clone()
            except BaseException:
                self.close()
                raise

    def description(self):
        return {"format": "omni-ultra-contextual-neural-consolidation", "version": 1,
            "source": dict(self.reference), "sourceTargets": "original-authenticated-causal-bytes",
            "neuralCue": "retained-packed-contextual-assembly", "sourceTextCopied": False}

    def close(self):
        if self._closing:
            raise RuntimeError("Ultra replay cue cleanup cannot reenter")
        if self.lease is None:
            return
        self._closing = True
        try:
            self.lease.release()
            self.lease, self.cue = None, None
        except BaseException as error:
            error.retirement_owner = self
            pending = self.brain.__dict__.setdefault("_ultra_replay_cleanup", [])
            if not any(owner is self for owner in pending):
                pending.append(self)
            raise
        finally:
            self._closing = False


def retry_cleanup(brain):
    pending = brain.__dict__.get("_ultra_replay_cleanup", [])
    while pending:
        pending[0].close()
        pending.pop(0)


def select_job(brain, candidates, *, explicit=False):
    """Use real episode order and measured retention/interference signals.

    One source window per captured wave prevents a long experience or newly
    arriving jobs from starving older pending sources. Interference-led waves
    traverse episodes backwards; novelty-led waves traverse forwards. Neither
    traversal alters stored ordinals/times or reverses token targets. Internal
    replay never waits out original wall-clock gaps.
    """
    memory = _memory(brain)
    if not candidates:
        raise ValueError("Ultra replay cannot select an empty source sequence")
    reservation = None
    with memory._phase():
        reservation = memory._internal_resources.acquire(4096 + len(candidates) * 32768,
            "Ultra structured episode replay cursor selection")
        try:
            rows = [(record, *_verified_metadata(brain, record)) for record in candidates]
            from .online_replay import validate_replay_cursor
            by_id = {row[0]["jobId"]: row for row in rows}
            if len(by_id) != len(rows):
                raise ValueError("Ultra replay candidates repeat a source job")
            def signal(record, key):
                value = record.get(key, 0.)
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or value < 0 or key != "priority" and value > 1):
                    raise ValueError("Ultra replay needs finite observed retention signals")
                return float(value)
            interference = sum(signal(row[0], "interference") for row in rows)
            novelty = sum(signal(row[0], "novelty") for row in rows)
            reverse = interference > novelty
            previous = validate_wave(brain.__dict__.get("ultra_replay_wave"))
            wave = previous
            remaining = [key for key in (wave["remainingJobIds"] if wave is not None else ()) if key in by_id]
            if explicit:
                selected = rows[0]
                next_wave = previous
                direction = "explicit-source"
            else:
                if not remaining:
                    ordered = sorted(rows, key=lambda row: (row[2]["sequence"], row[2]["streamId"],
                        -signal(row[0], "priority"), row[0]["jobId"]), reverse=reverse)
                    wave = validate_wave(dict(format=WAVE_FORMAT, version=1,
                        wave=(previous["wave"] if previous is not None else 0) + 1,
                        direction="reverse-episodes" if reverse else "forward-episodes",
                        remainingJobIds=[row[0]["jobId"] for row in ordered]))
                    remaining = wave["remainingJobIds"]
                selected = by_id[remaining[0]]
                direction = wave["direction"]
                next_wave = {**wave, "remainingJobIds": remaining[1:]}
            active = validate_replay_cursor(selected[0].get("replayCursor"))["phase"] != "bos"
            return selected[0], {"direction": direction,
                "sourceSequence": selected[2]["sequence"], "sourceRecordedAt": selected[2]["recordedAt"],
                "byteTargetsReversed": False, "originalEventOrderRewritten": False,
                "waitsForRecordedWallTime": False, "resumedCausalWindow": active}, next_wave
        finally:
            if reservation is not None:
                memory._retired.append(reservation)
                memory._cleanup(committed=False)
