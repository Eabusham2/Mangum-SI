"""Baseline-bracketed calibration for existing exact native-operation trials.

The A/B/A controls and rotated trial order are inspired by Smart AI Studio's
``core/speed_tuning.py``. This is an independent implementation using Omni's
authenticated operation receipts, not an imported inference/tuning runtime.
No probing, model work, RNG use or I/O occurs here.
"""
from __future__ import annotations


FORMAT = "omni-native-baseline-bracketed-calibration"


def calibration_rounds(candidates, current_candidate, samples, *, preferred_plan_sha=None):
    """Yield excluded warmup, then rotated A/B/A controls for each round.

    One baseline can close the preceding trial and open the next. Indices stay
    tied to the original admitted candidate pool; the current path runs first
    even when a mixed pool enumerates it elsewhere. Candidate pools can be
    streaming/reiterable, so no list of mixed schedules is retained. Extra
    controls are admitted by ``reservation_samples``.
    """
    if type(samples) is not int or samples < 2:
        raise ValueError("calibration needs at least two measured rounds")
    count, base, matches, preferred = len(candidates), None, 0, None
    for index, candidate in enumerate(candidates):
        if candidate == current_candidate:
            base, matches = (index, candidate), matches + 1
        elif candidate["planSha256"] == preferred_plan_sha:
            preferred = index
    if matches != 1:
        raise ValueError("calibration needs exactly one current path")

    def alternatives(offset):
        # Reiterate the admitted pool rather than materializing all mixed plans.
        # Offset zero has no leading tail to replay. In particular the
        # warmup/current-first round and every two-device round must not
        # rescan the entire admitted pool to yield an empty rotation.
        for tail in ((True,) if offset == 0 else (True, False)):
            ordinal = 0
            def admitted_order():
                if preferred is not None:
                    for index, candidate in enumerate(candidates):
                        if index == preferred:
                            yield index, candidate
                            break
                for index, candidate in enumerate(candidates):
                    if index != base[0] and index != preferred: yield index, candidate
            for index, candidate in admitted_order():
                if (ordinal >= offset) == tail:
                    yield index, candidate
                ordinal += 1
                if not tail and ordinal >= offset:
                    return  # The remaining pool was already yielded above.

    def entries(sample):
        def order():
            yield base
            for entry in alternatives(0 if sample < 0 else sample % max(1, count - 1)):
                yield entry
                if sample >= 0:
                    yield base
        for position, (index, candidate) in enumerate(order()):
            yield index, candidate, {"format": FORMAT, "version": 1,
                "round": sample, "position": position,
                "baselinePlanSha256": current_candidate["planSha256"]}

    yield -1, entries(-1)
    for sample in range(samples):
        yield sample, entries(sample)


def reservation_samples(samples):
    """Existing admission API reserves (samples+1)*candidates receipt slots.

    At most candidates + samples*(2*candidates-1) observations are emitted.
    Doubling measured rounds conservatively covers the additional controls.
    """
    if type(samples) is not int or samples < 2:
        raise ValueError("calibration needs at least two measured rounds")
    return samples * 2
