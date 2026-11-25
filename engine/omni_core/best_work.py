"""Optional native inference search without rewards or candidate side effects.

Agreement and sampled likelihood are search signals, not calibrated truth.
The scheduler interleaves branch steps over one immutable native decoder;
it makes no claim of simultaneous accelerator batches.
"""
from __future__ import annotations

import ast
from functools import partial
import gc
import hashlib
import math
import re
import sys
import time
from dataclasses import dataclass
from types import BuiltinFunctionType
from typing import Callable

if __package__:
    from . import jsonl_span_runtime as _agreement_runtime
    from . import trusted_backend_extensions as _agreement_extensions
else:
    _agreement_runtime = _agreement_extensions = None


_AGREEMENT_RUNTIME = (_agreement_runtime is not None and sys.platform == "darwin" and sys.implementation.name == "cpython"
                      and sys.version_info[:3] == (3, 11, 9))
_AGREEMENT_PROFILE = _agreement_runtime.PROFILE if _agreement_runtime is not None else sys.getprofile
_AGREEMENT_TRACE = _agreement_runtime.TRACE if _agreement_runtime is not None else sys.gettrace
_agreement_profile, _agreement_trace = partial(_AGREEMENT_PROFILE), partial(_AGREEMENT_TRACE)
_AGREEMENT_OBSERVERS = _agreement_extensions.ordinary_native_observers_qualified if _agreement_extensions is not None else None
_AGREEMENT_SHA = hashlib.sha256
_AGREEMENT_TYPE, _AGREEMENT_STR, _AGREEMENT_DICT = type, str, dict
_AGREEMENT_LEN, _AGREEMENT_ENUMERATE = len, enumerate


@dataclass(frozen=True)
class BranchSpec:
    index: int
    seed: int
    temperature: float
    ordinary: bool = False


def close_frozen_search_session(record, *, close_snapshot=None):
    """A captured row owns its cursor and its independent invocation snapshot."""
    failure = None
    cursor = record["cursor"]
    if cursor is not None:
        try: cursor.close()
        except BaseException as error: failure = error
        else: record["cursor"] = None
    snapshot = record.get("invocation")
    if snapshot is not None and close_snapshot is not None:
        try: close_snapshot(snapshot)
        except BaseException as error:
            if failure is None: failure = error
        else: record["invocation"] = None
    if failure is not None: raise failure


class BestWorkSearchPaused(Exception):
    """Joined search ownership transferred to the durable continuation owner."""
    def __init__(self, scheduler, branches, releases, *, close_frozen_snapshot=None):
        super().__init__("Best Work paused at its exact joined frontier")
        self.scheduler, self.branches, self.releases = scheduler, branches, list(releases)
        self._close_frozen_snapshot = close_frozen_snapshot
        self.progress_failure = None
    def take_releases(self):
        values, self.releases = self.releases, []
        return values
    def close(self):
        failure = None
        for row in self.branches:
            try: close_frozen_search_session(row["session"], close_snapshot=self._close_frozen_snapshot)
            except BaseException as error:
                if failure is None: failure = error
        if failure is not None: raise failure
        while self.releases:
            self.releases[-1]()
            self.releases.pop()


class _PausingBestWorkBranch:
    """Staged on the original branch/grant pair before requesting its freeze."""
    def __init__(self, session, close_snapshot):
        self.session, self.close_snapshot = session, close_snapshot
        self.payload = self.unreturned = None

    def close(self):
        failure = None
        if self.session is not None:
            try: self.session.close()
            except BaseException as error: failure = error
            else: self.session = None
        if self.payload is not None or self.unreturned is not None:
            try:
                record = self.unreturned if self.payload is None else self.payload["session"]
                close_frozen_search_session(record, close_snapshot=self.close_snapshot)
            except BaseException as error:
                if failure is None: failure = error
            else: self.payload = self.unreturned = None
        if failure is not None: raise failure


class BestWorkRetirement:
    """Keep each exact private session paired with its original grant."""
    def __init__(self):
        self._branches = []
        self._retiring = False

    @property
    def pending(self):
        return bool(self._branches)

    def hold(self, session, release):
        if self._retiring:
            raise RuntimeError("Best Work cannot add ownership during retirement")
        branch = [session, release]
        self._branches.append(branch)
        return branch

    def retire_branch(self, branch):
        """Retire just the superseded draft, without releasing live branches."""
        if self._retiring:
            raise RuntimeError("Best Work cannot recursively retire a private branch")
        index = next(index for index, owned in enumerate(self._branches) if owned is branch)
        self._retiring = True
        try:
            if branch[0] is not None:
                branch[0].close()
                branch[0] = None
            if branch[1] is not None:
                branch[1]()
                branch[1] = None
            del self._branches[index]
        finally:
            self._retiring = False

    def _releases_for_pause(self, frozen):
        releases = []
        for session, release in self._branches:
            if session is None or any(session is owner for owner in frozen):
                if release is not None:
                    releases.append(release)
            else:
                # No cursor represents this excluded branch's live session.
                # Preserve both sides in the existing callable handoff.
                pending = BestWorkRetirement()
                pending.hold(session, release)
                releases.append(pending.retry_cleanup)
        return releases

    def retry_cleanup(self):
        if self._retiring:
            raise RuntimeError("Best Work cannot recursively retire a private branch")
        self._retiring = True
        failure = None
        try:
            for index in range(len(self._branches) - 1, -1, -1):
                branch = self._branches[index]
                try:
                    if branch[0] is not None:
                        branch[0].close()
                        branch[0] = None
                    # This promise also covers the branch metadata. Do not
                    # credit it while any part of the session failed to close.
                    if branch[1] is not None:
                        branch[1]()
                        branch[1] = None
                except BaseException as error:
                    if failure is None:
                        failure = error
                else:
                    del self._branches[index]
        finally:
            self._retiring = False
        if failure is not None:
            failure.best_work_retirement_owner = self
            raise failure


def exploration_target(normalized_entropy: float, budget: int) -> int:
    if type(budget) is not int or not 1 <= budget <= 16:
        raise ValueError("Best Work exploration budget must be 1 through 16")
    if not math.isfinite(normalized_entropy):
        raise ValueError("Best Work entropy must be finite")
    value = max(0., min(1., normalized_entropy))
    return min(budget, 0 if value < .25 else 4 if value < .5 else 8 if value < .7 else 16)


def temperature_ladder(count: int) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [.20]
    return [.20 + (.95 - .20) * (index / (count - 1)) ** 1.35 for index in range(count)]


def best_work_context_slots(status, *, maximum, tokens, widths, page_tokens):
    """A scheduling cap from the selected pager, not a grant or a context limit."""
    host = max(0, status["residentBudgetBytes"] - status.get("residentBytes", 0))
    device = max(0, status["retainedContextCapacityBytes"] - status["residentBudgetBytes"]
                 - status.get("retainedDeviceBytes", 0))
    spill = max(0, status.get("scratchBudgetBytes", 0) - status.get("spillBytes", 0))
    if not widths:
        return 1
    tile = status.get("deviceTileBudgetBytes", 16 * max(widths) * page_tokens)
    page_tokens = min(page_tokens, max(1, tile // (16 * max(widths))))
    pages = (tokens + page_tokens - 1) // page_tokens
    per_lane_kv = 8 * sum(widths) * tokens  # F32 K and V.
    per_lane_metadata = 2 * len(widths) * pages * status.get("pageMetadataEstimatePerTensorPageBytes", 2048)
    unit = status.get("filesystemAllocationUnitBytes", 4096)
    raw_group = 8 * sum(widths) * page_tokens
    spill_group = sum(2 * ((4 * width * page_tokens + unit - 1) // unit) * unit for width in widths)
    for slots in range(maximum, 1, -1):
        metadata = slots * per_lane_metadata
        if metadata > host:
            continue
        cold = max(0, slots * per_lane_kv - (host - metadata + device))
        if ((cold + raw_group - 1) // raw_group) * spill_group <= spill:
            return slots
    # The actual owner can still run one paged branch under its ordinary RCC
    # checks, even when the conservative estimate cannot fit two.
    return 1


def static_verification(text: str) -> dict:
    """Inspect syntax without running candidate code or contacting services."""
    checks = []
    for language, source in re.findall(r"```([\w+-]*)[^\S\n]*\n(.*?)```", text, flags=re.DOTALL):
        if language.casefold() not in {"py", "python", "python3"}:
            continue
        try:
            ast.parse(source)
            checks.append({"kind": "python-syntax", "passed": True})
        except (SyntaxError, ValueError, TypeError, RecursionError) as error:
            checks.append({"kind": "python-syntax", "passed": False, "reason": type(error).__name__})
    return {"checks": checks, "status": "failed" if any(not check['passed'] for check in checks) else "syntax-valid" if checks else "unverified",
            "correctnessProven": False, "codeExecuted": False}


def candidate_agreement(candidates: list[dict]) -> list[float]:
    if not candidates:
        return []
    fingerprints = [hashlib.sha256(" ".join(str(candidate.get('text', '')).split()).encode()).hexdigest() for candidate in candidates]
    return [fingerprints.count(value) / len(fingerprints) for value in fingerprints]


def _agreement_with_fingerprints(candidates, sources, digests):
    fingerprints = []
    for index, candidate in enumerate(candidates):
        # Keep the original callee, field lookup and split in sequence. In
        # particular, split still has its original short-lived list/GC cut.
        hash_text = hashlib.sha256
        join_words = " ".join
        string_value = str
        raw = candidate.get('text', '')
        words = string_value(raw).split()
        if index in sources and sources[index] is not raw:
            del sources[index]
            del digests[index]
        eligible = (sys.getprofile is _AGREEMENT_PROFILE and sys.gettrace is _AGREEMENT_TRACE
                    and _agreement_profile() is None and _agreement_trace() is None
                    and not gc.callbacks and _AGREEMENT_OBSERVERS()
                    and _AGREEMENT_TYPE(candidate) is _AGREEMENT_DICT and _AGREEMENT_TYPE(raw) is _AGREEMENT_STR
                    and string_value is _AGREEMENT_STR and str is _AGREEMENT_STR and hash_text is _AGREEMENT_SHA
                    and _AGREEMENT_TYPE(hash_text) is BuiltinFunctionType and _AGREEMENT_LEN(raw) >= 2048)
        if eligible and sources.get(index) is raw:
            del words
            fingerprint = digests[index]
        else:
            joined = join_words(words)
            del words
            encoded = joined.encode()
            del joined
            hasher = hash_text(encoded)
            del encoded
            fingerprint = hasher.hexdigest()
            del hasher
            if eligible:
                sources.pop(index, None)
                digests.pop(index, None)
                try:
                    digests[index] = fingerprint
                    sources[index] = raw
                except MemoryError:
                    digests.pop(index, None)
                    sources.pop(index, None)
        fingerprints.append(fingerprint)
    return [fingerprints.count(value) / len(fingerprints) for value in fingerprints]


def select_candidate(candidates: list[dict], *, _sources=None, _digests=None) -> tuple[int, dict]:
    if not candidates:
        raise ValueError("Best Work has no completed native candidates")
    agreements = (candidate_agreement(candidates) if _sources is None
                  else _agreement_with_fingerprints(candidates, _sources, _digests))
    scores = []
    for candidate, agreement in zip(candidates, agreements):
        log_probability = candidate.get('meanLogProbability')
        likelihood = math.exp(min(0., float(log_probability))) if isinstance(log_probability, (int, float)) and math.isfinite(float(log_probability)) else 0.
        support = agreement * likelihood
        candidate.update(agreement=agreement, uncalibratedSupport=support)
        scores.append(support)
    eligible = [index for index, candidate in enumerate(candidates) if candidate['verification']['status'] != 'failed']
    if not eligible:
        chosen = next((index for index, candidate in enumerate(candidates) if candidate['ordinary']), 0)
        reason = 'ordinary-fallback-all-static-checks-failed'
    else:
        chosen = max(eligible, key=lambda index: (scores[index], candidates[index]['ordinary'], -candidates[index]['index']))
        reason = 'agreement-times-sampled-likelihood'
    return chosen, {"reason": reason, "correctnessProven": False, "calibratedConfidence": False,
                    "agreement": agreements[chosen], "uncalibratedSupport": scores[chosen]}


_AGREEMENT_BINDINGS = tuple((name, fn, id(fn.__code__)) for name, fn in (
    ("select_candidate", select_candidate), ("candidate_agreement", candidate_agreement),
    ("_agreement_with_fingerprints", _agreement_with_fingerprints)))
_AGREEMENT_OBSERVERS_CODE = id(_AGREEMENT_OBSERVERS.__code__) if _AGREEMENT_OBSERVERS is not None else 0


def _may_share_agreement(candidates):
    if not (_agreement_runtime is not None and _agreement_runtime.configured()
            and not gc.callbacks
            and _agreement_extensions.ordinary_native_observers_qualified is _AGREEMENT_OBSERVERS
            and _agreement_runtime.matches(_AGREEMENT_OBSERVERS, _AGREEMENT_OBSERVERS_CODE)
            and _AGREEMENT_OBSERVERS() and hashlib.sha256 is _AGREEMENT_SHA
            and str is _AGREEMENT_STR and len is _AGREEMENT_LEN and enumerate is _AGREEMENT_ENUMERATE
            and all(globals().get(name) is fn and _agreement_runtime.matches(fn, address)
                    for name, fn, address in _AGREEMENT_BINDINGS)):
        return False
    # These reads are inert only for exact closed dicts. Do not invoke an
    # opaque key comparator, getter, __str__, or custom selector in preflight.
    has_long_text = False
    for row in candidates:
        if _AGREEMENT_TYPE(row) is not _AGREEMENT_DICT or any(_AGREEMENT_TYPE(key) is not _AGREEMENT_STR for key in row):
            return False
        raw = row.get('text', '')
        if _AGREEMENT_TYPE(raw) is not _AGREEMENT_STR:
            return False
        has_long_text = has_long_text or _AGREEMENT_LEN(raw) >= 2048
    return (has_long_text and sys.getprofile is _AGREEMENT_PROFILE and sys.gettrace is _AGREEMENT_TRACE
            and _agreement_profile() is None and _agreement_trace() is None)


def run_best_work(*, seed: int, ordinary_temperature: float, normalized_entropy: float,
                  exploration_budget: int, start: Callable, finish: Callable,
                  cancelled: Callable[[], bool], steered: Callable[[], bool],
                  progress: Callable[[dict], None] | None = None,
                  world_boundary: Callable[[], None] | None = None,
                  advance_round: Callable | None = None, suspended: Callable[[], bool] | None = None,
                  freeze: Callable | None = None, restored: dict | None = None,
                  quiet_wait: Callable[[], bool] | None = None,
                  close_frozen_snapshot: Callable | None = None,
                  episode_id: str | None = None, snapshot_candidate: Callable | None = None,
                  before_selection: Callable[[], None] | None = None,
                  can_prune: Callable | None = None,
                  reconsider: Callable | None = None, prepare_suspend: Callable | None = None,
                  context_slots: int | None = None) -> dict:
    """Run resource-admitted branches with one safe advance per round.

    ``start`` owns admission and returns (private session, branch metadata,
    release callback), or None when an *additional* branch cannot fit.
    ``finish`` reads native results; it must not dispatch host actions.
    Every admitted branch is closed before releasing its lease. Failed
    retirement retains the exact outstanding branch sides for explicit retry.
    ``close_frozen_snapshot`` retires a native freeze's copied invocation;
    inert callers have no separate snapshot activity to close.
    Preview snapshots are presentation only and never enter candidate scoring.
    ``before_selection`` can close the steering inbox at the selection boundary.
    ``reconsider`` returns finished drafts made stale by newly admitted guidance.
    They reenter the same scheduler and keep their branch index and work totals.
    With ``context_slots``, keep a pending branch's index/temperature stable and
    retry admission only when a live slot retires or a saved search reattaches.
    """
    if not math.isfinite(ordinary_temperature) or not 0 < ordinary_temperature <= .95:
        raise ValueError("Best Work ordinary sampling temperature must respect the 0.95 ceiling")
    desired = exploration_target(normalized_entropy, exploration_budget)
    active, completed, failures = [], [], []
    finished_owners, retired_tokens = {}, {}
    retirement = BestWorkRetirement()
    explored_temperatures = []
    next_index, rounds = 0, 0
    admission_paused = False
    early_stopped = []
    terminal_reason = 'selected'
    last_progress_at = -math.inf
    round_events = {}
    round_started = False
    execution = {"concurrency": "cooperative-interleaved"}
    paused_owner = None
    operation_error = interrupted_result = None
    agreement_sources = agreement_digests = None
    agreement_might_have_large = False
    preview = {} if episode_id is not None else None
    preview_started = time.perf_counter() if preview is not None else 0.
    previous_preview_elapsed = 0.
    selected_index = None

    def record_preview(index, state, *, session=None, event=None, text=None):
        if preview is None:
            return
        row = preview.setdefault(index, {"index": index, "tokens": 0})
        row["state"] = state
        probabilities = getattr(session, "log_probabilities", None)
        if isinstance(probabilities, list):
            # Count sampled private continuation tokens, not prefill, Ponder,
            # or forward requests. A restored round may already own this token.
            row["tokens"] = max(row["tokens"], retired_tokens.get(index, 0) + len(probabilities))
        elif event is not None and event.get("internal") is not True:
            row["tokens"] += 1
        if isinstance(text, str):
            row["text"] = text[-2048:]

    def record_failure(specification, session, error):
        index = specification.index
        record_preview(index, "failed", session=session)
        failures.append({"index": index, "ordinary": specification.ordinary, **error,
            **({"candidateTokens": preview[index]["tokens"]} if preview is not None else {})})

    def restore_preview_tokens(index, record):
        count = record.get("candidateTokens", 0)
        if type(count) is int and count >= 0:
            preview[index]["tokens"] = count

    def publish_preview(*, running, now, specification=None, event=None, stop_reason=None):
        if preview is None or progress is None:
            return
        # Inspect live state only on a throttled publication, after the
        # joined owner returns. Never call a branch or resend a sampled token.
        for spec, session, metadata in active:
            row = preview.get(spec.index)
            if row is None:
                continue
            # A Stop/Steer can land after a joined round sampled its tokens
            # but before the scheduler consumes each lane's event.
            record_preview(spec.index, row["state"], session=session)
            if running and row["state"] == "running" and snapshot_candidate is not None:
                snapshot = snapshot_candidate(spec, session, metadata)
                if isinstance(snapshot, dict):
                    record_preview(spec.index, "running", text=snapshot.get("text"))
        successful = not running and stop_reason in {"selected", "agreement-convergence"}
        rows = []
        for index, row in sorted(preview.items()):
            shown = dict(row)
            if successful:
                if index == selected_index:
                    shown["state"] = "selected"
                elif shown["state"] != "failed":
                    shown["state"] = "discarded"
            elif not running and stop_reason != "suspended" and shown["state"] in {"queued", "running"}:
                shown["state"] = "discarded"
            rows.append(shown)
        total = sum(row["tokens"] for row in rows)
        elapsed = previous_preview_elapsed + max(0., now - preview_started)
        progress({"phase": "best-work", "active": running, "episodeId": episode_id,
            "admittedBranches": next_index, "completedBranches": next_index if successful else len(completed) + len(failures),
            "totalCandidateTokens": total, "tokensPerSecond": total / elapsed if elapsed > 0. else 0.,
            "branches": rows, "concurrency": execution["concurrency"],
            **({"selectedBranch": selected_index} if successful else {}),
            **({"branch": specification.index, "ordinary": specification.ordinary} if specification is not None else {}),
            **({key: event[key] for key in ("step", "entropy") if event.get(key) is not None} if event is not None else {}),
            **({"stopReason": stop_reason} if stop_reason is not None else {})})

    def interrupted():
        return 'cancelled' if cancelled() else 'steered' if steered() else 'self-wait' if quiet_wait is not None and quiet_wait() else None

    def interruption(reason):
        nonlocal terminal_reason, interrupted_result
        terminal_reason = reason
        interrupted_result = {"interrupted": reason, "candidates": completed,
            "selection": None, "admittedBranches": next_index}
        return interrupted_result

    def admit(temperature, ordinary):
        nonlocal next_index, admission_paused
        specification = BranchSpec(next_index, int(seed) + next_index * 7919, temperature, ordinary)
        opened = start(specification)
        if opened is None:
            if ordinary:
                raise RuntimeError("ordinary Best Work branch could not be admitted")
            admission_paused = True
            return False
        session, metadata, release = opened
        retirement.hold(session, release)
        active.append((specification, session, metadata))
        record_preview(specification.index, "queued")
        next_index += 1
        if not ordinary:
            explored_temperatures.append(temperature)
        return True

    def expand(count):
        nonlocal admission_paused
        ladder = temperature_ladder(count)
        choices = [value for value in ladder if all(abs(value - old) > 1e-10 for old in explored_temperatures)]
        for temperature in choices:
            if len(explored_temperatures) >= count or admission_paused or interrupted():
                break
            if context_slots is not None and len(active) >= context_slots:
                admission_paused = True
                break
            admit(temperature, False)

    def retire_attempt(session):
        retirement.retire_branch(next(slot for slot in retirement._branches if slot[0] is session))

    def pause():
        nonlocal terminal_reason, paused_owner
        if freeze is None:
            raise RuntimeError("Best Work has no exact search snapshot owner")
        if prepare_suspend is not None:
            prepare_suspend(completed)
        rows, frozen = [], []
        # A failed advance has no resumable generator. Retain its concrete
        # failure receipt, not a fake unfinished branch cursor.
        for specification, session, metadata in tuple(active):
            event = round_events.get(str(specification.index))
            if isinstance(event, dict) and set(event) == {"error", "message"}:
                record_failure(specification, session, event)
                active.remove((specification, session, metadata))
                round_events.pop(str(specification.index))
        for specification, session, metadata in active:
            slot = next(slot for slot in retirement._branches if slot[0] is session)
            branch = _PausingBestWorkBranch(session, close_frozen_snapshot)
            slot[0] = branch
            spec = {"index": specification.index, "seed": specification.seed,
                "temperature": specification.temperature, "ordinary": specification.ordinary}
            try:
                branch.payload = freeze(specification, session, metadata)
            except BaseException as error:
                branch.unreturned = getattr(error, "best_work_unreturned_frozen", None)
                if branch.unreturned is not None:
                    # Consume the one-shot handoff before the same exception
                    # can reappear; the paired slot is already its owner.
                    try: del error.best_work_unreturned_frozen
                    except BaseException: pass
                raise
            # Successful capture acknowledged retirement of the original
            # session. The paired grant still owns the returned row until
            # the outer pause handoff itself has succeeded.
            branch.session = None
            rows.append({"spec": spec, **branch.payload})
            frozen.append(branch)
        state = {"format": "omni-best-work-scheduler", "version": 1, "seed": int(seed),
            "ordinaryTemperature": ordinary_temperature, "normalizedEntropy": normalized_entropy,
            "explorationBudget": exploration_budget, "desired": desired, "nextIndex": next_index,
            "rounds": rounds, "admissionPaused": admission_paused, "exploredTemperatures": explored_temperatures,
            "completed": completed, "failures": failures, "earlyStopped": early_stopped,
            "roundEvents": round_events, "roundStarted": round_started, "execution": execution if preview is None else {
                **execution, "_bestWorkPreviewElapsed": previous_preview_elapsed + max(0., time.perf_counter() - preview_started),
                **({"_bestWorkRetiredTokens": {str(index): count for index, count in retired_tokens.items()}} if retired_tokens else {})}}
        paused = BestWorkSearchPaused(state, rows, retirement._releases_for_pause(frozen),
            close_frozen_snapshot=close_frozen_snapshot)
        paused_owner = paused
        retirement._branches.clear()  # The saved search now owns cursors and outstanding cleanup.
        terminal_reason = "suspended"
        raise paused

    try:
        reason = interrupted()
        if reason:
            return interruption(reason)
        if restored is None:
            if world_boundary is not None:
                world_boundary()
            admit(ordinary_temperature, True)
            expand(desired)
        else:
            state = restored["scheduler"]
            if (state["seed"] != seed or state["ordinaryTemperature"] != ordinary_temperature
                    or state["normalizedEntropy"] != normalized_entropy or state["explorationBudget"] != exploration_budget):
                raise ValueError("resumed Best Work changed its original search policy")
            desired, next_index, rounds = state["desired"], state["nextIndex"], state["rounds"]
            admission_paused, explored_temperatures = state["admissionPaused"], list(state["exploredTemperatures"])
            completed, failures, early_stopped = list(state["completed"]), list(state["failures"]), list(state["earlyStopped"])
            round_events, execution = dict(state["roundEvents"]), dict(state["execution"])
            round_started = state["roundStarted"]
            elapsed = execution.pop("_bestWorkPreviewElapsed", 0.)
            saved_tokens = execution.pop("_bestWorkRetiredTokens", {})
            if type(saved_tokens) is not dict:
                raise ValueError("invalid Best Work retired token counts")
            retired_tokens.update({int(index): count for index, count in saved_tokens.items()
                if type(index) is str and index.isascii() and index.isdecimal() and len(index) <= 2 and int(index) < next_index
                and type(count) is int and count >= 0})
            if preview is not None:
                previous_preview_elapsed = elapsed if type(elapsed) in {int, float} and math.isfinite(elapsed) and elapsed > 0. else 0.
                for candidate in completed:
                    index = candidate["index"]
                    record_preview(index, "ready", text=candidate.get("text"))
                    restore_preview_tokens(index, candidate)
                for failure in failures:
                    index = failure["index"]
                    record_preview(index, "failed")
                    restore_preview_tokens(index, failure)
                for index in early_stopped:
                    record_preview(index, "discarded")
            for row in restored["branches"]:
                specification = BranchSpec(**row["spec"])
                opened = start(specification, row)
                if opened is None:
                    raise RuntimeError("an exact restored search branch is awaiting its required resources")
                session, metadata, release = opened
                retirement.hold(session, release)
                active.append((specification, session, metadata))
                record_preview(specification.index, "running", session=session)
            if (context_slots is not None and admission_paused and len(active) < context_slots
                    and (not round_started or not active)):
                if not active:
                    round_started = False  # A saved failed round can have no remaining owners.
                admission_paused = False
                expand(desired)
        if preview is not None and progress is not None:
            last_progress_at = time.perf_counter()
            publish_preview(running=True, now=last_progress_at)
        while active or reconsider is not None:
            reason = interrupted()
            if reason:
                return interruption(reason)
            if suspended is not None and suspended(): pause()
            if not active:
                stale = reconsider(completed)
                if not stale:
                    break
                for candidate in stale:
                    if context_slots is not None and len(active) >= context_slots:
                        break
                    index = candidate["index"]
                    previous = finished_owners.get(index)
                    if previous is not None:
                        retirement.retire_branch(previous)
                        del finished_owners[index]
                    specification = BranchSpec(index, candidate["seed"], candidate["temperature"], candidate["ordinary"])
                    try:
                        opened = start(specification, retry=candidate)
                    except Exception as error:
                        from .offload import NeuralStateResourcePause
                        if not isinstance(error, NeuralStateResourcePause): raise
                        if context_slots is not None and active:
                            break  # Let these directed attempts retire before retrying the next one.
                        pause()
                    if opened is None:
                        if context_slots is not None and active:
                            break
                        pause()  # Never select an obsolete, undirected draft.
                    session, metadata, release = opened
                    retirement.hold(session, release)
                    active.append((specification, session, metadata))
                    completed = [row for row in completed if row is not candidate]
                    if preview is not None:
                        retired_tokens[index] = preview[index]["tokens"]
                        preview[index].pop("text", None)
                        record_preview(index, "queued")
                if preview is not None and progress is not None:
                    publish_preview(running=True, now=time.perf_counter())
            if not round_started:
                rounds += 1
                round_started = True
            if advance_round is not None:
                if world_boundary is not None: world_boundary()
                try:
                    observed = advance_round(tuple(active), dict(round_events))
                except Exception:
                    reason = interrupted()
                    if not reason: raise
                    return interruption(reason)
                round_events = observed["events"]
                execution = {**execution, **observed.get("execution", {})}
                reason = interrupted()
                if reason:
                    return interruption(reason)
                if observed.get("suspended") is True: pause()
            before_count = len(active)
            for specification, session, metadata in tuple(active):
                reason = interrupted()
                if reason:
                    return interruption(reason)
                # No private cache/pager/context is entered here. The actual
                # world owner may admit new input even during a long search;
                # candidates never receive this callback or its inbox.
                if world_boundary is not None and advance_round is None:
                    world_boundary()
                try:
                    if advance_round is None:
                        event = session.advance()
                    else:
                        event = round_events.pop(str(specification.index))
                except Exception as error:
                    reason = interrupted()
                    if reason:
                        return interruption(reason)
                    if isinstance(error, InterruptedError):
                        raise  # An explicit Stop is not an ordinary failed proposal.
                    event = {"error": type(error).__name__, "message": str(error)}
                if isinstance(event, dict) and set(event) == {"error", "message"}:
                    record_failure(specification, session, event)
                    active.remove((specification, session, metadata))
                    if context_slots is not None:
                        retire_attempt(session)
                    continue
                record_preview(specification.index, "running", session=session, event=event)
                observed_at = time.perf_counter()
                if preview is None and progress is not None and event is not None and observed_at - last_progress_at >= .05:
                    progress({"phase": "best-work", "active": True, "branch": specification.index, "ordinary": specification.ordinary,
                              "step": event['step'], "entropy": event.get('entropy'), "admittedBranches": next_index,
                              "completedBranches": len(completed), "concurrency": execution["concurrency"]})
                    last_progress_at = observed_at
                if session.done:
                    try:
                        candidate = finish(specification, session, metadata)
                    except Exception as error:
                        from .offload import NeuralStateResourcePause
                        if not isinstance(error, NeuralStateResourcePause): raise
                        # This done session already owns the sampled result
                        # and private invocation. Freeze that exact frontier;
                        # output pressure is not a failed/new candidate.
                        pause()
                    candidate.update(index=specification.index, seed=specification.seed, temperature=specification.temperature,
                                     ordinary=specification.ordinary, meanLogProbability=session.mean_log_probability)
                    if (not agreement_might_have_large and _AGREEMENT_RUNTIME
                            and sys.getprofile is _AGREEMENT_PROFILE and sys.gettrace is _AGREEMENT_TRACE
                            and _agreement_profile() is None and _agreement_trace() is None):
                        verify, source = static_verification, candidate['text']
                        try:
                            candidate['verification'] = verify(source)
                            if (_agreement_profile() is None and _agreement_trace() is None
                                    and _AGREEMENT_TYPE(source) is _AGREEMENT_STR
                                    and _AGREEMENT_LEN(source) >= 2048):
                                agreement_might_have_large = True
                        finally:
                            del verify, source
                    else:
                        candidate['verification'] = static_verification(candidate['text'])
                    structural = candidate.pop('structuralChecks', [])
                    if structural:
                        candidate['verification']['checks'].extend(structural)
                        candidate['verification']['status'] = ('failed' if any(not item['passed'] for item in candidate['verification']['checks'])
                            else 'structurally-valid')
                    completed.append(candidate)
                    if reconsider is not None and context_slots is None:
                        finished_owners[specification.index] = next(slot for slot in retirement._branches if slot[0] is session)
                    if preview is not None:
                        index = specification.index
                        record_preview(index, "ready", session=session, text=candidate.get("text"))
                        candidate["candidateTokens"] = preview[index]["tokens"]
                    active.remove((specification, session, metadata))
                    if context_slots is not None:
                        retire_attempt(session)
                if preview is not None and progress is not None and observed_at - last_progress_at >= .10:
                    publish_preview(running=True, now=observed_at, specification=specification, event=event)
                    last_progress_at = observed_at
            round_events = {}
            round_started = False
            if context_slots is not None:
                reason = interrupted()
                if reason:
                    return interruption(reason)
                if suspended is not None and suspended():
                    pause()
                if admission_paused and len(active) < before_count and len(active) < context_slots:
                    admission_paused = False
                    expand(desired)
            if len(completed) >= 2 and active and not (context_slots is not None and admission_paused):
                if (agreement_might_have_large and len(completed) <= 17
                        and sys.getprofile is _AGREEMENT_PROFILE and sys.gettrace is _AGREEMENT_TRACE
                        and _agreement_profile() is None and _agreement_trace() is None and _may_share_agreement(completed)):
                    if agreement_sources is None:
                        try:
                            agreement_sources, agreement_digests = {}, {}
                        except MemoryError:
                            agreement_sources = agreement_digests = None
                    chosen, evidence = select_candidate(completed, _sources=agreement_sources, _digests=agreement_digests)
                else:
                    agreement_sources = agreement_digests = None
                    chosen, evidence = select_candidate(completed)
                if (completed[chosen]['ordinary'] and evidence['uncalibratedSupport'] >= .95
                        and completed[chosen]['verification']['status'] != 'failed'
                        and (can_prune is None or can_prune(active))):
                    early_stopped = [specification.index for specification, _session, _metadata in active]
                    active.clear()
                    terminal_reason = 'agreement-convergence'
                    break
            if not active and completed and not admission_paused and len(explored_temperatures) < exploration_budget:
                _, evidence = select_candidate(completed)
                uncertainty = max(0., min(1., normalized_entropy))
                needs_more = uncertainty >= .7 or (len(completed) > 1 and evidence['agreement'] < 2. / 3.)
                if needs_more:
                    desired = min(exploration_budget, max(4, len(explored_temperatures) * 2))
                    expand(desired)
        if context_slots is not None and suspended is not None and suspended() and not interrupted():
            pause()
        if before_selection is not None:
            before_selection()
        reason = interrupted()
        if reason:
            return interruption(reason)
        if not completed:
            raise RuntimeError("all native Best Work candidates failed: " + "; ".join(item['message'] for item in failures))
        completed.sort(key=lambda candidate: candidate['index'])
        selected, evidence = select_candidate(completed)
        selected_index = completed[selected]["index"]
        return {"interrupted": None, "candidates": completed, "selected": selected, "selection": evidence,
                "admittedBranches": next_index, "requestedExplorationBudget": exploration_budget,
                "admissionPaused": admission_paused, "failedBranches": failures, "schedulerRounds": rounds,
                "earlyStoppedBranches": early_stopped,
                "concurrency": execution["concurrency"], "execution": execution, "candidateHostEffects": 0,
                **({"totalCandidateTokens": sum(row["tokens"] for row in preview.values())} if preview is not None else {})}
    except BestWorkSearchPaused:
        terminal_reason = "suspended"
        raise
    except BaseException as error:
        operation_error = error
        terminal_reason = 'failed'
        raise
    finally:
        # Clear the actual small maps even when an exception kept the
        # scorer's frame alive. This adds no calls to observed retirement.
        if agreement_sources is not None:
            ordinal = 0
            while ordinal < 17:
                if ordinal in agreement_sources: del agreement_sources[ordinal]
                if ordinal in agreement_digests: del agreement_digests[ordinal]
                ordinal += 1
        agreement_sources = agreement_digests = None
        cleanup_error = None
        if retirement.pending:
            try: retirement.retry_cleanup()
            except BaseException as error: cleanup_error = error
        if cleanup_error is not None:
            if operation_error is not None:
                prior = getattr(operation_error, "best_work_retirement_owner", None)
                if type(prior) is BestWorkRetirement and prior is not retirement and prior.pending:
                    # A failed branch constructor can already own its cleanup.
                    # Keep that exact owner too, without retrying it in this unwind.
                    retirement.hold(None, prior.retry_cleanup)
                operation_error.best_work_retirement_owner = retirement
                if (operation_error is not cleanup_error
                        and getattr(operation_error, "best_work_cleanup_error", None) is None):
                    operation_error.best_work_cleanup_error = cleanup_error
            elif interrupted_result is not None:
                interrupted_result["best_work_retirement_owner"] = retirement
                interrupted_result["best_work_cleanup_error"] = cleanup_error
        if progress is not None:
            try:
                stop_reason = 'failed' if cleanup_error else terminal_reason
                if preview is None:
                    progress({"phase": "best-work", "active": False, "stopReason": stop_reason,
                        "admittedBranches": next_index, "completedBranches": len(completed), "concurrency": execution["concurrency"]})
                else:
                    publish_preview(running=False, now=time.perf_counter(), stop_reason=stop_reason)
            except BaseException as error:
                if paused_owner is not None:
                    # Keep the only cursor/grant custody handle for the
                    # durable owner even after disconnected progress.
                    paused_owner.progress_failure = type(error).__name__
                    if callable(getattr(paused_owner, "add_note", None)):
                        paused_owner.add_note("Terminal progress publication failed: " + type(error).__name__)
                elif operation_error is not None or cleanup_error is not None:
                    failure = operation_error if operation_error is not None else cleanup_error
                    failure.best_work_progress_error = error
                else:
                    raise
        if cleanup_error is not None and operation_error is None and interrupted_result is None:
            raise cleanup_error
