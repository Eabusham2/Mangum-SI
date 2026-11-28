"""Operation-scoped parameter-update clocks for Nap's existing native core.

No model modules, persistent mode, ordinary-learning hooks or recycling are
installed. Each observation is captured once. Real per-group native journals
accumulate its derivatives; a group publishes only on its declared boundary
or an explicitly recorded final partial-window flush.
"""
from __future__ import annotations

import copy
import math

from .nap_core_targets import require_nap_core_targets, nap_target_paths_sha256, nap_selected_owners_sha256
from .nap_gradients import nap_gradient_step
from .unlearning_fence import require_brain_source_fence


def _sha(value):
    return type(value) is str and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _make_window(brain, projections, learning_rate, cancelled):
    from .nap_gradient_windows import NapGradientWindow
    return NapGradientWindow(brain, projections, learning_rate=learning_rate, cancelled=cancelled)


def native_update_receipt(record, targets):
    return {"loss": record.loss, "terms": record.terms, "applied": record.applied,
        "sourceSha256": record.source_sha256, "beforeSelectedSha256": record.before_selected_sha256,
        "afterSelectedSha256": record.after_selected_sha256, "changed": record.changed,
        "targetPathsSha256": nap_target_paths_sha256(targets),
        "selectedOwnersSha256": nap_selected_owners_sha256(record.selected_owners)}


class NapObservationClock:
    def __init__(self, brain, targets, groups, *, clock_id, role, learning_rate, cancelled=None):
        self._require_targets(brain, targets)
        if (role not in {"candidate", "teacher", "trial"} or type(clock_id) is not str or not clock_id
                or type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0):
            raise ValueError("Nap needs an explicit owned operation clock and positive native rate")
        self.brain, self.targets = brain, targets
        self.groups = tuple(copy.deepcopy(groups))
        if role == "teacher": self.groups = tuple(group for group in self.groups if group["groupId"] == "fast")
        seen, identities = set(), set()
        for group in self.groups:
            if (type(group) is not dict or set(group) != {"groupId", "period", "targetIndices"}
                    or group["groupId"] not in {"fast", "medium", "slow"} or group["groupId"] in identities
                    or type(group["period"]) is not int or group["period"] < 1
                    or type(group["targetIndices"]) is not list or not group["targetIndices"]
                    or group["targetIndices"] != sorted(set(group["targetIndices"]))
                    or any(type(index) is not int or not 0 <= index < len(targets) or index in seen
                           for index in group["targetIndices"])):
                raise ValueError("Nap clock requires exact disjoint nonempty native groups")
            seen.update(group["targetIndices"]); identities.add(group["groupId"])
        if (not self.groups or self.groups[0]["groupId"] != "fast" or self.groups[0]["period"] != 1
                or any(right["period"] <= left["period"] or right["period"] % left["period"]
                       for left, right in zip(self.groups, self.groups[1:]))
                or role != "teacher" and (len(self.groups) < 2 or seen != set(range(len(targets))))):
            raise ValueError("Nap clock periods or actual parameter coverage are incomplete")
        self.allowed_targets = tuple(targets[index] for index in sorted(seen))
        self.clock_id, self.role, self.learning_rate, self.cancelled = clock_id, role, float(learning_rate), cancelled
        self.observations, self.captures, self.commits = 0, [], []
        self._windows, self._pending, self._leases = {}, {}, []
        self._closed = self._finished = self._failed = False
        self._retain(65536 + len(targets) * 4096, "Nap existing-owner operation clock")

    def _retain(self, size, purpose):
        self._leases.append(self.brain.resource_policy.reserve_ram(size, purpose))

    def _require_targets(self, brain, targets):
        require_nap_core_targets(brain, targets)

    def _source_guard(self):
        require_brain_source_fence(self.brain)

    def _window(self, targets):
        return _make_window(self.brain, tuple(projection for _path, projection in targets),
            self.learning_rate, self.cancelled)

    def _capture(self, loss_fn):
        return nap_gradient_step(self.brain, tuple(projection for _path, projection in self.allowed_targets),
            loss_fn, apply=False, learning_rate=self.learning_rate, cancelled=self.cancelled)

    def _guard(self):
        if self._closed or self._finished or self._failed:
            raise RuntimeError("Nap operation clock is no longer writable")
        if self.cancelled is not None and self.cancelled(): raise InterruptedError("Nap clock stopped before its next effect")
        self._source_guard()
        self._require_targets(self.brain, self.targets)

    def _group_targets(self, group):
        return tuple(self.targets[index] for index in group["targetIndices"])

    def observe(self, loss_fn, *, phase, source_sha256, teacher_source_sha256=None, expected_policy_source_sha256=None):
        self._guard()
        phases = {"candidate": {"integration", "dream-sft"}, "teacher": {"teacher-source"}, "trial": {"dream-trial"}}
        if phase not in phases[self.role] or not _sha(source_sha256) or teacher_source_sha256 is not None and not _sha(teacher_source_sha256):
            raise ValueError("Nap observation has a foreign source, teacher or phase")
        if (phase == "integration") != (teacher_source_sha256 is not None):
            raise ValueError("Nap teacher transfer must bind its actual frozen teacher source")
        if phase == "integration" and not _sha(expected_policy_source_sha256):
            raise ValueError("Nap on-policy observation requires its actual sampled policy source")
        next_observation = self.observations + 1
        if next_observation > (1 << 53) - 1: raise OverflowError("Nap observation clock exhausted exact accounting")
        try:
            self._retain(8192 + len(self.groups) * 2048, "Nap admitted observation and accumulation evidence")
            for group in self.groups:
                key = group["groupId"]
                if key not in self._windows:
                    self._windows[key] = self._window(self._group_targets(group))
                    self._pending[key] = []
            with self._capture(loss_fn) as capture:
                if expected_policy_source_sha256 is not None and capture.source_sha256 != expected_policy_source_sha256:
                    raise RuntimeError("Nap sampled policy changed before its actual native derivative capture")
                contributions, identity = [], None
                for group in self.groups:
                    value = self._windows[group["groupId"]].add(capture)
                    exact = value["captureId"], value["captureDigestSha256"], value["captureSourceSha256"]
                    if identity is None: identity = exact
                    if (identity != exact or type(exact[0]) is not str or not exact[0]
                            or not _sha(exact[1]) or exact[2] != capture.source_sha256
                            or value["observationCount"] != len(self._pending[group["groupId"]]) + 1):
                        raise RuntimeError("Nap groups did not accumulate the SAME actual observed gradient")
                    contributions.append({"groupId": group["groupId"], "selectedSourceSha256": value["selectedSourceSha256"],
                        "observationCount": value["observationCount"], "accumulatedSourcesSha256": value["accumulatedSourcesSha256"]})
                row = {"observation": next_observation, "phase": phase, "sourceSha256": source_sha256,
                    "teacherSourceSha256": teacher_source_sha256, "captureId": identity[0],
                    "captureDigestSha256": identity[1], "captureSourceSha256": identity[2],
                    "loss": capture.loss, "terms": capture.terms, "contributions": contributions}
            self.observations = next_observation; self.captures.append(row)
            for group in self.groups: self._pending[group["groupId"]].append(row)
            before = len(self.commits)
            for group in self.groups:
                if self.observations % group["period"] == 0: self._publish(group, partial=False)
            return {"observation": self.observations, "loss": row["loss"], "terms": row["terms"],
                "publications": copy.deepcopy(self.commits[before:])}
        except BaseException:
            self._failed = True
            raise

    def _publish(self, group, *, partial):
        self._guard()
        key = group["groupId"]; pending = self._pending[key]
        if not pending: raise RuntimeError("Nap cannot publish an empty parameter window")
        due = self.observations % group["period"] == 0
        if partial == due:
            raise RuntimeError("Nap publication does not match its real due or final-partial boundary")
        self._retain(8192 + len(pending) * 256, "Nap actual native group publication receipt")
        committed, receipt = False, None
        try:
            with self._windows[key].apply() as record:
                committed = record.applied is True
                if committed: self.brain.counters["training_steps"] += 1
                if not committed or record.observations != len(pending):
                    raise RuntimeError("Nap native publication omitted accumulated observations")
                accumulated = record.accumulated_sources_sha256
                last = next(value for value in pending[-1]["contributions"] if value["groupId"] == key)
                if accumulated != last["accumulatedSourcesSha256"] or not _sha(record.accumulated_gradient_sha256):
                    raise RuntimeError("Nap native commit differs from its accumulated gradient/source witness")
                update = native_update_receipt(record, self._group_targets(group))
                receipt = {"groupId": key, "firstObservation": pending[0]["observation"],
                    "lastObservation": pending[-1]["observation"], "observationCount": len(pending),
                    "partialFlush": partial, "captureIds": [item["captureId"] for item in pending],
                    "accumulatedSourcesSha256": accumulated, "accumulatedGradientSha256": record.accumulated_gradient_sha256,
                    "teacherSources": sorted({item["teacherSourceSha256"] for item in pending if item["teacherSourceSha256"] is not None}),
                    "nativeUpdate": update}
                self.commits.append(receipt)
        except BaseException as error:
            if committed or getattr(error, "nap_native_update_committed", False):
                error.nap_native_update_committed = True
                error.nap_clock_id = self.clock_id
                if receipt is not None: error.nap_committed_group_receipt = copy.deepcopy(receipt)
            raise
        self._windows[key].close(); del self._windows[key]; del self._pending[key]

    def finish(self):
        self._guard()
        try:
            for group in self.groups:
                if self._pending.get(group["groupId"]): self._publish(group, partial=True)
            self._finished = True
            return self.report()
        except BaseException:
            self._failed = True
            raise

    def require_quiescent_boundary(self):
        """A private trial must start from all actually published main weights."""
        self._guard()
        if self._windows or any(self._pending.values()):
            raise RuntimeError("Nap cannot start dream trials with unpublished integration gradients")

    def report(self):
        if not self._finished or self._failed or self._windows:
            raise RuntimeError("Nap cannot report completed timescales with an unfinished gradient window")
        return copy.deepcopy({"clockId": self.clock_id, "role": self.role, "observations": self.observations,
            "captures": self.captures, "commits": self.commits, "completed": True, "pendingObservations": 0})

    def close(self):
        if self._closed: return
        error = None
        for key, window in tuple(self._windows.items()):
            try:
                window.close(); del self._windows[key]
            except BaseException as caught:
                if error is None: error = caught
        if error is not None:
            error.retirement_owner = self
            raise error
        while self._leases:
            try: self._leases[-1].release()
            except BaseException as error:
                error.retirement_owner = self
                raise
            self._leases.pop()
        self._closed = True

    def __enter__(self): self._guard(); return self

    def __exit__(self, _kind, operation_error, _traceback):
        try: self.close()
        except BaseException as cleanup:
            if operation_error is not None: cleanup.operation_error = operation_error
            raise


__all__ = ["NapObservationClock", "native_update_receipt"]
