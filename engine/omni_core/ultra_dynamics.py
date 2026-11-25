"""Owned, compact local dynamics for Ultra's recurrent circuit populations.

This module intentionally has no neural-runtime dependency and does not replace
the existing LIF or liquid classes.  An Ultra circuit owner supplies projected
currents and an explicit clock delta, then commits local outcome learning.

Learned controls are signed integer codes with 26 nonzero magnitudes, not float
master weights.  Float activity and int16 eligibility are separate runtime state.
The local eligibility rule uses the current transition's surrogate derivative
plus a decaying history; it is not a claim of full recurrent backpropagation.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
import random
import struct
import sys
from typing import Mapping, Sequence


_VERSION = 1
_LEVELS = 26
_ELIGIBILITY_SCALE = 1024
_UPDATE_SCALE = 4096
_STATE_LIMIT = 8.0
_ELIGIBILITY_TAU = 16.0
_HEADER = struct.Struct("<4sHIQQqd?d")
_MAGIC = b"UDYN"

if any(array(code).itemsize != size for code, size in (("b", 1), ("h", 2), ("f", 4), ("I", 4), ("Q", 8))):
    raise RuntimeError("Ultra dynamics requires the declared fixed-width array storage")

# These bounds protect the numerical implementation, not human firing speed or
# tissue health.  Every cell owns a learned code in every applicable family.
_CONTROL_RANGES = {
    "integration_tau": (0.05, 6.0),
    "threshold": (0.08, 1.6),
    "adaptation_gain": (-0.5, 0.5),
    "trace_tau": (0.1, 12.0),
    "response_rise_tau": (0.025, 2.0),
    "response_decay_span": (0.025, 8.0),
    "modulation_gain": (-1.0, 1.0),
    "competition_gain": (0.0, 1.0),
    "branch0_tau": (0.05, 6.0),
    "branch1_tau": (0.05, 6.0),
    "branch0_route": (-1.0, 1.0),
    "branch1_route": (-1.0, 1.0),
    "branch0_mix": (-1.0, 1.0),
    "branch1_mix": (-1.0, 1.0),
}
_BRANCH_CONTROLS = frozenset(name for name in _CONTROL_RANGES if name.startswith("branch"))
_STATE_RANGES = {
    "membrane": (-_STATE_LIMIT, _STATE_LIMIT),
    "response_rise": (-_STATE_LIMIT, _STATE_LIMIT),
    "response_decay": (-_STATE_LIMIT, _STATE_LIMIT),
    "recent_input": (0.0, _STATE_LIMIT),
    "recent_activity": (-1.0, 1.0),
    "activity": (-1.0, 1.0),
    "modulation": (0.5, 1.5),
    "competition": (0.0, 1.0),
    "branch0": (-_STATE_LIMIT, _STATE_LIMIT),
    "branch1": (-_STATE_LIMIT, _STATE_LIMIT),
}
_BASE_CODES = {
    "integration_tau": -10,
    "threshold": -12,
    "adaptation_gain": 0,
    "trace_tau": -12,
    "response_rise_tau": -20,
    "response_decay_span": -20,
    "modulation_gain": 0,
    "competition_gain": -20,
    "branch0_tau": -10,
    "branch1_tau": -10,
    "branch0_route": 13,
    "branch1_route": 13,
    "branch0_mix": 13,
    "branch1_mix": 13,
}


def _bounded(value: float, lower: float = -_STATE_LIMIT, upper: float = _STATE_LIMIT) -> float:
    return max(lower, min(upper, value))


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, (bool, str, bytes, bytearray)):
        raise ValueError(name + " must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(name + " must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(name + " must be a finite number")
    return result


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ValueError(name + " is outside its integer range")
    return value


def _wire_bytes(values: array) -> bytes:
    if sys.byteorder == "little" or values.itemsize == 1:
        return values.tobytes()
    copied = array(values.typecode, values)
    copied.byteswap()
    return copied.tobytes()


def _wire_array(typecode: str, data: object, length: int, name: str) -> array:
    if not isinstance(data, bytes):
        raise ValueError(name + " must be immutable bytes")
    result = array(typecode)
    if len(data) != length * result.itemsize:
        raise ValueError(name + " has the wrong byte length")
    result.frombytes(data)
    if sys.byteorder != "little" and result.itemsize > 1:
        result.byteswap()
    return result


@dataclass(frozen=True)
class UltraDynamicsOutput:
    """Inspection values; none is a mutable alias to authoritative state."""

    activity: tuple[float, ...]
    spikes: tuple[int, ...]
    membrane: tuple[float, ...]
    response: tuple[float, ...]
    modulation: tuple[float, ...]
    competition: tuple[float, ...]
    compartments: tuple[tuple[float, ...], tuple[float, ...]] | None


class UltraNeuronDynamics:
    """A locally learned neuron vector with two Best-Pick-only compartments.

    ``advance`` changes activity and eligibility, never learned controls.
    ``learn(desired_minus_emitted_activity)`` consumes the latest transition once.
    Multiple loss contributions must be combined before that explicit commit.

    ``elapsed`` and ``internal_delta`` are alternative explicit clock domains;
    their interpretation belongs to the calling clock/circuit owner.  Omitting
    both chooses one internal computation unit; zero advances nothing.
    """

    def __init__(self, neurons: int, *, seed: int = 0, learning_rate: float = 0.04):
        self.neurons = _integer(neurons, "neurons", 1, (1 << 32) - 1)
        self.seed = _integer(seed, "seed", 0, (1 << 64) - 1)
        self.learning_rate = _finite_number(learning_rate, "learning_rate")
        if not 0.0 <= self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be between zero and one")
        # This RNG is owned only for initialization and is not retained or used
        # by transitions.  No global RNG state is read, seeded, or changed.
        rng = random.Random(self.seed)
        self._controls = {
            name: array("b", (_bounded(_BASE_CODES[name] + rng.randint(-2, 2), -_LEVELS, _LEVELS)
                              for _ in range(self.neurons)))
            for name in _CONTROL_RANGES
        }
        self._updates = {name: array("h", [0]) * self.neurons for name in _CONTROL_RANGES}
        self._eligibility = {name: array("h", [0]) * self.neurons for name in _CONTROL_RANGES}
        self._state = {name: array("f", [1.0 if name == "modulation" else 0.0]) * self.neurons
                       for name in _STATE_RANGES}
        self._spikes = array("I", [0]) * self.neurons
        self._spike_counts = array("Q", [0]) * self.neurons
        self._step = 0
        self._learned_step = -1
        self._last_best_pick = False
        self._last_delta = 0.0

    @staticmethod
    def required_bytes(neurons: int) -> int:
        """Exact owned numeric/wire payload, excluding Python object overhead."""
        count = _integer(neurons, "neurons", 1, (1 << 32) - 1)
        return _HEADER.size + count * (len(_CONTROL_RANGES) * 5 + len(_STATE_RANGES) * 4 + 12)

    def _vector(self, values: Sequence[float], name: str) -> tuple[float, ...]:
        if isinstance(values, (str, bytes, bytearray)):
            raise ValueError(name + " must be a neuron vector")
        try:
            result = tuple(_finite_number(value, name) for value in values)
        except TypeError as exc:
            raise ValueError(name + " must be a neuron vector") from exc
        if len(result) != self.neurons:
            raise ValueError(name + " has the wrong neuron count")
        return result

    def _value(self, name: str, index: int) -> float:
        lower, upper = _CONTROL_RANGES[name]
        return lower + ((self._controls[name][index] + _LEVELS) / (2.0 * _LEVELS)) * (upper - lower)

    @staticmethod
    def _span(name: str) -> float:
        lower, upper = _CONTROL_RANGES[name]
        return (upper - lower) * 0.5

    def inspect_controls(self) -> dict[str, dict[str, tuple]]:
        """Detached diagnostic values, not user configuration or float weights."""
        return {name: {"codes": tuple(codes),
                       "values": tuple(self._value(name, i) for i in range(self.neurons))}
                for name, codes in self._controls.items()}

    def _output(self) -> UltraDynamicsOutput:
        return UltraDynamicsOutput(
            activity=tuple(self._state["activity"]), spikes=tuple(self._spikes),
            membrane=tuple(self._state["membrane"]), response=tuple(self._state["response_decay"]),
            modulation=tuple(self._state["modulation"]), competition=tuple(self._state["competition"]),
            compartments=(tuple(self._state["branch0"]), tuple(self._state["branch1"]))
            if self._last_best_pick else None,
        )

    def advance(
        self, inputs: Sequence[float], *, elapsed: float | None = None,
        internal_delta: float | None = None, best_pick: bool = False,
        branch_inputs: Sequence[Sequence[float]] | None = None,
    ) -> UltraDynamicsOutput:
        """Advance one explicit local transition and retain credit eligibility.

        Branch inputs, when supplied, are two independently projected vectors.
        Otherwise both compartments receive the current through their own learned
        routes.  Branch state and learning eligibility are untouched outside Best
        Pick.  There is no per-step single-spike cap or refractory timer.
        """
        current = self._vector(inputs, "inputs")
        if elapsed is not None and internal_delta is not None:
            raise ValueError("choose elapsed or internal_delta, not both")
        delta = _finite_number(elapsed if elapsed is not None else
                               (internal_delta if internal_delta is not None else 1.0), "delta")
        if delta < 0.0:
            raise ValueError("delta must not be negative")
        if not isinstance(best_pick, bool):
            raise ValueError("best_pick must be a boolean")
        branches = (current, current)
        if branch_inputs is not None:
            if not best_pick:
                raise ValueError("branch_inputs require Best Pick")
            if len(branch_inputs) != 2:
                raise ValueError("exactly two branch input vectors are required")
            branches = (self._vector(branch_inputs[0], "branch0 inputs"),
                        self._vector(branch_inputs[1], "branch1 inputs"))
        if delta == 0.0:
            return self._output()
        if self._step == (1 << 63) - 1:
            raise OverflowError("Ultra dynamics step counter is full")

        # Every derivative reads the pre-transition state.  Local competition is
        # synchronous, so neuron order does not change the result.
        previous_activity = self._state["activity"]
        peer_sum = math.fsum(max(0.0, item) for item in previous_activity)
        eligibility_decay = math.exp(-delta / _ELIGIBILITY_TAU)
        next_state = {name: array("f", values) for name, values in self._state.items()}
        next_eligibility = {name: array("h", values) for name, values in self._eligibility.items()}
        next_spikes = array("I", self._spikes)
        next_counts = array("Q", self._spike_counts)
        for i in range(self.neurons):
            x = _bounded(current[i])
            values = {name: self._value(name, i) for name in _CONTROL_RANGES
                      if best_pick or name not in _BRANCH_CONTROLS}
            tau = values["integration_tau"]
            threshold = values["threshold"]
            trace_tau = values["trace_tau"]
            rise_tau = values["response_rise_tau"]
            decay_tau = rise_tau + values["response_decay_span"]
            a = math.exp(-delta / tau)
            at = math.exp(-delta / trace_tau)
            ar = math.exp(-delta / rise_tau)
            ad = math.exp(-delta / decay_tau)
            old_membrane = self._state["membrane"][i]
            old_input = self._state["recent_input"][i]
            old_activity = self._state["recent_activity"][i]
            old_rise = self._state["response_rise"][i]
            old_decay = self._state["response_decay"][i]
            recent_input = at * old_input + (1.0 - at) * abs(x)
            rise = ar * old_rise + (1.0 - ar) * x
            response = ad * old_decay + (1.0 - ad) * rise
            modulation_tanh = math.tanh(values["modulation_gain"] * recent_input)
            modulation = 1.0 + 0.5 * modulation_tanh
            peers = ((peer_sum - max(0.0, previous_activity[i])) / (self.neurons - 1)
                     if self.neurons > 1 else 0.0)
            competition = values["competition_gain"] * peers
            branch_contribution = 0.0
            branch_terms = {}
            if best_pick:
                for branch in range(2):
                    prefix = "branch" + str(branch)
                    branch_tau = values[prefix + "_tau"]
                    ab = math.exp(-delta / branch_tau)
                    bx = _bounded(branches[branch][i])
                    route = values[prefix + "_route"]
                    old_branch = self._state[prefix][i]
                    branch_state = ab * old_branch + (1.0 - ab) * route * bx
                    branch_tanh = math.tanh(branch_state)
                    mix = values[prefix + "_mix"]
                    branch_contribution += mix * branch_tanh * 0.5
                    branch_terms[prefix] = (branch_tau, ab, bx, route, old_branch, branch_tanh, mix)
                    next_state[prefix][i] = branch_state
            drive = (response * modulation + branch_contribution
                     - values["adaptation_gain"] * old_activity - competition)
            raw_potential = a * old_membrane + (1.0 - a) * drive
            potential = _bounded(raw_potential)
            activity = math.tanh(potential / threshold)
            spikes = math.floor(max(0.0, potential) / threshold)
            if next_counts[i] > (1 << 64) - 1 - spikes:
                raise OverflowError("Ultra dynamics spike counter is full")
            next_spikes[i] = spikes
            next_counts[i] += spikes
            next_state["membrane"][i] = potential - spikes * threshold
            next_state["response_rise"][i] = rise
            next_state["response_decay"][i] = response
            next_state["recent_input"][i] = recent_input
            next_state["recent_activity"][i] = at * old_activity + (1.0 - at) * activity
            next_state["activity"][i] = activity
            next_state["modulation"][i] = modulation
            next_state["competition"][i] = competition

            # Local partial derivatives use normalized signed control coordinates.
            # Trace accumulation carries responsibility into later outcomes.
            response_rise_derivative = (ar * delta / (rise_tau * rise_tau)
                                        * self._span("response_rise_tau") * (old_rise - x))
            decay_rise_derivative = (ad * delta / (decay_tau * decay_tau)
                                     * self._span("response_rise_tau") * (old_decay - rise)
                                     + (1.0 - ad) * response_rise_derivative)
            decay_span_derivative = (ad * delta / (decay_tau * decay_tau)
                                     * self._span("response_decay_span") * (old_decay - rise))
            input_trace_derivative = (at * delta / (trace_tau * trace_tau)
                                      * self._span("trace_tau") * (old_input - abs(x)))
            modulation_slope = 0.5 * (1.0 - modulation_tanh * modulation_tanh)
            partials = {
                "integration_tau": (a * delta / (tau * tau) * self._span("integration_tau")
                                    * (old_membrane - drive)),
                "threshold": 0.0,
                "adaptation_gain": -(1.0 - a) * old_activity * self._span("adaptation_gain"),
                "trace_tau": ((1.0 - a) * response * modulation_slope
                              * values["modulation_gain"] * input_trace_derivative),
                "response_rise_tau": (1.0 - a) * modulation * decay_rise_derivative,
                "response_decay_span": (1.0 - a) * modulation * decay_span_derivative,
                "modulation_gain": ((1.0 - a) * response * modulation_slope * recent_input
                                    * self._span("modulation_gain")),
                "competition_gain": -(1.0 - a) * peers * self._span("competition_gain"),
            }
            for prefix, terms in branch_terms.items():
                branch_tau, ab, bx, route, old_branch, branch_tanh, mix = terms
                branch_slope = (1.0 - a) * 0.5 * mix * (1.0 - branch_tanh * branch_tanh)
                partials[prefix + "_tau"] = (branch_slope * ab * delta / (branch_tau * branch_tau)
                                             * self._span(prefix + "_tau") * (old_branch - route * bx))
                partials[prefix + "_route"] = branch_slope * (1.0 - ab) * bx * self._span(prefix + "_route")
                partials[prefix + "_mix"] = (1.0 - a) * 0.5 * branch_tanh * self._span(prefix + "_mix")
            output_slope = (1.0 - activity * activity) / threshold
            for name, partial in partials.items():
                derivative = output_slope * partial if raw_potential == potential else 0.0
                if name == "threshold":
                    derivative = (-(1.0 - activity * activity) * potential / (threshold * threshold)
                                  * self._span("threshold"))
                credit = eligibility_decay * self._eligibility[name][i] + derivative * _ELIGIBILITY_SCALE
                next_eligibility[name][i] = int(_bounded(round(credit), -32767, 32767))

        # Publish together only after every vector component succeeds.
        self._state, self._eligibility = next_state, next_eligibility
        self._spikes, self._spike_counts = next_spikes, next_counts
        self._step += 1
        self._last_best_pick = best_pick
        self._last_delta = delta
        return self._output()

    def learn(self, error: Sequence[float]) -> dict[str, int]:
        """Commit one bounded local update; positive error asks for more activity.

        Quantization remainder is persistent integer state.  Small valid updates
        therefore accumulate instead of being discarded, with no float master
        control.  No change is committed for branch controls outside Best Pick.
        """
        errors = self._vector(error, "error")
        if self._step == 0:
            raise RuntimeError("local learning requires an advanced transition")
        if self._learned_step == self._step:
            raise RuntimeError("this transition already committed local learning")
        changed = {}
        for name, codes in self._controls.items():
            if name in _BRANCH_CONTROLS and not self._last_best_pick:
                continue
            count = 0
            for i in range(self.neurons):
                credit = self._eligibility[name][i] / _ELIGIBILITY_SCALE
                delta = self.learning_rate * _bounded(errors[i]) * credit * _LEVELS
                accumulated = self._updates[name][i] + round(delta * _UPDATE_SCALE)
                code_step = math.trunc(accumulated / _UPDATE_SCALE)
                replacement = int(_bounded(codes[i] + code_step, -_LEVELS, _LEVELS))
                remainder = accumulated - code_step * _UPDATE_SCALE
                if replacement != codes[i] + code_step:
                    remainder = 0  # Do not accumulate outward windup at a bound.
                count += replacement != codes[i]
                codes[i] = replacement
                self._updates[name][i] = remainder
            changed[name] = count
        self._learned_step = self._step
        return changed

    def reset_activity(self) -> None:
        """Explicitly reset activity, retaining all learned codes and remainders."""
        self._state = {name: array("f", [1.0 if name == "modulation" else 0.0]) * self.neurons
                       for name in _STATE_RANGES}
        self._eligibility = {name: array("h", [0]) * self.neurons for name in _CONTROL_RANGES}
        self._spikes = array("I", [0]) * self.neurons
        self._spike_counts = array("Q", [0]) * self.neurons
        self._step, self._learned_step = 0, -1
        self._last_best_pick, self._last_delta = False, 0.0

    def frontier(self) -> dict[str, object]:
        """Detached coordinator evidence for the current causal/learning boundary."""
        return {"step": self._step, "learned_step": self._learned_step,
                "learning_pending": self._step > 0 and self._learned_step != self._step,
                "activity": tuple(self._state["activity"]),
                "best_pick": self._last_best_pick, "delta": self._last_delta}

    def capture(self) -> dict[str, bytes]:
        """Portable, detached complete checkpoint of learned and transient state."""
        captured = {"header": _HEADER.pack(_MAGIC, _VERSION, self.neurons, self.seed,
                                           self._step, self._learned_step, self.learning_rate,
                                           self._last_best_pick, self._last_delta)}
        for category, fields in (("controls", self._controls), ("updates", self._updates),
                                 ("eligibility", self._eligibility), ("activity", self._state)):
            captured.update({category + "/" + name: _wire_bytes(values) for name, values in fields.items()})
        captured["spikes"] = _wire_bytes(self._spikes)
        captured["spike_counts"] = _wire_bytes(self._spike_counts)
        return captured

    def restore(self, snapshot: Mapping[str, bytes]) -> None:
        """Validate the entire capture before replacing any owned state."""
        expected = {"header", "spikes", "spike_counts"}
        expected.update(category + "/" + name for category in ("controls", "updates", "eligibility")
                        for name in _CONTROL_RANGES)
        expected.update("activity/" + name for name in _STATE_RANGES)
        if not isinstance(snapshot, Mapping) or set(snapshot) != expected:
            raise ValueError("Ultra dynamics snapshot has missing or unknown fields")
        header = snapshot["header"]
        if not isinstance(header, bytes) or len(header) != _HEADER.size:
            raise ValueError("Ultra dynamics header is invalid")
        magic, version, neurons, seed, step, learned_step, rate, best_pick, delta = _HEADER.unpack(header)
        if magic != _MAGIC or version != _VERSION or neurons != self.neurons:
            raise ValueError("Ultra dynamics snapshot architecture is incompatible")
        if not math.isfinite(rate) or not 0.0 <= rate <= 1.0:
            raise ValueError("Ultra dynamics learning rate is invalid")
        if (not math.isfinite(delta) or delta < 0.0 or step >= (1 << 63)
                or not -1 <= learned_step <= step):
            raise ValueError("Ultra dynamics transition metadata is invalid")
        if _HEADER.pack(magic, version, neurons, seed, step, learned_step, rate, best_pick, delta) != header:
            raise ValueError("Ultra dynamics header encoding is not canonical")
        if (step == 0 and (learned_step != -1 or delta != 0.0 or best_pick)) or (step > 0 and delta == 0.0):
            raise ValueError("Ultra dynamics transition boundary is invalid")
        controls, updates, eligibility, state = {}, {}, {}, {}
        for name in _CONTROL_RANGES:
            controls[name] = _wire_array("b", snapshot["controls/" + name], self.neurons, name)
            updates[name] = _wire_array("h", snapshot["updates/" + name], self.neurons, name)
            eligibility[name] = _wire_array("h", snapshot["eligibility/" + name], self.neurons, name)
            if any(not -_LEVELS <= code <= _LEVELS for code in controls[name]):
                raise ValueError("Ultra dynamics control code is invalid")
            if any(not -_UPDATE_SCALE < value < _UPDATE_SCALE for value in updates[name]):
                raise ValueError("Ultra dynamics update remainder is invalid")
            if any(value == -32768 for value in eligibility[name]):
                raise ValueError("Ultra dynamics eligibility is invalid")
        for name, (lower, upper) in _STATE_RANGES.items():
            state[name] = _wire_array("f", snapshot["activity/" + name], self.neurons, name)
            if any(not math.isfinite(value) or not lower <= value <= upper for value in state[name]):
                raise ValueError("Ultra dynamics activity is invalid: " + name)
        spikes = _wire_array("I", snapshot["spikes"], self.neurons, "spikes")
        counts = _wire_array("Q", snapshot["spike_counts"], self.neurons, "spike_counts")
        max_spikes = math.floor(_STATE_LIMIT / _CONTROL_RANGES["threshold"][0])
        if any(value > max_spikes or value > counts[i] for i, value in enumerate(spikes)):
            raise ValueError("Ultra dynamics spike counters are invalid")
        self.seed, self.learning_rate = seed, rate
        self._step, self._learned_step = step, learned_step
        self._last_best_pick, self._last_delta = best_pick, delta
        self._controls, self._updates, self._eligibility = controls, updates, eligibility
        self._state, self._spikes, self._spike_counts = state, spikes, counts

    def fork(self) -> UltraNeuronDynamics:
        """Deep branch-owned state; neither activity nor later learning aliases."""
        result = UltraNeuronDynamics(self.neurons, seed=self.seed, learning_rate=self.learning_rate)
        result.restore(self.capture())
        return result

    def inventory(self) -> dict[str, object]:
        """Complete payload inventory with learned versus runtime separation.

        ``python_overhead_bytes`` additionally reports the shallow resident size
        of all owned containers/arrays/scalars without counting payload twice.
        Callers must budget both this and working-copy/output scratch; this small
        reference owner does not pretend its Python representation is packed GPU
        storage.  Snapshot copies and per-call scratch are not persistent state.
        """
        buffers = []
        for category, fields in (("controls", self._controls), ("updates", self._updates),
                                 ("eligibility", self._eligibility), ("activity", self._state)):
            for name, values in fields.items():
                buffers.append({"name": category + "/" + name, "bytes": len(values) * values.itemsize,
                                "kind": "learned" if category in ("controls", "updates") else "transient"})
        buffers.extend(({"name": "spikes", "bytes": len(self._spikes) * self._spikes.itemsize, "kind": "transient"},
                        {"name": "spike_counts", "bytes": len(self._spike_counts) * self._spike_counts.itemsize,
                         "kind": "transient"},
                        {"name": "header", "bytes": _HEADER.size, "kind": "metadata"}))
        payload = sum(item["bytes"] for item in buffers)
        containers = [self, self.__dict__, self._controls, self._updates, self._eligibility, self._state]
        arrays = [*self._controls.values(), *self._updates.values(), *self._eligibility.values(),
                  *self._state.values(), self._spikes, self._spike_counts]
        scalars = [self.neurons, self.seed, self.learning_rate, self._step, self._learned_step,
                   self._last_best_pick, self._last_delta]
        seen = set()
        resident = 0
        for item in [*containers, *arrays, *scalars]:
            if id(item) not in seen:
                resident += sys.getsizeof(item)
                seen.add(id(item))
        return {"buffers": tuple(buffers), "payload_bytes": payload,
                "learned_bytes": sum(item["bytes"] for item in buffers if item["kind"] == "learned"),
                "transient_bytes": sum(item["bytes"] for item in buffers if item["kind"] == "transient"),
                "metadata_bytes": _HEADER.size,
                "python_overhead_bytes": max(0, resident - (payload - _HEADER.size)),
                "resident_bytes": resident,
                "scratch_payload_upper_bound": payload * 2,
                "snapshot_payload_bytes": payload}


__all__ = ["UltraDynamicsOutput", "UltraNeuronDynamics"]
