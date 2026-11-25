"""Ultra-owned learned transitions over compact observed feature embeddings.

Three real 26-level packed projections learn spatial representations, state
changes and relative spatial changes. This is not an outside model or an action
executor. Predictions are explicitly unverified; only a later observed outcome
can commit credit, once, to a registered real-action ticket. Hypothetical scores
never become observed evidence. Spatial outputs are relative latent features in
an explicit reference frame, not fabricated physical/GPS coordinates.

All floating vectors are activity or bounded reference embeddings. Learned
authority stays in UltraConnectionMatrix; int16 credit remainders are local
activity, not floating master weights. A host must still integrate these owners
with actual sensory/action boundaries and account for its own tensor adapters.
"""
from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, replace
import hashlib
from itertools import islice
import json
import math
from numbers import Real
import random
import sys
import threading
from typing import Mapping, Sequence

from .ultra_connections import UltraConnectionMatrix, UltraEligibility
from .ultra_temporal import ResourceHooks, UltraTemporalPause


FORMAT = "omni-ultra-observed-transitions"
VERSION = 1
_COUNTER_MAX = (1 << 63) - 1
_CREDIT_UNIT = 1024
_FIELDS = {"format", "version", "owner_id", "state_width", "action_width", "spatial_width",
           "max_pending", "max_credited", "learning_rate", "revision", "next_ordinal",
           "heads", "eligibility", "calibration", "pending", "credited"}


def _record(value, fields, label):
    if not isinstance(value, Mapping) or set(value) != set(fields):
        raise ValueError("invalid " + label + " fields")
    return value


def _counter(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= _COUNTER_MAX:
        raise ValueError(label + " must be a bounded nonnegative integer")
    return value


def _identifier(value, label):
    if (not isinstance(value, str) or not value or len(value) > 256 or
            any(ord(char) < 32 for char in value)):
        raise ValueError(label + " must be a stable nonempty identifier")
    return value


def _number(value, label, lower=None, upper=None):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(label + " must be finite numeric data")
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(label + " must be finite numeric data") from error
    if not math.isfinite(result) or (lower is not None and result < lower) or (upper is not None and result > upper):
        raise ValueError(label + " is outside its finite numeric range")
    return result


def _vector(value, width, label, *, limit=1.0):
    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError(label + " must be an embedding vector")
    try:
        values = tuple(islice(iter(value), width + 1))
    except TypeError as error:
        raise ValueError(label + " must be an embedding vector") from error
    if len(values) != width:
        raise ValueError(label + " has the wrong embedding width")
    return tuple(_number(item, label, -limit, limit) for item in values)


def _reference(value):
    if type(value) not in (list, tuple) or len(value) != 2:
        raise ValueError("observed provenance requires a session/sequence reference")
    return _identifier(value[0], "observation session"), _counter(value[1], "observation sequence")


def _array_bytes(values):
    if values.itemsize == 2 and sys.byteorder != "little":
        values = array("h", values)
        values.byteswap()
    return values.tobytes()


def _credit_array(data, length):
    if type(data) is not bytes or len(data) != 2 * length:
        raise ValueError("predictive eligibility has an invalid byte inventory")
    result = array("h")
    result.frombytes(data)
    if sys.byteorder != "little":
        result.byteswap()
    if any(abs(value) > 32767 for value in result):
        raise ValueError("predictive eligibility has an invalid credit code")
    return result


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _ticket_digest(prediction):
    # Owner authorization is checked separately. Keeping the historical digest
    # independent of owner rebinding allows an isolated fork to preserve its
    # already-credited exactly-once ledger without keeping raw inputs forever.
    state = asdict(prediction)
    state.pop("owner_id")
    return _digest(state)


@dataclass(frozen=True)
class UltraActionPrediction:
    owner_id: str
    action_id: str
    ordinal: int
    revision: int
    origin_observation: tuple[str, int]
    simulated: bool
    predicted_state: tuple[float, ...]
    predicted_spatial_delta: tuple[float, ...] | None
    spatial_frame: str | None
    state_uncertainty: float
    spatial_uncertainty: float | None

    @property
    def verified(self):
        return False

    @property
    def uncertainty(self):
        return max(self.state_uncertainty, self.spatial_uncertainty or 0.0)


@dataclass(frozen=True)
class UltraOutcomeCredit:
    owner_id: str
    action_id: str
    ordinal: int
    status: str
    origin_observation: tuple[str, int]
    outcome_observation: tuple[str, int] | None
    prediction_revision: int
    revision: int
    state_error: float
    spatial_error: float | None
    spatial_comparable: bool
    changed_contacts: int


@dataclass(frozen=True)
class _Pending:
    state: tuple[float, ...]
    action: tuple[float, ...]
    spatial: tuple[float, ...] | None
    inputs: tuple[float, ...]
    spatial_latent: tuple[float, ...]
    prediction: UltraActionPrediction
    lease: object


@dataclass(frozen=True)
class _Credited:
    ticket_sha256: str
    outcome_sha256: str
    report: UltraOutcomeCredit
    lease: object


class UltraPredictiveState:
    """One brain/region/stream's predictive representations and outcome ledger.

    Inputs are normalized embeddings in [-1,1], not raw content. Spatial
    features additionally require a stable frame identifier; a frame change
    disables only that cross-frame displacement target. Uncertainty is an
    observed normalized RMS residual with an explicit unseen-data prior, not a
    claimed probability that a predicted fact or action will be correct.
    """

    def __init__(self, owner_id: str, state_width: int, action_width: int, spatial_width: int,
                 *, max_pending: int, max_credited: int, seed: int = 0,
                 learning_rate: float = 0.25, resources: ResourceHooks | None = None):
        self._configure(owner_id, state_width, action_width, spatial_width, max_pending,
                        max_credited, learning_rate, resources)
        _counter(seed, "prediction seed")
        lease = self.resources.acquire(self.required_payload_bytes(state_width, action_width, spatial_width),
                                       "Ultra predictive packed authority and local activity")
        try:
            rng = random.Random(seed)
            for name, (rows, columns) in self._shapes.items():
                # A local RNG gives the spatial encoder non-identical receptive
                # fields. No semantic roles, coordinates or concepts are fixed.
                signs = (rng.choice((-1, 0, 1)) for _ in range(rows * columns)) if name == "spatial_encoder" else (0 for _ in range(rows * columns))
                self._heads[name] = UltraConnectionMatrix.from_values(rows, columns, signs)
                self._eligibility[name] = array("h", [0]) * (rows * columns)
        except BaseException:
            lease.release()
            raise
        self._resident_lease = lease

    def _configure(self, owner, state_width, action_width, spatial_width,
                   max_pending, max_credited, learning_rate, resources):
        self.owner_id = _identifier(owner, "prediction owner")
        self.state_width = _counter(state_width, "state width", 1)
        self.action_width = _counter(action_width, "action width", 1)
        self.spatial_width = _counter(spatial_width, "spatial width", 1)
        self.max_pending = _counter(max_pending, "pending action capacity", 1)
        self.max_credited = _counter(max_credited, "credited action capacity", 1)
        self.learning_rate = _number(learning_rate, "predictive learning rate", 0, 1)
        self.resources = resources or ResourceHooks()
        self.input_width = 2 * state_width + action_width + 2
        _counter(self.input_width, "predictive input width", 1)
        self._shapes = {"spatial_encoder": (state_width, spatial_width + 1),
                        "transition": (state_width, self.input_width),
                        "spatial_transition": (spatial_width, self.input_width)}
        self._heads, self._eligibility = {}, {}
        self._pending, self._credited = {}, {}
        self._calibration = {"state_count": 0, "state_squared_error": 0.0,
                             "spatial_count": 0, "spatial_squared_error": 0.0}
        self._resident_lease = None
        self.revision = self.next_ordinal = 0
        self._closed = False
        self._lock = threading.RLock()

    @staticmethod
    def required_payload_bytes(state_width, action_width, spatial_width):
        for value in (state_width, action_width, spatial_width):
            _counter(value, "predictive width", 1)
        inputs = 2 * state_width + action_width + 2
        shapes = ((state_width, spatial_width + 1), (state_width, inputs), (spatial_width, inputs))
        return 4096 + sum(rows * sum((columns * bits + 7) // 8 for bits in (2, 5, 4)) +
                          2 * rows * columns + 1024 for rows, columns in shapes)

    def _open(self):
        if self._closed:
            raise RuntimeError("Ultra predictive owner is closed")

    def _spatial(self, values, frame):
        if values is None:
            if frame is not None:
                raise ValueError("a spatial frame requires observed spatial features")
            return None, None
        return _vector(values, self.spatial_width, "spatial features"), _identifier(frame, "spatial frame")

    def _uncertainty(self, kind):
        return math.sqrt((1.0 + self._calibration[kind + "_squared_error"]) /
                         (1.0 + self._calibration[kind + "_count"]))

    def _pending_bytes(self, action_id):
        return 2048 + 4 * len(action_id) + 64 * (4 * self.state_width + self.action_width + self.spatial_width + 2)

    def _credit_bytes(self, action_id):
        return 2048 + 4 * len(action_id)

    def _scratch_bytes(self):
        largest_transaction = min(4096, max(len(values) for values in self._eligibility.values()))
        # Codec transactions retain endpoint-checked Python records and target
        # sets in addition to packed candidate streams and compact residuals.
        return 4096 + largest_transaction * 512 + sum(matrix.packed_authoritative_bytes * 3 +
                          len(self._eligibility[name]) * 8 for name, matrix in self._heads.items())

    def predict(self, action_id: str, state: Sequence[Real], action: Sequence[Real], *,
                observation_id: tuple[str, int], spatial_features=None,
                spatial_frame: str | None = None, simulated: bool = False) -> UltraActionPrediction:
        action_id = _identifier(action_id, "action identity")
        state = _vector(state, self.state_width, "observed state")
        action = _vector(action, self.action_width, "action embedding")
        origin = _reference(observation_id)
        spatial, frame = self._spatial(spatial_features, spatial_frame)
        if type(simulated) is not bool:
            raise ValueError("simulation scope must be explicit boolean data")
        with self._lock:
            self._open()
            if not simulated and action_id in self._credited:
                raise ValueError("an already credited action identity cannot be reused")
            previous = self._pending.get(action_id) if not simulated else None
            if previous is not None:
                if (previous.state, previous.action, previous.spatial, previous.prediction.spatial_frame,
                    previous.prediction.origin_observation) != (state, action, spatial, frame, origin):
                    raise ValueError("an action identity was retried with conflicting input provenance")
                return previous.prediction
            if not simulated and len(self._pending) >= self.max_pending:
                raise UltraTemporalPause("Ultra action predictions await pending-ledger allocation")
            _counter(self.next_ordinal + 1, "next prediction identity")
            lease = self.resources.acquire(self._pending_bytes(action_id),
                                           "Ultra simulated prediction scratch" if simulated else "Ultra pending observed-action embedding")
            try:
                if spatial is None:
                    latent = (0.0,) * self.state_width
                else:
                    scale = 1 / math.sqrt(self.spatial_width + 1)
                    latent = tuple(math.tanh(value * scale) for value in
                                   self._heads["spatial_encoder"].forward([spatial + (1.0,)])[0])
                inputs = state + action + latent + (float(spatial is not None), 1.0)
                scale = 1 / math.sqrt(self.input_width)
                delta = self._heads["transition"].forward([inputs])[0]
                predicted = tuple(math.tanh(value + drive * scale) for value, drive in zip(state, delta))
                spatial_delta = (tuple(2 * math.tanh(value * scale) for value in
                                       self._heads["spatial_transition"].forward([inputs])[0])
                                 if spatial is not None else None)
                prediction = UltraActionPrediction(self.owner_id, action_id, self.next_ordinal, self.revision,
                    origin, simulated, predicted, spatial_delta, frame,
                    self._uncertainty("state"), self._uncertainty("spatial") if spatial is not None else None)
                if not simulated:
                    pending = _Pending(state, action, spatial, inputs, latent, prediction, lease)
                    self._pending[action_id] = pending
                self.next_ordinal += 1
            except BaseException:
                lease.release()
                raise
            if simulated:
                lease.release()
            return prediction

    def _errors(self, prediction, observed, spatial, frame, pending=None):
        state_error = tuple(wanted - actual for wanted, actual in zip(observed, prediction.predicted_state))
        comparable = (pending is not None and pending.spatial is not None and spatial is not None and
                      frame == prediction.spatial_frame)
        spatial_error = (tuple((after - before) - predicted for before, after, predicted in
                               zip(pending.spatial, spatial, prediction.predicted_spatial_delta)) if comparable else None)
        return state_error, spatial_error

    def _learn_matrix(self, matrix, previous_credit, inputs, errors):
        credits = array("h", previous_credit)
        entries, changes = [], 0
        contacts = ((row * matrix.columns + column, matrix.contact(row, column))
                    for row in range(matrix.rows) for column in range(matrix.columns))
        parallel = ((matrix.rows * matrix.columns + index, contact)
                    for index, contact in enumerate(matrix.parallel.iter_contacts()))
        for source in (contacts, parallel):
            for index, contact in source:
                drive = errors[contact.row] * inputs[contact.column] * self.learning_rate
                drive = max(-128.0, min(128.0, drive))
                credit = max(-32767, min(32767, credits[index] + round(drive * 4096)))
                threshold = _CREDIT_UNIT * (1 + contact.resistance)
                steps = abs(credit) // threshold
                if steps:
                    direction = 1 if credit > 0 else -1
                    weight = max(-26, min(26, contact.weight + direction * steps))
                    changes += int(weight != contact.weight)
                    entries.append(UltraEligibility(contact.row, contact.column,
                        direction * steps * (1 + contact.resistance), contact.contact_id))
                    credit -= direction * steps * threshold
                credits[index] = credit
                if len(entries) == 4096:
                    matrix = matrix.apply_eligibility(entries, outcome=1)
                    entries.clear()
        return matrix.apply_eligibility(entries, outcome=1), credits, changes

    def observe_outcome(self, prediction: UltraActionPrediction, state: Sequence[Real], *,
                        observation_id: tuple[str, int], spatial_features=None,
                        spatial_frame: str | None = None) -> UltraOutcomeCredit:
        if not isinstance(prediction, UltraActionPrediction) or prediction.owner_id != self.owner_id:
            raise ValueError("action outcome belongs to another predictive owner")
        if prediction.simulated:
            raise ValueError("a simulated prediction cannot receive observed-action credit")
        observed = _vector(state, self.state_width, "outcome state")
        outcome_ref = _reference(observation_id)
        spatial, frame = self._spatial(spatial_features, spatial_frame)
        if outcome_ref[0] == prediction.origin_observation[0] and outcome_ref[1] <= prediction.origin_observation[1]:
            raise ValueError("action credit requires an observation after its originating input")
        ticket_digest = _ticket_digest(prediction)
        outcome_digest = _digest([outcome_ref, observed, spatial, frame])
        with self._lock:
            self._open()
            previous = self._credited.get(prediction.action_id)
            if previous is not None:
                if previous.ticket_sha256 != ticket_digest or previous.outcome_sha256 != outcome_digest:
                    raise ValueError("an action outcome was replayed with conflicting evidence")
                return replace(previous.report, status="duplicate", changed_contacts=0)
            pending = self._pending.get(prediction.action_id)
            if pending is None or pending.prediction != prediction:
                raise ValueError("action outcome has no matching registered prediction ticket")
            if len(self._credited) >= self.max_credited:
                raise UltraTemporalPause("Ultra outcome identities await durable-ledger allocation")
            _counter(self.revision + 1, "predictive revision")
            credit_lease = self.resources.acquire(self._credit_bytes(prediction.action_id),
                                                  "Ultra exactly-once observed outcome identity")
            scratch = None
            try:
                scratch = self.resources.acquire(self._scratch_bytes(), "Ultra local predictive credit transaction")
                state_error, spatial_error = self._errors(prediction, observed, spatial, frame, pending)
                scale = 1 / math.sqrt(self.input_width)
                # Bounded-output cross-entropy credit is proportional to the
                # residual in logit space. Do not multiply by tanh's derivative
                # again: that would strand a wrong saturated prediction with
                # effectively no corrective signal.
                state_drive = tuple(error * scale for error in state_error)
                spatial_drive = (tuple(error * 0.5 * scale for error in spatial_error)
                                 if spatial_error is not None else (0.0,) * self.spatial_width)
                # This is delayed local teaching, not a claim of exact BPTT
                # through an older revision. Its origin and both revisions are
                # retained in the credit receipt.
                feedback = self._heads["transition"].input_gradient([state_drive])[0]
                if spatial_error is not None:
                    extra = self._heads["spatial_transition"].input_gradient([spatial_drive])[0]
                    feedback = tuple(left + right for left, right in zip(feedback, extra))
                start = self.state_width + self.action_width
                encoder_drive = tuple(feedback[start + index] * (1 - value * value) /
                                      math.sqrt(self.spatial_width + 1)
                                      for index, value in enumerate(pending.spatial_latent))
                heads, eligibility, changed = dict(self._heads), dict(self._eligibility), 0
                for name, inputs, errors, enabled in (
                    ("transition", pending.inputs, state_drive, True),
                    ("spatial_transition", pending.inputs, spatial_drive, spatial_error is not None),
                    ("spatial_encoder", (() if pending.spatial is None else pending.spatial + (1.0,)),
                     encoder_drive, pending.spatial is not None)):
                    if enabled:
                        heads[name], eligibility[name], count = self._learn_matrix(
                            self._heads[name], self._eligibility[name], inputs, errors)
                        changed += count
                calibration = dict(self._calibration)
                for kind, errors, normalization in (("state", state_error, 2), ("spatial", spatial_error, 4)):
                    if errors is not None:
                        count = _counter(calibration[kind + "_count"] + len(errors), "calibration samples")
                        squared = calibration[kind + "_squared_error"] + math.fsum((error / normalization)**2 for error in errors)
                        calibration[kind + "_count"], calibration[kind + "_squared_error"] = count, squared
                report = UltraOutcomeCredit(self.owner_id, prediction.action_id, prediction.ordinal,
                    "credited", prediction.origin_observation, outcome_ref, prediction.revision, self.revision + 1,
                    math.sqrt(math.fsum(value * value for value in state_error) / self.state_width),
                    None if spatial_error is None else math.sqrt(math.fsum(value * value for value in spatial_error) / self.spatial_width),
                    spatial_error is not None, changed)
                pending_map, credited_map = dict(self._pending), dict(self._credited)
                pending_map.pop(prediction.action_id)
                credited_map[prediction.action_id] = _Credited(ticket_digest, outcome_digest, report, credit_lease)
            except BaseException:
                credit_lease.release()
                raise
            finally:
                if scratch is not None:
                    scratch.release()
            pending.lease.release()
            self._heads, self._eligibility = heads, eligibility
            self._pending, self._credited = pending_map, credited_map
            self._calibration = calibration
            self.revision += 1
            return report

    def score_simulation(self, prediction: UltraActionPrediction, hypothetical_state: Sequence[Real]) -> UltraOutcomeCredit:
        if not isinstance(prediction, UltraActionPrediction) or prediction.owner_id != self.owner_id:
            raise ValueError("simulation score belongs to another predictive owner")
        target = _vector(hypothetical_state, self.state_width, "simulated state")
        with self._lock:
            self._open()
            error = math.sqrt(math.fsum((wanted - actual)**2 for wanted, actual in
                                       zip(target, prediction.predicted_state)) / self.state_width)
            return UltraOutcomeCredit(self.owner_id, prediction.action_id, prediction.ordinal, "simulated",
                prediction.origin_observation, None, prediction.revision, self.revision,
                error, None, False, 0)

    def snapshot(self):
        with self._lock:
            self._open()
            return {"format": FORMAT, "version": VERSION, "owner_id": self.owner_id,
                "state_width": self.state_width, "action_width": self.action_width,
                "spatial_width": self.spatial_width, "max_pending": self.max_pending,
                "max_credited": self.max_credited, "learning_rate": self.learning_rate,
                "revision": self.revision, "next_ordinal": self.next_ordinal,
                "heads": {name: matrix.snapshot() for name, matrix in self._heads.items()},
                "eligibility": {name: _array_bytes(values) for name, values in self._eligibility.items()},
                "calibration": dict(self._calibration),
                "pending": [{"state": item.state, "action": item.action, "spatial": item.spatial,
                    "inputs": item.inputs, "spatial_latent": item.spatial_latent,
                    "prediction": asdict(item.prediction)} for item in self._pending.values()],
                "credited": [{"ticket_sha256": item.ticket_sha256, "outcome_sha256": item.outcome_sha256,
                    "report": asdict(item.report)} for item in self._credited.values()]}

    capture = snapshot

    def fork(self, owner_id: str):
        """Rebind private mutable state; immutable packed bytes may be shared."""
        owner_id = _identifier(owner_id, "fork owner")
        state = self.snapshot()
        state["owner_id"] = owner_id
        for item in state["pending"]:
            item["prediction"]["owner_id"] = owner_id
        for item in state["credited"]:
            item["report"]["owner_id"] = owner_id
        return self.restore(state, owner_id=owner_id, resources=self.resources)

    @classmethod
    def restore(cls, value, *, owner_id: str, resources: ResourceHooks | None = None):
        state = _record(value, _FIELDS, "Ultra predictive snapshot")
        if (state["format"] != FORMAT or type(state["version"]) is not int or state["version"] != VERSION
                or state["owner_id"] != owner_id):
            raise ValueError("Ultra predictive snapshot has another owner or unsupported format")
        result = cls.__new__(cls)
        result._configure(owner_id, state["state_width"], state["action_width"], state["spatial_width"],
                          state["max_pending"], state["max_credited"], state["learning_rate"], resources)
        result.revision = _counter(state["revision"], "predictive revision")
        result.next_ordinal = _counter(state["next_ordinal"], "next predictive ordinal")
        heads = _record(state["heads"], result._shapes, "predictive head inventory")
        traces = _record(state["eligibility"], result._shapes, "predictive eligibility inventory")
        # Reserve all authoritative byte streams and residuals before decoding
        # or allocating mutable residual arrays. The codec validates padding,
        # endpoint identities, sign codes and the strength codebook afterward.
        resident_size = 4096
        lengths = {}
        for name, (rows, columns) in result._shapes.items():
            snapshot = heads[name]
            if not isinstance(snapshot, Mapping) or snapshot.get("shape") not in ((rows, columns), [rows, columns]):
                raise ValueError("predictive head geometry differs from its owner")
            parallel = snapshot.get("parallel")
            if not isinstance(parallel, Mapping):
                raise ValueError("predictive parallel inventory is invalid")
            streams = [snapshot.get(key) for key in ("signs", "strengths", "resistance")]
            streams.extend(parallel.get(key) for key in ("endpoints", "signs", "strengths", "resistance"))
            if any(type(stream) is not bytes for stream in streams) or len(streams[3]) % 24:
                raise ValueError("predictive packed streams must be immutable bytes")
            lengths[name] = rows * columns + len(streams[3]) // 24
            resident_size += sum(len(stream) for stream in streams) + lengths[name] * 2 + 1024
        try:
            result._resident_lease = result.resources.acquire(resident_size, "restore Ultra predictive authority and activity")
            for name in result._shapes:
                result._heads[name] = UltraConnectionMatrix.from_snapshot(heads[name])
                result._eligibility[name] = _credit_array(traces[name], lengths[name])
            calibration = _record(state["calibration"], result._calibration, "predictive calibration")
            for kind in ("state", "spatial"):
                count = _counter(calibration[kind + "_count"], "observed calibration count")
                squared = _number(calibration[kind + "_squared_error"], "observed calibration residual", 0)
                if squared > count + 1e-8:
                    raise ValueError("calibration residual exceeds the observed sample inventory")
                result._calibration[kind + "_count"], result._calibration[kind + "_squared_error"] = count, squared
            pending, credited = state["pending"], state["credited"]
            if (not isinstance(pending, list) or len(pending) > result.max_pending or
                    not isinstance(credited, list) or len(credited) > result.max_credited):
                raise ValueError("predictive action inventory exceeds its owned capacity")
            ordinals = set()
            for item in pending:
                item = _record(item, {"state", "action", "spatial", "inputs", "spatial_latent", "prediction"}, "pending prediction")
                prediction = result._read_prediction(item["prediction"])
                if prediction.action_id in result._pending or prediction.ordinal in ordinals or prediction.simulated:
                    raise ValueError("pending prediction identity is duplicated or simulated")
                ordinals.add(prediction.ordinal)
                lease = result.resources.acquire(result._pending_bytes(prediction.action_id), "restore Ultra pending action embedding")
                try:
                    spatial, frame = result._spatial(item["spatial"], prediction.spatial_frame)
                    inputs = _vector(item["inputs"], result.input_width, "predictive eligibility input")
                    entry = _Pending(_vector(item["state"], result.state_width, "pending state"),
                        _vector(item["action"], result.action_width, "pending action"), spatial,
                        inputs, _vector(item["spatial_latent"], result.state_width, "pending spatial embedding"), prediction, lease)
                    expected = entry.state + entry.action + entry.spatial_latent + (float(spatial is not None), 1.0)
                    if inputs != expected or (spatial is None and any(entry.spatial_latent)):
                        raise ValueError("pending predictive eligibility disagrees with its originating input")
                    result._pending[prediction.action_id] = entry
                except BaseException:
                    lease.release()
                    raise
            for credit_index, item in enumerate(credited):
                item = _record(item, {"ticket_sha256", "outcome_sha256", "report"}, "credited action")
                report = result._read_report(item["report"])
                if report.revision != credit_index + 1:
                    raise ValueError("observed credit receipts must preserve their committed order")
                if report.action_id in result._pending or report.action_id in result._credited or report.ordinal in ordinals:
                    raise ValueError("credited predictive identity is duplicated")
                ordinals.add(report.ordinal)
                digests = item["ticket_sha256"], item["outcome_sha256"]
                if any(not isinstance(digest, str) or len(digest) != 64 or
                       any(char not in "0123456789abcdef" for char in digest) for digest in digests):
                    raise ValueError("credited predictive evidence hash is invalid")
                lease = result.resources.acquire(result._credit_bytes(report.action_id), "restore Ultra credited action identity")
                result._credited[report.action_id] = _Credited(*digests, report, lease)
            reports = [entry.report for entry in result._credited.values()]
            if result.revision != len(reports):
                raise ValueError("predictive revision disagrees with its observed credit inventory")
            expected = {"state_count": len(reports) * result.state_width,
                        "spatial_count": sum(report.spatial_comparable for report in reports) * result.spatial_width,
                        "state_squared_error": math.fsum(report.state_error**2 * result.state_width / 4 for report in reports),
                        "spatial_squared_error": math.fsum(report.spatial_error**2 * result.spatial_width / 16
                                                          for report in reports if report.spatial_comparable)}
            for key, expected_value in expected.items():
                if not math.isclose(result._calibration[key], expected_value, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError("predictive uncertainty disagrees with its observed evidence")
        except BaseException:
            result.close()
            raise
        return result

    def _read_prediction(self, value):
        fields = _record(value, UltraActionPrediction.__dataclass_fields__, "action prediction ticket")
        if fields["owner_id"] != self.owner_id or type(fields["simulated"]) is not bool:
            raise ValueError("action prediction ticket has another owner or invalid scope")
        ordinal = _counter(fields["ordinal"], "prediction ordinal")
        revision = _counter(fields["revision"], "prediction revision")
        if ordinal >= self.next_ordinal or revision > self.revision:
            raise ValueError("action prediction ticket is ahead of its owner")
        frame = fields["spatial_frame"]
        spatial = fields["predicted_spatial_delta"]
        uncertainty = fields["spatial_uncertainty"]
        if spatial is None:
            if frame is not None or uncertainty is not None:
                raise ValueError("unknown spatial prediction has a fabricated frame or uncertainty")
        else:
            frame = _identifier(frame, "spatial frame")
            spatial = _vector(spatial, self.spatial_width, "predicted spatial delta", limit=2)
            uncertainty = _number(uncertainty, "spatial uncertainty", 0, 1)
        return UltraActionPrediction(self.owner_id, _identifier(fields["action_id"], "action identity"), ordinal,
            revision, _reference(fields["origin_observation"]), fields["simulated"],
            _vector(fields["predicted_state"], self.state_width, "predicted state"), spatial, frame,
            _number(fields["state_uncertainty"], "state uncertainty", 0, 1), uncertainty)

    def _read_report(self, value):
        fields = _record(value, UltraOutcomeCredit.__dataclass_fields__, "observed credit receipt")
        if fields["owner_id"] != self.owner_id or fields["status"] != "credited":
            raise ValueError("only actual credited receipts belong in the outcome ledger")
        ordinal = _counter(fields["ordinal"], "credited ordinal")
        revision = _counter(fields["revision"], "credited revision", 1)
        prediction_revision = _counter(fields["prediction_revision"], "originating prediction revision")
        if ordinal >= self.next_ordinal or revision > self.revision or prediction_revision >= revision:
            raise ValueError("observed credit receipt is ahead of its owner")
        origin, outcome = _reference(fields["origin_observation"]), _reference(fields["outcome_observation"])
        if origin[0] == outcome[0] and outcome[1] <= origin[1]:
            raise ValueError("observed credit predates its originating input")
        comparable = fields["spatial_comparable"]
        spatial_error = fields["spatial_error"]
        if type(comparable) is not bool or comparable != (spatial_error is not None):
            raise ValueError("observed spatial credit has inconsistent provenance")
        return UltraOutcomeCredit(self.owner_id, _identifier(fields["action_id"], "credited action"), ordinal,
            "credited", origin, outcome, prediction_revision, revision,
            _number(fields["state_error"], "observed state error", 0, 2),
            None if spatial_error is None else _number(spatial_error, "observed spatial error", 0, 4),
            comparable, _counter(fields["changed_contacts"], "changed predictive contacts"))

    def close(self):
        with self._lock:
            if self._closed:
                return
            for entry in tuple(self._pending.values()) + tuple(self._credited.values()):
                entry.lease.release()
            if self._resident_lease is not None:
                self._resident_lease.release()
            self._pending.clear()
            self._credited.clear()
            self._heads.clear()
            self._eligibility.clear()
            self._closed = True
