"""Ultra-only reference-backed episodic indexing, replay and consolidation.

No neural runtime, files, external services or ordinary-tier memory paths are
imported or changed. Episodes own compact embeddings and authoritative source
references, never duplicate raw conversation/training text. An Ultra26 packed
transform learns how cues and context bind; uncommitted eligibility is explicit
activity state rather than a floating master-weight copy.

Consolidation requires a transactional host owner. Learning, the saved cursor
and its deduplication receipt must commit together; a plain callback cannot
provide that guarantee and is deliberately not accepted as a fallback.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import hashlib
from itertools import islice
import json
import math
from numbers import Real
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Protocol

from .ultra_connections import UltraConnectionMatrix, UltraConnectionUpdate, MAX_TILE_CONTACTS


EPISODIC_FORMAT = "omni-ultra-episodic"
EPISODIC_VERSION = 1
REPLAY_FORMAT = "omni-ultra-replay"
CONSOLIDATION_FORMAT = "omni-ultra-consolidation"
_PROVENANCE = frozenset({"observation", "imagination", "prediction"})
_MAX_EMBEDDING_DIMENSIONS = math.isqrt(MAX_TILE_CONTACTS) // 2
_INDEX_FIELDS = frozenset({"format", "version", "dimensions", "transform", "contexts", "episodes", "eligibility"})
_EPISODE_FIELDS = frozenset({"id", "source", "sourceDigest", "context", "stream", "sequence", "observedAt",
    "embedding", "provenance", "verified"})
_REPLAY_FIELDS = frozenset({"format", "version", "stream", "episodeIds", "fingerprints", "mode", "compression", "position"})
_JOB_FIELDS = frozenset({"format", "version", "id", "episodeIds", "fingerprints", "nextIndex", "pendingToken"})


class UltraEpisodicError(ValueError):
    """Malformed, unresolved or contradictory episodic authority."""


def _identifier(value, name: str) -> str:
    if type(value) is not str or not value or len(value.encode("utf-8")) > 4096 or "\x00" in value:
        raise UltraEpisodicError(f"{name} must be a nonempty bounded identifier/reference")
    return value


def _integer(value, name: str, minimum=0, maximum=(1 << 63) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise UltraEpisodicError(f"{name} has invalid integer bounds")
    return value


def _finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise UltraEpisodicError(f"{name} must be finite")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise UltraEpisodicError(f"{name} must be finite") from error
    if not math.isfinite(result):
        raise UltraEpisodicError(f"{name} must be finite")
    return result


def _embedding(values, *, dimensions: int | None = None):
    if type(values) not in (tuple, list):
        raise UltraEpisodicError("embedding must be an explicit bounded vector")
    if not 1 <= len(values) <= _MAX_EMBEDDING_DIMENSIONS or (dimensions is not None and len(values) != dimensions):
        raise UltraEpisodicError("embedding has an invalid dimension")
    return tuple(_finite(value, "embedding value") for value in values)


def _digest(value, name: str):
    if type(value) is not str or len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise UltraEpisodicError(f"{name} must be a lowercase SHA256 digest")
    return value


def _hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _lease(reserve, size: int, operation: str):
    if reserve is None:
        return nullcontext()
    if not callable(reserve):
        raise UltraEpisodicError("resource reservation hook must be callable")
    return reserve(size, operation)


def _check_source(episode, source_check):
    if not callable(source_check) or source_check(episode.source_ref, episode.source_digest) is not True:
        raise UltraEpisodicError("episode source reference/digest cannot be resolved")


@dataclass(frozen=True)
class EpisodeReference:
    episode_id: str
    source_ref: str
    source_digest: str
    context_id: str
    stream_id: str
    sequence: int
    observed_at: float
    embedding: tuple[float, ...]
    provenance: str = "observation"
    verified: bool = False

    def __post_init__(self):
        for value, name in ((self.episode_id, "episode identity"), (self.source_ref, "source reference"),
                (self.context_id, "context identity"), (self.stream_id, "stream identity")):
            _identifier(value, name)
        _digest(self.source_digest, "source digest")
        _integer(self.sequence, "sequence")
        object.__setattr__(self, "observed_at", _finite(self.observed_at, "observation timestamp"))
        object.__setattr__(self, "embedding", _embedding(self.embedding))
        if type(self.provenance) is not str or self.provenance not in _PROVENANCE:
            raise UltraEpisodicError("episode provenance is invalid")
        if type(self.verified) is not bool or (self.verified and self.provenance != "observation"):
            raise UltraEpisodicError("imagined/predicted episodes cannot become verified observations")

    def snapshot(self):
        return {"id": self.episode_id, "source": self.source_ref, "sourceDigest": self.source_digest,
            "context": self.context_id, "stream": self.stream_id, "sequence": self.sequence,
            "observedAt": self.observed_at, "embedding": self.embedding,
            "provenance": self.provenance, "verified": self.verified}

    @classmethod
    def from_snapshot(cls, value):
        if not isinstance(value, Mapping) or set(value) != _EPISODE_FIELDS:
            raise UltraEpisodicError("episode snapshot fields are invalid")
        return cls(value["id"], value["source"], value["sourceDigest"], value["context"], value["stream"],
            value["sequence"], value["observedAt"], value["embedding"], value["provenance"], value["verified"])

    def fingerprint(self):
        return _hash(self.snapshot())


@dataclass(frozen=True)
class ContextBinding:
    context_id: str
    embedding: tuple[float, ...]

    def __post_init__(self):
        _identifier(self.context_id, "context identity")
        object.__setattr__(self, "embedding", _embedding(self.embedding))


@dataclass(frozen=True)
class RecallHit:
    episode: EpisodeReference
    similarity: float

    @property
    def verified_observation(self):
        return self.episode.provenance == "observation" and self.episode.verified


@dataclass(frozen=True)
class IndexEligibility:
    row: int
    column: int
    value: float


@dataclass(frozen=True)
class UltraEpisodeIndex:
    dimensions: int
    transform: UltraConnectionMatrix
    contexts: tuple[ContextBinding, ...] = ()
    episodes: tuple[EpisodeReference, ...] = ()
    eligibility: tuple[IndexEligibility, ...] = ()
    _by_episode: Mapping = field(init=False, repr=False, compare=False)
    _by_context: Mapping = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        _integer(self.dimensions, "embedding dimensions", 1, _MAX_EMBEDDING_DIMENSIONS)
        width = self.dimensions * 2
        if not isinstance(self.transform, UltraConnectionMatrix) or self.transform.shape != (width, width):
            raise UltraEpisodicError("index transform geometry does not match content/context dimensions")
        if len(self.transform.parallel):
            raise UltraEpisodicError("index transform requires explicit base-contact eligibility ownership")
        if any(type(values) is not tuple for values in (self.contexts, self.episodes, self.eligibility)):
            raise UltraEpisodicError("index authority collections must be immutable tuples")
        context_ids = set()
        for context in self.contexts:
            if not isinstance(context, ContextBinding) or len(context.embedding) != self.dimensions:
                raise UltraEpisodicError("index context binding has invalid geometry")
            if context.context_id in context_ids:
                raise UltraEpisodicError("duplicate context identity")
            context_ids.add(context.context_id)
        identities, order = set(), set()
        for episode in self.episodes:
            if not isinstance(episode, EpisodeReference) or len(episode.embedding) != self.dimensions:
                raise UltraEpisodicError("index episode has invalid geometry")
            if episode.episode_id in identities or (episode.stream_id, episode.sequence) in order:
                raise UltraEpisodicError("duplicate episode identity or recorded sequence ordinal")
            if episode.context_id not in context_ids:
                raise UltraEpisodicError("episode references an unbound context")
            identities.add(episode.episode_id)
            order.add((episode.stream_id, episode.sequence))
        credits = set()
        for entry in self.eligibility:
            if not isinstance(entry, IndexEligibility):
                raise UltraEpisodicError("index eligibility has an invalid record")
            _integer(entry.row, "eligibility row", 0, width - 1)
            _integer(entry.column, "eligibility column", 0, width - 1)
            value = _finite(entry.value, "index eligibility")
            if not value or abs(value) >= self.transform.contact(entry.row, entry.column).resistance + 1:
                raise UltraEpisodicError("index eligibility must contain only unconsumed subthreshold credit")
            if (entry.row, entry.column) in credits:
                raise UltraEpisodicError("duplicate index eligibility target")
            credits.add((entry.row, entry.column))
        object.__setattr__(self, "_by_episode", MappingProxyType({episode.episode_id: episode for episode in self.episodes}))
        object.__setattr__(self, "_by_context", MappingProxyType({context.context_id: context for context in self.contexts}))

    @classmethod
    def create(cls, dimensions: int, *, reserve=None):
        _integer(dimensions, "embedding dimensions", 1, _MAX_EMBEDDING_DIMENSIONS)
        width = dimensions * 2
        estimate = width * sum((width * bits + 7) // 8 for bits in (2, 5, 4)) + 2048
        with _lease(reserve, estimate, "Ultra episodic transform authority"):
            transform = UltraConnectionMatrix.from_values(width, width,
                (int(row == column) for row in range(width) for column in range(width)))
            return cls(dimensions, transform)

    @property
    def estimated_resident_bytes(self):
        # Deliberately conservative admission allowance, not an assertion of
        # interpreter-exact Python object sizes. Raw source data is not owned.
        total = self.transform.packed_authoritative_bytes + self.transform.metadata_allowance_bytes
        total += sum(256 + len(item.context_id.encode("utf-8")) + 64 * self.dimensions for item in self.contexts)
        total += sum(768 + sum(len(value.encode("utf-8")) for value in
            (item.episode_id, item.source_ref, item.context_id, item.stream_id)) + 64 * self.dimensions for item in self.episodes)
        return total + len(self.eligibility) * 192

    def context(self, context_id):
        _identifier(context_id, "context identity")
        try:
            return self._by_context[context_id]
        except KeyError as error:
            raise UltraEpisodicError("context is not bound") from error

    def episode(self, episode_id):
        _identifier(episode_id, "episode identity")
        try:
            return self._by_episode[episode_id]
        except KeyError as error:
            raise UltraEpisodicError("episode identity does not exist") from error

    def bind_context(self, context: ContextBinding, *, reserve=None):
        if not isinstance(context, ContextBinding) or len(context.embedding) != self.dimensions:
            raise UltraEpisodicError("context binding geometry is invalid")
        for existing in self.contexts:
            if existing.context_id == context.context_id:
                if existing != context:
                    raise UltraEpisodicError("a recorded context identity cannot be rebound to different contents")
                return self
        with _lease(reserve, self.estimated_resident_bytes + 512 + 64 * self.dimensions + len(context.context_id.encode("utf-8")),
                    "Ultra episodic context binding"):
            return replace(self, contexts=self.contexts + (context,))

    def admit(self, episode: EpisodeReference, *, source_check: Callable, reserve=None):
        if not isinstance(episode, EpisodeReference) or len(episode.embedding) != self.dimensions:
            raise UltraEpisodicError("episode geometry is invalid")
        self.context(episode.context_id)
        for existing in self.episodes:
            if existing.episode_id == episode.episode_id:
                if existing != episode:
                    raise UltraEpisodicError("episode identity cannot be overwritten")
                _check_source(episode, source_check)
                return self
            if (existing.stream_id, existing.sequence) == (episode.stream_id, episode.sequence):
                raise UltraEpisodicError("recorded sequence ordinal is already occupied")
        _check_source(episode, source_check)
        estimate = self.estimated_resident_bytes + 1024 + 64 * self.dimensions + sum(len(value.encode("utf-8"))
            for value in (episode.episode_id, episode.source_ref, episode.context_id, episode.stream_id))
        with _lease(reserve, estimate, "Ultra episodic reference admission"):
            return replace(self, episodes=self.episodes + (episode,))

    def recorded_sequence(self, stream_id: str):
        _identifier(stream_id, "stream identity")
        return tuple(sorted((episode for episode in self.episodes if episode.stream_id == stream_id),
            key=lambda episode: episode.sequence))

    def _bound_vector(self, cue, context_id):
        content = _embedding(cue, dimensions=self.dimensions)
        context = self.context(context_id).embedding if context_id is not None else (0.0,) * self.dimensions
        return content + context

    @staticmethod
    def _cosine(first, second):
        # Scaling before norm calculation avoids squaring large finite values.
        for value in (*first, *second):
            _finite(value, "projected episode value")
        first_max = max((abs(value) for value in first), default=0.0)
        second_max = max((abs(value) for value in second), default=0.0)
        if not first_max or not second_max:
            return 0.0
        a = tuple(value / first_max for value in first)
        b = tuple(value / second_max for value in second)
        return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) /
            math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))))

    def recall(self, cue, *, context_id=None, limit=8, include_unverified=True,
               include_generated=False, reserve=None):
        _integer(limit, "recall limit", 1)
        if type(include_unverified) is not bool or type(include_generated) is not bool:
            raise UltraEpisodicError("recall provenance policies must be booleans")
        query = self._bound_vector(cue, context_id)
        with _lease(reserve, 512 + (min(limit, len(self.episodes)) + 4) * (256 + self.dimensions * 128),
                    "Ultra episodic partial-cue recall"):
            projected_query = self.transform.forward([query])[0]
            hits = []
            for episode in self.episodes:
                if episode.provenance != "observation" and not include_generated:
                    continue
                if not episode.verified and not include_unverified:
                    continue
                projected = self.transform.forward([self._bound_vector(episode.embedding, episode.context_id)])[0]
                hits.append(RecallHit(episode, self._cosine(projected_query, projected)))
                # Bound result scratch without truncating authoritative records.
                hits.sort(key=lambda hit: (-hit.similarity, hit.episode.stream_id, hit.episode.sequence, hit.episode.episode_id))
                if len(hits) > limit:
                    hits.pop()
            return tuple(hits)

    def learn_similarity(self, cue, episode_id, *, target: Real, context_id=None,
                         learning_rate: Real = 1, reserve=None):
        """Learn the shared packed index transform from actual similarity feedback.

        Squared cosine error supplies gradients for both projected cue and
        remembered embedding. Subthreshold credit accumulates explicitly, then
        updates discrete magnitudes in place-of-authority replacement. No raw
        source, generated truth label or permanent semantic neuron role appears.
        """
        target = _finite(target, "target similarity")
        rate = _finite(learning_rate, "learning rate")
        if not -1 <= target <= 1 or rate < 0:
            raise UltraEpisodicError("similarity target/rate is invalid")
        episode = self.episode(episode_id)
        query = self._bound_vector(cue, context_id)
        remembered = self._bound_vector(episode.embedding, episode.context_id)
        width = self.dimensions * 2
        with _lease(reserve, self.estimated_resident_bytes + width * width * 256 + width * 256,
                    "Ultra episodic packed-transform learning"):
            projected_query, projected_remembered = self.transform.forward([query, remembered])
            query_norm = math.hypot(*projected_query)
            remembered_norm = math.hypot(*projected_remembered)
            if not query_norm or not remembered_norm or not rate:
                return self
            if not math.isfinite(query_norm) or not math.isfinite(remembered_norm):
                raise UltraEpisodicError("projected episode has an unstable norm")
            cosine = self._cosine(projected_query, projected_remembered)
            error = cosine - target
            old = {(entry.row, entry.column): entry.value for entry in self.eligibility}
            updates, credits = [], []
            for row in range(width):
                derivative_query = error * (projected_remembered[row] / remembered_norm
                    - cosine * projected_query[row] / query_norm) / query_norm
                derivative_record = error * (projected_query[row] / query_norm
                    - cosine * projected_remembered[row] / remembered_norm) / remembered_norm
                for column in range(width):
                    contact = self.transform.contact(row, column)
                    drive = -rate * (derivative_query * query[column] + derivative_record * remembered[column])
                    credit = _finite(old.get((row, column), 0.0) + drive, "index credit")
                    threshold = contact.resistance + 1
                    steps = int(abs(credit) // threshold)
                    if steps:
                        magnitude = max(-26, min(26, contact.weight + (steps if credit > 0 else -steps)))
                        sign = (magnitude > 0) - (magnitude < 0)
                        updates.append(UltraConnectionUpdate(row, column, sign=sign,
                            strength=abs(magnitude) if magnitude else contact.strength))
                        # Consumed outward credit at a representable bound is
                        # not an ever-growing backlog that blocks later reversal.
                        credit = math.copysign(abs(credit) % threshold, credit)
                    if credit:
                        credits.append(IndexEligibility(row, column, credit))
            transform = self.transform.apply_local_updates(updates)
            return replace(self, transform=transform, eligibility=tuple(credits))

    def snapshot(self):
        return {"format": EPISODIC_FORMAT, "version": EPISODIC_VERSION, "dimensions": self.dimensions,
            "transform": self.transform.snapshot(),
            "contexts": tuple({"id": context.context_id, "embedding": context.embedding} for context in self.contexts),
            "episodes": tuple(episode.snapshot() for episode in self.episodes),
            "eligibility": tuple((entry.row, entry.column, entry.value) for entry in self.eligibility)}

    @classmethod
    def from_snapshot(cls, value, *, source_check: Callable, reserve=None):
        if not isinstance(value, Mapping) or set(value) != _INDEX_FIELDS:
            raise UltraEpisodicError("episodic snapshot fields are invalid")
        if value["format"] != EPISODIC_FORMAT or type(value["version"]) is not int or value["version"] != EPISODIC_VERSION:
            raise UltraEpisodicError("episodic snapshot version is unsupported")
        _integer(value["dimensions"], "embedding dimensions", 1, _MAX_EMBEDDING_DIMENSIONS)
        if any(type(value[name]) not in (tuple, list) for name in ("contexts", "episodes", "eligibility")):
            raise UltraEpisodicError("episodic snapshot collections are invalid")
        if len(value["eligibility"]) > (value["dimensions"] * 2) ** 2:
            raise UltraEpisodicError("eligibility snapshot exceeds its distinct contact capacity")
        estimate = 2048 + len(value["contexts"]) * (4352 + value["dimensions"] * 64)
        estimate += len(value["episodes"]) * (17408 + value["dimensions"] * 64) + len(value["eligibility"]) * 192
        transform_snapshot = value["transform"]
        if isinstance(transform_snapshot, Mapping):
            for name in ("signs", "strengths", "resistance"):
                if isinstance(transform_snapshot.get(name), bytes):
                    estimate += len(transform_snapshot[name])
            parallel_snapshot = transform_snapshot.get("parallel")
            if isinstance(parallel_snapshot, Mapping):
                estimate += sum(len(item) for item in parallel_snapshot.values() if isinstance(item, bytes))
        with _lease(reserve, estimate, "Ultra episodic snapshot closure restore"):
            contexts = []
            for context in value["contexts"]:
                if not isinstance(context, Mapping) or set(context) != {"id", "embedding"}:
                    raise UltraEpisodicError("context snapshot fields are invalid")
                contexts.append(ContextBinding(context["id"], context["embedding"]))
            episodes = tuple(EpisodeReference.from_snapshot(record) for record in value["episodes"])
            for episode in episodes:
                _check_source(episode, source_check)
            eligibility = []
            for entry in value["eligibility"]:
                if type(entry) not in (tuple, list) or len(entry) != 3:
                    raise UltraEpisodicError("eligibility snapshot has an invalid record")
                eligibility.append(IndexEligibility(*entry))
            return cls(value["dimensions"], UltraConnectionMatrix.from_snapshot(value["transform"]),
                tuple(contexts), episodes, tuple(eligibility))


def _closure(index, episode_ids, fingerprints):
    if type(episode_ids) is not tuple or type(fingerprints) is not tuple or len(episode_ids) != len(fingerprints):
        raise UltraEpisodicError("episode selection closure is invalid")
    for episode_id in episode_ids:
        _identifier(episode_id, "selected episode identity")
    if len(set(episode_ids)) != len(episode_ids):
        raise UltraEpisodicError("episode selection closure contains duplicate identities")
    records = []
    for episode_id, fingerprint in zip(episode_ids, fingerprints):
        _identifier(episode_id, "selected episode identity")
        _digest(fingerprint, "selected episode fingerprint")
        record = index.episode(episode_id)
        if record.fingerprint() != fingerprint:
            raise UltraEpisodicError("selected episode no longer matches its recorded fingerprint")
        records.append(record)
    return tuple(records)


@dataclass(frozen=True)
class ReplayEvent:
    episode: EpisodeReference
    traversal_position: int
    internal_elapsed: float
    simulated: bool = True


@dataclass(frozen=True)
class UltraReplayCursor:
    stream_id: str
    episode_ids: tuple[str, ...]
    fingerprints: tuple[str, ...]
    mode: str = "forward"
    compression: float = 1.0
    position: int = 0

    def __post_init__(self):
        _identifier(self.stream_id, "replay stream identity")
        if self.mode not in ("forward", "reverse", "compressed"):
            raise UltraEpisodicError("replay mode is invalid")
        compression = _finite(self.compression, "replay compression")
        if compression < 1 or (self.mode != "compressed" and compression != 1):
            raise UltraEpisodicError("replay compression must apply only to compressed traversal")
        object.__setattr__(self, "compression", compression)
        if type(self.episode_ids) is not tuple or type(self.fingerprints) is not tuple or len(self.episode_ids) != len(self.fingerprints):
            raise UltraEpisodicError("replay selection fields are invalid")
        _integer(self.position, "replay position", 0, len(self.episode_ids))

    @classmethod
    def create(cls, index: UltraEpisodeIndex, stream_id: str, *, mode="forward", compression=1.0, reserve=None):
        with _lease(reserve, 512 + len(index.episodes) * 256, "Ultra replay selection authority"):
            records = index.recorded_sequence(stream_id)
            return cls(stream_id, tuple(record.episode_id for record in records),
                tuple(record.fingerprint() for record in records), mode, compression)

    def _records(self, index):
        records = _closure(index, self.episode_ids, self.fingerprints)
        if any(record.stream_id != self.stream_id for record in records):
            raise UltraEpisodicError("replay selection contains another stream")
        if any(left.sequence >= right.sequence for left, right in zip(records, records[1:])):
            raise UltraEpisodicError("replay authority must retain original sequence order")
        return tuple(reversed(records)) if self.mode == "reverse" else records

    def next(self, index, *, reserve=None):
        with _lease(reserve, 512 + len(self.episode_ids) * 256, "Ultra replay reference traversal"):
            records = self._records(index)
            if self.position == len(records):
                return None, self
            record = records[self.position]
            interval = 0.0 if self.position == 0 else abs(record.observed_at - records[self.position - 1].observed_at)
            event = ReplayEvent(record, self.position, _finite(interval / self.compression, "internal replay interval"))
            return event, replace(self, position=self.position + 1)

    def snapshot(self):
        return {"format": REPLAY_FORMAT, "version": 1, "stream": self.stream_id,
            "episodeIds": self.episode_ids, "fingerprints": self.fingerprints, "mode": self.mode,
            "compression": self.compression, "position": self.position}

    @classmethod
    def from_snapshot(cls, value, *, index, reserve=None):
        if (not isinstance(value, Mapping) or set(value) != _REPLAY_FIELDS or value["format"] != REPLAY_FORMAT
                or type(value["version"]) is not int or value["version"] != 1):
            raise UltraEpisodicError("replay snapshot is invalid or unsupported")
        if type(value["episodeIds"]) not in (tuple, list) or type(value["fingerprints"]) not in (tuple, list):
            raise UltraEpisodicError("replay snapshot selection is invalid")
        with _lease(reserve, 512 + len(value["episodeIds"]) * 256, "Ultra replay snapshot closure restore"):
            result = cls(value["stream"], tuple(value["episodeIds"]), tuple(value["fingerprints"]), value["mode"],
                value["compression"], value["position"])
            result._records(index)
            return result


class ConsolidationTransaction(Protocol):
    """Host must atomically commit/rollback every operation in this protocol."""

    def load_job(self, job_id: str) -> Mapping | None: ...
    def receipt(self, token: str) -> str | None: ...
    def learn_episode(self, episode: EpisodeReference, *, learning_kind: str) -> None: ...
    def save_job(self, job_id: str, snapshot: Mapping) -> None: ...
    def record_receipt(self, token: str, fingerprint: str) -> None: ...


@dataclass(frozen=True)
class UltraConsolidationJob:
    job_id: str
    episode_ids: tuple[str, ...]
    fingerprints: tuple[str, ...]
    next_index: int = 0
    pending_token: str | None = None

    def __post_init__(self):
        _identifier(self.job_id, "consolidation identity")
        if type(self.episode_ids) is not tuple or type(self.fingerprints) is not tuple or len(self.episode_ids) != len(self.fingerprints):
            raise UltraEpisodicError("consolidation selection fields are invalid")
        _integer(self.next_index, "consolidation cursor", 0, len(self.episode_ids))
        if self.pending_token is not None:
            _digest(self.pending_token, "pending consolidation token")
            if self.next_index == len(self.episode_ids) or self.pending_token != self._token(self.next_index):
                raise UltraEpisodicError("pending consolidation token does not bind the current episode")

    @property
    def status(self):
        if self.next_index == len(self.episode_ids):
            return "committed"
        return "pending" if self.pending_token is not None else "admitted"

    @classmethod
    def create(cls, index: UltraEpisodeIndex, job_id: str, episode_ids: Iterable[str], *, reserve=None):
        if isinstance(episode_ids, (str, bytes)):
            raise UltraEpisodicError("consolidation selection must contain episode identities")
        with _lease(reserve, 1024 + len(index.episodes) * 256, "Ultra consolidation reference admission"):
            ids = tuple(islice(iter(episode_ids), len(index.episodes) + 1))
            if len(ids) > len(index.episodes):
                raise UltraEpisodicError("consolidation selection exceeds admitted episode capacity")
            fingerprints = tuple(index.episode(episode_id).fingerprint() for episode_id in ids)
            _closure(index, ids, fingerprints)
            return cls(job_id, ids, fingerprints)

    def _token(self, position):
        return _hash((self.job_id, self.episode_ids[position], self.fingerprints[position]))

    def prepare(self, index, *, reserve=None):
        with _lease(reserve, 512 + len(self.episode_ids) * 256, "Ultra consolidation pending closure"):
            _closure(index, self.episode_ids, self.fingerprints)
            return self if self.status in ("committed", "pending") else replace(self, pending_token=self._token(self.next_index))

    def snapshot(self):
        return {"format": CONSOLIDATION_FORMAT, "version": 1, "id": self.job_id,
            "episodeIds": self.episode_ids, "fingerprints": self.fingerprints,
            "nextIndex": self.next_index, "pendingToken": self.pending_token}

    @classmethod
    def from_snapshot(cls, value, *, index, reserve=None):
        if (not isinstance(value, Mapping) or set(value) != _JOB_FIELDS or value["format"] != CONSOLIDATION_FORMAT
                or type(value["version"]) is not int or value["version"] != 1):
            raise UltraEpisodicError("consolidation snapshot is invalid or unsupported")
        if type(value["episodeIds"]) not in (tuple, list) or type(value["fingerprints"]) not in (tuple, list):
            raise UltraEpisodicError("consolidation snapshot selection is invalid")
        with _lease(reserve, 1024 + len(value["episodeIds"]) * 256, "Ultra consolidation snapshot closure restore"):
            result = cls(value["id"], tuple(value["episodeIds"]), tuple(value["fingerprints"]), value["nextIndex"], value["pendingToken"])
            _closure(index, result.episode_ids, result.fingerprints)
            return result

    def step(self, index, owner, *, source_check: Callable, reserve=None):
        with _lease(reserve, 4096 + len(self.episode_ids) * 1024, "Ultra episodic consolidation transaction"):
            return self._step_admitted(index, owner, source_check=source_check)

    def _step_admitted(self, index, owner, *, source_check: Callable):
        prepared = self.prepare(index)
        if not prepared.episode_ids:
            return prepared
        records = _closure(index, self.episode_ids, self.fingerprints)
        transaction = getattr(owner, "transaction", None)
        if not callable(transaction):
            raise UltraEpisodicError("consolidation requires an atomic transactional learning owner")
        if self.next_index < len(records):
            _check_source(records[self.next_index], source_check)
        with transaction(self.job_id) as tx:
            for method in ("load_job", "receipt", "learn_episode", "save_job", "record_receipt"):
                if not callable(getattr(tx, method, None)):
                    raise UltraEpisodicError("consolidation transaction protocol is incomplete")
            stored = tx.load_job(self.job_id)
            durable = None if stored is None else self.from_snapshot(stored, index=index)
            if durable is not None:
                if (durable.job_id, durable.episode_ids, durable.fingerprints) != (self.job_id, self.episode_ids, self.fingerprints):
                    raise UltraEpisodicError("durable consolidation selection conflicts with this job")
                for position in range(durable.next_index):
                    if tx.receipt(durable._token(position)) != durable.fingerprints[position]:
                        raise UltraEpisodicError("durable consolidation cursor lacks its atomic learning receipt")
                if durable.next_index > self.next_index:
                    return durable  # Old callers cannot replay learning or regress the cursor.
                if durable.next_index < self.next_index:
                    raise UltraEpisodicError("caller consolidation cursor is ahead of durable learning")
            elif self.next_index:
                raise UltraEpisodicError("resumed consolidation has no durable learning cursor")
            if prepared.status == "committed":
                return durable
            if tx.receipt(prepared.pending_token) is not None:
                raise UltraEpisodicError("learning receipt exists without the matching advanced cursor")
            episode = records[self.next_index]
            kind = "observed" if episode.provenance == "observation" else "simulation"
            tx.learn_episode(episode, learning_kind=kind)
            committed = replace(prepared, next_index=self.next_index + 1, pending_token=None)
            tx.save_job(self.job_id, committed.snapshot())
            tx.record_receipt(prepared.pending_token, self.fingerprints[self.next_index])
        return committed  # Only returned after the owner's commit has succeeded.
