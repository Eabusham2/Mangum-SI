"""Closed format-9 append history; the Root selects it alongside factor bytes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from .mini_connected_inherited_replay import checked_mini_replay_app_source
from .mini_connected_layout import is_mini_connected_digest


FIELD = "expertGrowth"
FORMAT = "omni-mini-connected-expert-growth"
_SAFE = (1 << 53) - 1


def _count(value):
    return type(value) is int and 0 <= value <= _SAFE


def mini_connected_expert_growth_witness_bytes(root, region_count):
    """Bound the simultaneous decoded, compared and encoded receipt copies."""
    history = root.get(FIELD) if root is not None else None
    births = len(history["births"]) if history is not None else 0
    return 65536 + 4096 * region_count + 3072 * (births + 1)


@dataclass(frozen=True, slots=True)
class MiniConnectedExpertGrowth:
    parent_roots: tuple[str, ...]
    retained_counts: tuple[int, ...]
    current_counts: tuple[int, ...]
    novelty_streak: int
    births: tuple[tuple[int, int, str], ...]

    def to_wire(self):
        return {"format": FORMAT, "version": 1, "noveltyStreak": self.novelty_streak,
                "regions": [{"parentRootSha256": parent, "retainedExpertCount": count}
                            for parent, count in zip(self.parent_roots, self.retained_counts, strict=True)],
                "births": [{"regionIndex": index, "expertIndex": ordinal, "evidenceSha256": evidence}
                           for index, ordinal, evidence in self.births]}


def checked_mini_connected_expert_growth(value, *, parent_roots=None, retained_counts=None):
    """Recompute every ordinal; callers bind retained counts to actual parents."""
    if (type(value) is not dict or set(value) != {"format", "version", "noveltyStreak", "regions", "births"}
            or value["format"] != FORMAT or type(value["version"]) is not int or value["version"] != 1
            or not _count(value["noveltyStreak"]) or type(value["regions"]) is not list or len(value["regions"]) < 2
            or type(value["births"]) is not list):
        raise ValueError("Connected Mini expert growth has another closed Root protocol")
    parents, retained = [], []
    for region in value["regions"]:
        if (type(region) is not dict or set(region) != {"parentRootSha256", "retainedExpertCount"}
                or not is_mini_connected_digest(region["parentRootSha256"]) or not _count(region["retainedExpertCount"])):
            raise ValueError("Connected Mini expert growth has an invalid retained ancestor or count")
        parents.append(region["parentRootSha256"])
        retained.append(region["retainedExpertCount"])
    parents, retained = tuple(parents), tuple(retained)
    if (parent_roots is not None and parents != tuple(parent_roots)
            or retained_counts is not None and retained != tuple(retained_counts)):
        raise ValueError("Connected Mini expert growth differs from its authenticated retained parents")
    frontier, births, seen = list(retained), [], set()
    for item in value["births"]:
        if type(item) is not dict or set(item) != {"regionIndex", "expertIndex", "evidenceSha256"}:
            raise ValueError("Connected Mini expert growth has an invalid append record")
        region, ordinal, evidence = item["regionIndex"], item["expertIndex"], item["evidenceSha256"]
        if (not _count(region) or region >= len(frontier) or not _count(ordinal) or ordinal >= _SAFE
                or ordinal != frontier[region] or not is_mini_connected_digest(evidence) or evidence in seen):
            raise ValueError("Connected Mini expert growth skipped an ordinal or duplicated replay evidence")
        frontier[region] += 1
        seen.add(evidence)
        births.append((region, ordinal, evidence))
    return MiniConnectedExpertGrowth(parents, retained, tuple(frontier), value["noveltyStreak"], tuple(births))


def empty_mini_connected_expert_growth(parent_roots, retained_counts):
    value = {"format": FORMAT, "version": 1, "noveltyStreak": 0, "births": [],
             "regions": [{"parentRootSha256": parent, "retainedExpertCount": count}
                         for parent, count in zip(parent_roots, retained_counts, strict=True)]}
    return checked_mini_connected_expert_growth(value)


def advance_mini_connected_expert_growth(old, *, novelty_streak, birth=None):
    if type(old) is not MiniConnectedExpertGrowth or not _count(novelty_streak):
        raise ValueError("Connected Mini expert transition needs its exact prior frontier")
    value = old.to_wire()
    value["noveltyStreak"] = novelty_streak
    if birth is not None:
        if (type(birth) is not tuple or len(birth) != 2 or not _count(birth[0]) or birth[0] >= len(old.current_counts)
                or novelty_streak != 0):
            raise ValueError("Connected Mini expert birth needs one region and a reset novelty streak")
        region, evidence = birth
        value["births"].append({"regionIndex": region, "expertIndex": old.current_counts[region], "evidenceSha256": evidence})
    return checked_mini_connected_expert_growth(value, parent_roots=old.parent_roots, retained_counts=old.retained_counts)


def append_grouped_mini_connected_expert(old, region, evidence):
    """Group cadence lives with its replay scope, not the joined global streak."""
    if type(old) is not MiniConnectedExpertGrowth or not _count(region) or region >= len(old.current_counts):
        raise ValueError("Connected Mini group expert needs its exact regional frontier")
    value = advance_mini_connected_expert_growth(old, novelty_streak=0, birth=(region, evidence)).to_wire()
    value["noveltyStreak"] = old.novelty_streak
    return checked_mini_connected_expert_growth(value, parent_roots=old.parent_roots, retained_counts=old.retained_counts)


def mini_connected_expert_replay_evidence(record):
    """Historical event identity survives a fresh graph ID without active job reuse."""
    role, turn, digest = record.get("evidenceRole"), record.get("turnId"), record.get("inputSha256")
    if (role not in ("human", "brain", "mcp-app") or type(turn) is not str or not 0 < len(turn) <= 133 or "\0" in turn
            or not is_mini_connected_digest(digest)):
        raise ValueError("Connected Mini expert birth needs its original completed replay evidence")
    checked_mini_replay_app_source(record)
    return sha256(("omni-mini-connected-expert-replay-v1\0" + role + "\0" + turn + "\0" + digest).encode("utf-8")).hexdigest()
