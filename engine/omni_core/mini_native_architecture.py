"""Mini format-8 DATA validation. The Basic recipe describes topology, not storage."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re

from .basic_native_architecture import (
    FIELDS, RUNTIME_PROFILE as BASIC_PROFILE, SAFE_INTEGER,
    basic_native_architecture_sha256, validate_basic_native_architecture,
)
from .mini_littlebit import MiniLayout, _path_bytes, choose_layout

FRESH_VERSION = 8
CONNECTED_VERSION = 9
RUNTIME_PROFILE = "native-mini-littlebit-f16-v1"
POOLED_RUNTIME_PROFILE = "native-mini-littlebit-f16-pooled-v1"
TRANSFORMER_010_RUNTIME_PROFILE = "native-mini-littlebit-f16-transformer-010-v1"
TRANSFORMER_055_RUNTIME_PROFILE = "native-mini-littlebit-f16-transformer-055-v1"
TRANSFORMER_BPWS = {TRANSFORMER_010_RUNTIME_PROFILE: (1, 10), TRANSFORMER_055_RUNTIME_PROFILE: (11, 20)}
FRESH_RUNTIME_PROFILES = (RUNTIME_PROFILE, POOLED_RUNTIME_PROFILE, *TRANSFORMER_BPWS)
_TRANSFORMER_BLOCK = re.compile(r"^decoder\.blocks\.[0-9]+\.")


def is_mini_descriptor(value):
    return (isinstance(value, Mapping) and type(value.get("formatVersion")) is int
            and value["formatVersion"] in (FRESH_VERSION, CONNECTED_VERSION))


def require_mini_working_memory_selection(mode, extended, *, memory_offload_bytes,
                                          context_offload_bytes, device_resources, allow_primary_kv=False,
                                          allow_model_spill=False):
    """Extended format-8 is a resident selection, not storage or device authority."""
    if (type(mode) is not str or mode not in {"auto", "extended", "manual"}
            or type(extended) is not bool or extended != (mode == "extended")):
        raise ValueError("Mini working memory requires Extended mode and a true boolean together; Auto/Manual require false")
    if not extended:
        if allow_primary_kv and context_offload_bytes not in (None, 0):
            raise ValueError("Mini primary KV requires its reviewed Extended configuration")
        if (memory_offload_bytes not in (None, 0) or context_offload_bytes not in (None, 0)) and not allow_model_spill:
            raise ValueError("Mini model spill requires its original Main handoff")
    elif allow_primary_kv and context_offload_bytes not in (None, 0):
        if (type(memory_offload_bytes) is not int or type(context_offload_bytes) is not int
                or context_offload_bytes <= 0 or memory_offload_bytes < 0
                or not allow_model_spill and not 0 < memory_offload_bytes <= context_offload_bytes):
            raise ValueError("Mini primary KV needs its reviewed Extended spill byte selection")
    elif not allow_model_spill and (type(memory_offload_bytes) is not int or memory_offload_bytes != 0
            or context_offload_bytes is not None and (type(context_offload_bytes) is not int or context_offload_bytes != 0)):
        raise ValueError("Mini Extended working memory is resident-only without its reviewed primary KV spill handoff")
    if device_resources is not None:
        from .device_resources import validate_device_resource_settings

        settings = validate_device_resource_settings(device_resources)
        placed = bool(settings["storageDirectories"] and (allow_primary_kv or allow_model_spill) and settings["allowStorageSpill"])
        if ((settings["storageDirectories"] and not placed) or (settings.get("regionalExecution") or {}).get("enabled")
                or any((row["deviceId"] == "ram:system" and not row["enabled"])
                       or (row["deviceId"] != "ram:system" and row["enabled"] and
                           not (placed and row["deviceId"].startswith("storage:"))) for row in settings["allocations"])):
            raise ValueError("Mini working memory requires its CPU and a reviewed retained-KV handoff for configured drives")


def reject_unavailable_mini_config(config):
    if isinstance(config, Mapping) and (
            is_mini_descriptor(config.get("native_architecture")) or
            is_mini_descriptor(config.get("nativeArchitecture")) or
            config.get("architectureChoice") == "mini" or config.get("architecture_choice") == "mini"):
        require_mini_runtime()


def _dense_owners(plan):
    return {view["modulePath"] + suffix for view in plan["views"]
            if (suffix := {"scalar": ".levels.owner", "rms": ".scale_delta.owner",
                           "convolution": ".bias_values.owner"}.get(view["kind"])) is not None}


@dataclass(slots=True)
class _PooledOwner:
    name: str
    legacy: MiniLayout
    rank: int
    paths: int = 1

    def path_bytes(self, rank):
        return _path_bytes(self.legacy.rows, self.legacy.cols, rank, self.legacy.scale_group)

    def advance_cost(self, rounds):
        target = min(self.rank + rounds, self.legacy.ranks[0])
        return self.paths * (self.path_bytes(target) - self.path_bytes(self.rank))


def _spend_rank_increments(states, remaining):
    while remaining:
        # If the fixed next increment cannot fit now, it cannot fit later.
        active = [state for state in states if state.rank < state.legacy.ranks[0] and state.advance_cost(1) <= remaining]
        if not active:
            break
        # Skip only completely affordable sweeps: every ordered prefix of a
        # full batch costs no more than the batch. The first partial sweep
        # still spends in original order with exact padded path increments.
        lo, hi = 0, max(state.legacy.ranks[0] - state.rank for state in active)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if sum(state.advance_cost(mid) for state in active) <= remaining:
                lo = mid
            else:
                hi = mid - 1
        if lo:
            for state in active:
                remaining -= state.advance_cost(lo)
                state.rank = min(state.rank + lo, state.legacy.ranks[0])
        else:
            for state in active:
                cost = state.advance_cost(1)
                if cost <= remaining:
                    remaining -= cost
                    state.rank += 1


def _transformer_layouts(layouts, profile):
    """Replace only transformer block matrices; all other factor choices stay sealed."""
    selected = {name: layout for name, layout in layouts.items() if _TRANSFORMER_BLOCK.match(name)}
    if profile == TRANSFORMER_055_RUNTIME_PROFILE:
        result = {}
        for name, layout in selected.items():
            m, n = layout.rows, layout.cols
            # Appendix D solves for one common rank in two equal paths.
            # Integer arithmetic keeps the exact half-up tie independent of FP rounding.
            numerator = 11 * m * n - 640 * (m + n)
            denominator = 20 * (2 * (m + n) + 32)
            capacity = min(m, n) // 2
            if capacity < 1:
                raise ValueError("Mini transformer 0.55 BPW requires room for two paths")
            rank = min(capacity, max(1, (2 * numerator + denominator) // (2 * denominator)))
            result[name] = MiniLayout(m, n, (rank, rank))
        return result

    states = [_PooledOwner(name, MiniLayout(layout.rows, layout.cols, (min(layout.rows, layout.cols),), 4),
                           min(8, layout.rows, layout.cols))
              for name, layout in selected.items()]
    budget = sum(layout.rows * layout.cols for layout in selected.values()) // 80
    remaining = budget - sum(state.path_bytes(state.rank) for state in states)
    if remaining < 0:
        raise ValueError("Mini transformer minimum grouped ranks exceed the 0.10 BPW budget")
    _spend_rank_increments(states, remaining)
    return {state.name: MiniLayout(state.legacy.rows, state.legacy.cols, (state.rank,), 4) for state in states}


def mini_factor_layouts(plan, runtime_profile=RUNTIME_PROFILE) -> dict[str, MiniLayout]:
    """Exact non-dense layouts in the verified constructor's owner order.

    Old sealed format-8 descriptors retain the original per-owner layout.
    The pooled variant spends only the whole graph's packed payload budget;
    dense FP16 values and biases are mandatory and QAT masters stay separate.
    """
    dense = _dense_owners(plan)
    if runtime_profile == RUNTIME_PROFILE:
        return {owner["qualifiedName"]: choose_layout(owner["rows"], owner["columns"])
                for owner in plan["owners"] if owner["qualifiedName"] not in dense}
    if type(runtime_profile) is not str or runtime_profile not in FRESH_RUNTIME_PROFILES:
        raise ValueError("Mini needs its exact sealed LittleBit storage profile")

    logical = minimum = 0
    states = []
    seen = set()
    for owner in plan["owners"]:
        name, m, n, bias = (owner[key] for key in ("qualifiedName", "rows", "columns", "bias"))
        if type(name) is not str or not name or name in seen or type(m) is not int or type(n) is not int or min(m, n) < 1 or type(bias) is not bool:
            raise ValueError("Pooled Mini requires the exact distinct positive constructor owners")
        seen.add(name)
        explicit = m if bias else 0
        logical += m * n + explicit
        minimum += 2 * explicit
        if name in dense:
            minimum += 2 * m * n
        else:
            state = _PooledOwner(name, choose_layout(m, n), min(8, m, n))
            minimum += state.path_bytes(state.rank)
            states.append(state)
    if not 0 < logical <= SAFE_INTEGER:
        raise ValueError("Pooled Mini logical inventory exceeds exact safe integers")
    remaining = 3 * logical // 80 - minimum
    if remaining < 0:
        raise ValueError("Pooled Mini minimum ranks and explicit FP16 values exceed the whole-plan 0.30 BPW budget")

    # Python's stable sort retains original plan order at an exact cost tie.
    for state in sorted((item for item in states if len(item.legacy.ranks) == 2), key=lambda item: item.path_bytes(item.rank)):
        cost = state.path_bytes(state.rank)
        if cost > remaining:
            break
        state.paths = 2
        remaining -= cost

    _spend_rank_increments(states, remaining)
    layouts = {state.name: MiniLayout(state.legacy.rows, state.legacy.cols, (state.rank,) * state.paths) for state in states}
    if runtime_profile in TRANSFORMER_BPWS:
        layouts.update(_transformer_layouts(layouts, runtime_profile))
    return layouts


def mini_inventory(plan, runtime_profile=RUNTIME_PROFILE):
    """Count actual packed matrix payload and independently paged QAT masters."""
    direct = _dense_owners(plan)
    layouts = mini_factor_layouts(plan, runtime_profile)
    logical = codes = scales = master_values = transformer_logical = transformer_bytes = 0
    for owner in plan["owners"]:
        m, n = owner["rows"], owner["columns"]
        explicit = m if owner["bias"] else 0
        logical += m * n + explicit
        if owner["qualifiedName"] in direct:
            explicit += m * n
        else:
            layout = layouts[owner["qualifiedName"]]
            if _TRANSFORMER_BLOCK.match(owner["qualifiedName"]):
                transformer_logical += m * n
                transformer_bytes += layout.payload_bytes
            for rank in layout.ranks:
                codes += (m * rank + 7) // 8 + (n * rank + 7) // 8
                scales += 2 * (layout.scale_rows + layout.scale_cols + rank)
                master_values += (m + n) * rank + m + n + rank
        scales += 2 * explicit
        master_values += explicit
    alternate = runtime_profile in TRANSFORMER_BPWS
    numerator, denominator = TRANSFORMER_BPWS.get(runtime_profile, (3, 10))
    result = {"referenceBitsPerWeightNumerator": numerator, "referenceBitsPerWeightDenominator": denominator,
            "logicalWeightCount": logical,
            "referenceBudgetBytes": numerator * (transformer_logical if alternate else logical) // (8 * denominator),
            "packedCodeBytes": codes, "scaleBytes": scales, "codebookBytes": 0,
            "artifactPayloadBytes": codes + scales, "trainingMasterBytes": 4 * master_values,
            "minimumPeakTrainingWeightBytes": codes + scales + 4 * master_values}
    if alternate:
        result.update(transformerLogicalWeightCount=transformer_logical, transformerPackedBytes=transformer_bytes)
    return result


def validate_mini_native_architecture(value):
    if (type(value) is not dict or set(value) != FIELDS or not is_mini_descriptor(value)
            or value["formatVersion"] != FRESH_VERSION or value["architectureChoice"] != "mini"
            or value["runtimeProfile"] not in FRESH_RUNTIME_PROFILES):
        raise ValueError("Mini needs its own exact fresh LittleBit descriptor")
    # Reuse only Basic's constructor-DATA validation. These fields must never
    # become a Basic descriptor passed to an allocator or checkpoint loader.
    topology = dict(value, architectureChoice="basic", formatVersion=6, runtimeProfile=BASIC_PROFILE)
    try:
        topology["sha256"] = basic_native_architecture_sha256(topology)
        verified = validate_basic_native_architecture(topology)
        canonical_sha = basic_native_architecture_sha256(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Mini constructor data is invalid: {error}") from error
    if value["sha256"] != canonical_sha:
        raise ValueError("Mini canonical descriptor hash mismatch")
    profile = value["runtimeProfile"]
    expected = mini_inventory(verified["constructorPlan"], profile)
    if (set(verified["sizing"]) != set(expected)
            or any(not 0 <= val <= SAFE_INTEGER or type(verified["sizing"][key]) is not int
                   or verified["sizing"][key] != val for key, val in expected.items())):
        raise ValueError("Mini descriptor does not match its selected BPW payload and training inventory")
    return dict(verified, formatVersion=FRESH_VERSION, architectureChoice="mini",
                runtimeProfile=profile, sha256=canonical_sha)


def require_mini_runtime():
    # Retain the fail-closed ingress until the actual Mini owner and lifecycle
    # replace it. Merely recognizing a descriptor never authorizes a fallback.
    raise ValueError("Mini LittleBit runtime is not available for brain operations")
