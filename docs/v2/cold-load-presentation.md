# Cold Load: discarded presentation and derived-copy IO

## Scope

Cold Load avoids eagerly constructing a temporary recall graph and omits
discarded presentation work. These are execution changes, not permission to
skip learned-state, source, sidecar or resource validation.

## Confirmed source waste removed

1. The unpublished Load phase already computes the full native learned checksum.
   It now uses that same value for the later packed-copy comparison, with no
   intervening learned mutation. Source/generation, migration, cursor and full
   existing sidecar integrity verification remain. No persistent hash cache or
   cross-generation trust was added.
2. `Worker.load(config)` previously discarded `update_config`'s full summary,
   then constructed another one. Its internal `include_summary=False` route
   keeps all configuration validation, admission, saves and audit events; only
   the unused final presentation is omitted. The one final returned summary and
   warm cancellation check remain.
3. One summary previously called authoritative parameter accounting three
   times, including an eagerly evaluated `dict.get` default. It now measures
   once synchronously for metrics/runtime card and copies each returned dict.
   The next summary remeasures; no inventory is cached across neural changes.

Source-level call-count checks are not a whole-Load throughput measurement.

## Derived inference sidecar: verify on Load, rebuild on explicit export

Runtime computes directly from authenticated native packed core/substrate
state. The optional `packed-ternary/` directory is a derived inference export;
it is not another authoritative memory store.

Cold Load still fully verifies an existing sidecar's bytes, layout, provenance
and native/graph bindings. Corrupt files do not become acceptable because the
copy is stale. If a verified copy no longer matches the current committed
layout/order, Load withholds its current descriptor and reports
`packedInferenceSidecar.refreshRequired`. It does **not** rebuild every shard,
write paused metadata/RNG, change a neural generation or consume stale data.
Missing/unknown copies are not advertised as current either.

The diagnostic binds the last checked committed mutable/substrate/connected
graph generation. A later commit invalidates its descriptor; it is explicitly
not an in-flight weight-readiness proof. A later ordinary Save may persist this
status, but Load itself never rewrites a sealed frontier for this purpose.

Explicit native export and checkpoint still build and verify the current copy
through the existing resource-admitted staged publication. Normal public
current/private/referenced `.omni` export flushes that checkpoint/repack and
verifies its receipt/files before archive creation. Export to an external
directory does not falsely mark the managed directory refreshed. Failed final
metadata publication restores the prior in-memory descriptor/status.

A narrow repository guard rejects **explicitly marked** stale/unverified or
generation-mismatched copies for low-level archive callers. Unmarked historical
metadata cannot reveal process-local stale findings: the guard does not claim
to establish its freshness. The normal public checkpoint/repack path is the
stronger boundary. Immutable origins and their original bytes are untouched.

## Verification boundary

Historical testing included an initialization-and-Load attempt that failed its
combined preservation assertion. A separate tiny, existing-native private-copy
Load preservation check passed without changing its source checkpoint or
learned state. The latter does not retroactively pass the failed attempt and
is not a paired speedup measurement.

The connected cold-Load/current-seal lifecycle gate was not established by
those checks. Neither result qualifies a large or trained model, exact suspended
execution, generated answers, packaged UI, another device or another platform.
