# Bounded cold-recall endpoint membership

## Next observed SQL component

The retained cold-Load stack evidence described in [paged-read-session.md](paged-read-session.md)
identified actual `PagedRecallGraph.load` endpoint validation. The completed
read keeper removed connection/PRAGMA/schema setup per lookup. Source inspection
then found the remaining one-query-per-endpoint path: `_replace` called the
paged neuron's single-ID `__contains__` up to twice for each nonzero edge, even
when a small group of source nodes was reused. This is an identified component,
not a claim that it alone explains all whole-Load latency.

## Implementation

- `PagedNeuronMetadata.contains_many` checks at most 128 requested structural
  IDs in one admitted read transaction. It checks the exact expected structural
  revision in the same SQLite snapshot as the membership query. It returns
  only a frozen set of present IDs, never learned vectors, labels, answers or
  a retained corpus-sized mirror.
- `PagedRecallGraph.load` optionally retains at most 64 edge references for a
  resource-admitted window, obtains their exact membership once, and applies
  them in their original order. It verifies the source revision before and
  after query/application. These are transaction/page windows, not neuron,
  synapse, idea or recall caps; traversal continues through the full input.
- The real paged recall entry uses this path only for its actual
  `PagedNeuronMetadata` source. Other/custom sources keep the original
  single-ID callback. Existing `ReadSession`, per-edge resource checks,
  cancellation, missing-endpoint behavior, weighted signs, repeated edge
  handling and mutation observer/revision publication remain in place.
- A primary connected learning transaction still owns the real connection and
  savepoints. The read keeper cannot hide its writes or convert it into a
  read-only transaction. No brain, worker, persistence, neural equation or
  runtime-seal requirement was replaced.

## Focused evidence

Six new constructor-free pager/graph cases passed in separate affected runs:

- Five cases, **0.228 s**: exact ordered graph/incoming-degree/sign/absence/
  duplicate/removal parity; source-file hash unchanged; SQL reduction and
  bounded pages; changed revision rejected before publication; cancellation;
  RAM refusal before SQL; invalid callback IDs and page-resource refusal.
- One additional real connected-writer/savepoint/rollback case, **0.029 s**:
  the bulk read sees the uncommitted owner mutation, opens no read keeper,
  and leaves no row after the primary transaction rolls back.

The opt-in helper
[`compare_paged_recall_membership.py`](../../tests/engine/tools/compare_paged_recall_membership.py)
compares endpoint membership with the read keeper enabled in both variants. It
checks ordered graph and source-database identity as well as query count and
component timing. The production resource sampler remains active and can
dominate real Load; component ratios must not be multiplied into a claimed
whole-Load speedup.
