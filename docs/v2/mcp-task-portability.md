# Saved MCP task custody

MCP task records are source-original operational history, not neural parameters
and not a second execution queue. They keep original task/reference/source
identities, real creation ACKs, observed task states, lost-outcome records,
immutable beforeimages and exact decoded final payloads. Their fixed authority
is `historical-not-live`. Device credentials, session grants and permission
leases are not serialized. Saved task text is preserved without redaction;
treat an archive containing private task content as sensitive.

## Coherent snapshots and lifecycle

`captureMcpTaskCustody` runs a short canonical per-source task-store lease and
copies the complete validated folder into caller-owned private staging. Model,
archive and merge work consume those stable paths after the lease releases.
Repository snapshots declare exact task component paths and hashes. Clone
preserves current and immutable-origin task bytes with independent mutable
files; source IDs are never rewritten to grant the copy authority. Restore
selects the saved current closure and retains later exact observations as
content-addressed dormant lineage rather than deleting or resending them.

Read admission uses the same selected app-family metadata guard as the catalog,
with physical/heap fallback when no host callback exists. Source identity,
canonical paths, file size, payload checksums, cancellation and disk admission
remain enforced. Ephemeral repository capture/validation staging is removed on
success or error. A paused merge may retain its coherent private copy for
resume; once all content-addressed blobs commit, its task-capture staging is
discarded. No model is loaded or started to preserve task records.

## Archives and merge

Format-2 archives containing any task receipts require `mcp-task-custody-v1`.
Current/origin task namespaces, historical snapshot components and task folders
inside authenticated opaque connected-parent closures are validated before
identity reservation. Format-1 task payloads and task namespaces missing their
feature token are rejected. A missing payload or valid-checksum JSON carrying
an unknown live-grant field is not accepted as an executable task.

Full merge skips live task folders during its ordinary source walk. It instead
inventories original logical paths from coherent private captures, including
current/origin, ancestor and recovery scopes, then copies from those captures.
Parent seals likewise hash coherent short captures. Complete parent groups
flatten into source-original dormant lineage; identical complete groups may
deduplicate, but distinct source/content history never collapses by task ID.
Existing conflicting-content validators remain strict. No provider polling,
task cancellation, execution replay or permission adoption occurs here.

The complete merged lineage is also part of the new starting saved origin,
when that origin exists in the unpublished assembly. A non-serializable,
coordinator-owned permit is valid only inside its actual assembly callback;
distinct destination identity and that permit are required before origin
custody is seeded. A pathname, imported boolean or later direct helper call
cannot authorize changing an existing saved origin. No parent origin or neural
metadata/tensor/manifest is rewritten or resealed.

Known interrupted-publication `.json.<UUID>.next` fragments are retained as raw
inert bytes through capture, copy, history, merge and archives. They are never
parsed or promoted into a completed task. Unknown partial filenames still fail
closed instead of being silently discarded.

## Evidence boundary

Repository fixtures use JSON, SQLite and ZIP files to check snapshot, copy,
recovery and re-export. They cover format-2 ID collisions, original result
bytes and interrupted fragments, rejection of invalid or undeclared history
before a new identity is reserved, resource admission, and cancellation.

The full-merge fixture checks exact outcome versions across parent, current,
origin, ancestor and recovery records. It also checks embedded connected-parent
records, refusal to change an origin outside assembly, preservation of parent
origins, and cleanup of temporary captures. These checks use an inert assembler.
They do not exercise a live MCP server, model, UI, large-state workload or
packaged application.
