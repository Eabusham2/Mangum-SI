"""Ultra-owned idle ranking with explicit indexed scratch and bounded heap.

No implicit DISTINCT, TEMP-table membership, or ORDER BY Python-UDF sorter is
used. Every eligible assembly still participates under the native safe bounds
and exact score/tie rules. The native16 query path remains unchanged.
"""
import hashlib
import heapq
import math

from .paged_dirty_journal import source_stamp


def rebuild(owner):
    owner._file_owner.admit_write(131072, "Ultra idle derived index rebuild")
    connection = owner.connection
    connection.execute("CREATE TABLE IF NOT EXISTS owned_idle_changed_groups(group_id INTEGER PRIMARY KEY)")
    connection.execute("CREATE TABLE IF NOT EXISTS owned_idle_ranked(group_id INTEGER PRIMARY KEY,upper REAL NOT NULL)")
    connection.execute("CREATE INDEX IF NOT EXISTS owned_idle_rank ON owned_idle_ranked(upper DESC,group_id)")
    connection.execute("DELETE FROM components"); connection.execute("DELETE FROM summaries")
    owner.root = owner.merkle.clear(connection)
    with owner.source._transaction() as source:
        stamp = source_stamp(source)
        high = int(source.execute("SELECT COALESCE(MAX(sequence),0) FROM assembly_records").fetchone()[0])
    # Assembly ordinals are append-only and already verified contiguous. Each
    # source read window releases its own RAM admission before the next page.
    for group_id in range((high + owner.PAGE_ROWS - 1) // owner.PAGE_ROWS):
        with owner.source._transaction() as source:
            if source_stamp(source) != stamp: raise ValueError("Ultra idle source changed during bounded rebuild")
            owner._group(source, group_id)
    owner.change_root = owner.changes.clear(connection)
    connection.commit(); owner.stamp, owner.invalid = stamp, False


def refresh(owner):
    owner.last_source_rows_read = 0
    if owner.invalid: rebuild(owner); return
    try:
        with owner.source._transaction() as source:
            stamp = source_stamp(source)
            if stamp[::2][:3] != owner.stamp[::2][:3]: raise ValueError("idle query source identity changed")
            if not owner.change_root.count and (stamp[1] != owner.stamp[1] or stamp[3] != owner.stamp[3] or
                    (stamp[5] != owner.stamp[5] and stamp[6:] == owner.stamp[6:])):
                raise ValueError("idle query source drift has no journal records")
        connection = owner.connection
        owner._file_owner.admit_write(65536 + owner.change_root.count * 128, "Ultra idle changed-group staging")
        connection.execute("DELETE FROM owned_idle_changed_groups")
        for identifier, _digest in owner.changes.iter_items(connection, owner.change_root):
            old = connection.execute("SELECT group_id FROM components WHERE assembly_id=?", (identifier,)).fetchone()
            with owner.source._transaction() as source:
                if source_stamp(source) != stamp: raise ValueError("Ultra idle source changed during refresh")
                current = source.execute("SELECT (sequence-1)/? FROM assembly_records WHERE assembly_id=?", (owner.PAGE_ROWS, identifier)).fetchone()
            for row in (old, current):
                if row is not None: connection.execute("INSERT OR IGNORE INTO owned_idle_changed_groups VALUES(?)", row)
        for (group_id,) in connection.execute("SELECT group_id FROM owned_idle_changed_groups ORDER BY group_id"):
            with owner.source._transaction() as source:
                if source_stamp(source) != stamp: raise ValueError("Ultra idle source changed during group refresh")
                owner._group(source, int(group_id))
        owner.change_root = owner.changes.clear(connection)
        connection.commit(); owner.stamp = stamp
    except Exception:
        owner.connection.rollback(); rebuild(owner)


def select(owner, capacity):
    owner.refresh()
    memory = owner.memory()
    if memory is None: raise RuntimeError("idle query source is closed")
    with owner.neurons._transaction() as source: decay = owner.neurons._decay_state(source)
    legacy, active = bool(memory.attention_legacy_raw_active), memory.attention_active_neuron_ids
    has_active = bool(active)
    activity = getattr(memory, "_activity", lambda: None)()
    attention_signature = None if activity is None else activity.signature()
    connection = owner.connection
    count = int(connection.execute("SELECT COUNT(*) FROM summaries").fetchone()[0])
    if count != owner.root.count: rebuild(owner); return select(owner, capacity)
    owner._file_owner.admit_write(65536 + count * 256, "Ultra idle ordered bounds index")
    connection.execute("DELETE FROM owned_idle_ranked")
    for group_id, payload, authentication in connection.execute("SELECT group_id,payload,authentication FROM summaries ORDER BY group_id"):
        summary = owner._checked("summary", group_id, payload, authentication)
        if owner.merkle.get(connection, owner.root, str(group_id)) != hashlib.sha256(payload).hexdigest():
            raise ValueError("idle bound root changed")
        activation = 0.
        if (legacy or has_active) and summary["zero"] == decay[3]:
            activation = max(0., summary["activation"]) * math.exp(min(0., decay[1] - summary["anchorLog"]))
        uncertainty = max(summary["uncertaintyStatic"], min(1., summary["uncertainty"] +
            max(0., decay[2] - summary["sum"]) / (1. + summary["exposures"])))
        upper = summary["base"] + activation * .35 + uncertainty * .20
        upper += 8 * math.ulp(upper)
        connection.execute("INSERT INTO owned_idle_ranked VALUES(?,?)", (group_id, upper))
    connection.commit()
    with owner._file_owner.temporary(8192 + capacity * 4096, "Ultra exact idle candidate heap"):
        heap = []; owner.last_groups_read = 0
        query = ("SELECT s.group_id,s.payload,s.authentication,r.upper FROM owned_idle_ranked AS r INDEXED BY owned_idle_rank "
            "CROSS JOIN summaries AS s ON s.group_id=r.group_id ORDER BY r.upper DESC,r.group_id")
        for group_id, payload, authentication, upper in connection.execute(query):
            summary = owner._checked("summary", group_id, payload, authentication)
            if len(heap) == capacity and (upper, -summary["first"]) <= heap[0][:2]: break
            owner.last_groups_read += 1; observed, digest = 0, hashlib.sha256()
            for sequence, encoded, authentication in connection.execute("SELECT sequence,payload,authentication FROM components WHERE group_id=? ORDER BY sequence", (group_id,)):
                record = owner._checked("component", sequence, encoded, authentication)
                observed += 1; digest.update(encoded + b"\n")
                activation = 0.
                if record["anchorZero"] == decay[3] and (legacy or record["id"] in active):
                    activation = record["activation"] * math.exp(min(0., decay[1] - record["anchorLog"]))
                uncertainty = record["uncertainty"]
                if record["uncertaintyDecays"]:
                    uncertainty = min(1., uncertainty + max(0., decay[2] - record["anchorSum"]) / (1. + record["exposures"]))
                score = activation * .35 + record["importance"] * .30 + uncertainty * .20 + 1. / (1. + record["rehearsals"]) * .15
                item = score, -sequence, record["id"]
                if len(heap) < capacity: heapq.heappush(heap, item)
                elif item[:2] > heap[0][:2]: heapq.heapreplace(heap, item)
            if observed != summary["count"] or digest.hexdigest() != summary["componentSha256"]:
                raise ValueError("idle component page coverage changed")
        with owner.source._transaction() as source:
            if source_stamp(source) != owner.stamp: raise ValueError("idle selection source changed before publication")
            if activity is not None and activity.signature() != attention_signature:
                raise ValueError("Ultra attention changed before idle publication")
            amount = 0
            for _score, _sequence, identifier in heap:
                row = source.execute("SELECT LENGTH(record_json) FROM assembly_records WHERE assembly_id=?", (identifier,)).fetchone()
                if row is None: raise ValueError("Ultra idle selected assembly disappeared")
                amount += int(row[0])
        with owner._file_owner.temporary(8192 + amount * 8 + len(heap) * 1024, "Ultra explicit idle result records"):
            return [memory.assemblies.get_by_id(identifier) for _score, _sequence, identifier in sorted(heap, reverse=True)]

