"""Clock coordinate sealed alongside the original format-9 working pages."""
from contextlib import closing

from .working_activity import BASELINE_FORMAT, checked_activity_baseline, read_activity_baseline


TABLE = "mini_connected_working_checkpoint_clock"
DDL = f"CREATE TABLE {TABLE}(singleton INTEGER PRIMARY KEY CHECK(singleton=1),activity_at REAL NOT NULL)"
_BASELINE_DDL = ("CREATE TABLE working_activity_clock(singleton INTEGER PRIMARY KEY CHECK(singleton=1),"
                 "format TEXT NOT NULL,version INTEGER NOT NULL,activity_at REAL NOT NULL,wall_at REAL)")


def read_mini_connected_working_clock(db):
    baseline = read_activity_baseline(db)
    schema = db.execute("SELECT type,sql FROM sqlite_schema WHERE lower(name)=? OR lower(tbl_name)=?", (TABLE, TABLE)).fetchall()
    if not schema:
        return baseline, None
    if schema != [("table", DDL)] or baseline is None:
        raise ValueError("Connected Mini selected working clock lost its baseline or schema")
    rows = db.execute(f"SELECT singleton,activity_at FROM {TABLE} LIMIT 2").fetchall()
    if len(rows) != 1 or rows[0][0] != 1:
        raise ValueError("Connected Mini selected working clock lost its exact coordinate")
    elapsed = checked_activity_baseline(rows[0][1], None)["activityAt"]
    if elapsed < baseline["activityAt"]:
        raise ValueError("Connected Mini selected working clock moved before its baseline")
    return baseline, elapsed


def write_mini_connected_working_clock(db, elapsed, *, genesis=False):
    baseline, previous = read_mini_connected_working_clock(db)
    if genesis:
        if baseline is not None or elapsed != 0.0:
            raise ValueError("Connected Mini grouped working clock needs its zero private genesis")
        db.execute(_BASELINE_DDL)
        db.execute("INSERT INTO working_activity_clock VALUES(1,?,1,0.0,NULL)", (BASELINE_FORMAT,))
        baseline = {"activityAt": 0.0}
    if baseline is None or checked_activity_baseline(elapsed, None)["activityAt"] < (
            baseline["activityAt"] if previous is None else previous):
        raise ValueError("Connected Mini working clock moved before its selected coordinate")
    if previous is None:
        db.execute(DDL)
    db.execute(f"INSERT OR REPLACE INTO {TABLE} VALUES(1,?)", (elapsed,))


def restore_mini_connected_working_clock(brain):
    store = brain.paged_working_memory
    with closing(store._connect()) as db:
        baseline, elapsed = read_mini_connected_working_clock(db)
    if baseline is None:
        return  # Legacy unbound format-9 workspaces still rank by wall time.
    saved = baseline["activityAt"] if elapsed is None else elapsed
    owner_now = brain._owned_activity_clock().now()
    # Use the owner's existing pause/Resume clock for deltas. Loading the
    # workspace must not change the controller's idle or restored cursor time.
    store.bind_activity_clock(lambda: saved + max(0.0, brain._owned_activity_clock().now() - owner_now),
        checkpoint_wall_at=baseline["wallAt"])
