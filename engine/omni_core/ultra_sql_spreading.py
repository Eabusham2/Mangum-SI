"""Owned Ultra recurrent SQL without unbounded SQLite TEMP sorting.

The existing native contraction, thresholds and SQLite SUM remain unchanged.
Contributions use explicit indexed main-database rows ordered by the original
activation-row/edge-ordinal traversal. GROUP BY uses that leading primary key;
candidate unions become explicit primary-key tables. These are float activity
scratch values, never learned parameters or a floating weight master.
"""
import math


def prepare_tables(state):
    connection = state.connection
    connection.execute("CREATE TABLE owned_contributions(target_id TEXT NOT NULL,activation_position INTEGER NOT NULL,edge_ordinal INTEGER NOT NULL,value REAL NOT NULL,PRIMARY KEY(target_id,activation_position,edge_ordinal)) WITHOUT ROWID")
    connection.execute("CREATE TABLE owned_candidates(node_id TEXT PRIMARY KEY) WITHOUT ROWID")
    connection.execute("CREATE INDEX owned_activation_score ON activation(value DESC,node_id)")


def settle(state, *, slots, adaptive_floor):
    connection = state.connection
    while state.active_count:
        pressure = max(1.0, state.active_count / float(slots))
        floor = max(1e-5, adaptive_floor * (0.02 + 0.03 * math.log2(pressure + 1.0)))
        outgoing, text = connection.execute("SELECT COUNT(*),COALESCE(SUM(LENGTH(e.target_id)+LENGTH(e.source_id)),0) FROM activation AS a CROSS JOIN edges AS e ON e.source_id=a.node_id WHERE ABS(a.value)>1e-12").fetchone()
        state._require(131072 + 256 * (state.active_count + outgoing) + int(text) * 16,
            "Ultra indexed recurrent disk round")
        connection.execute("DELETE FROM owned_contributions")
        connection.execute("INSERT INTO owned_contributions SELECT e.target_id,a.rowid,e.ordinal,a.value*e.level FROM activation AS a CROSS JOIN edges AS e ON e.source_id=a.node_id WHERE ABS(a.value)>1e-12")
        connection.execute("DELETE FROM drives")
        # The WITHOUT ROWID primary key orders each target's values by the
        # same activation/edge traversal used by native CROSS JOIN + GROUP BY.
        # SUM itself stays SQLite's implementation, including its supported
        # version's compensated accumulation behavior.
        for (identifier,) in connection.execute("SELECT target_id FROM owned_contributions GROUP BY target_id"):
            connection.execute("INSERT INTO drives SELECT ?,SUM(value) FROM owned_contributions WHERE target_id=?", (identifier, identifier))
        state.inhibitory_signals = int(connection.execute("SELECT COUNT(*) FROM activation AS a CROSS JOIN edges AS e ON e.source_id=a.node_id WHERE ABS(a.value)>1e-12 AND a.value*e.level<0").fetchone()[0])
        connection.execute("DELETE FROM owned_candidates")
        for source in ("admitted", "seeds", "drives"):
            connection.execute("INSERT OR IGNORE INTO owned_candidates SELECT node_id FROM " + source)
        connection.execute("DELETE FROM settled")
        connection.execute(
            "INSERT INTO settled SELECT c.node_id,MAX(-1.0,MIN(1.0,COALESCE(s.value,0.0)"
            "+0.52*COALESCE(d.value,0.0)/MAX(1,COALESCE(i.count,0)))) "
            "FROM owned_candidates AS c "
            "LEFT JOIN seeds AS s ON s.node_id=c.node_id "
            "LEFT JOIN drives AS d ON d.node_id=c.node_id "
            "LEFT JOIN incoming AS i ON i.node_id=c.node_id "
            "WHERE EXISTS(SELECT 1 FROM admitted AS old WHERE old.node_id=c.node_id) "
            "OR ABS(MAX(-1.0,MIN(1.0,COALESCE(s.value,0.0)"
            "+0.52*COALESCE(d.value,0.0)/MAX(1,COALESCE(i.count,0)))))>=? ORDER BY c.node_id", (floor,))
        # admitted contains every previous activation; candidates contains
        # admitted + seeds + drives. Extra zero/zero candidates cannot change
        # MAX, so no implicit UNION temporary tree is required here either.
        state.convergence_delta = float(connection.execute(
            "SELECT COALESCE(MAX(ABS(COALESCE(s.value,0)-COALESCE(a.value,0))),0) "
            "FROM owned_candidates AS c LEFT JOIN settled AS s ON s.node_id=c.node_id "
            "LEFT JOIN activation AS a ON a.node_id=c.node_id").fetchone()[0])
        connection.execute("INSERT OR IGNORE INTO admitted SELECT node_id FROM settled")
        connection.execute("DELETE FROM activation")
        connection.execute("INSERT INTO activation SELECT * FROM settled")
        state.active_count = int(connection.execute("SELECT COUNT(*) FROM activation").fetchone()[0])
        connection.commit()
        state.rounds += 1
        if state.convergence_delta <= max(1e-7, floor * .001): break
    state.suppressed_seeds = int(connection.execute("SELECT COUNT(*) FROM seeds AS s LEFT JOIN activation AS a ON a.node_id=s.node_id WHERE s.value>=? AND COALESCE(a.value,0)<?", (adaptive_floor, adaptive_floor)).fetchone()[0])

