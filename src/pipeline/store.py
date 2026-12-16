"""The pipeline's store: one row per run, one row per answer, in data/answers.db.
Week 4: the tables are versioned with PRAGMA user_version and migrated in place, keeping every row."""
import json
import sqlite3
import time
from pathlib import Path

from .models import Answer, RunSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at       REAL    NOT NULL,
    elapsed_s        REAL    NOT NULL,
    model            TEXT    NOT NULL,
    n_questions      INTEGER NOT NULL,
    n_failed         INTEGER NOT NULL,
    n_retries_total  INTEGER NOT NULL,
    total_cost_usd   REAL    NOT NULL,
    cost_per_query   REAL    NOT NULL,
    latency_p50_s    REAL    NOT NULL,
    latency_p95_s    REAL    NOT NULL
);
CREATE TABLE IF NOT EXISTS answers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      INTEGER NOT NULL REFERENCES runs(id),
    question    TEXT    NOT NULL,
    answer      TEXT    NOT NULL,
    cost_usd    REAL    NOT NULL,
    latency_s   REAL    NOT NULL,
    retries     INTEGER NOT NULL,
    created_at  REAL    NOT NULL
);
"""

# Each version's changes, applied once and in order. Week 2's tables (SCHEMA) are version 1.
MIGRATIONS = {
    2: [  # Week 4
        "ALTER TABLE runs ADD COLUMN label TEXT NOT NULL DEFAULT 'batch'",
        "ALTER TABLE answers ADD COLUMN confidence REAL",
        "ALTER TABLE answers ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'",
        "ALTER TABLE answers ADD COLUMN schema_version TEXT NOT NULL DEFAULT 'v1'",
    ],
}


def migrate(con: sqlite3.Connection) -> int:
    """Bring the tables up to the newest version and return it. Safe to run any number of times,
    and from two connections at once."""
    for target in sorted(MIGRATIONS):
        if version_of(con) >= target:
            continue                                    # done already: no lock needed
        with con:                                       # all of a version's changes, or none
            con.execute("BEGIN IMMEDIATE")              # one writer at a time
            if version_of(con) >= target:
                continue                                # done by another connection
            for sql in MIGRATIONS[target]:
                con.execute(sql)
            con.execute(f"PRAGMA user_version = {target}")
    return version_of(con)


def version_of(con: sqlite3.Connection) -> int:
    """The version recorded in the file; Week 2's tables (0, never set) count as version 1."""
    return con.execute("PRAGMA user_version").fetchone()[0] or 1


def connect(path: Path) -> sqlite3.Connection:
    """Open the database (creating the file and both tables if needed), migrated to the newest version."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")              # an answer must belong to a run that exists
    con.executescript(SCHEMA)
    migrate(con)
    return con


def save_run(con: sqlite3.Connection, summary: RunSummary, answers: list[Answer], label: str = "batch") -> int:
    """Insert the run and its answers in one transaction. Returns the new run's id."""
    with con:                                           # commits at the end, or rolls back on an error
        cur = con.execute(
            "INSERT INTO runs (started_at, elapsed_s, model, n_questions, n_failed, n_retries_total,"
            " total_cost_usd, cost_per_query, latency_p50_s, latency_p95_s, label)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (summary.started_at, summary.elapsed_s, summary.model, summary.n_questions, summary.n_failed,
             summary.n_retries_total, summary.total_cost_usd, summary.cost_per_query,
             summary.latency_p50_s, summary.latency_p95_s, label))
        run_id = cur.lastrowid
        now = time.time()
        con.executemany(
            "INSERT INTO answers (run_id, question, answer, cost_usd, latency_s, retries, created_at,"
            " confidence, sources)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id, a.question, a.text, a.cost_usd, a.latency_s, a.retries, now,
              a.confidence, json.dumps(a.sources)) for a in answers])
    return run_id


