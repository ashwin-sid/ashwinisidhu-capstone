"""Week 4's migration on a Week 2 database: every row kept, safe to run twice."""
import sqlite3

from src.pipeline import store

WEEK2_ROW = (1, "What is RAG?", "RAG grounds answers.", 0.00002, 0.5, 0, 1.0)


def week2_database(path):
    con = sqlite3.connect(path)
    con.executescript(store.SCHEMA)                     # Week 2's tables, user_version 0
    con.execute("INSERT INTO runs VALUES (1, 1.0, 2.0, 'gpt-4o-mini', 1, 0, 0, 0.00002, 0.00002, 0.5, 0.5)")
    con.execute("INSERT INTO answers VALUES (1, ?, ?, ?, ?, ?, ?, ?)", WEEK2_ROW)
    con.commit()
    return con


def test_migration_keeps_week2_rows(tmp_path):
    con = week2_database(tmp_path / "answers.db")
    assert store.migrate(con) == 2
    assert con.execute("SELECT label FROM runs").fetchall() == [("batch",)]
    assert con.execute("SELECT run_id, question, answer, cost_usd, latency_s, retries, created_at,"
                       " confidence, sources, schema_version FROM answers").fetchall() == \
        [WEEK2_ROW + (None, "[]", "v1")]


def test_migration_twice_changes_nothing(tmp_path):
    con = week2_database(tmp_path / "answers.db")
    store.migrate(con)
    columns = con.execute("PRAGMA table_info(answers)").fetchall()
    assert store.migrate(con) == 2
    assert con.execute("PRAGMA table_info(answers)").fetchall() == columns
