"""
Audit logger tests — offline (no OpenAI, no network). They write to a temp
SQLite file, never the project's audit.db. They prove the log is append-only:
re-processing a change order adds a new immutable row instead of overwriting.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone


def _make_state(co_id: str = "CO-AUDIT-001"):
    from change_order_agent.state.change_order_state import (
        ChangeOrderInput, ChangeOrderState,
    )
    return ChangeOrderState(
        input=ChangeOrderInput(
            co_id=co_id,
            project_id="PROJ-001",
            org_id="ORG-001",
            submitted_by="Pacific Electrical Contractors Inc.",
            submission_timestamp=datetime.now(timezone.utc),
            contract_version="v1.0",
            cache_version="v1.0",
            raw_document="raw",
            redacted_document="raw",
        )
    )


def _count_rows(db_path: str, co_id: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE co_id = ?", (co_id,)
        ).fetchone()[0]
    finally:
        conn.close()


def test_audit_log_appends_not_overwrites(tmp_path, monkeypatch):
    """Re-processing the same CO must add a second row, never replace the first."""
    import change_order_agent.utils.audit_logger as audit
    db = str(tmp_path / "audit.db")
    monkeypatch.setattr(audit, "AUDIT_DB_PATH", db)

    state = _make_state()
    audit.run_audit_logger(state)
    audit.run_audit_logger(state)  # same co_id again

    assert _count_rows(db, state.input.co_id) == 2


def test_audit_log_id_is_unique_per_write(tmp_path, monkeypatch):
    """Each append returns its own row id — the immutable record's handle."""
    import change_order_agent.utils.audit_logger as audit
    db = str(tmp_path / "audit.db")
    monkeypatch.setattr(audit, "AUDIT_DB_PATH", db)

    state = _make_state()
    first = audit.run_audit_logger(state)["audit"]
    second = audit.run_audit_logger(state)["audit"]

    assert first.audit_logged and second.audit_logged
    assert first.audit_log_id != second.audit_log_id


def test_audit_raw_document_excluded_from_snapshot(tmp_path, monkeypatch):
    """The stored full-state JSON must not contain raw_document (PII requirement)."""
    import change_order_agent.utils.audit_logger as audit
    db = str(tmp_path / "audit.db")
    monkeypatch.setattr(audit, "AUDIT_DB_PATH", db)

    state = _make_state()
    audit.run_audit_logger(state)

    conn = sqlite3.connect(db)
    try:
        snapshot = conn.execute(
            "SELECT full_state_json FROM audit_log WHERE co_id = ?",
            (state.input.co_id,),
        ).fetchone()[0]
    finally:
        conn.close()
    assert "raw_document" not in snapshot


# The exact table the project shipped before the append-only change.
_V1_DDL = """
CREATE TABLE audit_log (
    co_id                 TEXT PRIMARY KEY,
    project_id            TEXT NOT NULL,
    org_id                TEXT NOT NULL,
    contract_version      TEXT NOT NULL,
    submission_timestamp  TEXT,
    logged_at             TEXT NOT NULL,
    schema_version        TEXT NOT NULL,
    scope_ruling          TEXT,
    confidence_score      REAL,
    confidence_tier       TEXT,
    contract_clause_cited TEXT,
    cost_low              REAL,
    cost_high             REAL,
    approver_level        TEXT,
    department            TEXT,
    routing_executed      INTEGER,
    risk_score            TEXT,
    approval_stage        TEXT,
    pipeline_status       TEXT,
    error_message         TEXT,
    full_state_json       TEXT NOT NULL
)
"""


def test_old_schema_database_is_migrated_not_broken(tmp_path, monkeypatch):
    """An existing one-row-per-CO database must upgrade, keep its history,
    and accept repeat writes for a CO it already holds."""
    import change_order_agent.utils.audit_logger as audit
    db = str(tmp_path / "audit.db")
    monkeypatch.setattr(audit, "AUDIT_DB_PATH", db)

    state = _make_state()
    conn = sqlite3.connect(db)
    conn.execute(_V1_DDL)
    conn.execute("CREATE INDEX idx_co_id ON audit_log(co_id, logged_at)")
    conn.execute(
        "INSERT INTO audit_log (co_id, project_id, org_id, contract_version, "
        "logged_at, schema_version, full_state_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (state.input.co_id, "PROJ-001", "ORG-001", "v1.0", "2026-06-01T00:00:00", "1.0", "{}"),
    )
    conn.commit()
    conn.close()

    first = audit.run_audit_logger(state)["audit"]
    second = audit.run_audit_logger(state)["audit"]

    assert first.audit_logged and second.audit_logged
    assert _count_rows(db, state.input.co_id) == 3  # 1 migrated + 2 new

    conn = sqlite3.connect(db)
    try:
        backup_rows = conn.execute("SELECT COUNT(*) FROM audit_log_v1").fetchone()[0]
        new_columns = [r[1] for r in conn.execute("PRAGMA table_info(audit_log)")]
        new_indexes = {r[1] for r in conn.execute("PRAGMA index_list(audit_log)")}
    finally:
        conn.close()
    assert backup_rows == 1              # old table kept as a backup, not deleted
    assert "id" in new_columns           # append-only schema in place
    assert "idx_co_id" in new_indexes    # indexes rebuilt on the new table
