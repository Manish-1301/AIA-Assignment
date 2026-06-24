"""Ingestion audit log — "which table is processed up to when", in DuckDB.

A single append-only table, ``ingestion_audit``, that every layer job (bronze,
silver, gold) writes **one row to on each successful partition write**. It is
the data-level freshness/watermark record that Airflow's task-state table does
not give us (row state vs. *what data* landed). Querying ``max(last_process_date)``
per ``(layer, table_name)`` answers "how far has each table been processed".

Columns (exactly as specced):
    layer              bronze | silver | gold
    table_name         pos_legacy, product_master, ...
    last_process_date  the partition date processed (DATE); NULL for static sources
    trans_timestamp    when this row was inserted

Concurrency: DuckDB is single-writer (exclusive file lock), so when Airflow runs
several sources in parallel their tiny inserts contend on the file. We open →
insert → close as briefly as possible and retry on a lock conflict. This is the
accepted tradeoff of putting the audit log in DuckDB (queryable next to the
analytics) rather than Airflow's Postgres.
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_DB = ROOT / "data" / "warehouse" / "audit.duckdb"

# Audit/metadata lives in its own `metadata` schema, kept apart from `main`
# (which is reserved for analytical objects / serving views).
_SCHEMA = "metadata"
_TABLE = f"{_SCHEMA}.ingestion_audit"
# Per (consumer, source) Delta CDF position: the source table's commit version the
# consumer has already folded in. A gold job reads only changes *after* this version
# (incremental), then advances it — so it never rescans the source's full history.
_CDF_TABLE = f"{_SCHEMA}.cdf_watermark"
_DDL = f"""
CREATE SCHEMA IF NOT EXISTS {_SCHEMA};
CREATE TABLE IF NOT EXISTS {_TABLE} (
    layer             VARCHAR    NOT NULL,
    table_name        VARCHAR    NOT NULL,
    last_process_date DATE,
    trans_timestamp   TIMESTAMP  NOT NULL
);
CREATE TABLE IF NOT EXISTS {_CDF_TABLE} (
    target_table  VARCHAR    NOT NULL,
    source_table  VARCHAR    NOT NULL,
    last_version  BIGINT     NOT NULL,
    updated_at    TIMESTAMP  NOT NULL,
    PRIMARY KEY (target_table, source_table)
);
"""


def _connect(
    db_path: Path, *, retries: int = 12, backoff: float = 0.25
) -> duckdb.DuckDBPyConnection:
    """Connect read-write, retrying briefly if another process holds the lock."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            return duckdb.connect(str(db_path))
        except duckdb.Error as err:  # lock conflict surfaces here under parallelism
            if "lock" not in str(err).lower():
                raise
            last_err = err
            time.sleep(backoff * (attempt + 1))
    raise TimeoutError(
        f"could not acquire DuckDB lock on {db_path} after {retries} tries"
    ) from last_err


def record_ingestion(
    layer: str,
    table_name: str,
    last_process_date: dt.date | None,
    db_path: Path = DEFAULT_AUDIT_DB,
) -> None:
    """Append one audit row for a successful ingest. Creates the table if needed."""
    con = _connect(db_path)
    try:
        con.execute(_DDL)
        con.execute(
            f"INSERT INTO {_TABLE} (layer, table_name, last_process_date, trans_timestamp) "
            "VALUES (?, ?, ?, now())",
            [layer, table_name, last_process_date],
        )
    finally:
        con.close()


def get_cdf_version(
    target_table: str, source_table: str, db_path: Path = DEFAULT_AUDIT_DB
) -> int | None:
    """Last source-table version ``target_table`` has consumed, or ``None`` if never
    (the caller does a full initial load)."""
    con = _connect(db_path)
    try:
        con.execute(_DDL)
        row = con.execute(
            f"SELECT last_version FROM {_CDF_TABLE} WHERE target_table = ? AND source_table = ?",
            [target_table, source_table],
        ).fetchone()
        return row[0] if row else None
    finally:
        con.close()


def set_cdf_version(
    target_table: str, source_table: str, version: int, db_path: Path = DEFAULT_AUDIT_DB
) -> None:
    """Advance the CDF watermark for ``(target_table, source_table)`` to ``version``."""
    con = _connect(db_path)
    try:
        con.execute(_DDL)
        con.execute(
            f"INSERT INTO {_CDF_TABLE} (target_table, source_table, last_version, updated_at) "
            "VALUES (?, ?, ?, now()) "
            "ON CONFLICT (target_table, source_table) "
            "DO UPDATE SET last_version = excluded.last_version, updated_at = excluded.updated_at",
            [target_table, source_table, version],
        )
    finally:
        con.close()


def current_watermarks(db_path: Path = DEFAULT_AUDIT_DB) -> list[tuple]:
    """Return (layer, table_name, last_process_date) — how far each table is processed."""
    con = _connect(db_path)
    try:
        con.execute(_DDL)
        return con.execute(
            f"SELECT layer, table_name, max(last_process_date) AS last_process_date "
            f"FROM {_TABLE} GROUP BY layer, table_name ORDER BY layer, table_name"
        ).fetchall()
    finally:
        con.close()
