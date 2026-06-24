"""Tests for the metadata-driven bronze ingestion.

We synthesize a tiny landing zone (matching the real on-disk layout and exact
source schemas) in a temp dir, build each :class:`Source` from its real YAML job
spec, run ``ingest`` against it, and assert on fidelity, lineage, the online
explode, pos_modern schema drift, snapshot-vs-daily partitioning, the static
source, idempotency, and no-file. Driving from the real specs means these also
guard that the YAML stays in sync with the readers.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from src import audit
from src.bronze import ingest, source_from_spec
from src.job_spec import load_spec

DATE = dt.date(2024, 4, 1)  # within the 2024-04-01 -> 2026-06-10 window
MODERN_POST = dt.date(2025, 6, 1)  # after the 2025-01-01 discount cutover
SNAP = dt.date(2024, 4, 7)  # a product_master weekly snapshot date


def _src(name: str):
    """Build a Source from the real job spec, the way run_job / the DAG do."""
    return source_from_spec(load_spec(name))


def _landing(
    root: Path, subdir: str, partition: str, date: dt.date | None, fname: str, text: str
) -> None:
    d = root / subdir / (f"{partition}={date.isoformat()}" if partition else "")
    d.mkdir(parents=True, exist_ok=True)
    (d / fname).write_text(text)


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    root = tmp_path / "raw"

    _landing(
        root,
        "sales/pos_legacy",
        "date",
        DATE,
        "pos_legacy_20240401.csv",
        "transaction_id,timestamp,sku,store_id,quantity,unit_price,currency\n"
        "TXL-1,2024-04-01 01:52:41,SKU-0001,S001,3,6.76,USD\n"
        # raw DQ noise must survive bronze untouched: null store, null qty, $ currency
        "TXL-2,01/04/2024 02:00,SKU-0002,,,-1,$\n",
    )

    # pos_modern BEFORE cutover: no `discount` column.
    _landing(
        root,
        "sales/pos_modern",
        "date",
        DATE,
        "pos_modern_20240401.csv",
        "txn_id,event_time,sku,store_id,qty,price,currency\nTXM-1,03/29/2024 05:24:55,SKU-0003,S046,4,2.99,USD\n",
    )
    # pos_modern AFTER cutover: `discount` column present.
    _landing(
        root,
        "sales/pos_modern",
        "date",
        MODERN_POST,
        "pos_modern_20250601.csv",
        "txn_id,event_time,sku,store_id,qty,price,discount,currency\n"
        "TXM-9,06/01/2025 04:38:46,SKU-0085,S046,2,3.81,0.5,USD\n",
    )

    # online: two orders, 1 + 2 line items -> 3 exploded rows.
    o1 = {
        "order_id": "ord-1",
        "order_ts": "2024-04-01T02:17:15Z",
        "channel": "online",
        "customer_region": "East",
        "currency": "USD",
        "items": [
            {"sku": "SKU-0018", "quantity": 4, "unit_price": 2.16, "discount": 0.0}
        ],
    }
    o2 = {
        "order_id": "ord-2",
        "order_ts": "2024-04-01T16:18:14Z",
        "channel": "online",
        "customer_region": "North",
        "currency": "USD",
        "items": [
            {"sku": "SKU-0035", "quantity": 1, "unit_price": 1.88, "discount": 0.0},
            {"sku": "SKU-0022", "quantity": 2, "unit_price": 6.66, "discount": 0.0},
        ],
    }
    _landing(
        root,
        "sales/online",
        "date",
        DATE,
        "online_20240401.json",
        json.dumps(o1) + "\n" + json.dumps(o2) + "\n",
    )

    # reference: product_master weekly snapshot (snapshot_date partition).
    _landing(
        root,
        "product_master",
        "snapshot_date",
        SNAP,
        "product_master.csv",
        "sku,category,brand,product_family,package_size,list_price,launch_date\n"
        "SKU-0000,Beverages,AquaPure,AquaPure Pro,1L,2.03,2021-07-19\n",
    )

    # static: seasonal_calendar (no partition).
    _landing(
        root,
        "seasonal_calendar",
        "",
        None,
        "seasonal_calendar.csv",
        "region,month,season,is_holiday_period\nEast,1,Winter,False\n",
    )
    return root


@pytest.fixture
def audit_db(tmp_path: Path) -> Path:
    return tmp_path / "audit.duckdb"


def _read(
    spark,
    bronze_root: Path,
    name: str,
    partition: str = "date",
    date: dt.date | None = DATE,
):
    suffix = f"/{partition}={date.isoformat()}" if partition else ""
    return spark.read.parquet(f"{bronze_root}/{name}{suffix}")


def test_pos_legacy_faithful_and_lineage(spark, raw_root, tmp_path, audit_db):
    bronze_root = tmp_path / "bronze"
    assert (
        ingest(
            _src("pos_legacy"),
            DATE,
            raw_root,
            bronze_root,
            spark=spark,
            audit_db=audit_db,
        )
        == 2
    )

    df = _read(spark, bronze_root, "pos_legacy")
    for col in (
        "transaction_id",
        "timestamp",
        "sku",
        "store_id",
        "quantity",
        "unit_price",
        "currency",
    ):
        assert col in df.columns
    for col in ("source_system", "trans_timestamp", "source_file", "file_date"):
        assert col in df.columns

    rows = {r.transaction_id: r for r in df.collect()}
    # raw DQ noise survives verbatim — no cleaning in bronze
    assert rows["TXL-2"].store_id is None
    assert rows["TXL-2"].quantity is None
    assert rows["TXL-2"].unit_price == "-1"
    assert rows["TXL-2"].currency == "$"
    assert rows["TXL-1"].source_system == "pos_legacy"
    assert rows["TXL-1"].source_file == "pos_legacy_20240401.csv"
    assert rows["TXL-1"].file_date == "2024-04-01"

    # a successful ingest appends exactly one audit row at the right watermark
    assert audit.current_watermarks(audit_db) == [("bronze", "pos_legacy", DATE)]


def test_pos_modern_schema_drift(spark, raw_root, tmp_path, audit_db):
    bronze_root = tmp_path / "bronze"
    ingest(
        _src("pos_modern"), DATE, raw_root, bronze_root, spark=spark, audit_db=audit_db
    )
    ingest(
        _src("pos_modern"),
        MODERN_POST,
        raw_root,
        bronze_root,
        spark=spark,
        audit_db=audit_db,
    )

    pre = _read(spark, bronze_root, "pos_modern", date=DATE)
    post = _read(spark, bronze_root, "pos_modern", date=MODERN_POST)

    assert "discount" in pre.columns and "discount" in post.columns
    assert pre.collect()[0].discount is None  # padded null pre-cutover
    assert post.collect()[0].discount == "0.5"


def test_online_exploded_to_line_grain(spark, raw_root, tmp_path, audit_db):
    bronze_root = tmp_path / "bronze"
    assert (
        ingest(
            _src("online"), DATE, raw_root, bronze_root, spark=spark, audit_db=audit_db
        )
        == 3
    )  # 1 + 2 items

    df = _read(spark, bronze_root, "online")
    for col in ("order_id", "item_index", "sku", "quantity", "unit_price", "discount"):
        assert col in df.columns
    ord2 = sorted(
        [r for r in df.collect() if r.order_id == "ord-2"], key=lambda r: r.item_index
    )
    assert [r.item_index for r in ord2] == [0, 1]
    assert [r.sku for r in ord2] == ["SKU-0035", "SKU-0022"]


def test_reference_snapshot_partition_and_lineage(spark, raw_root, tmp_path, audit_db):
    bronze_root = tmp_path / "bronze"
    assert (
        ingest(
            _src("product_master"),
            SNAP,
            raw_root,
            bronze_root,
            spark=spark,
            audit_db=audit_db,
        )
        == 1
    )

    df = _read(
        spark, bronze_root, "product_master", partition="snapshot_date", date=SNAP
    )
    row = df.collect()[0]
    # native catalog columns preserved + lineage; file_date == the snapshot date
    assert row.sku == "SKU-0000" and row.list_price == "2.03"
    assert row.source_system == "product_master"
    assert row.file_date == SNAP.isoformat()
    # reading the parent table, the discovered partition column is snapshot_date (not date)
    parent = spark.read.parquet(f"{bronze_root}/product_master")
    assert "snapshot_date" in parent.columns
    assert str(parent.collect()[0].snapshot_date) == SNAP.isoformat()


def test_static_source_no_partition(spark, raw_root, tmp_path, audit_db):
    bronze_root = tmp_path / "bronze"
    assert (
        ingest(
            _src("seasonal_calendar"),
            None,
            raw_root,
            bronze_root,
            spark=spark,
            audit_db=audit_db,
        )
        == 1
    )

    df = _read(spark, bronze_root, "seasonal_calendar", partition="")
    row = df.collect()[0]
    assert row.region == "East" and row.season == "Winter"
    assert row.file_date is None  # static source has no date


def test_idempotent_overwrite(spark, raw_root, tmp_path, audit_db):
    bronze_root = tmp_path / "bronze"
    ingest(
        _src("pos_legacy"), DATE, raw_root, bronze_root, spark=spark, audit_db=audit_db
    )
    ingest(
        _src("pos_legacy"), DATE, raw_root, bronze_root, spark=spark, audit_db=audit_db
    )
    assert (
        _read(spark, bronze_root, "pos_legacy").count() == 2
    )  # rerun replaces, never appends


def test_missing_file_is_skipped(spark, raw_root, tmp_path, audit_db):
    bronze_root = tmp_path / "bronze"
    assert (
        ingest(
            _src("pos_legacy"),
            dt.date(2030, 1, 1),
            raw_root,
            bronze_root,
            spark=spark,
            audit_db=audit_db,
        )
        == 0
    )
    assert not (bronze_root / "pos_legacy" / "date=2030-01-01").exists()
    # a no-op skip must not advance the watermark
    assert audit.current_watermarks(audit_db) == []


def test_audit_watermark_advances_and_static_is_null(
    spark, raw_root, tmp_path, audit_db
):
    bronze_root = tmp_path / "bronze"
    # two daily runs -> watermark is the latest date; static source records NULL
    ingest(
        _src("pos_modern"), DATE, raw_root, bronze_root, spark=spark, audit_db=audit_db
    )
    ingest(
        _src("pos_modern"),
        MODERN_POST,
        raw_root,
        bronze_root,
        spark=spark,
        audit_db=audit_db,
    )
    ingest(
        _src("seasonal_calendar"),
        None,
        raw_root,
        bronze_root,
        spark=spark,
        audit_db=audit_db,
    )

    marks = dict(
        ((layer, tbl), d) for layer, tbl, d in audit.current_watermarks(audit_db)
    )
    assert marks[("bronze", "pos_modern")] == MODERN_POST  # max across the two runs
    assert marks[("bronze", "seasonal_calendar")] is None  # static -> no date
