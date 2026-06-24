"""Tests for the metadata-driven gold layer (the dimensional star schema).

Runs the whole raw -> bronze -> silver -> gold chain from the real specs, with two
sales dates that straddle a product list-price change, so we can prove the SCD-2
``dim_product`` versioning and — the headline — that ``fact_sales`` joins each line
to the product version **as of its event_date**. Also covers the measures, the
Type-1 dims, the calendar dim, and the daily aggregate.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from src import audit
from src.bronze import ingest, source_from_spec
from src.gold import job_from_spec as gold_job
from src.gold import run as run_gold
from src.job_spec import load_spec
from src.silver import job_from_spec as silver_job
from src.silver import run as run_silver

DATE1 = dt.date(2024, 4, 1)  # before the price change
DATE2 = dt.date(2024, 4, 10)  # after the price change
SNAP1 = dt.date(2024, 4, 1)
SNAP2 = dt.date(2024, 4, 8)  # SKU-0001 list_price 2.00 -> 2.20 here


def _land(
    root: Path, subdir: str, partition: str, date: dt.date | None, fname: str, text: str
) -> None:
    d = root / subdir / (f"{partition}={date.isoformat()}" if partition else "")
    d.mkdir(parents=True, exist_ok=True)
    (d / fname).write_text(text)


def _pos_legacy(date, tid, sku, store, qty, price):
    return (
        f"transaction_id,timestamp,sku,store_id,quantity,unit_price,currency\n"
        f"{tid},{date.isoformat()} 10:00:00,{sku},{store},{qty},{price},USD\n"
    )


def _pos_modern(date, tid, sku, store, qty, price):
    return (
        f"txn_id,event_time,sku,store_id,qty,price,currency\n"
        f"{tid},{date.strftime('%m/%d/%Y')} 10:00:00,{sku},{store},{qty},{price},USD\n"
    )


def _online(date, oid, region, sku, qty, price, discount):
    o = {
        "order_id": oid,
        "order_ts": f"{date.isoformat()}T10:00:00Z",
        "channel": "online",
        "customer_region": region,
        "currency": "USD",
        "items": [
            {"sku": sku, "quantity": qty, "unit_price": price, "discount": discount}
        ],
    }
    return json.dumps(o) + "\n"


@pytest.fixture
def gold_world(spark, tmp_path):
    raw, bronze, silver, gold = (
        tmp_path / d for d in ("raw", "bronze", "silver", "gold")
    )
    audit_db = tmp_path / "audit.duckdb"

    # ---- sales: same SKUs on two dates straddling the price change ---- #
    _land(
        raw,
        "sales/pos_legacy",
        "date",
        DATE1,
        "pos_legacy_20240401.csv",
        _pos_legacy(DATE1, "TXL-1", "SKU-0001", "S001", 2, "2.00"),
    )
    _land(
        raw,
        "sales/pos_legacy",
        "date",
        DATE2,
        "pos_legacy_20240410.csv",
        _pos_legacy(DATE2, "TXL-2", "SKU-0001", "S001", 3, "2.20"),
    )
    _land(
        raw,
        "sales/pos_modern",
        "date",
        DATE1,
        "pos_modern_20240401.csv",
        _pos_modern(DATE1, "TXM-1", "SKU-0003", "S046", 1, "3.00"),
    )
    _land(
        raw,
        "sales/pos_modern",
        "date",
        DATE2,
        "pos_modern_20240410.csv",
        _pos_modern(DATE2, "TXM-2", "SKU-0003", "S046", 1, "3.00"),
    )
    _land(
        raw,
        "sales/online",
        "date",
        DATE1,
        "online_20240401.json",
        _online(DATE1, "ord-1", "East", "SKU-0009", 1, 5.00, 0.5),
    )
    _land(
        raw,
        "sales/online",
        "date",
        DATE2,
        "online_20240410.json",
        _online(DATE2, "ord-2", "East", "SKU-0009", 1, 5.00, 0.0),
    )

    # Changes-only feed: SNAP1 seeds SKU-0001 + the others; SNAP2 carries ONLY SKU-0001 (price change).
    prod_hdr = "sku,category,brand,product_family,package_size,list_price,launch_date,discontinued_date,status\n"
    others = (
        "SKU-0003,Dairy,DairyBest,DairyBest Fresh,1L,3.00,2021-01-01,,active\n"
        "SKU-0009,Frozen,FrostFresh,FrostFresh Mini,500g,5.00,2021-01-01,,active\n"
    )
    _land(
        raw,
        "product_master",
        "snapshot_date",
        SNAP1,
        "product_master.csv",
        prod_hdr
        + "SKU-0001,Beverages,AquaPure,AquaPure Pro,1L,2.00,2021-01-01,,active\n"
        + others,
    )
    _land(
        raw,
        "product_master",
        "snapshot_date",
        SNAP2,
        "product_master.csv",
        prod_hdr
        + "SKU-0001,Beverages,AquaPure,AquaPure Pro,1L,2.20,2021-01-01,,active\n",
    )  # price change only

    _land(
        raw,
        "store_reference",
        "snapshot_date",
        SNAP1,
        "store_reference.csv",
        "store_id,region,city,population,climate_zone,opened_date,closed_date\n"
        "S001,East,Boston,100000,Temperate,2024-01-01,\nS046,West,Phoenix,200000,Hot,2024-01-01,\n",
    )
    _land(
        raw,
        "promotions",
        "snapshot_date",
        SNAP1,
        "promotions.csv",
        "promo_id,sku,category,region,start_date,end_date,discount_pct,promo_type\n"
        "P00001,SKU-0001,Beverages,East,2024-04-01,2024-04-30,0.20,TPR\n",
    )
    seasonal = "region,month,season,is_holiday_period\n" + "".join(
        f"East,{m},{s},{'True' if m in (11, 12) else 'False'}\n"
        for m, s in [
            (1, "Winter"),
            (2, "Winter"),
            (3, "Spring"),
            (4, "Spring"),
            (5, "Spring"),
            (6, "Summer"),
            (7, "Summer"),
            (8, "Summer"),
            (9, "Fall"),
            (10, "Fall"),
            (11, "Fall"),
            (12, "Winter"),
        ]
    )
    _land(raw, "seasonal_calendar", "", None, "seasonal_calendar.csv", seasonal)

    # ---- bronze ---- #
    for name, date in [
        ("pos_legacy", DATE1),
        ("pos_legacy", DATE2),
        ("pos_modern", DATE1),
        ("pos_modern", DATE2),
        ("online", DATE1),
        ("online", DATE2),
        ("product_master", SNAP1),
        ("product_master", SNAP2),
        ("store_reference", SNAP1),
        ("promotions", SNAP1),
    ]:
        ingest(
            source_from_spec(load_spec(name, "bronze")),
            date,
            raw,
            bronze,
            spark=spark,
            audit_db=audit_db,
        )
    ingest(
        source_from_spec(load_spec("seasonal_calendar", "bronze")),
        None,
        raw,
        bronze,
        spark=spark,
        audit_db=audit_db,
    )

    # ---- silver (reference tables are incremental: one run per snapshot) ---- #
    def _ref(name, date=None):
        run_silver(
            silver_job(load_spec(name, "silver")),
            date,
            bronze,
            silver,
            spark=spark,
            audit_db=audit_db,
        )

    _ref("product_clean", SNAP1)
    _ref("product_clean", SNAP2)  # SKU-0001 price change -> new change-point
    _ref("store_clean", SNAP1)
    _ref("promotions_clean", SNAP1)
    _ref("seasonal_clean")
    for date in (DATE1, DATE2):
        run_silver(
            silver_job(load_spec("transactions", "silver")),
            date,
            bronze,
            silver,
            spark=spark,
            audit_db=audit_db,
        )

    # ---- gold (dependency order) ---- #
    def _gold(name, date=None):
        return run_gold(
            gold_job(load_spec(name, "gold")),
            date,
            silver,
            gold,
            spark=spark,
            audit_db=audit_db,
        )

    # Dims are INCREMENTAL: each reads only the silver rows whose snapshot_date == the run
    # date (mode: window, lookback 0), so they run per snapshot date. dim_product runs at
    # both snapshots (SNAP2 closes v1 + opens v2). dim_date is a static calendar (no date).
    # Facts are per-date, point-in-time windows event_date in [ds-4, ds] (lookback 4);
    # DATE1 and DATE2 are > 4 days apart, so each needs its own fact run.
    _gold("dim_date")
    for d in (SNAP1, SNAP2):
        _gold("dim_product", d)
    _gold("dim_store", SNAP1)
    _gold("dim_promotion", SNAP1)
    for d in (DATE1, DATE2):
        _gold("fact_sales", d)
        _gold("fact_sales_daily", d)

    return {"spark": spark, "gold": gold, "audit_db": audit_db}


def _read(world, table):
    return world["spark"].read.format("delta").load(f"{world['gold']}/{table}")


def _by_id(df, col="transaction_id"):
    return {getattr(r, col): r for r in df.collect()}


def test_scd2_dim_product(gold_world):
    rows = [
        r for r in _read(gold_world, "dim_product").collect() if r.sku == "SKU-0001"
    ]
    assert len(rows) == 2
    by_current = {r.is_current: r for r in rows}
    v1, v2 = by_current[False], by_current[True]
    # v1 opens at its first snapshot (SNAP1 = ds), closes the day before v2 opens.
    assert (
        v1.valid_from == dt.date(2024, 4, 1)
        and v1.valid_to == dt.date(2024, 4, 7)
        and v1.list_price == 2.00
    )
    assert (
        v2.valid_from == dt.date(2024, 4, 8)
        and v2.valid_to == dt.date(9999, 12, 31)
        and v2.list_price == 2.20
    )


def test_unchanged_product_single_version(gold_world):
    rows = [
        r for r in _read(gold_world, "dim_product").collect() if r.sku == "SKU-0003"
    ]
    # Unchanged across both snapshots -> single version, opened at its first snapshot (SNAP1).
    assert (
        len(rows) == 1
        and rows[0].is_current
        and rows[0].valid_from == dt.date(2024, 4, 1)
    )


def test_fact_product_joined_as_of_event_date(gold_world):
    versions = {
        r.is_current: r.product_sk
        for r in _read(gold_world, "dim_product").collect()
        if r.sku == "SKU-0001"
    }
    fact = _by_id(_read(gold_world, "fact_sales"))
    assert fact["TXL-1"].product_sk == versions[False]  # 2024-04-01 -> v1 (list 2.00)
    assert fact["TXL-2"].product_sk == versions[True]  # 2024-04-10 -> v2 (list 2.20)


def test_fact_measures(gold_world):
    fact = _by_id(_read(gold_world, "fact_sales"))
    # legacy POS carries no discount; gold derives it from the matched promo's discount_pct
    # (20% of the 4.00 gross = 0.80 -> net 3.20).
    assert (
        fact["TXL-1"].gross_revenue,
        fact["TXL-1"].discount_amount,
        fact["TXL-1"].net_revenue,
    ) == (4.0, 0.8, 3.2)
    assert fact["TXL-1"].is_promo is True
    # online carries a line discount of 0.5 -> 5.00 * 0.5 = 2.50
    assert (
        fact["ord-1-0"].gross_revenue,
        fact["ord-1-0"].discount_amount,
        fact["ord-1-0"].net_revenue,
    ) == (5.0, 2.5, 2.5)


def test_fact_dim_keys(gold_world):
    store_sk = {
        r.store_id: r.store_sk for r in _read(gold_world, "dim_store").collect()
    }
    fact = _by_id(_read(gold_world, "fact_sales"))
    assert fact["TXL-1"].date_sk == 20240401 and fact["TXL-2"].date_sk == 20240410
    assert fact["TXL-1"].store_sk == store_sk["S001"]
    assert fact["ord-1-0"].store_sk is None  # online has no store


def test_fact_partitioned_by_event_date(gold_world):
    fact = _read(gold_world, "fact_sales")
    assert "event_date" in fact.columns
    assert {r.event_date for r in fact.select("event_date").distinct().collect()} == {
        DATE1,
        DATE2,
    }


def test_fact_sales_daily(gold_world):
    daily = {
        (r.event_date, r.category, r.region): r
        for r in _read(gold_world, "fact_sales_daily").collect()
    }
    bev = daily[(DATE1, "Beverages", "East")]
    # net_revenue = gross 4.00 - promo discount 0.80 (20% of the matched promo) = 3.20.
    assert (
        bev.total_quantity == 2
        and bev.txn_count == 1
        and bev.promo_txn_count == 1
        and bev.net_revenue == 3.2
    )
    assert daily[(DATE2, "Beverages", "East")].total_quantity == 3


def test_dim_date(gold_world):
    dim = _read(gold_world, "dim_date")
    assert dim.count() == 1461  # 2024-01-01 .. 2027-12-31 (incl. 2024 leap day)
    apr1 = [r for r in dim.collect() if r.date == dt.date(2024, 4, 1)][0]
    assert (
        apr1.date_sk == 20240401
        and apr1.season == "Spring"
        and apr1.is_weekend is False
    )


def test_audit_watermarks(gold_world):
    marks = {
        (layer, tbl)
        for layer, tbl, _ in audit.current_watermarks(gold_world["audit_db"])
    }
    for tbl in (
        "dim_product",
        "dim_store",
        "dim_promotion",
        "dim_date",
        "fact_sales",
        "fact_sales_daily",
    ):
        assert ("gold", tbl) in marks
