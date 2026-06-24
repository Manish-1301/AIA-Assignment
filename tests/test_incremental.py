"""Incremental Delta behaviour — the per-date, point-in-time properties of the pipeline.

Drives the real raw->bronze->silver->gold chain *day by day* (not all at once) to prove:

* gold ``fact_sales`` reads a bounded ``event_date`` window ``[ds-4, ds]`` (mode: window,
  lookback 4) — a run for date ``ds`` never sees data *after* ``ds`` (no future leakage),
  yet still re-touches the last few days;
* a **late-arriving** row (event_date in the past, file_date today) upserts into its
  correct ``event_date`` partition — caught because it falls inside the window — without
  disturbing already-built history;
* the run is **idempotent** — replaying the same date re-merges to the same state;
* ``dim_product`` SCD-2 is a **MERGE** — a new price snapshot closes the prior version
  in place (same surrogate key) and inserts the new one, rather than recomputing all.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from src.bronze import ingest, source_from_spec
from src.gold import job_from_spec as gold_job
from src.gold import run as run_gold
from src.job_spec import load_spec
from src.silver import job_from_spec as silver_job
from src.silver import run as run_silver

D1 = dt.date(2024, 4, 1)
D2 = dt.date(2024, 4, 2)
SNAP1 = dt.date(2024, 4, 1)
SNAP2 = dt.date(2024, 4, 8)  # second product snapshot: SKU-0001 list_price 2.00 -> 2.20
PROD_HDR = "sku,category,brand,product_family,package_size,list_price,launch_date,discontinued_date,status\n"


def _land(
    root: Path, subdir: str, partition: str, date: dt.date | None, fname: str, text: str
) -> None:
    d = root / subdir / (f"{partition}={date.isoformat()}" if partition else "")
    d.mkdir(parents=True, exist_ok=True)
    (d / fname).write_text(text)


def _legacy_row(tid, event_date, sku="SKU-0001", store="S001", qty=1, price="2.00"):
    return f"{tid},{event_date.isoformat()} 10:00:00,{sku},{store},{qty},{price},USD\n"


@pytest.fixture
def inc(spark, tmp_path):
    raw, bronze, silver, gold_root = (
        tmp_path / d for d in ("raw", "bronze", "silver", "gold")
    )
    audit_db = tmp_path / "audit.duckdb"

    # ---- reference data (one snapshot each), conformed once ---- #
    _land(
        raw,
        "product_master",
        "snapshot_date",
        SNAP1,
        "product_master.csv",
        PROD_HDR
        + "SKU-0001,Beverages,AquaPure,AquaPure Pro,1L,2.00,2021-01-01,,active\n",
    )
    _land(
        raw,
        "store_reference",
        "snapshot_date",
        SNAP1,
        "store_reference.csv",
        "store_id,region,city,population,climate_zone,opened_date,closed_date\n"
        "S001,East,Boston,100000,Temperate,2024-01-01,\n",
    )
    _land(
        raw,
        "promotions",
        "snapshot_date",
        SNAP1,
        "promotions.csv",
        "promo_id,sku,category,region,start_date,end_date,discount_pct,promo_type\n"
        "P1,SKU-0001,Beverages,East,2024-04-01,2024-04-30,0.20,TPR\n",
    )
    _land(
        raw,
        "seasonal_calendar",
        "",
        None,
        "seasonal_calendar.csv",
        "region,month,season,is_holiday_period\n"
        + "".join(f"East,{m},Spring,False\n" for m in range(1, 13)),
    )

    for name, d in [
        ("product_master", SNAP1),
        ("store_reference", SNAP1),
        ("promotions", SNAP1),
    ]:
        ingest(
            source_from_spec(load_spec(name, "bronze")),
            d,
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
    for ref in ("product_clean", "store_clean", "promotions_clean", "seasonal_clean"):
        # Reference tables are now per-snapshot incremental (mode: snapshot) and need the
        # snapshot date; only seasonal_clean is static (mode: full, no date).
        ref_date = None if ref == "seasonal_clean" else SNAP1
        run_silver(
            silver_job(load_spec(ref, "silver")),
            ref_date,
            bronze,
            silver,
            spark=spark,
            audit_db=audit_db,
        )

    def process(date, legacy_rows):
        """Land + bronze-ingest one sales day (all three sources) then run silver."""
        ymd = date.strftime("%Y%m%d")
        _land(
            raw,
            "sales/pos_legacy",
            "date",
            date,
            f"pos_legacy_{ymd}.csv",
            "transaction_id,timestamp,sku,store_id,quantity,unit_price,currency\n"
            + "".join(legacy_rows),
        )
        _land(
            raw,
            "sales/pos_modern",
            "date",
            date,
            f"pos_modern_{ymd}.csv",
            "txn_id,event_time,sku,store_id,qty,price,currency\n",
        )  # header-only: 0 modern rows
        order = {
            "order_id": f"ord-{date.isoformat()}",
            "order_ts": f"{date.isoformat()}T10:00:00Z",
            "channel": "online",
            "customer_region": "East",
            "currency": "USD",
            "items": [
                {"sku": "SKU-0001", "quantity": 1, "unit_price": 2.00, "discount": 0.0}
            ],
        }
        _land(
            raw,
            "sales/online",
            "date",
            date,
            f"online_{ymd}.json",
            json.dumps(order) + "\n",
        )
        for name in ("pos_legacy", "pos_modern", "online"):
            ingest(
                source_from_spec(load_spec(name, "bronze")),
                date,
                raw,
                bronze,
                spark=spark,
                audit_db=audit_db,
            )
        return run_silver(
            silver_job(load_spec("transactions", "silver")),
            date,
            bronze,
            silver,
            spark=spark,
            audit_db=audit_db,
        )

    def gold(name, date=None):
        return run_gold(
            gold_job(load_spec(name, "gold")),
            date,
            silver,
            gold_root,
            spark=spark,
            audit_db=audit_db,
        )

    def read(layer_root, table):
        root = silver if layer_root == "silver" else gold_root
        return spark.read.format("delta").load(f"{root}/{table}")

    def land_product_v2():
        """Land the second product snapshot (price change) and reconform product_clean."""
        _land(
            raw,
            "product_master",
            "snapshot_date",
            SNAP2,
            "product_master.csv",
            PROD_HDR
            + "SKU-0001,Beverages,AquaPure,AquaPure Pro,1L,2.20,2021-01-01,,active\n",
        )
        ingest(
            source_from_spec(load_spec("product_master", "bronze")),
            SNAP2,
            raw,
            bronze,
            spark=spark,
            audit_db=audit_db,
        )
        run_silver(
            silver_job(load_spec("product_clean", "silver")),
            SNAP2,
            bronze,
            silver,
            spark=spark,
            audit_db=audit_db,
        )

    return {
        "process": process,
        "gold": gold,
        "read": read,
        "land_product_v2": land_product_v2,
    }


def _build_dims(inc, snap=SNAP1):
    # Dims are incremental (read silver where snapshot_date == ds, lookback 0), so they run
    # at the snapshot date; dim_date is a static calendar (no date).
    inc["gold"]("dim_date")
    inc["gold"]("dim_product", snap)
    inc["gold"]("dim_store", snap)
    inc["gold"]("dim_promotion", snap)


def test_fact_window_is_point_in_time_and_catches_late_rows(inc):
    # Day 1: one POS sale (+ the day's online order). Window [D1-4, D1] = just D1's rows.
    inc["process"](D1, [_legacy_row("T1", D1)])
    _build_dims(inc)
    n1 = inc["gold"]("fact_sales", D1)["fact_sales"]
    assert n1 == 2  # T1 + ord-2024-04-01-0

    # Day 2: a new sale (event D2) AND a late arrival (event D1, arriving in D2's file).
    inc["process"](D2, [_legacy_row("T2", D2), _legacy_row("T3-late", D1)])
    # The D2 run's window [D2-4, D2] spans D1..D2 (within 4 days), so it re-touches D1 and
    # upserts the late row — point-in-time (never reads > D2), idempotent on the overlap.
    counts = inc["gold"]("fact_sales", D2)
    assert (
        counts["fact_sales"] == 5
    )  # T1, ord-D1, T2, T3-late, ord-D2 (all dates in window)

    fact = inc["read"]("gold", "fact_sales")
    by_id = {r.transaction_id: r for r in fact.collect()}
    assert set(by_id) == {"T1", "ord-2024-04-01-0", "T2", "T3-late", "ord-2024-04-02-0"}
    assert by_id["T1"].event_date == D1  # day-1 history survived the merge
    assert by_id["T3-late"].event_date == D1  # late row upserted into the D1 partition
    assert by_id["T2"].event_date == D2

    # Re-running the same date re-merges the same window to the same state (idempotent).
    inc["gold"]("fact_sales", D2)
    again = {r.transaction_id: r for r in inc["read"]("gold", "fact_sales").collect()}
    assert set(again) == set(by_id)


def test_fact_sales_daily_recomputes_affected_dates(inc):
    inc["process"](D1, [_legacy_row("T1", D1, qty=1)])
    _build_dims(inc)
    inc["gold"]("fact_sales", D1)
    inc["gold"]("fact_sales_daily", D1)

    # Day 2 adds a late D1 row -> D1 is inside the D2 run's window, so its aggregate is
    # recomputed (now 2 D1 POS lines of SKU-0001 + the D1 online line = qty 3 for
    # Beverages/East on D1).
    inc["process"](D2, [_legacy_row("T2", D2), _legacy_row("T3-late", D1)])
    inc["gold"]("fact_sales", D2)
    inc["gold"]("fact_sales_daily", D2)

    daily = {
        (r.event_date, r.category, r.region): r
        for r in inc["read"]("gold", "fact_sales_daily").collect()
    }
    assert daily[(D1, "Beverages", "East")].total_quantity == 3  # T1 + T3-late + ord-D1
    assert daily[(D2, "Beverages", "East")].total_quantity == 2  # T2 + ord-D2


def test_dim_product_scd2_merge_closes_prior_version(inc):
    inc["process"](D1, [_legacy_row("T1", D1)])
    _build_dims(inc)

    before = [
        r for r in inc["read"]("gold", "dim_product").collect() if r.sku == "SKU-0001"
    ]
    assert len(before) == 1 and before[0].is_current
    original_sk = before[0].product_sk  # the SNAP1-opened version's surrogate key

    # A new price snapshot -> reconform -> MERGE dim_product at SNAP2 (closes v1, opens v2).
    inc["land_product_v2"]()
    inc["gold"]("dim_product", SNAP2)

    rows = {
        r.is_current: r
        for r in inc["read"]("gold", "dim_product").collect()
        if r.sku == "SKU-0001"
    }
    assert len(rows) == 2
    closed, current = rows[False], rows[True]
    assert closed.product_sk == original_sk  # prior version updated in place (MERGE)
    assert closed.valid_to == dt.date(2024, 4, 7) and closed.list_price == 2.00
    assert current.valid_from == dt.date(2024, 4, 8) and current.list_price == 2.20
