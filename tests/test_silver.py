"""Tests for the metadata-driven silver layer.

We synthesize a tiny raw landing zone, run the *real* bronze engine to produce
bronze Parquet, then run the *real* silver jobs (built from their YAML specs, the
way run_job / the DAG do) on top — so this exercises the whole bronze->silver
chain and guards that the silver specs stay in sync with the transforms.

Coverage: schema unification + renamed columns, per-source mixed timestamp
parsing (incl. the dd/MM vs MM/dd disambiguation), currency normalization,
retry-duplicate dedup, structural validation -> quarantine (referential gaps flow
through to gold rather than being quarantined here), late-arrival event_date preserved
as a column, the product changes-only feed, store opened/closed snapshots, promo dedup,
and the audit watermark.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from src import audit
from src.bronze import ingest, source_from_spec
from src.job_spec import load_spec
from src.silver import job_from_spec, run

DATE = dt.date(2024, 4, 1)  # the business date we process to silver
SNAP1 = dt.date(2024, 4, 1)  # product/store/promo snapshot dates
SNAP2 = dt.date(2024, 4, 8)  # second product snapshot (price change)
STORE_SNAP2 = dt.date(2024, 7, 1)  # second store snapshot (population change)
PROMO_SNAP2 = dt.date(2024, 5, 1)  # second promo snapshot (repeat -> dedup)


def _land(
    root: Path, subdir: str, partition: str, date: dt.date | None, fname: str, text: str
) -> None:
    d = root / subdir / (f"{partition}={date.isoformat()}" if partition else "")
    d.mkdir(parents=True, exist_ok=True)
    (d / fname).write_text(text)


def _bsrc(name: str):
    return source_from_spec(load_spec(name, "bronze"))


@pytest.fixture
def silver_world(spark, tmp_path):
    """Build raw -> bronze -> silver and return the roots for assertions."""
    raw = tmp_path / "raw"
    bronze = tmp_path / "bronze"
    silver = tmp_path / "silver"
    audit_db = tmp_path / "audit.duckdb"

    # ---- raw landing ----------------------------------------------------- #
    _land(
        raw,
        "sales/pos_legacy",
        "date",
        DATE,
        "pos_legacy_20240401.csv",
        "transaction_id,timestamp,sku,store_id,quantity,unit_price,currency\n"
        "TXL-1,2024-04-01 01:52:41,SKU-0001,S001,3,6.76,USD\n"
        "TXL-1,2024-04-01 01:52:41,SKU-0001,S001,3,6.76,USD\n"  # retry duplicate
        "TXL-2,01/04/2024 02:00,SKU-0002,,,$\n"  # null store + null qty + $
        "TXL-3,2024-03-30 10:00:00,SKU-0001,S001,2,5.00,usd\n"  # late arrival + currency variant
        "TXL-4,2024-04-01 09:00:00,SKU-0001,S999,1,1.00,USD\n"  # unknown store
        "TXL-5,2024-04-01 09:30:00,SKU-9123,S001,1,1.00,USD\n"  # unknown sku
        "TXL-6,02/04/2024 03:30,SKU-0001,S001,1,2.00,USD\n",  # dd/MM alt format -> 04-02
    )
    # pos_modern pre-cutover: no discount column (bronze pads it null).
    _land(
        raw,
        "sales/pos_modern",
        "date",
        DATE,
        "pos_modern_20240401.csv",
        "txn_id,event_time,sku,store_id,qty,price,currency\n"
        "TXM-1,03/29/2024 05:24:55,SKU-0003,S046,4,2.99,USD\n"  # MM/dd -> 03-29 (late), West
        "TXM-2,2024-04-01 04:38:46,SKU-0003,S047,2,3.81,USD\n",  # ISO alt format, South
    )
    o1 = {
        "order_id": "ord-1",
        "order_ts": "2024-04-01T02:17:15Z",
        "channel": "online",
        "customer_region": "East",
        "currency": "USD",
        "items": [
            {"sku": "SKU-0001", "quantity": 4, "unit_price": 2.16, "discount": 0.0}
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
    _land(
        raw,
        "sales/online",
        "date",
        DATE,
        "online_20240401.json",
        json.dumps(o1) + "\n" + json.dumps(o2) + "\n",
    )

    # product_master is a changes-only feed (every row is a change-point): the SNAP1 seed,
    # then SNAP2 carrying ONLY the SKU that changed (SKU-0001's price).
    prod_hdr = "sku,category,brand,product_family,package_size,list_price,launch_date,discontinued_date,status\n"
    prod_body = (
        "SKU-0002,snacks,CrunchCo,CrunchCo Max,250g,1.50,2021-01-01,,active\n"  # lowercase category
        "SKU-0003,Dairy,DairyBest,DairyBest Fresh,1L,3.00,2021-01-01,,active\n"
        "SKU-0022,Bakery,MornBake,MornBake Gold,single,2.00,2021-01-01,,active\n"
        "SKU-0035,Frozen,FrostFresh,FrostFresh Mini,500g,4.00,2021-01-01,,active\n"
    )
    _land(
        raw,
        "product_master",
        "snapshot_date",
        SNAP1,
        "product_master.csv",
        prod_hdr
        + "SKU-0001,Beverages,AquaPure,AquaPure Pro,1L,2.00,2021-01-01,,active\n"
        + prod_body,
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

    # New store schema: opened/closed deltas (blank closed_date == still open).
    store_hdr = "store_id,region,city,population,climate_zone,opened_date,closed_date\n"
    _land(
        raw,
        "store_reference",
        "snapshot_date",
        SNAP1,
        "store_reference.csv",
        store_hdr + "S001,East,Boston,100000,Temperate,2024-01-01,\n"
        "S046,West,Phoenix,200000,Hot,2024-01-01,\n"
        "S047,South,Miami,300000,Coastal,2024-01-01,\n",
    )
    _land(
        raw,
        "store_reference",
        "snapshot_date",
        STORE_SNAP2,
        "store_reference.csv",
        store_hdr + "S001,East,Boston,150000,Temperate,2024-01-01,\n"
        "S046,West,Phoenix,200000,Hot,2024-01-01,\n"
        "S047,South,Miami,300000,Coastal,2024-01-01,\n",
    )  # pop change

    # New promo schema: per-row category + discount_pct (no discount_depth).
    promo_hdr = (
        "promo_id,sku,category,region,start_date,end_date,discount_pct,promo_type\n"
    )
    promo_row = "P00001,SKU-0001,Beverages,East,2024-04-01,2024-04-10,0.20,TPR\n"
    _land(
        raw,
        "promotions",
        "snapshot_date",
        SNAP1,
        "promotions.csv",
        promo_hdr + promo_row,
    )
    _land(
        raw,
        "promotions",
        "snapshot_date",
        PROMO_SNAP2,
        "promotions.csv",
        promo_hdr + promo_row,
    )  # repeat

    _land(
        raw,
        "seasonal_calendar",
        "",
        None,
        "seasonal_calendar.csv",
        "region,month,season,is_holiday_period\n"
        "East,4,Spring,False\nNorth,4,Spring,False\nWest,4,Spring,False\nSouth,4,Spring,False\n",
    )

    # ---- bronze ---------------------------------------------------------- #
    for name in ("pos_legacy", "pos_modern", "online"):
        ingest(_bsrc(name), DATE, raw, bronze, spark=spark, audit_db=audit_db)
    ingest(_bsrc("product_master"), SNAP1, raw, bronze, spark=spark, audit_db=audit_db)
    ingest(_bsrc("product_master"), SNAP2, raw, bronze, spark=spark, audit_db=audit_db)
    ingest(_bsrc("store_reference"), SNAP1, raw, bronze, spark=spark, audit_db=audit_db)
    ingest(
        _bsrc("store_reference"),
        STORE_SNAP2,
        raw,
        bronze,
        spark=spark,
        audit_db=audit_db,
    )
    ingest(_bsrc("promotions"), SNAP1, raw, bronze, spark=spark, audit_db=audit_db)
    ingest(
        _bsrc("promotions"), PROMO_SNAP2, raw, bronze, spark=spark, audit_db=audit_db
    )
    ingest(
        _bsrc("seasonal_calendar"), None, raw, bronze, spark=spark, audit_db=audit_db
    )

    # ---- silver (reference first, then transactions) --------------------- #
    def _silver(job_name, date=None):
        return run(
            job_from_spec(load_spec(job_name, "silver")),
            date,
            bronze,
            silver,
            spark=spark,
            audit_db=audit_db,
        )

    # reference tables are incremental now: run each snapshot in date order (the
    # second snapshot exercises the per-snapshot change-detection / upsert).
    _silver("product_clean", SNAP1)
    _silver("product_clean", SNAP2)
    _silver("store_clean", SNAP1)
    _silver("store_clean", STORE_SNAP2)
    _silver("promotions_clean", SNAP1)
    _silver("promotions_clean", PROMO_SNAP2)
    _silver("seasonal_clean")  # static, no snapshot date
    counts = _silver("transactions", DATE)

    return {"spark": spark, "silver": silver, "audit_db": audit_db, "counts": counts}


def _read(world, table):
    return world["spark"].read.format("delta").load(f"{world['silver']}/{table}")


def _by_id(df):
    return {r.transaction_id: r for r in df.collect()}


def test_clean_and_quarantine_split(silver_world):
    clean = _read(silver_world, "transactions_clean")
    quar = _read(silver_world, "quarantine")
    # 5 legacy + 2 modern + 3 online (after dedup). Validation is structural only, so the
    # unknown-store (TXL-4) and unknown-sku (TXL-5) rows flow through to gold (resolved
    # against the dims there, or left unattributed) instead of being quarantined.
    assert clean.count() == 10
    assert quar.count() == 1
    assert silver_world["counts"] == {"transactions_clean": 10, "quarantine": 1}
    assert {r.transaction_id for r in quar.collect()} == {"TXL-2"}


def test_dedup_removes_retry_duplicate(silver_world):
    clean = _by_id(_read(silver_world, "transactions_clean"))
    assert sum(1 for tid in clean if tid == "TXL-1") == 1  # the duplicate collapsed


def test_quarantine_reasons(silver_world):
    quar = _by_id(_read(silver_world, "quarantine"))
    # Structural failures only: TXL-2 has a null store (POS) and a null quantity.
    assert set(quar["TXL-2"].reject_reasons) == {"null_store_id", "invalid_quantity"}


def test_currency_normalized_in_place(silver_world):
    clean = _read(silver_world, "transactions_clean")
    assert {r.currency for r in clean.collect()} == {"USD"}  # 'usd' / '$' folded to USD


def test_timestamp_formats_disambiguated_per_source(silver_world):
    clean = _by_id(_read(silver_world, "transactions_clean"))
    assert clean["TXL-6"].event_date == dt.date(2024, 4, 2)  # legacy dd/MM
    assert clean["TXM-1"].event_date == dt.date(
        2024, 3, 29
    )  # modern MM/dd (not 03-... wrong order)


def test_late_arrival_event_date_preserved(silver_world):
    clean = _by_id(_read(silver_world, "transactions_clean"))
    row = clean["TXL-3"]
    assert row.event_date == dt.date(2024, 3, 30)  # before the file_date
    assert row.file_date == DATE and row.event_date < row.file_date


def test_pos_region_deferred_and_online_line_grain(silver_world):
    clean = _by_id(_read(silver_world, "transactions_clean"))
    # POS region is resolved downstream in gold (via dim_store), so it is NULL in silver;
    # only online carries its own customer_region. Online explodes to one row per line item.
    assert clean["TXL-1"].region is None  # POS: resolved at gold
    assert clean["TXM-1"].region is None  # POS: resolved at gold
    assert clean["ord-2-1"].region == "North"  # online customer_region; line grain id
    assert clean["ord-2-1"].channel == "online" and clean["ord-2-1"].store_id is None


def test_modern_pre_cutover_discount_defaults_zero(silver_world):
    clean = _by_id(_read(silver_world, "transactions_clean"))
    assert clean["TXM-1"].discount == 0.0  # padded-null discount coalesced to 0


def test_product_changes_only_and_casing(silver_world):
    prod = _read(silver_world, "product_clean")
    rows = prod.collect()
    # Changes-only feed: 5-SKU seed at SNAP1 + just SKU-0001's price change at SNAP2 = 6 rows
    # (SKU-0001 has 2 change-points, the other 4 SKUs have 1 each).
    assert prod.count() == 6
    assert sum(1 for r in rows if r.sku == "SKU-0001") == 2
    assert {r.category for r in rows if r.sku == "SKU-0002"} == {
        "Snacks"
    }  # casing fixed


def test_store_latest_snapshot_wins(silver_world):
    stores = _by_id_col(_read(silver_world, "store_clean"), "store_id")
    assert stores["S001"].population == 150000  # the later snapshot
    assert stores["S001"].is_active is True  # closed_date is null -> still open


def test_store_is_active_indicator(spark):
    """conform_store derives is_active from closed_date: a blank/null closed_date is an
    open store (active); a set closed_date is a closed store (inactive)."""
    from src.silver.conform_store import conform_store

    snap = spark.createDataFrame(
        [
            ("S001", "east", "Boston", "100000", "Temperate", "2024-01-01", ""),  # open
            (
                "S002",
                "West",
                "Phoenix",
                "200000",
                "Hot",
                "2023-01-01",
                "2024-03-31",
            ),  # closed
        ],
        [
            "store_id",
            "region",
            "city",
            "population",
            "climate_zone",
            "opened_date",
            "closed_date",
        ],
    )
    out = conform_store(spark, {"snapshot": snap}, date=dt.date(2024, 4, 1))[
        "store_clean"
    ]
    rows = {r.store_id: r for r in out.collect()}
    assert rows["S001"].is_active is True and rows["S001"].closed_date is None
    assert rows["S002"].is_active is False and rows["S002"].closed_date == dt.date(
        2024, 3, 31
    )


def test_promotions_deduped_to_one_per_id(silver_world):
    promos = _read(silver_world, "promotions_clean")
    assert promos.count() == 1
    assert promos.collect()[0].promo_id == "P00001"


def test_seasonal_typed(silver_world):
    seasonal = _read(silver_world, "seasonal_clean")
    assert seasonal.count() == 4
    row = seasonal.collect()[0]
    assert isinstance(row.month, int) and isinstance(row.is_holiday_period, bool)


def test_audit_watermarks(silver_world):
    marks = {
        (layer, tbl): d
        for layer, tbl, d in audit.current_watermarks(silver_world["audit_db"])
    }
    assert marks[("silver", "transactions_clean")] == DATE
    assert marks[("silver", "quarantine")] == DATE
    assert (
        marks[("silver", "product_clean")] == SNAP2
    )  # incremental: last snapshot processed


def _by_id_col(df, col):
    return {getattr(r, col): r for r in df.collect()}
