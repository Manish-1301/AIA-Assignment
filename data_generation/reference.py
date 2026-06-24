"""Builders for the slow-changing reference / dimension data (REBUILD).

Produces in-memory tables (lists of dicts) for the product catalog, store
master, promotions and seasonal calendar. The generator script turns these into
the actual cadence snapshots on disk (changes-only deltas + a genesis seed).
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from . import config as C


# --------------------------------------------------------------------------- #
# Calendar helpers
# --------------------------------------------------------------------------- #
def mondays(start: dt.date, end: dt.date) -> list[dt.date]:
    """Every Monday in [start, end]. Used for product_master weekly cadence."""
    d = start + dt.timedelta(days=(7 - start.weekday()) % 7)  # first Monday >= start
    out = []
    while d <= end:
        out.append(d)
        d += dt.timedelta(days=7)
    return out


def quarter_starts(start: dt.date, end: dt.date) -> list[dt.date]:
    """1st of Jan/Apr/Jul/Oct within [start, end]."""
    q_month = ((start.month - 1) // 3) * 3 + 1
    cur = dt.date(start.year, q_month, 1)
    out = []
    while cur <= end:
        if cur >= start:
            out.append(cur)
        m = cur.month + 3
        y = cur.year + (m - 1) // 12
        cur = dt.date(y, ((m - 1) % 12) + 1, 1)
    return out


def month_firsts(start: dt.date, end: dt.date) -> list[dt.date]:
    """1st of every month within [start, end]."""
    cur = dt.date(start.year, start.month, 1)
    out = []
    while cur <= end:
        if cur >= dt.date(start.year, start.month, 1):
            out.append(cur)
        cur = _add_month(cur)
    return out


# --------------------------------------------------------------------------- #
# Catalog: ~500 SKUs. N_SEED_SKUS predate the window (launch <= START_DATE); the
# rest launch on a Monday inside the window. ~5% discontinue on a later Monday.
# --------------------------------------------------------------------------- #
def build_catalog(rng: np.random.Generator) -> list[dict]:
    brands_by_cat: dict[str, list[str]] = {}
    for brand, cat in C.BRANDS.items():
        brands_by_cat.setdefault(cat, []).append(brand)

    families_by_brand: dict[str, list[str]] = {}
    for brand in C.BRANDS:
        n_fam = int(rng.integers(2, 5))  # 2-4 families
        families_by_brand[brand] = [
            f"{brand} {suffix}" for suffix in _family_suffixes(n_fam, rng)
        ]

    weekly = mondays(C.START_DATE, C.END_DATE)
    cats = list(C.CATEGORIES)
    skus: list[dict] = []
    for i in range(C.N_SKUS):
        category = cats[i % len(cats)] if i < len(cats) else str(rng.choice(cats))
        brand = str(rng.choice(brands_by_cat[category]))
        family = str(rng.choice(families_by_brand[brand]))
        low, high = C.CATEGORIES[category]
        list_price = round(float(rng.uniform(low, high)), 2)

        if i < C.N_SEED_SKUS:
            # predates the window -> part of the 2025-01-01 genesis catalog.
            launch = C.START_DATE - dt.timedelta(days=int(rng.integers(30, 1500)))
        else:
            # launches on a Monday inside the window (a "launch" change-point).
            launch = weekly[int(rng.integers(1, len(weekly)))]

        # ~5% discontinue on a Monday >= 8 weeks after launch and inside window.
        discontinued = None
        if rng.random() < C.SKU_DISCONTINUE_FRACTION:
            earliest = max(launch + dt.timedelta(weeks=8), weekly[0])
            cands = [m for m in weekly if m >= earliest]
            if cands:
                discontinued = cands[int(rng.integers(0, len(cands)))]

        # Inconsistent category casing is a deliberate DQ issue (~10%).
        cat_value = category.lower() if rng.random() < 0.10 else category

        skus.append(
            {
                "sku": f"SKU-{i:04d}",
                "category": cat_value,
                "_category_canon": category,
                "brand": brand,
                "product_family": family,
                "package_size": str(rng.choice(C.PACKAGE_SIZES)),
                "list_price": list_price,
                "launch_date": launch,
                "discontinued_date": discontinued,
            }
        )
    return skus


def _family_suffixes(n: int, rng: np.random.Generator) -> list[str]:
    pool = [
        "Classic",
        "Zero",
        "Lite",
        "Max",
        "Original",
        "Gold",
        "Fresh",
        "Family",
        "Mini",
        "Pro",
    ]
    idx = rng.choice(len(pool), size=n, replace=False)
    return [pool[i] for i in idx]


# --------------------------------------------------------------------------- #
# Stores: N_SEED_STORES predate the window (opened <= START_DATE); the rest open
# at a later quarter start. ~4% close at a later quarter start (closed_date set).
# --------------------------------------------------------------------------- #
def build_stores(rng: np.random.Generator) -> list[dict]:
    qs = quarter_starts(C.START_DATE, C.END_DATE)
    later_qs = [q for q in qs if q > C.START_DATE]
    stores: list[dict] = []
    for i in range(C.N_STORES):
        region = C.REGIONS[i % len(C.REGIONS)]
        city = str(rng.choice(C.CITIES_BY_REGION[region]))
        population = int(rng.integers(50_000, 2_500_000))

        if i < C.N_SEED_STORES or not later_qs:
            opened = C.START_DATE - dt.timedelta(days=int(rng.integers(60, 1500)))
        else:
            opened = later_qs[int(rng.integers(0, len(later_qs)))]

        closed = None
        if rng.random() < C.STORE_CLOSE_FRACTION:
            cands = [q for q in later_qs if q > opened]
            if cands:
                closed = cands[int(rng.integers(0, len(cands)))]

        stores.append(
            {
                "store_id": f"S{i + 1:03d}",
                "region": region,
                "city": city,
                "population": population,
                "climate_zone": C.CLIMATE_BY_REGION[region],
                "opened_date": opened,
                "closed_date": closed,
            }
        )
    return stores


# --------------------------------------------------------------------------- #
# Promotions: monthly cohorts. Each promo is region-scoped and either sku-level
# (sku set, category = that sku's category) or category-level (sku blank). Tagged
# with cohort_month so the writer can emit each month's NEW promos incrementally.
# Deliberately allows overlapping windows on the same scope+region.
# --------------------------------------------------------------------------- #
def build_promotions(rng: np.random.Generator, skus: list[dict]) -> list[dict]:
    real = [s for s in skus if True]
    cat_of = {s["sku"]: s["_category_canon"] for s in real}
    sku_ids = [s["sku"] for s in real]
    cats = sorted({s["_category_canon"] for s in real})

    promos: list[dict] = []
    pid = 1
    for month in month_firsts(C.START_DATE, C.END_DATE):
        for _ in range(C.PROMOS_PER_MONTH):
            region = str(rng.choice(C.REGIONS))
            day_in_month = int(rng.integers(0, 25))
            start = month + dt.timedelta(days=day_in_month)
            end = start + dt.timedelta(days=int(rng.integers(*C.PROMO_LEN_DAYS)))
            if rng.random() < C.PROMO_CATEGORY_FRACTION:
                category = str(rng.choice(cats))
                sku = ""
            else:
                sku = str(rng.choice(sku_ids))
                category = cat_of[sku]
            promos.append(
                {
                    "promo_id": f"P{pid:05d}",
                    "sku": sku,  # "" == category-level
                    "category": category,
                    "region": region,
                    "start_date": start,
                    "end_date": end,
                    "promo_type": str(rng.choice(C.PROMO_TYPES)),
                    "discount_pct": round(float(rng.uniform(*C.PROMO_DISCOUNT)), 2),
                    "cohort_month": month,
                }
            )
            pid += 1
    return promos


def build_seasonal_calendar() -> list[dict]:
    """region x month seasonal reference with a holiday-period flag."""
    season_by_month = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Fall",
        10: "Fall",
        11: "Fall",
    }
    rows: list[dict] = []
    for region in C.REGIONS:
        for month in range(1, 13):
            rows.append(
                {
                    "region": region,
                    "month": month,
                    "season": season_by_month[month],
                    "is_holiday_period": month in C.HOLIDAY_MONTHS,
                }
            )
    return rows


def _add_month(d: dt.date) -> dt.date:
    if d.month == 12:
        return dt.date(d.year + 1, 1, 1)
    return dt.date(d.year, d.month + 1, 1)
