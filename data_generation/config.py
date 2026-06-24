"""Static configuration for the synthetic CPG raw-data generator (REBUILD).

Everything that controls *what* the world looks like (window, catalog shape,
cadences, data-quality injection rates) lives here so the generator logic stays
readable and the knobs are easy to find.

Rebuild semantics (PLAN.md §0):
  * window 2025-01-01 → 2026-06-21 (event dates), ~500 SKUs, ~125 stores.
  * sales daily — a file dated D carries business event_date D-1 plus a thinning
    tail of <=3-day-late stragglers (late arrival = a *delivery* offset).
  * product_master weekly (Mondays), changes-only, + a 2025-01-01 genesis seed.
  * promotions monthly (1st), incremental new promos for that month.
  * store_reference quarterly, opened/closed deltas only, + a 2025-01-01 baseline.
"""

from __future__ import annotations

import datetime as dt

# --------------------------------------------------------------------------- #
# Time window. START_DATE is both the first event date and the genesis-seed
# date for product_master + store_reference. END_DATE is the last event date.
# --------------------------------------------------------------------------- #
START_DATE = dt.date(2025, 1, 1)
END_DATE = dt.date(2026, 6, 21)  # inclusive (last event date)

SEED = 42

# --------------------------------------------------------------------------- #
# Catalog shape
# --------------------------------------------------------------------------- #
N_SKUS = 500
N_STORES = 125

# Of N_SKUS, this many exist at the genesis seed (launch_date <= START_DATE);
# the rest launch on Mondays across the window (so dim_product sees "launch"
# change-points and active count grows toward ~500).
N_SEED_SKUS = 480
# Of N_STORES, this many exist at the genesis baseline (opened <= START_DATE);
# the rest open at later quarter starts.
N_SEED_STORES = 118

REGIONS = ["East", "West", "North", "South"]

REGION_TO_POS = {
    "East": "pos_legacy",
    "North": "pos_legacy",
    "West": "pos_modern",
    "South": "pos_modern",
}

CLIMATE_BY_REGION = {
    "East": "Temperate",
    "West": "Hot",
    "North": "Cold",
    "South": "Coastal",
}

CITIES_BY_REGION = {
    "East": ["Boston", "Philadelphia", "Pittsburgh", "Newark", "Baltimore"],
    "West": ["Los Angeles", "Phoenix", "San Diego", "Las Vegas", "Sacramento"],
    "North": ["Minneapolis", "Detroit", "Chicago", "Milwaukee", "Columbus"],
    "South": ["Houston", "Miami", "Atlanta", "Tampa", "New Orleans"],
}

# category -> (price_low, price_high) for list price ($)
CATEGORIES = {
    "Beverages": (0.99, 6.49),
    "Snacks": (1.49, 5.99),
    "Dairy": (1.99, 8.99),
    "Bakery": (1.29, 7.49),
    "Frozen": (2.49, 12.99),
    "Household": (3.49, 18.99),
    "PersonalCare": (2.99, 15.99),
    "PetCare": (4.99, 24.99),
}

# brand -> category. 12 brands across the 8 categories.
BRANDS = {
    "AquaPure": "Beverages",
    "FizzPop": "Beverages",
    "CrunchCo": "Snacks",
    "SnackJoy": "Snacks",
    "DairyBest": "Dairy",
    "MornBake": "Bakery",
    "FrostFresh": "Frozen",
    "HomeShine": "Household",
    "CleanNest": "Household",
    "PureCare": "PersonalCare",
    "PawPantry": "PetCare",
    "WildWhisk": "Bakery",
}

PACKAGE_SIZES = ["100g", "250g", "500g", "1L", "2L", "6-pack", "12-pack", "single"]

# Seasonal monthly demand multiplier (index 0 == January).
SEASONAL_MONTH_MULT = [
    0.90,
    0.88,
    0.95,
    1.00,
    1.05,
    1.10,  # Jan-Jun
    1.15,
    1.12,
    1.00,
    0.98,
    1.20,
    1.35,  # Jul-Dec (holiday lift Nov/Dec)
]

HOLIDAY_MONTHS = {11, 12}  # November, December

# --------------------------------------------------------------------------- #
# Daily transaction volumes (mean before seasonal / weekend modifiers).
# Tuned with N_SKUS/N_STORES + ~537 days to land ~2.7-3.0M total rows.
# --------------------------------------------------------------------------- #
DAILY_BASE = {
    "pos_legacy": 1700,  # East + North physical stores
    "pos_modern": 2100,  # West + South physical stores
    "online_orders": 600,  # orders; ~2 line items each -> ~1100 item rows
}
ONLINE_ITEMS_PER_ORDER = (1, 3)  # inclusive range
WEEKEND_MULT = 1.25

# --------------------------------------------------------------------------- #
# Product-master change dynamics (weekly, changes-only)
# --------------------------------------------------------------------------- #
SKU_WEEKLY_PRICE_CHANGE = 0.012  # per-SKU prob of a list-price change each week
SKU_DISCONTINUE_FRACTION = 0.05  # fraction of SKUs that discontinue mid-window

# --------------------------------------------------------------------------- #
# Store change dynamics (quarterly, opened/closed deltas)
# --------------------------------------------------------------------------- #
STORE_CLOSE_FRACTION = 0.04  # fraction of stores that close mid-window

# --------------------------------------------------------------------------- #
# Promotions (monthly, incremental). Each promo is scoped by region and either a
# single sku (sku-level) or a whole category (sku blank == category-level).
# --------------------------------------------------------------------------- #
PROMO_TYPES = ["TPR", "FEATURE", "DISPLAY", "BOGO"]
PROMOS_PER_MONTH = 30  # new promos opened per month
PROMO_CATEGORY_FRACTION = 0.30  # fraction that are category-level (sku blank)
PROMO_LEN_DAYS = (7, 21)  # window length range
PROMO_DISCOUNT = (0.10, 0.50)  # discount_pct depth range
PROMO_UPLIFT_LAMBDA = 14  # extra txns/day for an active promoted scope+region

# --------------------------------------------------------------------------- #
# Schema drift: pos_modern emits a `discount` column only after this cutover
# (a mid-life POS software upgrade -> temporal schema drift the bronze
# `csv_schema_drift` reader resolves by column presence).
# --------------------------------------------------------------------------- #
POS_MODERN_DISCOUNT_CUTOVER = dt.date(2025, 4, 1)

# --------------------------------------------------------------------------- #
# Late arrival = a DELIVERY offset. A row for event_date E lands in the file
# dated E + 1 + offset (so offset 0 = normal 1-day latency; <=3 = up to 3 late).
# --------------------------------------------------------------------------- #
LATE_OFFSET_PROBS = {0: 0.90, 1: 0.05, 2: 0.03, 3: 0.02}

# --------------------------------------------------------------------------- #
# Data-quality injection rates (fraction of rows affected)
# --------------------------------------------------------------------------- #
DQ_NULL_STORE = 0.015  # missing store_id on POS rows
DQ_NULL_QTY = 0.010  # missing quantity
DQ_BAD_QTY = 0.005  # zero / negative quantity
DQ_CURRENCY_VARIANT = 0.08  # "$" / "usd" instead of "USD"
DQ_ALT_DATE_FORMAT = 0.06  # alternate date format on a row
DQ_UNKNOWN_SKU = 0.004  # sku not present in product_master
DQ_UNKNOWN_STORE = 0.003  # store_id not present in store_reference
DQ_DUPLICATE = 0.02  # retry duplicates appended to a day's file
