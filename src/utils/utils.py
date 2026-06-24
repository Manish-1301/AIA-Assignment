"""Shared Spark column helpers used across the bronze/silver/gold transform tasks.

Small, pure ``Column``-returning helpers so each per-task transform file stays focused
on its own logic instead of re-deriving the same expressions. Layer-/task-specific
constants (timestamp formats, the canonical category list, SCD sentinels, …) stay in
the task files that own them; only the genuinely reusable expressions live here.
"""

from __future__ import annotations

from pyspark.sql import Column
from pyspark.sql import functions as F


def surrogate_key(*cols) -> Column:
    """Deterministic surrogate key — SHA-256 over the natural-key parts.

    Stable across full rebuilds (same inputs → same key), so downstream references
    survive a regenerated dimension. Accepts column names or ``Column`` expressions.
    """
    return F.sha2(F.concat_ws("|", *cols), 256)


def row_hash(*cols) -> Column:
    """Content fingerprint (Data Vault HASH_DIFF) over the *payload* columns only.

    PLAN.md §0.2: a change-detection column on every silver/gold table — NOT a unique
    id (identical content collides on purpose). Callers pass only the business/tracked
    columns, deliberately EXCLUDING the merge key, ``trans_timestamp`` and lineage. It
    drives the SCD-2 / Type-1 merge decisions (open a new version / update only on a
    real change) and is the idempotency guard for the dim_product Option-B merge.
    """
    parts = [F.coalesce(F.col(c).cast("string"), F.lit("__NULL__")) for c in cols]
    return F.sha2(F.concat_ws("||", *parts), 256)


def parse_timestamp(col: Column, formats: list[str]) -> Column:
    """First of ``formats`` that parses wins; null if none do.

    ``try_to_timestamp`` returns NULL on a non-matching string instead of raising
    (Spark runs in ANSI mode), so the coalesce can fall through the candidates.
    """
    return F.coalesce(*[F.try_to_timestamp(col, F.lit(fmt)) for fmt in formats])


def normalize_currency(col: Column) -> Column:
    """Currency variants (``$`` / ``usd`` / ``Usd`` / ``USD``) → ``USD`` (clean-in-place)."""
    up = F.upper(F.trim(col))
    return F.when((up == "USD") | (col == "$"), F.lit("USD")).otherwise(up)


def canonical_casing(col: Column, values: list[str]) -> Column:
    """Map an any-casing string to its canonical form from ``values``; else ``initcap``.

    Builds a lowercased lookup of the allowed values (handles e.g. ``"beverages"`` →
    ``"Beverages"`` and preserves intentional camelCase like ``"PersonalCare"``).
    """
    mapping = F.create_map([F.lit(x) for v in values for x in (v.lower(), v)])
    return F.coalesce(mapping[F.lower(F.trim(col))], F.initcap(F.trim(col)))
