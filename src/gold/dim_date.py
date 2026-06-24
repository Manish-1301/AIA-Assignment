"""Gold transform: calendar dimension over a fixed wide window.

Pre-generated so every fact resolves a ``date_sk`` regardless of the transaction date
range. ``season``/``is_holiday_period`` are folded in by month from silver
``seasonal_clean`` (region-invariant in this data); ``date_sk`` is the yyyymmdd key.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

DIM_DATE_START = "2024-01-01"
DIM_DATE_END = "2027-12-31"


def dim_date(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    days = spark.sql(
        f"SELECT explode(sequence(DATE '{DIM_DATE_START}', DATE '{DIM_DATE_END}', INTERVAL 1 DAY)) AS date"
    )
    cal = days.select(
        F.date_format("date", "yyyyMMdd").cast("int").alias("date_sk"),
        F.col("date"),
        F.year("date").alias("year"),
        F.quarter("date").alias("quarter"),
        F.month("date").alias("month"),
        F.dayofmonth("date").alias("day"),
        F.dayofweek("date").alias("day_of_week"),  # 1=Sun .. 7=Sat
        F.dayofweek("date").isin(1, 7).alias("is_weekend"),
    )
    # season/is_holiday_period are region-invariant here -> one row per month
    season = (
        inputs["seasonal"]
        .select("month", "season", "is_holiday_period")
        .dropDuplicates(["month"])
    )
    return {"dim_date": cal.join(F.broadcast(season), "month", "left").drop("month")}
