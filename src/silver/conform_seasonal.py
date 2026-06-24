"""Silver transform: type the static region x month seasonal calendar."""

from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils import row_hash


def conform_seasonal(
    spark: SparkSession, inputs, *, date=None, params=None
) -> dict[str, DataFrame]:
    seasonal_clean = (
        inputs["seasonal"]
        .withColumn("region", F.initcap(F.trim("region")))
        .withColumn("month", F.col("month").cast("int"))
        .withColumn("season", F.initcap(F.trim("season")))
        .withColumn("is_holiday_period", F.col("is_holiday_period").cast("boolean"))
        .withColumn("row_hash", row_hash("season", "is_holiday_period"))
        .select("region", "month", "season", "is_holiday_period", "row_hash")
    )
    return {"seasonal_clean": seasonal_clean}
