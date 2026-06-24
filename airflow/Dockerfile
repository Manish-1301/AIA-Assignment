# Airflow + Java 17 (PySpark needs a JVM) + our analytics deps.
# PySpark 4.x requires Java 17; the stock airflow image ships neither Java nor
# pyspark, so we extend it once here instead of reinstalling on every container
# start via _PIP_ADDITIONAL_REQUIREMENTS.
FROM apache/airflow:2.10.5

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
# PySpark finds `java` on PATH; no need to hardcode an arch-specific JAVA_HOME.

USER airflow
RUN pip install --no-cache-dir \
    "pyspark==4.1.1" \
    "delta-spark==4.3.0" \
    "duckdb==1.4.1" \
    "pyyaml>=6.0" \
    "statsforecast>=2.0" \
    "joblib>=1.4"

# The forecast retrain task reads gold via DuckDB `delta_scan` (not Spark), so the
# container needs DuckDB's `delta` extension available offline. Pre-install it into the
# image's extension cache at build time (network available here); runtime `LOAD delta`
# then resolves from the cache without a download.
RUN python -c "import duckdb; c = duckdb.connect(); c.execute('INSTALL delta'); c.close()"

# Pre-resolve the Delta Lake jars into the image's Ivy cache so pipeline runs never
# need network: a one-shot Delta-configured session pulls io.delta:delta-spark_4.1_2.13
# (matching delta-spark 4.3.0 / Spark 4.1.x) into ~/.ivy2, where spark.jars.packages
# finds it offline at runtime.
RUN python -c "from pyspark.sql import SparkSession; \
SparkSession.builder.master('local[1]') \
  .config('spark.jars.packages', 'io.delta:delta-spark_4.1_2.13:4.3.0') \
  .config('spark.sql.extensions', 'io.delta.sql.DeltaSparkSessionExtension') \
  .config('spark.sql.catalog.spark_catalog', 'org.apache.spark.sql.delta.catalog.DeltaCatalog') \
  .getOrCreate().stop()"
