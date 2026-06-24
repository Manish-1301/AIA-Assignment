"""Shared pytest fixtures: one session-scoped SparkSession for all tests."""

from __future__ import annotations

import pytest

from src.spark_session import get_spark


@pytest.fixture(scope="session")
def spark():
    # Single thread -> deterministic, quiet, fast enough for the tiny fixtures.
    sess = get_spark("cpg-tests", local_threads="1")
    sess.sparkContext.setLogLevel("ERROR")
    yield sess
    sess.stop()
