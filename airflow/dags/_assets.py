"""Shared dataset (data-aware scheduling) helper for the silver/gold DAGs.

A :class:`Dataset` identifies a produced table. Silver and gold transform tasks
declare the tables they write as ``outlets``; downstream gold DAGs ``schedule`` on
those same datasets. The URI must match **exactly** between producer and consumer,
so both sides build it through this one helper. (Not a DAG file — just a helper that
lives in the dags/ folder so every DAG module can import it.)
"""

from __future__ import annotations

from airflow.datasets import Dataset


def table_dataset(layer: str, table: str) -> Dataset:
    """Stable dataset identity for a layer/table, e.g. ``cpg://silver/transactions_clean``."""
    return Dataset(f"cpg://{layer}/{table}")
