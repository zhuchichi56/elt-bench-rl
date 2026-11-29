"""Warehouse adapters package."""

from elt_bench_rl.warehouses.base import (
    WarehouseAdapter,
    WarehouseConfig,
    WarehouseNamespace,
    create_warehouse,
    list_registered_warehouses,
    register_warehouse,
)
from elt_bench_rl.warehouses.duckdb_adapter import DuckDBWarehouseAdapter
from elt_bench_rl.warehouses.postgres_adapter import PostgresWarehouseAdapter
from elt_bench_rl.warehouses.snowflake_adapter import SnowflakeWarehouseAdapter

__all__ = [
    "DuckDBWarehouseAdapter",
    "PostgresWarehouseAdapter",
    "SnowflakeWarehouseAdapter",
    "WarehouseAdapter",
    "WarehouseConfig",
    "WarehouseNamespace",
    "create_warehouse",
    "list_registered_warehouses",
    "register_warehouse",
]
