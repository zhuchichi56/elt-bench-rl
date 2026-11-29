"""Credential-free local DuckDB warehouse adapter.

Provides millisecond schema isolation, full SQL analytics parity with cloud
warehouses, and zero external credentials — ideal for local integration testing,
fast RL debugging, and high-throughput local rollouts.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from elt_bench_rl.warehouses.base import (
    WarehouseAdapter,
    WarehouseConfig,
    WarehouseNamespace,
    register_warehouse,
)


def _safe_ident(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", raw).lower()


@register_warehouse("duckdb")
class DuckDBWarehouseAdapter(WarehouseAdapter):
    """Local DuckDB destination adapter (in-memory or file-backed)."""

    def __init__(self, config: WarehouseConfig) -> None:
        super().__init__(config)
        self._db_path: str = str(config.extra.get("path", ":memory:"))
        self._conn: duckdb.DuckDBPyConnection | None = None

    def connect(self) -> None:
        if self._conn is None:
            if self._db_path != ":memory:":
                Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = duckdb.connect(self._db_path)

    def _ensure_conn(self) -> duckdb.DuckDBPyConnection:
        if self._conn is None:
            self.connect()
        assert self._conn is not None
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def quote_ident(self, ident: str) -> str:
        escaped = ident.replace('"', '""')
        return f'"{escaped}"'

    def normalize_ident(self, ident: str) -> str:
        return ident.lower()

    def qualify_table(self, ns: WarehouseNamespace, table: str) -> str:
        return f"{self.quote_ident(ns.schema)}.{self.quote_ident(table)}"

    def create_isolated_namespace(
        self, rollout_id: str, logical_schema: str
    ) -> WarehouseNamespace:
        conn = self._ensure_conn()
        schema = _safe_ident(f"rl_{logical_schema}_{rollout_id}")
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {self.quote_ident(schema)}")
        conn.execute(f"SET schema = '{schema}'")
        return WarehouseNamespace(
            database=self.config.database or "main",
            schema=schema,
            logical_schema=logical_schema,
        )

    def drop_namespace(self, ns: WarehouseNamespace) -> None:
        conn = self._ensure_conn()
        conn.execute(f"DROP SCHEMA IF EXISTS {self.quote_ident(ns.schema)} CASCADE")

    def execute_ddl(self, sql: str, ns: WarehouseNamespace) -> None:
        conn = self._ensure_conn()
        conn.execute(f"SET schema = '{ns.schema}'")
        conn.execute(sql)

    def query_df(self, sql: str, ns: WarehouseNamespace | None = None) -> pd.DataFrame:
        conn = self._ensure_conn()
        if ns is not None:
            conn.execute(f"SET schema = '{ns.schema}'")
        return conn.execute(sql).df()

    def list_tables(self, ns: WarehouseNamespace) -> list[str]:
        conn = self._ensure_conn()
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE lower(table_schema) = ? AND table_type IN ('BASE TABLE', 'VIEW')",
            [ns.schema.lower()],
        ).fetchall()
        return [str(r[0]) for r in rows]

    def table_row_count(self, ns: WarehouseNamespace, table: str) -> int:
        conn = self._ensure_conn()
        row = conn.execute(
            f"SELECT COUNT(*) FROM {self.qualify_table(ns, table)}"
        ).fetchone()
        return int(row[0]) if row else 0

    def load_dataframe(
        self, ns: WarehouseNamespace, table: str, df: pd.DataFrame
    ) -> int:
        conn = self._ensure_conn()
        tmp_view = f"_tmp_load_{_safe_ident(table)}"
        conn.register(tmp_view, df)
        try:
            fqn = self.qualify_table(ns, table)
            conn.execute(f"CREATE OR REPLACE TABLE {fqn} AS SELECT * FROM {tmp_view}")
        finally:
            conn.unregister(tmp_view)
        return len(df)

    def dbt_profile_dict(
        self, ns: WarehouseNamespace, profile_name: str = "elt_bench"
    ) -> dict[str, Any]:
        return {
            profile_name: {
                "target": "dev",
                "outputs": {
                    "dev": {
                        "type": "duckdb",
                        "path": self._db_path,
                        "schema": ns.schema,
                        "threads": 4,
                    }
                },
            }
        }
