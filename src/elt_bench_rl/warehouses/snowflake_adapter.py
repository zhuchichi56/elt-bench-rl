"""Official ELT-Bench Snowflake destination warehouse adapter.

Supports isolated per-rollout schemas inside a shared Snowflake database
(``CREATE SCHEMA IF NOT EXISTS <db>.<rollout_schema>``), uppercase identifier
normalization matching ELT-Bench's ``SnowflakeConnector``, ``write_pandas``
loading, and dbt-snowflake / Airbyte configuration generation.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from elt_bench_rl.warehouses.base import (
    WarehouseAdapter,
    WarehouseConfig,
    WarehouseNamespace,
    register_warehouse,
)


def _safe_sf_ident(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", raw).upper()


@register_warehouse("snowflake")
class SnowflakeWarehouseAdapter(WarehouseAdapter):
    """Snowflake warehouse adapter compatible with official ELT-Bench."""

    def __init__(self, config: WarehouseConfig) -> None:
        super().__init__(config)
        self._conn: Any = None

    def connect(self) -> None:
        if self._conn is not None:
            return
        try:
            import snowflake.connector  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "Snowflake adapter requires `snowflake-connector-python`. "
                "Install with: uv sync --extra snowflake"
            ) from exc

        creds = dict(self.config.credentials)
        required = ("account", "user", "password")
        missing = [k for k in required if not creds.get(k)]
        if missing:
            raise ValueError(f"Missing Snowflake credentials: {missing}")

        connect_kwargs = {
            "account": creds["account"],
            "user": creds["user"],
            "password": creds["password"],
            "role": creds.get("role", "ACCOUNTADMIN"),
            "warehouse": creds.get("warehouse", "COMPUTE_WH"),
            "database": self.config.database or creds.get("database", "ELT"),
        }
        self._conn = snowflake.connector.connect(**connect_kwargs)

    def _ensure_conn(self) -> Any:
        if self._conn is None:
            self.connect()
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None

    def quote_ident(self, ident: str) -> str:
        # Rely on Snowflake's unquoted case-insensitive resolution for plain identifiers.
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ident):
            return ident.upper()
        escaped = ident.replace('"', '""')
        return f'"{escaped}"'

    def normalize_ident(self, ident: str) -> str:
        return ident.upper()

    def create_isolated_namespace(
        self, rollout_id: str, logical_schema: str
    ) -> WarehouseNamespace:
        conn = self._ensure_conn()
        db = _safe_sf_ident(self.config.database or self.config.credentials.get("database", "ELT"))
        schema = _safe_sf_ident(f"RL_{logical_schema}_{rollout_id}")
        cur = conn.cursor()
        try:
            cur.execute(f"CREATE DATABASE IF NOT EXISTS {db}")
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {db}.{schema}")
            cur.execute(f"USE DATABASE {db}")
            cur.execute(f"USE SCHEMA {db}.{schema}")
        finally:
            cur.close()
        return WarehouseNamespace(
            database=db,
            schema=schema,
            logical_schema=logical_schema,
        )

    def drop_namespace(self, ns: WarehouseNamespace) -> None:
        conn = self._ensure_conn()
        cur = conn.cursor()
        try:
            cur.execute(f"DROP SCHEMA IF EXISTS {ns.database}.{ns.schema} CASCADE")
        finally:
            cur.close()

    def execute_ddl(self, sql: str, ns: WarehouseNamespace) -> None:
        conn = self._ensure_conn()
        cur = conn.cursor()
        try:
            cur.execute(f"USE DATABASE {ns.database}")
            cur.execute(f"USE SCHEMA {ns.database}.{ns.schema}")
            cur.execute(sql)
        finally:
            cur.close()

    def query_df(self, sql: str, ns: WarehouseNamespace | None = None) -> pd.DataFrame:
        conn = self._ensure_conn()
        cur = conn.cursor()
        try:
            if ns is not None:
                cur.execute(f"USE DATABASE {ns.database}")
                cur.execute(f"USE SCHEMA {ns.database}.{ns.schema}")
            cur.execute(sql)
            cols = [d[0] for d in cur.description] if cur.description else []
            rows = cur.fetchall() if cur.description else []
        finally:
            cur.close()
        return pd.DataFrame(rows, columns=cols)

    def list_tables(self, ns: WarehouseNamespace) -> list[str]:
        df = self.query_df(
            f"SELECT table_name FROM {ns.database}.information_schema.tables "
            f"WHERE table_schema = '{ns.schema.upper()}' "
            f"AND table_type IN ('BASE TABLE', 'VIEW')"
        )
        return [str(x) for x in df.iloc[:, 0]] if not df.empty else []

    def table_row_count(self, ns: WarehouseNamespace, table: str) -> int:
        df = self.query_df(f"SELECT COUNT(*) FROM {self.qualify_table(ns, table)}")
        return int(df.iloc[0, 0])

    def load_dataframe(
        self, ns: WarehouseNamespace, table: str, df: pd.DataFrame
    ) -> int:
        from snowflake.connector.pandas_tools import write_pandas  # type: ignore[import-untyped]

        conn = self._ensure_conn()
        # Normalize column names to uppercase so unquoted SQL references match cleanly.
        upload_df = df.copy()
        upload_df.columns = [str(c).upper() for c in upload_df.columns]
        success, _, nrows, _ = write_pandas(
            conn,
            upload_df,
            table_name=table.upper(),
            database=ns.database,
            schema=ns.schema,
            auto_create_table=True,
            overwrite=True,
            quote_identifiers=False,
        )
        if not success:
            raise RuntimeError(f"Snowflake write_pandas failed for {ns.schema}.{table}")
        return int(nrows)

    def dbt_profile_dict(
        self, ns: WarehouseNamespace, profile_name: str = "elt_bench"
    ) -> dict[str, Any]:
        c = self.config.credentials
        return {
            profile_name: {
                "target": "dev",
                "outputs": {
                    "dev": {
                        "type": "snowflake",
                        "account": c.get("account", ""),
                        "user": c.get("user", ""),
                        "password": c.get("password", ""),
                        "role": c.get("role", "ACCOUNTADMIN"),
                        "database": ns.database,
                        "warehouse": c.get("warehouse", "COMPUTE_WH"),
                        "schema": ns.schema,
                        "threads": 4,
                    }
                },
            }
        }

    def airbyte_destination_config(self, ns: WarehouseNamespace) -> dict[str, Any]:
        c = self.config.credentials
        account = c.get("account", "")
        host = account if ".snowflakecomputing.com" in account else f"{account}.snowflakecomputing.com"
        return {
            "host": host,
            "role": c.get("role", "ACCOUNTADMIN"),
            "warehouse": c.get("warehouse", "COMPUTE_WH"),
            "database": ns.database,
            "schema": ns.schema,
            "username": c.get("user", ""),
            "credentials": {
                "auth_type": "Username and Password",
                "password": c.get("password", ""),
            },
        }
