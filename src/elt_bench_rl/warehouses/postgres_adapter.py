"""PostgreSQL destination warehouse adapter.

Demonstrates how a new destination warehouse plugs into ``elt-bench-rl``
without changing a single line of the RL environment, tools, or grader.
"""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd

from elt_bench_rl.warehouses.base import (
    WarehouseAdapter,
    WarehouseConfig,
    WarehouseNamespace,
    register_warehouse,
)


def _safe_pg_ident(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]", "_", raw).lower()


@register_warehouse("postgres")
class PostgresWarehouseAdapter(WarehouseAdapter):
    """PostgreSQL destination adapter (also compatible with Redshift-style schemas)."""

    def __init__(self, config: WarehouseConfig) -> None:
        super().__init__(config)
        self._conn: Any = None

    def connect(self) -> None:
        if self._conn is not None:
            return
        try:
            import psycopg  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "Postgres adapter requires `psycopg`. Install with: uv sync --extra postgres"
            ) from exc

        c = self.config.credentials
        self._conn = psycopg.connect(
            host=c.get("host", "localhost"),
            port=int(c.get("port", 5432)),
            dbname=self.config.database or c.get("database", "postgres"),
            user=c.get("user", "postgres"),
            password=c.get("password", ""),
            autocommit=True,
        )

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
        return '"' + ident.replace('"', '""') + '"'

    def normalize_ident(self, ident: str) -> str:
        return ident.lower()

    def qualify_table(self, ns: WarehouseNamespace, table: str) -> str:
        return f"{self.quote_ident(ns.schema)}.{self.quote_ident(table)}"

    def create_isolated_namespace(
        self, rollout_id: str, logical_schema: str
    ) -> WarehouseNamespace:
        conn = self._ensure_conn()
        schema = _safe_pg_ident(f"rl_{logical_schema}_{rollout_id}")
        with conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.quote_ident(schema)}")
            cur.execute(f"SET search_path TO {self.quote_ident(schema)}")
        return WarehouseNamespace(
            database=self.config.database or "postgres",
            schema=schema,
            logical_schema=logical_schema,
        )

    def drop_namespace(self, ns: WarehouseNamespace) -> None:
        conn = self._ensure_conn()
        with conn.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {self.quote_ident(ns.schema)} CASCADE")

    def execute_ddl(self, sql: str, ns: WarehouseNamespace) -> None:
        conn = self._ensure_conn()
        with conn.cursor() as cur:
            cur.execute(f"SET search_path TO {self.quote_ident(ns.schema)}")
            cur.execute(sql)

    def query_df(self, sql: str, ns: WarehouseNamespace | None = None) -> pd.DataFrame:
        conn = self._ensure_conn()
        with conn.cursor() as cur:
            if ns is not None:
                cur.execute(f"SET search_path TO {self.quote_ident(ns.schema)}")
            cur.execute(sql)
            cols = [d.name for d in cur.description] if cur.description else []
            rows = cur.fetchall() if cur.description else []
        return pd.DataFrame(rows, columns=cols)

    def list_tables(self, ns: WarehouseNamespace) -> list[str]:
        df = self.query_df(
            "SELECT table_name FROM information_schema.tables "
            f"WHERE table_schema = '{ns.schema.lower()}' "
            "AND table_type IN ('BASE TABLE', 'VIEW')"
        )
        return [str(x) for x in df.iloc[:, 0]] if not df.empty else []

    def table_row_count(self, ns: WarehouseNamespace, table: str) -> int:
        df = self.query_df(f"SELECT COUNT(*) FROM {self.qualify_table(ns, table)}")
        return int(df.iloc[0, 0])

    def load_dataframe(
        self, ns: WarehouseNamespace, table: str, df: pd.DataFrame
    ) -> int:
        conn = self._ensure_conn()
        fqn = self.qualify_table(ns, table)
        col_defs = []
        for col, dtype in df.dtypes.items():
            if pd.api.types.is_integer_dtype(dtype):
                pg_type = "BIGINT"
            elif pd.api.types.is_float_dtype(dtype):
                pg_type = "DOUBLE PRECISION"
            elif pd.api.types.is_bool_dtype(dtype):
                pg_type = "BOOLEAN"
            else:
                pg_type = "TEXT"
            col_defs.append(f"{self.quote_ident(str(col).lower())} {pg_type}")
        buf = io.StringIO()
        df.to_csv(buf, index=False, header=False, na_rep="\\N")
        buf.seek(0)
        with conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {fqn}")
            cur.execute(f"CREATE TABLE {fqn} ({', '.join(col_defs)})")
            with cur.copy(f"COPY {fqn} FROM STDIN WITH (FORMAT csv, NULL '\\N')") as copy:
                copy.write(buf.read())
        return len(df)

    def materialize_model_sql(
        self, ns: WarehouseNamespace, model_name: str, select_sql: str
    ) -> int:
        cleaned = select_sql.strip().rstrip(";")
        if ";" in cleaned:
            raise ValueError(f"Model {model_name!r} must contain a single SELECT/WITH query.")
        rewritten = self.rewrite_logical_sql(cleaned, ns)
        fqn = self.qualify_table(ns, model_name)
        self.execute_ddl(f"DROP TABLE IF EXISTS {fqn}", ns=ns)
        self.execute_ddl(f"CREATE TABLE {fqn} AS\n{rewritten}", ns=ns)
        return self.table_row_count(ns, model_name)
