"""Destination-specific data warehouse abstraction layer.

Separates all warehouse-specific SQL dialects, identifier normalization,
isolation lifecycle, bulk loading, and dbt profile generation from the RL
environment and execution grader. Adding a new warehouse (e.g., BigQuery,
Databricks, Redshift) requires implementing a single subclass of
``WarehouseAdapter`` and registering it via ``@register_warehouse``.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

_RELATION_PATTERN = re.compile(
    r"\b(FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)",
    flags=re.IGNORECASE,
)

# Disallow DDL/DML and dangerous statements in the read-only query tool.
_FORBIDDEN_READ_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|COPY|ATTACH|DETACH|CALL|EXEC|EXECUTE|PRAGMA)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class WarehouseNamespace:
    """Isolated physical namespace allocated to a single RL rollout."""

    database: str
    schema: str
    logical_schema: str


@dataclass(frozen=True)
class WarehouseConfig:
    """Destination configuration passed to a WarehouseAdapter."""

    warehouse_type: str
    database: str = "elt"
    credentials: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class WarehouseAdapter(ABC):
    """Abstract destination-specific warehouse interface.

    Every RL rollout receives an isolated ``WarehouseNamespace`` (unique schema
    per rollout) so concurrent rollouts never collide and cleanup is a single
    ``DROP SCHEMA ... CASCADE``.
    """

    warehouse_type: str = "base"

    def __init__(self, config: WarehouseConfig) -> None:
        self.config = config

    # -- lifecycle & isolation -----------------------------------------------
    @abstractmethod
    def connect(self) -> None:
        """Open underlying connection(s) lazily or eagerly."""

    @abstractmethod
    def close(self) -> None:
        """Close connection(s) cleanly."""

    @abstractmethod
    def create_isolated_namespace(
        self, rollout_id: str, logical_schema: str
    ) -> WarehouseNamespace:
        """Provision a fresh, rollout-scoped schema in the destination."""

    @abstractmethod
    def drop_namespace(self, ns: WarehouseNamespace) -> None:
        """Destroy the rollout's isolated schema and all objects in it."""

    # -- identifier & SQL dialect hooks --------------------------------------
    @abstractmethod
    def quote_ident(self, ident: str) -> str:
        """Quote a single SQL identifier in this warehouse's dialect."""

    @abstractmethod
    def normalize_ident(self, ident: str) -> str:
        """Fold an identifier to the warehouse's canonical case."""

    def qualify_table(self, ns: WarehouseNamespace, table: str) -> str:
        """Return a fully qualified table name inside ``ns``."""
        return (
            f"{self.quote_ident(ns.database)}."
            f"{self.quote_ident(ns.schema)}."
            f"{self.quote_ident(table)}"
        )

    def rewrite_logical_sql(self, sql: str, ns: WarehouseNamespace) -> str:
        """Rewrite logical ``<logical_schema>.<table>`` refs to physical ``ns``."""
        target_logical = self.normalize_ident(ns.logical_schema)

        def _replace(match: re.Match[str]) -> str:
            kw, schema, table = match.groups()
            if self.normalize_ident(schema) == target_logical:
                return f"{kw} {self.qualify_table(ns, table)}"
            return match.group(0)

        return _RELATION_PATTERN.sub(_replace, sql)

    # -- execution & inspection ----------------------------------------------
    @abstractmethod
    def execute_ddl(self, sql: str, ns: WarehouseNamespace) -> None:
        """Execute a DDL/DML statement (e.g., model materialization) inside ``ns``."""

    @abstractmethod
    def query_df(self, sql: str, ns: WarehouseNamespace | None = None) -> pd.DataFrame:
        """Execute a query and return results as a pandas DataFrame."""

    @abstractmethod
    def list_tables(self, ns: WarehouseNamespace) -> list[str]:
        """List base tables and materialized views inside ``ns``."""

    @abstractmethod
    def table_row_count(self, ns: WarehouseNamespace, table: str) -> int:
        """Return exact row count for ``table`` inside ``ns``."""

    @abstractmethod
    def load_dataframe(
        self, ns: WarehouseNamespace, table: str, df: pd.DataFrame
    ) -> int:
        """Bulk-load a DataFrame into ``ns.table`` (replace if exists). Returns rows loaded."""

    def fetch_table(self, ns: WarehouseNamespace, table: str) -> pd.DataFrame:
        """Fetch all rows of ``table`` in ``ns``."""
        return self.query_df(f"SELECT * FROM {self.qualify_table(ns, table)}", ns=ns)

    def query_evaluation_sql(self, sql: str, ns: WarehouseNamespace) -> pd.DataFrame:
        """Run an evaluation SQL query mapped onto ``ns``."""
        rewritten = self.rewrite_logical_sql(sql, ns)
        return self.query_df(rewritten, ns=ns)

    def query_readonly_preview(
        self, sql: str, ns: WarehouseNamespace, max_rows: int = 50
    ) -> pd.DataFrame:
        """Execute an agent-supplied read-only SELECT preview safely inside ``ns``."""
        stripped = sql.strip().rstrip(";")
        if not stripped:
            raise ValueError("Empty SQL query.")
        if ";" in stripped:
            raise ValueError("Multi-statement SQL is not allowed in query_warehouse.")
        if _FORBIDDEN_READ_SQL.search(stripped):
            raise ValueError(
                "Only read-only SELECT / WITH queries are permitted in query_warehouse."
            )
        if not re.match(r"^(SELECT|WITH|SHOW|DESCRIBE|EXPLAIN)\b", stripped, re.IGNORECASE):
            raise ValueError("Query must start with SELECT, WITH, DESCRIBE, or SHOW.")
        rewritten = self.rewrite_logical_sql(stripped, ns)
        # Wrap SELECT/WITH in a LIMIT cap so huge tables don't blow up context.
        if re.match(r"^(SELECT|WITH)\b", rewritten, re.IGNORECASE):
            rewritten = f"SELECT * FROM ({rewritten}) AS _elt_preview LIMIT {int(max_rows)}"
        return self.query_df(rewritten, ns=ns)

    def materialize_model_sql(
        self, ns: WarehouseNamespace, model_name: str, select_sql: str
    ) -> int:
        """Materialize a transformation model SQL (dbt-style SELECT) as a table in ``ns``."""
        cleaned = select_sql.strip().rstrip(";")
        if not cleaned:
            raise ValueError(f"Model {model_name!r} SQL is empty.")
        # Prevent multi-statement injection inside a model file.
        if ";" in cleaned:
            raise ValueError(
                f"Model {model_name!r} must contain a single SELECT/WITH query without semicolons."
            )
        rewritten = self.rewrite_logical_sql(cleaned, ns)
        fqn = self.qualify_table(ns, model_name)
        self.execute_ddl(f"CREATE OR REPLACE TABLE {fqn} AS\n{rewritten}", ns=ns)
        return self.table_row_count(ns, model_name)

    def dbt_profile_dict(self, ns: WarehouseNamespace, profile_name: str = "elt_bench") -> dict[str, Any]:
        """Return a dbt ``profiles.yml`` dict targeting ``ns`` (overridden per backend)."""
        return {
            profile_name: {
                "target": "dev",
                "outputs": {
                    "dev": {
                        "type": self.warehouse_type,
                        "schema": ns.schema,
                    }
                },
            }
        }

    def airbyte_destination_config(self, ns: WarehouseNamespace) -> dict[str, Any]:
        """Return Airbyte destination configuration targeting ``ns``."""
        raise NotImplementedError(
            f"Warehouse '{self.warehouse_type}' does not define Airbyte destination config."
        )

    def verify_namespace_exists(self, ns: WarehouseNamespace) -> bool:
        """Check whether ``ns`` exists in the warehouse."""
        try:
            self.list_tables(ns)
            return True
        except Exception:
            return False


_REGISTRY: dict[str, type[WarehouseAdapter]] = {}


def register_warehouse(name: str) -> Callable[[type[WarehouseAdapter]], type[WarehouseAdapter]]:
    """Decorator to register a destination-specific WarehouseAdapter."""

    def _decorator(cls: type[WarehouseAdapter]) -> type[WarehouseAdapter]:
        key = name.strip().lower()
        cls.warehouse_type = key
        _REGISTRY[key] = cls
        return cls

    return _decorator


def list_registered_warehouses() -> list[str]:
    """Return sorted names of all registered warehouse adapters."""
    return sorted(_REGISTRY.keys())


def create_warehouse(config: WarehouseConfig) -> WarehouseAdapter:
    """Instantiate a registered WarehouseAdapter from ``config``."""
    key = config.warehouse_type.strip().lower()
    if key not in _REGISTRY:
        available = ", ".join(list_registered_warehouses())
        raise ValueError(
            f"Unknown warehouse_type {config.warehouse_type!r}. Available: {available}"
        )
    return _REGISTRY[key](config)
