"""Extraction & Loading (EL) runners for local fixtures and official Airbyte OSS."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from elt_bench_rl.warehouses.base import WarehouseAdapter, WarehouseNamespace


@dataclass
class ELRunResult:
    """Structured result from an extraction & loading execution."""

    success: bool
    loaded_tables: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0


class BaseELRunner(ABC):
    """Abstract Extraction & Loading runner."""

    @abstractmethod
    def run(
        self,
        el_config: dict[str, Any],
        ns: WarehouseNamespace,
        warehouse: WarehouseAdapter,
    ) -> ELRunResult:
        """Execute extraction & loading according to ``el_config``."""


class LocalELRunner(BaseELRunner):
    """Credential-free local EL runner loading CSV/JSONL/Parquet from a jailed source dir.

    Expected ``el_config`` YAML structure::

        streams:
          - source_file: orders.csv
            format: csv            # csv | jsonl | parquet
            target_table: orders
            columns:               # optional column rename mapping
              old_name: new_name
    """

    def __init__(self, sources_dir: Path) -> None:
        self.sources_dir = sources_dir.resolve()

    def _resolve_source_file(self, rel_path: str) -> Path:
        # Strict path jail: prevents reading ground-truth CSVs or host files.
        candidate = (self.sources_dir / rel_path).resolve()
        try:
            candidate.relative_to(self.sources_dir)
        except ValueError as exc:
            raise PermissionError(
                f"Source file {rel_path!r} escapes allowed sources directory."
            ) from exc
        if not candidate.is_file():
            raise FileNotFoundError(f"Source file not found in sources/: {rel_path}")
        return candidate

    def run(
        self,
        el_config: dict[str, Any],
        ns: WarehouseNamespace,
        warehouse: WarehouseAdapter,
    ) -> ELRunResult:
        t0 = time.perf_counter()
        streams = el_config.get("streams") or el_config.get("sources") or []
        if not isinstance(streams, list) or not streams:
            return ELRunResult(
                success=False,
                errors=["EL config must define a non-empty 'streams' list."],
                elapsed_sec=time.perf_counter() - t0,
            )

        loaded: dict[str, int] = {}
        errors: list[str] = []
        for idx, stream in enumerate(streams):
            if not isinstance(stream, dict):
                errors.append(f"Stream #{idx} must be a mapping.")
                continue
            src_file = stream.get("source_file") or stream.get("file") or stream.get("path")
            target_table = stream.get("target_table") or stream.get("table")
            fmt = str(stream.get("format", "")).lower()
            if not src_file or not target_table:
                errors.append(f"Stream #{idx} requires 'source_file' and 'target_table'.")
                continue
            try:
                resolved = self._resolve_source_file(str(src_file))
                if not fmt:
                    fmt = resolved.suffix.lstrip(".").lower()
                if fmt == "csv":
                    df = pd.read_csv(resolved)
                elif fmt in ("jsonl", "ndjson"):
                    df = pd.read_json(resolved, lines=True)
                elif fmt == "json":
                    df = pd.read_json(resolved)
                elif fmt == "parquet":
                    df = pd.read_parquet(resolved)
                else:
                    raise ValueError(f"Unsupported source format: {fmt!r}")

                rename_map = stream.get("columns")
                if isinstance(rename_map, dict) and rename_map:
                    df = df.rename(columns=rename_map)

                nrows = warehouse.load_dataframe(ns, str(target_table), df)
                loaded[str(target_table)] = nrows
            except Exception as exc:
                errors.append(f"Stream {target_table or idx}: {exc}")

        return ELRunResult(
            success=(len(errors) == 0 and len(loaded) > 0),
            loaded_tables=loaded,
            errors=errors,
            elapsed_sec=time.perf_counter() - t0,
        )


class AirbyteELRunner(BaseELRunner):
    """Official ELT-Bench Airbyte OSS Public API runner.

    Creates Airbyte sources, a rollout-isolated destination (via
    ``warehouse.airbyte_destination_config(ns)``), connections, and triggers
    sync jobs until completion.
    """

    def __init__(
        self,
        server_url: str,
        workspace_id: str,
        client_id: str | None = None,
        client_secret: str | None = None,
        bearer_token: str | None = None,
        poll_interval_sec: float = 3.0,
        sync_timeout_sec: float = 300.0,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.workspace_id = workspace_id
        self.client_id = client_id
        self.client_secret = client_secret
        self._token = bearer_token
        self.poll_interval_sec = poll_interval_sec
        self.sync_timeout_sec = sync_timeout_sec

    def _headers(self) -> dict[str, str]:
        if not self._token and self.client_id and self.client_secret:
            resp = requests.post(
                f"{self.server_url}/applications/token",
                json={"client_id": self.client_id, "client_secret": self.client_secret},
                timeout=30,
            )
            resp.raise_for_status()
            self._token = resp.json()["access_token"]
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        resp = requests.post(
            f"{self.server_url}{path}",
            json=payload,
            headers=self._headers(),
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()

    def _get(self, path: str) -> dict[str, Any]:
        resp = requests.get(
            f"{self.server_url}{path}",
            headers=self._headers(),
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()

    def run(
        self,
        el_config: dict[str, Any],
        ns: WarehouseNamespace,
        warehouse: WarehouseAdapter,
    ) -> ELRunResult:
        t0 = time.perf_counter()
        sources_spec = el_config.get("airbyte_sources") or el_config.get("streams") or []
        if not isinstance(sources_spec, list) or not sources_spec:
            return ELRunResult(
                success=False,
                errors=["Airbyte EL config must provide a non-empty 'airbyte_sources' list."],
                elapsed_sec=time.perf_counter() - t0,
            )

        errors: list[str] = []
        loaded: dict[str, int] = {}
        try:
            dest_cfg = warehouse.airbyte_destination_config(ns)
            dest_def_id = el_config.get("destination_definition_id")
            dest_payload: dict[str, Any] = {
                "name": f"rl_dest_{ns.schema}",
                "workspaceId": self.workspace_id,
                "configuration": dest_cfg,
            }
            if dest_def_id:
                dest_payload["definitionId"] = dest_def_id
            dest = self._post("/destinations", dest_payload)
            dest_id = dest["destinationId"]

            for idx, src_spec in enumerate(sources_spec):
                try:
                    src_payload: dict[str, Any] = {
                        "name": str(src_spec.get("name", f"rl_src_{ns.schema}_{idx}")),
                        "workspaceId": self.workspace_id,
                        "configuration": src_spec["configuration"],
                    }
                    if src_spec.get("definition_id"):
                        src_payload["definitionId"] = src_spec["definition_id"]
                    src = self._post("/sources", src_payload)

                    conn_payload: dict[str, Any] = {
                        "name": f"rl_conn_{ns.schema}_{idx}",
                        "sourceId": src["sourceId"],
                        "destinationId": dest_id,
                        "namespaceDefinition": "destination",
                        "status": "active",
                    }
                    if src_spec.get("streams"):
                        conn_payload["configurations"] = {"streams": src_spec["streams"]}
                    conn = self._post("/connections", conn_payload)

                    job = self._post(
                        "/jobs",
                        {"connectionId": conn["connectionId"], "jobType": "sync"},
                    )
                    job_id = job["jobId"]
                    deadline = time.perf_counter() + self.sync_timeout_sec
                    while time.perf_counter() < deadline:
                        status_obj = self._get(f"/jobs/{job_id}")
                        status = status_obj.get("status", "")
                        if status == "succeeded":
                            break
                        if status in ("failed", "cancelled", "incomplete"):
                            raise RuntimeError(f"Airbyte sync job {job_id} ended with {status}")
                        time.sleep(self.poll_interval_sec)
                    else:
                        raise TimeoutError(f"Airbyte sync job {job_id} timed out")
                except Exception as exc:
                    errors.append(f"Airbyte source #{idx}: {exc}")

            for tbl in warehouse.list_tables(ns):
                try:
                    loaded[tbl] = warehouse.table_row_count(ns, tbl)
                except Exception:
                    pass
        except Exception as exc:
            errors.append(f"Airbyte setup failed: {exc}")

        return ELRunResult(
            success=(len(errors) == 0 and len(loaded) > 0),
            loaded_tables=loaded,
            errors=errors,
            elapsed_sec=time.perf_counter() - t0,
        )
