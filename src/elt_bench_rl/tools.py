"""Sandboxed ELT agent tools bound to a stateful rollout session.

Built on ``tinker_cookbook.tool_use`` (@tool / ToolResult) so tool schemas,
argument validation, and terminal stopping (``should_stop=True``) integrate
natively with ``AgentToolMessageEnv``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import yaml

from tinker_cookbook.tool_use import ToolResult, simple_tool_result, tool

from elt_bench_rl.el_runner import BaseELRunner
from elt_bench_rl.task import ELTTask
from elt_bench_rl.warehouses.base import WarehouseAdapter, WarehouseNamespace

MAX_TOOL_OUTPUT_CHARS = 12_000


@dataclass
class ELTRolloutSession:
    """Mutable state for a single isolated ELT rollout."""

    rollout_id: str
    task: ELTTask
    workspace_dir: Path
    warehouse: WarehouseAdapter
    namespace: WarehouseNamespace
    el_runner: BaseELRunner
    submitted: bool = False
    submission_summary: str = ""
    el_runs: int = 0
    transform_runs: int = 0
    last_el_tables: dict[str, int] = field(default_factory=dict)
    last_models: dict[str, int] = field(default_factory=dict)

    @property
    def models_dir(self) -> Path:
        return self.workspace_dir / "models"

    def initialize_workspace(self) -> None:
        """Populate the rollout workspace with task spec and read-only source manifest."""
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "models").mkdir(exist_ok=True)
        spec_dir = self.workspace_dir / "spec"
        spec_dir.mkdir(exist_ok=True)
        (spec_dir / "config.yaml").write_text(self.task.raw_config_yaml, encoding="utf-8")
        (spec_dir / "data_model.yaml").write_text(
            self.task.raw_data_model_yaml, encoding="utf-8"
        )

    def resolve_workspace_path(self, rel_path: str, *, allow_write: bool) -> Path:
        """Path-jail all agent file operations inside ``workspace_dir``."""
        cleaned = rel_path.lstrip("/")
        target = (self.workspace_dir / cleaned).resolve()
        root = self.workspace_dir.resolve()
        try:
            rel = target.relative_to(root)
        except ValueError as exc:
            raise PermissionError(f"Path {rel_path!r} escapes rollout workspace.") from exc
        if allow_write and rel.parts and rel.parts[0] == "spec":
            raise PermissionError("Cannot modify read-only task specification under spec/.")
        return target


class ELTToolbox:
    """Set of stateful tools exposed to the LLM during an ELT rollout."""

    def __init__(self, session: ELTRolloutSession) -> None:
        self.session = session

    def all_tools(self) -> list[Any]:
        return [
            self.list_workspace,
            self.read_file,
            self.write_file,
            self.run_extract_load,
            self.run_transform,
            self.query_warehouse,
            self.submit_pipeline,
        ]

    @tool
    async def list_workspace(self) -> ToolResult:
        """List files in the rollout workspace and available raw source files."""
        files: list[str] = []
        root = self.session.workspace_dir.resolve()
        for p in sorted(root.rglob("*")):
            if p.is_file():
                files.append(str(p.relative_to(root)))

        sources: list[str] = []
        if self.session.task.local_sources_dir and self.session.task.local_sources_dir.is_dir():
            for p in sorted(self.session.task.local_sources_dir.iterdir()):
                if p.is_file():
                    sources.append(p.name)

        tables = self.session.warehouse.list_tables(self.session.namespace)
        payload = {
            "workspace_files": files,
            "available_source_files": sources,
            "warehouse_type": self.session.warehouse.warehouse_type,
            "warehouse_schema": self.session.namespace.schema,
            "logical_schema": self.session.namespace.logical_schema,
            "warehouse_tables": tables,
        }
        return simple_tool_result(json.dumps(payload, indent=2))

    @tool
    async def read_file(
        self,
        path: Annotated[str, "Relative path inside the workspace (e.g. spec/data_model.yaml)."],
    ) -> ToolResult:
        """Read a UTF-8 file from the rollout workspace."""
        try:
            target = self.session.resolve_workspace_path(path, allow_write=False)
            if not target.is_file():
                return simple_tool_result(json.dumps({"error": f"File not found: {path}"}))
            content = target.read_text(encoding="utf-8")[:MAX_TOOL_OUTPUT_CHARS]
            return simple_tool_result(content)
        except Exception as exc:
            return simple_tool_result(json.dumps({"error": str(exc)}))

    @tool
    async def write_file(
        self,
        path: Annotated[
            str,
            "Relative workspace path to write (e.g. el_config.yaml or models/customer_summary.sql).",
        ],
        content: Annotated[str, "Full UTF-8 file content to write."],
    ) -> ToolResult:
        """Create or overwrite a file in the rollout workspace (e.g. el_config.yaml or SQL models)."""
        try:
            target = self.session.resolve_workspace_path(path, allow_write=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return simple_tool_result(
                json.dumps({"status": "ok", "path": path, "bytes": len(content.encode("utf-8"))})
            )
        except Exception as exc:
            return simple_tool_result(json.dumps({"error": str(exc)}))

    @tool
    async def run_extract_load(
        self,
        config_path: Annotated[
            str,
            "Path to the YAML/JSON EL config file in the workspace (default: el_config.yaml).",
        ] = "el_config.yaml",
    ) -> ToolResult:
        """Execute Extraction & Loading from configured sources into the isolated warehouse schema."""
        try:
            cfg_file = self.session.resolve_workspace_path(config_path, allow_write=False)
            if not cfg_file.is_file():
                return simple_tool_result(
                    json.dumps({"success": False, "error": f"EL config not found: {config_path}"})
                )
            el_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
            res = self.session.el_runner.run(
                el_cfg, self.session.namespace, self.session.warehouse
            )
            self.session.el_runs += 1
            self.session.last_el_tables = dict(res.loaded_tables)
            return simple_tool_result(
                json.dumps(
                    {
                        "success": res.success,
                        "loaded_tables": res.loaded_tables,
                        "errors": res.errors,
                        "elapsed_sec": round(res.elapsed_sec, 3),
                    },
                    indent=2,
                )
            )
        except Exception as exc:
            return simple_tool_result(json.dumps({"success": False, "error": str(exc)}))

    @tool
    async def run_transform(
        self,
        models_dir: Annotated[
            str,
            "Relative directory containing SQL model files (<model_name>.sql). Default: models",
        ] = "models",
    ) -> ToolResult:
        """Materialize all SQL transformation models in ``models_dir`` into the target warehouse."""
        try:
            mdir = self.session.resolve_workspace_path(models_dir, allow_write=False)
            if not mdir.is_dir():
                return simple_tool_result(
                    json.dumps({"success": False, "error": f"Models dir not found: {models_dir}"})
                )
            sql_files = sorted(mdir.glob("*.sql"))
            if not sql_files:
                return simple_tool_result(
                    json.dumps({"success": False, "error": f"No .sql files found in {models_dir}"})
                )

            materialized: dict[str, int] = {}
            errors: dict[str, str] = {}
            for sql_file in sql_files:
                model_name = sql_file.stem
                sql_text = sql_file.read_text(encoding="utf-8")
                try:
                    nrows = self.session.warehouse.materialize_model_sql(
                        self.session.namespace, model_name, sql_text
                    )
                    materialized[model_name] = nrows
                except Exception as exc:
                    errors[model_name] = str(exc)

            self.session.transform_runs += 1
            self.session.last_models = dict(materialized)
            return simple_tool_result(
                json.dumps(
                    {
                        "success": len(errors) == 0 and len(materialized) > 0,
                        "materialized_models": materialized,
                        "errors": errors,
                    },
                    indent=2,
                )
            )
        except Exception as exc:
            return simple_tool_result(json.dumps({"success": False, "error": str(exc)}))

    @tool
    async def query_warehouse(
        self,
        sql: Annotated[str, "Read-only SELECT/WITH SQL query to inspect warehouse tables."],
        limit: Annotated[int, "Maximum rows to return (capped at 50)."] = 20,
    ) -> ToolResult:
        """Run a read-only SQL preview query against your isolated warehouse schema."""
        try:
            capped = max(1, min(int(limit), 50))
            df = self.session.warehouse.query_readonly_preview(
                sql, self.session.namespace, max_rows=capped
            )
            preview = df.head(capped).to_dict(orient="records")
            out = json.dumps(
                {"columns": list(df.columns), "row_count": len(df), "rows": preview},
                default=str,
            )
            return simple_tool_result(out[:MAX_TOOL_OUTPUT_CHARS])
        except Exception as exc:
            return simple_tool_result(json.dumps({"error": str(exc)}))

    @tool
    async def submit_pipeline(
        self,
        summary: Annotated[str, "Concise summary of the completed ELT pipeline."] = "",
    ) -> ToolResult:
        """Submit the final ELT pipeline for execution-based grading and end the episode."""
        self.session.submitted = True
        self.session.submission_summary = summary
        return ToolResult(
            messages=[
                {
                    "role": "tool",
                    "content": json.dumps(
                        {
                            "status": "submitted",
                            "warehouse_tables": self.session.warehouse.list_tables(
                                self.session.namespace
                            ),
                        }
                    ),
                }
            ],
            should_stop=True,
        )
