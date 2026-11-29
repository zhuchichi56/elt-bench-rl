"""Task definitions and loaders for ELT-Bench RL environments."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


@dataclass(frozen=True)
class ModelColumnSpec:
    name: str
    description: str


@dataclass(frozen=True)
class TargetModelSpec:
    name: str
    description: str
    columns: list[ModelColumnSpec] = field(default_factory=list)


@dataclass(frozen=True)
class ELTTask:
    """Self-contained specification of one ELT-Bench task.

    Ground-truth files (``gt_tables_dir``, ``eval_sql_dir``) are kept strictly
    outside the agent's rollout workspace so the policy can never read them.
    """

    task_name: str
    logical_schema: str
    description: str
    source_config: dict[str, Any]
    target_models: list[TargetModelSpec]
    expected_source_tables: dict[str, int]
    expected_source_digests: dict[str, str] = field(default_factory=dict)
    sort_keys: dict[str, list[str]] = field(default_factory=dict)
    gt_tables_dir: Path | None = None
    eval_sql_dir: Path | None = None
    local_sources_dir: Path | None = None
    raw_config_yaml: str = ""
    raw_data_model_yaml: str = ""


def compute_dataframe_digest(df: pd.DataFrame) -> str:
    """Compute a deterministic, order- and case-insensitive content digest.

    Used by the Stage-1 anti-reward-hacking verifier to confirm that loaded
    source tables match actual source content rather than dummy rows with the
    right ``COUNT(*)``.
    """
    if df.empty:
        return hashlib.sha256(b"EMPTY").hexdigest()[:16]
    norm_cols = sorted(str(c).strip().lower() for c in df.columns)
    col_map = {str(c).strip().lower(): c for c in df.columns}
    canonical = pd.DataFrame(
        {
            c: df[col_map[c]].astype(str).str.strip().str.lower().replace({"nan": "", "none": ""})
            for c in norm_cols
        }
    )
    canonical = canonical.sort_values(by=norm_cols, kind="mergesort").reset_index(drop=True)
    h = hashlib.sha256()
    h.update(",".join(norm_cols).encode("utf-8"))
    h.update(b"\n")
    for row in canonical.itertuples(index=False, name=None):
        h.update("\x1f".join(row).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _parse_target_models(data_model_dict: dict[str, Any]) -> list[TargetModelSpec]:
    models: list[TargetModelSpec] = []
    for m in data_model_dict.get("models", []):
        cols = [
            ModelColumnSpec(
                name=str(c["name"]),
                description=str(c.get("description", "")),
            )
            for c in m.get("columns", [])
        ]
        models.append(
            TargetModelSpec(
                name=str(m["name"]),
                description=str(m.get("description", "")),
                columns=cols,
            )
        )
    return models


def _sanitize_source_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Strip sensitive destination passwords before exposing config to the agent."""
    sanitized = json.loads(json.dumps(cfg))
    for dest_key in ("snowflake", "databricks", "redshift", "postgres_destination"):
        if dest_key in sanitized and isinstance(sanitized[dest_key], dict):
            inner = sanitized[dest_key].get("config", sanitized[dest_key])
            if isinstance(inner, dict):
                for secret_field in ("password", "secret", "token", "private_key"):
                    if secret_field in inner:
                        inner[secret_field] = "<MANAGED_BY_ENVIRONMENT>"
    return sanitized


def load_local_fixture_task(fixture_dir: Path | str) -> ELTTask:
    """Load a self-contained credential-free local ELT task fixture."""
    root = Path(fixture_dir).resolve()
    spec_path = root / "task.yaml"
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    data_model_path = root / "data_model.yaml"
    raw_dm = data_model_path.read_text(encoding="utf-8")
    dm_dict = yaml.safe_load(raw_dm)

    sources_dir = root / "sources"
    gt_dir = root / "gt"
    eval_sql_dir = root / "eval_sql"

    expected_counts: dict[str, int] = {}
    expected_digests: dict[str, str] = {}
    for src in spec.get("sources", []):
        table = str(src["table"])
        fmt = str(src.get("format", "csv")).lower()
        file_path = sources_dir / str(src["file"])
        if fmt == "csv":
            df = pd.read_csv(file_path)
        elif fmt == "jsonl":
            df = pd.read_json(file_path, lines=True)
        else:
            raise ValueError(f"Unsupported fixture format: {fmt}")
        expected_counts[table] = len(df)
        expected_digests[table] = compute_dataframe_digest(df)

    config_yaml = yaml.safe_dump({"sources": spec.get("sources", [])}, sort_keys=False)

    return ELTTask(
        task_name=str(spec["task_name"]),
        logical_schema=str(spec.get("logical_schema", spec["task_name"])),
        description=str(spec.get("description", "")),
        source_config={"sources": spec.get("sources", [])},
        target_models=_parse_target_models(dm_dict),
        expected_source_tables=expected_counts,
        expected_source_digests=expected_digests,
        sort_keys=dict(spec.get("sort_keys", {})),
        gt_tables_dir=gt_dir if gt_dir.is_dir() else None,
        eval_sql_dir=eval_sql_dir if eval_sql_dir.is_dir() else None,
        local_sources_dir=sources_dir if sources_dir.is_dir() else None,
        raw_config_yaml=config_yaml,
        raw_data_model_yaml=raw_dm,
    )


def load_official_elt_bench_task(
    elt_bench_root: Path | str,
    task_name: str,
    destination: str = "snowflake",
    gt_folder: Path | str | None = None,
) -> ELTTask:
    """Load an official task from a cloned ``uiuc-kang-lab/ELT-Bench`` repo."""
    root = Path(elt_bench_root).resolve()
    task_dir = root / "elt-bench" / destination / task_name
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Official ELT-Bench task directory not found: {task_dir}")

    raw_cfg = (task_dir / "config.yaml").read_text(encoding="utf-8")
    raw_dm = (task_dir / "data_model.yaml").read_text(encoding="utf-8")
    cfg_dict = yaml.safe_load(raw_cfg) or {}
    dm_dict = yaml.safe_load(raw_dm) or {}

    table_json_path = root / "evaluation" / "table.json"
    all_tables = json.loads(table_json_path.read_text(encoding="utf-8"))
    if task_name not in all_tables:
        raise KeyError(f"Task {task_name!r} not found in {table_json_path}")

    sort_key_path = root / "evaluation" / "sort_key.json"
    all_sort_keys = (
        json.loads(sort_key_path.read_text(encoding="utf-8"))
        if sort_key_path.is_file()
        else {}
    )

    resolved_gt: Path | None = None
    if gt_folder is not None:
        p = Path(gt_folder)
        if not p.is_absolute():
            p = root / "evaluation" / "agent_results" / p
        candidate = p / task_name
        if candidate.is_dir():
            resolved_gt = candidate
    else:
        default_gt = root / "evaluation" / "agent_results" / f"gt_{destination}" / task_name
        if default_gt.is_dir():
            resolved_gt = default_gt

    eval_sql_dir = root / "evaluation" / "sql" / task_name

    return ELTTask(
        task_name=task_name,
        logical_schema=task_name,
        description=(
            f"Official ELT-Bench task '{task_name}' (destination: {destination}). "
            "Extract and load all configured raw source tables into the target warehouse "
            "and build every dbt transformation model defined in data_model.yaml."
        ),
        source_config=_sanitize_source_config(cfg_dict),
        target_models=_parse_target_models(dm_dict),
        expected_source_tables={str(k): int(v) for k, v in all_tables[task_name].items()},
        expected_source_digests={},
        sort_keys=dict(all_sort_keys.get(task_name, {})),
        gt_tables_dir=resolved_gt,
        eval_sql_dir=eval_sql_dir if eval_sql_dir.is_dir() else None,
        local_sources_dir=None,
        raw_config_yaml=yaml.safe_dump(_sanitize_source_config(cfg_dict), sort_keys=False),
        raw_data_model_yaml=raw_dm,
    )
