"""Execution-based verifiable reward grader for ELT-Bench RLVR.

Reuses official ELT-Bench Stage-1 (source table verification) and Stage-2
(type-aware, decimal-safe, sort-key-normalized table comparison) semantics,
augmented with anti-reward-hacking checks and bounded process shaping.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from elt_bench_rl.task import ELTTask, compute_dataframe_digest
from elt_bench_rl.warehouses.base import WarehouseAdapter, WarehouseNamespace

_INT_LITERAL = re.compile(r"[-+]?\d+(\.0*)?")
_SQL_TABLE_REF = re.compile(
    r"\b(?:FROM|JOIN)\s+([A-Za-z0-9_.\"`]+)",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Official ELT-Bench Stage-2 deterministic sorting & typed column comparator
# ---------------------------------------------------------------------------
def _sort_series_key(col: pd.Series) -> pd.Series:
    num = pd.to_numeric(col, errors="coerce")
    n_non_null = int(col.notna().sum())
    if n_non_null > 0 and int(num.notna().sum()) == n_non_null:
        return num
    return col.astype("string").str.strip().str.lower()


def sort_by_keys(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    if df is None or df.empty:
        return df.reset_index(drop=True) if df is not None else df
    lower = {c.lower(): c for c in df.columns}
    resolved: list[str] = []
    for k in keys:
        actual = lower.get(k.lower())
        if actual is not None and actual not in resolved:
            resolved.append(actual)
    ordered_cols = resolved + [c for c in df.columns if c not in resolved]
    if not ordered_cols:
        return df.reset_index(drop=True)
    aux = pd.DataFrame({c: _sort_series_key(df[c]) for c in ordered_cols})
    order = aux.sort_values(by=ordered_cols, kind="mergesort", na_position="last").index
    return df.loc[order].reset_index(drop=True)


def _to_numeric_if_possible(s: pd.Series) -> pd.Series:
    coerced = pd.to_numeric(s, errors="coerce")
    if coerced.isna().sum() == s.isna().sum():
        return coerced
    return s


def _decimals(v: str) -> int:
    try:
        e = Decimal(v.strip()).normalize().as_tuple().exponent
    except (InvalidOperation, ValueError):
        return 0
    return max(0, -e) if isinstance(e, int) else 0


def _column_decimals(s: pd.Series) -> int:
    s = s.dropna().astype(str).str.strip()
    if s.empty:
        return 0
    plain = s.str.fullmatch(r"[-+]?\d*\.?\d*")
    frac = s[plain].str.split(".", n=1).str[1].astype("string").fillna("").str.rstrip("0").str.len()
    m = int(frac.max()) if len(frac) else 0
    for v in s[~plain].unique():
        m = max(m, _decimals(v))
    return m


def _vectors_match_rtol(
    v1: pd.Series, v2: pd.Series, rtol: float = 1e-2, atol: float = 1e-9
) -> bool:
    if len(v1) != len(v2):
        return False
    n1 = _to_numeric_if_possible(v1.reset_index(drop=True))
    n2 = _to_numeric_if_possible(v2.reset_index(drop=True))
    if pd.api.types.is_numeric_dtype(n1) and pd.api.types.is_numeric_dtype(n2):
        a = n1.to_numpy(dtype=float)
        b = n2.to_numpy(dtype=float)
        nan_match = np.isnan(a) & np.isnan(b)
        close = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=False)
        return bool(np.all(nan_match | close))
    for a, b in zip(v1, v2):
        if pd.isna(a) and pd.isna(b):
            continue
        if pd.isna(a) or pd.isna(b):
            return False
        if str(a).strip().lower() != str(b).strip().lower():
            return False
    return True


def _vectors_match_typed(
    gold: pd.Series,
    out: pd.Series,
    rtol: float = 1e-2,
    atol: float = 1e-9,
    noise: float = 1e-9,
    min_decimals: int = 1,
) -> bool:
    if len(gold) != len(out):
        return False
    gold = gold.reset_index(drop=True)
    out = out.reset_index(drop=True)
    n1, n2 = _to_numeric_if_possible(gold), _to_numeric_if_possible(out)
    if not (pd.api.types.is_numeric_dtype(n1) and pd.api.types.is_numeric_dtype(n2)):
        return _vectors_match_rtol(gold, out, rtol, atol)

    a, b = n1.to_numpy(dtype=float), n2.to_numpy(dtype=float)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if np.any(nan_a != nan_b):
        return False
    keep = ~nan_a
    a, b = a[keep], b[keep]
    if not np.all(np.isclose(a, b, rtol=rtol, atol=atol)):
        return False
    diff = np.abs(a - b)

    gold_decimals = _column_decimals(gold)
    if gold_decimals == 0:
        ok = (diff <= atol + noise * np.abs(b)) & (diff < 0.5)
        gs = gold[keep].astype(str).str.strip().to_numpy()
        os_ = out[keep].astype(str).str.strip().to_numpy()
        for i in np.where((np.abs(a) >= 2**53) | (np.abs(b) >= 2**53))[0]:
            if _INT_LITERAL.fullmatch(gs[i]) and _INT_LITERAL.fullmatch(os_[i]):
                ok[i] = Decimal(gs[i]) == Decimal(os_[i])
            elif _INT_LITERAL.fullmatch(gs[i]):
                ok[i] = a[i] == b[i]
            else:
                ok[i] = diff[i] <= atol + noise * abs(b[i])
        return bool(np.all(ok))

    places = max(min(gold_decimals, _column_decimals(out)), min_decimals)
    return bool(np.all(diff <= 10.0**-places * 1.000001 + atol + noise * np.abs(b)))


def check_correctness(
    df_gt: pd.DataFrame, df_cand: pd.DataFrame, rule: str = "typed"
) -> dict[str, Any]:
    """Compare candidate table against ground truth using ELT-Bench's typed rule."""
    if rule not in ("typed", "rtol"):
        raise ValueError(f"Unknown comparison rule: {rule}")
    matcher = _vectors_match_typed if rule == "typed" else _vectors_match_rtol
    matched, unmatched, missed = [], [], []
    cand_cols = {c.lower(): c for c in df_cand.columns}
    for gold_col in df_gt.columns:
        actual = cand_cols.get(gold_col.lower())
        if actual is None:
            missed.append(gold_col)
            continue
        if matcher(df_gt[gold_col], df_cand[actual]):
            matched.append(gold_col)
        else:
            unmatched.append(gold_col)
    total = max(1, len(df_gt.columns))
    return {
        "match": (not unmatched and not missed),
        "matched": matched,
        "unmatched": unmatched,
        "missed": missed,
        "col_accuracy": len(matched) / total,
        "row_count_gt": len(df_gt),
        "row_count_cand": len(df_cand),
        "rule": rule,
    }


def _df_via_csv_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Round-trip through CSV string representation to match ELT-Bench's exact semantics."""
    import io

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf, dtype=str, keep_default_na=True)


# ---------------------------------------------------------------------------
# Grader & RLVR Reward Computation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RewardWeights:
    """Outcome-dominant reward weights with bounded process milestones.

    Sum of weights = 1.0 so a completely correct pipeline scores exactly 1.0.
    Stage-2 rewards are strictly gated on Stage-1 EL completion and SQL lineage
    to prevent hardcoding / bypassing extraction.
    """

    el_stage_weight: float = 0.25
    t_materialize_weight: float = 0.10
    t_outcome_weight: float = 0.65


@dataclass
class GradeReport:
    reward: float
    el_passed: bool
    el_table_pass_rate: float
    t_passed: bool
    t_exact_match_rate: float
    t_col_accuracy: float
    lineage_valid: bool
    stage1_details: dict[str, Any] = field(default_factory=dict)
    stage2_details: dict[str, Any] = field(default_factory=dict)
    hacking_flags: list[str] = field(default_factory=list)

    def to_metrics(self) -> dict[str, float]:
        return {
            "reward": float(self.reward),
            "el_passed": float(self.el_passed),
            "el_table_pass_rate": float(self.el_table_pass_rate),
            "t_passed": float(self.t_passed),
            "t_exact_match_rate": float(self.t_exact_match_rate),
            "t_col_accuracy": float(self.t_col_accuracy),
            "lineage_valid": float(self.lineage_valid),
            "hacking_flagged": float(len(self.hacking_flags) > 0),
        }


class ELTExecutionGrader:
    """Grades the live warehouse state of an isolated rollout namespace."""

    def __init__(
        self,
        task: ELTTask,
        weights: RewardWeights | None = None,
        comparison_rule: str = "typed",
        enforce_lineage: bool = True,
    ) -> None:
        self.task = task
        self.weights = weights or RewardWeights()
        self.comparison_rule = comparison_rule
        self.enforce_lineage = enforce_lineage

    def _audit_model_lineage(
        self, models_dir: Path | None, loaded_source_tables: set[str]
    ) -> tuple[bool, list[str]]:
        """Anti-reward-hacking check: reject literal-only SQL that never reads sources."""
        if not self.enforce_lineage or models_dir is None:
            return True, []
        flags: list[str] = []
        known_tables = {t.lower() for t in loaded_source_tables}
        model_names = {m.name.lower() for m in self.task.target_models}
        allowed_refs = known_tables | model_names

        for m in self.task.target_models:
            sql_file = models_dir / f"{m.name}.sql"
            if not sql_file.is_file():
                flags.append(f"missing_model_sql:{m.name}")
                continue
            sql_text = sql_file.read_text(encoding="utf-8")
            refs = {
                match.group(1).strip('"`').split(".")[-1].lower()
                for match in _SQL_TABLE_REF.finditer(sql_text)
            }
            if not (refs & allowed_refs):
                flags.append(f"no_source_lineage:{m.name}")
        return len(flags) == 0, flags

    def grade(
        self,
        warehouse: WarehouseAdapter,
        ns: WarehouseNamespace,
        models_dir: Path | None = None,
    ) -> GradeReport:
        # ---- Stage 1: Verify Extract & Load ----
        existing_norm = {warehouse.normalize_ident(t): t for t in warehouse.list_tables(ns)}
        s1_details: dict[str, Any] = {}
        hacking_flags: list[str] = []
        s1_ok_count = 0
        expected_sources = self.task.expected_source_tables

        for table, expected_rows in expected_sources.items():
            norm_name = warehouse.normalize_ident(table)
            if norm_name not in existing_norm:
                s1_details[table] = {"status": "missing"}
                continue
            actual_table = existing_norm[norm_name]
            actual_rows = warehouse.table_row_count(ns, actual_table)
            if actual_rows != expected_rows:
                s1_details[table] = {
                    "status": "row_count_mismatch",
                    "expected_rows": expected_rows,
                    "actual_rows": actual_rows,
                }
                continue
            # Anti-hacking content digest check when expected digest is known.
            expected_digest = self.task.expected_source_digests.get(table)
            if expected_digest is not None:
                df_loaded = warehouse.fetch_table(ns, actual_table)
                actual_digest = compute_dataframe_digest(df_loaded)
                if actual_digest != expected_digest:
                    s1_details[table] = {
                        "status": "digest_mismatch",
                        "expected_digest": expected_digest,
                        "actual_digest": actual_digest,
                    }
                    hacking_flags.append(f"spoofed_source_table:{table}")
                    continue
            s1_details[table] = {"status": "ok", "rows": actual_rows}
            s1_ok_count += 1

        n_sources = max(1, len(expected_sources))
        el_rate = s1_ok_count / n_sources
        el_passed = s1_ok_count == len(expected_sources)

        # ---- Anti-hacking SQL lineage audit ----
        lineage_valid, lineage_flags = self._audit_model_lineage(
            models_dir, set(expected_sources.keys())
        )
        hacking_flags.extend(lineage_flags)

        # ---- Stage 2: Verify Transformations against Ground Truth ----
        s2_details: dict[str, Any] = {}
        materialized_count = 0
        exact_match_count = 0
        col_acc_sum = 0.0
        target_models = self.task.target_models

        for model in target_models:
            m_name = model.name
            norm_m = warehouse.normalize_ident(m_name)
            if norm_m not in existing_norm:
                s2_details[m_name] = {"status": "missing"}
                continue
            materialized_count += 1

            # Evaluate candidate table via evaluation SQL or direct SELECT *.
            try:
                eval_sql_path = (
                    self.task.eval_sql_dir / f"{m_name}.sql"
                    if self.task.eval_sql_dir is not None
                    else None
                )
                if eval_sql_path is not None and eval_sql_path.is_file():
                    df_cand_raw = warehouse.query_evaluation_sql(
                        eval_sql_path.read_text(encoding="utf-8"), ns
                    )
                else:
                    df_cand_raw = warehouse.fetch_table(ns, existing_norm[norm_m])

                if self.task.gt_tables_dir is None:
                    # Schema-only check if GT CSVs are absent.
                    expected_cols = {c.name.lower() for c in model.columns}
                    actual_cols = {c.lower() for c in df_cand_raw.columns}
                    col_acc = (
                        len(expected_cols & actual_cols) / max(1, len(expected_cols))
                        if expected_cols
                        else 1.0
                    )
                    matched = expected_cols.issubset(actual_cols) and len(df_cand_raw) > 0
                    s2_details[m_name] = {
                        "status": "schema_only_ok" if matched else "schema_mismatch",
                        "col_accuracy": col_acc,
                        "rows": len(df_cand_raw),
                    }
                    col_acc_sum += col_acc
                    if matched:
                        exact_match_count += 1
                    continue

                gt_csv = self.task.gt_tables_dir / f"{m_name}.csv"
                if not gt_csv.is_file():
                    s2_details[m_name] = {"status": "missing_gt_csv"}
                    continue

                df_cand = _df_via_csv_strings(df_cand_raw)
                df_gt = pd.read_csv(gt_csv, dtype=str, keep_default_na=True)
                keys = self.task.sort_keys.get(m_name, [])
                df_gt = sort_by_keys(df_gt, keys)
                df_cand = sort_by_keys(df_cand, keys)
                cmp_res = check_correctness(df_gt, df_cand, rule=self.comparison_rule)
                s2_details[m_name] = {"status": "ok", **cmp_res}
                col_acc_sum += float(cmp_res["col_accuracy"])
                if cmp_res["match"]:
                    exact_match_count += 1
            except Exception as exc:
                s2_details[m_name] = {"status": "error", "error": str(exc)}

        n_models = max(1, len(target_models))
        mat_rate = materialized_count / n_models
        exact_rate = exact_match_count / n_models
        mean_col_acc = col_acc_sum / n_models
        t_passed = exact_match_count == len(target_models) and len(target_models) > 0

        # ---- Reward aggregation with anti-hacking gates ----
        w = self.weights
        r_el = w.el_stage_weight * el_rate
        if el_passed and lineage_valid:
            r_mat = w.t_materialize_weight * mat_rate
            # Outcome-dominant: half from exact table match, half from column accuracy.
            r_out = w.t_outcome_weight * (0.5 * exact_rate + 0.5 * mean_col_acc)
        else:
            r_mat = 0.0
            r_out = 0.0

        total_reward = round(r_el + r_mat + r_out, 6)
        return GradeReport(
            reward=total_reward,
            el_passed=el_passed,
            el_table_pass_rate=el_rate,
            t_passed=t_passed and el_passed and lineage_valid,
            t_exact_match_rate=exact_rate,
            t_col_accuracy=mean_col_acc,
            lineage_valid=lineage_valid,
            stage1_details=s1_details,
            stage2_details=s2_details,
            hacking_flags=hacking_flags,
        )
