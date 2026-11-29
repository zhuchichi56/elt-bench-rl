"""Unit tests for the execution grader, typed comparator, and warehouse registry."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from elt_bench_rl.grader import ELTExecutionGrader, check_correctness, sort_by_keys
from elt_bench_rl.task import load_local_fixture_task
from elt_bench_rl.warehouses import (
    WarehouseConfig,
    create_warehouse,
    list_registered_warehouses,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "local_retail"


def test_warehouse_registry_contains_pluggable_backends() -> None:
    registered = list_registered_warehouses()
    assert "duckdb" in registered
    assert "snowflake" in registered
    assert "postgres" in registered


def test_unknown_warehouse_raises() -> None:
    with pytest.raises(ValueError, match="Unknown warehouse_type"):
        create_warehouse(WarehouseConfig(warehouse_type="nonexistent_dw"))


def test_typed_comparator_handles_decimals_and_integers() -> None:
    gt = pd.DataFrame({"id": ["1", "2"], "amount": ["10.50", "0.00"], "label": ["Alpha", "Beta"]})
    cand = pd.DataFrame({"ID": ["1.0", "2.000"], "AMOUNT": ["10.5", "0E-9"], "LABEL": [" alpha ", "beta"]})
    res = check_correctness(gt, cand, rule="typed")
    assert res["match"] is True
    assert res["col_accuracy"] == 1.0


def test_typed_comparator_rejects_integer_off_by_one() -> None:
    gt = pd.DataFrame({"cnt": ["100", "200"]})
    cand = pd.DataFrame({"cnt": ["100", "201"]})
    res = check_correctness(gt, cand, rule="typed")
    assert res["match"] is False
    assert "cnt" in res["unmatched"]


def test_sort_by_keys_makes_row_order_irrelevant() -> None:
    df1 = pd.DataFrame({"id": ["2", "1"], "val": ["b", "a"]})
    df2 = pd.DataFrame({"id": ["1", "2"], "val": ["a", "b"]})
    s1 = sort_by_keys(df1, ["id"])
    s2 = sort_by_keys(df2, ["id"])
    assert check_correctness(s1, s2, rule="typed")["match"] is True


def test_duckdb_readonly_preview_blocks_ddl_and_multistatement() -> None:
    wh = create_warehouse(WarehouseConfig(warehouse_type="duckdb"))
    wh.connect()
    try:
        ns = wh.create_isolated_namespace("unit1", "demo")
        wh.load_dataframe(ns, "t", pd.DataFrame({"a": [1, 2, 3]}))
        df = wh.query_readonly_preview("SELECT * FROM demo.t", ns, max_rows=2)
        assert len(df) == 2

        with pytest.raises(ValueError, match="read-only"):
            wh.query_readonly_preview("DROP TABLE demo.t", ns)

        with pytest.raises(ValueError, match="Multi-statement"):
            wh.query_readonly_preview("SELECT 1; DROP TABLE demo.t", ns)
    finally:
        wh.close()


def test_grader_blocks_spoofed_source_table_digest() -> None:
    task = load_local_fixture_task(FIXTURE_DIR)
    wh = create_warehouse(WarehouseConfig(warehouse_type="duckdb"))
    wh.connect()
    try:
        ns = wh.create_isolated_namespace("spoof1", task.logical_schema)
        # Load dummy tables with the exact right row counts but wrong content.
        for tbl, nrows in task.expected_source_tables.items():
            wh.load_dataframe(ns, tbl, pd.DataFrame({"dummy": list(range(nrows))}))
        grader = ELTExecutionGrader(task)
        report = grader.grade(wh, ns, models_dir=None)
        assert report.el_passed is False
        assert report.reward == 0.0
        assert any(f.startswith("spoofed_source_table:") for f in report.hacking_flags)
    finally:
        wh.close()
