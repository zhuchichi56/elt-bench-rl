# Design Document: End-to-End ELT-Bench RLVR Environment for Tinker

## 1. ELT Task Anatomy & Environment State

An ELT-Bench task consists of two coupled stages over heterogeneous raw data sources (CSV, JSONL, PostgreSQL, MongoDB, S3, Custom API) and a target analytical warehouse:

1. **Extract & Load (EL)**: Inspect `spec/config.yaml`, configure source-to-warehouse ingestion (`el_config.yaml` for local fixtures or Airbyte Public API payloads for official ELT-Bench), and materialize all raw source tables into the warehouse.
2. **Transform (T)**: Inspect `spec/data_model.yaml`, author SQL transformation models (`models/<model_name>.sql`) implementing joins, filters, `NULL` handling, and aggregations, execute them against the warehouse, debug using execution feedback, and submit.

**Is the environment stateful?** Yes. Each rollout mutates both a local workspace (`el_config.yaml`, `models/*.sql`) and a live warehouse schema (raw tables + transformed models). Because tool order matters (e.g., `run_transform` depends on `run_extract_load`), we instantiate `tinker_cookbook.tool_use.build_agent_tool_env(..., tool_execution="sequential")` and allocate a **dedicated, isolated physical schema** (`RL_<task>_<rollout_id>`) plus a fresh temporary workspace directory per rollout. Teardown executes `DROP SCHEMA ... CASCADE` and deletes the workspace, guaranteeing zero cross-rollout contamination.

**Prompts, Tools, and Terminal Conditions:**
- **Tools (`@tool`)**: `list_workspace`, `read_file`, `write_file`, `run_extract_load`, `run_transform`, `query_warehouse` (read-only `SELECT` preview capped at 50 rows), and `submit_pipeline` (`ToolResult(should_stop=True)`).
- **Terminal conditions**: explicit `submit_pipeline` call, `max_turns` cap, `max_trajectory_tokens` overflow, or unrecoverable parse failure (handled natively by `EnvFromMessageEnv`).

---

## 2. Architecture & Destination-Specific Abstraction

```
tinker_cookbook.rl.train.main (GRPO / RLVR loop)
        │
        ▼
ELTDatasetBuilder ─► ELTEnvGroupBuilder (group_size parallel isolated rollouts)
        │                   │
        │                   ├─► ELTRolloutSession (jailed workspace + WarehouseNamespace)
        │                   ├─► ELTToolbox (7 @tool methods, sequential execution)
        │                   ├─► BaseELRunner (LocalELRunner | AirbyteELRunner)
        │                   └─► ELTRewardFn ─► ELTExecutionGrader (Stage 1 + Stage 2)
        │
        ▼
WarehouseAdapter Registry (@register_warehouse)
   ├── DuckDBWarehouseAdapter     (credential-free local testing & fast iteration)
   ├── SnowflakeWarehouseAdapter  (official ELT-Bench cloud warehouse)
   └── PostgresWarehouseAdapter   (pluggable reference adapter; BigQuery/Databricks/Redshift follow identical contract)
```

All warehouse-specific behavior—connection auth, identifier quoting/case folding (`UPPER` on Snowflake vs `lower` on DuckDB/Postgres), logical-to-physical SQL rewriting (`<logical_schema>.<table>` → `<db>.<rollout_schema>.<table>`), bulk loading (`write_pandas` vs DuckDB zero-copy DataFrame register vs `COPY`), `dbt` profile generation, and Airbyte destination configs—is isolated inside `WarehouseAdapter`.

---

## 3. Verifiable Reward Function (Outcome vs. Process)

A correct ELT pipeline must (a) faithfully extract and load every raw source table into the warehouse and (b) materialize every target analytical model whose sorted, type-aware values match ground truth.

**Verification:**
- **Stage 1 (EL)**: Checks table existence, exact row counts (`table.json`), and—whenever source snapshots are available—a deterministic order/case-insensitive SHA-256 content digest.
- **Stage 2 (T)**: Executes evaluation SQL (or `SELECT *`), round-trips through CSV strings, deterministically sorts by `sort_key.json`, and runs official ELT-Bench's `typed` column comparator (exact integers, decimal-place-aware floats, NaN-aware, case-insensitive trimmed strings).

**Outcome vs. Process Reward Choice:**
Pure binary `{0, 1}` outcome rewards suffer from severe cold-start sparsity in multi-step ELT tasks (a single typo in EL or one column mismatch yields `0.0` across an entire GRPO group, producing zero advantage variance). Conversely, unconstrained process rewards invite reward hacking. We therefore use an **outcome-dominant, gated composite reward** in `[0.0, 1.0]`:

$$R = \underbrace{0.25 \cdot r_{\text{EL}}}_{\text{Stage 1}} + \mathbb{I}[\text{EL passed} \land \text{lineage valid}] \cdot \left(\underbrace{0.10 \cdot r_{\text{mat}}}_{\text{model execution}} + \underbrace{0.65 \cdot (0.5\, r_{\text{exact}} + 0.5\, r_{\text{col}})}_{\text{Stage 2 outcome accuracy}}\right)$$

- `r_EL` gives dense gradient signal to learn source ingestion first.
- Gating Stage 2 on `EL passed ∧ lineage valid` ensures the model cannot earn transformation credit without completing real ingestion.
- `R = 1.0` is achievable **if and only if** every source table passes Stage 1 and every target model passes exact Stage 2 typed comparison.

---

## 4. Reward Hacking Analysis & Mitigations

| Attack Vector | Exploit Mechanism | Mitigation Implemented |
|---|---|---|
| **Ground-truth leakage** | Agent reads `gt/*.csv` or `eval_sql/` from disk via `read_file` | `gt_tables_dir` and `eval_sql_dir` live strictly outside `workspace_dir`; `resolve_workspace_path` enforces a strict canonical path jail. |
| **Hardcoded literal SQL** | Agent skips real joins/aggregations and writes `SELECT 'CA' AS state, 42 AS cnt` | `ELTExecutionGrader._audit_model_lineage` parses every `models/*.sql` and requires `FROM/JOIN` references to loaded source/upstream tables; otherwise Stage-2 reward is zeroed. |
| **Row-count spoofing (Stage 1)** | Agent runs `CREATE TABLE orders AS SELECT 1 FROM range(N)` to pass `COUNT(*)` | `LocalELRunner` and Stage-1 grader verify a deterministic SHA-256 content digest over sorted normalized rows (`compute_dataframe_digest`), not just `COUNT(*)`. |
| **DDL/Cross-schema tampering** | Agent uses `query_warehouse` to `DROP`, `INSERT`, or query another rollout's schema | `query_readonly_preview` blocks multi-statements and all DDL/DML keywords (`INSERT/DROP/CREATE/COPY/PRAGMA/...`), wraps queries in `LIMIT`, and binds each rollout to its own isolated schema. |
| **Spec tampering** | Agent edits `spec/data_model.yaml` to remove hard columns | `spec/` is mounted read-only (`write_file` rejects writes to `spec/`); grader reads immutable `ELTTask` objects in memory. |

---

## 5. Training Efficiency Optimizations

1. **Schema-level isolation instead of container/warehouse rebuilds**: Creating and dropping a schema (`CREATE SCHEMA` / `DROP SCHEMA CASCADE`) takes ~1 ms in DuckDB and ~200 ms in Snowflake, avoiding multi-minute Docker/Airbyte restarts per rollout.
2. **Fast local DuckDB proxy + cloud Snowflake verification**: Policy warm-up and rapid RL iteration can run on DuckDB at ~100× lower step latency and $0 warehouse cost, then transfer to Snowflake via the exact same `WarehouseAdapter` contract.
3. **Read-only source caching & zero-copy loading**: In local mode, `DuckDBWarehouseAdapter.load_dataframe` registers pandas DataFrames directly without intermediate disk serialization; in cloud mode, Stage-1 source tables can be cloned via Snowflake zero-copy `CLONE` (`CREATE SCHEMA rl_run CLONE base_el_snapshot`) when training Stage-2-focused curricula.
4. **Capped tool outputs & async tokenization**: `query_warehouse` caps previews at 50 rows / 12K chars to prevent context bloat, while `EnvFromMessageEnv` runs tokenization off the asyncio event loop (`asyncio.to_thread`) so concurrent rollout groups overlap warehouse I/O with Tinker sampling.
