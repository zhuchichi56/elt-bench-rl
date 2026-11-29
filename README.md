# ELT-Bench RLVR Environment for Tinker

A self-contained [Tinker](https://tinker-docs.thinkingmachines.ai/tinker/) Reinforcement Learning with Verifiable Rewards (RLVR) environment and training recipe for [ELT-Bench](https://arxiv.org/abs/2504.04808), built directly on [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook).

> **Implementation Design & 1-Page Summary**:
> - 📄 **1-Page Technical Report (PDF)**: [report/main.pdf](report/main.pdf) ([LaTeX source](report/main.tex))
> - 📝 **Concise Implementation Design (Markdown)**: [DESIGN.md](DESIGN.md)

## Key Features

- **Native `tinker-cookbook` integration**: Reuses `build_agent_tool_env` (`AgentToolMessageEnv` + `EnvFromMessageEnv` with `tool_execution="sequential"`), `EnvGroupBuilder`, `RLDataset`, `RLDatasetBuilder`, and `tinker_cookbook.rl.train.main`.
- **Destination-specific warehouse abstraction (`WarehouseAdapter`)**: Pluggable registry (`@register_warehouse`) with built-in **DuckDB** (credential-free local testing), **Snowflake** (official ELT-Bench cloud warehouse), and **PostgreSQL** adapters. Adding BigQuery, Databricks, or Redshift requires implementing one subclass without touching the environment or grader.
- **Execution-based verifiable grader (`ELTExecutionGrader`)**:
  - **Stage 1 (EL)**: Verifies isolated schema, expected raw source tables, exact row counts, and deterministic content digests (blocks dummy-row spoofing).
  - **Stage 2 (T)**: Runs ELT-Bench's deterministic sort-key normalization and type-aware (`typed`) decimal/NaN/string comparator against ground truth.
  - **Anti-reward-hacking gates**: Ground-truth CSVs stay outside the workspace; path-jailed workspace tools; read-only `query_warehouse`; SQL lineage audit rejects literal-only hardcoded models; Stage-2 credit is gated on Stage-1 EL completion.

## Quickstart

```bash
uv sync --extra dev
```

### 1. Credential-Free Local Integration Test (Grading Test #1)

Runs end-to-end rollouts through `ELTEnvGroupBuilder` + `DuckDBWarehouseAdapter` + `ELTExecutionGrader` (happy path with error-recovery feedback, parallel schema isolation, anti-reward-hacking attacks, and official ELT-Bench task loading) with **zero external credentials**:

```bash
uv run pytest -v
```

### 2. Credentialed Rollout on an Official ELT-Bench Task (Grading Test #2)

First install Snowflake extras if targeting Snowflake:

```bash
uv sync --extra snowflake
export TINKER_API_KEY="your-tinker-api-key"
```

Run a single rollout on an official ELT-Bench task (e.g. `address` or `beer_factory`):

```bash
uv run elt-rl-rollout \
  --model-name thinkingmachines/Inkling-2-Mini:peft:65536:free \
  --elt-bench-root /path/to/ELT-Bench \
  --task-name beer_factory \
  --warehouse-type snowflake \
  --database ELT \
  --credential-path ./snowflake_credential.json \
  --airbyte-credential-path ./airbyte_credential.json
```

Or run a credentialed Tinker rollout against the built-in local DuckDB fixture (no Snowflake/Airbyte needed):

```bash
uv run elt-rl-rollout \
  --model-name thinkingmachines/Inkling-2-Mini:peft:65536:free \
  --warehouse-type duckdb
```

### 3. Tinker RLVR Optimization Step (Grading Test #3)

Run at least 1 full Tinker RLVR optimization step (`forward_backward` + `optim_step`) using execution-derived rewards:

```bash
export TINKER_API_KEY="your-tinker-api-key"

uv run elt-rl-train \
  model_name="thinkingmachines/Inkling-2-Mini:peft:65536:free" \
  warehouse_type="duckdb" \
  group_size=4 \
  groups_per_batch=1 \
  max_turns=12 \
  max_steps=1
```

## Adding a New Data Warehouse

Implement a subclass of `WarehouseAdapter` in `src/elt_bench_rl/warehouses/` and decorate it with `@register_warehouse("bigquery")` (implementing `connect`, `close`, `create_isolated_namespace`, `drop_namespace`, `quote_ident`, `normalize_ident`, `execute_ddl`, `query_df`, `list_tables`, `table_row_count`, and `load_dataframe`). Neither `env.py`, `tools.py`, nor `grader.py` needs modification.

## Verified Results

- **Grading Test #1 (Credential-free local integration test)**: `uv run pytest -v` → **11/11 passed in 3.23s** (end-to-end 11-turn rollout with SQL error recovery `reward = 1.0`, `group_size=2` schema isolation + GRPO advantage polarity check, path-jail / spec-immutability / spoofed-source-digest / hardcoded-literal-SQL anti-hacking tests, and official ELT-Bench `address` task loader check).
- **Grading Test #2 (Live credentialed cloud Snowflake + Tinker rollout)**: `elt-rl-rollout --warehouse-type snowflake` with `thinkingmachines/Inkling-2-Mini:peft:65536:free` on live Snowflake (`ELT` database, isolated per-rollout schema + `write_pandas` + Snowflake SQL transforms + `DROP SCHEMA CASCADE` cleanup):
  - Solved end-to-end in **10 turns** (`stop_reason=tool_stopped`, **`total_reward=1.0`**, `el_passed=1.0`, `t_passed=1.0`, `t_exact_match_rate=1.0`, `lineage_valid=1.0`, `hacking_flagged=0.0`).
  - Also verified on local DuckDB backend in **11 turns** (`total_reward=1.0`).
- **Grading Test #3 (Live Tinker RLVR optimization step)**: `elt-rl-train` with `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`group_size=4`, `groups_per_batch=1`, `max_steps=1`) completed end-to-end:
  - Execution-derived rewards achieved `el_passed=1.0`, `t_passed=1.0`, `lineage_valid=1.0`, `reward=1.0` on completed trajectories with non-zero group advantage variance.
  - Mean environment step latency: **10.1 ms** (`0.0101s` across 30 steps); initial observation latency: **2.0 ms**.
  - Tinker RL update trained on **18,605 tokens** (`7,070` sampled, `63,616` cached prefill, `optim/entropy=0.1695`, `lr=1e-5`) and saved final LoRA checkpoint at **\$0.00** token cost.

## Design Document

See [DESIGN.md](DESIGN.md) for the concise implementation design covering task anatomy, reward design, anti-reward-hacking analysis, and training efficiency optimizations.
