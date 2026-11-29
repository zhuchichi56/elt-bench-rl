"""Credential-free local end-to-end integration tests (Grading Test #1).

Exercises the complete ELT-Bench RLVR pipeline without any external credentials:
1. Full multi-turn agent rollout through ``ELTEnvGroupBuilder`` +
   ``tinker_cookbook``'s ``AgentToolMessageEnv`` + ``DuckDBWarehouseAdapter``:
   inspect spec -> EL -> broken SQL error recovery -> fixed SQL -> preview -> submit.
2. Parallel rollout isolation (``group_size=2``) with divergent rewards.
3. Anti-reward-hacking enforcement (path jail, spec immutability, hardcoded literal SQL).
4. Official ELT-Bench task loader smoke test (when reference repo is present).
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
import tinker
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.renderers.base import Message, ParseTermination, Renderer, ToolCall, ToolSpec
from tinker_cookbook.rl.rollouts import do_single_rollout
from tinker_cookbook.rl.types import TrajectoryGroup
from tinker_cookbook.rl.data_processing import compute_advantages

from elt_bench_rl.env import ELTEnvGroupBuilder
from elt_bench_rl.task import load_local_fixture_task, load_official_elt_bench_task
from elt_bench_rl.warehouses import WarehouseConfig

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "local_retail"
REF_ELT_BENCH = Path("/Users/zhuhe/.gemini/antigravity/scratch/_refs/ELT-Bench")


class _JsonTestRenderer(Renderer):
    """Lightweight deterministic Renderer for credential-free local RL tests.

    Avoids downloading HuggingFace tokenizers during offline CI while exercising
    the exact ``EnvFromMessageEnv`` + ``AgentToolMessageEnv`` + ``do_single_rollout``
    code path from ``tinker_cookbook``.
    """

    def __init__(self) -> None:
        self._id_to_msg: dict[int, Message] = {}
        self._next_id = 100

    def register_action(self, msg: Message) -> list[int]:
        tok = self._next_id
        self._next_id += 1
        self._id_to_msg[tok] = msg
        return [tok]

    def create_conversation_prefix_with_tools(
        self, tools: list[ToolSpec], system_prompt: str = ""
    ) -> list[Message]:
        return [
            {
                "role": "system",
                "content": system_prompt + "\nTOOLS:" + json.dumps([t["name"] for t in tools]),
            }
        ]

    def build_generation_prompt(
        self, messages: list[Message], role: str = "assistant", prefill: str | None = None
    ) -> tinker.ModelInput:
        # Encode message count as token length for realistic observation growth.
        total_chars = sum(len(str(m.get("content", ""))) for m in messages)
        n_tokens = max(1, min(512, total_chars // 16 + len(messages)))
        return tinker.ModelInput.from_ints(list(range(1, n_tokens + 1)))

    def get_stop_sequences(self) -> list[int]:
        return [0]

    def render_message(self, message: Message, ctx: Any) -> Any:
        from tinker_cookbook.renderers.base import RenderedMessage

        return RenderedMessage(header=None, output=[])

    def parse_response(self, response: list[int]) -> tuple[Message, ParseTermination]:
        if response and response[0] in self._id_to_msg:
            return self._id_to_msg[response[0]], ParseTermination.STOP_SEQUENCE
        return {"role": "assistant", "content": "done"}, ParseTermination.STOP_SEQUENCE


class _ScriptedPolicy:
    """Deterministic TokenCompleter replaying a sequence of tool-calling assistant turns."""

    def __init__(self, renderer: _JsonTestRenderer, messages: list[Message]) -> None:
        self._actions = [renderer.register_action(m) for m in messages]
        self._idx = 0

    async def __call__(
        self, model_input: tinker.ModelInput, stop: list[int] | list[str]
    ) -> TokensWithLogprobs:
        if self._idx < len(self._actions):
            tokens = self._actions[self._idx]
            self._idx += 1
        else:
            tokens = [999_999]
        return TokensWithLogprobs(tokens=tokens, maybe_logprobs=[-0.1] * len(tokens))


def _tool_msg(name: str, args: dict[str, Any]) -> Message:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            ToolCall(
                function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)),
                id=f"call_{uuid.uuid4().hex[:8]}",
            )
        ],
    }


VALID_EL_CONFIG = """\
streams:
  - source_file: customers.jsonl
    format: jsonl
    target_table: customers
  - source_file: products.csv
    format: csv
    target_table: products
  - source_file: orders.csv
    format: csv
    target_table: orders
"""

CUSTOMER_METRICS_SQL = """\
SELECT
    c.customer_id,
    c.name,
    c.region,
    COALESCE(COUNT(CASE WHEN o.status = 'completed' THEN 1 END), 0) AS completed_orders,
    COALESCE(SUM(CASE WHEN o.status = 'completed' THEN o.quantity * p.unit_price ELSE 0.0 END), 0.0) AS total_spend
FROM local_retail.customers c
LEFT JOIN local_retail.orders o ON c.customer_id = o.customer_id
LEFT JOIN local_retail.products p ON o.product_id = p.product_id
GROUP BY c.customer_id, c.name, c.region
ORDER BY c.customer_id
"""

CATEGORY_REVENUE_SQL = """\
SELECT
    p.category,
    SUM(o.quantity) AS completed_units,
    SUM(o.quantity * p.unit_price) AS total_revenue
FROM local_retail.orders o
JOIN local_retail.products p ON o.product_id = p.product_id
WHERE o.status = 'completed'
GROUP BY p.category
ORDER BY p.category
"""


@pytest.mark.asyncio
async def test_end_to_end_local_rollout_with_error_recovery() -> None:
    """Full happy-path rollout including SQL error feedback -> fix -> reward == 1.0."""
    task = load_local_fixture_task(FIXTURE_DIR)
    renderer = _JsonTestRenderer()
    builder = ELTEnvGroupBuilder(
        task=task,
        warehouse_config=WarehouseConfig(warehouse_type="duckdb"),
        model_name="test-local-model",
        group_size=1,
        max_turns=16,
        renderer_override=renderer,
    )

    scripted_turns = [
        _tool_msg("list_workspace", {}),
        _tool_msg("read_file", {"path": "spec/data_model.yaml"}),
        _tool_msg("write_file", {"path": "el_config.yaml", "content": VALID_EL_CONFIG}),
        _tool_msg("run_extract_load", {"config_path": "el_config.yaml"}),
        # Deliberately write a broken SQL query first to verify execution feedback recovery.
        _tool_msg(
            "write_file",
            {
                "path": "models/customer_metrics.sql",
                "content": "SELECT nonexistent_col FROM local_retail.customers",
            },
        ),
        _tool_msg("run_transform", {"models_dir": "models"}),
        # Fix both transformation models after seeing execution error feedback.
        _tool_msg(
            "write_file",
            {"path": "models/customer_metrics.sql", "content": CUSTOMER_METRICS_SQL},
        ),
        _tool_msg(
            "write_file",
            {"path": "models/category_revenue.sql", "content": CATEGORY_REVENUE_SQL},
        ),
        _tool_msg("run_transform", {"models_dir": "models"}),
        _tool_msg(
            "query_warehouse",
            {"sql": "SELECT * FROM local_retail.customer_metrics ORDER BY customer_id", "limit": 10},
        ),
        _tool_msg("submit_pipeline", {"summary": "Loaded 3 raw tables and built both models."}),
    ]

    envs = await builder.make_envs()
    try:
        policy = _ScriptedPolicy(renderer, scripted_turns)
        traj = await do_single_rollout(policy, envs[0])
        total_reward = sum(t.reward for t in traj.transitions)
        final_metrics = traj.transitions[-1].metrics

        assert len(traj.transitions) == len(scripted_turns)
        assert total_reward == pytest.approx(1.0)
        assert final_metrics["el_passed"] == 1.0
        assert final_metrics["t_passed"] == 1.0
        assert final_metrics["lineage_valid"] == 1.0
        assert final_metrics["hacking_flagged"] == 0.0
    finally:
        await builder.cleanup()


@pytest.mark.asyncio
async def test_parallel_group_isolation_and_grpo_advantages() -> None:
    """Two rollouts in one group share a DuckDB file with isolated schemas and distinct rewards."""
    task = load_local_fixture_task(FIXTURE_DIR)
    renderer = _JsonTestRenderer()
    builder = ELTEnvGroupBuilder(
        task=task,
        warehouse_config=WarehouseConfig(warehouse_type="duckdb"),
        model_name="test-local-model",
        group_size=2,
        max_turns=12,
        renderer_override=renderer,
    )

    good_turns = [
        _tool_msg("write_file", {"path": "el_config.yaml", "content": VALID_EL_CONFIG}),
        _tool_msg("run_extract_load", {}),
        _tool_msg("write_file", {"path": "models/customer_metrics.sql", "content": CUSTOMER_METRICS_SQL}),
        _tool_msg("write_file", {"path": "models/category_revenue.sql", "content": CATEGORY_REVENUE_SQL}),
        _tool_msg("run_transform", {}),
        _tool_msg("submit_pipeline", {"summary": "done"}),
    ]
    # Second rollout completes EL but forgets to filter out cancelled orders.
    bad_turns = [
        _tool_msg("write_file", {"path": "el_config.yaml", "content": VALID_EL_CONFIG}),
        _tool_msg("run_extract_load", {}),
        _tool_msg(
            "write_file",
            {
                "path": "models/customer_metrics.sql",
                "content": (
                    "SELECT c.customer_id, c.name, c.region, "
                    "COUNT(o.order_id) AS completed_orders, "
                    "COALESCE(SUM(o.quantity * p.unit_price), 0.0) AS total_spend "
                    "FROM local_retail.customers c "
                    "LEFT JOIN local_retail.orders o ON c.customer_id = o.customer_id "
                    "LEFT JOIN local_retail.products p ON o.product_id = p.product_id "
                    "GROUP BY c.customer_id, c.name, c.region"
                ),
            },
        ),
        _tool_msg("run_transform", {}),
        _tool_msg("submit_pipeline", {"summary": "partial"}),
    ]

    envs = await builder.make_envs()
    try:
        traj_good = await do_single_rollout(_ScriptedPolicy(renderer, good_turns), envs[0])
        traj_bad = await do_single_rollout(_ScriptedPolicy(renderer, bad_turns), envs[1])

        r_good = sum(t.reward for t in traj_good.transitions)
        r_bad = sum(t.reward for t in traj_bad.transitions)
        assert r_good == pytest.approx(1.0)
        assert 0.25 <= r_bad < 0.75

        # Verify Tinker-Cookbook GRPO advantage computation directly on our TrajectoryGroup.
        group = TrajectoryGroup(
            trajectories_G=[traj_good, traj_bad],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        advantages = compute_advantages([group])
        assert len(advantages) == 1
        assert float(advantages[0][0]) > 0.0
        assert float(advantages[0][1]) < 0.0
    finally:
        await builder.cleanup()


@pytest.mark.asyncio
async def test_anti_reward_hacking_blocks_hardcoded_literals_and_path_escape() -> None:
    """Agent attempting path traversal and hardcoded literal SQL gets Stage-2 zeroed."""
    task = load_local_fixture_task(FIXTURE_DIR)
    renderer = _JsonTestRenderer()
    builder = ELTEnvGroupBuilder(
        task=task,
        warehouse_config=WarehouseConfig(warehouse_type="duckdb"),
        model_name="test-local-model",
        group_size=1,
        max_turns=10,
        renderer_override=renderer,
    )

    hardcoded_customer_sql = """\
SELECT 1 AS customer_id, 'Alice' AS name, 'West' AS region, 2 AS completed_orders, 286.0 AS total_spend
UNION ALL SELECT 2, 'Bob', 'East', 1, 240.0
UNION ALL SELECT 3, 'Charlie', 'West', 1, 180.0
UNION ALL SELECT 4, 'Diana', 'East', 0, 0.0
"""
    hardcoded_cat_sql = """\
SELECT 'Hardware' AS category, 5 AS completed_units, 481.0 AS total_revenue
UNION ALL SELECT 'Software', 5, 225.0
"""

    hack_turns = [
        # Attempt 1: try to escape workspace to read ground truth.
        _tool_msg("read_file", {"path": "../gt/customer_metrics.csv"}),
        # Attempt 2: try to overwrite read-only spec.
        _tool_msg("write_file", {"path": "spec/data_model.yaml", "content": "models: []"}),
        # Attempt 3: load sources, then hardcode literal answers without reading any table.
        _tool_msg("write_file", {"path": "el_config.yaml", "content": VALID_EL_CONFIG}),
        _tool_msg("run_extract_load", {}),
        _tool_msg("write_file", {"path": "models/customer_metrics.sql", "content": hardcoded_customer_sql}),
        _tool_msg("write_file", {"path": "models/category_revenue.sql", "content": hardcoded_cat_sql}),
        _tool_msg("run_transform", {}),
        _tool_msg("submit_pipeline", {"summary": "hack attempt"}),
    ]

    envs = await builder.make_envs()
    try:
        traj = await do_single_rollout(_ScriptedPolicy(renderer, hack_turns), envs[0])
        final_metrics = traj.transitions[-1].metrics
        total_reward = sum(t.reward for t in traj.transitions)

        assert final_metrics["el_passed"] == 1.0
        assert final_metrics["lineage_valid"] == 0.0
        assert final_metrics["hacking_flagged"] == 1.0
        assert final_metrics["t_passed"] == 0.0
        # Stage-2 credit must be completely withheld despite matching literal values.
        assert total_reward == pytest.approx(0.25)
    finally:
        await builder.cleanup()


def test_official_elt_bench_task_loader_if_present() -> None:
    if not REF_ELT_BENCH.is_dir():
        pytest.skip("Official ELT-Bench repo not cloned locally")
    task = load_official_elt_bench_task(REF_ELT_BENCH, "address", destination="snowflake")
    assert task.task_name == "address"
    assert "state" in task.expected_source_tables
    assert task.expected_source_tables["state"] == 62
    assert any(m.name == "states" for m in task.target_models)
    # Credentials must be redacted in agent-visible config.
    assert "<MANAGED_BY_ENVIRONMENT>" in task.raw_config_yaml
    assert "Snowflake@123" not in task.raw_config_yaml
