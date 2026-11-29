"""Tinker RLVR training CLI for ELT-Bench.

Directly reuses ``tinker_cookbook.rl.train.Config`` and ``main`` so all GRPO /
advantage centering, async rollout execution, checkpointing, and logging follow
Tinker best practices.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path

import chz

from tinker_cookbook import cli_utils, model_info
from tinker_cookbook.rl.train import Config, main

from elt_bench_rl.env import ELTDatasetBuilder
from elt_bench_rl.task import ELTTask, load_local_fixture_task, load_official_elt_bench_task
from elt_bench_rl.warehouses.base import WarehouseConfig

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "local_retail"


@chz.chz
class CLIConfig:
    """CLI configuration for ELT-Bench RLVR training on Tinker."""

    # Model & Tinker settings
    model_name: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    lora_rank: int = 16
    renderer_name: str | None = None
    load_checkpoint_path: str | None = None
    max_tokens: int = 2048
    temperature: float = 0.8

    # Task source (local fixture OR official ELT-Bench repo)
    fixture_dir: str | None = str(DEFAULT_LOCAL_FIXTURE)
    elt_bench_root: str | None = None
    task_names: str = "local_retail"  # comma-separated task names for official ELT-Bench
    gt_folder: str | None = None

    # Destination warehouse
    warehouse_type: str = "duckdb"  # duckdb | snowflake | postgres
    database: str = "elt"
    credential_path: str | None = None
    airbyte_credential_path: str | None = None

    # Environment & rollout budgets
    max_turns: int = 14
    max_trajectory_tokens: int = 32 * 1024
    max_generation_tokens: int | None = None
    context_overflow_reward: float = -0.1
    comparison_rule: str = "typed"

    # RL hyperparameters
    group_size: int = 4
    groups_per_batch: int = 1
    learning_rate: float = 1e-5
    kl_penalty_coef: float = 0.0
    num_substeps: int = 1
    max_steps: int = 1

    # Logging & checkpoints
    log_path: str | None = None
    wandb_project: str | None = None
    wandb_name: str | None = None
    session_name: str | None = None
    eval_every: int = 0
    save_every: int = 1
    base_url: str | None = None
    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "overwrite"


def _load_tasks(cfg: CLIConfig) -> list[ELTTask]:
    if cfg.elt_bench_root:
        names = [n.strip() for n in cfg.task_names.split(",") if n.strip()]
        return [
            load_official_elt_bench_task(
                elt_bench_root=cfg.elt_bench_root,
                task_name=name,
                destination=cfg.warehouse_type if cfg.warehouse_type != "duckdb" else "snowflake",
                gt_folder=cfg.gt_folder,
            )
            for name in names
        ]
    if cfg.fixture_dir:
        return [load_local_fixture_task(cfg.fixture_dir)]
    raise ValueError("Provide either fixture_dir or elt_bench_root.")


def _load_json_if_set(path: str | None) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


async def cli_main(cli_config: CLIConfig) -> None:
    tasks = _load_tasks(cli_config)
    credentials = _load_json_if_set(cli_config.credential_path)
    airbyte_cfg = _load_json_if_set(cli_config.airbyte_credential_path) or None

    warehouse_cfg = WarehouseConfig(
        warehouse_type=cli_config.warehouse_type,
        database=cli_config.database,
        credentials=credentials,
    )

    renderer_name = cli_config.renderer_name or model_info.get_recommended_renderer_name(
        cli_config.model_name
    )
    model_tag = cli_config.model_name.replace("/", "-").replace(":", "-")
    run_name = (
        f"elt-rl-{cli_config.warehouse_type}-{model_tag}-"
        f"{datetime.now().strftime('%Y-%m-%d-%H-%M')}"
    )
    log_path = cli_config.log_path or cli_utils.runs_path("elt_bench_rl", run_name)
    max_gen = (
        cli_config.max_generation_tokens
        if cli_config.max_generation_tokens is not None
        else cli_config.max_tokens
    )

    dataset_builder = ELTDatasetBuilder(
        tasks=tasks,
        warehouse_config=warehouse_cfg,
        model_name=cli_config.model_name,
        renderer_name=renderer_name,
        batch_size=cli_config.groups_per_batch,
        group_size=cli_config.group_size,
        max_turns=cli_config.max_turns,
        max_trajectory_tokens=cli_config.max_trajectory_tokens,
        max_generation_tokens=max_gen,
        context_overflow_reward=cli_config.context_overflow_reward,
        comparison_rule=cli_config.comparison_rule,
        airbyte_config=airbyte_cfg,
    )

    config = Config(
        learning_rate=cli_config.learning_rate,
        dataset_builder=dataset_builder,
        model_name=cli_config.model_name,
        recipe_name="recipe_elt_bench_rl",
        lora_rank=cli_config.lora_rank,
        max_tokens=cli_config.max_tokens,
        temperature=cli_config.temperature,
        wandb_project=cli_config.wandb_project,
        wandb_name=cli_config.wandb_name or run_name,
        session_name=cli_config.session_name or run_name,
        log_path=log_path,
        base_url=cli_config.base_url,
        load_checkpoint_path=cli_config.load_checkpoint_path,
        kl_penalty_coef=cli_config.kl_penalty_coef,
        num_substeps=cli_config.num_substeps,
        eval_every=cli_config.eval_every,
        save_every=cli_config.save_every,
        max_steps=cli_config.max_steps,
    )

    cli_utils.check_log_dir(log_path, behavior_if_exists=cli_config.behavior_if_log_dir_exists)
    await main(config)


def entrypoint() -> None:
    cfg = chz.entrypoint(CLIConfig)
    asyncio.run(cli_main(cfg))


if __name__ == "__main__":
    entrypoint()
