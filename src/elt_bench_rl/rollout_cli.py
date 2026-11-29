"""Single-rollout CLI for Grading Test #2 (credentialed or local rollout)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import tinker
from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.rl.rollouts import do_single_rollout

from elt_bench_rl.env import ELTEnvGroupBuilder, default_el_runner_factory
from elt_bench_rl.task import load_local_fixture_task, load_official_elt_bench_task
from elt_bench_rl.warehouses.base import WarehouseConfig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a single ELT-Bench RL rollout with Tinker.")
    p.add_argument("--model-name", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    p.add_argument("--renderer-name", default=None)
    p.add_argument("--fixture-dir", default=None, help="Path to local fixture task dir")
    p.add_argument("--elt-bench-root", default=None, help="Path to cloned ELT-Bench repo")
    p.add_argument("--task-name", default="address", help="Official ELT-Bench task name")
    p.add_argument("--gt-folder", default=None, help="Ground truth CSV folder")
    p.add_argument("--warehouse-type", default="duckdb", choices=["duckdb", "snowflake", "postgres"])
    p.add_argument("--database", default="elt")
    p.add_argument("--credential-path", default=None, help="Warehouse credential JSON")
    p.add_argument("--airbyte-credential-path", default=None, help="Airbyte credential JSON")
    p.add_argument("--max-turns", type=int, default=14)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.7)
    return p.parse_args()


async def run_rollout(args: argparse.Namespace) -> dict:
    if args.elt_bench_root:
        task = load_official_elt_bench_task(
            elt_bench_root=args.elt_bench_root,
            task_name=args.task_name,
            destination=args.warehouse_type if args.warehouse_type != "duckdb" else "snowflake",
            gt_folder=args.gt_folder,
        )
    else:
        fixture = args.fixture_dir or str(
            Path(__file__).resolve().parents[2] / "fixtures" / "local_retail"
        )
        task = load_local_fixture_task(fixture)

    creds = json.loads(Path(args.credential_path).read_text()) if args.credential_path else {}
    ab_cfg = (
        json.loads(Path(args.airbyte_credential_path).read_text())
        if args.airbyte_credential_path
        else None
    )

    wh_cfg = WarehouseConfig(
        warehouse_type=args.warehouse_type,
        database=args.database,
        credentials=creds,
    )
    builder = ELTEnvGroupBuilder(
        task=task,
        warehouse_config=wh_cfg,
        model_name=args.model_name,
        renderer_name=args.renderer_name,
        group_size=1,
        max_turns=args.max_turns,
        max_generation_tokens=args.max_tokens,
        el_runner_factory=default_el_runner_factory(ab_cfg),
    )

    service_client = tinker.ServiceClient()
    sampling_client = service_client.create_sampling_client(base_model=args.model_name)
    policy = TinkerTokenCompleter(
        sampling_client=sampling_client,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    envs = await builder.make_envs()
    try:
        traj = await do_single_rollout(policy, envs[0])
        total_reward = sum(t.reward for t in traj.transitions)
        final_metrics = traj.transitions[-1].metrics if traj.transitions else {}
        summary = {
            "task": task.task_name,
            "warehouse": args.warehouse_type,
            "model": args.model_name,
            "turns": len(traj.transitions),
            "stop_reason": str(traj.stop_reason),
            "total_reward": total_reward,
            "metrics": final_metrics,
        }
        print(json.dumps(summary, indent=2, default=str))
        return summary
    finally:
        await builder.cleanup()


def entrypoint() -> None:
    args = parse_args()
    asyncio.run(run_rollout(args))


if __name__ == "__main__":
    entrypoint()
