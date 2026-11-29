"""Tinker-Cookbook RLVR Environment, Dataset, and DatasetBuilder for ELT-Bench.

Reuses ``tinker_cookbook.tool_use.build_agent_tool_env`` (``AgentToolMessageEnv`` +
``EnvFromMessageEnv``) with ``tool_execution="sequential"`` so stateful ELT
operations execute deterministically in rollout-isolated warehouse schemas.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chz

from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers.base import Message, Renderer
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RLDataset, RLDatasetBuilder
from tinker_cookbook.tool_use import build_agent_tool_env

from elt_bench_rl.el_runner import AirbyteELRunner, BaseELRunner, LocalELRunner
from elt_bench_rl.grader import ELTExecutionGrader, GradeReport, RewardWeights
from elt_bench_rl.task import ELTTask
from elt_bench_rl.tools import ELTRolloutSession, ELTToolbox
from elt_bench_rl.warehouses.base import WarehouseAdapter, WarehouseConfig, create_warehouse

logger = logging.getLogger(__name__)

ELT_SYSTEM_PROMPT = """You are an expert data engineer building an end-to-end ELT (Extract, Load, Transform) pipeline.

You operate inside an isolated workspace connected to a dedicated schema in the target data warehouse.
Your goal is to:
1. Inspect `spec/config.yaml` and `spec/data_model.yaml` using `list_workspace` and `read_file`.
2. Write an extraction & loading configuration (`el_config.yaml`) and run `run_extract_load` to load ALL raw source tables into the warehouse.
3. Implement SQL transformation models under `models/<model_name>.sql` (one single SELECT/WITH query per target model defined in `spec/data_model.yaml`) and run `run_transform`.
4. Use `query_warehouse` to inspect loaded data, debug SQL errors, and verify your output tables match every column and business rule in `spec/data_model.yaml`.
5. Call `submit_pipeline` once all raw tables and transformation models are verified.

Rules:
- Never hardcode literal output values; every transformation model must compute results from the loaded source tables.
- Use execution feedback from tool outputs to fix any schema, type, NULL-handling, or aggregation errors before submitting.
"""


def build_elt_user_prompt(task: ELTTask, warehouse_type: str) -> str:
    """Build the initial user task instruction."""
    model_names = ", ".join(m.name for m in task.target_models)
    source_names = ", ".join(sorted(task.expected_source_tables.keys()))
    return (
        f"Task: {task.task_name}\n"
        f"Target warehouse dialect: {warehouse_type}\n"
        f"Logical schema: {task.logical_schema}\n"
        f"Expected raw source tables to extract & load: {source_names}\n"
        f"Target transformation models to build: {model_names}\n\n"
        f"Description:\n{task.description}\n\n"
        "Start by calling `list_workspace` and reading `spec/config.yaml` and "
        "`spec/data_model.yaml`, then configure and run EL, implement the SQL models "
        "in `models/<model_name>.sql`, verify them with `query_warehouse`, and finish "
        "by calling `submit_pipeline`."
    )


def build_elt_initial_messages(
    task: ELTTask,
    renderer: Renderer,
    toolbox: ELTToolbox,
    warehouse_type: str,
) -> list[Message]:
    """Construct tool-enabled conversation prefix + user prompt."""
    tool_specs = [t.to_spec() for t in toolbox.all_tools()]
    prefix = renderer.create_conversation_prefix_with_tools(
        tools=tool_specs,
        system_prompt=ELT_SYSTEM_PROMPT,
    )
    return prefix + [{"role": "user", "content": build_elt_user_prompt(task, warehouse_type)}]


@dataclass
class ELTRewardFn:
    """Episode-end execution-based reward function bound to one rollout session."""

    session: ELTRolloutSession
    grader: ELTExecutionGrader
    last_report: GradeReport | None = None

    async def __call__(self, history: list[Message]) -> tuple[float, dict[str, float]]:
        try:
            report = self.grader.grade(
                warehouse=self.session.warehouse,
                ns=self.session.namespace,
                models_dir=self.session.models_dir,
            )
            self.last_report = report
            metrics = report.to_metrics()
            metrics["submitted"] = float(self.session.submitted)
            metrics["el_runs"] = float(self.session.el_runs)
            metrics["transform_runs"] = float(self.session.transform_runs)
            return report.reward, metrics
        except Exception as exc:
            logger.exception("ELT grading failed for rollout %s: %s", self.session.rollout_id, exc)
            return 0.0, {"reward": 0.0, "grading_error": 1.0}


ELRunnerFactory = Callable[[ELTTask], BaseELRunner]


def default_el_runner_factory(
    airbyte_config: dict[str, Any] | None = None,
) -> ELRunnerFactory:
    """Build an EL runner factory selecting LocalELRunner or AirbyteELRunner."""

    def _make(task: ELTTask) -> BaseELRunner:
        if task.local_sources_dir is not None:
            return LocalELRunner(task.local_sources_dir)
        if airbyte_config:
            return AirbyteELRunner(**airbyte_config)
        raise ValueError(
            f"Task {task.task_name!r} has no local_sources_dir and no airbyte_config provided."
        )

    return _make


class ELTEnvGroupBuilder(EnvGroupBuilder):
    """Creates a group of isolated ELT environments for one task (GRPO/RLVR group)."""

    def __init__(
        self,
        task: ELTTask,
        warehouse_config: WarehouseConfig,
        model_name: str,
        renderer_name: str | None = None,
        group_size: int = 4,
        max_turns: int = 16,
        max_trajectory_tokens: int = 32 * 1024,
        max_generation_tokens: int | None = 4096,
        context_overflow_reward: float = -0.1,
        reward_weights: RewardWeights | None = None,
        comparison_rule: str = "typed",
        enforce_lineage: bool = True,
        el_runner_factory: ELRunnerFactory | None = None,
        keep_workspace_on_cleanup: bool = False,
        renderer_override: Renderer | None = None,
    ) -> None:
        self.task = task
        self.warehouse_config = warehouse_config
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.group_size = group_size
        self.max_turns = max_turns
        self.max_trajectory_tokens = max_trajectory_tokens
        self.max_generation_tokens = max_generation_tokens
        self.context_overflow_reward = context_overflow_reward
        self.reward_weights = reward_weights or RewardWeights()
        self.comparison_rule = comparison_rule
        self.enforce_lineage = enforce_lineage
        self.el_runner_factory = el_runner_factory or default_el_runner_factory()
        self.keep_workspace_on_cleanup = keep_workspace_on_cleanup
        self._renderer_override = renderer_override
        self._sessions: list[ELTRolloutSession] = []
        self._warehouses: list[WarehouseAdapter] = []

    def _get_renderer(self) -> Renderer:
        if self._renderer_override is not None:
            return self._renderer_override
        tokenizer = tokenizer_utils.get_tokenizer(self.model_name)
        rname = self.renderer_name or model_info.get_recommended_renderer_name(self.model_name)
        return get_renderer(rname, tokenizer)

    async def make_envs(self) -> Sequence[Env]:
        self._sessions = []
        self._warehouses = []
        renderer = self._get_renderer()
        grader = ELTExecutionGrader(
            task=self.task,
            weights=self.reward_weights,
            comparison_rule=self.comparison_rule,
            enforce_lineage=self.enforce_lineage,
        )

        envs: list[Env] = []
        for idx in range(self.group_size):
            rollout_id = f"{idx}_{uuid.uuid4().hex[:8]}"
            warehouse = create_warehouse(self.warehouse_config)
            warehouse.connect()
            ns = warehouse.create_isolated_namespace(rollout_id, self.task.logical_schema)
            workspace_dir = Path(tempfile.mkdtemp(prefix=f"elt_rl_{self.task.task_name}_{rollout_id}_"))

            session = ELTRolloutSession(
                rollout_id=rollout_id,
                task=self.task,
                workspace_dir=workspace_dir,
                warehouse=warehouse,
                namespace=ns,
                el_runner=self.el_runner_factory(self.task),
            )
            session.initialize_workspace()
            self._sessions.append(session)
            self._warehouses.append(warehouse)

            toolbox = ELTToolbox(session)
            reward_fn = ELTRewardFn(session=session, grader=grader)
            env = build_agent_tool_env(
                renderer=renderer,
                tools=toolbox.all_tools(),
                initial_messages=build_elt_initial_messages(
                    self.task, renderer, toolbox, warehouse.warehouse_type
                ),
                reward_fn=reward_fn,
                max_turns=self.max_turns,
                max_trajectory_tokens=self.max_trajectory_tokens,
                max_generation_tokens=self.max_generation_tokens,
                context_overflow_reward=self.context_overflow_reward,
            )
            env.message_env.tool_execution = "sequential"
            envs.append(env)
        return envs

    async def cleanup(self) -> None:
        for session in self._sessions:
            try:
                session.warehouse.drop_namespace(session.namespace)
            except Exception as exc:
                logger.warning("Failed to drop namespace %s: %s", session.namespace.schema, exc)
            if not self.keep_workspace_on_cleanup and session.workspace_dir.exists():
                shutil.rmtree(session.workspace_dir, ignore_errors=True)
        for wh in self._warehouses:
            try:
                wh.close()
            except Exception as exc:
                logger.warning("Failed to close warehouse connection: %s", exc)
        self._sessions.clear()
        self._warehouses.clear()

    def logging_tags(self) -> list[str]:
        return ["elt_bench", self.warehouse_config.warehouse_type, self.task.task_name]


class ELTDataset(RLDataset):
    """Batched RLDataset yielding ELTEnvGroupBuilders."""

    def __init__(
        self,
        env_group_builders: list[ELTEnvGroupBuilder],
        batch_size: int,
    ) -> None:
        self.env_group_builders = env_group_builders
        self.batch_size = max(1, batch_size)

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        n = len(self.env_group_builders)
        start = (index * self.batch_size) % n
        out: list[EnvGroupBuilder] = []
        for offset in range(self.batch_size):
            out.append(self.env_group_builders[(start + offset) % n])
        return out

    def __len__(self) -> int:
        return max(1, (len(self.env_group_builders) + self.batch_size - 1) // self.batch_size)


@chz.chz
class ELTDatasetBuilder(RLDatasetBuilder):
    """chz-compatible RLDatasetBuilder consumed by ``tinker_cookbook.rl.train.main``."""

    tasks: list[ELTTask]
    warehouse_config: WarehouseConfig
    model_name: str
    renderer_name: str | None = None
    batch_size: int = 1
    group_size: int = 4
    max_turns: int = 16
    max_trajectory_tokens: int = 32 * 1024
    max_generation_tokens: int | None = 4096
    context_overflow_reward: float = -0.1
    comparison_rule: str = "typed"
    enforce_lineage: bool = True
    airbyte_config: dict[str, Any] | None = None

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        runner_factory = default_el_runner_factory(self.airbyte_config)
        builders = [
            ELTEnvGroupBuilder(
                task=task,
                warehouse_config=self.warehouse_config,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                group_size=self.group_size,
                max_turns=self.max_turns,
                max_trajectory_tokens=self.max_trajectory_tokens,
                max_generation_tokens=self.max_generation_tokens,
                context_overflow_reward=self.context_overflow_reward,
                comparison_rule=self.comparison_rule,
                enforce_lineage=self.enforce_lineage,
                el_runner_factory=runner_factory,
            )
            for task in self.tasks
        ]
        dataset = ELTDataset(builders, batch_size=self.batch_size)
        return dataset, None
