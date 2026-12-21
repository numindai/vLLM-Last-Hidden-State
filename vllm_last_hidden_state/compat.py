# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM 0.35.0 assumptions; audit this module when changing the upstream pin."""

import asyncio
from argparse import Namespace
from importlib import metadata
from typing import TYPE_CHECKING

from packaging.version import InvalidVersion, Version

from . import FLAG, HANDLE
from .capture import Prompt, capture_rows

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

    from .connector import LastHiddenStateConnector

SUPPORTED_VLLM_VERSION = "0.35.0"


def require_supported_vllm() -> str:
    """Check installation metadata without importing vLLM or initializing devices."""
    try:
        installed = metadata.version("vllm")
    except metadata.PackageNotFoundError:
        raise RuntimeError(
            f"vLLM is not installed. Install vLLM {SUPPORTED_VLLM_VERSION} "
            "for your hardware in this Python environment before using "
            "vllm-last-hidden-state."
        ) from None
    try:
        # Local hardware suffixes (e.g. +cpu) are allowed; dev/rc/post releases
        # are different upstream versions and must be validated separately.
        supported = Version(installed).public == SUPPORTED_VLLM_VERSION
    except InvalidVersion:
        supported = False
    if not supported:
        raise RuntimeError(
            f"Unsupported vLLM version {installed!r}; vllm-last-hidden-state "
            f"requires {SUPPORTED_VLLM_VERSION} (hardware suffixes are allowed). "
            "Install the matching vLLM build for your hardware in this Python "
            "environment. Checking out the submodule does not update the installation."
        )
    return installed


def parse_serve_settings(arguments: list[str]) -> Namespace:
    """Let upstream resolve CLI aliases, dotted JSON and YAML precedence."""
    from vllm.entrypoints.cli.serve import ServeSubcommand
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = FlexibleArgumentParser(prog="vllm")
    ServeSubcommand().subparser_init(parser.add_subparsers())
    return parser.parse_args(["serve", *arguments])


def default_plugin_names() -> list[str]:
    """Preserve upstream's default non-endpoint plugin selection when unset."""
    groups = (
        "vllm.general_plugins",
        "vllm.io_processor_plugins",
        "vllm.platform_plugins",
        "vllm.stat_logger_plugins",
    )
    return [ep.name for group in groups for ep in metadata.entry_points(group=group)]


def validate_runtime(config: "VllmConfig") -> None:
    from vllm.config import CompilationMode

    if (
        config.kv_transfer_config is None
        or config.kv_transfer_config.kv_role != "kv_producer"
    ):
        raise ValueError("Last hidden state requires the kv_producer connector role")
    if config.scheduler_config.scheduler_cls is not None:
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler
        from vllm.v1.core.sched.scheduler import Scheduler

        if config.scheduler_config.get_scheduler_cls() not in (
            Scheduler,
            AsyncScheduler,
        ):
            raise ValueError("Custom schedulers may change connector callback ordering")
    parallel = config.parallel_config
    if (
        parallel.distributed_executor_backend != "mp"
        or parallel.data_parallel_backend != "mp"
    ):
        raise ValueError("Last hidden state requires multiprocessing (mp) executors")
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
    ):
        raise ValueError("Pipeline and context parallelism are unsupported")
    if parallel.enable_elastic_ep or parallel.enable_fault_tolerance:
        raise ValueError(
            "Elastic parallelism and fault-tolerant replay are unsupported"
        )
    if config.device_config.device_type not in ("cpu", "cuda"):
        raise ValueError("Last hidden state supports CPU or CUDA workers")
    if config.speculative_config and config.speculative_config.method != "mtp":
        raise ValueError("Last hidden state supports MTP speculative decoding only")
    if config.compilation_config.mode not in (
        CompilationMode.NONE,
        CompilationMode.DYNAMO_TRACE_ONCE,
        CompilationMode.VLLM_COMPILE,
    ):
        raise ValueError("Unsupported compilation mode for last hidden state")
    if config.lora_config is not None:
        raise ValueError("Last hidden state does not support LoRA")


async def initialize_workers(engine: "AsyncLLM") -> int:
    """Check all workers once per frontend, including non-primary DP replicas."""
    from vllm.logger import init_logger

    config = engine.vllm_config
    validate_runtime(config)
    parallel = config.parallel_config
    size = config.model_config.get_hidden_size()
    core = engine.engine_core
    # DPLBAsyncMPClient.call_utility_async returns only the first engine's reply.
    # This is the only utility call we need. No request ever retrieves by RPC.
    async with asyncio.timeout(120):
        replies = await core.call_utility_all_async(
            "collective_rpc", "last_hidden_state_initialize", None, (), {}
        )
    count = (
        parallel.data_parallel_size_local
        if parallel.local_engines_only
        else parallel.data_parallel_size
    )
    first = parallel.data_parallel_index
    if len(replies) != count or not count:
        raise RuntimeError("Missing data-parallel engine initialization")
    for replica, workers in enumerate(replies, first):
        expected = [
            {"replica": replica, "rank": rank, "hidden_size": size}
            for rank in range(parallel.tensor_parallel_size)
        ]
        if workers != expected:
            raise RuntimeError(
                f"Inconsistent worker initialization on replica {replica}"
            )
    init_logger("vllm.last_hidden_state").info(
        "Last hidden state ready: replicas=%d first=%d tp=%d async_scheduling=%s",
        count,
        first,
        parallel.tensor_parallel_size,
        config.scheduler_config.async_scheduling,
    )
    return size


class CaptureAdapter:
    """Wrap one target runner on the owner rank, outside compiled forward."""

    def __init__(self, runner: "GPUModelRunner", connector: "LastHiddenStateConnector"):
        self.runner = runner
        self.connector = connector
        self.original = runner.execute_model
        self.prompts: dict[str, Prompt] = {}

    def _track(self, schedule: "SchedulerOutput") -> None:
        if self.prompts:
            for req_id in schedule.finished_req_ids:
                self.prompts.pop(req_id, None)
            for req_id in schedule.preempted_req_ids or ():
                self.prompts.pop(req_id, None)
        # Resumptions arrive as new requests, possibly with the same ID.
        for request in schedule.scheduled_new_reqs:
            self.prompts.pop(request.req_id, None)
            sampling = request.sampling_params
            if not sampling or sampling.max_tokens != 1 or not sampling.extra_args:
                continue
            params = sampling.extra_args.get("kv_transfer_params")
            if (
                params
                and params.get(FLAG) is True
                and params.get(HANDLE)
                and request.prompt_token_ids
            ):
                self.prompts[request.req_id] = Prompt(
                    params[HANDLE], len(request.prompt_token_ids) - 1
                )

    def __call__(
        self,
        scheduler_output: "SchedulerOutput",
        intermediate_tensors=None,
        dummy_run=False,
        *args,
        **kwargs,
    ):
        if not dummy_run:
            self.connector.captures = None
            self._track(scheduler_output)
        previous = self.runner.execute_model_state
        output = self.original(
            scheduler_output, intermediate_tensors, dummy_run, *args, **kwargs
        )
        state = self.runner.execute_model_state
        if (
            self.prompts
            and not dummy_run
            and scheduler_output.total_num_scheduled_tokens
            and output is None
            and state is not None
            and state is not previous
        ):
            captures = capture_rows(
                self.prompts,
                state.input_batch,
                state.hidden_states,
                self.connector.hidden_size,
            )
            if captures:
                self.connector.captures = captures
                for req_id in captures:
                    del self.prompts[req_id]
        return output


def install_capture(
    worker: "Worker", connector: "LastHiddenStateConnector", rank: int
) -> None:
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
    from vllm.v1.worker.cpu.model_runner import CPUModelRunner
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    model = worker.get_model()
    language_model = getattr(model, "language_model", model)
    if not isinstance(getattr(language_model, "model", None), Qwen3_5Model):
        raise ValueError("Only Qwen3.5 is currently supported")
    runner = worker.model_runner
    if type(runner) not in (CPUModelRunner, GPUModelRunner):
        raise ValueError(
            "Last hidden state requires a supported CPU or GPU model runner"
        )
    if rank == 0 and not isinstance(runner.execute_model, CaptureAdapter):
        runner.execute_model = CaptureAdapter(runner, connector)
