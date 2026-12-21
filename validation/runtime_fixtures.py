# SPDX-License-Identifier: Apache-2.0
"""Minimal upstream settings shared by worker and frontend unit tests."""

from types import SimpleNamespace

from vllm.config import CompilationMode


def config(tp=1, dp=1, replica=0, **parallel):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
        scheduler_config=SimpleNamespace(scheduler_cls=None, async_scheduling=False),
        parallel_config=SimpleNamespace(
            **{
                "distributed_executor_backend": "mp",
                "data_parallel_backend": "mp",
                "tensor_parallel_size": tp,
                "pipeline_parallel_size": 1,
                "data_parallel_size": dp,
                "data_parallel_size_local": dp,
                "local_engines_only": False,
                "data_parallel_index": replica,
                "decode_context_parallel_size": 1,
                "prefill_context_parallel_size": 1,
                "enable_fault_tolerance": False,
                "enable_elastic_ep": False,
                **parallel,
            }
        ),
        device_config=SimpleNamespace(device_type="cpu"),
        model_config=SimpleNamespace(get_hidden_size=lambda: 3),
        speculative_config=None,
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        lora_config=None,
    )
