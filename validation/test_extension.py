# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real scheduler messages, TP aggregation and engine codec with a fake forward."""

import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from runtime_fixtures import config
from vllm.config import CompilationMode
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.engine import EngineCoreOutput
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

from vllm_last_hidden_state import FLAG, HANDLE, RESULT
from vllm_last_hidden_state.capture import Capture, Prompt
from vllm_last_hidden_state.compat import CaptureAdapter
from vllm_last_hidden_state.connector import LastHiddenStateConnector, StepResults
from vllm_last_hidden_state.endpoint import decode_vector


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("quantization", [None, "compressed-tensors", "awq", "gptq"])
@pytest.mark.parametrize("method", [None, "mtp", "eagle3"])
def test_precision_belongs_to_upstream(dtype, quantization, method):
    settings = config()
    settings.model_config.dtype = dtype
    settings.model_config.quantization = quantization
    settings.speculative_config = SimpleNamespace(method=method) if method else None
    if method == "eagle3":
        with pytest.raises(ValueError, match="MTP speculative decoding only"):
            LastHiddenStateConnector(settings, KVConnectorRole.WORKER, None)
    else:
        connector = LastHiddenStateConnector(settings, KVConnectorRole.WORKER, None)
        assert connector.hidden_size == 3


@pytest.mark.parametrize(
    "option",
    [
        {"distributed_executor_backend": "ray"},
        {"data_parallel_backend": "ray"},
        {"decode_context_parallel_size": 2},
        {"prefill_context_parallel_size": 2},
        {"pipeline_parallel_size": 2},
        {"enable_elastic_ep": True},
        {"enable_fault_tolerance": True},
    ],
)
def test_unsupported_parallel_modes(option):
    with pytest.raises(ValueError):
        LastHiddenStateConnector(config(**option), KVConnectorRole.SCHEDULER, None)


def finished(
    req_id="a", handle="ha", length=3, status=RequestStatus.FINISHED_LENGTH_CAPPED
):
    return SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=length,
        status=status,
        kv_transfer_params={FLAG: True, HANDLE: handle} if handle else None,
    )


def scheduler(replica=0):
    return LastHiddenStateConnector(
        config(replica=replica), KVConnectorRole.SCHEDULER, None
    )


@pytest.fixture
def execute():
    runner = SimpleNamespace(execute_model_state=None)
    connector = LastHiddenStateConnector(config(), KVConnectorRole.WORKER, None)

    def forward(schedule, intermediate_tensors, dummy_run, *, batch, states):
        if states is None:
            return "no forward"
        runner.execute_model_state = SimpleNamespace(
            input_batch=batch, hidden_states=states
        )

    runner.execute_model = forward
    adapter = CaptureAdapter(runner, connector)

    def run(
        ids=(),
        computed=(),
        starts=(0,),
        *,
        new=(),
        finished=(),
        preempted=(),
        states=None,
        dummy=False,
    ):
        batch = SimpleNamespace(
            req_ids=list(ids),
            num_computed_tokens_np=np.array(computed),
            query_start_loc_np=np.array(starts),
            idx_mapping_np=np.arange(len(ids))[::-1] + 5,
        )
        schedule = SchedulerOutput.make_empty()
        schedule.scheduled_new_reqs = [
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=tokens,
                mm_features=[],
                sampling_params=SamplingParams(
                    max_tokens=1,
                    extra_args={"kv_transfer_params": {FLAG: True, HANDLE: handle}}
                    if handle
                    else {},
                ),
                pooling_params=None,
                block_ids=([],),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=tokens,
            )
            for req_id, tokens, handle in new
        ]
        schedule.num_scheduled_tokens = dict(
            zip(ids, np.diff(starts).tolist(), strict=True)
        )
        schedule.total_num_scheduled_tokens = starts[-1]
        schedule.finished_req_ids = set(finished)
        schedule.preempted_req_ids = set(preempted)
        adapter(schedule, dummy_run=dummy, batch=batch, states=states)
        result = connector.build_connector_worker_meta()
        assert connector.build_connector_worker_meta() is None
        return result

    return adapter, run


def complete(request, *steps, replica=0):
    """Match Scheduler.update_from_output order including M-RoPE's shallow copy."""
    connector = scheduler(replica)
    delay, params = connector.request_finished_all_groups(request, ([1], [2]))
    assert not delay
    output = EngineCoreOutput(
        request_id=request.request_id,
        new_token_ids=[8],
        kv_transfer_params={**params, "mrope_position_delta": 12},
    )
    workers = [
        ModelRunnerOutput(
            req_ids=[request.request_id],
            kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=step),
        )
        for step in steps
    ]
    aggregated = KVOutputAggregator(len(workers)).aggregate(workers)
    connector.update_connector_output(aggregated.kv_connector_output)
    assert not connector._completions
    wire = MsgpackEncoder().encode(output)
    decoded = MsgpackDecoder(EngineCoreOutput).decode(wire)
    return decode_vector(
        decoded.kv_transfer_params, request.kv_transfer_params[HANDLE], 3
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mixed_batch_offsets_padding_and_ownership_before_drafting(execute, dtype):
    adapter, run = execute
    states = torch.arange(24, dtype=dtype).reshape(8, 3)
    step = run(
        ["b", "a", "c"],
        [0, 2, 0],
        [0, 2, 3, 4],
        new=[("a", [10, 11, 12], "ha"), ("b", [20, 21], "hb"), ("c", [30], None)],
        states=states,
    )
    states.fill_(99)
    assert set(step.captures) == {"a", "b"}
    assert not adapter.prompts
    assert run(["a", "b"], [3, 2], [0, 3, 6], states=states) is None
    assert complete(finished(), step, None) == [6.0, 7.0, 8.0]
    assert complete(finished("b", "hb", 2), step, None) == [3.0, 4.0, 5.0]


def test_chunks_preemption_and_reused_ids(execute):
    adapter, run = execute
    new = [("a", [10, 11, 12], "ha")]
    assert run(["a"], [0], [0, 2], new=new, states=torch.ones(2, 3)) is None
    assert adapter.prompts == {"a": Prompt("ha", 2)}
    run(preempted=["a"])
    assert not adapter.prompts
    old = run(["a"], [2], [0, 1], new=new, states=torch.ones(1, 3))
    # A stale async step can be discarded after it has already captured.
    run(preempted=["a"])
    step = run(["a"], [2], [0, 1], new=new, states=torch.full((1, 3), 3.0))
    assert complete(finished(), step) == [3.0] * 3
    with pytest.raises(ValueError, match="identity"):
        complete(finished(handle="new"), old)
    assert (
        run(
            ["a"],
            [0],
            [0, 1],
            new=[("a", [10], None)],
            finished=["a"],
            states=torch.ones(1, 3),
        )
        is None
    )


def test_dummy_and_no_forward_steps_cannot_reuse_state(execute):
    adapter, run = execute
    run(["a"], [0], [0, 1], new=[("a", [10, 11], "ha")], states=torch.ones(1, 3))
    assert (
        run(
            ["a"],
            [1],
            [0, 1],
            dummy=True,
            finished=["a"],
            states=torch.full((1, 3), 99.0),
        )
        is None
    )
    assert run(["a"], [1], [0, 1]) is None
    assert set(adapter.prompts) == {"a"}
    run(finished=["a"])
    assert not adapter.prompts


def test_ordinary_and_aborted_requests_leave_no_payload(execute):
    adapter, run = execute
    connector = scheduler()
    for request in [
        finished(handle=None),
        finished(status=RequestStatus.FINISHED_ABORTED),
    ]:
        assert connector.request_finished(request, []) == (False, None)
    assert (
        not connector.requires_kv_delivery and not connector.has_pending_block_frees()
    )
    transfers = connector.get_transfer_results({"a"})
    assert not (
        transfers.finished_sending
        or transfers.finished_recving
        or transfers.failed_recving
    )
    assert not connector.register_finished_partial_tail(finished(), ([1],), [(0, 1, 2)])
    for i in range(1100):
        step = run(
            ["a"], [0], [0, 1], new=[("a", [1], str(i))], states=torch.ones(1, 3)
        )
        connector.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=step)
        )
        assert not connector._completions and not adapter.prompts


@pytest.mark.parametrize(
    ("states", "starts", "error"),
    [
        (torch.ones(1, 4), [0, 1], "shape"),
        (torch.ones(1, 3), [0, 2], "span"),
        (torch.full((1, 3), float("nan")), [0, 1], "finite"),
    ],
)
def test_invalid_capture_is_an_explicit_failure(execute, states, starts, error):
    _, run = execute
    step = run(["a"], [2], starts, new=[("a", [10, 11, 12], "ha")], states=states)
    with pytest.raises(ValueError, match=error):
        complete(finished(), step)


def test_missing_duplicate_inconsistent_and_failed_results():
    row = Capture(Prompt("ha", 2), struct.pack("<3f", 1, 2, 3))
    step = StepResults(0, {"a": row})
    for steps, error in [
        ([None, None], "Missing capture metadata"),
        ([StepResults(0, {})], "Missing final"),
        ([StepResults(1, {"a": row})], "wrong replica"),
        ([StepResults(0, {"a": Capture(Prompt("ha", 1))})], "position mismatch"),
        (
            [StepResults(0, {"a": Capture(row.prompt, error="worker failure")})],
            "worker failure",
        ),
        ([step, step], "Multiple tensor ranks"),
    ]:
        with pytest.raises(ValueError, match=error):
            complete(finished(), *steps)
    with pytest.raises(ValueError, match="payload"):
        decode_vector({HANDLE: "ha", RESULT: {"data": b"x"}}, "ha", 3)


@pytest.mark.parametrize("setting", ["role", "scheduler", "lora", "device", "compiler"])
def test_unsupported_runtime_contracts(setting):
    settings = config()
    if setting == "role":
        settings.kv_transfer_config.kv_role = "kv_consumer"
    elif setting == "scheduler":
        settings.scheduler_config = SimpleNamespace(
            scheduler_cls="custom", get_scheduler_cls=lambda: object
        )
    elif setting == "lora":
        settings.lora_config = object()
    elif setting == "device":
        settings.device_config.device_type = "xpu"
    else:
        settings.compilation_config.mode = CompilationMode.STOCK_TORCH_COMPILE
    with pytest.raises(ValueError):
        LastHiddenStateConnector(settings, KVConnectorRole.SCHEDULER, None)


def test_replica_local_completions_are_isolated_and_drained_per_step():
    replicas = [scheduler(i) for i in range(2)]
    outputs = {}
    for i, connector in enumerate(replicas):
        for req_id in ("a", "b"):
            handle = f"{i}-{req_id}"
            _, params = connector.request_finished(finished(req_id, handle), [])
            outputs[handle] = params
    for i in (1, 0):
        handle = f"{i}-a"
        data = struct.pack("<3f", i, 2, 3)
        step = StepResults(i, {"a": Capture(Prompt(handle, 2), data)})
        replicas[i].update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=step)
        )
        assert not replicas[i]._completions
        assert decode_vector(outputs[handle], handle, 3) == [i, 2, 3]
        with pytest.raises(ValueError, match="Missing final"):
            decode_vector(outputs[f"{i}-b"], f"{i}-b", 3)
        if i == 1:
            assert outputs["0-a"][RESULT] == {}
