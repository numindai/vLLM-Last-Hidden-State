# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual vLLM utility fan-out and the inline chat boundary."""

import asyncio
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from runtime_fixtures import config
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.v1.engine.core_client import AsyncMPClient, DPLBAsyncMPClient

from vllm_last_hidden_state import FLAG, HANDLE, RESULT
from vllm_last_hidden_state.compat import initialize_workers
from vllm_last_hidden_state.endpoint import (
    ChatWithLastHiddenState,
    LastHiddenStatePlugin,
)


def client(call, tp=1, dp=2, first=0, local=None):
    """Use upstream utility implementations with only the ZMQ boundary replaced."""
    core = SimpleNamespace(
        core_engines=range(first, first + (local or dp)), _call_utility_async=call
    )
    core.call_utility_all_async = AsyncMPClient.call_utility_all_async.__get__(core)
    core.call_utility_async = DPLBAsyncMPClient.call_utility_async.__get__(core)
    core.collective_rpc_async = AsyncMPClient.collective_rpc_async.__get__(core)
    settings = config(
        tp,
        dp,
        first,
        data_parallel_size_local=local or dp,
        local_engines_only=local is not None,
    )
    return SimpleNamespace(engine_core=core, vllm_config=settings)


@pytest.mark.asyncio
async def test_old_destructive_collective_loses_nonprimary_result():
    stores = [{}, {"h": [1.0, 2.0, 3.0]}]

    async def take(method, operation, timeout, args, kwargs, *, engine):
        assert (method, operation) == ("collective_rpc", "last_hidden_state_take")
        return [stores[engine].pop(args[0], None)]

    core = client(take).engine_core
    assert await core.collective_rpc_async("last_hidden_state_take", args=("h",)) == [
        None
    ]
    assert stores == [{}, {}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tp,dp,first,local",
    [
        (1, 1, 0, None),
        (2, 1, 0, None),
        (1, 2, 0, None),
        (2, 2, 0, None),
        (2, 4, 3, 1),
        (2, 4, 2, 2),
    ],
)
async def test_all_managed_engines_initialize_once_per_frontend(tp, dp, first, local):
    calls = []

    async def initialize(method, operation, timeout, args, kwargs, *, engine):
        assert (method, operation) == ("collective_rpc", "last_hidden_state_initialize")
        calls.append(engine)
        return [
            {"replica": engine, "rank": rank, "hidden_size": 3} for rank in range(tp)
        ]

    engine = client(initialize, tp, dp, first, local)
    for _ in range(2):
        state = SimpleNamespace(openai_serving_chat=object())
        plugin = LastHiddenStatePlugin()
        await plugin.init_state(engine, state, None)
        wrapped = state.openai_serving_chat
        await plugin.init_state(engine, state, None)
        assert state.openai_serving_chat is wrapped
    assert calls == list(engine.engine_core.core_engines) * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["missing", "duplicate", "size", "replica", "exception", "timeout"]
)
async def test_nonprimary_initialization_failure_is_visible(failure):
    async def initialize(*args, engine):
        workers = [{"replica": engine, "rank": i, "hidden_size": 3} for i in range(2)]
        if engine:
            if failure == "missing":
                return workers[:1]
            if failure == "duplicate":
                return [workers[0], workers[0]]
            if failure == "exception":
                raise RuntimeError("worker died")
            if failure == "timeout":
                raise TimeoutError
            workers[1]["hidden_size" if failure == "size" else "replica"] = 99
        return workers

    with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError):
        await initialize_workers(client(initialize, 2))


def request(text="0", **options):
    return ChatCompletionRequest(
        model="test",
        messages=[{"role": "user", "content": text}],
        **{
            "max_tokens": 1,
            "kv_transfer_params": {FLAG: True, HANDLE: "client-value"},
            "request_id": "reused",
            **options,
        },
    )


def response(handle, value):
    params = {HANDLE: handle, RESULT: {"data": struct.pack("<3f", value, 2, 3)}}
    return ChatCompletionResponse.model_construct(kv_transfer_params=params)


@pytest.mark.asyncio
async def test_concurrent_reused_ids_out_of_order_and_no_retrieval_rpc():
    handles = set()
    release = asyncio.Event()
    order = []

    async def generate(req, raw):
        handle = req.kv_transfer_params[HANDLE]
        handles.add(handle)
        value = int(req.messages[0]["content"])
        if value == 0:
            await release.wait()
        else:
            release.set()
        order.append(value)
        return response(handle, value)

    handler = ChatWithLastHiddenState(
        SimpleNamespace(create_chat_completion=generate), 3
    )
    results = await asyncio.gather(
        *[
            handler.create_chat_completion(
                request(str(i), max_tokens=4, max_completion_tokens=1)
            )
            for i in (0, 1)
        ]
    )
    assert order == [1, 0]
    assert len(handles) == 2 and "client-value" not in handles
    assert [r.kv_transfer_params for r in results] == [
        {"last_hidden_state": [i, 2, 3]} for i in (0, 1)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("captured", [False, True])
async def test_cancellation_does_not_require_cleanup_rpc(captured):
    started = asyncio.Event()

    async def generate(req, raw):
        result = response(req.kv_transfer_params[HANDLE], 1) if captured else None
        started.set()
        await asyncio.Event().wait()
        return result

    original = SimpleNamespace(create_chat_completion=generate)
    handler = ChatWithLastHiddenState(original, 3)
    task = asyncio.create_task(handler.create_chat_completion(request()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    original.create_chat_completion = AsyncMock(
        side_effect=lambda req, raw: response(req.kv_transfer_params[HANDLE], 5)
    )
    result = await handler.create_chat_completion(request())
    assert result.kv_transfer_params == {"last_hidden_state": [5.0, 2.0, 3.0]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"max_completion_tokens": 2},
        {"stream": True},
        {"n": 2},
        {"n": 0},
        {"max_tokens": None},
        {"use_beam_search": True},
        {"kv_transfer_params": {FLAG: "true"}},
        {"kv_transfer_params": {FLAG: 0}},
    ],
)
async def test_bad_options_rejected_before_delegation(options):
    original = SimpleNamespace(
        create_chat_completion=AsyncMock(),
        create_error_response=Mock(return_value="400"),
    )
    assert (
        await ChatWithLastHiddenState(original, 3).create_chat_completion(
            request(**options)
        )
        == "400"
    )
    original.create_chat_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_ordinary_stream_and_upstream_errors_are_returned_unchanged():
    original = SimpleNamespace(create_chat_completion=AsyncMock(return_value=object()))
    for params in [None, {FLAG: False}, {FLAG: True}]:
        req = request(kv_transfer_params=params, stream=not (params or {}).get(FLAG))
        result = await ChatWithLastHiddenState(original, 3).create_chat_completion(req)
        assert result is original.create_chat_completion.return_value
        if req.stream:
            assert original.create_chat_completion.await_args.args[0] is req


@pytest.mark.asyncio
async def test_missing_or_unmatched_handle_is_a_server_error():
    original = SimpleNamespace(
        create_chat_completion=AsyncMock(return_value=response("wrong", 1)),
        create_error_response=Mock(),
    )
    await ChatWithLastHiddenState(original, 3).create_chat_completion(request())
    assert original.create_error_response.call_args.kwargs["status_code"] == 500


@pytest.mark.asyncio
async def test_frontend_deadline_cancels_pending_startup_calls(monkeypatch):
    from vllm_last_hidden_state import compat

    pending = set()
    cancelled = set()

    async def hang(*args, engine):
        pending.add(engine)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.add(engine)

    def deadline(seconds):
        assert seconds == 120
        return asyncio.timeout(0.01)

    monkeypatch.setattr(compat, "asyncio", SimpleNamespace(timeout=deadline))
    with pytest.raises(TimeoutError):
        await initialize_workers(client(hang))
    assert pending == cancelled == {0, 1}
