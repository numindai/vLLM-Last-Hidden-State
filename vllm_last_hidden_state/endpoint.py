# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate opt-in chat requests and unwrap their inline completion metadata."""

import math
import struct
from http import HTTPStatus
from typing import TYPE_CHECKING
from uuid import uuid4

from . import FLAG, HANDLE, RESULT
from .compat import initialize_workers, require_supported_vllm

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat


def decode_vector(params: dict | None, handle: str, hidden_size: int) -> list[float]:
    if not params or params.get(HANDLE) != handle:
        raise ValueError("Missing or mismatched extraction handle")
    payload = params.get(RESULT)
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Missing final prompt capture")
    if "error" in payload:
        raise ValueError(payload["error"])
    data = payload.get("data")
    if not isinstance(data, bytes) or len(data) != 4 * hidden_size:
        raise ValueError("Invalid hidden-state payload")
    vector = list(struct.unpack(f"<{hidden_size}f", data))
    if not all(map(math.isfinite, vector)):
        raise ValueError("Non-finite hidden-state vector")
    return vector


class ChatWithLastHiddenState:
    def __init__(self, original: "OpenAIServingChat", hidden_size: int):
        self.original = original
        self.hidden_size = hidden_size

    def __getattr__(self, name):
        return getattr(self.original, name)

    async def create_chat_completion(
        self, request: "ChatCompletionRequest", raw_request=None
    ):
        params = request.kv_transfer_params or {}
        if params.get(FLAG, False) is False:
            return await self.original.create_chat_completion(request, raw_request)
        if params[FLAG] is not True:
            return self.original.create_error_response(f"{FLAG} must be a boolean")
        limit = (
            request.max_completion_tokens
            if request.max_completion_tokens is not None
            else request.max_tokens
        )
        if (
            request.stream
            or request.n not in (None, 1)
            or limit != 1
            or request.use_beam_search
        ):
            return self.original.create_error_response(
                "Hidden-state extraction requires stream=false, n=1, no beam search, "
                "and max_tokens=1 (or max_completion_tokens=1)"
            )

        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionResponse,
        )

        handle = uuid4().hex
        request = request.model_copy(
            update={"kv_transfer_params": {**params, HANDLE: handle}}
        )
        response = await self.original.create_chat_completion(request, raw_request)
        if not isinstance(response, ChatCompletionResponse):
            return response
        try:
            vector = decode_vector(
                response.kv_transfer_params, handle, self.hidden_size
            )
        except ValueError as exc:
            return self.original.create_error_response(
                f"Hidden-state extraction failed: {exc}",
                err_type="InternalServerError",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        response.kv_transfer_params = {"last_hidden_state": vector}
        return response


class LastHiddenStatePlugin:
    name = "last_hidden_state"
    required_tasks = ("generate",)

    def attach_router(self, app):
        pass

    async def init_state(self, engine_client, state, args):
        require_supported_vllm()
        if engine_client is None or state.openai_serving_chat is None:
            raise ValueError("Last hidden state requires a chat generation server")
        if isinstance(state.openai_serving_chat, ChatWithLastHiddenState):
            return
        size = await initialize_workers(engine_client)
        state.openai_serving_chat = ChatWithLastHiddenState(
            state.openai_serving_chat, size
        )
