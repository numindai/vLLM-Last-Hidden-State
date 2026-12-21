# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Idempotent post-load activation on every worker."""

from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank

from .compat import install_capture, require_supported_vllm
from .connector import LastHiddenStateConnector


class LastHiddenStateWorker:
    def last_hidden_state_initialize(self) -> dict[str, int]:
        require_supported_vllm()
        connector = get_kv_transfer_group()
        if not isinstance(connector, LastHiddenStateConnector):
            raise ValueError("LastHiddenStateConnector must be configured")
        rank = get_tensor_model_parallel_rank()
        install_capture(self, connector, rank)
        return {
            "replica": connector.replica,
            "rank": rank,
            "hidden_size": connector.hidden_size,
        }
