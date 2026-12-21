# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Return each replica's captures with its normal sampling output."""

from dataclasses import dataclass
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from . import FLAG, HANDLE, RESULT
from .capture import Capture, Prompt
from .compat import validate_runtime


@dataclass
class VectorMetadata(KVConnectorMetadata):
    pass


@dataclass
class StepResults(KVConnectorWorkerMetadata):
    replica: int
    captures: dict[str, Capture]
    duplicate: bool = False

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "StepResults":
        # Only TP rank zero may contribute any rows, even for disjoint requests.
        self.duplicate = True
        return self


@dataclass(slots=True)
class Completion:
    prompt: Prompt
    payload: dict[str, Any]


class LastHiddenStateConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        validate_runtime(vllm_config)
        self.hidden_size = vllm_config.model_config.get_hidden_size()
        self.replica = vllm_config.parallel_config.data_parallel_index
        self.captures: dict[str, Capture] | None = None
        self._completions: dict[str, Completion] = {}

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def start_load_kv(self, *args, **kwargs):
        pass

    def wait_for_layer_load(self, *args, **kwargs):
        pass

    def save_kv_layer(self, *args, **kwargs):
        pass

    def wait_for_save(self):
        pass

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output) -> VectorMetadata:
        return VectorMetadata()

    def build_connector_worker_meta(self) -> StepResults | None:
        captures, self.captures = self.captures, None
        return StepResults(self.replica, captures) if captures else None

    def request_finished(self, request: Request, block_ids):
        params = request.kv_transfer_params
        if not params or params.get(FLAG) is not True or not params.get(HANDLE):
            return False, None
        if request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            return False, None

        # In 0.35 the scheduler builds EngineCoreOutput first, then invokes
        # update_connector_output in the same call before serialization. M-RoPE
        # can shallow-copy the outer dict, so retain only the nested payload.
        prompt = Prompt(params[HANDLE], request.num_prompt_tokens - 1)
        completion = Completion(prompt, {})
        self._completions[request.request_id] = completion
        return False, {HANDLE: prompt.handle, RESULT: completion.payload}

    def request_finished_all_groups(self, request: Request, block_ids):
        return self.request_finished(request, block_ids)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if not self._completions:
            return
        step = connector_output.kv_connector_worker_meta
        for req_id, completion in self._completions.items():
            payload = completion.payload
            if not isinstance(step, StepResults):
                payload["error"] = "Missing capture metadata"
            elif step.duplicate:
                payload["error"] = "Multiple tensor ranks returned captures"
            elif step.replica != self.replica:
                payload["error"] = "Capture came from the wrong replica"
            elif (capture := step.captures.get(req_id)) is None:
                payload["error"] = "Missing final prompt capture"
            elif capture.prompt != completion.prompt:
                payload["error"] = "Capture identity or prompt position mismatch"
            elif capture.error:
                payload["error"] = capture.error
            else:
                payload["data"] = capture.data
        # Aborted and stale steps have no completion. Never cache their rows.
        self._completions.clear()
