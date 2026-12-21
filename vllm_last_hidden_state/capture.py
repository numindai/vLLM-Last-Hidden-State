# SPDX-License-Identifier: Apache-2.0
"""Copy only completed prompt rows from one packed target forward."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True, slots=True)
class Prompt:
    handle: str
    position: int


@dataclass(frozen=True, slots=True)
class Capture:
    prompt: Prompt
    data: bytes | None = None
    error: str | None = None


def capture_rows(
    prompts: dict[str, Prompt],
    batch: "InputBatch",
    states: "Tensor",
    hidden_size: int,
) -> dict[str, Capture]:
    """Batch offsets are in execution order, independent of request-state slots."""
    import torch

    results = {}
    for i, req_id in enumerate(batch.req_ids):
        prompt = prompts.get(req_id)
        if prompt is None:
            continue
        try:
            start, end = map(int, batch.query_start_loc_np[i : i + 2])
            computed = int(batch.num_computed_tokens_np[i])
            if computed < 0 or not 0 <= start < end <= states.shape[0]:
                raise ValueError("Invalid packed query span")
            row_index = start + prompt.position - computed
            if not start <= row_index < end:
                continue
            row = states[row_index]
            if row.shape != (hidden_size,) or row.device.type not in ("cpu", "cuda"):
                raise ValueError("Unexpected final hidden-state shape or device")
            # Blocking D2H before sampling/drafting can overwrite graph buffers.
            # tobytes owns CPU views too. Decode and check finiteness off the worker.
            data = row.detach().to(device="cpu", dtype=torch.float32).numpy()
            results[req_id] = Capture(prompt, data.astype("<f4", copy=False).tobytes())
        except (IndexError, RuntimeError, TypeError, ValueError) as exc:
            results[req_id] = Capture(prompt, error=str(exc))
    return results
