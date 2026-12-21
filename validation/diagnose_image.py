# SPDX-License-Identifier: Apache-2.0
"""Check the short PNG preprocessing and compare stored vectors across precisions."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoProcessor
from validate_hidden_state import cases
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.media import MediaConnector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    prompt = cases()[2]
    hf = AutoProcessor.from_pretrained(args.model).apply_chat_template(
        prompt,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        continue_final_message=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    config = ModelConfig(args.model, runner="generate", dtype="bfloat16")
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    image = MediaConnector().fetch_image(prompt[0]["content"][1]["image_url"]["url"])
    items = processor.info.parse_mm_data({"image": [image]})
    actual = processor._apply_hf_processor_main(items, {})
    assert torch.equal(actual["image_grid_thw"], hf.image_grid_thw)
    # vLLM transports raw uint8 patches and normalizes at the visual encoder.
    with set_current_vllm_config(VllmConfig(model_config=config)):
        pixels = build_mm_input_norm(config)(actual["pixel_values"], torch.bfloat16)
    expected = hf.pixel_values.bfloat16()
    assert torch.equal(pixels, expected)
    result = dict(
        grid=hf.image_grid_thw.tolist(),
        pixel_shape=list(pixels.shape),
        pixel_dtype=str(pixels.dtype),
        exact_pixels=True,
    )
    references = {}
    for dtype, name in [("bfloat16", "short"), ("float32", "fp32")]:
        ref = json.loads((args.runs / f"reference-{name}.json").read_text())
        assert ref["model"] == args.model and ref["dtype"] == dtype
        case = ref["cases"][2]
        assert case["token_ids"] == hf.input_ids[0].tolist()
        references[dtype] = torch.tensor(case["vector"])

    def compare(vector):
        return {
            key: dict(
                cosine=torch.nn.functional.cosine_similarity(vector, ref, dim=0).item(),
                relative_l2=((vector - ref).norm() / ref.norm()).item(),
            )
            for key, ref in references.items()
        }

    result["transformers_bf16"] = compare(references["bfloat16"])
    for path in sorted(args.runs.glob("*-snapshot.json")):
        row = json.loads(path.read_text())["extracted"][2]
        assert (
            row["model"] == args.model and row["prompt_token_ids"] == case["token_ids"]
        )
        result[path.stem] = compare(
            torch.tensor(row["kv_transfer_params"]["last_hidden_state"])
        )
    (args.runs / "image-diagnostic.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
