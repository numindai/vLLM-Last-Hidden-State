# Qwen3.5 CUDA startup correction for vLLM 0.35.0

22 December 2026 · two NVIDIA H100 80 GB GPUs on one host

The original 0.35.0 wheel from `e3070d0` rejected a native Qwen3.5 model at
worker initialization on both tensor ranks. Its type check imported the CPU
decoder directly. The replacement uses [vLLM's platform selector](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen3_5/__init__.py),
which selects the same class on CPU and a distinct decoder on NVIDIA.
The [NVIDIA forward](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/qwen3_5/nvidia/model.py#L586-L657)
reduces any outstanding TP partial in the final norm and gathers and trims
sequence-parallel rows when applicable. Capture and delivery are unchanged.

If you installed the original wheel, reinstall the replacement from
[GitHub releases](https://github.com/numindai/vLLM-Last-Hidden-State/releases/tag/v0.35.0).
Both builds use version 0.35.0. The original wheel has SHA-256
`558a8ee9f83dcbb24b5f78a33de05cd1d0b72d14e0d72ecebbc402081f219be7`.

## Results

The tested code was `e3070d0` with the platform import and corresponding test
fixture updated. The tested `compat.py` has SHA-256
`176d91d7205a3c01733603fc553e5305f75769a23aeb8d2b00b452d5b3cdac63`.
Both builds passed 154 unit tests. The corrected build served Qwen3.5-0.8B
BF16 with the [pinned checkpoint](runs-v0.35.0/model-manifest.json).
The VM used driver 580.196.07, Python 3.12.3, vLLM 0.35.0, Torch 2.14.0+cu130,
Triton 3.8.0 and Transformers 5.25.1.

Each cell shows minimum cosine and maximum relative L2 against an independent
CPU Transformers BF16 reference across sequential and concurrent requests.
The thresholds were cosine ≥ 0.999 and relative L2 ≤ 0.05.

| TP × DP | Short text | Short PNG | Long text | Long PNG |
| --- | --- | --- | --- | --- |
| 1 × 1 eager control | 0.999879 / 0.015575 | **0.998794 / 0.049329** | 0.999863 / 0.016590 | 0.999517 / 0.031085 |
| 2 × 1 async | 0.999835 / 0.018195 | **0.998983 / 0.045183** | 0.999808 / 0.019599 | 0.999315 / 0.037015 |
| 1 × 2 async | 0.999879 / 0.015575 | **0.998926 / 0.046434** | 0.999863 / 0.016590 | 0.999517 / 0.031085 |

**The matrix exited 1.** All two-GPU text and long-image comparisons passed.
All four two-GPU short PNG comparisons missed cosine. Prompt IDs and first
tokens matched throughout, and all returned rows had 1,024 finite values.
Each long suite recorded 12,672 prefix-cache hit tokens. See the
[per-mode results](runs-v0.35.0/cuda-summary.json) for individual checks.

- TP=2 logged 90 FULL graph dispatches during traffic. All six extracted
  vectors matched the single-GPU control within tolerance. The mixed test
  failed because one ordinary 16-token reply differed at token six from
  single-GPU eager generation. With the plugin disabled at TP=2, all three
  ordinary replies matched the enabled TP=2 replies token for token.
- DP=2 with two API processes passed the mixed test. The replicas handled 8 and
  10 balanced requests and six directed probes each. Both baseline and plugin
  servers failed the graph logging check because [vLLM suppresses these tables](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/metrics/loggers.py#L1398-L1409)
  with multiple API processes. A separate single-frontend DP=2 repeat passed
  and logged 45 and 37 FULL dispatches. All observed FULL shapes were one
  token. This establishes replay during traffic, without demonstrating FULL
  replay of the longer extraction prompts.

## Reproduction

Use an isolated CUDA environment with a usable CUDA toolkit, including
`nvcc`, Ninja and a linkable `libcudart.so`. The initial VM attempts failed
until CUDA_HOME and the library link were configured. With those fixed, the
original wheel still raised `Only Qwen3.5 is currently supported` on both TP
workers. Follow the [checkpoint instructions](UPGRADE-v0.35.0.md#reproduce-the-checks)
and set MODEL to the absolute snapshot directory. From the package root run

```sh
export CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
unset VLLM_USE_V2_MODEL_RUNNER PYTHONPATH
python validation/run_matrix.py --model "$MODEL" --device cuda --out runs/cuda-two \
  --port 18539 --topologies 2x1 1x2 --modes async
```

For the separate DP telemetry check, repeat the DP plugin server command
from `commands.json` with `--api-server-count 1`. Run the same mixed client with
fresh report and snapshot paths and wait at least 12 seconds for the tables.
For the TP generation control, send the six single-token prompts followed by
the three ordinary 16-token requests from [the mixed client](validate_mtp.py)
to the disabled TP=2 server with extraction omitted throughout.

GPU MTP, four-GPU TP × DP, other checkpoints and multi-node execution remain
untested here. The [original CPU evidence](UPGRADE-v0.35.0.md) covers separate runs.
