# vLLM 0.35.0 compatibility and distributed validation

> **22 December 2026 update.** See the [CUDA correction and two-H100 results](CUDA-v0.35.0.md).
> The original CPU audit and its limitations are preserved below.

21 December 2026 · standalone extension · local working tree

**Distributed delivery passed on real CPU processes. Short-image parity failed
in several modes. CUDA remains untested.** The product change replaces
per-request retrieval with inline delivery through the executing replica.
The client request and response fields are unchanged. No upstream source
changes, remote publication or changes to [native PR #57185](https://github.com/vllm-project/vllm/pull/57185)
are part of this work.

## Revisions and environment

| Component | Evidence |
| --- | --- |
| Starting package | Clean `main` at `49a293efcf170d293ae598e7784a178f19c0ab8c`, [0.34.0 report](UPGRADE-v0.34.0.md) |
| Target package | 0.35.0 working tree on that commit. [SHA-256 source manifest](runs-v0.35.0/source-manifest.json) and [distribution hashes and contents](runs-v0.35.0/distributions.json) identify the tested files. |
| Upstream | From `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` to [official v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) at `4cc0dd4cb95e7cbe783e2532778520cfda95b914`. Detached, clean submodule. The parent worktree records the new submodule commit as an unstaged change. |
| Runtime | uv CPython 3.12.13, official vLLM 0.35.0+cpu wheel, PyTorch 2.14.0+cpu, Triton 3.8.0+cpu, Transformers 5.25.1, compressed-tensors 0.20.1, OpenAI 3.74.1. [Environment](runs-v0.35.0/runtime-freeze.txt) |
| Source verification | [3,745 of 3,746 upstream Python files](runs-v0.35.0/installed-source.json) byte-identical in the installed distribution. Only generated `_version.py` differed. The native binaries came from the CPU wheel. |
| Host | CachyOS Linux 7.3.8-1-cachyos x86-64, Ryzen AI MAX+ 395, 16 cores / 32 threads, 121 GiB RAM, one physical NUMA node. No usable CUDA device or NVIDIA runtime. |
| Checkpoint | [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), revision `2fc06364715b967f1860aea9cf38778875588b17`. All ten model, processor, tokenizer and template files [match the previous hashes](runs-v0.35.0/model-manifest.json). No quantization. |

## Contract audit and changes

Compared both revisions and followed callers in the
[pinned Python tree](https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm).
Paths in the table are relative to that tree.

| Integration | Source inspected and finding |
| --- | --- |
| Activation and Python routing | `entrypoints/cli/serve.py`, `utils/argparse_utils.py`, `plugins/endpoint_plugins`, `entrypoints/launchers/api_server/app_state.py` and `entrypoints/generate/api_router.py` initialize generation before endpoint state. The chat route resolves the wrapped state on each call. Keep the existing parser, YAML/CLI precedence, allowlist and explicit Python frontend. V1 runner selection remains removed. |
| HTTP and request metadata | `entrypoints/openai/chat_completion/{api_router,protocol,serving}.py`, `v1/request.py`, `v1/engine/output_processor.py`. The plugin validates the opt-in, rejects beam search and honors `max_completion_tokens` first. A new UUID in a copied request follows `to_sampling_params` through extra arguments, the scheduler and workers. Final response metadata reaches the original chat handler. Ordinary traffic delegates directly. |
| Worker activation | `v1/worker/{worker_base,gpu_worker,cpu_worker}.py`. The new `init_worker_extension` runs after device initialization, too early to validate the loaded model. Retain one idempotent post-load RPC per frontend. Validate the complete ordered rank list, DP index and hidden size on every managed engine with a 120-second frontend deadline. |
| DP RPC loss | `v1/engine/async_llm.py:1380`, [core_client.py](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/engine/core_client.py#L1900-L1902). `collective_rpc` delegates to `collective_rpc_async` and then `call_utility_async`. DPLB gathers all engines but returns element zero. A destructive read can consume a nonprimary vector without returning it. [Regression](test_distributed.py) runs those client methods with a substituted socket boundary and observes both empty stores. Startup uses ordered `call_utility_all_async` directly. No request does a utility read or cleanup broadcast. |
| Replica selection and aborts | `entrypoints/generate/base/serving.py`, `v1/engine/{input_processor,core_client,core}.py`, `config/parallel.py`. Preserve `get_core_engine_for_request` including explicit ranks, affinity, inflight counts, queue/cache pressure and rotating ties. Upstream tracks abort and client routing. Dense engines reset internal rank and size, preserving `data_parallel_index` at `core.py:1769`. Local-only clients manage the contiguous subset starting at that index. |
| Multiprocessing and TP | `v1/executor/multiproc_executor.py` orders worker replies by rank. Model execution uses a designated response rank and, with KV transfer active, `distributed/kv_transfer/kv_connector/utils.py:KVOutputAggregator` merges worker outputs. Only TP rank zero installs capture. A second nonempty contributor marks the step invalid. No new rank-dependent collectives, reductions or vector broadcasts. |
| Qwen3.5 layout | `model_executor/models/qwen3_5.py` delegates through the text model, also under the multimodal wrapper. `Qwen3_5Model` inherits [Qwen3NextModel.forward](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/models/qwen3_next.py#L727-L789). Row-parallel projections reduce their partial outputs. The sequence-parallel MoE path gathers and trims token rows after final RMSNorm. The complete active rows are available before logits/sampler sharding. No reconstruction is needed. |
| Capture, graph replay and async | `v1/worker/cpu/model_runner.py` inherits `gpu/model_runner.py`. Full replay at line 2172, piecewise and eager execution populate fresh `ExecuteModelState` at line 2249. The instance wrapper reads only a real target step before `sample_tokens` clears state. Copy the selected row to owned float32 bytes synchronously before graph-buffer reuse. This can stall the owner. CPU disables async in `platforms/cpu.py`. |
| Packed rows, caching and preemption | `v1/worker/gpu/{input_batch,model_runner}.py`, `v1/core/sched/{scheduler,output}.py`, `v1/request.py:get_max_cache_hit_length`. Gathered computed counts follow batch order. Use query start + final prompt position − computed count within the unpadded query span. Cache hits stop before the last prompt token. Clear finished/preempted IDs before accepting new or resumed metadata. Ignore dummy, partial and stale steps. |
| Speculation | `v1/worker/gpu/spec_decode/mtp/speculator.py`, `gpu/model_runner.py:sample_tokens`, `gpu/kv_connector.py`. Capture precedes drafting. The target's metadata drains in `post_forward` even with deferred finalization for MTP. Only normalized method `mtp` is accepted. |
| Connector lifecycle | `distributed/kv_transfer/kv_connector/v1/base.py` and `v1/worker/gpu/kv_connector.py`. `SupportsHMA` with producer role, no external matches, KV delivery or delayed frees. Keep new transfer polling disabled by its upstream default. `build_connector_worker_meta` drains one step. The auxiliary-output connector serves routed experts, and speculative hidden-state connectors alter sampling or retain other states. Neither supplies the required final prompt row. |
| Completion and serialization | `v1/core/sched/scheduler.py:update_from_output` calls `_free_request` and `request_finished_all_groups` before `_update_from_kv_xfer_finished` (2764) and `update_connector_output` (3906). Standard and async schedulers share this order. A nested slot survives the M-RoPE shallow copy. Match replica, internal ID, UUID and prompt position, fill it before serialization, then clear references. The endpoint checks handle, length and finiteness. Missing, duplicate or inconsistent results fail explicitly. Discard aborted/stale rows without an expiry store. |
| Guards | Fixed `mp` only. Reject Ray, PP, prefill/decode context parallelism, elastic EP, fault-tolerant replay, custom schedulers, LoRA, incompatible connectors, unknown runners, unsupported compilation modes and non-native models. The launcher leaves precision, compiler, cache, scheduling and runner environment with vLLM and the operator. |

## Reproduce the checks

Run from the package root. The following pin check assumes an initialized
submodule whose origin is the official vLLM repository.

```sh
git -C vllm fetch --no-tags origin refs/tags/v0.35.0
test "$(git -C vllm rev-parse 'FETCH_HEAD^{commit}')" = 4cc0dd4cb95e7cbe783e2532778520cfda95b914
git -C vllm diff --stat 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca 4cc0dd4cb95e7cbe783e2532778520cfda95b914 -- vllm
uv venv --python 3.12 /tmp/vllm035-runtime
export PATH=/tmp/vllm035-runtime/bin:$PATH
uv pip install --python /tmp/vllm035-runtime/bin/python 'vllm==0.35.0+cpu' \
  'triton @ https://github.com/triton-lang/triton-cpu/releases/download/v3.8.0/triton-3.8.0+cpu-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl' \
  --extra-index-url https://wheels.vllm.ai/0.35.0/cpu --torch-backend cpu
uv pip install --python /tmp/vllm035-runtime/bin/python -e '.[dev]' build twine
uv pip check --python /tmp/vllm035-runtime/bin/python
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-0.8B', revision='2fc06364715b967f1860aea9cf38778875588b17', local_dir='/tmp/vllm035-model', allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','*.model'])"
export MODEL=/tmp/vllm035-model
export HF_HUB_OFFLINE=1 VLLM_USE_RUST_FRONTEND=0 VLLM_PLUGINS=""
export VLLM_CPU_KVCACHE_SPACE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT=/tmp/vllm035-cache TRITON_HOME=/tmp/vllm035-triton
export TRITON_CACHE_DIR=/tmp/vllm035-triton-kernels TORCHINDUCTOR_CACHE_DIR=/tmp/vllm035-inductor
export LD_PRELOAD=/tmp/vllm035-runtime/lib/libiomp5.so
export VLLM_CPU_OMP_THREADS_BIND=nobind OMP_NUM_THREADS=8
unset PYTHONPATH VLLM_USE_V2_MODEL_RUNNER
python -m pytest -q
ruff check .
ruff format --check .
python -m build --no-isolation
python -m twine check --strict dist/*0.35.0*
git diff --check
git status --short --branch
git -C vllm status --short --branch
```

The [model manifest](runs-v0.35.0/model-manifest.json) is the authoritative
input check. For a fresh build environment install `setuptools>=77` as well.
The CPU-specific settings below are confined to tests. The simulated NUMA
topology lets real CPU worker processes share a single physical NUMA node.
Use new output directories. Each runner continues after numerical failures
and reports a nonzero overall exit status if any check failed.

```sh
python validation/run_matrix.py --model "$MODEL" --device cpu --port 18541 \
  --out runs/modes --topologies 1x1 --modes compiled mtp
export VLLM_CPU_SIM_MULTI_NUMA=1 VLLM_CPU_OMP_THREADS_BIND=auto OMP_NUM_THREADS=4
python validation/run_matrix.py --model "$MODEL" --device cpu --port 18539 \
  --out runs/eager --modes eager
python validation/run_matrix.py --model "$MODEL" --device cpu --port 18543 \
  --out runs/distributed-modes --topologies 2x1 1x2 2x2 --modes compiled mtp
```

The exact commands, server readiness, exits and effective settings are saved for
[eager](runs-v0.35.0/eager/commands.json),
[single-worker modes](runs-v0.35.0/modes/commands.json) and
[distributed modes](runs-v0.35.0/distributed-modes/commands.json).
Paths are normalized to the package root and `runs/`. The respective
[startup](runs-v0.35.0/eager/startup.json),
[compiler](runs-v0.35.0/modes/startup.json) and
[distributed](runs-v0.35.0/distributed-modes/startup.json) excerpts keep
selected settings and warnings. Dense engines report DP size one internally.
The frontend readiness records show the actual engine group.

### CUDA reproduction · untested

Use a fresh shell and a separate Python 3.12+ environment with the matching
CUDA build of 0.35.0 and PyTorch. Use the same snapshot download above, omit
the CPU exports and expose four suitable GPUs. The default run is sequential
across topologies and launches paired servers for each mode.

```sh
uv pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES=0,1,2,3 python validation/run_matrix.py \
  --device cuda --model /tmp/vllm035-model --out runs/cuda
```

For two GPUs append `--topologies 1x1 2x1 1x2`. Eager, compiled synchronous,
compiled async, eager MTP and compiled async MTP each use explicit scheduling
flags. A compiled GPU run requires positive FULL dispatch counts from
`--cudagraph-metrics`. Inspect the runtime table for actual dispatched shapes.
A graph capture message alone cannot pass that check.

## Checks and evidence

| Check | Status | Evidence |
| --- | --- | --- |
| Unit suite | **Pass** | [154 passed](runs-v0.35.0/unit-tests.txt). Eleven upstream deprecation warnings exercise the supported legacy `max_tokens` field. Includes real parser, scheduler message types, TP aggregation, engine codec, startup deadline, worker failures and the discarded-reply regression. |
| Ruff, dependency consistency and Git | **Pass** | Lint, formatting, [uv pip check](runs-v0.35.0/dependency-check.txt), whitespace and worktree inspection. No separate package pre-commit configuration. |
| Wheel and sdist | **Pass** | Both built, passed strict Twine, contained exactly the seven package Python modules and excluded upstream, validation and CI directories. Clean installs brought in only the extension and packaging. Both registered entry points loaded and the missing-vLLM guard fired. [Wheel tests](runs-v0.35.0/whl-tests.txt) and [sdist tests](runs-v0.35.0/tar.gz-tests.txt) passed with CPU dependencies. |
| Launcher and direct activation | **Pass** | Upstream parser coverage includes effective YAML, dotted JSON, plugin preservation, aliases, executor conflicts, runner environment and both token limits. The [direct 2×2 MTP server](runs-v0.35.0/plugin-direct-2x2-mtp-commands.json) used explicit `vllm serve` flags and a [matching disabled baseline](runs-v0.35.0/baseline-direct-2x2-mtp-commands.json). |
| TP and DP ownership | **Pass on CPU** | Every targeted rank served all six probes, including nonzero ranks. The untargeted mixed test also reached each replica. DP=2 used two Python API processes. Distinct UUIDs and reversed completion order with reused IDs, missing metadata, wrong replicas and duplicate contributors also have fixture tests. |
| CPU compilation | **Pass for execution** | `DYNAMO_TRACE_ONCE` with Inductor backend, AOT compile/save and completed warmup in the excerpts. Some prior cached functions failed to load and were recompiled. Per-mode numerical outcomes below. |
| Ordinary and streamed generation | **Pass** | Compared choices, usage and prompt IDs against paired disabled servers. Concatenated streaming content matched the ordinary response. Invalid token budgets, n, streaming and malformed flags returned 400. Checks ran before the numerical verdict. |
| Cache, chunks, cancellation, recomputation | **Pass on CPU** | First long requests on fresh servers exceeded the 1,280-token batch budget. Repeated requests produced measured hits. A separate pressure run observed an abort, subsequent ID reuse, two preemptions and drained queues. |
| Eager GPU, CUDA graph replay and async scheduling | **Untested** | No CUDA hardware. The genuine parser accepted each generated GPU command. CPU enforces synchronous scheduling. |
| INT4, other checkpoints, physical multi-node and external MoE | **Untested** | No matching hardware/model validation. The explicit dense external mode was [rejected by vLLM](runs-v0.35.0/dense-external.txt). |

To repeat the distribution checks, keep the runtime above on PATH and run

```sh
pkg=$PWD
for ext in whl tar.gz; do
  venv=/tmp/lhs035-final-$ext
  uv venv --python 3.12 "$venv"
  uv pip install --python "$venv/bin/python" dist/*0.35.0*.$ext
  uv pip check --python "$venv/bin/python"
  (cd /tmp && "$venv/bin/python" - <<'PY'
from importlib.metadata import distribution
from importlib.util import find_spec
from vllm_last_hidden_state.compat import require_supported_vllm
dist = distribution("vllm-last-hidden-state")
assert dist.version == "0.35.0" and not find_spec("vllm") and not find_spec("torch")
assert {e.group for e in dist.entry_points} == {"console_scripts", "vllm.endpoint_plugins"}
assert all(callable(e.load()) for e in dist.entry_points)
try:
    require_supported_vllm()
except RuntimeError as exc:
    assert "not installed" in str(exc)
else:
    raise AssertionError
PY
  )
  (cd /tmp && PYTHONPATH="$venv/lib/python3.12/site-packages" \
    /tmp/vllm035-runtime/bin/python -P -m pytest -q "$pkg/validation")
done
```

The final command in each iteration loads the installed module ahead of the
editable checkout while using the matching runtime's upstream dependencies.
Module paths in the warning reports confirm the imported artifact.

## Numerical results

[Full precision metrics](runs-v0.35.0/matrix.json) and the per-run JSON
files include both sequential and concurrent requests. Transformers used CPU
BF16, eager attention, no cache and the last active row of
`model.model(...).last_hidden_state`. The two text prompts each have 28 IDs
and the generated 112×112 PNG case has 105. Long versions have 1,628 and 1,705.
All use the same assistant prefix, `continue_final_message=True`,
`add_generation_prompt=False` and `enable_thinking=False`. Checks require
exact processed IDs, usage, the first greedy token, and 1,024 finite float32
values. **Both cosine ≥ 0.999 and relative L2 ≤ 0.05 are required.**

Each pair below gives minimum cosine / maximum relative L2. The control column
uses targeted requests against the unsharded eager snapshot. The independent
Transformers columns determine the parity verdict. The last two columns count
untargeted completions by engine and draft / accepted tokens. Each main
configuration also checks six explicitly targeted requests per engine.

| TP×DP / mode | Short text | Short PNG | Long, all | Targeted vs control | Balanced | MTP |
| --- | --- | --- | --- | --- | --- | --- |
| [1×1 eager](runs-v0.35.0/eager/1x1-eager-plugin-mixed.json) | 0.999850 / 0.017395 | 0.998610 / 0.052862 **fail** | 0.999515 / 0.031185 | 1.000000 / 0.000000 | 18 | — |
| [2×1 eager](runs-v0.35.0/eager/2x1-eager-plugin-mixed.json) | 0.999853 / 0.017289 | 0.999345 / 0.036343 | 0.999600 / 0.028270 | 0.999291 / 0.037706 | 18 | — |
| [1×2 eager](runs-v0.35.0/eager/1x2-eager-plugin-mixed.json) | 0.999850 / 0.017395 | 0.998610 / 0.052862 **fail** | 0.999525 / 0.030840 | 1.000000 / 0.000000 | 8 + 10 | — |
| [2×2 eager](runs-v0.35.0/eager/2x2-eager-plugin-mixed.json) | 0.999853 / 0.017289 | 0.999345 / 0.036343 | 0.999684 / 0.025168 | 0.999291 / 0.037706 | 9 + 9 | — |
| [1×1 compiled](runs-v0.35.0/modes/1x1-compiled-plugin-mixed.json) | 0.999863 / 0.016566 | 0.998513 / 0.054617 **fail** | 0.999551 / 0.029980 | 0.999901 / 0.014101 | 18 | — |
| [2×1 compiled](runs-v0.35.0/distributed-modes/2x1-compiled-plugin-mixed.json) | 0.999919 / 0.012735 | 0.999274 / 0.038140 | 0.999601 / 0.028261 | 0.999325 / 0.036904 | 18 | — |
| [1×2 compiled](runs-v0.35.0/distributed-modes/1x2-compiled-plugin-mixed.json) | 0.999863 / 0.016566 | 0.998513 / 0.054617 **fail** | 0.999511 / 0.031325 | 0.999873 / 0.015977 | 10 + 8 | — |
| [2×2 compiled](runs-v0.35.0/distributed-modes/2x2-compiled-plugin-mixed.json) | 0.999919 / 0.012735 | 0.999274 / 0.038140 | 0.999569 / 0.029363 | 0.999325 / 0.036904 | 9 + 9 | — |
| [1×1 MTP](runs-v0.35.0/modes/1x1-mtp-plugin-mixed.json) | 0.999879 / 0.015600 | 0.998614 / 0.052761 **fail** | 0.999559 / 0.029706 | 0.999799 / 0.020154 | 18 | 54 / 29 |
| [2×1 MTP](runs-v0.35.0/distributed-modes/2x1-mtp-plugin-mixed.json) | 0.999881 / 0.015461 | 0.998851 / 0.048058 **fail** | 0.999584 / 0.028847 | 0.999363 / 0.035728 | 18 | 54 / 29 |
| [1×2 MTP](runs-v0.35.0/distributed-modes/1x2-mtp-plugin-mixed.json) | 0.999879 / 0.015600 | 0.998614 / 0.052761 **fail** | 0.999495 / 0.031817 | 0.999813 / 0.019420 | 8 + 10 | 54 / 29 |
| [2×2 MTP](runs-v0.35.0/distributed-modes/2x2-mtp-plugin-mixed.json) | 0.999881 / 0.015461 | 0.998851 / 0.048058 **fail** | 0.999591 / 0.028627 | 0.999363 / 0.035728 | 9 + 9 | 54 / 29 |
| [1×1 compiled MTP](runs-v0.35.0/plugin-compiled-mtp-mixed.json) | 0.999883 / 0.015311 | 0.998601 / 0.053009 **fail** | 0.999498 / 0.031712 | 0.999897 / 0.014377 | 18 | 54 / 29 |
| [2×2 direct MTP](runs-v0.35.0/plugin-direct-2x2-mtp-mixed.json) | 0.999881 / 0.015461 | 0.998851 / 0.048058 **fail** | 0.999591 / 0.028627 | 0.999363 / 0.035728 | 9 + 9 | 54 / 29 |

All long suites in the table recorded 14,080 cache-hit tokens during the measured interval.
The [compiled MTP pair](runs-v0.35.0/plugin-compiled-mtp-commands.json) used
the same single-worker flags with eager enforcement omitted. Both the
backbone and speculative head logged saved AOT functions. Its
[baseline](runs-v0.35.0/baseline-compiled-mtp-commands.json) used the same
speculation settings. The unsharded reference is a separate control from
plugin-disabled generation. Each measured MTP interval includes ordinary
multi-token requests to exercise actual drafting and acceptance.

The initial development pass used an earlier adapter revision and stopped
at the first short-image assertion where parity failed. Those
[commands and failures](runs-v0.35.0/initial/) remain available. The final
client writes every comparison and checks ordinary traffic before reporting a numerical failure.
The matrix includes repeated 1×1 controls. The table uses the one from the
eager sweep. All three top-level harness invocations return 1 when any
numerical comparison fails. Successful server exits do not override failures.

### Short-image investigation

The 0.34.0 failure persists. The [pixel and precision diagnostic](runs-v0.35.0/image-diagnostic.json)
compares the same input IDs and image grid `[1,16,16]`. vLLM transports
uint8 patches, so the comparison uses its actual visual input normalizer.
The resulting BF16 `[256,1536]` tensor exactly equals the Transformers tensor.
The eager 1×1 server gave 0.998610 / 0.052862 even with
[both caching and chunking disabled](runs-v0.35.0/plugin-nocache-commands.json)
and a 4,096-token budget. Its [control checks](runs-v0.35.0/plugin-nocache-mixed.json)
record zero cache hits. All processed prompt IDs and the first token also match.

Against an additional FP32 Transformers reference the 1×1 eager vector gave
0.998785 / 0.049431, still below the cosine threshold. Transformers BF16
versus FP32 gave 0.999744 / 0.022652. The direct 2×2 MTP vector gave
0.998851 / 0.048058 against BF16 and 0.999203 / 0.040069 against FP32.
The pattern varies with TP and speculative execution. The tests localize
the difference beyond input alignment, but do not establish its arithmetic
cause. Retain the BF16 failures. The next diagnostic is a layer-by-layer
comparison of the visual projection and decoder under identical precision.

```sh
python validation/validate_hidden_state.py reference --model "$MODEL" \
  --dtype float32 --reference runs/eager/reference-fp32.json
python validation/diagnose_image.py --model "$MODEL" --runs runs/eager
```

Use a directory populated by the harness. The recorded diagnostic used the
first pass's snapshots, including the additional no-cache and direct MTP runs.
The diagnostic never changes the acceptance thresholds.

### Live pressure and cancellation

Run the [13-block server](runs-v0.35.0/pressure13-commands.json) in a
dedicated CPU environment with the single-worker settings above. Use a fresh
log for the synthetic inputs. After the server is ready, run the client in a
second shell and stop the server after the client exits.

```sh
vllm-last-hidden-state "$MODEL" --host 127.0.0.1 --port 18540 --dtype bfloat16 \
  --max-model-len 2800 --max-num-batched-tokens 1280 --max-num-seqs 4 \
  --skip-mm-profiling --enable-chunked-prefill --enable-prefix-caching \
  --enforce-eager --long-prefill-token-threshold 640 --no-scheduler-reserve-full-isl \
  --num-gpu-blocks-override 13 --enable-log-requests > pressure-server.txt 2>&1
python validation/validate_pressure.py --model "$MODEL" --url http://127.0.0.1:18540 \
  --server-log pressure-server.txt --report pressure.json
```

The [first attempt](runs-v0.35.0/pressure.json) with 21 blocks did **not**
force preemption. The success counter also stayed zero for an aborted request,
so the [original assertion failed](runs-v0.35.0/initial/pressure-pressure.txt).
The revised check requires the named request's actual abort in the
[server log](runs-v0.35.0/initial/startup.json). With 13 blocks the
[repeat](runs-v0.35.0/pressure13.json) recorded two preemptions. It reused
the cancelled client ID and compared four concurrent 2,656-token prompts with
isolated reruns. Minimum cosine was 0.999841 and maximum relative L2 was
0.017855. Running and waiting counts returned to zero. The test also sent
`max_tokens=3` with `max_completion_tokens=1`. Cancellation on either side
of capture and 1,100 abandoned captures have separate fixture coverage.
The live disconnect was during a running request, without a precise GPU
capture timestamp.

### Hybrid, external and multi-node operation

**Hybrid passed on one host.** Two local launchers each managed two real
CPU replicas. The [first run](runs-v0.35.0/hybrid.json) targeted three
short prompts per local rank and exercised balanced traffic. The launcher
warned about duplicate port options inherited from the earlier command.
The [repeat](runs-v0.35.0/hybrid-mixed.json) supplied each option once and
used the reusable mixed client. Each group served 10 and 8 untargeted
requests and six directed probes per replica. On the second frontend
headers 0 and 1 address engines 2 and 3. See [first group](runs-v0.35.0/hybrid-mixed-0.json)
and [second group](runs-v0.35.0/hybrid-mixed-2.json). Both groups matched the
unsharded control. This checks locality and offsets on loopback.

Use the distributed CPU settings above. Run both servers concurrently in
separate shells, then run each client after both health checks succeed.

```sh
export VLLM_HOST_IP=127.0.0.1
start_group() {
  vllm-last-hidden-state "$MODEL" --host 127.0.0.1 --port "$1" --dtype bfloat16 \
    --max-model-len 4096 --max-num-batched-tokens 1280 --max-num-seqs 4 \
    --skip-mm-profiling --enable-chunked-prefill --enable-prefix-caching \
    --enforce-eager --tensor-parallel-size 1 --data-parallel-size 4 \
    --api-server-count 1 --data-parallel-size-local 2 --data-parallel-start-rank "$2" \
    --data-parallel-hybrid-lb --data-parallel-address 127.0.0.1 \
    --data-parallel-rpc-port 28645 --master-port "$3"
}
# First server
start_group 18545 0 28647
# Second server
start_group 18546 2 28649
# Client shell
for first in 0 2; do
  python validation/validate_mtp.py --model "$MODEL" \
    --url "http://127.0.0.1:$((18545 + first/2))" --dp-size 2 --dp-start-rank "$first" \
    --reference runs/eager/1x1-eager-plugin-snapshot.json \
    --snapshot "runs/hybrid-$first-snapshot.json" --report "runs/hybrid-$first.json"
done
```

The mixed client gained an optional global starting rank during the sweep.
Earlier zero-offset runs used the helper with SHA-256
`507936ac51c3353cfe303353cf574aaeb86d5d4028119a3af27b0202c393497e`.
The final helper keeps zero as the default. The runtime package was
unchanged throughout the three automated sweeps. The stored commands show the first pass's
control path. The equivalent [unsharded snapshot](runs-v0.35.0/eager/1x1-eager-plugin-snapshot.json)
and independent [short](runs-v0.35.0/eager/reference-short.json) and
[long](runs-v0.35.0/eager/reference-long.json) references are included.

For explicit external DP, `engine/arg_utils.py` rejects the dense checkpoint
at configuration creation. Reproduce the expected rejection with

```sh
python -c 'from vllm.engine.arg_utils import AsyncEngineArgs; AsyncEngineArgs(model="/tmp/vllm035-model", distributed_executor_backend="mp", data_parallel_size=2, data_parallel_rank=1, enforce_eager=True, dtype="bfloat16", max_model_len=4096).create_engine_config()'
```

External MoE groups use the local client and have startup fixture coverage.
Fixed multi-node MP uses the upstream leader and worker reply queues. Install
and activate matching code on all nodes. No physical inter-host transport,
MoE checkpoint or network failure recovery was exercised.

## Compatibility conclusion and remaining work

The current release pin depends on callback ordering, batch metadata and the
private all-engine utility interface. Re-audit those boundaries before changing
versions. A synchronous owner copy adds latency on extraction. No GPU latency
or throughput claim follows from these CPU tests.

Some CPU launches reported OpenMP placement warnings under simulated NUMA.
Shutdown occasionally triggered vLLM process-manager forced cleanup and
Python resource-tracker warnings for shared memory or semaphores in both
disabled and enabled runs. These are preserved in startup excerpts. Queue
drain and bounded capture tests cover request state, without establishing
warning-free teardown of the full vLLM stack.

Keep the short-image failures open and run the physical GPU matrix before
claiming hardware validation. No tolerance, launcher default, vLLM source
file or historical result changed to obtain these outcomes. This report
supersedes earlier package guidance for the working tree only.
