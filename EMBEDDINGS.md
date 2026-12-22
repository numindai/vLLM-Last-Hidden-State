# Last-prompt-state implementation contract

This document records the current package design, evolved from the original
implementation brief. The [README](README.md) is the public introduction and
client guide; [MAINTENANCE.md](MAINTENANCE.md) covers development and upgrades.
The independently installable Apache-2.0 package lives at
[NuMind's GitHub repository](https://github.com/numindai/vLLM-Last-Hidden-State).
Native integration is proposed separately in [vLLM PR #57185](https://github.com/vllm-project/vllm/pull/57185).

## Tensor and API contract

Expose the last active **prompt** token's final post-output-normalization state
inline in a normal Python `/v1/chat/completions` response. It is the vector used
to predict the first generated token. Do not append that generated token and
run another forward pass, pool tokens, select arbitrary layers, return logits,
or apply unit-length normalization.

- Request: `kv_transfer_params.return_last_hidden_state=true`.
- Response: `kv_transfer_params.last_hidden_state`, a finite float32 JSON list
  of length `hidden_size`.
- Extraction requires `n=1`, non-streaming, and an effective output limit of
  one (`max_completion_tokens=1` or `max_tokens=1`). Invalid requests return a
  clear error. Ordinary requests retain their normal budgets and streaming.
- The vector is returned in the same response; no client retrieval endpoint,
  file, or tensor serialization format is needed.
- The package returns the vector only. The upstream proposal additionally
  returns position, layer, and representation metadata.

## Prompt alignment

Compare with the final active row of
`model.model(**inputs, return_dict=True, use_cache=False).last_hidden_state`.
Use the same model/processor revision, image preprocessing, chat template,
thinking mode, and token IDs. Model output normalization is distinct from L2
normalization; only the former belongs in this contract.

For an unfinished assistant prefix such as `{"short description": "`, use
`continue_final_message=True` and `add_generation_prompt=False`. Capture the
last position of the fully formatted input, including that prefix, rather than
assuming it is the last lexical token of the user message. Keep
`chat_template_kwargs={"enable_thinking": False}` explicit in validation.

Packed row selection must account for request order, cached-prefix length,
chunk boundaries, and padding. A partial chunk that has not reached the final
prompt token must not produce a vector. Copy into owned CPU memory before the
runner or drafter can reuse the output buffer.

## Execution and ownership in vLLM 0.35.0

The package uses the Python endpoint, worker extension and KV connector APIs.
It makes one instance-local adaptation to the target runner. It requires no
changes to upstream source.

1. `serve.py` runs the upstream parser for CLI/YAML precedence and supplies
   missing activation flags. `compat.py` checks the exact release, executor,
   scheduling and model contracts. Each API process initializes every managed
   engine after model warmup. Its sole utility RPC is idempotent and checks
   every returned TP rank, DP index and hidden size, with a 120-second deadline.
2. `endpoint.py` delegates ordinary traffic. For extraction it validates the
   effective output limit (`max_completion_tokens` takes precedence), rejects
   streaming, multiple choices and beam search, and replaces any caller handle
   with a fresh UUID. Upstream forwards this through sampling extra arguments.
   vLLM handles request routing, aborts and response delivery to the originating
   API process.
3. `worker.py` uses the actual TP group rank. Both native text and multimodal
   wrappers reach the platform's `Qwen3_5Model` selected by `vllm.models.qwen3_5`.
   CPU inherits `Qwen3NextModel.forward`. NVIDIA has its own decoder and
   fuses any outstanding tensor-parallel reduction into the final norm. The MoE
   sequence-parallel path gathers normalized rows and removes token padding
   before returning. The final RMSNorm therefore yields a complete hidden
   dimension and all active positions on TP rank zero of **each** replica.
   Sharding the vocabulary projection or the later sampling batch does not
   shard this boundary. Other TP ranks keep their original execute method.
4. The owner tracks only a handle and final position per opted-in prefill.
   It removes finished or preempted identities before accepting new and resumed
   requests. `capture.py` indexes fresh `execute_model_state.hidden_states` at
   `query_start_loc_np[i] + prompt_length - 1 - num_computed_tokens_np[i]`
   if inside the actual query span for batch row `i`. It ignores padding,
   dummy/no-forward steps and partial chunks. A real cache hit still recomputes
   the final prompt token. Capture completes before sampling and MTP drafting.
   An owned little-endian float32 byte string survives buffer reuse.
5. The worker connector drains that step's captures exactly once in
   `build_connector_worker_meta`. Normal executor aggregation passes the owner's
   metadata to the same engine's scheduler. A second contributor invalidates
   the batch. No extra TP collective, cross-replica vector broadcast or
   per-request utility RPC occurs.

### Completion ordering and cleanup

The standard and async schedulers share `Scheduler.update_from_output`. They
call `request_finished_all_groups` while building each successful completion,
then `update_connector_output` before returning the outputs for serialization.
The connector keeps a reference to a **nested** payload in each completion
because the M-RoPE path can shallow-copy the outer dictionary. The latter
callback fills those payloads and clears its references in that same step.
The engine codec carries bytes and the handle until the endpoint checks the
handle, byte length and finiteness, then returns only the public vector.

The scheduler checks replica index, internal request ID, UUID and final
position. Dense DP resets the worker's `data_parallel_rank` to zero, so
the durable replica identity is `data_parallel_index`. Missing or inconsistent
captures and worker-reported errors fail extraction. Upstream generation
errors and cancellation propagate normally. Aborted and stale steps have no
successful completion to populate. A resumed prefill produces fresh metadata.
There is no retained result store, expiry sweep, cancellation list or
destructive retrieval. Live state scales with scheduled prefills and in-flight
batches. The connector neither transfers KV blocks nor delays their release.

This ordering is version-specific. The [CUDA report](validation/CUDA-v0.35.0.md)
records the platform selection fix and two-H100 results. The
[upgrade report](validation/UPGRADE-v0.35.0.md) records the source audit,
supported topology boundaries, CPU runs, failed comparisons and accelerator
gaps. Preserve the [previous report](validation/UPGRADE-v0.34.0.md) when
upgrading. The native proposal has a different transport.

The [research references](README.md#research-background) motivate the readout.
This package is serving infrastructure, not a new embedding algorithm or a
claim of reproduction of any paper's benchmark results.
