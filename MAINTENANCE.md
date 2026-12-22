# Updating alongside vLLM

This is the contributor, configuration, and release guide for the open-source
package. The [README](README.md) introduces the public API, research background,
and [supported configurations](README.md#supported-configurations).
[EMBEDDINGS.md](EMBEDDINGS.md) specifies the tensor contract and implementation.
Version and activation conflicts are checked at startup; model/runtime
restrictions are checked in the connector and compatibility module.

For vLLM 0.35.0 see the [CUDA correction and H100 results](validation/CUDA-v0.35.0.md)
and the [original source audit and CPU validation](validation/UPGRADE-v0.35.0.md).
Previous reports include [vLLM 0.34.0](validation/UPGRADE-v0.34.0.md),
[vLLM 0.33.0](validation/UPGRADE-v0.33.0.md),
[vLLM 0.32.0](validation/UPGRADE-v0.32.0.md),
[vLLM 0.31.0](validation/UPGRADE-v0.31.0.md),
[vLLM 0.30.0](validation/UPGRADE-v0.30.0.md) and
[V2 CPU runtime tests](validation/V2-v0.30.0.md); these do not certify 0.35.0.
Native integration is proposed
in [vLLM PR #57185](https://github.com/vllm-project/vllm/pull/57185); package
validation does not certify that separate implementation.

## Development

Use Python 3.12+ and a hardware-appropriate vLLM 0.35.0 installation. The package
version and supported vLLM release are both `0.35.0`; hardware suffixes such as
`+cpu` are accepted, while development/prerelease/post releases are rejected.
Installing this extension does not install or replace vLLM or PyTorch.

From a source checkout:

```sh
uv pip install -e '.[dev]' build twine
uv pip check
python -m pytest
ruff check .
ruff format --check .
```

For a non-editable local install, use `uv pip install .`. Pytest collects
only `validation/`; Ruff excludes the upstream submodule. To inspect or validate
against the pinned upstream source, initialize it separately:

```sh
git submodule update --init --recursive
```

The `vllm/` submodule is pinned to v0.35.0 (`4cc0dd4cb95e7cbe783e2532778520cfda95b914`).
It does not select the vLLM installed in your environment. Source archive and
wheel installations need no submodule; `git+https` installs may fetch it, so a
release wheel or GitHub archive is preferable for users.

`compat.py` isolates upstream parsing, topology checks, startup fan-out and
the single runner adapter. `worker.py` exposes one idempotent initialization
method. `capture.py` selects and owns packed rows. `connector.py` delivers each
step's captures to the scheduling replica. `endpoint.py` delegates HTTP serving
and validates the inline result. Read the [implementation contract](EMBEDDINGS.md)
before changing these boundaries.

## Launcher and advanced configuration

`vllm-last-hidden-state MODEL ...` and
`python -m vllm_last_hidden_state.serve MODEL ...` expose the same launcher.
Installation alone does not enable the endpoint. Runtime/model options are
forwarded to upstream, with activation arguments added when omitted.

- The launcher supplies `--distributed-executor-backend mp` and the required
  worker extension/connector. It validates effective YAML, dotted JSON, aliases,
  and CLI precedence using upstream's parser. Conflicting settings fail rather
  than being silently overwritten.
- Model Runner V1 was removed in 0.34.0. Unset `VLLM_USE_V2_MODEL_RUNNER`;
  upstream rejects `0` and every value except the redundant `1`. The launcher
  neither sets nor validates it, preserving upstream diagnostics. Remove old
  settings from shells, container environments, YAML launch scripts, and services.
- The Python frontend is required. An explicit `VLLM_USE_RUST_FRONTEND=1`
  conflicts; otherwise the launcher sets it to `0`.
- Existing `VLLM_PLUGINS` entries are retained and `last_hidden_state` is added
  once. When unset, normally enabled non-endpoint plugins are preserved; other
  endpoint plugins are not automatically enabled. Set `VLLM_PLUGINS=""` to
  activate only this extension. This does not establish interoperability with
  plugins that replace the same chat handler or worker internals.
- No dtype, quantization, compilation, cache, or scheduling option is forced.
  CPU-specific runtime requirements are operator-owned; see the recorded
  environments in the validation reports.

If supplying `--kv-transfer-config` explicitly, include all three fields below.
Additional connector options are preserved:

```json
{
  "kv_connector": "LastHiddenStateConnector",
  "kv_connector_module_path": "vllm_last_hidden_state.connector",
  "kv_role": "kv_producer"
}
```

MTP is the only accepted speculative method. It requires the target row before
drafting and a working upstream sampler. Use Triton CPU for the x86 CPU build.
For TP and DP examples with both launch methods see the [README](README.md#scaling-across-gpus).

## Start an upgrade

1. Identify the target vLLM revision and the last tested revision from the newest
   recorded validation report. Inspect the worktree before switching checkouts;
   the extension is tracked by this repository and upstream source lives in the
   `vllm/` submodule. Keep the package and its validation history together. An
   upstream clone alone does not contain this extension.
2. Read this package's `AGENTS.md` and the target checkout's applicable agent
   instructions. `EMBEDDINGS.md` in this repository is the current implementation
   contract; the README records the public API and supported execution modes.
3. Record the target with `git -C vllm rev-parse HEAD`, `git -C vllm describe --always --dirty`,
   and `git -C vllm status --short`. Record Python and installed dependencies with
   `.venv/bin/python --version` and `uv pip freeze`. A checkout SHA alone does not
   identify the installed wheel, native build, or editable source location.
4. Prepare a working vLLM installation using the target repository's environment
   instructions for the actual hardware. Confirm ordinary vLLM can start before
   attributing native build, kernel, or model-loading failures to this package.
5. Reinstall the extension in that environment:
   `uv pip install --no-deps -e .`. Its runtime dependency on `packaging` supports version checks;
   the operator supplies vLLM and its matching PyTorch stack.
   It is not a declaration of compatibility with every vLLM version.

Commands below run from this package repository root. Keep run artifacts in
a dedicated directory, with separate filenames per checkpoint and configuration.
Use [UPGRADE_REPORT_TEMPLATE.md](validation/UPGRADE_REPORT_TEMPLATE.md) for the
durable report; raw vectors and full environment dumps need not enter the package.

Keep the extension package version in `pyproject.toml`,
`compat.SUPPORTED_VLLM_VERSION`, and the README compatibility summary equal to the
supported vLLM release (for example, all are `0.35.0`). Bump them together for an
upgrade, alongside the source audit and a new report. Hardware local suffixes are
accepted for the installed vLLM, but prereleases/dev/post releases are not. Changing
the submodule alone does not certify compatibility. Never change installation
metadata to bypass the guard for an old native build.

The launcher uses the upstream serve parser for preflight checks, then executes
upstream with the original runtime options and missing activation flags, including
the required `--distributed-executor-backend mp`. Reject other effective executors;
preserve explicit `mp` and CLI overrides of YAML. Test YAML,
dotted JSON, aliases, and CLI precedence when upgrading this parser integration.

The launcher leaves `VLLM_USE_V2_MODEL_RUNNER` untouched; upstream vLLM owns
its removal diagnostics. Retain the concrete-runner guard and test that the
obsolete modules are never imported. Test environment pass-through before parsing
and executing the server, and upstream rejection of obsolete values. The package
does not register custom logits processors; downstream V1 processors must move
to `vllm.v1.worker.gpu.sample.logits_processor` separately.

## Audit the upstream contracts

Search by symbol because upstream file locations change. Use `git -C vllm diff OLD NEW`
on the source files found by these searches, then read the new callers and
implementations. If old history is unavailable, inspect the target source
directly and record that limitation. Successful imports alone cannot validate
these contracts.

| Package integration | Search upstream for | Contract to recheck |
| --- | --- | --- |
| `pyproject.toml`, `vllm_last_hidden_state/serve.py` | `vllm.endpoint_plugins`, `load_endpoint_plugins`, `VLLM_PLUGINS`, `VLLM_USE_RUST_FRONTEND` | Installed entry point is explicitly enabled in the Python frontend; original CLI still accepts activation arguments. |
| `endpoint.py` | `init_app_state`, `init_state`, `openai_serving_chat`, `create_chat_completion` | Plugin initialization runs after chat state exists; the existing route resolves the delegated handler and serializes its response. |
| Request metadata | `kv_transfer_params`, `to_sampling_params`, `extra_args` | Request flag and server-generated handle reach scheduler requests and worker sampling metadata without loss or shared mutation. |
| Result transport | `post_forward`, `build_connector_worker_meta`, `KVOutputAggregator.aggregate`, `request_finished_all_groups`, `Scheduler.update_from_output`, `update_connector_output`, `EngineCoreOutput` | Each sampled step must deliver a connector output. Exactly one contributor supplies full rows. Completion precedes connector update in the same scheduler call, and nested payload identity survives M-RoPE copying until serialization. |
| DP load balancing | `get_core_engine_for_request`, `call_utility_async`, `call_utility_all_async`, `core_engines`, `local_engines_only`, `data_parallel_index` | Preserve upstream routing and abort affinity. Validate every managed replica at startup. Never use a first-reply-only call for destructive reads. |
| TP ownership | `MultiprocExecutor.collective_rpc`, `unique_reply_rank`, `get_tensor_model_parallel_rank`, `Qwen3NextModel.forward` | Recheck rank order, TP reduction, any sequence gathering, and the final normalized row's shape before selecting rank zero. |
| `connector.py` registration | `KVConnectorBase_V1`, `SupportsHMA`, `KVConnectorFactory`, `kv_connector_module_path`, `get_transfer_results`, `register_finished_partial_tail` | Constructor/abstract methods and hybrid-cache lifecycle still fit a metadata-only connector with no external tokens, transfer completions, or delayed block release. |
| `worker.py` initialization | `worker_extension_cls`, `get_model`, `get_kv_transfer_group` | Extension methods do not conflict with worker methods; initialization reaches the actual runner after model warmup. |
| `compat.py`: V2 capture | `gpu/model_runner.py:execute_model/sample_tokens`, `cpu/model_runner.py`, `ExecuteModelState`, `InputBatch` | CPU V2 inherits GPU V2 execution. Capture fresh target state after the real execute call, before sampling/drafting, with batch-ordered computed offsets/query spans; do not use request-state slot indices as batch indices. |
| `compat.py`: V2 request lifecycle | `SchedulerOutput`, `NewRequestData`, `finish_requests`, `scheduled_new_reqs` | The scheduler resends resumed requests as new data. Retain only capture metadata, remove finished/preempted IDs, then add replacements. Skip dummy/no-forward steps without reading stale execution state. |
| `compat.py`: packed metadata | `InputBatch`, `req_ids`, `query_start_loc_np`, `num_computed_tokens_np` | Request order, CPU offsets, query spans, output rows, and padding refer to the same forward pass. |
| Cache/chunk scheduling | `get_computed_blocks`, `max_cache_hit_length`, `num_computed_tokens`, `async_scheduling` | A cache hit still recomputes the final prompt token; chunk/preemption offsets describe actual computed input tokens. |
| Model representation | `vllm.models.qwen3_5`, `Qwen3_5Model`, `self.norm`, `language_model` | Follow the registry's platform selector. Trace the NVIDIA decoder and the inherited CPU forward to confirm capture after final normalization and before logits. |
| MTP | `gpu/spec_decode/mtp/speculator.py`, `Qwen3_5MTP`, `sample_tokens`, `finalize_step` | Drafter uses a separate outer model, sharing only embeddings/head; target capture precedes drafting and deferred connector finalization. Verify packed prompt offsets during speculative verification. |
| Runtime validation | `CompilationMode`, `device_config`, `parallel_config`, `speculative_config` | Guard names and meanings still match the supported backend, runner, executor, and normalized MTP method. Dtype/quantization validation belongs to upstream. |

For example:

```sh
rg -n 'worker_extension_cls|def collective_rpc|vllm.endpoint_plugins' vllm
rg -n 'execute_model_state|query_start_loc_np|num_computed_tokens_np' vllm
rg -n 'kv_transfer_params|request_finished_all_groups|max_cache_hit_length' vllm
rg -n 'Qwen3_5Model|Qwen3NextModel|VLLM_USE_RUST_FRONTEND' vllm
```

Prefer a new upstream extension hook if it satisfies the same semantics with
less maintenance. The current CPU/GPU execute wrapper is a deliberate, disclosed
adaptation. A moved/renamed runner requires tracing
the execution boundary; accepting another class in a type check is insufficient.

## Distributed invariants

- Each frontend validates every worker it manages after model load. Check both
  full and local engine lists, including nonzero starting indices. Repeated
  activation must leave each owner with one adapter. Standard fixed `mp`
  engine groups may span hosts where vLLM permits it. Install matching code
  everywhere. Do not mix external routing with internal rank assumptions.
- Only TP rank zero copies rows. No rank calls a plugin collective during
  inference. Compare the internal request ID, generated UUID, final position
  and replica within one returned step. Reject missing or duplicate owners.
- Track only pending opt-ins. Remove finished and preempted IDs before
  registering new or resumed requests. Recompute the packed offset for each
  chunk. Copy the full row before the next forward can overwrite the buffer.
- Worker metadata is drained by sampling. Discard aborted and superseded rows.
  A successful completion and its connector update must share a scheduler
  invocation. Check this on both schedulers and test the actual wire codec.
  Changing callback order or enabling connector polling requires a new audit.

## Validation sequence

Run the development checks above, then build and check both distributions
from the repository root in an environment containing the build tools.

```sh
python -m build
python -m twine check --strict dist/*0.35.0*
git diff --check
git status --short --branch
git -C vllm status --short --branch
```

Check archive manifests, install both artifacts separately into clean
environments, and verify both entry points. Check the version guard without
vLLM installed. Repeat pytest against the installed package on a matching build.

### Automated CPU and GPU matrix

Use the pinned local Qwen3.5-0.8B snapshot and fresh output directories.
The [current report](validation/UPGRADE-v0.35.0.md) gives the download command,
CPU dependencies and environment. Run one harness at a time per port and GPU
set. The default CUDA command needs four visible devices.

```sh
python validation/run_matrix.py --model /tmp/vllm035-model --out runs-cuda
python validation/run_matrix.py --model /tmp/vllm035-model --out runs-cuda-two \
  --topologies 1x1 2x1 1x2 --modes eager compiled async mtp mtp-async
python validation/run_matrix.py --device cpu --model /tmp/vllm035-model \
  --out runs-cpu --modes eager compiled mtp
```

Each run creates an eager 1×1 control first. The harness launches isolated
baseline and plugin servers sequentially, with one Python frontend per DP
replica. It saves commands, logs, independent Transformers references,
unsharded snapshots, comparisons and client exit codes. A nonzero result
requires inspecting individual records, including failed comparisons.
On CUDA, compiled modes check for positive FULL runtime dispatch counts,
and plugin startup logs must confirm effective async scheduling for the
requested mode. Inspect the captured logs for actual compiler/kernel choices.
A configured graph size or graph capture alone does not demonstrate replay.
With multiple API processes, vLLM 0.35.0 disables the logger that emits these
tables. Keep the routing run and repeat with one API process to measure replay
on the same DP topology. See the [H100 results](validation/CUDA-v0.35.0.md).

`validate_hidden_state.py` compares exact IDs, next token, usage, vector shape,
finiteness, cosine ≥ 0.999 and relative L2 ≤ 0.05. It checks ordinary requests
against plugin-disabled responses and exercises invalid requests. Long prompts
must exceed the prefill budget and yield measured cache hits. Keep both text
and image cases, including assistant prefill. For compressed checkpoints, also
record the upstream quantization kernel and use an explicitly labeled reference.

`validate_mtp.py` runs concurrent extraction, ordinary decoding and streaming,
compares each rank with the unsharded control, and checks per-engine success
deltas for targeted and balanced traffic. MTP runs require measured drafting
and acceptance. For real preemption and disconnects use `validate_pressure.py`
against a dedicated server with request logging and a constrained KV budget.
Adapt the block count to the backend and require positive preemptions, an
identified abort, successful ID reuse, matching isolated reruns and idle queues.
Use only synthetic traffic with request logging.

## Diagnose comparison failures

First separate startup/transport, tokenization, row selection, and arithmetic.
An ordinary server failure points to environment/upstream problems; missing
handles point to metadata/completion transport. Wrong token IDs require matching
template/processor inputs before investigating vector tolerances. Wrong shape,
position, or request association requires inspecting capture boundaries.

For numerical differences, keep the existing thresholds and record the failure.
The historical long-image Transformers comparison failed even with caching and
chunking disabled; see
[results-caching-chunking.json](validation/results-caching-chunking.json).
Do not treat that as an automatic exemption for future failures.

A useful diagnostic is a same-vLLM control with extraction active, caching and
chunking disabled, and a batch budget large enough for the whole prompt. Collect
its opted-in vectors, exact prompt IDs, and first generated token into the
`reference` helper's JSON schema, labeling `backend` explicitly as a vLLM control.
The helper's `baseline` mode records ordinary responses, **not** hidden vectors;
it cannot create this control reference. Compare candidate and control to
Transformers independently, then candidate to control. Shared capture bugs may
affect both vLLM runs, so control agreement never replaces token/normalization
inspection or the independent Transformers comparison.

## Finish and hand off

Save a new upgrade report and linked metrics under `validation/`, leaving previous
results intact. Record exact server/client commands, environment, actual feature
activation, and pass/fail/untested status separately. Update the README's current
compatibility summary and this guide's contract map if upstream integration moved.
Do not infer a supported version range from a single successful checkout.

Review `git diff` and `git status --short` against the starting worktree so core
edits or unrelated user changes are not confused with this package. Inspect added
files too: `git diff` alone omits untracked package content. Keep the report and
package together in durable storage before discarding an old environment.

Suggested prompt for the next Codex session (replace the target placeholder):

> Update this last-hidden-state package for vLLM TARGET_REVISION. Read its AGENTS.md and
> maintenance guide, audit the upstream contracts, implement compatibility fixes,
> run available validation, and save an upgrade report. Preserve the API and
> pass-through launcher. Document unavailable GPU validation explicitly.

## Publishing releases

The public repository is
https://github.com/numindai/vLLM-Last-Hidden-State. Its `release.yml` workflow
builds and checks a wheel and source distribution on main pushes, pull requests,
and `v*` tag pushes. Only tag pushes create GitHub releases; a main push does not.
It does not initialize the upstream submodule or run GPU/model validation.
Keep running the applicable validation above before releasing a supported upgrade.

To publish a GitHub release:

1. Ensure the package version, supported vLLM version, and validation report agree.
2. Commit and push the prepared source to `main` and check the build workflow.
3. Create and push a new tag `v<package-version>` targeting that commit. The
   workflow checks the tag against `pyproject.toml`, builds and validates the
   packages, then creates a GitHub release with generated notes and attaches
   the wheel and source distribution. No manual release creation is needed.
4. Users can install the wheel's download URL with `python -m pip install URL`.
   The vLLM backend must already be installed in the same environment.

Create a signed tag on the prepared release commit, then push only the intended
branch and tag. If the tag already exists locally, inspect its target first;
do not recreate a correct tag or overwrite a published release.

```sh
git tag -s v0.35.0 -m 'vLLM Last Hidden State 0.35.0'
git push origin main
git push origin v0.35.0
```

Pushing the tag triggers the release workflow. These commands do not overwrite
an existing remote tag. For later versions, substitute the new package version.
Avoid `git push --tags` so historical migration tags are not published by
accident. Preserve historical validation records.

### Optional PyPI publishing

PyPI gives users the shortest installation command:
`python -m pip install vllm-last-hidden-state==0.35.0`. This becomes available
only after a successful PyPI publication; pushing `main` alone does not publish
to PyPI. Install hardware-appropriate vLLM 0.35.0 first.

The workflow's PyPI job is disabled unless the repository Actions variable
`PYPI_PUBLISH` is exactly `true`. Before enabling it:

1. On PyPI, configure a pending Trusted Publisher for a new project (or an
   existing publisher if you already own the project):
   - Project: `vllm-last-hidden-state`
   - Owner: `numindai`
   - Repository: `vLLM-Last-Hidden-State`
   - Workflow: `release.yml`
   - Environment: `pypi`
2. Create the GitHub environment `pypi` and configure its required reviewers.
3. Set `PYPI_PUBLISH=true` under repository Actions variables.
4. Push the version tag. The dedicated PyPI job downloads the same checked
   distributions and publishes them using OIDC; no stored PyPI API token is needed.

PyPI project-name availability and publisher configuration must be checked by
the owner. PyPI does not allow replacing an uploaded version. Do not enable the
job until the account and environment are configured.

See the [PyPA publishing guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
for Trusted Publishing setup.
