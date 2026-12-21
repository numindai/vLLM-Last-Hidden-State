# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Version policy and real vLLM CLI parsing, without loading a model."""

import json
import sys
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_last_hidden_state import compat, serve
from vllm_last_hidden_state.endpoint import LastHiddenStatePlugin


@pytest.fixture(autouse=True)
def isolate_runner_selection(monkeypatch):
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)


@pytest.mark.parametrize("version", ["0.35.0", "0.35.0+cpu", "0.35.0+cu130"])
def test_supported_release_with_hardware_suffix(monkeypatch, version):
    monkeypatch.setattr(compat.metadata, "version", lambda _: version)
    assert compat.require_supported_vllm() == version


@pytest.mark.parametrize(
    "version", ["0.34.0", "0.36.0", "0.35.0rc1", "0.35.0.dev1", "0.35.0.post1", "dev"]
)
def test_other_releases_fail_with_actionable_message(monkeypatch, version):
    monkeypatch.setattr(compat.metadata, "version", lambda _: version)
    with pytest.raises(RuntimeError, match="requires 0.35.0"):
        compat.require_supported_vllm()


def test_missing_vllm_does_not_require_importing_it(monkeypatch):
    monkeypatch.setattr(
        compat.metadata, "version", Mock(side_effect=PackageNotFoundError)
    )
    with pytest.raises(RuntimeError, match="Install vLLM 0.35.0 for your hardware"):
        compat.require_supported_vllm()


def test_rejected_version_never_parses_or_executes_vllm(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _: "0.28.0")
    parse = Mock()
    execute = Mock()
    monkeypatch.setattr(serve, "prepare_arguments", parse)
    monkeypatch.setattr(serve.os, "execv", execute)
    with pytest.raises(SystemExit, match="Unsupported vLLM"):
        serve.main()
    parse.assert_not_called()
    execute.assert_not_called()


@pytest.mark.asyncio
async def test_direct_plugin_activation_checks_version(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _: "0.28.0")
    with pytest.raises(RuntimeError, match="Unsupported vLLM"):
        await LastHiddenStatePlugin().init_state(None, None, None)


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        ("", "last_hidden_state"),
        ("other, last_hidden_state,other", "other,last_hidden_state"),
    ],
)
def test_explicit_plugin_allowlist_is_preserved(monkeypatch, existing, expected):
    monkeypatch.setenv("VLLM_PLUGINS", existing)
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    serve.enable_plugins()
    assert serve.os.environ["VLLM_PLUGINS"] == expected
    assert serve.os.environ["VLLM_USE_RUST_FRONTEND"] == "0"


def test_unset_allowlist_preserves_default_plugins_without_enabling_endpoints(
    monkeypatch,
):
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    groups = []

    def entry_points(*, group):
        groups.append(group)
        return [SimpleNamespace(name=group)]

    monkeypatch.setattr(compat.metadata, "entry_points", entry_points)
    serve.enable_plugins()
    assert "vllm.endpoint_plugins" not in groups
    assert serve.os.environ["VLLM_PLUGINS"].split(",") == [*groups, "last_hidden_state"]


def test_explicit_rust_frontend_is_rejected(monkeypatch):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    monkeypatch.setenv("VLLM_PLUGINS", "")
    with pytest.raises(ValueError, match="Python frontend is required"):
        serve.enable_plugins()


def test_original_arguments_are_preserved_and_activation_is_added():
    original = ["example/model", "--port", "8123", "--enforce-eager"]
    args = serve.prepare_arguments(original)
    assert args[: len(original)] == original
    settings = compat.parse_serve_settings(args)
    assert settings.distributed_executor_backend == "mp"
    assert settings.worker_extension_cls == serve.WORKER_CLASS
    assert settings.kv_transfer_config.kv_connector == "LastHiddenStateConnector"
    assert settings.port == 8123
    assert settings.enforce_eager


@pytest.mark.parametrize("option", ["--worker-extension-cls", "--worker_extension_cls"])
@pytest.mark.parametrize("equals", [False, True])
def test_worker_conflict_in_all_cli_spellings(option, equals):
    option_args = [f"{option}=other.Worker"] if equals else [option, "other.Worker"]
    with pytest.raises(ValueError, match="worker-extension-cls conflicts"):
        serve.prepare_arguments(["example/model", *option_args])


def test_matching_configuration_preserves_extra_connector_options():
    config = {
        **serve.CONNECTOR_CONFIG,
        "kv_connector_extra_config": {"example_option": 2048},
    }
    args = [
        "example/model",
        "--distributed-executor-backend",
        "mp",
        "--worker-extension-cls",
        serve.WORKER_CLASS,
        "--kv-transfer-config",
        json.dumps(config),
    ]
    assert serve.prepare_arguments(args) == args


@pytest.mark.parametrize(
    "option", ["--distributed-executor-backend", "--distributed_executor_backend"]
)
@pytest.mark.parametrize("executor", ["mp", "uni", "ray"])
@pytest.mark.parametrize("equals", [False, True])
def test_executor_configuration_is_preserved_or_rejected(option, executor, equals):
    args = ["example/model"] + (
        [f"{option}={executor}"] if equals else [option, executor]
    )
    if executor == "mp":
        forwarded = serve.prepare_arguments(args)
        assert forwarded[: len(args)] == args
        assert (
            compat.parse_serve_settings(forwarded).distributed_executor_backend == "mp"
        )
        assert forwarded.count("mp") + forwarded.count(f"{option}=mp") == 1
    else:
        with pytest.raises(ValueError, match="distributed-executor-backend conflicts"):
            serve.prepare_arguments(args)


@pytest.mark.parametrize(
    "executor,override", [("mp", None), ("uni", None), ("uni", "mp"), ("mp", "uni")]
)
def test_executor_uses_effective_yaml_and_cli_configuration(
    tmp_path, executor, override
):
    config = tmp_path / "server.yaml"
    config.write_text(
        f"model: example/model\ndistributed-executor-backend: {executor}\n"
    )
    args = ["--config", str(config)]
    if override is not None:
        args += ["--distributed-executor-backend", override]
    if (override or executor) == "mp":
        forwarded = serve.prepare_arguments(args)
        assert (
            compat.parse_serve_settings(forwarded).distributed_executor_backend == "mp"
        )
        assert forwarded.count("--distributed-executor-backend") == (
            override is not None
        )
    else:
        with pytest.raises(ValueError, match="distributed-executor-backend conflicts"):
            serve.prepare_arguments(args)


@pytest.mark.parametrize(
    "key,value",
    [
        ("kv_connector", "Other"),
        ("kv_role", "kv_consumer"),
        ("kv_connector_module_path", "other"),
    ],
)
def test_connector_conflicts(key, value):
    config = {**serve.CONNECTOR_CONFIG, key: value}
    with pytest.raises(ValueError, match=f"{key} must be"):
        serve.prepare_arguments(
            ["example/model", "--kv-transfer-config", json.dumps(config)]
        )


def test_dotted_connector_configuration_is_checked():
    with pytest.raises(ValueError, match="kv_connector must be"):
        serve.prepare_arguments(
            [
                "example/model",
                "--kv-transfer-config.kv_connector",
                "Other",
                "--kv-transfer-config.kv_role",
                "kv_producer",
            ]
        )


@pytest.mark.parametrize("equals", [False, True])
def test_yaml_configuration_conflict(tmp_path, equals):
    config = tmp_path / "server.yaml"
    config.write_text("model: example/model\nworker-extension-cls: other.Worker\n")
    args = [f"--config={config}"] if equals else ["--config", str(config)]
    with pytest.raises(ValueError, match="worker-extension-cls conflicts"):
        serve.prepare_arguments(args)


def test_cli_override_of_yaml_uses_upstream_precedence(tmp_path):
    config = tmp_path / "server.yaml"
    config.write_text(
        "model: example/model\nworker-extension-cls: other.Worker\nport: 8123\n"
    )
    args = serve.prepare_arguments(
        ["--config", str(config), "--worker-extension-cls", serve.WORKER_CLASS]
    )
    settings = compat.parse_serve_settings(args)
    assert settings.port == 8123
    assert settings.worker_extension_cls == serve.WORKER_CLASS


def test_yaml_connector_conflict(tmp_path):
    config = tmp_path / "server.yaml"
    config.write_text(
        "model: example/model\nkv-transfer-config:\n  kv_connector: Other\n  kv_role: kv_producer\n"
    )
    with pytest.raises(ValueError, match="kv_connector must be"):
        serve.prepare_arguments(["--config", str(config)])


@pytest.mark.parametrize("runner", [None, "0", "1"])
def test_main_executes_same_python_with_forwarded_arguments(monkeypatch, runner):
    if runner is not None:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", runner)
    monkeypatch.setattr(compat.metadata, "version", lambda _: "0.35.0+cpu")
    monkeypatch.setenv("VLLM_PLUGINS", "other")
    monkeypatch.delenv("VLLM_USE_RUST_FRONTEND", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["vllm-last-hidden-state", "example/model", "--port", "8123"]
    )
    execute = Mock()
    monkeypatch.setattr(serve.os, "execv", execute)
    original_parse = serve.parse_serve_settings

    def parse_with_selected_runner(arguments):
        assert serve.os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == runner
        return original_parse(arguments)

    monkeypatch.setattr(serve, "parse_serve_settings", parse_with_selected_runner)
    serve.main()
    executable, args = execute.call_args.args
    assert executable == sys.executable
    assert args[:7] == [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        "example/model",
        "--port",
        "8123",
    ]
    assert serve.os.environ["VLLM_PLUGINS"] == "other,last_hidden_state"
    assert serve.os.environ.get("VLLM_USE_V2_MODEL_RUNNER") == runner


@pytest.mark.parametrize("value", ["0", "false", ""])
def test_upstream_rejects_removed_v1_selection(monkeypatch, value):
    from vllm.platforms.interface import Platform

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", value)
    with pytest.raises(ValueError, match="Model Runner V1 has been removed"):
        Platform.validate_environ(hard_fail=False)


@pytest.mark.parametrize("value", [None, "1"])
def test_upstream_accepts_only_current_runner(monkeypatch, value):
    from vllm.platforms.interface import Platform

    if value is not None:
        monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", value)
    Platform.validate_environ(hard_fail=False)


@pytest.mark.parametrize("mode", ["eager", "compiled", "async", "mtp", "mtp-async"])
def test_gpu_matrix_uses_upstream_parallel_and_scheduling_flags(mode):
    from run_matrix import server_args

    args = SimpleNamespace(model="example/model", port=18539, device="cuda")
    for plugin in (False, True):
        argv = server_args(args, (2, 2), mode, plugin)
        forwarded = argv[argv.index(args.model) :]
        if plugin:
            forwarded = serve.prepare_arguments(forwarded)
        settings = compat.parse_serve_settings(forwarded)
        assert settings.tensor_parallel_size == settings.data_parallel_size == 2
        assert settings.api_server_count == 2
        assert settings.async_scheduling == mode.endswith("async")
        assert settings.enforce_eager == (mode in ("mtp", "eager"))
        assert settings.cudagraph_metrics != settings.enforce_eager
        assert bool(settings.speculative_config) == mode.startswith("mtp")
        assert (settings.kv_transfer_config is not None) == plugin
