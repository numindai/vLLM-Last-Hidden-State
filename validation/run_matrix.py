# SPDX-License-Identifier: Apache-2.0
"""Launch isolated baseline/plugin pairs for a local Qwen3.5-0.8B snapshot.

Use a new output directory. A failed comparison marks the run failed, but the
remaining clients and topologies still run and keep independent evidence.
"""

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from vllm_last_hidden_state.compat import require_supported_vllm

HERE = Path(__file__).resolve().parent
MODES = ("eager", "compiled", "async", "mtp", "mtp-async")


def server_args(args, topology, mode, plugin):
    tp, dp = topology
    entry = (
        ["vllm_last_hidden_state.serve"]
        if plugin
        else ["vllm.entrypoints.cli.main", "serve"]
    )
    command = [
        sys.executable,
        "-m",
        *entry,
        str(args.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--distributed-executor-backend",
        "mp",
        "--tensor-parallel-size",
        str(tp),
        "--data-parallel-size",
        str(dp),
        "--api-server-count",
        str(dp),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "1280",
        "--max-num-seqs",
        "4",
        "--skip-mm-profiling",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
    ]
    if mode in ("eager", "mtp"):
        command.append("--enforce-eager")
    if mode.startswith("mtp"):
        command.extend(
            ["--speculative-config", '{"method":"mtp","num_speculative_tokens":1}']
        )
    if args.device == "cuda":
        command.append(
            "--async-scheduling" if mode.endswith("async") else "--no-async-scheduling"
        )
        if mode not in ("eager", "mtp"):
            command.append("--cudagraph-metrics")
    return command


def stop_server(server):
    if server.poll() is None:
        server.terminate()
    try:
        return server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        return server.wait()


def wait_ready(server, url):
    deadline = time.monotonic() + 1200
    while server.poll() is None and time.monotonic() < deadline:
        try:
            with urlopen(url + "/health", timeout=2) as response:
                if response.status == 200:
                    return True
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Local pinned snapshot"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18539)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=["1x1", "2x1", "1x2", "2x2"],
        default=["1x1", "2x1", "1x2", "2x2"],
    )
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    if args.device == "cpu" and any(m.endswith("async") for m in args.modes):
        parser.error("CPU disables async scheduling. Use --modes eager compiled mtp")
    require_supported_vllm()
    from vllm.platforms import current_platform

    if current_platform.device_type != args.device:
        parser.error(
            f"vLLM selected {current_platform.device_type}, expected {args.device}"
        )
    args.out.mkdir(parents=True, exist_ok=False)
    url = f"http://127.0.0.1:{args.port}"
    env = dict(
        os.environ, VLLM_PLUGINS="", VLLM_USE_RUST_FRONTEND="0", HF_HUB_OFFLINE="1"
    )
    env.pop("VLLM_USE_V2_MODEL_RUNNER", None)
    env.pop("PYTHONPATH", None)
    records = []

    def record(name, command, **status):
        records.append(dict(name=name, command=command, **status))
        (args.out / "commands.json").write_text(json.dumps(records, indent=2) + "\n")
        print(name, status, flush=True)

    def run(name, command):
        with (args.out / f"{name}.txt").open("w") as log:
            try:
                code = subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1200
                ).returncode
            except subprocess.TimeoutExpired:
                code = 124
        record(name, command, exit_code=code)
        return code

    client = [sys.executable, str(HERE / "validate_hidden_state.py")]
    common = ["--model", str(args.model), "--url", url]
    reference_args = {}
    for length in ("short", "long"):
        ref = args.out / f"reference-{length}.json"
        options = [*common, "--reference", str(ref)]
        if length == "long":
            options.append("--long-prompts")
        if run(f"reference-{length}", [*client, "reference", *options]):
            return 1
        reference_args[length] = options

    # Always take a fresh unsharded, non-speculative control first.
    matrix = dict.fromkeys(
        [("1x1", "eager"), *((t, m) for t in args.topologies for m in args.modes)]
    )
    control = args.out / "1x1-eager-plugin-snapshot.json"
    for topology, mode in matrix:
        tp, dp = map(int, topology.split("x"))
        for plugin in (False, True):
            prefix = f"{topology}-{mode}"
            name = prefix + ("-plugin" if plugin else "-baseline")
            command = server_args(args, (tp, dp), mode, plugin)
            log_path = args.out / f"{name}-server.txt"
            with socket.socket() as check:
                check.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                check.bind(("127.0.0.1", args.port))
            with log_path.open("w") as log:
                server = subprocess.Popen(
                    command,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                ready = False
                try:
                    ready = wait_ready(server, url)
                    if not ready:
                        continue
                    if plugin:
                        snap = args.out / f"{name}-snapshot.json"
                        mixed = [
                            sys.executable,
                            str(HERE / "validate_mtp.py"),
                            *common,
                            "--dp-size",
                            str(dp),
                            "--snapshot",
                            str(snap),
                            "--report",
                            str(args.out / f"{name}-mixed.json"),
                        ]
                        if snap != control:
                            mixed.extend(["--reference", str(control)])
                        if mode.startswith("mtp"):
                            mixed.append("--require-mtp")
                        run(name + "-mixed", mixed)
                    for length, options in reference_args.items():
                        baseline = args.out / f"{prefix}-baseline-{length}.json"
                        cmd = [
                            *client,
                            "http" if plugin else "baseline",
                            *options,
                            "--baseline",
                            str(baseline),
                        ]
                        if plugin:
                            cmd.extend(
                                ["--report", str(args.out / f"{name}-{length}.json")]
                            )
                            if length == "long":
                                cmd.append("--require-prefix-cache-hit")
                        run(f"{name}-{length}", cmd)
                    if "--cudagraph-metrics" in command:
                        # Give the periodic stats logger time to publish real dispatch rows.
                        time.sleep(12)
                finally:
                    code = stop_server(server)
                    passed = ready and code == 0
                    if plugin:
                        expected = mode.endswith("async")
                        passed &= (
                            f"tp={tp} async_scheduling={expected}"
                            in log_path.read_text()
                        )
                    if "--cudagraph-metrics" in command:
                        passed &= bool(
                            re.search(
                                r"\|\s*(?:CUDAGraphMode\.)?FULL\s*\|\s*[1-9]",
                                log_path.read_text(),
                            )
                        )
                    record(
                        name + "-server",
                        command,
                        ready=ready,
                        exit_code=code,
                        passed=passed,
                    )
    return int(any(r["exit_code"] or not r.get("passed", True) for r in records))


if __name__ == "__main__":
    sys.exit(main())
