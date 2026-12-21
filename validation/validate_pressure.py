# SPDX-License-Identifier: Apache-2.0
"""Disconnect a live request, then force recomputation with a small KV budget."""

import argparse
import asyncio
import json
from contextlib import suppress
from pathlib import Path

import httpx
import torch


async def validate(args):
    async with httpx.AsyncClient(base_url=args.url, timeout=180) as client:

        async def counters():
            reply = await client.get("/metrics")
            reply.raise_for_status()

            def total(name, label=""):
                return sum(
                    float(line.rsplit(" ", 1)[1])
                    for line in reply.text.splitlines()
                    if line.startswith("vllm:" + name + "{") and label in line
                )

            return dict(
                running=total("num_requests_running"),
                waiting=total("num_requests_waiting"),
                aborted=total("request_success_total", 'finished_reason="abort"'),
                preemptions=total("num_preemptions_total"),
            )

        async def request(i):
            body = dict(
                model=args.model,
                request_id=f"pressure-{i}",
                messages=[
                    {
                        "role": "user",
                        "content": f"Example {i}. "
                        + "A bicycle rests beside a stone wall. " * 330,
                    }
                ],
                chat_template_kwargs={"enable_thinking": False},
                temperature=0,
                max_tokens=3,
                max_completion_tokens=1,
                return_token_ids=True,
                kv_transfer_params={"return_last_hidden_state": True},
            )
            reply = await client.post("/v1/chat/completions", json=body)
            reply.raise_for_status()
            data = reply.json()
            assert data["usage"]["completion_tokens"] == 1
            row = torch.tensor(data["kv_transfer_params"]["last_hidden_state"])
            assert row.shape == (1024,) and row.isfinite().all()
            return data["prompt_token_ids"], data["choices"][0]["token_ids"], row

        before = await counters()
        task = asyncio.create_task(request(99))
        for _ in range(500):
            if task.done() or (await counters())["running"]:
                break
            await asyncio.sleep(0.01)
        cancelled = task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        for _ in range(500):
            if not (await counters())["running"]:
                break
            await asyncio.sleep(0.01)
        # Reuse the aborted client ID, and compare concurrent vs isolated responses.
        await request(99)
        samples = await asyncio.gather(*(request(i) for i in range(4)))
        comparisons = []
        for i, (ids, tokens, row) in enumerate(samples):
            other_ids, other_tokens, control = await request(i)
            assert ids == other_ids and tokens == other_tokens
            comparisons.append(
                dict(
                    tokens=len(ids),
                    cosine=torch.nn.functional.cosine_similarity(
                        row, control, dim=0
                    ).item(),
                    relative_l2=((row - control).norm() / control.norm()).item(),
                )
            )
        after = await counters()
        report = dict(
            before=before, after=after, cancelled=cancelled, comparisons=comparisons
        )
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(report)
        assert (
            cancelled
            and "Request chatcmpl-pressure-99 aborted." in args.server_log.read_text()
        )
        assert after["preemptions"] > before["preemptions"]
        assert not after["running"] and not after["waiting"]
        assert all(
            r["cosine"] >= 0.999 and r["relative_l2"] <= 0.05 for r in comparisons
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    asyncio.run(validate(parser.parse_args()))
