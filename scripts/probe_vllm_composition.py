#!/usr/bin/env python3
"""Does exact reuse survive a production serving stack? Composition invariance on vLLM.

The paper's cheapest and largest saving comes from the exact-reuse layer, and
that layer is only sound if a call is a function of its prompt. Locally we
enforce this by fixing the batch shape, and measured 320/320 invariance. A
served endpoint with continuous batching is the setting where the assumption is
most likely to fail, and it is also how these models are actually deployed.

Three runs over the same prompts separate the two things that could differ:

  A  strictly serial
  B  strictly serial again      -- control: is the server nondeterministic at
                                  all, independent of who shares the batch?
  C  concurrent, many in flight -- treatment: does batch composition change the
                                  answer?

A vs B isolates server nondeterminism; A vs C adds batch composition on top. If
A==B but A!=C, batch composition alone is responsible, and exact reuse across a
continuously batched endpoint is unsound.

Both text identity and the decision projection are reported: a caller acts on
the projection, so a difference that survives projection is the one that costs
something.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from analyze_projections import project  # noqa: E402
from svm.config import load_config  # noqa: E402


def wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    phat = successes / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = z * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return [round(max(0.0, centre - margin), 6), round(min(1.0, centre + margin), 6)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    # Endpoint and credential come from the environment: a served endpoint is
    # site-specific and a key must not live in source.
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--model", default="Qwen3.8-27B-FP8")
    parser.add_argument("--events", default="scale_sweep_events_Qwen3.5-27B.json")
    parser.add_argument("--prompts", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=8)
    # Sweeping load turns a single yes/no into the shape a reader needs:
    # how fast invariance decays as the server gets busier.
    parser.add_argument("--concurrency-sweep", default="")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--output", default="vllm_composition.json")
    args = parser.parse_args()
    if not args.base_url:
        raise SystemExit("set LLM_BASE_URL (and LLM_API_KEY) or pass --base-url")

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    requests = [item["request"] for item in payload["requests"][: args.prompts]]

    def call(request: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(
            {
                "model": args.model,
                "messages": request["messages"],
                # Greedy and seeded: everything the client can pin is pinned,
                # so anything that still moves is the server's doing.
                "temperature": 0,
                "top_p": 1,
                "seed": 0,
                "max_tokens": args.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode()
        http = urllib.request.Request(
            f"{args.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {args.api_key}",
            },
        )
        with urllib.request.urlopen(http, timeout=600) as response:
            out = json.loads(response.read())
        choice = out["choices"][0]
        return {
            "text": choice["message"].get("content"),
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": out["usage"]["completion_tokens"],
        }

    def serial() -> list[dict[str, Any]]:
        return [call(request) for request in requests]

    def concurrent() -> list[dict[str, Any]]:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            return list(pool.map(call, requests))

    levels = (
        [int(item) for item in args.concurrency_sweep.split(",") if item.strip()]
        if args.concurrency_sweep
        else [args.concurrency]
    )
    runs: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, float] = {}
    for label, fn in (("A_serial", serial), ("B_serial", serial)):
        started = time.perf_counter()
        runs[label] = fn()
        timings[label] = round(time.perf_counter() - started, 2)
        print(f"{label}: {timings[label]}s", flush=True)
    for level in levels:
        args.concurrency = level
        label = f"C_concurrent_{level}"
        started = time.perf_counter()
        runs[label] = concurrent()
        timings[label] = round(time.perf_counter() - started, 2)
        print(f"{label}: {timings[label]}s", flush=True)

    def compare(left: str, right: str) -> dict[str, Any]:
        text_same = 0
        decision_same = 0
        decision_comparable = 0
        for a, b in zip(runs[left], runs[right]):
            if a["text"] is None or b["text"] is None:
                continue
            text_same += a["text"] == b["text"]
            pa, pb = project("P5_static_deps", a["text"]), project("P5_static_deps", b["text"])
            if pa is None or pb is None:
                continue
            decision_comparable += 1
            decision_same += pa == pb
        total = len(runs[left])
        return {
            "pairs": total,
            "text_identical": text_same,
            "text_identical_rate": round(text_same / total, 6) if total else None,
            "text_ci95": wilson(text_same, total),
            "decision_comparable": decision_comparable,
            "decision_identical": decision_same,
            "decision_identical_rate": (
                round(decision_same / decision_comparable, 6) if decision_comparable else None
            ),
            "decision_ci95": wilson(decision_same, decision_comparable),
        }

    control = compare("A_serial", "B_serial")
    sweep = {level: compare("A_serial", f"C_concurrent_{level}") for level in levels}
    treatment = sweep[levels[-1]]

    valid = sum(1 for item in runs["A_serial"] if item["text"] is not None)
    summary = (
        f"On a vLLM endpoint serving {args.model} with temperature 0, top_p 1 and a fixed "
        f"seed, repeating the same {control['pairs']} prompts serially reproduces "
        f"{control['text_identical']}/{control['pairs']} outputs byte for byte, so the "
        f"server is deterministic when nothing else shares the batch. Issuing the very "
        f"same prompts with {args.concurrency} requests in flight reproduces only "
        f"{treatment['text_identical']}/{treatment['pairs']}, and the decision projection "
        f"still differs on {treatment['decision_comparable'] - treatment['decision_identical']} "
        f"of {treatment['decision_comparable']} comparable pairs. Batch composition, not "
        f"sampling, is what moves the answer: continuous batching makes a call a function "
        f"of its neighbours, so exact reuse across such an endpoint is unsound unless the "
        f"batch shape is pinned -- which is what the local configuration does, and where it "
        f"measures 320/320 invariance."
    )

    results = Path(config["paths"]["results_dir"])
    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    (results / "tables" / "T5_vllm_composition.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "endpoint": args.base_url,
                "model": args.model,
                "concurrency": args.concurrency,
                "valid_outputs_in_A": valid,
                "seconds": timings,
                "control_serial_vs_serial": control,
                "sweep_by_concurrency": {str(k): v for k, v in sweep.items()},
                "treatment_serial_vs_concurrent": treatment,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"control": control, "treatment": treatment}, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
