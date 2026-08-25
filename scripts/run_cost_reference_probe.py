#!/usr/bin/env python3
"""Phase 0.6.4b: ops vs code unit cost, measured back to back.

The code cost probe and the ops informativeness probe ran hours apart on a
shared node whose other tenants came and went, so their ratio measures
contention as much as workload. This probe interleaves both workloads inside a
single runner session under one batch policy, so the ratio is the only thing
that varies.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.local_dp import LocalDataParallelRunner  # noqa: E402
from svm.ops_prompts import build_l1_requests  # noqa: E402
from svm.pipeline import is_valid_json  # noqa: E402


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": round(ordered[0], 6),
        "median": round(ordered[len(ordered) // 2], 6),
        "mean": round(statistics.fmean(ordered), 6),
        "max": round(ordered[-1], 6),
    }


def measure(runner: Any, requests: list[dict[str, Any]], max_new_tokens: int, max_input: int):
    result = runner.infer(
        requests, max_new_tokens=max_new_tokens, max_input_tokens=max_input
    )
    gpu_by_id = {
        output["request_id"]: batch["batch_wall_seconds"]
        for batch in result["batches"]
        for output in batch["outputs"]
    }
    calls = [
        {
            "request_id": output["request_id"],
            "input_tokens": output["input_tokens"],
            "output_tokens": output["output_tokens"],
            "gpu_seconds": gpu_by_id[output["request_id"]],
            "valid_json": is_valid_json(output["output_text"]),
            "hit_max_output_tokens": output["hit_max_output_tokens"],
        }
        for output in result["outputs"]
    ]
    return {
        "calls": len(calls),
        "valid_json_outputs": sum(call["valid_json"] for call in calls),
        "hit_max_output_tokens": sum(call["hit_max_output_tokens"] for call in calls),
        "gpu_seconds_per_call": summarize([c["gpu_seconds"] for c in calls]),
        "input_tokens": summarize([float(c["input_tokens"]) for c in calls]),
        "output_tokens": summarize([float(c["output_tokens"]) for c in calls]),
        "gpu_seconds_per_output_token": summarize(
            [c["gpu_seconds"] / max(1, c["output_tokens"]) for c in calls]
        ),
        "stage_gpu_seconds": result["stage_gpu_seconds"],
        "by_call": calls,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", default="informativeness_sources.json")
    parser.add_argument("--sample", default="code_prompt_sample.json")
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", default="cost_reference_probe.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    probe_config = config["phase0_5"]["ops_lite_prompt_probe"]
    max_input = int(probe_config["max_input_tokens"])

    specs = json.loads((work / args.sources).read_text(encoding="utf-8"))["specs"]
    ops_source = next(spec["source"] for spec in specs if spec["run_kind"] == "window")
    ops_requests = build_l1_requests(ops_source)[: args.n]

    sample = json.loads((work / args.sample).read_text(encoding="utf-8"))
    code_items = sorted(
        (item for item in sample["requests"] if item["layer"] == "C1"),
        key=lambda item: item["request"]["request_id"],
    )
    stride = max(1, len(code_items) // args.n)
    code_requests = [item["request"] for item in code_items[::stride][: args.n]]

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)
    rounds = []
    started = time.perf_counter()
    try:
        runner.start()
        # Alternate ops/code so that any drift in node load during the session
        # affects both workloads roughly equally.
        for index in range(int(args.repeats)):
            ops = measure(runner, ops_requests, int(probe_config["max_output_tokens"]["L1"]), max_input)
            code = measure(runner, code_requests, 384, max_input)
            rounds.append({"round": index, "ops_L1": ops, "code_C1": code})
            print(
                f"round {index}: ops {ops['gpu_seconds_per_call']['mean']:.2f} "
                f"code {code['gpu_seconds_per_call']['mean']:.2f} GPU-s/call",
                flush=True,
            )
    finally:
        runner.close()

    ops_all = [c["gpu_seconds"] for r in rounds for c in r["ops_L1"]["by_call"]]
    code_all = [c["gpu_seconds"] for r in rounds for c in r["code_C1"]["by_call"]]
    ops_tok = [float(c["output_tokens"]) for r in rounds for c in r["ops_L1"]["by_call"]]
    code_tok = [float(c["output_tokens"]) for r in rounds for c in r["code_C1"]["by_call"]]
    ops_mean = statistics.fmean(ops_all)
    code_mean = statistics.fmean(code_all)

    payload = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "batch_shape_policy": runner.batch_shape_policy,
        "note": (
            "ops L1 and code C1 measured alternately in one runner session; "
            "the ratio is not confounded by node contention drift."
        ),
        "wall_seconds": time.perf_counter() - started,
        "ops_L1_gpu_seconds_per_call_mean": round(ops_mean, 6),
        "code_C1_gpu_seconds_per_call_mean": round(code_mean, 6),
        "ops_L1_output_tokens_mean": round(statistics.fmean(ops_tok), 2),
        "code_C1_output_tokens_mean": round(statistics.fmean(code_tok), 2),
        "measured_code_multiplier": round(code_mean / ops_mean, 6),
        "assumed_code_multiplier": 1.5,
        "rounds": rounds,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
