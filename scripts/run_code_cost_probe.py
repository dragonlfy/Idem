#!/usr/bin/env python3
"""Phase 0.6.4b: measure the real GPU cost of code prompts.

Replays the exact prompts ``run_code_workload_pilot.py`` sampled, on the same
eight instances and the same fixed routing as the ops-lite pilot, so that the
code/ops cost ratio is a measurement rather than the 1.5x assumption inherited
from Phase 0.5.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.local_dp import LocalDataParallelRunner  # noqa: E402
from svm.pipeline import is_valid_json  # noqa: E402

MAX_OUTPUT_TOKENS = {"C1": 384, "C2": 384, "C3": 1024, "C4": 512}


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": round(ordered[0], 6),
        "median": round(ordered[len(ordered) // 2], 6),
        "mean": round(sum(ordered) / len(ordered), 6),
        "p95": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 6),
        "max": round(ordered[-1], 6),
        "total": round(sum(ordered), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sample", default="code_prompt_sample.json")
    parser.add_argument("--per-layer-limit", type=int, default=24)
    parser.add_argument("--output", default="code_cost_probe.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    sample = json.loads((work / args.sample).read_text(encoding="utf-8"))

    # Deterministic stride subsample per (repository, layer) to bound GPU time
    # while keeping every repository and every layer represented.
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in sample["requests"]:
        grouped[(item["repository"], item["layer"])].append(item)
    selected: list[dict[str, Any]] = []
    for key in sorted(grouped):
        items = sorted(grouped[key], key=lambda item: item["request"]["request_id"])
        stride = max(1, len(items) // args.per_layer_limit)
        selected.extend(items[::stride][: args.per_layer_limit])

    by_layer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in selected:
        by_layer[item["layer"]].append(item)

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)
    layers: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        runner.start()
        for layer in sorted(by_layer):
            items = by_layer[layer]
            requests = [item["request"] for item in items]
            repository_by_id = {
                item["request"]["request_id"]: item["repository"] for item in items
            }
            result = runner.infer(
                requests,
                max_new_tokens=MAX_OUTPUT_TOKENS[layer],
                max_input_tokens=int(
                    config["phase0_5"]["ops_lite_prompt_probe"]["max_input_tokens"]
                ),
            )
            # Under per_request batching each batch holds exactly one call, so
            # the batch wall time is that call's GPU time.
            gpu_by_id = {}
            for batch in result["batches"]:
                for output in batch["outputs"]:
                    gpu_by_id[output["request_id"]] = batch["batch_wall_seconds"]
            calls = [
                {
                    "request_id": output["request_id"],
                    "repository": repository_by_id[output["request_id"]],
                    "input_tokens": output["input_tokens"],
                    "output_tokens": output["output_tokens"],
                    "gpu_seconds": gpu_by_id[output["request_id"]],
                    "valid_json": is_valid_json(output["output_text"]),
                    "hit_max_output_tokens": output["hit_max_output_tokens"],
                    "routing_class": output["routing_class"],
                    "instance_id": output["routed_instance_id"],
                    "output_text": output["output_text"],
                }
                for output in result["outputs"]
            ]
            layers.append(
                {
                    "layer": layer,
                    "calls": len(calls),
                    "valid_json_outputs": sum(call["valid_json"] for call in calls),
                    "hit_max_output_tokens": sum(
                        call["hit_max_output_tokens"] for call in calls
                    ),
                    "input_tokens": summarize(
                        [float(call["input_tokens"]) for call in calls]
                    ),
                    "output_tokens": summarize(
                        [float(call["output_tokens"]) for call in calls]
                    ),
                    "gpu_seconds": summarize(
                        [float(call["gpu_seconds"]) for call in calls]
                    ),
                    "stage_wall_seconds": result["stage_wall_seconds"],
                    "stage_gpu_seconds": result["stage_gpu_seconds"],
                    "by_call": calls,
                }
            )
            print(f"layer {layer} complete: {len(calls)} calls", flush=True)
    finally:
        runner.close()

    all_calls = [call for layer in layers for call in layer["by_call"]]
    per_repository = {}
    for repository in sorted({call["repository"] for call in all_calls}):
        subset = [call for call in all_calls if call["repository"] == repository]
        per_repository[repository] = {
            "calls": len(subset),
            "gpu_seconds_per_call": summarize(
                [float(call["gpu_seconds"]) for call in subset]
            ),
            "input_tokens": summarize([float(call["input_tokens"]) for call in subset]),
            "output_tokens": summarize(
                [float(call["output_tokens"]) for call in subset]
            ),
        }

    payload = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "model": config["models"]["expensive_operator"],
        "backend": {
            "devices": runner.devices,
            "routing": config["inference"]["data_parallel"]["routing"],
            "batch_shape_policy": runner.batch_shape_policy,
            "worker_metadata": runner.worker_metadata,
        },
        "wall_seconds": time.perf_counter() - started,
        "overall": {
            "calls": len(all_calls),
            "gpu_seconds_per_call": summarize(
                [float(call["gpu_seconds"]) for call in all_calls]
            ),
            "input_tokens": summarize(
                [float(call["input_tokens"]) for call in all_calls]
            ),
            "output_tokens": summarize(
                [float(call["output_tokens"]) for call in all_calls]
            ),
        },
        "per_repository": per_repository,
        "layers": layers,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
