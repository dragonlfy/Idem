#!/usr/bin/env python3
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
from svm.ops_prompts import (  # noqa: E402
    build_json_repair_request,
    build_l1_requests,
    build_l2_requests,
    build_l3_requests,
    build_l4_requests,
    build_l5_requests,
)


def describe(values: list[int | float]) -> dict[str, float | int]:
    ordered = sorted(values)
    p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) - 1)))
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "p95": ordered[p95_index],
        "max": max(values),
        "total": sum(values),
    }


def layer_record(
    layer: str,
    requests: list[dict[str, Any]],
    inference: dict[str, Any],
    max_output_tokens: int,
) -> dict[str, Any]:
    outputs = inference["outputs"]
    valid_json = sum(is_valid_json(output["output_text"]) for output in outputs)
    initial_outputs = inference["initial"]["outputs"]
    retry_outputs = (
        inference["retry"]["outputs"] if inference["retry"] is not None else []
    )
    output_by_id = {item["request_id"]: item for item in outputs}
    return {
        "layer": layer,
        "logical_artifact_count": len(requests),
        "call_count": len(requests) + len(retry_outputs),
        "initial_call_count": len(requests),
        "retry_call_count": len(retry_outputs),
        "max_output_tokens": max_output_tokens,
        "input_characters": describe([item["input_characters"] for item in initial_outputs]),
        "input_tokens": describe([item["input_tokens"] for item in initial_outputs]),
        "output_tokens": describe([item["output_tokens"] for item in initial_outputs]),
        "initial_invalid_json_outputs": sum(
            not is_valid_json(item["output_text"]) for item in initial_outputs
        ),
        "valid_json_outputs": valid_json,
        "final_invalid_json_outputs": len(outputs) - valid_json,
        "hit_max_output_tokens": sum(
            item["hit_max_output_tokens"] for item in initial_outputs + retry_outputs
        ),
        "stage_wall_seconds": inference["stage_wall_seconds"],
        "stage_gpu_seconds": inference["stage_gpu_seconds"],
        "active_instances": inference["active_instances"],
        "eligible_devices": inference["eligible_devices"],
        "retry": (
            None
            if not retry_outputs
            else {
                "input_tokens": describe([item["input_tokens"] for item in retry_outputs]),
                "output_tokens": describe([item["output_tokens"] for item in retry_outputs]),
                "wall_seconds": inference["retry"]["stage_wall_seconds"],
                "gpu_seconds": inference["retry"]["stage_gpu_seconds"],
                "valid_json_outputs": sum(
                    is_valid_json(item["output_text"]) for item in retry_outputs
                ),
            }
        ),
        "batches": inference["batches"],
        "calls": [
            {
                "request": request,
                "initial_response": next(
                    item
                    for item in initial_outputs
                    if item["request_id"] == request["request_id"]
                ),
                "final_response": output_by_id[request["request_id"]],
            }
            for request in requests
        ],
    }


def is_valid_json(text: str) -> bool:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict)


def infer_with_json_repair(
    runner: LocalDataParallelRunner,
    requests: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    max_input_tokens: int,
    eligible_devices: list[str] | None = None,
) -> dict[str, Any]:
    initial = runner.infer(
        requests,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
        eligible_devices=eligible_devices,
    )
    invalid = [
        (request, output)
        for request, output in zip(requests, initial["outputs"], strict=True)
        if not is_valid_json(output["output_text"])
    ]
    retry = None
    final_by_id = {item["request_id"]: item for item in initial["outputs"]}
    if invalid:
        retry_requests = [
            build_json_repair_request(request, output["output_text"], 1)
            for request, output in invalid
        ]
        retry = runner.infer(
            retry_requests,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens,
        )
        for retry_request, retry_output in zip(
            retry_requests, retry["outputs"], strict=True
        ):
            original_id = retry_request["original_request_id"]
            repaired = dict(retry_output)
            repaired["repair_request_id"] = repaired["request_id"]
            repaired["request_id"] = original_id
            repaired["repaired_after_validation_failure"] = True
            final_by_id[original_id] = repaired
    outputs = [final_by_id[request["request_id"]] for request in requests]
    return {
        "outputs": outputs,
        "initial": initial,
        "retry": retry,
        "batches": initial["batches"] + ([] if retry is None else retry["batches"]),
        "stage_wall_seconds": initial["stage_wall_seconds"]
        + (0.0 if retry is None else retry["stage_wall_seconds"]),
        "stage_gpu_seconds": initial["stage_gpu_seconds"]
        + (0.0 if retry is None else retry["stage_gpu_seconds"]),
        "active_instances": initial["active_instances"],
        "eligible_devices": initial["eligible_devices"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    source = json.loads((work / "ops_lite_prompt_source.json").read_text(encoding="utf-8"))
    probe = config["phase0_5"]["ops_lite_prompt_probe"]
    max_outputs = probe["max_output_tokens"]
    context = multiprocessing.get_context("spawn")
    layers = []
    overall_started = time.perf_counter()
    runner = LocalDataParallelRunner(config, context)

    def checkpoint(status: str) -> None:
        partial = {
            "schema_version": 1,
            "status": status,
            "config_path": str(config_path),
            "source": {
                "case_id": source["case_id"],
                "window": source["window"],
                "service_count": source["service_count"],
            },
            "layers": layers,
        }
        (work / "ops_lite_prompt_probe_partial.json").write_text(
            json.dumps(partial, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    try:
        runner.start()
        l1_requests = build_l1_requests(source)
        l1_inference = infer_with_json_repair(
            runner,
            l1_requests,
            max_new_tokens=int(max_outputs["L1"]),
            max_input_tokens=int(probe["max_input_tokens"]),
        )
        layers.append(layer_record("L1", l1_requests, l1_inference, int(max_outputs["L1"])))
        checkpoint("L1_complete")
        l1_outputs = {
            item["request_id"]: item["output_text"] for item in l1_inference["outputs"]
        }

        l2_requests = build_l2_requests(source)
        l2_inference = infer_with_json_repair(
            runner,
            l2_requests,
            max_new_tokens=int(max_outputs["L2"]),
            max_input_tokens=int(probe["max_input_tokens"]),
        )
        layers.append(layer_record("L2", l2_requests, l2_inference, int(max_outputs["L2"])))
        checkpoint("L2_complete")
        l2_output = l2_inference["outputs"][0]["output_text"]

        l3_requests = build_l3_requests(source, l1_outputs, l2_output)
        l3_inference = infer_with_json_repair(
            runner,
            l3_requests,
            max_new_tokens=int(max_outputs["L3"]),
            max_input_tokens=int(probe["max_input_tokens"]),
        )
        layers.append(layer_record("L3", l3_requests, l3_inference, int(max_outputs["L3"])))
        checkpoint("L3_complete")
        l3_outputs = {
            item["request_id"]: item["output_text"] for item in l3_inference["outputs"]
        }

        l4_requests = build_l4_requests(source, l2_output, l3_outputs)
        l4_inference = infer_with_json_repair(
            runner,
            l4_requests,
            max_new_tokens=int(max_outputs["L4"]),
            max_input_tokens=int(probe["max_input_tokens"]),
            eligible_devices=[
                str(value)
                for value in config["inference"]["data_parallel"]["long_context_devices"]
            ],
        )
        layers.append(layer_record("L4", l4_requests, l4_inference, int(max_outputs["L4"])))
        checkpoint("L4_complete")
        l4_output = l4_inference["outputs"][0]["output_text"]

        l5_requests = build_l5_requests(source, l4_output)
        l5_inference = infer_with_json_repair(
            runner,
            l5_requests,
            max_new_tokens=int(max_outputs["L5"]),
            max_input_tokens=int(probe["max_input_tokens"]),
        )
        layers.append(layer_record("L5", l5_requests, l5_inference, int(max_outputs["L5"])))
        checkpoint("complete")
    finally:
        runner.close()
    total_wall = time.perf_counter() - overall_started

    generation_gpu_seconds = sum(layer["stage_gpu_seconds"] for layer in layers)
    sequential_stage_wall = sum(layer["stage_wall_seconds"] for layer in layers)
    load_gpu_seconds = sum(
        metadata["load_seconds"] for metadata in runner.worker_metadata.values()
    )
    result = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "model": config["models"]["expensive_operator"],
        "backend": {
            "instances": len(runner.devices),
            "devices": runner.devices,
            "routing": config["inference"]["data_parallel"]["routing"],
            "worker_metadata": runner.worker_metadata,
            "cache_bypassed": True,
        },
        "source": {
            "case_id": source["case_id"],
            "window": source["window"],
            "service_count": source["service_count"],
            "source_rows": source["source_rows"],
            "ground_truth_excluded_from_prompts": source["ground_truth_excluded_from_prompts"],
            "source_file": str(work / "ops_lite_prompt_source.json"),
        },
        "full_oracle_window": {
            "call_count": sum(layer["call_count"] for layer in layers),
            "generation_gpu_seconds": generation_gpu_seconds,
            "generation_gpu_hours": generation_gpu_seconds / 3600,
            "sequential_stage_wall_seconds": sequential_stage_wall,
            "end_to_end_wall_seconds_including_eight_model_loads": total_wall,
            "one_time_model_load_gpu_seconds": load_gpu_seconds,
        },
        "layers": layers,
    }
    output = work / "ops_lite_prompt_probe.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
