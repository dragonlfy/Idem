from __future__ import annotations

import json
import statistics
from typing import Any

from svm.ops_prompts import build_json_repair_request


def is_valid_json(text: str) -> bool:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return False
    return isinstance(value, dict)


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


def infer_with_json_repair(
    runner: Any,
    requests: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    max_input_tokens: int,
    progress_every: int = 0,
) -> dict[str, Any]:
    """Run a layer, then spend one extra call per syntactically invalid output.

    Routing is not a parameter here: every request has exactly one legal
    instance under the fixed-count policy, including the repair requests, which
    carry their own request ids and therefore their own fixed route.
    """
    initial = runner.infer(
        requests,
        max_new_tokens=max_new_tokens,
        max_input_tokens=max_input_tokens,
        progress_every=progress_every,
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
        "routing": initial["routing"],
        "cache_eligible": initial["cache_eligible"],
        "batch_shape_policy": initial["batch_shape_policy"],
    }


def layer_record(
    layer: str,
    requests: list[dict[str, Any]],
    inference: dict[str, Any],
    max_output_tokens: int,
    *,
    include_calls: bool = True,
) -> dict[str, Any]:
    outputs = inference["outputs"]
    valid_json = sum(is_valid_json(output["output_text"]) for output in outputs)
    initial_outputs = inference["initial"]["outputs"]
    retry_outputs = (
        inference["retry"]["outputs"] if inference["retry"] is not None else []
    )
    output_by_id = {item["request_id"]: item for item in outputs}
    record = {
        "layer": layer,
        "logical_artifact_count": len(requests),
        "call_count": len(requests) + len(retry_outputs),
        "initial_call_count": len(requests),
        "retry_call_count": len(retry_outputs),
        "max_output_tokens": max_output_tokens,
        "input_characters": describe(
            [item["input_characters"] for item in initial_outputs]
        ),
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
        "batch_shape_policy": inference["batch_shape_policy"],
        "cache_eligible": inference["cache_eligible"],
        "routing": inference["routing"],
        "retry": (
            None
            if not retry_outputs
            else {
                "input_tokens": describe(
                    [item["input_tokens"] for item in retry_outputs]
                ),
                "output_tokens": describe(
                    [item["output_tokens"] for item in retry_outputs]
                ),
                "wall_seconds": inference["retry"]["stage_wall_seconds"],
                "gpu_seconds": inference["retry"]["stage_gpu_seconds"],
                "valid_json_outputs": sum(
                    is_valid_json(item["output_text"]) for item in retry_outputs
                ),
            }
        ),
    }
    if include_calls:
        record["calls"] = [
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
        ]
    return record
