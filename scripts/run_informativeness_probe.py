#!/usr/bin/env python3
"""Phase 0.6.2 evidence-dependence probe.

Runs L1/L2/L3 over several adjacent windows of one ops-lite case, plus two
controls:

* a **permutation control** in which paired services swap evidence bundles
  while keeping their own names, and
* a **granularity control** in which the same window is re-serialized at
  ``quantiles20`` instead of ``stats5``.

The point is not throughput. It is to find out whether the artifacts are a
function of the evidence at all, or whether the model is filling a template.
Batching is therefore pinned to ``per_request`` so that no artifact difference
can be blamed on batch composition.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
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
    build_l1_requests,
    build_l2_requests,
    build_l3_requests,
)
from svm.pipeline import infer_with_json_repair, layer_record  # noqa: E402


def permuted_source(source: dict[str, Any], pair_count: int) -> dict[str, Any]:
    """Swap evidence bundles between disjoint service pairs.

    Names, the service list and the trace topology are untouched: only the
    telemetry attached to a name moves. If the artifacts are evidence-driven,
    the artifact for A under the swap should resemble the real artifact for B;
    if they are template-driven, it will resemble the real artifact for A.
    """
    permuted = copy.deepcopy(source)
    services = list(source["services"])
    pairs = []
    for index in range(0, min(pair_count * 2, len(services) - len(services) % 2), 2):
        left, right = services[index], services[index + 1]
        pairs.append({"service": left, "evidence_from": right})
        pairs.append({"service": right, "evidence_from": left})
        permuted["service_evidence"][left] = copy.deepcopy(
            source["service_evidence"][right]
        )
        permuted["service_evidence"][right] = copy.deepcopy(
            source["service_evidence"][left]
        )
    # request_id carries the case id but the prompt body does not, so the
    # permuted run gets distinct ids without perturbing a single prompt byte
    # beyond the swapped evidence itself.
    permuted["case_id"] = f"{source['case_id']}#perm"
    permuted["permutation_pairs"] = pairs
    return permuted


def run_l1_l2_l3(
    runner: LocalDataParallelRunner,
    source: dict[str, Any],
    max_outputs: dict[str, Any],
    max_input_tokens: int,
    *,
    reuse_l2_output: str | None = None,
    prompt_version: str = "v1",
) -> dict[str, Any]:
    layers = []
    l1_requests = build_l1_requests(source, prompt_version)
    l1_inference = infer_with_json_repair(
        runner,
        l1_requests,
        max_new_tokens=int(max_outputs["L1"]),
        max_input_tokens=max_input_tokens,
    )
    layers.append(layer_record("L1", l1_requests, l1_inference, int(max_outputs["L1"])))
    l1_outputs = {
        item["request_id"]: item["output_text"] for item in l1_inference["outputs"]
    }

    if reuse_l2_output is None:
        l2_requests = build_l2_requests(source)
        l2_inference = infer_with_json_repair(
            runner,
            l2_requests,
            max_new_tokens=int(max_outputs["L2"]),
            max_input_tokens=max_input_tokens,
        )
        layers.append(
            layer_record("L2", l2_requests, l2_inference, int(max_outputs["L2"]))
        )
        l2_output = l2_inference["outputs"][0]["output_text"]
    else:
        l2_output = reuse_l2_output

    l3_requests = build_l3_requests(source, l1_outputs, l2_output, prompt_version)
    l3_inference = infer_with_json_repair(
        runner,
        l3_requests,
        max_new_tokens=int(max_outputs["L3"]),
        max_input_tokens=max_input_tokens,
    )
    layers.append(layer_record("L3", l3_requests, l3_inference, int(max_outputs["L3"])))
    return {"layers": layers, "l2_output": l2_output}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--sources",
        default="informativeness_sources.json",
        help="Prebuilt source file from build_informativeness_sources.py.",
    )
    parser.add_argument("--output", default="informativeness_probe.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    probe = config["phase0_5"]["ops_lite_prompt_probe"]
    max_outputs = probe["max_output_tokens"]
    max_input_tokens = int(probe["max_input_tokens"])
    work = Path(config["paths"]["work_dir"])
    source_payload = json.loads((work / args.sources).read_text(encoding="utf-8"))
    specs = source_payload["specs"]
    # The prompt contract follows the evidence contract: v2 prompts refer to
    # baseline fields that only v2 evidence contains.
    prompt_version = source_payload.get("evidence_version", "v1")

    if config["inference"]["data_parallel"]["batch_shape_policy"] != "per_request":
        raise ValueError(
            "The informativeness probe requires batch_shape_policy=per_request so "
            "that artifact differences cannot be attributed to batch composition"
        )

    runs: list[dict[str, Any]] = []
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)

    def checkpoint() -> None:
        (work / args.output).write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "partial",
                    "config_path": str(config_path),
                    "runs": runs,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    try:
        runner.start()
        baseline_l2: dict[int, str] = {}
        for spec in specs:
            reuse_offset = spec.get("reuse_l2_from_offset")
            result = run_l1_l2_l3(
                runner,
                spec["source"],
                max_outputs,
                max_input_tokens,
                reuse_l2_output=(
                    None if reuse_offset is None else baseline_l2.get(int(reuse_offset))
                ),
                prompt_version=prompt_version,
            )
            if spec["run_kind"] == "window":
                baseline_l2[int(spec["window_offset_s"])] = result["l2_output"]
            runs.append(
                {
                    "run_kind": spec["run_kind"],
                    "window_offset_s": spec["window_offset_s"],
                    "metric_granularity": spec["metric_granularity"],
                    "prompt_version": prompt_version,
                    "permutation_pairs": spec["source"].get("permutation_pairs"),
                    "source": spec["source"],
                    "layers": result["layers"],
                }
            )
            checkpoint()
            print(
                f"{spec['run_kind']} offset={spec['window_offset_s']} "
                f"granularity={spec['metric_granularity']} complete",
                flush=True,
            )
    finally:
        runner.close()

    payload = {
        "schema_version": 1,
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "model": config["models"]["expensive_operator"],
        "backend": {
            "instances": len(runner.devices),
            "devices": runner.devices,
            "routing": config["inference"]["data_parallel"]["routing"],
            "routing_version": config["inference"]["data_parallel"]["routing_version"],
            "batch_shape_policy": runner.batch_shape_policy,
            "worker_metadata": runner.worker_metadata,
            "cache_bypassed": True,
        },
        "prompt_version": prompt_version,
        "wall_seconds": time.perf_counter() - started,
        "runs": runs,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
