#!/usr/bin/env python3
"""Phase 0.7.2/0.7.3/0.7.4: run the ops sweep matrix.

Every window of every condition goes through L1 -> L2 -> L3 under the ``fixed``
batch shape. All windows of one service within a condition are pinned to a
single instance, so a delta between adjacent windows cannot absorb the
cross-instance reproducibility floor.
"""
from __future__ import annotations

import argparse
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
from svm.inference import pair_stable_request_id, stable_instance_index  # noqa: E402
from svm.local_dp import LocalDataParallelRunner  # noqa: E402
from svm.ops_prompts import (  # noqa: E402
    build_l1_requests,
    build_l2_requests,
    build_l3_requests,
)
from svm.pipeline import infer_with_json_repair, layer_record  # noqa: E402


def pin(requests: list[dict[str, Any]], condition_key: str, instances: int):
    """Rewrite request ids so each logical unit keeps one instance.

    Returns the rewritten requests plus a map from new id back to the original,
    because downstream layers address upstream artifacts by their logical id.
    """
    original_by_new: dict[str, str] = {}
    pinned = []
    for request in requests:
        original = request["request_id"]
        unit = original.rsplit(":", 1)[-1]
        target = stable_instance_index(f"{condition_key}:{unit}", instances)
        new_id = pair_stable_request_id(original, target, instances)
        item = dict(request)
        item["request_id"] = new_id
        original_by_new[new_id] = original
        pinned.append(item)
    return pinned, original_by_new


def run_window(
    runner: LocalDataParallelRunner,
    source: dict[str, Any],
    max_outputs: dict[str, Any],
    max_input_tokens: int,
    condition_key: str,
    instances: int,
    strip_window_provenance: bool = False,
) -> dict[str, Any]:
    layers = []

    l1_requests, l1_map = pin(
        build_l1_requests(source, "v2", strip_window_provenance),
        condition_key,
        instances,
    )
    l1_inference = infer_with_json_repair(
        runner,
        l1_requests,
        max_new_tokens=int(max_outputs["L1"]),
        max_input_tokens=max_input_tokens,
    )
    layers.append(layer_record("L1", l1_requests, l1_inference, int(max_outputs["L1"])))
    l1_outputs = {
        l1_map[item["request_id"]]: item["output_text"]
        for item in l1_inference["outputs"]
    }

    l2_requests, _ = pin(build_l2_requests(source), condition_key, instances)
    l2_inference = infer_with_json_repair(
        runner,
        l2_requests,
        max_new_tokens=int(max_outputs["L2"]),
        max_input_tokens=max_input_tokens,
    )
    layers.append(layer_record("L2", l2_requests, l2_inference, int(max_outputs["L2"])))
    l2_output = l2_inference["outputs"][0]["output_text"]

    l3_requests, l3_map = pin(
        build_l3_requests(
            source, l1_outputs, l2_output, "v2", strip_window_provenance
        ),
        condition_key,
        instances,
    )
    l3_inference = infer_with_json_repair(
        runner,
        l3_requests,
        max_new_tokens=int(max_outputs["L3"]),
        max_input_tokens=max_input_tokens,
    )
    layers.append(layer_record("L3", l3_requests, l3_inference, int(max_outputs["L3"])))

    # Restore logical ids so the analysis addresses services, not routing salt.
    for record, mapping in ((layers[0], l1_map), (layers[2], l3_map)):
        for call in record["calls"]:
            call["request"]["request_id"] = mapping[call["request"]["request_id"]]
            call["final_response"]["request_id"] = mapping.get(
                call["final_response"]["request_id"],
                call["final_response"]["request_id"],
            )
    return {"layers": layers}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", default="ops_sweep_sources.json")
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated segment:slide:precision keys to run.",
    )
    parser.add_argument(
        "--strip-window-provenance",
        action="store_true",
        help="Remove window id/start/end/offset from prompt bodies.",
    )
    parser.add_argument("--output", default="ops_sweep_probe.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    probe = config["phase0_5"]["ops_lite_prompt_probe"]
    max_outputs = probe["max_output_tokens"]
    max_input_tokens = int(probe["max_input_tokens"])
    work = Path(config["paths"]["work_dir"])
    payload = json.loads((work / args.sources).read_text(encoding="utf-8"))
    instances = int(config["inference"]["data_parallel"]["fixed_instance_count"])

    if config["inference"]["data_parallel"]["batch_shape_policy"] != "fixed":
        raise ValueError("0.7.2-0.7.4 require batch_shape_policy=fixed")

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)
    results: list[dict[str, Any]] = []
    started = time.perf_counter()

    def checkpoint() -> None:
        (work / args.output).write_text(
            json.dumps(
                {"schema_version": 1, "status": "partial", "conditions": results},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    try:
        runner.start()
        wanted = (
            None
            if not args.only
            else {item.strip() for item in args.only.split(",")}
        )
        for condition in payload["conditions"]:
            selector = (
                f"{condition['segment']}:{condition['slide_s']}:{condition['precision']}"
            )
            if wanted is not None and selector not in wanted:
                continue
            key = (
                f"{condition['segment']}-s{condition['slide_s']}-"
                f"{condition['precision']}"
            )
            windows = []
            for source in condition["windows"]:
                result = run_window(
                    runner,
                    source,
                    max_outputs,
                    max_input_tokens,
                    key,
                    instances,
                    args.strip_window_provenance,
                )
                windows.append({"source": source, "layers": result["layers"]})
            results.append(
                {
                    "segment": condition["segment"],
                    "slide_s": condition["slide_s"],
                    "precision": condition["precision"],
                    "window_size_s": condition["window_size_s"],
                    "raw_overlap_fraction": condition["raw_overlap_fraction"],
                    "strip_window_provenance": bool(args.strip_window_provenance),
                    "windows": windows,
                }
            )
            checkpoint()
            print(f"condition {key} complete", flush=True)
    finally:
        runner.close()

    out = {
        "schema_version": 1,
        "status": "complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "backend": {
            "batch_shape_policy": runner.batch_shape_policy,
            "sequence_buckets": runner.sequence_buckets,
            "rows_by_bucket": runner.fixed_rows_by_bucket,
            "worker_metadata": runner.worker_metadata,
        },
        "wall_seconds": time.perf_counter() - started,
        "conditions": results,
    }
    output = work / args.output
    output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
