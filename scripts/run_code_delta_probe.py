#!/usr/bin/env python3
"""Phase 0.7.1: run the deduplicated C1 prompts behind every code change event.

Uses the ``fixed`` batch shape, which the Phase 0.6 probe showed to be the only
policy that is both batched and composition-invariant, so artifact differences
here are attributable to the code change and not to who shared the batch.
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
from svm.local_dp import LocalDataParallelRunner  # noqa: E402
from svm.pipeline import infer_with_json_repair, is_valid_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="code_delta_events.json")
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    # A run of several hours with no output cannot be told apart from a
    # hung one, and gives no basis for estimating how long it has left.
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--output", default="code_delta_probe.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    requests = [item["request"] for item in payload["requests"]]

    policy = config["inference"]["data_parallel"]["batch_shape_policy"]
    if policy == "dynamic":
        raise ValueError(
            "delta measurement needs a cache-eligible, composition-invariant "
            "batch shape; 'dynamic' is neither"
        )

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)
    started = time.perf_counter()
    try:
        runner.start()
        result = infer_with_json_repair(
            runner,
            requests,
            max_new_tokens=int(args.max_output_tokens),
            max_input_tokens=int(
                config["phase0_5"]["ops_lite_prompt_probe"]["max_input_tokens"]
            ),
            progress_every=int(args.progress_every),
        )
    finally:
        runner.close()

    artifacts = {
        output["request_id"]: {
            "output_text": output["output_text"],
            "rendered_prompt_sha256": output["rendered_prompt_sha256"],
            "input_tokens": output["input_tokens"],
            "output_tokens": output["output_tokens"],
            "padded_sequence_width": output.get("padded_sequence_width"),
            "routed_instance_id": output["routed_instance_id"],
            "physical_gpu_id": output.get("physical_gpu_id"),
            # A repaired artifact is the answer to the repair prompt, not to
            # the file prompt, so it must not enter a semantic-delta pair.
            "repaired": bool(output.get("repaired_after_validation_failure")),
            "valid_json": is_valid_json(output["output_text"]),
            "hit_max_output_tokens": output["hit_max_output_tokens"],
        }
        for output in result["outputs"]
    }

    out = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "model": config["models"]["expensive_operator"],
        "backend": {
            "batch_shape_policy": runner.batch_shape_policy,
            "fixed_batch_rows": runner.fixed_batch_rows,
            "sequence_buckets": runner.sequence_buckets,
            "routing_version": config["inference"]["data_parallel"]["routing_version"],
            "worker_metadata": runner.worker_metadata,
        },
        "wall_seconds": time.perf_counter() - started,
        "stage_gpu_seconds": result["stage_gpu_seconds"],
        "prompts": len(requests),
        "valid_json_outputs": sum(item["valid_json"] for item in artifacts.values()),
        "hit_max_output_tokens": sum(
            item["hit_max_output_tokens"] for item in artifacts.values()
        ),
        "artifacts": artifacts,
    }
    output = work / args.output
    output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
