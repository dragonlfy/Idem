#!/usr/bin/env python3
"""Phase 0.6.1b: what does a cacheable batch shape cost, and is it actually stable?

The execution fingerprint pins ``batch_size``, which forces a choice:

* ``dynamic`` is the fastest and is what Phase 0.5 measured, but the executed
  shape depends on which requests happened to arrive together, so it cannot key
  a cache;
* ``per_request`` is trivially reproducible and trivially slow;
* ``fixed`` pads every batch to a declared rectangle, and is the only candidate
  that is both batched and reproducible.

For each policy this measures GPU cost and, more importantly, whether the same
request produces bit-identical output when the *other* requests in the run
change. A policy that fails that test cannot back an exact-reuse cache at all.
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
from svm.ops_prompts import build_l1_requests  # noqa: E402

POLICIES = ("dynamic", "per_request", "fixed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", default="informativeness_sources.json")
    parser.add_argument("--common", type=int, default=16)
    parser.add_argument("--extra", type=int, default=8)
    parser.add_argument("--output", default="batch_shape_probe.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    specs = json.loads((work / args.sources).read_text(encoding="utf-8"))["specs"]
    source = next(spec["source"] for spec in specs if spec["run_kind"] == "window")

    all_requests = build_l1_requests(source)
    common = all_requests[: args.common]
    extended = all_requests[: args.common + args.extra]
    max_tokens = int(
        config["phase0_5"]["ops_lite_prompt_probe"]["max_output_tokens"]["L1"]
    )
    max_input = int(config["phase0_5"]["ops_lite_prompt_probe"]["max_input_tokens"])
    context = multiprocessing.get_context("spawn")

    results = []
    for policy in POLICIES:
        policy_config = copy.deepcopy(config)
        policy_config["inference"]["data_parallel"]["batch_shape_policy"] = policy
        runner = LocalDataParallelRunner(policy_config, context)
        try:
            runner.start()
            run_a = runner.infer(
                copy.deepcopy(common),
                max_new_tokens=max_tokens,
                max_input_tokens=max_input,
            )
            run_b = runner.infer(
                copy.deepcopy(extended),
                max_new_tokens=max_tokens,
                max_input_tokens=max_input,
            )
            by_id_a = {item["request_id"]: item for item in run_a["outputs"]}
            by_id_b = {item["request_id"]: item for item in run_b["outputs"]}
            shared = sorted(set(by_id_a) & set(by_id_b))
            identical_text = sum(
                by_id_a[key]["output_text"] == by_id_b[key]["output_text"]
                for key in shared
            )
            identical_tokens = sum(
                by_id_a[key]["output_token_ids"] == by_id_b[key]["output_token_ids"]
                for key in shared
            )
            same_instance = sum(
                by_id_a[key]["routed_instance_id"] == by_id_b[key]["routed_instance_id"]
                for key in shared
            )
            gpu_seconds = run_a["stage_gpu_seconds"]
            results.append(
                {
                    "batch_shape_policy": policy,
                    "cache_eligible": runner.cache_eligible,
                    "declared_batch_rows": run_a["declared_batch_rows"],
                    "declared_sequence_width": run_a["declared_sequence_width"],
                    "run_a_requests": len(common),
                    "run_b_requests": len(extended),
                    "run_a_dispatched_batches": run_a["dispatched_batches"],
                    "run_b_dispatched_batches": run_b["dispatched_batches"],
                    "gpu_seconds_run_a": round(gpu_seconds, 6),
                    "gpu_seconds_per_call_run_a": round(gpu_seconds / len(common), 6),
                    "wall_seconds_run_a": round(run_a["stage_wall_seconds"], 6),
                    "shared_requests": len(shared),
                    # The gate: identical request, different neighbours.
                    "composition_invariant_text": identical_text,
                    "composition_invariant_token_ids": identical_tokens,
                    "composition_invariant_rate": round(
                        identical_tokens / len(shared), 6
                    ),
                    "same_instance": same_instance,
                    "routing_stable": same_instance == len(shared),
                }
            )
            print(
                f"{policy}: {results[-1]['gpu_seconds_per_call_run_a']} GPU-s/call, "
                f"composition-invariant {identical_tokens}/{len(shared)}",
                flush=True,
            )
        finally:
            runner.close()

    baseline = next(
        item for item in results if item["batch_shape_policy"] == "dynamic"
    )
    for item in results:
        item["cost_ratio_to_dynamic"] = round(
            item["gpu_seconds_per_call_run_a"]
            / baseline["gpu_seconds_per_call_run_a"],
            6,
        )

    payload = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "model": config["models"]["expensive_operator"],
        "note": (
            "composition_invariant_rate is the precondition for caching: it "
            "asks whether the same request yields the same tokens when the "
            "other requests in the run change."
        ),
        "policies": results,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
