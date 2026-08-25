#!/usr/bin/env python3
"""Why is the sharded 27B run not finishing? Time one generation at a time.

Two runs of the 27B point failed with zero batches returned inside the 1800s
queue timeout, which says a single generation is taking longer than half an
hour rather than the ~1 minute a 52 GB model at batch 1 should need. This
separates the two candidate causes by holding one variable fixed at a time:

  9B on one device      the configuration every other scale point used
  9B split over two     same model, same prompts, only layer sharding added
  27B split over two    the configuration that is failing

The first two differ only in sharding, so their ratio is the sharding penalty.
If that ratio is small, sharding is not the problem and the 27B cost is simply
the model; if it is large, sharding is unusable here and the 27B point needs a
different route to a single device.

Uses the real runner rather than a hand-rolled loop so the measurement reflects
the pipeline that actually runs, including the determinism discipline.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.local_dp import LocalDataParallelRunner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--devices", required=True, help='e.g. "0" or "0,1"')
    parser.add_argument("--events", default="scale_sweep_events_Qwen3.5-27B.json")
    parser.add_argument("--prompts", type=int, default=3)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    args = parser.parse_args()

    base, _ = load_config(args.config)
    work = Path(base["paths"]["work_dir"])

    config = json.loads(json.dumps(base))
    config["models"]["expensive_operator"] = {
        "id": args.model_id,
        "path": args.model_path,
    }
    dp = config["inference"]["data_parallel"]
    # One instance only: this measures the cost of a single generation, not
    # aggregate throughput.
    dp["devices"] = [args.devices]
    dp["instances"] = 1
    dp["fixed_instance_count"] = 1
    dp["long_context_devices"] = [args.devices]
    dp["long_context_fixed_instance_count"] = 1
    config_path = work / f"config_bench_{args.model_id}_{args.devices.replace(',', '-')}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    requests = [item["request"] for item in payload["requests"][: args.prompts]]
    # Every request must route to the single instance; with one instance the
    # fixed-modulus route sends everything there regardless of id.
    max_input = int(config["phase0_5"]["ops_lite_prompt_probe"]["max_input_tokens"])

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)
    load_started = time.perf_counter()
    runner.start()
    load_seconds = time.perf_counter() - load_started
    shards = len(args.devices.split(","))
    print(
        f"{args.model_id} on devices [{args.devices}] ({shards} shard(s)): "
        f"loaded in {load_seconds:.1f}s",
        flush=True,
    )
    try:
        timings = []
        for index, request in enumerate(requests):
            started = time.perf_counter()
            result = runner.infer(
                [request],
                max_new_tokens=int(args.max_output_tokens),
                max_input_tokens=max_input,
            )
            elapsed = time.perf_counter() - started
            output = result["outputs"][0]
            produced = len(output.get("output_token_ids") or [])
            timings.append(elapsed)
            print(
                f"  prompt {index + 1}/{len(requests)}: {elapsed:7.1f}s  "
                f"{produced:4d} new tokens  "
                f"{produced / elapsed if elapsed else 0:6.2f} tok/s",
                flush=True,
            )
        total = sum(timings)
        print(
            f"RESULT model={args.model_id} shards={shards} "
            f"mean={total / len(timings):.1f}s/prompt "
            f"load={load_seconds:.1f}s",
            flush=True,
        )
    finally:
        runner.close()


if __name__ == "__main__":
    main()
