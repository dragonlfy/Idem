#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_determinism_probe import build_inputs  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.inference import partition_requests  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--diagnostic-repeats", type=int)
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    probe = config["determinism"]
    dp = config["inference"]["data_parallel"]
    devices = [str(value) for value in dp["devices"]]
    if not dp["enabled"] or len(devices) != int(dp["instances"]):
        raise ValueError("Enabled data_parallel devices must match instances")
    if len(devices) != 8:
        raise ValueError("Phase 0.5 gate requires exactly eight instances")
    repeats = (
        int(args.diagnostic_repeats)
        if args.diagnostic_repeats is not None
        else int(probe["repeats"])
    )
    if repeats < 2:
        raise ValueError("repeats must be at least two")
    run_kind = "diagnostic" if args.diagnostic_repeats is not None else "full"

    inputs = build_inputs(int(probe["num_inputs"]), int(probe["seed"]))
    shards = partition_requests(
        inputs, devices, fixed_instance_count=int(dp["fixed_instance_count"])
    )
    if any(not shard for shard in shards.values()):
        raise RuntimeError("Every configured instance must receive at least one request")

    work = Path(config["paths"]["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "routing": dp["routing"],
        "devices": devices,
        "assignments": {
            device: [item["input_id"] for item in shard]
            for device, shard in shards.items()
        },
    }
    manifest["assignment_sha256"] = hashlib.sha256(
        json.dumps(
            manifest["assignments"], sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    manifest_path = work / "determinism_dp8_routing.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )

    backend_python = config["environment"]["backend_python"]
    worker_script = PROJECT_ROOT / "scripts/run_transformers_determinism_probe.py"
    started = time.perf_counter()
    processes: list[tuple[str, subprocess.Popen[str], Any, Path]] = []
    for worker_index, device in enumerate(devices):
        numeric_ids = ",".join(
            str(int(item["input_id"].rsplit("-", 1)[1]))
            for item in shards[device]
        )
        tag = f"dp8_{run_kind}_worker_{worker_index:02d}_gpu_{device}"
        log_path = work / f"determinism_transformers_diagnostic_{tag}.log"
        log_handle = log_path.open("w", encoding="utf-8")
        command = [
            backend_python,
            str(worker_script),
            "--config",
            str(config_path),
            "--diagnostic-repeats",
            str(repeats),
            "--diagnostic-tag",
            tag,
            "--diagnostic-input-ids",
            numeric_ids,
            "--gpu-device",
            device,
        ]
        worker_env = os.environ.copy()
        cpu_threads = str(dp["cpu_threads_per_instance"])
        worker_env.update(
            {
                "OMP_NUM_THREADS": cpu_threads,
                "MKL_NUM_THREADS": cpu_threads,
                "OPENBLAS_NUM_THREADS": cpu_threads,
                "NUMEXPR_NUM_THREADS": cpu_threads,
            }
        )
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=worker_env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append((tag, process, log_handle, log_path))
        print(
            json.dumps(
                {
                    "worker_started": tag,
                    "physical_gpu": device,
                    "shard_size": len(shards[device]),
                }
            ),
            flush=True,
        )

    failed: list[dict[str, Any]] = []
    worker_results = []
    try:
        for tag, process, log_handle, log_path in processes:
            returncode = process.wait()
            log_handle.close()
            if returncode != 0:
                failed.append(
                    {"worker": tag, "returncode": returncode, "log": str(log_path)}
                )
                continue
            result_path = work / f"determinism_transformers_diagnostic_{tag}_results.json"
            worker_results.append(json.loads(result_path.read_text(encoding="utf-8")))
            print(json.dumps({"worker_completed": tag}), flush=True)
    finally:
        for _, process, log_handle, _ in processes:
            if process.poll() is None:
                process.terminate()
            if not log_handle.closed:
                log_handle.close()
    wall_seconds = time.perf_counter() - started
    if failed:
        raise RuntimeError(f"One or more data-parallel workers failed: {failed}")

    summaries: dict[str, dict[str, Any]] = {}
    for worker in worker_results:
        for item in worker["inputs"]:
            if item["input_id"] in summaries:
                raise RuntimeError(f"Duplicate merged result: {item['input_id']}")
            summaries[item["input_id"]] = item
    if set(summaries) != {item["input_id"] for item in inputs}:
        raise RuntimeError("Merged result IDs do not exactly cover the 200 inputs")

    ordered = [summaries[item["input_id"]] for item in inputs]
    total_instances = sum(item["observations"] for item in ordered)
    reference_matches = sum(item["reference_match_count"] for item in ordered)
    unanimous_inputs = sum(bool(item["unanimous"]) for item in ordered)

    single_path = work / "determinism_results.json"
    cross_config = {"available": single_path.is_file()}
    if single_path.is_file():
        single = json.loads(single_path.read_text(encoding="utf-8"))
        single_by_id = {item["input_id"]: item for item in single["inputs"]}
        exact = []
        for item in ordered:
            prior = single_by_id[item["input_id"]]
            exact.append(
                item["reference_text"] == prior["reference_text"]
                and item["reference_token_ids"] == prior["reference_token_ids"]
            )
        cross_config.update(
            {
                "reference_file": str(single_path),
                "exact_match_inputs": sum(exact),
                "input_count": len(exact),
                "exact_match_rate": sum(exact) / len(exact),
                "note": (
                    "This compares different batch compositions and GPU architectures; "
                    "it is stronger than the fixed-route Phase 0.5 gate but is not required by it."
                ),
            }
        )

    worker_summaries = []
    occupied_seconds = 0.0
    for worker in worker_results:
        worker_time = (
            worker["timing"]["model_load_seconds"]
            + worker["timing"]["generation_total_seconds"]
        )
        occupied_seconds += worker_time
        worker_summaries.append(
            {
                "physical_gpu_id": worker["backend"]["physical_gpu_id"],
                "device_name": worker["backend"]["cuda_device_name"],
                "input_count": worker["design"]["num_inputs"],
                "repeats": worker["design"]["repeats"],
                "aggregate": worker["aggregate"],
                "model_load_seconds": worker["timing"]["model_load_seconds"],
                "generation_total_seconds": worker["timing"]["generation_total_seconds"],
            }
        )

    aggregate = {
        "input_count": len(ordered),
        "total_output_instances": total_instances,
        "unanimous_input_count": unanimous_inputs,
        "per_input_unanimity_rate": unanimous_inputs / len(ordered),
        "reference_matching_output_instances": reference_matches,
        "instance_exact_match_rate": reference_matches / total_instances,
    }
    result = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": f"{run_kind}_data_parallel_gate",
        "config_path": str(config_path),
        "model": config["models"]["expensive_operator"],
        "design": {
            "num_instances": len(devices),
            "devices": devices,
            "routing": dp["routing"],
            "routing_manifest": str(manifest_path),
            "routing_assignment_sha256": manifest["assignment_sha256"],
            "num_inputs": len(inputs),
            "repeats": repeats,
            "total_physical_generations": len(inputs) * repeats,
            "fixed_route_within_gate": True,
            "cache_bypassed": True,
        },
        "aggregate": aggregate,
        "cross_config_reference_comparison": cross_config,
        "timing": {
            "wall_seconds": wall_seconds,
            "worker_load_plus_generation_gpu_seconds": occupied_seconds,
            "worker_load_plus_generation_gpu_hours": occupied_seconds / 3600,
            "eight_device_allocated_gpu_hours": wall_seconds * len(devices) / 3600,
        },
        "workers": sorted(worker_summaries, key=lambda item: int(item["physical_gpu_id"])),
        "inputs": ordered,
    }
    output = work / (
        "determinism_dp8_diagnostic_results.json"
        if args.diagnostic_repeats is not None
        else "determinism_dp8_results.json"
    )
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({"output": str(output), "aggregate": aggregate}), flush=True)


if __name__ == "__main__":
    main()
