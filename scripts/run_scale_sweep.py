#!/usr/bin/env python3
"""F14: artifact noise versus model scale.

The central negative result so far is that a 9B artifact flips its decision
projection on ~32% of provably null input changes, which caps any semantic
estimator. The question this answers is whether that is a property of the
approach or of the model: if stability climbs steeply with scale, the method
becomes viable above some model size; if it is flat, the premise needs
rethinking.

Each model runs the *same* null-perturbation pairs under the same determinism
discipline, one model instance per device, no tensor parallelism.
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from analyze_projections import project  # noqa: E402
from svm.cache import sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.inference import pair_stable_request_id, stable_instance_index  # noqa: E402

MODELS = [
    ("Qwen3.5-0.8B", "/storage/models/Qwen/Qwen3.5-0.8B", 0.8),
    ("Qwen3.5-2B", "/storage/models/Qwen/Qwen3.5-2B", 2.0),
    ("Qwen3.5-4B", "/storage/models/Qwen/Qwen3.5-4B", 4.0),
    ("Qwen3.5-9B", "/storage/models/Qwen/Qwen3.5-9B", 9.0),
    ("Qwen3.5-27B", "/storage/models/Qwen/Qwen3.5-27B", 27.0),
]

# F15 varies the model while holding the null pairs, the projection and the
# determinism discipline fixed. Each entry changes exactly one thing against
# Qwen3.5-27B so the axis it tests is unambiguous.
MODEL_CHANGE_AXES = [
    # generation: same parameter count, one generation newer
    ("Qwen3.6-27B", "/storage/models/Qwen/Qwen3.6-27B", 27.0, "generation"),
    # architecture: mixture of experts at a comparable footprint
    ("Qwen3.5-35B-A3B", "/storage/models/Qwen/Qwen3.5-35B-A3B", 35.0, "architecture"),
]
MODELS_BY_NAME = {name: (name, path, billions) for name, path, billions in MODELS}
MODELS_BY_NAME.update(
    {name: (name, path, billions) for name, path, billions, _ in MODEL_CHANGE_AXES}
)


def wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    phat = successes / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = z * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return [round(max(0.0, centre - margin), 6), round(min(1.0, centre + margin), 6)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="delta_events.json")
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--models", default="")
    parser.add_argument("--null-limit", type=int, default=320)
    parser.add_argument("--substantive-limit", type=int, default=0)
    parser.add_argument("--output", default="scale_sweep.json")
    # The request id determines routing, so it depends on the instance count.
    # A run with a different instance count must therefore write its own events
    # file rather than overwrite the one earlier probes are keyed by.
    parser.add_argument("--events-out", default="scale_sweep_events.json")
    args = parser.parse_args()

    base_config, _ = load_config(args.config)
    work = Path(PROJECT_ROOT / "work")
    # ";" separates instances, "," separates the devices *within* one instance.
    # "0,1;2,3" is two instances of a model too large for one card; "0,1,2,3" is
    # the usual four independent instances.
    separator = ";" if ";" in args.devices else ","
    devices = [item.strip() for item in args.devices.split(separator) if item.strip()]
    instances = len(devices)
    selected = (
        [MODELS_BY_NAME[name] for name in args.models.split(",") if name in MODELS_BY_NAME]
        if args.models
        else MODELS
    )
    if args.models and len(selected) != len(args.models.split(",")):
        unknown = set(args.models.split(",")) - set(MODELS_BY_NAME)
        raise SystemExit(f"unknown model(s): {sorted(unknown)}")

    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    by_id = {item["request_id"]: item["request"] for item in payload["requests"]}
    kinds = {"null_rename": args.null_limit, "substantive": args.substantive_limit}
    taken: dict[str, int] = {key: 0 for key in kinds}
    events: list[dict[str, Any]] = []
    requests: dict[str, dict[str, Any]] = {}
    for event in payload["events"]:
        kind = event["kind"]
        if kind not in kinds or taken[kind] >= kinds[kind]:
            continue
        target = stable_instance_index(
            f"{kind}:{event['repository']}:{event['path']}:{event['before_request_id']}",
            instances,
        )
        item = dict(event)
        for side in ("before", "after"):
            request = dict(by_id[event[f"{side}_request_id"]])
            body = "\n".join(message["content"] for message in request["messages"])
            new_id = pair_stable_request_id(
                f"C1:{event['repository']}:{event['path']}@{sha256_text(body)[:12]}",
                target,
                instances,
            )
            request["request_id"] = new_id
            requests[new_id] = request
            item[f"{side}_request_id"] = new_id
        events.append(item)
        taken[kind] += 1

    events_path = work / args.events_out
    events_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "events": events,
                "requests": [
                    {"request_id": key, "request": value}
                    for key, value in sorted(requests.items())
                ],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"events={len(events)} {taken} prompts={len(requests)}", flush=True)

    results = []
    for name, path, billions in selected:
        config = copy.deepcopy(base_config)
        config["models"]["expensive_operator"] = {"id": name, "path": path}
        dp = config["inference"]["data_parallel"]
        dp["devices"] = devices
        dp["instances"] = instances
        dp["fixed_instance_count"] = instances
        dp["long_context_devices"] = devices
        dp["long_context_fixed_instance_count"] = instances
        config_path = work / f"config_scale_{name}.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        probe_out = f"scale_probe_{name}.json"
        # Stream rather than capture: a multi-hour run has to be observable
        # while it runs, and captured output only arrives after it is over.
        probe_log = work / f"scale_probe_{name}.log"
        started = time.perf_counter()
        with probe_log.open("w", encoding="utf-8") as handle:
            subprocess.run(
                [
                    str(Path(base_config["environment"]["backend_python"])),
                    str(PROJECT_ROOT / "scripts" / "run_code_delta_probe.py"),
                    "--config", str(config_path),
                    "--events", args.events_out,
                    "--output", probe_out,
                ],
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        elapsed = time.perf_counter() - started
        if not (work / probe_out).exists():
            tail = probe_log.read_text(encoding="utf-8", errors="replace")[-1500:]
            print(f"{name}: FAILED after {elapsed:.0f}s\n{tail}", flush=True)
            results.append({"model": name, "billions": billions, "failed": True})
            continue

        probe = json.loads((work / probe_out).read_text(encoding="utf-8"))
        artifacts = probe["artifacts"]
        stable = comparable = repaired = invalid = 0
        for event in events:
            if event["kind"] != "null_rename":
                continue
            before = artifacts.get(event["before_request_id"])
            after = artifacts.get(event["after_request_id"])
            if before is None or after is None:
                continue
            if not (before["valid_json"] and after["valid_json"]):
                invalid += 1
                continue
            if before.get("repaired") or after.get("repaired"):
                repaired += 1
                continue
            left = project("P5_static_deps", before["output_text"])
            right = project("P5_static_deps", after["output_text"])
            if left is None or right is None:
                continue
            comparable += 1
            stable += left == right
        entry = {
            "model": name,
            "billions": billions,
            "null_pairs": comparable,
            "stable": stable,
            "stability": round(stable / comparable, 6) if comparable else None,
            "stability_ci95": wilson(stable, comparable),
            "excluded_invalid_json": invalid,
            "excluded_repaired": repaired,
            "valid_json_rate": round(
                probe["valid_json_outputs"] / probe["prompts"], 6
            ),
            "gpu_seconds": round(probe["stage_gpu_seconds"], 1),
            "gpu_hours": round(probe["stage_gpu_seconds"] / 3600, 3),
            "wall_seconds": round(elapsed, 1),
        }
        results.append(entry)
        print(
            f"{name:18s} stability={entry['stability']} CI{entry['stability_ci95']} "
            f"n={comparable} valid_json={entry['valid_json_rate']} "
            f"gpu_h={entry['gpu_hours']}",
            flush=True,
        )

    out = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "projection": "P5_static_deps",
        "devices": devices,
        "null_perturbation": "consistent rename of one function-local variable",
        "models": results,
    }
    (work / args.output).write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(work / args.output)


if __name__ == "__main__":
    main()
