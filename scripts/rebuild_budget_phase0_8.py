#!/usr/bin/env python3
"""Phase 0.8.4: budget for the decided configuration.

Decided in Phase 0.7 review: code is the primary workload, RCAEval is dropped
entirely, ops-lite is a 2-case study at slide 30 s, and the batch shape is
``per_request``. This prices exactly that, with the normalization saving from
0.8.1 applied to the code candidate set.
"""
from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK = PROJECT_ROOT / "work"


def load(name: str) -> Any:
    path = WORK / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def sliding_window_count(duration_s: int, window_s: int, slide_s: int) -> int:
    return 0 if duration_s < window_s else (duration_s - window_s) // slide_s + 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-gpu-hours", type=float, default=300.0)
    parser.add_argument("--ops-cases", type=int, default=2)
    parser.add_argument("--ops-slide-s", type=int, default=30)
    parser.add_argument("--output", default="phase0_8_budget.json")
    args = parser.parse_args()

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    base = config["phase0_5"]["budget"]
    recommended = base["reduction_plans"]["recommended"]

    sweep = load("ops_sweep_probe.json")
    pilot = load("code_workload_pilot.json")
    ladder = load("batch_shape_probe_ladder.json")
    reference = load("cost_reference_probe.json")
    normalization = load("normalization_measurement.json")
    events = load("code_delta_events.json")
    if sweep is None or pilot is None:
        raise SystemExit("ops sweep and code pilot outputs are required")

    # Ops per-artifact cost was measured under `fixed`; the decided policy is
    # `per_request`, so rescale by the ratio the ladder probe measured in one
    # session.
    policies = {item["batch_shape_policy"]: item for item in (ladder or {}).get("policies", [])}
    fixed_ratio = policies.get("fixed", {}).get("cost_ratio_to_dynamic")
    per_request_ratio = policies.get("per_request", {}).get("cost_ratio_to_dynamic")
    rescale = (
        per_request_ratio / fixed_ratio
        if fixed_ratio and per_request_ratio
        else 1.0
    )

    per_layer: dict[str, list[float]] = {}
    for condition in sweep["conditions"]:
        for window in condition["windows"]:
            for record in window["layers"]:
                per_layer.setdefault(record["layer"], []).append(
                    record["stage_gpu_seconds"] / record["logical_artifact_count"]
                )
    layer_cost = {
        layer: statistics.fmean(values) * rescale for layer, values in per_layer.items()
    }
    phase0_5_probe = load("ops_lite_prompt_probe.json")
    services = int(phase0_5_probe["source"]["service_count"])
    phase0_5_layers = {
        item["layer"]: item["stage_gpu_seconds"] / item["logical_artifact_count"]
        for item in phase0_5_probe["layers"]
    }
    shared = [layer for layer in ("L1", "L2", "L3") if layer in layer_cost]
    inflation = sum(layer_cost[layer] for layer in shared) / sum(
        phase0_5_layers[layer] for layer in shared
    )
    window_seconds = (
        services * layer_cost["L1"]
        + layer_cost["L2"]
        + services * layer_cost["L3"]
        + (phase0_5_layers["L4"] + phase0_5_layers["L5"]) * inflation
    )
    artifact_seconds = window_seconds / (2 * services + 3)
    code_multiplier = reference["measured_code_multiplier"] if reference else 1.5

    # Normalization removes cosmetic edits from the candidate set entirely.
    cosmetic_share = 0.0
    if events:
        totals = {}
        for item in events["per_repository"]:
            for change_type, count in item["change_type_counts_total"].items():
                totals[change_type] = totals.get(change_type, 0) + count
        every = sum(totals.values())
        cosmetic = totals.get("comment_only", 0) + totals.get("whitespace_only", 0)
        cosmetic_share = cosmetic / every if every else 0.0
    absorbed_fraction = 0.0
    if normalization:
        strict = normalization["levels"]["whitespace_comments"]
        absorbed_fraction = cosmetic_share * (strict["cosmetic_absorption_rate"] or 0.0)

    repos = {item["repository"]: item for item in pilot["repositories"]}
    mixes = {
        "code_primary_small_medium": ["express", "requests"],
        "code_primary_all_three": sorted(repos),
    }

    scenarios = []
    for name, members in mixes.items():
        files = round(statistics.fmean(repos[item]["head_source_files"] for item in members))
        modules = round(statistics.fmean(repos[item]["head_modules"] for item in members))
        changed = max(1, round(statistics.fmean(
            repos[item]["changed_source_files_per_revision"]["mean"] for item in members)))
        dirty = max(1, round(statistics.fmean(
            repos[item]["dirty_modules_per_revision"]["mean"] for item in members)))
        repositories = int(recommended["code_repositories"])
        commits = int(recommended["commits_per_repository"])
        code_initial = files + modules + 2
        raw_misses = repositories * (code_initial + commits * (changed + dirty + 2))
        code_misses = raw_misses * (1 - absorbed_fraction)
        code_hours = code_misses * artifact_seconds * code_multiplier / 3600

        ops_windows = int(args.ops_cases) * int(base["ops_lite_intervals_per_case"]) * (
            sliding_window_count(
                int(base["ops_lite_interval_seconds"]),
                int(base["window_size_s"]),
                int(args.ops_slide_s),
            )
        )
        ops_hours = ops_windows * window_seconds / 3600

        candidates = code_misses + ops_windows * (2 * services + 3)
        proxy = candidates * artifact_seconds * float(base["proxy_gpu_cost_ratio_to_9b"]) / 3600
        judge_calls = candidates * float(base["judge_ambiguous_fraction"]) + int(
            recommended["judge_consistency_pairs"]
        ) * int(base["judge_consistency_repeats"])
        judge = judge_calls * artifact_seconds * float(base["judge_gpu_cost_ratio_to_9b"]) / 3600
        ablation = sum(
            int(recommended["model_ablation_artifacts"]) * artifact_seconds
            * code_multiplier * float(ratio) / 3600
            for ratio in base["size_ablation_gpu_cost_ratios_to_9b"].values()
        )
        change = sum(
            int(recommended["model_change_artifacts"]) * artifact_seconds
            * code_multiplier * float(ratio) / 3600
            for ratio in base["model_change_gpu_cost_ratios_to_9b"].values()
        )
        conversion = (
            int(recommended["cost_conversion_artifacts"]) * artifact_seconds
            * code_multiplier * float(base["cost_conversion_gpu_cost_ratio_to_9b"]) / 3600
        )
        components = {
            "code_oracle_misses": code_hours,
            "ops_oracle": ops_hours,
            "proxy_estimator": proxy,
            "main_judge": judge,
            "size_ablation": ablation,
            "model_change": change,
            "cost_conversion": conversion,
        }
        total = sum(components.values()) * (1 + float(base["budget_contingency_fraction"]))
        scenarios.append(
            {
                "name": name,
                "members": members,
                "ops_cases": int(args.ops_cases),
                "ops_slide_s": int(args.ops_slide_s),
                "ops_windows": ops_windows,
                "code_candidates_before_normalization": round(raw_misses),
                "code_candidates_after_normalization": round(code_misses),
                "components_gpu_hours": {k: round(v, 3) for k, v in components.items()},
                "total_gpu_hours": round(total, 3),
                "under_target": total <= float(args.target_gpu_hours),
            }
        )

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_gpu_hours": float(args.target_gpu_hours),
        "decided_configuration": {
            "primary_workload": "code_repositories",
            "rcaeval": "dropped",
            "ops_lite": f"case study, {args.ops_cases} cases, slide {args.ops_slide_s}s",
            "batch_shape_policy": "per_request",
        },
        "measured": {
            "ops_gpu_seconds_per_artifact_per_request": {
                layer: round(value, 4) for layer, value in layer_cost.items()
            },
            "ops_window_gpu_seconds": round(window_seconds, 2),
            "fixed_to_per_request_rescale": round(rescale, 4),
            "code_multiplier": code_multiplier,
            "cosmetic_share_of_code_edits": round(cosmetic_share, 6),
            "candidate_reduction_from_normalization": round(absorbed_fraction, 6),
        },
        "notes": [
            "Ops per-artifact cost was measured under `fixed` and rescaled to "
            f"`per_request` by {round(rescale, 3)}x from the same-session ladder probe; "
            "it was not re-measured directly under per_request.",
            "L4/L5 are priced from the Phase 0.5 probe scaled by the measured "
            "L1-L3 inflation, not measured directly.",
            "The ops L1 layer cost still reflects the 384-token truncation and "
            "its repair calls, so the ops figure is if anything pessimistic.",
            "RCAEval is excluded entirely per the Phase 0.7 decision.",
        ],
        "scenarios": scenarios,
    }
    output = WORK / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    for scenario in scenarios:
        print(
            f"{scenario['name']:28s} total={scenario['total_gpu_hours']:8.1f} "
            f"under_{args.target_gpu_hours:.0f}={scenario['under_target']}"
        )
    print(output)


if __name__ == "__main__":
    main()
