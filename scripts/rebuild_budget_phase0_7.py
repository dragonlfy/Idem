#!/usr/bin/env python3
"""Phase 0.7.6: budget under fixed batching and sliding windows.

Written self-contained rather than reusing the Phase 0.5 ``scenario_budget``,
because two of its structural assumptions no longer hold: ops windows now
overlap (so window count is a function of slide, not of window size), and the
ops side now has a measured exact-cache hit rate instead of an assumed zero.
Every term below is either measured or named as an assumption.
"""
from __future__ import annotations

import argparse
import json
import math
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
    """Windows produced by sliding a window of ``window_s`` across a segment."""
    if duration_s < window_s:
        return 0
    return (duration_s - window_s) // slide_s + 1


def ops_gpu_seconds_per_artifact(sweep_probe: dict[str, Any]) -> dict[str, float]:
    """Measured cost per logical artifact under the fixed batch shape.

    Taken from the sweep itself, so the price and the hit rate come from the
    same execution configuration; Phase 0.6's mistake was quoting a price from
    one policy and a hit rate from another.
    """
    per_layer: dict[str, list[float]] = {}
    for condition in sweep_probe["conditions"]:
        for window in condition["windows"]:
            for record in window["layers"]:
                per_layer.setdefault(record["layer"], []).append(
                    record["stage_gpu_seconds"] / record["logical_artifact_count"]
                )
    return {
        layer: round(statistics.fmean(values), 6) for layer, values in per_layer.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-gpu-hours", type=float, default=350.0)
    parser.add_argument("--output", default="phase0_7_budget.json")
    args = parser.parse_args()

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    base = config["phase0_5"]["budget"]
    recommended = base["reduction_plans"]["recommended"]

    sweep_probe = load("ops_sweep_probe.json")
    sweep_analysis = load("ops_sweep_analysis.json")
    pilot = load("code_workload_pilot.json")
    code_delta = load("code_delta_analysis.json")
    reference = load("cost_reference_probe.json")
    if sweep_probe is None or sweep_analysis is None or pilot is None:
        raise SystemExit("ops sweep and code pilot outputs are required")

    layer_cost = ops_gpu_seconds_per_artifact(sweep_probe)
    # A five-layer ops window: 49 L1 + 1 L2 + 49 L3 + 1 L4 + 1 L5. The sweep
    # measured L1/L2/L3; L4 and L5 are priced from the Phase 0.5 probe scaled by
    # the same fixed/batched ratio, and that scaling is an assumption.
    phase0_5_probe = load("ops_lite_prompt_probe.json")
    services = int(phase0_5_probe["source"]["service_count"])
    phase0_5_layers = {
        item["layer"]: item["stage_gpu_seconds"] / item["logical_artifact_count"]
        for item in phase0_5_probe["layers"]
    }
    shared = [layer for layer in ("L1", "L2", "L3") if layer in layer_cost]
    fixed_vs_phase0_5 = sum(layer_cost[layer] for layer in shared) / sum(
        phase0_5_layers[layer] for layer in shared
    )
    window_cost_seconds = (
        services * layer_cost["L1"]
        + layer_cost["L2"]
        + services * layer_cost["L3"]
        + phase0_5_layers["L4"] * fixed_vs_phase0_5
        + phase0_5_layers["L5"] * fixed_vs_phase0_5
    )

    # Measured ops exact-cache hit rate per slide, pooled over L1 and L3.
    hit_by_slide: dict[int, float] = {}
    for condition in sweep_analysis["conditions"]:
        if condition["segment"] != "abnormal" or condition["precision"] != "full":
            continue
        rates = [
            condition["layers"][layer]["stage1_absorption_rate"]
            for layer in ("L1", "L3")
            if condition["layers"][layer]["stage1_absorption_rate"] is not None
        ]
        if rates:
            hit_by_slide[int(condition["slide_s"])] = statistics.fmean(rates)

    code_multiplier = (
        reference["measured_code_multiplier"] if reference else 1.5
    )
    repos = {item["repository"]: item for item in pilot["repositories"]}
    mixes = {
        "small_and_medium_only": ["express", "requests"],
        "pilot_mean": sorted(repos),
    }

    ops_cases = int(base["ops_lite_complete_cases"])
    intervals = int(base["ops_lite_intervals_per_case"])
    interval_seconds = int(base["ops_lite_interval_seconds"])
    window_s = int(base["window_size_s"])
    contingency = 1.0 + float(base["budget_contingency_fraction"])

    scenarios = []
    for mix_name, members in mixes.items():
        files = round(statistics.fmean(repos[item]["head_source_files"] for item in members))
        modules = round(statistics.fmean(repos[item]["head_modules"] for item in members))
        changed = max(
            1,
            round(
                statistics.fmean(
                    repos[item]["changed_source_files_per_revision"]["mean"]
                    for item in members
                )
            ),
        )
        dirty = max(
            1,
            round(
                statistics.fmean(
                    repos[item]["dirty_modules_per_revision"]["mean"] for item in members
                )
            ),
        )
        repositories = int(recommended["code_repositories"])
        commits = int(recommended["commits_per_repository"])
        code_initial = files + modules + 2
        code_incremental = changed + dirty + 2
        code_misses = repositories * (code_initial + commits * code_incremental)
        code_nominal = repositories * (commits + 1) * code_initial
        # Ops per-artifact price times the measured code/ops ratio.
        artifact_seconds = window_cost_seconds / (2 * services + 3)
        code_gpu_hours = code_misses * artifact_seconds * code_multiplier / 3600

        for slide in sorted(hit_by_slide):
            windows_per_interval = sliding_window_count(interval_seconds, window_s, slide)
            ops_windows = ops_cases * intervals * windows_per_interval
            hit_rate = hit_by_slide[slide]
            ops_gpu_hours = ops_windows * window_cost_seconds * (1 - hit_rate) / 3600
            ops_gpu_hours_no_cache = ops_windows * window_cost_seconds / 3600

            rca_cases = int(recommended["rcaeval_cases_per_system"])
            rca_artifacts = 0
            for duration, service_count in zip(
                base["rcaeval_case_duration_seconds"],
                base["rcaeval_service_counts"],
                strict=True,
            ):
                rca_windows = sliding_window_count(int(duration), window_s, slide)
                rca_artifacts += rca_cases * rca_windows * (2 * int(service_count) + 2)
            rca_gpu_hours = rca_artifacts * artifact_seconds * (1 - hit_rate) / 3600

            candidates = code_misses + ops_windows * (2 * services + 3) + rca_artifacts
            proxy = candidates * artifact_seconds * float(base["proxy_gpu_cost_ratio_to_9b"]) / 3600
            judge_calls = candidates * float(base["judge_ambiguous_fraction"]) + int(
                recommended["judge_consistency_pairs"]
            ) * int(base["judge_consistency_repeats"])
            judge = judge_calls * artifact_seconds * float(base["judge_gpu_cost_ratio_to_9b"]) / 3600
            ablation = sum(
                int(recommended["model_ablation_artifacts"])
                * artifact_seconds
                * code_multiplier
                * float(ratio)
                / 3600
                for ratio in base["size_ablation_gpu_cost_ratios_to_9b"].values()
            )
            change = sum(
                int(recommended["model_change_artifacts"])
                * artifact_seconds
                * code_multiplier
                * float(ratio)
                / 3600
                for ratio in base["model_change_gpu_cost_ratios_to_9b"].values()
            )
            conversion = (
                int(recommended["cost_conversion_artifacts"])
                * artifact_seconds
                * code_multiplier
                * float(base["cost_conversion_gpu_cost_ratio_to_9b"])
                / 3600
            )
            model_judge = (
                (
                    len(base["size_ablation_gpu_cost_ratios_to_9b"])
                    * int(recommended["model_ablation_artifacts"])
                    + len(base["model_change_gpu_cost_ratios_to_9b"])
                    * int(recommended["model_change_artifacts"])
                )
                * float(base["judge_ambiguous_fraction"])
                * artifact_seconds
                * code_multiplier
                * float(base["judge_gpu_cost_ratio_to_9b"])
                / 3600
            )

            components = {
                "code_oracle_misses": code_gpu_hours,
                "ops_oracle": ops_gpu_hours,
                "rcaeval_oracle": rca_gpu_hours,
                "proxy_estimator": proxy,
                "main_judge": judge,
                "size_ablation": ablation,
                "model_change": change,
                "model_change_judge": model_judge,
                "cost_conversion": conversion,
            }
            base_total = sum(components.values())
            total = base_total * contingency
            scenarios.append(
                {
                    "repository_mix": mix_name,
                    "mix_members": members,
                    "slide_s": slide,
                    "ops_windows": ops_windows,
                    "ops_windows_per_interval": windows_per_interval,
                    "ops_exact_cache_hit_rate": round(hit_rate, 6),
                    "ops_gpu_hours": round(ops_gpu_hours, 3),
                    "ops_gpu_hours_without_cache": round(ops_gpu_hours_no_cache, 3),
                    "code_cache_miss_artifacts": code_misses,
                    "code_nominal_full_oracle_calls": code_nominal,
                    "code_hit_rate": round(1 - code_misses / code_nominal, 6),
                    "components_gpu_hours": {
                        key: round(value, 3) for key, value in components.items()
                    },
                    "base_gpu_hours": round(base_total, 3),
                    "total_gpu_hours": round(total, 3),
                    "under_target": total <= float(args.target_gpu_hours),
                }
            )

    # A code-primary configuration: keep the code oracle at full size (it is
    # the cheap component), and demote ops and RCAEval to case studies at a
    # coarse slide. Built explicitly rather than swept, because the point is to
    # show what a feasible matrix looks like, not to search.
    code_primary = []
    for mix_name, members in mixes.items():
        files = round(statistics.fmean(repos[item]["head_source_files"] for item in members))
        modules = round(statistics.fmean(repos[item]["head_modules"] for item in members))
        changed = max(1, round(statistics.fmean(
            repos[item]["changed_source_files_per_revision"]["mean"] for item in members)))
        dirty = max(1, round(statistics.fmean(
            repos[item]["dirty_modules_per_revision"]["mean"] for item in members)))
        repositories = int(recommended["code_repositories"])
        commits = int(recommended["commits_per_repository"])
        code_initial = files + modules + 2
        code_misses = repositories * (code_initial + commits * (changed + dirty + 2))
        artifact_seconds = window_cost_seconds / (2 * services + 3)
        code_gpu_hours = code_misses * artifact_seconds * code_multiplier / 3600
        for ops_cases, ops_slide, rca_cases, rca_slide in (
            (4, 15, 3, 60),
            (4, 30, 0, 60),
            (2, 30, 0, 60),
        ):
            ops_windows = ops_cases * intervals * sliding_window_count(
                interval_seconds, window_s, ops_slide
            )
            ops_hours = ops_windows * window_cost_seconds / 3600
            rca_artifacts = 0
            for duration, service_count in zip(
                base["rcaeval_case_duration_seconds"],
                base["rcaeval_service_counts"],
                strict=True,
            ):
                rca_artifacts += (
                    rca_cases
                    * sliding_window_count(int(duration), window_s, rca_slide)
                    * (2 * int(service_count) + 2)
                )
            rca_hours = rca_artifacts * artifact_seconds / 3600
            candidates = code_misses + ops_windows * (2 * services + 3) + rca_artifacts
            proxy = candidates * artifact_seconds * float(base["proxy_gpu_cost_ratio_to_9b"]) / 3600
            judge_calls = candidates * float(base["judge_ambiguous_fraction"]) + int(
                recommended["judge_consistency_pairs"]
            ) * int(base["judge_consistency_repeats"])
            judge = judge_calls * artifact_seconds * float(base["judge_gpu_cost_ratio_to_9b"]) / 3600
            ablation = sum(
                int(recommended["model_ablation_artifacts"]) * artifact_seconds
                * code_multiplier * float(r) / 3600
                for r in base["size_ablation_gpu_cost_ratios_to_9b"].values())
            change = sum(
                int(recommended["model_change_artifacts"]) * artifact_seconds
                * code_multiplier * float(r) / 3600
                for r in base["model_change_gpu_cost_ratios_to_9b"].values())
            conversion = (int(recommended["cost_conversion_artifacts"]) * artifact_seconds
                          * code_multiplier * float(base["cost_conversion_gpu_cost_ratio_to_9b"]) / 3600)
            comps = {
                "code_oracle_misses": code_gpu_hours,
                "ops_oracle": ops_hours,
                "rcaeval_oracle": rca_hours,
                "proxy_estimator": proxy,
                "main_judge": judge,
                "size_ablation": ablation,
                "model_change": change,
                "cost_conversion": conversion,
            }
            total = sum(comps.values()) * contingency
            code_primary.append({
                "repository_mix": mix_name,
                "ops_cases": ops_cases,
                "ops_slide_s": ops_slide,
                "rcaeval_cases_per_system": rca_cases,
                "rcaeval_slide_s": rca_slide,
                "components_gpu_hours": {k: round(v, 2) for k, v in comps.items()},
                "total_gpu_hours": round(total, 2),
                "under_target": total <= float(args.target_gpu_hours),
            })

    payload = {
        "schema_version": 1,
        "code_primary_scenarios": code_primary,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_gpu_hours": float(args.target_gpu_hours),
        "measured": {
            "ops_gpu_seconds_per_artifact_by_layer_fixed": layer_cost,
            "fixed_vs_phase0_5_cost_ratio": round(fixed_vs_phase0_5, 6),
            "ops_window_gpu_seconds_fixed": round(window_cost_seconds, 3),
            "ops_exact_cache_hit_rate_by_slide": {
                str(key): round(value, 6) for key, value in sorted(hit_by_slide.items())
            },
            "code_multiplier": code_multiplier,
            "code_decision_saving_rate": (
                code_delta["overall_real_history"]["decision_saving_rate"]
                if code_delta
                else None
            ),
        },
        "assumptions": [
            "L4/L5 priced by scaling the Phase 0.5 per-artifact cost by the "
            "measured fixed/batched ratio of L1-L3; not measured directly.",
            "The code/ops cost ratio was measured under per_request and is "
            "reused here for fixed batching.",
            "RCAEval windows slide at the same rate as ops windows.",
            "Ops cache hit rates come from one case; per-case variance is "
            "unmeasured.",
        ],
        "scenarios": scenarios,
    }
    output = WORK / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
