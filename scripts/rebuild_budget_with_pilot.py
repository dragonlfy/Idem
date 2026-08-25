#!/usr/bin/env python3
"""Phase 0.6.4d: recompute the budget from measured values.

Replaces four Phase 0.5 assumptions with pilot measurements:

* repository shape (200 source files / 20 modules per repository),
* change size (3 changed files / 2 dirty modules per commit),
* the 1.5x code-prompt cost multiplier,
* the 96.6% exact-cache hit rate.

It also prices the cache-safe execution mode. Phase 0.5 measured its unit cost
under dynamic batching, which cannot be cached (the executed batch shape is not
reproducible), so that price and the cache hit rate it enables cannot both be
claimed at once.
"""
from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK = PROJECT_ROOT / "work"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_phase0_5_budget import scenario_budget  # noqa: E402

DEVIATION_THRESHOLD = 0.20


def load(name: str) -> dict[str, Any] | None:
    path = WORK / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def ops_per_request_inflation(
    informativeness: dict[str, Any], phase0_5_probe: dict[str, Any]
) -> dict[str, Any]:
    """Cost ratio of cache-safe per_request execution to Phase 0.5 batching.

    Measured on L1/L2/L3, the layers both runs share. L4/L5 are assumed to
    inflate by the same factor; that assumption is stated, not hidden.
    """
    baseline = {
        layer["layer"]: layer["stage_gpu_seconds"] / layer["logical_artifact_count"]
        for layer in phase0_5_probe["layers"]
    }
    windows = [run for run in informativeness["runs"] if run["run_kind"] == "window"]
    per_layer: dict[str, list[float]] = {}
    for run in windows:
        for layer in run["layers"]:
            per_layer.setdefault(layer["layer"], []).append(
                layer["stage_gpu_seconds"] / layer["logical_artifact_count"]
            )
    measured = {
        layer: statistics.fmean(values) for layer, values in per_layer.items()
    }
    shared = sorted(set(measured) & set(baseline))
    ratios = {layer: measured[layer] / baseline[layer] for layer in shared}
    weighted = sum(measured[layer] for layer in shared) / sum(
        baseline[layer] for layer in shared
    )
    return {
        "shared_layers": shared,
        "phase0_5_gpu_seconds_per_artifact": {
            layer: round(baseline[layer], 6) for layer in shared
        },
        "per_request_gpu_seconds_per_artifact": {
            layer: round(measured[layer], 6) for layer in shared
        },
        "per_layer_ratio": {layer: round(value, 6) for layer, value in ratios.items()},
        "aggregate_inflation": round(weighted, 6),
    }


def contemporaneous_code_multiplier(reference: dict[str, Any]) -> dict[str, Any]:
    """Preferred multiplier: ops and code measured alternately in one session.

    Comparing the standalone code probe against the ops probe measures node
    contention as much as workload, because they ran hours apart on a shared
    node. This one does not.
    """
    return {
        "source": "cost_reference_probe",
        "ops_gpu_seconds_per_call": reference["ops_L1_gpu_seconds_per_call_mean"],
        "code_gpu_seconds_per_call": reference["code_C1_gpu_seconds_per_call_mean"],
        "ops_output_tokens_mean": reference["ops_L1_output_tokens_mean"],
        "code_output_tokens_mean": reference["code_C1_output_tokens_mean"],
        "measured_multiplier": reference["measured_code_multiplier"],
        "assumed_multiplier": 1.5,
    }


def measured_code_multiplier(
    cost_probe: dict[str, Any], informativeness: dict[str, Any]
) -> dict[str, Any]:
    """Code cost per logical artifact relative to ops, both under per_request.

    Phase 0.5 assumed 1.5x by extrapolation. Comparing a per_request code
    measurement against a batched ops measurement would confound the batching
    change with the workload change, so the ops baseline here is the
    per_request one.
    """
    code_gpu = [
        call["gpu_seconds"] for layer in cost_probe["layers"] for call in layer["by_call"]
    ]
    windows = [run for run in informativeness["runs"] if run["run_kind"] == "window"]
    ops_gpu_per_artifact = statistics.fmean(
        layer["stage_gpu_seconds"] / layer["logical_artifact_count"]
        for run in windows
        for layer in run["layers"]
    )
    code_mean = statistics.fmean(code_gpu)
    per_layer = {
        layer["layer"]: round(
            statistics.fmean(call["gpu_seconds"] for call in layer["by_call"])
            / ops_gpu_per_artifact,
            6,
        )
        for layer in cost_probe["layers"]
    }
    return {
        "ops_gpu_seconds_per_artifact_per_request": round(ops_gpu_per_artifact, 6),
        "code_gpu_seconds_per_call_mean": round(code_mean, 6),
        "measured_multiplier": round(code_mean / ops_gpu_per_artifact, 6),
        "per_layer_multiplier": per_layer,
        "assumed_multiplier": 1.5,
    }


def repository_mixes(pilot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Repository-shape scenarios built from the three measured repositories.

    A single mean would hide the dominant fact: the largest pilot repository
    costs 29x the smallest per revision, so the budget is decided by which
    repositories are selected, not by the per-call price.
    """
    repos = {item["repository"]: item for item in pilot["repositories"]}
    files = {name: item["head_source_files"] for name, item in repos.items()}
    modules = {name: item["head_modules"] for name, item in repos.items()}
    changed = {
        name: item["changed_source_files_per_revision"]["mean"]
        for name, item in repos.items()
    }
    dirty = {
        name: item["dirty_modules_per_revision"]["mean"] for name, item in repos.items()
    }

    def mix(name: str, members: list[str]) -> dict[str, Any]:
        return {
            "name": name,
            "members": members,
            "source_files_per_repository": round(
                statistics.fmean(files[item] for item in members)
            ),
            "modules_per_repository": round(
                statistics.fmean(modules[item] for item in members)
            ),
            "changed_files_per_commit": max(
                1, round(statistics.fmean(changed[item] for item in members))
            ),
            "modules_per_commit": max(
                1, round(statistics.fmean(dirty[item] for item in members))
            ),
        }

    names = sorted(repos)
    small = [name for name in names if files[name] < 200]
    large = [name for name in names if files[name] >= 200]
    return {
        "pilot_mean": mix("pilot_mean", names),
        "small_and_medium_only": mix("small_and_medium_only", small or names),
        "large_heavy": mix("large_heavy", large or names),
    }


def deviation(measured: float, assumed: float) -> dict[str, Any]:
    relative = (measured - assumed) / assumed if assumed else None
    return {
        "assumed": assumed,
        "measured": round(measured, 6),
        "relative_deviation": None if relative is None else round(relative, 6),
        "exceeds_threshold": None if relative is None else abs(relative) > DEVIATION_THRESHOLD,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="phase0_6_budget.json")
    args = parser.parse_args()

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    base = config["phase0_5"]["budget"]
    pilot = load("code_workload_pilot.json")
    phase0_5_probe = load("ops_lite_prompt_probe.json")
    informativeness = load("informativeness_probe.json")
    cost_probe = load("code_cost_probe.json")
    if pilot is None or phase0_5_probe is None:
        raise SystemExit("code_workload_pilot.json and ops_lite_prompt_probe.json required")

    mixes = repository_mixes(pilot)
    measured_hit_rate = pilot["pooled"]["hit_rate"]

    batch_shape = load("batch_shape_probe.json")
    reference = load("cost_reference_probe.json")

    inflation = (
        ops_per_request_inflation(informativeness, phase0_5_probe)
        if informativeness is not None
        and any(run["run_kind"] == "window" for run in informativeness["runs"])
        else None
    )
    # Prefer the contemporaneous ops/code measurement; fall back to the
    # cross-probe ratio only when it is missing, and label which was used.
    if reference is not None:
        multiplier_report = contemporaneous_code_multiplier(reference)
    elif cost_probe is not None and informativeness is not None:
        multiplier_report = measured_code_multiplier(cost_probe, informativeness)
        multiplier_report["source"] = "cross_probe_ratio_contention_confounded"
    else:
        multiplier_report = None
    code_multiplier = (
        multiplier_report["measured_multiplier"]
        if multiplier_report is not None
        else float(base["code_prompt_gpu_cost_multiplier"])
    )

    # Phase 0.5's assumed hit rate, recovered from its own counts so the
    # comparison is against what the budget actually used.
    assumed_initial = (
        int(base["source_files_per_repository"]) + int(base["modules_per_repository"]) + 2
    )
    assumed_incremental = (
        int(base["changed_files_per_commit"]) + int(base["modules_per_commit"]) + 2
    )
    assumed_nominal = int(base["commits_per_repository"] + 1) * assumed_initial
    assumed_miss = assumed_initial + int(base["commits_per_repository"]) * assumed_incremental
    assumed_hit_rate = 1 - assumed_miss / assumed_nominal

    # The batch-shape probe measured dynamic and per_request back to back in
    # one session, so its ratio is the trustworthy inflation figure; the
    # cross-probe comparison is kept only as a sanity check.
    cost_modes: dict[str, float] = {"phase0_5_batched": 1.0}
    cache_safe_source = None
    if batch_shape is not None:
        ratios = {
            item["batch_shape_policy"]: item["cost_ratio_to_dynamic"]
            for item in batch_shape["policies"]
            if item["cache_eligible"]
        }
        for policy, ratio in sorted(ratios.items()):
            cost_modes[f"cache_safe_{policy}"] = ratio
        cache_safe_source = "batch_shape_probe (same session)"
    elif inflation is not None:
        cost_modes["cache_safe_per_request"] = inflation["aggregate_inflation"]
        cache_safe_source = "cross_probe_ratio_contention_confounded"

    recommended = base["reduction_plans"]["recommended"]
    scenarios = []
    for mix_name, mix in mixes.items():
        for cost_mode, cost_factor in cost_modes.items():
            adjusted = copy.deepcopy(base)
            adjusted.update(
                {
                    "source_files_per_repository": mix["source_files_per_repository"],
                    "modules_per_repository": mix["modules_per_repository"],
                    "changed_files_per_commit": mix["changed_files_per_commit"],
                    "modules_per_commit": mix["modules_per_commit"],
                    "code_prompt_gpu_cost_multiplier": code_multiplier,
                }
            )
            probe = copy.deepcopy(phase0_5_probe)
            probe["full_oracle_window"]["generation_gpu_hours"] *= cost_factor
            probe["full_oracle_window"]["generation_gpu_seconds"] *= cost_factor
            values = dict(recommended)
            scenario = scenario_budget(
                f"推荐矩阵 / {mix_name} / {cost_mode}", values, adjusted, probe
            )
            scenario["repository_mix"] = mix
            scenario["cost_mode"] = cost_mode
            scenario["cost_factor_vs_phase0_5"] = cost_factor
            scenarios.append(scenario)

    phase0_5_recommended = scenario_budget(
        "Phase 0.5 推荐矩阵（原假设）", dict(recommended), base, phase0_5_probe
    )

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "deviation_threshold": DEVIATION_THRESHOLD,
        "repository_mixes": mixes,
        "measured_cache": {
            "pooled": pilot["pooled"],
            "per_repository": {
                item["repository"]: item["cache"] for item in pilot["repositories"]
            },
            "hit_rate_check": deviation(measured_hit_rate, assumed_hit_rate),
            "miss_rate_check": deviation(1 - measured_hit_rate, 1 - assumed_hit_rate),
        },
        "code_cost_multiplier": multiplier_report,
        "code_cost_multiplier_check": (
            deviation(code_multiplier, 1.5) if multiplier_report is not None else None
        ),
        "cache_safe_execution_inflation": {
            "cost_modes": cost_modes,
            "factor_source": cache_safe_source,
            "batch_shape_probe": batch_shape["policies"] if batch_shape else None,
            "cross_probe_estimate": inflation,
        },
        "phase0_5_recommended_total_gpu_hours": phase0_5_recommended["total_gpu_hours"],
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
