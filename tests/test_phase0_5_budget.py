from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from build_phase0_5_budget import scenario_budget


ROOT = Path(__file__).resolve().parents[1]


def _inputs(base: dict, **overrides: int) -> dict:
    values = {
        "code_repositories": base["code_repositories"],
        "commits_per_repository": base["commits_per_repository"],
        "window_size_s": base["window_size_s"],
        "rcaeval_cases_per_system": base["rcaeval_cases_per_system"],
        "model_ablation_artifacts": base["model_ablation_artifacts"],
        "model_change_artifacts": base["model_change_artifacts"],
        "judge_consistency_pairs": base["judge_consistency_pairs"],
        "cost_conversion_artifacts": base["cost_conversion_artifacts"],
        "ops_window_sensitivity_cases": 0,
        "ops_window_sensitivity_window_size_s": base["window_size_s"],
    }
    values.update(overrides)
    return values


def test_budget_distinguishes_full_calls_from_exact_cache_misses() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    base = config["phase0_5"]["budget"]
    probe = json.loads(
        (ROOT / "work" / "ops_lite_prompt_probe.json").read_text(encoding="utf-8")
    )
    result = scenario_budget("full", _inputs(base), base, probe)

    assert result["counts"]["code_nominal_full_oracle_calls"] == 12 * 401 * 222
    assert result["counts"]["code_cache_miss_artifacts"] == 12 * (222 + 400 * 7)
    assert result["counts"]["code_exact_cache_hits"] == (
        result["counts"]["code_nominal_full_oracle_calls"]
        - result["counts"]["code_cache_miss_artifacts"]
    )
    assert result["total_gpu_hours"] == pytest.approx(
        result["base_gpu_hours"] * 1.20
    )
    assert result["counts"]["code_gpu_hours_without_cache"] > result["components"][0]["gpu_hours"]
    assert result["no_code_cache_total_gpu_hours"] > result["total_gpu_hours"]
    assert result["theoretical_resource_lower_bound_wall_hours"] <= result["saturated_capacity_aware_wall_hours"]
    assert result["saturated_capacity_aware_wall_hours"] <= result["conservative_shared_node_wall_hours"]
    assert not result["under_gpu_hour_limit"]


def test_recommended_reduction_is_under_limit_with_contingency() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    base = config["phase0_5"]["budget"]
    probe = json.loads(
        (ROOT / "work" / "ops_lite_prompt_probe.json").read_text(encoding="utf-8")
    )
    recommended = scenario_budget(
        "recommended", base["reduction_plans"]["recommended"], base, probe
    )
    hard = scenario_budget("hard", base["reduction_plans"]["hard_cap"], base, probe)

    assert recommended["under_gpu_hour_limit"]
    assert hard["total_gpu_hours"] < recommended["total_gpu_hours"]
