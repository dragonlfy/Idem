from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from svm.inference import pair_stable_request_id, stable_instance_index
from svm.ops_lite import (
    build_metric_baselines,
    build_metric_summary,
    significant_digits,
    zscore_bucket,
)

BASE = datetime(2026, 5, 1, tzinfo=timezone.utc)


def rows(values: list[float], metric: str = "mem", service: str = "svc") -> list[dict]:
    return [
        {
            "time": BASE + timedelta(seconds=index),
            "metric": metric,
            "value": value,
            "service_name": service,
        }
        for index, value in enumerate(values)
    ]


def test_significant_digits_keeps_three_and_adds_magnitude() -> None:
    assert significant_digits(208784588.8) == "209M"
    assert significant_digits(1234.0) == "1.23k"
    assert significant_digits(0.001564) == "0.00156"
    assert significant_digits(-208784588.8) == "-209M"
    assert significant_digits(0.0) == "0"


def test_significant_digits_absorbs_small_drift() -> None:
    """The point of coarsening: nearby values must render identically.

    Full precision changed in its last digit every window, which is what pinned
    stage-1 absorption at zero.
    """
    assert significant_digits(208784588.8) == significant_digits(208784999.1)
    assert significant_digits(208784588.8) != significant_digits(219000000.0)


def test_zscore_buckets_keep_direction_and_band() -> None:
    assert zscore_bucket(0.4, False) == "within_1_sigma"
    assert zscore_bucket(-0.4, False) == "within_1_sigma"
    assert zscore_bucket(2.5, True) == "+2_to_3_sigma"
    assert zscore_bucket(-4.0, True) == "-beyond_3_sigma"
    assert zscore_bucket(None, True) == "outside_baseline_range"
    assert zscore_bucket(None, None) == "no_baseline"


def test_sigfig3_absorbs_drift_that_full_precision_propagates() -> None:
    baselines = build_metric_baselines(rows([100.0, 101.0, 99.0]))
    first = rows([208784588.8, 208784588.8, 208784588.8])
    second = rows([208784999.1, 208784999.1, 208784999.1])
    full_a = build_metric_summary(first, 5, "stats5", baselines["svc"], "v2", "full")
    full_b = build_metric_summary(second, 5, "stats5", baselines["svc"], "v2", "full")
    assert full_a != full_b

    coarse_a = build_metric_summary(
        first, 5, "stats5", baselines["svc"], "v2", "sigfig3"
    )
    coarse_b = build_metric_summary(
        second, 5, "stats5", baselines["svc"], "v2", "sigfig3"
    )
    assert coarse_a == coarse_b


def test_zscore_bucketed_drops_raw_values_entirely() -> None:
    baselines = build_metric_baselines(rows([100.0, 101.0, 99.0]))
    summary = build_metric_summary(
        rows([500.0, 501.0, 499.0]), 5, "stats5", baselines["svc"], "v2", "zscore_bucketed"
    )[0]
    assert set(summary) == {
        "metric",
        "count",
        "deviation",
        "baseline_availability",
    }
    assert "mean" not in summary
    assert summary["deviation"].endswith("sigma")


def test_zscore_bucketed_requires_baselines() -> None:
    with pytest.raises(ValueError, match="requires v2 evidence"):
        build_metric_summary(rows([1.0]), 5, "stats5", None, "v1", "zscore_bucketed")


def test_counts_stay_exact_under_coarsening() -> None:
    """Sample counts are discrete evidence and must not be rounded away."""
    baselines = build_metric_baselines(rows([100.0] * 5))
    summary = build_metric_summary(
        rows([100.0] * 7), 5, "stats5", baselines["svc"], "v2", "sigfig3"
    )[0]
    assert summary["count"] == 7


def test_pair_stable_id_routes_to_the_requested_instance() -> None:
    for target in range(8):
        request_id = pair_stable_request_id("C1:repo:path@abc", target, 8)
        assert stable_instance_index(request_id, 8) == target


def test_pair_stable_id_is_deterministic_and_prefix_preserving() -> None:
    first = pair_stable_request_id("L1:case:w0:svc", 3, 8)
    second = pair_stable_request_id("L1:case:w0:svc", 3, 8)
    assert first == second
    assert first.startswith("L1:case:w0:svc")


def test_pair_stable_id_returns_input_when_already_correct() -> None:
    base = "L1:case:w0:svc"
    target = stable_instance_index(base, 8)
    assert pair_stable_request_id(base, target, 8) == base


def test_two_prompts_can_be_pinned_to_one_instance() -> None:
    """The property 0.7.1 depends on: both sides of a pair on one GPU."""
    target = stable_instance_index("pair-key", 8)
    left = pair_stable_request_id("C1:repo:a@before", target, 8)
    right = pair_stable_request_id("C1:repo:a@after", target, 8)
    assert stable_instance_index(left, 8) == stable_instance_index(right, 8)
