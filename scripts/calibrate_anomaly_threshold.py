#!/usr/bin/env python3
"""Phase 0.8.4: calibrate the anomaly criterion on the normal segment.

Phase 0.6's v2 evidence flagged a metric as anomalous when its window mean fell
outside the baseline p05-p95 band. That is a 10% false-positive rate *by
construction* on stationary data, which is why v2 pushed anomalous=true from
66.5% to 85.7%. This measures the real false-positive rate of several criteria
by rolling windows over normal-period data, where by definition nothing is
wrong, and picks the threshold that meets a stated budget.

CPU only.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.ops_lite import build_metric_baselines, percentile, read_case  # noqa: E402

Z_THRESHOLDS = (1.0, 2.0, 2.5, 3.0, 4.0, 5.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--window-size-s", type=int, default=60)
    parser.add_argument("--slide-s", type=int, default=30)
    parser.add_argument("--baseline-fraction", type=float, default=0.5)
    parser.add_argument("--target-false-positive-rate", type=float, default=0.01)
    parser.add_argument("--output", default="anomaly_threshold_calibration.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    probe = config["phase0_5"]["ops_lite_prompt_probe"]
    case_dir = (
        Path(config["datasets"]["ops_lite_sample"]["path"]) / "cases" / probe["case_id"]
    )
    case = read_case(case_dir, with_baseline=True)
    rows = sorted(
        (row for row in (case.get("normal_metrics") or []) if row.get("time")),
        key=lambda row: row["time"],
    )
    if not rows:
        raise SystemExit("no normal-period metrics available")

    cut = int(len(rows) * float(args.baseline_fraction))
    baseline_rows, measure_rows = rows[:cut], rows[cut:]
    baselines = build_metric_baselines(baseline_rows)

    # Robust baseline: median and median absolute deviation. A short baseline
    # window makes the mean/stdev pair fragile -- one ramp inflates stdev and
    # buries later excursions, or a flat stretch deflates it and flags noise.
    robust: dict[tuple[str, str], tuple[float, float]] = {}
    grouped_baseline: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in baseline_rows:
        value = row.get("value")
        if value is None:
            continue
        grouped_baseline[
            (str(row.get("service_name")), str(row.get("metric")))
        ].append(float(value))
    for key, values in grouped_baseline.items():
        median = statistics.median(values)
        deviations = [abs(value - median) for value in values]
        mad = statistics.median(deviations) if deviations else 0.0
        robust[key] = (median, mad)

    start = measure_rows[0]["time"]
    end = measure_rows[-1]["time"]
    window = timedelta(seconds=int(args.window_size_s))
    slide = timedelta(seconds=int(args.slide_s))

    z_scores: list[float] = []
    robust_scores: list[float] = []
    outside_band = 0
    total = 0
    cursor = start
    windows = 0
    while cursor + window <= end:
        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in measure_rows:
            if cursor <= row["time"] < cursor + window:
                value = row.get("value")
                if value is None:
                    continue
                grouped[
                    (str(row.get("service_name")), str(row.get("metric")))
                ].append(float(value))
        if grouped:
            windows += 1
        for (service, metric), values in grouped.items():
            baseline = (baselines.get(service) or {}).get(metric)
            if baseline is None:
                continue
            mean = statistics.fmean(values)
            total += 1
            if (
                mean < float(baseline["baseline_p05"])
                or mean > float(baseline["baseline_p95"])
            ):
                outside_band += 1
            stdev = float(baseline["baseline_stdev"])
            if stdev > 0:
                z_scores.append(abs((mean - float(baseline["baseline_mean"])) / stdev))
            median, mad = robust.get((service, metric), (None, None))
            if mad:
                # 1.4826 scales MAD to a standard-deviation equivalent for
                # normally distributed data.
                robust_scores.append(abs(mean - median) / (1.4826 * mad))
        cursor += slide

    ordered = sorted(z_scores)
    by_threshold = {
        str(threshold): {
            "flagged": sum(1 for value in z_scores if value > threshold),
            "false_positive_rate": (
                round(sum(1 for value in z_scores if value > threshold) / len(z_scores), 6)
                if z_scores
                else None
            ),
        }
        for threshold in Z_THRESHOLDS
    }
    target = float(args.target_false_positive_rate)
    recommended = None
    for threshold in Z_THRESHOLDS:
        rate = by_threshold[str(threshold)]["false_positive_rate"]
        if rate is not None and rate <= target:
            recommended = threshold
            break
    empirical_quantile = (
        round(percentile(ordered, 1 - target) or 0.0, 4) if ordered else None
    )

    robust_ordered = sorted(robust_scores)
    robust_by_threshold = {
        str(threshold): {
            "flagged": sum(1 for value in robust_scores if value > threshold),
            "false_positive_rate": (
                round(
                    sum(1 for value in robust_scores if value > threshold)
                    / len(robust_scores),
                    6,
                )
                if robust_scores
                else None
            ),
        }
        for threshold in Z_THRESHOLDS
    }
    recommended_robust = None
    for threshold in Z_THRESHOLDS:
        rate = robust_by_threshold[str(threshold)]["false_positive_rate"]
        if rate is not None and rate <= target:
            recommended_robust = threshold
            break

    payload = {
        "schema_version": 1,
        "windows_evaluated": windows,
        "robust_mad_thresholds": robust_by_threshold,
        "robust_mad_quantiles": {
            "p50": round(percentile(robust_ordered, 0.5) or 0.0, 4) if robust_ordered else None,
            "p95": round(percentile(robust_ordered, 0.95) or 0.0, 4) if robust_ordered else None,
            "p99": round(percentile(robust_ordered, 0.99) or 0.0, 4) if robust_ordered else None,
        },
        "recommended_robust_mad_threshold": recommended_robust,
        "metric_observations": total,
        "observations_with_usable_z": len(z_scores),
        "p05_p95_band": {
            "flagged": outside_band,
            "false_positive_rate": round(outside_band / total, 6) if total else None,
            "note": (
                "This is the Phase 0.6 v2 criterion. On stationary data a "
                "p05-p95 band flags ~10% of observations by construction."
            ),
        },
        "abs_z_thresholds": by_threshold,
        "abs_z_quantiles": {
            "p50": round(percentile(ordered, 0.5) or 0.0, 4) if ordered else None,
            "p95": round(percentile(ordered, 0.95) or 0.0, 4) if ordered else None,
            "p99": round(percentile(ordered, 0.99) or 0.0, 4) if ordered else None,
            "max": round(ordered[-1], 4) if ordered else None,
        },
        "target_false_positive_rate": target,
        "recommended_abs_z_threshold": recommended,
        "empirical_quantile_threshold": empirical_quantile,
    }
    output = Path(config["paths"]["work_dir"]) / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in payload.items() if k != "abs_z_thresholds"}, indent=1))
    print("thresholds:", json.dumps(by_threshold))
    print(output)


if __name__ == "__main__":
    main()
