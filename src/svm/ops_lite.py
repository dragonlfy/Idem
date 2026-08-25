from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any

# Serialization granularity is a first-class experimental axis (Phase 0.6.3).
# The 60 s pilot window held 10,642 raw metric rows and reached the model as 48
# numbers, so the serializer, not the model, decided how much raw change could
# possibly propagate. Granularity has to be swept, not assumed.
METRIC_GRANULARITIES = ("stats5", "quantiles20")

# Numeric precision is a separate axis from granularity, and it points the
# other way. Granularity asks "how many numbers?"; precision asks "how exact?".
# Phase 0.6 measured stage-1 absorption at 0% because a full-precision mean
# like 208784588.8 changes in its last digit on every window, so the prompt
# hash changes even when nothing meaningful moved.
NUMERIC_PRECISIONS = ("full", "sigfig3", "zscore_bucketed")

_SI_SUFFIXES = ((1e9, "G"), (1e6, "M"), (1e3, "k"))


def significant_digits(value: float, digits: int = 3) -> str:
    """Render a number at fixed significant digits with an SI magnitude suffix.

    The suffix is derived from magnitude only. No semantic unit is claimed:
    calling 2.09e8 "209M" is a statement about the number, whereas calling it
    "209 MB" would be a guess about what the metric measures.
    """
    if value == 0 or not math.isfinite(value):
        return "0"
    sign = "-" if value < 0 else ""
    magnitude = abs(float(value))
    for threshold, suffix in _SI_SUFFIXES:
        if magnitude >= threshold:
            scaled = magnitude / threshold
            return f"{sign}{scaled:.{max(0, digits - len(str(int(scaled))))}f}{suffix}"
    if magnitude >= 1:
        return f"{sign}{magnitude:.{max(0, digits - len(str(int(magnitude))))}f}"
    return f"{sign}{magnitude:.{digits}g}"


def zscore_bucket(z_score: float | None, outside_range: bool | None) -> str:
    """Collapse a deviation to a labelled band.

    This is the coarsest useful representation: it keeps direction and rough
    magnitude, and discards everything that makes a prompt hash churn.
    """
    if z_score is None:
        if outside_range is None:
            return "no_baseline"
        return "outside_baseline_range" if outside_range else "within_baseline_range"
    magnitude = abs(z_score)
    direction = "+" if z_score >= 0 else "-"
    if magnitude < 1:
        return "within_1_sigma"
    if magnitude < 2:
        return f"{direction}1_to_2_sigma"
    if magnitude < 3:
        return f"{direction}2_to_3_sigma"
    return f"{direction}beyond_3_sigma"


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def in_window(row: dict[str, Any], start: Any, end: Any) -> bool:
    timestamp = row.get("time")
    return timestamp is not None and start <= timestamp < end


def build_log_summary(
    rows: list[dict[str, Any]], limit: int, version: str = "v1"
) -> dict[str, Any]:
    levels = Counter(str(row.get("level") or "unknown") for row in rows)
    templates = Counter(
        str(row.get("attr.log_template") or row.get("message") or "<missing>")
        for row in rows
    )
    # v1 reported "available" even for zero events, and the models duly cited
    # "logs/metrics/traces available" as evidence for services that emitted no
    # log line at all. The modality being configured and the modality having
    # data in this window are different facts and are now reported separately.
    availability = (
        "available"
        if version == "v1"
        else ("available" if rows else "no_events_in_window")
    )
    return {
        "availability": availability,
        "event_count": len(rows),
        "level_counts": dict(sorted(levels.items())),
        "top_templates": [
            {"template": template[:240], "count": count}
            for template, count in templates.most_common(limit)
        ],
    }


def _metric_stats5(values: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(values)
    return {
        "count": len(values),
        "mean": round(mean, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "last_minus_first": round(values[-1] - values[0], 6),
    }


def _metric_quantiles20(values: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(values)
    quantiles = {
        f"q{int(round(step * 100)):02d}": round(
            percentile(values, step) or 0.0, 6
        )
        for step in [index / 20 for index in range(21)]
    }
    diffs = [later - earlier for earlier, later in zip(values, values[1:])]
    return {
        "count": len(values),
        "mean": round(mean, 6),
        "stdev": round(statistics.pstdev(values), 6),
        "first": round(values[0], 6),
        "last": round(values[-1], 6),
        "last_minus_first": round(values[-1] - values[0], 6),
        "max_abs_step": round(max((abs(value) for value in diffs), default=0.0), 6),
        "quantiles": quantiles,
    }


def build_metric_baselines(
    rows: list[dict[str, Any]]
) -> dict[str, dict[str, dict[str, float]]]:
    """Per (service, metric) statistics over the normal-period recording.

    Without this, "is 480 MB of resident memory anomalous?" is unanswerable
    from the prompt, and the v1 models resolved it by calling almost everything
    a high-severity memory anomaly. This is observational history from
    ``normal_metrics.parquet``; the fault-injection label is never read.
    """
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        value = row.get("value")
        if value is None or not math.isfinite(float(value)):
            continue
        service = str(row.get("service_name") or "unknown")
        metric = str(row.get("metric") or "unknown")
        grouped[(service, metric)].append(float(value))
    baselines: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for (service, metric), values in grouped.items():
        baselines[service][metric] = {
            "baseline_count": len(values),
            "baseline_mean": round(statistics.fmean(values), 6),
            "baseline_stdev": round(
                statistics.pstdev(values) if len(values) > 1 else 0.0, 6
            ),
            "baseline_p05": round(percentile(values, 0.05) or 0.0, 6),
            "baseline_p95": round(percentile(values, 0.95) or 0.0, 6),
        }
    return dict(baselines)


def _deviation(window_mean: float, baseline: dict[str, float]) -> dict[str, Any]:
    mean = float(baseline["baseline_mean"])
    stdev = float(baseline["baseline_stdev"])
    relative = (window_mean - mean) / abs(mean) if mean else None
    if stdev > 0:
        z_score = (window_mean - mean) / stdev
    else:
        # A flat baseline cannot produce a z-score; say so rather than
        # emitting a divide-by-zero sentinel the model would read as huge.
        z_score = None
    return {
        **baseline,
        "z_score": None if z_score is None else round(z_score, 4),
        "relative_change_vs_baseline": None if relative is None else round(relative, 6),
        "outside_baseline_p05_p95": bool(
            window_mean < float(baseline["baseline_p05"])
            or window_mean > float(baseline["baseline_p95"])
        ),
    }


def build_metric_summary(
    rows: list[dict[str, Any]],
    limit: int,
    granularity: str = "stats5",
    baselines: dict[str, dict[str, float]] | None = None,
    version: str = "v1",
    precision: str = "full",
) -> list[dict[str, Any]]:
    """Summarize per-metric series at the configured granularity.

    ``stats5`` reproduces the Phase 0.5 serializer exactly (count/mean/min/max/
    last_minus_first). ``quantiles20`` adds a 21-point quantile grid, dispersion
    and the largest single step, so that shape changes which ``stats5`` folds
    away can still reach the prompt.
    """
    if granularity not in METRIC_GRANULARITIES:
        raise ValueError(f"Unknown metric granularity: {granularity}")
    if precision not in NUMERIC_PRECISIONS:
        raise ValueError(f"Unknown numeric precision: {precision}")
    if precision == "zscore_bucketed" and version == "v1":
        raise ValueError("zscore_bucketed requires v2 evidence (it needs baselines)")
    grouped: dict[str, list[tuple[Any, float]]] = defaultdict(list)
    for row in rows:
        value = row.get("value")
        if value is None or not math.isfinite(float(value)):
            continue
        grouped[str(row.get("metric") or "unknown")].append((row["time"], float(value)))
    summaries = []
    for metric, observations in grouped.items():
        observations.sort(key=lambda item: item[0])
        values = [value for _, value in observations]
        mean = statistics.fmean(values)
        delta = values[-1] - values[0]
        value_range = max(values) - min(values)
        scale = max(abs(mean), 1e-9)
        summary: dict[str, Any] = {"metric": metric}
        if granularity == "stats5":
            summary.update(_metric_stats5(values))
        else:
            summary.update(_metric_quantiles20(values))
        # Selection ranking is kept identical across granularities so that the
        # granularity sweep varies only the numbers, never which metrics appear.
        selection_score = abs(delta) / scale + value_range / scale
        if version != "v1":
            baseline = (baselines or {}).get(metric)
            if baseline is None:
                summary["baseline"] = {"availability": "no_normal_period_baseline"}
            else:
                summary["baseline"] = {
                    "availability": "available",
                    **_deviation(statistics.fmean(values), baseline),
                }
                z_score = summary["baseline"].get("z_score")
                # v2 selects the metrics that deviate most from their own
                # normal period, instead of the ones with the widest raw range,
                # which favoured large-magnitude memory counters regardless of
                # whether they had moved at all.
                if z_score is not None:
                    selection_score = abs(float(z_score))
                elif summary["baseline"]["outside_baseline_p05_p95"]:
                    selection_score = 1.0
                else:
                    selection_score = 0.0
        summary["selection_score"] = selection_score
        summaries.append(_apply_precision(summary, precision))
    summaries.sort(key=lambda item: (-item["selection_score"], item["metric"]))
    for item in summaries:
        item.pop("selection_score")
    return summaries[:limit]


_ALWAYS_EXACT_KEYS = {"metric", "count", "selection_score", "baseline_count"}


def _apply_precision(summary: dict[str, Any], precision: str) -> dict[str, Any]:
    """Re-render a metric summary's numbers at the requested precision.

    Counts stay exact: they are already coarse integers, and rounding them
    would discard the one signal that is genuinely discrete.
    """
    if precision == "full":
        return summary
    baseline = summary.get("baseline") or {}
    if precision == "zscore_bucketed":
        # Everything numeric is replaced by a band label. What survives is the
        # metric name, how many samples there were, and where the window sits
        # relative to its own normal period.
        return {
            "metric": summary["metric"],
            "count": summary.get("count"),
            "deviation": zscore_bucket(
                baseline.get("z_score"), baseline.get("outside_baseline_p05_p95")
            ),
            "baseline_availability": baseline.get(
                "availability", "no_normal_period_baseline"
            ),
            "selection_score": summary["selection_score"],
        }

    def coarsen(value: Any) -> Any:
        if isinstance(value, bool) or value is None:
            return value
        if isinstance(value, (int, float)):
            return significant_digits(float(value))
        if isinstance(value, dict):
            return {key: coarsen(item) for key, item in value.items()}
        return value

    coarsened: dict[str, Any] = {}
    for key, value in summary.items():
        coarsened[key] = value if key in _ALWAYS_EXACT_KEYS else coarsen(value)
    return coarsened


def build_trace_summary(
    rows: list[dict[str, Any]], version: str = "v1", precision: str = "full"
) -> dict[str, Any]:
    durations = [
        float(row["duration"]) / 1_000_000
        for row in rows
        if row.get("duration") is not None
    ]
    statuses = Counter(str(row.get("attr.status_code") or "unknown") for row in rows)
    span_names = Counter(str(row.get("span_name") or "unknown") for row in rows)
    error_count = sum(
        count
        for status, count in statuses.items()
        if status.lower() not in {"ok", "unset", "0", "unknown", "none"}
    )
    availability = (
        "available"
        if version == "v1"
        else ("available" if rows else "no_spans_in_window")
    )
    return {
        "availability": availability,
        "span_count": len(rows),
        "error_span_count": error_count,
        "duration_ms_p50": _coarsen_scalar(
            percentile(durations, 0.5) or 0.0, precision
        ),
        "duration_ms_p95": _coarsen_scalar(
            percentile(durations, 0.95) or 0.0, precision
        ),
        "status_counts": dict(sorted(statuses.items())),
        "top_spans": [
            {"span_name": name[:200], "count": count}
            for name, count in span_names.most_common(8)
        ],
    }


def _coarsen_scalar(value: float, precision: str) -> Any:
    """Latency percentiles follow the same precision axis as metric values."""
    if precision == "full":
        return round(value, 6)
    return significant_digits(value)


LOG_COLUMNS = ["time", "level", "service_name", "message", "attr.log_template"]
METRIC_COLUMNS = ["time", "metric", "value", "service_name"]
TRACE_COLUMNS = [
    "time",
    "trace_id",
    "span_id",
    "parent_span_id",
    "span_name",
    "service_name",
    "duration",
    "attr.status_code",
]


def read_case(case_dir: Path, with_baseline: bool = False) -> dict[str, Any]:
    """Read one case. ``with_baseline`` also reads the normal-period metrics.

    Only ``normal_metrics.parquet`` is read; ``injection.json`` and
    ``label.txt`` are never opened, so no fault-injection ground truth can
    reach a prompt.
    """
    import pyarrow.parquet as pq

    case: dict[str, Any] = {
        "logs": pq.read_table(
            case_dir / "abnormal_logs.parquet", columns=LOG_COLUMNS
        ).to_pylist(),
        "metrics": pq.read_table(
            case_dir / "abnormal_metrics.parquet", columns=METRIC_COLUMNS
        ).to_pylist(),
        "traces": pq.read_table(
            case_dir / "abnormal_traces.parquet", columns=TRACE_COLUMNS
        ).to_pylist(),
    }
    if with_baseline:
        normal_path = case_dir / "normal_metrics.parquet"
        case["normal_metrics"] = (
            pq.read_table(normal_path, columns=METRIC_COLUMNS).to_pylist()
            if normal_path.is_file()
            else []
        )
        normal_traces = case_dir / "normal_traces.parquet"
        case["normal_traces"] = (
            pq.read_table(normal_traces, columns=TRACE_COLUMNS).to_pylist()
            if normal_traces.is_file()
            else []
        )
    return case


def build_window_source(
    case: dict[str, list[dict[str, Any]]],
    *,
    case_id: str,
    case_dir: Path,
    config_path: str,
    window_offset_s: int,
    window_size_s: int,
    top_log_templates: int,
    top_metrics: int,
    top_trace_edges: int,
    metric_granularity: str = "stats5",
    evidence_version: str = "v1",
    numeric_precision: str = "full",
    baseline_rows: list[dict[str, Any]] | None = None,
    segment: str = "abnormal",
) -> dict[str, Any]:
    """Serialize one window of one case into the per-service evidence bundle.

    ``case`` is the already-read parquet payload so that several windows of the
    same case can be built without re-reading the files.
    """
    logs, metrics, traces = case["logs"], case["metrics"], case["traces"]
    starts = [rows[0]["time"] for rows in (logs, metrics, traces) if rows]
    base = min(starts)
    start = base + timedelta(seconds=int(window_offset_s))
    end = start + timedelta(seconds=int(window_size_s))

    services = sorted(
        {
            str(row["service_name"])
            for rows in (logs, metrics, traces)
            for row in rows
            if row.get("service_name")
        }
    )
    window_logs = [row for row in logs if in_window(row, start, end)]
    window_metrics = [row for row in metrics if in_window(row, start, end)]
    window_traces = [row for row in traces if in_window(row, start, end)]
    logs_by_service: dict[str, list[dict[str, Any]]] = defaultdict(list)
    metrics_by_service: dict[str, list[dict[str, Any]]] = defaultdict(list)
    traces_by_service: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in window_logs:
        logs_by_service[str(row["service_name"])].append(row)
    for row in window_metrics:
        metrics_by_service[str(row["service_name"])].append(row)
    for row in window_traces:
        traces_by_service[str(row["service_name"])].append(row)

    baselines = (
        build_metric_baselines(
            baseline_rows if baseline_rows is not None else (case.get("normal_metrics") or [])
        )
        if evidence_version != "v1"
        else {}
    )
    service_evidence = {
        service: {
            "logs": build_log_summary(
                logs_by_service[service], int(top_log_templates), evidence_version
            ),
            "metrics": build_metric_summary(
                metrics_by_service[service],
                int(top_metrics),
                metric_granularity,
                baselines.get(service),
                evidence_version,
                numeric_precision,
            ),
            "traces": build_trace_summary(
                traces_by_service[service], evidence_version, numeric_precision
            ),
        }
        for service in services
    }

    span_service = {
        str(row["span_id"]): str(row["service_name"])
        for row in traces
        if row.get("span_id") and row.get("service_name")
    }
    edge_counts: Counter[tuple[str, str]] = Counter()
    edge_errors: Counter[tuple[str, str]] = Counter()
    for row in window_traces:
        parent_service = span_service.get(str(row.get("parent_span_id") or ""))
        child_service = str(row.get("service_name") or "")
        if not parent_service or not child_service or parent_service == child_service:
            continue
        edge = (parent_service, child_service)
        edge_counts[edge] += 1
        status = str(row.get("attr.status_code") or "unknown").lower()
        if status not in {"ok", "unset", "0", "unknown", "none"}:
            edge_errors[edge] += 1
    trace_edges = [
        {
            "source": source,
            "target": target,
            "call_count": count,
            "error_count": edge_errors[(source, target)],
        }
        for (source, target), count in edge_counts.most_common(int(top_trace_edges))
    ]

    return {
        "schema_version": 2,
        "config_path": config_path,
        "case_id": case_id,
        "source_case_dir": str(case_dir),
        "ground_truth_excluded_from_prompts": True,
        "metric_granularity": metric_granularity,
        "evidence_version": evidence_version,
        "numeric_precision": numeric_precision,
        "segment": segment,
        "baseline_services": len(baselines),
        "window": {
            "id": f"abnormal_{int(window_offset_s)}_{int(window_offset_s) + int(window_size_s)}",
            "start": start.isoformat(),
            "end": end.isoformat(),
            "offset_s": int(window_offset_s),
            "duration_s": int(window_size_s),
        },
        "services": services,
        "service_count": len(services),
        "source_rows": {
            "logs_full": len(logs),
            "metrics_full": len(metrics),
            "traces_full": len(traces),
            "logs_window": len(window_logs),
            "metrics_window": len(window_metrics),
            "traces_window": len(window_traces),
        },
        "service_evidence": service_evidence,
        "trace_edges": trace_edges,
    }
