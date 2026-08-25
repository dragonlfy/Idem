#!/usr/bin/env python3
"""Phase 0.7.2/0.7.3/0.7.4: build the ops sweep source matrix.

Three axes, swept over the same case so the conditions differ in one thing at a
time:

* ``slide``   — how far consecutive windows advance (0.7.2). At slide=5s two
  neighbouring 60 s windows share 91.7% of their raw data, which is what a
  streaming AIOps deployment actually looks like.
* ``precision`` — how exactly numbers are rendered (0.7.3), coarser rather than
  finer, because full precision is what pinned stage-1 absorption at 0%.
* ``segment`` — abnormal or normal (0.7.4). Every Phase 0.6 window came from the
  abnormal recording, which is the worst case for reuse.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.ops_lite import build_window_source, read_case  # noqa: E402


def split_baseline(rows: list[dict[str, Any]], fraction: float) -> tuple[list, list]:
    """Split the normal recording into a baseline half and a measurement half.

    Windowing the normal segment against a baseline built from that same
    segment would let each window help define its own normal. Splitting on time
    keeps the baseline strictly in the past.
    """
    if not rows:
        return [], []
    ordered = sorted(rows, key=lambda row: row["time"])
    cut = int(len(ordered) * fraction)
    return ordered[:cut], ordered[cut:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--windows-per-condition", type=int, default=4)
    parser.add_argument("--first-offset-s", type=int, default=60)
    parser.add_argument("--slides", default="60,30,15,5")
    parser.add_argument("--precision-slide-s", type=int, default=15)
    parser.add_argument("--precisions", default="sigfig3,zscore_bucketed")
    parser.add_argument("--normal-slides", default="60,5")
    parser.add_argument("--normal-baseline-fraction", type=float, default=0.5)
    parser.add_argument("--evidence-version", default="v2")
    parser.add_argument("--output", default="ops_sweep_sources.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    probe = config["phase0_5"]["ops_lite_prompt_probe"]
    case_id = probe["case_id"]
    case_dir = Path(config["datasets"]["ops_lite_sample"]["path"]) / "cases" / case_id
    case = read_case(case_dir, with_baseline=True)
    window_size = int(probe["window_size_s"])

    # Normal segment: metrics and traces exist, logs do not, so the logs
    # modality is genuinely absent there and is reported as such.
    normal_baseline, normal_measure = split_baseline(
        case.get("normal_metrics") or [], float(args.normal_baseline_fraction)
    )
    # Every modality has to start at the same instant: the window offset is
    # measured from the earliest row across modalities, so leaving traces
    # untrimmed would place offset 0 far before the metrics half begins and
    # produce empty windows.
    cut_time = normal_measure[0]["time"] if normal_measure else None
    normal_traces = [
        row
        for row in (case.get("normal_traces") or [])
        if cut_time is None or row.get("time") is not None and row["time"] >= cut_time
    ]
    normal_case = {
        "logs": [],
        "metrics": normal_measure,
        "traces": normal_traces,
        "normal_metrics": normal_baseline,
    }

    conditions: list[dict[str, Any]] = []
    for slide in [int(value) for value in args.slides.split(",")]:
        conditions.append(
            {"segment": "abnormal", "slide_s": slide, "precision": "full"}
        )
    for precision in [item.strip() for item in args.precisions.split(",")]:
        conditions.append(
            {
                "segment": "abnormal",
                "slide_s": int(args.precision_slide_s),
                "precision": precision,
            }
        )
    for slide in [int(value) for value in args.normal_slides.split(",")]:
        conditions.append(
            {"segment": "normal", "slide_s": slide, "precision": "full"}
        )

    specs = []
    for condition in conditions:
        source_case = case if condition["segment"] == "abnormal" else normal_case
        baseline_rows = (
            None if condition["segment"] == "abnormal" else normal_baseline
        )
        windows = []
        for index in range(int(args.windows_per_condition)):
            offset = int(args.first_offset_s) + index * int(condition["slide_s"])
            source = build_window_source(
                source_case,
                case_id=case_id,
                case_dir=case_dir,
                config_path=str(config_path),
                window_offset_s=offset,
                window_size_s=window_size,
                top_log_templates=int(probe["top_log_templates"]),
                top_metrics=int(probe["top_metrics"]),
                top_trace_edges=int(probe["top_trace_edges"]),
                metric_granularity=probe.get("metric_granularity", "stats5"),
                evidence_version=args.evidence_version,
                numeric_precision=condition["precision"],
                baseline_rows=baseline_rows,
                segment=condition["segment"],
            )
            # Distinct request ids per condition, without touching prompt bytes:
            # the case id is not part of any prompt body.
            source["case_id"] = (
                f"{case_id}#{condition['segment']}-s{condition['slide_s']}"
                f"-{condition['precision']}"
            )
            source["window"]["id"] = f"w{index}_{offset}"
            windows.append(source)
        overlap = max(0.0, (window_size - condition["slide_s"]) / window_size)
        specs.append(
            {
                **condition,
                "window_size_s": window_size,
                "windows": windows,
                "raw_overlap_fraction": round(overlap, 6),
                "rows_in_windows": [
                    item["source_rows"]["metrics_window"] for item in windows
                ],
            }
        )
        print(
            f"{condition['segment']} slide={condition['slide_s']}s "
            f"precision={condition['precision']}: overlap={overlap:.1%} "
            f"metric rows={[item['source_rows']['metrics_window'] for item in windows]}",
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "config_path": str(config_path),
        "case_id": case_id,
        "window_size_s": window_size,
        "windows_per_condition": int(args.windows_per_condition),
        "evidence_version": args.evidence_version,
        "normal_baseline_rows": len(normal_baseline),
        "normal_measure_rows": len(normal_measure),
        "conditions": specs,
    }
    output = Path(config["paths"]["work_dir"]) / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
