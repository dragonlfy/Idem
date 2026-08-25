#!/usr/bin/env python3
"""Build the single-window ops-lite prompt source (Phase 0.5 compatible)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.ops_lite import build_window_source, read_case  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--metric-granularity",
        default=None,
        help="Override the configured serialization granularity.",
    )
    parser.add_argument("--window-offset-s", type=int, default=None)
    parser.add_argument("--evidence-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    probe = config["phase0_5"]["ops_lite_prompt_probe"]
    case_id = probe["case_id"]
    case_dir = Path(config["datasets"]["ops_lite_sample"]["path"]) / "cases" / case_id
    granularity = args.metric_granularity or probe.get("metric_granularity", "stats5")
    offset = (
        args.window_offset_s
        if args.window_offset_s is not None
        else int(probe["window_offset_s"])
    )

    source = build_window_source(
        read_case(case_dir, with_baseline=args.evidence_version != "v1"),
        case_id=case_id,
        case_dir=case_dir,
        config_path=str(config_path),
        window_offset_s=offset,
        window_size_s=int(probe["window_size_s"]),
        top_log_templates=int(probe["top_log_templates"]),
        top_metrics=int(probe["top_metrics"]),
        top_trace_edges=int(probe["top_trace_edges"]),
        metric_granularity=granularity,
        evidence_version=args.evidence_version,
    )
    output = Path(
        args.output or Path(config["paths"]["work_dir"]) / "ops_lite_prompt_source.json"
    )
    output.write_text(
        json.dumps(source, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
