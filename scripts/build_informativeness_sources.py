#!/usr/bin/env python3
"""Build every window/control source for the Phase 0.6.2 probe.

Runs under the interpreter that has pyarrow; the inference probe runs under the
backend venv and only reads this file, so the two never need the same
dependency set.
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

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from run_informativeness_probe import permuted_source  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--window-offsets", default="60,120,180,240,300")
    parser.add_argument("--permutation-window-offset", type=int, default=120)
    parser.add_argument("--permutation-pairs", type=int, default=15)
    parser.add_argument("--granularity-window-offset", type=int, default=120)
    parser.add_argument("--evidence-version", default="v1", choices=["v1", "v2"])
    parser.add_argument("--skip-granularity", action="store_true")
    parser.add_argument("--output", default="informativeness_sources.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    probe = config["phase0_5"]["ops_lite_prompt_probe"]
    case_id = probe["case_id"]
    case_dir = Path(config["datasets"]["ops_lite_sample"]["path"]) / "cases" / case_id
    case = read_case(case_dir, with_baseline=args.evidence_version != "v1")
    offsets = [int(value) for value in args.window_offsets.split(",")]

    def make_source(offset: int, granularity: str) -> dict[str, Any]:
        return build_window_source(
            case,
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

    specs = []
    for offset in offsets:
        specs.append(
            {
                "run_kind": "window",
                "window_offset_s": offset,
                "metric_granularity": "stats5",
                "reuse_l2_from_offset": None,
                "source": make_source(offset, "stats5"),
            }
        )

    permutation_offset = int(args.permutation_window_offset)
    base = next(
        spec["source"]
        for spec in specs
        if spec["window_offset_s"] == permutation_offset
    )
    specs.append(
        {
            "run_kind": "permutation",
            "window_offset_s": permutation_offset,
            "metric_granularity": "stats5",
            "reuse_l2_from_offset": permutation_offset,
            "source": permuted_source(base, int(args.permutation_pairs)),
        }
    )

    if not args.skip_granularity:
        granularity_offset = int(args.granularity_window_offset)
        quantile_source = make_source(granularity_offset, "quantiles20")
        quantile_source["case_id"] = f"{case_id}#q20"
        specs.append(
            {
                "run_kind": "granularity",
                "window_offset_s": granularity_offset,
                "metric_granularity": "quantiles20",
                "reuse_l2_from_offset": granularity_offset,
                "source": quantile_source,
            }
        )

    payload = {
        "schema_version": 1,
        "config_path": str(config_path),
        "case_id": case_id,
        "window_offsets": offsets,
        "evidence_version": args.evidence_version,
        "specs": specs,
    }
    output = Path(config["paths"]["work_dir"]) / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
