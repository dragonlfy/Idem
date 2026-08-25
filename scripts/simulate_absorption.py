#!/usr/bin/env python3
"""Phase 0.7.3b: what stage-1 absorption would coarsening actually buy?

Stage 1 is prompt identity, which is deterministic: no GPU is needed to answer
"would this serializer change have produced a cache hit?". The sweep showed
absorption pinned at 0.0 even at the coarsest precision, and the field-level
diff blamed exact counts and an unstable top-k metric selection rather than
float precision. This replays the recorded evidence under progressively more
aggressive coarsening and reports the absorption each level would have given.

Reported as an upper bound on exact-cache hits, not as a semantic result: it
says nothing about whether the artifacts would still be correct.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.cache import canonical_json, sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402


def bucket_count(value: Any, relative: float = 0.25) -> Any:
    """Snap a count onto a coarse logarithmic ladder.

    A window holding 41 samples and the next holding 43 is not a difference any
    consumer acts on, but at exact precision it is a guaranteed cache miss.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return value
    if value <= 0:
        return 0
    step = math.log1p(relative)
    return int(round(math.log1p(float(value)) / step))


def coarsen_counts(evidence: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(evidence)
    for metric in out.get("metrics", []):
        if isinstance(metric, dict) and "count" in metric:
            metric["count"] = bucket_count(metric["count"])
    logs = out.get("logs", {})
    if isinstance(logs, dict):
        logs["event_count"] = bucket_count(logs.get("event_count"))
        logs["level_counts"] = {
            key: bucket_count(value) for key, value in (logs.get("level_counts") or {}).items()
        }
        for template in logs.get("top_templates", []) or []:
            template["count"] = bucket_count(template.get("count"))
    traces = out.get("traces", {})
    if isinstance(traces, dict):
        for key in ("span_count", "error_span_count"):
            traces[key] = bucket_count(traces.get(key))
        traces["status_counts"] = {
            key: bucket_count(value)
            for key, value in (traces.get("status_counts") or {}).items()
        }
        for span in traces.get("top_spans", []) or []:
            span["count"] = bucket_count(span.get("count"))
    return out


def stabilize_selection(
    evidence: dict[str, Any], allowed_metrics: list[str]
) -> dict[str, Any]:
    """Pin the metric slate to a per-service constant, ordered by name.

    The sweep selected the top-k metrics by |z|, so the *slate itself* moved
    between windows and guaranteed a different prompt even when every retained
    value was unchanged. A fixed slate makes the selection reproducible.
    """
    out = copy.deepcopy(evidence)
    by_name = {
        item["metric"]: item for item in out.get("metrics", []) if isinstance(item, dict)
    }
    out["metrics"] = [by_name[name] for name in allowed_metrics if name in by_name]
    return out


def drop_top_lists(evidence: dict[str, Any]) -> dict[str, Any]:
    """Replace the churning top-N lists with their cardinality only."""
    out = copy.deepcopy(evidence)
    logs = out.get("logs", {})
    if isinstance(logs, dict) and "top_templates" in logs:
        logs["top_templates"] = {"distinct": len(logs["top_templates"] or [])}
    traces = out.get("traces", {})
    if isinstance(traces, dict) and "top_spans" in traces:
        traces["top_spans"] = {"distinct": len(traces["top_spans"] or [])}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", default="ops_sweep_sources.json")
    parser.add_argument("--output", default="absorption_simulation.json")
    args = parser.parse_args()
    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    payload = json.loads((work / args.sources).read_text(encoding="utf-8"))

    levels = {
        "as_measured": lambda evidence, allowed: evidence,
        "plus_bucketed_counts": lambda evidence, allowed: coarsen_counts(evidence),
        "plus_stable_selection": lambda evidence, allowed: stabilize_selection(
            coarsen_counts(evidence), allowed
        ),
        "plus_dropped_top_lists": lambda evidence, allowed: drop_top_lists(
            stabilize_selection(coarsen_counts(evidence), allowed)
        ),
    }

    results = []
    for condition in payload["conditions"]:
        windows = condition["windows"]
        if len(windows) < 2:
            continue
        # A fixed slate per service: the metrics seen in the first window,
        # which is a choice the pipeline can make offline and keep.
        allowed_by_service = {
            service: sorted(
                item["metric"]
                for item in windows[0]["service_evidence"][service]["metrics"]
            )
            for service in windows[0]["service_evidence"]
        }
        entry = {
            "segment": condition["segment"],
            "slide_s": condition["slide_s"],
            "precision": condition["precision"],
            "raw_overlap_fraction": condition["raw_overlap_fraction"],
            "levels": {},
        }
        for name, transform in levels.items():
            identical = total = 0
            for earlier, later in zip(windows, windows[1:]):
                for service in sorted(earlier["service_evidence"]):
                    if service not in later["service_evidence"]:
                        continue
                    allowed = allowed_by_service.get(service, [])
                    left = transform(earlier["service_evidence"][service], allowed)
                    right = transform(later["service_evidence"][service], allowed)
                    total += 1
                    identical += sha256_text(canonical_json(left)) == sha256_text(
                        canonical_json(right)
                    )
            entry["levels"][name] = {
                "pairs": total,
                "identical_evidence": identical,
                "stage1_absorption_rate": round(identical / total, 6) if total else None,
            }
        results.append(entry)
        print(
            f"{entry['segment']} s{entry['slide_s']} {entry['precision']}: "
            + " ".join(
                f"{name}={entry['levels'][name]['stage1_absorption_rate']}"
                for name in levels
            ),
            flush=True,
        )

    output = work / args.output
    output.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "note": (
                    "Stage-1 only: identical serialized evidence implies an exact "
                    "cache hit. Says nothing about artifact correctness under "
                    "coarsening."
                ),
                "conditions": results,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
