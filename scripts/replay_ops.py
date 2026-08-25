#!/usr/bin/env python3
"""F16: the same reuse machinery on the ops-lite workload.

The point of the case study is that the two deterministic layers are not
code-specific. Nothing about exact reuse or structural pruning assumes an
import graph; they assume (a) prompts whose identity equals their content
identity, and (b) a declared dependency structure.

Ops differs from code in exactly the ways that make it a useful contrast:

* the dependency structure is flat -- a service's L1/L3 depend on that
  service's evidence, and the aggregates depend on everything -- so structural
  pruning has much less to work with;
* the inputs are continuous telemetry rather than discrete edits, so exact
  reuse depends entirely on the serialization being coarse enough, which is
  the numeric-precision axis measured in Phase 0.7.3.

Both layers are deterministic, so no inference is needed to count calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.cache import sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.ops_lite import build_window_source, read_case  # noqa: E402
from svm.ops_prompts import (  # noqa: E402
    build_l1_requests,
    build_l2_requests,
    build_l3_requests,
)


def prompt_text(request: dict[str, Any]) -> str:
    return "\n".join(message["content"] for message in request["messages"])


def window_artifacts(source: dict[str, Any], strip_provenance: bool) -> dict[str, str]:
    """Prompt digest per artifact for one window.

    L3 consumes the L1 artifact, so its digest is computed from the upstream
    digest rather than from real model output; that is exact for counting
    purposes because the artifact is a function of its prompt.
    """
    digests: dict[str, str] = {}
    l1 = {}
    for request in build_l1_requests(source, "v2", strip_provenance):
        service = request["request_id"].rsplit(":", 1)[-1]
        digest = sha256_text(prompt_text(request))
        digests[f"L1:{service}"] = digest
        l1[request["request_id"]] = digest
    l2_request = build_l2_requests(source)[0]
    l2_digest = sha256_text(prompt_text(l2_request))
    digests["L2:global"] = l2_digest
    for request in build_l3_requests(source, l1, l2_digest, "v2", strip_provenance):
        service = request["request_id"].rsplit(":", 1)[-1]
        digests[f"L3:{service}"] = sha256_text(prompt_text(request))
    # L4 aggregates every L3; L5 consumes L4. Their identity therefore follows
    # from the multiset of L3 digests.
    l4 = sha256_text(
        json.dumps(sorted(v for k, v in digests.items() if k.startswith("L3:")))
    )
    digests["L4:global"] = l4
    digests["L5:global"] = sha256_text(l4)
    return digests


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--slide-s", type=int, default=30)
    parser.add_argument("--first-offset-s", type=int, default=60)
    parser.add_argument("--output", default="replay_ops.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    probe_config = config["phase0_5"]["ops_lite_prompt_probe"]
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    case_dir = (
        Path(config["datasets"]["ops_lite_sample"]["path"]) / "cases" / probe_config["case_id"]
    )
    case = read_case(case_dir, with_baseline=True)

    rows: list[dict[str, Any]] = []
    for strip in (False, True):
        for precision in ("full", "sigfig3", "zscore_bucketed"):
            previous: dict[str, str] | None = None
            previous_evidence: dict[str, Any] | None = None
            totals: Counter[str] = Counter()
            transitions = 0
            for index in range(int(args.windows)):
                offset = int(args.first_offset_s) + index * int(args.slide_s)
                source = build_window_source(
                    case,
                    case_id=probe_config["case_id"],
                    case_dir=case_dir,
                    config_path=str(config_path),
                    window_offset_s=offset,
                    window_size_s=int(probe_config["window_size_s"]),
                    top_log_templates=int(probe_config["top_log_templates"]),
                    top_metrics=int(probe_config["top_metrics"]),
                    top_trace_edges=int(probe_config["top_trace_edges"]),
                    metric_granularity="stats5",
                    evidence_version="v2",
                    numeric_precision=precision,
                )
                if not any(
                    value["metrics"] for value in source["service_evidence"].values()
                ):
                    continue
                digests = window_artifacts(source, strip)
                evidence = source["service_evidence"]
                if previous is not None:
                    services = set(evidence) & set(previous_evidence)
                    changed_services = {
                        service
                        for service in services
                        if json.dumps(evidence[service], sort_keys=True)
                        != json.dumps(previous_evidence[service], sort_keys=True)
                    }
                    total = len(digests)
                    # B4: any evidence change refreshes that service's chain and
                    # every aggregate.
                    b4 = 2 * len(changed_services) + (3 if changed_services else 0)
                    # Structural pruning: a service whose evidence is unchanged
                    # cannot move its own L1/L3.
                    affected = {
                        artifact
                        for artifact in digests
                        if artifact.split(":", 1)[1] in changed_services
                        or artifact.endswith(":global")
                    }
                    exact = {
                        artifact
                        for artifact, digest in digests.items()
                        if previous.get(artifact) != digest
                    }
                    totals["B0_full"] += total
                    totals["B4_dependency"] += min(b4, total)
                    totals["AB_ours"] += len(affected & exact)
                    transitions += 1
                previous, previous_evidence = digests, evidence
            if transitions:
                rows.append(
                    {
                        "strip_window_provenance": strip,
                        "precision": precision,
                        "window_transitions": transitions,
                        "B0_full": totals["B0_full"],
                        "B4_dependency": totals["B4_dependency"],
                        "AB_ours": totals["AB_ours"],
                        "saving_vs_B0": round(
                            1 - totals["AB_ours"] / max(1, totals["B0_full"]), 6
                        ),
                        "reduction_vs_B4": round(
                            totals["B4_dependency"] / max(1, totals["AB_ours"]), 4
                        ),
                    }
                )
                print(
                    f"strip={strip} precision={precision:16s} "
                    f"calls={totals['AB_ours']:5d} saving_vs_B0="
                    f"{rows[-1]['saving_vs_B0']:.4f} vs_B4={rows[-1]['reduction_vs_B4']}x",
                    flush=True,
                )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F16_ops_case_study.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    leaky = next(r for r in rows if not r["strip_window_provenance"] and r["precision"] == "full")
    clean = next(r for r in rows if r["strip_window_provenance"] and r["precision"] == "full")
    best = max(rows, key=lambda r: r["reduction_vs_B4"])
    summary = (
        f"On ops-lite the same two layers save {clean['saving_vs_B0'] * 100:.1f}% of calls "
        f"versus full recomputation at full numeric precision, against "
        f"{leaky['saving_vs_B0'] * 100:.1f}% when window provenance is left in the prompt. "
        f"The best configuration ({best['precision']}) reaches "
        f"{best['reduction_vs_B4']:.2f}x against dependency-triggered refresh, well below "
        f"the 1.93x obtained on code: ops has a flat dependency structure, so structural "
        f"pruning has far less to remove."
    )
    (results / "tables" / "F16_ops_case_study.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps({"schema_version": 1, "rows": rows, "summary": summary},
                   ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
