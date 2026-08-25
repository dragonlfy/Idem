#!/usr/bin/env python3
"""Do structural properties of the graph predict where pruning pays? No.

F16 found the reduction against dependency-triggered refresh collapses to 1.00x
on ops, and F12 found the three Go repositories at the bottom of the range. The
obvious hypothesis is that their dependency graphs are flatter. This script
tests that hypothesis rather than asserting it, and the hypothesis fails.

The predictor tried is the single-file B4 reach: build the provenance graph at
HEAD and, for each source file, ask what fraction of all artifacts a change to
that file makes dependency-triggered refresh recompute. It is computed from the
graph alone at one revision, with no reference to any measured saving, so
correlating it against the outcome is a real test.

It does not predict the outcome (see the reported r). Recording the negative
result matters because it rules out the intuitive story: the advantage over
dependency-triggered refresh is not a function of how dense the import graph
is. The gap has an exact account instead -- see attribute_pruning_gap.py --
namely the difference between what a prompt reads and what dependency analysis
assumes it reads, which is a property of the artifact schema rather than a
continuous property of the graph.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from build_f12_generalization import pearson  # noqa: E402
from replay_incremental import dependency_closure  # noqa: E402
from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import build_graph  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="figures/F13_graph_shape.svg")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))

    measured = {
        row["repository"]: float(row["reduction_vs_B4"])
        for row in csv.DictReader(
            (results / "tables" / "F12_generalization.csv").open(encoding="utf-8")
        )
    }

    rows: list[dict[str, Any]] = []
    for item in frozen["repositories"]:
        name = item["repository"]
        repo = repos_dir / name
        head = git(repo, "rev-parse", "HEAD").strip()
        tree = revision_tree(repo, head)
        if not tree:
            continue
        languages = {path: LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in tree}
        contents = {}
        for path, digest in tree.items():
            blob = subprocess.run(
                ["git", "-C", str(repo), "cat-file", "blob", digest],
                capture_output=True,
            ).stdout.decode("utf-8", "replace")
            contents[path] = normalize_source(blob, languages[path], "whitespace_comments")[
                "text"
            ]
        graph = build_graph(tree, contents, languages, top_k=int(args.top_k))
        total = len(graph.artifacts()) + 1  # + the change-summary artifact
        # The quantity that matters is B4's reach, not ours. Our bound never
        # follows import edges -- a file artifact's prompt is built from that
        # file's content alone, so an importer's prompt is byte-identical when
        # only the imported file changed. B4 refreshes the importer anyway, and
        # that gap is precisely what structural pruning removes.
        reaches = []
        for path in tree:
            reaches.append(len(dependency_closure(graph, {path})))
        fractions = [value / total for value in reaches]
        rows.append(
            {
                "repository": name,
                "language": item.get("primary_language", "?"),
                "artifacts_at_head": total,
                "source_files": len(tree),
                "modules": item.get("modules"),
                "mean_single_file_B4_reach": round(statistics.fmean(fractions), 5),
                "median_single_file_B4_reach": round(statistics.median(fractions), 5),
                "measured_reduction_vs_B4": measured.get(name),
            }
        )
        print(
            f"{name:10s} artifacts={total:4d} mean_reach="
            f"{rows[-1]['mean_single_file_B4_reach']:.3f} "
            f"reduction={measured.get(name)}",
            flush=True,
        )

    usable = [row for row in rows if row["measured_reduction_vs_B4"]]
    correlation = pearson(
        [row["mean_single_file_B4_reach"] for row in usable],
        [row["measured_reduction_vs_B4"] for row in usable],
    )
    log_correlation = pearson(
        [math.log(row["mean_single_file_B4_reach"]) for row in usable],
        [math.log(row["measured_reduction_vs_B4"]) for row in usable],
    )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F13_graph_shape.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = (
        f"Single-file B4 reach -- the fraction of all artifacts that "
        f"dependency-triggered refresh recomputes for a change to one file, "
        f"measured from the provenance graph at HEAD and independent of any saving "
        f"count -- ranges "
        f"{min(row['mean_single_file_B4_reach'] for row in rows):.3f} to "
        f"{max(row['mean_single_file_B4_reach'] for row in rows):.3f} across the ten "
        f"repositories. It does NOT predict the measured reduction against "
        f"dependency-triggered refresh (r={correlation:.2f}; r={log_correlation:.2f} in "
        f"logs), and neither do repository size (r=-0.02) or change locality "
        f"(r=-0.11), both reported in F12. The intuitive story -- that the advantage "
        f"tracks how dense the import graph is -- is therefore not supported. What "
        f"does account for the gap is not a graph statistic but the difference "
        f"between what a prompt reads and what dependency analysis assumes it reads; "
        f"that decomposition is exact and is reported in F13_pruning_gap."
    )
    (results / "tables" / "F13_graph_shape.txt").write_text(summary + "\n", encoding="utf-8")
    (work / "graph_shape.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "rows": rows,
                "pearson_reach_vs_reduction": correlation,
                "pearson_log_reach_vs_log_reduction": log_correlation,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
