#!/usr/bin/env python3
"""Sensitivity sweep over the deterministic reuse layers.

Every axis here changes how many LLM calls the pipeline issues, and all of them
are decidable without inference, so the whole sweep is CPU-only:

  top_k                 the C3 aggregation bound
  normalization level   none / whitespace / whitespace_comments
  truncation budget     8k / 12k / 24k / unbounded

Reported against the same B0 and B4 baselines as the headline result, so the
numbers compose with F4 rather than living in their own scale.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from replay_incremental import artifact_prompts, dependency_closure  # noqa: E402
from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
import svm.code_prompts as code_prompts  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import build_graph  # noqa: E402


def replay(
    frozen, repos_dir: Path, revisions: int, top_k: int, level: str, budget: int
) -> dict[str, Any]:
    original_budget = code_prompts.FILE_CONTENT_CHARACTER_BUDGET
    code_prompts.FILE_CONTENT_CHARACTER_BUDGET = budget
    totals: Counter[str] = Counter()
    revision_count = 0
    try:
        for item in frozen["repositories"]:
            name = item["repository"]
            repo = repos_dir / name
            shas = [
                line
                for line in git(repo, "log", "-n", str(revisions + 1), "--format=%H").splitlines()
                if line
            ]
            shas.reverse()
            cache: dict[str, str] = {}

            def load(digest: str) -> str:
                if digest not in cache:
                    cache[digest] = subprocess.run(
                        ["git", "-C", str(repo), "cat-file", "blob", digest],
                        capture_output=True,
                    ).stdout.decode("utf-8", "replace")
                return cache[digest]

            state = None
            for sha in shas:
                tree = revision_tree(repo, sha)
                if not tree:
                    continue
                languages = {path: LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in tree}
                contents = {
                    path: normalize_source(load(digest), languages[path], level)["text"]
                    for path, digest in tree.items()
                }
                graph = build_graph(tree, contents, languages, top_k=top_k)
                prompts, inputs = artifact_prompts(graph, contents, languages, name)
                if state is None:
                    state = (tree, prompts, inputs, graph)
                    continue
                previous_tree, previous_prompts, previous_inputs, _ = state
                changed = {
                    path
                    for path in set(previous_tree) | set(tree)
                    if previous_tree.get(path) != tree.get(path)
                }
                present = {path for path in changed if path in tree}
                prompt_changed = {
                    artifact
                    for artifact, digest in prompts.items()
                    if previous_prompts.get(artifact) != digest
                }
                prompt_changed.add(graph.change_artifact)
                affected = graph.affected_artifacts(present, previous_inputs, inputs)
                totals["B0_full"] += len(prompts) + 1
                totals["B4_dependency"] += len(dependency_closure(graph, present))
                totals["AB_ours"] += len(prompt_changed & affected)
                revision_count += 1
                state = (tree, prompts, inputs, graph)
    finally:
        code_prompts.FILE_CONTENT_CHARACTER_BUDGET = original_budget
    return {
        "revisions": revision_count,
        "B0_full": totals["B0_full"],
        "B4_dependency": totals["B4_dependency"],
        "AB_ours": totals["AB_ours"],
        "saving_vs_B0": round(1 - totals["AB_ours"] / max(1, totals["B0_full"]), 6),
        "reduction_vs_B4": round(
            totals["B4_dependency"] / max(1, totals["AB_ours"]), 4
        ),
        "calls_per_revision": round(totals["AB_ours"] / max(1, revision_count), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--revisions", type=int, default=20)
    parser.add_argument("--output", default="sensitivity.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))

    base = {"top_k": 10, "level": "whitespace_comments", "budget": 12000}
    axes = {
        "top_k": [5, 10, 20, 40],
        "level": ["none", "whitespace", "whitespace_comments"],
        "budget": [8000, 12000, 24000, 10**9],
    }

    rows: list[dict[str, Any]] = []
    for axis, values in axes.items():
        for value in values:
            settings = dict(base)
            settings[axis] = value
            outcome = replay(
                frozen,
                repos_dir,
                args.revisions,
                int(settings["top_k"]),
                str(settings["level"]),
                int(settings["budget"]),
            )
            rows.append(
                {
                    "axis": axis,
                    "value": "unbounded" if value == 10**9 else value,
                    **{key: settings[key] for key in ("top_k", "level", "budget")},
                    **outcome,
                }
            )
            print(
                f"{axis}={value}: calls/rev={outcome['calls_per_revision']} "
                f"saving_vs_B0={outcome['saving_vs_B0']:.4f} "
                f"vs_B4={outcome['reduction_vs_B4']}x",
                flush=True,
            )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F_sensitivity.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best = max(rows, key=lambda row: row["reduction_vs_B4"])
    summary = (
        f"Across {len(rows)} configurations the reduction against dependency-triggered "
        f"refresh ranges {min(row['reduction_vs_B4'] for row in rows):.2f}x to "
        f"{max(row['reduction_vs_B4'] for row in rows):.2f}x; the best setting is "
        f"{best['axis']}={best['value']}."
    )
    (results / "tables" / "F_sensitivity.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps({"schema_version": 1, "rows": rows, "summary": summary},
                   ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
