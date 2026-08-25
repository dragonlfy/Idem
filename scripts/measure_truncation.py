#!/usr/bin/env python3
"""W0.2: how much does the 12,000-character prompt budget actually hide?

Two questions, both answerable without a GPU:

1. What share of the frozen corpus exceeds each candidate budget?
2. For real edits, what share of the *changed content* falls entirely beyond
   the cut, so the model never sees the change at all?

The content digest added in 0.8.1 means such an edit is no longer a silent
cache hit -- it is correctly recomputed -- but the model still answers from a
truncated view, so the artifact may be wrong rather than stale. That is the
limitation this quantifies.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402

BUDGETS = (8000, 12000, 24000, 10**9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="delta_events.json")
    parser.add_argument("--level", default="whitespace_comments")
    parser.add_argument("--output", default="truncation_measurement.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))
    events = json.loads((work / args.events).read_text(encoding="utf-8"))["events"]

    # (1) corpus-wide file size distribution, after normalization.
    sizes: list[int] = []
    per_repo: dict[str, list[int]] = {}
    cache: dict[tuple[str, str], str] = {}
    for item in frozen["repositories"]:
        name = item["repository"]
        repo = repos_dir / name
        head = git(repo, "rev-parse", "HEAD").strip()
        tree = revision_tree(repo, head)
        lengths = []
        for path, digest in tree.items():
            key = (name, digest)
            if key not in cache:
                cache[key] = subprocess.run(
                    ["git", "-C", str(repo), "cat-file", "blob", digest],
                    capture_output=True,
                ).stdout.decode("utf-8", "replace")
            language = LANGUAGE_BY_SUFFIX[Path(path).suffix]
            text = normalize_source(cache[key], language, args.level)["text"]
            lengths.append(len(text))
        per_repo[name] = lengths
        sizes.extend(lengths)

    ordered = sorted(sizes)
    distribution = {
        str(budget): {
            "files_over_budget": sum(1 for value in sizes if value > budget),
            "share_over_budget": round(
                sum(1 for value in sizes if value > budget) / len(sizes), 6
            ),
        }
        for budget in BUDGETS
        if budget < 10**9
    }

    # (2) for real edits, does the changed region fall beyond the cut?
    beyond = {str(budget): 0 for budget in BUDGETS if budget < 10**9}
    partial = {str(budget): 0 for budget in BUDGETS if budget < 10**9}
    considered = 0
    for event in events:
        if event["kind"] != "substantive":
            continue
        repo = repos_dir / event["repository"]
        texts = {}
        for side in ("before_blob", "after_blob"):
            key = (event["repository"], event[side])
            if key not in cache:
                cache[key] = subprocess.run(
                    ["git", "-C", str(repo), "cat-file", "blob", event[side]],
                    capture_output=True,
                ).stdout.decode("utf-8", "replace")
            texts[side] = normalize_source(
                cache[key], event["language"], args.level
            )["text"]
        before, after = texts["before_blob"], texts["after_blob"]
        considered += 1
        # First differing character position: everything before it is shared.
        limit = min(len(before), len(after))
        first_difference = limit
        for index in range(limit):
            if before[index] != after[index]:
                first_difference = index
                break
        else:
            first_difference = limit
        for budget in BUDGETS:
            if budget >= 10**9:
                continue
            if first_difference >= budget:
                beyond[str(budget)] += 1
            elif max(len(before), len(after)) > budget:
                partial[str(budget)] += 1

    rows = []
    for budget in BUDGETS:
        if budget >= 10**9:
            rows.append(
                {
                    "budget_chars": "none",
                    "files_over_budget_share": 0.0,
                    "edits_entirely_beyond_cut": 0,
                    "edits_partially_truncated": 0,
                    "edits_considered": considered,
                }
            )
            continue
        rows.append(
            {
                "budget_chars": budget,
                "files_over_budget_share": distribution[str(budget)]["share_over_budget"],
                "edits_entirely_beyond_cut": beyond[str(budget)],
                "edits_partially_truncated": partial[str(budget)],
                "edits_considered": considered,
            }
        )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F17_truncation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    current = distribution["12000"]
    summary = (
        f"At the 12,000-character budget {current['files_over_budget']} of "
        f"{len(sizes)} normalized files ({current['share_over_budget'] * 100:.1f}%) are "
        f"truncated, and {beyond['12000']} of {considered} substantive edits "
        f"({beyond['12000'] / max(1, considered) * 100:.1f}%) change only content "
        f"beyond the cut, so the model answers from a view that omits the edit."
    )
    (results / "tables" / "F17_truncation.txt").write_text(summary + "\n", encoding="utf-8")

    payload = {
        "schema_version": 1,
        "normalization_level": args.level,
        "files_measured": len(sizes),
        "file_size_quantiles": {
            "p50": ordered[len(ordered) // 2],
            "p90": ordered[int(len(ordered) * 0.9)],
            "p99": ordered[int(len(ordered) * 0.99)],
            "max": ordered[-1],
        },
        "over_budget": distribution,
        "edits_considered": considered,
        "edits_entirely_beyond_cut": beyond,
        "edits_partially_truncated": partial,
        "per_repository_over_12000": {
            name: sum(1 for value in lengths if value > 12000)
            for name, lengths in sorted(per_repo.items())
        },
        "summary": summary,
    }
    (work / args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(summary)
    print(json.dumps(payload["file_size_quantiles"]))
    print(work / args.output)


if __name__ == "__main__":
    main()
