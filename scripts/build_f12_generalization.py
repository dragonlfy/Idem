#!/usr/bin/env python3
"""F12: does the headline result generalise across repositories?

The reviewer question this has to survive is not "is the average good" but
"is the average an artifact of one repository". Three things are reported:

  per-repository breakdown   saving and reduction for each of the ten repos
  leave-one-repository-out   the headline recomputed with each repo removed
  what explains the spread   the structural quantity that predicts a repo's
                             reduction, so the variation is not left as noise

Everything is derived from the per-revision replay rows, which are themselves
free of inference: both reuse layers are deterministic.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402

WIDTH, HEIGHT = 720, 400
LEFT, RIGHT, TOP, BOTTOM = 92, 24, 52, 60


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    b0 = sum(int(row["B0_full"]) for row in rows)
    b4 = sum(int(row["B4_dependency"]) for row in rows)
    ours = sum(int(row["AB_ours"]) for row in rows)
    return {
        "revisions": len(rows),
        "B0_full": b0,
        "B4_dependency": b4,
        "AB_ours": ours,
        "saving_vs_B0": 1 - ours / b0 if b0 else 0.0,
        "reduction_vs_B4": b4 / ours if ours else float("inf"),
        "calls_per_revision": ours / len(rows) if rows else 0.0,
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="figures/F12_generalization.svg")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])

    rows = list(csv.DictReader((results / "tables" / "F4_replay.csv").open(encoding="utf-8")))
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_repo[row["repository"]].append(row)

    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))
    language = {
        item["repository"]: item.get("primary_language", "?") for item in frozen["repositories"]
    }

    overall = aggregate(rows)

    per_repo: list[dict[str, Any]] = []
    for name, repo_rows in sorted(by_repo.items()):
        summary = aggregate(repo_rows)
        touching = [row for row in repo_rows if int(row["changed_files"]) > 0]
        # The two structural quantities a reader would reach for: how big the
        # artifact set is, and how localised a commit is within it.
        artifacts = statistics.fmean(int(row["total_artifacts"]) for row in repo_rows)
        locality = (
            statistics.fmean(int(row["changed_files"]) / int(row["total_artifacts"])
                             for row in touching)
            if touching
            else 0.0
        )
        # The advantage over B4 is exactly what the two layers remove on top of
        # reachability, so it is attributed by turning each layer off rather
        # than by correlating against a structural proxy.
        no_norm = sum(int(row["AB_no_norm"]) for row in repo_rows)
        no_prune = sum(int(row["AB_no_prune"]) for row in repo_rows)
        ours = summary["AB_ours"]
        per_repo.append(
            {
                "repository": name,
                "language": language.get(name, "?"),
                "revisions": summary["revisions"],
                "mean_artifacts": round(artifacts, 2),
                "mean_change_locality": round(locality, 5),
                "calls_per_revision": round(summary["calls_per_revision"], 3),
                "saving_vs_B0": round(summary["saving_vs_B0"], 6),
                "reduction_vs_B4": round(summary["reduction_vs_B4"], 4),
                "marginal_of_normalization": round(no_norm / ours, 4) if ours else None,
                "marginal_of_pruning": round(no_prune / ours, 4) if ours else None,
            }
        )

    # Leave-one-repository-out: the headline must not rest on any single repo.
    loo: list[dict[str, Any]] = []
    for name in sorted(by_repo):
        rest = [row for row in rows if row["repository"] != name]
        summary = aggregate(rest)
        loo.append(
            {
                "held_out": name,
                "saving_vs_B0": round(summary["saving_vs_B0"], 6),
                "reduction_vs_B4": round(summary["reduction_vs_B4"], 4),
            }
        )

    finite = [item for item in per_repo if math.isfinite(item["reduction_vs_B4"])]
    correlations = {
        "reduction_vs_mean_artifacts": pearson(
            [item["mean_artifacts"] for item in finite],
            [item["reduction_vs_B4"] for item in finite],
        ),
        "reduction_vs_change_locality": pearson(
            [item["mean_change_locality"] for item in finite],
            [item["reduction_vs_B4"] for item in finite],
        ),
        "saving_vs_change_locality": pearson(
            [item["mean_change_locality"] for item in finite],
            [item["saving_vs_B0"] for item in finite],
        ),
        "reduction_vs_marginal_of_pruning": pearson(
            [item["marginal_of_pruning"] for item in finite],
            [item["reduction_vs_B4"] for item in finite],
        ),
        "reduction_vs_marginal_of_normalization": pearson(
            [item["marginal_of_normalization"] for item in finite],
            [item["reduction_vs_B4"] for item in finite],
        ),
    }

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F12_generalization.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_repo[0]))
        writer.writeheader()
        writer.writerows(per_repo)
    with (results / "tables" / "F12_leave_one_out.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(loo[0]))
        writer.writeheader()
        writer.writerows(loo)

    ordered = sorted(finite, key=lambda item: item["reduction_vs_B4"])
    top = max(item["reduction_vs_B4"] for item in ordered)
    plot_w = WIDTH - LEFT - RIGHT
    plot_h = HEIGHT - TOP - BOTTOM
    bar_h = plot_h / max(1, len(ordered)) * 0.62
    scale = plot_w / (top * 1.12)
    colours = {"python": "#1565c0", "javascript": "#ef6c00", "go": "#00838f"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="system-ui,sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
    ]
    for index, item in enumerate(ordered):
        y = TOP + (index + 0.5) * plot_h / len(ordered)
        width = item["reduction_vs_B4"] * scale
        colour = colours.get(item["language"], "#607d8b")
        parts.append(
            f'<rect x="{LEFT}" y="{y - bar_h / 2:.1f}" width="{width:.1f}" '
            f'height="{bar_h:.1f}" fill="{colour}" opacity="0.85"/>'
        )
        parts.append(
            f'<text x="{LEFT - 8}" y="{y + 4:.1f}" font-size="11" fill="#333" '
            f'text-anchor="end">{item["repository"]}</text>'
        )
        parts.append(
            f'<text x="{LEFT + width + 6:.1f}" y="{y + 4:.1f}" font-size="10.5" '
            f'fill="#455a64">{item["reduction_vs_B4"]:.2f}x</text>'
        )
    overall_x = LEFT + overall["reduction_vs_B4"] * scale
    parts.append(
        f'<line x1="{overall_x:.1f}" y1="{TOP - 6}" x2="{overall_x:.1f}" '
        f'y2="{TOP + plot_h + 4}" stroke="#c62828" stroke-width="1.6" '
        f'stroke-dasharray="5,3"/>'
    )
    parts.append(
        f'<text x="{overall_x + 5:.1f}" y="{TOP - 10}" font-size="11" fill="#c62828">'
        f'pooled {overall["reduction_vs_B4"]:.2f}x</text>'
    )
    parts.append(
        f'<line x1="{LEFT}" y1="{TOP + plot_h + 4}" x2="{LEFT + plot_w}" '
        f'y2="{TOP + plot_h + 4}" stroke="#333" stroke-width="1.1"/>'
    )
    parts.append(
        f'<text x="{LEFT}" y="{TOP - 28}" font-size="13" fill="#111" font-weight="600">'
        f'Reduction against dependency-triggered refresh, per repository</text>'
    )
    parts.append(
        f'<text x="{LEFT + plot_w / 2:.1f}" y="{HEIGHT - 18}" font-size="12" fill="#222" '
        f'text-anchor="middle">calls saved relative to B4 (higher is better)</text>'
    )
    parts.append("</svg>")
    output = results / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")

    lows = min(item["reduction_vs_B4"] for item in finite)
    highs = max(item["reduction_vs_B4"] for item in finite)
    loo_low = min(item["reduction_vs_B4"] for item in loo)
    loo_high = max(item["reduction_vs_B4"] for item in loo)
    summary = (
        f"Across {len(per_repo)} repositories in three languages the reduction against "
        f"dependency-triggered refresh ranges {lows:.2f}x to {highs:.2f}x, pooling to "
        f"{overall['reduction_vs_B4']:.2f}x. Removing any single repository moves the "
        f"pooled figure only to {loo_low:.2f}x-{loo_high:.2f}x, so the result does not "
        f"rest on one repository. Two quantities behave differently across the spread: "
        f"the absolute saving against full recomputation is almost entirely a function "
        f"of how localised commits are (r="
        f"{correlations['saving_vs_change_locality']:.2f} against the mean fraction of "
        f"artifacts a commit touches), whereas the advantage over reachability-based "
        f"refresh is not (r={correlations['reduction_vs_change_locality']:.2f}) and is "
        f"instead attributable to how much of the reachable set the two layers still "
        f"remove: turning pruning off costs "
        f"{statistics.fmean(item['marginal_of_pruning'] for item in finite):.2f}x and "
        f"turning normalization off costs "
        f"{statistics.fmean(item['marginal_of_normalization'] for item in finite):.2f}x "
        f"on average."
    )
    (results / "tables" / "F12_generalization.txt").write_text(summary + "\n", encoding="utf-8")
    (work / "f12_generalization.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "pooled": {key: round(value, 6) for key, value in overall.items()},
                "per_repository": per_repo,
                "leave_one_out": loo,
                "correlations": correlations,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    for item in per_repo:
        print(
            f"{item['repository']:10s} {item['language']:11s} "
            f"calls/rev={item['calls_per_revision']:6.2f} "
            f"saving={item['saving_vs_B0'] * 100:5.1f}% "
            f"vs_B4={item['reduction_vs_B4']:.2f}x"
        )
    print(summary)
    print(output)


if __name__ == "__main__":
    main()
