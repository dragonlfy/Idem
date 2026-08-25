#!/usr/bin/env python3
"""F13c: how the advantage decays as changes arrive faster than refreshes.

Every incremental system has a density at which it stops paying: if enough of
the input changes between two refreshes, the reachable set covers the whole
artifact graph and incremental maintenance degenerates to full recomputation.
Locating that point is more useful than reporting a single arrival rate.

The knob is the batching factor k: refresh once every k commits rather than on
every commit. Raising k has two opposite effects, and the figure has to show
both or it is misleading:

  cost      fewer refreshes, so fewer calls *per commit* -- batching always
            looks better on this axis alone;
  freshness an artifact can now lag its input by up to k commits, which is
            exactly the staleness the deterministic layers otherwise avoid.

Both reuse layers are deterministic, so no inference is needed.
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
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import build_graph  # noqa: E402

WIDTH, HEIGHT = 680, 400
LEFT, RIGHT, TOP, BOTTOM = 70, 62, 52, 62


def state_at(repo: Path, sha: str, load, top_k: int, name: str):
    tree = revision_tree(repo, sha)
    if not tree:
        return None
    languages = {path: LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in tree}
    normalized = {
        path: normalize_source(load(digest), languages[path], "whitespace_comments")["text"]
        for path, digest in tree.items()
    }
    graph = build_graph(tree, normalized, languages, top_k=top_k)
    prompts, inputs = artifact_prompts(graph, normalized, languages, name)
    return {"tree": tree, "prompts": prompts, "inputs": inputs, "graph": graph}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--revisions", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--strides", default="1,2,4,8,16")
    parser.add_argument("--output", default="figures/F13_arrival_rate.svg")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))
    strides = [int(item) for item in args.strides.split(",")]

    rows: list[dict[str, Any]] = []
    for stride in strides:
        totals: Counter[str] = Counter()
        refreshes = 0
        commits = 0
        for item in frozen["repositories"]:
            name = item["repository"]
            repo = repos_dir / name
            shas = [
                line
                for line in git(
                    repo, "log", "-n", str(args.revisions + 1), "--format=%H"
                ).splitlines()
                if line
            ]
            shas.reverse()
            blob_cache: dict[str, str] = {}

            def load(digest: str) -> str:
                if digest not in blob_cache:
                    blob_cache[digest] = subprocess.run(
                        ["git", "-C", str(repo), "cat-file", "blob", digest],
                        capture_output=True,
                    ).stdout.decode("utf-8", "replace")
                return blob_cache[digest]

            # Refresh points are every k-th commit; the commits in between are
            # never materialised, which is what batching means.
            picked = shas[::stride]
            previous = None
            for sha in picked:
                current = state_at(repo, sha, load, int(args.top_k), name)
                if current is None:
                    continue
                if previous is not None:
                    changed = {
                        path
                        for path in set(previous["tree"]) | set(current["tree"])
                        if previous["tree"].get(path) != current["tree"].get(path)
                    }
                    present = {path for path in changed if path in current["tree"]}
                    prompt_changed = {
                        artifact
                        for artifact, digest in current["prompts"].items()
                        if previous["prompts"].get(artifact) != digest
                    }
                    prompt_changed.add(current["graph"].change_artifact)
                    affected = current["graph"].affected_artifacts(
                        present, previous["inputs"], current["inputs"]
                    )
                    totals["B0_full"] += len(current["prompts"]) + 1
                    totals["B4_dependency"] += len(
                        dependency_closure(current["graph"], present)
                    )
                    totals["AB_ours"] += len(prompt_changed & affected)
                    totals["changed_files"] += len(present)
                    refreshes += 1
                    commits += stride
                previous = current

        row = {
            "stride_commits": stride,
            "refreshes": refreshes,
            "commits_covered": commits,
            "mean_changed_files_per_refresh": round(
                totals["changed_files"] / max(1, refreshes), 3
            ),
            "calls_per_refresh": round(totals["AB_ours"] / max(1, refreshes), 3),
            "calls_per_commit": round(totals["AB_ours"] / max(1, commits), 4),
            "B0_per_commit": round(totals["B0_full"] / max(1, commits), 4),
            "B4_per_commit": round(totals["B4_dependency"] / max(1, commits), 4),
            "saving_vs_B0": round(1 - totals["AB_ours"] / max(1, totals["B0_full"]), 6),
            "reduction_vs_B4": round(
                totals["B4_dependency"] / max(1, totals["AB_ours"]), 4
            ),
            "max_staleness_commits": stride - 1,
        }
        rows.append(row)
        print(
            f"k={stride:3d} refreshes={refreshes:4d} "
            f"changed/refresh={row['mean_changed_files_per_refresh']:6.2f} "
            f"calls/commit={row['calls_per_commit']:7.3f} "
            f"vs_B4={row['reduction_vs_B4']:.2f}x lag<={row['max_staleness_commits']}",
            flush=True,
        )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F13_arrival_rate.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import math

    plot_w = WIDTH - LEFT - RIGHT
    plot_h = HEIGHT - TOP - BOTTOM
    xs = [math.log2(row["stride_commits"]) for row in rows]
    lo, hi = min(xs), max(xs)
    span = (hi - lo) or 1.0
    cost_max = max(row["B0_per_commit"] for row in rows)
    red_max = max(row["reduction_vs_B4"] for row in rows) * 1.15

    def px(stride: int) -> float:
        return LEFT + (math.log2(stride) - lo) / span * plot_w

    def py_cost(value: float) -> float:
        return TOP + (1 - value / cost_max) * plot_h

    def py_red(value: float) -> float:
        return TOP + (1 - value / red_max) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="system-ui,sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
    ]
    for step in range(6):
        gy = TOP + step * plot_h / 5
        parts.append(
            f'<line x1="{LEFT}" y1="{gy:.1f}" x2="{LEFT + plot_w}" y2="{gy:.1f}" '
            f'stroke="#eceff1" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{LEFT - 8}" y="{gy + 4:.1f}" font-size="10.5" fill="#6a1b9a" '
            f'text-anchor="end">{cost_max * (1 - step / 5):.1f}</text>'
        )
        parts.append(
            f'<text x="{LEFT + plot_w + 8}" y="{gy + 4:.1f}" font-size="10.5" '
            f'fill="#c62828">{red_max * (1 - step / 5):.2f}x</text>'
        )
    for row in rows:
        parts.append(
            f'<text x="{px(row["stride_commits"]):.1f}" y="{TOP + plot_h + 18}" '
            f'font-size="11" fill="#555" text-anchor="middle">k={row["stride_commits"]}</text>'
        )

    def line(key: str, mapper, colour: str, dash: str = "") -> str:
        pieces = " ".join(
            f"{px(row['stride_commits']):.1f},{mapper(row[key]):.1f}" for row in rows
        )
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'<polyline points="{pieces}" fill="none" stroke="{colour}" '
            f'stroke-width="2.2"{extra}/>'
        )

    parts.append(line("B0_per_commit", py_cost, "#9e9e9e", "5,3"))
    parts.append(line("B4_per_commit", py_cost, "#6a1b9a", "5,3"))
    parts.append(line("calls_per_commit", py_cost, "#1565c0"))
    parts.append(line("reduction_vs_B4", py_red, "#c62828"))
    for row in rows:
        gx = px(row["stride_commits"])
        parts.append(
            f'<circle cx="{gx:.1f}" cy="{py_cost(row["calls_per_commit"]):.1f}" r="4" '
            f'fill="#1565c0"/>'
        )
        parts.append(
            f'<circle cx="{gx:.1f}" cy="{py_red(row["reduction_vs_B4"]):.1f}" r="4" '
            f'fill="#c62828"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{py_red(row["reduction_vs_B4"]) - 9:.1f}" '
            f'font-size="9.5" fill="#c62828" text-anchor="middle">'
            f'{row["reduction_vs_B4"]:.2f}x</text>'
        )
    parts.append(
        f'<rect x="{LEFT}" y="{TOP}" width="{plot_w}" height="{plot_h}" fill="none" '
        f'stroke="#333" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{LEFT}" y="{TOP - 30}" font-size="13" fill="#111" font-weight="600">'
        f'Batching k commits per refresh: cost falls, advantage narrows, staleness grows</text>'
    )
    parts.append(
        f'<text x="{LEFT}" y="{TOP - 12}" font-size="10.5" fill="#555">'
        f'left axis: LLM calls per commit (grey B0, purple B4, blue A+B) &#183; '
        f'right axis: A+B advantage over B4 &#183; artifacts may lag by up to k-1 commits</text>'
    )
    parts.append(
        f'<text x="{LEFT + plot_w / 2:.1f}" y="{HEIGHT - 18}" font-size="12" fill="#222" '
        f'text-anchor="middle">batching factor k (commits per refresh, log scale)</text>'
    )
    parts.append("</svg>")
    output = results / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")

    first, last = rows[0], rows[-1]
    summary = (
        f"Batching k commits into one refresh cuts calls per commit from "
        f"{first['calls_per_commit']:.2f} at k=1 to {last['calls_per_commit']:.2f} at "
        f"k={last['stride_commits']}, but it is not free on either side. The advantage "
        f"over dependency-triggered refresh narrows from "
        f"{first['reduction_vs_B4']:.2f}x to {last['reduction_vs_B4']:.2f}x as the "
        f"reachable set widens ({first['mean_changed_files_per_refresh']:.1f} to "
        f"{last['mean_changed_files_per_refresh']:.1f} changed files per refresh), and "
        f"an artifact may lag its input by up to k-1 commits -- the staleness the "
        f"deterministic layers otherwise eliminate. Batching therefore trades the "
        f"paper's zero-staleness guarantee for throughput, and the two must be reported "
        f"together."
    )
    (results / "tables" / "F13_arrival_rate.txt").write_text(summary + "\n", encoding="utf-8")
    (work / "arrival_rate.json").write_text(
        json.dumps(
            {"schema_version": 1, "rows": rows, "summary": summary},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(summary)
    print(output)


if __name__ == "__main__":
    main()
