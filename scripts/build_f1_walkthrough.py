#!/usr/bin/env python3
"""F1: one real commit, traced from arrival to the set of artifacts recomputed.

The opening figure. It has to make the problem legible in three seconds: a
commit touches a couple of files, and of the repository's artifacts only a
handful actually need an LLM call. Every artifact is labelled with *why* it was
skipped, and the two reasons are proofs rather than predictions:

  pruned      unreachable in the static provenance graph
  reused      reachable, but its prompt is byte identical
  recomputed  prompt differs, so the call is issued
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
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

WIDTH, HEIGHT = 720, 400


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--repository", default="click")
    parser.add_argument("--revisions", type=int, default=60)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="figures/F1_walkthrough.svg")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repo = work / "code_pilot" / args.repository

    shas = [
        line
        for line in git(repo, "log", "-n", str(args.revisions), "--format=%H").splitlines()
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

    def snapshot(sha: str):
        tree = revision_tree(repo, sha)
        languages = {path: LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in tree}
        contents = {
            path: normalize_source(load(digest), languages[path], "whitespace_comments")["text"]
            for path, digest in tree.items()
        }
        graph = build_graph(tree, contents, languages, top_k=int(args.top_k))
        prompts, inputs = artifact_prompts(graph, contents, languages, args.repository)
        return tree, graph, prompts, inputs

    # Pick the most illustrative pair: a small change that still touches an
    # aggregate, which is where the interesting behaviour lives.
    best = None
    previous = None
    for sha in shas:
        current = snapshot(sha)
        if previous is not None:
            changed = {
                path
                for path in set(previous[0]) | set(current[0])
                if previous[0].get(path) != current[0].get(path)
            }
            present = {path for path in changed if path in current[0]}
            if 1 <= len(present) <= 3:
                score = len(present)
                if best is None or score < best[0]:
                    best = (score, previous, current, present, sha)
        previous = current
        if best is not None and best[0] == 1:
            break
    if best is None:
        raise SystemExit("no suitable commit found")

    _, previous, current, changed, sha = best
    prev_tree, prev_graph, prev_prompts, prev_inputs = previous
    tree, graph, prompts, inputs = current

    affected = graph.affected_artifacts(changed, prev_inputs, inputs)
    all_artifacts = set(prompts) | {graph.change_artifact}
    rows: list[dict[str, Any]] = []
    for artifact in sorted(all_artifacts):
        if artifact not in affected:
            status = "pruned"
            reason = "unreachable in provenance graph"
        elif artifact != graph.change_artifact and prev_prompts.get(artifact) == prompts.get(
            artifact
        ):
            status = "reused"
            reason = "prompt byte-identical"
        else:
            status = "recomputed"
            reason = "prompt differs"
        rows.append(
            {
                "artifact": artifact,
                "layer": artifact.split(":", 1)[0],
                "status": status,
                "reason": reason,
            }
        )

    counts = {
        key: sum(1 for row in rows if row["status"] == key)
        for key in ("pruned", "reused", "recomputed")
    }
    b4 = len(dependency_closure(graph, changed))

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F1_walkthrough.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    summary = (
        f"{args.repository} commit {sha[:10]} touches {len(changed)} file(s); of "
        f"{total} artifacts, {counts['pruned']} are pruned as structurally "
        f"unreachable, {counts['reused']} are reused on a byte-identical prompt, and "
        f"{counts['recomputed']} are recomputed. Dependency-triggered refresh would "
        f"issue {b4} calls."
    )
    (results / "tables" / "F1_walkthrough.txt").write_text(summary + "\n", encoding="utf-8")

    # ---- figure ---------------------------------------------------------
    palette = {"pruned": "#cfd8dc", "reused": "#90caf9", "recomputed": "#ef6c00"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="system-ui,sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
    ]
    left = 24
    top = 30
    parts.append(
        f'<text x="{left}" y="18" font-size="12" fill="#111">'
        f'commit {esc(sha[:10])} — {len(changed)} file(s) changed, '
        f'{total} artifacts, {counts["recomputed"]} LLM calls issued</text>'
    )

    # Grid of artifact cells, grouped by layer.
    order = {"C1": 0, "C2": 1, "C3": 2, "C4": 3}
    rows_sorted = sorted(rows, key=lambda row: (order.get(row["layer"], 9), row["artifact"]))
    columns = 26
    cell = 22
    gap = 3
    for index, row in enumerate(rows_sorted):
        cx = left + (index % columns) * (cell + gap)
        cy = top + (index // columns) * (cell + gap)
        parts.append(
            f'<rect x="{cx}" y="{cy}" width="{cell}" height="{cell}" rx="3" '
            f'fill="{palette[row["status"]]}" stroke="#78909c" stroke-width="0.6">'
            f'<title>{esc(row["artifact"])} — {row["status"]}: {row["reason"]}</title></rect>'
        )
        if row["layer"] in {"C2", "C3", "C4"}:
            parts.append(
                f'<text x="{cx + cell / 2:.1f}" y="{cy + cell / 2 + 3.5:.1f}" '
                f'font-size="8" fill="#37474f" text-anchor="middle">{row["layer"][1]}</text>'
            )

    legend_y = top + ((len(rows_sorted) // columns) + 2) * (cell + gap)
    labels = [
        ("pruned", f"structurally unreachable — {counts['pruned']}"),
        ("reused", f"prompt byte-identical — {counts['reused']}"),
        ("recomputed", f"LLM call issued — {counts['recomputed']}"),
    ]
    for index, (key, label) in enumerate(labels):
        ly = legend_y + index * 22
        parts.append(
            f'<rect x="{left}" y="{ly}" width="14" height="14" rx="3" '
            f'fill="{palette[key]}" stroke="#78909c" stroke-width="0.6"/>'
        )
        parts.append(
            f'<text x="{left + 22}" y="{ly + 11.5}" font-size="11.5" fill="#222">'
            f'{esc(label)}</text>'
        )
    parts.append(
        f'<text x="{left}" y="{legend_y + 3 * 22 + 14}" font-size="11.5" fill="#b71c1c">'
        f'dependency-triggered refresh (B4) would issue {b4} calls</text>'
    )
    parts.append("</svg>")

    output = results / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")
    print(summary)
    print(f"pruned/reused/recomputed = {counts}; B4 would issue {b4}")
    print(output)


if __name__ == "__main__":
    main()
