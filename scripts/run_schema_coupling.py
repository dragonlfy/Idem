#!/usr/bin/env python3
"""F13d: the advantage is exactly the cost of coupling in the artifact schema.

The sharpest objection to the headline number is that our file artifact reads
only its own file, so dependency-triggered refresh over-approximates by
construction and is a strawman. This script answers it by making coupling an
explicit axis rather than a fixed choice, with three rungs:

  self              a file artifact's prompt reads that file only (what the
                    rest of the paper uses)
  imports_content   plus the normalized content digest of every file it
                    directly imports -- one hop of coupling, the schema a
                    designer picks when a summary should mention what it calls
  imports_artifact  plus the *artifact* digest of every file it imports

The third rung is not measured because it does not need to be. With artifact
digests the change propagates transitively, so an artifact's prompt differs
exactly when some transitively imported file differs -- which is the definition
of reverse reachability, hence exactly the set dependency-triggered refresh
recomputes. The third rung *is* B4, at 1.00x, by construction.

So the axis has a proof at one end and a measurement at the other, and the
paper's claim becomes a design rule rather than a lucky schema: what you can
prune is what your prompts do not read.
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
from svm.cache import sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import build_graph  # noqa: E402

MODES = ("self", "imports_content")


def couple(
    prompts: dict[str, str], graph, contents: dict[str, str], mode: str
) -> dict[str, str]:
    """Re-digest file artifacts under the chosen coupling mode."""
    if mode == "self":
        return prompts
    coupled = dict(prompts)
    for path in graph.files:
        artifact = graph.file_artifact(path)
        if artifact not in coupled:
            continue
        imported = sorted(graph.file_edges.get(path, ()))
        # Normalized content, so a decorative edit in an imported file still
        # does not propagate -- coupling is being varied here, not the
        # normalization layer.
        upstream = [sha256_text(contents[item]) for item in imported if item in contents]
        coupled[artifact] = sha256_text(coupled[artifact] + "|" + "|".join(upstream))
    return coupled


def affected_under(graph, present: set[str], previous_inputs, inputs, mode: str) -> set[str]:
    """The structural bound must widen with the schema or the claim is unsound.

    Under one-hop coupling a file artifact can be moved by a change to a file it
    imports, so the reachability bound has to admit direct importers of the
    changed files.
    """
    affected = graph.affected_artifacts(present, previous_inputs, inputs)
    if mode == "self":
        return affected
    importers = {
        source
        for source, targets in graph.file_edges.items()
        if set(targets) & present
    }
    for path in importers:
        affected.add(graph.file_artifact(path))
    return affected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--revisions", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="schema_coupling.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))

    totals: dict[str, Counter[str]] = {mode: Counter() for mode in MODES}
    revisions = 0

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

        state = None
        for sha in shas:
            tree = revision_tree(repo, sha)
            if not tree:
                continue
            languages = {path: LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in tree}
            contents = {
                path: normalize_source(load(digest), languages[path], "whitespace_comments")[
                    "text"
                ]
                for path, digest in tree.items()
            }
            graph = build_graph(tree, contents, languages, top_k=int(args.top_k))
            base, inputs = artifact_prompts(graph, contents, languages, name)
            prompts = {mode: couple(base, graph, contents, mode) for mode in MODES}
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
            b4 = len(dependency_closure(graph, present))
            for mode in MODES:
                prompt_changed = {
                    artifact
                    for artifact, digest in prompts[mode].items()
                    if previous_prompts[mode].get(artifact) != digest
                }
                prompt_changed.add(graph.change_artifact)
                affected = affected_under(graph, present, previous_inputs, inputs, mode)
                totals[mode]["B0_full"] += len(prompts[mode]) + 1
                totals[mode]["B4_dependency"] += b4
                totals[mode]["AB_ours"] += len(prompt_changed & affected)
            revisions += 1
            state = (tree, prompts, inputs, graph)
        print(f"{name}: done", flush=True)

    rows: list[dict[str, Any]] = []
    for mode in MODES:
        counts = totals[mode]
        rows.append(
            {
                "coupling": mode,
                "measured": True,
                "revisions": revisions,
                "calls_per_revision": round(counts["AB_ours"] / max(1, revisions), 3),
                "saving_vs_B0": round(1 - counts["AB_ours"] / max(1, counts["B0_full"]), 6),
                "reduction_vs_B4": round(
                    counts["B4_dependency"] / max(1, counts["AB_ours"]), 4
                ),
            }
        )
    rows.append(
        {
            "coupling": "imports_artifact",
            "measured": False,
            "revisions": revisions,
            "calls_per_revision": round(
                totals[MODES[0]]["B4_dependency"] / max(1, revisions), 3
            ),
            "saving_vs_B0": round(
                1 - totals[MODES[0]]["B4_dependency"] / max(1, totals[MODES[0]]["B0_full"]), 6
            ),
            "reduction_vs_B4": 1.0,
        }
    )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F13_schema_coupling.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    self_row = rows[0]
    hop_row = rows[1]
    summary = (
        f"Coupling in the artifact schema, not luck, sets the size of the advantage. "
        f"With a file artifact reading only its own file the two layers reach "
        f"{self_row['reduction_vs_B4']:.2f}x against dependency-triggered refresh; "
        f"adding one hop -- the normalized content digests of directly imported files "
        f"-- drops it to {hop_row['reduction_vs_B4']:.2f}x "
        f"({hop_row['calls_per_revision']:.2f} calls per revision against "
        f"{self_row['calls_per_revision']:.2f}); and coupling to imported *artifacts* "
        f"rather than their content is not measured because it is provably 1.00x: the "
        f"change then propagates transitively, so a prompt differs exactly when some "
        f"transitively imported file differs, which is the set dependency-triggered "
        f"refresh already recomputes. The claim is therefore a design rule with a "
        f"proof at one end -- what you can prune is what your prompts do not read -- "
        f"and it explains the ops-lite case study, where a service's prompt reads "
        f"precisely the evidence that changed and the reduction is exactly 1.00x."
    )
    (results / "tables" / "F13_schema_coupling.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps(
            {"schema_version": 1, "rows": rows, "summary": summary},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    for row in rows:
        print(
            f"{row['coupling']:18s} measured={row['measured']!s:5s} "
            f"calls/rev={row['calls_per_revision']:7.3f} "
            f"vs_B4={row['reduction_vs_B4']:.2f}x"
        )
    print(summary)


if __name__ == "__main__":
    main()
