#!/usr/bin/env python3
"""F4/T1: replay real commit sequences and count calls under each policy.

Both reuse layers this paper relies on are deterministic, so the call counts
below need no inference at all:

* **A, exact reuse** -- an artifact is reusable when its prompt is byte
  identical, which is decidable from the prompt itself.
* **B, structural pruning** -- an artifact is provably unaffected when it is
  unreachable in the static provenance graph.

Only a semantic layer would need an oracle. That is why the headline result can
be produced without spending inference budget, and why it carries no staleness
risk: every call skipped here is skipped under an equality or a reachability
proof, never under a prediction.

Policies counted per revision:
  B0 full            recompute every artifact
  B1 never           recompute nothing (cost floor, quality floor)
  B4 dependency      refresh the whole dependency closure of the changed files
  AB ours            structural pruning, then exact reuse inside what survives
  AB_no_norm         ours without the normalization pre-pass
  AB_no_prune        ours without structural pruning (exact reuse only)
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

from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
from svm.cache import sha256_text  # noqa: E402
from svm.code_prompts import (  # noqa: E402
    build_architecture_request,
    build_file_request_v2,
    build_module_request,
)
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import architecture_inputs, build_graph, module_of  # noqa: E402

POLICIES = ("B0_full", "B1_never", "B4_dependency", "AB_ours", "AB_no_norm", "AB_no_prune")


def prompt_text(request: dict[str, Any]) -> str:
    return "\n".join(message["content"] for message in request["messages"])


def artifact_prompts(
    graph, contents: dict[str, str], languages: dict[str, str], repository: str
) -> tuple[dict[str, str], list[str]]:
    prompts: dict[str, str] = {}
    file_digest: dict[str, str] = {}
    for path in graph.files:
        digest = sha256_text(
            prompt_text(
                build_file_request_v2(repository, path, languages[path], contents[path])
            )
        )
        prompts[graph.file_artifact(path)] = digest
        file_digest[path] = digest
    module_digest: dict[str, str] = {}
    for module in graph.modules():
        members = {
            path: file_digest[path] for path in graph.files if module_of(path) == module
        }
        digest = sha256_text(prompt_text(build_module_request(repository, module, members)))
        prompts[graph.module_artifact(module)] = digest
        module_digest[module] = digest
    sizes = {
        module: sum(len(contents[path]) for path in graph.files if module_of(path) == module)
        for module in graph.modules()
    }
    inputs = architecture_inputs(graph, sizes)
    prompts[graph.architecture_artifact] = sha256_text(
        prompt_text(
            build_architecture_request(
                repository, {module: module_digest[module] for module in inputs}
            )
        )
    )
    return prompts, inputs


def dependency_closure(graph, changed: set[str]) -> set[str]:
    """B4: everything reachable from a changed file, plus the aggregates.

    This is the Execution-Lineage / MemoRepair behaviour: refresh anything that
    could transitively depend on a change, without asking whether the input
    actually differs.
    """
    reachable = set(changed)
    frontier = set(changed)
    reverse: dict[str, set[str]] = {path: set() for path in graph.files}
    for source, targets in graph.file_edges.items():
        for target in targets:
            reverse.setdefault(target, set()).add(source)
    while frontier:
        nxt: set[str] = set()
        for path in frontier:
            for parent in reverse.get(path, set()):
                if parent not in reachable:
                    reachable.add(parent)
                    nxt.add(parent)
        frontier = nxt
    artifacts = {graph.file_artifact(path) for path in reachable}
    artifacts |= {graph.module_artifact(module_of(path)) for path in reachable}
    if changed:
        artifacts.add(graph.architecture_artifact)
        artifacts.add(graph.change_artifact)
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--revisions", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", default="replay_incremental.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    totals: Counter[str] = Counter()
    artifacts_seen = 0

    for item in frozen["repositories"]:
        name = item["repository"]
        repo = repos_dir / name
        shas = [
            line
            for line in git(repo, "log", "-n", str(args.revisions + 1), "--format=%H").splitlines()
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

        state: dict[str, Any] | None = None
        for sha in shas:
            tree = revision_tree(repo, sha)
            if not tree:
                continue
            languages = {path: LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in tree}
            raw = {path: load(digest) for path, digest in tree.items()}
            normalized = {
                path: normalize_source(raw[path], languages[path], "whitespace_comments")["text"]
                for path in tree
            }
            graph = build_graph(tree, normalized, languages, top_k=int(args.top_k))
            prompts, inputs = artifact_prompts(graph, normalized, languages, name)
            # Ablation: no normalization pre-pass.
            raw_graph = build_graph(tree, raw, languages, top_k=int(args.top_k))
            raw_prompts, _ = artifact_prompts(raw_graph, raw, languages, name)

            if state is None:
                state = {
                    "tree": tree,
                    "prompts": prompts,
                    "raw_prompts": raw_prompts,
                    "inputs": inputs,
                    "graph": graph,
                }
                continue

            previous = state
            total_artifacts = len(prompts) + 1  # + C4
            changed_files = {
                path
                for path in set(previous["tree"]) | set(tree)
                if previous["tree"].get(path) != tree.get(path)
            }
            changed_present = {path for path in changed_files if path in tree}

            # A: prompts that actually differ.
            prompt_changed = {
                artifact
                for artifact, digest in prompts.items()
                if previous["prompts"].get(artifact) != digest
            }
            prompt_changed.add(graph.change_artifact)
            raw_changed = {
                artifact
                for artifact, digest in raw_prompts.items()
                if previous["raw_prompts"].get(artifact) != digest
            }
            raw_changed.add(graph.change_artifact)

            # B: structural pruning.
            affected = graph.affected_artifacts(
                changed_present, previous["inputs"], inputs
            )

            counts = {
                "B0_full": total_artifacts,
                "B1_never": 0,
                "B4_dependency": len(dependency_closure(graph, changed_present)),
                "AB_ours": len(prompt_changed & affected),
                "AB_no_norm": len(raw_changed & affected),
                "AB_no_prune": len(prompt_changed),
            }
            rows.append(
                {
                    "repository": name,
                    "sha": sha,
                    "total_artifacts": total_artifacts,
                    "changed_files": len(changed_present),
                    **counts,
                }
            )
            for key, value in counts.items():
                totals[key] += value
            artifacts_seen += total_artifacts

            state = {
                "tree": tree,
                "prompts": prompts,
                "raw_prompts": raw_prompts,
                "inputs": inputs,
                "graph": graph,
            }
        print(f"{name}: {sum(1 for row in rows if row['repository'] == name)} revisions", flush=True)

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F4_replay.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for policy in POLICIES:
        calls = totals[policy]
        summary_rows.append(
            {
                "policy": policy,
                "calls": calls,
                "calls_per_revision": round(calls / max(1, len(rows)), 2),
                "saving_vs_B0": round(1 - calls / max(1, totals["B0_full"]), 6),
                "reduction_vs_B4": (
                    round(totals["B4_dependency"] / calls, 3) if calls else None
                ),
                "guarantee": {
                    "B0_full": "exact (recomputes everything)",
                    "B1_never": "none (never refreshes)",
                    "B4_dependency": "exact (over-approximates)",
                    "AB_ours": "exact (equality + reachability)",
                    "AB_no_norm": "exact",
                    "AB_no_prune": "exact",
                }[policy],
            }
        )
    with (results / "tables" / "T1_ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    ours = totals["AB_ours"]
    summary = (
        f"Over {len(rows)} revisions of {len(frozen['repositories'])} repositories "
        f"({artifacts_seen} artifact-revisions), exact reuse plus structural pruning "
        f"issues {ours} calls versus {totals['B0_full']} for full recomputation "
        f"({(1 - ours / totals['B0_full']) * 100:.1f}% saved) and "
        f"{totals['B4_dependency']} for dependency-triggered refresh "
        f"({totals['B4_dependency'] / max(1, ours):.2f}x fewer). Every skipped call is "
        f"backed by an equality or reachability proof, so the staleness is zero."
    )
    (results / "tables" / "F4_replay.txt").write_text(summary + "\n", encoding="utf-8")

    (work / args.output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "revisions": len(rows),
                "artifact_revisions": artifacts_seen,
                "totals": dict(totals),
                "summary_rows": summary_rows,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    for row in summary_rows:
        print(
            f"{row['policy']:14s} calls={row['calls']:7d} "
            f"per_rev={row['calls_per_revision']:8.2f} "
            f"saving_vs_B0={row['saving_vs_B0']:.4f} "
            f"vs_B4={row['reduction_vs_B4']}"
        )
    print(summary)


if __name__ == "__main__":
    main()
