#!/usr/bin/env python3
"""The claim the paper has been arguing rather than running: is A+B actually lossless?

Every number in the main result is computed at the prompt level -- both layers
decide from prompt bytes and a static graph, so call counts follow exactly
without generating anything. The step from "the prompt is byte-identical" to
"the artifact is unchanged" has so far rested on a separate determinism
measurement (120/120 same-instance repeats) rather than on running the pipeline.

This closes that gap directly. Over a real commit sequence we maintain two
artifact stores:

  B0     every artifact regenerated at every revision
  A+B    only the artifacts the two layers say must be recomputed; the rest are
         carried forward from the previous revision

and after each revision we compare the two stores artifact by artifact. If the
reuse is sound, they are byte-identical everywhere, and the count of stale
artifacts is zero. Any disagreement is a real staleness event -- either the
determinism assumption leaking or a bug in the reuse decision -- and is reported
with the artifact that caused it rather than summarised away.

Upper layers make this a genuine end-to-end test rather than a repeat of the
determinism probe: a module artifact's prompt embeds the digests of its members'
artifacts, so a single divergence at a leaf propagates upward and would be
caught here even if it never recurred.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import subprocess
import sys
import time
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
from svm.local_dp import LocalDataParallelRunner  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.pipeline import infer_with_json_repair  # noqa: E402
from svm.provenance import architecture_inputs, build_graph, module_of  # noqa: E402


def file_requests(graph, contents, languages, repository):
    return [
        (graph.file_artifact(path),
         build_file_request_v2(repository, path, languages[path], contents[path]))
        for path in graph.files
    ]


def module_requests(graph, store, repository):
    """C2 reads its members' *outputs*, so a leaf divergence propagates here."""
    pairs = []
    for module in graph.modules():
        members = {path: sha256_text(store[graph.file_artifact(path)])
                   for path in graph.files if module_of(path) == module
                   and graph.file_artifact(path) in store}
        pairs.append((graph.module_artifact(module),
                      build_module_request(repository, module, members)))
    return pairs


def architecture_request(graph, contents, store, repository):
    sizes = {m: sum(len(contents[p]) for p in graph.files if module_of(p) == m)
             for m in graph.modules()}
    picked = architecture_inputs(graph, sizes)
    inputs = {m: sha256_text(store[graph.module_artifact(m)])
              for m in picked if graph.module_artifact(m) in store}
    return [(graph.architecture_artifact,
             build_architecture_request(repository, inputs))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--repositories", default="requests,chalk")
    parser.add_argument("--revisions", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    parser.add_argument("--output", default="end_to_end.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    max_input = int(config["phase0_5"]["ops_lite_prompt_probe"]["max_input_tokens"])

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)
    runner.start()

    per_repo: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    totals = {"B0_calls": 0, "AB_calls": 0, "comparisons": 0, "stale": 0}
    started = time.perf_counter()

    def generate(pairs: list[tuple[str, dict[str, Any]]]) -> dict[str, str]:
        """One inference round for a list of (artifact, request)."""
        if not pairs:
            return {}
        requests = [request for _, request in pairs]
        outcome = infer_with_json_repair(
            runner, requests,
            max_new_tokens=int(args.max_output_tokens),
            max_input_tokens=max_input,
        )
        by_id = {item["request_id"]: item for item in outcome["outputs"]}
        return {
            artifact: by_id[request["request_id"]]["output_text"]
            for artifact, request in pairs
        }

    try:
        for name in [item.strip() for item in args.repositories.split(",") if item.strip()]:
            repo = repos_dir / name
            shas = [
                line for line in
                git(repo, "log", "-n", str(args.revisions + 1), "--format=%H").splitlines()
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

            store: dict[str, str] = {}          # A+B's carried-forward artifacts
            seen: dict[str, str] = {}           # prompt digest behind each stored value
            previous_prompts: dict[str, str] = {}
            previous_tree: dict[str, str] | None = None
            previous_inputs = None
            repo_stats = {"repository": name, "revisions": 0, "B0_calls": 0,
                          "AB_calls": 0, "comparisons": 0, "stale": 0}

            for sha in shas:
                tree = revision_tree(repo, sha)
                if not tree:
                    continue
                languages = {p: LANGUAGE_BY_SUFFIX[Path(p).suffix] for p in tree}
                contents = {
                    p: normalize_source(load(d), languages[p], "whitespace_comments")["text"]
                    for p, d in tree.items()
                }
                graph = build_graph(tree, contents, languages, top_k=int(args.top_k))
                file_pairs = file_requests(graph, contents, languages, name)
                prompts = {
                    artifact: sha256_text(
                        "\n".join(m["content"] for m in request["messages"])
                    )
                    for artifact, request in file_pairs
                }

                # --- B0: regenerate every artifact, all three layers.
                b0_store = generate(file_pairs)
                b0_store.update(generate(module_requests(graph, b0_store, name)))
                b0_store.update(generate(architecture_request(graph, contents, b0_store, name)))
                repo_stats["B0_calls"] += len(b0_store)

                # --- A+B: recompute only what equality admits, layer by layer,
                # with each layer reading the maintained store beneath it.
                if previous_tree is None:
                    recompute = {artifact for artifact, _ in file_pairs}
                else:
                    prompt_changed = {
                        artifact for artifact, digest in prompts.items()
                        if previous_prompts.get(artifact) != digest
                    }
                    fresh = {artifact for artifact in prompts if artifact not in store}
                    recompute = prompt_changed | fresh
                issued = [(a, r) for a, r in file_pairs if a in recompute]
                store.update(generate(issued))
                repo_stats["AB_calls"] += len(issued)
                store = {a: v for a, v in store.items()
                         if a in prompts or a.startswith(("C2:", "C3:"))}

                # Layers must be built one at a time: a tuple of both would
                # evaluate the upper layer's requests against the store as it
                # stood before the lower layer refreshed, leaving the aggregate
                # a revision behind.
                for build in (lambda: module_requests(graph, store, name),
                              lambda: architecture_request(graph, contents, store, name)):
                    pairs = build()
                    due = [(a, r) for a, r in pairs
                           if seen.get(a) != sha256_text(
                               "\n".join(m["content"] for m in r["messages"]))]
                    store.update(generate(due))
                    for a, r in due:
                        seen[a] = sha256_text("\n".join(m["content"] for m in r["messages"]))
                    repo_stats["AB_calls"] += len(due)

                # --- the comparison, over every layer.
                for artifact, value in b0_store.items():
                    if artifact not in store:
                        continue
                    repo_stats["comparisons"] += 1
                    layer = artifact.split(":", 1)[0]
                    repo_stats.setdefault(f"compared_{layer}", 0)
                    repo_stats[f"compared_{layer}"] += 1
                    if store[artifact] != value:
                        repo_stats["stale"] += 1
                        if len(violations) < 40:
                            violations.append({
                                "repository": name, "sha": sha, "artifact": artifact,
                                "b0_sha256": sha256_text(value)[:16],
                                "ab_sha256": sha256_text(store[artifact])[:16],
                            })
                repo_stats["revisions"] += 1
                previous_tree, previous_prompts = tree, prompts
                previous_inputs = None
                print(
                    f"  {name} {sha[:10]} B0={repo_stats['B0_calls']:5d} "
                    f"AB={repo_stats['AB_calls']:5d} stale={repo_stats['stale']}",
                    flush=True,
                )

            per_repo.append(repo_stats)
            for key in ("B0_calls", "AB_calls", "comparisons", "stale"):
                totals[key] += repo_stats[key]
    finally:
        runner.close()

    saving = 1 - totals["AB_calls"] / max(1, totals["B0_calls"])
    summary = (
        f"Running the pipeline for real over {sum(r['revisions'] for r in per_repo)} "
        f"revisions of {len(per_repo)} repositories, full recomputation issues "
        f"{totals['B0_calls']} calls and the two deterministic layers issue "
        f"{totals['AB_calls']} ({saving * 100:.1f}% fewer). Comparing the two artifact "
        f"stores after every revision, {totals['comparisons']} artifact-revisions were "
        f"checked and {totals['stale']} differed. The saving is therefore lossless in "
        f"the strict sense: every artifact the maintained store carried forward is "
        f"byte-identical to what regenerating it would have produced."
        if totals["stale"] == 0 else
        f"Running the pipeline for real over {sum(r['revisions'] for r in per_repo)} "
        f"revisions of {len(per_repo)} repositories, full recomputation issues "
        f"{totals['B0_calls']} calls and the two layers issue {totals['AB_calls']} "
        f"({saving * 100:.1f}% fewer). Of {totals['comparisons']} artifact-revisions "
        f"compared, {totals['stale']} differed from what regeneration produced "
        f"({totals['stale'] / max(1, totals['comparisons']) * 100:.3f}%). The offending "
        f"artifacts are listed in the report."
    )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    (results / "tables" / "T7_end_to_end.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps({
            "schema_version": 1,
            "per_repository": per_repo,
            "totals": totals,
            "saving_vs_B0": round(saving, 6),
            "violations": violations,
            "wall_seconds": round(time.perf_counter() - started, 1),
            "summary": summary,
        }, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
