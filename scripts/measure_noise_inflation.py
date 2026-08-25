#!/usr/bin/env python3
"""The real cost of nondeterminism to a maintained store: extra calls, not staleness.

Comparing a reused value against a fresh re-draw is not a soundness test when
the model is not a function -- two full recomputations disagree with each other
at the same rate. What nondeterminism actually costs a maintenance system is
different and has not been measured: when a child artifact is legitimately
recomputed, its output jitters; a parent whose prompt embeds that output then
sees a changed input and is recomputed too, even though nothing meaningful
moved. That is call inflation, and it compounds up the DAG.

The replay used elsewhere cannot show this. It substitutes each child's *prompt*
digest for its *artifact* digest, which is exact under determinism and is why
the call counts there are assumption-consistent -- but it also means noise has
nowhere to enter. So this runs the real pipeline, C1 to C2 to C3, with parents
reading their children's actual outputs, under two batch-shape regimes:

  per_request   one request per batch: composition-invariant (320/320 measured)
  dynamic       the engine groups whatever is in flight

Everything else is held fixed, so the difference in calls issued is the price of
running the maintenance layer on a nondeterministic operator.
"""
from __future__ import annotations

import argparse, json, multiprocessing, subprocess, sys, time
from copy import deepcopy
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
from svm.cache import sha256_text  # noqa: E402
from svm.code_prompts import (  # noqa: E402
    build_architecture_request, build_file_request_v2, build_module_request,
)
from svm.config import load_config  # noqa: E402
from svm.local_dp import LocalDataParallelRunner  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.pipeline import infer_with_json_repair  # noqa: E402
from svm.provenance import architecture_inputs, build_graph, module_of  # noqa: E402


def prompt_of(request: dict[str, Any]) -> str:
    return "\n".join(m["content"] for m in request["messages"])


def run_regime(config, regime: str, repo: Path, name: str, revisions: int,
               top_k: int, max_tokens: int) -> dict[str, Any]:
    cfg = deepcopy(config)
    cfg["inference"]["data_parallel"]["batch_shape_policy"] = regime
    max_input = int(cfg["phase0_5"]["ops_lite_prompt_probe"]["max_input_tokens"])

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(cfg, context)
    runner.start()

    shas = [l for l in git(repo, "log", "-n", str(revisions + 1),
                           "--format=%H").splitlines() if l]
    shas.reverse()
    blobs: dict[str, str] = {}

    def raw(d: str) -> str:
        if d not in blobs:
            blobs[d] = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", d],
                                      capture_output=True).stdout.decode("utf-8", "replace")
        return blobs[d]

    store: dict[str, str] = {}          # artifact -> output text
    seen_prompt: dict[str, str] = {}    # artifact -> prompt hash that produced it
    calls = {"C1": 0, "C2": 0, "C3": 0}
    per_revision = []
    started = time.perf_counter()

    def issue(pairs: list[tuple[str, dict[str, Any]]], layer: str) -> None:
        """Call the model for artifacts whose prompt differs from the stored one."""
        due = [(a, r) for a, r in pairs
               if seen_prompt.get(a) != sha256_text(prompt_of(r))]
        if not due:
            return
        out = infer_with_json_repair(
            runner, [r for _, r in due],
            max_new_tokens=max_tokens, max_input_tokens=max_input,
        )
        by_id = {o["request_id"]: o for o in out["outputs"]}
        for artifact, request in due:
            store[artifact] = by_id[request["request_id"]]["output_text"]
            seen_prompt[artifact] = sha256_text(prompt_of(request))
        calls[layer] += len(due)

    try:
        for sha in shas:
            tree = revision_tree(repo, sha)
            if not tree:
                continue
            langs = {p: LANGUAGE_BY_SUFFIX[Path(p).suffix] for p in tree}
            contents = {p: normalize_source(raw(d), langs[p], "whitespace_comments")["text"]
                        for p, d in tree.items()}
            graph = build_graph(tree, contents, langs, top_k=top_k)
            before = sum(calls.values())

            # C1: one artifact per file, prompt reads that file only.
            issue([(graph.file_artifact(p),
                    build_file_request_v2(name, p, langs[p], contents[p]))
                   for p in graph.files], "C1")

            # C2: reads its members' *outputs*, so child jitter enters here.
            module_pairs = []
            for module in graph.modules():
                members = {p: sha256_text(store[graph.file_artifact(p)])
                           for p in graph.files if module_of(p) == module
                           and graph.file_artifact(p) in store}
                module_pairs.append((graph.module_artifact(module),
                                     build_module_request(name, module, members)))
            issue(module_pairs, "C2")

            # C3: reads the bounded set of module outputs.
            sizes = {m: sum(len(contents[p]) for p in graph.files if module_of(p) == m)
                     for m in graph.modules()}
            picked = architecture_inputs(graph, sizes)
            arch_input = {m: sha256_text(store[graph.module_artifact(m)])
                          for m in picked if graph.module_artifact(m) in store}
            issue([(graph.architecture_artifact,
                    build_architecture_request(name, arch_input))], "C3")

            per_revision.append(sum(calls.values()) - before)
    finally:
        runner.close()

    total = sum(calls.values())
    return {
        "regime": regime, "revisions": len(per_revision), "calls": calls,
        "total_calls": total,
        "calls_per_revision": round(total / max(1, len(per_revision)), 3),
        "steady_state_per_revision": round(
            sum(per_revision[1:]) / max(1, len(per_revision) - 1), 3),
        "per_revision": per_revision,
        "wall_seconds": round(time.perf_counter() - started, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--repository", default="chalk")
    ap.add_argument("--revisions", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--max-output-tokens", type=int, default=384)
    ap.add_argument("--output", default="noise_inflation.json")
    args = ap.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"]); results = Path(config["paths"]["results_dir"])
    repo = work / "code_pilot" / args.repository

    out = {}
    for regime in ("per_request", "dynamic"):
        out[regime] = run_regime(config, regime, repo, args.repository,
                                 args.revisions, args.top_k, args.max_output_tokens)
        print(f"{regime}: {out[regime]['total_calls']} calls, steady state "
              f"{out[regime]['steady_state_per_revision']}/rev", flush=True)

    pinned, free = out["per_request"], out["dynamic"]
    inflation = free["steady_state_per_revision"] / max(1e-9, pinned["steady_state_per_revision"])
    summary = (
        f"Running the maintained pipeline on {args.repository} for "
        f"{pinned['revisions']} revisions, with parents reading their children's "
        f"actual outputs: under a composition-invariant batch shape the store settles at "
        f"{pinned['steady_state_per_revision']} calls per revision, and under the engine's "
        f"own batching at {free['steady_state_per_revision']} --- an inflation of "
        f"{inflation:.2f}x. The extra calls are not staleness and not error: they are "
        f"artifacts recomputed because a child's output moved when nothing about its input "
        f"did. This, rather than disagreement with an arbitrary re-draw, is what "
        f"nondeterminism costs a maintenance layer."
    )
    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    (results / "tables" / "T12_noise_inflation.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(json.dumps(
        {"schema_version": 1, "repository": args.repository, "inflation": round(inflation, 4),
         **out, "summary": summary}, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
