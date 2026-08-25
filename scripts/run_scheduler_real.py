#!/usr/bin/env python3
"""The scheduler on the real artifact graph, not only on synthetic DAGs.

Section 4.3 establishes where the min-cut reduction stops applying and measures
the relaxation against an exact ILP on synthetic layered DAGs. That leaves the
obvious question unanswered: on the graph this paper actually maintains, with
the recompute sets real commits actually produce, does the budgeted scheduler
matter and does the relaxation still hold up?

Value is the number of artifacts a refresh makes correct again, so a parent
counts for itself; cost is one call. Predecessor closure is the constraint that
makes this non-trivial: refreshing a module artifact whose members were not
refreshed reads their old values and accomplishes nothing.
"""
from __future__ import annotations

import argparse, csv, json, subprocess, sys, time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from replay_incremental import artifact_prompts  # noqa: E402
from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
from run_scheduler import exact_ilp, greedy, lagrangian  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import build_graph, module_of  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--revisions", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--budget-fractions", default="0.25,0.5,0.75")
    parser.add_argument("--output", default="scheduler_real.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))
    fractions = [float(x) for x in args.budget_fractions.split(",")]

    rows: list[dict[str, Any]] = []
    for item in frozen["repositories"]:
        name = item["repository"]
        repo = repos_dir / name
        shas = [l for l in git(repo, "log", "-n", str(args.revisions + 1),
                               "--format=%H").splitlines() if l]
        shas.reverse()
        cache: dict[str, str] = {}

        def load(d: str) -> str:
            if d not in cache:
                cache[d] = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", d],
                                          capture_output=True).stdout.decode("utf-8", "replace")
            return cache[d]

        state = None
        for sha in shas:
            tree = revision_tree(repo, sha)
            if not tree:
                continue
            languages = {p: LANGUAGE_BY_SUFFIX[Path(p).suffix] for p in tree}
            contents = {p: normalize_source(load(d), languages[p], "whitespace_comments")["text"]
                        for p, d in tree.items()}
            graph = build_graph(tree, contents, languages, top_k=int(args.top_k))
            prompts, inputs = artifact_prompts(graph, contents, languages, name)
            if state is None:
                state = (tree, prompts, inputs); continue
            prev_tree, prev_prompts, prev_inputs = state
            changed = {p for p in set(prev_tree) | set(tree)
                       if prev_tree.get(p) != tree.get(p)}
            present = {p for p in changed if p in tree}
            affected = graph.affected_artifacts(present, prev_inputs, inputs)
            prompt_changed = {a for a, d in prompts.items() if prev_prompts.get(a) != d}
            need = sorted((prompt_changed & affected) | {graph.change_artifact})
            state = (tree, prompts, inputs)
            if len(need) < 4:
                continue  # nothing to schedule

            # Predecessor closure over the real graph: a module artifact's prompt
            # reads its members' artifacts, and the aggregate reads the modules.
            index = set(need)
            predecessors = {a: [] for a in need}
            for path in graph.files:
                fa = graph.file_artifact(path)
                ma = graph.module_artifact(module_of(path))
                if ma in index and fa in index:
                    predecessors[ma].append(fa)
            arch = graph.architecture_artifact
            if arch in index:
                predecessors[arch] = [graph.module_artifact(m) for m in graph.modules()
                                      if graph.module_artifact(m) in index]
            value = {a: (3.0 if a == arch else 2.0 if a.startswith("C2:") else 1.0)
                     for a in need}
            cost = {a: 1.0 for a in need}

            for fraction in fractions:
                budget = max(1.0, fraction * len(need))
                started = time.perf_counter()
                relaxed = lagrangian(need, predecessors, value, cost, budget)
                lag_s = time.perf_counter() - started
                gre = greedy(need, predecessors, value, cost, budget)
                opt = exact_ilp(need, predecessors, value, cost, budget) if len(need) <= 400 else None
                rv = sum(value[a] for a in relaxed); gv = sum(value[a] for a in gre)
                ov = sum(value[a] for a in opt) if opt is not None else None
                rows.append({
                    "repository": name, "sha": sha[:10], "recompute_set": len(need),
                    "budget_fraction": fraction, "budget": round(budget, 2),
                    "lagrangian_value": round(rv, 3), "greedy_value": round(gv, 3),
                    "exact_value": None if ov is None else round(ov, 3),
                    "lagrangian_ratio": None if not ov else round(rv / ov, 4),
                    "greedy_ratio": None if not ov else round(gv / ov, 4),
                    "lagrangian_seconds": round(lag_s, 4),
                })
        print(f"{name}: {sum(1 for r in rows if r['repository'] == name)} scheduling instances",
              flush=True)

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "T9_scheduler_real.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lr = [r["lagrangian_ratio"] for r in rows if r["lagrangian_ratio"]]
    gr = [r["greedy_ratio"] for r in rows if r["greedy_ratio"]]
    summary = (
        f"On the real artifact graph, {len(rows)} budgeted scheduling instances arise across "
        f"{len({r['repository'] for r in rows})} repositories (recompute sets of "
        f"{min(r['recompute_set'] for r in rows)}-{max(r['recompute_set'] for r in rows)} "
        f"artifacts). The Lagrangian relaxation attains {min(lr) * 100:.1f}-{max(lr) * 100:.1f}% "
        f"of the exact optimum (mean {sum(lr) / len(lr) * 100:.1f}%) against "
        f"{sum(gr) / len(gr) * 100:.1f}% for ratio-greedy, in "
        f"{max(r['lagrangian_seconds'] for r in rows) * 1000:.0f}ms at worst -- negligible "
        f"beside the calls it schedules."
    )
    (results / "tables" / "T9_scheduler_real.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(json.dumps({"schema_version": 1, "rows": rows,
        "summary": summary}, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
