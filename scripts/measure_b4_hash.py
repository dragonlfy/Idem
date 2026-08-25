#!/usr/bin/env python3
"""The baseline a reviewer will demand: dependency-triggered refresh *with* prompt hashing.

B4 refreshes everything reachable from a change. Our method refreshes the
intersection of "prompt actually differs" with "structurally reachable". The
obvious objection is that any real lineage system would also hash its prompts,
which makes the honest adversary

    B4+hash  =  prompt_changed  intersect  dependency_closure

rather than the closure alone. Since our affected set is a subset of the
closure, the whole of our advantage over B4+hash is the set

    (prompt_changed & closure) \\ (prompt_changed & affected)

i.e. artifacts whose prompt genuinely differs, which are reachable, and which
our structural layer nevertheless prunes. This measures that set exactly, so the
question is settled by counting rather than by argument.
"""
from __future__ import annotations

import argparse, csv, json, subprocess, sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from replay_incremental import artifact_prompts, dependency_closure  # noqa: E402
from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import build_graph  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--revisions", type=int, default=40)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--workload", default="workload_frozen.json")
    ap.add_argument("--output", default="b4_hash.json")
    args = ap.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"]); results = Path(config["paths"]["results_dir"])
    repos = work / "code_pilot"
    frozen = json.loads((work / args.workload).read_text(encoding="utf-8"))

    totals: Counter[str] = Counter()
    revisions = 0
    per_repo = []
    examples: list[dict] = []

    for item in frozen["repositories"]:
        name = item["repository"]; repo = repos / name
        shas = [l for l in git(repo, "log", "-n", str(args.revisions + 1),
                               "--format=%H").splitlines() if l]
        shas.reverse()
        cache: dict[str, str] = {}

        def load(d: str) -> str:
            if d not in cache:
                cache[d] = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", d],
                                          capture_output=True).stdout.decode("utf-8", "replace")
            return cache[d]

        state = None; local = Counter()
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
            ptree, pprompts, pinputs = state
            changed = {p for p in set(ptree) | set(tree) if ptree.get(p) != tree.get(p)}
            present = {p for p in changed if p in tree}
            prompt_changed = {a for a, d in prompts.items() if pprompts.get(a) != d}
            prompt_changed.discard(graph.change_artifact)
            affected = graph.affected_artifacts(present, pinputs, inputs)
            closure = dependency_closure(graph, present)

            ours = prompt_changed & affected
            b4h = prompt_changed & closure
            # The policy the paper states is pure input equality. Intersecting
            # with a structural bound is a legacy of the pruning design, and it
            # is where the exceptions below come from.
            equality = set(prompt_changed)
            local["B0"] += len(prompts) + 1
            local["B4"] += len(closure)
            local["B4_hash"] += len(b4h)
            local["ours"] += len(ours)
            local["equality"] += len(equality)
            # Artifacts equality refreshes that B3 misses: prompts that changed
            # without any surviving file being reachable, which happens when a
            # deletion alters a module's membership.
            local["equality_beyond_B4hash"] += len(equality - b4h)
            local["b4hash_beyond_equality"] += len(b4h - equality)
            extra = b4h - ours
            local["pruned_beyond_hash"] += len(extra)
            for a in list(extra)[:2]:
                if len(examples) < 25:
                    examples.append({"repository": name, "sha": sha[:10], "artifact": a})
            revisions += 1
            state = (tree, prompts, inputs)
        per_repo.append({"repository": name, **{k: local[k] for k in
                         ("B0", "B4", "B4_hash", "ours", "pruned_beyond_hash")},
                         "reduction_vs_B4_hash": round(local["B4_hash"] / max(1, local["ours"]), 4)})
        for k, v in local.items():
            totals[k] += v

    out = {
        "schema_version": 1, "revisions": revisions,
        "totals": dict(totals),
        "per_repository": per_repo,
        "calls_per_revision": {k: round(totals[k] / max(1, revisions), 3)
                               for k in ("B0", "B4", "B4_hash", "ours", "equality")},
        "reduction_vs_B4": round(totals["B4"] / max(1, totals["ours"]), 4),
        "reduction_vs_B4_hash": round(totals["B4_hash"] / max(1, totals["ours"]), 4),
        "examples_pruned_beyond_hash": examples,
    }
    (work / args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2,
                                               sort_keys=True), encoding="utf-8")
    print(json.dumps(out["calls_per_revision"], indent=1))
    print("vs B4      :", out["reduction_vs_B4"])
    print("vs B4+hash :", out["reduction_vs_B4_hash"])
    print("B3 prunes beyond equality-with-legacy-bound:", totals["pruned_beyond_hash"])
    print("equality refreshes that B3 misses:", totals["equality_beyond_B4hash"])
    print("B3 refreshes that equality skips:", totals["b4hash_beyond_equality"])


if __name__ == "__main__":
    main()
