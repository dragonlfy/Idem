#!/usr/bin/env python3
"""W3: structural zero-impact pruning and its correctness验证.

The guarantee is: an artifact the pruner declares unaffected has a
byte-identical prompt at the new revision, and therefore -- given the measured
same-instance determinism of 120/120 -- a byte-identical artifact.

That reformulation is what makes the check both rigorous and cheap. Rather than
recomputing thousands of oracle artifacts, it verifies the property the
guarantee actually rests on: that the provenance graph agrees with how prompts
are really constructed. A graph that missed an edge would declare something
unaffected whose prompt in fact moved, and this catches it.

KILL CONDITION: any violation stops execution.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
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
    build_change_request,
    build_file_request_v2,
    build_module_request,
)
from svm.config import load_config  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402
from svm.provenance import architecture_inputs, build_graph, module_of  # noqa: E402


def prompt_text(request: dict[str, Any]) -> str:
    return "\n".join(message["content"] for message in request["messages"])


def build_all_prompts(
    graph, contents: dict[str, str], languages: dict[str, str], repository: str
) -> dict[str, str]:
    """Prompt hash for every artifact, mirroring the real pipeline exactly."""
    prompts: dict[str, str] = {}
    file_artifacts: dict[str, str] = {}
    for path in graph.files:
        request = build_file_request_v2(
            repository, path, languages[path], contents[path]
        )
        digest = sha256_text(prompt_text(request))
        prompts[graph.file_artifact(path)] = digest
        # A downstream layer consumes the artifact, which is a function of the
        # prompt; using the prompt hash as its stand-in is exact for this test.
        file_artifacts[path] = digest

    module_artifacts: dict[str, str] = {}
    for module in graph.modules():
        members = {
            path: file_artifacts[path]
            for path in graph.files
            if module_of(path) == module
        }
        request = build_module_request(repository, module, members)
        digest = sha256_text(prompt_text(request))
        prompts[graph.module_artifact(module)] = digest
        module_artifacts[module] = digest

    sizes = {
        module: sum(
            len(contents[path]) for path in graph.files if module_of(path) == module
        )
        for module in graph.modules()
    }
    inputs = architecture_inputs(graph, sizes)
    bounded = {module: module_artifacts[module] for module in inputs}
    prompts[graph.architecture_artifact] = sha256_text(
        prompt_text(build_architecture_request(repository, bounded))
    )
    return prompts, inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--output", default="hard_guarantee.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)

    violations: list[dict[str, Any]] = []
    locality_rows: list[dict[str, Any]] = []
    trials_run = 0
    pruned_total = 0
    artifacts_total = 0
    per_repo = Counter()

    for item in frozen["repositories"]:
        name = item["repository"]
        repo = repos_dir / name
        head = git(repo, "rev-parse", "HEAD").strip()
        tree = revision_tree(repo, head)
        if not tree:
            continue
        languages = {path: LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in tree}
        raw: dict[str, str] = {}
        for path, digest in tree.items():
            raw[path] = subprocess.run(
                ["git", "-C", str(repo), "cat-file", "blob", digest],
                capture_output=True,
            ).stdout.decode("utf-8", "replace")
        contents = {
            path: normalize_source(raw[path], languages[path], "whitespace_comments")["text"]
            for path in tree
        }
        graph = build_graph(tree, contents, languages, top_k=int(args.top_k))
        base_prompts, inputs = build_all_prompts(graph, contents, languages, name)

        paths = list(graph.files)
        trials_here = max(1, int(args.trials) // len(frozen["repositories"]))
        for _ in range(trials_here):
            # Sweep locality from a single file to half the repository.
            fraction = rng.choice([1 / len(paths), 0.02, 0.05, 0.1, 0.25, 0.5])
            count = max(1, int(round(fraction * len(paths))))
            changed = rng.sample(paths, min(count, len(paths)))
            mutated = dict(contents)
            for path in changed:
                # A real edit: append a statement that is not a comment, so
                # normalization cannot absorb it.
                mutated[path] = contents[path] + "\nSVM_PRUNE_PROBE = 1\n"
            new_graph = build_graph(tree, mutated, languages, top_k=int(args.top_k))
            new_prompts, new_inputs = build_all_prompts(
                new_graph, mutated, languages, name
            )

            declared_unaffected = graph.unaffected_artifacts(
                changed, inputs, new_inputs
            )
            trials_run += 1
            artifacts_total += len(base_prompts) + 1
            pruned_total += len(declared_unaffected)
            per_repo[name] += 1

            for artifact in declared_unaffected:
                if artifact == graph.change_artifact:
                    continue
                before = base_prompts.get(artifact)
                after = new_prompts.get(artifact)
                if before != after:
                    violations.append(
                        {
                            "repository": name,
                            "artifact": artifact,
                            "changed_files": changed[:5],
                            "changed_count": len(changed),
                        }
                    )
            locality_rows.append(
                {
                    "repository": name,
                    "changed_files": len(changed),
                    "changed_fraction": round(len(changed) / len(paths), 6),
                    "total_artifacts": len(base_prompts) + 1,
                    "pruned_artifacts": len(declared_unaffected),
                    "prune_rate": round(
                        len(declared_unaffected) / (len(base_prompts) + 1), 6
                    ),
                }
            )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F5_pruning_locality.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(locality_rows[0]))
        writer.writeheader()
        writer.writerows(locality_rows)

    buckets: dict[str, list[float]] = {}
    for row in locality_rows:
        key = f"{row['changed_fraction']:.4f}"
        buckets.setdefault(key, []).append(row["prune_rate"])
    curve = sorted(
        (
            {"changed_fraction": float(key), "mean_prune_rate": sum(values) / len(values),
             "trials": len(values)}
            for key, values in buckets.items()
        ),
        key=lambda row: row["changed_fraction"],
    )

    summary = (
        f"{trials_run} random change sets across {len(per_repo)} repositories; "
        f"{len(violations)} violations of the zero-impact guarantee; "
        f"mean prune rate {pruned_total / max(1, artifacts_total) * 100:.1f}%."
    )
    (results / "tables" / "F5_pruning_locality.txt").write_text(summary + "\n", encoding="utf-8")

    payload = {
        "schema_version": 1,
        "trials": trials_run,
        "top_k": int(args.top_k),
        "violations": violations[:50],
        "violation_count": len(violations),
        "mean_prune_rate": round(pruned_total / max(1, artifacts_total), 6),
        "prune_rate_vs_locality": curve,
        "guarantee_holds": not violations,
        "guarantee_statement": (
            "An artifact declared unaffected has a byte-identical prompt, hence "
            "a byte-identical artifact given same-instance determinism measured "
            "at 120/120 in Phase 0.7.5."
        ),
        "summary": summary,
    }
    (work / args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(summary)
    for row in curve:
        print(f"  changed {row['changed_fraction']:.4f} -> prune {row['mean_prune_rate']:.4f} (n={row['trials']})")
    if violations:
        print("VIOLATIONS FOUND:", json.dumps(violations[:3], indent=1))
        raise SystemExit(1)
    print(work / args.output)


if __name__ == "__main__":
    main()
