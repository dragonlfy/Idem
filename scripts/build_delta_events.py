#!/usr/bin/env python3
"""W0.1: the canonical delta event set over the frozen workload.

Supersedes the Phase 0.7/0.8 pilot builders. Produces two populations, both
normalized with the 0.8.1 pre-pass and both pinned pair-stable to one instance:

* **substantive** — real consecutive-commit edits that survive normalization.
* **null_rename** — provably scope-local variable renames (Python), the only
  null perturbation that survives normalization.

Phase 0.8 selected P5 over P0 on overlapping confidence intervals
(69.4% [57.0, 79.4] vs 53.2% [41.0, 65.1]); this exists to settle that with
enough samples to run a significance test.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_code_workload_pilot import (  # noqa: E402
    LANGUAGE_BY_SUFFIX,
    git,
    is_source,
    module_of,
    revision_tree,
)
from svm.cache import sha256_text  # noqa: E402
from svm.change_types import classify_change, rename_local_variable  # noqa: E402
from svm.code_prompts import build_file_request_v2  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.inference import pair_stable_request_id, stable_instance_index  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402

SUBSTANTIVE = {"logic_change", "addition_only", "deletion_only", "rename_only"}


def blob_text(repo: Path, digest: str, cache: dict[str, str]) -> str:
    if digest not in cache:
        cache[digest] = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", digest],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8", "replace")
    return cache[digest]


def prompt_text(request: dict[str, Any]) -> str:
    return "\n".join(message["content"] for message in request["messages"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--commits", type=int, default=120)
    parser.add_argument("--substantive-target", type=int, default=440)
    parser.add_argument("--null-target", type=int, default=320)
    parser.add_argument("--level", default="whitespace_comments")
    parser.add_argument("--output", default="delta_events.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    repos_dir = work / "code_pilot"
    instances = int(config["inference"]["data_parallel"]["fixed_instance_count"])
    frozen = json.loads((work / "workload_frozen.json").read_text(encoding="utf-8"))
    names = [item["repository"] for item in frozen["repositories"]]

    requests_by_id: dict[str, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    absorbed = Counter()
    raw_counts = Counter()

    def register(kind: str, repository: str, path: str, language: str,
                 before: str, after: str, tag: str, extra: dict[str, Any]) -> bool:
        left = normalize_source(before, language, args.level)
        right = normalize_source(after, language, args.level)
        left_request = build_file_request_v2(repository, path, language, left["text"])
        right_request = build_file_request_v2(repository, path, language, right["text"])
        if prompt_text(left_request) == prompt_text(right_request):
            absorbed[kind] += 1
            return False
        target = stable_instance_index(f"{kind}:{repository}:{path}:{tag}", instances)
        ids = {}
        for side, request in (("before", left_request), ("after", right_request)):
            digest = sha256_text(prompt_text(request))[:12]
            request_id = pair_stable_request_id(
                f"C1:{repository}:{path}@{digest}", target, instances
            )
            request["request_id"] = request_id
            requests_by_id[request_id] = request
            ids[side] = request_id
        events.append(
            {
                "kind": kind,
                "repository": repository,
                "path": path,
                "module": module_of(path),
                "language": language,
                "before_request_id": ids["before"],
                "after_request_id": ids["after"],
                "normalizer_method": left["method"],
                "normalizer_verified": bool(left["verified"] and right["verified"]),
                **extra,
            }
        )
        return True

    # ---- substantive edits, spread across repositories --------------------
    per_repo_quota = max(1, int(args.substantive_target) // len(names))
    for name in names:
        repo = repos_dir / name
        cache: dict[str, str] = {}
        shas = [
            line
            for line in git(repo, "log", "-n", str(args.commits + 1), "--format=%H").splitlines()
            if line
        ]
        shas.reverse()
        trees = {sha: revision_tree(repo, sha) for sha in shas}
        candidates: list[dict[str, Any]] = []
        for parent, sha in zip(shas, shas[1:]):
            before_tree, after_tree = trees[parent], trees[sha]
            for path in sorted(set(before_tree) & set(after_tree)):
                if before_tree[path] == after_tree[path] or not is_source(path):
                    continue
                candidates.append(
                    {
                        "path": path,
                        "parent": parent,
                        "sha": sha,
                        "before_blob": before_tree[path],
                        "after_blob": after_tree[path],
                    }
                )
        # Deterministic stride so the sample spans the whole commit range
        # rather than the first few commits.
        stride = max(1, len(candidates) // max(1, per_repo_quota * 3))
        taken = 0
        for index, item in enumerate(candidates[::stride]):
            if taken >= per_repo_quota:
                break
            language = LANGUAGE_BY_SUFFIX[Path(item["path"]).suffix]
            before = blob_text(repo, item["before_blob"], cache)
            after = blob_text(repo, item["after_blob"], cache)
            classification = classify_change(before, after, language)
            raw_counts[classification["change_type"]] += 1
            if classification["change_type"] not in SUBSTANTIVE:
                continue
            if register(
                "substantive", name, item["path"], language, before, after,
                f"{item['sha'][:8]}{index}",
                {
                    "change_type": classification["change_type"],
                    "parent": item["parent"],
                    "sha": item["sha"],
                    "before_blob": item["before_blob"],
                    "after_blob": item["after_blob"],
                },
            ):
                taken += 1
        print(f"{name}: {taken} substantive events", flush=True)

    # ---- null renames, Python only ---------------------------------------
    produced = 0
    for name in names:
        if produced >= int(args.null_target):
            break
        repo = repos_dir / name
        cache = {}
        head = git(repo, "rev-parse", "HEAD").strip()
        tree = revision_tree(repo, head)
        python_paths = [
            path
            for path in sorted(tree)
            if LANGUAGE_BY_SUFFIX.get(Path(path).suffix) == "python"
        ]
        for path in python_paths:
            if produced >= int(args.null_target):
                break
            original = blob_text(repo, tree[path], cache)
            for skip in range(10):
                if produced >= int(args.null_target):
                    break
                renamed = rename_local_variable(original, skip)
                if renamed is None:
                    break
                mutated, old_name, new_name = renamed
                if mutated == original:
                    continue
                try:
                    before_tree, after_tree = ast.parse(original), ast.parse(mutated)
                except (SyntaxError, ValueError, RecursionError):
                    break

                def surface(node: ast.AST) -> tuple:
                    defs = sorted(
                        item.name
                        for item in ast.walk(node)
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    )
                    imports = sorted(
                        (alias.asname or alias.name)
                        for item in ast.walk(node)
                        if isinstance(item, (ast.Import, ast.ImportFrom))
                        for alias in item.names
                    )
                    branches = sum(
                        isinstance(item, (ast.If, ast.For, ast.While, ast.Try, ast.IfExp))
                        for item in ast.walk(node)
                    )
                    return (defs, imports, branches)

                if surface(before_tree) != surface(after_tree):
                    continue
                if register(
                    "null_rename", name, path, "python", original, mutated,
                    f"syn{skip}",
                    {"renamed_from": old_name, "renamed_to": new_name, "skip": skip},
                ):
                    produced += 1
        print(f"{name}: null renames so far {produced}", flush=True)

    payload = {
        "schema_version": 1,
        "config_path": str(config_path),
        "commits_per_repository": int(args.commits),
        "normalization_level": args.level,
        "prompt_contract": "C1v2",
        "counts": dict(Counter(event["kind"] for event in events)),
        "absorbed_by_normalization": dict(absorbed),
        "raw_change_type_counts": dict(raw_counts),
        "events": events,
        "requests": [
            {"request_id": key, "request": value}
            for key, value in sorted(requests_by_id.items())
        ],
        "distinct_prompts": len(requests_by_id),
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"events={len(events)} {payload['counts']} absorbed={dict(absorbed)} "
        f"prompts={len(requests_by_id)} -> {output}"
    )


if __name__ == "__main__":
    main()
