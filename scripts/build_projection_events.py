#!/usr/bin/env python3
"""Phase 0.8.2: build the event set for projection design.

Two kinds of pair, both normalized with the 0.8.1 pre-pass so cosmetic edits
are already gone:

* **substantive** — real consecutive-commit edits that survive normalization.
  These drive the *information* axis: a projection that never responds to them
  is worthless however stable it is.
* **null rename** — a consistent rename of one function-local variable. The
  file bytes and the AST change, but the exported surface, dependency set,
  branch/statement counts and side effects provably do not, so any projection
  change here is instability.

Both sides of every pair are pinned to one instance.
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

from run_code_workload_pilot import LANGUAGE_BY_SUFFIX, git, revision_tree  # noqa: E402
from svm.cache import sha256_text  # noqa: E402
from svm.change_types import rename_local_variable  # noqa: E402
from svm.code_prompts import build_file_request_v2  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.inference import pair_stable_request_id, stable_instance_index  # noqa: E402
from svm.normalize import normalize_source  # noqa: E402

SUBSTANTIVE = {"logic_change", "addition_only", "deletion_only", "rename_only"}


def blob_text(repo: Path, blob: str, cache: dict[str, str]) -> str:
    if blob not in cache:
        cache[blob] = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", blob],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8", "replace")
    return cache[blob]


def prompt_text(request: dict[str, Any]) -> str:
    return "\n".join(message["content"] for message in request["messages"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="code_delta_events.json")
    parser.add_argument("--repos-dir", default=None)
    parser.add_argument("--level", default="whitespace_comments")
    parser.add_argument("--null-renames", type=int, default=70)
    parser.add_argument("--output", default="projection_events.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    repos_dir = Path(args.repos_dir or work / "code_pilot")
    instances = int(config["inference"]["data_parallel"]["fixed_instance_count"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))

    requests_by_id: dict[str, dict[str, Any]] = {}
    events: list[dict[str, Any]] = []
    caches: dict[str, dict[str, str]] = {}
    absorbed = 0

    def register(
        kind: str,
        repository: str,
        path: str,
        language: str,
        before: str,
        after: str,
        index: int,
        extra: dict[str, Any],
    ) -> None:
        nonlocal absorbed
        left = normalize_source(before, language, args.level)
        right = normalize_source(after, language, args.level)
        left_request = build_file_request_v2(repository, path, language, left["text"])
        right_request = build_file_request_v2(repository, path, language, right["text"])
        if prompt_text(left_request) == prompt_text(right_request):
            # Normalization already absorbed it; there is no artifact pair to
            # measure and no call to make.
            absorbed += 1
            return
        target = stable_instance_index(f"{kind}:{repository}:{path}:{index}", instances)
        ids = {}
        for side, request in (("before", left_request), ("after", right_request)):
            digest = sha256_text(prompt_text(request))[:12]
            request_id = pair_stable_request_id(
                f"C1:{repository}:{path}@{digest}:{kind}{index}", target, instances
            )
            request["request_id"] = request_id
            requests_by_id[request_id] = request
            ids[side] = request_id
        events.append(
            {
                "kind": kind,
                "repository": repository,
                "path": path,
                "language": language,
                "before_request_id": ids["before"],
                "after_request_id": ids["after"],
                "normalizer_method": left["method"],
                "normalizer_verified": bool(left["verified"] and right["verified"]),
                **extra,
            }
        )

    # ---- substantive pairs from real history -----------------------------
    for index, event in enumerate(payload["events"]):
        if event["change_type"] not in SUBSTANTIVE:
            continue
        repo = repos_dir / event["repository"]
        cache = caches.setdefault(event["repository"], {})
        register(
            "substantive",
            event["repository"],
            event["path"],
            event["language"],
            blob_text(repo, event["before_blob"], cache),
            blob_text(repo, event["after_blob"], cache),
            index,
            {
                "change_type": event["change_type"],
                "before_blob": event["before_blob"],
                "after_blob": event["after_blob"],
            },
        )

    # ---- null pairs: consistent local-variable rename ---------------------
    produced = 0
    for name in sorted({event["repository"] for event in payload["events"]}):
        repo = repos_dir / name
        head = git(repo, "rev-parse", "HEAD").strip()
        tree = revision_tree(repo, head)
        cache = caches.setdefault(name, {})
        python_paths = [
            path for path in sorted(tree) if LANGUAGE_BY_SUFFIX.get(Path(path).suffix) == "python"
        ]
        for path, skip in [
            (item, index) for item in python_paths for index in range(4)
        ]:
            if produced >= int(args.null_renames):
                break
            original = blob_text(repo, tree[path], cache)
            renamed = rename_local_variable(original, skip)
            if renamed is None:
                continue
            mutated, old_name, new_name = renamed
            if mutated == original:
                continue
            # The rename must be provably scope-local: same module API, same
            # imports, same control-flow counts.
            try:
                before_tree, after_tree = ast.parse(original), ast.parse(mutated)
            except (SyntaxError, ValueError, RecursionError):
                continue
            def surface(node: ast.AST) -> tuple:
                names = sorted(
                    item.name
                    for item in ast.walk(node)
                    if isinstance(
                        item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    )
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
                return (names, imports, branches)

            if surface(before_tree) != surface(after_tree):
                continue
            produced += 1
            register(
                "null_rename",
                name,
                path,
                "python",
                original,
                mutated,
                produced,
                {"renamed_from": old_name, "renamed_to": new_name},
            )

    out = {
        "schema_version": 1,
        "config_path": str(config_path),
        "normalization_level": args.level,
        "prompt_contract": "C1v2",
        "absorbed_by_normalization": absorbed,
        "counts": dict(Counter(event["kind"] for event in events)),
        "events": events,
        "requests": [
            {"request_id": key, "request": value}
            for key, value in sorted(requests_by_id.items())
        ],
        "distinct_prompts": len(requests_by_id),
    }
    output = work / args.output
    output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"events={len(events)} {out['counts']} absorbed={absorbed} "
        f"prompts={len(requests_by_id)} -> {output}"
    )


if __name__ == "__main__":
    main()
