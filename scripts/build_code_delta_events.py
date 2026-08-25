#!/usr/bin/env python3
"""Phase 0.7.1: extract every code change event and the prompts it needs.

For each consecutive commit pair and each source file whose bytes changed, this
emits a change event (classified by type) plus the two C1 prompts required to
measure the delta. Prompts are deduplicated by content hash, because a file
edited in three consecutive commits shares its 'after' artifact with the next
event's 'before'.

No GPU is used here.
"""
from __future__ import annotations

import argparse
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
from svm.inference import pair_stable_request_id, stable_instance_index  # noqa: E402
from svm.change_types import (  # noqa: E402
    classify_change,
    perturb_comments,
    perturb_whitespace,
)
from svm.code_prompts import build_file_request, build_module_request  # noqa: E402
from svm.config import load_config  # noqa: E402


def blob_text(repo: Path, blob: str, cache: dict[str, str]) -> str:
    if blob not in cache:
        cache[blob] = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", blob],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8", "replace")
    return cache[blob]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--repos-dir", default=None)
    parser.add_argument("--repositories", default="requests,express,etcd")
    parser.add_argument("--commits", type=int, default=50)
    parser.add_argument(
        "--max-events-per-repo",
        type=int,
        default=160,
        help="Deterministic stride cap so one large repository cannot dominate.",
    )
    parser.add_argument("--synthetic-files-per-repo", type=int, default=18)
    parser.add_argument("--output", default="code_delta_events.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    repos_dir = Path(args.repos_dir or work / "code_pilot")
    instances = int(config["inference"]["data_parallel"]["fixed_instance_count"])

    events: list[dict[str, Any]] = []
    requests_by_id: dict[str, dict[str, Any]] = {}
    per_repo_summary = []

    for name in [item.strip() for item in args.repositories.split(",")]:
        repo = repos_dir / name
        shas = [
            line
            for line in git(repo, "log", "-n", str(args.commits + 1), "--format=%H")
            .splitlines()
            if line
        ]
        shas.reverse()
        trees = {sha: revision_tree(repo, sha) for sha in shas}
        blob_cache: dict[str, str] = {}

        repo_events: list[dict[str, Any]] = []
        module_events: list[dict[str, Any]] = []
        for parent, sha in zip(shas, shas[1:]):
            before_tree, after_tree = trees[parent], trees[sha]
            for path in sorted(set(before_tree) & set(after_tree)):
                if before_tree[path] == after_tree[path]:
                    continue
                language = LANGUAGE_BY_SUFFIX[Path(path).suffix]
                before_text = blob_text(repo, before_tree[path], blob_cache)
                after_text = blob_text(repo, after_tree[path], blob_cache)
                classification = classify_change(before_text, after_text, language)
                repo_events.append(
                    {
                        "repository": name,
                        "layer": "C1",
                        "unit_id": f"{name}:{path}",
                        "path": path,
                        "module": module_of(path),
                        "language": language,
                        "parent": parent,
                        "sha": sha,
                        "before_blob": before_tree[path],
                        "after_blob": after_tree[path],
                        "before_bytes": len(before_text),
                        "after_bytes": len(after_text),
                        **classification,
                    }
                )

        # Deterministic stride subsample, applied per change type so the rare
        # cosmetic categories are not thinned away by a flood of logic changes.
        by_type: dict[str, list[dict[str, Any]]] = {}
        for event in repo_events:
            by_type.setdefault(event["change_type"], []).append(event)
        budget = int(args.max_events_per_repo)
        selected: list[dict[str, Any]] = []
        types = sorted(by_type)
        share = max(1, budget // max(1, len(types)))
        for change_type in types:
            items = by_type[change_type]
            stride = max(1, len(items) // share)
            selected.extend(items[::stride][:share])
        selected = selected[:budget]

        for index, event in enumerate(selected):
            # Both sides of a pair are pinned to one instance so the measured
            # delta cannot absorb the cross-instance reproducibility floor.
            # The target rotates with the event so the load still spreads.
            target = stable_instance_index(
                f"{event['repository']}:{event['path']}:{event['sha']}", instances
            )
            for side, blob in (("before", event["before_blob"]), ("after", event["after_blob"])):
                text = blob_text(repo, blob, blob_cache)
                request = build_file_request(
                    event["repository"], event["path"], event["language"], text
                )
                request_id = pair_stable_request_id(
                    f"C1:{event['repository']}:{event['path']}@{blob[:12]}:e{index}",
                    target,
                    instances,
                )
                request["request_id"] = request_id
                requests_by_id[request_id] = request
                event[f"{side}_request_id"] = request_id
                event["target_instance_index"] = target
                event[f"{side}_prompt_sha256"] = sha256_text(
                    "\n".join(message["content"] for message in request["messages"])
                )
            events.append(event)

        # Module-level events: a module is dirty when any of its files changed.
        for parent, sha in zip(shas, shas[1:]):
            before_tree, after_tree = trees[parent], trees[sha]
            touched = {
                module_of(path)
                for path in set(before_tree) | set(after_tree)
                if before_tree.get(path) != after_tree.get(path)
            }
            for module in sorted(touched):
                module_events.append(
                    {"repository": name, "module": module, "parent": parent, "sha": sha}
                )

        per_repo_summary.append(
            {
                "repository": name,
                "revision_pairs": len(shas) - 1,
                "file_change_events_total": len(repo_events),
                "file_change_events_selected": len(selected),
                "module_dirty_events_total": len(module_events),
                "change_type_counts_total": dict(
                    sorted(Counter(item["change_type"] for item in repo_events).items())
                ),
                "change_type_counts_selected": dict(
                    sorted(Counter(item["change_type"] for item in selected).items())
                ),
            }
        )
        print(
            f"{name}: {len(repo_events)} file change events -> "
            f"{len(selected)} selected",
            flush=True,
        )

    # Controlled cosmetic perturbations. Real history supplies only a handful
    # of comment- and whitespace-only commits, which is not enough to answer
    # "do cosmetic edits leave the artifact alone?" with any precision. These
    # are synthetic and labelled as such; they are never pooled with the
    # real-history events.
    synthetic: list[dict[str, Any]] = []
    for name in [item.strip() for item in args.repositories.split(",")]:
        repo = repos_dir / name
        head = git(repo, "rev-parse", "HEAD").strip()
        tree = revision_tree(repo, head)
        blob_cache: dict[str, str] = {}
        ordered = sorted(tree)
        stride = max(1, len(ordered) // int(args.synthetic_files_per_repo))
        for path in ordered[::stride][: int(args.synthetic_files_per_repo)]:
            language = LANGUAGE_BY_SUFFIX[Path(path).suffix]
            original = blob_text(repo, tree[path], blob_cache)
            if not original.strip():
                continue
            target = stable_instance_index(f"synthetic:{name}:{path}", instances)
            base_request = build_file_request(name, path, language, original)
            base_id = pair_stable_request_id(
                f"C1:{name}:{path}@{tree[path][:12]}:syn-base", target, instances
            )
            base_request["request_id"] = base_id
            requests_by_id[base_id] = base_request
            for change_type, mutated in (
                ("whitespace_only", perturb_whitespace(original)),
                ("comment_only", perturb_comments(original, language)),
            ):
                if mutated == original:
                    continue
                # Self-check: the perturbation must land in the bucket it
                # claims, otherwise the experiment is mislabelled at the source.
                actual = classify_change(original, mutated, language)["change_type"]
                if actual != change_type:
                    continue
                request = build_file_request(name, path, language, mutated)
                request_id = pair_stable_request_id(
                    f"C1:{name}:{path}@synthetic-{change_type}", target, instances
                )
                request["request_id"] = request_id
                requests_by_id[request_id] = request
                synthetic.append(
                    {
                        "repository": name,
                        "layer": "C1",
                        "unit_id": f"{name}:{path}",
                        "path": path,
                        "language": language,
                        "change_type": change_type,
                        "detail": "synthetic controlled perturbation",
                        "synthetic": True,
                        "before_request_id": base_id,
                        "after_request_id": request_id,
                        "target_instance_index": target,
                    }
                )

    payload = {
        "schema_version": 1,
        "config_path": str(config_path),
        "commits_per_repository": int(args.commits),
        "events": events,
        "synthetic_events": synthetic,
        "synthetic_change_type_counts": dict(
            sorted(Counter(item["change_type"] for item in synthetic).items())
        ),
        "requests": [
            {"request_id": key, "request": value}
            for key, value in sorted(requests_by_id.items())
        ],
        "distinct_prompts": len(requests_by_id),
        "per_repository": per_repo_summary,
        "change_type_counts_selected": dict(
            sorted(Counter(item["change_type"] for item in events).items())
        ),
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"{len(events)} events, {len(requests_by_id)} distinct prompts -> {output}")


if __name__ == "__main__":
    main()
