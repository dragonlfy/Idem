#!/usr/bin/env python3
"""Phase 0.6.4 code-workload pilot.

Measures on real history, for three repositories and their last N consecutive
commits:

a. logical oracle calls per revision (files, modules, architecture, change),
b. real prompt token counts under the pinned tokenizer,
c. exact prompt-hash cache hit rate across consecutive commits, plus a
   contamination audit of the prompts themselves,
d. the inputs needed to recompute the budget matrix.

No GPU is used here. Token *cost* validation is a separate GPU step; this step
produces the token counts it needs.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.cache import sha256_text  # noqa: E402
from svm.code_prompts import (  # noqa: E402
    FORBIDDEN_PROMPT_FIELDS,
    build_architecture_request,
    build_change_request,
    build_file_request,
    build_module_request,
)
from svm.config import load_config  # noqa: E402

LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".go": "go",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
}

EXCLUDED_PATH_PARTS = ("vendor", "node_modules", "third_party", "testdata")

# Patterns that must never appear in a prompt: they change every revision.
SHA_PATTERN = re.compile(r"\b[0-9a-f]{40}\b")
SHORT_SHA_PATTERN = re.compile(r"\bcommit [0-9a-f]{7,}\b", re.IGNORECASE)
ISO_TIMESTAMP_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def git(repo: Path, *args: str, binary: bool = False) -> Any:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )
    return result.stdout if binary else result.stdout.decode("utf-8", "replace")


def is_source(path: str) -> bool:
    suffix = Path(path).suffix
    if suffix not in LANGUAGE_BY_SUFFIX:
        return False
    parts = Path(path).parts
    return not any(part in EXCLUDED_PATH_PARTS for part in parts)


def module_of(path: str) -> str:
    parent = str(Path(path).parent)
    return "." if parent == "." else parent


def is_test_path(path: str) -> bool:
    name = Path(path).name.lower()
    return (
        "_test." in name
        or name.startswith("test_")
        or ".test." in name
        or ".spec." in name
        or "tests" in Path(path).parts
        or "test" in Path(path).parts
    )


def revision_tree(repo: Path, sha: str) -> dict[str, str]:
    """Map source path -> blob sha at a revision.

    The blob sha is git's own content hash, so identical blob means identical
    file bytes: the per-file prompt identity can be computed for 50 revisions
    without reading a single file.
    """
    tree = {}
    for line in git(repo, "ls-tree", "-r", sha).splitlines():
        if not line:
            continue
        meta, path = line.split("\t", 1)
        _mode, kind, blob = meta.split()
        if kind != "blob":
            continue
        if is_source(path):
            tree[path] = blob
    return tree


def module_identity(tree: dict[str, str]) -> dict[str, str]:
    """Module prompt identity = the identities of the files it contains.

    This propagates *prompt* changes, not artifact changes, so it is an upper
    bound on module invalidation: a file whose artifact turns out semantically
    unchanged would not really dirty its module. Reported as the conservative
    (lowest) hit rate.
    """
    grouped: dict[str, list[tuple[str, str]]] = {}
    for path, blob in tree.items():
        grouped.setdefault(module_of(path), []).append((path, blob))
    return {
        module: sha256_text(json.dumps(sorted(files), separators=(",", ":")))
        for module, files in grouped.items()
    }


def changed_paths(repo: Path, parent: str, sha: str) -> list[str]:
    output = git(repo, "diff", "--name-only", f"{parent}..{sha}")
    return [path for path in output.splitlines() if path]


def audit_prompt(text: str) -> list[str]:
    findings = []
    if SHA_PATTERN.search(text):
        findings.append("contains_40_hex_sha")
    if SHORT_SHA_PATTERN.search(text):
        findings.append("contains_commit_reference")
    if ISO_TIMESTAMP_PATTERN.search(text):
        findings.append("contains_iso_timestamp")
    for field in FORBIDDEN_PROMPT_FIELDS:
        if f'"{field}"' in text:
            findings.append(f"contains_field:{field}")
    return findings


def prompt_text(request: dict[str, Any]) -> str:
    return "\n".join(message["content"] for message in request["messages"])


CONTENT_SENTINEL = "<<<PAYLOAD>>>"


def scaffolding_findings(name: str, path: str, language: str) -> list[str]:
    """Audit the prompt template with the payload removed.

    A 40-hex string inside a source file is harmless: it moves only when the
    file moves, which is exactly when the artifact should be recomputed. A
    40-hex string in the *scaffolding* is fatal, because it moves every
    revision. Only the second is a gate.
    """
    request = build_file_request(name, path, language, CONTENT_SENTINEL)
    return audit_prompt(prompt_text(request))


def analyze_repository(
    repo: Path,
    name: str,
    commit_count: int,
    tokenizer: Any,
    content_sample: int,
    request_sink: list[dict[str, Any]],
) -> dict[str, Any]:
    shas = [
        line
        for line in git(repo, "log", "-n", str(commit_count + 1), "--format=%H")
        .splitlines()
        if line
    ]
    shas.reverse()
    if len(shas) < 2:
        raise RuntimeError(f"{name}: not enough history")

    trees = {sha: revision_tree(repo, sha) for sha in shas}
    modules = {sha: module_identity(trees[sha]) for sha in shas}

    revisions = []
    for parent, sha in zip(shas, shas[1:]):
        before_files, after_files = trees[parent], trees[sha]
        before_modules, after_modules = modules[parent], modules[sha]

        file_hits = sum(
            1
            for path, blob in after_files.items()
            if before_files.get(path) == blob
        )
        module_hits = sum(
            1
            for module, identity in after_modules.items()
            if before_modules.get(module) == identity
        )
        changed_source = [
            path
            for path in changed_paths(repo, parent, sha)
            if is_source(path)
        ]
        dirty_modules = sorted(
            {
                module
                for module, identity in after_modules.items()
                if before_modules.get(module) != identity
            }
        )
        logical_calls = len(after_files) + len(after_modules) + 2
        revisions.append(
            {
                "sha": sha,
                "parent": parent,
                "source_files": len(after_files),
                "modules": len(after_modules),
                "logical_calls": logical_calls,
                "changed_source_files": len(changed_source),
                "all_changed_files": len(changed_paths(repo, parent, sha)),
                "dirty_modules": len(dirty_modules),
                # C3 (architecture) and C4 (change) are recomputed every
                # revision by construction: C3 aggregates every module and C4
                # is a new diff.
                "prompt_hash_hits": file_hits + module_hits,
                "prompt_hash_misses": logical_calls - (file_hits + module_hits),
                "file_hits": file_hits,
                "module_hits": module_hits,
            }
        )

    total_calls = sum(item["logical_calls"] for item in revisions)
    total_hits = sum(item["prompt_hash_hits"] for item in revisions)
    head = shas[-1]
    head_tree = trees[head]

    # Real prompts for a deterministic sample: token counts and contamination.
    # Stride, not prefix: an alphabetical prefix of a 1,102-file Go repository
    # is one or two directories deep in one subsystem and misrepresents both
    # file size and module structure.
    ordered_paths = sorted(head_tree)
    stride = max(1, len(ordered_paths) // content_sample)
    sampled_paths = ordered_paths[::stride][:content_sample]
    file_requests = []
    for path in sampled_paths:
        content = git(repo, "show", f"{head}:{path}", binary=True).decode(
            "utf-8", "replace"
        )
        file_requests.append(
            build_file_request(
                name, path, LANGUAGE_BY_SUFFIX[Path(path).suffix], content
            )
        )

    sampled_modules = sorted({module_of(path) for path in sampled_paths})[:8]
    module_requests = [
        build_module_request(
            name,
            module,
            {
                path: '{"path":"%s","purpose":"placeholder C1 artifact for token accounting"}'
                % path
                for path in sampled_paths
                if module_of(path) == module
            },
        )
        for module in sampled_modules
    ]
    architecture_request = build_architecture_request(
        name,
        {
            module: '{"module":"%s","purpose":"placeholder C2 artifact for token accounting"}'
            % module
            for module in sorted(module_identity(head_tree))
        },
    )
    parent_head = shas[-2]
    change_request = build_change_request(
        name,
        changed_paths(repo, parent_head, head),
        git(repo, "diff", f"{parent_head}..{head}", binary=True).decode(
            "utf-8", "replace"
        ),
        '{"repository":"%s","layers":[],"confidence":0.5}' % name,
    )

    sampled_requests = {
        "C1": file_requests,
        "C2": module_requests,
        "C3": [architecture_request],
        "C4": [change_request],
    }
    request_sink.extend(
        {"repository": name, "layer": layer, "request": request}
        for layer, requests in sampled_requests.items()
        for request in requests
    )
    token_counts: dict[str, list[int]] = {}
    contamination: dict[str, list[str]] = {}
    for layer, requests in sampled_requests.items():
        texts = [prompt_text(request) for request in requests]
        if texts:
            rendered = [
                tokenizer.apply_chat_template(
                    request["messages"], tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                for request in requests
            ]
            encoded = tokenizer(rendered, padding=False, add_special_tokens=False)
            token_counts[layer] = [len(ids) for ids in encoded["input_ids"]]
        findings: list[str] = []
        for text in texts:
            findings.extend(audit_prompt(text))
        contamination[layer] = sorted(set(findings))

    # Canonicality: rebuilding the same prompt must give identical bytes.
    rebuilt = [
        build_file_request(name, path, LANGUAGE_BY_SUFFIX[Path(path).suffix],
                           git(repo, "show", f"{head}:{path}", binary=True).decode("utf-8", "replace"))
        for path in sampled_paths[:20]
    ]
    canonical_stable = all(
        prompt_text(first) == prompt_text(second)
        for first, second in zip(file_requests[:20], rebuilt)
    )

    # Scaffolding audit: the template itself, payload removed.
    scaffolding = sorted(
        set(
            finding
            for path in sampled_paths[:20]
            for finding in scaffolding_findings(
                name, path, LANGUAGE_BY_SUFFIX[Path(path).suffix]
            )
        )
    )

    # The decisive cache test: for a file whose bytes did not change between
    # two revisions, the prompt built at each revision must be byte-identical.
    # If any revision-dependent field leaks into a prompt, this fails and the
    # whole 98.7% hit rate is fiction.
    cross_revision_checked = 0
    cross_revision_identical = 0
    for path in sampled_paths[:25]:
        pairs = [
            (parent, sha)
            for parent, sha in zip(shas, shas[1:])
            if trees[parent].get(path)
            and trees[parent].get(path) == trees[sha].get(path)
        ]
        if not pairs:
            continue
        parent, sha = pairs[len(pairs) // 2]
        language = LANGUAGE_BY_SUFFIX[Path(path).suffix]
        before = build_file_request(
            name, path, language,
            git(repo, "show", f"{parent}:{path}", binary=True).decode("utf-8", "replace"),
        )
        after = build_file_request(
            name, path, language,
            git(repo, "show", f"{sha}:{path}", binary=True).decode("utf-8", "replace"),
        )
        cross_revision_checked += 1
        cross_revision_identical += int(
            sha256_text(prompt_text(before)) == sha256_text(prompt_text(after))
            and before["request_id"] == after["request_id"]
        )

    languages = Counter(
        LANGUAGE_BY_SUFFIX[Path(path).suffix] for path in head_tree
    )
    return {
        "repository": name,
        "head": head,
        "commits_analyzed": len(revisions),
        "head_source_files": len(head_tree),
        "head_source_files_excluding_tests": sum(
            1 for path in head_tree if not is_test_path(path)
        ),
        "head_modules": len(module_identity(head_tree)),
        "languages": dict(sorted(languages.items())),
        "logical_calls_per_revision": {
            "min": min(item["logical_calls"] for item in revisions),
            "median": sorted(item["logical_calls"] for item in revisions)[
                len(revisions) // 2
            ],
            "max": max(item["logical_calls"] for item in revisions),
        },
        "changed_source_files_per_revision": {
            "min": min(item["changed_source_files"] for item in revisions),
            "median": sorted(item["changed_source_files"] for item in revisions)[
                len(revisions) // 2
            ],
            "mean": round(
                sum(item["changed_source_files"] for item in revisions) / len(revisions),
                4,
            ),
            "max": max(item["changed_source_files"] for item in revisions),
        },
        "dirty_modules_per_revision": {
            "min": min(item["dirty_modules"] for item in revisions),
            "median": sorted(item["dirty_modules"] for item in revisions)[
                len(revisions) // 2
            ],
            "mean": round(
                sum(item["dirty_modules"] for item in revisions) / len(revisions), 4
            ),
            "max": max(item["dirty_modules"] for item in revisions),
        },
        "cache": {
            "total_logical_calls": total_calls,
            "prompt_hash_hits": total_hits,
            "prompt_hash_misses": total_calls - total_hits,
            "hit_rate": round(total_hits / total_calls, 6),
        },
        "token_counts": {
            layer: {
                "count": len(values),
                "min": min(values),
                "median": sorted(values)[len(values) // 2],
                "mean": round(sum(values) / len(values), 2),
                "max": max(values),
            }
            for layer, values in token_counts.items()
            if values
        },
        "contamination": {
            # Gate: must be empty.
            "scaffolding_findings": scaffolding,
            # Informational: hex strings and date layouts inside source files,
            # which are stable exactly as long as the file is.
            "content_embedded_findings": contamination,
            "cross_revision_prompts_checked": cross_revision_checked,
            "cross_revision_prompts_identical": cross_revision_identical,
            "cross_revision_stable": cross_revision_checked
            == cross_revision_identical,
        },
        "canonical_serialization_stable": canonical_stable,
        "revisions": revisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--repos-dir", default=None)
    parser.add_argument("--repositories", default="requests,express,etcd")
    parser.add_argument("--commits", type=int, default=50)
    parser.add_argument("--content-sample", type=int, default=40)
    parser.add_argument("--output", default="code_workload_pilot.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    repos_dir = Path(args.repos_dir or work / "code_pilot")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["models"]["expensive_operator"]["path"], trust_remote_code=False
    )

    repositories = []
    request_sink: list[dict[str, Any]] = []
    for name in args.repositories.split(","):
        repo = repos_dir / name.strip()
        print(f"analyzing {name}...", flush=True)
        repositories.append(
            analyze_repository(
                repo,
                name.strip(),
                int(args.commits),
                tokenizer,
                int(args.content_sample),
                request_sink,
            )
        )

    # The exact prompts the GPU cost probe must replay, so that the measured
    # unit price belongs to these prompts and not to a re-derived approximation.
    sample_output = work / "code_prompt_sample.json"
    sample_output.write_text(
        json.dumps(
            {"schema_version": 1, "requests": request_sink},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    total_calls = sum(item["cache"]["total_logical_calls"] for item in repositories)
    total_hits = sum(item["cache"]["prompt_hash_hits"] for item in repositories)
    payload = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "commits_per_repository": int(args.commits),
        "tokenizer_model": config["models"]["expensive_operator"]["id"],
        "pooled": {
            "total_logical_calls": total_calls,
            "prompt_hash_hits": total_hits,
            "prompt_hash_misses": total_calls - total_hits,
            "hit_rate": round(total_hits / total_calls, 6),
        },
        "repositories": repositories,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
