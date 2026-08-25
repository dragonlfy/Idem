#!/usr/bin/env python3
"""Phase 0.8.1: what does normalization absorb on the real corpus?

Stage 1 is deterministic, so the absorption gain needs no GPU. This replays
every recorded change event through the normalizer and reports, per change
type, how often the normalized content becomes identical -- i.e. how often the
edit stops being a candidate at all.

Also reports the fidelity side: how often the verified (proof-backed)
transform applied rather than the conservative fallback, and whether any
substantive edit was absorbed, which would be a correctness failure.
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

from svm.change_types import perturb_comments, perturb_whitespace  # noqa: E402
from svm.code_prompts import build_file_request  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.normalize import NORMALIZATION_LEVELS, normalize_source  # noqa: E402

COSMETIC = {"whitespace_only", "comment_only"}
SUBSTANTIVE = {"logic_change", "addition_only", "deletion_only", "rename_only"}


def blob_text(repo: Path, blob: str, cache: dict[str, str]) -> str:
    if blob not in cache:
        cache[blob] = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", blob],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8", "replace")
    return cache[blob]


def prompt_of(repository: str, path: str, language: str, content: str) -> str:
    request = build_file_request(repository, path, language, content)
    return "\n".join(message["content"] for message in request["messages"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="code_delta_events.json")
    parser.add_argument("--repos-dir", default=None)
    parser.add_argument("--output", default="normalization_measurement.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    repos_dir = Path(args.repos_dir or work / "code_pilot")
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))

    caches: dict[str, dict[str, str]] = {}
    per_level: dict[str, dict[str, Any]] = {
        level: {
            "absorbed_by_type": Counter(),
            "total_by_type": Counter(),
            "methods": Counter(),
            "unverified_files": 0,
            "files": 0,
        }
        for level in NORMALIZATION_LEVELS
    }

    # Real history events: does normalization collapse the pair?
    for event in payload["events"]:
        repo = repos_dir / event["repository"]
        cache = caches.setdefault(event["repository"], {})
        before = blob_text(repo, event["before_blob"], cache)
        after = blob_text(repo, event["after_blob"], cache)
        language = event["language"]
        for level in NORMALIZATION_LEVELS:
            stats = per_level[level]
            left = normalize_source(before, language, level)
            right = normalize_source(after, language, level)
            stats["files"] += 2
            stats["methods"][left["method"]] += 1
            stats["methods"][right["method"]] += 1
            stats["unverified_files"] += int(not left["verified"]) + int(
                not right["verified"]
            )
            left_prompt = prompt_of(
                event["repository"], event["path"], language, left["text"]
            )
            right_prompt = prompt_of(
                event["repository"], event["path"], language, right["text"]
            )
            stats["total_by_type"][event["change_type"]] += 1
            if left_prompt == right_prompt:
                stats["absorbed_by_type"][event["change_type"]] += 1

    # Controlled perturbations: cosmetic edits with a provable ground truth.
    synthetic_stats = {
        level: {"absorbed": Counter(), "total": Counter()} for level in NORMALIZATION_LEVELS
    }
    for event in payload["synthetic_events"]:
        repo = repos_dir / event["repository"]
        cache = caches.setdefault(event["repository"], {})
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
        ).stdout.decode().strip()
        original = subprocess.run(
            ["git", "-C", str(repo), "show", f"{head}:{event['path']}"],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8", "replace")
        language = event["language"]
        mutated = (
            perturb_whitespace(original)
            if event["change_type"] == "whitespace_only"
            else perturb_comments(original, language)
        )
        for level in NORMALIZATION_LEVELS:
            left = normalize_source(original, language, level)["text"]
            right = normalize_source(mutated, language, level)["text"]
            synthetic_stats[level]["total"][event["change_type"]] += 1
            if prompt_of(event["repository"], event["path"], language, left) == prompt_of(
                event["repository"], event["path"], language, right
            ):
                synthetic_stats[level]["absorbed"][event["change_type"]] += 1

    report = {}
    for level, stats in per_level.items():
        by_type = {}
        for change_type, total in sorted(stats["total_by_type"].items()):
            absorbed = stats["absorbed_by_type"][change_type]
            by_type[change_type] = {
                "events": total,
                "absorbed": absorbed,
                "absorption_rate": round(absorbed / total, 6) if total else None,
            }
        cosmetic_total = sum(
            stats["total_by_type"][key] for key in COSMETIC
        )
        cosmetic_absorbed = sum(stats["absorbed_by_type"][key] for key in COSMETIC)
        substantive_total = sum(stats["total_by_type"][key] for key in SUBSTANTIVE)
        substantive_absorbed = sum(
            stats["absorbed_by_type"][key] for key in SUBSTANTIVE
        )
        report[level] = {
            "real_history_by_type": by_type,
            "cosmetic_absorption_rate": (
                round(cosmetic_absorbed / cosmetic_total, 6) if cosmetic_total else None
            ),
            # This must stay at zero: absorbing a substantive edit means serving
            # a stale artifact for a real change.
            "substantive_absorbed": substantive_absorbed,
            "substantive_events": substantive_total,
            "substantive_absorption_rate": (
                round(substantive_absorbed / substantive_total, 6)
                if substantive_total
                else None
            ),
            "synthetic_absorption": {
                change_type: {
                    "events": synthetic_stats[level]["total"][change_type],
                    "absorbed": synthetic_stats[level]["absorbed"][change_type],
                    "absorption_rate": round(
                        synthetic_stats[level]["absorbed"][change_type]
                        / synthetic_stats[level]["total"][change_type],
                        6,
                    )
                    if synthetic_stats[level]["total"][change_type]
                    else None,
                }
                for change_type in sorted(synthetic_stats[level]["total"])
            },
            "normalizer_methods": dict(stats["methods"]),
            "files_normalized": stats["files"],
            "files_without_proof": stats["unverified_files"],
            "proof_backed_rate": (
                round(1 - stats["unverified_files"] / stats["files"], 6)
                if stats["files"]
                else None
            ),
        }

    output = work / args.output
    output.write_text(
        json.dumps(
            {"schema_version": 1, "levels": report}, ensure_ascii=False, indent=2, sort_keys=True
        ),
        encoding="utf-8",
    )
    for level, item in report.items():
        print(
            f"{level:22s} cosmetic_absorbed={item['cosmetic_absorption_rate']} "
            f"substantive_absorbed={item['substantive_absorbed']}/{item['substantive_events']} "
            f"proof_backed={item['proof_backed_rate']}",
            flush=True,
        )
    print(output)


if __name__ == "__main__":
    main()
