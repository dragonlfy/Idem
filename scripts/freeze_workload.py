#!/usr/bin/env python3
"""W0.0: freeze the repository set and emit T2.

The Phase 0.7 budget was dominated by repository size (28x between the largest
and smallest pilot repo), so the list is frozen here, before any batch run, and
the exact commit range is recorded with it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_code_workload_pilot import (  # noqa: E402
    LANGUAGE_BY_SUFFIX,
    git,
    is_test_path,
    module_of,
    revision_tree,
)
from svm.config import load_config  # noqa: E402

FROZEN = [
    ("requests", "psf/requests", "python"),
    ("click", "pallets/click", "python"),
    ("flask", "pallets/flask", "python"),
    ("attrs", "python-attrs/attrs", "python"),
    ("express", "expressjs/express", "javascript"),
    ("lodash", "lodash/lodash", "javascript"),
    ("chalk", "chalk/chalk", "javascript"),
    ("gin", "gin-gonic/gin", "go"),
    ("cobra", "spf13/cobra", "go"),
    ("logrus", "sirupsen/logrus", "go"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--commits", type=int, default=300)
    args = parser.parse_args()
    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"

    rows = []
    for name, slug, language in FROZEN:
        repo = repos_dir / name
        head = git(repo, "rev-parse", "HEAD").strip()
        shas = [
            line
            for line in git(repo, "log", "-n", str(args.commits), "--format=%H").splitlines()
            if line
        ]
        tree = revision_tree(repo, head)
        modules = {module_of(path) for path in tree}
        languages = sorted({LANGUAGE_BY_SUFFIX[Path(p).suffix] for p in tree})
        rows.append(
            {
                "repository": name,
                "slug": slug,
                "primary_language": language,
                "languages_present": "|".join(languages),
                "head_commit": head,
                "commits_available": len(shas),
                "oldest_commit_in_range": shas[-1] if shas else "",
                "source_files": len(tree),
                "source_files_excluding_tests": sum(
                    1 for path in tree if not is_test_path(path)
                ),
                "modules": len(modules),
                "logical_artifacts_per_revision": len(tree) + len(modules) + 2,
            }
        )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    csv_path = results / "tables" / "T2_workload.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    total_artifacts = sum(row["logical_artifacts_per_revision"] for row in rows)
    largest = max(rows, key=lambda row: row["logical_artifacts_per_revision"])
    smallest = min(rows, key=lambda row: row["logical_artifacts_per_revision"])
    summary = (
        f"Frozen 10-repository workload: {total_artifacts} logical artifacts per "
        f"revision in total, spanning "
        f"{largest['logical_artifacts_per_revision'] // max(1, smallest['logical_artifacts_per_revision'])}x "
        f"between {largest['repository']} and {smallest['repository']}; "
        f"{sum(1 for r in rows if r['primary_language'] == 'python')} Python, "
        f"{sum(1 for r in rows if r['primary_language'] == 'javascript')} JavaScript, "
        f"{sum(1 for r in rows if r['primary_language'] == 'go')} Go."
    )
    results.joinpath("tables", "T2_workload.txt").write_text(summary + "\n", encoding="utf-8")
    (work / "workload_frozen.json").write_text(
        json.dumps(
            {"schema_version": 1, "commits_per_repository": int(args.commits), "repositories": rows},
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    for row in rows:
        print(
            f"{row['repository']:10s} {row['primary_language']:11s} "
            f"files={row['source_files']:5d} modules={row['modules']:4d} "
            f"artifacts/rev={row['logical_artifacts_per_revision']:5d} "
            f"commits={row['commits_available']}"
        )
    print(summary)
    print(csv_path)


if __name__ == "__main__":
    main()
