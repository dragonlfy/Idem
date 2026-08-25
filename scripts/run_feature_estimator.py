#!/usr/bin/env python3
"""W2.1: pure-feature estimator of P(decision unchanged), and the kill condition.

No LLM call is made here. The estimator ranks candidates by predicted
stability; skipping the top-k fraction yields a call reduction of 1/(1-k)
against B4, which recomputes every candidate. The gate asks how far k can go
while the *precision* of the skipped set (the share genuinely unchanged) stays
at 95%: staleness is then k*(1-precision).

KILL CONDITION: if the implied reduction at 95% precision is below 1.6x, stop
and report. Between 1.6x and 1.8x, continue but flag prominently.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from analyze_projections import project  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.features import FEATURE_NAMES, extract_features, feature_vector  # noqa: E402

GATE_PRECISION = 0.95
GATE_THRESHOLD = 1.6
WARN_THRESHOLD = 1.8


def blob_text(repo: Path, digest: str, cache: dict[tuple[str, str], str]) -> str:
    key = (str(repo), digest)
    if key not in cache:
        cache[key] = subprocess.run(
            ["git", "-C", str(repo), "cat-file", "blob", digest],
            check=True,
            capture_output=True,
        ).stdout.decode("utf-8", "replace")
    return cache[key]


def precision_at_k(scores: np.ndarray, labels: np.ndarray, k: float) -> dict[str, float]:
    """Skip the top-k fraction by predicted stability; how many were truly stable?"""
    count = int(round(k * len(scores)))
    if count == 0:
        return {"k": k, "skipped": 0, "precision": 1.0, "staleness": 0.0, "reduction": 1.0}
    order = np.argsort(-scores)[:count]
    precision = float(labels[order].mean())
    return {
        "k": k,
        "skipped": count,
        "precision": precision,
        "staleness": float(count * (1 - precision) / len(scores)),
        "reduction": float(1.0 / (1.0 - count / len(scores))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="delta_events.json")
    parser.add_argument("--probe", default="delta_probe.json")
    parser.add_argument("--projection", default="P5_static_deps")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--output", default="feature_estimator.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    repos_dir = work / "code_pilot"
    events = json.loads((work / args.events).read_text(encoding="utf-8"))["events"]
    artifacts = json.loads((work / args.probe).read_text(encoding="utf-8"))["artifacts"]

    cache: dict[tuple[str, str], str] = {}
    rows: list[dict[str, Any]] = []
    excluded = {"missing": 0, "invalid_json": 0, "repaired": 0, "unparsed_projection": 0}
    for event in events:
        if event["kind"] != "substantive":
            continue
        before = artifacts.get(event["before_request_id"])
        after = artifacts.get(event["after_request_id"])
        if before is None or after is None:
            excluded["missing"] += 1
            continue
        if not (before["valid_json"] and after["valid_json"]):
            excluded["invalid_json"] += 1
            continue
        # Consistent with 0.7.1: a repaired side answers a different prompt.
        if before.get("repaired") or after.get("repaired"):
            excluded["repaired"] += 1
            continue
        left = project(args.projection, before["output_text"])
        right = project(args.projection, after["output_text"])
        if left is None or right is None:
            excluded["unparsed_projection"] += 1
            continue
        repo = repos_dir / event["repository"]
        features = extract_features(
            blob_text(repo, event["before_blob"], cache),
            blob_text(repo, event["after_blob"], cache),
            event["language"],
        )
        rows.append(
            {
                "repository": event["repository"],
                "path": event["path"],
                "change_type": event["change_type"],
                "features": features,
                # Label: 1 when the decision projection did NOT move, i.e. the
                # recomputation could have been skipped.
                "label_unchanged": int(left == right),
            }
        )

    if len(rows) < 50:
        raise SystemExit(f"too few usable rows: {len(rows)}")

    matrix = np.array([feature_vector(row["features"]) for row in rows], dtype=float)
    labels = np.array([row["label_unchanged"] for row in rows], dtype=int)
    groups = np.array([row["repository"] for row in rows])
    base_rate = float(labels.mean())

    models = {
        "logistic": Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, C=1.0)),
            ]
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=0),
    }

    k_grid = [round(0.05 * step, 2) for step in range(2, 15)]
    report: dict[str, Any] = {}
    predictions: dict[str, np.ndarray] = {}
    n_groups = len(set(groups))
    splitter = GroupKFold(n_splits=min(int(args.folds), n_groups))

    for name, estimator in models.items():
        out_of_fold = np.zeros(len(labels), dtype=float)
        for train_index, test_index in splitter.split(matrix, labels, groups):
            if len(set(labels[train_index])) < 2:
                out_of_fold[test_index] = base_rate
                continue
            calibrated = CalibratedClassifierCV(estimator, cv=3, method="isotonic")
            calibrated.fit(matrix[train_index], labels[train_index])
            out_of_fold[test_index] = calibrated.predict_proba(matrix[test_index])[:, 1]
        predictions[name] = out_of_fold
        curve = [precision_at_k(out_of_fold, labels, k) for k in k_grid]
        feasible = [point for point in curve if point["precision"] >= GATE_PRECISION]
        gate_reduction = max((point["reduction"] for point in feasible), default=1.0)
        gate_point = max(feasible, key=lambda point: point["reduction"], default=None) if feasible else None
        report[name] = {
            "precision_at_k": curve,
            "gate_reduction_at_95_precision": round(gate_reduction, 4),
            "gate_point": gate_point,
            "auc_like_mean_score_gap": round(
                float(out_of_fold[labels == 1].mean() - out_of_fold[labels == 0].mean()), 4
            ),
        }

    best_model = max(report, key=lambda name: report[name]["gate_reduction_at_95_precision"])
    best = report[best_model]["gate_reduction_at_95_precision"]

    # Bootstrap CI on the gate quantity, since it is a max over a grid.
    rng = np.random.default_rng(0)
    boot = []
    scores = predictions[best_model]
    for _ in range(400):
        sample = rng.integers(0, len(labels), len(labels))
        curve = [precision_at_k(scores[sample], labels[sample], k) for k in k_grid]
        feasible = [point for point in curve if point["precision"] >= GATE_PRECISION]
        boot.append(max((point["reduction"] for point in feasible), default=1.0))
    ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]

    verdict = (
        "KILL" if best < GATE_THRESHOLD else ("WARN" if best < WARN_THRESHOLD else "PASS")
    )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    import csv

    with (results / "tables" / "F6_precision_at_k.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "k", "skipped", "precision", "staleness", "reduction"])
        for name, item in report.items():
            for point in item["precision_at_k"]:
                writer.writerow(
                    [
                        name,
                        point["k"],
                        point["skipped"],
                        round(point["precision"], 6),
                        round(point["staleness"], 6),
                        round(point["reduction"], 4),
                    ]
                )

    payload = {
        "schema_version": 1,
        "projection": args.projection,
        "usable_rows": len(rows),
        "excluded": excluded,
        "base_rate_unchanged": round(base_rate, 6),
        "feature_names": list(FEATURE_NAMES),
        "cross_validation": f"GroupKFold by repository, {splitter.get_n_splits()} folds",
        "models": report,
        "best_model": best_model,
        "gate": {
            "precision_requirement": GATE_PRECISION,
            "kill_below": GATE_THRESHOLD,
            "warn_below": WARN_THRESHOLD,
            "measured_reduction": best,
            "bootstrap_ci95": ci,
            "verdict": verdict,
        },
    }
    (work / args.output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    np.save(work / "feature_estimator_scores.npy", predictions[best_model])
    (work / "feature_estimator_labels.npy").write_bytes(labels.tobytes())
    json.dump(
        {"labels": labels.tolist(), "scores": predictions[best_model].tolist(),
         "repository": groups.tolist(),
         "change_type": [row["change_type"] for row in rows]},
        (work / "feature_estimator_predictions.json").open("w", encoding="utf-8"),
    )

    print(f"usable rows: {len(rows)}  base rate unchanged: {base_rate:.4f}")
    for name, item in report.items():
        print(f"  {name:20s} gate@95%precision = {item['gate_reduction_at_95_precision']}x")
    print(f"BEST={best_model} reduction={best}x CI{ci} VERDICT={verdict}")
    print(work / args.output)


if __name__ == "__main__":
    main()
