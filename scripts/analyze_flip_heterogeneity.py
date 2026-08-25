#!/usr/bin/env python3
"""Is the flip rate homogeneous? The precision ceiling depends on it.

The bound we state -- roughly a third of the labels are coin flips, so no
estimator can exceed a precision near 0.68 -- is only a global bound if the flip
rate is uniform over the population. If some identifiable stratum is much
steadier, a selective estimator could restrict itself to that stratum and beat
the pooled figure, and the claim would be an overstatement.

So we stratify the null-perturbation pairs by every attribute a real estimator
could condition on without seeing the answer -- repository, language, file size,
where in the file the rename sits -- and report both the spread and the ceiling
an oracle stratum selector would reach. Reporting the oracle is deliberately
generous: it is an upper bound on what any feature-based selector could do with
these strata.
"""
from __future__ import annotations
import argparse, csv, json, math, sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src")); sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from analyze_projections import project  # noqa: E402
from svm.config import load_config  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return [round(max(0, c - m), 4), round(min(1, c + m), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--events", default="delta_events.json")
    ap.add_argument("--probe", default="delta_probe.json")
    ap.add_argument("--min-stratum", type=int, default=15)
    ap.add_argument("--output", default="flip_heterogeneity.json")
    args = ap.parse_args()

    cfg, _ = load_config(args.config)
    work = Path(cfg["paths"]["work_dir"]); results = Path(cfg["paths"]["results_dir"])
    events = json.loads((work / args.events).read_text(encoding="utf-8"))["events"]
    artifacts = json.loads((work / args.probe).read_text(encoding="utf-8"))["artifacts"]

    pairs = []
    for ev in events:
        if ev["kind"] != "null_rename":
            continue
        a, b = artifacts.get(ev["before_request_id"]), artifacts.get(ev["after_request_id"])
        if not a or not b or not (a["valid_json"] and b["valid_json"]):
            continue
        if a.get("repaired") or b.get("repaired"):
            continue
        pa, pb = project("P5_static_deps", a["output_text"]), project("P5_static_deps", b["output_text"])
        if pa is None or pb is None:
            continue
        size = len(a.get("rendered_prompt", "")) or a.get("input_tokens", 0)
        pairs.append({
            "stable": pa == pb, "repository": ev["repository"], "language": ev["language"],
            "size_bucket": ("small" if size < 2000 else "medium" if size < 8000 else "large"),
            "rename_position": ("first" if ev.get("skip", 0) == 0 else "later"),
        })

    n = len(pairs); stable = sum(p["stable"] for p in pairs)
    pooled = stable / n
    rows = []
    best = {"stratum": "pooled", "value": "", "stability": pooled, "n": n}
    for key in ("repository", "language", "size_bucket", "rename_position"):
        groups = defaultdict(list)
        for p in pairs:
            groups[p[key]].append(p["stable"])
        for value, flags in sorted(groups.items()):
            if len(flags) < args.min_stratum:
                continue
            s = sum(flags) / len(flags)
            rows.append({"stratum": key, "value": value, "n": len(flags),
                         "stability": round(s, 4), "ci95": wilson(sum(flags), len(flags))})
            if s > best["stability"]:
                best = {"stratum": key, "value": value, "stability": s, "n": len(flags)}

    spread = max(r["stability"] for r in rows) - min(r["stability"] for r in rows)
    summary = (
        f"Pooled decision stability on null perturbations is {pooled:.3f} over {n} pairs. "
        f"Across {len(rows)} strata of at least {args.min_stratum} pairs -- by repository, "
        f"language, prompt size and rename position -- stability ranges "
        f"{min(r['stability'] for r in rows):.3f} to {max(r['stability'] for r in rows):.3f}, "
        f"a spread of {spread:.3f}. The steadiest stratum an oracle could select is "
        f"{best['stratum']}={best['value']} at {best['stability']:.3f} (n={best['n']}), so even "
        f"a selector that restricted itself perfectly to the easiest identifiable subpopulation "
        f"would face a label noise floor of {1 - best['stability']:.3f} there. "
        + ("The bound is therefore not an artefact of pooling heterogeneous groups."
           if best["stability"] < 0.95 else
           "A stratum clean enough to reach the gate does exist, and the pooled bound overstates.")
    )
    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "T15_flip_heterogeneity.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (results / "tables" / "T15_flip_heterogeneity.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(json.dumps(
        {"schema_version": 1, "pooled_stability": round(pooled, 4), "pairs": n,
         "strata": rows, "best_stratum": best, "summary": summary},
        ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    for r in rows:
        print(f"  {r['stratum']:16s} {str(r['value']):22s} n={r['n']:4d} stability={r['stability']:.3f}")
    print(); print(summary)


if __name__ == "__main__":
    main()
