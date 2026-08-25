#!/usr/bin/env python3
"""What a model upgrade costs a maintained store, and when it dominates.

The execution fingerprint has to record the model revision: a different model
returns a different answer to the same prompt, so a stored value keyed without
it is unsound. The consequence is a maintenance cost the reuse literature does
not discuss --- every model upgrade invalidates the entire store. Industrial
deployments change models every few months, so the question is not whether
maintenance saves calls between upgrades but what survives once upgrades are
amortised in.

Two migration policies bracket the design space:

  eager   on upgrade, recompute every artifact at once. The store is uniform:
          every value comes from the current model.
  lazy    on upgrade, invalidate but do not recompute; an artifact is refreshed
          when its input next changes, or when a reader demands it. Cheaper, but
          the store holds values from two model versions at once, and a
          cross-artifact comparison may span them.

Neither is free and the choice is a freshness/cost trade-off of exactly the kind
materialised-view systems already reason about, which is why we state it as one.
"""
from __future__ import annotations

import argparse, csv, json, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from svm.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--artifacts", type=float, default=75.817,
                    help="artifacts per repository-revision (= B0 calls/rev)")
    ap.add_argument("--maintained", type=float, default=3.732)
    ap.add_argument("--seconds-free", type=float, default=0.571)
    ap.add_argument("--seconds-invariant", type=float, default=0.885)
    ap.add_argument("--reader-fraction", type=float, default=0.25,
                    help="fraction of the store a reader touches between upgrades, "
                         "which lazy migration must refresh on demand")
    ap.add_argument("--output", default="upgrade_amortization.json")
    args = ap.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"]); results = Path(config["paths"]["results_dir"])
    A, m = args.artifacts, args.maintained

    rows = []
    for n in (1, 2, 5, 13, 30, 90, 365, 4500):
        eager = m + A / n
        # Lazy: an artifact is only re-run if its input changes during the
        # window (already counted in m) or if a reader demands it.
        lazy = m + args.reader_fraction * A / n
        # Pinned: the store is bound to one model version and simply is not
        # migrated; a new version means a new store, built when someone wants
        # one. Within a version the cost is the maintenance cost alone. This is
        # what most deployments actually do, and its cost is not in the upgrade
        # but in the answers: two stores disagree because two models do.
        pinned = m
        b0_s = A * args.seconds_free
        rows.append({
            "revisions_between_upgrades": n,
            "B0_calls_per_revision": round(A, 3),
            "eager_calls_per_revision": round(eager, 3),
            "lazy_calls_per_revision": round(lazy, 3),
            "eager_call_speedup": round(A / eager, 2),
            "lazy_call_speedup": round(A / lazy, 2),
            "eager_wallclock_speedup_invariant": round(b0_s / (eager * args.seconds_invariant), 2),
            "lazy_wallclock_speedup_invariant": round(b0_s / (lazy * args.seconds_invariant), 2),
            "pinned_calls_per_revision": round(pinned, 3),
            "pinned_call_speedup": round(A / pinned, 2),
            "pinned_wallclock_speedup_invariant": round(b0_s / (pinned * args.seconds_invariant), 2),
        })

    # Where does maintenance stop paying at all?
    breakeven_calls = A / (A - m)
    breakeven_wall = (A * args.seconds_free / args.seconds_invariant - m)
    breakeven_wall = A / breakeven_wall if breakeven_wall > 0 else float("inf")

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "T13_upgrade_amortization.csv").open(
            "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    week = next(r for r in rows if r["revisions_between_upgrades"] == 13)
    quarter = next(r for r in rows if r["revisions_between_upgrades"] == 90)
    formula = (
        "eager: m + A/n   lazy: m + rho*A/n   pinned: m   "
        f"(A={A:.2f} artifacts per repository-revision, m={m:.3f} maintenance calls, "
        f"rho={args.reader_fraction} the fraction a reader touches, n revisions per "
        "model version); wall-clock multiplies calls by the per-call cost of the "
        "chosen batching regime"
    )
    summary = (
        f"Because the model revision belongs in the fingerprint, an upgrade invalidates "
        f"the whole store, and the saving must be amortised over the revisions between "
        f"upgrades. Eagerly recomputing on upgrade, a store that sees "
        f"{quarter['revisions_between_upgrades']} revisions per model version keeps "
        f"{quarter['eager_call_speedup']:.1f}x of the call saving and "
        f"{quarter['eager_wallclock_speedup_invariant']:.1f}x in wall-clock under "
        f"batch-invariant kernels; at {week['revisions_between_upgrades']} revisions per "
        f"version that falls to {week['eager_call_speedup']:.1f}x and "
        f"{week['eager_wallclock_speedup_invariant']:.1f}x. Maintenance stops paying "
        f"entirely below {breakeven_calls:.2f} revisions per upgrade on calls and "
        f"{breakeven_wall:.2f} on wall-clock. Lazy migration --- invalidate on upgrade but "
        f"refresh only what is read --- recovers most of the gap at the cost of a store "
        f"whose values span two model versions, which is the freshness/cost trade-off a "
        f"deployment has to make explicitly rather than by default."
    )
    (results / "tables" / "T13_upgrade_amortization.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(json.dumps(
        {"schema_version": 1, "rows": rows,
         "breakeven_revisions_per_upgrade_calls": round(breakeven_calls, 4),
         "breakeven_revisions_per_upgrade_wallclock": round(breakeven_wall, 4),
         "closed_form": formula,
         "summary": summary}, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    for r in rows:
        print(f"n={r['revisions_between_upgrades']:5d}  eager {r['eager_call_speedup']:6.2f}x "
              f"(wall {r['eager_wallclock_speedup_invariant']:5.2f}x)   "
              f"lazy {r['lazy_call_speedup']:6.2f}x (wall {r['lazy_wallclock_speedup_invariant']:5.2f}x)")
    print(); print(summary)


if __name__ == "__main__":
    main()
