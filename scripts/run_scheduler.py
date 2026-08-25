#!/usr/bin/env python3
"""W4/F9: budgeted refresh scheduling, and where the min-cut reduction stops working.

The question the paper has to answer precisely, because it is the technical
boundary against MemoRepair:

* **Without a hard budget**, maximising value subject to DAG predecessor
  closure is the maximum-weight closure problem, and maximum-weight closure
  reduces exactly to s-t min-cut. That is MemoRepair's reduction and it is
  correct.
* **With a hard budget** the problem gains a knapsack constraint and becomes
  NP-hard: it contains knapsack as the special case of an empty edge set. The
  min-cut reduction no longer applies directly.

What still works is Lagrangian relaxation: penalise cost at rate lambda,
solve a pure closure problem by min-cut for each lambda, and sweep lambda to
trace the cost/value frontier. That is exact on the convex hull of the frontier
but can skip solutions in a duality gap, which is why the exact ILP is run on
small instances to measure how much is lost.

Predecessor closure is the right constraint here for a deterministic reason,
not a probabilistic one: an artifact recomputed from a parent that was *not*
refreshed reads the parent's old value, so its own input is unchanged and the
refresh accomplishes nothing.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.optimize import LinearConstraint, milp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402


def synthetic_dag(nodes: int, fanout: int, seed: int) -> tuple[list[str], dict[str, list[str]], dict[str, float], dict[str, float]]:
    """Layered DAG shaped like the artifact graph: files -> modules -> aggregate."""
    rng = random.Random(seed)
    files = int(nodes * 0.85)
    modules = max(1, int(nodes * 0.14))
    names = [f"C1:{index}" for index in range(files)]
    names += [f"C2:{index}" for index in range(modules)]
    names.append("C3:architecture")
    predecessors: dict[str, list[str]] = {name: [] for name in names}
    for index in range(files):
        predecessors[f"C2:{index % modules}"].append(f"C1:{index}")
    bound = min(modules, fanout)
    for index in range(bound):
        predecessors["C3:architecture"].append(f"C2:{index}")
    value = {name: (3.0 if name.startswith("C3") else 2.0 if name.startswith("C2") else 1.0)
             for name in names}
    for name in names:
        value[name] *= 0.5 + rng.random()
    cost = {name: 1.0 for name in names}
    return names, predecessors, value, cost


def greedy(names, predecessors, value, cost, budget: float) -> set[str]:
    """Ratio-greedy over closures: repeatedly take the best affordable closure."""
    chosen: set[str] = set()
    spent = 0.0
    remaining = set(names)
    while True:
        best = None
        for name in list(remaining):
            closure = closure_of(name, predecessors, chosen)
            extra_cost = sum(cost[item] for item in closure)
            if extra_cost == 0 or spent + extra_cost > budget:
                continue
            gain = sum(value[item] for item in closure)
            ratio = gain / extra_cost
            if best is None or ratio > best[0]:
                best = (ratio, closure, extra_cost)
        if best is None:
            break
        chosen |= best[1]
        spent += best[2]
        remaining -= best[1]
    return chosen


def closure_of(name: str, predecessors, already: set[str]) -> set[str]:
    stack = [name]
    seen: set[str] = set()
    while stack:
        item = stack.pop()
        if item in seen or item in already:
            continue
        seen.add(item)
        stack.extend(predecessors.get(item, []))
    return seen


def max_closure_min_cut(names, predecessors, weight) -> set[str]:
    """Maximum-weight closure via s-t min-cut (exact, no budget)."""
    graph = nx.DiGraph()
    source, sink = "__s__", "__t__"
    infinite = float(sum(abs(value) for value in weight.values()) + 1)
    for name in names:
        if weight[name] > 0:
            graph.add_edge(source, name, capacity=weight[name])
        elif weight[name] < 0:
            graph.add_edge(name, sink, capacity=-weight[name])
    for name in names:
        for parent in predecessors.get(name, []):
            graph.add_edge(name, parent, capacity=infinite)
    if not graph.has_node(source) or not graph.has_node(sink):
        return {name for name in names if weight[name] > 0}
    _, (reachable, _) = nx.minimum_cut(graph, source, sink)
    return {name for name in reachable if name != source}


def trim_to_budget(selected: set[str], predecessors, value, cost, budget: float) -> set[str]:
    """Drop least-valuable *sinks* until the closure fits the budget.

    Without this the Lagrangian sweep is a strawman: max-closure jumps
    discretely as the penalty moves, so many penalties land just above the
    budget and would otherwise be discarded entirely.
    """
    kept = set(selected)
    dependents: dict[str, set[str]] = {name: set() for name in kept}
    for name in kept:
        for parent in predecessors.get(name, []):
            if parent in kept:
                dependents.setdefault(parent, set()).add(name)
    spent = sum(cost[name] for name in kept)
    while spent > budget and kept:
        removable = [name for name in kept if not dependents.get(name)]
        if not removable:
            break
        victim = min(removable, key=lambda name: value[name] / cost[name])
        kept.discard(victim)
        spent -= cost[victim]
        for parent in predecessors.get(victim, []):
            if parent in dependents:
                dependents[parent].discard(victim)
        dependents.pop(victim, None)
    return kept


def lagrangian(names, predecessors, value, cost, budget: float, steps: int = 60) -> set[str]:
    """Sweep the cost penalty; repair infeasible closures rather than drop them."""
    best: set[str] = set()
    best_value = -1.0
    high = max(value[name] / cost[name] for name in names) * 2 + 1
    for step in range(steps + 1):
        penalty = high * step / steps
        weight = {name: value[name] - penalty * cost[name] for name in names}
        selected = max_closure_min_cut(names, predecessors, weight)
        if sum(cost[name] for name in selected) > budget:
            selected = trim_to_budget(selected, predecessors, value, cost, budget)
        spent = sum(cost[name] for name in selected)
        gained = sum(value[name] for name in selected)
        if spent <= budget and gained > best_value:
            best_value, best = gained, selected
    return best


def exact_ilp(names, predecessors, value, cost, budget: float, time_limit: float = 30.0):
    """Exact optimum for small instances, to measure the relaxation's gap."""
    index = {name: position for position, name in enumerate(names)}
    count = len(names)
    objective = np.array([-value[name] for name in names])
    rows, lower, upper = [], [], []
    rows.append([cost[name] for name in names])
    lower.append(-np.inf)
    upper.append(budget)
    for name in names:
        for parent in predecessors.get(name, []):
            row = [0.0] * count
            row[index[name]] = 1.0
            row[index[parent]] = -1.0
            rows.append(row)
            lower.append(-np.inf)
            upper.append(0.0)
    constraints = LinearConstraint(np.array(rows), np.array(lower), np.array(upper))
    result = milp(
        c=objective,
        constraints=constraints,
        integrality=np.ones(count),
        bounds=(0, 1),
        options={"time_limit": time_limit},
    )
    if result.x is None:
        return None
    return {names[position] for position, flag in enumerate(result.x) if flag > 0.5}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sizes", default="100,300,1000,3000,10000,30000")
    parser.add_argument("--budget-fraction", type=float, default=0.3)
    parser.add_argument("--fanout", type=int, default=10)
    parser.add_argument("--exact-max-nodes", type=int, default=1000)
    parser.add_argument("--output", default="scheduler.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])

    rows: list[dict[str, Any]] = []
    for size in [int(item) for item in args.sizes.split(",")]:
        names, predecessors, value, cost = synthetic_dag(size, args.fanout, seed=size)
        budget = args.budget_fraction * sum(cost.values())

        started = time.perf_counter()
        relaxed = lagrangian(names, predecessors, value, cost, budget)
        lagrangian_time = time.perf_counter() - started
        relaxed_value = sum(value[name] for name in relaxed)

        started = time.perf_counter()
        approx = greedy(names, predecessors, value, cost, budget)
        greedy_time = time.perf_counter() - started
        greedy_value = sum(value[name] for name in approx)

        exact_value = None
        exact_time = None
        if size <= args.exact_max_nodes:
            started = time.perf_counter()
            optimal = exact_ilp(names, predecessors, value, cost, budget)
            exact_time = time.perf_counter() - started
            if optimal is not None:
                exact_value = sum(value[name] for name in optimal)

        rows.append(
            {
                "nodes": len(names),
                "budget": round(budget, 2),
                "lagrangian_value": round(relaxed_value, 3),
                "lagrangian_seconds": round(lagrangian_time, 4),
                "greedy_value": round(greedy_value, 3),
                "greedy_seconds": round(greedy_time, 4),
                "exact_value": None if exact_value is None else round(exact_value, 3),
                "exact_seconds": None if exact_time is None else round(exact_time, 4),
                "lagrangian_ratio": (
                    None if not exact_value else round(relaxed_value / exact_value, 4)
                ),
                "greedy_ratio": (
                    None if not exact_value else round(greedy_value / exact_value, 4)
                ),
            }
        )
        print(
            f"n={len(names):6d} lagrangian={relaxed_value:9.2f} ({lagrangian_time:.2f}s) "
            f"greedy={greedy_value:9.2f} ({greedy_time:.2f}s) "
            f"exact={exact_value if exact_value is None else round(exact_value, 2)}",
            flush=True,
        )

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F9_scheduler.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    ratios = [row["lagrangian_ratio"] for row in rows if row["lagrangian_ratio"]]
    summary = (
        "Without a budget, closure maximisation is exactly s-t min-cut. Adding a "
        "hard budget makes the problem NP-hard (it contains knapsack), so the "
        "min-cut reduction is applied inside a Lagrangian sweep. Measured against "
        f"the exact ILP on instances up to {args.exact_max_nodes} nodes, the "
        f"relaxation attains {min(ratios) * 100:.1f}-{max(ratios) * 100:.1f}% of the "
        "optimum while scaling to 30k nodes."
        if ratios
        else "Exact comparison unavailable."
    )
    (results / "tables" / "F9_scheduler.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "budget_fraction": args.budget_fraction,
                "complexity_note": (
                    "max-weight closure = s-t min-cut (exact); + hard budget = "
                    "budgeted closure, NP-hard, contains knapsack"
                ),
                "rows": rows,
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
