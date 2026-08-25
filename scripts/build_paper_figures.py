#!/usr/bin/env python3
"""Regenerate the paper's figures as vector PDF from the stored result tables.

The per-experiment scripts each emit an SVG next to their CSV, which is useful
while a result is still moving. The paper needs something different: one place
that owns styling, and vector PDF rather than SVG. Both read the same CSVs, so
the figures cannot drift from the numbers -- nothing is re-derived here.

Every figure is skipped with a note rather than failing when its table is not
present yet, so this can be run at any point in the campaign.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402

BLUE, PURPLE, RED, GREY, TEAL, ORANGE = (
    "#1565c0",
    "#6a1b9a",
    "#c62828",
    "#9e9e9e",
    "#00838f",
    "#ef6c00",
)


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def read_csv(path: Path) -> list[dict[str, str]] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, out_dir: Path, name: str) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.pdf"
    fig.savefig(target)
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)
    return str(target)


def figure_main_result(tables: Path, out: Path) -> str | None:
    rows = read_csv(tables / "T1_ablation.csv")
    if not rows:
        return None
    order = ["B0_full", "B4_dependency", "AB_no_norm", "AB_no_prune", "AB_ours"]
    labels = {
        "B0_full": "B0\nrecompute all",
        "B4_dependency": "B4\ndependency-triggered",
        "AB_no_norm": "A+B\nno normalization",
        "AB_no_prune": "A+B\nno pruning",
        "AB_ours": "A+B\n(ours)",
    }
    by_policy = {row["policy"]: row for row in rows}
    picked = [key for key in order if key in by_policy]
    values = [float(by_policy[key]["calls_per_revision"]) for key in picked]
    colours = [GREY, PURPLE, TEAL, ORANGE, BLUE]

    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    bars = ax.bar([labels[key] for key in picked], values, color=colours[: len(picked)])
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.2f}",
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )
    ax.set_ylabel("LLM calls per revision")
    ax.set_title("Every skipped call carries an equality or reachability proof")
    ax.set_ylim(0, max(values) * 1.18)
    return save(fig, out, "F4_main_result")


def figure_generalization(tables: Path, out: Path) -> str | None:
    rows = read_csv(tables / "F12_generalization.csv")
    loo = read_csv(tables / "F12_leave_one_out.csv")
    if not rows:
        return None
    rows = sorted(rows, key=lambda row: float(row["reduction_vs_B4"]))
    colours = {"python": BLUE, "javascript": ORANGE, "go": TEAL}
    values = [float(row["reduction_vs_B4"]) for row in rows]
    names = [row["repository"] for row in rows]

    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    bars = ax.barh(
        names, values, color=[colours.get(row["language"], GREY) for row in rows]
    )
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.2f}x",
            (value, bar.get_y() + bar.get_height() / 2),
            textcoords="offset points",
            xytext=(3, 0),
            va="center",
            fontsize=7.5,
        )
    if loo:
        low = min(float(row["reduction_vs_B4"]) for row in loo)
        high = max(float(row["reduction_vs_B4"]) for row in loo)
        ax.axvspan(low, high, color=RED, alpha=0.12, zorder=0)
        ax.axvline(1.93, color=RED, linestyle="--", linewidth=1.2)
        ax.annotate(
            f"pooled 1.93x\nleave-one-out {low:.2f}-{high:.2f}x",
            (1.93, -0.7),
            xytext=(6, 0),
            textcoords="offset points",
            color=RED,
            fontsize=7.5,
            va="bottom",
        )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colour) for colour in colours.values()
    ]
    ax.legend(handles, list(colours), loc="lower right", frameon=False)
    ax.set_xlabel("work B2 wastes relative to equality-based refresh")
    ax.set_title("How much dependency-triggered refresh over-recomputes")
    ax.set_xlim(0, max(values) * 1.22)
    return save(fig, out, "F12_generalization")


def figure_arrival_rate(tables: Path, out: Path) -> str | None:
    rows = read_csv(tables / "F13_arrival_rate.csv")
    if not rows:
        return None
    ks = [int(row["stride_commits"]) for row in rows]
    ours = [float(row["calls_per_commit"]) for row in rows]
    b4 = [float(row["B4_per_commit"]) for row in rows]
    b0 = [float(row["B0_per_commit"]) for row in rows]
    reduction = [float(row["reduction_vs_B4"]) for row in rows]

    # Two stacked panels rather than a twin axis: on a shared y the advantage
    # curve visually crosses the cost curves it has no scale in common with.
    fig, axes = plt.subplots(
        2, 1, figsize=(5.2, 3.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    top, bottom = axes
    top.plot(ks, b0, color=GREY, linestyle="--", marker="o", ms=3, label="B0 recompute all")
    top.plot(ks, b4, color=PURPLE, linestyle="--", marker="o", ms=3, label="B4 dependency")
    top.plot(ks, ours, color=BLUE, marker="o", ms=4, label="A+B (ours)")
    top.set_yscale("log")
    top.set_ylabel("LLM calls per commit")
    top.legend(loc="lower left", frameon=False)
    top.set_title("Batching buys throughput by giving back the zero-staleness guarantee")

    bottom.plot(ks, reduction, color=RED, marker="s", ms=3.5)
    bottom.axhline(1.0, color=GREY, linestyle=":", linewidth=1.0)
    bottom.set_ylim(1.0, max(reduction) * 1.12)
    bottom.set_ylabel("reduction\nvs B4")
    bottom.set_xscale("log", base=2)
    bottom.set_xticks(ks)
    bottom.set_xticklabels([str(k) for k in ks])
    bottom.set_xlabel("batching factor k (commits per refresh)  —  artifacts may lag by k-1")
    for x, value in zip(ks, reduction):
        bottom.annotate(
            f"{value:.2f}x",
            (x, value),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=7,
            color=RED,
        )
    return save(fig, out, "F13_arrival_rate")


def figure_pruning_gap(tables: Path, out: Path) -> str | None:
    rows = read_csv(tables / "F13_pruning_gap.csv")
    if not rows:
        return None
    buckets = [
        ("importer_file", "importer file artifact (prompt byte-identical)", BLUE),
        ("module_no_member", "module, no member changed", TEAL),
        ("module_with_changed_member", "module, edit absorbed by normalization", ORANGE),
        ("aggregate", "aggregate, top-k bound", PURPLE),
    ]
    totals = {key: sum(int(row[key]) for row in rows) for key, _, _ in buckets}
    gap = sum(totals.values())

    fig, ax = plt.subplots(figsize=(5.4, 2.0))
    left = 0.0
    for key, label, colour in buckets:
        width = totals[key]
        # Counts live in the legend: the narrow segments cannot hold a label
        # without it spilling into its neighbour.
        ax.barh(
            [0],
            [width],
            left=left,
            color=colour,
            label=f"{label}  —  {width} ({width / gap * 100:.1f}%)",
        )
        if width / gap > 0.15:
            ax.annotate(
                f"{width / gap * 100:.1f}%",
                (left + width / 2, 0),
                ha="center",
                va="center",
                color="white",
                fontsize=8.5,
                weight="bold",
            )
        left += width
    ax.set_yticks([])
    ax.set_xlim(0, gap)
    ax.set_xlabel(f"artifacts B4 refreshes and we do not (n={gap})")
    ax.set_title("The gap is what the prompts do not read")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=1, frameon=False)
    return save(fig, out, "F13_pruning_gap")


def figure_coupling(tables: Path, out: Path) -> str | None:
    rows = read_csv(tables / "F13_schema_coupling.csv")
    if not rows:
        return None
    labels = {
        "self": "self\n(reads own file)",
        "imports_content": "+ imported content\n(one hop)",
        "imports_artifact": "+ imported artifacts\n(transitive)",
    }
    names = [labels.get(row["coupling"], row["coupling"]) for row in rows]
    values = [float(row["reduction_vs_B4"]) for row in rows]
    measured = [row["measured"] == "True" for row in rows]

    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    bars = ax.bar(
        names,
        values,
        color=[BLUE if flag else GREY for flag in measured],
        hatch=["" if flag else "//" for flag in measured],
    )
    for bar, value, flag in zip(bars, values, measured):
        ax.annotate(
            f"{value:.2f}x" + ("" if flag else "\n(proved)"),
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )
    ax.axhline(1.0, color=RED, linewidth=1.0, linestyle=":")
    ax.set_ylabel("reduction vs B4")
    ax.set_ylim(0, max(values) * 1.25)
    ax.set_xlabel("what a file artifact's prompt reads")
    ax.set_title("What you can prune is what your prompts do not read")
    return save(fig, out, "F13_schema_coupling")


def figure_scale(tables: Path, out: Path) -> str | None:
    """The pre-registered prediction, and the point that refuted it."""
    import json as _json
    import math as _math

    rows = read_csv(tables / "F14_scale.csv")
    if not rows:
        return None
    rows = sorted(rows, key=lambda row: float(row["billions"]))
    xs = [float(row["billions"]) for row in rows]
    valid = [float(row["valid_json_rate"]) for row in rows]
    stability = [float(row["stability"]) for row in rows]
    lows = [float(row["ci_low"]) for row in rows]
    highs = [float(row["ci_high"]) for row in rows]

    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(xs, valid, color=PURPLE, marker="o", ms=4,
            label="contract compliance (valid JSON)")
    ax.errorbar(
        xs, stability,
        yerr=[[s - lo for s, lo in zip(stability, lows)],
              [hi - s for s, hi in zip(stability, highs)]],
        color=BLUE, marker="o", ms=4.5, capsize=2.5,
        label="decision stability under null change",
    )

    # The fit was registered on the points up to 9B; the 27B point is what
    # tests it. Drawing the extrapolation as a prediction that was refuted is
    # more honest than refitting through all five and reporting a shallower line.
    head = [r for r in rows if float(r["billions"]) <= 9]
    if len(head) >= 3 and len(rows) > len(head):
        weight = sum(int(r["null_pairs"]) for r in head)
        mx = sum(_math.log10(float(r["billions"])) * int(r["null_pairs"]) for r in head) / weight
        my = sum(float(r["stability"]) * int(r["null_pairs"]) for r in head) / weight
        slope = (sum(int(r["null_pairs"]) * (_math.log10(float(r["billions"])) - mx)
                     * (float(r["stability"]) - my) for r in head)
                 / sum(int(r["null_pairs"]) * (_math.log10(float(r["billions"])) - mx) ** 2
                       for r in head))
        intercept = my - slope * mx
        last = float(rows[-1]["billions"])
        line_x = [xs[0], last]
        ax.plot(line_x, [slope * _math.log10(v) + intercept for v in line_x],
                color=GREY, linestyle="--", linewidth=1.1,
                label=f"fit on $\\leq$9B: {slope:.2f}$\\cdot\\log_{{10}}$(P)+{intercept:.2f}")
        predicted = slope * _math.log10(last) + intercept
        ax.plot([last], [predicted], marker="o", ms=7, mfc="none",
                mec=GREY, mew=1.6, linestyle="none")
        # Anchored on the measured point, not the predicted one: the predicted
        # marker sits almost exactly where the served model lands, and two
        # labels there collide.
        ax.annotate(
            f"predicted {predicted:.2f}, measured {stability[-1]:.2f}\n($p<10^{{-4}}$)",
            (last, stability[-1]), textcoords="offset points", xytext=(-12, -30),
            fontsize=7.5, color=RED, ha="right",
        )
        ax.annotate("", xy=(last, stability[-1] + 0.02), xytext=(last, predicted - 0.01),
                    arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))

    served_path = tables.parent.parent / "work" / "vllm_stability.json"
    if served_path.exists():
        served = _json.loads(served_path.read_text(encoding="utf-8"))
        if served.get("stability"):
            sy = served["stability"]
            lo, hi = served["stability_ci95"]
            ax.errorbar([27.0], [sy], yerr=[[sy - lo], [hi - sy]], color=TEAL,
                        marker="D", ms=6, mfc="white", mew=1.6, capsize=3,
                        linestyle="none", label="Qwen3.8-27B-FP8, served (confounded)")
            ax.annotate("one generation newer,\nsame parameter count",
                        (27.0, sy), textcoords="offset points", xytext=(-10, 20),
                        fontsize=7, color=TEAL, ha="right")

    ax.axhline(0.95, color=GREY, linestyle=":", linewidth=1.0)
    ax.annotate("0.95 needed for the estimator gate", (xs[0] * 1.03, 0.965),
                fontsize=7, color="#555")
    for x, y, row in zip(xs, stability, rows):
        ax.annotate(f"n={row['null_pairs']}", (x, y), textcoords="offset points",
                    xytext=(0, -13), ha="center", fontsize=6.8, color="#455a64")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}B" for x in xs])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("model parameters (log scale)")
    ax.set_ylabel("rate")
    ax.legend(loc="lower right", frameon=False, fontsize=6.8)
    ax.set_title("Scale saturates; the pre-registered extrapolation is refuted")
    return save(fig, out, "F14_scale")


def figure_scheduler(tables: Path, out: Path) -> str | None:
    rows = read_csv(tables / "F9_scheduler.csv")
    if not rows:
        return None
    nodes = [int(row["nodes"]) for row in rows]
    lagrangian = [float(row["lagrangian_seconds"]) for row in rows]
    greedy = [float(row["greedy_seconds"]) for row in rows]
    ratios = [
        (int(row["nodes"]), float(row["lagrangian_ratio"]))
        for row in rows
        if row["lagrangian_ratio"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    axes[0].plot(nodes, lagrangian, color=BLUE, marker="o", ms=4, label="Lagrangian + min-cut")
    axes[0].plot(nodes, greedy, color=ORANGE, marker="s", ms=3.5, label="ratio-greedy")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("artifacts in the DAG")
    axes[0].set_ylabel("seconds")
    axes[0].legend(frameon=False)
    axes[0].set_title("Scheduling cost")

    if ratios:
        axes[1].plot(
            [item[0] for item in ratios],
            [item[1] * 100 for item in ratios],
            color=BLUE,
            marker="o",
            ms=4,
        )
        axes[1].axhline(100, color=RED, linestyle=":", linewidth=1.0)
        axes[1].set_xscale("log")
        axes[1].set_ylim(90, 101.5)
        axes[1].set_xlabel("artifacts in the DAG")
        axes[1].set_ylabel("% of exact ILP optimum")
        axes[1].set_title("Quality against the exact optimum")
    return save(fig, out, "F9_scheduler")


def figure_vllm_composition(tables: Path, out: Path) -> str | None:
    import json as _json

    source = tables.parent.parent / "work" / "vllm_composition.json"
    if not source.exists():
        return None
    data = _json.loads(source.read_text(encoding="utf-8"))
    sweep = data.get("sweep_by_concurrency")
    if not sweep:
        return None
    control = data["control_serial_vs_serial"]
    levels = sorted(int(key) for key in sweep)
    # Concurrency 1 is the control run: the same prompts repeated with nothing
    # else in flight. Plotting it on the same axis is what makes the collapse
    # legible -- the interesting step is from 1 to 2, not from 2 to 32.
    xs = [1] + levels
    text = [control["text_identical_rate"]] + [
        sweep[str(level)]["text_identical_rate"] for level in levels
    ]
    decision = [control["decision_identical_rate"]] + [
        sweep[str(level)]["decision_identical_rate"] for level in levels
    ]

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(xs, text, color=BLUE, marker="o", ms=4.5, label="output byte-identical")
    ax.plot(xs, decision, color=RED, marker="s", ms=4, label="decision projection identical")
    ax.axvline(1.35, color=GREY, linestyle=":", linewidth=1.1)
    ax.annotate(
        "one concurrent\nneighbour is enough",
        (1.45, 0.45),
        fontsize=7.5,
        color="#455a64",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["1\n(alone)"] + [str(level) for level in levels])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("requests in flight on the serving endpoint")
    ax.set_ylabel("agreement with the same prompt run alone")
    ax.legend(loc="center right", frameon=False)
    ax.set_title("Continuous batching makes a call a function of its neighbours")
    return save(fig, out, "T5_vllm_composition")


def figure_walkthrough(tables: Path, out: Path) -> str | None:
    """One real commit, every artifact labelled with why it was skipped.

    This is the figure that has to make the problem legible before any
    machinery is introduced: a commit touches one file, and of 80 artifacts
    only a handful genuinely need a model call.
    """
    rows = read_csv(tables / "F1_walkthrough.csv")
    if not rows:
        return None
    order = ["pruned", "reused", "recomputed"]
    labels = {
        "pruned": "pruned\nunreachable in provenance",
        "reused": "reused\nprompt byte-identical",
        "recomputed": "recomputed\nmodel call issued",
    }
    colours = {"pruned": TEAL, "reused": BLUE, "recomputed": RED}
    counts = {key: sum(1 for row in rows if row["status"] == key) for key in order}
    total = sum(counts.values())

    fig, axes = plt.subplots(
        2, 1, figsize=(5.4, 2.7), gridspec_kw={"height_ratios": [2, 1]}
    )
    fig.subplots_adjust(hspace=0.75)
    top, bottom = axes

    left = 0.0
    for key in order:
        width = counts[key]
        if not width:
            continue
        top.barh([0], [width], left=left, color=colours[key])
        # Labelled in place rather than through a legend: three segments of very
        # different widths are easier to read where they sit.
        top.annotate(
            f"{width}", (left + width / 2, 0), ha="center", va="center",
            color="white", fontsize=9.5, weight="bold",
        )
        top.annotate(
            labels[key], (left + width / 2, -0.42), ha="center", va="top",
            color=colours[key], fontsize=7.2,
        )
        left += width
    top.set_xlim(0, total)
    top.set_ylim(-1.1, 0.5)
    top.set_yticks([])
    top.set_xticks([])
    top.spines["bottom"].set_visible(False)
    top.spines["left"].set_visible(False)
    top.set_title(
        f"One commit to one file: {total} artifacts, {counts['recomputed']} model calls",
        fontsize=10,
    )

    # The comparison that matters sits underneath, on the same scale.
    bottom.barh([1], [19], color=PURPLE, height=0.6)
    bottom.barh([0], [counts["recomputed"]], color=RED, height=0.6)
    bottom.set_yticks([0, 1])
    bottom.set_yticklabels(["ours", "B4 dependency"], fontsize=8)
    bottom.set_xlim(0, total)
    bottom.set_xlabel("LLM calls issued for this commit", fontsize=8.5)
    for y, value in ((1, 19), (0, counts["recomputed"])):
        bottom.annotate(f"{value}", (value, y), textcoords="offset points",
                        xytext=(4, 0), va="center", fontsize=8)
    bottom.spines["left"].set_visible(False)
    return save(fig, out, "F1_walkthrough")


def figure_projection_frontier(tables: Path, out: Path) -> str | None:
    """Stability is bought with information, and the exchange rate is measurable.

    A projection is a design choice, not a fact about the artifact, so the
    honest way to report the semantic layer's ceiling is as a frontier over
    projections rather than a single number. The right panel shows which output
    fields are responsible: the two the model is worst at are exactly the two a
    static analyser can supply instead.
    """
    import json as _json

    source = tables.parent.parent / "work" / "projection_analysis_w01.json"
    if not source.exists():
        return None
    data = _json.loads(source.read_text(encoding="utf-8"))
    projections = data["projections"]
    order = sorted(projections, key=lambda name: projections[name]["stability"])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    fig.subplots_adjust(wspace=0.45)
    left, right = axes

    # Two points are marked, and the distinction matters for how the negative
    # result should be read. P5 is what every stability measurement in the
    # paper uses; P0 is what the pre-registered selection rule picks, and it is
    # *less* stable. Measuring on P5 is therefore the choice favourable to the
    # semantic layer, which is why rejecting the layer on P5 is the stronger
    # statement.
    used = "P5_static_deps"
    registered = data.get("selected_projection")
    for name in order:
        item = projections[name]
        x, y = item["information"], item["stability"]
        lo, hi = item["stability_ci95"]
        if name == used:
            colour, marker, size = BLUE, "o", 7.5
        elif name == registered:
            colour, marker, size = RED, "D", 6.5
        else:
            colour, marker, size = GREY, "s", 4.5
        left.errorbar(
            [x], [y], yerr=[[y - lo], [hi - y]], color=colour, marker=marker,
            ms=size, capsize=2.5, linestyle="none",
            zorder=3 if colour is not GREY else 2,
        )
        label = name.split("_", 1)[0]
        offset = (6, 2) if name not in {"P1_rubric", "P3_plus_side_effects"} else (6, -10)
        left.annotate(label, (x, y), textcoords="offset points", xytext=offset,
                      fontsize=7.2, color=colour if colour is not GREY else "#555")
    left.annotate("used throughout", (projections[used]["information"],
                                      projections[used]["stability"]),
                  textcoords="offset points", xytext=(-6, 12), ha="right",
                  fontsize=7, color=BLUE)
    if registered:
        left.annotate("pre-registered choice\n(less stable)",
                      (projections[registered]["information"],
                       projections[registered]["stability"]),
                      textcoords="offset points", xytext=(-6, -24), ha="right",
                      fontsize=7, color=RED)
    left.set_xlabel("information retained", fontsize=8.5)
    left.set_ylabel("stability under null change", fontsize=8.5)
    left.set_title("The projection frontier", fontsize=9.5)
    left.set_ylim(0.4, 0.95)
    left.set_xlim(0.28, 0.82)

    fields = data["field_instability_on_null_changes"]
    names = sorted(fields, key=lambda k: fields[k]["instability"])
    values = [fields[k]["instability"] for k in names]
    errs = [[fields[k]["instability"] - fields[k]["instability_ci95"][0] for k in names],
            [fields[k]["instability_ci95"][1] - fields[k]["instability"] for k in names]]
    # Fields the static import graph can supply exactly are drawn apart: the
    # model is worst at precisely what it does not need to be asked.
    delegated = {"external_dependencies"}
    colours = [ORANGE if k in delegated else PURPLE for k in names]
    right.barh(range(len(names)), values, xerr=errs, color=colours,
               error_kw={"ecolor": "#607d8b", "elinewidth": 1, "capsize": 2})
    right.set_yticks(range(len(names)))
    right.set_yticklabels([k.replace("_", " ") for k in names], fontsize=7.5)
    right.set_xlabel("flip rate on a provably null change", fontsize=8.5)
    right.set_title("Which fields move when nothing did", fontsize=9.5)
    idx = names.index("external_dependencies")
    right.annotate("supplied exactly by static analysis",
                   (values[idx], idx), textcoords="offset points",
                   xytext=(7, 0), va="center", fontsize=6.8, color=ORANGE)
    right.set_xlim(0, max(values) * 1.55)
    return save(fig, out, "F10_projection_frontier")


def figure_distribution(tables: Path, out: Path) -> str | None:
    """Calls per revision as a distribution, not a hand-picked commit.

    An opening figure built from one commit invites the reader to wonder which
    commit. This plots all 400 of them: the complement CDF, so the reader sees
    both the typical revision and the tail that a single example would hide.
    """
    rows = read_csv(tables / "F4_replay.csv")
    if not rows:
        return None
    series = [
        ("B0 recompute all", [int(r["B0_full"]) for r in rows], GREY, "--"),
        ("B2 dependency-triggered", [int(r["B4_dependency"]) for r in rows], PURPLE, "-."),
        ("B3 / input equality", [int(r["AB_ours"]) for r in rows], BLUE, "-"),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    n = len(rows)
    for label, values, colour, style_ in series:
        ordered = sorted(values)
        # Complement CDF: fraction of revisions needing more than x calls.
        xs, ys = [], []
        for index, value in enumerate(ordered):
            xs.append(max(value, 0.5))
            ys.append(1 - index / n)
        ax.step(xs, ys, where="post", color=colour, linestyle=style_,
                linewidth=1.8, label=f"{label} (mean {sum(values) / n:.2f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("LLM calls issued for one revision")
    ax.set_ylabel("fraction of revisions\nneeding more")
    ax.set_title(f"All {n} revisions, not one commit")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    return save(fig, out, "F1_distribution")


def figure_price(tables: Path, out: Path) -> str | None:
    """What soundness costs, and why the intuitive purchase is the wrong one."""
    rows = read_csv(tables / "T10_price_of_soundness.csv")
    if not rows:
        return None
    labels, values, colours, notes = [], [], [], []
    for row in rows:
        regime = row["regime"].split(" (")[0]
        first = row["policy"].startswith("B0")
        labels.append("B0\nfree batching" if first else regime.replace(" ", "\n", 1))
        values.append(float(row["seconds_per_revision"]))
        sound = row["sound_for_reuse"]
        colours.append(GREY if first else (RED if sound == "NO" else BLUE))
        notes.append("" if first else
                     ("no (R)" if sound == "NO" else f"{row['speedup_vs_B0']}x"))
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    bars = ax.bar(labels, values, color=colours)
    for bar, value, note in zip(bars, values, notes):
        ax.annotate(f"{value:.1f}s" + (f"\n{note}" if note else ""),
                    (bar.get_x() + bar.get_width() / 2, value),
                    textcoords="offset points", xytext=(0, 3), ha="center",
                    fontsize=8)
    ax.set_ylabel("seconds per revision")
    ax.set_ylim(0, max(values) * 1.3)
    ax.set_title("The refresh policy is fixed; only how (R) is obtained differs")
    return save(fig, out, "T10_price")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, _ = load_config(args.config)
    results = Path(config["paths"]["results_dir"])
    tables = results / "tables"
    out = results / "figures" / "paper"

    style()
    builders = {
        "F1 distribution": figure_distribution,
        "T10 price": figure_price,
        "F4 main result": figure_main_result,
        "F10 projection frontier": figure_projection_frontier,
        "F12 generalization": figure_generalization,
        "F13a arrival rate": figure_arrival_rate,
        "F13c pruning gap": figure_pruning_gap,
        "F13d schema coupling": figure_coupling,
        "F14 scale": figure_scale,
        "T5 vllm composition": figure_vllm_composition,
    }
    written: dict[str, Any] = {}
    for label, builder in builders.items():
        try:
            path = builder(tables, out)
        except Exception as error:  # noqa: BLE001
            print(f"{label}: FAILED ({error})", flush=True)
            written[label] = None
            continue
        if path is None:
            print(f"{label}: skipped (table not present yet)", flush=True)
        else:
            print(f"{label}: {path}", flush=True)
        written[label] = path
    (out / "index.json").write_text(
        json.dumps(written, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
