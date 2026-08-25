#!/usr/bin/env python3
"""F14: two failure modes versus model scale.

Small models fail the task in a way that is easy to misread. They lose on two
independent axes and the figure has to separate them:

  contract compliance   does the call return parseable JSON at all?
  decision stability    given valid output, does a semantically null input
                        change leave the decision projection alone?

At 0.8B only 19.6% of calls returned valid JSON, so its stability is measured
on a small, self-selected subset of easy files -- if anything an over-estimate.
Plotting only stability would read as "small models are unstable" when the
first-order problem is that they cannot hold the output contract.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from analyze_projections import project  # noqa: E402


def wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    if total == 0:
        return None
    phat = successes / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = z * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return [round(max(0.0, centre - margin), 6), round(min(1.0, centre + margin), 6)]

WIDTH, HEIGHT = 660, 420
LEFT, RIGHT, TOP, BOTTOM = 68, 30, 46, 66


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="figures/F14_scale.svg")
    args = parser.parse_args()
    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])

    points: dict[str, dict[str, Any]] = {}
    for name in ("scale_sweep.json", "scale_sweep_27b.json"):
        path = work / name
        if not path.exists():
            continue
        for entry in json.loads(path.read_text(encoding="utf-8"))["models"]:
            if entry.get("failed"):
                continue
            points[entry["model"]] = entry

    # Per-model probe files exist as soon as each model finishes, whereas the
    # sweep's summary is only written at the very end; read the probes so the
    # figure can be rebuilt while the sweep is still running.
    events_path = work / "scale_sweep_events.json"
    if events_path.exists():
        events = json.loads(events_path.read_text(encoding="utf-8"))["events"]
        sizes = {
            "Qwen3.5-0.8B": 0.8, "Qwen3.5-2B": 2.0, "Qwen3.5-4B": 4.0,
            "Qwen3.5-9B": 9.0, "Qwen3.5-27B": 27.0, "Qwen3.5-27B-FP8": 27.0,
        }
        for path in sorted(work.glob("scale_probe_*.json")):
            name = path.stem.replace("scale_probe_", "")
            if name in points:
                continue
            # Probe files kept for other purposes (backend re-checks, reruns)
            # have no parameter count and must not silently enter the curve.
            if name not in sizes:
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            artifacts = run["artifacts"]
            # A run with a different instance count routes under different
            # request ids and therefore carries its own events file; without
            # this the probe's ids would not match and the point would vanish.
            sidecar = work / f"scale_sweep_events_{name}.json"
            model_events = (
                json.loads(sidecar.read_text(encoding="utf-8"))["events"]
                if sidecar.exists()
                else events
            )
            stable = comparable = 0
            for event in model_events:
                if event["kind"] != "null_rename":
                    continue
                before = artifacts.get(event["before_request_id"])
                after = artifacts.get(event["after_request_id"])
                if before is None or after is None:
                    continue
                if not (before["valid_json"] and after["valid_json"]):
                    continue
                if before.get("repaired") or after.get("repaired"):
                    continue
                left = project("P5_static_deps", before["output_text"])
                right = project("P5_static_deps", after["output_text"])
                if left is None or right is None:
                    continue
                comparable += 1
                stable += left == right
            if not comparable:
                continue
            points[name] = {
                "model": name,
                "billions": sizes.get(name, 0.0),
                "stability": round(stable / comparable, 6),
                "stability_ci95": wilson(stable, comparable),
                "null_pairs": comparable,
                "valid_json_rate": round(run["valid_json_outputs"] / run["prompts"], 6),
                "source": str(path.name),
            }

    # The 9B point comes from the main W0.1 run, which used the same null pairs
    # and the same projection but the full 8-instance configuration.
    analysis = work / "projection_analysis_w01.json"
    probe = work / "delta_probe.json"
    if analysis.exists() and probe.exists():
        item = json.loads(analysis.read_text(encoding="utf-8"))["projections"]["P5_static_deps"]
        run = json.loads(probe.read_text(encoding="utf-8"))
        points["Qwen3.5-9B"] = {
            "model": "Qwen3.5-9B",
            "billions": 9.0,
            "stability": item["stability"],
            "stability_ci95": item["stability_ci95"],
            "null_pairs": item["null_pairs"],
            "valid_json_rate": round(run["valid_json_outputs"] / run["prompts"], 6),
            "source": "W0.1 main run",
        }

    ordered = sorted(points.values(), key=lambda entry: entry["billions"])
    if not ordered:
        raise SystemExit("no scale points available yet")

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "F14_scale.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["model", "billions", "valid_json_rate", "stability", "ci_low", "ci_high", "null_pairs"]
        )
        for entry in ordered:
            ci = entry.get("stability_ci95") or [None, None]
            writer.writerow(
                [
                    entry["model"],
                    entry["billions"],
                    entry.get("valid_json_rate"),
                    entry.get("stability"),
                    ci[0],
                    ci[1],
                    entry.get("null_pairs"),
                ]
            )

    import math

    xs = [math.log10(entry["billions"]) for entry in ordered]
    lo, hi = min(xs), max(xs)
    span = (hi - lo) or 1.0
    plot_w = WIDTH - LEFT - RIGHT
    plot_h = HEIGHT - TOP - BOTTOM

    def px(value: float) -> float:
        return LEFT + (math.log10(value) - lo) / span * plot_w

    def py(value: float) -> float:
        return TOP + (1 - value) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="system-ui,sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
    ]
    for step in range(6):
        value = step / 5
        gy = py(value)
        parts.append(
            f'<line x1="{LEFT}" y1="{gy:.1f}" x2="{LEFT + plot_w}" y2="{gy:.1f}" '
            f'stroke="#eceff1" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{LEFT - 10}" y="{gy + 4:.1f}" font-size="11" fill="#555" '
            f'text-anchor="end">{value:.1f}</text>'
        )
    for entry in ordered:
        gx = px(entry["billions"])
        parts.append(
            f'<text x="{gx:.1f}" y="{TOP + plot_h + 18}" font-size="11" fill="#555" '
            f'text-anchor="middle">{entry["billions"]:g}B</text>'
        )

    def polyline(key: str, colour: str) -> str:
        pieces = [
            f"{px(entry['billions']):.1f},{py(entry[key]):.1f}"
            for entry in ordered
            if entry.get(key) is not None
        ]
        return (
            f'<polyline points="{" ".join(pieces)}" fill="none" stroke="{colour}" '
            f'stroke-width="2.2"/>'
        )

    parts.append(polyline("valid_json_rate", "#6a1b9a"))
    parts.append(polyline("stability", "#1565c0"))

    for entry in ordered:
        gx = px(entry["billions"])
        ci = entry.get("stability_ci95")
        if ci:
            parts.append(
                f'<line x1="{gx:.1f}" y1="{py(ci[0]):.1f}" x2="{gx:.1f}" '
                f'y2="{py(ci[1]):.1f}" stroke="#90a4ae" stroke-width="1.4"/>'
            )
        if entry.get("valid_json_rate") is not None:
            parts.append(
                f'<circle cx="{gx:.1f}" cy="{py(entry["valid_json_rate"]):.1f}" r="4.5" '
                f'fill="#6a1b9a"/>'
            )
        if entry.get("stability") is not None:
            parts.append(
                f'<circle cx="{gx:.1f}" cy="{py(entry["stability"]):.1f}" r="4.5" '
                f'fill="#1565c0"/>'
            )
            parts.append(
                f'<text x="{gx:.1f}" y="{py(entry["stability"]) - 10:.1f}" font-size="9.5" '
                f'fill="#455a64" text-anchor="middle">n={entry.get("null_pairs")}</text>'
            )

    parts.append(
        f'<rect x="{LEFT}" y="{TOP}" width="{plot_w}" height="{plot_h}" fill="none" '
        f'stroke="#333" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{LEFT}" y="{TOP - 26}" font-size="13" fill="#111" font-weight="600">'
        f'Two failure modes versus model scale</text>'
    )
    parts.append(
        f'<circle cx="{LEFT + 8}" cy="{TOP - 12}" r="4.5" fill="#6a1b9a"/>'
        f'<text x="{LEFT + 18}" y="{TOP - 8}" font-size="11" fill="#333">'
        f'contract compliance (valid JSON)</text>'
        f'<circle cx="{LEFT + 232}" cy="{TOP - 12}" r="4.5" fill="#1565c0"/>'
        f'<text x="{LEFT + 242}" y="{TOP - 8}" font-size="11" fill="#333">'
        f'decision stability under null change</text>'
    )
    parts.append(
        f'<text x="{LEFT + plot_w / 2:.1f}" y="{HEIGHT - 22}" font-size="12" fill="#222" '
        f'text-anchor="middle">model parameters (log scale)</text>'
    )
    parts.append("</svg>")

    output = results / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")

    first, last = ordered[0], ordered[-1]
    summary = (
        f"Contract compliance rises from {first['valid_json_rate'] * 100:.1f}% at "
        f"{first['billions']:g}B to {last['valid_json_rate'] * 100:.1f}% at "
        f"{last['billions']:g}B, and decision stability from "
        f"{first['stability'] * 100:.1f}% to {last['stability'] * 100:.1f}%. The small-model "
        f"stability values are measured only on the calls that returned valid JSON "
        f"(n={first['null_pairs']} of 320 at {first['billions']:g}B), a self-selected easy "
        f"subset, so they over-state small-model stability if anything."
    )
    (results / "tables" / "F14_scale.txt").write_text(summary + "\n", encoding="utf-8")
    for entry in ordered:
        print(
            f"{entry['model']:18s} {entry['billions']:5g}B valid_json="
            f"{entry.get('valid_json_rate')} stability={entry.get('stability')} "
            f"n={entry.get('null_pairs')}"
        )
    print(summary)
    print(output)


if __name__ == "__main__":
    main()
