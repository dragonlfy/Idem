#!/usr/bin/env python3
"""Phase 0.8.2: the information-versus-stability scatter, one point per projection.

Hand-rolled SVG so the figure has no plotting dependency and the exact
coordinates stay auditable against projection_analysis.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402

WIDTH, HEIGHT = 640, 520
LEFT, BOTTOM, TOP, RIGHT = 78, 70, 40, 30
PLOT_W = WIDTH - LEFT - RIGHT
PLOT_H = HEIGHT - TOP - BOTTOM


def x_of(value: float) -> float:
    return LEFT + value * PLOT_W


def y_of(value: float) -> float:
    return TOP + (1 - value) * PLOT_H


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--analysis", default="projection_analysis.json")
    parser.add_argument("--output", default="figures/projection_tradeoff.svg")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    data = json.loads((work / args.analysis).read_text(encoding="utf-8"))
    projections = data["projections"]
    selected = data.get("selected_projection")

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="system-ui,sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
    ]

    # Gridlines and axis ticks at 0.2 intervals.
    for step in range(6):
        value = step / 5
        gx, gy = x_of(value), y_of(value)
        parts.append(
            f'<line x1="{gx:.1f}" y1="{TOP}" x2="{gx:.1f}" y2="{TOP + PLOT_H}" '
            f'stroke="#e8e8e8" stroke-width="1"/>'
        )
        parts.append(
            f'<line x1="{LEFT}" y1="{gy:.1f}" x2="{LEFT + PLOT_W}" y2="{gy:.1f}" '
            f'stroke="#e8e8e8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{TOP + PLOT_H + 18}" font-size="11" '
            f'fill="#555" text-anchor="middle">{value:.1f}</text>'
        )
        parts.append(
            f'<text x="{LEFT - 10}" y="{gy + 4:.1f}" font-size="11" fill="#555" '
            f'text-anchor="end">{value:.1f}</text>'
        )

    # The desirable corner: high information and high stability.
    parts.append(
        f'<rect x="{x_of(0.5):.1f}" y="{y_of(1.0):.1f}" '
        f'width="{PLOT_W / 2:.1f}" height="{PLOT_H / 2:.1f}" '
        f'fill="#2e7d32" opacity="0.06"/>'
    )
    parts.append(
        f'<text x="{x_of(0.97):.1f}" y="{y_of(0.96):.1f}" font-size="11" '
        f'fill="#2e7d32" text-anchor="end">informative and stable</text>'
    )

    parts.append(
        f'<rect x="{LEFT}" y="{TOP}" width="{PLOT_W}" height="{PLOT_H}" '
        f'fill="none" stroke="#333" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{LEFT + PLOT_W / 2:.1f}" y="{HEIGHT - 24}" font-size="13" '
        f'fill="#222" text-anchor="middle">information = response rate to '
        f'substantive edits</text>'
    )
    parts.append(
        f'<text x="20" y="{TOP + PLOT_H / 2:.1f}" font-size="13" fill="#222" '
        f'text-anchor="middle" transform="rotate(-90 20 {TOP + PLOT_H / 2:.1f})">'
        f'stability = invariance to null renames</text>'
    )
    parts.append(
        f'<text x="{LEFT}" y="{TOP - 16}" font-size="14" fill="#111" '
        f'font-weight="600">C1 projection trade-off</text>'
    )

    for name, item in sorted(projections.items()):
        information = item.get("information")
        stability = item.get("stability")
        if information is None or stability is None:
            continue
        cx, cy = x_of(information), y_of(stability)
        chosen = name == selected
        # Wilson intervals as error bars: several projections differ by less
        # than their own uncertainty and the figure should not hide that.
        info_ci = item.get("information_ci95")
        stab_ci = item.get("stability_ci95")
        if info_ci:
            parts.append(
                f'<line x1="{x_of(info_ci[0]):.1f}" y1="{cy:.1f}" '
                f'x2="{x_of(info_ci[1]):.1f}" y2="{cy:.1f}" '
                f'stroke="#999" stroke-width="1.4"/>'
            )
        if stab_ci:
            parts.append(
                f'<line x1="{cx:.1f}" y1="{y_of(stab_ci[0]):.1f}" '
                f'x2="{cx:.1f}" y2="{y_of(stab_ci[1]):.1f}" '
                f'stroke="#999" stroke-width="1.4"/>'
            )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{7 if chosen else 5.5}" '
            f'fill="{"#1565c0" if chosen else "#e0e0e0"}" '
            f'stroke="{"#0d47a1" if chosen else "#666"}" stroke-width="1.5"/>'
        )
        label = name if not chosen else f"{name} (selected)"
        anchor = "end" if information > 0.75 else "start"
        offset = -11 if anchor == "end" else 11
        parts.append(
            f'<text x="{cx + offset:.1f}" y="{cy - 10:.1f}" font-size="11.5" '
            f'fill="#111" text-anchor="{anchor}">{label}</text>'
        )
        parts.append(
            f'<text x="{cx + offset:.1f}" y="{cy + 3:.1f}" font-size="10" '
            f'fill="#666" text-anchor="{anchor}">'
            f'info {information:.2f} / stab {stability:.2f}</text>'
        )

    parts.append("</svg>")
    output = results / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(parts), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
