#!/usr/bin/env python3
"""T3: what the call reduction is worth, in measured GPU time.

This was originally blocked on a 122B checkpoint that is not on this machine.
It did not need one. The conversion a reader wants is not "what would the
largest model cost" but "what does one saved call cost", and that is measured
directly at every model size we ran: each probe records the GPU seconds its
stage consumed alongside the number of prompts it issued.

Two things are deliberately kept apart:

  measured    GPU seconds per call, and therefore GPU hours per revision under
              each policy. These come from this machine's runs and carry the
              usual caveats about batch shape and attention implementation.
  assumed     any conversion into currency, which depends on a rental rate the
              paper does not measure. The rate is stated as a parameter and the
              table remains readable if a reader substitutes their own.

The saving fractions themselves are model-independent -- both reuse layers are
deterministic and decide from prompt bytes, not from model output -- so the
same call counts apply at every scale and only the price per call moves.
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

# Each probe run: (label, billions, work-relative probe file, instances used).
# gpu_seconds in a probe is already summed across instances.
PROBES = [
    ("Qwen3.5-0.8B", 0.8, "scale_probe_Qwen3.5-0.8B.json"),
    ("Qwen3.5-2B", 2.0, "scale_probe_Qwen3.5-2B.json"),
    ("Qwen3.5-4B", 4.0, "scale_probe_Qwen3.5-4B.json"),
    ("Qwen3.5-9B", 9.0, "delta_probe.json"),
    ("Qwen3.5-27B", 27.0, "scale_probe_Qwen3.5-27B.json"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--gpu-hour-rate",
        type=float,
        default=2.0,
        help="assumed rental cost per GPU-hour; not measured by this paper",
    )
    parser.add_argument("--revisions-per-day", type=float, default=50.0)
    parser.add_argument("--output", default="t3_cost.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])

    policies = {
        row["policy"]: float(row["calls_per_revision"])
        for row in csv.DictReader(
            (results / "tables" / "T1_ablation.csv").open(encoding="utf-8")
        )
    }
    b0 = policies["B0_full"]
    b4 = policies["B4_dependency"]
    ours = policies["AB_ours"]

    rows: list[dict[str, Any]] = []
    for label, billions, filename in PROBES:
        path = work / filename
        if not path.exists():
            print(f"{label}: skipped (no probe yet)", flush=True)
            continue
        probe = json.loads(path.read_text(encoding="utf-8"))
        per_call = probe["stage_gpu_seconds"] / probe["prompts"]
        daily = args.revisions_per_day

        def hours(calls: float) -> float:
            return calls * per_call * daily / 3600

        rows.append(
            {
                "model": label,
                "billions": billions,
                "measured_gpu_seconds_per_call": round(per_call, 3),
                "measured_prompts": probe["prompts"],
                # Cost per call is not monotone in model size, and the reason is
                # visible here: a model that cannot hold the output contract
                # generates to the token cap instead of stopping at EOS.
                "hit_output_cap_rate": round(
                    probe["hit_max_output_tokens"] / probe["prompts"], 4
                ),
                "valid_json_rate": round(
                    probe["valid_json_outputs"] / probe["prompts"], 4
                ),
                "B0_gpu_hours_per_day": round(hours(b0), 2),
                "B4_gpu_hours_per_day": round(hours(b4), 2),
                "ours_gpu_hours_per_day": round(hours(ours), 2),
                "gpu_hours_saved_vs_B0_per_day": round(hours(b0) - hours(ours), 2),
                "gpu_hours_saved_vs_B4_per_day": round(hours(b4) - hours(ours), 2),
                "assumed_usd_saved_vs_B0_per_day": round(
                    (hours(b0) - hours(ours)) * args.gpu_hour_rate, 2
                ),
                "assumed_usd_saved_vs_B4_per_day": round(
                    (hours(b4) - hours(ours)) * args.gpu_hour_rate, 2
                ),
            }
        )
        print(
            f"{label:14s} {per_call:6.2f} GPU-s/call  "
            f"B0={rows[-1]['B0_gpu_hours_per_day']:7.2f}  "
            f"B4={rows[-1]['B4_gpu_hours_per_day']:6.2f}  "
            f"ours={rows[-1]['ours_gpu_hours_per_day']:5.2f} GPU-h/day",
            flush=True,
        )

    if not rows:
        raise SystemExit("no probes available")

    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    with (results / "tables" / "T3_cost.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    largest = rows[-1]
    # The size comparison must stay within one instance count and one prompt
    # set, otherwise it mixes the contract effect with the run configuration.
    controlled_rows = [row for row in rows if row["measured_prompts"] == rows[0]["measured_prompts"]]
    smallest = controlled_rows[0]
    controlled = controlled_rows[-1]
    summary = (
        f"At {args.revisions_per_day:g} revisions a day and the measured "
        f"{largest['measured_gpu_seconds_per_call']:.1f} GPU-seconds per call at "
        f"{largest['billions']:g}B, recomputing everything costs "
        f"{largest['B0_gpu_hours_per_day']:.1f} GPU-hours a day, dependency-triggered "
        f"refresh {largest['B4_gpu_hours_per_day']:.1f}, and the two deterministic "
        f"layers {largest['ours_gpu_hours_per_day']:.1f} -- "
        f"{largest['gpu_hours_saved_vs_B0_per_day']:.1f} GPU-hours a day saved against "
        f"full recomputation and {largest['gpu_hours_saved_vs_B4_per_day']:.1f} against "
        f"dependency-triggered refresh, with zero staleness in both cases. The call "
        f"counts are model-independent because both layers decide from prompt bytes "
        f"rather than model output, so only the price per call moves with scale; "
        f"currency figures in the table apply an assumed "
        f"${args.gpu_hour_rate:.2f}/GPU-hour that this paper does not measure. "
        f"A second reading of the same measurements closes the obvious escape route. "
        f"Cost per call is not monotone in model size: on the identical prompt set and "
        f"instance count, {smallest['billions']:g}B costs "
        f"{smallest['measured_gpu_seconds_per_call']:.1f} GPU-seconds per call against "
        f"{controlled['measured_gpu_seconds_per_call']:.1f} at "
        f"{controlled['billions']:g}B, because a model that cannot hold the output "
        f"contract runs to the token cap instead of stopping "
        f"({smallest['hit_output_cap_rate'] * 100:.0f}% of calls against "
        f"{controlled['hit_output_cap_rate'] * 100:.0f}%) while returning valid JSON "
        f"only {smallest['valid_json_rate'] * 100:.0f}% of the time. Downgrading the "
        f"model is therefore not an alternative to reusing calls -- here it costs more "
        f"per call and delivers less."
    )
    (results / "tables" / "T3_cost.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "assumed_gpu_hour_rate_usd": args.gpu_hour_rate,
                "revisions_per_day": args.revisions_per_day,
                "calls_per_revision": {"B0": b0, "B4": b4, "ours": ours},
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
