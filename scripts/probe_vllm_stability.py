#!/usr/bin/env python3
"""A one-sided test of the scale trend, on a served endpoint we do not control.

The controlled scale curve runs Qwen3.5 in BF16 under Transformers with a
pinned batch shape, and reaches 9B. Extending it to 27B on the same numeric
path is not currently possible here, so this measures a 27B-class model that
differs from that path in three known ways: a newer generation (3.8 rather than
3.5), FP8 rather than BF16, and vLLM rather than Transformers.

Those confounds make the result useless as a point *on* the curve, but they do
not make it useless, because they have known directions. A newer generation
should help or be neutral; FP8 should hurt slightly. So:

  stability near the predicted 0.83   consistent with the trend continuing, but
                                      confounded -- corroborating at best
  stability near or below 9B's 0.68   strong evidence the trend has flattened,
                                      because a newer generation at three times
                                      the parameters failed to improve on it

The test can therefore falsify "stability keeps climbing with scale" but cannot
confirm it, and that is stated rather than glossed.

Requests are issued strictly serially. Concurrency on this endpoint perturbs
outputs by itself (see probe_vllm_composition.py: byte identity falls to ~21%
with a single concurrent neighbour), which would contaminate a measurement
whose whole point is whether a null input change moves the artifact.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from analyze_projections import project  # noqa: E402
from probe_vllm_composition import wilson  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.pipeline import is_valid_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    # Endpoint and credential come from the environment: a served endpoint is
    # site-specific and a key must not live in source.
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY", ""))
    parser.add_argument("--model", default="Qwen3.8-27B-FP8")
    parser.add_argument("--events", default="scale_sweep_events_Qwen3.5-27B.json")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--output", default="vllm_stability.json")
    args = parser.parse_args()
    if not args.base_url:
        raise SystemExit("set LLM_BASE_URL (and LLM_API_KEY) or pass --base-url")

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    by_id = {item["request_id"]: item["request"] for item in payload["requests"]}
    events = [item for item in payload["events"] if item["kind"] == "null_rename"][
        : args.pairs
    ]

    cache: dict[str, dict[str, Any]] = {}

    def call(request_id: str) -> dict[str, Any]:
        if request_id in cache:
            return cache[request_id]
        body = json.dumps(
            {
                "model": args.model,
                "messages": by_id[request_id]["messages"],
                "temperature": 0,
                "top_p": 1,
                "seed": 0,
                "max_tokens": args.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode()
        http = urllib.request.Request(
            f"{args.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {args.api_key}",
            },
        )
        with urllib.request.urlopen(http, timeout=600) as response:
            out = json.loads(response.read())
        choice = out["choices"][0]
        item = {
            "text": choice["message"].get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": out["usage"]["completion_tokens"],
        }
        cache[request_id] = item
        return item

    stable = comparable = invalid = 0
    calls = 0
    hit_cap = 0
    started = time.perf_counter()
    for index, event in enumerate(events):
        before = call(event["before_request_id"])
        after = call(event["after_request_id"])
        calls += 2
        hit_cap += sum(
            1 for side in (before, after) if side["finish_reason"] == "length"
        )
        if not (is_valid_json(before["text"]) and is_valid_json(after["text"])):
            invalid += 1
            continue
        left = project("P5_static_deps", before["text"])
        right = project("P5_static_deps", after["text"])
        if left is None or right is None:
            continue
        comparable += 1
        stable += left == right
        if (index + 1) % 20 == 0:
            elapsed = time.perf_counter() - started
            rate = (index + 1) / elapsed
            print(
                f"  {index + 1}/{len(events)} pairs  "
                f"stability={stable / max(1, comparable):.3f} "
                f"(n={comparable})  ~{(len(events) - index - 1) / rate / 60:.0f} min left",
                flush=True,
            )

    valid_rate = 1 - invalid / max(1, len(events))
    stability = stable / comparable if comparable else None
    interval = wilson(stable, comparable)
    # The controlled curve, for the comparison this is being run to make.
    reference = {"9B_measured": 0.679, "27B_predicted_from_fit": 0.828}

    verdict = (
        "falsifies the trend"
        if stability is not None and interval and interval[1] < reference["27B_predicted_from_fit"]
        else "consistent with the trend (corroborating only, confounded)"
    )
    summary = (
        f"{args.model} on a served vLLM endpoint, requests issued strictly serially, "
        f"{comparable} comparable null-perturbation pairs of the {len(events)} attempted: "
        f"decision stability {stability:.3f} (95% CI {interval[0]:.3f}-{interval[1]:.3f}), "
        f"pair-level valid JSON {valid_rate * 100:.1f}%. The controlled Qwen3.5 BF16 curve "
        f"measures {reference['9B_measured']:.3f} at 9B and its log-linear fit predicts "
        f"{reference['27B_predicted_from_fit']:.3f} at 27B. This point differs from that "
        f"curve in generation, quantization and serving stack, so it cannot join it; the "
        f"confounds do have known signs, though -- a newer generation should help and FP8 "
        f"should hurt slightly -- which makes the test one-sided. Verdict: {verdict}."
    )
    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    (results / "tables" / "F15_served_27b.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": args.model,
                "endpoint": args.base_url,
                "issued_serially": True,
                "pairs_attempted": len(events),
                "pairs_comparable": comparable,
                "stable": stable,
                "stability": stability,
                "stability_ci95": interval,
                "excluded_invalid_json_pairs": invalid,
                "pair_valid_json_rate": round(valid_rate, 6),
                "hit_output_cap_calls": hit_cap,
                "calls": calls,
                "unique_prompts": len(cache),
                "wall_seconds": round(time.perf_counter() - started, 1),
                "reference_controlled_curve": reference,
                "confounds": ["generation 3.5->3.8", "BF16->FP8", "Transformers->vLLM"],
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
