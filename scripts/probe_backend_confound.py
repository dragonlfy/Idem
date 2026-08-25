#!/usr/bin/env python3
"""How much of the served 27B point is scale, and how much is the serving stack?

The served 27B measurement (0.834) differs from the controlled curve in three
ways at once: generation, quantization and inference backend. Two of those
cannot be isolated on this machine -- there is no small Qwen3.6/3.8 checkpoint
locally, and no small FP8 one. The backend, however, can be isolated exactly:
run the *same* Qwen3.5-9B on the *same* null-perturbation pairs, strictly
serially, changing only Transformers-with-pinned-batch-shape for vLLM.

Transformers measured 0.679 at 9B. Whatever this run reports, the difference is
attributable to the backend alone, and it bounds how much of the served point's
0.834 can be credited to scale rather than to running on vLLM.

Requests go one at a time so that vLLM's continuous batching cannot contribute;
that effect is measured separately and is large (see probe_vllm_composition.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-path", default="/storage/models/Qwen/Qwen3.5-9B")
    parser.add_argument("--model-id", default="Qwen3.5-9B")
    parser.add_argument("--device", default="0")
    parser.add_argument("--events", default="scale_sweep_events_Qwen3.5-27B.json")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--reference-stability", type=float, default=0.679)
    parser.add_argument("--output", default="backend_confound.json")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device

    from analyze_projections import project
    from probe_vllm_composition import wilson
    from svm.config import load_config
    from svm.pipeline import is_valid_json
    from vllm import LLM, SamplingParams

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    results = Path(config["paths"]["results_dir"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    by_id = {item["request_id"]: item["request"] for item in payload["requests"]}
    events = [item for item in payload["events"] if item["kind"] == "null_rename"][
        : args.pairs
    ]

    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=32768,
        enforce_eager=True,
        seed=0,
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    tokenizer = llm.get_tokenizer()

    cache: dict[str, str] = {}

    def call(request_id: str) -> str:
        if request_id in cache:
            return cache[request_id]
        text = tokenizer.apply_chat_template(
            by_id[request_id]["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # One prompt per generate call: batching is what the composition probe
        # measures, and it must not leak into this one.
        out = llm.generate([text], sampling, use_tqdm=False)
        cache[request_id] = out[0].outputs[0].text
        return cache[request_id]

    stable = comparable = invalid = 0
    started = time.perf_counter()
    for index, event in enumerate(events):
        before = call(event["before_request_id"])
        after = call(event["after_request_id"])
        if not (is_valid_json(before) and is_valid_json(after)):
            invalid += 1
            continue
        left = project("P5_static_deps", before)
        right = project("P5_static_deps", after)
        if left is None or right is None:
            continue
        comparable += 1
        stable += left == right
        if (index + 1) % 25 == 0:
            elapsed = time.perf_counter() - started
            print(
                f"  {index + 1}/{len(events)} pairs  "
                f"stability={stable / max(1, comparable):.3f} (n={comparable})  "
                f"~{(len(events) - index - 1) / ((index + 1) / elapsed) / 60:.0f} min left",
                flush=True,
            )

    stability = stable / comparable if comparable else None
    interval = wilson(stable, comparable)
    delta = stability - args.reference_stability if stability is not None else None
    summary = (
        f"Same model ({args.model_id}), same {comparable} comparable null pairs, same "
        f"serial issue pattern, backend swapped from Transformers with a pinned batch "
        f"shape to vLLM: decision stability {stability:.3f} "
        f"(95% CI {interval[0]:.3f}-{interval[1]:.3f}) against {args.reference_stability:.3f} "
        f"measured under Transformers, a difference of {delta:+.3f}. The served 27B-class "
        f"point reports 0.834; subtracting this backend effect leaves "
        f"{0.834 - delta:.3f} as the part not attributable to the inference stack, against "
        f"{args.reference_stability:.3f} at 9B. Generation and quantization remain "
        f"confounded there and are not isolated by this run."
    )
    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    (results / "tables" / "F15_backend_confound.txt").write_text(
        summary + "\n", encoding="utf-8"
    )
    (work / args.output).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": args.model_id,
                "backend": "vLLM",
                "reference_backend": "Transformers, pinned batch shape",
                "reference_stability": args.reference_stability,
                "pairs_comparable": comparable,
                "stable": stable,
                "stability": stability,
                "stability_ci95": interval,
                "backend_delta": delta,
                "excluded_invalid_json_pairs": invalid,
                "wall_seconds": round(time.perf_counter() - started, 1),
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
