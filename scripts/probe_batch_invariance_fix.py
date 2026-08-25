#!/usr/bin/env python3
"""Does the batch-invariant kernel path restore reuse soundness, and what does it cost?

Batch-dependent nondeterminism in LLM serving is a known phenomenon, and vLLM
ships a remedy behind ``VLLM_BATCH_INVARIANT=1``. Its documentation states that
enabling it "may impact performance" but gives no number, and says nothing about
what the guarantee is worth to a system that reuses artifacts. Both are exactly
what a caching layer needs to decide whether to turn it on.

For one condition (invariant on or off) this measures:

  soundness   the same prompts issued alone, then issued together in one batch.
              If the batch-invariant path works, the two agree byte for byte.
  cost        wall-clock throughput of the batched run, so the guarantee can be
              priced against the throughput it gives up.

The environment variable is read by vLLM at import time, so each condition runs
as its own process and the caller compares the two result files.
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
    parser.add_argument("--device", default="0")
    parser.add_argument("--events", default="scale_sweep_events_Qwen3.5-27B.json")
    parser.add_argument("--prompts", type=int, default=48)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--batch-invariant", action="store_true")
    # The invariant kernels are only wired into some attention backends,
    # so the backend has to be named rather than left to auto-selection.
    parser.add_argument("--attention-backend", default="")
    # Explicit so both conditions can be run under identical engine
    # settings; otherwise the comparison mixes the flag with the
    # compilation mode.
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    # Must be set before vLLM is imported: the flag selects kernels at load.
    if args.batch_invariant:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    else:
        os.environ.pop("VLLM_BATCH_INVARIANT", None)
    if args.attention_backend:
        os.environ["VLLM_ATTENTION_BACKEND"] = args.attention_backend

    from analyze_projections import project
    from probe_vllm_composition import wilson
    from svm.config import load_config
    from vllm import LLM, SamplingParams

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    requests = [item["request"] for item in payload["requests"][: args.prompts]]

    # This vLLM takes the backend as an engine argument, not an environment
    # variable; the invariant path refuses to start without one it supports.
    extra = {"attention_backend": args.attention_backend} if args.attention_backend else {}
    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=32768,
        enforce_eager=bool(args.enforce_eager),
        seed=0,
        **extra,
    )
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=args.max_tokens)
    tokenizer = llm.get_tokenizer()
    texts = [
        tokenizer.apply_chat_template(
            request["messages"], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        for request in requests
    ]

    # Alone: one prompt per generate call, so nothing shares the batch.
    started = time.perf_counter()
    alone = [llm.generate([text], sampling, use_tqdm=False)[0].outputs[0].text
             for text in texts]
    alone_seconds = time.perf_counter() - started

    # Together: one call, all prompts, batched by the engine.
    started = time.perf_counter()
    batched_out = llm.generate(texts, sampling, use_tqdm=False)
    batched_seconds = time.perf_counter() - started
    batched = [item.outputs[0].text for item in batched_out]

    identical = sum(a == b for a, b in zip(alone, batched))
    decision_same = decision_comparable = 0
    for a, b in zip(alone, batched):
        pa, pb = project("P5_static_deps", a), project("P5_static_deps", b)
        if pa is None or pb is None:
            continue
        decision_comparable += 1
        decision_same += pa == pb

    report = {
        "schema_version": 1,
        "batch_invariant": bool(args.batch_invariant),
        "prompts": len(texts),
        "text_identical": identical,
        "text_identical_rate": round(identical / len(texts), 6),
        "text_ci95": wilson(identical, len(texts)),
        "decision_comparable": decision_comparable,
        "decision_identical": decision_same,
        "decision_identical_rate": (
            round(decision_same / decision_comparable, 6) if decision_comparable else None
        ),
        "alone_seconds": round(alone_seconds, 2),
        "batched_seconds": round(batched_seconds, 2),
        "batched_prompts_per_second": round(len(texts) / batched_seconds, 4),
        "speedup_of_batching": round(alone_seconds / batched_seconds, 3),
    }
    (work / args.output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"batch_invariant={args.batch_invariant} "
        f"identical={identical}/{len(texts)} "
        f"decision={decision_same}/{decision_comparable} "
        f"batched={batched_seconds:.1f}s ({report['batched_prompts_per_second']:.2f} prompt/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
