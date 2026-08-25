#!/usr/bin/env python3
"""Is our own Transformers path batch-invariant, or did the inflation test miss?

The inflation measurement returned identical call counts under both batch-shape
policies, which has two very different explanations: either batching never
perturbed an output, or it perturbed nothing that propagated. This settles it by
comparing outputs directly -- the same prompts issued one per batch and issued
together -- on the local stack with the determinism discipline in force
(eager attention, deterministic algorithms, TF32 off).
"""
from __future__ import annotations
import argparse, json, multiprocessing, sys
from copy import deepcopy
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from probe_vllm_composition import wilson  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.local_dp import LocalDataParallelRunner  # noqa: E402


def run(cfg, regime, requests, max_tokens, max_input):
    c = deepcopy(cfg)
    c["inference"]["data_parallel"]["batch_shape_policy"] = regime
    ctx = multiprocessing.get_context("spawn")
    r = LocalDataParallelRunner(c, ctx)
    r.start()
    try:
        out = r.infer(requests, max_new_tokens=max_tokens, max_input_tokens=max_input)
        return {o["request_id"]: o["output_text"] for o in out["outputs"]}
    finally:
        r.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--events", default="scale_sweep_events_Qwen3.5-27B.json")
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--max-output-tokens", type=int, default=384)
    ap.add_argument("--output", default="local_batch_invariance.json")
    args = ap.parse_args()

    cfg, _ = load_config(args.config)
    work = Path(cfg["paths"]["work_dir"]); results = Path(cfg["paths"]["results_dir"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    requests = [i["request"] for i in payload["requests"][: args.prompts]]
    max_input = int(cfg["phase0_5"]["ops_lite_prompt_probe"]["max_input_tokens"])

    pinned = run(cfg, "per_request", requests, args.max_output_tokens, max_input)
    batched = run(cfg, "dynamic", requests, args.max_output_tokens, max_input)
    shared = sorted(set(pinned) & set(batched))
    same = sum(pinned[k] == batched[k] for k in shared)

    summary = (
        f"On the local Transformers path with deterministic algorithms enabled, eager "
        f"attention and TF32 disabled, the same {len(shared)} prompts issued one per "
        f"batch and issued together agree byte for byte on {same} of {len(shared)} "
        f"(95% CI {wilson(same, len(shared))}). "
        + ("Batch invariance therefore already holds on this path, and the cost of (R) "
           "is a property of the serving stack rather than of reuse."
           if same == len(shared) else
           "Batch composition perturbs this path too, so the inflation measurement "
           "reflects propagation rather than the absence of perturbation.")
    )
    results.joinpath("tables").mkdir(parents=True, exist_ok=True)
    (results / "tables" / "T14_local_batch_invariance.txt").write_text(summary + "\n", encoding="utf-8")
    (work / args.output).write_text(json.dumps(
        {"schema_version": 1, "pairs": len(shared), "identical": same,
         "ci95": wilson(same, len(shared)), "summary": summary},
        ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
