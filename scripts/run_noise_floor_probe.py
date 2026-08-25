#!/usr/bin/env python3
"""Phase 0.7.5: the measurement noise floor, at usable sample sizes.

Three controls, all under the ``fixed`` batch shape:

a. **composition invariance** (>=300 pairs) — same request, different batch
   neighbours. This is the precondition for exact reuse and is now a standing
   regression, not a 16-pair spot check.
b. **cross-instance reproducibility** (>=200 pairs per layer) — same prompt,
   different GPU. This is the floor beneath every semantic-delta number in the
   paper: nothing measured below it is signal.
c. **same-instance repeat** — same prompt, same GPU, same shape. If this is not
   1.0 the pipeline is not deterministic at all and every delta is suspect.

Control (c) is what makes 0.7.1 interpretable: it separates "the artifact moved
because the input moved" from "the artifact moves anyway".
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.inference import pair_stable_request_id  # noqa: E402
from svm.local_dp import LocalDataParallelRunner  # noqa: E402
from svm.ops_prompts import build_l1_requests  # noqa: E402
from svm.pipeline import is_valid_json  # noqa: E402

sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from analyze_projections import project  # noqa: E402


def clone(request: dict[str, Any], request_id: str) -> dict[str, Any]:
    item = dict(request)
    item["request_id"] = request_id
    return item


def by_id(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {output["request_id"]: output for output in result["outputs"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sources", default="ops_sweep_sources.json")
    # The noise floor has to be measured on the same distribution as the
    # results that sit on top of it. Code is the primary workload, so it is
    # the default; the ops arm is kept because the case study cites it.
    parser.add_argument("--source-kind", choices=("code", "ops"), default="code")
    parser.add_argument("--code-events", default="delta_events.json")
    parser.add_argument("--code-max-output-tokens", type=int, default=384)
    parser.add_argument("--composition-pairs", type=int, default=320)
    parser.add_argument("--cross-instance-pairs", type=int, default=208)
    parser.add_argument("--repeat-pairs", type=int, default=120)
    parser.add_argument("--output", default="noise_floor_probe.json")
    args = parser.parse_args()

    config, config_path = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    probe_config = config["phase0_5"]["ops_lite_prompt_probe"]
    max_input = int(probe_config["max_input_tokens"])
    max_tokens = int(probe_config["max_output_tokens"]["L1"])
    instances = int(config["inference"]["data_parallel"]["fixed_instance_count"])

    base_requests: list[dict[str, Any]] = []
    seen: set[str] = set()
    if args.source_kind == "code":
        payload = json.loads((work / args.code_events).read_text(encoding="utf-8"))
        max_tokens = int(args.code_max_output_tokens)
        for item in payload["requests"]:
            key = item["request_id"]
            if key in seen:
                continue
            seen.add(key)
            base_requests.append(item["request"])
    else:
        payload = json.loads((work / args.sources).read_text(encoding="utf-8"))
        windows = [
            window
            for condition in payload["conditions"]
            if condition["segment"] == "abnormal" and condition["precision"] == "full"
            for window in condition["windows"]
        ]
        for source in windows:
            for request in build_l1_requests(source, "v2"):
                key = request["request_id"]
                if key in seen:
                    continue
                seen.add(key)
                base_requests.append(request)

    context = multiprocessing.get_context("spawn")
    runner = LocalDataParallelRunner(config, context)
    report: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        runner.start()

        # (a) composition invariance: run set A alone, then A plus padding
        # requests that change who shares each batch.
        common = base_requests[: int(args.composition_pairs)]
        extra = base_requests[
            int(args.composition_pairs) : int(args.composition_pairs) + 64
        ]
        run_a = runner.infer(
            [clone(item, f"comp-a:{item['request_id']}") for item in common],
            max_new_tokens=max_tokens,
            max_input_tokens=max_input,
        )
        run_b = runner.infer(
            [clone(item, f"comp-a:{item['request_id']}") for item in common]
            + [clone(item, f"comp-b:{item['request_id']}") for item in extra],
            max_new_tokens=max_tokens,
            max_input_tokens=max_input,
        )
        left, right = by_id(run_a), by_id(run_b)
        shared = sorted(set(left) & set(right))
        identical = sum(
            left[key]["output_token_ids"] == right[key]["output_token_ids"]
            for key in shared
        )
        report["composition_invariance"] = {
            "pairs": len(shared),
            "token_identical": identical,
            "rate": round(identical / len(shared), 6) if shared else None,
            "run_a_requests": len(common),
            "run_b_requests": len(common) + len(extra),
        }
        print(f"composition invariance {identical}/{len(shared)}", flush=True)

        # (b) cross-instance: the same prompt forced onto two different
        # instances by choosing request ids that hash there.
        cross = base_requests[: int(args.cross_instance_pairs)]
        primary, secondary = [], []
        for index, item in enumerate(cross):
            first = index % instances
            second = (first + 1) % instances
            primary.append(
                clone(
                    item,
                    pair_stable_request_id(f"xi-a:{item['request_id']}", first, instances),
                )
            )
            secondary.append(
                clone(
                    item,
                    pair_stable_request_id(f"xi-b:{item['request_id']}", second, instances),
                )
            )
        run_primary = runner.infer(
            primary, max_new_tokens=max_tokens, max_input_tokens=max_input
        )
        run_secondary = runner.infer(
            secondary, max_new_tokens=max_tokens, max_input_tokens=max_input
        )
        first_out, second_out = by_id(run_primary), by_id(run_secondary)
        pairs = []
        for left_request, right_request in zip(primary, secondary):
            a = first_out[left_request["request_id"]]
            b = second_out[right_request["request_id"]]
            if a["rendered_prompt_sha256"] != b["rendered_prompt_sha256"]:
                continue
            # Text-level disagreement is the wrong headline on its own: what a
            # caller acts on is the decision projection, and two texts that
            # differ may project to the same decision. Record both so the paper
            # can say whether instance identity must be in the cache key
            # because decisions move, or only because bytes move.
            left_decision = project("P5_static_deps", a["output_text"])
            right_decision = project("P5_static_deps", b["output_text"])
            pairs.append(
                {
                    "same_instance": a["routed_instance_id"] == b["routed_instance_id"],
                    "token_identical": a["output_token_ids"] == b["output_token_ids"],
                    "text_identical": a["output_text"] == b["output_text"],
                    "both_valid_json": is_valid_json(a["output_text"])
                    and is_valid_json(b["output_text"]),
                    "decision_comparable": left_decision is not None
                    and right_decision is not None,
                    "decision_identical": left_decision is not None
                    and left_decision == right_decision,
                }
            )
        different = [item for item in pairs if not item["same_instance"]]
        decidable = [item for item in different if item["decision_comparable"]]
        report["cross_instance_reproducibility"] = {
            "pairs": len(different),
            "token_identical": sum(item["token_identical"] for item in different),
            "rate": (
                round(
                    sum(item["token_identical"] for item in different) / len(different),
                    6,
                )
                if different
                else None
            ),
            "text_identical_rate": (
                round(
                    sum(item["text_identical"] for item in different) / len(different), 6
                )
                if different
                else None
            ),
            "accidentally_same_instance": len(pairs) - len(different),
            "decision_comparable_pairs": len(decidable),
            "decision_identical": sum(item["decision_identical"] for item in decidable),
            "decision_agreement_rate": (
                round(
                    sum(item["decision_identical"] for item in decidable)
                    / len(decidable),
                    6,
                )
                if decidable
                else None
            ),
        }
        print(
            f"cross-instance {report['cross_instance_reproducibility']['token_identical']}"
            f"/{len(different)}",
            flush=True,
        )

        # (c) same prompt, same instance, run twice.
        repeat = base_requests[: int(args.repeat_pairs)]
        first_ids, second_ids = [], []
        for index, item in enumerate(repeat):
            target = index % instances
            first_ids.append(
                clone(
                    item,
                    pair_stable_request_id(f"rep-a:{item['request_id']}", target, instances),
                )
            )
            second_ids.append(
                clone(
                    item,
                    pair_stable_request_id(f"rep-b:{item['request_id']}", target, instances),
                )
            )
        run_one = runner.infer(
            first_ids, max_new_tokens=max_tokens, max_input_tokens=max_input
        )
        run_two = runner.infer(
            second_ids, max_new_tokens=max_tokens, max_input_tokens=max_input
        )
        one, two = by_id(run_one), by_id(run_two)
        identical = 0
        counted = 0
        for left_request, right_request in zip(first_ids, second_ids):
            a = one[left_request["request_id"]]
            b = two[right_request["request_id"]]
            if a["routed_instance_id"] != b["routed_instance_id"]:
                continue
            counted += 1
            identical += a["output_token_ids"] == b["output_token_ids"]
        report["same_instance_repeat"] = {
            "pairs": counted,
            "token_identical": identical,
            "rate": round(identical / counted, 6) if counted else None,
        }
        print(f"same-instance repeat {identical}/{counted}", flush=True)
    finally:
        runner.close()

    out = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "backend": {
            "batch_shape_policy": runner.batch_shape_policy,
            "sequence_buckets": runner.sequence_buckets,
            "rows_by_bucket": runner.fixed_rows_by_bucket,
        },
        "wall_seconds": time.perf_counter() - started,
        **report,
    }
    output = work / args.output
    output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(output)


if __name__ == "__main__":
    main()
