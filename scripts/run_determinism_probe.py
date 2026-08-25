#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402
from svm.determinism import OutputTracker, aggregate_trackers  # noqa: E402


def build_inputs(count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    services = [
        "frontend",
        "checkoutservice",
        "paymentservice",
        "cartservice",
        "productcatalogservice",
        "shippingservice",
        "orders",
        "catalogue",
        "ts-order-service",
        "ts-route-service",
    ]
    templates = [
        ("INFO", "health check passed", "healthy"),
        ("INFO", "request completed status=200", "healthy"),
        ("WARN", "retrying downstream request attempt={n}", "degraded"),
        ("ERROR", "upstream timeout after {latency}ms", "fault"),
        ("ERROR", "connection refused to dependency", "fault"),
        ("WARN", "queue depth={value} above soft threshold", "degraded"),
        ("INFO", "cache hit key=item-{n}", "healthy"),
        ("ERROR", "HTTP 500 returned for operation", "fault"),
    ]
    inputs = []
    for index in range(count):
        service = services[index % len(services)]
        window = 1_700_000_000 + index * 30
        lines = []
        expected_signal = CounterLike()
        for offset in range(8):
            level, template, signal = templates[
                (index * 3 + offset + rng.randrange(len(templates)))
                % len(templates)
            ]
            latency = 40 + rng.randrange(1960)
            value = rng.randrange(5, 500)
            rendered = template.format(n=index + offset, latency=latency, value=value)
            lines.append(
                f"{window + offset:010d} service={service} level={level} "
                f"latency_ms={latency} message={rendered}"
            )
            expected_signal.add(signal)
        prompt = (
            "You are a deterministic AIOps log triage operator. "
            "Inspect the fixed 30-second window below. Return exactly one compact "
            "JSON object with keys service, status, dominant_signal, and evidence_count. "
            "status must be one of healthy, degraded, or fault. Do not add prose.\n"
            f"window_id={index:03d}\n" + "\n".join(lines)
        )
        inputs.append(
            {
                "input_id": f"log-window-{index:03d}",
                "service": service,
                "window_start_epoch_s": window,
                "construction_signal_counts": expected_signal.counts,
                "user_prompt": prompt,
            }
        )
    return inputs


class CounterLike:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def add(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 2 inputs x 2 repeats without changing the configured full probe.",
    )
    parser.add_argument(
        "--diagnostic-repeats",
        type=int,
        help="Run all configured inputs for fewer repeats and write a tagged diagnostic.",
    )
    parser.add_argument("--diagnostic-tag")
    parser.add_argument("--diagnostic-batch-size", type=int)
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    probe = config["determinism"]
    model = config["models"]["expensive_operator"]

    configured_inputs = int(probe["num_inputs"])
    configured_repeats = int(probe["repeats"])
    configured_batch = int(probe["batch_size"])
    if configured_inputs != configured_batch:
        raise ValueError(
            "The phase-0 probe requires num_inputs == batch_size so every repeat "
            "uses the identical request batch size."
        )
    if args.smoke and args.diagnostic_repeats:
        raise ValueError("--smoke and --diagnostic-repeats are mutually exclusive")
    if args.diagnostic_repeats:
        if args.diagnostic_repeats < 2:
            raise ValueError("--diagnostic-repeats must be at least 2")
        if not args.diagnostic_tag or not re.fullmatch(
            r"[A-Za-z0-9_-]+", args.diagnostic_tag
        ):
            raise ValueError("--diagnostic-tag must contain only letters, digits, _ or -")
    if args.diagnostic_batch_size and not args.diagnostic_repeats:
        raise ValueError("--diagnostic-batch-size requires --diagnostic-repeats")
    num_inputs = 2 if args.smoke else configured_inputs
    repeats = (
        2
        if args.smoke
        else args.diagnostic_repeats
        if args.diagnostic_repeats
        else configured_repeats
    )
    request_batch_size = (
        num_inputs
        if args.smoke
        else args.diagnostic_batch_size
        if args.diagnostic_batch_size
        else configured_batch
    )
    if num_inputs % request_batch_size != 0:
        raise ValueError("request batch size must divide num_inputs exactly")
    output_stem = (
        "determinism_smoke"
        if args.smoke
        else f"determinism_diagnostic_{args.diagnostic_tag}"
        if args.diagnostic_repeats
        else "determinism"
    )

    os.environ["CUDA_VISIBLE_DEVICES"] = str(probe["gpu_device"])
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["VLLM_BATCH_INVARIANT"] = (
        "1" if bool(probe["batch_invariant"]) else "0"
    )
    os.environ["VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE"] = (
        "1" if bool(probe["fla_packed_recurrent_decode"]) else "0"
    )

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    inputs = build_inputs(num_inputs, int(probe["seed"]))
    work_dir = Path(config["paths"]["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    input_output = work_dir / f"{output_stem}_inputs.json"
    input_output.write_text(
        json.dumps(inputs, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    engine_args = {
        "model": model["path"],
        "runner": "generate",
        "tensor_parallel_size": int(probe["tensor_parallel_size"]),
        "dtype": probe["dtype"],
        "seed": int(probe["seed"]),
        "gpu_memory_utilization": float(probe["gpu_memory_utilization"]),
        "enforce_eager": bool(probe["enforce_eager"]),
        "trust_remote_code": bool(probe["trust_remote_code"]),
        "max_model_len": int(probe["max_model_len"]),
        "max_num_seqs": int(probe["max_num_seqs"]),
        "max_num_batched_tokens": int(probe["max_num_batched_tokens"]),
        "enable_prefix_caching": bool(probe["enable_prefix_caching"]),
        "attention_config": {"backend": probe["attention_backend"]},
        "async_scheduling": bool(probe["async_scheduling"]),
        "disable_log_stats": False,
    }
    started = time.perf_counter()
    llm = LLM(**engine_args)
    load_seconds = time.perf_counter() - started

    tokenizer = llm.get_tokenizer()
    rendered_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": item["user_prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(probe["enable_thinking"]),
        )
        for item in inputs
    ]
    for item, rendered in zip(inputs, rendered_prompts, strict=True):
        item["rendered_prompt_sha256"] = hashlib.sha256(
            rendered.encode("utf-8")
        ).hexdigest()
    input_output.write_text(
        json.dumps(inputs, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    sampling_args = {
        "temperature": float(probe["temperature"]),
        "top_p": float(probe["top_p"]),
        "seed": int(probe["seed"]),
        "max_tokens": int(probe["max_tokens"]),
    }
    sampling = SamplingParams(**sampling_args)
    trackers = [OutputTracker() for _ in range(num_inputs)]
    pass_seconds = []
    completion_tokens = 0
    prompt_tokens = 0
    for repeat_index in range(repeats):
        pass_started = time.perf_counter()
        outputs = []
        for start in range(0, num_inputs, request_batch_size):
            batch_outputs = llm.generate(
                rendered_prompts[start : start + request_batch_size],
                sampling_params=sampling,
                use_tqdm=False,
            )
            if len(batch_outputs) != request_batch_size:
                raise RuntimeError(
                    f"Expected {request_batch_size} outputs, "
                    f"got {len(batch_outputs)}"
                )
            outputs.extend(batch_outputs)
        elapsed = time.perf_counter() - pass_started
        pass_seconds.append(elapsed)
        if len(outputs) != num_inputs:
            raise RuntimeError(
                f"Expected {num_inputs} outputs, got {len(outputs)}"
            )
        for tracker, request_output in zip(trackers, outputs, strict=True):
            candidate = request_output.outputs[0]
            token_ids = list(candidate.token_ids)
            tracker.observe(candidate.text, token_ids, repeat_index)
            completion_tokens += len(token_ids)
            prompt_tokens += len(request_output.prompt_token_ids or [])
        if repeat_index in {0, repeats - 1} or (repeat_index + 1) % 10 == 0:
            print(
                json.dumps(
                    {
                        "repeat_completed": repeat_index + 1,
                        "repeats": repeats,
                        "pass_seconds": round(elapsed, 3),
                    }
                ),
                flush=True,
            )

    aggregate = aggregate_trackers(trackers)
    result = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": (
            "smoke"
            if args.smoke
            else "diagnostic"
            if args.diagnostic_repeats
            else "full"
        ),
        "config_path": str(config_path),
        "cache_bypassed": True,
        "cache_bypass_reason": (
            "Repeated physical inference is the treatment; a response-cache hit "
            "would invalidate the determinism measurement."
        ),
        "model": model,
        "backend": {
            "name": "vllm",
            "version": vllm.__version__,
            "python": sys.executable,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_device_name": torch.cuda.get_device_name(0),
            "cuda_device_capability": list(torch.cuda.get_device_capability(0)),
            "engine_args": engine_args,
            "sampling_args": sampling_args,
            "enable_thinking": bool(probe["enable_thinking"]),
            "batch_invariant": bool(probe["batch_invariant"]),
            "fla_packed_recurrent_decode": bool(
                probe["fla_packed_recurrent_decode"]
            ),
            "cuda_graph_mode": "eager" if probe["enforce_eager"] else "CUDA graph",
        },
        "design": {
            "configured_num_inputs": configured_inputs,
            "configured_repeats": configured_repeats,
            "diagnostic_tag": args.diagnostic_tag,
            "num_inputs": num_inputs,
            "repeats": repeats,
            "request_batch_size": request_batch_size,
            "total_physical_generations": num_inputs * repeats,
            "input_kind": "synthetic representative microservice log windows",
            "input_file": str(input_output),
        },
        "aggregate": aggregate,
        "timing": {
            "model_load_seconds": load_seconds,
            "generation_total_seconds": sum(pass_seconds),
            "generation_pass_seconds": pass_seconds,
        },
        "tokens": {
            "prompt_tokens_across_all_repeats": prompt_tokens,
            "completion_tokens_across_all_repeats": completion_tokens,
        },
        "inputs": [
            {
                "input_id": item["input_id"],
                **tracker.summary(),
            }
            for item, tracker in zip(inputs, trackers, strict=True)
        ],
        "host": {
            "hostname": platform.node(),
            "python": platform.python_version(),
        },
    }
    output = work_dir / f"{output_stem}_results.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
