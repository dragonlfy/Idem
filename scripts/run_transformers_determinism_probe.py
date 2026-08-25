#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_determinism_probe import build_inputs  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.determinism import OutputTracker, aggregate_trackers  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--diagnostic-repeats", type=int)
    parser.add_argument("--diagnostic-tag")
    parser.add_argument("--gpu-device")
    parser.add_argument(
        "--diagnostic-input-ids",
        help="Comma-separated numeric suffixes, for example 61,71,181.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, config_path = load_config(args.config)
    probe = config["determinism"]
    backend_config = probe["transformers"]
    model_config = config["models"]["expensive_operator"]

    if args.smoke and args.diagnostic_repeats:
        raise ValueError("--smoke and --diagnostic-repeats are mutually exclusive")
    if args.diagnostic_repeats and not args.diagnostic_tag:
        raise ValueError("--diagnostic-tag is required for diagnostic mode")
    if args.diagnostic_input_ids and not args.diagnostic_repeats:
        raise ValueError("--diagnostic-input-ids requires --diagnostic-repeats")

    selected_gpu = args.gpu_device if args.gpu_device is not None else probe["gpu_device"]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_gpu)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(probe["seed"])

    import torch
    import transformers
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen35_impl
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    dp_config = config["inference"]["data_parallel"]
    cpu_threads = int(dp_config["cpu_threads_per_instance"])
    interop_threads = int(dp_config["interop_threads_per_instance"])
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(interop_threads)
    torch.manual_seed(int(probe["seed"]))
    torch.cuda.manual_seed_all(int(probe["seed"]))
    torch.use_deterministic_algorithms(
        bool(backend_config["deterministic_algorithms"]), warn_only=False
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if bool(backend_config["disable_tf32"]):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    if bool(backend_config["force_pure_torch_gdn"]):
        # The installed FLA/Triton GDN kernels were empirically non-unanimous on
        # this Blackwell GPU. Patch module-level dispatch before model creation so
        # every GDN/causal-convolution/RMSNorm instance uses Transformers' own
        # PyTorch fallback, which participates in deterministic-algorithm checks.
        qwen35_impl.causal_conv1d_fn = None
        qwen35_impl.causal_conv1d_update = None
        qwen35_impl.chunk_gated_delta_rule = None
        qwen35_impl.fused_recurrent_gated_delta_rule = None
        qwen35_impl.FusedRMSNormGated = None
        qwen35_impl.is_fast_path_available = False

    all_inputs = build_inputs(int(probe["num_inputs"]), int(probe["seed"]))
    if args.smoke:
        inputs = all_inputs[:2]
        repeats = 2
        output_stem = "determinism_transformers_smoke"
    elif args.diagnostic_repeats:
        repeats = int(args.diagnostic_repeats)
        if repeats < 2:
            raise ValueError("--diagnostic-repeats must be at least 2")
        if args.diagnostic_input_ids:
            selected = {
                int(value.strip())
                for value in args.diagnostic_input_ids.split(",")
                if value.strip()
            }
            inputs = [
                item
                for index, item in enumerate(all_inputs)
                if index in selected
            ]
            if len(inputs) != len(selected):
                raise ValueError("One or more diagnostic input IDs are out of range")
        else:
            inputs = all_inputs
        output_stem = f"determinism_transformers_diagnostic_{args.diagnostic_tag}"
    else:
        inputs = all_inputs
        repeats = int(probe["repeats"])
        output_stem = "determinism"

    tokenizer = AutoTokenizer.from_pretrained(
        model_config["path"], trust_remote_code=bool(probe["trust_remote_code"])
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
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

    work_dir = Path(config["paths"]["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    input_output = work_dir / f"{output_stem}_inputs.json"
    input_output.write_text(
        json.dumps(inputs, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    encoded = tokenizer(
        rendered_prompts,
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    )
    device = torch.device("cuda:0")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    load_started = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        model_config["path"],
        dtype=getattr(torch, str(probe["dtype"])),
        attn_implementation=backend_config["attention_implementation"],
        trust_remote_code=bool(probe["trust_remote_code"]),
    ).eval().to(device)
    load_seconds = time.perf_counter() - load_started

    trackers = [OutputTracker() for _ in inputs]
    pass_seconds: list[float] = []
    prompt_tokens = int(encoded["attention_mask"].sum().item())
    completion_tokens = 0
    prompt_width = int(encoded["input_ids"].shape[1])
    generation_args = {
        "do_sample": False,
        "max_new_tokens": int(probe["max_tokens"]),
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.inference_mode():
        for repeat_index in range(repeats):
            started = time.perf_counter()
            generated = model.generate(**encoded, **generation_args)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            pass_seconds.append(elapsed)
            new_tokens = generated[:, prompt_width:].detach().cpu()
            for tracker, token_row in zip(trackers, new_tokens, strict=True):
                token_ids = token_row.tolist()
                if tokenizer.pad_token_id in token_ids:
                    token_ids = token_ids[: token_ids.index(tokenizer.pad_token_id)]
                text = tokenizer.decode(token_ids, skip_special_tokens=True)
                tracker.observe(text, token_ids, repeat_index)
                completion_tokens += len(token_ids)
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

    result = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "smoke" if args.smoke else "diagnostic" if args.diagnostic_repeats else "full",
        "config_path": str(config_path),
        "cache_bypassed": True,
        "cache_bypass_reason": "Repeated physical inference is the treatment; cache hits would invalidate it.",
        "model": model_config,
        "backend": {
            "name": "transformers",
            "version": transformers.__version__,
            "python": sys.executable,
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_device_name": torch.cuda.get_device_name(0),
            "physical_gpu_id": str(selected_gpu),
            "cuda_device_capability": list(torch.cuda.get_device_capability(0)),
            "dtype": str(probe["dtype"]),
            "attention_implementation": backend_config["attention_implementation"],
            "deterministic_algorithms": bool(backend_config["deterministic_algorithms"]),
            "force_pure_torch_gdn": bool(backend_config["force_pure_torch_gdn"]),
            "disable_tf32": bool(backend_config["disable_tf32"]),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "generation_args": generation_args,
            "enable_thinking": bool(probe["enable_thinking"]),
            "cpu_threads": cpu_threads,
            "interop_threads": interop_threads,
        },
        "design": {
            "configured_num_inputs": int(probe["num_inputs"]),
            "configured_repeats": int(probe["repeats"]),
            "diagnostic_tag": args.diagnostic_tag,
            "num_inputs": len(inputs),
            "repeats": repeats,
            "request_batch_size": len(inputs),
            "total_physical_generations": len(inputs) * repeats,
            "input_kind": "synthetic representative microservice log windows",
            "input_file": str(input_output),
        },
        "aggregate": aggregate_trackers(trackers),
        "timing": {
            "model_load_seconds": load_seconds,
            "generation_total_seconds": sum(pass_seconds),
            "generation_pass_seconds": pass_seconds,
        },
        "tokens": {
            "prompt_tokens_across_all_repeats": prompt_tokens * repeats,
            "completion_tokens_across_all_repeats": completion_tokens,
        },
        "inputs": [
            {"input_id": item["input_id"], **tracker.summary()}
            for item, tracker in zip(inputs, trackers, strict=True)
        ],
        "host": {"hostname": platform.node(), "python": platform.python_version()},
    }
    output = work_dir / f"{output_stem}_results.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
