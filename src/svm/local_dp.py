from __future__ import annotations

import hashlib
import os
import queue
import time
import traceback
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any

from svm.cache import ExecutionFingerprint
from svm.inference import InstanceUnavailableError, RoutingPolicy, route_requests
from svm.revisions import backend_version, model_revision, tokenizer_revision

# Filler used to pad a batch out to its declared row count. Constant so that a
# padded batch has the same shape and the same filler content regardless of
# which real requests landed in it.
BATCH_ROW_FILLER = "<|svm-batch-padding-row|>"


class NonCacheableExecutionError(RuntimeError):
    """Raised when a run under a dynamic batch shape is asked for a cache key.

    Under ``dynamic`` batching the executed batch shape depends on which
    requests happened to arrive together, so the execution fingerprint is not
    reproducible and any entry written under it would be a silent lie.
    """


def _worker_main(
    device: str,
    config: dict[str, Any],
    request_queue: Any,
    response_queue: Any,
) -> None:
    try:
        dp = config["inference"]["data_parallel"]
        probe = config["determinism"]
        backend = probe["transformers"]
        threads = str(dp["cpu_threads_per_instance"])
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": device,
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "PYTHONHASHSEED": str(probe["seed"]),
                "OMP_NUM_THREADS": threads,
                "MKL_NUM_THREADS": threads,
                "OPENBLAS_NUM_THREADS": threads,
                "NUMEXPR_NUM_THREADS": threads,
            }
        )
        import torch
        import transformers
        import transformers.models.qwen3_5.modeling_qwen3_5 as qwen35_impl
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        torch.set_num_threads(int(dp["cpu_threads_per_instance"]))
        torch.set_num_interop_threads(int(dp["interop_threads_per_instance"]))
        torch.manual_seed(int(probe["seed"]))
        torch.cuda.manual_seed_all(int(probe["seed"]))
        torch.use_deterministic_algorithms(
            bool(backend["deterministic_algorithms"]), warn_only=False
        )
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        if bool(backend["disable_tf32"]):
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if bool(backend["force_pure_torch_gdn"]):
            qwen35_impl.causal_conv1d_fn = None
            qwen35_impl.causal_conv1d_update = None
            qwen35_impl.chunk_gated_delta_rule = None
            qwen35_impl.fused_recurrent_gated_delta_rule = None
            qwen35_impl.FusedRMSNormGated = None
            qwen35_impl.is_fast_path_available = False

        model_config = config["models"]["expensive_operator"]
        loaded = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            model_config["path"], trust_remote_code=bool(probe["trust_remote_code"])
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        # A worker normally owns exactly one device. A model whose weights do
        # not fit on one card may be given several ("0,1"), in which case the
        # layers are split across them. This is layer placement, not tensor
        # parallelism: every operator still runs whole on one device with the
        # same kernels, and the only extra work is an exact copy of the hidden
        # state at each boundary, so the numeric path is unchanged.
        shard_count = len(device.split(","))
        cuda_device = torch.device("cuda:0")
        load_kwargs: dict[str, Any] = {
            "dtype": getattr(torch, str(probe["dtype"])),
            "attn_implementation": backend["attention_implementation"],
            "trust_remote_code": bool(probe["trust_remote_code"]),
        }
        if shard_count > 1:
            load_kwargs["device_map"] = "auto"
            # Left to itself the placement fills the first card with weights and
            # leaves nothing for the KV cache and the eager attention buffer,
            # which is allocated on whichever card holds the layer.
            reserve = int(dp.get("shard_reserve_gib", 10)) * 1024**3
            load_kwargs["max_memory"] = {
                shard: max(
                    torch.cuda.mem_get_info(shard)[0] - reserve, 1024**3
                )
                for shard in range(shard_count)
            }
        model = AutoModelForImageTextToText.from_pretrained(
            model_config["path"], **load_kwargs
        ).eval()
        if shard_count == 1:
            model = model.to(cuda_device)
        else:
            # Inputs belong wherever the embedding landed, not necessarily cuda:0.
            cuda_device = model.get_input_embeddings().weight.device
        load_seconds = time.perf_counter() - loaded
        response_queue.put(
            {
                "type": "ready",
                "device": device,
                "metadata": {
                    "device_name": torch.cuda.get_device_name(0),
                    "device_capability": list(torch.cuda.get_device_capability(0)),
                    "shard_devices": shard_count,
                    "load_seconds": load_seconds,
                    "transformers_version": transformers.__version__,
                    "torch_version": torch.__version__,
                },
            }
        )

        while True:
            command = request_queue.get()
            if command is None:
                break
            command_id = command["command_id"]
            requests = command["requests"]
            max_new_tokens = int(command["max_new_tokens"])
            max_input_tokens = int(command["max_input_tokens"])
            batch_rows = command["batch_rows"]
            sequence_width = command["sequence_width"]
            try:
                # Prompts arrive already rendered by the parent: the chat
                # template, the token count that chose the routing class, and
                # the prompt hash that keys the cache must all be computed
                # before dispatch, never per worker.
                rendered = [request["rendered_prompt"] for request in requests]
                padded_rendered = list(rendered)
                if batch_rows is not None:
                    if len(padded_rendered) > int(batch_rows):
                        raise ValueError(
                            f"Batch of {len(padded_rendered)} exceeds declared "
                            f"batch_rows={batch_rows}"
                        )
                    padded_rendered += [BATCH_ROW_FILLER] * (
                        int(batch_rows) - len(padded_rendered)
                    )
                if sequence_width is None:
                    encoded = tokenizer(
                        padded_rendered,
                        padding=True,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                else:
                    # truncation stays off: silently trimming a prompt would
                    # change what was answered while leaving the cache key that
                    # of the full prompt.
                    lengths = [
                        len(ids)
                        for ids in tokenizer(
                            padded_rendered, padding=False, add_special_tokens=False
                        )["input_ids"]
                    ]
                    if max(lengths) > int(sequence_width):
                        raise ValueError(
                            f"Prompt of {max(lengths)} tokens exceeds declared "
                            f"sequence_width={sequence_width}; raise "
                            f"fixed_sequence_width or route this layer elsewhere"
                        )
                    encoded = tokenizer(
                        padded_rendered,
                        padding="max_length",
                        max_length=int(sequence_width),
                        truncation=False,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                input_token_counts = encoded["attention_mask"].sum(dim=1).tolist()
                real_token_counts = input_token_counts[: len(rendered)]
                if max(real_token_counts) > max_input_tokens:
                    raise ValueError(
                        f"Input exceeds {max_input_tokens} tokens: {max(real_token_counts)}"
                    )
                encoded = {key: value.to(cuda_device) for key, value in encoded.items()}
                prompt_width = int(encoded["input_ids"].shape[1])
                executed_batch_rows = int(encoded["input_ids"].shape[0])
                started = time.perf_counter()
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        do_sample=False,
                        max_new_tokens=max_new_tokens,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    for shard in range(shard_count):
                        torch.cuda.synchronize(shard)
                elapsed = time.perf_counter() - started
                new_tokens = generated[:, prompt_width:].detach().cpu()
                outputs = []
                for request, prompt, input_count, token_row in zip(
                    requests,
                    rendered,
                    real_token_counts,
                    new_tokens[: len(rendered)],
                    strict=True,
                ):
                    token_ids = token_row.tolist()
                    if tokenizer.pad_token_id in token_ids:
                        token_ids = token_ids[: token_ids.index(tokenizer.pad_token_id)]
                    outputs.append(
                        {
                            "request_id": request["request_id"],
                            "layer": request["layer"],
                            "physical_gpu_id": device,
                            "rendered_prompt_sha256": hashlib.sha256(
                                prompt.encode("utf-8")
                            ).hexdigest(),
                            "input_characters": len(prompt),
                            "input_tokens": int(input_count),
                            "output_tokens": len(token_ids),
                            "hit_max_output_tokens": len(token_ids) >= max_new_tokens,
                            "output_text": tokenizer.decode(
                                token_ids, skip_special_tokens=True
                            ),
                            "output_token_ids": token_ids,
                        }
                    )
                response_queue.put(
                    {
                        "type": "result",
                        "device": device,
                        "command_id": command_id,
                        "batch_size": len(requests),
                        "executed_batch_rows": executed_batch_rows,
                        "executed_sequence_width": prompt_width,
                        "batch_wall_seconds": elapsed,
                        "outputs": outputs,
                    }
                )
            except Exception:
                response_queue.put(
                    {
                        "type": "error",
                        "device": device,
                        "command_id": command_id,
                        "traceback": traceback.format_exc(),
                    }
                )
    except Exception:
        response_queue.put(
            {"type": "fatal", "device": device, "traceback": traceback.format_exc()}
        )


class LocalDataParallelRunner:
    """Eight local model instances addressed by a constant-modulus fixed route."""

    def __init__(self, config: dict[str, Any], context: BaseContext):
        self.config = config
        self.context = context
        self.dp = config["inference"]["data_parallel"]
        self.devices = [str(value) for value in self.dp["devices"]]
        self.policy = RoutingPolicy.from_config(config)
        self.batch_shape_policy = str(self.dp["batch_shape_policy"])
        if self.batch_shape_policy not in {"per_request", "fixed", "dynamic"}:
            raise ValueError(f"Unknown batch_shape_policy: {self.batch_shape_policy}")
        # Rows are declared per bucket. Eager attention materializes an
        # (rows x heads x width x width) float32 buffer, so a row count that is
        # safe at 512 tokens is an out-of-memory crash at 4096. Making rows a
        # function of the bucket keeps the shape declared and reproducible
        # while bounding that buffer.
        self.fixed_rows_by_bucket = {
            int(width): int(rows)
            for width, rows in self.dp["fixed_batch_rows_by_bucket"].items()
        }
        self.sequence_buckets = sorted(self.fixed_rows_by_bucket)
        self.fixed_sequence_width = self.sequence_buckets[-1]
        self.fixed_batch_rows = max(self.fixed_rows_by_bucket.values())
        self.response_queue = context.Queue()
        self.request_queues: dict[str, Any] = {}
        self.processes: dict[str, Any] = {}
        self.worker_metadata: dict[str, dict[str, Any]] = {}
        self.command_counter = 0
        self._tokenizer: Any = None
        self._model_revision: str | None = None
        self._tokenizer_revision: str | None = None
        self._backend_version: str | None = None

    # ---------------------------------------------------------------- shapes

    @property
    def cache_eligible(self) -> bool:
        return self.batch_shape_policy != "dynamic"

    def batch_shape(self) -> tuple[int | None, int | None]:
        """Declared (rows, sequence width) for every dispatched batch.

        ``per_request`` executes one sequence at a time padded to its own
        length, which is the only shape independent of what else was scheduled.
        ``fixed`` pads every batch to a declared rectangle, choosing the width
        from a fixed bucket ladder. ``dynamic`` lets the shape follow the
        arriving requests and is therefore not cacheable.
        """
        if self.batch_shape_policy == "per_request":
            return 1, None
        if self.batch_shape_policy == "fixed":
            return self.fixed_batch_rows, self.fixed_sequence_width
        return None, None

    def bucket_for(self, input_tokens: int) -> int:
        """Smallest declared bucket that fits, so padding waste stays bounded.

        A single global width would pad a 300-token module prompt out to the
        6K-token worst case. The ladder is a configuration constant, so the
        chosen width is still a pure function of the prompt.
        """
        for width in self.sequence_buckets:
            if input_tokens <= width:
                return width
        raise ValueError(
            f"Prompt of {input_tokens} tokens exceeds the largest declared "
            f"sequence bucket {self.sequence_buckets[-1]}"
        )

    def rows_for(self, bucket: int) -> int:
        """Declared row count for a bucket, a pure function of the bucket."""
        return self.fixed_rows_by_bucket[bucket]

    def declared_batch_size(self) -> int:
        rows, _ = self.batch_shape()
        if rows is None:
            raise NonCacheableExecutionError(
                "batch_shape_policy='dynamic' has no declared batch size; "
                "responses from this run must not be cached"
            )
        return rows

    def execution_fingerprint(
        self, instance_id: str, sequence_width: int = 0
    ) -> ExecutionFingerprint:
        if not self.cache_eligible:
            raise NonCacheableExecutionError(
                "batch_shape_policy='dynamic' cannot produce a reproducible "
                "execution fingerprint"
            )
        if self._backend_version is None:
            raise RuntimeError("execution_fingerprint requires a started runner")
        return ExecutionFingerprint(
            fixed_instance_count=self.policy.default_class.fixed_instance_count,
            instance_id=instance_id,
            backend_version=self._backend_version,
            batch_size=self.declared_batch_size(),
            sequence_width=int(sequence_width),
            tokenizer_revision=str(self._tokenizer_revision),
            model_revision=str(self._model_revision),
        )

    # ----------------------------------------------------------- lifecycle

    def start(self, timeout_seconds: float = 1200.0) -> None:
        model_path = self.config["models"]["expensive_operator"]["path"]
        self._model_revision = model_revision(model_path)
        self._tokenizer_revision = tokenizer_revision(model_path)
        for device in self.devices:
            request_queue = self.context.Queue()
            process = self.context.Process(
                target=_worker_main,
                args=(device, self.config, request_queue, self.response_queue),
                daemon=False,
            )
            process.start()
            self.request_queues[device] = request_queue
            self.processes[device] = process
        deadline = time.monotonic() + timeout_seconds
        while len(self.worker_metadata) < len(self.devices):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for data-parallel workers")
            try:
                message = self.response_queue.get(timeout=min(remaining, 5.0))
            except queue.Empty:
                failed = {
                    device: process.exitcode
                    for device, process in self.processes.items()
                    if process.exitcode not in (None, 0)
                }
                if failed:
                    raise RuntimeError(f"Workers exited during load: {failed}")
                continue
            if message["type"] == "ready":
                self.worker_metadata[message["device"]] = message["metadata"]
            else:
                raise RuntimeError(f"Worker failed during load: {message}")
        self._backend_version = self._compute_backend_version()

    def _compute_backend_version(self) -> str:
        any_worker = next(iter(self.worker_metadata.values()))
        determinism = self.config["determinism"]
        rows, width = self.batch_shape()
        return backend_version(
            packages={
                "transformers": any_worker["transformers_version"],
                "torch": any_worker["torch_version"],
            },
            determinism_flags={
                "attention_implementation": determinism["transformers"][
                    "attention_implementation"
                ],
                "deterministic_algorithms": determinism["transformers"][
                    "deterministic_algorithms"
                ],
                "force_pure_torch_gdn": determinism["transformers"][
                    "force_pure_torch_gdn"
                ],
                "disable_tf32": determinism["transformers"]["disable_tf32"],
                "dtype": determinism["dtype"],
                "batch_shape_policy": self.batch_shape_policy,
                # The padded sequence width changes reduction order exactly as
                # the row count does, so it is fingerprinted alongside it.
                "batch_rows": rows,
                "sequence_buckets": self.sequence_buckets,
                "rows_by_bucket": self.fixed_rows_by_bucket,
                "routing_version": self.policy.version,
            },
        )

    def _ensure_tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            model_config = self.config["models"]["expensive_operator"]
            tokenizer = AutoTokenizer.from_pretrained(
                model_config["path"],
                trust_remote_code=bool(self.config["determinism"]["trust_remote_code"]),
            )
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            self._tokenizer = tokenizer
        return self._tokenizer

    # ------------------------------------------------------------- routing

    def render(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Render and token-count in the parent so routing is decidable offline.

        The routing class depends on the token count, and the cache key depends
        on the rendered bytes. Both are therefore computed here, once, before
        any request reaches a GPU.
        """
        tokenizer = self._ensure_tokenizer()
        enable_thinking = bool(self.config["determinism"]["enable_thinking"])
        rendered = [
            tokenizer.apply_chat_template(
                request["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            for request in requests
        ]
        encoded = tokenizer(rendered, padding=False, add_special_tokens=False)
        prepared = []
        for request, prompt, ids in zip(
            requests, rendered, encoded["input_ids"], strict=True
        ):
            item = dict(request)
            item["rendered_prompt"] = prompt
            item["rendered_prompt_sha256"] = hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest()
            item["input_tokens"] = len(ids)
            prepared.append(item)
        return prepared

    def available_instances(self) -> list[str]:
        return [
            device
            for device, process in self.processes.items()
            if device in self.worker_metadata and process.is_alive()
        ]

    def _chunk(self, shard: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Split a shard into declared-shape batches.

        Under ``fixed`` the shard is first grouped by sequence bucket, so every
        batch is a rectangle whose width is the bucket rather than the longest
        prompt that happened to arrive.
        """
        rows, _ = self.batch_shape()
        if rows is None:
            return [shard]
        if self.batch_shape_policy != "fixed":
            return [shard[index : index + rows] for index in range(0, len(shard), rows)]
        by_bucket: dict[int, list[dict[str, Any]]] = {}
        for request in shard:
            by_bucket.setdefault(
                self.bucket_for(int(request["input_tokens"])), []
            ).append(request)
        chunks: list[list[dict[str, Any]]] = []
        for bucket in sorted(by_bucket):
            group = by_bucket[bucket]
            bucket_rows = self.rows_for(bucket)
            chunks.extend(
                group[index : index + bucket_rows]
                for index in range(0, len(group), bucket_rows)
            )
        return chunks

    # ------------------------------------------------------------ inference

    def infer(
        self,
        requests: list[dict[str, Any]],
        *,
        max_new_tokens: int,
        max_input_tokens: int,
        progress_every: int = 0,
    ) -> dict[str, Any]:
        if not requests:
            raise ValueError("requests must be non-empty")
        prepared = self.render(requests)
        shards, decisions = route_requests(
            prepared,
            self.policy,
            available_instances=self.available_instances(),
            id_key="request_id",
            token_key="input_tokens",
        )
        rows, width = self.batch_shape()
        if width is not None:
            # The parent already knows every token count, so an over-long
            # prompt is caught here by name rather than as a ragged-tensor
            # error inside a worker.
            oversized = [
                (item["request_id"], item["input_tokens"])
                for item in prepared
                if item["input_tokens"] > width
            ]
            if oversized:
                raise ValueError(
                    f"{len(oversized)} request(s) exceed the largest sequence "
                    f"bucket {width}; largest is {max(oversized, key=lambda x: x[1])}"
                )
        stage_started = time.perf_counter()
        dispatched = 0
        widths_by_request: dict[str, int] = {}
        rows_by_request: dict[str, int] = {}
        for device, shard in shards.items():
            for chunk in self._chunk(shard):
                if not chunk:
                    continue
                # Each fixed-shape batch is padded to its own bucket, so the
                # width travels with the batch rather than being global.
                if self.batch_shape_policy == "fixed":
                    chunk_width = self.bucket_for(
                        max(int(item["input_tokens"]) for item in chunk)
                    )
                    chunk_rows = self.rows_for(chunk_width)
                else:
                    chunk_width, chunk_rows = width, rows
                for item in chunk:
                    widths_by_request[item["request_id"]] = int(chunk_width or 0)
                    rows_by_request[item["request_id"]] = int(chunk_rows or 0)
                self.command_counter += 1
                self.request_queues[device].put(
                    {
                        "command_id": f"command-{self.command_counter:06d}",
                        "requests": chunk,
                        "max_new_tokens": max_new_tokens,
                        "max_input_tokens": max_input_tokens,
                        "batch_rows": chunk_rows,
                        "sequence_width": chunk_width,
                    }
                )
                dispatched += 1
        batches = []
        # A worker that raises reports itself on the queue, but one killed by
        # the OS (host OOM, or the CUDA driver tearing the process down) sends
        # nothing at all, and the parent would then sit on this queue until the
        # timeout with no indication of what happened. Poll instead, and treat
        # a dead worker as an immediate failure carrying its exit code.
        deadline = time.monotonic() + 1800
        while len(batches) < dispatched:
            try:
                message = self.response_queue.get(timeout=5.0)
            except queue.Empty:
                for device, process in self.processes.items():
                    if not process.is_alive():
                        raise RuntimeError(
                            f"Worker on device {device} died without reporting "
                            f"(exitcode={process.exitcode}); most likely killed "
                            f"by the OS rather than raising. "
                            f"{len(batches)}/{dispatched} batches had returned."
                        )
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"No worker response for 1800s; "
                        f"{len(batches)}/{dispatched} batches returned"
                    )
                continue
            if message["type"] != "result":
                raise RuntimeError(f"Worker inference failed: {message}")
            batches.append(message)
            deadline = time.monotonic() + 1800
            if progress_every and len(batches) % progress_every == 0:
                done = sum(len(item["outputs"]) for item in batches)
                rate = done / max(1e-6, time.perf_counter() - stage_started)
                remaining = (len(prepared) - done) / rate if rate else 0.0
                print(
                    f"    [infer] {done}/{len(prepared)} prompts "
                    f"({rate * 60:.1f}/min, ~{remaining / 60:.0f} min left)",
                    flush=True,
                )
        stage_wall = time.perf_counter() - stage_started
        by_id = {
            output["request_id"]: output
            for batch in batches
            for output in batch["outputs"]
        }
        ordered = []
        for request in prepared:
            output = dict(by_id[request["request_id"]])
            decision = decisions[request["request_id"]]
            output["routing_class"] = decision.routing_class
            output["fixed_instance_count"] = decision.fixed_instance_count
            output["routed_instance_id"] = decision.instance_id
            output["padded_sequence_width"] = widths_by_request.get(
                request["request_id"], 0
            )
            output["executed_batch_rows_declared"] = rows_by_request.get(
                request["request_id"], 0
            )
            ordered.append(output)
        return {
            "outputs": ordered,
            "batches": sorted(batches, key=lambda item: int(item["device"])),
            "stage_wall_seconds": stage_wall,
            "stage_gpu_seconds": sum(batch["batch_wall_seconds"] for batch in batches),
            "active_instances": len(shards),
            "dispatched_batches": dispatched,
            "batch_shape_policy": self.batch_shape_policy,
            "declared_batch_rows": rows,
            "declared_sequence_width": width,
            "sequence_buckets": self.sequence_buckets,
            "cache_eligible": self.cache_eligible,
            "routing": {
                request_id: {
                    "routing_class": decision.routing_class,
                    "fixed_instance_count": decision.fixed_instance_count,
                    "instance_index": decision.instance_index,
                    "instance_id": decision.instance_id,
                }
                for request_id, decision in decisions.items()
            },
        }

    def close(self) -> None:
        for device in self.devices:
            if device in self.request_queues:
                self.request_queues[device].put(None)
        for process in self.processes.values():
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)

    def __enter__(self) -> "LocalDataParallelRunner":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "BATCH_ROW_FILLER",
    "InstanceUnavailableError",
    "LocalDataParallelRunner",
    "NonCacheableExecutionError",
]
