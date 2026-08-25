from __future__ import annotations

import multiprocessing

import pytest

from svm.local_dp import LocalDataParallelRunner, NonCacheableExecutionError


def make_config(**dp_overrides) -> dict:
    dp = {
        "devices": [str(index) for index in range(8)],
        "instances": 8,
        "fixed_instance_count": 8,
        "routing": "sha256_request_id_mod_fixed_instance_count",
        "routing_version": "0.6.1",
        "on_instance_unavailable": "fail",
        "cpu_threads_per_instance": 8,
        "interop_threads_per_instance": 1,
        "long_context_threshold_tokens": 8192,
        "long_context_devices": ["4", "5", "6", "7"],
        "long_context_fixed_instance_count": 4,
        "batch_shape_policy": "per_request",
        "fixed_batch_rows_by_bucket": {512: 8, 1024: 4, 2048: 2, 4096: 1, 8192: 1},
    }
    dp.update(dp_overrides)
    return {
        "inference": {"data_parallel": dp},
        "models": {"expensive_operator": {"id": "m", "path": "/nonexistent"}},
        "determinism": {"trust_remote_code": False, "enable_thinking": False},
    }


def runner(**dp_overrides) -> LocalDataParallelRunner:
    return LocalDataParallelRunner(
        make_config(**dp_overrides), multiprocessing.get_context("spawn")
    )


def test_per_request_shape_is_composition_independent() -> None:
    instance = runner(batch_shape_policy="per_request")
    assert instance.batch_shape() == (1, None)
    assert instance.cache_eligible
    assert instance.declared_batch_size() == 1


def test_fixed_shape_declares_a_full_rectangle() -> None:
    instance = runner(batch_shape_policy="fixed")
    assert instance.batch_shape() == (8, 8192)
    assert instance.cache_eligible
    assert instance.declared_batch_size() == 8


def test_bucket_is_the_smallest_declared_width_that_fits() -> None:
    """Padding waste is bounded by the ladder, not by the worst-case prompt."""
    instance = runner(batch_shape_policy="fixed")
    assert instance.bucket_for(1) == 512
    assert instance.bucket_for(512) == 512
    assert instance.bucket_for(513) == 1024
    assert instance.bucket_for(8192) == 8192


def test_prompt_above_the_largest_bucket_is_refused() -> None:
    instance = runner(batch_shape_policy="fixed")
    with pytest.raises(ValueError, match="exceeds the largest declared"):
        instance.bucket_for(8193)


def test_fixed_batches_never_mix_sequence_buckets() -> None:
    """A batch is a rectangle; mixing buckets would reintroduce a ragged width.

    Grouping by bucket also keeps a short prompt from being padded out to the
    longest prompt that happened to share its shard.
    """
    instance = runner(batch_shape_policy="fixed")
    shard = [
        {"request_id": f"r{index}", "input_tokens": tokens}
        for index, tokens in enumerate([100, 3000, 200, 5000, 300, 3500])
    ]
    chunks = instance._chunk(shard)
    for chunk in chunks:
        buckets = {instance.bucket_for(item["input_tokens"]) for item in chunk}
        assert len(buckets) == 1
    assert sorted(item["request_id"] for chunk in chunks for item in chunk) == sorted(
        item["request_id"] for item in shard
    )


def test_dynamic_batching_refuses_to_produce_a_cache_key() -> None:
    """Dynamic shapes are runnable but must never write cache entries.

    Under dynamic batching the executed batch shape depends on which requests
    happened to arrive together, so the same prompt can be served from two
    different numeric regimes under one key.
    """
    instance = runner(batch_shape_policy="dynamic")
    assert not instance.cache_eligible
    with pytest.raises(NonCacheableExecutionError):
        instance.declared_batch_size()
    with pytest.raises(NonCacheableExecutionError):
        instance.execution_fingerprint("0")


def test_chunking_never_exceeds_declared_rows() -> None:
    instance = runner(batch_shape_policy="fixed")
    shard = [
        {"request_id": f"r{index}", "input_tokens": 100} for index in range(19)
    ]
    chunks = instance._chunk(shard)
    assert [len(chunk) for chunk in chunks] == [8, 8, 3]
    assert [item["request_id"] for chunk in chunks for item in chunk] == [
        item["request_id"] for item in shard
    ]


def test_rows_shrink_as_the_bucket_widens() -> None:
    """Eager attention memory grows with width squared, so rows must fall."""
    instance = runner(batch_shape_policy="fixed")
    rows = [instance.rows_for(bucket) for bucket in instance.sequence_buckets]
    assert rows == sorted(rows, reverse=True)
    assert instance.rows_for(512) == 8
    assert instance.rows_for(4096) == 1


def test_wide_bucket_batches_stay_within_one_row() -> None:
    """A shard of long prompts must not be batched into a 4096-wide rectangle."""
    instance = runner(batch_shape_policy="fixed")
    shard = [
        {"request_id": f"r{index}", "input_tokens": 3000} for index in range(5)
    ]
    assert [len(chunk) for chunk in instance._chunk(shard)] == [1, 1, 1, 1, 1]


def test_unknown_batch_shape_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="batch_shape_policy"):
        runner(batch_shape_policy="opportunistic")
