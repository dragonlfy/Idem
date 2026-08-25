from __future__ import annotations

import json

import pytest

from svm.cache import (
    CacheIntegrityError,
    CacheKey,
    DiskResponseCache,
    ExecutionFingerprint,
)


def fingerprint(**overrides) -> ExecutionFingerprint:
    base = {
        "fixed_instance_count": 8,
        "instance_id": "3",
        "backend_version": "backend-v1",
        "batch_size": 1,
        "tokenizer_revision": "tok-v1",
        "model_revision": "model-v1",
    }
    base.update(overrides)
    return ExecutionFingerprint(**base)


def test_cache_key_is_canonical_across_parameter_order() -> None:
    first = CacheKey.build(
        "model-a", "prompt", {"temperature": 0, "top_p": 1.0}, fingerprint()
    )
    second = CacheKey.build(
        "model-a", "prompt", {"top_p": 1.0, "temperature": 0}, fingerprint()
    )
    assert first == second
    assert first.digest == second.digest


@pytest.mark.parametrize(
    ("model", "prompt", "params"),
    [
        ("model-b", "prompt", {"temperature": 0}),
        ("model-a", "different", {"temperature": 0}),
        ("model-a", "prompt", {"temperature": 0.1}),
    ],
)
def test_cache_key_changes_with_any_key_dimension(
    model: str, prompt: str, params: dict[str, float]
) -> None:
    baseline = CacheKey.build("model-a", "prompt", {"temperature": 0}, fingerprint())
    assert CacheKey.build(model, prompt, params, fingerprint()).digest != baseline.digest


@pytest.mark.parametrize(
    "override",
    [
        {"fixed_instance_count": 7},
        {"instance_id": "4"},
        {"backend_version": "backend-v2"},
        {"batch_size": 8},
        {"tokenizer_revision": "tok-v2"},
        {"model_revision": "model-v2"},
    ],
)
def test_cache_key_changes_with_every_execution_dimension(override: dict) -> None:
    """All six execution dimensions must be load-bearing in the key.

    The 8-instance probe agreed with itself 20,000/20,000 but agreed with a
    different batch/architecture configuration only 187/200, so any of these
    changing must produce a different key rather than a reused response.
    """
    baseline = CacheKey.build("model-a", "prompt", {"temperature": 0}, fingerprint())
    changed = CacheKey.build(
        "model-a", "prompt", {"temperature": 0}, fingerprint(**override)
    )
    assert changed.digest != baseline.digest


def test_disk_cache_round_trip(tmp_path) -> None:
    cache = DiskResponseCache(tmp_path)
    key = CacheKey.build("model-a", "hello", {"seed": 7}, fingerprint())
    response = {"text": "world", "token_ids": [1, 2, 3]}
    path = cache.put(key, response)
    assert path.is_file()
    assert cache.get(key) == response


def test_disk_cache_detects_tampering(tmp_path) -> None:
    cache = DiskResponseCache(tmp_path)
    key = CacheKey.build("model-a", "hello", {"seed": 7}, fingerprint())
    path = cache.put(key, {"text": "original"})
    envelope = json.loads(path.read_text(encoding="utf-8"))
    envelope["response"]["text"] = "tampered"
    path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(CacheIntegrityError):
        cache.get(key)


def test_instance_count_change_does_not_silently_reuse_entries(tmp_path) -> None:
    """Simulate the instance roster changing under a running experiment.

    Under the old ``mod eligible_instances`` routing, losing an instance
    re-routed requests and the surviving cache entries stayed addressable. The
    fixed-count key must instead miss, so the run recomputes rather than
    serving an output produced under a different configuration.
    """
    cache = DiskResponseCache(tmp_path)
    eight = CacheKey.build("model-a", "prompt", {"seed": 7}, fingerprint())
    cache.put(eight, {"text": "produced-under-8-instances"})

    seven = CacheKey.build(
        "model-a",
        "prompt",
        {"seed": 7},
        fingerprint(fixed_instance_count=7, instance_id="2"),
    )
    assert seven.digest != eight.digest
    assert cache.get(seven) is None
    assert cache.get(eight) == {"text": "produced-under-8-instances"}


def test_pre_fingerprint_entry_is_rejected_not_reinterpreted(tmp_path) -> None:
    """A schema-1 envelope moved to a schema-2 path must raise, not be trusted."""
    cache = DiskResponseCache(tmp_path)
    key = CacheKey.build("model-a", "hello", {"seed": 7}, fingerprint())
    path = cache.put(key, {"text": "value"})
    legacy = {
        "schema_version": 1,
        "key": {
            "model_id": "model-a",
            "prompt_hash": key.prompt_hash,
            "gen_params_hash": key.gen_params_hash,
            "digest": key.digest,
        },
        "response": {"text": "value"},
        "response_hash": json.loads(path.read_text(encoding="utf-8"))["response_hash"],
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(CacheIntegrityError):
        cache.get(key)
