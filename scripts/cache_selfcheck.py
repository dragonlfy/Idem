#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.cache import CacheKey, DiskResponseCache, ExecutionFingerprint  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.revisions import (  # noqa: E402
    backend_version,
    model_revision,
    tokenizer_revision,
)


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in ("torch", "transformers"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:  # pragma: no cover - depends on interpreter in use
            versions[name] = "unavailable"
    return versions


def main() -> None:
    config, _ = load_config(PROJECT_ROOT / "config.yaml")
    cache = DiskResponseCache(config["paths"]["cache_dir"])
    probe = config["determinism"]
    dp = config["inference"]["data_parallel"]
    model_config = config["models"]["expensive_operator"]
    model_id = model_config["id"]
    params = {
        "temperature": float(probe["temperature"]),
        "top_p": float(probe["top_p"]),
        "seed": int(probe["seed"]),
    }
    fingerprint = ExecutionFingerprint(
        fixed_instance_count=int(dp["fixed_instance_count"]),
        instance_id="0",
        backend_version=backend_version(
            _package_versions(),
            {
                "attention_implementation": probe["transformers"][
                    "attention_implementation"
                ],
                "dtype": probe["dtype"],
                "batch_shape_policy": dp["batch_shape_policy"],
                "routing_version": dp["routing_version"],
            },
        ),
        batch_size=1,
        tokenizer_revision=tokenizer_revision(model_config["path"]),
        model_revision=model_revision(model_config["path"]),
    )
    key = CacheKey.build(model_id, "phase0 fixed cache prompt", params, fingerprint)
    response = {"text": "fixed response", "token_ids": [1, 2, 3]}
    entry = cache.put(key, response)
    retrieved = cache.get(key)
    if retrieved != response:
        raise RuntimeError("Cache round-trip mismatch")

    # The routing fix is only real if shrinking the instance roster misses.
    shrunk = CacheKey.build(
        model_id,
        "phase0 fixed cache prompt",
        params,
        ExecutionFingerprint(
            **{**fingerprint.as_dict(), "fixed_instance_count": 7}
        ),
    )
    if shrunk.digest == key.digest or cache.get(shrunk) is not None:
        raise RuntimeError("Instance-count change did not invalidate the cache key")

    result = {
        "schema_version": 2,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": True,
        "key_fields": [
            "model_id",
            "prompt_hash",
            "gen_params_hash",
            "execution_fingerprint.fixed_instance_count",
            "execution_fingerprint.instance_id",
            "execution_fingerprint.backend_version",
            "execution_fingerprint.batch_size",
            "execution_fingerprint.tokenizer_revision",
            "execution_fingerprint.model_revision",
        ],
        "key_digest": key.digest,
        "execution_fingerprint": fingerprint.as_dict(),
        "instance_count_change_digest": shrunk.digest,
        "instance_count_change_is_miss": True,
        "entry": str(entry),
        "atomic_write": "tempfile + fsync + os.replace",
        "integrity_check": "key fields/digest + canonical response SHA-256",
    }
    output = Path(config["paths"]["work_dir"]) / "cache_selfcheck.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
