from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class CacheIntegrityError(RuntimeError):
    """Raised when a disk cache entry does not match its declared key/content."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExecutionFingerprint:
    """Every numeric-configuration dimension a cached response depends on.

    The 8-instance probe reproduced 20,000/20,000 outputs under a fixed
    configuration but only 187/200 against a different batch/architecture
    configuration. Anything in that 6.5% gap must therefore be part of the key,
    otherwise a configuration change silently reuses outputs from another
    numeric regime.

    ``batch_size`` is the declared, padded batch width the request was executed
    under, not the incidental number of requests that happened to arrive
    together; batching must be made deterministic for this field to be stable.
    """

    fixed_instance_count: int
    instance_id: str
    backend_version: str
    batch_size: int
    tokenizer_revision: str
    model_revision: str
    # Padded sequence width. A batch is a rectangle, and both of its sides
    # change floating-point reduction order, so the width is as load-bearing as
    # the row count. With length buckets the width varies per request, so it
    # cannot live inside backend_version.
    sequence_width: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "fixed_instance_count": int(self.fixed_instance_count),
            "instance_id": str(self.instance_id),
            "backend_version": str(self.backend_version),
            "batch_size": int(self.batch_size),
            "sequence_width": int(self.sequence_width),
            "tokenizer_revision": str(self.tokenizer_revision),
            "model_revision": str(self.model_revision),
        }

    @property
    def digest(self) -> str:
        return sha256_text(canonical_json(self.as_dict()))


@dataclass(frozen=True)
class CacheKey:
    model_id: str
    prompt_hash: str
    gen_params_hash: str
    execution_fingerprint: ExecutionFingerprint

    @classmethod
    def build(
        cls,
        model_id: str,
        prompt: str,
        gen_params: Mapping[str, Any],
        execution_fingerprint: ExecutionFingerprint,
    ) -> "CacheKey":
        return cls(
            model_id=model_id,
            prompt_hash=sha256_text(prompt),
            gen_params_hash=sha256_text(canonical_json(dict(gen_params))),
            execution_fingerprint=execution_fingerprint,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "prompt_hash": self.prompt_hash,
            "gen_params_hash": self.gen_params_hash,
            "execution_fingerprint": self.execution_fingerprint.as_dict(),
        }

    @property
    def digest(self) -> str:
        return sha256_text(canonical_json(self.as_dict()))


class DiskResponseCache:
    """Atomic, integrity-checked response cache stored entirely under one root.

    ``schema_version`` 2 added the execution fingerprint. Version 1 envelopes
    carry no fingerprint and are rejected rather than reinterpreted, so entries
    written before the routing fix can never be silently reused.
    """

    schema_version = 2

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.entries = self.root / "responses"
        self.entries.mkdir(parents=True, exist_ok=True)

    def path_for(self, key: CacheKey) -> Path:
        return self.entries / key.digest[:2] / f"{key.digest}.json"

    def get(self, key: CacheKey) -> Any | None:
        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            with path.open("r", encoding="utf-8") as handle:
                envelope = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise CacheIntegrityError(f"Unreadable cache entry: {path}") from exc
        self._validate(key, envelope, path)
        return envelope["response"]

    def put(self, key: CacheKey, response: Any) -> Path:
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        stored_key = key.as_dict()
        stored_key["digest"] = key.digest
        envelope = {
            "schema_version": self.schema_version,
            "key": stored_key,
            "response": response,
            "response_hash": sha256_text(canonical_json(response)),
        }

        fd, temporary_name = tempfile.mkstemp(
            dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(envelope, handle, sort_keys=True, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return path

    def _validate(self, key: CacheKey, envelope: Any, path: Path) -> None:
        try:
            stored_key = envelope["key"]
            expected = key.as_dict()
            valid = (
                envelope["schema_version"] == self.schema_version
                and stored_key["model_id"] == expected["model_id"]
                and stored_key["prompt_hash"] == expected["prompt_hash"]
                and stored_key["gen_params_hash"] == expected["gen_params_hash"]
                and stored_key["execution_fingerprint"]
                == expected["execution_fingerprint"]
                and stored_key["digest"] == key.digest
                and envelope["response_hash"]
                == sha256_text(canonical_json(envelope["response"]))
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CacheIntegrityError(f"Malformed cache entry: {path}") from exc
        if not valid:
            raise CacheIntegrityError(f"Cache integrity check failed: {path}")

