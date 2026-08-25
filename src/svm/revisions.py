from __future__ import annotations

import hashlib
from pathlib import Path

from svm.cache import canonical_json, sha256_text

# Files small enough to hash byte-for-byte on every run. Weight shards are
# fingerprinted by (relative path, byte size) instead, because a full read of a
# 9B checkpoint on every launch costs more than it buys.
_CONTENT_HASHED_SUFFIXES = (".json", ".txt", ".model", ".py")
_CONTENT_HASH_MAX_BYTES = 32 * 1024 * 1024

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
)


def _file_fingerprint(path: Path, root: Path) -> dict[str, object]:
    relative = str(path.relative_to(root))
    size = path.stat().st_size
    entry: dict[str, object] = {"path": relative, "bytes": size}
    if path.suffix in _CONTENT_HASHED_SUFFIXES and size <= _CONTENT_HASH_MAX_BYTES:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        entry["sha256"] = digest.hexdigest()
    return entry


def model_revision(model_path: str | Path) -> str:
    """Fingerprint a local checkpoint directory.

    This identifies *which* checkpoint is loaded so that swapping weights
    invalidates the cache. It is a change detector over file identity and
    content of the small files, not a cryptographic attestation of the weights.
    """
    root = Path(model_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Model path is not a directory: {root}")
    entries = [
        _file_fingerprint(path, root)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    if not entries:
        raise ValueError(f"Model path contains no files: {root}")
    return sha256_text(canonical_json(entries))


def tokenizer_revision(model_path: str | Path) -> str:
    """Fingerprint only the tokenizer artifacts of a local checkpoint.

    Kept separate from the weights so that a tokenizer change is visible even
    when the weights are untouched: retokenization moves prompt token counts,
    which moves the long-context routing class.
    """
    root = Path(model_path).expanduser().resolve()
    entries = [
        _file_fingerprint(root / name, root)
        for name in _TOKENIZER_FILES
        if (root / name).is_file()
    ]
    if not entries:
        raise ValueError(f"No tokenizer files found under: {root}")
    return sha256_text(canonical_json(entries))


def backend_version(packages: dict[str, str], determinism_flags: dict[str, object]) -> str:
    """Fingerprint the numeric backend: library versions plus determinism flags.

    Attention implementation, TF32, deterministic algorithms and the pure-torch
    GDN override all change floating-point reduction order, so they belong in
    the same dimension as the library versions themselves.
    """
    return sha256_text(
        canonical_json({"packages": packages, "determinism": determinism_flags})
    )
