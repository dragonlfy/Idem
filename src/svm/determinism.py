from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


def output_digest(text: str, token_ids: list[int]) -> str:
    payload = text.encode("utf-8") + b"\0" + ",".join(
        str(token_id) for token_id in token_ids
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class OutputTracker:
    reference_text: str | None = None
    reference_token_ids: list[int] | None = None
    digest_counts: Counter[str] = field(default_factory=Counter)
    mismatch_examples: list[dict[str, Any]] = field(default_factory=list)
    observation_digests: list[str] = field(default_factory=list)

    def observe(self, text: str, token_ids: list[int], repeat_index: int) -> None:
        digest = output_digest(text, token_ids)
        self.digest_counts[digest] += 1
        self.observation_digests.append(digest)
        if self.reference_text is None:
            self.reference_text = text
            self.reference_token_ids = list(token_ids)
            return
        if (
            text != self.reference_text
            or list(token_ids) != self.reference_token_ids
        ) and len(self.mismatch_examples) < 3:
            self.mismatch_examples.append(
                {
                    "repeat_index": repeat_index,
                    "digest": digest,
                    "text": text,
                    "token_ids": list(token_ids),
                }
            )

    @property
    def observations(self) -> int:
        return sum(self.digest_counts.values())

    @property
    def unanimous(self) -> bool:
        return len(self.digest_counts) == 1 and self.observations > 0

    @property
    def reference_match_count(self) -> int:
        if self.reference_text is None or self.reference_token_ids is None:
            return 0
        return self.digest_counts[output_digest(
            self.reference_text, self.reference_token_ids
        )]

    def summary(self) -> dict[str, Any]:
        return {
            "observations": self.observations,
            "unique_output_count": len(self.digest_counts),
            "unanimous": self.unanimous,
            "reference_match_count": self.reference_match_count,
            "variant_counts": dict(self.digest_counts),
            "observation_digests": self.observation_digests,
            "reference_text": self.reference_text,
            "reference_token_ids": self.reference_token_ids,
            "mismatch_examples": self.mismatch_examples,
        }


def aggregate_trackers(trackers: list[OutputTracker]) -> dict[str, Any]:
    total = sum(tracker.observations for tracker in trackers)
    reference_matches = sum(
        tracker.reference_match_count for tracker in trackers
    )
    unanimous = sum(tracker.unanimous for tracker in trackers)
    return {
        "input_count": len(trackers),
        "total_output_instances": total,
        "unanimous_input_count": unanimous,
        "per_input_unanimity_rate": unanimous / len(trackers) if trackers else None,
        "reference_matching_output_instances": reference_matches,
        "instance_exact_match_rate": reference_matches / total if total else None,
    }
