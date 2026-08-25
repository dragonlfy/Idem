from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from svm.artifacts import projection_fingerprint, text_fingerprint
from svm.cache import canonical_json, sha256_text

# ---------------------------------------------------------------------------
# Three-stage delta (Phase 0.6.3)
#
# The Phase 0.5 pilot compressed 10,642 raw metric rows of a 60 s window into
# 48 numbers before the model saw anything. A single number like
# "P(semantic delta | raw data changed)" therefore attributes the serializer's
# absorption to the model, and reads as a very low update rate for free. The
# metric is split into three measured stages instead:
#
#   Stage 1  raw evidence  -> prompt bytes      (deterministic absorption)
#   Stage 2  prompt bytes  -> artifact text     (THE CLAIM OF THIS PAPER)
#   Stage 3  artifact text -> decision fields   (downstream materiality)
#
# The kill switch reports Stage 2 as its primary number:
#     P(semantic delta | prompt hash changed)
# Stage 1 is reported alongside it as the absorption rate, never folded into
# it. P(semantic delta | raw data changed) is a strawman: it is small mostly
# because Stage 1 is large, and it is only ever quoted as a secondary figure
# with its Stage 1 denominator printed next to it.
# ---------------------------------------------------------------------------

STAGES = ("raw_to_prompt", "prompt_to_artifact_text", "artifact_text_to_decision")


def raw_fingerprint(raw_evidence: Any) -> str:
    """Hash the pre-serialization evidence, before any statistic is taken."""
    return sha256_text(canonical_json(raw_evidence))


@dataclass(frozen=True)
class ArtifactObservation:
    """One logical artifact at one revision, fingerprinted at all three stages."""

    unit_id: str
    layer: str
    revision: str
    raw_hash: str
    prompt_hash: str
    artifact_text_hash: str
    decision_hash: str | None

    @classmethod
    def build(
        cls,
        *,
        unit_id: str,
        layer: str,
        revision: str,
        raw_evidence: Any,
        rendered_prompt: str,
        artifact_text: str,
    ) -> "ArtifactObservation":
        return cls(
            unit_id=unit_id,
            layer=layer,
            revision=revision,
            raw_hash=raw_fingerprint(raw_evidence),
            prompt_hash=text_fingerprint(rendered_prompt),
            artifact_text_hash=text_fingerprint(artifact_text),
            decision_hash=projection_fingerprint(layer, artifact_text),
        )


@dataclass
class StageCounts:
    considered: int = 0
    changed: int = 0

    @property
    def rate(self) -> float | None:
        if self.considered == 0:
            return None
        return self.changed / self.considered

    def as_dict(self) -> dict[str, Any]:
        return {
            "denominator": self.considered,
            "numerator": self.changed,
            "rate": None if self.rate is None else round(self.rate, 6),
        }


@dataclass
class ThreeStageDelta:
    """Conditional change rates along the pipeline, each with its own denominator."""

    raw_to_prompt: StageCounts = field(default_factory=StageCounts)
    prompt_to_artifact_text: StageCounts = field(default_factory=StageCounts)
    artifact_text_to_decision: StageCounts = field(default_factory=StageCounts)
    raw_to_decision: StageCounts = field(default_factory=StageCounts)
    unparsed_artifacts: int = 0

    def observe(self, before: ArtifactObservation, after: ArtifactObservation) -> None:
        if before.unit_id != after.unit_id:
            raise ValueError("Delta pairs must describe the same logical unit")
        raw_changed = before.raw_hash != after.raw_hash
        prompt_changed = before.prompt_hash != after.prompt_hash
        text_changed = before.artifact_text_hash != after.artifact_text_hash
        if before.decision_hash is None or after.decision_hash is None:
            self.unparsed_artifacts += 1
            decision_changed = None
        else:
            decision_changed = before.decision_hash != after.decision_hash

        # Stage 1: how much raw change the deterministic serializer absorbs.
        if raw_changed:
            self.raw_to_prompt.considered += 1
            self.raw_to_prompt.changed += int(prompt_changed)
            if decision_changed is not None:
                self.raw_to_decision.considered += 1
                self.raw_to_decision.changed += int(decision_changed)

        # Stage 2: the paper's primary kill-switch metric. Denominator is the
        # candidate set whose prompt bytes actually moved; anything else is
        # free for every baseline, including full-refresh-on-dependency.
        if prompt_changed:
            self.prompt_to_artifact_text.considered += 1
            self.prompt_to_artifact_text.changed += int(text_changed)

        # Stage 3: whether artifact rewording reaches a decision.
        if text_changed and decision_changed is not None:
            self.artifact_text_to_decision.considered += 1
            self.artifact_text_to_decision.changed += int(decision_changed)

    def as_dict(self) -> dict[str, Any]:
        return {
            "primary_metric": "P(semantic delta | prompt hash changed)",
            "primary_metric_value": self.prompt_to_artifact_text.as_dict()["rate"],
            "stages": {
                "raw_to_prompt": self.raw_to_prompt.as_dict(),
                "prompt_to_artifact_text": self.prompt_to_artifact_text.as_dict(),
                "artifact_text_to_decision": self.artifact_text_to_decision.as_dict(),
            },
            "secondary_raw_to_decision": {
                **self.raw_to_decision.as_dict(),
                "note": (
                    "Strawman denominator: deflated by Stage 1 absorption. "
                    "Never report without raw_to_prompt beside it."
                ),
            },
            "unparsed_artifacts": self.unparsed_artifacts,
        }


def call_saving_denominators(
    observations: list[tuple[ArtifactObservation, ArtifactObservation]]
) -> dict[str, Any]:
    """Denominators for the call-saving claim, separated by what they credit.

    ``all_logical_artifacts`` is the B0 (recompute-everything) denominator and
    flatters every incremental scheme. ``prompt_hash_changed`` is the honest
    denominator for the selective-recomputation claim: it is the candidate set
    that a dependency-triggered full refresh would also have to pay for, so
    savings measured inside it are attributable to semantic filtering rather
    than to exact caching.
    """
    total = len(observations)
    prompt_changed = sum(
        1 for before, after in observations if before.prompt_hash != after.prompt_hash
    )
    raw_changed = sum(
        1 for before, after in observations if before.raw_hash != after.raw_hash
    )
    text_stable_within_prompt_changed = sum(
        1
        for before, after in observations
        if before.prompt_hash != after.prompt_hash
        and before.artifact_text_hash == after.artifact_text_hash
    )
    return {
        "all_logical_artifacts": total,
        "raw_data_changed": raw_changed,
        "prompt_hash_changed": prompt_changed,
        "exact_cache_hits": total - prompt_changed,
        "semantically_stable_within_prompt_changed": text_stable_within_prompt_changed,
        "primary_saving_rate_within_candidates": (
            None
            if prompt_changed == 0
            else round(text_stable_within_prompt_changed / prompt_changed, 6)
        ),
        "secondary_saving_rate_vs_b0": (
            None if total == 0 else round(
                (total - prompt_changed + text_stable_within_prompt_changed) / total, 6
            )
        ),
    }
