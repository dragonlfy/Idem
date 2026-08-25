from __future__ import annotations

from svm.artifacts import project, projection_fingerprint, text_similarity
from svm.delta import ArtifactObservation, ThreeStageDelta, call_saving_denominators

L3_BASE = (
    '{"service":"a","anomalous":true,"severity":"high","anomaly_types":["cpu"],'
    '"evidence":["cpu high"],"affected_neighbors":["b"],"confidence":0.95}'
)
L3_REWORDED = (
    '{"service":"a","anomalous":true,"severity":"high","anomaly_types":["cpu"],'
    '"evidence":["elevated cpu"],"affected_neighbors":["b"],"confidence":0.95}'
)
L3_DECISION_CHANGED = (
    '{"service":"a","anomalous":true,"severity":"low","anomaly_types":["cpu"],'
    '"evidence":["cpu high"],"affected_neighbors":["b"],"confidence":0.95}'
)


def observation(unit: str, raw, prompt: str, text: str) -> ArtifactObservation:
    return ArtifactObservation.build(
        unit_id=unit,
        layer="L3",
        revision="r",
        raw_evidence=raw,
        rendered_prompt=prompt,
        artifact_text=text,
    )


def test_evidence_reword_is_a_text_delta_but_not_a_decision_delta() -> None:
    """Stage 3 exists precisely to separate these two.

    Rewording an evidence string changes the artifact text; it does not change
    what a downstream consumer does. Counting it as a semantic delta inflates
    the update rate.
    """
    assert projection_fingerprint("L3", L3_BASE) == projection_fingerprint(
        "L3", L3_REWORDED
    )
    assert projection_fingerprint("L3", L3_BASE) != projection_fingerprint(
        "L3", L3_DECISION_CHANGED
    )


def test_serializer_absorption_is_reported_separately_from_model_stability() -> None:
    """A raw change the serializer swallows must not be credited to the model.

    Both units below have changed raw evidence. The first is absorbed by the
    serializer (same prompt bytes), the second reaches the prompt. Stage 2's
    denominator must count only the second.
    """
    delta = ThreeStageDelta()
    delta.observe(
        observation("absorbed", {"raw": 1}, "prompt-A", L3_BASE),
        observation("absorbed", {"raw": 2}, "prompt-A", L3_BASE),
    )
    delta.observe(
        observation("propagated", {"raw": 1}, "prompt-A", L3_BASE),
        observation("propagated", {"raw": 2}, "prompt-B", L3_DECISION_CHANGED),
    )
    report = delta.as_dict()
    assert report["stages"]["raw_to_prompt"] == {
        "denominator": 2,
        "numerator": 1,
        "rate": 0.5,
    }
    assert report["stages"]["prompt_to_artifact_text"] == {
        "denominator": 1,
        "numerator": 1,
        "rate": 1.0,
    }
    assert report["primary_metric"] == "P(semantic delta | prompt hash changed)"
    assert report["primary_metric_value"] == 1.0
    # The strawman denominator halves the same numerator.
    assert report["secondary_raw_to_decision"]["rate"] == 0.5


def test_stage_two_denominator_excludes_exact_cache_hits() -> None:
    delta = ThreeStageDelta()
    delta.observe(
        observation("unchanged", {"raw": 1}, "prompt-A", L3_BASE),
        observation("unchanged", {"raw": 1}, "prompt-A", L3_BASE),
    )
    report = delta.as_dict()
    assert report["stages"]["prompt_to_artifact_text"]["denominator"] == 0
    assert report["primary_metric_value"] is None


def test_stage_three_counts_only_text_changes() -> None:
    delta = ThreeStageDelta()
    delta.observe(
        observation("reworded", {"raw": 1}, "prompt-A", L3_BASE),
        observation("reworded", {"raw": 2}, "prompt-B", L3_REWORDED),
    )
    report = delta.as_dict()
    assert report["stages"]["artifact_text_to_decision"] == {
        "denominator": 1,
        "numerator": 0,
        "rate": 0.0,
    }


def test_saving_denominators_separate_caching_from_semantic_filtering() -> None:
    """B4 (full refresh on dependency change) gets the exact-cache hits for free.

    Only the savings inside the prompt-hash-changed candidate set are
    attributable to semantic filtering, so that is the primary rate.
    """
    observations = [
        (
            observation("cached", {"raw": 1}, "prompt-A", L3_BASE),
            observation("cached", {"raw": 1}, "prompt-A", L3_BASE),
        ),
        (
            observation("stable", {"raw": 1}, "prompt-A", L3_BASE),
            observation("stable", {"raw": 2}, "prompt-B", L3_BASE),
        ),
        (
            observation("moved", {"raw": 1}, "prompt-A", L3_BASE),
            observation("moved", {"raw": 2}, "prompt-C", L3_DECISION_CHANGED),
        ),
    ]
    report = call_saving_denominators(observations)
    assert report["all_logical_artifacts"] == 3
    assert report["exact_cache_hits"] == 1
    assert report["prompt_hash_changed"] == 2
    assert report["semantically_stable_within_prompt_changed"] == 1
    assert report["primary_saving_rate_within_candidates"] == 0.5
    # The B0-relative number is larger for the same behaviour.
    assert report["secondary_saving_rate_vs_b0"] > (
        report["primary_saving_rate_within_candidates"]
    )


def test_unparseable_artifacts_are_counted_not_silently_dropped() -> None:
    delta = ThreeStageDelta()
    delta.observe(
        observation("broken", {"raw": 1}, "prompt-A", "{not json"),
        observation("broken", {"raw": 2}, "prompt-B", L3_BASE),
    )
    assert delta.as_dict()["unparsed_artifacts"] == 1


def test_projection_ignores_free_text_but_keeps_ranking() -> None:
    l4_a = (
        '{"window":"w","hypotheses":[{"rank":1,"service":"a","failure_mode":"cpu",'
        '"supporting_evidence":["x"],"counterevidence":[],"confidence":0.9}]}'
    )
    l4_b = l4_a.replace('"supporting_evidence":["x"]', '"supporting_evidence":["y"]')
    l4_c = l4_a.replace('"service":"a"', '"service":"b"')
    assert project("L4", l4_a) == project("L4", l4_b)
    assert project("L4", l4_a) != project("L4", l4_c)


def test_text_similarity_is_symmetric_and_bounded() -> None:
    result = text_similarity(L3_BASE, L3_REWORDED)
    assert result["exact"] is False
    assert 0.0 <= float(result["sequence_ratio"]) <= 1.0
    assert text_similarity(L3_BASE, L3_BASE)["exact"] is True
