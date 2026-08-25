from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from svm.code_prompts import (
    build_change_request,
    build_file_request,
    build_module_request,
)
from svm.ops_lite import build_metric_summary

BASE = datetime(2026, 5, 1, tzinfo=timezone.utc)


def rows(values: list[float], metric: str = "cpu") -> list[dict]:
    return [
        {"time": BASE + timedelta(seconds=index), "metric": metric, "value": value}
        for index, value in enumerate(values)
    ]


def test_stats5_absorbs_a_shape_change_that_quantiles20_preserves() -> None:
    """The serializer, not the model, decides how much change can propagate.

    Both series start and end at the same value with the same min, max, count
    and mean, so ``stats5`` renders them identically: a real reordering of the
    window is invisible to the model before it is ever asked. The finer grid
    keeps it. This is exactly why granularity is a sweep axis.
    """
    smooth = [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    spiky = [1.0, 5.0, 1.0, 5.0, 3.0, 1.0, 5.0, 3.0, 1.0]
    assert sum(smooth) == sum(spiky)
    assert (min(smooth), max(smooth), smooth[0], smooth[-1]) == (
        min(spiky),
        max(spiky),
        spiky[0],
        spiky[-1],
    )

    coarse_left = build_metric_summary(rows(smooth), 5, "stats5")
    coarse_right = build_metric_summary(rows(spiky), 5, "stats5")
    assert coarse_left == coarse_right

    fine_left = build_metric_summary(rows(smooth), 5, "quantiles20")
    fine_right = build_metric_summary(rows(spiky), 5, "quantiles20")
    assert fine_left != fine_right
    assert fine_left[0]["max_abs_step"] != fine_right[0]["max_abs_step"]


def test_granularity_does_not_change_which_metrics_are_selected() -> None:
    """Only the numbers may change under a granularity sweep, never the slate.

    If the selected metrics moved too, a granularity result would confound two
    interventions.
    """
    payload = rows([1.0, 9.0, 2.0], "a") + rows([1.0, 1.0, 1.0], "b")
    coarse = [item["metric"] for item in build_metric_summary(payload, 2, "stats5")]
    fine = [item["metric"] for item in build_metric_summary(payload, 2, "quantiles20")]
    assert coarse == fine


def test_unknown_granularity_is_rejected() -> None:
    with pytest.raises(ValueError, match="granularity"):
        build_metric_summary(rows([1.0]), 1, "stats7")


def test_metric_summary_is_deterministic_across_row_order() -> None:
    ordered = rows([3.0, 1.0, 2.0])
    shuffled = [ordered[2], ordered[0], ordered[1]]
    assert build_metric_summary(ordered, 5, "quantiles20") == build_metric_summary(
        shuffled, 5, "quantiles20"
    )


def test_code_prompts_carry_no_revision_identity() -> None:
    """A commit sha or timestamp in a code prompt destroys the cache.

    The same file bytes at two revisions must produce byte-identical prompts,
    including the request id. A digest *of the content* is fine and in fact
    required: it is stable exactly when the file is stable, unlike a commit id.
    """
    first = build_file_request("repo", "a/b.py", "python", "print(1)\n")
    second = build_file_request("repo", "a/b.py", "python", "print(1)\n")
    assert first == second
    text = first["messages"][1]["content"]
    for forbidden in ("commit", "timestamp", "author", "committed_at"):
        assert forbidden not in text.lower()


def test_content_digest_makes_edits_past_the_truncation_budget_visible() -> None:
    """Without this, a late edit is a silent cache hit on a stale artifact.

    The prompt only carries the first 12,000 characters, so two revisions that
    differ only beyond that point produced identical prompts: measured at
    15/149 substantive pilot edits before the digest was added.
    """
    head = "x = 1\n" * 3000
    assert len(head) > 12000
    before = head + "def late():\n    return 1\n"
    after = head + "def late():\n    return 2\n"
    left = build_file_request("repo", "a.py", "python", before)
    right = build_file_request("repo", "a.py", "python", after)
    assert left["messages"][1]["content"] != right["messages"][1]["content"]


def test_content_digest_is_stable_for_identical_content() -> None:
    text = "y = 2\n" * 5000
    assert (
        build_file_request("repo", "a.py", "python", text)["messages"][1]["content"]
        == build_file_request("repo", "a.py", "python", text)["messages"][1]["content"]
    )


def test_change_request_is_keyed_by_diff_content_not_by_commit() -> None:
    """Two revisions with the same diff are the same question."""
    left = build_change_request("repo", ["a.py"], "@@ -1 +1 @@\n-x\n+y\n", "{}")
    right = build_change_request("repo", ["a.py"], "@@ -1 +1 @@\n-x\n+y\n", "{}")
    other = build_change_request("repo", ["a.py"], "@@ -1 +1 @@\n-x\n+z\n", "{}")
    assert left["request_id"] == right["request_id"]
    assert left["request_id"] != other["request_id"]


def test_module_prompt_changes_only_with_its_file_artifacts() -> None:
    stable = build_module_request("repo", "pkg", {"pkg/a.py": '{"purpose":"x"}'})
    same = build_module_request("repo", "pkg", {"pkg/a.py": '{"purpose":"x"}'})
    moved = build_module_request("repo", "pkg", {"pkg/a.py": '{"purpose":"y"}'})
    assert stable == same
    assert stable != moved


def test_file_content_truncation_is_deterministic() -> None:
    long_content = "x" * 50_000
    first = build_file_request("repo", "a.py", "python", long_content)
    second = build_file_request("repo", "a.py", "python", long_content)
    assert first == second
    assert '"truncated":true' in first["messages"][1]["content"]
