from __future__ import annotations

from svm.determinism import OutputTracker, aggregate_trackers


def test_unanimous_tracker_counts_every_physical_repeat() -> None:
    tracker = OutputTracker()
    for repeat in range(100):
        tracker.observe('{"status":"healthy"}', [1, 2, 3], repeat)
    summary = tracker.summary()
    assert summary["observations"] == 100
    assert summary["unanimous"] is True
    assert summary["reference_match_count"] == 100


def test_aggregate_exposes_both_unanimity_rates() -> None:
    stable = OutputTracker()
    unstable = OutputTracker()
    for repeat in range(2):
        stable.observe("same", [1], repeat)
    unstable.observe("first", [1], 0)
    unstable.observe("second", [2], 1)
    aggregate = aggregate_trackers([stable, unstable])
    assert aggregate["per_input_unanimity_rate"] == 0.5
    assert aggregate["instance_exact_match_rate"] == 0.75

