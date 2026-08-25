from __future__ import annotations

from svm.ops_prompts import build_l1_requests, build_l3_requests, window_descriptor

WINDOW_A = {
    "id": "w0_60",
    "start": "2026-05-01T16:05:25+00:00",
    "end": "2026-05-01T16:06:25+00:00",
    "offset_s": 60,
    "duration_s": 60,
}
WINDOW_B = {
    "id": "w1_65",
    "start": "2026-05-01T16:05:30+00:00",
    "end": "2026-05-01T16:06:30+00:00",
    "offset_s": 65,
    "duration_s": 60,
}
EVIDENCE = {
    "logs": {"availability": "no_events_in_window", "event_count": 0},
    "metrics": [{"metric": "cpu", "count": 3, "deviation": "within_1_sigma"}],
    "traces": {"availability": "no_spans_in_window", "span_count": 0},
}


def source(window: dict) -> dict:
    return {
        "case_id": "case",
        "window": window,
        "services": ["svc"],
        "service_evidence": {"svc": EVIDENCE},
        "trace_edges": [],
    }


def body(request: dict) -> str:
    return request["messages"][1]["content"]


def test_descriptor_drops_every_provenance_field() -> None:
    assert window_descriptor(WINDOW_A, True) == {"duration_s": 60}
    assert window_descriptor(WINDOW_A, False) == WINDOW_A


def test_identical_evidence_gives_identical_prompt_across_windows() -> None:
    """The precondition for any ops-side exact cache hit.

    Two windows with identical evidence must produce byte-identical prompts.
    With provenance in the body they never can, no matter how stable the data
    is, which is what pinned stage-1 absorption at exactly zero.
    """
    left = body(build_l1_requests(source(WINDOW_A), "v2", True)[0])
    right = body(build_l1_requests(source(WINDOW_B), "v2", True)[0])
    assert left == right

    leaky_left = body(build_l1_requests(source(WINDOW_A), "v2", False)[0])
    leaky_right = body(build_l1_requests(source(WINDOW_B), "v2", False)[0])
    assert leaky_left != leaky_right


def test_l3_prompt_is_also_provenance_free() -> None:
    l1_id = "L1:case:w0_60:svc"
    left = body(
        build_l3_requests(source(WINDOW_A), {l1_id: "{}"}, "{}", "v2", True)[0]
    )
    l1_id_b = "L1:case:w1_65:svc"
    right = body(
        build_l3_requests(source(WINDOW_B), {l1_id_b: "{}"}, "{}", "v2", True)[0]
    )
    assert left == right


def test_provenance_still_identifies_the_request() -> None:
    """Stripping the body must not make artifacts unaddressable."""
    request = build_l1_requests(source(WINDOW_A), "v2", True)[0]
    assert "w0_60" in request["request_id"]
    assert "w0_60" not in body(request)


def test_no_timestamp_survives_in_a_stripped_prompt() -> None:
    text = body(build_l1_requests(source(WINDOW_A), "v2", True)[0])
    for leak in ("2026-05-01", "16:05:25", "w0_60", "offset_s"):
        assert leak not in text


def test_v1_contract_is_untouched_by_the_flag() -> None:
    """v1 must stay byte-identical so earlier comparisons remain valid."""
    assert body(build_l1_requests(source(WINDOW_A), "v1", True)[0]) == body(
        build_l1_requests(source(WINDOW_A), "v1", False)[0]
    )
