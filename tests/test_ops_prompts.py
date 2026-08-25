from __future__ import annotations

from svm.ops_prompts import (
    build_json_repair_request,
    build_l1_requests,
    build_l2_requests,
    build_l3_requests,
    build_l4_requests,
    build_l5_requests,
)


def source_fixture() -> dict:
    return {
        "case_id": "case-a",
        "window": {"id": "w0", "start": "a", "end": "b"},
        "services": ["frontend", "payment"],
        "service_evidence": {
            "frontend": {"logs": {}, "metrics": [], "traces": {}},
            "payment": {"logs": {}, "metrics": [], "traces": {}},
        },
        "trace_edges": [
            {"source": "frontend", "target": "payment", "call_count": 2, "error_count": 1}
        ],
    }


def test_five_layer_prompt_counts_and_dependencies() -> None:
    source = source_fixture()
    l1 = build_l1_requests(source)
    l2 = build_l2_requests(source)
    l1_outputs = {request["request_id"]: "{}" for request in l1}
    l3 = build_l3_requests(source, l1_outputs, "{}")
    l3_outputs = {request["request_id"]: "{}" for request in l3}
    l4 = build_l4_requests(source, "{}", l3_outputs)
    l5 = build_l5_requests(source, "{}")
    assert [len(value) for value in (l1, l2, l3, l4, l5)] == [2, 1, 2, 1, 1]
    assert all(len(request["messages"]) == 2 for request in l1 + l2 + l3 + l4 + l5)
    assert "fault-injection labels" in l4[0]["messages"][1]["content"]


def test_json_repair_request_preserves_routing_link() -> None:
    original = build_l1_requests(source_fixture())[0]
    repair = build_json_repair_request(original, '{"broken":}', 1)
    assert repair["original_request_id"] == original["request_id"]
    assert repair["request_kind"] == "json_syntax_repair"
    assert repair["request_id"].endswith(":json-repair-1")
    assert "CANDIDATE=" in repair["messages"][1]["content"]
