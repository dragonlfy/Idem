from __future__ import annotations

from profile_data import describe, infer_rcaeval_services, parse_fault_dir


def test_fault_directory_parsing_keeps_hyphenated_service() -> None:
    assert parse_fault_dir(
        "ts-route-service_delay", ["cpu", "mem", "disk", "delay", "loss"]
    ) == ("ts-route-service", "delay")


def test_service_inference_distinguishes_resource_and_request_aliases() -> None:
    inferred = infer_rcaeval_services(
        [
            "time",
            "frontend_cpu",
            "frontend_mem",
            "frontend_workload",
            "orders_container-memory-rss",
            "orders_istio-request-total",
            "PassthroughCluster_istio-request-total",
        ]
    )
    assert inferred["resource_components"] == ["frontend", "orders"]
    assert inferred["metric_entities"] == [
        "PassthroughCluster",
        "frontend",
        "orders",
    ]


def test_describe_is_exact_for_small_input() -> None:
    assert describe([1, 2, 9]) == {
        "count": 3,
        "min": 1.0,
        "median": 2.0,
        "max": 9.0,
    }
