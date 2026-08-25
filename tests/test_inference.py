from __future__ import annotations

import pytest

from svm.inference import (
    InstanceUnavailableError,
    RoutingClass,
    RoutingPolicy,
    partition_requests,
    route_requests,
    stable_instance_index,
)

ROSTER = tuple(str(index) for index in range(8))


def policy(**overrides) -> RoutingPolicy:
    base = {
        "version": "0.6.1",
        "long_context_threshold_tokens": 8192,
        "default_class": RoutingClass("default", 8, ROSTER),
        "long_context_class": RoutingClass("long_context", 4, ("4", "5", "6", "7")),
        "on_unavailable": "fail",
    }
    base.update(overrides)
    return RoutingPolicy(**base)


def test_stable_route_is_repeatable_and_bounded() -> None:
    first = [stable_instance_index(f"request-{i}", 8) for i in range(200)]
    second = [stable_instance_index(f"request-{i}", 8) for i in range(200)]
    assert first == second
    assert all(0 <= value < 8 for value in first)
    assert len(set(first)) == 8


def test_partition_preserves_each_request_exactly_once() -> None:
    requests = [{"input_id": f"request-{i}", "value": i} for i in range(200)]
    shards = partition_requests(requests, list(ROSTER), fixed_instance_count=8)
    flattened = [item for shard in shards.values() for item in shard]
    assert sorted(item["value"] for item in flattened) == list(range(200))
    for instance_id, shard in shards.items():
        assert all(
            stable_instance_index(item["input_id"], 8) == int(instance_id)
            for item in shard
        )


def test_partition_rejects_ambiguous_inputs() -> None:
    with pytest.raises(ValueError, match="Duplicate"):
        partition_requests(
            [{"input_id": "same"}, {"input_id": "same"}],
            ["0", "1"],
            fixed_instance_count=2,
        )
    with pytest.raises(ValueError, match="duplicate"):
        partition_requests([], ["0", "0"], fixed_instance_count=2)


def test_roster_length_must_equal_fixed_instance_count() -> None:
    with pytest.raises(ValueError, match="fixed_instance_count"):
        partition_requests([], ["0", "1", "2"], fixed_instance_count=8)


def test_assignment_is_independent_of_which_instances_are_up() -> None:
    """The whole point of the fix: the divisor is a constant, not availability.

    Every request keeps the same instance whether all eight are serving or only
    seven are, because the modulus never changes.
    """
    requests = [
        {"input_id": f"request-{i}", "input_tokens": 100} for i in range(200)
    ]
    all_up, _ = route_requests(
        requests, policy(), available_instances=ROSTER, id_key="input_id"
    )
    survivors = [item for item in ROSTER if item != "3"]
    stranded = [
        request
        for request in requests
        if stable_instance_index(request["input_id"], 8) == 3
    ]
    remaining = [request for request in requests if request not in stranded]
    seven_up, _ = route_requests(
        remaining, policy(), available_instances=survivors, id_key="input_id"
    )
    for instance_id in survivors:
        assert [item["input_id"] for item in seven_up.get(instance_id, [])] == [
            item["input_id"] for item in all_up.get(instance_id, [])
        ]


def test_unavailable_instance_fails_instead_of_rerouting() -> None:
    requests = [
        {"input_id": f"request-{i}", "input_tokens": 100} for i in range(200)
    ]
    with pytest.raises(InstanceUnavailableError, match="re-routing is forbidden"):
        route_requests(
            requests,
            policy(),
            available_instances=[item for item in ROSTER if item != "3"],
            id_key="input_id",
        )


def test_long_context_class_uses_its_own_constant_modulus() -> None:
    """Long prompts go to Blackwell under a second fixed modulus, not a subset.

    The distinction matters for the cache key: the same request_id lands on a
    different instance in the two classes, and both are reproducible offline.
    """
    short = policy().route("request-1", 100)
    long_context = policy().route("request-1", 10_000)
    assert short.routing_class == "default"
    assert short.fixed_instance_count == 8
    assert long_context.routing_class == "long_context"
    assert long_context.fixed_instance_count == 4
    assert long_context.instance_id in {"4", "5", "6", "7"}
    assert long_context.instance_index == stable_instance_index("request-1", 4)


def test_routing_class_switches_exactly_at_the_declared_threshold() -> None:
    at_threshold = policy().route("request-1", 8192)
    above = policy().route("request-1", 8193)
    assert at_threshold.routing_class == "default"
    assert above.routing_class == "long_context"


def test_policy_from_config_rejects_legacy_eligible_instance_routing() -> None:
    config = {
        "inference": {
            "data_parallel": {
                "devices": list(ROSTER),
                "fixed_instance_count": 8,
                "routing": "sha256_request_id_mod_eligible_instances",
                "routing_version": "0.5",
                "on_instance_unavailable": "fail",
                "long_context_threshold_tokens": 8192,
                "long_context_devices": ["4", "5", "6", "7"],
                "long_context_fixed_instance_count": 4,
            }
        }
    }
    with pytest.raises(ValueError, match="Unsupported routing policy"):
        RoutingPolicy.from_config(config)
