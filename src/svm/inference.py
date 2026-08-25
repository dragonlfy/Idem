from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


class InstanceUnavailableError(RuntimeError):
    """Raised when the fixed routing target for a request is not serving.

    Phase 0.6 invariant: a request has exactly one legal instance, derived from a
    constant modulus. When that instance is unavailable the run blocks or fails.
    It is never re-routed onto another instance, because the 8-instance probe
    measured only 93.5% cross-configuration agreement: silent migration would
    write outputs from a different numeric configuration under the same key.
    """


@dataclass(frozen=True)
class RoutingClass:
    """A fixed instance roster addressed by a constant modulus.

    ``fixed_instance_count`` is a declared configuration constant, never the
    number of instances that happen to be healthy. ``instance_ids`` is the
    ordered roster the modulus indexes into and must have exactly that length.
    """

    name: str
    fixed_instance_count: int
    instance_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.fixed_instance_count < 1:
            raise ValueError("fixed_instance_count must be positive")
        if len(self.instance_ids) != self.fixed_instance_count:
            raise ValueError(
                f"routing class {self.name!r} declares fixed_instance_count="
                f"{self.fixed_instance_count} but lists "
                f"{len(self.instance_ids)} instance ids"
            )
        if len(set(self.instance_ids)) != len(self.instance_ids):
            raise ValueError(f"routing class {self.name!r} has duplicate instance ids")


@dataclass(frozen=True)
class RoutingDecision:
    request_id: str
    routing_class: str
    fixed_instance_count: int
    instance_index: int
    instance_id: str


@dataclass(frozen=True)
class RoutingPolicy:
    """Deterministic capacity-aware routing with constant moduli.

    Two fixed classes exist because the Ada cards OOM above roughly 8K tokens
    while the Blackwell cards do not. The class is a pure function of the
    rendered prompt's token count under a pinned tokenizer and a constant
    threshold, so it is reproducible offline; it is not a reaction to runtime
    load, queue depth, or failures.
    """

    version: str
    long_context_threshold_tokens: int
    default_class: RoutingClass
    long_context_class: RoutingClass
    on_unavailable: str = "fail"

    def __post_init__(self) -> None:
        if self.on_unavailable not in {"fail", "block"}:
            raise ValueError("on_unavailable must be 'fail' or 'block'")
        if self.long_context_threshold_tokens < 1:
            raise ValueError("long_context_threshold_tokens must be positive")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "RoutingPolicy":
        dp = config["inference"]["data_parallel"]
        declared = str(dp["routing"])
        if declared != "sha256_request_id_mod_fixed_instance_count":
            raise ValueError(f"Unsupported routing policy: {declared}")
        default = RoutingClass(
            name="default",
            fixed_instance_count=int(dp["fixed_instance_count"]),
            instance_ids=tuple(str(value) for value in dp["devices"]),
        )
        long_context = RoutingClass(
            name="long_context",
            fixed_instance_count=int(dp["long_context_fixed_instance_count"]),
            instance_ids=tuple(str(value) for value in dp["long_context_devices"]),
        )
        if not set(long_context.instance_ids).issubset(set(default.instance_ids)):
            raise ValueError("long_context_devices must be a subset of devices")
        return cls(
            version=str(dp["routing_version"]),
            long_context_threshold_tokens=int(dp["long_context_threshold_tokens"]),
            default_class=default,
            long_context_class=long_context,
            on_unavailable=str(dp["on_instance_unavailable"]),
        )

    def classify(self, input_tokens: int) -> RoutingClass:
        if input_tokens > self.long_context_threshold_tokens:
            return self.long_context_class
        return self.default_class

    def route(self, request_id: str, input_tokens: int) -> RoutingDecision:
        routing_class = self.classify(input_tokens)
        index = stable_instance_index(request_id, routing_class.fixed_instance_count)
        return RoutingDecision(
            request_id=request_id,
            routing_class=routing_class.name,
            fixed_instance_count=routing_class.fixed_instance_count,
            instance_index=index,
            instance_id=routing_class.instance_ids[index],
        )


def stable_instance_index(request_id: str, fixed_instance_count: int) -> int:
    """Route a request deterministically without Python hash randomization.

    ``fixed_instance_count`` must be a configuration constant. Passing the
    number of currently eligible instances is the bug this signature exists to
    prevent: the divisor has to survive an instance going down.
    """
    if not request_id:
        raise ValueError("request_id must be non-empty")
    if fixed_instance_count < 1:
        raise ValueError("fixed_instance_count must be positive")
    digest = hashlib.sha256(request_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big") % fixed_instance_count


def pair_stable_request_id(
    base_id: str, target_index: int, fixed_instance_count: int, limit: int = 4096
) -> str:
    """Find a request id that routes to ``target_index`` under the fixed hash.

    Both sides of a before/after comparison must execute on the same instance,
    otherwise the measured difference mixes the input change with the
    cross-instance reproducibility floor. The routing key is the request id,
    which is metadata and never appears in a prompt, so appending a search
    suffix changes where the request runs without changing what is asked.
    """
    if stable_instance_index(base_id, fixed_instance_count) == target_index:
        return base_id
    for salt in range(limit):
        candidate = f"{base_id}#r{salt}"
        if stable_instance_index(candidate, fixed_instance_count) == target_index:
            return candidate
    raise RuntimeError(
        f"No suffix within {limit} routes {base_id!r} to instance {target_index}"
    )


def route_requests(
    requests: Iterable[Mapping[str, Any]],
    policy: RoutingPolicy,
    *,
    available_instances: Iterable[str],
    id_key: str = "input_id",
    token_key: str = "input_tokens",
) -> tuple[dict[str, list[Mapping[str, Any]]], dict[str, RoutingDecision]]:
    """Assign every request to its one legal instance, or refuse to run.

    Returns shards keyed by instance id plus the decision per request. Raises
    ``InstanceUnavailableError`` when a routed instance is not serving; the
    caller decides whether to block until it returns or abort the stage.
    """
    available = set(str(value) for value in available_instances)
    shards: dict[str, list[Mapping[str, Any]]] = {}
    decisions: dict[str, RoutingDecision] = {}
    seen: set[str] = set()
    missing: dict[str, str] = {}
    for request in requests:
        if id_key not in request:
            raise KeyError(f"Missing routing key: {id_key}")
        if token_key not in request:
            raise KeyError(f"Missing token count for routing: {token_key}")
        request_id = str(request[id_key])
        if request_id in seen:
            raise ValueError(f"Duplicate request ID: {request_id}")
        seen.add(request_id)
        decision = policy.route(request_id, int(request[token_key]))
        decisions[request_id] = decision
        if decision.instance_id not in available:
            missing[request_id] = decision.instance_id
            continue
        shards.setdefault(decision.instance_id, []).append(request)
    if missing:
        unavailable = sorted(set(missing.values()))
        raise InstanceUnavailableError(
            f"{len(missing)} request(s) route to unavailable instances "
            f"{unavailable}; re-routing is forbidden under routing policy "
            f"{policy.version}"
        )
    return shards, decisions


def partition_requests(
    requests: Iterable[Mapping[str, Any]],
    instance_ids: list[str],
    *,
    fixed_instance_count: int,
    id_key: str = "input_id",
) -> dict[str, list[Mapping[str, Any]]]:
    """Single-class partition against a constant modulus.

    ``instance_ids`` is the full fixed roster, not the healthy subset; its
    length must equal ``fixed_instance_count``.
    """
    roster = RoutingClass(
        name="default",
        fixed_instance_count=fixed_instance_count,
        instance_ids=tuple(instance_ids),
    )
    shards: dict[str, list[Mapping[str, Any]]] = {
        instance_id: [] for instance_id in roster.instance_ids
    }
    seen: set[str] = set()
    for request in requests:
        if id_key not in request:
            raise KeyError(f"Missing routing key: {id_key}")
        request_id = str(request[id_key])
        if request_id in seen:
            raise ValueError(f"Duplicate request ID: {request_id}")
        seen.add(request_id)
        index = stable_instance_index(request_id, roster.fixed_instance_count)
        shards[roster.instance_ids[index]].append(request)
    return shards
