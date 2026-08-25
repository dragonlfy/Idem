#!/usr/bin/env python3
"""Re-pin an event set to a different instance count, optionally subsetting.

Pair-stable routing is relative to FIXED_INSTANCE_COUNT: ids chosen so that a
pair lands on one instance out of 8 do not generally co-locate on one instance
out of 4. Prompts are unaffected because the request id never enters a prompt,
so re-pinning is a pure relabelling and the artifacts remain comparable.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.cache import sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.inference import pair_stable_request_id, stable_instance_index  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="delta_events.json")
    parser.add_argument("--null-limit", type=int, default=None)
    parser.add_argument("--substantive-limit", type=int, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    instances = int(config["inference"]["data_parallel"]["fixed_instance_count"])
    payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    by_id = {item["request_id"]: item["request"] for item in payload["requests"]}

    limits = {"null_rename": args.null_limit, "substantive": args.substantive_limit}
    taken = Counter()
    events: list[dict[str, Any]] = []
    requests: dict[str, dict[str, Any]] = {}

    for event in payload["events"]:
        kind = event["kind"]
        limit = limits.get(kind)
        if limit is not None and taken[kind] >= limit:
            continue
        target = stable_instance_index(
            f"{kind}:{event['repository']}:{event['path']}:{event['before_request_id']}",
            instances,
        )
        item = dict(event)
        for side in ("before", "after"):
            old_id = event[f"{side}_request_id"]
            request = dict(by_id[old_id])
            body = "\n".join(message["content"] for message in request["messages"])
            new_id = pair_stable_request_id(
                f"C1:{event['repository']}:{event['path']}@{sha256_text(body)[:12]}",
                target,
                instances,
            )
            request["request_id"] = new_id
            requests[new_id] = request
            item[f"{side}_request_id"] = new_id
        events.append(item)
        taken[kind] += 1

    # Verify the property we are re-establishing.
    bad = sum(
        1
        for event in events
        if stable_instance_index(event["before_request_id"], instances)
        != stable_instance_index(event["after_request_id"], instances)
    )
    out = {
        **{key: value for key, value in payload.items() if key not in {"events", "requests"}},
        "repinned_instance_count": instances,
        "counts": dict(taken),
        "events": events,
        "requests": [
            {"request_id": key, "request": value} for key, value in sorted(requests.items())
        ],
        "distinct_prompts": len(requests),
        "cross_instance_pairs_remaining": bad,
    }
    output = work / args.output
    output.write_text(
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(
        f"instances={instances} events={len(events)} {dict(taken)} "
        f"prompts={len(requests)} cross_instance_pairs={bad} -> {output}"
    )


if __name__ == "__main__":
    main()
