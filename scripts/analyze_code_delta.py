#!/usr/bin/env python3
"""Phase 0.7.1 analysis: code-side three-stage delta, decomposed by change type.

Stage 1 is already known from the pilot (98.74% of logical calls have a
byte-identical prompt because the file did not change). This measures stages 2
and 3 on the calls whose prompt did change, and splits them by what kind of
edit caused the change.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.artifacts import parse_artifact, projection_similarity, text_similarity  # noqa: E402
from svm.cache import canonical_json, sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.inference import RoutingPolicy  # noqa: E402


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Wilson score interval: usable at the small n some categories have."""
    if total == 0:
        return None
    phat = successes / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    margin = (
        z
        * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5)
        / denominator
    )
    return [round(max(0.0, centre - margin), 6), round(min(1.0, centre + margin), 6)]


def project_c1(text: str) -> str | None:
    """Decision-relevant projection of a C1 file artifact.

    ``purpose`` and the free-text responsibilities are prose; what a downstream
    consumer keys on is the symbol surface, the dependencies and the complexity
    verdict.
    """
    artifact = parse_artifact(text)
    if artifact is None:
        return None
    return sha256_text(
        canonical_json(
            {
                "exported_symbols": sorted(
                    str(item) for item in artifact.get("exported_symbols", [])
                ),
                "external_dependencies": sorted(
                    str(item) for item in artifact.get("external_dependencies", [])
                ),
                "complexity": artifact.get("complexity"),
                "responsibility_count": len(artifact.get("responsibilities", []) or []),
            }
        )
    )


# What a downstream consumer keys on is a design choice, and the measured
# saving depends heavily on it. Reporting one number would hide that, so every
# projection below is reported side by side.
DECISION_PROJECTIONS = {
    "full": ("exported_symbols", "external_dependencies", "complexity", "responsibility_count"),
    "strict": ("exported_symbols", "external_dependencies", "complexity"),
    "surface": ("exported_symbols", "external_dependencies"),
    "symbols_only": ("exported_symbols",),
}


def project_fields(text: str, fields: tuple[str, ...]) -> str | None:
    artifact = parse_artifact(text)
    if artifact is None:
        return None
    payload: dict[str, Any] = {}
    if "exported_symbols" in fields:
        payload["exported_symbols"] = sorted(
            str(item) for item in artifact.get("exported_symbols", [])
        )
    if "external_dependencies" in fields:
        payload["external_dependencies"] = sorted(
            str(item) for item in artifact.get("external_dependencies", [])
        )
    if "complexity" in fields:
        payload["complexity"] = artifact.get("complexity")
    if "responsibility_count" in fields:
        payload["responsibility_count"] = len(artifact.get("responsibilities", []) or [])
    return sha256_text(canonical_json(payload))


def projection_sensitivity(
    events: list[dict[str, Any]], artifacts: dict[str, Any]
) -> dict[str, Any]:
    """Decision-stable rate under each candidate downstream projection."""
    result = {}
    for name, fields in DECISION_PROJECTIONS.items():
        stable = total = 0
        for event in events:
            if not event.get("usable") or not event.get("prompt_changed"):
                continue
            before = project_fields(
                artifacts[event["before_request_id"]]["output_text"], fields
            )
            after = project_fields(
                artifacts[event["after_request_id"]]["output_text"], fields
            )
            if before is None or after is None:
                continue
            total += 1
            stable += before == after
        result[name] = {
            "fields": list(fields),
            "pairs": total,
            "decision_stable": stable,
            "decision_saving_rate": round(stable / total, 6) if total else None,
            "decision_saving_rate_ci95": wilson_interval(stable, total),
        }
    return result


def summarize_group(events: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [event for event in events if event.get("usable")]
    if not usable:
        return {"events": len(events), "usable": 0}
    prompt_changed = [event for event in usable if event["prompt_changed"]]
    text_changed = [event for event in prompt_changed if event["text_changed"]]
    decision_changed = [
        event for event in text_changed if event["decision_changed"] is True
    ]
    text_stable = len(prompt_changed) - len(text_changed)
    decision_stable = len(prompt_changed) - len(decision_changed)
    return {
        "events": len(events),
        "usable": len(usable),
        "prompt_changed": len(prompt_changed),
        "stage2_text_changed": len(text_changed),
        "stage2_rate": (
            round(len(text_changed) / len(prompt_changed), 6) if prompt_changed else None
        ),
        "stage2_rate_ci95": wilson_interval(len(text_changed), len(prompt_changed)),
        "stage3_decision_changed": len(decision_changed),
        "stage3_rate": (
            round(len(decision_changed) / len(text_changed), 6) if text_changed else None
        ),
        "text_stable_within_prompt_changed": text_stable,
        "text_saving_rate": (
            round(text_stable / len(prompt_changed), 6) if prompt_changed else None
        ),
        "decision_stable_within_prompt_changed": decision_stable,
        # The headline: share of recomputations that a perfect semantic filter
        # could have skipped without changing any downstream decision.
        "decision_saving_rate": (
            round(decision_stable / len(prompt_changed), 6) if prompt_changed else None
        ),
        "decision_saving_rate_ci95": wilson_interval(
            decision_stable, len(prompt_changed)
        ),
        "median_text_similarity": (
            round(
                sorted(event["sequence_ratio"] for event in prompt_changed)[
                    len(prompt_changed) // 2
                ],
                6,
            )
            if prompt_changed
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="code_delta_events.json")
    parser.add_argument("--probe", default="code_delta_probe.json")
    parser.add_argument("--output", default="code_delta_analysis.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    policy = RoutingPolicy.from_config(config)
    work = Path(config["paths"]["work_dir"])
    events_payload = json.loads((work / args.events).read_text(encoding="utf-8"))
    probe = json.loads((work / args.probe).read_text(encoding="utf-8"))
    artifacts = probe["artifacts"]

    def evaluate(event: dict[str, Any]) -> dict[str, Any]:
        before = artifacts.get(event["before_request_id"])
        after = artifacts.get(event["after_request_id"])
        record = dict(event)
        if before is None or after is None:
            record["usable"] = False
            record["reason"] = "missing artifact"
            return record
        if not (before["valid_json"] and after["valid_json"]):
            record["usable"] = False
            record["reason"] = "invalid JSON artifact"
            return record
        # A JSON-repaired side answers the repair prompt rather than the file
        # prompt, and runs under its own request id and therefore its own
        # instance. Including it would measure the repair, not the edit.
        repaired = [
            side
            for side, item, request_id in (
                ("before", before, event["before_request_id"]),
                ("after", after, event["after_request_id"]),
            )
            if item.get(
                "repaired",
                str(item["routed_instance_id"])
                != policy.route(request_id, int(item["input_tokens"])).instance_id,
            )
        ]
        if repaired:
            record["usable"] = False
            record["reason"] = f"json-repaired side: {','.join(repaired)}"
            return record
        similarity = text_similarity(before["output_text"], after["output_text"])
        projection = projection_similarity  # kept for symmetry with ops analysis
        del projection
        before_decision = project_c1(before["output_text"])
        after_decision = project_c1(after["output_text"])
        record.update(
            {
                "usable": True,
                "prompt_changed": before["rendered_prompt_sha256"]
                != after["rendered_prompt_sha256"],
                "text_changed": before["output_text"] != after["output_text"],
                "decision_changed": (
                    None
                    if before_decision is None or after_decision is None
                    else before_decision != after_decision
                ),
                "sequence_ratio": float(similarity["sequence_ratio"]),
                "token_jaccard": float(similarity["token_jaccard"]),
                "before_instance": before["routed_instance_id"],
                "after_instance": after["routed_instance_id"],
                "same_instance": policy.route(
                    event["before_request_id"], int(before["input_tokens"])
                ).instance_id
                == policy.route(
                    event["after_request_id"], int(after["input_tokens"])
                ).instance_id,
            }
        )
        return record

    real = [evaluate(event) for event in events_payload["events"]]
    synthetic = [evaluate(event) for event in events_payload["synthetic_events"]]

    by_type: dict[str, list[dict[str, Any]]] = {}
    for event in real:
        by_type.setdefault(event["change_type"], []).append(event)
    synthetic_by_type: dict[str, list[dict[str, Any]]] = {}
    for event in synthetic:
        synthetic_by_type.setdefault(event["change_type"], []).append(event)

    by_repository: dict[str, list[dict[str, Any]]] = {}
    for event in real:
        by_repository.setdefault(event["repository"], []).append(event)

    # Cosmetic edits are the diagnostic: if these do not survive, the artifact
    # granularity or the prompt is wrong, not the workload.
    cosmetic = [
        event
        for event in real + synthetic
        if event["change_type"] in ("whitespace_only", "comment_only")
    ]
    substantive = [
        event
        for event in real
        if event["change_type"] in ("logic_change", "addition_only", "deletion_only")
    ]

    excluded = [
        event for event in real + synthetic if not event.get("usable")
    ]
    payload = {
        "schema_version": 1,
        "probe": str(work / args.probe),
        "excluded_pairs": {
            "count": len(excluded),
            "reasons": {
                reason: sum(1 for item in excluded if item.get("reason") == reason)
                for reason in sorted({item.get("reason", "?") for item in excluded})
            },
        },
        "stage1_from_pilot": {
            "note": "prompt-hash hit rate over all logical calls, from 0.6.4c",
            "hit_rate": 0.987448,
        },
        "overall_real_history": summarize_group(real),
        "overall_synthetic": summarize_group(synthetic),
        "cosmetic_pooled": summarize_group(cosmetic),
        "substantive_real": summarize_group(substantive),
        "by_change_type_real": {
            key: summarize_group(value) for key, value in sorted(by_type.items())
        },
        "by_change_type_synthetic": {
            key: summarize_group(value)
            for key, value in sorted(synthetic_by_type.items())
        },
        "projection_sensitivity": {
            "cosmetic": projection_sensitivity(cosmetic, artifacts),
            "substantive_real": projection_sensitivity(substantive, artifacts),
            "overall_real": projection_sensitivity(real, artifacts),
        },
        "by_repository_real": {
            key: summarize_group(value) for key, value in sorted(by_repository.items())
        },
        "events": real,
        "synthetic_events": synthetic,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
