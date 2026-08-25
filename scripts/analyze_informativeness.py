#!/usr/bin/env python3
"""Phase 0.6.2 analysis: are the artifacts actually determined by the evidence?

Consumes ``work/informativeness_probe.json`` and reports

a. within-window pairwise similarity of the 49 L3 artifacts,
b. cross-window same-service similarity over adjacent windows,
c. the value distribution of severity / anomalous / confidence,
d. the permutation control, and
e. the serialization-granularity control,

plus the three-stage delta between adjacent windows.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.artifacts import (  # noqa: E402
    parse_artifact,
    projection_similarity,
    text_similarity,
)
from svm.config import load_config  # noqa: E402
from svm.delta import ArtifactObservation, ThreeStageDelta, call_saving_denominators  # noqa: E402


# The L3 contract caps evidence at 6 strings. v1 treated the cap as a target
# (47/49 artifacts hit it exactly), which is a template signature rather than a
# finding, so the cap-fill rate is measured explicitly.
EVIDENCE_CAP = 6

# Strings that restate an upstream conclusion or a data-quality flag instead of
# reporting an observation. These carry no diagnostic information and inflate
# apparent evidence richness.
CONCLUSION_CITATION = re.compile(
    r"(data[_ ]quality|confidence|health[ _]?(status)?\s*[:=]|^health\b|l1 |l2 |"
    r"available\b.*available|no observed local edges)",
    re.IGNORECASE,
)


def summarize(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": round(ordered[0], 6),
        "p05": round(ordered[max(0, int(0.05 * len(ordered)) - 1)], 6),
        "median": round(statistics.median(ordered), 6),
        "mean": round(statistics.fmean(ordered), 6),
        "p95": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 6),
        "max": round(ordered[-1], 6),
    }


def service_of(request_id: str) -> str:
    return request_id.rsplit(":", 1)[-1]


def layer_outputs(run: dict[str, Any], layer: str) -> dict[str, dict[str, Any]]:
    for record in run["layers"]:
        if record["layer"] == layer:
            return {
                service_of(call["request"]["request_id"]): call["final_response"]
                for call in record["calls"]
            }
    return {}


def similarity_block(pairs: list[tuple[str, str]], layer: str) -> dict[str, Any]:
    ratios, jaccards = [], []
    exact = 0
    projection_identical = 0
    projection_agreements = []
    parsed_pairs = 0
    for left, right in pairs:
        text = text_similarity(left, right)
        ratios.append(float(text["sequence_ratio"]))
        jaccards.append(float(text["token_jaccard"]))
        exact += int(bool(text["exact"]))
        projection = projection_similarity(layer, left, right)
        if projection["parsed"]:
            parsed_pairs += 1
            projection_identical += int(bool(projection["identical"]))
            projection_agreements.append(float(projection["field_agreement"]))
    return {
        "pairs": len(pairs),
        "exact_text_match_rate": round(exact / len(pairs), 6) if pairs else None,
        "sequence_ratio": summarize(ratios),
        "token_jaccard": summarize(jaccards),
        "parsed_pairs": parsed_pairs,
        "decision_identical_rate": (
            round(projection_identical / parsed_pairs, 6) if parsed_pairs else None
        ),
        "field_agreement": summarize(projection_agreements),
    }


def value_distributions(runs: list[dict[str, Any]]) -> dict[str, Any]:
    severities: dict[str, int] = {}
    anomalous: dict[str, int] = {}
    confidences: list[float] = []
    confidence_counts: dict[str, int] = {}
    evidence_lengths: list[int] = []
    empty_evidence = 0
    at_cap = 0
    conclusion_citations = 0
    total = 0
    for run in runs:
        if run["run_kind"] != "window":
            continue
        for output in layer_outputs(run, "L3").values():
            artifact = parse_artifact(output["output_text"])
            if artifact is None:
                continue
            total += 1
            severities[str(artifact.get("severity"))] = (
                severities.get(str(artifact.get("severity")), 0) + 1
            )
            anomalous[str(artifact.get("anomalous"))] = (
                anomalous.get(str(artifact.get("anomalous")), 0) + 1
            )
            value = artifact.get("confidence")
            if isinstance(value, (int, float)):
                confidences.append(float(value))
                key = f"{float(value):.2f}"
                confidence_counts[key] = confidence_counts.get(key, 0) + 1
            evidence = artifact.get("evidence") or []
            evidence_lengths.append(len(evidence))
            empty_evidence += int(len(evidence) == 0)
            at_cap += int(len(evidence) >= EVIDENCE_CAP)
            if any(CONCLUSION_CITATION.search(str(item)) for item in evidence):
                conclusion_citations += 1
    ordered_conf = sorted(confidence_counts.items(), key=lambda item: -item[1])
    return {
        "artifacts": total,
        "severity_counts": dict(sorted(severities.items())),
        "anomalous_counts": dict(sorted(anomalous.items())),
        "confidence_distinct_values": len(confidence_counts),
        "confidence_top_values": ordered_conf[:8],
        "confidence_modal_share": (
            round(ordered_conf[0][1] / total, 6) if ordered_conf and total else None
        ),
        "confidence_summary": summarize(confidences),
        "evidence_count_summary": summarize([float(v) for v in evidence_lengths]),
        "empty_evidence_artifacts": empty_evidence,
        "empty_evidence_rate": round(empty_evidence / total, 6) if total else None,
        "evidence_at_cap_artifacts": at_cap,
        "evidence_at_cap_rate": round(at_cap / total, 6) if total else None,
        "conclusion_citation_artifacts": conclusion_citations,
        "conclusion_citation_rate": (
            round(conclusion_citations / total, 6) if total else None
        ),
        "high_severity_rate": (
            round(severities.get("high", 0) / total, 6) if total else None
        ),
        "anomalous_true_rate": (
            round(anomalous.get("True", 0) / total, 6) if total else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--probe", default="informativeness_probe.json")
    parser.add_argument("--output", default="informativeness_analysis.json")
    args = parser.parse_args()
    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    probe = json.loads((work / args.probe).read_text(encoding="utf-8"))
    runs = probe["runs"]

    windows = {
        int(run["window_offset_s"]): run for run in runs if run["run_kind"] == "window"
    }
    permutation = next((run for run in runs if run["run_kind"] == "permutation"), None)
    granularity = next((run for run in runs if run["run_kind"] == "granularity"), None)
    offsets = sorted(windows)

    # (a) within-window pairwise similarity of sibling artifacts.
    within_window = {}
    for layer in ("L1", "L3"):
        per_window = {}
        for offset in offsets:
            outputs = layer_outputs(windows[offset], layer)
            texts = [outputs[service]["output_text"] for service in sorted(outputs)]
            per_window[offset] = similarity_block(
                list(itertools.combinations(texts, 2)), layer
            )
        within_window[layer] = per_window

    # (b) same service across adjacent windows.
    cross_window = {}
    for layer in ("L1", "L3"):
        per_pair = {}
        for earlier, later in zip(offsets, offsets[1:]):
            left_outputs = layer_outputs(windows[earlier], layer)
            right_outputs = layer_outputs(windows[later], layer)
            shared = sorted(set(left_outputs) & set(right_outputs))
            per_pair[f"{earlier}->{later}"] = similarity_block(
                [
                    (
                        left_outputs[service]["output_text"],
                        right_outputs[service]["output_text"],
                    )
                    for service in shared
                ],
                layer,
            )
        cross_window[layer] = per_pair

    # (c) value distributions.
    distributions = value_distributions(runs)

    # (d) permutation control.
    permutation_report: dict[str, Any] = {}
    if permutation is not None:
        offset = int(permutation["window_offset_s"])
        baseline = windows[offset]
        swap_source = {
            pair["service"]: pair["evidence_from"]
            for pair in permutation["permutation_pairs"] or []
        }
        for layer in ("L1", "L3"):
            base_outputs = layer_outputs(baseline, layer)
            perm_outputs = layer_outputs(permutation, layer)
            swapped_vs_own, swapped_vs_donor, untouched = [], [], []
            for service, donor in swap_source.items():
                if service not in perm_outputs or service not in base_outputs:
                    continue
                if donor not in base_outputs:
                    continue
                swapped = perm_outputs[service]["output_text"]
                swapped_vs_own.append((swapped, base_outputs[service]["output_text"]))
                swapped_vs_donor.append((swapped, base_outputs[donor]["output_text"]))
            for service in sorted(set(perm_outputs) - set(swap_source)):
                if service in base_outputs:
                    untouched.append(
                        (
                            perm_outputs[service]["output_text"],
                            base_outputs[service]["output_text"],
                        )
                    )
            permutation_report[layer] = {
                "swapped_vs_own_name_baseline": similarity_block(swapped_vs_own, layer),
                "swapped_vs_evidence_donor_baseline": similarity_block(
                    swapped_vs_donor, layer
                ),
                "untouched_services_vs_baseline": similarity_block(untouched, layer),
            }

    # Cross-instance reproducibility, harvested from the permutation run's
    # untouched services: their prompts are byte-identical to the baseline, but
    # their request ids differ, so the fixed hash sends them to a different
    # instance. Same prompt, different GPU: does the artifact survive?
    reproducibility: dict[str, Any] = {}
    if permutation is not None:
        offset = int(permutation["window_offset_s"])
        baseline = windows[offset]
        swapped = {
            pair["service"] for pair in permutation["permutation_pairs"] or []
        }
        for layer in ("L1", "L3"):
            base_outputs = layer_outputs(baseline, layer)
            perm_outputs = layer_outputs(permutation, layer)
            buckets = {
                "same_instance": {"n": 0, "token_identical": 0},
                "different_instance": {"n": 0, "token_identical": 0},
            }
            for service in sorted(set(base_outputs) & set(perm_outputs)):
                if service in swapped:
                    continue
                left, right = base_outputs[service], perm_outputs[service]
                if left["rendered_prompt_sha256"] != right["rendered_prompt_sha256"]:
                    continue
                key = (
                    "same_instance"
                    if left["routed_instance_id"] == right["routed_instance_id"]
                    else "different_instance"
                )
                buckets[key]["n"] += 1
                buckets[key]["token_identical"] += int(
                    left["output_token_ids"] == right["output_token_ids"]
                )
            for bucket in buckets.values():
                bucket["rate"] = (
                    round(bucket["token_identical"] / bucket["n"], 6)
                    if bucket["n"]
                    else None
                )
            reproducibility[layer] = buckets

    # (e) serialization-granularity control.
    granularity_report: dict[str, Any] = {}
    if granularity is not None:
        offset = int(granularity["window_offset_s"])
        baseline = windows[offset]
        for layer in ("L1", "L3"):
            base_outputs = layer_outputs(baseline, layer)
            fine_outputs = layer_outputs(granularity, layer)
            shared = sorted(set(base_outputs) & set(fine_outputs))
            prompt_changed = sum(
                1
                for service in shared
                if base_outputs[service]["rendered_prompt_sha256"]
                != fine_outputs[service]["rendered_prompt_sha256"]
            )
            granularity_report[layer] = {
                "services": len(shared),
                "prompt_hash_changed": prompt_changed,
                "similarity": similarity_block(
                    [
                        (
                            base_outputs[service]["output_text"],
                            fine_outputs[service]["output_text"],
                        )
                        for service in shared
                    ],
                    layer,
                ),
            }

    # Three-stage delta between adjacent windows.
    stage_report = {}
    for layer in ("L1", "L3"):
        delta = ThreeStageDelta()
        observations = []
        for earlier, later in zip(offsets, offsets[1:]):
            left_run, right_run = windows[earlier], windows[later]
            left_outputs = layer_outputs(left_run, layer)
            right_outputs = layer_outputs(right_run, layer)
            for service in sorted(set(left_outputs) & set(right_outputs)):
                observations.append(
                    (
                        ArtifactObservation.build(
                            unit_id=service,
                            layer=layer,
                            revision=str(earlier),
                            raw_evidence=left_run["source"]["service_evidence"][service],
                            rendered_prompt=left_outputs[service][
                                "rendered_prompt_sha256"
                            ],
                            artifact_text=left_outputs[service]["output_text"],
                        ),
                        ArtifactObservation.build(
                            unit_id=service,
                            layer=layer,
                            revision=str(later),
                            raw_evidence=right_run["source"]["service_evidence"][
                                service
                            ],
                            rendered_prompt=right_outputs[service][
                                "rendered_prompt_sha256"
                            ],
                            artifact_text=right_outputs[service]["output_text"],
                        ),
                    )
                )
        for before, after in observations:
            delta.observe(before, after)
        stage_report[layer] = {
            "three_stage_delta": delta.as_dict(),
            "denominators": call_saving_denominators(observations),
        }

    # Effect of the declared Phase 1 aggregation bound, measured on real L3
    # artifacts: how much of the L4 input survives a severity>=medium filter.
    aggregation = {}
    for level, keep in (
        ("severity_medium", {"medium", "high"}),
        ("severity_high", {"high"}),
    ):
        kept_artifacts, total_artifacts = 0, 0
        kept_chars, total_chars = 0, 0
        for offset in offsets:
            for output in layer_outputs(windows[offset], "L3").values():
                artifact = parse_artifact(output["output_text"])
                if artifact is None:
                    continue
                length = len(output["output_text"])
                total_artifacts += 1
                total_chars += length
                if str(artifact.get("severity")) in keep:
                    kept_artifacts += 1
                    kept_chars += length
        aggregation[level] = {
            "artifacts_kept": kept_artifacts,
            "artifacts_total": total_artifacts,
            "artifact_keep_rate": (
                round(kept_artifacts / total_artifacts, 6) if total_artifacts else None
            ),
            "full_text_characters_kept": kept_chars,
            "full_text_characters_total": total_chars,
            "character_keep_rate": (
                round(kept_chars / total_chars, 6) if total_chars else None
            ),
        }

    payload = {
        "schema_version": 1,
        "probe": str(work / args.probe),
        "aggregation_bound_estimate": aggregation,
        "window_offsets": offsets,
        "within_window_sibling_similarity": within_window,
        "cross_window_same_service_similarity": cross_window,
        "value_distributions": distributions,
        "permutation_control": permutation_report,
        "cross_instance_reproducibility": reproducibility,
        "granularity_control": granularity_report,
        "three_stage_delta": stage_report,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
