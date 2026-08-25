#!/usr/bin/env python3
"""Phase 0.7.2/0.7.3/0.7.4 analysis: three-stage delta across the sweep matrix.

For each condition the adjacent-window pairs of each service give one delta
observation. Because every window of a service within a condition ran on one
pinned instance, a difference here is attributable to the input, not to which
GPU answered.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.artifacts import projection_fingerprint  # noqa: E402
from svm.cache import canonical_json, sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402
from svm.delta import ArtifactObservation, ThreeStageDelta  # noqa: E402


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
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


def service_of(request_id: str) -> str:
    return request_id.rsplit(":", 1)[-1]


def layer_outputs(
    window: dict[str, Any], layer: str, drop_repaired: bool = True
) -> dict[str, dict[str, Any]]:
    """Artifacts by service, with JSON-repaired ones dropped by default.

    A repaired artifact is the answer to the repair prompt: its recorded input
    is the invalid candidate, not the window evidence, and its prompt hash is
    the repair prompt's. Including it silently corrupts both the stage-1
    absorption rate and the stage-2 denominator.
    """
    for record in window["layers"]:
        if record["layer"] != layer:
            continue
        outputs = {}
        for call in record["calls"]:
            response = call["final_response"]
            if drop_repaired and response.get("repaired_after_validation_failure"):
                continue
            outputs[service_of(call["request"]["request_id"])] = response
        return outputs
    return {}


def repaired_counts(window: dict[str, Any], layer: str) -> tuple[int, int]:
    for record in window["layers"]:
        if record["layer"] == layer:
            repaired = sum(
                1
                for call in record["calls"]
                if call["final_response"].get("repaired_after_validation_failure")
            )
            return repaired, len(record["calls"])
    return 0, 0


def has_evidence(evidence: dict[str, Any]) -> bool:
    """True when the window actually observed something for this service.

    A window past the end of a recording yields empty evidence for every
    service; the artifacts then agree trivially and would be counted as
    "semantically stable", inflating the saving rate with no data behind it.
    """
    if evidence.get("metrics"):
        return True
    logs = evidence.get("logs") or {}
    traces = evidence.get("traces") or {}
    return bool(logs.get("event_count")) or bool(traces.get("span_count"))


def analyze_condition(condition: dict[str, Any], layer: str) -> dict[str, Any]:
    windows = condition["windows"]
    empty_windows = sum(
        1
        for window in windows
        if not any(
            has_evidence(evidence)
            for evidence in window["source"]["service_evidence"].values()
        )
    )
    repaired_total = sum(repaired_counts(window, layer)[0] for window in windows)
    calls_total = sum(repaired_counts(window, layer)[1] for window in windows)
    delta = ThreeStageDelta()
    observations: list[tuple[ArtifactObservation, ArtifactObservation]] = []
    raw_identical = 0
    prompt_identical = 0
    total_pairs = 0
    skipped_empty = 0

    for earlier, later in zip(windows, windows[1:]):
        left_outputs = layer_outputs(earlier, layer)
        right_outputs = layer_outputs(later, layer)
        left_evidence = earlier["source"]["service_evidence"]
        right_evidence = later["source"]["service_evidence"]
        for service in sorted(set(left_outputs) & set(right_outputs)):
            if service not in left_evidence or service not in right_evidence:
                continue
            # Both sides must have observed something, or the comparison is
            # between two "nothing happened" artifacts.
            if not (
                has_evidence(left_evidence[service])
                and has_evidence(right_evidence[service])
            ):
                skipped_empty += 1
                continue
            before = ArtifactObservation.build(
                unit_id=service,
                layer=layer,
                revision="before",
                raw_evidence=left_evidence[service],
                rendered_prompt=left_outputs[service]["rendered_prompt_sha256"],
                artifact_text=left_outputs[service]["output_text"],
            )
            after = ArtifactObservation.build(
                unit_id=service,
                layer=layer,
                revision="after",
                raw_evidence=right_evidence[service],
                rendered_prompt=right_outputs[service]["rendered_prompt_sha256"],
                artifact_text=right_outputs[service]["output_text"],
            )
            total_pairs += 1
            raw_identical += before.raw_hash == after.raw_hash
            prompt_identical += before.prompt_hash == after.prompt_hash
            delta.observe(before, after)
            observations.append((before, after))

    report = delta.as_dict()
    stage2 = report["stages"]["prompt_to_artifact_text"]
    stage3 = report["stages"]["artifact_text_to_decision"]

    # The saving ceiling: prompt changed, but no decision field moved.
    decision_stable = 0
    prompt_changed = 0
    for before, after in observations:
        if before.prompt_hash == after.prompt_hash:
            continue
        prompt_changed += 1
        if (
            before.decision_hash is not None
            and after.decision_hash is not None
            and before.decision_hash == after.decision_hash
        ):
            decision_stable += 1

    return {
        "layer": layer,
        "pairs": total_pairs,
        "windows_without_any_data": empty_windows,
        "pairs_skipped_empty_evidence": skipped_empty,
        "condition_valid": empty_windows == 0 and total_pairs > 0,
        "json_repaired_calls": repaired_total,
        "total_calls": calls_total,
        "repair_rate": round(repaired_total / calls_total, 6) if calls_total else None,
        "raw_identical": raw_identical,
        "stage1_absorption_rate": (
            round(prompt_identical / total_pairs, 6) if total_pairs else None
        ),
        "exact_cache_hits": prompt_identical,
        "stage2": stage2,
        "stage2_ci95": wilson_interval(stage2["numerator"], stage2["denominator"]),
        "stage3": stage3,
        "decision_stable_within_prompt_changed": decision_stable,
        "decision_saving_rate": (
            round(decision_stable / prompt_changed, 6) if prompt_changed else None
        ),
        "decision_saving_rate_ci95": wilson_interval(decision_stable, prompt_changed),
        # Counting exact hits as savings too: what an incremental scheme skips
        # relative to recomputing every window.
        "total_skippable_rate": (
            round((prompt_identical + decision_stable) / total_pairs, 6)
            if total_pairs
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--probe", default="ops_sweep_probe.json")
    parser.add_argument("--output", default="ops_sweep_analysis.json")
    args = parser.parse_args()
    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    probe = json.loads((work / args.probe).read_text(encoding="utf-8"))

    conditions = []
    for condition in probe["conditions"]:
        entry = {
            "segment": condition["segment"],
            "slide_s": condition["slide_s"],
            "precision": condition["precision"],
            "raw_overlap_fraction": condition["raw_overlap_fraction"],
            "windows": len(condition["windows"]),
            "layers": {
                layer: analyze_condition(condition, layer) for layer in ("L1", "L3")
            },
        }
        conditions.append(entry)

    # Decision agreement against the full-precision run at the same slide, so
    # the precision axis is reported as "did coarsening change the answer?"
    # rather than only as "did it change the prompt?".
    baseline_by_slide = {
        (item["segment"], item["slide_s"]): item
        for item in probe["conditions"]
        if item["precision"] == "full"
    }
    precision_effect = []
    for condition in probe["conditions"]:
        if condition["precision"] == "full":
            continue
        baseline = baseline_by_slide.get((condition["segment"], condition["slide_s"]))
        if baseline is None:
            continue
        for layer in ("L1", "L3"):
            agree = compared = 0
            for base_window, window in zip(baseline["windows"], condition["windows"]):
                base_outputs = layer_outputs(base_window, layer)
                outputs = layer_outputs(window, layer)
                for service in sorted(set(base_outputs) & set(outputs)):
                    left = projection_fingerprint(
                        layer, base_outputs[service]["output_text"]
                    )
                    right = projection_fingerprint(layer, outputs[service]["output_text"])
                    if left is None or right is None:
                        continue
                    compared += 1
                    agree += left == right
            precision_effect.append(
                {
                    "segment": condition["segment"],
                    "slide_s": condition["slide_s"],
                    "precision": condition["precision"],
                    "layer": layer,
                    "compared": compared,
                    "decision_agreement_with_full": (
                        round(agree / compared, 6) if compared else None
                    ),
                    "decision_agreement_ci95": wilson_interval(agree, compared),
                }
            )

    # Prompt-size effect of coarsening, which is a budget input as well.
    prompt_sizes = []
    for condition in probe["conditions"]:
        for layer in ("L1", "L3"):
            tokens = [
                call["initial_response"]["input_tokens"]
                for window in condition["windows"]
                for record in window["layers"]
                if record["layer"] == layer
                for call in record["calls"]
            ]
            if tokens:
                prompt_sizes.append(
                    {
                        "segment": condition["segment"],
                        "slide_s": condition["slide_s"],
                        "precision": condition["precision"],
                        "layer": layer,
                        "median_input_tokens": statistics.median(tokens),
                        "mean_input_tokens": round(statistics.fmean(tokens), 1),
                    }
                )

    payload = {
        "schema_version": 1,
        "probe": str(work / args.probe),
        "conditions": conditions,
        "precision_effect_vs_full": precision_effect,
        "prompt_sizes": prompt_sizes,
    }
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
