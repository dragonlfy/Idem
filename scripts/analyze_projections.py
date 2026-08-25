#!/usr/bin/env python3
"""Phase 0.8.2 + 0.8.3: projection design and the F4 staleness curve.

Two axes, both measured on the same artifacts:

* **information** — the share of *substantive* edits the projection responds
  to. A projection that never moves is perfectly stable and perfectly useless.
* **stability** — the share of *null* edits (provably scope-local renames) the
  projection ignores. Instability here is pure noise: it forces recomputation
  and, worse, would be scored as a real semantic delta.

The saving ceiling follows from stability on real edits, and 0.8.3 turns it
into the call-reduction curve against B4, which recomputes every candidate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.artifacts import parse_artifact  # noqa: E402
from svm.cache import canonical_json, sha256_text  # noqa: E402
from svm.config import load_config  # noqa: E402

_PY_IMPORT = None
_GO_IMPORT = __import__("re").compile(r'^\s*(?:import\s+)?(?:[\w.]+\s+)?"([^"]+)"', __import__("re").M)
_JS_IMPORT = __import__("re").compile(
    r'(?:from\s+|require\(\s*)[\'"]([^\'"]+)[\'"]', __import__("re").M
)


def static_imports(text: str, language: str) -> frozenset[str]:
    """Import set from the source itself, not from the model.

    The hard-guarantee layer needs the import graph to be exact, so it is
    extracted statically. Measuring it here lets the projection comparison
    credit dependency changes to the channel that actually detects them.
    """
    import ast as _ast
    import re as _re

    if language == "python":
        try:
            tree = _ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            return frozenset()
        names = set()
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, _ast.ImportFrom) and node.module:
                names.add(node.module.split(".")[0])
        return frozenset(names)
    if language == "go":
        return frozenset(_GO_IMPORT.findall(text))
    return frozenset(_JS_IMPORT.findall(text))

STALENESS_POINTS = (0.0, 0.01, 0.05, 0.10, 0.20)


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


def _symbols(artifact: dict[str, Any], normalized: bool) -> list[str]:
    values = [str(item) for item in artifact.get("exported_symbols", []) or []]
    if not normalized:
        return values
    # P2: compare as a set, case-folded and whitespace-trimmed, so a reordering
    # or a stray space is not a decision change.
    return sorted({item.strip().casefold() for item in values if item.strip()})


def _dependencies(artifact: dict[str, Any], normalized: bool) -> list[str]:
    values = [str(item) for item in artifact.get("external_dependencies", []) or []]
    if not normalized:
        return values
    return sorted({item.strip().casefold() for item in values if item.strip()})


def project(name: str, text: str) -> str | None:
    """Fingerprint one artifact under one projection definition."""
    artifact = parse_artifact(text)
    if artifact is None:
        return None
    if name == "P0_full":
        payload = {
            "exported_symbols": sorted(_symbols(artifact, False)),
            "external_dependencies": sorted(_dependencies(artifact, False)),
            "complexity": artifact.get("complexity"),
            "responsibility_count": len(artifact.get("responsibilities", []) or []),
        }
    elif name == "P1_rubric":
        payload = {
            "exported_symbols": sorted(_symbols(artifact, False)),
            "external_dependencies": sorted(_dependencies(artifact, False)),
            "complexity": artifact.get("complexity"),
            "responsibility_band": artifact.get("responsibility_band"),
        }
    elif name == "P2_normalized_sets":
        payload = {
            "exported_symbols": _symbols(artifact, True),
            "external_dependencies": _dependencies(artifact, True),
            "complexity": artifact.get("complexity"),
            "responsibility_band": artifact.get("responsibility_band"),
        }
    elif name == "P3_plus_side_effects":
        payload = {
            "exported_symbols": _symbols(artifact, True),
            "external_dependencies": _dependencies(artifact, True),
            "complexity": artifact.get("complexity"),
            "responsibility_band": artifact.get("responsibility_band"),
            "has_external_side_effects": artifact.get("has_external_side_effects"),
        }
    elif name == "P5_static_deps":
        # Dependencies come from the import graph (static, exact) rather than
        # from the model, so they leave the generated projection entirely. This
        # is also the field the hard-guarantee layer needs to be exact.
        payload = {
            "exported_symbols": _symbols(artifact, True),
            "complexity": artifact.get("complexity"),
            "responsibility_band": artifact.get("responsibility_band"),
            "has_external_side_effects": artifact.get("has_external_side_effects"),
        }
    elif name == "P6_symbols_and_effects":
        payload = {
            "exported_symbols": _symbols(artifact, True),
            "has_external_side_effects": artifact.get("has_external_side_effects"),
        }
    elif name == "P4_surface_only":
        payload = {
            "exported_symbols": _symbols(artifact, True),
            "external_dependencies": _dependencies(artifact, True),
        }
    else:
        raise ValueError(f"Unknown projection: {name}")
    return sha256_text(canonical_json(payload))


PROJECTIONS = (
    "P0_full",
    "P1_rubric",
    "P2_normalized_sets",
    "P3_plus_side_effects",
    "P4_surface_only",
    "P5_static_deps",
    "P6_symbols_and_effects",
)


def f4_curve(stable_rate: float, candidates: int) -> list[dict[str, Any]]:
    """Perfect-oracle skip rate and call reduction against B4.

    B4 refreshes every candidate, so it skips nothing and its call count is the
    candidate count. A perfect oracle first skips everything whose decision is
    unchanged (free), then buys extra skips at the cost of staleness.
    """
    curve = []
    for staleness in STALENESS_POINTS:
        skip = min(1.0, stable_rate + staleness)
        curve.append(
            {
                "staleness_budget": staleness,
                "skip_rate": round(skip, 6),
                "f4_calls_per_candidate": round(1 - skip, 6),
                "call_reduction_vs_b4": (
                    None if skip >= 1.0 else round(1 / (1 - skip), 4)
                ),
                "stale_artifacts": round(staleness * candidates, 2),
            }
        )
    return curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", default="projection_events.json")
    parser.add_argument("--probe", default="projection_probe.json")
    parser.add_argument("--code-events", default="code_delta_events.json")
    parser.add_argument("--repos-dir", default=None)
    parser.add_argument("--output", default="projection_analysis.json")
    args = parser.parse_args()

    config, _ = load_config(args.config)
    work = Path(config["paths"]["work_dir"])
    events = json.loads((work / args.events).read_text(encoding="utf-8"))["events"]
    artifacts = json.loads((work / args.probe).read_text(encoding="utf-8"))["artifacts"]

    usable: list[dict[str, Any]] = []
    excluded = {"missing": 0, "invalid_json": 0, "repaired": 0}
    for event in events:
        before = artifacts.get(event["before_request_id"])
        after = artifacts.get(event["after_request_id"])
        if before is None or after is None:
            excluded["missing"] += 1
            continue
        if not (before["valid_json"] and after["valid_json"]):
            excluded["invalid_json"] += 1
            continue
        if before.get("repaired") or after.get("repaired"):
            excluded["repaired"] += 1
            continue
        usable.append({**event, "before_text": before["output_text"], "after_text": after["output_text"]})

    # Static import sets for the substantive pairs, so a projection that
    # delegates dependencies to the import graph is credited for the changes
    # that channel detects exactly, instead of being scored as less informative.
    import subprocess

    repos_dir = Path(args.repos_dir or work / "code_pilot")
    code_events = json.loads(
        (work / args.code_events).read_text(encoding="utf-8")
    )["events"]
    blob_cache: dict[tuple[str, str], str] = {}

    def blob(repository: str, digest: str) -> str:
        key = (repository, digest)
        if key not in blob_cache:
            blob_cache[key] = subprocess.run(
                ["git", "-C", str(repos_dir / repository), "cat-file", "blob", digest],
                capture_output=True,
            ).stdout.decode("utf-8", "replace")
        return blob_cache[key]

    # Exact join: each event carries the two blob ids it was built from, so a
    # file that changed several times is not collapsed onto its first change.
    import_changed: dict[tuple[str, str], bool] = {}
    for item in usable:
        if item["kind"] != "substantive" or "before_blob" not in item:
            continue
        key = (item["before_blob"], item["after_blob"])
        if key in import_changed:
            continue
        try:
            before = blob(item["repository"], item["before_blob"])
            after = blob(item["repository"], item["after_blob"])
        except Exception:
            continue
        import_changed[key] = static_imports(
            before, item["language"]
        ) != static_imports(after, item["language"])

    substantive = [item for item in usable if item["kind"] == "substantive"]
    null_pairs = [item for item in usable if item["kind"] == "null_rename"]

    report: dict[str, Any] = {}
    for name in PROJECTIONS:
        responded = comparable_substantive = 0
        for item in substantive:
            left, right = project(name, item["before_text"]), project(name, item["after_text"])
            if left is None or right is None:
                continue
            comparable_substantive += 1
            responded += left != right
        ignored = comparable_null = 0
        for item in null_pairs:
            left, right = project(name, item["before_text"]), project(name, item["after_text"])
            if left is None or right is None:
                continue
            comparable_null += 1
            ignored += left == right
        # Combined detection: the projection moved, or the static import graph
        # did. Only meaningful for projections that exclude dependencies.
        delegates_dependencies = name in {"P5_static_deps", "P6_symbols_and_effects"}
        combined_detected = combined_total = 0
        for item in substantive:
            left, right = project(name, item["before_text"]), project(name, item["after_text"])
            if left is None or right is None:
                continue
            flag = import_changed.get(
                (item.get("before_blob"), item.get("after_blob"))
            )
            if flag is None:
                continue
            combined_total += 1
            combined_detected += (left != right) or (delegates_dependencies and flag)
        information = responded / comparable_substantive if comparable_substantive else None
        stability = ignored / comparable_null if comparable_null else None
        # The saving ceiling on real edits: substantive changes whose decision
        # projection did not move.
        saving = (
            (comparable_substantive - responded) / comparable_substantive
            if comparable_substantive
            else None
        )
        report[name] = {
            "delegates_dependencies_to_static_analysis": delegates_dependencies,
            "combined_pairs": combined_total,
            "combined_information": (
                round(combined_detected / combined_total, 6) if combined_total else None
            ),
            "combined_information_ci95": wilson_interval(
                combined_detected, combined_total
            ),
            "substantive_pairs": comparable_substantive,
            "responded": responded,
            "information": None if information is None else round(information, 6),
            "information_ci95": wilson_interval(responded, comparable_substantive),
            "null_pairs": comparable_null,
            "ignored_null": ignored,
            "stability": None if stability is None else round(stability, 6),
            "stability_ci95": wilson_interval(ignored, comparable_null),
            "decision_saving_rate": None if saving is None else round(saving, 6),
            "decision_saving_rate_ci95": wilson_interval(
                comparable_substantive - responded, comparable_substantive
            ),
        }

    # Which individual field actually moves under a null change? This is what
    # tells you where to spend design effort; the projection tables only show
    # the aggregate.
    field_names = [
        "exported_symbols",
        "external_dependencies",
        "complexity",
        "responsibility_band",
        "has_external_side_effects",
        "branch_points",
        "statements",
        "purpose",
    ]
    field_instability = {}
    for field in field_names:
        flipped = counted = 0
        for item in null_pairs:
            left = parse_artifact(item["before_text"])
            right = parse_artifact(item["after_text"])
            if left is None or right is None:
                continue
            counted += 1
            first, second = left.get(field), right.get(field)
            if isinstance(first, list):
                first = sorted(str(value) for value in first)
            if isinstance(second, list):
                second = sorted(str(value) for value in second)
            flipped += first != second
        field_instability[field] = {
            "null_pairs": counted,
            "changed": flipped,
            "instability": round(flipped / counted, 6) if counted else None,
            "instability_ci95": wilson_interval(flipped, counted),
        }

    # 0.8.3: the curve, for the projection with the best stability among those
    # that still respond to most substantive edits.
    # Selection rule: maximise the saving ceiling subject to not detecting
    # fewer substantive edits than the P0 baseline once every channel is
    # counted. An arbitrary information floor would otherwise decide the gate.
    floor = report["P0_full"]["combined_information"] or 0.0
    eligible = {
        name: item
        for name, item in report.items()
        if (item["combined_information"] or 0.0) >= floor
    }
    best = (
        max(eligible, key=lambda name: eligible[name]["decision_saving_rate"] or 0)
        if eligible
        else max(report, key=lambda name: report[name]["stability"] or 0)
    )
    curves = {
        name: f4_curve(item["decision_saving_rate"] or 0.0, item["substantive_pairs"])
        for name, item in report.items()
    }

    payload = {
        "schema_version": 1,
        "excluded_pairs": excluded,
        "usable_pairs": {"substantive": len(substantive), "null_rename": len(null_pairs)},
        "projections": report,
        "field_instability_on_null_changes": field_instability,
        "selected_projection": best,
        "selection_rule": (
            "highest saving ceiling among projections whose combined detection "
            "rate (projection change OR static import change) is at least P0's; "
            "this refuses to buy stability by detecting fewer real edits"
        ),
        "information_floor": floor,
        "f4_curves": curves,
        "gate": {
            "definition": "call_reduction_vs_b4 at 5% staleness",
            "threshold": 2.0,
            "value": next(
                point["call_reduction_vs_b4"]
                for point in curves[best]
                if point["staleness_budget"] == 0.05
            ),
        },
    }
    payload["gate"]["passes"] = bool(
        payload["gate"]["value"] is not None and payload["gate"]["value"] >= 2.0
    )
    output = work / args.output
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    for name, item in report.items():
        print(
            f"{name:22s} info={item['information']} stab={item['stability']} "
            f"saving={item['decision_saving_rate']}",
            flush=True,
        )
    print(f"selected={best} gate={payload['gate']}")
    print(output)


if __name__ == "__main__":
    main()
