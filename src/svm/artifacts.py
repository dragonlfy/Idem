from __future__ import annotations

import difflib
import json
import re
from typing import Any

from svm.cache import canonical_json, sha256_text

_TOKEN = re.compile(r"[A-Za-z0-9_.\-]+")


def parse_artifact(text: str) -> dict[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def text_fingerprint(text: str) -> str:
    return sha256_text(text)


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def jaccard(left: set[Any], right: set[Any]) -> float:
    if not left and not right:
        return 1.0
    return len(left & right) / len(left | right)


def token_jaccard(left: str, right: str) -> float:
    return jaccard(set(tokens(left)), set(tokens(right)))


def sequence_ratio(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()


def text_similarity(left: str, right: str) -> dict[str, float | bool]:
    return {
        "exact": left == right,
        "sequence_ratio": round(sequence_ratio(left, right), 6),
        "token_jaccard": round(token_jaccard(left, right), 6),
    }


# --------------------------------------------------------------- projections
# The "semantic projection" is the part of an artifact a downstream consumer
# acts on. Rewording an evidence string is a text delta; changing a severity, a
# hypothesis ranking or an action target is a decision delta. Stage 3 of the
# delta accounting is exactly the gap between those two.


def project_l1(artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        "health": artifact.get("health"),
        "signal_names": sorted(
            str(signal.get("name"))
            for signal in artifact.get("signals", [])
            if isinstance(signal, dict)
        ),
        "signal_modalities": sorted(
            str(signal.get("modality"))
            for signal in artifact.get("signals", [])
            if isinstance(signal, dict)
        ),
        "data_quality": artifact.get("data_quality"),
        "confidence": artifact.get("confidence"),
    }


def project_l2(artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        "nodes": sorted(str(node) for node in artifact.get("nodes", [])),
        "edges": sorted(
            f"{edge.get('source')}->{edge.get('target')}"
            for edge in artifact.get("edges", [])
            if isinstance(edge, dict)
        ),
    }


def project_l3(artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        "anomalous": artifact.get("anomalous"),
        "severity": artifact.get("severity"),
        "anomaly_types": sorted(str(item) for item in artifact.get("anomaly_types", [])),
        "affected_neighbors": sorted(
            str(item) for item in artifact.get("affected_neighbors", [])
        ),
        "confidence": artifact.get("confidence"),
    }


def project_l4(artifact: dict[str, Any]) -> dict[str, Any]:
    hypotheses = [
        item for item in artifact.get("hypotheses", []) if isinstance(item, dict)
    ]
    ordered = sorted(hypotheses, key=lambda item: item.get("rank", 10**6))
    return {
        "ranking": [str(item.get("service")) for item in ordered],
        "failure_modes": [str(item.get("failure_mode")) for item in ordered],
        "top1": str(ordered[0].get("service")) if ordered else None,
        "confidences": [item.get("confidence") for item in ordered],
    }


def project_l5(artifact: dict[str, Any]) -> dict[str, Any]:
    actions = [item for item in artifact.get("actions", []) if isinstance(item, dict)]
    ordered = sorted(actions, key=lambda item: item.get("priority", 10**6))
    return {
        "targets": [str(item.get("target")) for item in ordered],
        "actions": [str(item.get("action")) for item in ordered],
    }


_PROJECTORS = {
    "L1": project_l1,
    "L2": project_l2,
    "L3": project_l3,
    "L4": project_l4,
    "L5": project_l5,
}


def project(layer: str, text: str) -> dict[str, Any] | None:
    """Decision-relevant projection of an artifact, or None if it will not parse."""
    artifact = parse_artifact(text)
    if artifact is None:
        return None
    return _PROJECTORS[layer](artifact)


def projection_fingerprint(layer: str, text: str) -> str | None:
    projected = project(layer, text)
    if projected is None:
        return None
    return sha256_text(canonical_json(projected))


def projection_similarity(
    layer: str, left: str, right: str
) -> dict[str, float | bool | None]:
    """Field-level agreement between two artifacts of the same layer."""
    left_projection = project(layer, left)
    right_projection = project(layer, right)
    if left_projection is None or right_projection is None:
        return {"parsed": False, "identical": None, "field_agreement": None}
    fields = sorted(set(left_projection) | set(right_projection))
    agreements = [
        1.0 if left_projection.get(field) == right_projection.get(field) else 0.0
        for field in fields
    ]
    return {
        "parsed": True,
        "identical": left_projection == right_projection,
        "field_agreement": round(sum(agreements) / len(agreements), 6),
        "fields_equal": {
            field: left_projection.get(field) == right_projection.get(field)
            for field in fields
        },
    }
