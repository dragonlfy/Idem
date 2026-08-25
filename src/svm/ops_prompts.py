from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def compact_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


SYSTEM_PREFIX = (
    "You are a deterministic component in the SVM AIOps workflow. "
    "Use only the supplied evidence, preserve unavailable modalities as unavailable, "
    "and return exactly one valid compact JSON object without Markdown or prose."
)


def _request(request_id: str, layer: str, user: str) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "layer": layer,
        "messages": [
            {"role": "system", "content": SYSTEM_PREFIX},
            {"role": "user", "content": user},
        ],
    }


def build_json_repair_request(
    original_request: Mapping[str, Any], invalid_output: str, retry_index: int
) -> dict[str, Any]:
    user = (
        "Repair JSON syntax only. Preserve every semantic claim and value in the "
        "candidate; fix misplaced quotes, braces, commas, and escaping. Return exactly "
        "one valid compact JSON object without Markdown or commentary. The candidate is "
        "encoded below as a JSON string.\n"
        f"CANDIDATE={compact_json(invalid_output)}"
    )
    request = _request(
        f"{original_request['request_id']}:json-repair-{retry_index}",
        str(original_request["layer"]),
        user,
    )
    request["original_request_id"] = original_request["request_id"]
    request["request_kind"] = "json_syntax_repair"
    return request


# ---------------------------------------------------------------------------
# Prompt versions.
#
# v1 is the Phase 0.5 contract, kept byte-identical so the v1/v2 comparison is
# a controlled change. Its measured failure modes were:
#   * 47/49 L3 artifacts filled the "at most 6 evidence" cap exactly,
#   * 45/49 reported confidence 0.95 (three distinct values in total),
#   * artifacts cited "data_quality available" and their own upstream
#     confidence as evidence,
#   * 30/49 services were called high-severity anomalies on steady-state
#     memory counters, because no baseline was supplied to compare against.
#
# v2 changes three things and nothing else: caps become ceilings rather than
# targets, self-referential and data-quality strings are banned as evidence,
# and the no-information confidence field is removed from L1/L3.
# ---------------------------------------------------------------------------

PROMPT_VERSIONS = ("v1", "v2")

# Window provenance must not enter a prompt body. `id`, `start`, `end` and
# `offset_s` change for every window by construction, so including them
# guarantees a distinct prompt hash for every artifact of every window forever
# -- the ops-side twin of putting a commit SHA in a code prompt, which the
# Phase 0.6.4c audit was built to catch and which was never run against ops.
# Provenance belongs in the request id and the artifact metadata, both of which
# sit outside the prompt.
PROVENANCE_FREE_WINDOW_KEYS = ("duration_s",)


def window_descriptor(
    window: Mapping[str, Any], strip_provenance: bool = False
) -> dict[str, Any]:
    if not strip_provenance:
        return dict(window)
    return {
        key: window[key] for key in PROVENANCE_FREE_WINDOW_KEYS if key in window
    }

_V2_ABSTENTION_RULE = (
    "If the evidence does not support an anomaly, you must return anomalous=false, "
    "severity=\"none\", anomaly_types=[] and evidence=[]. The list bounds below are "
    "ceilings, not targets: never pad a list to reach its bound. "
)

_V2_EVIDENCE_RULE = (
    "Every evidence string must name a supplied metric, log template or trace "
    "statistic and state its value together with how it compares to that metric's "
    "baseline. Do not cite an upstream artifact's health, severity, confidence or "
    "data_quality fields as evidence; those are conclusions, not observations. "
    "Do not describe a modality as available when its window count is zero. "
)


def build_l1_requests(
    source: Mapping[str, Any],
    version: str = "v1",
    strip_window_provenance: bool = False,
) -> list[dict[str, Any]]:
    requests = []
    window = source["window"]
    prompt_window = window_descriptor(window, strip_window_provenance)
    for service in source["services"]:
        evidence = source["service_evidence"][service]
        if version == "v1":
            user = (
                "Layer L1 — summarize one service's telemetry window. Do not infer callers, "
                "callees, or root cause. Return at most 5 signals, ordered by diagnostic "
                "importance; each evidence string must be at most 80 characters. Escape all "
                "JSON string content correctly and do not emit NaN or Infinity.\n"
                "Required schema: "
                '{"service":str,"window":str,"health":"normal|degraded|fault|unknown",'
                '"signals":[{"modality":"log|metric|trace","name":str,"evidence":str}],'
                '"data_quality":{"logs":str,"metrics":str,"traces":str},'
                '"confidence":number}.\n'
                f"INPUT={compact_json({'window': window, 'service': service, 'telemetry': evidence})}"
            )
        else:
            user = (
                "Layer L1 — summarize one service's telemetry window. Do not infer callers, "
                "callees, or root cause. "
                + _V2_ABSTENTION_RULE
                + "Report at most 5 signals, ordered by how far they deviate from their "
                "baseline; a service whose metrics all sit inside their baseline range "
                "must return signals=[] and health=\"normal\". Each evidence string must "
                "be at most 100 characters. "
                + _V2_EVIDENCE_RULE
                + "Escape all JSON string content correctly and do not emit NaN or "
                "Infinity.\n"
                "Required schema: "
                + ('{"service":str,"health":"normal|degraded|fault|unknown",'
                   if strip_window_provenance
                   else '{"service":str,"window":str,"health":"normal|degraded|fault|unknown",')
                + '"signals":[{"modality":"log|metric|trace","name":str,"evidence":str,'
                '"deviation":str}],'
                + (
                    '"data_quality":{"logs":str,"metrics":str,"traces":str}}.\n'
                    if strip_window_provenance
                    else '"data_quality":{"logs":str,"metrics":str,"traces":str}}.\n'
                )
                + f"INPUT={compact_json({'window': prompt_window, 'service': service, 'telemetry': evidence})}"
            )
        requests.append(_request(f"L1:{source['case_id']}:{window['id']}:{service}", "L1", user))
    return requests


def build_l2_requests(source: Mapping[str, Any]) -> list[dict[str, Any]]:
    window = source["window"]
    user = (
        "Layer L2 — summarize the observed service dependency graph and call patterns. "
        "Every output edge must correspond to an supplied trace-derived edge; never add "
        "an edge from domain knowledge. Include isolated observed services in nodes.\n"
        "Required schema: "
        '{"window":str,"nodes":[str],"edges":[{"source":str,"target":str,'
        '"call_count":int,"error_count":int,"pattern":str}],'
        '"global_patterns":[str],"data_quality":str}.\n'
        f"INPUT={compact_json({'window': window, 'services': source['services'], 'trace_edges': source['trace_edges']})}"
    )
    return [_request(f"L2:{source['case_id']}:{window['id']}:global", "L2", user)]


def build_l3_requests(
    source: Mapping[str, Any],
    l1_outputs: Mapping[str, str],
    l2_output: str,
    version: str = "v1",
    strip_window_provenance: bool = False,
) -> list[dict[str, Any]]:
    requests = []
    window = source["window"]
    prompt_window = window_descriptor(window, strip_window_provenance)
    for service in source["services"]:
        l1_id = f"L1:{source['case_id']}:{window['id']}:{service}"
        local_edges = [
            edge
            for edge in source["trace_edges"]
            if edge["source"] == service or edge["target"] == service
        ]
        payload = compact_json(
            {
                "window": prompt_window,
                "service": service,
                "l1_artifact": l1_outputs[l1_id],
                "l2_artifact": l2_output,
                "metric_evidence": source["service_evidence"][service]["metrics"],
                "observed_local_edges": local_edges,
            }
        )
        if version == "v1":
            user = (
                "Layer L3 — characterize this service's anomaly. Use the supplied L1 artifact, "
                "the L2 artifact, direct metric evidence, and observed local edges. Do not rank "
                "global root causes. Return at most 6 evidence strings and at most 5 affected "
                "neighbors; each string must be at most 100 characters. Escape all JSON string "
                "content correctly.\n"
                "Required schema: "
                '{"service":str,"anomalous":bool,"severity":"none|low|medium|high",'
                '"anomaly_types":[str],"evidence":[str],"affected_neighbors":[str],'
                '"confidence":number}.\n'
                f"INPUT={payload}"
            )
        else:
            user = (
                "Layer L3 — decide whether this service is anomalous in this window. Use the "
                "supplied L1 artifact, the L2 artifact, the direct metric evidence with its "
                "baseline comparison, and the observed local edges. Do not rank global root "
                "causes. "
                + _V2_ABSTENTION_RULE
                + "A metric sitting inside its baseline p05-p95 range is not evidence of an "
                "anomaly no matter how large its absolute value. Report at most 6 evidence "
                "strings and at most 5 affected neighbors, each at most 100 characters; list "
                "a neighbor only if a supplied local edge connects it. "
                + _V2_EVIDENCE_RULE
                + "Escape all JSON string content correctly.\n"
                "Required schema: "
                '{"service":str,"anomalous":bool,"severity":"none|low|medium|high",'
                '"anomaly_types":[str],"evidence":[str],"affected_neighbors":[str]}.\n'
                f"INPUT={payload}"
            )
        requests.append(_request(f"L3:{source['case_id']}:{window['id']}:{service}", "L3", user))
    return requests


def build_l4_requests(
    source: Mapping[str, Any],
    l2_output: str,
    l3_outputs: Mapping[str, str],
) -> list[dict[str, Any]]:
    window = source["window"]
    user = (
        "Layer L4 — rank root-cause hypotheses for the window. Base every hypothesis on "
        "the supplied L3 artifacts and the trace-constrained L2 graph. Do not use or infer "
        "fault-injection labels.\n"
        "Required schema: "
        '{"window":str,"hypotheses":[{"rank":int,"service":str,"failure_mode":str,'
        '"supporting_evidence":[str],"counterevidence":[str],"confidence":number}],'
        '"unresolved_uncertainties":[str]}.\n'
        f"INPUT={compact_json({'window': window, 'l2_artifact': l2_output, 'l3_artifacts': l3_outputs})}"
    )
    return [_request(f"L4:{source['case_id']}:{window['id']}:global", "L4", user)]


def build_l5_requests(source: Mapping[str, Any], l4_output: str) -> list[dict[str, Any]]:
    window = source["window"]
    user = (
        "Layer L5 — produce bounded remediation recommendations from the ranked L4 "
        "hypotheses. Prefer reversible diagnostics before disruptive actions and tie each "
        "action to a hypothesis rank.\n"
        "Required schema: "
        '{"window":str,"actions":[{"priority":int,"target":str,"action":str,'
        '"rationale":str,"validation":str,"rollback":str}],'
        '"operator_warnings":[str]}.\n'
        f"INPUT={compact_json({'window': window, 'l4_artifact': l4_output})}"
    )
    return [_request(f"L5:{source['case_id']}:{window['id']}:global", "L5", user)]
