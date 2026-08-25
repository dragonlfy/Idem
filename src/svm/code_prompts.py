from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from svm.ops_prompts import SYSTEM_PREFIX, _request, compact_json

# ---------------------------------------------------------------------------
# Code-repository prompt contract (Phase 0.6.4)
#
# Hard rule: nothing that identifies *which revision* we are at may enter a
# prompt. No commit SHA, no author, no commit date, no wall-clock timestamp, no
# tag, no branch. A single such field turns every artifact of every revision
# into a cache miss and collapses the budget onto the no-cache counterfactual
# (3480 GPU-h for the code oracle alone). Provenance belongs in artifact
# metadata, beside the cache entry, never inside the prompt.
#
# Everything below is derived only from content that is stable when the content
# is stable: paths, file bytes, and the artifacts of the layer beneath.
# ---------------------------------------------------------------------------

FILE_CONTENT_CHARACTER_BUDGET = 12000

# Any prompt containing these must fail the contamination audit.
FORBIDDEN_PROMPT_FIELDS = (
    "commit_sha",
    "commit_id",
    "revision",
    "author",
    "committed_at",
    "timestamp",
    "generated_at",
)


def content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def truncate_content(text: str, budget: int = FILE_CONTENT_CHARACTER_BUDGET) -> str:
    """Deterministic truncation: same bytes in, same bytes out, always."""
    if len(text) <= budget:
        return text
    return text[:budget]


def build_file_request(
    repository: str, path: str, language: str, content: str
) -> dict[str, Any]:
    """C1 — one artifact per source file. Depends on that file's bytes only.

    The prompt carries a digest of the *untruncated* content. Without it, an
    edit past the truncation budget leaves the prompt byte-identical, so the
    cache returns the old artifact for a file that really changed: measured at
    15/149 substantive edits in the pilot corpus. The digest is content-derived,
    not revision-derived, so it is stable exactly when the file is stable and
    does not reintroduce the provenance problem.
    """
    body = truncate_content(content)
    user = (
        "Layer C1 — summarize one source file. Describe only what this file "
        "contains; do not infer callers, dependents, or repository-wide design. "
        "Return at most 6 responsibilities and at most 8 exported symbols; each "
        "string must be at most 120 characters.\n"
        "Required schema: "
        '{"path":str,"language":str,"purpose":str,"responsibilities":[str],'
        '"exported_symbols":[str],"external_dependencies":[str],'
        '"complexity":"low|medium|high","confidence":number}.\n'
        f"INPUT={compact_json({'repository': repository, 'path': path, 'language': language, 'truncated': len(content) > len(body), 'content_sha256': content_digest(content), 'content': body})}"
    )
    return _request(f"C1:{repository}:{path}", "C1", user)


# ---------------------------------------------------------------------------
# C1 v2 (Phase 0.8.2).
#
# v1's instability concentrated in two free scalar judgements: `complexity`
# (a vibe with no stated criterion) and the *length* of a free-text list. v2
# replaces both with countable rubrics and adds one medium-information field
# whose stability can be measured independently. Nothing is removed, so every
# v1 projection is still computable from a v2 artifact and the comparison is
# controlled.
# ---------------------------------------------------------------------------

_COMPLEXITY_RUBRIC = (
    "Set complexity by counting, not by impression. Count branch points "
    "(if / else-if / case / ternary / catch) and loops in this file, and count "
    "executable statements. low = at most 2 branch points and at most 50 "
    "statements. high = more than 10 branch points, or more than 200 "
    "statements. medium = anything else. If the file is truncated, count what "
    "is shown and do not extrapolate. "
)

_BAND_RUBRIC = (
    "responsibility_band is the count of distinct responsibilities you listed, "
    'bucketed: "1", "2-3", "4-6", or "7+". '
)

_SIDE_EFFECT_RUBRIC = (
    "has_external_side_effects is true when code in this file, at import time "
    "or when its exported symbols are called, can perform I/O (network, disk, "
    "process, environment) or mutate state visible outside the file (module "
    "globals, singletons, caches). Pure computation and local mutation are "
    "false. If the file only defines types or constants, false. "
)


def build_file_request_v2(
    repository: str, path: str, language: str, content: str
) -> dict[str, Any]:
    """C1 v2 — same evidence, projections made countable."""
    body = truncate_content(content)
    user = (
        "Layer C1 — summarize one source file. Describe only what this file "
        "contains; do not infer callers, dependents, or repository-wide design. "
        "Return at most 6 responsibilities and at most 8 exported symbols; each "
        "string must be at most 120 characters. "
        + _COMPLEXITY_RUBRIC
        + _BAND_RUBRIC
        + _SIDE_EFFECT_RUBRIC
        + "List exported symbols exactly as they are spelled in the file, "
        "sorted, without duplicates.\n"
        "Required schema: "
        '{"path":str,"language":str,"purpose":str,"responsibilities":[str],'
        '"responsibility_band":"1|2-3|4-6|7+",'
        '"exported_symbols":[str],"external_dependencies":[str],'
        '"branch_points":int,"statements":int,'
        '"complexity":"low|medium|high","has_external_side_effects":bool}.\n'
        f"INPUT={compact_json({'repository': repository, 'path': path, 'language': language, 'truncated': len(content) > len(body), 'content_sha256': content_digest(content), 'content': body})}"
    )
    return _request(f"C1:{repository}:{path}", "C1", user)


def build_module_request(
    repository: str, module: str, file_artifacts: Mapping[str, str]
) -> dict[str, Any]:
    """C2 — one artifact per module, from the C1 artifacts of its files."""
    user = (
        "Layer C2 — summarize one module from its file summaries. Use only the "
        "supplied file artifacts; do not invent files. Return at most 6 "
        "responsibilities and at most 8 collaborators.\n"
        "Required schema: "
        '{"module":str,"purpose":str,"responsibilities":[str],'
        '"public_surface":[str],"internal_dependencies":[str],'
        '"collaborators":[str],"confidence":number}.\n'
        f"INPUT={compact_json({'repository': repository, 'module': module, 'file_artifacts': dict(file_artifacts)})}"
    )
    return _request(f"C2:{repository}:{module}", "C2", user)


def build_architecture_request(
    repository: str, module_artifacts: Mapping[str, str]
) -> dict[str, Any]:
    """C3 — one artifact per revision, from every module artifact.

    This is the code-side analogue of ops L4 and inherits the same scaling
    problem: unbounded fan-in. The aggregation bound is an ablation axis, not a
    default.
    """
    user = (
        "Layer C3 — describe the repository architecture from module summaries. "
        "Every claim must trace to a supplied module artifact.\n"
        "Required schema: "
        '{"repository":str,"layers":[{"name":str,"modules":[str],"role":str}],'
        '"key_interfaces":[str],"architectural_risks":[str],"confidence":number}.\n'
        f"INPUT={compact_json({'repository': repository, 'module_artifacts': dict(module_artifacts)})}"
    )
    return _request(f"C3:{repository}:architecture", "C3", user)


def build_change_request(
    repository: str,
    changed_paths: Sequence[str],
    diff_text: str,
    architecture_artifact: str,
) -> dict[str, Any]:
    """C4 — one artifact per revision, from the diff and the architecture.

    Identified by the content hash of the diff, never by the commit SHA: two
    revisions with byte-identical diffs are the same question and must hit the
    same cache entry.
    """
    body = truncate_content(diff_text)
    change_id = content_digest(compact_json({"paths": list(changed_paths), "diff": body}))
    user = (
        "Layer C4 — assess one change against the repository architecture. Base "
        "every claim on the supplied diff and architecture artifact. Return at "
        "most 6 impacts and at most 5 review concerns.\n"
        "Required schema: "
        '{"summary":str,"changed_modules":[str],"impacts":[str],'
        '"review_concerns":[str],"risk":"low|medium|high","confidence":number}.\n'
        f"INPUT={compact_json({'repository': repository, 'changed_paths': sorted(changed_paths), 'diff': body, 'architecture_artifact': architecture_artifact})}"
    )
    return _request(f"C4:{repository}:{change_id}", "C4", user)


__all__ = [
    "FILE_CONTENT_CHARACTER_BUDGET",
    "FORBIDDEN_PROMPT_FIELDS",
    "SYSTEM_PREFIX",
    "build_architecture_request",
    "build_change_request",
    "build_file_request",
    "build_module_request",
    "content_digest",
]
