from __future__ import annotations

import ast
import difflib
import re
from typing import Any

# ---------------------------------------------------------------------------
# W2.1 pure-feature estimator inputs.
#
# Every feature here is computable without calling any model: diff geometry,
# AST node kinds the edit touches, and whether the statically-known import set
# moved. That matters because the estimator's own cost is charged against the
# saving it produces, and a feature set that needs an LLM call to compute has
# already spent what it was trying to save.
# ---------------------------------------------------------------------------

FEATURE_NAMES = (
    "diff_added_lines",
    "diff_removed_lines",
    "diff_changed_chars",
    "diff_line_fraction",
    "before_lines",
    "after_lines",
    "size_ratio",
    "touches_import",
    "touches_function_signature",
    "touches_function_body",
    "touches_class_def",
    "touches_top_level_statement",
    "touches_exported_symbol_def",
    "import_set_changed",
    "exported_names_changed",
    "spans_multiple_functions",
    "changed_hunks",
    "max_hunk_size",
    "first_change_relative_position",
    "change_span_relative",
    "mean_change_depth",
    "max_change_depth",
    "is_python",
    "only_string_literals_changed",
)

_PY_DEF = re.compile(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)")
_PY_CLASS = re.compile(r"^\s*class\s+([A-Za-z_]\w*)")
_IMPORT_LINE = re.compile(r"^\s*(?:import\b|from\b|const\s+\w+\s*=\s*require\(|import\s)")
_GO_FUNC = re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)")
_JS_FUNC = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)"
    r"|^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\("
)
_STRING = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`[^`]*`", re.S)


def _indent_depth(line: str) -> int:
    stripped = line.expandtabs(4)
    return (len(stripped) - len(stripped.lstrip())) // 4


def _python_imports(text: str) -> frozenset[str]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return frozenset()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return frozenset(names)


def _regex_imports(text: str) -> frozenset[str]:
    found = set()
    for match in re.finditer(r"""(?:from\s+|require\(\s*|import\s+)["']([^"']+)["']""", text):
        found.add(match.group(1))
    for match in re.finditer(r'^\s*"([^"]+)"\s*$', text, re.M):
        found.add(match.group(1))
    return frozenset(found)


def import_set(text: str, language: str) -> frozenset[str]:
    return _python_imports(text) if language == "python" else _regex_imports(text)


def exported_names(text: str, language: str) -> frozenset[str]:
    """Top-level definition names, the closest static proxy for the API surface."""
    if language == "python":
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError):
            return frozenset()
        return frozenset(
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and not node.name.startswith("_")
        )
    names = set()
    for line in text.splitlines():
        for pattern in (_GO_FUNC, _JS_FUNC):
            match = pattern.match(line)
            if match:
                names.add(next(group for group in match.groups() if group))
    return frozenset(names)


def _strip_strings(text: str) -> str:
    return _STRING.sub('""', text)


def extract_features(before: str, after: str, language: str) -> dict[str, float]:
    """Diff-geometry and AST-kind features for one file edit."""
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    matcher = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)

    added = removed = changed_chars = 0
    hunks = 0
    hunk_sizes: list[int] = []
    touched_before: list[int] = []
    depths: list[int] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        hunks += 1
        hunk_sizes.append(max(i2 - i1, j2 - j1))
        added += j2 - j1
        removed += i2 - i1
        changed_chars += sum(len(line) for line in after_lines[j1:j2])
        changed_chars += sum(len(line) for line in before_lines[i1:i2])
        touched_before.extend(range(i1, i2))
        depths.extend(_indent_depth(line) for line in before_lines[i1:i2])
        depths.extend(_indent_depth(line) for line in after_lines[j1:j2])

    touched_lines = [
        before_lines[index] for index in touched_before if index < len(before_lines)
    ]
    changed_text = "\n".join(touched_lines)

    signature_hits = sum(
        1
        for line in touched_lines
        if _PY_DEF.match(line) or _GO_FUNC.match(line) or _JS_FUNC.match(line)
    )
    before_exports = exported_names(before, language)
    after_exports = exported_names(after, language)
    before_imports = import_set(before, language)
    after_imports = import_set(after, language)

    # Enclosing-function count: how many distinct definitions the edit spans.
    definition_lines = [
        index
        for index, line in enumerate(before_lines)
        if _PY_DEF.match(line) or _GO_FUNC.match(line) or _JS_FUNC.match(line)
    ]
    spanned = set()
    for index in touched_before:
        owner = None
        for definition in definition_lines:
            if definition <= index:
                owner = definition
            else:
                break
        spanned.add(owner)

    total_before = max(1, len(before_lines))
    first_change = min(touched_before) if touched_before else 0
    span = (max(touched_before) - first_change) if touched_before else 0

    return {
        "diff_added_lines": float(added),
        "diff_removed_lines": float(removed),
        "diff_changed_chars": float(changed_chars),
        "diff_line_fraction": (added + removed) / total_before,
        "before_lines": float(len(before_lines)),
        "after_lines": float(len(after_lines)),
        "size_ratio": len(after_lines) / total_before,
        "touches_import": float(any(_IMPORT_LINE.match(line) for line in touched_lines)),
        "touches_function_signature": float(signature_hits > 0),
        "touches_function_body": float(
            bool(touched_lines) and signature_hits < len(touched_lines)
        ),
        "touches_class_def": float(any(_PY_CLASS.match(line) for line in touched_lines)),
        "touches_top_level_statement": float(
            any(_indent_depth(line) == 0 and line.strip() for line in touched_lines)
        ),
        "touches_exported_symbol_def": float(
            any(
                name in changed_text
                for name in (before_exports | after_exports)
            )
        ),
        "import_set_changed": float(before_imports != after_imports),
        "exported_names_changed": float(before_exports != after_exports),
        "spans_multiple_functions": float(len(spanned) > 1),
        "changed_hunks": float(hunks),
        "max_hunk_size": float(max(hunk_sizes) if hunk_sizes else 0),
        "first_change_relative_position": first_change / total_before,
        "change_span_relative": span / total_before,
        "mean_change_depth": (sum(depths) / len(depths)) if depths else 0.0,
        "max_change_depth": float(max(depths) if depths else 0),
        "is_python": float(language == "python"),
        # A change confined to string literals rarely moves the symbol surface,
        # and is cheap to detect without a model.
        "only_string_literals_changed": float(
            _strip_strings(before) == _strip_strings(after) and before != after
        ),
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0)) for name in FEATURE_NAMES]
