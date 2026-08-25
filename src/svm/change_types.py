from __future__ import annotations

import io
import re
import token as token_module
import tokenize
from typing import Any

# ---------------------------------------------------------------------------
# Change-type classification (Phase 0.7.1)
#
# The hypothesis under test is that comment- and whitespace-only edits should
# leave the artifact semantically unchanged. That only means something if the
# classifier is honest about what it can and cannot see, so every category
# below is defined by an explicit, checkable normalization rather than by a
# guess at author intent.
# ---------------------------------------------------------------------------

CHANGE_TYPES = (
    "whitespace_only",
    "comment_only",
    "rename_only",
    "addition_only",
    "deletion_only",
    "logic_change",
)

_LINE_COMMENT = {
    "python": ("#",),
    "go": ("//",),
    "javascript": ("//",),
    "typescript": ("//",),
    "java": ("//",),
    "rust": ("//",),
    "c": ("//",),
    "cpp": ("//",),
}
_BLOCK_COMMENT = {
    "go": (("/*", "*/"),),
    "javascript": (("/*", "*/"),),
    "typescript": (("/*", "*/"),),
    "java": (("/*", "*/"),),
    "rust": (("/*", "*/"),),
    "c": (("/*", "*/"),),
    "cpp": (("/*", "*/"),),
}

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+|\S")
_STRING_LITERAL = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`[^`]*`", re.S)


def normalize_whitespace(text: str) -> str:
    """Collapse every run of whitespace and drop blank lines."""
    return "\n".join(
        " ".join(line.split()) for line in text.splitlines() if line.strip()
    )


def _strip_python_comments(text: str) -> str | None:
    """Drop comments and standalone string statements (docstrings).

    Returns None when the source will not tokenize, which happens on partial or
    non-UTF8 files; the caller then falls back to the regex stripper.
    """
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return None
    kept: list[str] = []
    # Line structure has to survive: the addition/deletion tests below compare
    # multisets of lines, and a single flattened line would make every edit
    # look like a rewrite.
    at_statement_start = True
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            continue
        if tok.type in (tokenize.NL, tokenize.NEWLINE):
            if kept and kept[-1] != "\n":
                kept.append("\n")
            at_statement_start = True
            continue
        if tok.type in (tokenize.INDENT, tokenize.DEDENT):
            at_statement_start = True
            continue
        if tok.type == tokenize.ENDMARKER:
            continue
        if tok.type == token_module.STRING and at_statement_start:
            # A string in statement position is a docstring, not a value.
            continue
        kept.append(tok.string)
        at_statement_start = False
    return " ".join(part for part in kept).replace(" \n ", "\n").replace(" \n", "\n")


def _strip_regex_comments(text: str, language: str) -> str:
    """Remove comments without a parser, protecting string literals first."""
    placeholders: list[str] = []

    def stash(match: re.Match[str]) -> str:
        placeholders.append(match.group(0))
        return f"\x00{len(placeholders) - 1}\x00"

    protected = _STRING_LITERAL.sub(stash, text)
    for opener, closer in _BLOCK_COMMENT.get(language, ()):
        protected = re.sub(
            re.escape(opener) + r".*?" + re.escape(closer), " ", protected, flags=re.S
        )
    for marker in _LINE_COMMENT.get(language, ()):
        protected = re.sub(re.escape(marker) + r"[^\n]*", " ", protected)

    def restore(match: re.Match[str]) -> str:
        return placeholders[int(match.group(1))]

    return re.sub(r"\x00(\d+)\x00", restore, protected)


def strip_comments(text: str, language: str) -> str:
    if language == "python":
        stripped = _strip_python_comments(text)
        if stripped is not None:
            return stripped
    return _strip_regex_comments(text, language)


def code_signature(text: str, language: str) -> str:
    """Comment-free, whitespace-normalized form used for equality tests."""
    return normalize_whitespace(strip_comments(text, language))


def _tokens_with_kind(text: str) -> list[tuple[str, str]]:
    """Tokenize for rename detection, keeping string literals atomic.

    Splitting a literal into words would let a one-word edit inside a URL or a
    message look like a bijective identifier rename, which would misfile real
    content changes as cosmetic.
    """
    result: list[tuple[str, str]] = []
    position = 0
    for literal in _STRING_LITERAL.finditer(text):
        for match in _TOKEN.finditer(text, position, literal.start()):
            value = match.group(0)
            result.append(
                ("ident" if _IDENTIFIER.fullmatch(value) else "other", value)
            )
        result.append(("other", literal.group(0)))
        position = literal.end()
    for match in _TOKEN.finditer(text, position):
        value = match.group(0)
        result.append(("ident" if _IDENTIFIER.fullmatch(value) else "other", value))
    return result


def is_consistent_rename(before: str, after: str) -> bool:
    """True when the two token streams differ only by a bijective identifier map.

    Requires identical length and identical non-identifier tokens in place, so
    it cannot fire on an edit that also changes structure. A rename that also
    touches logic is therefore reported as ``logic_change``, which is the
    conservative direction for this experiment.
    """
    left = _tokens_with_kind(before)
    right = _tokens_with_kind(after)
    if len(left) != len(right):
        return False
    forward: dict[str, str] = {}
    backward: dict[str, str] = {}
    changed = False
    for (left_kind, left_value), (right_kind, right_value) in zip(left, right):
        if left_kind != right_kind:
            return False
        if left_kind == "other":
            if left_value != right_value:
                return False
            continue
        if left_value != right_value:
            changed = True
        if forward.setdefault(left_value, right_value) != right_value:
            return False
        if backward.setdefault(right_value, left_value) != left_value:
            return False
    return changed


def _line_multiset(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in normalize_whitespace(text).splitlines():
        counts[line] = counts.get(line, 0) + 1
    return counts


def _only_added(before: str, after: str) -> bool:
    """Every line of ``before`` survives, and something new appeared."""
    left, right = _line_multiset(before), _line_multiset(after)
    if left == right:
        return False
    return all(right.get(line, 0) >= count for line, count in left.items())


def _only_deleted(before: str, after: str) -> bool:
    left, right = _line_multiset(before), _line_multiset(after)
    if left == right:
        return False
    return all(left.get(line, 0) >= count for line, count in right.items())


def perturb_whitespace(text: str) -> str:
    """Insert blank lines and trailing spaces without touching indentation.

    Leading whitespace is never altered, so this is safe for Python as well as
    brace languages. The result must classify as ``whitespace_only``.
    """
    lines = text.splitlines()
    out: list[str] = []
    for index, line in enumerate(lines):
        out.append(line + ("  " if line.strip() and index % 3 == 0 else ""))
        if index % 5 == 4:
            out.append("")
    return "\n".join(out) + "\n\n"


def perturb_comments(text: str, language: str) -> str:
    """Append a line comment and re-word nothing else.

    The appended text is fixed, so the perturbation is deterministic and the
    result must classify as ``comment_only``.
    """
    markers = _LINE_COMMENT.get(language)
    if not markers:
        return text
    marker = markers[0]
    note = (
        f"{marker} note: reviewed for the incremental-maintenance experiment; "
        f"no behavioural change intended."
    )
    body = text if text.endswith("\n") else text + "\n"
    return f"{body}{note}\n"


def classify_change(before: str, after: str, language: str) -> dict[str, Any]:
    """Classify one file edit into exactly one bucket, most specific first."""
    if before == after:
        return {"change_type": "identical", "detail": "byte-identical"}

    if normalize_whitespace(before) == normalize_whitespace(after):
        return {"change_type": "whitespace_only", "detail": "differs only in whitespace"}

    before_code = code_signature(before, language)
    after_code = code_signature(after, language)
    if before_code == after_code:
        return {
            "change_type": "comment_only",
            "detail": "identical after comment removal",
        }

    if is_consistent_rename(before_code, after_code):
        return {
            "change_type": "rename_only",
            "detail": "bijective identifier substitution",
        }

    if _only_added(before_code, after_code):
        return {"change_type": "addition_only", "detail": "no code line removed"}
    if _only_deleted(before_code, after_code):
        return {"change_type": "deletion_only", "detail": "no code line added"}

    return {"change_type": "logic_change", "detail": "code lines added and removed"}


def rename_local_variable(
    text: str, skip: int = 0
) -> tuple[str, str, str] | None:
    """Consistently rename one function-local variable, or return None.

    This is the null perturbation that survives normalization. Whitespace and
    comment edits are absorbed by the pre-pass, so they can no longer be used
    to probe projection stability; a local rename changes the file bytes and
    the AST while provably leaving the exported surface, the dependency set,
    the branch/statement counts and the side effects untouched.

    Only names that are assigned inside one function and are neither
    parameters, globals, nonlocals, attributes nor imported are eligible, so
    the rename cannot escape the function scope.
    """
    import ast as _ast

    try:
        tree = _ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None

    reserved: set[str] = set()
    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Import, _ast.ImportFrom)):
            for alias in node.names:
                reserved.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, (_ast.Global, _ast.Nonlocal)):
            reserved.update(node.names)
        elif isinstance(node, _ast.Attribute):
            reserved.add(node.attr)
        elif isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
            reserved.add(node.name)

    seen = 0
    for function in _ast.walk(tree):
        if not isinstance(function, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            continue
        arguments = function.args
        parameters = {
            item.arg
            for group in (
                arguments.posonlyargs,
                arguments.args,
                arguments.kwonlyargs,
            )
            for item in group
        }
        for extra in (arguments.vararg, arguments.kwarg):
            if extra is not None:
                parameters.add(extra.arg)
        # Names bound by a plain assignment inside this function only.
        candidates: set[str] = set()
        for node in _ast.walk(function):
            if isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Store):
                candidates.add(node.id)
        candidates -= parameters | reserved
        candidates = {name for name in candidates if not name.startswith("__")}
        if not candidates:
            continue
        # Several distinct renames per file, so one small repository can still
        # supply enough null pairs to bound the stability estimate.
        for original in sorted(candidates):
            replacement = f"{original}_renamed"
            if replacement in candidates or replacement in reserved:
                continue
            if seen < skip:
                seen += 1
                continue
            break
        else:
            continue

        class _Renamer(_ast.NodeTransformer):
            def visit_Name(self, node: _ast.Name) -> _ast.Name:
                if node.id == original:
                    node.id = replacement
                return node

        target = None
        for node in _ast.walk(tree):
            if node is function:
                target = node
                break
        if target is None:
            continue
        _Renamer().visit(target)
        _ast.fix_missing_locations(tree)
        try:
            return _ast.unparse(tree), original, replacement
        except (ValueError, RecursionError):
            return None
    return None
