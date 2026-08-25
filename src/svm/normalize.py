from __future__ import annotations

import ast
import io
import re
import tokenize
from typing import Any

from svm.change_types import strip_comments

# ---------------------------------------------------------------------------
# Language-aware input normalization (Phase 0.8.1)
#
# Cosmetic edits should be absorbed by a deterministic pre-pass, not predicted
# by the model -- the same move as removing window provenance from ops prompts.
# The danger is absorbing something real, so every normalizer here is paired
# with a verifier and falls back to a conservative transform when the verifier
# does not hold:
#
#   * Python  -- accepted only if ast.dump of the parsed original and the
#     normalized form are identical. That is a proof of semantic equivalence at
#     the AST level, which matters because Python indentation is semantic.
#   * Brace languages -- accepted only if the non-whitespace token sequence
#     outside string literals is unchanged.
#
# A normalizer that cannot prove its own safety on a given file degrades to
# line-level cleanup rather than guessing.
# ---------------------------------------------------------------------------

NORMALIZATION_LEVELS = ("none", "whitespace", "whitespace_comments")

_BRACE_LANGUAGES = {"go", "javascript", "typescript", "java", "rust", "c", "cpp"}

# Languages where '...' and "..." denote the same thing. In Go, Rust, C, C++
# and Java a single-quoted literal is a character/rune, so rewriting its quotes
# would change the type of the expression.
_QUOTE_EQUIVALENT_LANGUAGES = {"python", "javascript", "typescript"}

_STRING_LITERAL = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`[^`]*`", re.S)
# String literals plus comments, so both are shielded from whitespace collapsing.
_STRING_OR_COMMENT = re.compile(
    r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`[^`]*`|/\*.*?\*/|//[^\n]*",
    re.S,
)
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.\d+|\d+|\S")
_NO_SPACE_BEFORE = {",", ")", "]", "}", ":", ";", ".", "="}
_NO_SPACE_AFTER = {"(", "[", "{", ".", "@", "~"}


def conservative_normalize(text: str) -> str:
    """Line-level cleanup that is safe in every language.

    Only touches characters that no language gives meaning to *outside* string
    literals: line endings, tabs used as indentation, trailing whitespace and
    runs of blank lines. It never reorders or reindents.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    blank_run = 0
    for line in text.split("\n"):
        expanded = line.expandtabs(4).rstrip()
        if not expanded:
            blank_run += 1
            if blank_run > 1:
                continue
        else:
            blank_run = 0
        lines.append(expanded)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines) + "\n"


def _normalize_quotes(value: str, language: str) -> str:
    """Rewrite single-quoted strings to double quotes where that is a no-op.

    Guarded: only when the body contains no double quote and no backslash, and
    only in languages where the two quote styles mean the same thing.
    """
    if language not in _QUOTE_EQUIVALENT_LANGUAGES:
        return value
    if len(value) < 2 or value[0] != "'" or value[-1] != "'":
        return value
    if value.startswith("'" * 3):
        # Rewriting the outer quotes of a triple-quoted literal would fold its
        # inner quotes into the value.
        return value
    body = value[1:-1]
    if '"' in body or "\\" in body:
        return value
    return f'"{body}"'


def _python_tokens(text: str) -> list[tokenize.TokenInfo] | None:
    try:
        return list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return None


def _normalize_python(text: str, strip_comment_tokens: bool) -> str | None:
    """Re-emit Python with canonical indentation and intra-line spacing.

    Indentation is rebuilt from the tokenizer's INDENT/DEDENT depth rather than
    from the original columns, which is what makes a 2-space and a 4-space file
    converge without changing which block a statement belongs to.
    """
    tokens = _python_tokens(text)
    if tokens is None:
        return None
    source_lines = text.splitlines(keepends=True)
    lines: list[str] = []
    depth = 0
    current: list[str] = []
    pending_comment: str | None = None
    # Python 3.12 tokenizes f-strings into START/MIDDLE/END pieces. Re-spacing
    # those pieces would insert spaces *inside* the literal text, changing the
    # string's value -- which the AST guard catches, but only by rejecting the
    # whole file. Copy the f-string's source span verbatim instead.
    fstring_depth = 0
    fstring_start: tuple[int, int] | None = None

    def source_span(start: tuple[int, int], end: tuple[int, int]) -> str:
        start_row, start_col = start
        end_row, end_col = end
        if start_row == end_row:
            return source_lines[start_row - 1][start_col:end_col]
        chunk = [source_lines[start_row - 1][start_col:]]
        chunk.extend(source_lines[start_row : end_row - 1])
        chunk.append(source_lines[end_row - 1][:end_col])
        return "".join(chunk)

    def flush() -> None:
        nonlocal current, pending_comment
        if current:
            body = ""
            for index, piece in enumerate(current):
                if index == 0:
                    body = piece
                    continue
                previous = current[index - 1]
                if piece in _NO_SPACE_BEFORE or previous in _NO_SPACE_AFTER:
                    body += piece
                else:
                    body += " " + piece
            line = "    " * depth + body
            if pending_comment:
                line += "  " + pending_comment
            lines.append(line)
        elif pending_comment:
            lines.append("    " * depth + pending_comment)
        current = []
        pending_comment = None

    fstring_start_type = getattr(tokenize, "FSTRING_START", None)
    fstring_end_type = getattr(tokenize, "FSTRING_END", None)

    for tok in tokens:
        if fstring_start_type is not None and tok.type == fstring_start_type:
            if fstring_depth == 0:
                fstring_start = tok.start
            fstring_depth += 1
            continue
        if fstring_depth:
            if fstring_end_type is not None and tok.type == fstring_end_type:
                fstring_depth -= 1
                if fstring_depth == 0 and fstring_start is not None:
                    current.append(source_span(fstring_start, tok.end))
                    fstring_start = None
            continue
        if tok.type == tokenize.INDENT:
            depth += 1
            continue
        if tok.type == tokenize.DEDENT:
            depth = max(0, depth - 1)
            continue
        if tok.type == tokenize.COMMENT:
            if not strip_comment_tokens:
                pending_comment = tok.string.rstrip()
            continue
        if tok.type in (tokenize.NEWLINE, tokenize.NL):
            flush()
            continue
        if tok.type == tokenize.ENDMARKER:
            flush()
            continue
        if tok.type == tokenize.STRING:
            # A string that opens a logical line is a docstring. At the
            # comment-stripping level it is documentation and goes the same way
            # as a comment; the verifier below is relaxed to match rather than
            # silently rejecting the file.
            if strip_comment_tokens and not current:
                continue
            current.append(_normalize_quotes(tok.string, "python"))
            continue
        current.append(tok.string)
    flush()
    body = "\n".join(line for line in lines if line.strip() or False)
    return body + "\n" if body else "\n"


def _drop_docstrings(tree: ast.AST) -> ast.AST:
    """Remove docstring statements so a doc-only edit compares as equal."""
    for node in ast.walk(tree):
        if not isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            continue
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return tree


def _python_ast_signature(text: str, ignore_docstrings: bool = False) -> str | None:
    """AST fingerprint used as the proof of semantic equivalence.

    At the comment-stripping level docstrings are deliberately discarded, so
    the comparison ignores them too -- otherwise every file with a docstring
    would fail its own proof and fall back.
    """
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if ignore_docstrings:
        tree = _drop_docstrings(tree)
    try:
        return ast.dump(tree)
    except (ValueError, RecursionError):
        return None


def _brace_token_signature(text: str, language: str = "") -> list[str]:
    """Non-whitespace tokens outside string literals, with literals kept whole.

    Literals are compared after quote normalization, so a permitted quote
    rewrite does not look like a content change to the guard, while any real
    edit inside a literal still does.
    """
    result: list[str] = []
    position = 0
    for literal in _STRING_OR_COMMENT.finditer(text):
        result.extend(_TOKEN.findall(text[position : literal.start()]))
        chunk = literal.group(0)
        if chunk.startswith("//") or chunk.startswith("/*"):
            # Comment bodies are compared with their internal whitespace
            # collapsed, since that is exactly what normalization changes.
            result.append(re.sub(r"\s+", " ", chunk).strip())
        else:
            result.append(_normalize_quotes(chunk, language))
        position = literal.end()
    result.extend(_TOKEN.findall(text[position:]))
    return result


def _normalize_brace_language(text: str, language: str) -> str:
    """Collapse inter-token whitespace and reindent by brace depth.

    String literals are stashed across the whole text *before* it is split into
    lines, so a multi-line template literal or raw string keeps its interior
    whitespace and newlines untouched.
    """
    placeholders: list[str] = []

    def stash(match: re.Match[str]) -> str:
        placeholders.append(_normalize_quotes(match.group(0), language))
        return f"\x00{len(placeholders) - 1}\x00"

    # Comments are stashed alongside string literals: a block comment's
    # interior spacing is not code, and collapsing it would change the token
    # stream the verifier compares, forcing every commented file down the
    # conservative path.
    protected_text = _STRING_OR_COMMENT.sub(stash, text.replace("\r\n", "\n"))
    out_lines: list[str] = []
    depth = 0
    for raw in protected_text.split("\n"):
        stripped = re.sub(r"[ \t]+", " ", raw.expandtabs(4).strip())
        if not stripped:
            # Blank lines carry no meaning here, and any blank line that did
            # matter is inside a stashed literal.
            continue
        leading_closer = 1 if stripped[0] in "})]" else 0
        out_lines.append("\t" * max(0, depth - leading_closer) + stripped)
        opens = sum(stripped.count(char) for char in "{([")
        closes = sum(stripped.count(char) for char in "})]")
        depth = max(0, depth + opens - closes)

    def restore(match: re.Match[str]) -> str:
        return placeholders[int(match.group(1))]

    body = re.sub(r"\x00(\d+)\x00", restore, "\n".join(out_lines))
    return body + "\n" if body else "\n"


def normalize_source(text: str, language: str, level: str = "whitespace") -> dict[str, Any]:
    """Normalize one source file, reporting which guarantee was achieved.

    Returns the normalized text plus the verification outcome, so callers can
    report how much of the corpus got the proof-backed transform rather than
    the fallback.
    """
    if level not in NORMALIZATION_LEVELS:
        raise ValueError(f"Unknown normalization level: {level}")
    if level == "none":
        return {"text": text, "method": "none", "verified": True}

    strip_comment_tokens = level == "whitespace_comments"

    if language == "python":
        if strip_comment_tokens:
            # Comments and docstrings are out of scope at this level, so the
            # AST *is* the content: unparsing it yields a canonical form that
            # absorbs every indentation, spacing and quoting difference by
            # construction, and cannot leave a block empty.
            try:
                tree = _drop_docstrings(ast.parse(text))
                candidate = ast.unparse(tree)
            except (SyntaxError, ValueError, RecursionError, AttributeError):
                candidate = None
            if candidate is not None:
                original_signature = _python_ast_signature(text, True)
                candidate_signature = _python_ast_signature(candidate, True)
                if (
                    original_signature is not None
                    and original_signature == candidate_signature
                ):
                    return {
                        "text": candidate + "\n",
                        "method": "python_ast_unparse",
                        "verified": True,
                    }
            return {
                "text": conservative_normalize(strip_comments(text, language)),
                "method": "conservative",
                "verified": False,
            }

        candidate = _normalize_python(text, strip_comment_tokens)
        if candidate is not None:
            original_signature = _python_ast_signature(text, strip_comment_tokens)
            candidate_signature = _python_ast_signature(candidate, strip_comment_tokens)
            if (
                original_signature is not None
                and original_signature == candidate_signature
            ):
                return {
                    "text": candidate,
                    "method": "python_tokenize",
                    "verified": True,
                }
        fallback = conservative_normalize(
            strip_comments(text, language) if strip_comment_tokens else text
        )
        return {"text": fallback, "method": "conservative", "verified": False}

    if language in _BRACE_LANGUAGES:
        source = strip_comments(text, language) if strip_comment_tokens else text
        candidate = _normalize_brace_language(source, language)
        if _brace_token_signature(source, language) == _brace_token_signature(
            candidate, language
        ):
            return {"text": candidate, "method": "brace_reindent", "verified": True}
        return {
            "text": conservative_normalize(source),
            "method": "conservative",
            "verified": False,
        }

    return {"text": conservative_normalize(text), "method": "conservative", "verified": True}
