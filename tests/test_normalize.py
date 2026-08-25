from __future__ import annotations

import ast

import pytest

from svm.normalize import normalize_source


def norm(text: str, language: str = "python", level: str = "whitespace") -> str:
    return normalize_source(text, language, level)["text"]


def method(text: str, language: str, level: str = "whitespace") -> str:
    return normalize_source(text, language, level)["method"]


# --------------------------------------------------------------- absorption


def test_python_indent_width_is_absorbed() -> None:
    two = "def f(x):\n  if x:\n    return 1\n  return 0\n"
    four = "def f(x):\n    if x:\n        return 1\n    return 0\n"
    assert norm(two) == norm(four)
    assert method(two, "python") == "python_tokenize"


def test_python_spacing_and_blank_lines_are_absorbed() -> None:
    left = "def f(a,b):\n    return a+b\n"
    right = "def f( a , b ):\n\n\n    return  a  +  b\n\n"
    assert norm(left) == norm(right)


def test_python_quote_style_is_absorbed() -> None:
    assert norm("x = 'abc'\n") == norm('x = "abc"\n')


def test_python_comment_edits_absorbed_only_at_comment_level() -> None:
    left = "x = 1  # old note\n"
    right = "x = 1  # a completely different note\n"
    assert norm(left, "python", "whitespace") != norm(right, "python", "whitespace")
    assert norm(left, "python", "whitespace_comments") == norm(
        right, "python", "whitespace_comments"
    )


def test_go_whitespace_and_blank_lines_are_absorbed() -> None:
    left = "func F() int {\n\treturn 1\n}\n"
    right = "func F()   int {\n\n        return   1\n\n}\n"
    assert norm(left, "go") == norm(right, "go")


def test_javascript_quote_style_is_absorbed() -> None:
    assert norm("const a = 'x';\n", "javascript") == norm(
        'const a = "x";\n', "javascript"
    )


# ------------------------------------------------------- fidelity ablation
# Each case below is a real change that normalization MUST NOT absorb.


def test_python_indentation_change_that_moves_a_statement_is_preserved() -> None:
    """The canonical Python trap: dedenting a statement leaves the loop.

    A language-blind normalizer that collapsed leading whitespace would make
    these identical and silently reuse a stale artifact for a real bug fix.
    """
    inside = "def f(items):\n    total = 0\n    for i in items:\n        total += i\n        return total\n"
    outside = "def f(items):\n    total = 0\n    for i in items:\n        total += i\n    return total\n"
    assert ast.dump(ast.parse(inside)) != ast.dump(ast.parse(outside))
    assert norm(inside) != norm(outside)


def test_whitespace_inside_a_python_string_is_preserved() -> None:
    left = 'x = "a  b"\n'
    right = 'x = "a b"\n'
    assert norm(left) != norm(right)


def test_go_struct_tag_spacing_is_preserved() -> None:
    """Struct tags live inside a string literal and are parsed by reflection.

    Collapsing the space between two tag pairs changes what encoding/json sees.
    """
    left = 'type T struct {\n\tA int `json:"a" xml:"b"`\n}\n'
    right = 'type T struct {\n\tA int `json:"a"  xml:"b"`\n}\n'
    assert norm(left, "go") != norm(right, "go")


def test_javascript_template_literal_content_is_preserved() -> None:
    left = "const a = `x  y`;\n"
    right = "const a = `x y`;\n"
    assert norm(left, "javascript") != norm(right, "javascript")


def test_go_rune_literal_quotes_are_never_rewritten() -> None:
    """In Go 'a' is a rune, not a string; rewriting its quotes changes the type."""
    text = "var c = 'a'\n"
    assert "'a'" in norm(text, "go")


def test_python_string_with_embedded_quote_is_not_requoted() -> None:
    text = "x = 'he said \"hi\"'\n"
    assert norm(text).count("'he said") == 1


def test_comment_level_does_not_absorb_a_code_change() -> None:
    left = "def f():\n    # note\n    return 1\n"
    right = "def f():\n    # note\n    return 2\n"
    assert norm(left, "python", "whitespace_comments") != norm(
        right, "python", "whitespace_comments"
    )


# ------------------------------------------------------------- safety net


def test_unparseable_python_falls_back_and_says_so() -> None:
    broken = "def f(:\n    return 1\n"
    result = normalize_source(broken, "python", "whitespace")
    assert result["method"] == "conservative"
    assert result["verified"] is False


def test_python_normalization_preserves_the_ast_exactly() -> None:
    source = (
        "import os\n\n\n"
        "class A:\n"
        "  '''doc'''\n"
        "  def m(self, x=1, *args, **kw):\n"
        "        if x > 0 and os.name == 'posix':\n"
        "            return [i for i in args if i]\n"
        "        return {'k': kw}\n"
    )
    result = normalize_source(source, "python", "whitespace")
    assert result["verified"] is True
    assert ast.dump(ast.parse(result["text"])) == ast.dump(ast.parse(source))


def test_normalization_is_idempotent() -> None:
    source = "def f(a,b):\n  return a+b\n"
    once = norm(source)
    assert norm(once) == once


@pytest.mark.parametrize("language", ["go", "javascript"])
def test_brace_normalization_preserves_token_sequence(language: str) -> None:
    source = "func F(a int) int {\n\tif a > 0 {\n\t\treturn a\n\t}\n\treturn 0\n}\n"
    result = normalize_source(source, language, "whitespace")
    assert result["verified"] is True


def test_fstring_interior_is_never_respaced() -> None:
    """Re-spacing f-string pieces would silently change the string's value.

    Python 3.12 tokenizes an f-string into START/MIDDLE/END fragments; joining
    those with spaces turns f"a({x})b" into f" a( {x} )b ". The AST guard
    catches it, but only by rejecting the whole file, so the span is copied
    verbatim instead.
    """
    source = 'def f(x):\n    return f"urllib3 ({x}) or chardet ({x})/y"\n'
    result = normalize_source(source, "python", "whitespace")
    assert result["method"] == "python_tokenize"
    assert result["verified"] is True
    assert ast.dump(ast.parse(result["text"])) == ast.dump(ast.parse(source))


def test_fstring_file_still_absorbs_indent_changes() -> None:
    two = 'def f(x):\n  return f"a{x}b"\n'
    four = 'def f(x):\n    return f"a{x}b"\n'
    assert norm(two) == norm(four)
