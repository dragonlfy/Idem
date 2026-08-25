from __future__ import annotations

from svm.change_types import classify_change, code_signature, is_consistent_rename


def kind(before: str, after: str, language: str = "python") -> str:
    return classify_change(before, after, language)["change_type"]


def test_whitespace_and_blank_lines_are_whitespace_only() -> None:
    before = "def f(x):\n    return x + 1\n"
    after = "def f(x):\n\n        return x  +  1\n\n"
    assert kind(before, after) == "whitespace_only"


def test_python_comment_and_docstring_edits_are_comment_only() -> None:
    before = 'def f(x):\n    """Old summary."""\n    # old note\n    return x\n'
    after = 'def f(x):\n    """New, much longer summary."""\n    # new note\n    return x\n'
    assert kind(before, after) == "comment_only"


def test_go_line_and_block_comments_are_comment_only() -> None:
    before = "// header\nfunc F() int {\n\t/* old */\n\treturn 1\n}\n"
    after = "// different header\nfunc F() int {\n\t/* new */\n\treturn 1\n}\n"
    assert kind(before, after, "go") == "comment_only"


def test_comment_marker_inside_string_is_not_stripped() -> None:
    """A '//' inside a string literal must not be treated as a comment.

    Otherwise a genuine change to a URL constant would be misfiled as
    comment-only and would silently inflate the semantic-stability result.
    """
    before = 'const u = "https://example.com/a";\n'
    after = 'const u = "https://example.com/b";\n'
    assert kind(before, after, "javascript") == "logic_change"


def test_consistent_rename_is_detected() -> None:
    before = "def f(alpha):\n    return alpha + alpha\n"
    after = "def f(beta):\n    return beta + beta\n"
    assert kind(before, after) == "rename_only"


def test_inconsistent_substitution_is_not_a_rename() -> None:
    before = "def f(alpha):\n    return alpha + alpha\n"
    after = "def f(beta):\n    return beta + alpha\n"
    assert not is_consistent_rename(
        code_signature(before, "python"), code_signature(after, "python")
    )
    assert kind(before, after) == "logic_change"


def test_rename_that_also_changes_structure_falls_back_to_logic() -> None:
    before = "def f(alpha):\n    return alpha\n"
    after = "def f(beta):\n    return beta + 1\n"
    assert kind(before, after) == "logic_change"


def test_pure_addition_and_deletion_are_separated() -> None:
    before = "def f():\n    return 1\n"
    after = "def f():\n    return 1\n\ndef g():\n    return 2\n"
    assert kind(before, after) == "addition_only"
    assert kind(after, before) == "deletion_only"


def test_identical_content_is_reported_as_identical() -> None:
    assert kind("x = 1\n", "x = 1\n") == "identical"


def test_unparseable_python_still_classifies_via_regex_fallback() -> None:
    before = "def f(:\n    # note\n    return 1\n"
    after = "def f(:\n    # different note\n    return 1\n"
    assert kind(before, after) == "comment_only"


def test_classification_is_symmetric_for_symmetric_categories() -> None:
    before = "a = 1  # x\n"
    after = "a  =  1  # y\n"
    assert kind(before, after) == kind(after, before) == "comment_only"
