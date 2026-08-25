from __future__ import annotations

from svm.provenance import architecture_inputs, build_graph, module_of


def graph_of(files: dict[str, str], languages: dict[str, str] | None = None, top_k: int = 10):
    tree = {path: f"blob{index}" for index, path in enumerate(files)}
    langs = languages or {path: "python" for path in files}
    return build_graph(tree, files, langs, top_k=top_k)


def test_python_relative_and_absolute_imports_resolve_to_files() -> None:
    graph = graph_of(
        {
            "pkg/__init__.py": "from .core import run\n",
            "pkg/core.py": "import pkg.util\n",
            "pkg/util.py": "x = 1\n",
        }
    )
    assert "pkg/core.py" in graph.file_edges["pkg/__init__.py"]
    assert "pkg/util.py" in graph.file_edges["pkg/core.py"]


def test_third_party_imports_are_external_not_edges() -> None:
    graph = graph_of({"a.py": "import os\nimport requests\n"})
    assert graph.file_edges["a.py"] == set()
    assert "os" in graph.external_imports["a.py"]


def test_javascript_relative_import_resolves() -> None:
    graph = graph_of(
        {"src/a.js": "import b from './b.js';\n", "src/b.js": "export default 1;\n"},
        {"src/a.js": "javascript", "src/b.js": "javascript"},
    )
    assert graph.file_edges["src/a.js"] == {"src/b.js"}


def test_changed_file_affects_its_own_artifact_and_module() -> None:
    graph = graph_of({"pkg/a.py": "x = 1\n", "pkg/b.py": "y = 2\n", "other/c.py": "z = 3\n"})
    affected = graph.affected_artifacts(["pkg/a.py"], architecture_inputs=["pkg"])
    assert "C1:pkg/a.py" in affected
    assert "C2:pkg" in affected
    # A file in a different module is untouched.
    assert "C1:pkg/b.py" not in affected
    assert "C2:other" not in affected


def test_unaffected_set_is_the_complement() -> None:
    graph = graph_of({"pkg/a.py": "x = 1\n", "other/c.py": "z = 3\n"})
    changed = ["pkg/a.py"]
    affected = graph.affected_artifacts(changed, architecture_inputs=["pkg"])
    unaffected = graph.unaffected_artifacts(changed, architecture_inputs=["pkg"])
    assert affected & unaffected == set()
    assert affected | unaffected == set(graph.artifacts())


def test_module_outside_the_architecture_bound_cannot_touch_c3() -> None:
    """The top-k bound is a pruning opportunity, not only a cost control."""
    graph = graph_of({"big/a.py": "x = 1\n", "small/b.py": "y = 2\n"})
    inside = graph.affected_artifacts(["big/a.py"], architecture_inputs=["big"])
    outside = graph.affected_artifacts(["small/b.py"], architecture_inputs=["big"])
    assert "C3:architecture" in inside
    assert "C3:architecture" not in outside


def test_unparseable_file_forces_everything_possibly_affected() -> None:
    """Over-approximate rather than claim a guarantee we cannot back."""
    graph = graph_of({"a.py": "def broken(:\n    pass\n", "b.py": "y = 1\n"})
    assert "a.py" in graph.unresolved
    affected = graph.affected_artifacts(["a.py"], architecture_inputs=[])
    assert set(graph.artifacts()) <= affected


def test_change_artifact_always_affected_when_anything_changed() -> None:
    graph = graph_of({"a.py": "x = 1\n"})
    assert "C4:change" in graph.affected_artifacts(["a.py"], architecture_inputs=[])
    assert "C4:change" not in graph.affected_artifacts([], architecture_inputs=[])


def test_architecture_inputs_are_deterministic_and_bounded() -> None:
    graph = graph_of(
        {f"m{index}/a.py": "x = 1\n" for index in range(20)}, top_k=5
    )
    sizes = {f"m{index}": 100 - index for index in range(20)}
    inputs = architecture_inputs(graph, sizes)
    assert len(inputs) == 5
    assert inputs == architecture_inputs(graph, sizes)
    assert inputs[0] == "m0"


def test_module_of_matches_directory_structure() -> None:
    assert module_of("a/b/c.py") == "a/b"
    assert module_of("top.py") == "."


def test_topk_membership_drift_is_treated_as_affecting_the_aggregate() -> None:
    """A file outside the bound can displace one inside it.

    Measured at 2/2000 random change sets: editing a module that was *not* in
    the top-k made it large enough to enter the top-k, which changed C3's
    inputs while the pruner still called C3 unaffected. Membership is a
    function of the content, so the affected test must consider the bound
    before and after.
    """
    graph = graph_of({"big/a.py": "x = 1\n" * 50, "small/b.py": "y = 2\n"}, top_k=1)
    # Before: 'big' is the only member. After: 'small' has grown past it.
    assert "C3:architecture" in graph.affected_artifacts(
        ["small/b.py"], architecture_inputs=["big"], new_architecture_inputs=["small"]
    )
    # Membership unchanged and the dirty module is outside: still prunable.
    assert "C3:architecture" not in graph.affected_artifacts(
        ["small/b.py"], architecture_inputs=["big"], new_architecture_inputs=["big"]
    )
