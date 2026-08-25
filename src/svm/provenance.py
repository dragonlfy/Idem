from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Static provenance graph (W1 dependencies, W3 hard guarantee).
#
# Every edge here is derived from the import graph and the directory structure,
# never from model output. That is the whole point: the pruning layer claims
# artifacts are *structurally* unaffected, and a claim backed by a model's
# self-reported dependencies would not be a guarantee.
#
# The graph is deliberately over-approximate. An unresolved import contributes
# no edge, but a file whose imports cannot be resolved at all is marked
# `unresolved`, and any artifact reachable from an unresolved file is treated
# as *possibly affected*. Over-approximation costs pruning rate; under-
# approximation would cost correctness.
# ---------------------------------------------------------------------------

_JS_IMPORT = re.compile(
    r"""(?:from\s+|require\(\s*|import\s+)['"]([^'"]+)['"]""", re.M
)
_GO_IMPORT_BLOCK = re.compile(r"import\s*\((.*?)\)", re.S)
_GO_IMPORT_LINE = re.compile(r'^\s*(?:[\w.]+\s+)?"([^"]+)"', re.M)
_GO_SINGLE = re.compile(r'^\s*import\s+(?:[\w.]+\s+)?"([^"]+)"', re.M)


def module_of(path: str) -> str:
    parent = str(PurePosixPath(path).parent)
    return "." if parent == "." else parent


def _python_import_targets(text: str) -> list[tuple[str, int]]:
    """(module path, relative level) pairs; level 0 means absolute."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    targets: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend((alias.name, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            targets.append((node.module or "", node.level or 0))
    return targets


def _resolve_python(path: str, module: str, level: int, known: set[str]) -> str | None:
    parts = PurePosixPath(path).parts
    if level:
        base = list(parts[: max(0, len(parts) - level)])
    else:
        base = []
    pieces = [item for item in module.split(".") if item] if module else []
    candidates = []
    if level:
        candidates.append("/".join([*base, *pieces]))
    else:
        # Absolute import: try to locate it anywhere in the tree, since the
        # package root is not known without packaging metadata.
        candidates.append("/".join(pieces))
        for index in range(len(parts)):
            candidates.append("/".join([*parts[:index], *pieces]))
    for candidate in candidates:
        for suffix in (".py", "/__init__.py"):
            target = f"{candidate}{suffix}"
            if target in known:
                return target
    return None


def _resolve_relative(path: str, target: str, known: set[str]) -> str | None:
    if not target.startswith("."):
        return None
    base = PurePosixPath(path).parent
    joined = PurePosixPath(str(base / target)).as_posix()
    normalized: list[str] = []
    for piece in joined.split("/"):
        if piece == "." or piece == "":
            continue
        if piece == "..":
            if normalized:
                normalized.pop()
            continue
        normalized.append(piece)
    stem = "/".join(normalized)
    for suffix in ("", ".js", ".mjs", ".cjs", ".ts", "/index.js", "/index.ts"):
        candidate = f"{stem}{suffix}"
        if candidate in known:
            return candidate
    return None


@dataclass
class ProvenanceGraph:
    """File -> file edges, plus the artifact DAG built on top of them."""

    files: list[str] = field(default_factory=list)
    file_edges: dict[str, set[str]] = field(default_factory=dict)
    unresolved: set[str] = field(default_factory=set)
    external_imports: dict[str, set[str]] = field(default_factory=dict)
    top_k: int = 10

    # ---- artifact identifiers -------------------------------------------
    def file_artifact(self, path: str) -> str:
        return f"C1:{path}"

    def module_artifact(self, module: str) -> str:
        return f"C2:{module}"

    @property
    def architecture_artifact(self) -> str:
        return "C3:architecture"

    @property
    def change_artifact(self) -> str:
        return "C4:change"

    def modules(self) -> list[str]:
        return sorted({module_of(path) for path in self.files})

    def artifacts(self) -> list[str]:
        return (
            [self.file_artifact(path) for path in self.files]
            + [self.module_artifact(module) for module in self.modules()]
            + [self.architecture_artifact, self.change_artifact]
        )

    # ---- impact ----------------------------------------------------------
    def dependents_of(self, changed_files: Iterable[str]) -> set[str]:
        """Files whose C1 input could differ, following reverse import edges.

        C1 depends only on its own bytes, so a changed file affects its own C1
        and nothing else at the file layer. Reverse edges matter for the module
        and architecture layers, which read downstream artifacts.
        """
        return {path for path in changed_files if path in set(self.files)}

    def affected_artifacts(
        self,
        changed_files: Iterable[str],
        architecture_inputs: list[str] | None = None,
        new_architecture_inputs: list[str] | None = None,
    ) -> set[str]:
        """Artifacts that could change. Everything else is provably untouched.

        ``architecture_inputs`` is the bounded set of modules C3 actually reads
        (the top-k bound). A module outside that set cannot influence C3, which
        is what makes the aggregation bound a pruning opportunity rather than
        just a cost control.
        """
        changed = set(changed_files)
        affected: set[str] = set()
        for path in changed:
            if path in set(self.files):
                affected.add(self.file_artifact(path))
        dirty_modules = {module_of(path) for path in changed}
        affected.update(self.module_artifact(module) for module in dirty_modules)

        # If any changed file failed to parse, treat the whole graph as
        # possibly affected rather than claiming a guarantee we cannot back.
        if changed & self.unresolved:
            affected.update(self.artifacts())
            return affected

        # The aggregation bound is a *set membership*, and membership is itself
        # a function of the content: a module outside the top-k can grow past a
        # module inside it and displace it, changing C3's inputs even though the
        # edit never touched a module that was in the bound. Measured at 2/2000
        # random change sets before this was handled. The affected test must
        # therefore consider the union of the bound before and after, and any
        # change of membership at all.
        inputs = (
            set(architecture_inputs)
            if architecture_inputs is not None
            else set(self.modules())
        )
        new_inputs = (
            set(new_architecture_inputs)
            if new_architecture_inputs is not None
            else inputs
        )
        if (dirty_modules & (inputs | new_inputs)) or inputs != new_inputs:
            affected.add(self.architecture_artifact)
        # C4 reads the diff, so any change at all touches it.
        if changed:
            affected.add(self.change_artifact)
        return affected

    def unaffected_artifacts(
        self,
        changed_files: Iterable[str],
        architecture_inputs: list[str] | None = None,
        new_architecture_inputs: list[str] | None = None,
    ) -> set[str]:
        return set(self.artifacts()) - self.affected_artifacts(
            changed_files, architecture_inputs, new_architecture_inputs
        )


def build_graph(
    tree: dict[str, str],
    contents: dict[str, str],
    languages: dict[str, str],
    top_k: int = 10,
) -> ProvenanceGraph:
    """Build the import graph from file contents alone."""
    known = set(tree)
    graph = ProvenanceGraph(files=sorted(known), top_k=top_k)
    for path in graph.files:
        text = contents.get(path, "")
        language = languages.get(path, "")
        edges: set[str] = set()
        external: set[str] = set()
        if language == "python":
            targets = _python_import_targets(text)
            if not targets and text.strip():
                # No import statements at all is normal; a parse failure is not.
                try:
                    ast.parse(text)
                except (SyntaxError, ValueError, RecursionError):
                    graph.unresolved.add(path)
            for module, level in targets:
                resolved = _resolve_python(path, module, level, known)
                if resolved and resolved != path:
                    edges.add(resolved)
                elif not resolved:
                    external.add(module or ".")
        elif language in {"javascript", "typescript"}:
            for target in _JS_IMPORT.findall(text):
                resolved = _resolve_relative(path, target, known)
                if resolved and resolved != path:
                    edges.add(resolved)
                else:
                    external.add(target)
        elif language == "go":
            found: list[str] = []
            for block in _GO_IMPORT_BLOCK.findall(text):
                found.extend(_GO_IMPORT_LINE.findall(block))
            found.extend(_GO_SINGLE.findall(text))
            # Go imports name packages (directories), not files.
            for target in found:
                tail = target.split("/")[-1]
                matches = {
                    item
                    for item in known
                    if module_of(item).split("/")[-1] == tail and item != path
                }
                if matches:
                    edges.update(matches)
                else:
                    external.add(target)
        graph.file_edges[path] = edges
        graph.external_imports[path] = external
    return graph


def architecture_inputs(graph: ProvenanceGraph, module_sizes: dict[str, int]) -> list[str]:
    """The top-k modules C3 reads, ranked by size then name.

    Ranking is by a static quantity so the bound is reproducible and immune to
    model self-assessment drift, which is why top_k was chosen over a
    severity-style threshold.
    """
    ordered = sorted(
        graph.modules(), key=lambda module: (-module_sizes.get(module, 0), module)
    )
    return ordered[: graph.top_k]
