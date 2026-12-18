"""Regression tests for #83773 (parsed_module_for_source_path recursion) and #83547/#83585 (nested subroot capture)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_83773_module_import_graph_before_parsed_modules_no_recursion() -> None:
    """Accessing module_import_graph before parsed_modules must not recurse (#83773)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        pkg = root / "pkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
        (pkg / "b.py").write_text("from pkg.a import VALUE\n", encoding="utf-8")

        sources = {
            str(pkg / "__init__.py"): "",
            str(pkg / "a.py"): "VALUE = 1\n",
            str(pkg / "b.py"): "from pkg.a import VALUE\n",
        }
        snapshot = CodemodSourceSnapshot.from_source_mapping(
            sources,
            analysis_roots=(root,),
        )
        # Clear any pre-populated parsed_modules cache to exercise the lazy
        # module_import_graph -> module_nodes_by_file_path -> parsed_modules path.
        snapshot.__dict__.pop("parsed_modules", None)
        snapshot.__dict__.pop("module_nodes_by_file_path", None)
        snapshot.__dict__.pop("module_import_graph", None)
        snapshot._parsed_modules_by_file_path.clear()

        graph = snapshot.module_import_graph
        assert graph.source_file_for_path(str(pkg / "b.py")) is not None
        assert len(snapshot.parsed_modules) == 3


def test_83547_83585_nested_git_subroot_and_gitignored_tree_captured() -> None:
    """SubmittedSourceCorpus.capture must not project empty rosters for nested git/ignored subroots (#83547/#83585)."""
    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp) / "parent_repo"
        parent.mkdir(parents=True)
        _git(parent, "init", "-q")
        _git(parent, "config", "user.email", "test@example.com")
        _git(parent, "config", "user.name", "Test")
        (parent / ".gitignore").write_text("external/\n", encoding="utf-8")
        (parent / "app").mkdir()
        (parent / "app" / "__init__.py").write_text("", encoding="utf-8")
        (parent / "app" / "main.py").write_text("X = 1\n", encoding="utf-8")
        _git(parent, "add", ".gitignore", "app/__init__.py", "app/main.py")
        _git(parent, "commit", "-q", "-m", "init parent")

        # Nested git repo inside gitignored external/
        nested = parent / "external" / "arraypipe"
        nested_pkg = nested / "src" / "arraypipe"
        nested_pkg.mkdir(parents=True)
        _git(nested, "init", "-q")
        _git(nested, "config", "user.email", "test@example.com")
        _git(nested, "config", "user.name", "Test")
        (nested_pkg / "__init__.py").write_text("", encoding="utf-8")
        (nested_pkg / "payload_relations.py").write_text(
            "class ImageMeasurementSubjectRelation:\n    pass\n",
            encoding="utf-8",
        )
        _git(nested, "add", "src/arraypipe/__init__.py", "src/arraypipe/payload_relations.py")
        _git(nested, "commit", "-q", "-m", "init nested")

        corpus = SubmittedSourceCorpus.capture((parent, nested))
        captured_paths = {f.identity.path.resolve() for f in corpus.files}
        assert (parent / "app" / "main.py").resolve() in captured_paths
        assert (nested_pkg / "payload_relations.py").resolve() in captured_paths


if __name__ == "__main__":
    test_83773_module_import_graph_before_parsed_modules_no_recursion()
    test_83547_83585_nested_git_subroot_and_gitignored_tree_captured()
    print("ALL 2 REGRESSION TESTS PASSED!")
