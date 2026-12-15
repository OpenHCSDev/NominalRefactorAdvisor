"""Tests for cross-repo `--with` on `nra codemod move` / `move-package` and post-move string audit."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.codemod import (
    relocate_module_operation,
    relocate_package_operations,
    run_codemod,
)
from nominal_refactor_advisor.codemod_cli import (
    CodemodInvocation,
    MoveCodemodVerb,
    _build_codemod_parser,
    snapshot_from_paths,
)
from nominal_refactor_advisor.move_string_audit import (
    audit_remaining_module_string_refs,
    format_string_audit_lines,
    moved_module_names_for_result,
)


def test_codemod_parser_merges_with_roots_for_cross_repo_move(tmp_path: Path) -> None:
    """`nra codemod move SRC DST --root REPO_A --with REPO_B` merges both roots in order."""

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    repo_a.mkdir()
    repo_b.mkdir()

    parser = _build_codemod_parser()
    args = parser.parse_args(
        [
            "move",
            str(repo_a / "pkg_a" / "old.py"),
            str(repo_a / "pkg_a" / "new.py"),
            "--root",
            str(repo_a),
            "--with",
            str(repo_b),
        ]
    )
    inv = CodemodInvocation(
        argv=("codemod", "move"),
        args=args,
        verb_cls=MoveCodemodVerb,
    )
    roots = inv.execution_options.roots
    assert str(repo_a.resolve()) in roots
    assert str(repo_b.resolve()) in roots
    assert roots.index(str(repo_a.resolve())) < roots.index(str(repo_b.resolve()))


def test_cross_repo_move_rewrites_sibling_imports_and_audits_remaining_refs(
    tmp_path: Path,
) -> None:
    """Moving a module with a sibling repo rewrites sibling imports and audits remaining config/string refs."""

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    (repo_a / "pkg_a").mkdir(parents=True)
    (repo_a / "pkg_a" / "__init__.py").write_text("", encoding="utf-8")
    (repo_a / "pkg_a" / "old_mod.py").write_text("VALUE = 42\n", encoding="utf-8")
    (repo_a / "settings.json").write_text(
        '{\n  "entry": "pkg_a.old_mod:VALUE"\n}\n',
        encoding="utf-8",
    )

    (repo_b / "pkg_b").mkdir(parents=True)
    (repo_b / "pkg_b" / "__init__.py").write_text("", encoding="utf-8")
    (repo_b / "pkg_b" / "consumer.py").write_text(
        '''"""Docstring mentioning pkg_a.old_mod should be ignored."""

from pkg_a.old_mod import VALUE

X = VALUE + 1
UNRELATED = "other_pkg_a.old_mod"
''',
        encoding="utf-8",
    )

    snap = snapshot_from_paths(
        (str(repo_a), str(repo_b)), include_tests=True, auto_context=True
    )
    op = relocate_module_operation(
        str(repo_a / "pkg_a" / "old_mod.py"),
        str(repo_a / "pkg_a" / "new_mod.py"),
    )
    result = run_codemod((op,), apply=True, snapshot=snap)
    assert result.is_clean

    # Sibling repo AST import was rewritten
    consumer_text = (repo_b / "pkg_b" / "consumer.py").read_text(encoding="utf-8")
    assert "from pkg_a.new_mod import VALUE" in consumer_text
    assert "from pkg_a.old_mod import VALUE" not in consumer_text

    # Audit finds remaining config reference and skips docstring + partial prefix
    old_mods = moved_module_names_for_result(snap, result.deleted_file_paths)
    assert old_mods == ("pkg_a.old_mod",)
    refs = audit_remaining_module_string_refs(
        old_mods,
        roots=(str(repo_a), str(repo_b)),
        rewritten_text_by_path=result.simulation.simulation.rewritten_sources,
        deleted_paths=frozenset(result.deleted_file_paths),
    )
    assert len(refs) == 1
    assert Path(refs[0].file_path).name == "settings.json"
    assert refs[0].kind == "config"
    assert refs[0].line == 2

    formatted = "\n".join(format_string_audit_lines(refs, cwd=tmp_path))
    assert "REMAINING STRING/CONFIG REFERENCES (1)" in formatted
    assert "repo_a/settings.json:2 [config]" in formatted


def test_string_audit_catches_python_strings_and_ignores_docstrings(
    tmp_path: Path,
) -> None:
    """audit_remaining_module_string_refs catches Python string literals while skipping docstrings."""

    sample = tmp_path / "script.py"
    sample.write_text(
        '''"""Docstring mentioning pkg_a.old_mod is ignored."""

import importlib
from unittest import mock

MOD = importlib.import_module("pkg_a.old_mod")
UNRELATED = "other_pkg_a.old_mod"


def run_patched() -> None:
    """Nested docstring pkg_a.old_mod is also ignored."""
    with mock.patch("pkg_a.old_mod.VALUE", 99):
        pass
''',
        encoding="utf-8",
    )

    refs = audit_remaining_module_string_refs(
        ("pkg_a.old_mod",),
        roots=(str(tmp_path),),
        rewritten_text_by_path={},
        deleted_paths=frozenset(),
    )
    lines = [(r.kind, r.line, r.old_module) for r in refs]
    assert lines == [
        ("python-string", 6, "pkg_a.old_mod"),
        ("python-string", 12, "pkg_a.old_mod"),
    ]


def test_cross_repo_move_package_rewrites_and_audits(tmp_path: Path) -> None:
    """Moving a multi-module package rewrites sibling repo imports and audits remaining config refs."""

    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    (repo_a / "pkg_a" / "old_sub").mkdir(parents=True)
    (repo_a / "pkg_a" / "__init__.py").write_text("", encoding="utf-8")
    (repo_a / "pkg_a" / "old_sub" / "__init__.py").write_text("", encoding="utf-8")
    (repo_a / "pkg_a" / "old_sub" / "alpha.py").write_text("A = 1\n", encoding="utf-8")
    (repo_a / "pkg_a" / "old_sub" / "beta.py").write_text("B = 2\n", encoding="utf-8")

    (repo_b / "pkg_b").mkdir(parents=True)
    (repo_b / "pkg_b" / "__init__.py").write_text("", encoding="utf-8")
    (repo_b / "pkg_b" / "use_pkg.py").write_text(
        "from pkg_a.old_sub.alpha import A\n"
        "from pkg_a.old_sub.beta import B\n"
        "TOTAL = A + B\n",
        encoding="utf-8",
    )
    (repo_b / "config.yaml").write_text(
        "plugin:\n  target: pkg_a.old_sub.beta.B\n",
        encoding="utf-8",
    )

    snap = snapshot_from_paths(
        (str(repo_a), str(repo_b)), include_tests=True, auto_context=True
    )
    ops = relocate_package_operations(
        str(repo_a / "pkg_a" / "old_sub"),
        str(repo_a / "pkg_a" / "new_sub"),
        snap,
    )
    result = run_codemod(ops, apply=True, snapshot=snap)
    assert result.is_clean

    use_text = (repo_b / "pkg_b" / "use_pkg.py").read_text(encoding="utf-8")
    assert "from pkg_a.new_sub.alpha import A" in use_text
    assert "from pkg_a.new_sub.beta import B" in use_text

    old_mods = moved_module_names_for_result(snap, result.deleted_file_paths)
    assert "pkg_a.old_sub.alpha" in old_mods
    assert "pkg_a.old_sub.beta" in old_mods
    refs = audit_remaining_module_string_refs(
        old_mods,
        roots=(str(repo_a), str(repo_b)),
        rewritten_text_by_path=result.simulation.simulation.rewritten_sources,
        deleted_paths=frozenset(result.deleted_file_paths),
    )
    assert len(refs) == 1
    assert refs[0].old_module == "pkg_a.old_sub.beta"
    assert refs[0].line == 2
    assert refs[0].kind == "config"
