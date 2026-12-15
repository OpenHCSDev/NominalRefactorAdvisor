"""Tests for cross-repo `--with` on `nra codemod move` / `move-package` and post-move string audit."""

from __future__ import annotations

import json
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



def run_codemod_cli(argv: list[str]) -> int:
    from nominal_refactor_advisor.codemod_cli import (
        _execute_codemod_argv,
        _registered_codemod_verbs,
    )
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    verb_cls = _registered_codemod_verbs()[args.verb]
    inv = CodemodInvocation(argv=("codemod", *argv), args=args, verb_cls=verb_cls)
    return _execute_codemod_argv.__wrapped__(inv)


def test_rewrite_and_audit_moved_module_strings_skips_docstrings_and_fstrings(
    tmp_path: Path,
) -> None:
    from nominal_refactor_advisor.move_string_audit import (
        rewrite_and_audit_moved_module_strings,
    )

    py_file = tmp_path / "consumer.py"
    py_file.write_text(
        '"""Docstring mentioning pkg_a.old_mod must stay untouched."""\n'
        "STATIC = 'pkg_a.old_mod:compute'\n"
        "def dynamic(suffix: str) -> str:\n"
        "    return f'pkg_a.old_mod.{suffix}'\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text("entrypoint: pkg_a.old_mod:compute\n", encoding="utf-8")

    dry = rewrite_and_audit_moved_module_strings(
        {"pkg_a.old_mod": "pkg_a.new_mod"},
        roots=(str(tmp_path),),
        rewritten_text_by_path={},
        deleted_paths=frozenset(),
        rewrite_strings=True,
        rewrite_configs=True,
        apply=False,
    )
    assert dry.rewritten_count == 2
    assert len(dry.rewritten_files) == 2
    # Dry run does not mutate disk
    assert "STATIC = 'pkg_a.old_mod:compute'" in py_file.read_text(encoding="utf-8")
    assert "pkg_a.old_mod" in cfg.read_text(encoding="utf-8")
    # Dynamic f-string remains in audit
    assert len(dry.remaining_references) == 1
    assert dry.remaining_references[0].kind == "python-string"

    applied = rewrite_and_audit_moved_module_strings(
        {"pkg_a.old_mod": "pkg_a.new_mod"},
        roots=(str(tmp_path),),
        rewritten_text_by_path={},
        deleted_paths=frozenset(),
        rewrite_strings=True,
        rewrite_configs=True,
        apply=True,
    )
    assert applied.rewritten_count == 2
    updated_py = py_file.read_text(encoding="utf-8")
    assert '"""Docstring mentioning pkg_a.old_mod must stay untouched."""' in updated_py
    assert "STATIC = 'pkg_a.new_mod:compute'" in updated_py
    assert "return f'pkg_a.old_mod.{suffix}'" in updated_py
    assert cfg.read_text(encoding="utf-8") == "entrypoint: pkg_a.new_mod:compute\n"
    assert len(applied.remaining_references) == 1


def test_move_rewrite_strings_and_configs_dry_run_and_apply(tmp_path: Path, capsys) -> None:
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    (repo_a / "pkg_a").mkdir(parents=True)
    (repo_b / "pkg_b").mkdir(parents=True)

    (repo_a / "pkg_a" / "__init__.py").write_text("", encoding="utf-8")
    (repo_a / "pkg_a" / "old_mod.py").write_text(
        "def compute() -> int:\n    return 42\n", encoding="utf-8"
    )
    (repo_b / "pkg_b" / "__init__.py").write_text("", encoding="utf-8")
    consumer = repo_b / "pkg_b" / "consumer.py"
    consumer.write_text(
        '"""Docstring mentioning pkg_a.old_mod must not be rewritten."""\n'
        "from pkg_a.old_mod import compute\n"
        "RESULT = compute()\n",
        encoding="utf-8",
    )
    cfg = repo_b / "config.yaml"
    cfg.write_text("entrypoint: pkg_a.old_mod:compute\n", encoding="utf-8")

    # Dry-run previews rewrites without writing to disk.
    code_dry = run_codemod_cli(
        [
            "move",
            str(repo_a / "pkg_a" / "old_mod.py"),
            str(repo_a / "pkg_a" / "new_mod.py"),
            "--root",
            str(repo_a),
            "--with",
            str(repo_b),
            "--rewrite-strings",
            "--rewrite-configs",
            "--json",
        ]
    )
    assert code_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["applied"] is False
    assert dry_payload["rewritten_string_count"] == 1
    assert dry_payload["rewritten_string_files"] == [cfg.resolve().as_posix()]
    assert "pkg_a.old_mod" in cfg.read_text(encoding="utf-8")

    # Apply performs the move and rewrites config references in place.
    code_apply = run_codemod_cli(
        [
            "move",
            str(repo_a / "pkg_a" / "old_mod.py"),
            str(repo_a / "pkg_a" / "new_mod.py"),
            "--root",
            str(repo_a),
            "--with",
            str(repo_b),
            "--rewrite-strings",
            "--rewrite-configs",
            "--apply",
            "--json",
        ]
    )
    assert code_apply == 0
    apply_payload = json.loads(capsys.readouterr().out)
    assert apply_payload["applied"] is True
    assert apply_payload["rewritten_string_count"] == 1
    assert cfg.read_text(encoding="utf-8") == "entrypoint: pkg_a.new_mod:compute\n"
    assert '"""Docstring mentioning pkg_a.old_mod must not be rewritten."""' in consumer.read_text(encoding="utf-8")
    assert "remaining_string_references" not in apply_payload


def test_move_package_rewrite_strings_and_configs(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg_a" / "old_sub").mkdir(parents=True)
    (repo / "pkg_a" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg_a" / "old_sub" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg_a" / "old_sub" / "worker.py").write_text("VALUE = 7\n", encoding="utf-8")
    toml_cfg = repo / "settings.toml"
    toml_cfg.write_text('worker = "pkg_a.old_sub.worker"\n', encoding="utf-8")

    code = run_codemod_cli(
        [
            "move-package",
            str(repo / "pkg_a" / "old_sub"),
            str(repo / "pkg_a" / "new_sub"),
            "--root",
            str(repo),
            "--rewrite-strings",
            "--rewrite-configs",
            "--apply",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rewritten_string_count"] == 1
    assert "remaining_string_references" not in payload
    assert toml_cfg.read_text(encoding="utf-8") == 'worker = "pkg_a.new_sub.worker"\n'
